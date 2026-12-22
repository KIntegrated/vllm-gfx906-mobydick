# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""W4A8 dense linear for gfx906 (MI50/MI60).

Uses the `w4a8_single_gemm_gfx906` HIP kernel (ported from
DodoidOfficial/project-906, Apache-2.0) for dense projection layers.
Weights are quantized from the checkpoint's BF16 to offset-binary int4
at load time; activations are dynamically quantized to int8 inside the
kernel. The kernel uses `v_dot4_i32_i8` (gfx906 has no matrix cores).

Weight format (reverse-engineered from the kernel, verified ~1% rel err):
  weight_tile: [K/32, N, 16] uint8 — within uint32 u (8 K-elements),
    byte j has low nibble = K[base+j], high nibble = K[base+j+4].
  weight_scale: [K/128, N] fp16 — per-128-group, scale = max|w|/7.
  Encoding: offset binary, stored = q_signed + 8. The kernel subtracts
    8 * rowsum(quantized activations) to recover the signed dot product.

Gated behind VLLM_GFX906_W4A8=1. Falls back to the unquantized path for
unsupported shapes (K not multiple of 512, non-fp16, etc.).
"""

import os
from typing import Any

import torch

from vllm.model_executor.layers.linear import LinearMethodBase
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import direct_register_custom_op

_OPS: Any = None


def _rocm_ops() -> Any:
    global _OPS
    if _OPS is None:
        try:
            import vllm._custom_ops  # noqa: F401

            ops = torch.ops._rocm_C
            _ = ops.w4a8_single_gemm_gfx906  # probe: raises if not registered
            _OPS = ops
        except Exception:
            _OPS = False
    return _OPS or None


def _enabled() -> bool:
    return os.environ.get("VLLM_GFX906_W4A8", "0") == "1"


def _w4a8_gemm(
    weight_tile: torch.Tensor,
    weight_scale: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Call the C++ W4A8 kernel."""
    ops = _rocm_ops()
    if ops is None:
        raise RuntimeError("W4A8 kernel not available")
    return ops.w4a8_single_gemm_gfx906(weight_tile, weight_scale, x)


def _w4a8_gemm_fake(
    weight_tile: torch.Tensor,
    weight_scale: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Fake implementation for torch.compile tracing."""
    M, K = x.shape
    N = weight_scale.shape[1]
    return torch.empty((M, N), dtype=x.dtype, device=x.device)


direct_register_custom_op(
    op_name="gfx906_w4a8_gemm",
    op_func=_w4a8_gemm,
    fake_impl=_w4a8_gemm_fake,
)


def _quantize_weight_to_w4a8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize fp16 weight [N, K] to the W4A8 packed format.

    Returns (weight_tile [K/32, N, 16] uint8, weight_scale [K/128, N] fp16).
    """
    N, K = weight.shape
    W = weight.float()

    G = K // 128
    W_grouped = W.view(N, G, 128)

    amax = W_grouped.abs().max(dim=2, keepdim=True).values
    scale = amax / 7.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)

    Q = torch.round(W_grouped / scale).clamp(-7, 7)
    Q_stored = (Q + 8).to(torch.uint8)
    Q_flat = Q_stored.view(N, K)

    KG = K // 32
    weight_tile = torch.zeros(KG, N, 16, dtype=torch.uint8, device=weight.device)

    # Vectorized packing: for each uint32 u (4 per 32-element group),
    # byte j packs K[base+j] (low) and K[base+j+4] (high).
    for g in range(KG):
        Q_block = Q_flat[:, g * 32 : (g + 1) * 32]  # [N, 32]
        for u in range(4):
            base = u * 8
            for j in range(4):
                lo = Q_block[:, base + j]
                hi = Q_block[:, base + j + 4]
                weight_tile[g, :, u * 4 + j] = lo | (hi << 4)

    weight_scale = scale.view(N, G).t().contiguous().to(torch.float16)
    return weight_tile, weight_scale


class Gfx906W4A8LinearMethod(LinearMethodBase):
    """W4A8 dense linear for gfx906: int4 weights, int8 activations, dot4."""

    supports_pre_processed_weights = False

    def __init__(self) -> None:
        from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

        self._fallback = dispatch_unquantized_gemm("auto")

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        weight_loader = extra_weight_attrs.pop("weight_loader")
        from vllm.model_executor.parameter import ModelWeightParameter

        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

        # W4A8 packed tensors, filled in process_weights_after_loading.
        layer.register_parameter(
            "w4a8_tile",
            torch.nn.Parameter(
                torch.empty(0, dtype=torch.uint8), requires_grad=False
            ),
        )
        layer.register_parameter(
            "w4a8_scale",
            torch.nn.Parameter(
                torch.empty(0, dtype=torch.float16), requires_grad=False
            ),
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not _enabled():
            return
        ops = _rocm_ops()
        if ops is None:
            return
        weight = layer.weight
        if weight.numel() == 0:
            return  # Already quantized (layerwise loading may call twice)
        if weight.dtype != torch.float16 or not weight.is_cuda:
            return
        N, K = weight.shape
        if K % 512 != 0:
            return
        tile, scale = _quantize_weight_to_w4a8(weight.data)
        layer.w4a8_tile = torch.nn.Parameter(tile, requires_grad=False)
        layer.w4a8_scale = torch.nn.Parameter(scale, requires_grad=False)
        # Free the fp16 weight — the W4A8 tensors replace it.
        layer.weight = torch.nn.Parameter(
            torch.empty(0, dtype=weight.dtype, device=weight.device),
            requires_grad=False,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            _enabled()
            and hasattr(layer, "w4a8_tile")
            and layer.w4a8_tile.numel() > 0
            and x.dtype == torch.float16
            and x.is_cuda
            and bias is None
        ):
            x_2d = x.view(-1, x.shape[-1]) if x.ndim > 2 else x
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            out = torch.ops.vllm.gfx906_w4a8_gemm(
                layer.w4a8_tile, layer.w4a8_scale, x_2d
            )
            if x.ndim > 2:
                out = out.view(*x.shape[:-1], -1)
            return out
        # Fallback: the fp16 weight was freed, so this only works if
        # process_weights_after_loading didn't quantize (e.g. wrong shape).
        if layer.weight.numel() == 0:
            raise RuntimeError(
                "W4A8 quantized but apply fell through — shape mismatch?"
            )
        return self._fallback(layer, x, layer.weight, bias)
