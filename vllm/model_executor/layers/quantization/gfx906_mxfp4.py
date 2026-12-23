# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
# Ported from DodoidOfficial/project-906 (Apache-2.0),
# https://github.com/DodoidOfficial/project-906
"""MXFP4 MoE for gfx906 (MI50/MI60): the checkpoint stays packed.

Ported from the downstream project-906 fork, which carries hand-written HIP
kernels for gfx906's dot2/dot4 units (`csrc/rocm/mxfp4_moe_gfx906.cu`). It is the
only MXFP4 expert path that does not need matrix cores, so it replaces upstream's
ROCm MXFP4 backends on this target:

- decode  -> `mxfp4_moe_decode_gfx906`, W4A16 (half2 LDS LUT + v_dot2_f32_f16);
- prefill -> `mxfp4_moe_prefill_w4a8_gfx906`, W4A8 grouped BM=8 (v_dot4_i32_i8),
  used from `VLLM_GFX906_MXFP4_W4A8_MIN_M` tokens up (default 96);
- `VLLM_GFX906_MXFP4_MOE_MODE=ref` forces a pure-PyTorch dequant reference, which
  is the correctness baseline for the kernels.

Weights are read in the checkpoint's layout, so no conversion or requantization
happens at load: w1 [E, N, K/2] uint8 nibbles + w1_scale [E, N, K/32] uint8 E8M0,
and the same for w2 with the K and N axes swapped.
"""

import os
from typing import Any

import torch
import torch.nn.functional as F

from vllm import gfx906_ablate as ablate

from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.utils import set_weight_attrs

_OPS: Any = None


def _rocm_ops() -> Any:
    """`torch.ops._rocm_C`, or None when this build has no gfx906 MXFP4 kernels.

    Resolved once: `hasattr` on an op namespace is the only reliable probe, and
    the extension is loaded by the time an MoE layer runs.
    """
    global _OPS
    if _OPS is None:
        try:
            import vllm._custom_ops  # noqa: F401  (loads the extensions)

            ops = torch.ops._rocm_C
            ops.mxfp4_moe_decode_gfx906
            _OPS = ops
        except Exception:
            _OPS = False
    return _OPS or None


def _get_e2m1_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # E2M1 code -> value, index order 0..15 (sign bit is the high nibble bit).
    vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    lut = vals + [-v for v in vals]
    return torch.tensor(lut, dtype=dtype, device=device)


def decode_e8m0(scale_u8: torch.Tensor) -> torch.Tensor:
    """E8M0 exponent byte -> float32 scale (value = 2 ** (byte - 127))."""
    return torch.pow(2.0, scale_u8.to(torch.float32) - 127.0)


def dequantize_mxfp4_block32(
    packed: torch.Tensor, scale_u8: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """[N, K/2] uint8 + [N, K/32] uint8 E8M0 -> [N, K] dequantized."""
    n, k_half = packed.shape
    k = k_half * 2
    lut = _get_e2m1_lut(packed.device, out_dtype)
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    vals = torch.empty((n, k), dtype=out_dtype, device=packed.device)
    vals[:, 0::2] = lut[lo.long()]
    vals[:, 1::2] = lut[hi.long()]
    scale = decode_e8m0(scale_u8).to(out_dtype)
    scale = scale.repeat_interleave(32, dim=1)
    return vals * scale


def clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    return torch.relu(clamp_scale * torch.tanh(x / clamp_scale)).pow(2)


class Gfx906Mxfp4MoEMethod(FusedMoEMethodBase):
    """MXFP4 routed experts on gfx906, weights left in the checkpoint layout."""

    uses_meta_device = True
    # The checkpoint layout is the kernel layout: nothing is pre-processed.
    supports_pre_processed_weights = False

    def __init__(
        self, moe: FusedMoEConfig | None = None, clamp_scale: float = 16.0
    ) -> None:
        if moe is not None:
            super().__init__(moe)
        self.clamp_scale = clamp_scale

    def get_fused_moe_quant_config(self, layer: torch.nn.Module):
        return None

    @property
    def supports_eplb(self) -> bool:
        return False

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        for name, dim, what in (
            ("hidden", hidden_size, "latent"),
            ("intermediate", intermediate_size_per_partition, "intermediate"),
        ):
            if dim % 32:
                raise ValueError(
                    f"MXFP4 experts need a {what} dimension divisible by 32 "
                    f"(got {dim})"
                )
        # This checkpoint stores uint8 nibbles plus E8M0 scale bytes, and shards
        # on a byte/block axis for w2. Upstream's loader validates exactly that
        # (it also re-views the e8m0 scale dtype); the generic one does not, and
        # silently loads garbage.
        from vllm.models.mistral.mistral5.amd.mxfp4_routed_experts import (
            _checked_weight_loader,
        )

        extra_weight_attrs["weight_loader"] = _checked_weight_loader(
            extra_weight_attrs["weight_loader"],
            self.moe.moe_parallel_config.tp_size,
        )
        # Non-gated w1: [E, N, K/2]; w2: [E, K, N/2].
        layer.num_experts = num_experts
        layer.orig_dtype = params_dtype
        layer.w13_input_scale = layer.w2_input_scale = None
        for name, n, k in (("w13", intermediate_size_per_partition, hidden_size),
                           ("w2", hidden_size, intermediate_size_per_partition)):
            for suffix, width in (("weight", k // 2), ("weight_scale", k // 32)):
                p = torch.nn.Parameter(
                    torch.zeros(num_experts, n, width, dtype=torch.uint8),
                    requires_grad=False,
                )
                layer.register_parameter(f"{name}_{suffix}", p)
                set_weight_attrs(p, extra_weight_attrs)
                if suffix == "weight_scale":
                    p.quant_method = "block"
        layer.weight_block_size = [1, 32]

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # The kernels consume the checkpoint layout directly.
        pass

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        num_tokens, hidden_size = x.shape
        if ablate.on("moe_apply"):
            # Marginal-cost seam (VLLM_GFX906_ABLATE=moe_apply): the apply call
            # alone -- input casts/copies, align (prefill), the MXFP4 kernel and
            # the scatter -- as zeros, mirroring dodoid's moe_experts seam
            # semantics exactly so both forks' arms compare like-for-like.
            # Router, framework prep, finalize and the all-reduce still run.
            return torch.zeros(
                (num_tokens, hidden_size), dtype=x.dtype, device=x.device
            )
        w1_p, w1_s = layer.w13_weight, layer.w13_weight_scale
        w2_p, w2_s = layer.w2_weight, layer.w2_weight_scale

        mode = os.environ.get("VLLM_GFX906_MXFP4_MOE_MODE", "auto").lower()
        w4a8_min_m = int(os.environ.get("VLLM_GFX906_MXFP4_W4A8_MIN_M", "96"))
        ops = None if mode == "ref" else _rocm_ops()
        if ops is not None and x.is_cuda and x.dtype == torch.float16:
            topk_ids_i32 = topk_ids.to(torch.int32).contiguous()
            topk_w_f32 = topk_weights.to(torch.float32).contiguous()
            if mode == "w4a8" or (mode == "auto" and num_tokens >= w4a8_min_m):
                sorted_ids, expert_ids, num_post_padded = moe_align_block_size(
                    topk_ids_i32, 8, w1_p.shape[0]
                )
                return ops.mxfp4_moe_prefill_w4a8_gfx906(
                    x.contiguous(),
                    w1_p,
                    w1_s,
                    w2_p,
                    w2_s,
                    topk_w_f32,
                    sorted_ids,
                    expert_ids,
                    num_post_padded,
                    topk_ids_i32.shape[1],
                    8,
                    float(self.clamp_scale),
                )
            return ops.mxfp4_moe_decode_gfx906(
                x.contiguous(),
                w1_p,
                w1_s,
                w2_p,
                w2_s,
                topk_ids_i32,
                topk_w_f32,
                float(self.clamp_scale),
            )

        out_f32 = torch.zeros(
            (num_tokens, hidden_size), dtype=torch.float32, device=x.device
        )
        if num_tokens == 0:
            return out_f32.to(x.dtype)
        for e in torch.unique(topk_ids).tolist():
            if e < 0 or e >= w1_p.shape[0]:
                continue
            tok_idx, slot_idx = torch.where(topk_ids == e)
            if tok_idx.numel() == 0:
                continue
            w1 = dequantize_mxfp4_block32(w1_p[e], w1_s[e], out_dtype=x.dtype)
            h = clamped_relu2(F.linear(x[tok_idx], w1), self.clamp_scale)
            w2 = dequantize_mxfp4_block32(w2_p[e], w2_s[e], out_dtype=x.dtype)
            y = F.linear(h, w2)
            w = topk_weights[tok_idx, slot_idx].float().unsqueeze(-1)
            out_f32.index_add_(0, tok_idx, y.float() * w)
        return out_f32.to(x.dtype)
