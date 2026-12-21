# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5's non-gated dense and shared feed-forward layers on ROCm."""

import math

import torch
from torch import nn

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, tldevice, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _clamped_relu2_kernel(
    x_ptr: tl.tensor,
    out_ptr: tl.tensor,
    num_elements: tl.tensor,
    clamp_scale: tl.tensor,
    inv_clamp_scale: tl.tensor,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    clamped = clamp_scale * tldevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def _clamped_relu2_triton(
    hidden_states: torch.Tensor, clamp_scale: float
) -> torch.Tensor:
    assert hidden_states.is_contiguous(), "The kernel indexes flat offsets"
    out = torch.empty_like(hidden_states)
    num_elements = hidden_states.numel()
    if num_elements == 0:
        return out
    block_size = 1024
    _clamped_relu2_kernel[(triton.cdiv(num_elements, block_size),)](
        hidden_states,
        out,
        num_elements,
        clamp_scale,
        1.0 / clamp_scale,
        BLOCK_SIZE=block_size,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=4,
    )
    return out


def _clamped_relu2_fake(
    hidden_states: torch.Tensor, clamp_scale: float
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="mistral5_amd_clamped_relu2",
    op_func=_clamped_relu2_triton,
    fake_impl=_clamped_relu2_fake,
)


def clamped_relu2(
    x: torch.Tensor, clamp_scale: float, *, round_clamp: bool = False
) -> torch.Tensor:
    """Apply the tanh clamp, then ReLU squared (not a hard clamp or gated op)."""
    if (
        not round_clamp
        and HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.is_contiguous()
    ):
        return torch.ops.vllm.mistral5_amd_clamped_relu2(x, clamp_scale)
    clamped = clamp_scale * torch.tanh(x.float() / clamp_scale)
    if round_clamp:
        # Routed experts have a BF16 rounding point before the square.
        clamped = clamped.to(x.dtype).float()
    return clamped.relu().square().to(x.dtype)


class ClampedReLU2FeedForward(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        clamp_scale: float,
        quant_config: QuantizationConfig | None,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        if not math.isfinite(clamp_scale) or clamp_scale <= 0:
            raise ValueError("Mistral Large 5 requires a positive finite tanh clamp")
        self.clamp_scale = clamp_scale
        self.w1 = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w1",
        )
        self.w2 = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w2",
            reduce_results=reduce_results,
        )

    def forward(
        self, hidden_states: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor:
        x, _ = self.w1(hidden_states)
        x, _ = self.w2(clamped_relu2(x, self.clamp_scale))
        return x
