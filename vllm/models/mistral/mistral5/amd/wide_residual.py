# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NemoChonk's wide residual stream operations on ROCm.

The fused Triton kernels replace the decomposed
``sigmoid -> matmul -> RMSNorm`` read and ``mul -> addcmul`` write with one
launch each (the read kernel also casts the per-stream factors the same way the
PyTorch path does, and accumulates in fp32). Unsupported shapes fall back to
the PyTorch path.
"""

import torch
from torch import nn

from vllm import gfx906_ablate as ablate
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _wide_read_rms_norm_kernel(
    streams_ptr: tl.tensor,
    read_logit_ptr: tl.tensor,
    weight_ptr: tl.tensor,
    out_ptr: tl.tensor,
    num_tokens: tl.tensor,
    streams_row_stride: tl.tensor,
    out_row_stride: tl.tensor,
    eps: tl.tensor,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = (cols < HIDDEN_SIZE) & (row < num_tokens)
    row_ptr = streams_ptr + row * streams_row_stride
    mix = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        logit = tl.load(read_logit_ptr + s).to(tl.float32)
        factor = tl.sigmoid(logit).to(x.dtype).to(tl.float32)
        mix = tl.fma(factor, x.to(tl.float32), mix)
    variance = tl.sum(mix * mix, axis=0) / HIDDEN_SIZE
    rstd = tl.rsqrt(variance + eps)
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = (mix * rstd * w).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)


@triton.jit
def _wide_write_kernel(
    streams_ptr: tl.tensor,
    update_ptr: tl.tensor,
    write_logit_ptr: tl.tensor,
    retention_logit_ptr: tl.tensor,
    out_ptr: tl.tensor,
    num_tokens: tl.tensor,
    streams_row_stride: tl.tensor,
    update_row_stride: tl.tensor,
    out_row_stride: tl.tensor,
    max_forget: tl.tensor,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = (cols < HIDDEN_SIZE) & (row < num_tokens)
    streams_row = streams_ptr + row * streams_row_stride
    update_row = update_ptr + row * update_row_stride
    out_row = out_ptr + row * out_row_stride
    update = tl.load(update_row + cols, mask=mask, other=0.0).to(tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(
            streams_row + s * HIDDEN_SIZE + cols, mask=mask, other=0.0
        ).to(tl.float32)
        write = 2.0 * tl.sigmoid(tl.load(write_logit_ptr + s).to(tl.float32))
        retention = 1.0 - max_forget * tl.sigmoid(
            -tl.load(retention_logit_ptr + s).to(tl.float32)
        )
        y = tl.fma(update, write, x * retention)
        tl.store(
            out_row + s * HIDDEN_SIZE + cols,
            y.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def _wide_read_rms_norm(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hidden_size = weight.shape[0]
    out = torch.empty(
        (streams.shape[0], hidden_size), dtype=weight.dtype, device=streams.device
    )
    num_tokens = streams.shape[0]
    if num_tokens == 0:
        return out
    assert streams.stride(1) == 1, streams.stride()
    assert weight.is_contiguous() and read_logit.is_contiguous()
    num_streams = streams.shape[1] // hidden_size
    block_size = triton.next_power_of_2(hidden_size)
    _wide_read_rms_norm_kernel[(num_tokens,)](
        streams,
        read_logit,
        weight,
        out,
        num_tokens,
        streams.stride(0),
        out.stride(0),
        eps,
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden_size,
        BLOCK_SIZE=block_size,
        num_warps=min(max(block_size // 256, 4), 16),
        num_stages=1,
    )
    return out


def _wide_read_rms_norm_fake(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty(
        (streams.shape[0], weight.shape[0]),
        dtype=weight.dtype,
        device=streams.device,
    )


direct_register_custom_op(
    op_name="mistral5_amd_wide_read_rms_norm",
    op_func=_wide_read_rms_norm,
    fake_impl=_wide_read_rms_norm_fake,
)


def _wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    out = torch.empty_like(streams)
    num_tokens = streams.shape[0]
    if num_tokens == 0:
        return out
    assert streams.stride(1) == 1 and update.stride(1) == 1, (
        streams.stride(),
        update.stride(),
    )
    assert write_logit.is_contiguous() and retention_logit.is_contiguous()
    hidden_size = update.shape[1]
    num_streams = streams.shape[1] // hidden_size
    block_size = triton.next_power_of_2(hidden_size)
    _wide_write_kernel[(num_tokens,)](
        streams,
        update,
        write_logit,
        retention_logit,
        out,
        num_tokens,
        streams.stride(0),
        update.stride(0),
        out.stride(0),
        max_forget,
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden_size,
        BLOCK_SIZE=block_size,
        num_warps=min(max(block_size // 256, 4), 16),
        num_stages=1,
    )
    return out


def _wide_write_fake(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    return torch.empty_like(streams)


direct_register_custom_op(
    op_name="mistral5_amd_wide_write",
    op_func=_wide_write,
    fake_impl=_wide_write_fake,
)


def _can_use_fused(
    hidden_states: torch.Tensor, other: torch.Tensor, hidden_size: int
) -> bool:
    return (
        HAS_TRITON
        and hidden_states.is_cuda
        and hidden_states.dtype in (torch.float16, torch.bfloat16)
        and other.dtype == hidden_states.dtype
        and hidden_states.stride(-1) == 1
        and other.stride(-1) == 1
        and hidden_states.shape[-1] == hidden_size * 3
    )


class WideResidualReadout(nn.Module):
    """Mix the residual streams into one model-width tensor."""

    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = nn.Parameter(torch.empty(num_residuals, dtype=torch.float32))

    def read(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        factors = torch.sigmoid(self.read_logit.float()).to(residuals.dtype)
        return torch.matmul(factors, residuals)

    def read_normed(self, hidden_states: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        weight = norm.weight
        if ablate.on("wide_residual"):
            return hidden_states.new_zeros(
                (hidden_states.shape[0], weight.shape[0]), dtype=weight.dtype
            )
        if (
            _can_use_fused(hidden_states, weight, weight.shape[0])
            and self.num_residuals == 3
            and hidden_states.shape[-1] == weight.shape[0] * self.num_residuals
            and weight.is_contiguous()
            and self.read_logit.is_contiguous()
        ):
            return torch.ops.vllm.mistral5_amd_wide_read_rms_norm(
                hidden_states, self.read_logit, weight, norm.variance_epsilon
            )
        return norm(self.read(hidden_states).to(weight.dtype))


class WideResidualConnection(WideResidualReadout):
    """Write a sublayer update back to the residual streams."""

    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = max_forget
        self.write_logit = nn.Parameter(torch.empty(num_residuals, dtype=torch.float32))
        self.retention_logit = nn.Parameter(
            torch.empty(num_residuals, dtype=torch.float32)
        )

    def write(self, hidden_states: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        if ablate.on("wide_residual"):
            return hidden_states.clone()
        if (
            _can_use_fused(
                hidden_states, update, hidden_states.shape[-1] // self.num_residuals
            )
            and self.num_residuals == 3
            and hidden_states.shape[-1] == update.shape[-1] * self.num_residuals
            and update.shape[0] == hidden_states.shape[0]
            and self.write_logit.is_contiguous()
            and self.retention_logit.is_contiguous()
        ):
            return torch.ops.vllm.mistral5_amd_wide_write(
                hidden_states,
                update,
                self.write_logit,
                self.retention_logit,
                self.max_forget,
            )
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        shape = (1,) * (residuals.ndim - 2) + (self.num_residuals, 1)
        write = 2 * torch.sigmoid(self.write_logit.float())
        write = write.to(residuals.dtype).view(shape)
        retention = 1 - self.max_forget * torch.sigmoid(-self.retention_logit.float())
        retention = retention.to(residuals.dtype).view(shape)
        return torch.addcmul(
            residuals * retention,
            update.to(residuals.dtype).unsqueeze(-2),
            write,
        ).flatten(-2)
