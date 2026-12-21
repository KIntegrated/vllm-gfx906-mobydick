# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused log-decay / update-strength kernels for the gfx906 GDP mixer."""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv


@triton.jit
def _bounded_log_decay_kernel(
    decay_ptr: tl.tensor,
    a_log_ptr: tl.tensor,
    dt_bias_ptr: tl.tensor,
    output_ptr: tl.tensor,
    decay_token_stride: tl.tensor,
    numel: tl.tensor,
    lower_bound: tl.tensor,
    heads: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < numel
    token = offsets // heads
    head = offsets % heads
    decay = tl.load(decay_ptr + token * decay_token_stride + head, mask=mask)
    a_log = tl.load(a_log_ptr + head, mask=mask)
    dt_bias = tl.load(dt_bias_ptr + head, mask=mask)
    x = decay.to(tl.float32) + dt_bias.to(tl.float32)
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    log_decay = -tl.exp(a_log.to(tl.float32)) * softplus
    tl.store(output_ptr + offsets, tl.maximum(log_decay, lower_bound), mask=mask)


def bounded_log_decay(
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> torch.Tensor:
    """`compute_log_decay` in one kernel instead of one per op."""
    assert decay.ndim == 2 and decay.stride(1) == 1, (
        f"Expected [tokens, heads] logits with contiguous heads, got "
        f"{decay.shape=} {decay.stride()=}"
    )
    heads = decay.shape[1]
    assert a_log.shape == dt_bias.shape == (heads,), (
        f"Expected [{heads}] decay parameters, got {a_log.shape=} {dt_bias.shape=}"
    )
    output = torch.empty(decay.shape, dtype=torch.float32, device=decay.device)
    if not decay.numel():
        return output
    block_size = 1024
    _bounded_log_decay_kernel[(cdiv(decay.numel(), block_size),)](
        decay,
        a_log,
        dt_bias,
        output,
        decay.stride(0),
        decay.numel(),
        -float("inf") if lower_bound is None else lower_bound,
        heads,
        block_size,
    )
    return output


@triton.jit
def _gdp_gates_kernel(
    decay_ptr: tl.tensor,
    beta_ptr: tl.tensor,
    a_log_ptr: tl.tensor,
    dt_bias_ptr: tl.tensor,
    g_ptr: tl.tensor,
    beta_out_ptr: tl.tensor,
    decay_stride0: tl.tensor,
    beta_stride0: tl.tensor,
    beta_stride1: tl.tensor,
    beta_stride2: tl.tensor,
    num_heads: tl.tensor,
    lower_bound: tl.tensor,
    UPDATES: tl.constexpr,
    BLOCK_H: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, BLOCK_H)
    mask = heads < num_heads
    decay = tl.load(
        decay_ptr + token * decay_stride0 + heads, mask=mask, other=0.0
    ).to(tl.float32)
    a_log = tl.load(a_log_ptr + heads, mask=mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + heads, mask=mask, other=0.0).to(tl.float32)
    x = decay + dt_bias
    # Match F.softplus's default threshold=20.
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    log_decay = -tl.exp(a_log) * softplus
    tl.store(
        g_ptr + token * num_heads + heads,
        tl.maximum(log_decay, lower_bound, tl.PropagateNan.ALL),
        mask=mask,
    )
    for u in tl.static_range(UPDATES):
        beta = tl.load(
            beta_ptr
            + token * beta_stride0
            + heads * beta_stride1
            + u * beta_stride2,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            beta_out_ptr + (token * num_heads + heads) * UPDATES + u,
            tl.sigmoid(beta),
            mask=mask,
        )


def gdp_gates(
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the FLA log decay and sigmoid beta in one launch.

    ``decay`` is ``[tokens, heads]`` with contiguous heads; ``beta_logits`` is
    ``[tokens, heads, updates]`` in any stride layout (the fused decode prep
    returns an update-major view). Returns contiguous fp32 tensors in those
    shapes.
    """
    tokens, heads = decay.shape
    updates = beta_logits.shape[2]
    assert decay.ndim == 2 and decay.stride(1) == 1, (decay.shape, decay.stride())
    assert beta_logits.ndim == 3 and beta_logits.shape[:2] == (tokens, heads), (
        beta_logits.shape
    )
    assert a_log.shape == dt_bias.shape == (heads,), (a_log.shape, dt_bias.shape)
    g = torch.empty((tokens, heads), dtype=torch.float32, device=decay.device)
    beta = torch.empty(
        (tokens, heads, updates), dtype=torch.float32, device=decay.device
    )
    if tokens == 0:
        return g, beta
    block_h = max(1, triton.next_power_of_2(heads))
    _gdp_gates_kernel[(tokens,)](
        decay,
        beta_logits,
        a_log,
        dt_bias,
        g,
        beta,
        decay.stride(0),
        beta_logits.stride(0),
        beta_logits.stride(1),
        beta_logits.stride(2),
        heads,
        -float("inf") if lower_bound is None else lower_bound,
        UPDATES=updates,
        BLOCK_H=block_h,
        num_warps=1,
    )
    return g, beta
