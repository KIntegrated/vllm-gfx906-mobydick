# SPDX-License-Identifier: Apache-2.0
"""2-kernel Triton FP16 MoE GEMV for small M (1..4) on gfx906 (Vega 20).

Replaces TritonExperts' align + w1_gemm + silu_and_mul + w2_gemm + moe_sum
chain for unquantized FP16 MoE layers (e.g., MTP draft layer) at decode batch
sizes M <= 4.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_ENV = "VLLM_GFX906_FP16_MOE_GEMV"


def fp16_moe_gemv_enabled() -> bool:
    # Default OFF: new code path, not yet serving-A/B'd on this fork.
    # dodoid ships default-on for their tested deployment; ours is unvalidated.
    return os.environ.get(_ENV, "0") == "1"


@triton.jit
def _fp16_moe_w1_silu_kernel(
    x_ptr,
    w1_ptr,
    topk_ids_ptr,
    mid_ptr,
    topk,
    N_half,
    K,
    stride_xm,
    stride_we,
    stride_wn,
    stride_wk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pair = tl.program_id(0)
    nb = tl.program_id(1)
    m = pair // topk
    e = tl.load(topk_ids_ptr + pair)
    # Guard against padding rows (topk_ids=-1 under PaddedStandard format /
    # CUDA-graph capture). Clamping to 0 reads expert 0's weights — safe
    # because pad-row outputs are discarded downstream; real rows are
    # independent. Without this, e=-1 reads before the weight buffer (IMA).
    e = tl.maximum(e, 0)
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
    w_base = w1_ptr + e * stride_we
    x_base = x_ptr + m * stride_xm
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        xv = tl.load(x_base + kk).to(tl.float32)
        wg = tl.load(
            w_base + offs_n[:, None] * stride_wn + kk[None, :] * stride_wk
        ).to(tl.float32)
        wu = tl.load(
            w_base + (offs_n[:, None] + N_half) * stride_wn + kk[None, :] * stride_wk
        ).to(tl.float32)
        acc_g += tl.sum(wg * xv[None, :], axis=1)
        acc_u += tl.sum(wu * xv[None, :], axis=1)
    silu_g = acc_g * tl.sigmoid(acc_g)
    out = (silu_g * acc_u).to(tl.float16)
    tl.store(mid_ptr + pair * N_half + offs_n, out)


@triton.jit
def _fp16_moe_w2_reduce_kernel(
    mid_ptr,
    w2_ptr,
    topk_ids_ptr,
    topk_w_ptr,
    out_ptr,
    topk: tl.constexpr,
    K,
    N_half: tl.constexpr,
    stride_we,
    stride_wk,
    stride_wn,
    stride_om,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0)
    kb = tl.program_id(1)
    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, N_half)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for t in range(topk):
        pair = m * topk + t
        e = tl.load(topk_ids_ptr + pair)
        # Same padding guard as K1: clamp topk_ids=-1 to 0.
        e = tl.maximum(e, 0)
        tw = tl.load(topk_w_ptr + pair).to(tl.float32)
        mv = tl.load(mid_ptr + pair * N_half + offs_n).to(tl.float32)
        w2 = tl.load(
            w2_ptr
            + e * stride_we
            + offs_k[:, None] * stride_wk
            + offs_n[None, :] * stride_wn
        ).to(tl.float32)
        acc += tw * tl.sum(w2 * mv[None, :], axis=1)
    tl.store(out_ptr + m * stride_om + offs_k, acc.to(tl.float16))


def run_fp16_moe_gemv(
    output: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    mid_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute 2-kernel FP16 MoE GEMV, writing into `output` ([M, K])."""
    M, K = x.shape
    topk = topk_ids.shape[1]
    N_half = w2.shape[2]
    if M == 1:
        bn, bk1, bk2, nw1, nw2 = 4, 128, 8, 2, 2
    else:
        bn, bk1, bk2, nw1, nw2 = 8, 128, 16, 4, 4

    if mid_buf is not None and mid_buf.numel() >= M * topk * N_half:
        mid = mid_buf.view(-1)[: M * topk * N_half].view(M, topk, N_half)
    else:
        mid = torch.empty((M, topk, N_half), device=x.device, dtype=torch.float16)

    _fp16_moe_w1_silu_kernel[(M * topk, N_half // bn)](
        x,
        w1,
        topk_ids,
        mid,
        topk,
        N_half,
        K,
        x.stride(0),
        w1.stride(0),
        w1.stride(1),
        w1.stride(2),
        BLOCK_N=bn,
        BLOCK_K=bk1,
        num_warps=nw1,
    )
    _fp16_moe_w2_reduce_kernel[(M, K // bk2)](
        mid,
        w2,
        topk_ids,
        topk_weights,
        output,
        topk,
        K,
        N_half,
        w2.stride(0),
        w2.stride(1),
        w2.stride(2),
        output.stride(0),
        BLOCK_K=bk2,
        num_warps=nw2,
    )
    return output
