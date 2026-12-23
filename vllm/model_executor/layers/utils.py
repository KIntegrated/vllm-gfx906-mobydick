# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Utility methods for model layers."""

import functools
import os
from collections.abc import Callable
from dataclasses import dataclass

import torch

from vllm import _cpu_ops as cpu_ops
from vllm import _custom_ops as ops
from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.platforms import CpuArchEnum, current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import (
    flashinfer_bf16_mm,
    is_flashinfer_bf16_gemm_supported,
    is_flashinfer_cutedsl_bf16_gemm_supported,
)
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

logger = init_logger(__name__)


def get_autotune_config():
    return [
        # Decode/MTP uses this path for skinny GEMMs (M <= 16).  On gfx906,
        # smaller N tiles expose more work when TP makes each shard narrow,
        # while larger K/N tiles still win for wider projections.
        triton.Config(
            {"BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1},
            num_stages=1,
            num_warps=1,
        ),
        triton.Config(
            {"BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1},
            num_stages=1,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1},
            num_stages=1,
            num_warps=2,
        ),
        triton.Config(
            {"BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1},
            num_stages=1,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1},
            num_stages=1,
            num_warps=1,
        ),
        triton.Config(
            {"BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1},
            num_stages=1,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1},
            num_stages=1,
            num_warps=2,
        ),
        triton.Config(
            {"BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1},
            num_stages=1,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1},
            num_stages=1,
            num_warps=2,
        ),
        triton.Config(
            {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1},
            num_stages=1,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1},
            num_stages=1,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1},
            num_stages=1,
            num_warps=4,
        ),
        # Keep the previous schedule in the search space. Some non-gfx906
        # environments can still prefer deeper pipelining.
        triton.Config(
            {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1},
            num_stages=3,
            num_warps=2,
        ),
    ]

def get_heuristics():
    return {
        # gfx906 matrix instructions naturally operate on 16-row tiles. This
        # path is only selected for M <= 16, so use the full tile instead of
        # emitting separate 8-row variants for batches 5..8.
        "BLOCK_SIZE_M": lambda args: 16
    }

# `triton.jit`'ed functions can be auto-tuned by using the `triton.autotune` decorator, which consumes:
#   - A list of `triton.Config` objects that define different configurations of
#       meta-parameters (e.g., `BLOCK_SIZE_M`) and compilation options (e.g., `num_warps`) to try
#   - An auto-tuning *key* whose change in values will trigger evaluation of all the
#       provided configs
@triton.autotune(
    configs=get_autotune_config(),
    key=['M', 'N', 'K']
)
@triton.heuristics(values=get_heuristics())
@triton.jit
def triton_matmul_kernel(
        # Pointers to matrices
        a_ptr, b_ptr, c_ptr,
        # Matrix dimensions
        M, N, K,
        # The stride variables represent how much to increase the ptr by when moving by 1
        # element in a particular dimension. E.g. `stride_am` is how much to increase `a_ptr`
        # by to get the element one row down (A has M rows).
        stride_am, stride_ak,  #
        stride_bk, stride_bn,  #
        stride_cm, stride_cn,
        # Meta-parameters
        BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,  #
        GROUP_SIZE_M: tl.constexpr  #
):
    """Kernel for computing the matmul C = A x B.T.
    A has shape (M, K), B has shape (N, K) and C has shape (M, N)
    """
    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    # See above `L2 Cache Optimizations` section for details.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # ----------------------------------------------------------
    # Create pointers for the first blocks of A and B.
    # We will advance this pointer as we move in the K direction
    # and accumulate
    # `a_ptrs` is a block of [BLOCK_SIZE_M, BLOCK_SIZE_K] pointers
    # `b_ptrs` is a block of [BLOCK_SIZE_K, BLOCK_SIZE_N] pointers
    # See above `Pointer Arithmetic` section for details
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # -----------------------------------------------------------
    # Iterate to compute a block of the C matrix.
    # We accumulate into a `[BLOCK_SIZE_M, BLOCK_SIZE_N]` block
    # of fp32 values for higher accuracy.
    # `accumulator` will be converted back to fp16 after the loop.
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Load the next block of A and B, generate a mask by checking the K dimension.
        # If it is out of bounds, set it to 0.
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        # We accumulate along the K dimension.
        accumulator = tl.dot(a, b, accumulator)
        # Advance the ptrs to the next K block.
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
    c = accumulator.to(c_ptr.dtype.element_ty)  # acc fp32 -> output dtype

    # -----------------------------------------------------------
    # Write back the block of the output matrix C with masks.
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)

def triton_matmul(a, b):
    # Check constraints.
    # 2026-09-15 (DFL2-1): two assumptions asserted here at model warmup for the DFlash2
    # drafter's projections (x=(2, 7, 5120), weight=(256, 5120)):
    #   1. activations may be >2-D — flatten the leading dims and restore them on the way
    #      out (the "n <= 16 and bias is None" branch passes the raw x);
    #   2. the weight may arrive as [K, N] (upstream's convention) where this kernel wants
    #      [N, K] (see the `b.shape inv` note below) — transpose that case, and keep the
    #      assert for genuinely incompatible shapes.
    # PERF NOTE: this generic fp16 kernel (waves_per_eu=1) is the *fallback* for shapes the
    # gfx906 skinny/GEMV family does not cover; the DFlash2 draft shapes land here — see
    # ROADMAP DFL2-7.
    a_shape = a.shape
    if a.dim() > 2:
        a = a.reshape(-1, a.size(-1))
    if a.shape[1] != b.shape[1] and a.shape[1] == b.shape[0]:
        logger.warning_once(
            "triton_matmul: weight passed as [K, N] (a=%s, b=%s); transposing for the "
            "gfx906 kernel. The kernel's native layout is [N, K].",
            tuple(a.shape),
            tuple(b.shape),
        )
        b = b.t().contiguous()
    assert a.shape[1] == b.shape[1], (
        f"Incompatible dimensions: a={tuple(a.shape)} b={tuple(b.shape)}"
        " (gfx906 kernel expects b as [N, K])"
    )
    assert a.dtype == b.dtype, "Matrices A and B must have the same dtype (assuming fp16)"
    assert a.is_contiguous(), "Matrix A must be contiguous"
    M, K = a.shape
    N, K = b.shape # NOTE(gfx906): b.shape inv
    launch_kwargs = {}
    launch_kwargs["waves_per_eu"] = 1 # best for gfx906

    # Allocates output.
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    # 1D launch kernel where each block gets its own program.
    grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']), )
    triton_matmul_kernel[grid](
        a, b, c,  #
        M, N, K,  #
        a.stride(0), a.stride(1),  #
        b.stride(1), b.stride(0),  # NOTE(gfx906): b.stride inv
        c.stride(0), c.stride(1),  #
        **launch_kwargs,
    )
    return c if len(a_shape) == 2 else c.reshape(*a_shape[:-1], N)


# --- gfx906 custom-kernel observability ------------------------------------
# These switches are read from os.environ inside the WORKER, on every linear
# layer, and "unset" means ON. That combination is easy to misread from the
# outside: /proc/<pid>/environ is not trustworthy on a renamed process (vLLM
# calls setproctitle, which overwrites the argv/environ region -- a snapshot of
# a live EngineCore here shows thousands of entries with no '=' in them), and a
# silently defaulted switch is indistinguishable from a honoured one. So log,
# from the process that actually decides, (a) the switch values this pid sees
# and (b) the first time each custom kernel is really entered. (b) absent while
# (a) says "0" is a kill switch working. (b) present while (a) says "0" is a
# bug in the gate. (a) saying "<unset>" when the operator did set it means the
# value never reached this process.
_GFX906_ENV_LOGGED = False
_GFX906_KERNEL_LOGGED: set[str] = set()
_GFX906_SWITCHES = (
    "VLLM_GFX906_DENSE_GEMV",
    "VLLM_GFX906_DOWN_GEMV",
    "VLLM_GFX906_SKINNY_M16",
    "VLLM_GFX906_SPEC_GEMM",
    # Not a kill switch: the m4/m16 GEMV still runs and still logs its hit key
    # with this on. It pins the split-K addition order (see
    # csrc/rocm/dense_gemv_gfx906.cu), so the witness that it took effect is
    # probe-determinism-where showing identical decode, not a log line.
    "VLLM_GFX906_DETERMINISTIC",
)


def _gfx906_kernel_env_log_once() -> None:
    """Log once per process the kernel switches as THIS process sees them."""
    global _GFX906_ENV_LOGGED
    if _GFX906_ENV_LOGGED:
        return
    _GFX906_ENV_LOGGED = True
    logger.info(
        "gfx906 kernel switches as seen by pid %d: %s ('<unset>' means the "
        "default, which is ON)",
        os.getpid(),
        {k: os.environ.get(k, "<unset>") for k in _GFX906_SWITCHES},
    )


def _gfx906_kernel_hit_log(kernel: str) -> None:
    """Log once per process the first time a custom kernel is actually used."""
    if kernel in _GFX906_KERNEL_LOGGED:
        return
    _GFX906_KERNEL_LOGGED.add(kernel)
    logger.info("gfx906 custom kernel %s: first use in pid %d", kernel, os.getpid())


def _llmm1_tiny_m(weight: torch.Tensor, x_view: torch.Tensor) -> torch.Tensor | None:
    """ops.LLMM1 requires weight rows % 4 == 0; zero-pad tiny m and slice
    the result back.

    Returns None for fp32 operands (e.g. a force_fp32_compute router gate
    on ROCm, where GateLinear stores fp32 weights and casts x to match) so
    the caller falls back to the triton/torch path; ops.LLMM1 only accepts
    fp16/bf16.

    gfx906: the custom row-parallel W16A16 GEMV (dense_gemv_gfx906) beats
    LLMM1 rpb=4 on K=2048 rows with N==256 (router, -17%) or N>=2048
    (in_proj/qkv/LM-head, -6..-23%); see
    benchmarks/kernels/gfx906/bench_dense_gemv_gfx906.py. Varying shapes
    (o_proj K=4096, gate_up 1024, N=64) stay on LLMM1; the shared-expert
    down_proj [2048, 512] goes to the GEMV (kchunk=512, RPT=2; 5.6-5.7 us
    vs 6.7-7.7 us LLMM1 rpb4, measured), while the shared gate_up
    [1024, 2048] is a measured GEMV loss (8.0 vs 7.3 us) and stays on
    LLMM1. The GEMV is measured only on gfx906 (MI50) and is gated to it;
    other ROCm targets fall through to LLMM1.

    m==1 (the Qwen3-Next shared-expert gate [1, K]) also goes to the GEMV
    (RPT=1): the LLMM1 route zero-pads the *constant* weight to [4, K]
    every call (a fill + copy per layer per step); GEMV RPT=1 is 4.7x
    faster in isolation and bit-equal at N=1, K=2048 (measured, see
    docs/gfx906/DEVLOG-moe-opt.md).
    """
    if weight.dtype not in (torch.float16, torch.bfloat16) or x_view.dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        return None

    m = weight.shape[0]
    from vllm.platforms.rocm import on_gfx906

    gemv_ok = (
        on_gfx906()
        and os.environ.get("VLLM_GFX906_DENSE_GEMV", "1") != "0"
        and weight.dtype == torch.float16
        and x_view.dtype == torch.float16
        and weight.is_contiguous()
    )
    if gemv_ok:
        if weight.shape[1] == 2048 and (m == 1 or m == 256 or m >= 2048):
            _gfx906_kernel_hit_log("dense_gemv_gfx906(k=2048)")
            return ops.dense_gemv_gfx906(weight, x_view, 2048)
        # Shared-expert down_proj (dense fp16): 5.6-5.7 us GEMV vs
        # 6.7-7.7 us LLMM1 rpb4 at kchunk=512/RPT=2 (measured).
        # Kill switch: VLLM_GFX906_DOWN_GEMV=0 (the outputs are not
        # bit-equal to LLMM1 — different accumulation order).
        if (
            weight.shape[1] == 512
            and m == 2048
            and os.environ.get("VLLM_GFX906_DOWN_GEMV", "1") != "0"
        ):
            _gfx906_kernel_hit_log("dense_gemv_gfx906(k=512,down_proj)")
            return ops.dense_gemv_gfx906(weight, x_view, 512)
    if on_gfx906():
        # Report what this process sees even when the answer was "do not use the
        # custom kernel", and even when the shapes never matched: a boot that
        # prints no line must not be ambiguous between "switches off" and "gate
        # never consulted".
        _gfx906_kernel_env_log_once()
    if m % 4 == 0:
        return ops.LLMM1(weight, x_view, 4)
    out = ops.LLMM1(torch.nn.functional.pad(weight, (0, 0, 0, 4 - m)), x_view, 4)
    return out[:, :m]


def _gemv_m4_kchunk(k: int) -> int:
    """Pick the largest power-of-two kchunk for the GEMV M=4 kernel.

    Any K % 8 == 0 shape is supported (the kernel masks lanes past K in the
    partial last shard), so kchunk only has to be the largest power-of-two
    shard that keeps the grid useful. This covers K=768 (ML5's routed
    up-projection) and K=384 (GDP o_proj), which were falling to
    `triton_matmul` at ~2.4x the GEMV's cost.

    For K that divides a legal kchunk, pick the largest divisor (full shards,
    no masking). For K that divides none (e.g. 768, 384), pick the smallest
    kchunk >= K so ksplit=1: one block with some lanes masked beats ksplit>1
    (multiple shards folded sequentially in one block with fewer threads --
    on gfx906 wave64, kchunk=512 is one wavefront vs kchunk=1024's two, and
    the extra wavefront hides L2 latency better than the masking costs).
    """
    legal = (512, 1024, 2048, 4096)
    raw = os.environ.get("VLLM_GFX906_GEMVM_KC", "").strip()
    if raw:
        try:
            kc = int(raw)
        except ValueError:
            kc = 0
        if kc in legal:
            return kc
    if os.environ.get("VLLM_GFX906_GEMVM_KC_NOSPLIT", "") == "1":
        for kc in (4096, 2048, 1024, 512):
            if k % kc == 0:
                return kc
    if k % 2048 == 0:
        return 2048
    if k % 1024 == 0:
        return 1024
    if k % 512 == 0:
        return 512
    # Non-divisor K: smallest kchunk >= K gives ksplit=1.
    for kc in legal:
        if k <= kc:
            return kc
    return 4096


def _gfx906_spec_gemv_m4(
    weight: torch.Tensor, x_view: torch.Tensor
) -> torch.Tensor | None:
    """M=2..16 W16A16 dense GEMM via the row-parallel GEMV-family kernel
    (spec decode L1' for M=2..4; W4 skinny M=5..16, both default on -- the M=5..16
    rail measured +14.5 % on 35B N=8 and +6.1 % on 27B N=8 in
    DEVLOG-fp16-skinny.md; VLLM_GFX906_SKINNY_M16=0 is the kill switch; see
    csrc/rocm/dense_gemv_gfx906.cu).

    The triton_matmul skinny fallback is weight-bound and M-invariant on
    MI50 (bench_fp16_skinny_m.py: 174 us at M=1..16 for the 3072x5120
    shape, ~7x off the HBM floor); the GEMV-family kernel keeps the M=1
    weight-read speed at M=2..4 (bench_fp16_m4.py) and extends it to
    M=5..16 (W4). Returns None when the shape is unsupported so the
    caller falls back to the triton path.
    """
    from vllm.platforms.rocm import on_gfx906

    if not (
        on_gfx906()
        and os.environ.get("VLLM_GFX906_SPEC_GEMM", "1") != "0"
        and weight.dtype == torch.float16
        and x_view.dtype == torch.float16
        and weight.is_contiguous()
    ):
        return None
    m, k = weight.shape  # m = output rows
    n = x_view.shape[0]  # tokens
    # Mirror the kernel's RPT env so a non-matching RPT falls back to
    # triton instead of tripping the launcher's TORCH_CHECK mid-serving.
    rpt = 2
    v = os.environ.get("VLLM_GFX906_GEMVM_RPT")
    if v in ("2", "4"):
        rpt = int(v)
    # W4 skinny M=5..16 (gated; see csrc/rocm/dense_gemv_gfx906.cu).
    # Measured model: this kernel is x-L2-re-read bound at
    # ~M*B/1.6 TB/s (B = N*K*2 weight bytes) while triton is
    # ~B/0.2 TB/s on the big shapes (plus a ~100 us floor on small
    # ones) - crossover at M ~= 7.4, size-independent. Gate: M<=7
    # everywhere, M=8 to <=32 MB, M>=9 to <=10 MB (small-shape
    # triton-floor regime).
    m16 = os.environ.get("VLLM_GFX906_SKINNY_M16", "1") != "0"
    if rpt == 4:
        m16 = False  # the m16 kernel is RPT=1
    if m16 and 5 <= n <= 16:
        mb = m * k * 2
        if not (n <= 7 or (n == 8 and mb <= 32 * 1024 * 1024) or
                mb <= 10 * 1024 * 1024):
            m16 = False
    if not (
        ((1 <= n <= 4) or (m16 and 5 <= n <= 16))
        and k % 8 == 0
        and m % rpt == 0
    ):
        return None
    # Keep the tuned hipBLAS special case (m==5120, 2048<=k<=2304, n=2..16)
    # below untouched.
    if m == 5120 and 2048 <= k <= 2304:
        return None
    # Any K % 8 == 0 shape: the kernel masks the lanes past K, so kchunk only
    # has to be the largest power-of-two shard that keeps the grid useful.
    if k % 8 != 0:
        return None
    kchunk = _gemv_m4_kchunk(k)
    _gfx906_kernel_env_log_once()
    _gfx906_kernel_hit_log(f"dense_gemv_m4_gfx906(m={m},k={k},kchunk={kchunk})")
    return ops.dense_gemv_m4_gfx906(weight, x_view.contiguous(), kchunk)


def _gfx906_gemv_long_k(
    weight: torch.Tensor, x_view: torch.Tensor
) -> torch.Tensor | None:
    """Long-K M=1 GEMVs the LLMM1 route does not cover (gfx906 only).

    The LLMM1 skinny-GEMV route is capped at K<=8192, so without this the
    Qwen3.5-27B down_proj ([5120, 17408], n==1) and the Qwen3.5 MTP drafter
    fc ([5120, 10240], n==1) fall to triton_matmul (~794 us and ~544 us
    respectively). The K-split GEMV runs down_proj in 223.8 us (kchunk=1024,
    100.2% of the HBM floor, bench
    benchmarks/kernels/gfx906/bench_dense_gemv_k5120.py) and fc in 148.7 us
    (kchunk=2048, 705 GB/s). Returns None for unmeasured shapes so the
    caller can fall back to the triton path.
    """
    from vllm.platforms.rocm import on_gfx906

    if on_gfx906():
        _gfx906_kernel_env_log_once()
    if not (
        on_gfx906()
        and os.environ.get("VLLM_GFX906_DENSE_GEMV", "1") != "0"
        and weight.dtype == torch.float16
        and x_view.dtype == torch.float16
        and weight.is_contiguous()
        and weight.shape[0] == 5120
    ):
        return None
    if weight.shape[1] == 17408:
        _gfx906_kernel_hit_log("dense_gemv_gfx906(k=1024,long_k 17408)")
        return ops.dense_gemv_gfx906(weight, x_view, 1024)
    if weight.shape[1] == 10240:
        _gfx906_kernel_hit_log("dense_gemv_gfx906(k=2048,long_k 10240)")
        return ops.dense_gemv_gfx906(weight, x_view, 2048)
    return None


def get_token_bin_counts_and_mask(
    tokens: torch.Tensor,
    vocab_size: int,
    num_seqs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Compute the bin counts for the tokens.
    # vocab_size + 1 for padding.
    bin_counts = torch.zeros(
        (num_seqs, vocab_size + 1), dtype=torch.long, device=tokens.device
    )
    bin_counts.scatter_add_(1, tokens, torch.ones_like(tokens))
    bin_counts = bin_counts[:, :vocab_size]
    mask = bin_counts > 0

    return bin_counts, mask


def apply_penalties(
    logits: torch.Tensor,
    prompt_tokens_tensor: torch.Tensor,
    output_tokens_tensor: torch.Tensor,
    presence_penalties: torch.Tensor,
    frequency_penalties: torch.Tensor,
    repetition_penalties: torch.Tensor,
) -> torch.Tensor:
    """Applies penalties in place to the logits tensor.

    Args:
        logits: The input logits tensor of shape [num_seqs, vocab_size].
        prompt_tokens_tensor: A tensor containing the prompt tokens. The prompts
            are padded to the maximum prompt length within the batch using
            `vocab_size` as the padding value. The value `vocab_size` is used
            for padding because it does not correspond to any valid token ID
            in the vocabulary.
        output_tokens_tensor: The output tokens tensor.
        presence_penalties: The presence penalties of shape (num_seqs, ).
        frequency_penalties: The frequency penalties of shape (num_seqs, ).
        repetition_penalties: The repetition penalties of shape (num_seqs, ).

    """
    num_seqs, vocab_size = logits.shape
    _, prompt_mask = get_token_bin_counts_and_mask(
        prompt_tokens_tensor, vocab_size, num_seqs
    )
    output_bin_counts, output_mask = get_token_bin_counts_and_mask(
        output_tokens_tensor, vocab_size, num_seqs
    )

    # Apply repetition penalties as a custom op
    from vllm._custom_ops import apply_repetition_penalties

    apply_repetition_penalties(logits, prompt_mask, output_mask, repetition_penalties)

    # We follow the definition in OpenAI API.
    # Refer to https://platform.openai.com/docs/api-reference/parameter-details
    logits -= frequency_penalties.unsqueeze(dim=1) * output_bin_counts
    logits -= presence_penalties.unsqueeze(dim=1) * output_mask
    return logits


def default_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
):
    return torch.nn.functional.linear(x, weight, bias)


_FlashInferBf16RuntimeCheck = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor | None], bool
]


@dataclass(frozen=True, slots=True)
class _FlashInferBf16Backend:
    flashinfer_backend: str
    is_supported: Callable[[], bool]
    can_implement: _FlashInferBf16RuntimeCheck


def _bf16_mm_shape_supported(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> bool:
    """Shape and layout constraints shared by every FlashInfer BF16 mm backend."""
    if x.ndim < 1 or weight.ndim != 2:
        return False
    if (
        not x.is_cuda
        or not weight.is_cuda
        or x.device != weight.device
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        return False

    k = x.shape[-1]
    n = weight.shape[0]
    if (
        k <= 0
        or n <= 0
        or x.numel() == 0
        or weight.shape[1] != k
        or k % 128 != 0
        or x.data_ptr() % 32 != 0
        or weight.data_ptr() % 32 != 0
    ):
        return False
    return bias is None or (
        bias.is_cuda
        and bias.device == x.device
        and bias.dtype == torch.bfloat16
        and bias.ndim == 1
        and bias.shape[0] == n
        and bias.is_contiguous()
    )


# FlashInfer's cute-dsl BF16 mm only has low-M kernels; larger M goes to cuBLAS.
_FLASHINFER_CUTEDSL_BF16_MAX_M = 32


def _can_use_flashinfer_cutedsl_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> bool:
    if not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ):
        return False
    return (
        _bf16_mm_shape_supported(x, weight, bias)
        and x.numel() <= _FLASHINFER_CUTEDSL_BF16_MAX_M * x.shape[-1]
    )


# Output width below which flashinfer beats cuBLAS (swept on GB10, K=5120);
# by N=512 flashinfer is 2-4x slower.
_FLASHINFER_BF16_MAX_N = 128


def _can_use_flashinfer_cudnn_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> bool:
    # sm_10x showed no benefit in the same regime (measured 0.90-1.13x).
    if not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(120)
    ):
        return False
    if weight.shape[0] > _FLASHINFER_BF16_MAX_N:
        return False
    return _bf16_mm_shape_supported(x, weight, bias)


_FLASHINFER_BF16_BACKENDS = {
    "flashinfer_cutedsl": _FlashInferBf16Backend(
        flashinfer_backend="cute-dsl",
        is_supported=is_flashinfer_cutedsl_bf16_gemm_supported,
        can_implement=_can_use_flashinfer_cutedsl_bf16,
    ),
    # cute-dsl is sm_10x only, but the cudnn backend also covers sm_12x, where
    # cuBLAS drops to a 16x16-tiled kernel for narrow N at 2-4 tokens.
    "flashinfer_cudnn": _FlashInferBf16Backend(
        flashinfer_backend="cudnn",
        is_supported=lambda: is_flashinfer_bf16_gemm_supported("cudnn"),
        can_implement=_can_use_flashinfer_cudnn_bf16,
    ),
}


def _get_flashinfer_bf16_backend(vllm_backend: str) -> _FlashInferBf16Backend:
    backend_spec = _FLASHINFER_BF16_BACKENDS.get(vllm_backend)
    if backend_spec is None:
        supported = ", ".join(sorted(_FLASHINFER_BF16_BACKENDS))
        raise ValueError(
            f"Unsupported vLLM FlashInfer BF16 backend {vllm_backend!r}; "
            f"supported backends: {supported}"
        )
    return backend_spec


def cuda_flashinfer_bf16_gemm_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    pdl: bool,
    vllm_backend: str,
) -> torch.Tensor:
    backend_spec = _get_flashinfer_bf16_backend(vllm_backend)
    if not backend_spec.can_implement(x, weight, bias):
        return torch.nn.functional.linear(x, weight, bias)

    k = x.shape[-1]
    n = weight.shape[0]
    x_2d = x.view(-1, k)
    out_2d = flashinfer_bf16_mm(
        x_2d,
        weight.t(),
        bias,
        pdl,
        backend_spec.flashinfer_backend,
    )
    return out_2d.view(*x.shape[:-1], n)


def cuda_flashinfer_bf16_gemm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    pdl: bool,
    vllm_backend: str,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def cuda_flashinfer_bf16_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    vllm_backend: str,
    pdl: bool,
) -> torch.Tensor:
    return _cuda_flashinfer_bf16_gemm_op(
        x,
        weight,
        bias,
        pdl,
        vllm_backend,
    )


direct_register_custom_op(
    op_name="cuda_flashinfer_bf16_gemm",
    op_func=cuda_flashinfer_bf16_gemm_impl,
    fake_impl=cuda_flashinfer_bf16_gemm_fake,
)
_cuda_flashinfer_bf16_gemm_op = eager_bypass_custom_op(
    "cuda_flashinfer_bf16_gemm", cuda_flashinfer_bf16_gemm_impl
)


def use_aiter_triton_gemm(n, m, k, dtype):
    from vllm.platforms.rocm import on_gfx1250

    if (
        not rocm_aiter_ops.is_triton_gemm_enabled()
        # MI300's - fp8nuz=True
        or current_platform.is_fp8_fnuz()
        or dtype not in [torch.float16, torch.bfloat16]
    ):
        return False

    if on_gfx1250():
        return True

    # use hipblaslt for the larger GEMMs
    if n > 2048 and m > 512:
        return False
    return (
        (m == 5120 and k == 2880)
        or (m == 2880 and k == 4096)
        or (m == 128 and k == 2880)
        or (m == 640 and k == 2880)
        or (m == 2880 and k == 512)
    )


def wvsplitkrc_dispatch(n: int, k: int, m: int, cu_count: int) -> tuple[int, bool]:
    """Pick the K-shard split for wvSplitKrc and say whether the shape fits.

    Mirrors wvSplitKrc() in csrc/rocm/skinny_gemms_wvsplitkrc.cu, which is also
    where the shard cap is explained. Both must pick the same chunkk or the
    workspace check here bounds the wrong k_rnd.

    Returns:
        The CHUNKK the kernel will dispatch with, and whether the CU budget and
        split-K workspace admit the shape at all.

    """
    # Next ^2 of n
    N_p2 = 1 << (n - 1).bit_length()
    # How many of 4 waves in a group can work on same 16 Ms at same time?
    # This reduces the Ms each group works on, i.e. increasing the CUs needed.
    GrpsShrB = min(N_p2 // 16, 4)
    # With 64 Ms per CU (each of 4 SIMDs working on a 16x16 tile), and each
    # working on a 512-shard of K, how many CUs would we need?
    CuNeeded = ((m + 64 - 1) // 64) * ((k + 512 - 1) // 512) * GrpsShrB

    CHUNKK2_MAX_SHARDS = 11
    shards_chunkk2 = (k + 256 - 1) // 256  # 256-wide shards
    chunkk = (
        2
        if (
            N_p2 != 16
            and CuNeeded * 2 <= cu_count
            and shards_chunkk2 <= CHUNKK2_MAX_SHARDS
        )
        else 1
    )

    # Deterministic reduction stores one fp32 partial per (M, N, k-shard); all
    # of them must fit the split-K workspace.
    k_rnd = (k + 512 // chunkk - 1) // (512 // chunkk)
    fits = N_p2 * m * k_rnd <= 128 * 1024 * 12 and CuNeeded <= cu_count
    return chunkk, fits


_GFX906_SKINNY8_LIB = os.environ.get("VLLM_GFX906_SKINNY8_LIB", "")
_GFX906_SKINNY8_VARIANT = int(os.environ.get("VLLM_GFX906_SKINNY8_VARIANT", "20"))


@functools.cache
def _gfx906_skinny8_available() -> bool:
    """Load the M<=8 skinny fp16 GEMM library (VLLM_GFX906_SKINNY8_LIB).

    Ported from 0c33/mi50-vllm-lab (Apache-2.0),
    https://github.com/0c33/mi50-vllm-lab; sources in tools/gfx906_skinny/.
    """
    if not _GFX906_SKINNY8_LIB:
        return False
    try:
        torch.ops.load_library(_GFX906_SKINNY8_LIB)
    except Exception as e:  # noqa: BLE001
        logger.warning("gfx906 skinny8 GEMM library failed to load: %s", e)
        return False
    logger.info_once("gfx906 skinny8 GEMM enabled (%s)", _GFX906_SKINNY8_LIB)
    return True


def _gfx906_skinny8(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """M=2..8 fp16 GEMM that streams W once and stages X in LDS.

    Spec-decode verify/draft shapes (M = k+1 rows) otherwise re-read X per
    weight row. M=2 is the floor: at M=1 the existing dispatch is as fast or
    faster on every shape measured (tools/gfx906_skinny/bench_skinny.py).
    """
    n = x.numel() // x.size(-1)
    m, k = weight.shape
    if not (
        2 <= n <= 8
        and m >= 1024
        and k % 512 == 0
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and weight.is_contiguous()
        and _gfx906_skinny8_available()
    ):
        return None
    x_view = x.reshape(-1, k).contiguous()
    out = torch.ops.gfx906_skinny.gemm(x_view, weight, _GFX906_SKINNY8_VARIANT)
    return out.reshape(*x.shape[:-1], m)

# On gfx11 a weight row stride that is a multiple of 2048 B makes the multi-row global
# loads of a GEMM collide on the L2/MALL channel hash. Offsetting the stride by one
# 128 B cache line dodges the collision and keeps each row cache-line aligned.
def cache_aliasing_pad_elems(k: int, element_size: int) -> int:
    """Row-stride pad, in elements, that stops an `[n, k]` weight aliasing on gfx11,
    or 0 when the stride does not alias.

    Args:
        k: Number of elements per weight row.
        element_size: Size of one element in bytes.

    Returns:
        The number of elements to add to the row stride.

    """
    if (k * element_size) % 2048 != 0:
        return 0
    return 128 // element_size


def maybe_pad_weight_avoid_cache_aliasing(weight: torch.Tensor) -> torch.Tensor:
    """Offset a dense weight's row stride so it stops aliasing.

    Returns a view with the original shape whose row stride is one cache line
    wider, or `weight` unchanged when the pad does not apply.
    """
    from vllm.platforms.rocm import on_gfx11

    if not (current_platform.is_rocm() and on_gfx11()):
        return weight
    if weight.dim() != 2 or not weight.is_contiguous():
        return weight
    pad = cache_aliasing_pad_elems(weight.shape[1], weight.element_size())
    if pad == 0:
        return weight
    return torch.nn.functional.pad(weight, (0, pad))[..., :-pad]


_skinny_guard_warned: set[tuple[tuple[int, ...], int]] = set()

# Cap used when the L3 size cannot be read: the MI355X value, the part
# this guard was measured on (see envs.py for the cap).
_SKINNY_GEMM_FALLBACK_WEIGHT_BYTES = 256 * 1024 * 1024


def _amd_l3_cache_bytes(cache_info: list | None = None) -> int | None:
    """The GPU's L3 (memory-side) cache size in bytes.

    Returns 0 when the hardware has no level-3 data cache, and None when
    the cache information cannot be read.

    The skinny-GEMM weight cap tracks this cache: past it a weight cannot
    stay resident, and the skinny kernel's cost at n activation rows (~n
    weight passes) pays HBM round trips instead. The device-properties
    API exposes only the far smaller L2 (4 MiB on gfx950), so query the
    L3 through AMD's amdsmi library: 256 MiB on MI355X, 128 MiB on
    MI300X-class parts. `cache_info` (an amdsmi cache list) lets tests
    drive the parse; the default queries the library.
    """
    if cache_info is None:
        try:
            import amdsmi

            amdsmi.amdsmi_init()
            try:
                handles = amdsmi.amdsmi_get_processor_handles()
                cache_info = amdsmi.amdsmi_get_gpu_cache_info(handles[0])["cache"]
            finally:
                amdsmi.amdsmi_shut_down()
        except Exception:  # noqa: BLE001 -- optional lib, any failure -> fallback
            return None
    for cache in cache_info:
        if cache.get("cache_level") == 3 and "DATA_CACHE" in cache.get(
            "cache_properties", []
        ):
            return cache["cache_size"] * 1024  # amdsmi reports KB
    return 0


@functools.lru_cache(maxsize=1)
def _skinny_gemm_max_weight_bytes() -> int | None:
    """Effective skinny-GEMM weight cap in bytes, evaluated once.

    VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES > 0 overrides; 0 (the default)
    derives the cap from the hardware L3 (memory-side) cache size,
    falling back to _SKINNY_GEMM_FALLBACK_WEIGHT_BYTES where that cannot
    be read. Hardware without a memory-side cache has no cache-derived
    cap. lmhead_skinny_guard_permits runs per decode step, so this is
    computed on the first call only (env access in hot paths: #17067).
    Tests that change the env var or mock the hardware read must call
    cache_clear().
    """
    env_bytes = envs.VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES
    if env_bytes > 0:
        return env_bytes
    cache_bytes = _amd_l3_cache_bytes()
    if cache_bytes == 0:
        return None
    return cache_bytes or _SKINNY_GEMM_FALLBACK_WEIGHT_BYTES


def lmhead_skinny_guard_permits(weight: torch.Tensor, n: int) -> bool:
    """Should this weight still take the wvSplitK skinny path at n?

    wvSplitK_hf_sml's cost at n activation rows scales as ~n passes over
    the weight (MI355X measurements in the PR description), so past the
    last-level (memory-side) cache its effective bandwidth collapses:
    every pass beyond the first is an HBM round trip. Weights above
    VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES (default: the memory-side cache
    size, read from the hardware once at first use, 256 MiB on MI355X;
    see envs.py for what the cap controls and how to tune it) therefore
    skip the skinny path at 1 < n <= 5 and fall through to the generic
    GEMM. Hardware without a memory-side cache has no cache-derived cap.

    n == 1 always keeps wvSplitK: the n=1 kernel variant shows no
    pathology on large weights, and its fall-through would be a numerics
    change with no speed win, so single-row calls stay on the stock path.

    Returns True (keep wvSplitK) when n <= 1, no automatic cap applies, or
    the weight is under the cap; otherwise returns False after emitting a
    census WARNING (once per (shape, n) per process) naming the redirected
    site.
    """
    if n <= 1:
        return True
    max_bytes = _skinny_gemm_max_weight_bytes()
    if max_bytes is None or weight.nbytes <= max_bytes:
        return True
    key = (tuple(weight.shape), n)
    if key not in _skinny_guard_warned:
        _skinny_guard_warned.add(key)
        logger.warning(
            "lm_head skinny-GEMM guard engaged: weight %s (%d bytes) exceeds "
            "the weight cap %d (VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES, or the "
            "hardware memory-side cache size when unset) at n=%d; skipping "
            "wvSplitK for the generic GEMM fall-through",
            tuple(weight.shape),
            weight.nbytes,
            max_bytes,
            n,
        )
    return False


def rocm_unquantized_gemm_impl(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    if envs.VLLM_BATCH_INVARIANT:
        from vllm.model_executor.determinism.batch_invariant import (
            linear_batch_invariant,
        )

        return linear_batch_invariant(x, weight, bias)

    from vllm.platforms.rocm import (
        on_gfx1x,
        on_gfx9,
        on_gfx906,
        on_gfx950,
        on_gfx1250,
        on_rdna4,
    )

    n = x.numel() // x.size(-1)
    m = weight.shape[0]
    k = weight.shape[1]

    if on_gfx906() and bias is None:
        out = _gfx906_skinny8(x, weight)
        if out is not None:
            return out
        # Skinny-M fp16 GEMM (ported from DodoidOfficial/project-906, MIT):
        # weight-stream-bound kernel for small M; beats the triton_matmul leg
        # on the big-N decode projections. Default on, matching the reference
        # fork; VLLM_GFX906_SKINNY_FP16=0 restores the previous dispatch.
        if (
            os.environ.get("VLLM_GFX906_SKINNY_FP16", "1")[:1] == "1"
            and x.dtype == torch.float16
            and weight.dtype == torch.float16
            and weight.is_contiguous()
            and 1 <= n <= 9
            and k % 8 == 0
            and (k >= 16384 or (n >= 2 and m >= 32768) or (n >= 8 and m >= 4096))
            and hasattr(torch.ops, "_rocm_C")
            and hasattr(torch.ops._rocm_C, "fp16_gemm_skinny_gfx906")
        ):
            x_2d = x.reshape(n, k)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            return torch.ops._rocm_C.fp16_gemm_skinny_gfx906(
                x_2d, weight, None
            ).reshape(*x.shape[:-1], m)

    cu_count = 0
    if not on_gfx906():
        cu_count = num_compute_units()

        _, fits_wvsplitkrc = wvsplitkrc_dispatch(n, k, m, cu_count)

        swmmac_bias_compatible = bias is None or (
            bias.dtype == x.dtype
            and (
                (bias.dim() == 1 and bias.shape[0] in (1, m))
                or (
                    bias.dim() == 2
                    and bias.shape[0] in (1, n)
                    and bias.shape[1] in (1, m)
                )
            )
        )

        skinny_operands_compatible = weight.is_contiguous() and (
            bias is None or bias.is_contiguous()
        )

        use_skinny_reduce_counting = (
            envs.VLLM_ROCM_USE_SKINNY_GEMM
            and on_gfx950()
            and x.dtype in [torch.float16, torch.bfloat16]
            and x.dim() == 2
            and (
                10 <= n <= 128
                and k % 8 == 0
                and k > 512
                and m % 16 == 0
                and fits_wvsplitkrc
                and skinny_operands_compatible
            )
        )

        if use_skinny_reduce_counting:
            x_view = x.reshape(-1, x.size(-1)).contiguous()
            return ops.wvSplitKrc(x_view, weight, cu_count, bias)

        # gfx1250's aiter gemm_a16w16 uses the gluon backend, which requires
        # K % 256 == 0 (it walks K with fixed-size descriptors and won't pad a
        # partial last tile). Some whitelisted shapes have K=2880 (e.g. gpt-oss-120b
        # hidden), so skip aiter there and fall back to the torch GEMM path below.
        if use_aiter_triton_gemm(n, m, k, x.dtype) and not (on_gfx1250() and k % 256 != 0):
            from aiter.ops.triton.gemm_a16w16 import gemm_a16w16

            return gemm_a16w16(x, weight, bias)

        use_skinny_n5to8 = (
            envs.VLLM_ROCM_USE_SKINNY_GEMM
            and on_rdna4()
            and x.dtype in [torch.float16, torch.bfloat16]
            and x.dtype == weight.dtype
            and x.dim() == 2
            and 5 <= n <= 8
            and k % 32 == 0
            and skinny_operands_compatible
            and swmmac_bias_compatible
        )

        if use_skinny_n5to8:
            x_view = x.reshape(-1, x.size(-1)).contiguous()
            out = ops.swmmac_gemm(x_view, weight, m, cu_count, bias)
            return out.reshape(*x.shape[:-1], out.shape[-1])

    use_skinny = (
        envs.VLLM_ROCM_USE_SKINNY_GEMM
        and (on_gfx9() or on_gfx1x() or on_gfx906())
        and x.dtype in [torch.float16, torch.bfloat16]
        and k % 8 == 0
        and (weight.is_contiguous() and (bias is None or bias.is_contiguous()))
    )

    if use_skinny:
        # The skinny kernels assume contiguous K elements. A shape-preserving
        # reshape can retain a transposed activation's non-contiguous strides.
        x_view = x.reshape(-1, x.size(-1)).contiguous()
        # wvSplitK targets CDNA/RDNA matrix cores and is not supported on
        # gfx906 (GCN5/Vega20); exclude it here so small batches fall through
        # to the Triton skinny-GEMM path below, matching the pre-main behavior.
        if m > 8 and 0 < n <= 5 and not on_gfx906():
            cu_count = num_compute_units()
            out = ops.wvSplitK(weight, x_view, cu_count, bias)
            return out.reshape(*x.shape[:-1], weight.shape[0])
        elif (
            (m % 4 == 0 or m < 4)
            and n == 1
            and bias is None
            and (k <= 8192 or (on_gfx906() and k in (10240, 17408)))
        ):
            if k <= 8192:
                out = _llmm1_tiny_m(weight, x_view)
            else:
                out = _gfx906_gemv_long_k(weight, x_view)
            if out is not None:
                return out.reshape(*x.shape[:-1], weight.shape[0])
            return triton_matmul(x_view, weight)

    x_view = x.reshape(-1, x.size(-1))
    # Prefer skinny GEMV kernel
    if (
        (m % 4 == 0 or m < 4)
        and n == 1
        and bias is None
        and (k <= 8192 or (on_gfx906() and k in (10240, 17408)))
    ):
        # fp32 single-token GEMV (e.g. force_fp32_compute router gates):
        # hipBLAS sgemv is ~15x faster than the fp32 triton/sgemm skinny
        # paths on gfx906 (8 vs 118-142 us at the [128, 2688] gate shape);
        # the fp16 GEMV family rejects fp32 operands.
        if x_view.dtype == torch.float32:
            return torch.mv(weight, x_view[0]).reshape(
                *x.shape[:-1], weight.shape[0]
            )
        if k <= 8192:
            out = _llmm1_tiny_m(weight, x_view)
        else:
            out = _gfx906_gemv_long_k(weight, x_view)
        if out is not None:
            return out.reshape(*x.shape[:-1], weight.shape[0])
        return triton_matmul(
            x if x.is_contiguous() else x.contiguous(), weight
        )
    elif m > 8 and 0 < n <= 4 and (on_gfx9() or on_gfx1x()):
        out = ops.wvSplitK(weight, x_view, cu_count, bias)  # matrix cores not supported by gfx906 so excluded here
        return out.reshape(*x.shape[:-1], weight.shape[0])
    # low batch size on gfx906: triton_matmul and the M<=4 GEMV leg have only
    # been measured there. Other ROCm targets keep upstream's contract (wvSplitK
    # for n <= 5 above, torch's hipBLAS otherwise) - see issue #94.
    elif on_gfx906() and n <= 16 and bias is None:
        # M=2..4 (spec decode draft steps): GEMV-family skinny kernel
        out = _gfx906_spec_gemv_m4(weight, x_view)
        if out is not None:
            return out.reshape(*x.shape[:-1], weight.shape[0])
        # gfx906 / MI50:
        # For Qwen3.6 TP=8 MLP down projection, the shape is typically:
        #   x:      [n, 2176]
        #   weight: [5120, 2176]
        #   out:    [n, 5120]
        #
        # Focused benchmark showed torch/hipBLAS is faster than this Triton
        # skinny GEMM for m=5120 and k in roughly 2048..2304, for n=2..16.
        #
        # But for k >= 2560, Triton becomes much faster again, so do not
        # disable Triton for all m=5120 row projections.
        if on_gfx906() and n > 1 and m == 5120 and 2048 <= k <= 2304:
            return torch.nn.functional.linear(x, weight, bias)

        return triton_matmul(x if x.is_contiguous() else x.contiguous(), weight)

    # AITER's gfx950 FlyDSL A16W16 kernel addresses C with int32 offsets and
    # reads A/B through 4 GiB buffer descriptors (ROCm/aiter#6853).
    aiter_hgemm_unsafe = n * m >= 1 << 31 or max(n, m) * k * x.element_size() >= 1 << 32
    if rocm_aiter_ops.is_tgemm_enabled() and not aiter_hgemm_unsafe:
        from aiter.tuned_gemm import tgemm

        return tgemm.mm(x, weight, bias)

    # otherwise, use native torch
    return torch.nn.functional.linear(x, weight, bias)
def rocm_unquantized_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def rocm_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    # dispatch_unquantized_gemm() picks this backend for any ROCm build,
    # regardless of the tensor's actual device; the custom op below is only
    # registered for the CUDA/HIP dispatch key, so route CPU tensors (e.g.
    # from unit tests that build layers without moving them to the GPU)
    # through the device-agnostic fallback instead of hard-crashing.
    if not x.is_cuda:
        return default_unquantized_gemm(layer, x, weight, bias)
    return torch.ops.vllm.rocm_unquantized_gemm(x, weight, bias)


direct_register_custom_op(
    op_name="rocm_unquantized_gemm",
    op_func=rocm_unquantized_gemm_impl,
    fake_impl=rocm_unquantized_gemm_fake,
)


def cuda_skinny_unquantized_gemm_impl(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
        row_stride_ok,
        shape_dynamic_skinny_gemm,
    )
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (
        get_skinny_gemm_plan,
    )

    plan = get_skinny_gemm_plan(weight.shape[0], weight.shape[1])
    config = None if plan is None else plan.get(x.shape[0])
    if (
        config is not None
        and x.dtype == torch.bfloat16
        and weight.is_cuda
        and weight.is_contiguous()
        and row_stride_ok(x, config)
    ):
        return shape_dynamic_skinny_gemm(x, weight, config)
    return torch.nn.functional.linear(x, weight)


def cuda_skinny_unquantized_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="cuda_skinny_unquantized_gemm",
    op_func=cuda_skinny_unquantized_gemm_impl,
    fake_impl=cuda_skinny_unquantized_gemm_fake,
)


def maybe_use_skinny_gemm(layer: torch.nn.Module) -> None:
    """Mark `layer` for the skinny GEMM if its weight shape has a plan."""
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (
        get_skinny_gemm_plan,
    )

    weight = layer.weight
    if weight.ndim != 2:
        return

    if (
        not envs.VLLM_BATCH_INVARIANT
        and weight.dtype == torch.bfloat16
        and getattr(layer, "bias", None) is None
        and get_skinny_gemm_plan(*weight.shape) is not None
    ):
        layer.use_skinny_gemm = True


def cuda_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    # The op picks the config from the token count at runtime, so the choice
    # stays out of the compiled graph.
    if (
        bias is None
        and getattr(layer, "use_skinny_gemm", False)
        and x.is_cuda
        and x.dim() == 2
    ):
        return torch.ops.vllm.cuda_skinny_unquantized_gemm(x, weight)
    return torch.nn.functional.linear(x, weight, bias)


@functools.cache
def warmup_rocm_skinny_gemm_workspaces(device: torch.device) -> None:
    """Eagerly allocate wvSplitKrc's per-device split-K workspace pool.

    wvSplitKrc partitions one per-device allocation into `kWvSlots` slots
    (csrc/rocm/skinny_gemms_wvsplitkrc.cu) and hands each stream one on first
    use, so that two streams never share the split-K partials and counters.

    The pool is otherwise created lazily on the first qualifying GEMM
    (csrc/rocm/skinny_gemms_wvsplitkrc.cu), which can be the first real request — after
    the KV cache backing buffer exists. If it landed in that segment's rounding
    tail, it would pin the entire segment at engine shutdown; it could also land
    inside a cudagraph capture, where it would be taken from the graph's private
    pool and its zero-fill would become a replayed graph node.
    """
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    try:
        x = torch.zeros(16, 1024, dtype=torch.bfloat16, device=device)
        weight = torch.zeros(32, 1024, dtype=torch.bfloat16, device=device)
        ops.wvSplitKrc(x, weight, num_compute_units())
    except Exception:
        logger.debug("wvSplitKrc workspace warmup failed", exc_info=True)


# Above this weight size, oneDNN's onednn_mm consistently matches or beats
# the SGL AMX kernel once M grows past decode-sized batches, and is within
# noise of it at decode-sized M -- so larger weights default to oneDNN
# rather than SGL. 1 MiB comfortably covers MoE router/gate weights (e.g.
# (2048, 128) .. (2880, 32) bf16/fp16, 180-720 KiB) while staying well below
# any dense qkv/o_proj/gate_up/down/lm_head projection in practice. This
# threshold is derived from bf16/fp16 unquantized dense-GEMM benchmarks only,
# so it does not apply to the int8 scaled_mm path below.
_CPU_SGL_GEMM_MAX_WEIGHT_BYTES = 1 * 1024 * 1024


def check_cpu_sgl_kernel(n: int, k: int, dtype: torch.dtype) -> bool:
    if not torch.cpu._is_amx_tile_supported() or dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.int8,
    ):
        return False
    if dtype == torch.float16 and not torch.cpu._is_amx_fp16_supported():
        # AMX-BF16/INT8 (amx_tile) and AMX-FP16 are separate CPU ISA
        # extensions -- e.g. Sapphire/Emerald Rapids expose the former but
        # not the latter -- and can_use_brgemm<at::Half> (gemm.h) always
        # attempts brgemm for fp16 regardless of M, so this needs its own
        # capability check rather than piggybacking on amx_tile.
        return False
    if dtype == torch.int8:
        # int8_scaled_mm_with_quant requires the packed weight to stay int8
        # (gemm_int8.cpp); convert_weight_packed's N < TILE_N fallback
        # returns a float32 tensor instead (gemm.cpp), which would trip
        # that check, so N must be a full TILE_N tile here.
        return k % 32 == 0 and n % 16 == 0
    if n * k * dtype.itemsize > _CPU_SGL_GEMM_MAX_WEIGHT_BYTES:
        return False
    if n < 16:
        # convert_weight_packed transposes to fp32 instead of VNNI-packing
        # when N < TILE_N (gemm.cpp), and weight_packed_linear detects that
        # (via the packed weight's dtype) and routes to its fp32/brgemm
        # fallback kernel -- no N/K alignment required in that regime.
        return True
    return k % 32 == 0 and n % 16 == 0


def dispatch_cpu_unquantized_gemm(
    layer: torch.nn.Module,
    remove_weight: bool,
) -> None:
    # skip for missing layers
    if layer.weight.is_meta:
        layer.cpu_linear = torch.nn.functional.linear
        return

    # Skip CPU GEMM dispatch for non-2D weights (e.g. MoE 3D expert weights).
    # These layers are handled by their own specialized methods.
    if layer.weight.ndim != 2:
        # This is not a linear layer.
        # For now it should be a causal_conv1d op or MoE 3D expert weights.
        # Causal-conv weights use [dim, 1, width].
        # The C++ causal_conv1d kernels support aarch64 with bf16 and
        # x86 CPUs that use VDPBF16PS (no AMX tiles). So the
        # weight prepack applies to aarch64 with bf16 and any AVX-512BF16 CPU,
        # not just AMX (e.g. AMD Zen5/Turin).
        is_causal_conv1d_weight = (
            layer.weight.ndim == 3
            and layer.weight.size(1) == 1
            and layer.weight.size(2) == 4
            and layer.weight.dtype == torch.bfloat16
        )
        is_arm_bf16 = (
            current_platform.get_cpu_architecture() == CpuArchEnum.ARM
            and torch.cpu.get_capabilities().get("bf16", False)
        )
        if (
            (is_arm_bf16 or torch.cpu._is_avx512_bf16_supported())
            and is_causal_conv1d_weight
            and hasattr(cpu_ops, "causal_conv1d_weight_pack")
        ):
            # prepack conv weight
            unpacked = (
                layer.weight.view(
                    layer.weight.size(0),
                    layer.weight.size(2),
                )
                .contiguous()
                .clone()
            )
            # Stash the un-packed (dim, width) weight so the speculative-decode
            # and unsupported-layout fallbacks can still use ordinary weights.
            layer._cpu_unpacked_conv_weight = unpacked
            layer.weight.data = cpu_ops.causal_conv1d_weight_pack(unpacked)
        return

    N, K = layer.weight.size()
    dtype = layer.weight.dtype

    # Zen CPU path: zentorch_linear_unary with optional eager weight prepacking.
    if current_platform.is_zen_cpu() and hasattr(
        torch.ops.zentorch, "zentorch_linear_unary"
    ):
        zen_weight = layer.weight.detach()
        is_prepacked = False

        if envs.VLLM_ZENTORCH_WEIGHT_PREPACK and hasattr(
            torch.ops.zentorch, "zentorch_weight_prepack_for_linear"
        ):
            zen_weight = torch.ops.zentorch.zentorch_weight_prepack_for_linear(
                zen_weight
            )
            is_prepacked = True

        layer.cpu_linear = lambda x, weight, bias, _p=is_prepacked: (
            torch.ops.zentorch.zentorch_linear_unary(
                x, zen_weight, bias, is_weight_prepacked=_p
            )
        )
        if remove_weight:
            layer.weight = torch.nn.Parameter(
                torch.empty(0, dtype=dtype, device=layer.weight.device),
                requires_grad=False,
            )
        logger.debug_once(
            "CPU unquantized GEMM dispatch: using zentorch_linear_unary (prepacked=%s)",
            is_prepacked,
        )
        return

    # Small weights (e.g. MoE router/gate projections, where N is the expert
    # count rather than a hidden-size-scaled dimension) never reach oneDNN's
    # compute-bound regime, no matter how large the batch gets: SGL's lower
    # per-call dispatch overhead wins consistently across the full measured
    # M range. Larger dense projections (qkv/o_proj/gate_up/down/lm_head)
    # cross over to favoring oneDNN once batch size grows past decode-sized
    # M, so they keep using oneDNN below.
    if check_cpu_sgl_kernel(N, K, dtype):
        # For small size GEMM, packed_weight might be float32
        packed_weight = torch.ops._C.convert_weight_packed(layer.weight)
        if getattr(layer, "bias", None) is not None:
            layer.bias.data = layer.bias.to(torch.float32)
        layer.cpu_linear = lambda x, weight, bias: cpu_ops.weight_packed_linear_cpu(
            x,
            packed_weight,
            N,
            bias,
        )
        if remove_weight:
            layer.weight = torch.nn.Parameter(
                torch.empty(0, dtype=dtype, device=layer.weight.device),
                requires_grad=False,
            )
        logger.debug_once(
            "CPU unquantized GEMM dispatch: using sgl-kernel weight_packed_linear"
        )
        return

    if (
        cpu_ops._supports_onednn
        and current_platform.get_cpu_architecture() != CpuArchEnum.POWERPC
    ):
        try:
            origin_weight = layer.weight
            handler = cpu_ops.create_onednn_mm(origin_weight.t(), 32)
            layer.cpu_linear = lambda x, weight, bias: cpu_ops.onednn_mm(
                handler, x, bias
            )
            if remove_weight:
                layer.weight = torch.nn.Parameter(
                    torch.empty(0, dtype=dtype, device=layer.weight.device),
                    requires_grad=False,
                )
            logger.debug_once("CPU unquantized GEMM dispatch: using oneDNN onednn_mm")
            return
        except RuntimeError as e:
            logger.warning_once(
                "Failed to create oneDNN linear, fallback to torch linear."
                f" Exception: {e}"
            )

    # fallback case
    layer.cpu_linear = lambda x, weight, bias: torch.nn.functional.linear(
        x, weight, bias
    )
    logger.debug_once(
        "CPU unquantized GEMM dispatch: using torch.nn.functional.linear (fallback)"
    )


def cpu_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
):
    return layer.cpu_linear(x, weight, bias)


def dispatch_unquantized_gemm(
    linear_backend: str = "auto",
) -> Callable[..., torch.Tensor]:
    if current_platform.is_rocm():
        return rocm_unquantized_gemm
    elif current_platform.is_cpu():
        return cpu_unquantized_gemm
    elif not current_platform.is_cuda():
        return default_unquantized_gemm

    backend_spec = _FLASHINFER_BF16_BACKENDS.get(linear_backend)
    if backend_spec is None:
        return cuda_unquantized_gemm

    if not backend_spec.is_supported():
        logger.warning_once(
            "--linear-backend=%s requested FlashInfer mm_bf16 backend %r, "
            "but it is unavailable on the current hardware or environment; "
            "using automatic selection for unquantized linear layers.",
            linear_backend,
            backend_spec.flashinfer_backend,
        )
        return cuda_unquantized_gemm

    logger.info_once(
        "Using FlashInfer %s for eligible unquantized BF16 GEMMs.",
        backend_spec.flashinfer_backend,
    )
    return functools.partial(
        cuda_flashinfer_bf16_gemm,
        vllm_backend=linear_backend,
        pdl=current_platform.is_arch_support_pdl(),
    )
