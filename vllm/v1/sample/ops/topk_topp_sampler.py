# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.config.model import PROCESSED_LOGPROBS_MODES, LogprobsMode
from vllm.logger import init_logger
from vllm.platforms import CpuArchEnum, current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import HAS_TRITON
from vllm.utils.flashinfer import has_flashinfer

if HAS_TRITON:
    from vllm.v1.sample.ops import topk_topp_triton

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def register_top_k_top_p_warmups() -> None:
    """Register every native accelerator sampling kernel used at runtime."""
    if HAS_TRITON:
        topk_topp_triton.register_warmups()


def maybe_reserve_topk_topp_workspace(
    vllm_config: "VllmConfig", device: torch.device, vocab_size: int
) -> None:
    """Spec-decode verification filters 1 + K rows per request, more than the dummy
    sampler run does, so allocate the Triton filter's workspace for them while
    memory profiling counts it."""
    if not HAS_TRITON:
        return
    if not topk_topp_triton.is_supported(vocab_size):
        return
    spec = vllm_config.speculative_config
    if spec is None:
        return
    scheduler = vllm_config.scheduler_config
    rows_per_req = 1 + spec.num_speculative_tokens
    rows = min(scheduler.max_num_batched_tokens, scheduler.max_num_seqs * rows_per_req)
    topk_topp_triton.reserve_workspace(device, rows, vocab_size)


def _flashinfer_jit_unsupported_reason(capability: DeviceCapability) -> str | None:
    """Return why FlashInfer JIT codegen cannot target the current GPU, or
    None if it can.

    FlashInfer swallows arch-detection errors when building its compilation
    context (e.g. SM 12.x with a CUDA toolkit older than 12.9), leaving an
    empty target-arch set that makes every JIT spec fail with a misleading
    "requires sm75 or higher" error at first use — killing the engine during
    startup profiling (https://github.com/vllm-project/vllm/issues/42393).
    """
    try:
        from flashinfer.jit.core import check_cuda_arch
    except ImportError:
        return None
    try:
        check_cuda_arch()
        return None
    except RuntimeError as e:
        reason = str(e)
    try:
        # Re-derive the real error that FlashInfer swallowed during arch
        # detection, e.g. "SM 12.x requires CUDA >= 12.9".
        from flashinfer.compilation_context import CompilationContext

        CompilationContext._normalize_cuda_arch(capability.major, capability.minor)
    except RuntimeError as e:
        reason = str(e)
    except Exception:
        # FlashInfer internals changed; keep the original error message.
        pass
    return reason


def flashinfer_sampler_supported() -> bool:
    """Decide whether FlashInfer's top-p/top-k sampler can be used.

    Returns False (with appropriate logging) when `VLLM_USE_FLASHINFER_SAMPLER`
    is 0, when the platform isn't CUDA, when the GPU's compute capability is
    unsupported, when the GPU has 16 or fewer SMs, or when FlashInfer cannot
    JIT-compile for the current GPU/CUDA toolchain. Raises `RuntimeError` if
    the user explicitly opted in via the env var but FlashInfer is unavailable.

    Assumes flashinfer is installed, as guaranteed by `requirements/cuda.txt`;
    otherwise importing the FlashInfer backend below raises `ImportError`.

    Note: callers must additionally ensure `logprobs_mode` doesn't require
    post-top-k/top-p logits/logprobs for any request whose logprobs will be
    returned in this step, since FlashInfer doesn't expose those.
    """
    if not current_platform.is_cuda():
        return False
    if not envs.VLLM_USE_FLASHINFER_SAMPLER:
        logger.info_once(
            "FlashInfer top-p/top-k sampling disabled via "
            "VLLM_USE_FLASHINFER_SAMPLER=0."
        )
        return False
    from vllm.v1.attention.backends.flashinfer import FlashInferBackend

    capability = current_platform.get_device_capability()
    assert capability is not None
    unsupported_reason: str | None = None
    if not has_flashinfer():
        unsupported_reason = "FlashInfer kernels are disabled"
    elif not FlashInferBackend.supports_compute_capability(capability):
        unsupported_reason = (
            f"unsupported compute capability {capability.as_version_str()}"
        )
    elif (
        num_sms := current_platform.num_compute_units(
            torch.accelerator.current_device_index()
        )
    ) <= 16:
        # FlashInfer 0.7+ rejects multi-CTA top-k masking on <=16 SMs because
        # its cross-CTA software barrier cannot guarantee forward progress.
        unsupported_reason = (
            f"top-k masking requires more than 16 SMs; device has {num_sms}"
        )
    else:
        unsupported_reason = _flashinfer_jit_unsupported_reason(capability)

    if unsupported_reason is None:
        logger.info_once("Using FlashInfer for top-p & top-k sampling.", scope="global")
        return True
    if envs.is_set("VLLM_USE_FLASHINFER_SAMPLER"):
        raise RuntimeError(
            f"FlashInfer top-p/top-k sampling unavailable: {unsupported_reason}. "
            "Unset VLLM_USE_FLASHINFER_SAMPLER=1."
        )
    logger.warning_once(
        "FlashInfer top-p/top-k sampling unavailable: %s; falling back. "
        "Set VLLM_USE_FLASHINFER_SAMPLER=0 to silence.",
        unsupported_reason,
    )
    return False


def xpu_sampler_supported() -> bool:
    """Decide whether the fused XPU top-k/top-p sampler kernel can be used.

    Returns False (with appropriate logging) when the platform isn't XPU, when
    `VLLM_XPU_USE_SAMPLER_KERNEL` is 0.

    Note: callers must additionally ensure no request needs a per-request seed
    or greedy sampling, since the kernel draws from the device's default
    generator and always samples randomly.
    """
    if not current_platform.is_xpu():
        return False
    if not envs.VLLM_XPU_USE_SAMPLER_KERNEL:
        logger.info_once(
            "Fused XPU top-p/top-k sampling disabled via VLLM_XPU_USE_SAMPLER_KERNEL=0."
        )
        return False

    logger.info_once("Using the fused XPU kernel for top-p & top-k sampling.")
    return True


def xpu_sample(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    logprobs_mode: LogprobsMode = "raw_logprobs",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sample from the logits using the fused XPU top-k/top-p kernel.

    Statistically equivalent to top-k/top-p filtering followed by weighted random
    sampling, but avoids sorting the vocab and never materializes the probability
    tensor. The noise comes from the
    device's default generator, so per-request generators aren't supported.

    Returns the sampled token ids and, for processed logprobs modes, the
    post-top-k/top-p logits (or logprobs); otherwise None.
    """
    logits = logits.to(dtype=torch.float32).contiguous()
    sampled = torch.empty(logits.shape[0], dtype=torch.int64, device=logits.device)
    logits_to_return = (
        torch.empty_like(logits) if logprobs_mode in PROCESSED_LOGPROBS_MODES else None
    )

    generator = torch.xpu.default_generators[logits.device.index]
    state = generator.get_state()
    seed, offset = state.view(torch.int64).tolist()
    seeds = torch.tensor([seed, offset], dtype=torch.int64, device="cpu")
    # The XPU kernel expects k as int64 (Long), but the input batch
    # stores top_k as int32. Cast here to avoid dtype mismatch.
    if k is not None:
        k = k.to(torch.int64)
    torch.ops.vllm.xpu_topk_topp_sampler(
        sampled, logits_to_return, logits, k, p, logprobs_mode, seeds
    )
    # The custom XPU sampler kernel consumes RNG values internally, so advance
    # the default generator's offset to keep future draws deterministic.
    # pytorch: offset must be multiple of 4
    offset = (offset + logits.numel() + 3) // 4 * 4
    state.view(torch.int64)[1] = offset
    generator.set_state(state)
    return sampled, logits_to_return


def apply_top_k_top_p(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """Apply top-k and/or top-p masking to logits."""
    if p is None and k is None:
        return logits

    # SYV-4 (gfx906): small-batch top-k/top-p without the full-vocab sort.
    # Technique ported from syv-ai/qwen38-27b-rtx3090 (docs/optimizations.md,
    # fetched 2026-09-02; see docs/gfx906/RECON-syv-qwen38-27b-rtx3090.md
    # SYV-4); implementation is ours for the gfx906 ROCm path. The pytorch
    # path below sorts all ~248k logits per row (~0.35 ms at B=1); when every
    # row's k is small and host-known, torch.topk(k) + a threshold mask is
    # O(V log k) and bit-equivalent modulo fp rounding.
    if (
        _sort_free_small_k_enabled()
        and _can_use_sort_free_small_k(logits, k)
    ):
        return apply_top_k_top_p_sort_free(logits, k, p)

    # Triton last among the fast paths: with HAS_TRITON true this return used to
    # sit above the SYV-4 branch, so the sort-free path was unreachable on this
    # stack (HAS_TRITON is always True here) and every small-batch top-k paid a
    # full-vocab sort. Ordering taken from KIntegrated/vllm-gfx906-mobydick#41
    # (phoenixclyde, "let SYV-4 win over the triton sampler").
    if HAS_TRITON and topk_topp_triton.is_supported(logits.shape[-1]):
        return topk_topp_triton.apply_top_k_top_p_triton(logits, k, p)

    if current_platform.is_cpu() and current_platform.get_cpu_architecture() in (
        CpuArchEnum.X86,
        CpuArchEnum.ARM,
        CpuArchEnum.POWERPC,
        CpuArchEnum.S390X,
    ):
        return apply_top_k_top_p_cpu(logits, k, p)

    is_cpu = current_platform.is_cpu()
    return apply_top_k_top_p_pytorch(logits, k, p, allow_cpu_sync=is_cpu)


def _sort_free_small_k_enabled() -> bool:
    """Opt-out for the SYV-4 sort-free small-k path (default ON)."""
    return os.environ.get("VLLM_GFX906_SORT_FREE_SMALL_K", "1") == "1"


def _can_use_sort_free_small_k(
    logits: torch.Tensor, k: torch.Tensor | None
) -> bool:
    """Preconditions for the sort-free path.

    ``k`` is the per-row top-k from the input batch (GPU int32); rows whose
    request does not use top-k are padded with ``vocab_size`` by
    ``gpu_input_batch``. Such full-vocab rows cannot be handled here (top-p
    over the whole vocabulary needs the sort), so any of them forces the
    fallback. The max-k check is one small device reduction + sync — same
    class of sync the reference path already performs.
    """
    if k is None or not k.is_cuda:
        return False
    if logits.shape[0] >= 8:
        return False
    # One device reduction + sync (the reference path performs the same class
    # of sync). gpu_input_batch only ever stores values in [1, vocab_size],
    # so max(k) >= vocab_size iff some row is a disabled/padded full-vocab row.
    kmax = int(k.max())
    return kmax < logits.shape[1] and kmax <= 64


def apply_top_k_top_p_sort_free(
    logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None
) -> torch.Tensor:
    """SYV-4: top-k/top-p without sorting the full vocabulary.

    Technique ported from syv-ai/qwen38-27b-rtx3090 (docs/optimizations.md,
    fetched 2026-09-02; see docs/gfx906/RECON-syv-qwen38-27b-rtx3090.md
    SYV-4); implementation is ours for the gfx906 ROCm path.

    Equivalent to ``apply_top_k_top_p_pytorch`` for batches where every row's
    k is small (<= 64). The reference path sorts all ~248k logits per row
    (~0.35 ms at B=1) and scatters back; here one ``torch.topk(k)`` gives the
    descending candidates, from which both thresholds are derived:

    - top-k: mask everything below the per-row k-th largest value (the
      reference's ascending-sort gather picks the same value up to tie order,
      and tied values are numerically equal);
    - top-p: cumulative softmax mass over the row's own top-k candidates in
      descending order; mask below the crossing value. This mirrors the
      reference exactly — it masks the sub-k-threshold entries first (they
      contribute 0 to the softmax), so its cumsum also runs over the top-k
      survivors only.

    Masked entries contribute exp(-inf) = 0 to the final softmax denominator,
    so renormalized probabilities match the reference up to fp rounding.
    At least one entry always survives (the crossing value itself is kept).

    The logits tensor is updated in-place.
    """
    assert k is not None
    kk = int(k.max())  # <= 64 by precondition; all rows partial here
    vals, _ = logits.topk(kk, dim=1)  # [B, kk], descending per row

    # Per-row top-k threshold: the k-th largest value.
    k_thresh = vals.gather(1, (k - 1).unsqueeze(1)).squeeze(1)  # [B]
    logits.masked_fill_(logits < k_thresh.unsqueeze(1), -float("inf"))

    if p is not None:
        # Per-row top-p over each row's own top-k candidates only. The reference
        # softmaxes the full vocab with non-candidates masked to -inf, so its
        # per-candidate probabilities equal this restricted softmax exactly.
        cand = vals.masked_fill_(
            torch.arange(kk, device=vals.device).unsqueeze(0) >= k.unsqueeze(1),
            -float("inf"),
        )
        probs_desc = cand.softmax(dim=-1)          # [B, kk], descending order
        cum = torch.cumsum(probs_desc, dim=-1)     # cum[j] = mass of top-(j+1)
        # keep_count = smallest n with cum[n-1] >= p  ==  (# of j with cum[j] < p) + 1.
        # `below` is monotone [1..1 0..0] (cum is non-decreasing), so its sum is
        # exactly that count — no argmax/bool op needed (ROCm has no bool kernels).
        below = (cum < p.unsqueeze(1)).to(torch.int32)
        # keep_count = smallest n with cum[n-1] >= p, clamped to this row's own
        # k: (a) at p=1.0 the final cum entry can round just under 1.0, pushing
        # the count to kk+1; (b) when a row's top-k mass cannot reach its target
        # p (e.g. top_k=3 with p=0.95), the reference keeps exactly that row's
        # k candidates — without the per-row clamp the gather would land on a
        # -inf slot and top-p would silently no-op for the row.
        keep_count = torch.clamp(torch.minimum(below.sum(dim=1) + 1, k), min=1)
        p_thresh = vals.gather(1, (keep_count - 1).unsqueeze(1)).squeeze(1)
        logits.masked_fill_(logits < p_thresh.unsqueeze(1), -float("inf"))

    return logits


def apply_top_k_top_p_pytorch(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    allow_cpu_sync: bool = False,
) -> torch.Tensor:
    """Apply top-k and top-p masks to the logits.

    If a top-p is used, this function will sort the logits tensor,
    which can be slow for large batches.

    The logits tensor may be updated in-place.
    """
    if p is None:
        if k is None:
            return logits

        if allow_cpu_sync:
            # Avoid sorting vocab for top-k only case.
            return apply_top_k_only(logits, k)

    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)

    if k is not None:
        # Apply top-k.
        top_k_mask = logits_sort.size(1) - k.to(torch.long)  # shape: B
        # Get all the top_k values.
        top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
        top_k_mask = logits_sort < top_k_mask
        logits_sort.masked_fill_(top_k_mask, -float("inf"))

    if p is not None:
        # Apply top-p.
        probs_sort = logits_sort.softmax(dim=-1)
        probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
        top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
        # at least one
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))

    # Re-sort the probabilities.
    return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def apply_top_k_only(logits: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Apply top-k mask to the logits.

    This implementation doesn't involve sorting the entire vocab.
    Note however that it involves a GPU->CPU sync which can be detrimental for
    async scheduling performance.

    The logits tensor may be updated in-place.
    """
    no_top_k_mask = k == logits.shape[1]
    # Set non-top-k rows to 1 so that we can gather.
    k = k.masked_fill(no_top_k_mask, 1)
    max_top_k = k.max()
    # topk.values tensor has shape [batch_size, max_top_k].
    # Convert top k to 0-based index in range [0, max_top_k).
    k_index = k.sub_(1).unsqueeze(1)
    top_k_mask = logits.topk(max_top_k, dim=1).values.gather(1, k_index.long())
    # Handle non-topk rows.
    top_k_mask.masked_fill_(no_top_k_mask.unsqueeze(1), -float("inf"))
    return logits.masked_fill_(logits < top_k_mask, -float("inf"))


def apply_top_k_top_p_cpu(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """CPU-optimized top-k + top-p. Uses the exact C++ kernel on x86 and C++
    ternary-search kernels elsewhere."""
    from vllm._cpu_ops import cpu_topk_sampling as _cpu_topk_sampling_op
    from vllm._cpu_ops import (
        cpu_topk_topp_exact as _cpu_topk_topp_exact_op,
    )
    from vllm._cpu_ops import (
        cpu_topk_topp_sampling as _cpu_topk_topp_sampling_op,
    )
    from vllm._cpu_ops import cpu_topp_sampling as _cpu_topp_sampling_op

    if p is None and k is None:
        return logits

    if k is not None:
        # k=0 is not valid; callers use k=vocab_size to disable top-k.
        assert (k > 0).all(), (
            "k values must be > 0; use k=vocab_size to disable top-k filtering"
        )
        k = k.to(torch.int32).contiguous()

    if p is not None:
        p = p.float().contiguous()

    if current_platform.get_cpu_architecture() == CpuArchEnum.X86:
        # Masks FP32 logits in place, rows at any stride.
        logits = logits.float()
        _cpu_topk_topp_exact_op(logits, k, p)
        return logits

    if p is None:
        logits = logits.contiguous()
        _cpu_topk_sampling_op(logits, k)
        return logits

    if k is None:
        logits = logits.contiguous()
        _cpu_topp_sampling_op(logits, p)
        return logits

    # Joint k+p path.
    logits = logits.contiguous()
    _cpu_topk_topp_sampling_op(logits, k, p)
    return logits


def flashinfer_sample(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    generators: dict[int, torch.Generator] = {},  # noqa
) -> torch.Tensor:
    """Sample from the logits using FlashInfer.

    Statistically, this function is equivalent to top-k/top-p filtering followed by
    weighted random sampling. However, this function is faster because it avoids
    sorting the logits tensor via rejection sampling.
    """
    import flashinfer

    assert not (k is None and p is None)
    if k is None:
        # Top-p only.
        probs = logits.softmax(dim=-1, dtype=torch.float32)
        next_token_ids = flashinfer.sampling.top_p_sampling_from_probs(
            probs, p, deterministic=True
        )
    elif p is None:
        # Top-k only.
        probs = logits.softmax(dim=-1, dtype=torch.float32)
        next_token_ids = flashinfer.sampling.top_k_sampling_from_probs(
            probs, k, deterministic=True
        )
    else:
        # Both top-k and top-p.
        next_token_ids = flashinfer.sampling.top_k_top_p_sampling_from_logits(
            logits, k, p, deterministic=True
        )

    return next_token_ids.view(-1)
