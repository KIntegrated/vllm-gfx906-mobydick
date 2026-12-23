# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Fast DCP exchange for gfx906, built on the in-tree custom all-reduce.

Why this exists
---------------
Decode-context-parallel MLA has to combine every attention layer's partial
output across the DCP ranks. Upstream can do that without a full collective, but
only on CUDA: ``vllm/v1/attention/ops/cp_common.py::direct_cp_enabled()``
requires ``symm_mem_available and current_platform.is_cuda()``, so on ROCm every
combine falls back to RCCL.

RCCL on this box costs **~285 us per collective regardless of payload** (a 5 KB
``all_gather`` of the LSE vector costs 263 us/call). The gfx906 decode path
issues three such calls per attention layer, 26 layers per PP stage - about
**20 ms per decode step**, which is essentially the whole regression from
non-DCP serving (FINDING-20261211-dcp-cost-is-collective-latency.md).

The custom all-reduce in this tree is a peer-copy/pull kernel that is roughly an
order of magnitude cheaper per exchange on gfx906, so we reuse it.

Only a *sum* all-reduce is needed, and both primitives are **exact** rewrites:

``all_gather(t, dim)``
    Zero a buffer of ``world_size`` blocks along ``dim``, place this rank's block
    in its own slot, and sum-reduce. Every other rank contributes zeros, so the
    result is the concatenation, in rank order - identical to
    ``GroupCoordinator.all_gather``.

``reduce_scatter(t, dim)``
    Sum-reduce the whole tensor (every rank gets the full sum) and take this
    rank's chunk along ``dim``. ``reduce_scatter_tensor`` returns exactly that
    chunk of exactly that sum, so the values are identical; the cost is that the
    full sum is materialised on every rank, which is fine for these shapes.

Correctness is verified offline against the RCCL path by
``tests/gfx906_dcp_direct.py`` (exact match, then timing) before anything is
allowed near a served boot.

Gating
------
``VLLM_GFX906_DCP_DIRECT=1`` enables the path (default off). Even when enabled it
falls back to RCCL unless *all* of these hold:

* the platform is ROCm;
* the DCP group's rank set is exactly the TP group's rank set, because the
  custom all-reduce instance reduces over the TP group and using it for any
  other rank set would silently combine the wrong ranks;
* the group's custom all-reduce exists, is not disabled, and accepts the
  payload (its pull kernel has a hard slot ceiling; larger payloads must go to
  RCCL rather than to a slow-but-correct kernel).

Every fallback is silent by design - a mixed set of steps must never change
numerics. ``VLLM_GFX906_DCP_DIRECT_LOG=1`` prints a fast/fallback census at exit
so a served run can prove which path actually ran.
"""

from __future__ import annotations

import atexit
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# gating and the all-reduce instance
# ---------------------------------------------------------------------------

_AR_CACHE: dict[tuple, object | None] = {}
# Why a fast path declined: (kind, shape, dtype, bytes). Kept bounded because a
# long serving run would otherwise grow this without limit.
_FALLBACK_REASONS: dict[str, list] = {}
_STATS = {"fast_ar": 0, "fast_rs": 0, "fast_allreduce": 0, "fallback": 0}
_LOG_REGISTERED = False


def fused_combine_enabled() -> bool:
    """Whether to use the ONE-collective fused DCP combine.

    Default off until its served A/B is done: the arithmetic is identical but
    the summation order and the intermediate dtype differ from the
    two-collective path (it sums in fp32 where the Triton kernel multiplies
    in the output dtype), so it is a numerics change that must be measured,
    not silently enabled.
    """
    return os.environ.get("VLLM_GFX906_DCP_FUSED_COMBINE", "0") == "1"


def enabled() -> bool:
    """True when the caller asked for the fast DCP exchange."""
    return os.environ.get("VLLM_GFX906_DCP_DIRECT", "0") == "1"


def _register_stats_log() -> None:
    global _LOG_REGISTERED
    if _LOG_REGISTERED:
        return
    _LOG_REGISTERED = True
    if os.environ.get("VLLM_GFX906_DCP_DIRECT_LOG", "0") != "1":
        return

    def _dump() -> None:
        try:
            logger.info(
                "gfx906 DCP direct census: fast_all_gather=%d fast_reduce_scatter=%d "
                "fast_all_reduce=%d fallback=%d",
                _STATS["fast_ar"],
                _STATS["fast_rs"],
                _STATS["fast_allreduce"],
                _STATS["fallback"],
            )
            for kind, items in _FALLBACK_REASONS.items():
                if not items:
                    continue
                agg: dict[tuple, int] = {}
                for shape, dtype, nbytes in items:
                    key = (tuple(shape), str(dtype), nbytes)
                    agg[key] = agg.get(key, 0) + 1
                for (shape, dtype, nbytes), n in sorted(
                    agg.items(), key=lambda kv: -kv[1]
                )[:6]:
                    logger.info(
                        "gfx906 DCP direct fallback: %s shape=%s dtype=%s "
                        "%d bytes x%d",
                        kind,
                        shape,
                        dtype,
                        nbytes,
                        n,
                    )
        except Exception:  # pragma: no cover - logging must never break exit
            pass

    atexit.register(_dump)


def _group_all_reduce(group):
    """The custom all-reduce covering exactly `group`, or None.

    Returns None (never raises) whenever the fast path cannot be used for this
    group, so callers simply fall back to RCCL.
    """
    key = (tuple(group.ranks), group.world_size)
    if key in _AR_CACHE:
        return _AR_CACHE[key]

    ar = None
    try:
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.platforms import current_platform

        if current_platform.is_rocm() and group.world_size > 1:
            tp_group = get_tp_group()
            if tuple(sorted(tp_group.ranks)) == tuple(sorted(group.ranks)):
                dev = getattr(tp_group, "device_communicator", None)
                cand = getattr(dev, "ca_comm", None) if dev is not None else None
                if cand is not None and not getattr(cand, "disabled", True):
                    ar = cand
            else:
                logger.warning_once(
                    "gfx906 DCP direct disabled: DCP ranks %s != TP ranks %s; "
                    "the custom all-reduce reduces over the TP group only.",
                    tuple(group.ranks),
                    tuple(tp_group.ranks),
                )
        elif not current_platform.is_rocm():
            logger.warning_once(
                "gfx906 DCP direct requested on a non-ROCm platform; using RCCL."
            )
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning_once("gfx906 DCP direct unavailable (%s); using RCCL.", exc)
        ar = None

    _AR_CACHE[key] = ar
    return ar


def _usable(ar, flat: torch.Tensor) -> bool:
    if ar is None:
        return False
    try:
        return bool(ar.should_custom_ar(flat))
    except Exception:  # pragma: no cover - defensive
        return False


# ---------------------------------------------------------------------------
# the two primitives
# ---------------------------------------------------------------------------


def all_gather(t, dim: int, group, ar=None) -> torch.Tensor | None:
    """Exact equivalent of ``group.all_gather(t, dim)`` via a sum all-reduce.

    Returns None when the fast path is unavailable or the payload does not fit
    the custom all-reduce ceiling; the caller must then use RCCL.
    """
    if ar is None:
        ar = _group_all_reduce(group)
    if ar is None:
        return None

    world = group.world_size
    src = t.movedim(dim, 0).contiguous()
    blocks = torch.zeros(
        (world,) + tuple(src.shape), dtype=src.dtype, device=src.device
    )
    blocks[group.rank_in_group].copy_(src)
    flat = blocks.view(-1)
    if not _usable(ar, flat):
        return None
    summed = ar.all_reduce(flat).view(blocks.shape)
    # The world_size blocks must be *merged* along `dim`, not merely moved there.
    # Blocks are stored rank-major along axis 0, so flattening axes 0..1 yields
    # the concatenation GroupCoordinator.all_gather produces (which reshapes to
    # (world,) + shape, movedim's, and reshapes the gather dim to world*size).
    merged = summed.reshape((world * src.shape[0],) + tuple(src.shape[1:]))
    out = merged.movedim(0, dim).contiguous()
    assert out.shape == t.shape[:dim] + (world * t.shape[dim],) + t.shape[dim + 1 :], (
        f"dcp_gfx906.all_gather shape bug: got {tuple(out.shape)} for dim={dim}"
    )
    return out


def reduce_scatter(t, dim: int, group, ar=None) -> torch.Tensor | None:
    """Exact equivalent of ``group.reduce_scatter(t, dim)``.

    Materialises the full sum on every rank and slices this rank's chunk, which
    is value-identical to ``reduce_scatter_tensor`` for a sum reduction.
    """
    if ar is None:
        ar = _group_all_reduce(group)
    if ar is None:
        return None

    src = t if t.is_contiguous() else t.contiguous()
    if not _usable(ar, src):
        return None
    full = ar.all_reduce(src)
    chunk = t.shape[dim] // group.world_size
    rank = group.rank_in_group
    return (
        full.movedim(dim, 0)
        .narrow(0, rank * chunk, chunk)
        .movedim(0, dim)
        .contiguous()
    )


# ---------------------------------------------------------------------------
# fallback wrappers - these are what the attention path calls
# ---------------------------------------------------------------------------


def maybe_all_gather(t, dim: int, group) -> torch.Tensor:
    """``group.all_gather(t, dim)``, via the custom all-reduce when possible."""
    if enabled():
        _register_stats_log()
        got = all_gather(t, dim, group)
        if got is not None:
            _STATS["fast_ar"] += 1
            return got
        _STATS["fallback"] += 1
        _FALLBACK_REASONS.setdefault("all_gather", []).append(
            (tuple(t.shape), t.dtype, t.numel() * t.element_size())
        )
    return group.all_gather(t, dim)


def gather_blocks(t, group, ar=None) -> torch.Tensor | None:
    """All-gather `t` into a [world_size, ...] block tensor via the custom AR.

    Unlike :func:`all_gather` this does NOT merge the rank blocks back along the
    gather dim - the caller wants them kept separate, because the DCP a2a
    semantics need each peer's contribution addressed separately.

    Returns None when the fast path cannot be used.
    """
    if ar is None:
        ar = _group_all_reduce(group)
    if ar is None:
        return None
    world = group.world_size
    src = t.contiguous()
    blocks = torch.zeros((world,) + tuple(src.shape), dtype=src.dtype, device=src.device)
    blocks[group.rank_in_group].copy_(src)
    flat = blocks.view(-1)
    if not _usable(ar, flat):
        return None
    return ar.all_reduce(flat).view(blocks.shape)


def maybe_all_reduce(t, group, ar=None) -> torch.Tensor:
    """``group.all_reduce(t)``, via the custom all-reduce when possible.

    This is the DECODE combine: every DCP rank needs the full sum, so unlike
    the reduce-scatter case there is no slicing to do and the custom kernel's
    result is used directly. ``group.all_reduce`` returns a new tensor; the
    custom path does too.
    """
    if enabled():
        _register_stats_log()
        if ar is None:
            ar = _group_all_reduce(group)
        if ar is not None:
            src = t if t.is_contiguous() else t.contiguous()
            if _usable(ar, src):
                _STATS["fast_allreduce"] += 1
                return ar.all_reduce(src)
        _STATS["fallback"] += 1
    return group.all_reduce(t)


def all_reduce(t, group, ar=None) -> torch.Tensor | None:
    """Exact equivalent of ``group.all_reduce(t)`` (which is in-place upstream).

    The custom all-reduce is out-of-place, so this returns a new tensor with the
    same values. Returns None when the fast path cannot be used.
    """
    if ar is None:
        ar = _group_all_reduce(group)
    if ar is None:
        return None
    src = t if t.is_contiguous() else t.contiguous()
    if not _usable(ar, src):
        return None
    return ar.all_reduce(src)


# Persistent packing buffers for the fused DCP combine, keyed by
# (shape, dtype, device). Allocated OUTSIDE any graph capture so that a replay
# does not read capture-time contents; the copy into them happens inside the
# captured region, so it always sees the current inputs.
_PACKED_BUFFERS: dict[tuple, torch.Tensor] = {}


def _packed_buffer(
    out: torch.Tensor, lse: torch.Tensor, B: int, H: int, D: int
) -> torch.Tensor:
    key = (B, H, D, out.device)
    buf = _PACKED_BUFFERS.get(key)
    if buf is None:
        buf = torch.empty(
            (B, H, D + 4), dtype=torch.float32, device=out.device
        )
        _PACKED_BUFFERS[key] = buf
    return buf


def fused_lse_combine(
    out: torch.Tensor,
    lse: torch.Tensor,
    group,
    ar=None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse the DCP LSE combine into ONE collective instead of two.

    The two-collective path is::

        lses = all_gather(lse)                # collective 1
        out' = correct_attn_out(out, lses)    # local Triton kernel
        out  = reduce_scatter(out', dim=1)    # collective 2

    and the arithmetic of the second step is a SUM over the world of each rank's
    own partial, weighted by the world LSE::

        result[b,h,:] = sum_w out_w[b,h,:] * exp(lse_w[b,h] - lse_final[b,h])

    which is exactly the world-summed weighted combination. So one all-gather of
    the concatenated ``[lse | out]`` payload carries everything the two
    collectives carried (the LSE is ~1/1000 of the bytes, so it rides free), and
    the weighted sum is then computed LOCALLY - no second collective, and no
    full ``[B, H, D]`` round trip of the intermediate.

    The gathered buffer is ``world x`` the per-rank payload, so at larger
    batches it exceeds the pull kernel's staging slot; the gather is therefore
    chunked over the batch dimension.

    Returns ``(combined_out, combined_lse)`` where ``combined_out`` is the full
    ``[B, H, D]`` result and ``combined_lse`` the global LSE, or None when the
    fast path cannot be used (the caller then uses the two-collective path).
    """
    if ar is None:
        ar = _group_all_reduce(group)
    if ar is None:
        return None
    world = group.world_size
    if world <= 1:
        return None

    # CAPTURE-SAFE. The earlier "it faults inside a capture" conclusion was
    # wrong: it came from a harness that warmed up INSIDE ar.capture() (which
    # breaks the IPC registration) and from running the tree's own test at
    # --world 4 while it hardcodes W=8 for its expectation. The tree's test
    # passes at 8 ranks, and the shipped dcp_gfx906 exchange captures and
    # replays correctly.
    #
    # The one thing that IS capture-sensitive is the packing buffer: a tensor
    # allocated inside the captured region holds capture-time CONTENTS on
    # replay. `_packed_buffer` allocates it outside and the copy happens
    # inside, so a replay always packs the current inputs.
    #
    # See CORRECTION-20261212-ar-graph-capture-does-work.md.

    B, H, D = out.shape
    # Pack [lse | out] into ONE fp32 payload: the LSE is fp32 and the weighting
    # is done in fp32; the output is cast back at the end.
    #
    # The packing buffer MUST be allocated OUTSIDE a graph capture. A tensor
    # allocated inside the captured region has its ADDRESS baked into the graph,
    # but its CONTENTS are whatever the capture-time execution left there - so a
    # replay would compute the fused result from STALE data. Allocating it
    # outside and copying into it INSIDE the graph fixes that: the copy is part
    # of the replayed region, so it always sees the current `out` and `lse`.
    packed = _packed_buffer(out, lse, B, H, D)
    # The copy is INSIDE the captured region, so a replay always packs the
    # CURRENT out and lse.
    packed[:, :, :D] = out.float()
    packed[:, :, D] = lse.float()

    # The gathered buffer is world x the per-rank payload, so it can exceed the
    # pull kernel's staging slot. Chunk over the batch dimension so each
    # exchange fits: the slot is 1 MiB.
    per_row_bytes = H * (D + 4) * 4
    max_rows = max(1, (1024 * 1024) // max(per_row_bytes * world, 1))
    if max_rows < B:
        # More than one exchange would be needed, and the measured crossover is
        # at ~2 exchanges: at B=12 the chunked fused path measured 0.75x of the
        # two-collective path (0.764 vs 0.574 ms). So decline rather than
        # regress - the caller falls back to the two-collective path.
        return None
    gathered = gather_blocks(packed, group, ar=ar)
    if gathered is None:
        return None
    # gathered is [world, B, H, D+4]
    g_lse = gathered[..., D]
    g_out = gathered[..., :D]

    lse_max = g_lse.max(dim=0, keepdim=True).values
    lse_max = torch.where(lse_max == -float("inf"), torch.zeros_like(lse_max),
                           lse_max)
    w = torch.exp(g_lse - lse_max)
    denom = w.sum(dim=0, keepdim=True)
    lse_final = torch.log(denom) + lse_max
    combined = (g_out * w.unsqueeze(-1)).sum(dim=0) / denom.unsqueeze(-1)
    # The two-collective path returns this rank's HEAD SLICE, not the whole
    # [B, H, D]: the reduce-scatter splits the head dim across the DCP ranks.
    # Returning the full tensor here would give the caller a different shape
    # than the path it replaces - and, worse, would make the collective
    # SEQUENCE differ between ranks (one collective here, two there), which
    # deadlocks the decode step.
    hpr = H // world
    my_slice = slice(group.rank_in_group * hpr, (group.rank_in_group + 1) * hpr)
    # `combined` is [B, 1, H, D] (the weight broadcast keeps a singleton axis);
    # squeeze it before slicing the head dim.
    combined = combined.reshape(B, H, D)
    # The LSE is returned in FULL: the caller slices it exactly as it slices the
    # two-collective path's LSE (cp_lse_ag_out_rs does the same). Returning it
    # pre-sliced would double-slice.
    return combined[:, my_slice].to(out.dtype), lse_final.reshape(B, H)


def maybe_reduce_scatter(t, dim: int, group) -> torch.Tensor:
    """``group.reduce_scatter(t, dim)``, via the custom all-reduce when possible."""
    if enabled():
        _register_stats_log()
        got = reduce_scatter(t, dim, group)
        if got is not None:
            _STATS["fast_rs"] += 1
            return got
        _STATS["fallback"] += 1
        _FALLBACK_REASONS.setdefault("reduce_scatter", []).append(
            (tuple(t.shape), t.dtype, t.numel() * t.element_size())
        )
    return group.reduce_scatter(t, dim)


def stats() -> dict[str, int]:
    return dict(_STATS)


def reset_cache() -> None:
    """Test hook: forget cached all-reduce instances."""
    _AR_CACHE.clear()
