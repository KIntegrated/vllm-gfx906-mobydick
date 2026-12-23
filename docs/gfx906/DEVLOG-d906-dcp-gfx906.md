# D906 DCP gfx906 fast exchange — custom all-reduce for DCP collectives

> Branch `gfx906/port-dcp-gfx906` off `gfx906/v0.36.0-custom-ar` · 2026-12-22 ·
> roadmap D906-5, issue #96. Source: `DodoidOfficial/project-906`
> (Apache-2.0), file `vllm/v1/attention/ops/dcp_gfx906.py` (488 lines).

**VERDICT:** `OPEN` — module ported, call-site wiring deferred. **GATE:**
DCP>1 serving A/B with `VLLM_GFX906_DCP_DIRECT=1` vs RCCL fallback.
**BLOCKER:** AITER precedence — `ca_comm` is None when AITER custom AR is
enabled (default on ROCm). Requires `VLLM_ROCM_USE_AITER_CUSTOM_AR=0`.

## HYPOTHESIS

If DCP collectives are rewritten as sum all-reduces through the in-tree
custom all-reduce (instead of RCCL), then DCP>1 decode improves because
RCCL costs ~285µs/collective regardless of payload on this box, while the
custom all-reduce pull kernel is ~10x cheaper per exchange.

## What was done

1. **`vllm/v1/attention/ops/dcp_gfx906.py`** (488 lines, new file) — copied
   verbatim from dodoist. Pure Python, no build deps. Rewrites
   `all_gather`/`reduce_scatter`/`all_reduce` as sum all-reduces through
   `ca_comm` (the in-tree custom all-reduce). All rewrites are value-exact
   except the optional fused LSE combine (fp32 summation-order change).
2. **`vllm/envs.py`** — registered `VLLM_GFX906_DCP_DIRECT` (default off),
   `VLLM_GFX906_DCP_DIRECT_LOG` (default off), `VLLM_GFX906_DCP_FUSED_COMBINE`
   (default off).

## When it fires

Only when ALL hold:
- `decode_context_parallel_size > 1` (DCP group world_size > 1)
- `VLLM_GFX906_DCP_DIRECT=1` (default off)
- ROCm platform
- DCP rank set == TP rank set
- `ca_comm` exists and is enabled (see blocker below)
- Payload passes `should_custom_ar`

Every miss is a silent RCCL fallback (census via `VLLM_GFX906_DCP_DIRECT_LOG=1`).

## BLOCKER: AITER precedence

In both trees, `ca_comm` is only created when `aiter_ar_comm is None`. On
ROCm, `use_aiter_allreduce` defaults on via `VLLM_ROCM_USE_AITER_CUSTOM_AR`
(default `True`). With defaults, `ca_comm` is `None` and the fast path
silently never fires.

**Resolution options:**
1. Ship `VLLM_ROCM_USE_AITER_CUSTOM_AR=0` in the deployment env (simplest)
2. Extend `_group_all_reduce()` to also accept `aiter_ar_comm` (API
   compatibility unverified)

## Call-site wiring (deferred)

The review identified ~6 call sites in `dcp.py` and `sparse_attn_indexer.py`
(mostly 1-line swaps). Wiring deferred because:
- Our deployment uses DCP=1 — these paths never fire
- The AITER blocker must be resolved first
- Target `dcp.py` has diverged from dodoist's (1926 vs 1697 lines)

Integration points documented in the agent review:
- `dcp.py:463` — `cp_group.all_gather(cp_attn_lse, dim=0)` → `maybe_all_gather`
- `dcp.py:498` — `cp_group.reduce_scatter(out, dim=1)` → `maybe_reduce_scatter`
- `dcp.py:1867` — `self.group.all_gather(query, dim=1)` → `maybe_all_gather`
- `dcp.py:1096` — `dist.all_to_all_single` → `gather_blocks`
- `sparse_attn_indexer.py` — 2 `all_gather` sites

## Code review findings (agent review, 2026-12-22)

- **Portable — pure Python, drops in verbatim.** No infrastructure changes
  needed. All dependencies verified present (`get_tp_group`, `get_dcp_group`,
  `CudaCommunicator` with `ca_comm`, `should_custom_ar`, gfx906 pull kernels).
- **Same gap exists in target**: `cp_common.direct_cp_enabled()` is
  CUDA-only on ROCm — the problem this module solves is present.
- **Re-validation required**: source was validated at TP=4/DCP=4 on 8 GPUs.
  This box is 4x MI50 — at world_size==2, `should_custom_ar` takes a
  different branch. Re-run census and re-measure locally.
- **Overlap noted**: target has `_use_cutedsl_direct_a2a` and
  `dcp_topk_direct` but both are gated to CUDA SM100 — on ROCm they fall
  through to RCCL exactly where `dcp_gfx906` would engage.

## Model benefit analysis

| Deployment | DCP size | Benefits? |
|---|---|---|
| NemoChonk (current) | DCP=1 | NO — module never fires |
| Future DCP>1 | DCP=2/4 | YES — if AITER blocker resolved |

## Evidence

Module copied and env vars registered. Call-site wiring and serving A/B
deferred pending DCP>1 deployment and AITER blocker resolution.
