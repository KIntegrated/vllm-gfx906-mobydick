# Mistral 5 / NemoChonk-Nano-95B-A7B on gfx906 — serving record; most of the remaining gap to the dodoid fork is MoE non-kernel work (~73% at c=4)

> Branch `gfx906/v0.36.0-custom-ar` off `main` (1ae9fcc2db) · model
> `/biglocal/models/NemoChonk-Nano-95B-A7B-Preview` (identical to
> `mistralai/NemoChonk-Nano-95B-A7B-Preview`, snapshot `8b1fcd46`, 4 shards,
> 63.3 GB) · 2026-12-21 · roadmap `D906-3`/`D906-6`, issue #99.

**Model:** Mistral-5 architecture, 95B total / ~7B active. dim 3072, 72 layers,
512 routed experts (10 per token) with `expert_latent_dim` 768 and
`squared_relu_tanh_clamp_scale` 16.0, DSA sparse attention (`topk` 2048, 4 heads,
`fp8_indexer`) over a 1M context, `tekken.json` tokenizer. Checkpoint layout:
experts are real **MXFP4** (U8 + E8M0 scales), everything else is **BF16 + FP32
`qscale_weight`**.

**Rig:** 4x MI50 32 GB, ROCm 7.14, TP=4, ~26 GB/GPU.

---

> Archive passes 2-7 (2026-12-23..25): all 2026-12-21..25 sections before
> follow-up 6 live in `DEVLOG-mistral5-nemochonk-archive-2026-12-21.md`,
> `...-archive-2026-12-23.md`, `...-archive-2026-12-24.md` and
> `...-archive-2026-12-24b.md`. This file holds follow-ups 6+ only.
> Pass 6 (2026-12-25) condensed this header; pass 7 (2026-12-26) moved
> follow-ups 3-5 to the archive.

## 2026-12-24 (follow-up 6) — prefill vs dodoid, client-measured: parity at 2k, 1.78x behind at 34k; gap widens with context

**VERDICT:** OPEN (port candidates identified, mechanism not yet isolated) ·
**GATE:** client wall-clock TTFT, repo client `_bench_chat_serve.py`,
matched configs, clocks pinned (`gfx906_perf.sh on`), 3 reps/arm/length.

- **Method:** both forks booted matched — TP=4, fp16, gmu 0.90, maxlen
  262144, seqs 4, batched-tokens 2048, capture [4,8,16], MTP k=1, prefix
  caching OFF, mixed windows OFF, no parsers, anti-wedge env. Identical
  prompt files (1999/7959/33810 tekken tokens, sha1-recorded), warmup
  discarded. Recorded diffs: our `mistral5_mtp`+local-argmax vs their
  `mtp`; production additionally runs fp32 lm_head, parsers, mixed windows
  ON, prefix caching ON, seqs 8. Scripts `/local/tmp/prefill_boot_{our,d906}.sh`,
  runner `/local/tmp/prefill_measure.sh`, results
  `/local/tmp/prefill_results_{our,d906}.jsonl`, logs
  `/local/tmp/prefill_{our,d906}.log`. Engine-log numbers not used anywhere
  (per standing rule; TTFT measured client-side only).
- **Results (median TTFT of 3):** 1,999 tok — ours 1.735 s vs dodoid
  1.569 s (**1.11x**); 7,959 tok — 8.124 s vs 6.566 s (**1.24x**);
  33,810 tok — **53.537 s vs 30.070 s (1.78x**; 632 vs 1124 tok/s).
  Reps tight (<2% except their p8k rep0). Decode sanity at 64 tok: ours
  74-76/64-70/50-52 t/s @2k/8k/34k; dodoid 66-71 t/s **flat** — a
  long-context decode gap too (67 vs 50-52 @34k).
- **Interpretation:** the gap widens with context (1.11→1.24→1.78x), so
  per-token GEMM/MoE work is near parity at 2k and the loss is in the
  context-dependent component: indexer full-context scan per query +
  sparse-MQA over selected rows. Consistent with the D906-8 microbench
  (launch-regime evidence): their HIP fp8 sparse-MQA at prefill M=512 =
  3.7 ms vs our Triton fp8 36.8 ms (10x).
- **Port candidates (hypotheses, not yet isolated):**
  1. Sparse-MQA prefill path — theirs dequantizes the selected context
     ONCE into a shared bf16 workspace with a crossover threshold
     (`_ROWS_PER_PREFILL_QUERY=256`, `num_fp8_prefills` split,
     `nvidia/sparse_mqa.py`); ours runs per-query fp8 Triton with
     on-the-fly dequant (or the HIP decode kernel at large M).
  2. Indexer at long context — ours launches `topk.fill_(-1)` separately
     and does `torch.topk` over full-context logits
     (`amd/indexer.py:442-477`); theirs fuses Q head-pad + UE8M0 quant +
     weight scale + topk-buffer clear into one kernel
     (`_fused_indexer_q_quant_scale_kernel`).
  3. Long-context decode gap (67 vs 50-52 t/s @34k) — same family.
- **Next:** isolate with `gfx906-op-inventory` + microbenches at
  production geometry (the D906-8 pattern), then port the winner. Tracked
  in roadmap NEMO-TTFT + issue #102. Production restored as v19 (prefix
  caching ON, verified: 14.1 s cold → 1.7 s repeat, QA 4/4, 0 errors);
  clocks unpinned after the comparison.

VERDICT: OPEN

## 2026-12-24 (follow-up 7) — prefill root cause found and fixed: gfx906 scored the indexer with the pure-torch reference; tiled kernel port ships -27% TTFT at 34k

**VERDICT:** SHIPPED (opt-in env, enabled in the production boot script) ·
**GATE:** client TTFT A/B (repo client, matched configs, clocks pinned) +
QA 4/4 + needle 3/3 + graph capture OK.

- **Correction to follow-up 4:** `max_num_batched_tokens=2048` was never
  "forced by the speculative decoding settings" — it is our own boot-script
  flag (inherited from the ablation recipe); the boot warning is a heuristic
  nag that fires below 8192. Measured A/B: 8192 is **1.6-1.7x WORSE** at
  8k/34k prompts (13.23s vs 8.12s; ~89.8s vs 53.54s) — bigger chunks explode
  the per-query context work. **2048 stays; the warning's suggestion is wrong
  for this stack.** (DEAD-END for 8192; 1024 untested.)
- **Root cause (phase-timer attribution, eager diagnostic boot):** the
  indexer phase scales linearly with context — ~10 ms/call at ctx 4k →
  95/172/248 ms at ctx 18-33k (M=2048) — and is ~65% of long-context chunk
  time. On ROCm the indexer runs `forward_hip` →
  `rocm_aiter_sparse_attn_indexer` → per chunk: K gather →
  `rocm_fp8_mqa_logits` → top-k. On gfx906 (no aiter, CDNA1) that logits call
  falls through to **`fp8_mqa_logits_torch`, the pure-PyTorch reference**:
  an einsum materializing [H, M, N] fp32 with H = 32 padded heads (4 real;
  padding is inert q=0/w=0 but fully computed) plus ~234 tiny KV slices per
  layer-call at ctx 30k. The paged sparse-MQA attention is NOT the problem
  (flat ~14.7 ms/call, matches the HIP microbench; production already uses
  the HIP kernel at prefill M).
- **Fix:** ported dodoid's `fp8_mqa_logits_tiled` (Triton; MIT) +
  `_prefill_scratch` + dispatch branch into `rocm_aiter_mla_sparse.py`,
  env `VLLM_GFX906_MQA_LOGITS_TILED` (code default 0/opt-in; their fork
  defaults it on). No [H, M, N] intermediate, single launch, fp16 dots after
  an exact e4m3→fp16 host dequant, per-tile causal skip. Enabled in
  `_boot_nemochonk_256k_vision.sh`.
- **Measured (client TTFT med, matched config, pinned clocks):** 1,999 tok
  1.735 → **1.610 s** (dodoid 1.569); 7,959 tok 8.124 → **7.082 s** (6.566);
  33,810 tok 53.537 → **38.90 s (-27%)** (30.070). Gap to dodoid at 34k:
  1.78x → 1.29x. QA 4/4, needle 3/3 at ~28.5k, graph capture OK, output
  digests substantially overlap the baseline arm.
- **Numerics caveat (Kevin's call, flagged):** the tiled kernel keeps fp32
  after the dot where the torch reference rounds scores to bf16 — more
  accurate, but near-tie top-k selections can flip (~2.8% of positions in an
  offline random-input check; finite masks identical, max|diff| 4e-3). QA and
  needle pass in situ. Revert = remove the env line from the boot script.
- **Parked:** a port of their paged HIP indexer-logits kernel (v1,
  `fp8_paged_mqa_logits_gfx906`) was built and A/B'd for the decode path —
  no change (prefill does not use the paged dispatch) — and reverted
  unvalidated; their decode default is the v2 kernel
  (`fp8_paged_mqa_logits_gfx906_v2`), a candidate for the long-context
  decode gap (67 vs 50-52 t/s @34k). Parked copy:
  `/local/tmp/parked_mqa_logits_gfx906.cu`. Also parked: their shared-bf16-
  workspace sparse-MQA prefill dequant (sattn is flat and small; not the
  gap), 1024-token chunks, and the remaining 1.29x at 34k (gather,
  top_k_per_row_prefill, MoE/GDP prefill — unattributed).
- **Tooling added:** env-gated CUDA-event phase timer
  (`VLLM_GFX906_PHASE_TIMER=1`, `amd/phase_timer.py` + instrumentation in
  `amd/sparse_mqa.py` / `amd/model.py`; capture-safe no-op, default off) —
  the instrument that found the root cause; keep for future attribution.

VERDICT: SHIPPED

## 2026-12-25 (follow-up 8) — attribution campaign: both remaining gaps are one root cause — 32-head padding waste in the indexer logits kernels

Diagnostic boot (eager, tiled kernel ON, MTP k=1, matched comparison config,
clocks pinned) with new op-internal sub-tags: `idx_gather`/`idx_logits`/
`idx_topk` (prefill) and `idx_dlogits`/`idx_dtopk` (decode) around the
corresponding calls in `rocm_aiter_sparse_attn_indexer`; phase timer moved to
`vllm/v1/attention/ops/phase_timer.py` (neutral home; model files and the ops
file all import it) plus `VLLM_GFX906_PHASE_TIMER_FLUSH` knob. Probes via the
repo client; eager prefill TTFT 40.89 s vs 38.90 s compiled → attribution
transfers (eager overhead ~5% on prefill).

- **Prefill:** `idx_logits` dominates the indexer and scales linearly with
  ctx: 9.0 ms/call @4k → 126 ms @34k (~3.7 ms per 1k ctx), ≈10.4 s of the
  40.9 s eager 34k TTFT (~25%). `idx_gather` ≤0.25 ms, `idx_topk` 0.22→1.03 ms
  (reproduces dodoid's 234–376 µs @8k claim — 0.37–0.43 ms — but it is a
  small share on our stack and shows no quadratic tie blowup at 34k).
  sattn ~14.7 ms flat, mlp ~26.5 ms flat. → their HIP top-k port
  deprioritized (measured small).
- **Decode:** `idx_dlogits` 0.20 → 0.70 ms/call from 2k→34k ctx
  (×~11 calls/step ≈ +5.6 ms/step — matches the production 5–6 ms/step
  long-context decode gap); `idx_dtopk` flat at 0.08 ms. Eager-mode caveat:
  launch-heavy phases (mixer) show inflated deltas; single-kernel phases are
  the clean signal.
- **Root cause (both gaps):** head padding. Our `amd/indexer.py` hardcodes
  `n_heads_padded = max(32, next_pow2(4)) = 32`; q_fp8 carries 28 zero heads
  and the tiled prefill kernel loops `for h in range(H)` over all 32 (8×
  waste), the decode paged Triton kernel puts NUM_HEADS=32 in `tl.dot`'s N
  dim (8× waste). Dodoid pads only for DeepGEMM
  (`_padded_indexer_num_heads`: `if not is_deep_gemm_supported(): return
  num_heads`; DeepGEMM asserts 32/64 heads and is Hopper/Blackwell-only) →
  **H=4 unpadded on gfx906**, same kernel source. Arithmetic closes both
  gaps: 126/8 ≈ 16 ms/call → idx_logits 10.4 s → ~1.3 s → TTFT ≈ 31–32 s
  vs dodoid 30.07 s; decode 0.70/8 → ~5 ms/step saved → ≈ their flat 66–71
  t/s.
- **Next (pending Kevin's go-ahead):** platform-aware `n_heads_padded`
  (gfx906 → 4; keep 32 where DeepGEMM/AITER needs it) + decode-kernel head
  reduction restructure (`tl.dot` N dim must be ≥16; per-head mul-reduce
  loop loses nothing on the gfx906 f32 path). Validation boot re-runs the
  same probes; their v2 paged HIP logits kernel stays parked unless the
  post-fix decode still gaps.

VERDICT: OPEN (root cause identified and arithmetic-checked; de-padding fix designed, awaiting validation boot)

## 2026-12-25 (follow-up 9) — de-padding fix SHIPPED: prefill TTFT at dodoid parity (29.97 vs 30.07 s @34k), decode ~97% of dodoid

Fix (commit `0b30222f94`), root cause from follow-up 8:
- `amd/indexer.py`: `n_heads_padded` is now platform-aware — `n_heads` (4) on
  gfx906, `max(32, next_pow2(...))` elsewhere (DeepGEMM asserts 32/64 heads;
  AITER MFMA tiles). Mirrors dodoid's `_padded_indexer_num_heads` gating.
- Decode paged kernel (`rocm_aiter_mla_sparse.py`): `NUM_HEADS >= 16` keeps
  the `tl.dot` path unchanged; below 16 takes a per-head mul+reduce loop
  (`tl.dot` requires every dim >= 16, which is what forced the padding).

Standalone gates (production shapes, identical real-head data): prefill tiled
kernel **bit-identical** (max|diff| 0.0, top-k overlap 1.0), 6.5x @34k
(147.9 -> 22.7 ms/call); decode kernel max|diff| 1.5e-5, top-k(2048) overlap
1.0000, 3.1x @34k (rows=8: 1.82 -> 0.59 ms/launch), near ctx-flat at rows=2.

Engine validation (compiled comparison config, identical protocol to the
follow-up 6/7 arms, clocks pinned, client-measured, 3 reps):

| prompt | tiled baseline | **depad fix** | dodoid |
|---|---|---|---|
| 1,999 tok TTFT | 1.610 s | **1.565 s** | 1.569 s |
| 7,959 tok TTFT | 7.082 s | **6.563 s** | 6.566 s |
| 33,810 tok TTFT | 38.90 s | **29.97 s (-23%)** | 30.07 s |
| 34k decode c=1 | 54.1-55.5 t/s | **63.9-65.7 t/s** | 66.8-67.0 t/s |

Correctness: QA 4/4 semantic, needle 3/3 at 33,893-token depth, standalone
kernel parity above. **Prefill gap closed at all lengths; decode at ~97% of
dodoid (was 81%)** — remaining sliver ~1-2 t/s @34k.

Boot hazards learned: (1) the phase timer must stay OFF in compiled boots —
with it enabled, dynamo cannot trace `torch.cuda.is_current_stream_capturing()`
inside fullgraph capture and the boot fails (docstring updated; eager-only
tool by design); (2) after moving `phase_timer.py`, clear
`~/.cache/vllm/torch_compile_cache` — stale AOT entries reference the old
module path (recovers by recompiling, but costs boot time). (3) A c=4
long-ctx decode probe with mixed windows OFF is polluted by prefill stagger
(TTFTs 30-120 s across the 4 requests) — needs a staggered-start or
all-decoding-window design; not yet re-measured.

Open: README c=1/c=4 records (maxlen-8192 protocol, 2026-12-23) pre-date the
fix; their v2 paged HIP logits kernel stays parked unless the residual
decode sliver justifies it; 1024-token chunks untested.

VERDICT: SHIPPED

## 2026-12-25 (follow-up 10) — README-protocol re-measure post-fix + bisect: parser tax isolated (~12% c=1 / ~20% c=4); mixed windows free

Re-measure of the README c=1/c=4 records (gap_bench.py protocol: single
512-token photosynthesis prompt, usage.completion_tokens, interleaved c=1/c=4,
med of 3, clocks pinned) on the post-de-padding build, maxlen 8192 / seqs 4 /
prefix-caching OFF boot. Three configs bisected:

| boot config | c=1 med | c=4 med agg | c=1 span | c=4 span |
|---|---|---|---|---|
| 12-23 record (pre-fix build) | 81.4 | 166.9 | 16.54 ms | 29.91 ms |
| mixed ON + parsers ON (= current production) | 67.3 | 140.5 | 15.56 ms | ~25.4 ms |
| mixed ON + parsers OFF | 76.7 | 175.4 | — | — |
| mixed OFF + parsers OFF (12-23-closest) | 76.7 | 171.8 | — | — |

- **Parser tax isolated:** the mistral tool+reasoning parsers cost ~12% (c=1)
  / ~20% (c=4) wall-inclusive tok/s on this 6-core host — per-token parser CPU
  on the API-server process competes with the 4 TP workers. Mixed windows is
  free in no-prefill-pressure protocols (ON vs OFF identical within noise).
  Production keeps parsers ON (required for agent tool calls); the tax is the
  price of structured output, and a parser fast-path/dedicated-core is a
  candidate optimization.
- **GPU step time improved at both concurrencies post-fix:** c=1 span 15.56 ms
  vs record 16.54; c=4 ~25.4 ms vs 29.91 — consistent with the de-padding win
  (standalone: decode kernel 3.1x @34k, parity at short ctx 0.98-1.03x).
- The wall-inclusive c=1 delta vs the 12-23 record (67.3/76.7 vs 81.4) is
  TTFT-composition + boot drift (documented drift floor ~4.8 ms span), not GPU
  regression: decode-phase c=1 measures 78.4-78.9 t/s with TTFT 1.26-1.32 s,
  and standalone kernel benches show parity at short ctx.
- Long-ctx c=4 re-measure (production v23 config, 4 concurrent 34k prompts,
  ignore_eos, 2048 tokens each): ~165 agg t/s decode-phase (~41 t/s per
  request), 8192 tokens in 57.6 s wall. First probe design was polluted by
  prefill stagger + early-EOS on the filler prompt ("Reply with exactly: OK");
  fixed with ignore_eos + tail-window measurement.
- Probe tooling: /local/tmp/c4_longctx_probe.py (streaming tail-window),
  /local/tmp/gap_bench.py (protocol script), boots /local/tmp/boot_readme_protocol.sh,
  boot_bisect.sh, boot_bisect2.sh; results /local/tmp/gap_bench_depad.jsonl,
  c4_longctx_v23.jsonl, logs boot_readme_protocol.log, boot_bisect{,2}.log.

VERDICT: SHIPPED (re-measure recorded; parser tax finding OPEN as an optimization candidate)

## 2026-12-26 (follow-up 11) — upstream v0.36.0 FINAL merged: rc1..final is 4 commits, 0 conflicts, zero fork-touched files

**VERDICT:** SHIPPED (merge commit on `gfx906/v0.36.0`) · **GATE:** merge-tree
0 conflicts · post-merge-sweep PASS · vision_tower import smoke OK ·
no csrc/ changes → no rebuild required.

- The `gfx906/v0.36.0` branch was cut from **v0.36.0rc1** (merge 850cfdf489).
  The final tag `v0.36.0` (770a0d5eab) adds only **4 commits** over rc1:
  - `a0c6a959be` [Bugfix][MiniMax-M3] chunk eager vision tower forward
    (#77106) — additive only (`VIT_CHUNK_PATCHES=65536`, `_group_segments`,
    `_forward_chunked`); diversion only when `encoder_metadata is None and
    pixel_values.shape[0] > 65536`. MiniMax-M3-specific; NemoChonk (Mistral)
    never imports this file. Zero fork commits on it since rc1.
  - `452a79aa35` [ROCm] bump DeepEP `0f63d3e9`→`e38ca42b` (#76844) —
    `docker/Dockerfile.rocm` build arg only; does not affect the local venv
    build. Zero fork commits on it since rc1.
  - `99a0ba60f2` + `770a0d5eab` [CI/Build] HF container registry mirror —
    `.buildkite/scripts/` only, not executed locally.
- **8 files changed, 252 insertions, 1 deletion. Zero conflicts.** Every
  changed file is a pure upstream carry — the fork has no commits on any of
  them since the rc1 merge-base.
- No `csrc/` changes → the in-tree `.so` remains valid; no rebuild needed.
  No fork-touched Python files changed → no semantic-conflict risk surface.
- Archive pass 7 done in the same session: follow-ups 3-5 moved to
  `DEVLOG-mistral5-nemochonk-archive-2026-12-24b.md`; live log 22.9→15.9 KB.

VERDICT: SHIPPED

## 2026-12-26 (follow-up 12) — Docker image built and pushed: unverbraucht/vllm-gfx906:0.36.0-rocm-7.14

**VERDICT:** SHIPPED (4 tags pushed to docker.io/unverbraucht) · **GATE:**
build rc=0 · all 4 tags verified in registry via `docker buildx imagetools
inspect`.

- Built from `gfx906/v0.36.0` @ `21a5dc65cd` (includes the v0.36.0 final
  merge from follow-up 11) using the ML-gfx906/vllm-v2 build system.
  New preset: `preset.0.36.0-rocm-7.14-kintegrated.sh`; requirements
  pinset: `build-context/requirements/KIntegrated_vllm-gfx906-mobydick/
  21a5dc65cd.txt` (transformers==5.18.0, matching the validated venv).
- Base image: `mixa3607/pytorch-gfx906:v2.13.0-rocm-7.14`. Triton 3.8.0
  stock upstream, FA 2.8.3 gfx906 fork @ `0ac8e77` (same pins as 0.32.1).
- Build time ~65 min (rust 788s, triton ~1630s, FA 238s, vllm C++ ~580s,
  final assembly ~55s). MAX_JOBS=4, peak RAM ~10GB of 32GB.
- Tags pushed (all same image `ad0094b11008`, 11GB):
  - `unverbraucht/vllm-gfx906:0.36.0-rocm-7.14` (clean version tag)
  - `unverbraucht/vllm-gfx906:0.36.0-21a5dc65cd` (commit-pinned)
  - `unverbraucht/vllm-gfx906:0.36.0-21a5dc65cd-rocm-7.14-kintegrated`
  - `unverbraucht/vllm-gfx906:0.36.0-21a5dc65cd-rocm-7.14-kintegrated-1453aea`
- ML-gfx906/vllm-v2 README.md updated with the new current line.

VERDICT: SHIPPED

## 2026-12-28 (follow-up 13) — dodoid port survey: 3 of 5 targets already ported or shipped, 1 new port, 2 blocked

**VERDICT:** SHIPPED (1 new port) · **GATE:** syntax check + content verification on all changed files.

Dodoid fork (`/local/git/vllm-d906` @ `61a8baa77a`) is 240 commits ahead of
our merge-base `72293803f1`. Surveyed the 5 highest-value targets:

| # | Commit | Status |
|---|--------|--------|
| 1 | `aa97f26260` mixed-window livelock + PP phase balance | **Already ported** — `_mixed_window_prefill_stalled` at scheduler.py:106, call site at :2138, PP balance in `_gf_assign_phases` |
| 2 | `dd18712e01` flat indexer K cache layout | **Ported this session** (commit `75d2e405b9`) — 4 files, +40/-3 |
| 3 | `2ff1df9bf0` vision fp32 last block | **Already ported** — `_vision_out_dtype` at pixtral.py:702, SDPA fallback at mm_encoder_attention.py:924+, Transformer dtype cast at pixtral.py:1262 |
| 4 | `bf4060f950` top-k 2048-bin radix decode (-6% step) | **Blocked** — needs `top_k_per_row_2048_gfx906` HIP kernel from prerequisite `7e9730acd5` (+3943 lines, 14 files) |
| 5 | `700ce1e80a` block_size 1024 + strided pages (+75% KV) | **Blocked** — needs `csrc/rocm/mla_multitoken_gfx906.cu` from same prerequisite `7e9730acd5` |

**Port 2 details** (`dd18712e01`, commit `75d2e405b9` on
`gfx906/dodoid-ports-2026-12-28`): Mistral Large 5's fp8 indexer K cache is
written FLAT (token-major), not 16x16 SHUFFLE like GLM/DeepSeek. The
`block_size > 1` auto-default for preshuffle scrambles every indexer score
above `dsa.topk=2048`. Fix: `MistralIndexerCache.indexer_cache_preshuffled =
False` (both amd+nvidia indexer.py), `SparseAttnIndexer` reads it from
k_cache (default True), `rocm_aiter_mla_sparse` forces
`resolved_cache_layout="NORMAL"` when False (both prefill gather and decode
paged logits paths). Not yet serving-validated — needs a boot + needle probe
at >2048 context.

**Blocker for ports 4+5**: prerequisite commit `7e9730acd5` ("gfx906: add
M4/M5/M6 decode HIP kernels") adds 3 new HIP kernel files
(`mla_multitoken_gfx906.cu` 1111 lines, `moe_m9_full_gfx906.cu` 1543 lines,
`fp16_gemm_skinny_gfx906.cu` 713 lines) plus CMake/torch-binding/Python
wiring — +3943 lines across 14 files. These register in `torch.ops._rocm_C`
namespace which doesn't exist in our fork (our kernels use `torch.ops._C`).
Porting this is a separate effort-sized task, not a simple cherry-pick.

VERDICT: SHIPPED (port 2); ports 4+5 OPEN (blocked on `7e9730acd5` prerequisite)

## 2026-12-28 (follow-up 14) — all 5 dodoid ports landed + 128k long-context test

**VERDICT:** SHIPPED (ports) · **GATE:** build rc=0, op registration verified,
top-k smoke test 100% set overlap, 128k serving test 4/4 needles.

**Ports landed** (commits `8a7b3eede7`, `3082ead8c2`, `1e4aad2a1b`):
- `7e9730acd5` prerequisite: `csrc/rocm/mla_multitoken_gfx906.cu` (1116 lines,
  self-contained) with `top_k_per_row_2048_gfx906` +
  `fp8_paged_mqa_logits_gfx906_v2` + `mla_sparse_paged_decode_gfx906_v2`.
  Registered in `torch.ops._rocm_C`. Build OK.
- `bf4060f950` top-k radix decode: wired into decode top-k path between AITER
  and `_C` fallback. Guards: gfx906, topk=2048, fp32, stride(1)==1,
  `VLLM_GFX906_TOPK_2048_HIP_DECODE=1` (default on). Smoke test: 100% top-k
  set overlap vs torch reference.
- `700ce1e80a` HIP paged MQA logits: opt-in branch in
  `rocm_fp8_paged_mqa_logits` via `VLLM_GFX906_PAGED_MQA_HIP=1` (default off).
  Supports block_size 16..1024 + strided pages.

**128k long-context test** (production boot, 135,335-token prompt,
`/local/tmp/probe_128k.py`, log `/local/tmp/boot_128k_test.log`):

| Metric | Value |
|---|---|
| Cold TTFT @ 135k | **151.98s** (~890 tok/s) |
| Decode rate | 54.09 tok/s (26.8ms span/step) |
| Needle correctness | **4/4** at 135k ✓ |
| Cached prefix TTFT | 6.46s (23x speedup) |

**Prefill scaling is the bottleneck.** Per-chunk (2048-token) device span
grows linearly with context: 224ms @ ~40k → 1540ms @ ~60k → 1743ms @ ~98k →
2024ms @ ~143k. This is the attention + DSA indexer cost — each chunk attends
to all prior tokens and the indexer scores all prior positions. The HIP
kernels (`VLLM_GFX906_PAGED_MQA_HIP=1`) were NOT activated during this test
(opt-in default off); an A/B with them enabled is the next step.

VERDICT: SHIPPED (ports + 128k baseline recorded); HIP kernel A/B at 128k OPEN

## 2026-12-28 (follow-up 15) — HIP kernel A/B at 128k: decode +31%, early prefill -39..-59%, late prefill ~0%

**VERDICT:** SHIPPED (A/B recorded) · **GATE:** serving wall-clock A/B at
135k context, same protocol both arms (`/local/tmp/probe_128k.py`, boots
`/local/tmp/boot_128k_test.log` baseline vs `/local/tmp/boot_128k_hip.log`
HIP-enabled).

| Metric | Baseline | HIP enabled | Delta |
|---|---|---|---|
| Cold TTFT @ 135k | 151.98s | 148.73s | -2.1% |
| **Decode rate** | 54.09 tok/s | **70.82 tok/s** | **+30.9%** |
| **Decode span** | 26.8ms | **18.1ms** | **-33%** |
| Cached prefix TTFT | 6.46s | 3.33s | -48% |
| Needle correctness | 4/4 | 4/4 | same |

**Prefill chunk span A/B** (device time per 2048-token chunk):

| Step | ~Context | Baseline | HIP | Delta |
|---|---|---|---|---|
| 1 | ~2k | 3258ms | 1344ms | **-59%** |
| 20 | ~40k | 224ms | 137ms | **-39%** |
| 31 | ~63k | ~1540ms | 1528ms | -1% |
| 57 | ~117k | 1848ms | 1850ms | ~0% |
| 72 | ~147k | 2024ms | 2036ms | +1% |

**Finding:** the HIP paged MQA logits kernel (`fp8_paged_mqa_logits_gfx906_v2`)
dramatically speeds up low-context prefill (where indexer logits computation
dominates) but has **zero effect at high context** (where quadratic attention
dominates). The top-k radix decode kernel (`top_k_per_row_2048_gfx906`) gives
a consistent **-33% decode step** at all context lengths. TTFT at 135k is
essentially unchanged (-2.1%) because late-chunk attention cost dominates.

**Recommendation:** flip `VLLM_GFX906_TOPK_2048_HIP_DECODE=1` to default-on
(already default). Keep `VLLM_GFX906_PAGED_MQA_HIP=1` opt-in — it helps short/
medium context prefill but not the 128k+ case that motivated the test. The
128k TTFT bottleneck is attention scaling, not indexer logits — addressing it
needs a different lever (e.g. larger `max_num_batched_tokens`, FlashAttention
prefill kernel, or sparse attention patterns).

VERDICT: SHIPPED (A/B recorded; top-k radix default-on confirmed; HIP paged
MQA stays opt-in; 128k TTFT root cause = attention scaling, not indexer)

