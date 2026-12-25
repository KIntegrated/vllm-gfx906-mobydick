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

> Archive passes 2-5 (2026-12-23..24): all 2026-12-21..24 sections before
> follow-up 3 live in `DEVLOG-mistral5-nemochonk-archive-2026-12-21.md`,
> `...-archive-2026-12-23.md` and `...-archive-2026-12-24.md`. This file
> holds follow-ups 3+ only. Pass 6 (2026-12-25) condensed this header.

## 2026-12-24 (follow-up 3) — `--reasoning-parser mistral` on the 256k boot: [THINK]…[/THINK] moves from content to the `reasoning` response field

**VERDICT:** SHIPPED (boot-script config) · **GATE:** v17 boot probes —
content free of [THINK] markers, `reasoning` populated, tool calls parsed,
image+rf clean JSON, 0 grammar rejects, needle 3/3 at ~12k.

- Symptom (agent via `pi`): the model's [THINK]…[/THINK] block (tekken
  special tokens 34/35) landed in `message.content` as literal text.
- Fix: added `--reasoning-parser mistral` to
  `docs/gfx906/_boot_nemochonk_256k_vision.sh` next to the existing
  `--tool-call-parser mistral`. Both flags derive from the same
  `MistralParser` ParserEngine (auto-detects the special-token reasoning
  encoding from the vocab); `adjust_request` is guarded by
  `request._grammar_from_parser`, so the two parsers do not double-inject
  the lark grammar.
- **Field-name caveat:** this API line (upstream v0.36.0 included) emits the
  reasoning block as **`reasoning`**, not `reasoning_content` — the latter is
  deprecated and only accepted on the *request* side (protocol.py
  `_normalize_messages_before`). Clients reading only `reasoning_content`
  (e.g. OpenRouter-style consumers) will not see the block until they read
  `reasoning` too or the server adds an alias field.
- Gate evidence (v17, `/local/tmp/boot_nemochonk_256k_v17.log`): complex
  text request → `reasoning` 1749 chars + clean 201-char answer in content;
  mid-think truncation (cap 120) → partial thinking preserved in `reasoning`
  (629 chars), content empty (answer not started — correct); tool call →
  `reasoning` 157 chars + parsed get_weather({"city":"Paris"}); image+rf →
  `reasoning` 1021 chars + clean JSON content, finish stop; needle 3/3 at
  ~12k (finish stop); `Grammar rejected` count **0**.

VERDICT: SHIPPED

## 2026-12-24 (follow-up 4) — "c=1 at 18-30 tok/s" was a logger-metric misread; the real gap is TTFT (prefill), not decode

**VERDICT:** OPEN (prefill/TTFT campaign characterized, fixes not yet tried) ·
**GATE:** controlled streaming probes on the v17 256k boot
(`/local/tmp/boot_nemochonk_256k_v17.log`), exact token counts via tekken.

- **c=1 decode is healthy — no defect.** Direct streaming probes
  (`stream:true`, per-chunk arrival times): 2,667-token prompt → TTFT 3.4 s,
  decode intervals **median 23 ms** (~80 tok/s at MTP acceptance 1.88);
  34,207-token prompt → TTFT 55.4 s, decode intervals **median 28 ms, max
  120 ms** (~65 tok/s). Matches the devlog c=1 records (66.4 → 79.5 → 81.4
  tok/s at maxlen 8192). The "18-30 tok/s" figure came from vLLM's
  `Avg generation throughput` logger lines — 10-s **interval** averages that
  dilute across idle gaps between agent requests. Not a decode rate.
- **Logger-metric caveat (upstream behavior, not a fork bug — do not quote
  these lines as rates):** `Avg prompt throughput` is structurally meaningless
  for chunked prefill. `IterationStats` is only built on steps that emit
  request outputs (llm_engine.py:370) and `prompt_token_stats` is only updated
  when a request leaves prefilling (metrics/stats.py `update_from_output`,
  `is_prefilling` branch), where `prefill_stats` carries the request's
  *entire* accumulated prompt. Measured: 0.0 tok/s in every interval during a
  55-s prefill, then 3422.1 tok/s (= the whole 34,207-token prompt) in the
  single final interval. Same dilution class as the generation-throughput
  misread.
- **The real client-timeout cause is TTFT.** 2,667 tok → 3.4 s (784 tok/s
  effective); 34,207 tok → **55.4 s idle / 129.8 s under concurrent agent
  load** (617 tok/s). Agents sending long contexts hit client-side first-token
  timeouts; decode after the first token is fine.
- **Prefill mechanics:** `max_num_batched_tokens=2048` is **forced by the
  speculative-decoding settings** (boot log warning: "set to 2048 based on the
  speculative decoding settings. This may lead to suboptimal performance.
  Consider increasing max_num_batched_tokens..."). So a 34k prompt = ~18
  chunks × ~3.1 s. Step timers during prefill: GPU span 2.5-4 s/chunk +
  `gen_draft` 0.3-0.44 s (the MTP drafter prefills every chunk too, ~10-15%
  overhead), host phases tiny. Per-chunk time **grows with context**: ~1.7 s
  @2.7k ctx vs ~3.1 s @34k ctx → a context-dependent attention+indexer
  component roughly doubles chunk cost at 34k.
- **Next candidates (roadmap/issue #102, not yet tried):** A/B raising
  `max_num_batched_tokens` (8192) against the spec-decode cap; client-side
  first-token timeout config in pi; prefill-geometry kernel work (sparse-MQA
  prefill M=512 was 10x slower than dodoid's HIP in the D906-8 microbench —
  launch-regime evidence; indexer cost at long context unmeasured).

VERDICT: OPEN

## 2026-12-24 (follow-up 5) — prefix caching flipped ON for the 256k boot (v18): 32x repeat-prefix TTFT, no corruption

**VERDICT:** SHIPPED (boot-script config) · **GATE:** v18 boot probes —
repeat-prefix TTFT, needle-under-cache-reuse correctness, decode health
(`/local/tmp/boot_nemochonk_256k_v18.log`, probe `/local/tmp/prefix_cache_probe.py`).

- **Why it was off:** `--no-enable-prefix-caching` was inherited from the
  ablation boot recipe (measurement hygiene: repeated prompts must not hit
  cache across arms) and copied into the production script without a
  production justification. Flipped to `--enable-prefix-caching` per Kevin.
- **Why it is safe for this model:** the DSA indexer K-cache lives in the
  same unified KV blocks as attention KV (MLAAttentionSpec packed hybrid
  layout, `amd/indexer.py` `packed_hybrid_block_size`), so prefix reuse
  carries indexer state too — no separate cache to go stale. Engine also
  auto-set `prefix_cache_retention_interval` to dense checkpointing
  (hybrid + EAGLE-speculative default, boot log 19:31:28).
- **Measured (v18, TP=4, MTP k=1, maxlen 262144):**
  - identical 34,221-token prompt twice: **57.4 s → 1.8 s wall (32x)**;
  - multi-round A then A+B: 1.5 s (A alone cold 3.4 s);
  - needle facts at 3 positions of a shared ~28.5k prefix, asked as
    separate cache-reusing requests: **3/3 correct, ~2.0-2.4 s each**
    (cold control 35.8 s) — cached attention + indexer give correct
    retrieval, no silent wrong answers;
  - cross-request sharing confirmed: a modified-prefix control request
    hit cache on the identical filler blocks;
  - decode health unchanged: 20 ms median streaming intervals; QA 4/4;
    tool call `get_weather({"city":"Paris"})` parsed; reasoning field
    populated; 0 ERROR/Traceback/Grammar-rejected in the v18 log.
- **Caveats:** response `usage` exposes no `cached_tokens` field on this
  API line (only prompt/completion/reasoning_tokens) — cache hits are
  evidenced by TTFT deltas, not accounting. Single long-prompt TTFT is
  unchanged (~55 s cold at 34k); the win is for multi-round agent traffic
  that re-sends the conversation each turn (only the suffix prefills).
  Probe design note: with `--reasoning-parser mistral`, small max_tokens
  budgets are consumed by thinking and return empty content — use >=256.

VERDICT: SHIPPED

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
