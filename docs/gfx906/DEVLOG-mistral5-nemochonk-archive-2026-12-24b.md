# DEVLOG mistral5/nemochonk — archive 2026-12-24b

> Entries moved from the live log during archive pass 7 (2026-12-26).
> These are follow-ups 3-5 (2026-12-24): reasoning-parser ship, the
> logger-metric misread diagnosis, and the prefix-caching flip.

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

