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

> Archive passes 2 (2026-12-23) and 3 (2026-12-24): all 2026-12-22
> and 2026-12-23 campaign sections moved to
> [`DEVLOG-mistral5-nemochonk-archive-2026-12-23.md`](DEVLOG-mistral5-nemochonk-archive-2026-12-23.md);
> 2026-12-21 sessions are in `...-archive-2026-12-21.md`. This file now
> holds only the 2026-12-24 entries plus new ones.


> Settled 2026-12-23 sections (custom-AR default-on, Gate-GEMM port,
> slice-to-real-tokens port, night-2/night-3 sessions) live in
> [`DEVLOG-mistral5-nemochonk-archive-2026-12-23.md`](DEVLOG-mistral5-nemochonk-archive-2026-12-23.md).


## 2026-12-24 — OpenAI-style tool calls enabled on the 256k boot (config gap, not a bug)

**VERDICT:** SHIPPED · **GATE:** live probe before/after on port 8320
(`--enable-auto-tool-choice --tool-call-parser mistral`, commit 2a26108e4a).

An agent (pi) reported tool calls arriving as Mistral `[TOOL_CALLS]…` text in
`content` with `tool_calls: null`. Reproduced on the running server
(content=`[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}`, tool_calls=null) —
the boot script set no tool parser. Added `--enable-auto-tool-choice
--tool-call-parser mistral` to `_boot_nemochonk_256k_vision.sh` (parser
registered as `mistral` → MistralToolParser, `vllm/tool_parsers/__init__.py`;
flags at `vllm/entrypoints/common/cli_args.py:130,136`), restarted, and the
same probe now returns `tool_calls=[{id, type: function, function:
{name: get_weather, arguments: "{\"city\": \"Paris\"}"}}]`. Without a parser,
raw text in content is vLLM's intended behavior — operator config gap.

Open follow-up seen during retest: 6 requests from the agent host failed with
`grammar rejected tokens [0]` (constrained decoding engaged — host-timer shows
a `grammar_bitmask` region) while most requests return 200; a
`response_format: json_object` probe did NOT reproduce it, so the failing
requests likely carry `json_schema` response_format or strict tool schemas.
Reasoning `[THINK]…[/THINK]` also still rides in `content` (separate
reasoning-parser knob if wanted).

VERDICT: SHIPPED

## 2026-12-24 — Sparse-MQA torch fallback OOM at long context: fixed by KV-slicing (commit c23a033fce)

**VERDICT:** SHIPPED · **GATE:** `test_fp8_mqa_logits_torch_large_shape_bounded_memory`
(captures the before/after below) + numerical probes.

An agent load (~100 requests, concurrent image prefills) OOM-killed the 256k
boot at 07:16 UTC: workers died allocating 2.0–2.5 GiB in
`fp8_mqa_logits_torch` (`vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`),
the pure-torch fallback that `rocm_fp8_mqa_logits` takes on this box (no
AITER installed). Root cause: the fallback materializes two [H, M, N] fp32
tensors (score, then relu×weights) — H× the [M, N] output that the indexer
chunk splitter budgets via `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (512 MB) —
so a budget-compliant chunk still peaked at ~4× budget and OOMed once
concurrent prefills filled the sizer's transient headroom (2.09 GiB free at
death; torch capped at 22.25 GiB by the extensible-KV sizer).

Fix: above the budget, compute the same equations in KV slices
(`_fp8_mqa_logits_torch_sliced`), peak = output + one ~64 MiB slice; at or
under the budget the monolithic path is untouched. Evidence:
- base FAILS the new test: "peak 1696 MiB exceeds output 128 MiB + 256 MiB
  slack" (M=256 H=4 N=131072); fixed passes (peak 250 MiB).
- Output bitwise-identical to the monolithic reference at M≤256 shapes
  tested; at M=2048 N=131072 max abs diff 4.8e-7 (fp32 ulp) with identical
  topk-2048 sets in 2048/2048 rows; peak 1.1 GiB vs 12.5 GiB monolithic.
- Also narrowed the test module's AITER gate to the AITER-dependent test —
  the module-level skip was silencing pure-torch tests on AITER-less ROCm
  boxes (this one; AITER is not installed here, so the torch fallback is
  the only path that runs in production on this stack).

VERDICT: SHIPPED

## 2026-12-24 — Grammar-reject HTTP 500s: guidance+lark routing root-caused; graceful-stop fix shipped; debug-print artifact documented

**VERDICT:** SHIPPED (fix) · **GATE:** `test_grammar_reject_stops_request_with_partial_output`
in `tests/v1/core/test_scheduler.py` — fails on base
(`assert FINISHED_ERROR == FINISHED_STOPPED`), passes with the fix; 5/5
grammar scheduler tests green; clean-boot probe matrix pending at write time.

Symptom: agent (pi) requests carrying `response_format` (esp. with images)
returned HTTP 500; the clean-server log showed `grammar rejected tokens [0]`
→ `FINISHED_ERROR`. Investigation findings:

1. **Routing**: with `--tool-call-parser mistral` on a tekken tokenizer,
   `MistralToolParser.adjust_request` (`vllm/parser/mistral.py`) injects a
   mistral-common **lark grammar** into every tools/response_format request
   (`structured_outputs = StructuredOutputsParams(grammar=lark)`), and
   `SamplingParams._validate_structured_outputs` routes lark+tekken+`auto`
   to the **guidance** backend (`vllm/sampling_params.py` ~1390). So
   structured output on this server is llguidance enforcing mistral chat
   grammars — not xgrammar JSON schemas. Schemas with xgrammar-unsupported
   features (pattern+length bounds) also fall back to guidance under `auto`.
2. **Grammar shape**: mistral-common chat grammars permit free text
   (`content: (/(.|\n)+/)+`, `think: <[34]> content <[35]>`); llguidance
   masks in those states allow ~260k/262144 tokens but exclude nearly all
   special tokens (fresh state allows only `[TOOL_CALLS]`=9, `[THINK]`=34).
   Mask/accept consistency fuzz: 0 mismatches in ~12k mask-allowed tokens
   across 3 states; token 0 (`<unk>`) is mask-excluded AND accept-rejected.
   Consequence: `response_format` is only softly enforced for this model —
   the model may legitimately ramble `[THINK]` free text instead of JSON.
3. **Instrumentation artifact (lesson)**: our GDBG debug print called
   `list(tokens_to_mask)` where `tokens_to_mask` is a lazy
   `chain(req_tokens, (-1,))` — consuming the iterator so the fill loop ran
   zero iterations, bitmask rows stayed at init -1 (all-ones), the model
   free-ran, and the post-hoc accept rejected → 500. All v5–v8
   "deterministic repros" were contaminated by this; without the env var the
   same code writes real masks (verified in-process through the full
   `StructuredOutputManager` path). Never consume lazy iterators in debug
   prints.

Fix (`vllm/v1/core/sched/scheduler.py`, `update_from_output`): a post-hoc
grammar reject now stops the request **gracefully** — `FINISHED_STOPPED`,
finish_reason "stop", partial output kept, warning log — instead of
`FINISHED_ERROR` → HTTP 500. Rejects are reachable in production (permissive
free-text grammar states, spec-decode mask timing), and losing the whole
response to an internal error helps no one. Existing test
`test_abort_request_when_structured_output_fsm_cannot_advance` renamed to
`test_grammar_reject_stops_request_with_partial_output` with updated
assertions (status/finish_reason); failure-before-fix shown above.

## HYPOTHESIS — clean-server reject mechanism under agent load

If the model sampled mask-excluded token 0 on the *clean* server (no debug
env), then a stale/all-ones bitmask row was applied to an active logit
position — candidate: spec-decode deferred-step mask timing
(`has_structured_output_spec_decode` path in `vllm/v1/engine/core.py`), where
the bitmask can be computed before draft tokens are known while the worker
has draft+bonus logits. Not reproduced locally (single-request steps align);
Fix B makes any such reject non-fatal regardless.

**GATE:** after the clean reboot, run the agent-style concurrent probe
matrix; grep for `Grammar rejected tokens` warnings.

VERDICT: SUPERSEDED — resolved by the 2026-12-24 entry below (commit
b4907184f9): the mask rows were applied correctly all along; the sampled
token 0 came from **NaN logits** (fp16 overflow in the last vision block →
NaN image embeddings), which break the rejection sampler's block argmax.
The spec-decode-timing suspect is refuted; the allow-all bonus row was a
real but secondary gap, also fixed in the same commit.

VERDICT: SHIPPED

### v9 clean-boot verification (2026-12-24, commit 654bfe9eba)

Clean boot (no debug env) + probe matrix (`/local/tmp/probe_matrix_v9.sh`):
text+tools+response_format 200; tool-call probe 200 with parsed
`tool_calls=[{...}]`; image+response_format (OOD test image) **200** (was a
deterministic 500 on the debug-contaminated boots); plain image 200; 8-way
parallel image+response_format **all 200**. Log shows 10 `Grammar rejected
tokens [0]` **warnings** — all on image requests — each now a graceful stop
(finish_reason "stop", partial output) instead of HTTP 500. Local state-walk
of the mistral chat grammars (plain/tools/tools+rf) finds **no state where
token 0 (`<unk>`) is mask-allowed**, and mask/accept agree on every token
tested — so the live `<unk>` sampling means the bitmask row applied to that
logit position was stale/missing (spec-decode deferred-step timing was the
prime suspect at the time; **refuted by the b4907184f9 root cause below** —
the rows were fine, the logits were NaN). Image requests reject ~1–2 steps
in, text requests never did). Also established: with `--tool-call-parser mistral` **every** request
gets a mistral-common lark grammar (plain requests included —
`tool_choice:"none"` + `response_format:{"type":"text"}` still yields
`start: body; body: think? content`), so all generation on this server runs
under llguidance. Output-quality consequence: OOD images get early graceful
stops with junk content; in-distribution images (agent's own) untested.
## 2026-12-24 — Image-request `<unk>`/500 root cause: fp16 overflow in the LAST vision block (ported from dodoid 2ff1df9bf0); bonus-row grammar mask fix shipped

**VERDICT:** SHIPPED · **GATE:** clean boot v15 + probe matrix — 0 `Grammar
rejected` warnings (v9: 10), coherent vision descriptions, tool calls parsed,
8/8 concurrent image+rf HTTP 200.

**Symptom.** Agent traffic via `pi`: simple images answered correctly,
structured images failed (HTTP 500 before Fix B, graceful stop after). Every
image request emitted token 0 (`<unk>`) 1–2 decode steps in; text requests
never did.

**Instrumentation campaign (v10–v14 boots, all reverted before commit).**
GDBG prints across scheduler / structured_output / worker / engine core:
1. The MTP drafter proposes illegal token 0; the deferred path schedules it
   untrimmed; the fill loop marks the draft grammar-invalid.
2. Upstream filled every row past an invalid draft with an allow-all bitmask
   ("rejection sampling handles grammar violations") — including the BONUS
   row, which the sampler reaches directly. Fixed in
   `vllm/v1/structured_output/__init__.py`: rows past an invalid draft keep
   the current-state mask, with an all-zeros → allow-all fallback (avoids
   all-(-inf) logits rows). Regression test
   `test_rows_after_invalid_draft_stay_constrained` (xgrammar+guidance ×
   invalid-draft/padding) fails on base (`assert 'CCU' == 'CCC'`) and passes
   with the fix; 7 existing flow expectations updated U→C after invalid
   drafts/padding, each new pattern verified row-by-row against
   `_get_constraint_bounds` semantics. Terminated-grammar rows unchanged
   (the `is_terminated` check inside `_fill_bitmasks` still yields full mask).
   Full `tests/v1/structured_output/` suite: exactly the 8 pre-existing
   xgrammar-version-drift failures that also fail on base (lark backend,
   PR42904, PR58067, stop-tokens) — no new failures.
3. Post-mask readback on the live server proved the mask kernel DOES write
   (token 0 = -inf on every active row) — the earlier "mask not applied"
   hypothesis was wrong; token 0 was still sampled anyway.
4. The same readback showed **NaN in the logits** (token 1123) on image
   requests only. One NaN hidden state poisons the whole logits row (matmul
   propagates NaN to every vocab position); with an all-NaN row every
   vocab-block max is NaN, `_insert_resampled_kernel` maps NaN block maxes to
   -inf, `tl.argmax` over all-(-inf) returns block 0, and the block-0 argmax
   with NaN present yields token 0. The kernel already carries the comment
   "NaN max values (from NaN target logits) make tl.argmax return an
   out-of-range block index" — NaN logits are a known hazard on this stack.

**Root cause (found via the user's dodoid-fork hint, commit 2ff1df9bf0).**
With `--dtype float16` the Mistral Large 5 vision tower overflows fp16 at its
FINAL block: layer 29 down_proj output reaches ~8.8e4 against fp16's 65504
ceiling (gate_up ~3.4e2, activation ~1.4e4; layers 0–28 stay under ~1e3; the
same burst appears in fp32, so it is the checkpoint's outlier structure, not
a kernel). The inf survives into the pre-projector RMSNorm → NaN image
embeddings → NaN hidden states → NaN logits → the token-0 mechanism above.
Small/uniform images stay finite, which is why some probes looked fine. Our
checkpoint's params.json has the identical tower (30 layers,
`add_pre_mm_projector_layer_norm=true`, patch_merge).

**Port.** `Mistral5ForConditionalGeneration` (amd) subclasses
`PixtralForConditionalGeneration`, so the fix lands in shared code:
- `pixtral.py` `__init__`: when model dtype is float16 and a pre-projector
  norm exists, run `vision_encoder.transformer.layers[-1]` and
  `pre_mm_projector_norm` in float32; record `_vision_out_dtype`.
- `pixtral.py` `_process_image_input` + `project_packed_image_features`:
  cast normalized features back to the model dtype right after the norm.
- `pixtral.py` `Transformer.forward`: cast the input to each layer's
  parameter dtype (the fp32 last block gets fp32 activations).
- `mm_encoder_attention.py` `forward_cuda`: fp32 queries fall back to SDPA
  (fused kernels incl. the gfx906 Q8 ViT FA are fp16/bf16-only). Guarded on
  `== float32` (not dodoid's `!= float16`) so bf16 boots keep their fused
  path. Layers 0–28 stay fp16 on the gfx906 ViT FA.

**Gate evidence (v15 clean boot, no debug env, `/local/tmp/boot_nemochonk_256k_v15.log`).**
Probe matrix (`/local/tmp/probe_matrix_v9.sh`): text+tools+rf 200 coherent;
tool-call probe 200 with parsed `tool_calls` (get_weather/Paris); image+rf
200 describing the test image ("white background, number 42 at upper left");
plain image 200 ("red triangle large"); 8-way concurrent image+rf all 200
with coherent per-image descriptions (one even cites pixel coordinates).
`grep -c "Grammar rejected"` = **0** (v9 boot: 10, all image requests).
finish_reason "length" on short-max_tokens probes is the thinking budget,
not a fault.

**Also noted in the dodoid fork (not ported):** commit 846470cb75 (async-
scheduler draft validation for structured outputs) fixes a different bug —
acceptance collapse under async scheduling + spec decode; our boot uses the
sync scheduler, so it is parked, not ported.

VERDICT: SHIPPED

## 2026-12-24 (follow-up) — Dodoid-fork sweep for further fixes in the vision/grammar/sampling/indexer areas

**VERDICT:** NEUTRAL — one fix ported (vision fp32, b4907184f9); four other
candidate fixes checked and shown not to apply to this fork; no new ports.

Swept dodoid `project-906` history (567 commits, remote `dodoid`) for fixes
touching the code parts of the `<unk>`/500 bug and its neighbors:

1. **Vision tower fp16 overflow (2ff1df9bf0, 10fbb5d33c)** — the root cause;
   ported and verified (entry above). VERDICT: SHIPPED.
2. **Mistral parser vs mistral-common 2.0 (55df90b4a2, 336ad613e5)** — their
   `get_lark_from_jinja` signature handling fixes HTTP 400 on every tools
   request under mistral-common >= 2.0. We run mistral_common **1.13.1** and
   tool probes pass; not applicable now, required if we ever bump
   mistral-common to 2.x. VERDICT: NEUTRAL (parked note).
3. **Async-structured spec draft validation (846470cb75)** — fixes acceptance
   collapse under async scheduling + PP (their `num_acceptable_drafts` →
   worker `grammar_invalid_drafts` plumbing, 8 files). We run the sync
   scheduler; not applicable. VERDICT: NEUTRAL (parked).
4. **Indexer K cache layout (dd18712e01, 772bdd74f9)** — their paged
   indexer-logits path defaulted `use_preshuffle = block_size > 1` while the
   Mistral-5 cache is written flat, scrambling top-2048 above 2048 tokens
   (needle recall broke at 5.6k). **Verified NOT ours, empirically**: live
   needle probes on the v15 server recall 2/2 codes at ~8.2k tokens and 3/3
   at ~12.3k tokens (their failure regime). Our mistral5 AMD indexer uses
   self-addressed 64-token pages with explicit `cache_layout="NORMAL"`; the
   shared op's `indexer_k_cache_is_shuffled(block_size)` default is not on
   our production path (our boot even forces attention block size 320, which
   would have triggered their bug hard). VERDICT: NEUTRAL (tested).
5. **`fp8_mqa_logits_tiled` fp16 clamp (c9578cca57)** — their tiled kernel
   narrowed all inputs to fp16, clamping bf16/fp32 scores at 65504 → +inf →
   silent wrong top-k. That kernel is theirs; we never ported it (our file
   has only `fp8_mqa_logits_torch`, which narrows to **bf16** — full fp32
   exponent range, e4m3 exactly representable — and is not on the mistral5
   production path). VERDICT: NEUTRAL (not our code).
6. **Their grammar fill-loop design** (their `structured_output/__init__.py`):
   on a rejected draft they copy the last-valid-state row to later rows —
   same semantics as our b4907184f9 fix, implemented by row-copy; on -1
   padding they still fill allow-all but invalidate those draft positions
   worker-side (`grammar_invalid_drafts`). For our sync-scheduler path the
   constrained-rows fix covers the same ground without the scheduler→worker
   RPC plumbing; the invalidation machinery targets their async+PP config.
   VERDICT: NEUTRAL (equivalent covered).
7. Perf items in 55df90b4a2 (ROCm Triton gating, `_gdp_gates_kernel`,
   `LocalArgmaxMixin` draft head, GEMV M4 single-pass): overlap our own
   campaign; `dense_gemv_f32_m` (fp32 lm_head) was already ported by us
   (23858b3dbc) and `use_local_argmax_reduction` is in our boot config.

VERDICT: NEUTRAL

## 2026-12-24 (follow-up 2) — the 8 pre-existing structured_output test failures were venv drift, not code: xgrammar 0.2.3 installed vs the repo pin 0.2.9

**VERDICT:** SHIPPED (environment fix; no code or test changes) · **GATE:**
`tests/v1/structured_output/` **385 passed, 0 failed** after aligning the venv
to the pin (was 8 failed); live v16 boot re-verified (probe matrix all 200,
tool calls parsed, 0 grammar rejects, needle 3/3 at ~12k tokens).

- Root cause: the venv had **xgrammar 0.2.3** while the repo pins
  **xgrammar == 0.2.9** (`requirements/common.txt:33`,
  `requirements/test/rocm.txt:8064`). 0.2.3 removed `Grammar.from_lark` /
  `GrammarCompiler.compile_lark` (6 tests: the lark file + stop-tokens) and
  regressed `propertyNames`+`additionalProperties` enforcement and
  `disable_any_whitespace` (2 tests: PR42904/PR58067 regressions). Upstream
  v0.36.0 carries the same `from_lark`/`compile_lark` calls — code and tests
  were written against the pin, so the tests were right and the environment
  was wrong. No skips/xfails/threshold changes were added.
- Fix: `uv pip install xgrammar==0.2.9` (pulls apache-tvm-ffi 0.1.16).
- Gate evidence: full suite 385 passed / 3 xfailed / **0 failed**; lark +
  stop-token files 18 passed; scheduler grammar tests 4 passed; the b4907184f9
  bonus-row regression test 4 passed.
- Live: server rebooted onto 0.2.9 (v16 boot,
  `/local/tmp/boot_nemochonk_256k_v16.log`) so the running config matches the
  pin; probe matrix all 200 with parsed `tool_calls` and coherent vision,
  8/8 concurrent image+rf 200, `Grammar rejected` count **0**, needle 3/3 at
  ~12k tokens (finish: stop). Note: with `--tool-call-parser mistral` every
  request's lark grammar routes to llguidance, so xgrammar is not on this
  boot's production path — the reboot is for config consistency, and the
  re-verification confirms no behavior change.
- Tracking: DCP scope decision → issue #101; performance campaign (parked
  per maintainer direction) → issue #102.

VERDICT: SHIPPED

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
