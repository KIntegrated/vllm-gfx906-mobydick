# Mistral 5 / NemoChonk archive 2026-12-24 (early sessions)

> Moved from `DEVLOG-mistral5-nemochonk.md` during the 2026-12-24 evening
> archive pass (live log over the 20-25 KB budget). Sections: tool-call parser
> config, sparse-MQA long-context OOM fix, grammar-reject 500s root cause
> (issue #100), clean-server reject hypothesis.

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
