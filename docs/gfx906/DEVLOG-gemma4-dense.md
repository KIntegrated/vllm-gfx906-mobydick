# Gemma-4-31B dense on one MI50 — plain-AWQ rail loads; TP=1 is KV-starved

> `gfx906/v0.32.1` · models `QuantTrio/gemma-4-31B-it-AWQ` (plain AWQ 4-bit g64)
> and `google/gemma-4-31B-it-qat-w4a16-ct` (CT W4A16 g32, official QAT) ·
> 2026-10-31 · roadmap `P0` (dense bring-up, MTP vehicle)

**VERDICT:** `OPEN`

**GATE:** serving over HTTP, TP=1, `HIP_VISIBLE_DEVICES=0`, `--dtype float16`,
util 0.90, `--max-model-len 4096`, bt4096, `--max-num-seqs 4`, graphs
`[1,2,4]`, client-side timing only.

---

## HYPOTHESIS

The dense 31B is the right vehicle for the Gemma-4 MTP work (the A4B MoE is
already 67.8 t/s, so MTP buys little there). If it fits one card and loads on a
rail we already accelerate, the MTP arm can be measured on TP=1.

## What was done

- Downloaded both candidate formats to local disk (not the NFS HF cache):
  `QuantTrio/gemma-4-31B-it-AWQ` (plain `quant_method: awq`, 4-bit, group 64,
  `zero_point: true`, 19.1 GiB) and `google/gemma-4-31B-it-qat-w4a16-ct`
  (compressed-tensors W4A16, group 32, symmetric, no zp, 21.7 GiB), plus
  `google/gemma-4-31B-it-assistant` and its QAT counterpart (928 MB each).
- Served the AWQ arm at util 0.90 with `--max-model-len 8192` (fails) and then
  4096 (serves). Logs `/local/tmp/serve_gemma4_31b_awq*.log`.
- Measurements: text control + coherence, 256-token decode at ~40-token context,
  128-token decode at ~2 k, fresh-nonce 3.8 k prefill.

## Evidence — FOR

- **It loads and serves on the gfx906 AWQ rail.** Weights `19.765 GiB` in
  **6.97 s** from `/biglocal` (local disk, no NFS stall); architecture
  `Gemma4ForConditionalGeneration`, `TRITON_ATTN` forced as for the MoE
  (heterogeneous 256/512 head dims), quality answers correct and coherent
  (`Paris`; a correct Rayleigh-scattering explanation).
- Config as expected for the dense model: 60 layers (full attention at
  5/11/17/23/29/35/41/47/53/59), hidden 5376, 16 q / 16 kv heads (sliding,
  hd 256) and 4 global kv heads (full, hd 512), `attention_k_eq_v`,
  `final_logit_softcapping 30`, window 1024.

| measurement | value |
|---|---|
| decode, ~40-token context | **26.6 t/s** (ITL 37.6 ms) |
| decode, ~2 k context | **19.3 t/s** (ITL 51.7 ms) |
| prefill, fresh 3.78 k prompt | **177 tok/s** (TTFT 21.3 s) |
| KV pool at util 0.90 / maxlen 4096 | 5.44 GiB = **6,461 tokens** (1.58× a 4096 request) |

## Evidence — AGAINST / limits

- **TP=1 is KV-starved: 862 KB/token.** `--max-model-len 8192` at util 0.90
  cannot boot — one 8192-token request needs 6.89 GiB KV and only 5.44 GiB are
  available (weights + activations + graphs ≈ 23.4 GiB of the 28.8 GiB budget).
  4096 fits with 1.58× concurrency, i.e. a single 4 k request is most of the
  pool. Practical consequence: TP=1 is a *decode-measurement* vehicle
  (≤2 k working context), and any real serving config for this model is TP=2 —
  which halves the weights per card (~9.9 GiB) and restores a large pool.
- Prefill 177 tok/s is 5× slower than the 26B-A4B MoE (868 tok/s) — expected for
  a dense 31B whose attention is on Triton and whose linears are `q_gemm`, but it
  means long-prompt workloads want TP=2 as well.
- The two formats are speed-equivalent — the QAT arm is marginally slower and
  costs ~0.4 GiB more KV:

| arm | rail | decode 40 tok | decode 2 k | KV pool (budget) | coherence answer |
|---|---|---|---|---|---|
| plain AWQ (QuantTrio) | `q_gemm` (auto_awq gfx906 path) | **26.6 t/s** | **19.3 t/s** | 6,461 tok @ util 0.90 / maxlen 4096 | Rayleigh scattering, correct |
| QAT `qat-w4a16-ct` (Google) | Exllama (`CompressedTensorsWNA16`) | 26.0 t/s | 19.0 t/s | 5,993 tok @ util 0.90 / maxlen 3072 | **text-identical** to the AWQ arm |

  Both rails load as configured (`Using ExllamaLinearKernel for
  CompressedTensorsWNA16` on the QAT arm; no zp transform there, symmetric
  no-zp layout) and the 2-3 % gap is at the level of these single-arm
  measurements, so the choice is a *quality* decision, not a speed one:
  `ift_chat_gate.py` top-1 parity plus a small eval decides, and QAT is the
  default bet for 4-bit accuracy.

## Follow-ups

- QAT arm A/B on the same prompts (rail: compressed-tensors → Exllama, no zp
  transform) and `ift_chat_gate.py` top-1 parity between the two.
- Then the MTP arm: `--speculative-config '{"method":"mtp","model":
  "<31B assistant>","num_speculative_tokens":k}'`, k=1→3, interleaved, ≥3 reps,
  ms/step + acceptance (see the P1 plan).
- TP=2 validation of the dense 31B is the real serving question (pool + prefill),
  and it is the same trimmed-capture TP=2 recipe as the other models.

## VERDICT: `OPEN` — the plain-AWQ 31B loads on the accelerated rail and serves
correctly on one MI50, at 26.6 t/s short-context / 19.3 t/s @2 k with a 6.5 k-token
KV pool; TP=2 is required for real contexts, and the QAT arm is still unmeasured.

## 2026-10-31 (later) — MTP spec decode on the dense 31B: a measured LOSS

**VERDICT:** `DEAD-END` (for this stack/model/context — the mechanism is
identified well enough to stop)

**GATE:** serving, TP=1, util 0.90, maxlen 2560, bt2048, `max-num-seqs 4`,
graph mode, text-only (`image/video/audio = 0`), identical prompt across arms
(`prompt_sha1 5c925fdef4ed`, ~2.2 k tokens), 2 reps, client-side ITL only.
Assistant: `google/gemma-4-31B-it-assistant` (0.93 GiB, KV-shared with the
target; `method: mtp`, capture ladder `k+1` multiples).

| arm | decode | ITL | mean acceptance length | per-rep |
|---|---|---|---|---|
| greedy | **19.4 t/s** | 51.5 ms | — | 19.4 / 19.4 |
| MTP k=1 | 9.3 | 108 ms | 1.76 | 9.2 / 9.3 |
| MTP k=2 | 8.9 | 113 ms | **2.35** (per-position 0.80) | 8.8 / 8.9 |
| MTP k=2 + `VLLM_GFX906_GEMMA4_MIXED_ATTN=1` + alias KV | 10.4 | 96 ms | — | 10.4 / 10.4 |

Acceptance is *good* (2.35 of 3 at k=2 — the drafter works); the step costs are
the problem: greedy = 51.5 ms/step, k=2 = 113 ms × 2.35 ≈ 266 ms/step, i.e. a
**k+1-row verify step costs ~3.7× a 1-row decode step**. MTP therefore loses
~2× even though it produces more than two tokens per step.

Candidates for the per-step blow-up (not yet separated):

1. The hd-512 full-attention layers run on `TRITON_ATTN` (D=512 cannot be
   custom-FA'd, FA-COVER-2) and q_len 2-3 is a different tile/path there than
   q_len 1; 10 of 60 layers scan the full context at hd 512 × 4 global KV heads.
2. The dense W4A16 GEMM is optimised for **M=1** (`q_gemm` max-ilp split TU);
   an M=3 verify takes the unflagged path, so a 3-row step is not ~1-row cheap.
   This is the same rail on which the Qwen3.5-27B dense MTP *won* 1.41×, so it is
   probably not sufficient on its own — that model's layers are hd 128, not
   mixed 256/512.
3. Both arms capture FULL and PIECEWISE graphs (10 FULL / 12 PIECEWISE lines
   each), so "spec forces piecewise" is **not** the explanation.

The per-layer-backend arm (mixed CUSTOM sliding + Triton full, alias KV) is the
best MTP configuration measured (10.4 t/s, and TTFT 11.1 s vs 12.9 s = +14 %
prefill), but still 0.54× greedy.

Next if this is ever revisited: attribute a spec step with rocprofv3 per-kernel
time (which family grows: `triton_unified_attention` vs `q_gemm`/Exllama), and
only then consider a q_len>1 dense GEMM path. Until then the dense 31B is a
greedy-decode model on gfx906, and the MTP premise (dense decode is where spec
decode pays) does not hold *at TP=1 with the Triton attention path*.

## 2026-10-31 (final) — TP=2: the dense 31B becomes servable

**VERDICT:** `SHIPPED` (TP=2 is the serving configuration for this model)

**GATE:** serving, `--tensor-parallel-size 2` (both MI50s), util 0.90/card,
maxlen **32768**, bt4096, `max-num-seqs 4`, trimmed capture `[1,2,4]`,
text-only, client-side timing, fork defaults (per-layer attention, alias cell +
inline-quant read path from #75 — the model is 50/60 sliding-window layers, and
the rule fires on it exactly as for the MoE).

| metric | TP=1 (plain AWQ, today) | **TP=2** | delta |
|---|---|---|---|
| weights / card | 19.8 GiB | ~9.9 GiB | — |
| KV pool (maxlen) | 6,274 tok (2,560) | **106,083 tok (32,768)** | 17x tokens, 3.24x concurrency at 32 k |
| prefill 3.8 k | 177 tok/s | **383 tok/s** | **2.2x** |
| decode ~40 tok | 26.6 t/s | **35.8 t/s** | +35 % |
| decode ~2 k | 19.3 t/s | **29.3 t/s** | **+52 %** |
| decode ~7 k | — | 26.4 t/s (ITL 37.8 ms) | — |
| quality | `Paris`, Rayleigh text | **identical text** | — |

Notes:

- TP=2 needs the official amdgpu DKMS driver (present) and SIGTERM+wait teardown;
  the trimmed capture list keeps the capture phase at seconds.
- The `hd 512` full-attention layers stay on `TRITON_ATTN` (5 of 60 → 10 at this
  size), the same documented fallback as the MoE.
- The 7 k point shows the expected context slope (35.8 → 29.3 → 26.4 t/s); TP=2
  with the 106 k-token pool is what makes long context practical at all.
- **Vision at TP=2 is validated** (second run, maxlen 16384, `image: 2`, KV pool
  59,473 tokens): the test image answers `Triangle, circle, rectangle; 42.` and
  the shapes-free control `No shapes or numbers are present.` — i.e. the image
  path is correct at TP=2 on the same per-layer attention + alias KV defaults.

**VERDICT: SHIPPED** — `gemma-4-31B-it-AWQ` at TP=2: 2.2x prefill, +52 % decode
at 2 k, and a 106 k-token pool at 32 k max length, on the fork's default
per-layer attention + window-aware KV policy.

## 2026-10-31 (U30-3 closed) — the asymmetric int8-zp dense checkpoint must stay on Exllama

**VERDICT:** `DEAD-END` for the upstream #54965 rail on this stack (the fork's
symmetric no-zp question is non-applicable, and forcing the Triton WNA16 arm is
9x slower)

**GATE:** serving, TP=1, util 0.90, maxlen 3072, text-only, client-side ITL;
`cyankiwi/gemma-4-31B-it-AWQ-4bit` (compressed-tensors W4A16, **group 32,
symmetric false, zp_dtype torch.int8** -> stored zero points, unlike the MoE
checkpoint), 20 GB.

| arm (kernel selection from the log) | decode ~40 tok | decode ~2 k |
|---|---|---|
| `ExllamaLinearKernel` (default for CT WNA16) | **25.7 t/s** (ITL 38.9 ms) | **19.0 t/s** (52.5 ms) |
| `TritonW4A16LinearKernel` (`VLLM_DISABLED_KERNELS=ExllamaLinearKernel`) | **2.8 t/s** (ITL 355 ms) | not reached |

So the Triton WNA16 rail — the one where upstream **#54965** ("keep skinny GEMM
zero-points packed 4-bit", merged in-tree `dc2e8f1157`) is supposed to pay — is
**9.2x slower** on this checkpoint, exactly the shape of the Ornith-asym-ZP
finding for the MoE (267 ms/token). The upstream optimization cannot help a
kernel that is not the bottleneck in the first place.

Answers for issue #14 (U30-3):

1. **Layouts confirmed**: MoE 26B checkpoint = symmetric, **no** zero points
   (#54965 inert, our no-zp expert kernel serves it); dense 31B AWQ + QAT = one
   asymmetric-with-int8-zp (cyankiwi) and one symmetric-no-zp (QAT-CT).
2. **Dense asymmetric rail**: Exllama (which transforms zp at load) is the only
   usable path — 25.7 / 19.0 t/s, versus 2.8 t/s forced onto Triton.
3. Therefore the upstream #54965 evaluation is **closed as non-applicable**
   rather than "to be measured": there is no configuration on this stack where
   the Triton WNA16 dense arm wins.

Also recorded for the record: the asymmetric checkpoint reads 25.7/19.0 t/s
against the QAT symmetric one's 26.0/19.0 at the same settings, i.e. the
zero-point layout costs nothing on the Exllama rail.

## 2026-10-31 — 31B quality rail: QAT-CT matches the AWQ reference (top-1 exact)

**VERDICT:** `SHIPPED` (either checkpoint is safe; the choice is speed-neutral and
quality-neutral on the shipped gate)

**GATE:** `benchmarks/kernels/gfx906/ift_chat_gate.py`, in-process, TP=1,
util 0.95, the model's own chat template; `BENCH_SAVE_REF` on the plain-AWQ
checkpoint, then `BENCH_REF` on the QAT compressed-tensors checkpoint.

```
AWQ ref:   rc=0  (2 prompts recorded, top1 logprob -0.0 / confident)
QAT check: rc=0  GATE PASS: 2 prompts match (top-1 exact, <= 0.5 nats)
```

So `google/gemma-4-31B-it-qat-w4a16-ct` and `QuantTrio/gemma-4-31B-it-AWQ`
agree on the first token for every prompt in the shipped gate, with logprobs
inside the 0.5-nat tolerance — on top of the earlier speed measurement (26.0 vs
26.6 t/s TP=1, i.e. inside noise). The two rails are interchangeable at this
gate; a wider accuracy eval (MMLU-style) is the only thing that could separate
them and is out of scope for a serving bring-up.

Incidental, recorded per protocol: the first reference run died with
`hipErrorLaunchFailure` during load (2026-10-31 19:20 UTC), the known
load-lottery wedge class — logged in `degradation.md`; the retry was clean.

## 2026-10-31 — TP=2 serving breadth: 231k-token pool, but prefill and B=4 do not scale

**VERDICT:** `OPEN` — capacity is solved, throughput at length/concurrency is not

**GATE:** `vllm serve`, TP=2, util 0.90, **maxlen 131072**, bt4096,
`max-num-seqs 4`, capture `[1,2,4]`, text-only; client-side timing only, long
prompts built with a unique nonce prefix (no prefix-cache hits), rates computed
from the ACTUAL `prompt_tokens`.

| metric | measurement |
|---|---|
| KV pool | **231,521 tokens** at maxlen 131072 (1.77x a 131k request; 15.05 GiB/card available) |
| TTFT 15.5k tokens | 78.3 / 77.5 s -> **198-201 tok/s** prefill |
| TTFT 31.0k tokens | 217.9 / 217.9 s -> **142 tok/s** |
| TTFT 62.0k tokens | 684.3 s -> **91 tok/s** |
| decode B=1 @2k | **27.7 t/s** (ITL 36.4 ms) |
| decode B=4 @2k, aggregate | **20.6 t/s** (per-req 5.8 / 8.1 / 14.0 / 14.0, ITL 72-174 ms) |

Two clear negatives:

1. **Prefill degrades steeply with context** — 383 tok/s at 3.8k (measured
   earlier) -> 200 @16k -> 142 @31k -> **91 @62k**. The dense 31B has no custom
   FA (its 10 hd-512 full-attention layers are LDS-infeasible and the model is
   forced to `TRITON_ATTN`), so this is the Triton unified-attention cost profile
   at long sequence — exactly what upstream **#60317** targets. Until that lands,
   long-prompt workloads on this model want TP=2 *and* patience.
2. **B=4 does not scale**: 20.6 t/s aggregate is *below* the 27.7 t/s single
   request, with a 2.4x spread across the four requests. Capacity is not the
   limit (8k of a 231k-token pool); the candidates are the batched-token paths
   this model has never been tuned for — Triton attention at B=4, Exllama W4A16
   at M=4, LLMM1 fp16 at M=4 for the shared experts/lm_head. Needs a per-kernel
   attribution at B=4 before any fix (the fork's skinny-M kernels gave the 35B
   +14.5 % at N=8, so the same class of work is the likely answer).

Measurement note: a first B=1/B=4 attempt was invalid because a killed 62k-token
request was still in flight on the engine, inflating every ITL; the numbers above
are from a freshly booted, idle engine.
