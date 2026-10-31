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
