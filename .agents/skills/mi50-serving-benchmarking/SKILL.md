---
name: mi50-serving-benchmarking
description: Measure vLLM serving (TTFT and decode rate) on this box's 2x MI50 stack so the number is real. Use when asked for t/s, ITL, TTFT or a serving A/B on a vLLM server or on the in-process LLM class — and whenever a "slow" or "fast" result conflicts with a recorded band, or an engine log line is about to be quoted as a throughput figure.
---

# Serving benchmarks that survive review (2x MI50, gfx906)

The number that counts is **client-side**: TTFT (request send → first streamed
token) and **ITL / decode rate** (first token → last token). Everything the
engine prints about throughput is per-step work with inter-step gaps excluded;
it can be wrong by multiples and is not self-consistent (top-level `AGENTS.md`,
`DEVLOG-kv-formats.md`). Bench the metric, not the proxy.

## 1. The measurement that is wrong five different ways

```python
# WRONG — five defects, all seen in one session (2026-10-30)
t0 = time.perf_counter()
r = client.chat.completions.create(...)          # (1) prefill inside the window
dt = time.perf_counter() - t0
tps = r.usage.completion_tokens / dt             # hmm
```

1. **Prefill contamination.** `tokens/wall` over a whole request includes the
   prompt. At 8k prompt vs 1k prompt that alone moves the "decode" rate by 3-4x.
   Split at the first streamed token; report TTFT separately.
2. **Counting chunks, not tokens.** With `--reasoning-parser qwen3` the delta
   field is `delta.reasoning` and it **coalesces several tokens into one
   chunk**. Counting deltas undercounted tokens ~3x and produced a uniform
   "this build is 3x slow" that survived four server reboots and a canary run.
   Take the token count from `usage.completion_tokens`
   (`stream_options={"include_usage": True}`); use the chunk arrival time only
   for the clock. **Under spec decode the undercount factor is exactly the
   acceptance length** — one delta is one engine *step*
   (`v1/engine/output_processor.py`, DELTA mode concatenates every accepted
   token of the step), so a delta counter reports ≈ `tok/s ÷ acceptance_len`.
   Measured 2026-12-20 on the 0.36 merge, TP=2 dense-27B MTP k=3: **20.8 "t/s"
   counted from deltas vs 61.96 tok/s from `usage`** (2.943 tok/chunk) — filed
   as an MTP merge regression and chased through a host reboot before the
   counting was checked; the healthy 1.53x over the plain arm was there all
   along. The plain arm reads the same either way (`tok/chunk = 1.000`), which
   is the tell that the two arms are being counted differently. Use the repo
   client, never a hand-rolled reader: `docs/gfx906/_bench_chat_serve.py`, or
   `_serve_tp2_gfx906.sh client <tag> <served-name>`.
3. **Reasoning vs content.** A thinking model streams `reasoning` first; a
   counter that only looks at `delta.content` sees zero tokens and silently
   reports the *whole* wall time as "decode".
4. **Engine-log throughput.** Never. See §5.
5. **Prefix-cache hits billed as prefill.** A repeat of the same prompt is a KV
   cache hit (39.9 s once, then 4.35 s) — not a first-call cost. Use distinct
   prompts, or set `--no-enable-prefix-caching` for the arm.

## 2. The harness

```python
def run(text, max_tokens):
    t0, first, n = time.perf_counter(), None, 0
    for ch in client.chat.completions.create(
        model=M, messages=[{"role": "user", "content": text}],
        max_tokens=max_tokens, temperature=0, stream=True,
        stream_options={"include_usage": True},
    ):
        if ch.choices:
            d = ch.choices[0].delta
            if d.content or getattr(d, "reasoning", None) or d.tool_calls:
                first = first or time.perf_counter()
        elif getattr(ch, "usage", None) is not None:
            n = ch.usage.completion_tokens
    end = time.perf_counter()
    return dict(ttft=first - t0,
                tps=(n - 1) / (end - first),          # decode only
                itl_ms=1000 * (end - first) / (n - 1))
```

Rules that make the sample comparable:

- **Warm up** with a full-length decode first: spec-decode Triton kernels
  (`_rejection_kernel`, `_prepare_dflash_inputs_kernel`, …) JIT on first use, and
  the first long prefill is slow for reasons unrelated to steady state.
- **`max_tokens` must actually apply.** `extra_body={"ignore_eos": True}` on
  `/v1/chat/completions` is dropped by this build — requests stop at EOS, so
  ask for enough tokens and check `usage.completion_tokens` grew.
- **Distinct prompts per sample** (rotate content, not a label: an arm label
  inside a tokenized prompt shifts the window — see `AGENTS.md` 2026-09-14).
- **≥3 reps per (arm, length)**, and report the spread; on this stack
  acceptance/t/s moves several percent between identical reps.
- **Interleave arms** (A,B,B,A) or repeat the first arm last. Sequential arms
  confound order with the variable; a same-boot re-run of one build gave
  −0.37 accept (~10 %) as a pure order/elapsed effect.
- **Sample clocks** during the window (`rocm-smi --showclocks`, or per-card
  `pp_dpm_mclk`/`pp_dpm_sclk` per dvfs-mi50.md). Idle is mclk 350 MHz /
  sclk 938 MHz, sustained load pegs mclk 1000 / sclk 1800 — a 60 s decode
  ramps, a 5 s one may not, and **light-load (ablated) boots downclock**
  (measured sclk 1556/1339 vs pegged 1800, 2026-12-23). Passwordless `sudo`
  works on this box (verified 2026-12-23): pin with
  `sudo docs/gfx906/gfx906_perf.sh on` (release `off`, check `status`) for
  any measurement that compares against production, and state the clock
  either way.
- **State the context length and max-model-len.** Decode at 1k/8k/32k differs
  (ITL 20 → 26 ms measured on the same arm).

## 3. Sanity gates before you believe a slow result

1. **Host canary** (≈60 s, TP=1, GPU0, `docs/gfx906/degradation_details.md`):
   healthy ≈40-47 t/s, degraded <25 → reboot, do not record spec numbers.
   A host in the degraded state runs *plain* decode normally and collapses
   sync-cadence-heavy spec decode — exactly the shape of a "regression".
2. **Like-for-like control.** Before blaming a flag, boot the *recorded* config
   (its maxlen, its vision setting, its ladder) and measure with the same
   harness. Four configs were compared this way before the bug turned out to be
   in the harness, not the builds.
3. **Acceptance vs step cost.** For spec decode, `t/s = tok/step ÷ ms/step`;
   a slow arm is either low acceptance (draft quality/list) or a slow step
   (kernel/backend). Do not reason about the mix from `t/s` alone.
4. **Drafter backend.** Grep the boot log for
   `Found incompatible backend(s) … Overriding with` — a drafter that fell back
   to `ROCM_ATTN`/Triton drafts nothing and is slow.
5. **Headroom advisory.** Our FA backend prints
   `GFX906_FA: long-context activation demand X GiB exceeds free device memory Y GiB`.
   If it fired, the arm is OOM-adjacent and its numbers (and its crashes) are
   about memory, not speed.

## 4. Memory-shaped results

An engine that boots is not an engine that serves. For vision and 256k
configs, test **one image request, one long text prefill, and B=max_num_seqs**
before recording numbers — that trio is what fails first, and a pass at
util 0.92 with a 1k text prompt means nothing
(`README.md` "Validated configuration", 2026-10-30: 0.92 dies on the first
image, 0.87 on an 8k prefill, 0.82 clean).

## 5. Never quote these as throughput

- `Avg prompt throughput` / `Avg generation throughput` engine lines and any
  metric derived from them (measured 1121 tok/s while the client saw 39.2 s).
- `vllm:spec_decode_num_*` — fine for *ratios* (acceptance per position), not
  for timing.
- tokens ÷ *configured* prompt length: harnesses must report `pp_actual`.
- Browser/profiler traces for wall-time verdicts on this torch build (no
  kineto GPU domain; see `ttft-prefill-stall.md` §13.1).

## 6. Reporting template

```
arm <name> (<full flag diff>), boot <time>, mclk <median> MHz
  @1k : TTFT 2.89 s, decode 46.0/47.8/49.3 t/s (ITL 20.3-21.7 ms), KV pool N tok
  @8k : TTFT 20.0 s, decode 42.9 t/s (23.3 ms)
  @32k: TTFT 92.3 s, decode 38.0 t/s (26.3 ms)
  B=4 : 18.4 t/s/req, 73.4 aggregate
```

## 7. When you must attribute the step, not just measure it

A trustworthy t/s figure does not say *where* the time went, and on this box the per-kernel
routes are closed (rocprofv3 gives no Triton records, the torch profiler is banned). The
**`gfx906-op-inventory` skill** fills that gap: it tallies ATen dispatches during CUDA-graph
capture, so you get per-step op counts, a weight-byte-ranked GEMM shape histogram, and the
ATen population ranked by bytes moved. Rank by bytes, then bench the shortlist with graph
replay — its counts and bytes are *proxies for what to measure*, never times themselves.

## 8. Ablation arms (`VLLM_GFX906_ABLATE`) and step-span attribution

Seams live in `vllm/gfx906_ablate.py` (arm list there); boots via
`docs/gfx906/_boot_nemochonk_tp4.sh` (encodes the anti-wedge env, fp32
lm_head, capture sizes, and the cache hygiene below). Measured 2026-12-23 on
NemoChonk TP=4; rules below are the ones that were violated before.

1. **Clean cache per arm boot.** A torch-compile cache hit replays the
   production graph and the seam Python never runs — the banner prints
   ACTIVE but span == baseline (cache-inert arm). The boot wrapper clears
   `~/.cache/vllm/torch_compile_cache` whenever `VLLM_GFX906_ABLATE` is set
   and touches `/local/tmp/ABLATION_CACHE_DIRTY`; a production boot that
   finds the marker clears again. Never boot production on ablated graphs.
2. **Verify the seam fired.** The banner only proves env parsing. Run the QA
   probe (`docs/gfx906/_qa_probe.py <port>`) against the ablated
   server: degenerate output = seams fired. An arm that "measures" nothing
   is worse than no arm.
3. **Read `span=` medians, never tok/s.** Under ablation the model is
   broken, so acceptance (and therefore tok/s) is confounded — c=4 tok/s can
   even rise. `span=` is the device event pair; `wall=` is host dispatch
   only under FULL cudagraph mode. Tools: `_ablate_measure.py` (one long
   request, prefers span, falls back to wall) and `_span_phases.py`
   (assigns span lines to alternating-concurrency bench phases via
   timestamps — **use medians**, boundary bleed ±1 s contaminates means).
4. **Same-session arm sets.** Boot-to-boot drift is model-specific
   (NemoChonk same-day: ~0.1–0.2 ms; dense-27B measured ~4.8 ms —
   DEVLOG-step-timer.md). Cross-session arm arithmetic (mixing an arm
   measured last week with today's baseline) is unreliable at ms scale.
5. **Pin clocks for arms compared against production.** Light-load ablated
   boots downclock (measured sclk 1556/1339 = 74–86% of the pegged 1800,
   mclk 800–1000 vs 1000), which inflates their spans: arm-vs-baseline
   deltas are **underestimates**, and out-of-seam savings get masked (a
   3.6 ms production saving showed as 0.6 ms under a `moe_experts` arm).
   `sudo docs/gfx906/gfx906_perf.sh on` before the arm set, `off` after.
   Without pinning, the trustworthy quantities are differences *between*
   ablated boots (similar load → similar clocks), not vs production.
6. **Sample clocks during every bench** (`rocm-smi --showclocks` every 2 s
   into a log) and record the clock state with the numbers.
