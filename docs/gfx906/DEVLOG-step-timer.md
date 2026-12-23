# LAB-6 — per-region step timer (#50)

**VERDICT:** adopted. The timer is graph-safe by construction (CPU
`perf_counter` only), costs ~0.3 µs/step against a ~95 ms step, and its first
useful reading is negative: **host-side preparation is ~1 % of an MTP k=3
step**, so the step is GPU-bound and every argument that attributed step time to
"host prep on this stack" was wrong.
**GATE:** regions + unaccounted = measured step wall (exact by construction);
overhead < 1 % (`tests/gfx906_fa/test_step_timer.py` bounds the disabled path).
**Refs:** #50, `vllm/gfx906_step_timer.py`, `AGENTS.md` "Bench the metric, not the
proxy".

## What it measures, and what it cannot

`VLLM_GFX906_STEP_TIMER=1` (+ `..._TIMER_EVERY`, default 100) brackets each
engine step and a handful of named regions, then logs one line per window:

```
gfx906 steptimer: steps=120 wall=95.09 ms/step  prep_inputs=0.14 attn_metadata=0.69 unaccounted=94.26
```

- **Graph-safe:** `time.perf_counter()` on the calling thread, no CUDA calls, no
  syncs, no allocations. Regions inside a captured graph measure the *host*
  dispatch around it, which is what a replay costs on this stack.
- **Wall covers both worker calls of a step.** `execute_model` (including the
  target forward) and `sample_tokens` (LM head, sampler, draft `propose`) are
  separate worker RPCs; both write into the `step_wall` bucket now, so the
  reported `wall` no longer excludes `gen_draft` and the sampling half of the step.
- **`unaccounted` is a feature, not a leftover.** A budget that does not add up
  must say so; otherwise a missing hook reads as idle time.

Hook map (this is the part that cost a debugging round):

| region | where |
|---|---|
| `prep_inputs` | V1 `_prepare_inputs` call site **and** V2 `execute_model`'s request-state block |
| `attn_metadata` | V1 `_build_attention_metadata` call site **and** V2 `model_state.prepare_attn` |
| `gen_draft` | V1 `propose_draft_token_ids` call site only — V2 drafting lives in `spec_decode/speculator.py:74 propose`, which subclasses override |
| `ctx_kv` | **not hooked**: our FA backend has `forward_includes_kv_cache_update = False` and the write runs inside the compiled/captured model, so a Python hook would only fire in eager mode and would understate production |

**The first run measured a 90.24 ms/step wall with every region at zero** — the
hooks had been written against `v1/worker/gpu_model_runner.py` while this build
defaults to the **V2** runner. Without the "regions + unaccounted = wall" check
that would have looked like a successful instrumentation run with a mysterious
remainder.

### Reading a window (each of these produced a wrong number)

- **A window containing a prefill step is contaminated.** One prefill step in a 20-step
  window shifts that window's average by several ms, so a 3-request client puts the
  contamination in the early windows and spreads ~10 ms between ranks. `steps` is
  **cumulative**, so filter on it; size `EVERY` so a client run yields several clean
  windows. Never read `tail -N` and call it the steady state: the same log read **68.03**
  vs **53.89 ms/step** at `min-steps` 60 vs 150. `docs/gfx906/_ablate_measure.py` does the
  drive-and-filter (`--min-steps`) and prints the region medians.
- **Under `cudagraph_mode=FULL` the `wall` is host dispatch only.** That is the
  "graph-safe" property above working as designed, and it makes `wall` unusable for an
  A/B: 5.9-6.8 ms/step with `unaccounted` *negative*, against 50-60 ms at PIECEWISE for the
  same model. **If `unaccounted` <= 0, the timer is not measuring the step.** Use PIECEWISE
  for arm deltas.
- **The boot-to-boot drift floor is ~4.8 ms.** Two baseline boots, identical code: 53.89
  and 58.70 ms/step. One boot per arm cannot resolve anything smaller, so arms must be
  interleaved (workspace `AGENTS.md`: "Sequential arms confound order with the thing you
  are testing"). Measured on dense-27B; on NemoChonk-95B the same-day drift between
  identical production boots was only ~0.1–0.2 ms (2026-12-23) — the floor is
  model/load-specific, do not import it blindly, but cross-session arm arithmetic
  stays unreliable.
- **Ablation-arm spans are clock-distorted vs production (measured 2026-12-23,
  NemoChonk TP=4).** `rocm-smi` sampled during benches: production runs mostly at
  sclk 1800/1711 + mclk 1000 (pegged); ablated (lighter-load) boots run substantially
  at sclk 1556/1339 (74–86% of max) + mclk 800–1000. Arm costs derived as
  baseline − span_arm are therefore underestimates, and out-of-seam savings get
  masked under ablation (a 3.6 ms production saving showed as 0.6 ms under a
  `moe_experts` arm). Differences BETWEEN ablated boots (similar load → similar
  clocks) are the trustworthy quantities; pin clocks (`sudo rocm-smi
  --setsclk/--setmclk`) for arm sessions that must compare against production, and
  sample clocks during every bench.

## The measurement (dense 27B, MTP k=3, ladder `[4,8,12,16]`, maxlen 8192, B=1)

| region | ms/step | share |
|---|---|---|
| `prep_inputs` | 0.14-0.23 | 0.2 % |
| `attn_metadata` | 0.68-0.75 | 0.7 % |
| unaccounted (forward + sample + draft) | 93.6-97.3 | **99 %** |
| **step wall** | **94.5-98.3** | |

Consequences for the fork's measurement discipline:

1. **Stop attributing step time to host prep.** ~0.9 ms of ~95 ms is host-side;
   the remaining 99 % is GPU work plus the sampling/draft chain. An A/B that
   moves ms/step by 5 % is moving GPU work, not Python.
2. **The step budget is now derivable rather than inferred.** Previously ms/step
   was only obtainable as `tokens/step × t/s`; that arithmetic mixes the two and
   cannot separate a draft-chain change from a forward change.
3. **`gen_draft` and `forward` are the two regions still missing on V2**, and
   they are exactly the 99 %. Hooking them means wrapping the V2 forward call and
   a per-subclass wrapper for `Speculator.propose` — deliberately not done here:
   the cheap version (V1 hooks) is what exists, and a half-hooked V2 that silently
   reports zero would be worse than the honest `unaccounted` bucket.

   **`gen_draft` was ported on 2026-12-20** (the v0.35.0 train, #93 — MRV1's
   deletion forced it). No per-subclass wrapper is needed after all: MRV2 has a
   single `self.speculator.propose(...)` call site in `sample_tokens`, so one
   `region` around it covers every speculator. First reading (dense 27B, MTP k=3,
   in-process, mclk pinned):

   ```
   gfx906 steptimer: steps=100 wall=42.01 ms/step  prep_inputs=0.39
                     attn_metadata=1.15 gen_draft=19.38 unaccounted=21.10
   ```

   The budget still balances (`0.39 + 1.15 + 19.38 + 21.10 = 42.02` vs 42.01), and
   the previously-opaque 99 % is now split: **`gen_draft` is 46 % of a k=3 step**
   and the forward+sample chain is 50 %. `forward` remains unhooked, deliberately:
   it is inside the captured graph on this stack, so a Python hook would time the
   host dispatch around the replay, not the GPU work.

   Worth knowing before quoting `gen_draft`: it excludes the cheap
   `prepare_propose` (called just above the region) and, like every region here,
   measures the *host* dispatch when the draft runs inside a captured graph.

## Overhead

Disabled: one branch per region (`< 50 µs` for 10,000 regions, asserted in the
test). Enabled: two `perf_counter` calls plus a float add (~0.3 µs per region,
four regions per step) against a ~95 ms step — 1.4e-5 of the step, i.e. four
orders below the 1 % budget.
