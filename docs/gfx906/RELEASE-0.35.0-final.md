# gfx906 fork — 0.35.0-final release snapshot (2026-12-20)

**What this is.** The v0.35.0 upstream merge on the gfx906 fork: the new trunk base
after the 0.33.0 line was promoted to `main`.

- **Base**: `gfx906/v0.33.0-final` = `main` = `44946634af`
- **Upstream**: `07cf640ad6` (v0.35.0)
- **Merge**: `880d6d3d9c` — **81 conflicts**, all resolved (see
  `MERGE-0.35.0-review.md`)
- **Post-merge fixes**: `3513d7bc70` (MoE load, env removals, plugin) + `d406a02668`
  (#93, the modify/delete conflicts and a cross-file API removal)
- **Promoted tip**: `gfx906/v0.35.0` @ `d406a02668` (tag `gfx906/v0.35.0-final`)

## What changed for gfx906

- **MRV1 is gone** (upstream removed it). The fork's only patch was three
  `gfx906_step_timer.region` hooks; all three now live on MRV2 — the last
  (`gen_draft`) wraps MRV2's single `speculator.propose` call site. First reading:
  `gen_draft` = 19.38 of a 42.01 ms/step MTP k=3 step (46 %), budget still exact.
- `vllm/v1/spec_decode/llm_base_proposer.py` and `requirements/build/rocm.txt`
  deleted — **nothing to port** (v0.35 removed the drafter metadata allowlist, the
  aiter hardening is upstreamed, and the requirements file was folded into
  `requirements/rocm.txt`).
- **A cross-file merge bug fixed**: v0.35 removed `SpeculativeConfig.use_eagle()`
  while the fork's `arg_utils.py` still called it, so any hybrid model + spec decode
  died at startup. Now `uses_target_hidden_states` (proven same family). This is why
  the definition of done requires a live serve, not just imports.
- **MoE load fix**: upstream shrank the WNA16 kernel-format tuple 10 → 8; the fork's
  `_process_weights_gfx906` is adapted (every gfx906 MoE load failed before it).
- **`VLLM_USE_V2_MODEL_RUNNER` is gone** upstream (it now hard-fails); all fork uses
  dropped. The stale `syv9phase` plugin was removed, so `load_general_plugins()` is
  clean and no `VLLM_PLUGINS=gfx906_fa` workaround is needed.
- `config/speculative.py` took the upstream #92 rework wholesale (proven by 3-way
  count); the fork's `index_share_for_mtp_iteration` remains supported.

## Gates

| gate | result |
| ---- | ------ |
| conflict markers / sweep (incl. new check 7) | clean |
| extension build | `_rocm_C.abi3.so` green (40,290,760 B) |
| PPL dense `Qwen3.5-27B-AWQ` fp16 | **14.3942** (359 tok, 0 top-20 misses) — identical to the merge baseline 14.3942 |
| PPL MoE `Qwen3.5-35B-A3B-AWQ` fp16 | **16.0275** (359 tok, 0 top-20 misses) |
| unit suites (touched areas) | `test_step_timer` 6 passed; `test_rocm_unquantized_gemm` 52 passed/6 skipped; `test_moe_align_m1_gfx906` 51 passed; `test_moe_wna16` 56 passed/9 skipped; `test_ple_residual_contract_amd` 1 passed |
| serving smoke, TP=2 + MTP k=3 | coherent: "Paris" (identical sha1 across reps), correct physics answer, TTFT 0.18-0.32 s, spec acceptance 87.8 % |

## Not validated (named, not hidden)

- **TP=4 serving** — deferred by decision: Flash-Next TP=4 is fragile on this rig and
  the target model needs a base beyond 0.35.0. Revisit after that merge (V35-3).
- **QSA end-to-end / Qwen4Exp boot** — RAM-bound on this 16 GB box (TP=4 over-commits).
- **The recorded perf bands** — see below.

## Performance note (important for reading any band)

The dense-prefill (277.7 t/s) and MoE-decode (65.9-67.0 t/s) bands **do not reproduce
on `main` either** — both lines are 12-16 % under, so this is record drift, not a
regression. Measured on both branches with pinned clocks: prefill 233.8 (merged) vs
237.0 (`main`); MoE decode 58.2-58.8 vs 56.6-57.9. Block size, chunking, the CPU
governor and the CPU core count were each ruled out in one run. Tracked as **#95**;
merge-vs-merge comparisons on the same boot stay valid, merge-vs-record ones do not.
