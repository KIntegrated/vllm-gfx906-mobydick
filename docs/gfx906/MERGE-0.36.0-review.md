# MERGE-0.36.0 review sheet

Merging `upstream/releases/v0.36.0` (`89a179d974`, the rc1 tip) into the gfx906
fork. Branch **`gfx906/v0.36.0`**, cut from `main` (`1ae9fcc2db` =
`gfx906/v0.35.0-final`). Merge commit **`850cfdf489`** (parents `1ae9fcc2db` +
`89a179d974`); follow-up commits `3513d7bc70` (post-merge fixes), `bc91557734`
(QSA suite repair), `529f736b38` / `df77030b62` (docs).

Why the *branch* and not the `v0.36.0rc1` tag: the release branch keeps
receiving stabilization commits after the tag (0.35.0 gained 2 post-tag pins;
0.34.0rc1 → 0.34.0 was 19 commits). Basing on the branch means stable lands as a
small increment rather than a rebase.

## How to use this sheet

Session-log format, same as `MERGE-0.35.0-review.md`: each entry says what was
tried, what was decided, and what proved it. Decisions are classified by conflict
shape (A = added-only, R = renamed/reconstructed, M = modify/modify, N =
modify/delete). "Resolved" means *built and run*, not "grep is clean" — a marker
grep proves nothing.

## Conflict triage

`git merge --no-commit --no-ff upstream/releases/v0.36.0` → **98 conflicts**
(92 `UU` + 6 modify/delete), up from 81 in 0.35.0.

| area | count | disposition |
|---|---|---|
| `.buildkite/` CI | 37 | theirs — no fork content; the "fork-owned" signal was upstream cherry-picks under new hashes |
| `vllm/` code | 29 | per-file, below |
| `tests/` | 8 | theirs + two duplicate-name collisions renamed |
| docker | 3 | theirs |
| `requirements/` | 6 | theirs (dev-lock files) |
| `csrc/` | 3 | union (see the GPTQ carve-out) |

Build-stack moves: transformers 5.16 → **5.18**, tilelang 0.1.10 → **0.1.15**,
apache-tvm-ffi 0.1.11 → **0.1.12**, `PyNvVideoCodec` 2.2.4 → **3.0.0**; torch pin
unchanged (`==2.14.0`, and we keep the local `2.13.0+gfx906` build).

## The finding that matters: upstream deleted the GPTQ stack

**#73517 "[Kernel] Remove gptq_gemm and ExllamaLinearKernel"** (`5d8fb5b037`,
2026-12-13, 28 files, **+64 / −2451**) removed the 4-bit GPTQ GEMM the fork's
dense AWQ path is built on. Carried as a **permanent keep-ours carve-out**:

- `csrc/quantization/gptq/{q_gemm.cu,q_gemm_m1_maxilp.cu}` and the four headers
  the merge deleted *silently* (`compat.cuh`, `matrix_view.cuh`, `qdq_2.cuh`,
  `qdq_3.cuh`), plus keep-ours for `qdq_4.cuh` / `qdq_8.cuh` / `qdq_util.cuh`;
- `csrc/rocm/ops.h` decl, `csrc/torch_bindings.cpp` def+impl,
  `vllm/_custom_ops.py` (`gptq_gemm` + `_gptq_gemm_fake`), `exllama.py`, the
  `"exllama"` backend-map + ROCm priority entries + `__all__`.

Exllama stays **ROCm-only**; CUDA follows upstream. Upstream's successor
(`TritonInt8LinearKernel`) is unrelated. Validated end-to-end, not just
compiling: the dense PPL run selects `ExllamaLinearKernel` for **236 linear
layers** (§ PPL).

`scaled_mm/triton.py` was a modify/delete and was **dropped** rather than kept:
upstream's `TritonInt8LinearKernel` (`kernels/linear/int8/`) supports ROCm with
identical semantics, the merged registry selects it, and the old class is
referenced nowhere.

This is the third time upstream removed or absorbed something the fork depends
on (GDN zero-fill, then `--offload-compress`, now GPTQ). Filed as issue #97.

## Marker-free breaks (found by sweeping and running, not by conflicts)

The static sweep and the first runs found six faults that no conflict marker
showed:

1. `kernels/linear/__init__.py:1068` — the merged gfx906 branch called
   `platform_kernels.remove(ExllamaLinearKernel)` after the import was removed →
   `NameError` on **any** gfx906 AWQ load.
2. `mamba/ops/causal_conv1d.py` — the fork's bounds-port block used `launch_pdl`,
   which upstream renamed `PDL_SUPPORTED` in the rewritten update kernel.
3. `csrc/rocm/skinny_gemms_llmm1.cu` — the fork's guards used `TORCH_CHECK` in a
   file upstream migrated to the stable ABI, where `Exception.h` defines
   **`STD_TORCH_CHECK`** and classic `TORCH_CHECK` does not exist (2 sites).
4. `compressed_tensors_moe.py` — the conflict boundary glued ours'
   `unfused_names` construct to theirs' `projection_names` construct, reading a
   name that only exists on another code path (ruff cannot see it).
5. `qwen_gdn_linear_attn.py` — taking theirs for upstream's FlyDSL wrapper
   silently dropped the fork's `a/b_non_spec_decode` block while its uses
   remained; the 14-line block was ported back.
6. Duplicates: a byte-identical nixl test, two colliding fork/upstream test
   names (fork's renamed), and a duplicate import block from a union.

## Deliberate resolutions worth naming

- `fused_moe.py`: upstream's TMA (`USE_TD`) structure **with** the fork's gfx906
  fp16 casts re-applied — gfx906 has no usable fp32 dot path.
- `weight_utils.py`: upstream's retry/close **and** the fork's broadened
  `except Exception`.
- `topk_topp_sampler.py`: the fork's SYV-4 path kept **above** upstream's
  `topk_topp_triton.is_supported(...)` return.
- `model_runner.py`: upstream's `has_forward` kept **inside** the fork's
  `gfx906_step_timer.region("prep_inputs")`.
- `env_override.py`: careful union — the fork's
  `_maybe_promote_torch_symbols_for_rocm()` + `_maybe_disable_gpu_pin_in_place()`
  **and** upstream's `ROCPROFILER_REGISTER_FORCE_LOAD` guard, with the shared
  `_maybe_set_cuda_compatibility_path()` called once.
- Five files reconstructed by **reading, not guessing**: `layers/utils.py`;
  `rocm_aiter_mla_sparse.py` `_forward_mla` (upstream's DCP params + the fork's
  `topk_indices`, fp16 fast-exit re-homed); `ops/qsa.py` (6 hunks, two of them
  independent insertions = real unions); `ple_layer.py` (7 hunks, signature
  unioned for upstream's kw-only callers, now-orphaned shard path removed).
- 40 CI/docker files, 6 requirements locks, `skinny_gemms.cuh`, `transformers/*`,
  `base.py`, `pp_utils.py`: theirs.

## New tooling (rode in the merge commit)

- `resolve_conflict.py` gained `ours` / `theirs` (`take(path, side, expect)`)
  so a side can be asserted, not just taken.
- `post-merge-sweep.sh` gained **check 7** — "no conflicted content was staged":
  a marker-bearing blob otherwise reads as resolved, which is exactly what
  `git add <dir>` mid-merge does (11 paths).

## Build

C++/HIP build **rc=0** (`MAX_JOBS=2`, `/local/tmp/build036.sh`). The build gate
caught four classes the static pass could not: the GPTQ removal; the
`TORCH_CHECK` → `STD_TORCH_CHECK` migration; a **duplicate symbol**
(`vllm::gptq::shuffle_4bit_kernel` — my own CMake union listed `shuffle.cu`
*and* the fork's `q_gemm.cu`, which both define it; `shuffle.cu` removed from the
source list); and a `clang++: Bus error` from **two racing builds** (an earlier
launch had not died — clean up by PID).

Stale-artifact trap: a `_C.abi3.so` from Dec 6 (pre-merge) still registered ops
that the merge moved into the stable extension, so `import vllm` crashed with
`Tried to register an operator (_C_custom_ar::qr_all_reduce...) multiple times`.
All three copies (`build/temp`, `build/lib`, `vllm/`) must be removed — the
merged tree no longer produces `_C.abi3.so` at all and Python loads only
`_C_stable_libtorch`. `csrc/torch_bindings.cpp` is inside
`VLLM_STABLE_EXT_SRC` on 0.36, so the restored GPTQ registration landed in the
right library.

## Gates

| gate | result |
|---|---|
| `import vllm` | OK — `0.36.0rc2.dev1021+g850cfdf48` |
| `post-merge-sweep.sh` | **PASS, 8/8** (conflict markers; ruff F821; ruff F811; syntax compile; duplicate top-level defs; staging completeness; staged-marker check; config-methods-removed-but-called) |
| dense PPL (`Qwen3.5-27B-AWQ`, fp16) | **14.3942** (359 tok, 0 top-20 misses) — matches the recorded baseline exactly; Exllama selected for 236 layers |
| MoE PPL (`Qwen3.5-35B-A3B-AWQ`, fp16) | **15.9183** vs recorded 15.9555 — **0.23 % low**, marginally outside the 15.94–16.02 band (#95 family) |
| unit suites | `rocm_unquantized_gemm` 52/6; `step_timer` 6; `ple_residual_contract_amd` 1; `ple_mmap_shards` 34; `moe_align_m1_gfx906` 51; `moe_wna16` 58/9 |
| QSA suite | repaired, see below |
| TP=2 + MTP k=3 smoke | PASS, see below |

### QSA suite repair — `bc91557734`

Started at **30 failed / 129 passed** and is now **155 passed / 4 failed**. The
24 bulk failures were one renamed helper with un-updated callers: the merge kept
upstream's 5-arg `_qsa_mqa_paged_reference` only as
`_qsa_mqa_paged_reference_upstream`, while upstream's CDNA callers still called
the name — which the fork binds to its 7-arg helper (`TypeError: missing 2
required positional arguments: 'sequence_lengths' and 'compress_ratio'`).
Pointing the two call sites at the renamed helper fixed 24 in 10 s. Two more
were `__new__`-built `QSAIndexer` objects missing attributes the merged code
reads (`indexer_dtype`, `kv_cache_dtype`).

The remaining 4 are **not** merge fallout:

- 3 × `test_qsa_mqa_paged_matches_reference_tiled_routes` — a bf16/per-row `inf`
  at index `(0, 320)`. Proven pre-existing, not assumed: swapping **main's**
  copy of `ops/qsa.py` in reproduced the identical failures, and the three
  kernels plus the wrapper are byte-identical to ours.
- 1 × `test_qsa_selection_uses_portable_topk_on_rocm` — pins the *portable*
  top-k on ROCm, but the merged selection prefers the aiter path the union
  introduced. The fork deliberately chose portable; on gfx906 QSA is not
  validated with aiter. **Policy call**, tracked as #98.

## TP=2 + MTP k=3 smoke — PASS, and a false-alarm regression

`_serve_tp2_gfx906.sh`-shaped server (TP=2, dense 27B AWQ, fp16, graphs,
`--no-enable-prefix-caching`), post-reboot 2026-12-20.

**The alarm.** A hand-rolled streaming client reported MTP k=3 at **20.8 "t/s"**
against a plain arm at 40.6 — a spec-decode path *half* the speed of no-spec,
the documented degraded-host signature. It reproduced across a host reboot with
deterministic output, so it was not host degradation, and it was written up as a
merge regression.

**The cause was the client counting SSE deltas as tokens.** One delta is one
engine *step*: `v1/engine/output_processor.py` DELTA mode concatenates every
accepted token of the step into a single `delta.content`. So a delta counter
reports ≈ `tok/s ÷ acceptance_len` — and the observed factor was 2.943, the
measured acceptance length. The tell was in hand: the two arms produced
**byte-identical output digests** while reporting 87 vs 256 "tokens", which is
impossible for the same text unless the counts are of different things.

**The real numbers.** First from an ad-hoc usage-based client (thinking off,
greedy), then as an interleaved MTP → plain → MTP trio through the **canonical
repo client** (`docs/gfx906/_bench_chat_serve.py`) on one boot:

| measurement | MTP k=3 | plain | ratio |
|---|---|---|---|
| ad-hoc, `usage.completion_tokens` | 61.96 tok/s (2.943 tok/chunk) | 40.60 | 1.526× |
| **canonical client** (mean of 2 reps) | **69.15 tok/s** | **40.75** | **1.70×** |

The repeat arm controls for order: mtp1 **69.16** vs mtp2 **69.13** tok/s
(0.04 % apart), acceptance length **3.71** against the recorded 3.63. Every arm
in the trio — both spec arms *and* the plain arm — reported
`prompt_sha1=1a381a359c91` and the **same** `out_sha1=41b7f6cfae46`: spec decode
returns exactly the plain output, token for token.

Against the recorded healthy 1.503× the spec path is fine, and ahead. No code was
at fault.

The ratio is workload-dependent (1.53× greedy/thinking-off vs 1.70× through the
chat template with `ignore_eos`), so a band must be quoted with its client and
prompt form — the same rule as every other number here.

Fixes: the TP=2 recipe gained a **`client`** subcommand calling the canonical
usage-based client (`docs/gfx906/_bench_chat_serve.py`), and the trap is now
recorded in `mi50-serving-benchmarking` §1.2 and in the top-level
`AGENTS.md` hygiene list. The lesson generalises past this incident: the repo
already had the rule, and a scratch client in `/local/tmp` ignored it.

## Open items for this train

1. **Rename the branch once stable lands** — `v0.36.0` will add commits on
   `releases/v0.36.0`; merge them before promoting to `main`.
2. **Apply the four model patches on this branch** — `#75326` (Mistral 5 base)
   applies **cleanly** here; `#75400` / `#75716` / `#75856` follow. The 0.36
   branch already ships `MultiComponentSpec`, so the 0.35-line
   `create_conv_temporal_state_spec` TP=1 shim is **not** needed.
   Worth asking upstream to cherry-pick `#75326` into `releases/v0.36.0`
   (they did exactly that for Mistral Large 4: `fa87f894e9`).
3. **GPTQ/Exllama carve-out** — make the permanent decision explicit (#97).
4. **QSA portable-vs-aiter top-k** (#98).
5. **TP=4 bring-up** on this line (V35-3 / #15) — still deferred.
6. **Perf bands** (#95 / V35-4) — the TP=2 MTP/plain pair above is a corrected
   first entry; the dense-prefill and MoE-decode records still need re-measuring
   with the canonical client and with the host config logged.
