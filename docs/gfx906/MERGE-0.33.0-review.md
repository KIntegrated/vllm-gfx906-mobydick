# MERGE-0.33.0 — review sheet (IN PROGRESS)

**Branch:** `gfx906/v0.33.0`, cut from `main` @ `40502a1d24`, merging upstream
**`v0.33.0`** (`4ba787ec99`). Merge-base `fe341a53dd`. **37 conflicted files**
(940 fork commits / 943 upstream). Started 2026-12-06.

Per-file classes: **L** our live gfx906 code (hand-merge) · **G** our code gated
off by default (off-by-default ≠ dead) · **C** an upstream commit we carry
(take theirs) · **D** bindings/CI/test glue.

**Tree state:** merge in progress (`git merge --no-commit --no-ff v0.33.0`).
`main` is clean; `git merge --abort` aborts safely. Nothing is resolved yet.

## 1. Conflict triage (auto-generated; ours = fork delta vs base, theirs = upstream delta)

| file | ours | theirs | fork commits | upstream commits |
|---|---|---|---|---|
| `.buildkite/test_areas/kernels.yaml` | +1/-1 | +154/-79 | 1 | 19 |
| `.buildkite/test_areas/quantization.yaml` | +1/-0 | +51/-42 | 1 | 7 |
| `CMakeLists.txt` | +109/-3 | +134/-6 | 13 | 11 |
| `requirements/cuda.txt` | +2/-2 | +9/-7 | 2 | 11 |
| `tests/kernels/mamba/test_memcpy_u64_tiled.py` | +2/-1 | +3/-3 | 1 | 1 |
| `tests/model_executor/layers/test_rocm_unquantized_gemm.py` | +388/-21 | +124/-0 | 9 | 1 |
| `tests/models/multimodal/pooling/test_clef_omni.py` | +7/-4 | +12/-6 | 1 | 2 |
| `tests/quantization/test_modelopt.py` | +246/-0 | +583/-5 | 1 | 4 |
| `vllm/config/attention.py` | +21/-1 | +42/-5 | 2 | 6 |
| `vllm/config/speculative.py` | +2/-1 | +287/-81 | 2 | 14 |
| `vllm/config/vllm.py` | +81/-0 | +262/-122 | 10 | 27 |
| `vllm/entrypoints/scale_out/render/serving.py` | +7/-6 | +107/-20 | 1 | 5 |
| `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py` | +14/-1 | +156/-63 | 1 | 9 |
| `vllm/model_executor/layers/mamba/mamba_mixer2.py` | +38/-0 | +31/-20 | 5 | 3 |
| `vllm/model_executor/layers/mamba/ops/ssd_chunk_scan.py` | +207/-157 | +157/-129 | 3 | 2 |
| `vllm/model_executor/layers/quantization/auto_awq.py` | +81/-5 | +3/-8 | 3 | 1 |
| `vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe.py` | +33/-3 | +16/-2 | 3 | 1 |
| `vllm/model_executor/layers/quantization/inc/schemes/inc_wna16_linear.py` | +40/-4 | +8/-10 | 1 | 2 |
| `vllm/model_executor/layers/quantization/modelopt.py` | +34/-1 | +103/-30 | 1 | 7 |
| `vllm/model_executor/layers/utils.py` | +526/-47 | +82/-20 | 20 | 3 |
| `vllm/model_executor/model_loader/default_loader.py` | +20/-0 | +7/-1 | 2 | 2 |
| `vllm/model_executor/model_loader/weight_utils.py` | +20/-1 | +190/-48 | 2 | 6 |
| `vllm/model_executor/models/nano_nemotron_vl.py` | +42/-4 | +34/-1 | 2 | 1 |
| `vllm/models/minimax_m3/common/indexer.py` | +43/-15 | +29/-4 | 3 | 2 |
| `vllm/models/qwen4_exp/amd/ple_layer.py` | +950/-316 | +117/-32 | 6 | 3 |
| `vllm/models/qwen4_exp/amd/qsa.py` | +26/-13 | +204/-8 | 1 | 1 |
| `vllm/models/qwen4_exp/common/qsa_cache.py` | +17/-9 | +3/-5 | 1 | 1 |
| `vllm/platforms/rocm.py` | +398/-8 | +76/-3 | 28 | 8 |
| `vllm/utils/humming.py` | +82/-4 | +22/-4 | 2 | 3 |
| `vllm/v1/attention/backends/mla/flashattn_mla.py` | +133/-4 | +133/-5 | 1 | 2 |
| `vllm/v1/attention/backends/triton_attn.py` | +171/-1 | +40/-6 | 3 | 4 |
| `vllm/v1/attention/ops/chunked_prefill_paged_decode.py` | +124/-28 | +32/-12 | 2 | 2 |
| `vllm/v1/attention/ops/triton_unified_attention.py` | +25/-3 | +36/-8 | 1 | 1 |
| `vllm/v1/core/kv_cache_utils.py` | +23/-1 | +82/-1615 | 5 | 3 |
| `vllm/v1/sample/ops/topk_topp_sampler.py` | +114/-0 | +73/-22 | 5 | 4 |
| `vllm/v1/worker/gpu/model_runner.py` | +177/-21 | +127/-55 | 8 | 17 |
| `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` | +8/-2 | +140/-28 | 1 | 5 |

## 2. Resolution log

| file | class | resolution |
|---|---|---|
| `.buildkite/test_areas/kernels.yaml` | C/D | theirs — upstream disabled the b12x + Helion shards in v0.33.0; our carried #59604 bump is moot |
| `.buildkite/test_areas/quantization.yaml` | C/D | theirs — upstream disabled/reorg'd the H200 MIG job; our one-line `vllm/utils/humming.py` dep is already in upstream's block |
| `requirements/cuda.txt` | C | theirs (humming 0.1.19, torch 2.14.0). CUDA-only file (`rocm.txt` pulls `common.txt`); the fork's custom torch is recorded in docs, never here |
| `tests/kernels/mamba/test_memcpy_u64_tiled.py` | C | theirs — upstream's `is_cuda_alike()` already covers ROCm |
| `tests/model_executor/layers/test_rocm_unquantized_gemm.py` | L+C | **merged** — keep our non-parametrized `..._gfx1x_wvsplitk_path` (fork routes m=1 to LLMM1) **and** upstream's `_on_gfx11()` (used at line 278) |
| `tests/models/multimodal/pooling/test_clef_omni.py` | C | theirs — import moved to `clef_joint_schema` (module present) |
| `tests/quantization/test_modelopt.py` | L+C | **merged** — add upstream's `from copy import deepcopy`; keep our 247 lines of IQ2_XS/XXS/Q8_0 b12x MoE tests |
| `vllm/entrypoints/scale_out/render/serving.py` | L+C | theirs — upstream adds `disabled_thinking_effort`; the `mm_payload` rename is common to both |
| `vllm/model_executor/layers/quantization/inc/schemes/inc_wna16_linear.py` | L+C | **union** — keep `current_platform` (ours) + `replace_parameter` (theirs); both used |
| `vllm/model_executor/model_loader/weight_utils.py` | C | theirs (function is the superset of our carried #61167); re-applied our fork-only `except Exception` GDS fix |
| `vllm/model_executor/model_loader/default_loader.py` | C | theirs — upstream's engram `load_engram_on_cpu=` call site |
| `vllm/models/qwen4_exp/common/qsa_cache.py` | L | **ours** — `_BF16_PER_INT64` is undefined in the fork's class; our `_ELEMS_PER_INT64` (=4) is equivalent |

| `vllm/utils/humming.py` | C | theirs — upstream #62816 removed `_patch_humming` (humming ≥0.1.18 has the fix; not installed here); our rename/`create_humming_locks` are upstream's now |
| `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py` | C | theirs — upstream's `_humming_input_schema(activation_key)` supersedes our inline `input_schema` build |
| `vllm/model_executor/models/nano_nemotron_vl.py` | L | ours — keep `vit_embeds.to(dtype=self.llm_dtype)` (fp16 on gfx906), not upstream's hardcoded bf16 |
| `vllm/models/minimax_m3/common/indexer.py` | L+C | **merged** — our `_normalize_indexer_kv_dtype` first, then upstream's CP block |
| `vllm/config/attention.py` | L+C | **merged** — our fp16/fp32 canonicalization + upstream's widened `resolve_indexer_kv_dtype` signature |
| `vllm/config/speculative.py` | L+C | **union** — our `is_qwen4_exp_model_type` import + upstream's `iter_rope_parameters` |
| `vllm/model_executor/layers/quantization/auto_awq.py` | L+C | **merged** — drop our duplicate `replace_parameter` import (upstream moved it); keep the gfx906 shuffle in `process_weights_after_loading`, drop the re-wrap upstream removed in #62405 |
| `vllm/model_executor/layers/quantization/modelopt.py` | C | theirs — add `current_platform` import |
| `.../compressed_tensors/compressed_tensors_moe/compressed_tensors_moe.py` | L | **ours** — our `declared` + None-skip (NemotronH) superset |
| `vllm/model_executor/layers/mamba/mamba_mixer2.py` | L+C | **union** — keep `import os` + add `import itertools` |
| `vllm/model_executor/layers/mamba/ops/ssd_chunk_scan.py` | C | theirs — import `fast_exp, launch_autotuned` (superset) |
| `vllm/models/qwen4_exp/amd/qsa.py` | L+C | **merged** — `_QSA_CACHE_DTYPES` extended with `"float16"`; keep our fp16 activation/cache checks, add upstream's Octave `customize_spec` + Octave dtypes; drop now-unused `QSA_KV_CACHE_DTYPES` import |

| `vllm/v1/attention/backends/mla/flashattn_mla.py` | C | theirs — add `is_quantized_kv_cache` import |
| `vllm/v1/sample/ops/topk_topp_sampler.py` | L+C | **union** — keep `import os`, add `CalledProcessError` |

| `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` | L+C | **merged** — take upstream's `_prepare_graph_replay` refactor; port our U6/BOLT-2 row-0 fix (`_precompute_context_kv(0, …)`) into the method |
| `vllm/v1/attention/backends/triton_attn.py` | L+C | **union** — keep the fork's torch-SDPA `self.max_decode_query_len`; add upstream's `MAX_3D_QUERY_LEN` import; drop redundant `headdim_padded` and dead `max_3d_query_tokens` |
| `vllm/v1/attention/ops/triton_unified_attention.py` | C | theirs — upstream's richer `use_3d` condition (handles `use_mm_prefix`); removed the fork's now-dead `max_seqlen_q_3d` |
| `vllm/v1/attention/ops/chunked_prefill_paged_decode.py` | L+C | **merged** — keep the fork's gfx906 torch-SDPA prefill; add upstream's `interleaved_v_pack_factor` to both the fallback and the decode launch |
| `CMakeLists.txt` | L+C | **merged** — keep `moe_wna16.cu` unconditional (ROCm WNA16) + the 3 gfx906 ROCm sources; add upstream's `attention_dispatch.cu`/paged-attn TUs + `--offload-compress` |
| `vllm/config/vllm.py` | L+C | **union** — `needs_ple_ngram_split` + `current_platform` |
| `vllm/v1/core/kv_cache_utils.py` | C | theirs — upstream split the planning fns into `kv_cache_planning.py`; kept the fork's `VLLM_GFX906_KV_SIZING_DEBUG` block (outside the conflict) |
| `vllm/platforms/rocm.py` | L+C | **merged** — upstream's `+rms_norm_gated` method body then our packed-KV classmethods; `supports_fp8 = on_cdna() or on_rdna() or on_gfx906()` |
| `vllm/v1/worker/gpu/model_runner.py` | L+C | **union** — timer import + `BreakableCUDAGraphWrapper`; encoder-cache loop inside the timer region |

**All 37 resolved.** Merge commit **`bc72c461e4`** (parents `40502a1d24` = main,
`4ba787ec99` = v0.33.0). `post-merge-sweep.sh`: **PASS** (no markers, F821/F811
clean, syntax compile ok). Two extra fixes beyond the conflict list:

- `vllm/model_executor/layers/utils.py` — restored the fork's tested
  `rocm_unquantized_gemm_impl` (gfx906 skinny8/GEMV dispatch, wvSplitK excluded
  on gfx906); kept our `_gfx906_skinny8` block **and** upstream's gfx11
  `cache_aliasing_pad_elems` / `maybe_pad_weight_avoid_cache_aliasing`.
- `vllm/models/qwen4_exp/amd/ple_layer.py` — **took upstream (option A)**: the
  merged `amd/model.py` passes `use_sequence_parallel=`, which the fork's layer
  rejects, and upstream restructured PLE into `..common/ngram_embedding.py`
  embedding methods + a fused `qwen4_exp_ple_gate` op + residual-threaded
  `_short_conv`. The bespoke `MmapShardedNGramEmbedding` path stays on `main` /
  PR #53 (QSA-FN-11); revisit if the bespoke path proves superior.
- `tests/.../instanttensor_loader/test_weight_utils.py` — removed the two tests
  the merge doubled (our carried #61167 vs upstream's superset).

**Not yet done:** extension rebuild (cap `MAX_JOBS` for 16 GB RAM), the PPL gate
(dense + MoE), and the TP=2 serving smoke.

## 3. v0.33.0 breaking changes to grep the fork for

- PyTorch **2.14.0** + Triton 3.8.0. **Decision (2026-12-06): keep the working
  `torch 2.13.0+gfx906` and record the gap** — do not swap the toolchain.
- Medusa and the MLP speculator **removed** (#61701); legacy Ray compiled-graph
  executor removed and `VLLM_USE_RAY_V2_EXECUTOR_BACKEND` gone (#61712/#62228).
- `--mamba-cache-mode` deprecated (no effect, #60043); `--ir-op-priority`
  deprecated (#63371); LM Format Enforcer -> opt-in (#63423).
- Requests while paused return HTTP 503 (#51488); `kv_transfer_params` /
  `ec_transfer_params` moved to the top level of render output (#61241).
- NIXL connector needs NIXL >= 1.5 (#61032). Removed env vars:
  `VLLM_ROCM_AITER_MLA_DCP_VERIFY`, `VLLM_ROCM_USE_AITER_FP4_ASM_GEMM`,
  `VLLM_ROCM_AITER_MEGA_MOE_FUSE_SHARED_EXPERTS`; `VLLM_ROCM_MONO_DECODE` ->
  `--monokernel`.
- Rust frontend: unsupported flags/fields now fail instead of being ignored.

## 4. Not testable on this box (name them, do not claim them)

QSA / Qwen3.8-Flash-Next serving (checkpoint still downloading), DeepSeek-V4/V4.1
and Kimi-K3 AMD paths, AITER MegaMoE, RDNA items, PP/PCP/DCP and KV-connector
changes, SM90/SM100-only kernels, XPU/CPU backends, the Rust frontend.

## 5. Build & validation log (2026-12-06)

Built with `MAX_JOBS=2` (16 GB RAM), gfx906 only: `_C`, `_C_stable_libtorch`,
`cumem_allocator`, `fs_io_C`, `_gfx906_fa_C`, `_moe_C_stable_libtorch`,
`_rocm_C`, `_rocm_C_skinny`, `spinloop` — `rc=0`, no errors, RAM stayed >=8 GiB
free. Op schemas match the merged Python: `_C::gptq_gemm(a, b_q_weight,
b_gptq_qzeros, b_gptq_scales, bool, bool, int)` (7 args, matches
`auto_awq.py:955` / `exllama.py`).

**PPL probe** (in-process, eager, util 0.95, fp16, 12 prompts / 359 tokens):

| model | PPL | band | verdict |
|---|---|---|---|
| dense `cyankiwi/Qwen3.8-27B-AWQ-INT4` | **10.5472** | 10.5472 (exact baseline) | pass, 0 top-20 misses |
| MoE `QuantTrio/Qwen3.5-35B-A3B-AWQ` | **15.9752** | 15.94-16.02 | pass, 0 misses |

The first MoE attempt died in weight load with `hipErrorLaunchFailure` (the
known load-lottery wedge, AGENTS); the retry was clean — not merge-induced.

**Unit suites** (787 passed, 89 skipped, 19 failed) — all 19 pre-existing or
environmental, **none merge-induced**:

- 12 in `tests/models/qwen4_exp/test_config.py`: `config.qsa_block_topk` is a
  property of the fork's `vllm/models/qwen4_exp/config.py`, deleted by upstream
  #57387 (transformers now supplies the config); absent on `main` too.
- 4 `test_rocm_mm_prefix_lm_disables_chunked_mm_input`: pass a `SimpleNamespace`
  without `cache_config` to `RocmPlatform.check_and_update_config`; identical on
  `main`.
- 1 `test_resolve_cudagraph_mode_gfx906_spec_cg_small_restores_sizes`: passes
  `tensor_parallel_size=` which the signature dropped in the 0.32 merge;
  identical on `main`.
- 2 `test_rope_customization` / `test_eagle_draft_model_config`: HF 403 on a
  gated model, network/auth.

**Post-merge fixes** (commit `2865373d97`): the `config/{vllm,speculative}.py`
circular import (fork `qwen4_exp.family` import deferred into the using methods)
and the `test_ple_mmap_shards` guard.

**TP=2 serving smoke** (`QuantTrio/Qwen3.5-35B-A3B-AWQ`, fork V1 recipe,
max-len 8192, MoE/EP): boot `rc=0` (`/health` 200 after ~845 s cold / ~435 s warm),
chat request returned `"Paris"` (`finish=stop`, 153 completion tokens),
SIGTERM teardown clean, VRAM back to baseline. Caveat hit on the first attempt:
the leftover `syv9_phase_plugin` (site-packages entry point) installs a forward
hook calling `open()` inside the traced graph → AOT `Failed to trace builtin
operator open`; `VLLM_PLUGINS=gfx906_fa` fixes it (already in the root AGENTS).

**Verdict:** build, op schemas, PPL, and TP=2 serving are all green; the unit
suites are green except pre-existing/environmental failures. **No merge-induced
regression found.**
