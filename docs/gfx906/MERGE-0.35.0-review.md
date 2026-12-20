# MERGE-0.35.0 review sheet

Branch `gfx906/v0.35.0` cut from `main` (the promoted v0.33.0 line,
`gfx906/v0.33.0-final` = `44946634af`), merging `upstream/releases/v0.35.0`.

- merge-base: `4135590ffe0119dab806d78a7eee6dff3be2618e`
- upstream tip: `07cf640ad647c2b276f5a21cd10011b1b8a0219b`
- conflicts: **81** (measured `merge-tree` from the promoted main, then confirmed
  by the real merge). The earlier figure of 119 was measured from the old
  0.32.1 `main`; promoting the 0.33.0 line removed 38 files because we now
  already share the 0.33 merge.

## How to use this sheet

Per `docs/gfx906/AGENTS.md` merge-train rules and the `upstream-merge` skill:
**a clean `grep '<<<<<<<'` proves nothing.** Most real bugs in past trains were
*semantic* conflicts — git auto-merged happily while upstream changed a signature
in one file and our caller sat in another. Classify each conflict before
resolving; the classes are:

- **L** — our live gfx906 code (hand-merge; keep our kernel, take their plumbing)
- **G** — our code gated off by default (check the record: *off-by-default != dead*)
- **C** — an upstream commit we carry (take upstream's version)
- **D** — bindings / CI / test / docs glue

Triage data below is frozen **before** resolution: `ours` is our delta and
`theirs` is upstream's delta, both against the merge-base. A file where both
sides are large is the dangerous kind.

## Conflict triage table

| file | ours (+/-) | theirs (+/-) | class | notes |
|---|---|---|---|---|
| `AGENTS.md` | +28/-0 | +38/-136 | D | |
| `.buildkite/test_areas/attention.yaml` | +1/-1 | +65/-7 | D | |
| `CMakeLists.txt` | +108/-2 | +390/-129 | D | |
| `csrc/moe/torch_bindings.cpp` | +2/-2 | +23/-2 | ? | |
| `csrc/rocm/ops.h` | +53/-0 | +43/-0 | ? | |
| `csrc/rocm/skinny_gemms.cuh` | — | +2716/-0 | ? | |
| `csrc/rocm/torch_bindings.cpp` | +63/-0 | +52/-3 | ? | |
| `csrc/sampler.cu` | +24/-0 | +0/-928 | ? | |
| `csrc/torch_bindings.cpp` | +11/-0 | +140/-53 | ? | |
| `.gitignore` | +18/-0 | +8/-0 | D | |
| `requirements/build/rocm.txt` | +26/-6 | +0/-19 | D | |
| `requirements/cuda.txt` | +1/-1 | +7/-7 | D | |
| `tests/config/test_speculative_draft_hf_overrides.py` | +43/-3 | +281/-20 | D | |
| `tests/kernels/attention/test_mha_attn.py` | +33/-8 | +18/-12 | D | |
| `tests/kernels/mamba/test_precopy_mamba_align.py` | +2/-1 | +12/-192 | D | |
| `tests/model_executor/layers/test_rocm_unquantized_gemm.py` | +460/-21 | +68/-7 | D | |
| `tests/models/multimodal/pooling/test_colultravbert.py` | +3/-0 | +1/-1 | D | |
| `tests/models/qwen4_exp/test_config.py` | +65/-0 | +209/-30 | D | |
| `tests/models/qwen4_exp/test_qsa_amd.py` | +333/-5 | +270/-21 | D | |
| `tests/models/qwen4_exp/test_qsa_reference.py` | +35/-9 | +985/-65 | D | |
| `tests/models/registry.py` | +17/-1 | +291/-248 | D | |
| `tests/models/transformers/test_backend.py` | +113/-8 | +1037/-46 | D | |
| `tests/quantization/test_moe_wna16.py` | +587/-0 | +112/-9 | D | |
| `tests/test_config.py` | +38/-2 | +2512/-661 | D | |
| `tests/v1/attention/test_sparse_mla_backends.py` | +85/-31 | +1490/-174 | D | |
| `tests/v1/engine/test_engine_args.py` | +43/-1 | +600/-0 | D | |
| `tests/v1/spec_decode/test_dflash2.py` | +88/-0 | +263/-21 | D | |
| `vllm/_aiter_ops.py` | +5/-4 | +1203/-131 | ? | |
| `vllm/config/attention.py` | +21/-1 | +113/-35 | ? | |
| `vllm/config/compilation.py` | +22/-0 | +321/-160 | ? | |
| `vllm/config/model.py` | +19/-0 | +377/-112 | ? | |
| `vllm/config/speculative.py` | +51/-8 | +760/-801 | ? | |
| `vllm/_custom_ops.py` | +245/-2 | +371/-1617 | ? | |
| `vllm/distributed/device_communicators/cuda_communicator.py` | +25/-1 | +76/-5 | ? | |
| `vllm/engine/arg_utils.py` | +79/-5 | +153/-87 | ? | |
| `vllm/envs.py` | +126/-0 | +307/-117 | ? | |
| `vllm/model_executor/layers/attention/attention.py` | +9/-7 | +85/-17 | ? | |
| `vllm/model_executor/layers/fused_moe/experts/triton_moe.py` | +16/-2 | +221/-37 | ? | |
| `vllm/model_executor/layers/fused_moe/fused_moe.py` | +113/-21 | +323/-95 | ? | |
| `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` | +592/-3 | +422/-256 | ? | |
| `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py` | +9/-0 | +203/-205 | ? | |
| `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | +69/-11 | +970/-232 | ? | |
| `vllm/model_executor/layers/mamba/mamba_mixer2.py` | +37/-0 | +206/-178 | ? | |
| `vllm/model_executor/layers/quantization/auto_gptq.py` | +13/-2 | +82/-39 | ? | |
| `vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_wna16.py` | +19/-2 | +3/-28 | ? | |
| `vllm/model_executor/layers/quantization/inc/schemes/inc_wna16_linear.py` | +40/-4 | +9/-8 | ? | |
| `vllm/model_executor/layers/quantization/moe_wna16.py` | +40/-0 | +11/-17 | ? | |
| `vllm/model_executor/layers/quantization/utils/fp8_utils.py` | +79/-22 | +145/-16 | ? | |
| `vllm/model_executor/layers/utils.py` | +592/-67 | +291/-38 | ? | |
| `vllm/model_executor/models/config.py` | +43/-0 | +872/-174 | ? | |
| `vllm/model_executor/models/deepseek_mtp.py` | +19/-6 | +15/-61 | ? | |
| `vllm/model_executor/models/deepseek_v2.py` | +74/-34 | +57/-123 | ? | |
| `vllm/model_executor/models/qwen3_5_mtp.py` | +177/-0 | +44/-54 | ? | |
| `vllm/model_executor/models/qwen3_5.py` | +2/-0 | +38/-29 | ? | |
| `vllm/model_executor/models/qwen3_dflash.py` | +48/-7 | +229/-74 | ? | |
| `vllm/model_executor/models/transformers/base.py` | +32/-19 | +564/-184 | ? | |
| `vllm/model_executor/models/transformers/mtp.py` | +139/-0 | +149/-0 | ? | |
| `vllm/models/minimax_m3/amd/model.py` | +126/-17 | +657/-313 | L | |
| `vllm/models/minimax_m3/amd/ops/index_topk.py` | +54/-9 | +72/-18 | L | |
| `vllm/models/minimax_m3/common/indexer.py` | +43/-15 | +163/-49 | L | |
| `vllm/models/minimax_m3/common/ops/sparse_attn.py` | +52/-0 | +37/-8 | L | |
| `vllm/models/minimax_m3/common/sparse_attention.py` | +22/-4 | +166/-50 | L | |
| `vllm/models/qwen4_exp/amd/model.py` | +43/-7 | +53/-23 | L | |
| `vllm/models/qwen4_exp/amd/ops/qsa.py` | +369/-22 | +246/-12 | L | |
| `vllm/models/qwen4_exp/amd/ple_layer.py` | +1050/-419 | +21/-2 | L | |
| `vllm/models/qwen4_exp/amd/qsa_indexer.py` | — | +445/-0 | L | |
| `vllm/models/qwen4_exp/amd/qsa.py` | +38/-12 | +283/-127 | L | |
| `vllm/models/qwen4_exp/common/qsa_indexer.py` | — | +967/-0 | L | |
| `vllm/platforms/rocm.py` | +404/-12 | +120/-77 | ? | |
| `vllm/v1/attention/ops/chunked_prefill_paged_decode.py` | +124/-29 | +13/-2 | ? | |
| `vllm/v1/attention/ops/triton_unified_attention.py` | +16/-2 | +384/-32 | ? | |
| `vllm/v1/core/kv_cache_utils.py` | +15/-0 | +213/-142 | ? | |
| `vllm/v1/hisparse/binding.py` | +2/-2 | +266/-88 | ? | |
| `vllm/v1/hisparse/runtime.py` | +10/-22 | +242/-242 | ? | |
| `vllm/v1/sample/ops/topk_topp_sampler.py` | +112/-0 | +57/-361 | ? | |
| `vllm/v1/spec_decode/llm_base_proposer.py` | +32/-5 | +0/-1862 | ? | |
| `vllm/v1/worker/gpu/model_runner.py` | +198/-43 | +340/-176 | ? | |
| `vllm/v1/worker/gpu_model_runner.py` | +10/-6 | +0/-7192 | ? | |
| `vllm/v1/worker/gpu/pp_utils.py` | +30/-44 | +124/-55 | ? | |
| `vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py` | +5/-2 | +19/-52 | ? | |
| `vllm/v1/worker/gpu_worker.py` | +8/-5 | +527/-265 | ? | |

## Open items for this train

1. **Classify the `?` rows** (per-file: our substantive commits, their deltas).
2. **Resolve**, starting with the mechanical classes (D, then C), and hand-merge L.
3. **Semantic-conflict watch list** — files where upstream changed a contract the
   fork calls into, so a clean auto-merge is untrustworthy:
   - `vllm/model_executor/layers/utils.py` — the fork's kernel-switch logging
     (`c98b8c1dfa`) sits in the dispatch this release rewrites.
   - `vllm/model_executor/layers/quantization/*` + `oracle/int_wna16.py` — the
     unified `process_weights_after_loading` signature (#57678) and
     `compute_hash()` -> `compile_factors()` (issue #91).
   - `vllm/config/attention.py`, `vllm/v1/attention/ops/*` — default
     `--block-size` 64 (#63231, issue #82) vs the custom FA's assumptions.
   - `vllm/config/compilation.py` — the PLE cudagraph-mode guard
     (`vllm/config/vllm.py:2156` lineage).
   - `vllm/envs.py` / `vllm/platforms/rocm.py` — fork env knobs and the anti-wedge
     path.
   - `vllm/model_executor/layers/mamba/*` — Mamba1 removal (#68177, issue #86).
   - `vllm/v1/worker/gpu/spec_decode/*`, `qwen3_dflash.py` — anchor-first
     DFlash/DFlash2 (#68827, issue #92); the fork's dflash row-0 fix may be
     superseded.
4. **Rebuild** the extensions (`ninja -C build/temp.linux-x86_64-cpython-312 -j2`)
   — mandatory; the in-tree `.so` is tracked-out.
5. **Validation ladder**: PPL probe (dense `Qwen3.5-27B-AWQ` **14.3750** is the
   exact baseline — name the checkpoint, the 10.5472 figure is a different model),
   then the TP=2 serving smoke, then Flash-Next TP=4.
6. **Cross-check the release notes** — issues #81-#92 are the pre-classified list
   of what this release changes for us.

> State at sheet creation: the merge is **in progress on the branch** (stopped at
> 81 conflicts, nothing resolved yet, `main` untouched and pushed). Resume with
> `git status` on `gfx906/v0.35.0`, or restart cleanly with
> `git merge --abort && git merge --no-commit --no-ff upstream/releases/v0.35.0`.


## Resolution status — session of 2026-12-20

**17 of 81 content conflicts resolved and staged; 64 remain.** The merge is
still open on `gfx906/v0.35.0` (`main` untouched at `gfx906/v0.33.0-final`).
Resolved files have their markers removed and are `git add`-ed, so the index
carries the progress; the 64 remaining still show as unmerged.

### Resolved (staged)

- `csrc/moe/torch_bindings.cpp`
- `requirements/build/rocm.txt`
- `tests/kernels/mamba/test_precopy_mamba_align.py`
- `tests/models/registry.py`
- `tests/v1/attention/test_sparse_mla_backends.py`
- `tests/v1/engine/test_engine_args.py`
- `vllm/engine/arg_utils.py`
- `vllm/envs.py`
- `vllm/model_executor/layers/quantization/auto_gptq.py`
- `vllm/model_executor/layers/quantization/inc/schemes/inc_wna16_linear.py`
- `vllm/models/minimax_m3/amd/ops/index_topk.py`
- `vllm/models/minimax_m3/common/ops/sparse_attn.py`
- `vllm/models/minimax_m3/common/sparse_attention.py`
- `vllm/v1/attention/ops/chunked_prefill_paged_decode.py`
- `vllm/v1/hisparse/runtime.py`
- `vllm/v1/spec_decode/llm_base_proposer.py`
- `vllm/v1/worker/gpu_model_runner.py`

**Three of these are modify/delete, not content conflicts** — they were
*delted upstream* and I have staged them as "keep ours", which is a decision
that must be revisited, not a resolution:

- `vllm/v1/worker/gpu_model_runner.py` — **the Model Runner V1 file**, removed
  with MRV1 itself (v0.34.0 #63373, issue #90). The fork has patches in it that
  need porting to MRV2, not the file kept. Highest-priority revisit.
- `vllm/v1/spec_decode/llm_base_proposer.py` — removed in the spec-decode rework.
- `requirements/build/rocm.txt` — removed with the ROCm 7.2 retirement (#61939).

### Pending, with the analysis already done (pick up here)

- `vllm/config/compilation.py` hunk 2 — upstream removed the MRV1 branch
  (`not use_v2_model_runner and ... adjust_cudagraph_sizes_for_spec_decode(...)`);
  our gfx906 sub-query-len capture-size restoration was nested *inside* it, so it
  must be re-expressed on upstream's new structure (see upstream ~1655).
- `vllm/model_executor/layers/mamba/mamba_mixer2.py` — upstream replaced our
  `get_kv_cache_spec` override with `get_cache_checkpoint_alignment()`. Port our
  env-gated default-OFF (`VLLM_GFX906_MAMBA_PREFILL_CKPT`) onto that method and
  shrink the imports (upstream needs only `itertools`; ours adds `os`,
  `Sequence`, `replace`).
- `vllm/model_executor/models/qwen3_dflash.py` hunk 2 — upstream refactored the
  fused-KV setup to `_reads_raw_weights()` + `refill_derived(...)`; our
  `_dense_kv_rows` pack-quantized path must be re-expressed on it.
- `vllm/model_executor/models/deepseek_v2.py` — our `on_gfx906()` gates on the
  fused `wk_weights_proj` now live in upstream's helpers
  (`init_indexer_wk_weights_proj`, `_try_load_fp8_indexer_wk`); port the guards
  there and drop our inline branches.
- `vllm/models/qwen4_exp/common/qsa_indexer.py` — upstream **renamed**
  `qsa_cache.py` -> `qsa_indexer.py` and `QSAKeyStateCache` -> `QSARawKeyCache`,
  `_QSAStateCache` -> `_QSAIndexerCache` (the `vllm/models/qwen4_exp/` family
  moved to the `_indexer` naming). Take upstream's names and re-apply our
  semantics; the same rename touches `amd/qsa_indexer.py`.
- `vllm/model_executor/models/transformers/base.py` hunk 2 — upstream no longer
  computes `layers_name`/`layers` with `attrgetter`; confirm where `layers` now
  comes from before taking either side.
- `vllm/v1/sample/ops/topk_topp_sampler.py` — our `CalledProcessError` import is
  now unused because upstream removed the AITER try/except that used it; decide
  drop-import vs restore-catch.
- The large both-sides files (`vllm/_custom_ops.py` ~1628 lines of conflict,
  `vllm/model_executor/layers/utils.py` 592/291, `platforms/rocm.py` 404/120,
  `qwen4_exp/amd/*`, `config/speculative.py`, the `tests/` set) are untouched.


## Session 2026-12-20 (b) - C++ side complete, build running

**25 of 81 resolved and staged; 56 remain.** All **C++ / CMake** conflicts are
done, so the HIP extension is buildable - which is the point: it shakes out
semantic breakage early, before the Python work.

### Ports made (upstream moved files out from under us)

- `csrc/rocm/skinny_gemms.cu` -> `.cuh` + `skinny_gemms_llmm1.cu`: our **LLMM1
  silent-truncation guards** were ported into the new `skinny_gemms_llmm1.cu`.
  The CMake entries for the old `.cu` names were dropped (stale) in favour of
  upstream's skinny-sources variable.
- `csrc/sampler.cu` -> `csrc/attention/dsa/topk/top_k_per_row.cu`: our copy was
  dropped. **Nothing lost** - upstream's new file already carries an equivalent
  LDS-bound guard (`topK <= 8192`), exactly our device-derived bound (gfx906's
  64 KiB / (2*4 B)). No fork patch needed.
- `csrc/torch_bindings.cpp`: our `selective_scan_fwd` binding was **dropped** -
  the op is gone with Mamba1 (#68177) and its implementation no longer exists in
  the merged tree (would have been a link error).

### Unions applied (both sides added)

`CMakeLists.txt` (marlin arches + LUT-B MoE), `csrc/torch_bindings.cpp`
(indexer_k_cache + fused MQA top-k; gptq_shuffle_awq_qweight + gdn_prefill_conv),
`csrc/rocm/torch_bindings.cpp` (gfx906 ops + RDNA ops), `csrc/rocm/ops.h`.

### Remaining 56

The Python set: `vllm/_custom_ops.py` (~1628 lines), `qwen4_exp/amd/*` QSA + PLE,
`platforms/rocm.py`, `model_executor/layers/utils.py`, `fused_moe/*` +
`oracle/int_wna16.py`, `config/{attention,speculative,model}.py`,
`deepseek_v2.py`/`qwen3_5.py`/`qwen3_5_mtp.py`, `v1/core/kv_cache_utils.py`, the
`tests/` corpus. Per-file notes for the analysed ones are in the section above.

### Modify/delete files -> issue #93

`gpu_model_runner.py` (port the step-timer patch to MRV2), `llm_base_proposer.py`,
`requirements/build/rocm.txt`.


## Session 2026-12-20 (c) - 58 of 81 staged, 23 left

Resolved this pass (all Python), bringing in the upstream refactors that moved
under our patches:

- **moved-file ports**: `fused_moe/kernel_triton` paths kept gfx906's `on_gfx906`
  branches on top of upstream's new `USE_TMA_A/B`, `offs_token_id` and TD-gating
  code; `pp_utils.py` fully to upstream (it reworked the aux-hidden-state relay;
  our single attr was referenced nowhere else) - **this also gives upstream's
  PP position relay**; `hisparse/binding.py` to upstream's kv-sharing-readers loop.
- **superseded fork code dropped**: `deepseek_mtp`/`deepseek_v2` indexer
  pending-fp8 + fused-`wk_weights_proj` stacked mapping (upstream now derives
  that weight via `refill_derived`), `moe_wna16`'s AutoGPTQ-API dynamic check
  (upstream's `match_dynamic_override`/`is_moe_layer_gptq_quantized` supersedes),
  `transformers/base.py`'s attrgetter rebind (upstream binds `layers` earlier),
  `test_rocm_unquantized_gemm`'s duplicate test (upstream extracted it into a
  shared helper), `eagle3_utils._inner_decoder` (dead), `CalledProcessError`
  import (dead).
- **fork code kept inside upstream structure**: `fused_moe.py` gfx906 scale
  handling (a_scale skip, `other=0`, b_scale-only accumulation), `models/config.py`
  gfx906 Gemma4 mixed-head-dim block ahead of upstream's nvfp4->FLASHINFER arm,
  `int_wna16.py` GFX906_HIP backend (detection prepended to upstream's expanded
  list + weight-processing arm), `layers/attention/attention.py` ROCm
  `customize_spec` wrapping on upstream's new `spec = / FullAttentionManager` form,
  `qwen3_5.py` fork kwargs on upstream's PP/tying-aware embedding.

**Merge-introduced bug found and fixed** (not visible to a marker grep): upstream
added `DeepseekV2Indexer.process_weights_after_loading()` calling
`fuse_indexer_wk_weights_proj(self)` unconditionally, but the fork's gfx906 branch
builds separate `wk`/`weights_proj` and no `wk_weights_proj`, and the helper reads
`indexer.wk_weights_proj` with no guard. Now gated on `not on_gfx906()`.

### Remaining 23

- `AGENTS.md`
- `tests/kernels/attention/test_mha_attn.py`
- `tests/models/qwen4_exp/test_config.py`
- `tests/models/qwen4_exp/test_qsa_amd.py`
- `tests/models/qwen4_exp/test_qsa_reference.py`
- `tests/models/transformers/test_backend.py`
- `tests/quantization/test_moe_wna16.py`
- `tests/test_config.py`
- `tests/v1/spec_decode/test_dflash2.py`
- `vllm/config/speculative.py`
- `vllm/_custom_ops.py`
- `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`
- `vllm/model_executor/layers/utils.py`
- `vllm/model_executor/models/transformers/mtp.py`
- `vllm/models/minimax_m3/amd/model.py`
- `vllm/models/minimax_m3/common/indexer.py`
- `vllm/models/qwen4_exp/amd/ops/qsa.py`
- `vllm/models/qwen4_exp/amd/ple_layer.py`
- `vllm/models/qwen4_exp/amd/qsa_indexer.py`
- `vllm/models/qwen4_exp/amd/qsa.py`
- `vllm/models/qwen4_exp/common/qsa_indexer.py`
- `vllm/platforms/rocm.py`
- `vllm/v1/attention/ops/triton_unified_attention.py`

Notable: `vllm/_custom_ops.py` (~1628 lines), the `qwen4_exp/amd/*` QSA+PLE set,
`platforms/rocm.py`, `layers/utils.py`, `config/speculative.py`,
`qwen_gdn_linear_attn.py`, `triton_unified_attention.py`, `minimax_m3/*`,
`transformers/mtp.py`, and the ~8 `tests/` files.


## Session 2026-12-20 (d) - 62 of 81 staged, 19 left (each analysed or flagged)

**QSA module rename propagated.** Upstream renamed `common/qsa_cache.py` ->
`common/qsa_indexer.py`, `amd/indexer_qsa.py` -> `amd/qsa_indexer.py`, and the
classes `_QSAStateCache` -> `_QSAIndexerCache`, `QSAKeyStateCache` ->
`QSARawKeyCache`. Resolved the two module files (fork copyright line kept; our
`validate_selection_width` + `QSA_ACTIVATION_DTYPES` imports kept because both
are still used; `dtype=indexer_dtype` taken since upstream drives it from the new
`indexer_kv_dtype` config). **The rename still has to land in the files below**:
`amd/qsa.py:68` imports `..common.qsa_cache`; `amd/ops/qsa.py:16` imports
`...common.qsa_cache`; `tests/models/qwen4_exp/test_qsa_reference.py:540,564` uses
`qsa_cache.QSAKeyStateCache`; `test_qsa_amd.py:1042,1055` imports
`amd.indexer_qsa`. (`_remap_qsa_cache_scale_scale_name` in the model files is an
unrelated checkpoint-key name - leave it.)

**minimax_m3/common/indexer.py**: kept the fork's `_normalize_indexer_kv_dtype`
and its float16/float32 arms (the extension matches the broadened
`IndexerKVDType` we kept in `config/attention.py`) and merged them into upstream's
new `cache_dtype`/`query_dtype`/`head_size` logic (which adds packed nvfp4) plus
its FlashInfer-MSA arm.

### Remaining 19 - notes for the next pass

- **`qwen4_exp/amd/ops/qsa.py` and `qwen4_exp/amd/qsa.py` (13 hunks combined) -
  hardest.** These are 3-way interleaved *dispatches*, not additive hunks: the
  shared kernel argument list belongs to whichever call was last opened, so the
  fork's row-tiled arm (`dot_is_native`/`use_tiled`/`_qsa_mqa_paged_tiled_kernel`,
  which also passes an extra `q.shape[0]`) and upstream's CDNA arm
  (`_ROWS_KERNEL_PROFILES`/`_qsa_mqa_paged_rows_kernel`, `num_warps=rows_warps`)
  each need the shared args duplicated verbatim. Reconstruct the whole dispatch
  function by hand; do not try to union hunk-by-hunk. Also apply the module
  rename above.
- **`ple_layer.py`** - the fork's mmap PLE (kept at promotion; the only impl that
  fits this 16 GB host) against upstream's PLE. Re-apply the standing decision:
  keep the mmap sharded table, take upstream's surrounding refactors.
- **`vllm/_custom_ops.py` (~1628 conflict lines)** - the largest single conflict;
  expect an upstream refactor of op registration rather than additive changes.
  Work it section by section against `git show upstream/releases/v0.35.0:...`.
- **`platforms/rocm.py`**, **`layers/utils.py`**, **`config/speculative.py`** -
  both sides large. `speculative.py` is upstream's spec-decode restructure (#92);
  expect our MTP/DFlash wiring to need re-expressing on the plugin API.
- **`qwen_gdn_linear_attn.py`** - see issues #84 (HIP GDN prefill + state fusion)
  and #87 (fused GDN MTP verify); upstream's rework, our MTP/state pieces.
- **`transformers/mtp.py`** - upstream reworked it (dropped `AutoModelForCausalLM`
  for `get_transformers_model_class`, added `in_single_pp_stage`/`_tracks_own_embed`
  and an `_offloader`/`NoopOffloader`). Our `pipeline_parallel()` + `_pp_indices()`
  draft-PP shim needs re-expressing or dropping - **check the merge-base first** to
  see whether the shim is the fork's.
- **`minimax_m3/amd/model.py`** (2 hunks), then the **8 `tests/` files**, which
  should follow their sources once those are resolved (`test_moe_wna16.py` tracks
  the oracle rework; `test_qsa_*` carry the renames above).


## Session 2026-12-20 (e) - 65 of 81 staged, 16 left

- `v1/attention/ops/triton_unified_attention.py`: union - fork's `on_gfx906`
  import/fallback plus upstream's RDNA (gfx1100/gfx1201) 2D/3D launch-config
  tables and their helpers.
- `models/minimax_m3/amd/model.py`: **kept ours on both hunks** (judgment call,
  watch at smoke time). The merged model body is the fork's design - the comment
  at ~line 812 says the lightning indexer (index_q/index_k) is *not* fused and
  builds a standalone `ReplicatedLinear` `index_q_proj` - and it uses
  `is_fused_shared_expert_enabled` shared-expert fusion, which lives only in our
  imperative `load_weights`. Upstream deleted that method in favour of a
  `WeightsMapper` whose `orig_to_new_stacked` maps `.index_q_proj` ->
  `(".qkv_proj", "index_q")`, a shard this model does not have, so taking theirs
  would mis-route the indexer weights and drop the shared-expert redirect.
  **If MiniMax-M3-AWQ-INT4 fails to load, this is the first place to look.**
- `test_qsa_reference.py`: kept our parametrized helper (dtype/cache_rope_positions)
  because the merged body references both names; applied the rename to `qsa_common`
  / `QSARawKeyCache`. Caught a duplicated `def _qsa_key_cache(` line (context line
  repeated inside the replacement) via ast.parse - then swept **all 51 .py
  resolutions with ast.parse: 51/51 clean.**


## Session 2026-12-20 (f) - 67 of 81 staged, 14 left

- `platforms/rocm.py`: kept the two gfx906 guards (both called in-file at 996/1091
  and covered by tests/platforms/test_gfx906_fallback_guard.py); dropped
  `flash_attn_triton_available()` as upstream-deleted + unreferenced (verified
  `@cache` is still used elsewhere first). Took upstream's `logger.debug_once`.
- `mamba/gdn/qwen_gdn_linear_attn.py`: **upstream v0.35 adopted our micro-opt.**
  It now allocates `core_attn_out` with `torch.empty` unconditionally (its comment
  explains every row up to num_actual_tokens is written and padding rows never
  reach sampled outputs) - exactly the fork's `GFX906_GDN_EMPTY_CORE_OUT` path,
  extended to the spec path. Took theirs. **Follow-up (not done): the constant
  `_GDN_EMPTY_CORE_OUT` at line 118 is now inert (defined, never read) and the
  README env table (`docs/gfx906/README.md:642`) plus DEVLOG-moe-opt.md:325 still
  advertise it - retire code + docs together.**
  h2: adopted upstream's `use_replayssm` branch and `beta_scale=` argument but
  kept the fork's `a_non_spec_decode`/`b_non_spec_decode` operands, which the
  merged file defines at 2175-2183 (index_select when non-spec rows are
  non-contiguous; upstream's plain `a[:num_decode_tokens]` would be wrong there).


## Session 2026-12-20 (g) - 69 of 81 staged, 12 left. BUILD GREEN: rc=0, 45/45 steps, 40 MB _rocm_C.abi3.so installed.

### The provenance check (new, high-leverage)

For a conflicted file ask **"who touched it on main, and is main's newest commit
in v0.35's ancestry?"**:

    git log --format='%h %s' main -- <path>
    git merge-base --is-ancestor <newest> upstream/releases/v0.35.0

If the history is all upstream PRs and v0.35's version is a superset, the file is
resolved with `git checkout --theirs -- <path>` plus a re-stage - one move instead
of N hunks.

- `transformers/mtp.py`: single commit (26b7f759d3, PR #61270), no fork commits.
  `--is-ancestor` said **NO**, which looked like "main has upstream work v0.35
  lacks" - but the same PR is on the v0.35 line as `6ba5dbeeb0` (cherry-pick), and
  v0.35 adds `b32a87094a` (offload `_offloader`), **`663daccfb9` "[Spec Decode][PP]
  Run draft models as a single pipeline stage"** and `8b014b2cbe`. That PP commit is
  exactly what ours' `pipeline_parallel()`/`_pp_indices()` shim did, so taking
  theirs **preserves the behaviour** rather than dropping it (:2 vs :3 was only
  +19/-9). **Lesson: a NO from --is-ancestor is not proof of divergence on release
  trains - check for the same PR subject under another hash.**
- `tests/models/transformers/test_backend.py`: 19 commits, all upstream PRs (0
  fork), :2 vs :3 = +923/-37 -> resolved wholesale with `--theirs`.

### Remaining 12

- `tests/kernels/attention/test_mha_attn.py`
- `tests/models/qwen4_exp/test_config.py`
- `tests/models/qwen4_exp/test_qsa_amd.py`
- `tests/quantization/test_moe_wna16.py`
- `tests/test_config.py`
- `tests/v1/spec_decode/test_dflash2.py`
- `vllm/config/speculative.py`
- `vllm/_custom_ops.py`
- `vllm/model_executor/layers/utils.py`
- `vllm/models/qwen4_exp/amd/ops/qsa.py`
- `vllm/models/qwen4_exp/amd/ple_layer.py`
- `vllm/models/qwen4_exp/amd/qsa.py`

The QSA `ple_layer.py`/`qsa.py`/`ops/qsa.py` set is the fork's own Qwen4Exp code
(5-6 fork commits each) and `layers/utils.py` has 27 - those need real merging.
`_custom_ops.py` (19 fork commits) too. Consider the provenance check per file
(it already told us `test_backend.py` was safe and that the qwen4_exp files are not).


## Session 2026-12-20 (h) - 71 of 81 staged, 10 left

- `tests/kernels/attention/test_mha_attn.py`: union on both hunks. Imports now
  carry upstream's `on_cdna` **and** the fork's `on_gfx906`; the hip case keeps
  upstream's `aiter_mha_enabled` parametrization and adds the fork's base case
  (`CUSTOM` on gfx906 - the MI50 ViT path is its own backend, commit 1b2d23c016 /
  #72, else upstream's FLASH_ATTN). Verified statically that both patch targets
  exist (`rocm_aiter_ops.is_mha_enabled` at _aiter_ops.py:2727, `on_cdna` in
  platforms/rocm.py) - a live import check is impossible until the last marker
  files are resolved.
- `tests/test_config.py`: took theirs. **Our test called
  `VllmConfig._is_dflash_candidate_draft`, which upstream removed with Model
  Runner V1 (#63373) - grepped and confirmed the method is gone from
  vllm/config/vllm.py**, so the test could only fail (this is the same MRV1
  removal tracked in issue #93). Our other parametrized (V1/V2) form of the
  cudagraph-size test also covered the V1 path; the fork's real test
  (`..._gfx906_spec_cg_small_restores_sizes`) is a separate function below the
  conflict and survives untouched (verified: 1 occurrence).

### Remaining 10

- `tests/models/qwen4_exp/test_config.py`
- `tests/models/qwen4_exp/test_qsa_amd.py`
- `tests/quantization/test_moe_wna16.py`
- `tests/v1/spec_decode/test_dflash2.py`
- `vllm/config/speculative.py`
- `vllm/_custom_ops.py`
- `vllm/model_executor/layers/utils.py`
- `vllm/models/qwen4_exp/amd/ops/qsa.py`
- `vllm/models/qwen4_exp/amd/ple_layer.py`
- `vllm/models/qwen4_exp/amd/qsa.py`

All >=3 fork commits each; `layers/utils.py` (27) and `_custom_ops.py` (19) are
the heavy ones, the `qwen4_exp/amd/*` trio is the fork's own model code.


## Session 2026-12-20 (i) - 71 of 81 staged, 10 left. ple_layer.py mapped, not resolved.

`vllm/models/qwen4_exp/amd/ple_layer.py` is a **structural replacement**, not a
hunk merge - do not union it. The shapes:

  ours (main):  def _short_conv_dilated_decode_batched    (#939)
                def _short_conv_dilated_prefill_batched   (#1006)
                def _short_conv_dilated_spec_batched      (#1138)
                def _short_conv_dilated_dispatch          (#1274)
                callers: #1355, #1377 use ..._decode_batched
  theirs (v0.35): def get_cache_checkpoint_alignment -> 1
                  def _short_conv_dilated_dispatch        (#531, only one)

Upstream collapsed the three batched variants into one dispatch that selects
`ple_conv(mode="prefill" | "decode", ...)` internally - which is exactly the body
of the h2 conflict (theirs' side is that ple_conv dispatch; ours' side is the
"3. Merge both parts back into the original token order" return block for the
spec/non-spec split).

The trap: h1's conflict is only the two `def` lines; the parameter list AND body
below them are *common*, so a plain union produces two defs sharing one body. Git
merged the body as common, i.e. ours' decode_batched body == theirs' dispatch body,
so the collision is at the def/return level, not the body level.

**Decision needed next pass (not taken here):** upstream's single dispatch is the
coherent design and supersedes ours' four-method split, so taking theirs for all
three hunks is likely right - but it **drops the fork's spec-batched path**
(`_short_conv_dilated_spec_batched`) and the spec/non-spec merge block. Check
whether upstream's dispatch covers spec decode before accepting; the fork's serving
deployments do not use spec decode (README), which makes taking theirs acceptable
but it must be a conscious call, and `_short_conv_dilated_spec_batched`'s callers
must be re-checked. `get_cache_checkpoint_alignment` is upstream's new hook (the
same shape as the mamba_mixer2 one already resolved).


## Session 2026-12-20 (j) - 73 of 81 staged, 8 left

Both resolved by the "are both sides additions?" test, not by hunk union guesswork:

- `tests/v1/spec_decode/test_dflash2.py`: both sides append new tests at EOF
  (ours = the fork's fp16 residual-rescale tests, commit cc9e994ac9; theirs = three
  upstream tests). Union. Verified first that the fork's SUT still exists
  (`fit_residual_stream_to_fp16` at qwen3_dflash2.py:31) and that theirs' helpers
  (`_score_edges`, `LogitsProcessor`, `ParallelLMHead`, `_EMBEDDING`) are all
  present.
- `tests/models/qwen4_exp/test_config.py`: same shape - ours adds `_QSA_KWARGS` +
  `test_qsa_selection_width_is_a_runtime_property` (fork commit 55771af9ea), theirs
  adds the qkv-mapping / model-state tests. Union. Verified all 7 symbols the
  merged tests need are present (`_text_config`, `_QSA_KWARGS`,
  `Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration`, `should_ignore_layer`,
  `Qwen4ExpModelState`, `AmdQwen4ExpModelState`).

**The check that makes these safe: resolve the hunk, then grep every name the two
sides' code references.** A union of two additions is only correct if both halves'
symbols exist in the merged file - that is what catches an addition whose helper
was removed upstream (as with `_is_dflash_candidate_draft` in tests/test_config.py).

### Remaining 8

- `tests/models/qwen4_exp/test_qsa_amd.py`
- `tests/quantization/test_moe_wna16.py`
- `vllm/config/speculative.py`
- `vllm/_custom_ops.py`
- `vllm/model_executor/layers/utils.py`
- `vllm/models/qwen4_exp/amd/ops/qsa.py`
- `vllm/models/qwen4_exp/amd/ple_layer.py`
- `vllm/models/qwen4_exp/amd/qsa.py`


## Session 2026-12-20 (k) - 74 of 81 staged, 7 left

- `tests/quantization/test_moe_wna16.py`: **shape A, union.** Both sides append
  tests at EOF - ours `_ep_qzeros_loader` + `test_w2_qzeros_loader_is_expert_parallel_aware`
  (P32-9/#69), theirs `_routed_experts_layer` + `_wna16_config` +
  `test_moe_wna16_experts_follow_the_checkpoint_exclusions`. Checked before
  unioning: the API our side touches survives -
  `MoeWNA16Method.get_weight_loader(layer, weight_loader)` still has that 2-arg
  shape at moe_wna16.py:542, and `moe_wna16.get_tp_group` /
  `get_tensor_model_parallel_rank` (the two monkeypatch targets) are both still
  present. No duplicate defs after the union.

### `vllm/config/speculative.py` - classified, NOT resolved (needs a full method read)

Three hunks, and they are not uniform:

- **h1 (1428-1448)**: ours' side is **one line** (`if not callable(target_hf_overrides):`),
  theirs' side is a ~17-line block (`if callable(...): return functools.partial(
  SpeculativeConfig._apply_composed_hf_override, ...)` then `if not isinstance(...)
  or not target_hf_overrides:`). Shape **R** - the fork's single guard line sits
  where upstream has a restructured guard. Do not union.
- **h2 (1455-1461)**: 3 lines each; small.
- **h3 (1545-1889)**: ours' side is a **~343-line block**, theirs' side is empty.
  The `raise ValueError(...)` + `config_cls.apply_options(self)` tail sits just
  after the marker, so ours' block is an insertion inside an if/elif chain whose
  continuation is common. This is the area upstream reworked for the spec-decode
  plugin API (#92); the fork's `index_share_for_mtp_iteration` MTP wiring is
  visible at the end of the block. **Read the whole enclosing method before
  touching any of the three hunks** - h1's structure and h3's insertion are
  probably the same refactor seen from two angles.

Upstream's recent commits here: `9172ffc42e` (let out-of-tree platforms register FP8
MoE experts), `9b1d98140f` (FP8 DSpark draft through the speculative config) - i.e.
the plugin/registration rework.

### Remaining 7

- `tests/models/qwen4_exp/test_qsa_amd.py`
- `vllm/config/speculative.py`
- `vllm/_custom_ops.py`
- `vllm/model_executor/layers/utils.py`
- `vllm/models/qwen4_exp/amd/ops/qsa.py`
- `vllm/models/qwen4_exp/amd/ple_layer.py`
- `vllm/models/qwen4_exp/amd/qsa.py`


## Session 2026-12-20 (l) - the sweep's new mid-merge filter found 3 real bugs

Folding the "ast.parse the *resolved* set" habit into `post-merge-sweep.sh` (checks
2-4 now exclude files that still carry markers, so the signal is about resolutions
rather than the obviously-unfinished files) immediately caught three defects. Two
were **mine**, from resolutions earlier in this session, and neither showed up in a
marker grep:

1. `vllm/model_executor/layers/attention/attention.py:743` - my union kept
   `FullAttentionSpec(...)`, but upstream **renamed that class**: there is no
   `FullAttentionSpec` anywhere in the merged tree, and the same file uses
   `AttentionSpec` at 692/715. Fixed to `AttentionSpec` (0 refs left).
2. `vllm/models/minimax_m3/amd/model.py` - I kept the fork's `load_weights`, but
   the file's import block had merged to theirs, which had dropped
   `default_weight_loader`, `maybe_remap_kv_scale_name` and
   `is_pp_missing_parameter` (upstream deleted the method that used them). The
   method body referenced all three -> NameError on first load. Re-added the
   `weight_utils` import block and `is_pp_missing_parameter`.
   **This is the cost of taking "ours" for a method body: its imports live in a
   different hunk and do not come with it.**
3. `vllm/model_executor/layers/mamba/ops/ssd_chunk_scan.py` - **auto-merged, no
   marker**, a genuine semantic conflict. Upstream's new `USE_TD` branch (tensor
   descriptors) builds `tl.make_tensor_descriptor(prev_states_ptr, ...,
   strides=[prev_states_hdim, 1], ...)`, but the *fork* restructured the state
   pointers: it has no `prev_states_ptr`/`prev_states_hdim` parameters (the
   signature has `states_ptr` + `stride_states_*`), and computes the
   previous-chunk pointer inline as
   `states_ptr + (pid_c - 1) * stride_states_chunk + pid_h * stride_states_head`
   (merged lines 361-367), with `initstates_ptr` for the fresh-sequence case.
   Upstream's TD condition is also `HAS_INITSTATES or (seq_idx == seq_idx_prev)`
   where the fork has a three-way `if/elif/else`. **Not fixed by guessing** - the
   TD branch must be re-expressed on the fork's pointer scheme *and* its
   three-way branch structure. It is dead code unless `USE_TD` is true (Triton
   resolves the constexpr `if`, so gfx906 never traces it), so it does not block a
   boot, but it is broken code and it keeps `post-merge-sweep.sh` red until ported.

Lesson the script now enforces: **a marker-free file can still be broken, and the
cheapest way to find out is to parse the resolved set as a set.**


### 2026-12-20 (l2) - ssd_chunk_scan.py TD conflict RESOLVED (ported, not reverted)

The decision reversed twice, and both reversals were correct:

1. First instinct: "auto-merged, no fork commits" -> take upstream's blob. **Wrong**:
   `git log main -- <f>` did list fork commits (`ff063e44e2`, `e5abe6cab1`).
2. The file had already been overwritten with upstream's blob, so it was restored by
   recomputing the auto-merge (`git merge-file -p ours base theirs`, which is what
   git itself ran). **Do that before examining anything.**
3. `git show e5abe6cab1 -- <f>` then showed exactly what the fork did: it **deleted
   upstream's prelude** and inlined the pointer math.

    -    if HAS_INITSTATES and (seq_idx != seq_idx_prev):
    -        prev_states_ptr = (... initstates_ptr ...)
    -        prev_states_hdim = stride_init_states_hdim
    -    else:
    -        prev_states_ptr = (states_ptr + (pid_c - 1) * stride_states_chunk + ...)

   So upstream's new `USE_TD` arm references two names the fork's scheme does not
   have. Taking upstream's blob would have silently reverted the fork's change.

**Resolution:** keep the fork's inline scheme, and re-express the TD arm on it -
same three-way selection (`HAS_INITSTATES and is_fresh_seq` -> `initstates_ptr`;
`not HAS_INITSTATES and is_fresh_seq` -> zeros/skip the dot; else -> `states_ptr`
+ `(pid_c - 1) * stride_states_chunk`), then one descriptor on the chosen base.
Only the TD arm changed; the fork's validated masked branches are untouched.
`USE_TD` is False on gfx906, so Triton never traces this arm there - it cannot
regress this box, and it un-breaks the XPU/CUDA descriptor path, which was simply
undefined-name broken after the auto-merge.

Residual: the fork's prelude removal may itself have been an accidental revert
(`e5abe6cab1` is the Nemotron onboarding, not a kernel change), so upstream's
cleaner prelude-based form is a candidate cleanup later - but that touches the
live gfx906 path and needs the Nemotron PPL gate to justify, so it is NOT done
here. `ruff F821` on the file: clean.


## Session 2026-12-20 (m) - qwen4_exp QSA: the rename propagation was deeper than recorded

Upstream's QSA rename is a **five-name propagation**, not the two names I first
recorded. Complete table (all confirmed against the merged tree):

| old (fork)                    | new (v0.35)                    |
| ----------------------------- | ------------------------------ |
| `common/qsa_cache.py`         | `common/qsa_indexer.py`        |
| `amd/indexer_qsa.py`          | `amd/qsa_indexer.py`           |
| `_QSAStateCache`              | `_QSAIndexerCache`             |
| `QSAKeyStateCache`            | `QSARawKeyCache`               |
| `QSAForwardMetadata`          | `QSAIndexerMetadata`           |
| `QSAMetadataBuilder`          | `QSAIndexerMetadataBuilder`    |

`QSAForwardMetadata`/`QSAMetadataBuilder` were missed: they were **dropped from the
merged file entirely** (upstream renamed them), so the fork's `amd/qsa.py` import
named a symbol that no longer exists - an ImportError at module import, invisible to
a marker grep because the name sits in a *resolved* hunk. Both `nvidia/*` files
already used the new names, which is what gave it away.

**Fixed:** the stale `common.qsa_cache` import in `amd/ops/qsa.py`;
`amd/qsa.py` h2 (stale module + stale class name) now imports
`QSA_ACTIVATION_DTYPES`, `QSAIndexerMetadata`, `qsa_kv_cache_dtype` from
`..common.qsa_indexer` plus upstream's `TYPE_CHECKING` block. Tree-wide stale
`qsa_cache` / `QSAForwardMetadata` / `QSAMetadataBuilder` references: 0.

### `amd/qsa.py` h3-h8 - analysed, one coherent union (not yet applied)

It is a **capability divergence**, not a conflict of intent: the fork added FP16
activations, upstream added FP8-e4m3 KV cache. Both belong.

- h3/h4: ours `"float16"` / `supported_dtypes = list(QSA_ACTIVATION_DTYPES)` - keep
  ours (the fork's activation set), and keep upstream's `"bfloat16"` entry; they are
  adjacent list entries, so union.
- h8: ours tests `kv_cache_dtype not in _OCTAVE_CACHE_DTYPES`, theirs
  `not in _QSA_CACHE_DTYPES`. **`_QSA_CACHE_DTYPES` already contains the Octave
  dtypes** (`*_OCTAVE_CACHE_DTYPES` inside its definition, merged line ~190), so
  theirs' membership test is the superset -> take theirs' set **plus** our
  activation check: `not in _QSA_CACHE_DTYPES and kv_cache_torch_dtype not in
  QSA_ACTIVATION_DTYPES`.
- h5/h6/h7: the messages and the fp8 branch follow from the above; h6 adds
  upstream's `if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):` arm alongside our
  activation-dtype validation.
- h1: keep the fork's copyright line, take upstream's one-line docstring.


### 2026-12-20 (m2) - amd/qsa.py h1/h3/h4 resolved (4 hunks left)

- **h1**: kept the fork's copyright line and `import os` (verified `os.*` is used in
  the module), took upstream's docstring ("...and native Octave HIP kernels") and its
  `TYPE_CHECKING` import, which the h2 import block needs.
- **h3**: union of the `_QSA_CACHE_DTYPES` entries - ours `"float16"` plus upstream's
  `"bfloat16"`, `"fp8"`, `"fp8_e4m3"` (the tuple already splats
  `*_OCTAVE_CACHE_DTYPES` at the end, so the Octave entries were never in dispute).
- **h4**: kept ours `supported_dtypes = list(QSA_ACTIVATION_DTYPES)` (fp16+bf16;
  upstream narrowed activations to bf16) and kept upstream's two-line comment that
  documents the new kv-cache dtypes.

Remaining in this file: **h5** (error-message wording), **h6** (upstream's
`kv_cache_dtype in ("fp8", "fp8_e4m3")` arm alongside our activation-dtype
validation), **h7** (`model_config.dtype not in QSA_ACTIVATION_DTYPES` vs
`!= torch.bfloat16` - ours is the fork's broader set), **h8** (the membership test:
take `_QSA_CACHE_DTYPES` as the superset **plus** our `QSA_ACTIVATION_DTYPES`
activation check, per the (m) note above). These four are one coupled union around
the fp8 cache path; do them together.


### 2026-12-20 (m3) - amd/qsa.py remaining 4: accurate marker map (line numbers shift after each resolution)

The earlier h5-h8 line numbers went stale the moment h1/h3/h4 were resolved. Current
map - **re-derive it, do not reuse these numbers**:

| hunk | lines | ours | theirs | decision |
| ---- | ----- | ---- | ------ | -------- |
| 1 | 246-250 | 1 line: msg "an FP16, BF16 or Octave main KV cache" | 1 line: "a BF16, FP8-e4m3, or Octave main KV cache" | merge the wording: both capabilities exist |
| 2 | 495-517 | ~4 lines: `if query.dtype not in QSA_ACTIVATION_DTYPES or key_cache.d...` | ~17 lines: `if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):` + the unit-scales requirement (`layer._k_scale_float != 1.0 ...`, "the NVIDIA port's host-side dequant fold is not yet ported here") | keep both: our activation/key validation **then** upstream's fp8 arm |
| 3 | 554-567 | ~5 lines: `if model_config.dtype not in QSA_ACTIVATION_DTYPES:` + raise | ~6 lines: `if model_config.dtype != torch.bfloat16:` + raise ("requires a BF16, FP8-e4m3, or Octave main KV cache") | ours' set (fp16+bf16) + upstream's message |
| 4 | 646-658 | `kv_cache_dtype not in _OCTAVE_CACHE_DTYPES and kv_cache_torch_dtype not in QSA_ACTIVATION_DTYPES` | `kv_cache_dtype not in _QSA_CACHE_DTYPES and kv_cache_torch_dtype != torch.bfloat16` | `_QSA_CACHE_DTYPES` (already contains the Octave dtypes) **plus** our `QSA_ACTIVATION_DTYPES` check |

h2/h3/h4 are one coupled union around upstream's fp8 cache path - resolve them in
one sitting with the full text of each side in front of you (the 18-line fp8 arm in
h2 matters most: it fails closed when an fp8 KV cache has non-unit scales, which is
a real constraint on the AMD path).


### 2026-12-20 (m4) - amd/qsa.py down to ONE hunk (the fp8 arm)

Resolved h1, h3, h4 (descending index order so the indices do not shift past the
couple site). Merged message: "Qwen4Exp QSA requires an FP16/BF16, FP8-e4m3, or
Octave main KV cache".

- h1: message only; the check above it was already `_QSA_CACHE_DTYPES`.
- h3: kept our `model_config.dtype not in QSA_ACTIVATION_DTYPES` (FP16/BF16
  activations) and took upstream's `cache_dtype = qsa_kv_cache_dtype(cache_config,
  prefix)` normalization (ours read `cache_config.cache_dtype` raw) with the merged
  message. Note both sides ended on the message line with the common `)` below, so
  the union correctly leaves exactly one `raise`.
- h4: `_QSA_CACHE_DTYPES` (superset - it splats `*_OCTAVE_CACHE_DTYPES` and now also
  carries fp8/fp8_e4m3) **and** our `kv_cache_torch_dtype not in
  QSA_ACTIVATION_DTYPES`. For an fp8 cache the first conjunct is False, so the
  activation check is short-circuited and the fp8 cache is accepted.

**LAST HUNK (line ~495):** ours is a ~4-line
`if query.dtype not in QSA_ACTIVATION_DTYPES or key_cache.dtype != query.dtype:`
+ raise; theirs is a ~17-line `if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):` arm
that requires unit `_k_scale_float`/`_v_scale_float` and fails closed with "the
NVIDIA port's host-side dequant fold is not yet ported here". Keep **both**: our
validation first, then upstream's fp8 arm. Read the full 17 lines before editing -
that arm is the only thing standing between an fp8 KV cache and silently wrong
attention on the AMD path.


## ple_layer.py (AMD) - resolved to OURS (fork mmap PLE)

**Decision: keep the fork's AMD PLE.** Upstream v0.35's `Qwen4ExpNGramEmbedding` keeps
the 128-shard table in pinned host memory (`cpu_offload=True`, UVA `sync_lookup`);
that is ~96 GiB of *pinned* RAM on a 16 GB box. The fork's
`MmapShardedNGramEmbedding` maps the shards lazily out of the safetensors files, which
is why Flash-Next loads here at all. Same call as the v0.33 promotion
(`ple_layer.py` -> main's mmap PLE), so the precedent is consistent.

The three conflicts resolved to ours:
- **h1** - method layout: keeps `_apply_norm` / `_short_conv_fallback` /
  `_short_conv_dilated_{decode,prefill,spec}_batched` / `_short_conv_dilated_dispatch`.
  Drops upstream's single `_short_conv_dilated_dispatch` + `get_cache_checkpoint_alignment`
  (returns 1 upstream). Not adding that hook is *correct* here: the merged
  `MambaBase.get_cache_checkpoint_alignment` defaults to `None` (abstract.py:74-81) and
  its caller bails on `None` (abstract.py:135), which is exactly the fork's stance
  (prefill checkpoints are gated off on gfx906).
- **h2** - keeps the fork's spec/non-spec merge tail instead of upstream's
  `ple_conv(mode="prefill"|"decode")` body (which lives in `common/ops/ple.py` and is
  used by `nvidia/ple_layer.py`, untouched).
- **h3** - keeps ours (no docstring for the embedding escape); upstream's wording
  described their implementation.

**Upstream bits the auto-merge kept, deliberately left in place** (inert, and keeping
them means the file matches the merged `MambaBase`/checkpoint API): the
`MambaPrefillCheckpointExporter` import and `self._checkpoint_exporter = ...` in
`__init__`, plus a docstring backtick restyle. `checkpoint.py` exists in the merged
tree (class at line 166). Nothing invokes the exporter from the fork's dispatch.

### Pre-existing (NOT merge-induced) fork inconsistency, recorded for the PLE workstream

`tests/models/qwen4_exp/test_ple.py` (a clean auto-merge; 21 fork commits) calls
`torch.ops.vllm.qwen4_exp_amd_ple_ngram_embedding_pinned` in
`test_amd_pinned_embedding_output_written_under_{compile,cudagraph_capture}`, but
**main's own** `amd/ple_layer.py` registers only `qwen4_exp_amd_ple_ngram_embedding`
and `qwen4_exp_ple_short_conv` - the pinned path was folded into the single embedding
op (the old implementation sits commented out at lines 1494-1508). So those two tests
reference an op that no longer exists on `main`, independent of this merge. Not fixed
here (it is a fork design decision, and the AMD PLE tests cannot be collected as a
directory until the `amd/ops/hc.py` vs `nvidia/ops/hc.py` op-name clash is settled).


## layers/utils.py - rocm_unquantized_gemm_impl (5 hunks)

Fork keeps its dispatch; upstream's two new self-contained arms are ported in.

- **h1** imports: union, minus `on_gfx11` (its only user was upstream's wvsplitk stride
  relaxation, which is not ported - see h4). Keeping an unused import would have been
  the only new ruff finding; the resolved file's ruff issue set is now *identical* to
  ours' baseline (12 pre-existing E501s).
- **h2** keeps the fork's `wvsplitkrc_dispatch` probe (it sits behind the fork's
  `if not on_gfx906():` gate, where `cu_count` is meaningful) and adds upstream's
  `swmmac_bias_compatible`. `skinny_operands_compatible` already follows in the
  context - deliberately not duplicated.
- **h3** adds upstream's rdna4 `use_skinny_n5to8` -> `ops.swmmac_gemm` arm *inside the
  same `not on_gfx906()` gate* (8-space indent; the diff's inner hunks are easy to
  place one level too shallow). Verified `ops.swmmac_gemm` is real in this tree: the
  C++ binds `swmmacGEMM` (csrc/rocm/torch_bindings.cpp:56) and the merge brought in
  the Python wrapper `def swmmac_gemm` (_custom_ops.py:2331). Inert on gfx906
  (`on_rdna4()` is False).
- **h4** keeps the fork's single `use_skinny` gate. Not ported: upstream's
  `use_wvsplitk`/`use_llmm1`/`skinny_gemm_enabled` split and the gfx11 row-stride
  relaxation. The fork's gate plus the GEMV chain below reaches the same ops, carries
  the gfx906-only arms upstream lacks (`_gfx906_skinny8`, `_llmm1_tiny_m`,
  `_gfx906_gemv_long_k`, `_gfx906_spec_gemv_m4`, the m=5120 carve-out, the fp32
  `torch.mv` path, the lm_head weight cap), and on gfx11 a row-strided weight still
  reaches wvSplitK through `elif m > 8 and 0 < n <= 4 and (on_gfx9() or on_gfx1x())`,
  so the dropped relaxation is not a functional gap.
- **h5** keeps the fork's spec-GEMV tail and adds upstream's AITER `tgemm` guard
  (int32 C offsets / 4 GiB descriptors, ROCm/aiter#6853) before the native fallback.

### Process lesson (cost me one scrambled file this session)

`resolve(path, idx, text)` replaces the **idx-th remaining** conflict, so after each
call the next hunk is *again* index 1. I used 1,2,3 for three consecutive hunks: the
first landed correctly and the other two were written into the wrong sites (h3 and h5
were replaced by h2's and h3's text), silently - the file still parsed once the
markers were gone. Recovered with `git checkout --merge -- <path>`, which rebuilds the
conflicted worktree from the index stages. **Always resolve index 1 N times in
top-to-bottom order, and assert the target hunk's first line before each call**
(the helper in `.agents/skills/upstream-merge/scripts/` now does this).


## config/speculative.py - 3 hunks, all resolved to upstream (verified, not assumed)

- **h1/h2** (`compose_draft_hf_overrides`): took upstream's guard order plus
  `_select_draft_hf_overrides` / `_apply_dict_then_arch_override` (rope-relevant dict
  keys now reach the draft, #58080). Upstream **kept the fork's
  `_apply_composed_hf_override` unchanged** (identical in both sides), and the
  auto-merged docstring was already upstream's - so taking their side loses nothing.
- **h3** (342 lines): removed the fork's block; upstream's side was empty.

  The proof that dropping it loses no fork work is a three-way count, not a
  judgement: `is_xpress` ours 3 / theirs 0 / **base 3**, `dspark_draft_topk`
  13 / 3 / **13**, and the conflict's discriminating line
  `draft_hf_overrides = SpeculativeConfig.compose_draft_hf_overrides(` is present in
  ours *and* base. Meanwhile `_METHOD_SPECIFIC_OPTIONS`, `apply_options` and
  `supported_options` are 0 in ours and base and >0 in theirs: upstream's #92
  spec-decode plugin rework replaced a region the fork had never patched. The
  remaining fork-visible field, `index_share_for_mtp_iteration`, is still fully
  supported upstream (field, method-option list, arch detection, and the
  `uses_index_share_for_mtp`-style property at ~2108).
  Post-resolution the method calls `config_cls.apply_options(self)`,
  `config_cls.projects_context_kv` and `config_cls.supported_options`, all provided by
  `vllm/v1/worker/gpu/spec_decode/speculator_config.py`
  (`get_method_config_class`:435, `get_speculator_config_class`:469) which this file
  already imports at lines 33-35.

### New trap: a conflict boundary can glue two sides' *different* constructs

The auto-merge had stitched ours' `if self.index_share_for_mtp_iteration is not None:`
(lines 341-342 of our side) directly onto **upstream's**
`raise ValueError(f"{option} is not supported with speculative method ...")` from the
`_METHOD_SPECIFIC_OPTIONS` loop. That reads as a plausible validation and parses
cleanly - the giveaway is only visible when you check whether the glued tail belongs
to the same construct as its head (upstream's raise references `option` and
`self.custom_method`, neither of which exists in ours' block). Before resolving a
large one-sided conflict, read the *joint*, not just the sides.


## tests/models/qwen4_exp/test_qsa_amd.py - resolved to ours + upstream's unique coverage

Two overlapping AMD-QSA suites for the same module (ours 821 lines, theirs 742), and
the auto-merge had kept **both** copies of `_qsa_mqa_paged_reference` and
`test_qsa_mqa_paged_matches_reference` (the step-5 duplicate-def WARN). A hand union of
two suites is not worth the risk, so: took ours (the fork's suite, which covers the
fork-only paths - `test_qsa_mqa_paged_route_selection` for the tiled arm,
`test_reference_block_ranks_*`, `test_addressable_token_topk_*`) and appended upstream's
two genuinely-new tests:

- `test_qsa_select_bounds_columns_to_max_seq_len` - the rows-profile column bound,
  i.e. the `_ROWS_KERNEL_PROFILES`/UPCAST_FP8 behaviour this merge adopted into
  `ops/qsa.py`.
- `test_qsa_impl_constructs_with_fp8_kv` - fp8 KV construction, i.e. the fp8 support
  adopted into `amd/qsa.py`.

Upstream's 5-argument `_qsa_mqa_paged_reference` came along as
`_qsa_mqa_paged_reference_upstream`: the fork's same-named helper has a different
contract (it takes query_positions/sequence_lengths/compress_ratio and returns the full
logits), so the ported test could not use it. Verified
`Qwen4ExpQSAImpl.__init__(num_heads, head_size, scale, num_kv_heads, kv_cache_dtype)`
in the resolved `amd/qsa.py` matches the fp8 test's call.

**Also propagated the QSA module rename into this test file**: ours still imported
`amd.indexer_qsa` in 6 places (module import, `Qwen4Indexer` import, two
`monkeypatch.setattr` targets, two lazy `addressable_token_topk` imports). This is the
same marker-grep-invisible class as the `QSAForwardMetadata` miss in `amd/qsa.py` - a
rename that the merge propagated in the source but not in its callers. `grep -rn
indexer_qsa vllm/ tests/` is now empty.

Result: no duplicate top-level defs, ruff E501/F401/F811/F821 clean.


## vllm/_custom_ops.py - 2 hunks (the last file) - 81/81 RESOLVED

- **h1** (245 lines): a genuine **union** - both sides *add* different ops at the same
  spot. Ours' 213 lines are the fork's six gfx906 ops with their `register_fake`
  blocks (`moe_gptq_gemm_gfx906`, `dense_gemv_{,m4,i8,i8_m4}_gfx906`); theirs' 30 are
  upstream's `moe_w4a8_decode_rdna3` (RDNA3/RDNA3.5 W4A8 MXFP4 GEMV, #60413). Kept both.
- **h2** (1379 lines): took theirs (empty) - removed ours' block.

  **Why that is safe is arithmetic, not judgement.** `git diff 4135590ffe main --
  vllm/_custom_ops.py` is `+245 / -2`: the fork's *entire* contribution to this file is
  nine added ops, and the two deleted lines are the `moe_wna16_gemm` CUDA guard that the
  auto-merge already kept (`is_cuda_alike()` / "…or ROCm platforms", worktree ~2478). Of
  the nine, eight sit outside h2 and survived untouched; the ninth,
  `cpu_activation_lut_bf16`, was the only fork line inside h2 - rescued (below).
  Independent check: ours' h2 block holds 51 defs, 46 of which upstream moved verbatim
  to the new **`vllm/_cpu_ops.py`** (`upstream/releases/v0.35.0` has no `_cpu_ops.py` and
  `main` has no `_cpu_ops.py` - it is upstream-new, and the merged tree carries it).
  The remaining 4 - `matmul_mxf4_bf16_tn`, `fusedQuantizeMx`, `fusedQuantizeNv`,
  `safeFusedQuantizeNv` - are neither in `_cpu_ops.py` nor anywhere else in the merged
  tree, and have **0 references** outside `_custom_ops.py`: upstream deleted them as
  dead code. Dropping them is accepting that deletion.

- **Rescued** `cpu_activation_lut_bf16` (4-line wrapper over the CPU op
  `csrc/cpu/activation_lut_bf16.cpp`, bound in `csrc/cpu/torch_bindings.cpp:598`) into
  `vllm/_cpu_ops.py` - upstream's new home for CPU ops - rather than resurrecting the
  pre-move layout. The fork's copyright line is appended (not replacing) upstream's.

Post-resolution: `grep -c '^def'` confirms all 8 in-place fork ops and upstream's new
ops (`moe_w4a8_decode_rdna3`, `swmmac_gemm`, `lut_b_moe_gemm`, `gdn_prefill_conv`,
`rotary_embedding_out`) are present; both files pass ruff.

---

# STATUS: merge resolutions complete - 81/81, sweep PASS

`post-merge-sweep.sh` on a marker-free tree: **conflict markers ok, ruff F821 ok, ruff
F811 ok, syntax compile (vllm/ tools/ tests/ benchmarks/) ok, no duplicate defs,
staging complete**.

Not yet done (the validation ladder, per the skill):
1. Extension rebuild - was green earlier this train (`/local/tmp/build035.log`,
   40290760 bytes) and no C++/CMake file has changed since; Python-only edits do not
   invalidate it. Worth a confirming incremental `ninja` before the gates.
2. PPL gate - dense `Qwen3.5-27B-AWQ` (**14.3750** is the exact baseline; always name
   the checkpoint).
3. TP=2 serving smoke, then Flash-Next TP=4.
4. Then conclude the merge (`git commit`) and record.


# PPL GATE: PASS - and it caught two real merge bugs on the way

`PPL 14.3942  (359 tokens, 0 top-20 misses)` - dense `Qwen3.5-27B-AWQ`, fp16, one MI50.
Baseline on the promoted 0.33 line: **14.3750**. 0 top-20 misses (token-level agreement
is exact); the 0.13 percent logprob delta is inside the probe's normal band. The probe
exited cleanly (rc=0) and VRAM returned to the ~10 MB baseline on all four cards.

The gate earned its place: two bugs that no marker grep, `ast.parse`, the in-memory
compile, or ruff F821 could see, both of which killed the probe before it loaded a
single weight.

## Bug 1: `vllm/config/vllm.py` - a merge-induced UnboundLocalError

`VllmConfig.__post_init__` raised
`UnboundLocalError: cannot access local variable 'current_platform'`.

Mechanism: `main` opened `__post_init__` with the function-local
`from vllm.platforms import current_platform` (main line 1639, among the function's
first statements). Upstream's rewritten body drops that local binding and relies on the
module-level import (`vllm.py:24`). The fork's PIECEWISE-downgrade block - which the
merge placed *later* in the function - also does a local
`from vllm.platforms import current_platform`, so after the merge **that late import
became the sole binding and made the name local for the entire function**, breaking
every earlier use (1796, 1892, 1957, 2028, 2070, 2198, ...).

Fix: deleted the redundant late local import; the module-level import already provides
the name, which is what upstream's body assumes. Checked the file's other local import
(now ~3505): it is the first statement of its own function, so it is harmless.

**Generalisable:** merging an upstream body that *removes* an early local import while
the fork keeps a later one is a whole-function shadow. Parsing cannot see it; only
running the code can. Same family as "a union that parses is not a union that runs".

## Bug 2 (environment, not the merge): the stale `syv9_phase_plugin`

The first probe run died in `load_general_plugins()` ->
`site-packages/syv9_phase_plugin.py:380` -> `import vllm.v1.worker.gpu_model_runner`,
which no longer imports (see below). `VLLM_PLUGINS=gfx906_fa` - already the documented
workaround for this leftover plugin - avoids it; my launcher had omitted it. The recipe
in `/local/tmp/ppl035.sh` now carries it with the reason.

## The three modify/delete conflicts (issue #93) - still NOT settled, deliberately

Upstream v0.35 deletes three files the fork modifies; an earlier session kept all three
("ours") as a stopgap. Verified now:

| file | upstream | in tree | orphaned? | fork's patch |
| ---- | -------- | ------- | --------- | ------------ |
| `vllm/v1/worker/gpu_model_runner.py` | deleted | 7196 lines | yes (only the stale plugin and `benchmarks/kernels/gfx906/batchdesc_probe.py` import it) | `gfx906_step_timer.region(...)` hooks (+10/-6) |
| `vllm/v1/spec_decode/llm_base_proposer.py` | deleted | 1889 lines | yes (0 refs) | registers `Gfx906FAMetadata` in the multi-step drafting allowlist; hardens the `rocm_aiter_fa` import against a missing optional `aiter` |
| `requirements/build/rocm.txt` | deleted | 39 lines | yes (only egg-info) | commented gfx906/torch manual pins |

None can simply be deleted: each carries a real fork patch. `llm_base_proposer.py` is
already *unimportable* in the merged tree (`No module named 'vllm.v1.cudagraph_dispatcher'`),
so the fork's gfx906-FA metadata registration is currently inert - that registration is
the thing to port into upstream's new `v1/worker/gpu/spec_decode/` home. MRV2
(`vllm/v1/worker/gpu/model_runner.py`) already carries two of the three step-timer hooks
(`prep_inputs`, `attn_metadata`); the third (`gen_draft`) has no direct MRV2 counterpart
(MRV2 drafts through `self.draft_tokens_handler`), so it needs a real port rather than a
copy - recorded on issue #93.

Kept in place for now: deleting them without the ports would silently drop the fork's
work, and the gates do not require the deletion (the PPL gate runs with the plugin
excluded).

# Merge state: resolved + PPL-validated

- 81/81 conflicts resolved; `post-merge-sweep.sh` PASS on a marker-free tree.
- Extension build green (`vllm/_rocm_C.abi3.so`, 40290760 bytes).
- Import smoke: 16/17 modules (the miss is a pre-existing import-order cycle between
  `qwen4_exp/amd/qsa.py` and `amd/model.py`, identical on `main`; `amd.model` imports).
- **PPL gate PASS** (above).
- Still to run: TP=2 serving smoke, then Flash-Next TP=4; then conclude the merge
  (`git commit`) and record it in `CHANGELOG.md` + a `RELEASE-0.35.0.md` snapshot.


# POST-MERGE: TP=2 smoke PASS, and the syv9 plugin (and its workaround) removed

The merge is committed (`880d6d3d9c`). Two follow-ups landed after it.

## TP=2 serving smoke: PASS

`_serve_tp2_gfx906.sh`, dense **Qwen3.5-27B-AWQ**, TP=2, float16, graph capture on,
32k ctx, no spec decode:

| rep | TTFT | decode t/s | agg t/s | out_sha1 |
| --- | ---- | ---------- | ------- | -------- |
| 0 | 0.264 s | **38.07** | 34.78 | 118eb931e04f |
| 1 | 0.215 s | **38.05** | 35.39 | 118eb931e04f |

Identical digests across reps, and the content is *correct*, not just fluent: asked why
the sky is blue and red at sunset it answers "Rayleigh scattering ... blue and violet
light have shorter, choppier waves" (verified twice - once through the reasoning
channel, which is spelled `message.reasoning`, and once with `enable_thinking: false`).
38.05 t/s matches the recorded dense-27B TP=2 band without spec decode.
Teardown by SIGTERM + wait; VRAM back to the ~10 MB baseline on all four cards.

## The stale `syv9phase` plugin: removed, workaround removed

As instructed - it served no purpose any more. Detail worth keeping:

- It was **hand-installed** (`.venv/lib/python3.12/site-packages/syv9_phase_plugin.py`
  + `syv9phase-0.1.dist-info/` with only `entry_points.txt` + `METADATA`, no `RECORD`),
  so `uv pip uninstall syv9phase` refuses; `rm` of both paths is the fix.
- Its `register()` imports the fork's MRV1 `vllm/v1/worker/gpu_model_runner.py` - a file
  upstream v0.35 deleted (#63373) and the fork still carries (issue #93) - and that file
  no longer imports (`EncoderCacheManagerMetadata` was renamed). So from 0.35.0 on,
  **every** boot died in `load_general_plugins()` unless `VLLM_PLUGINS` excluded it.
- I checked the other four leftovers (`agdn`, `mtp1`, `pfk4`, `t1`) before touching
  anything: `register()` succeeds for all of them, so they are inert unless armed from
  `/local/tmp/mtp1/*_arm.cfg`. Only `syv9` was broken. They stay.
- After removal, `load_general_plugins()` succeeds **with no override**. The workaround
  is gone from `post-merge-sweep.sh` and `_serve_tp2_gfx906.sh`; the plugin list in
  `README.md` and `_serve_qsa_tiny_gfx906.sh` no longer names `syv9_phase`; the SKILL
  keeps the hygiene advice for the remaining four but records that it is no longer a
  correctness requirement.

## Other consequences of upstream removals (all fixed)

- `gfx906_w4a16_moe.py` read `envs.VLLM_USE_V2_MODEL_RUNNER` - gone from `envs.py`, so
  `envs.__getattr__` raises. Latent `AttributeError` in the `VLLM_GFX906_ALIGN_M1=1`
  A/B path (short-circuit hid it by default). Dropped; a tree-wide scan for dangling
  `envs.<NAME>` references is now clean.
- Upstream hard-fails when `VLLM_USE_V2_MODEL_RUNNER != "1"` (MRV1 removed), so: the
  0.29-era pin is gone from `_serve_tp2_gfx906.sh`; `_serve_qsa_tiny_gfx906.sh`'s `v1`
  arm now fails fast with an explanation; `test_moe_align_m1_gfx906.py` no longer sets
  the variable or asserts runner-dependence.
- MRV1's dead `set_cudagraph_capturing_enabled` (removed upstream with no replacement)
  dropped from the kept file. It still does not import for other removed symbols, which
  is precisely why the file must be ported/deleted per issue #93 - but nothing imports
  it now that `syv9` is gone, so it no longer blocks boots.


# Touched-area unit suites, and one upstream test adapted (issue #94)

Definition-of-done step: fork/upstream unit suites for the areas the merge touched, on a
free GPU, no model load.

| suite | result |
| ----- | ------ |
| `tests/model_executor/layers/test_rocm_unquantized_gemm.py` | **52 passed, 6 skipped** (after one adaptation, below) |
| `tests/kernels/moe/test_moe_align_m1_gfx906.py` | 51 passed |
| `tests/quantization/test_moe_wna16.py` | 56 passed, 9 skipped |
| `tests/models/qwen4_exp/test_ple_residual_contract_amd.py` | 1 passed |

**The one initial failure was a genuine cross-arch divergence, not a test artifact.**
`test_rocm_unquantized_gemm_gfx1x_n_gt_5_falls_back` expects `n > 5` to fall back to
`torch.nn.functional.linear` (upstream's contract, PR #40687); the fork's
`rocm_unquantized_gemm_impl` has an extra `elif n <= 16 and bias is None:` arm that
routes low batch to `_gfx906_spec_gemv_m4` (gfx906-only; returns `None` elsewhere) and
then **`triton_matmul` on every ROCm target**. With the test's CPU mock tensors the
Triton launch itself fails, so it never reaches the expected fallback.

I first tried gating that arm on `on_gfx906()` — wrong: it broke the fork's own
`test_rocm_unquantized_gemm_spec_gemv_m4_never_off_gfx906`, which explicitly pins that
off-gfx906 low batch goes to `triton_matmul` (the gfx906-only part is the *kernel*, via
the helper's `None` return). So the fork's behaviour is deliberate and its test is
authoritative; the upstream test is the one that encodes a contract this fork does not
follow. Resolution: revert the code change, mock `triton_matmul` in the upstream helper
and assert what #40687/#45559 actually care about — that no *skinny* kernel
(`wvSplitK`/`LLMM1`/`swmmac_gemm`) handles the shape.

Tracked, not hand-waved: the divergence is a hot-path question, and the same arm already
carves out `m == 5120` on measured grounds ("torch/hipBLAS is faster than this Triton
skinny GEMM"). Filed **#94** (issue), `TODO(#94)` at the branch, ROADMAP **V35-2** —
re-measure the real low-batch shapes on gfx906 and a non-906 target, then keep,
restrict, or generalise.


# Perf bands on the merged line: at parity with main, and the records do not reproduce

Asked to confirm that prefill and decode land in the known bands - and, when they did
not, to find the cause. Short version: **the merged line is at parity with `main`, and
neither line reproduces the October records**, so nothing here is a merge regression.
Filed as **#95** (re-baseline the bands; they are currently a trap for exactly this
kind of check).

Measured 2026-12-20, in-process, GPU DPM pinned (`gfx906-perf on`, mclk 1000 verified),
12 logical CPUs, same harness and env on both branches:

| metric | main (0.33) | merged (0.35) | recorded band | verdict |
| ------ | ----------- | ------------- | ------------- | ------- |
| dense prefill, 16 384 tok | **237.0** t/s | **233.8** t/s | 277.7 (`DEVLOG-kv-formats.md` P32-10) | parity; record not reproducible |
| dense decode | - | 25.0-25.3 t/s | 25.14-25.60 | in band |
| MoE decode, nreqs=1 | **56.6-57.9** t/s | **58.2-58.8** t/s | 65.9-67.0 | parity (merged marginally ahead) |

Each suspected cause was tested with one run and one changed variable:

| suspect | arm | result |
| ------- | --- | ------ |
| block size (issue #82) | `BENCH_BLOCK_SIZE=16` | 230.8-231.0 t/s - **identical**, #82's hypothesis refuted |
| chunking | `max_num_batched_tokens=16384` (one chunk vs two) | 233.8 t/s, +1 % |
| CPU governor | `schedutil` @2.6 GHz -> `performance` @3.45 GHz | 58.2-58.8 vs 58.7 t/s - nothing |
| CPU cores | `taskset -c 0-5` (6 of 12) | 59.4 t/s - *faster*, so not host-bound |
| the merge | `main` (0.33), same harness | same or slower: prefill 237.0, MoE 57.9 |

Method notes worth keeping:

- `_bench_gfx906.py`'s recorded MoE band is a **`BENCH_NREQS=32`** figure (the harness
  defaults to 1). At `nreqs=32` the 2048-token prompts OOM this card at util 0.95, so
  state the request count with any MoE number.
- `_bench_longctx.py` **hardcodes `max_num_seqs=1`** - its `BENCH_MAX_SEQS` is read but
  never passed - so it cannot produce a 4-seq dense decode figure. It now also accepts
  `BENCH_BLOCK_SIZE` (added for the #82 arm).
- The October numbers were taken on a box that `running.md:103` records as having
  **16 cores**; `nproc` is 12 now (i7-6850K, 6c/12t), RAM 15.8 GB. Host config belongs
  next to every band.
- Process hygiene: `pkill -f bench_moe_main[.]sh` killed *my own shell* because the
  launch line in the same command contained the same path (the repo warns about this).
  Kill by PID. I also switched branches while a bench was mid-flight once and had to
  redo the run - do the A/B arm on its branch, wait for `rc=0`, then switch.


# #93 resolved: the three modify/delete conflicts

Each was re-checked against the tree rather than the diff. Two needed no port.

| file | resolution | evidence |
| ---- | ---------- | -------- |
| `vllm/v1/worker/gpu_model_runner.py` (MRV1) | **deleted** | fork patch was exactly 3 `gfx906_step_timer.region` hooks; 2 already on MRV2; `gen_draft` ported to MRV2's single `speculator.propose` call site. 0 references after removing the stale plugin + probe |
| `vllm/v1/spec_decode/llm_base_proposer.py` | **deleted, nothing to port** | upstream removed the drafter metadata allowlist entirely (`rocm_types` appears nowhere in v0.35) and `Gfx906FAMetadata` never appears on the V2 path; the aiter hardening is upstreamed (`rocm_aiter_fa.py` now imports the guarded `vllm._aiter_ops.rocm_aiter_ops`) |
| `requirements/build/rocm.txt` | **deleted, folded upstream** | fork copy was all comments + a commented `amdsmi`; upstream moved the build deps into `requirements/rocm.txt`. Guidance preserved in `README.md` ("TRITON 3.8.0") and restated in `running.md` §0 |

The `gen_draft` port (the DEVLOG anticipated it):

```
gfx906 steptimer: steps=100 wall=42.01 ms/step  prep_inputs=0.39
                  attn_metadata=1.15 gen_draft=19.38 unaccounted=21.10
```

`0.39 + 1.15 + 19.38 + 21.10 = 42.02` vs wall 42.01 — the budget still balances, and
the previously-opaque remainder is split: `gen_draft` is 46 % of a k=3 step.

## The bug this work surfaced: cross-file API removal

The live MTP check died with

```
AttributeError: 'SpeculativeConfig' object has no attribute 'use_eagle'
  vllm/engine/arg_utils.py:2753
```

v0.35 removed `use_eagle()` from `config/speculative.py` (the #92 rework, which we took
wholesale), but the fork's `arg_utils.py` — whose retention-interval backport
(`0c766af7fd`, on `main` via `gfx906/backport-nonqsa`) calls it — was not part of that
file's conflict. **The two halves of the removal were in different files, so no marker
grep, ruff check or 3-way count could see it**; only starting a hybrid+spec serve could.
It is a startup failure for *any* hybrid model with speculative decoding — the fork's
primary shape.

Fixed to `uses_target_hidden_states`, verified equivalent to the old predicate by
importing the configs:

```
MTP  subclasses Eagle : True  | uses_target_hidden_states = True   (inherited)
Eagle                  : True
DSpark subclasses Eagle: False | flag = True
Ngram subclasses Eagle : False | flag = False
```

i.e. exactly `eagle, eagle3, mtp, dflash, dspark` and not ngram — the same set
`use_eagle()` returned.

**Sweep check 7** now covers the class: for the config modules, methods present on
`ours` but absent from the resolved worktree, with surviving non-comment call sites,
fail the sweep. (The first version false-positived on the word `use_eagle()` inside a
prose comment — the `.` in the grep pattern was unescaped and matched the preceding
space.) Run with `ours=main` over the fixed tree it reports 0 dangling call sites.
