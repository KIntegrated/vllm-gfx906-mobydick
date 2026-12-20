# 0.36.0rc1 merge — scoping sheet (opened 2026-12-20)

**Status: scoped, not started.** Branch cut from the promoted `main` (`1ae9fcc2db`).

- **Base (ours)**: `main` @ `1ae9fcc2db` = `gfx906/v0.35.0-final`
- **Theirs**: `v0.36.0rc1` = `89a179d974`
- **Merge base git will use**: `6b013f5773` — **older than the v0.35.0 tag**
- **Diff**: 1051 commits, 3894 files, +417 482 / −85 796
- **Conflicts**: 98 (37 of them `.buildkite/` CI-only)

## The base problem, understood before resolving a single file

`v0.35.0` is **not** an ancestor of `v0.36.0rc1` (nor of `upstream/main`): upstream tags
releases on `releases/*` branches, while an **rc sits on trunk**. The fork has always
merged the *release* line, so its history meets trunk at `6b013f5773` — before v0.35.0.
Merging the rc therefore re-absorbs every trunk commit between that point and rc1
(~1000 commits) on top of the ~60 code conflicts below.

This is the case behind the skill's rule *"choose the next base from a released tag,
never an rc"*. It is affordable here only because those trunk commits are genuinely new
to the fork (not re-done work) — but it is a **one-way decision**: once trunk work lands
on `main`, the fork's base is trunk, and later release-branch merges will conflict with
it. Decide deliberately.

Options, for the record:

1. **Merge the rc now** (requested). Cost: the full ~1000-commit absorption + ~60 code
   conflicts, with trunk-grade stability. Justified if the model PRs need 0.36 trunk
   features and waiting is not an option.
2. **Wait for `v0.36.0` to be released**, then merge `releases/v0.36.0` from the current
   `main` (the usual, much smaller train).
3. **Backport the needed features** onto the 0.35.0 line instead of tracking trunk.

## Code conflicts (non-CI), 61 files

Weighted toward the fork's hot areas — this is a bigger train than v0.35.0's 81
conflicts, and on top of 1000 new upstream commits:

- **C++ / build**: `CMakeLists.txt`, `csrc/rocm/ops.h`, `csrc/rocm/skinny_gemms.cuh`,
  `setup.py`, `docker/Dockerfile*`
- **modify/delete** (5): `csrc/quantization/gptq/{qdq_4.cuh,qdq_8.cuh,qdq_util.cuh,q_gemm.cu}`,
  `vllm/model_executor/kernels/linear/mixed_precision/exllama.py`,
  `.../scaled_mm/triton.py` — each must be checked for a fork patch before accepting the
  deletion (the #93 lesson: two of three needed no port, but that has to be *proved*)
- **gfx906 kernels/layers**: `vllm/model_executor/layers/utils.py`,
  `vllm/model_executor/layers/mamba/mamba_mixer2.py`,
  `.../mamba/gdn/qwen_gdn_linear_attn.py`, `vllm/v1/attention/backends/gdn_attn.py`,
  `vllm/model_executor/layers/fused_moe/fused_moe.py`,
  `vllm/v1/attention/ops/chunked_prefill_paged_decode.py`,
  `vllm/v1/sample/ops/topk_topp_sampler.py`
- **Qwen4Exp / QSA**: the whole fork model tree — `vllm/models/qwen4_exp/amd/{model,mtp,ple_layer,qsa,qsa_indexer}.py`,
  `.../amd/ops/qsa.py`, `.../common/qsa_indexer.py`, `vllm/model_executor/models/qwen3_5_mtp.py`
- **Engine / config**: `vllm/config/{attention,cache}.py`, `vllm/engine/arg_utils.py`,
  `vllm/env_override.py`, `vllm/v1/worker/gpu/model_runner.py`,
  `vllm/v1/worker/gpu/model_states/mamba_hybrid.py`, `vllm/v1/worker/gpu/pp_utils.py`,
  `.../model_loader/weight_utils.py`
- **tests**: `test_rocm_unquantized_gemm.py`, `test_qsa_amd.py`, `test_pp_equivalence.py`,
  `test_fused_topk.py`, `test_extensible_kv_cache.py`, …

## Before resolving anything

- Re-read the #93 lesson: a modify/delete needs the fork patch *proved absent* (grep),
  not assumed.
- `post-merge-sweep.sh` now includes check 7 (config methods removed upstream but still
  called) — the class that broke hybrid+spec on the 0.35 train. Run it before committing.
- Budget a live MTP serve for the gate, not just imports/PPL: the last train's real bug
  passed every static and PPL check.
