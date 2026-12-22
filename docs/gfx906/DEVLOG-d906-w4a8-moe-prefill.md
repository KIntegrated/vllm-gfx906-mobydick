# D906 W4A8 MoE prefill kernel port — GPTQ W4A16 prefill path

> Branch `gfx906/port-w4a8-moe-prefill` off `gfx906/v0.36.0-custom-ar` · 2026-12-22 ·
> roadmap D906-3/D906-4, issue #96. Source: `DodoidOfficial/project-906`
> (Apache-2.0), file `csrc/rocm/w4a8_moe_prefill_gfx906.cu` (363 lines).

**VERDICT:** `OPEN` — code ported, build succeeded, op registered. **GATE:**
serving A/B on Qwen3.5-35B-A3B-AWQ (pp2048 prefill) with
`VLLM_GFX906_W4A8_MOE_PREFILL=1` vs `=0`. Default OFF pending PPL/logprob A/B.

## HYPOTHESIS

If the dodoist W4A8 MoE prefill kernel (`moe_gptq_gemm_w4a8_gfx906`) is
ported and enabled for Qwen3.5-35B-A3B-AWQ, then prefill throughput improves
because activations are dynamically quantized to int8 (halving activation
bytes vs fp16) while weights stay int4.

## What was done

Ported from dodoist (`DodoidOfficial/project-906`, Apache-2.0):

1. **`csrc/rocm/w4a8_moe_prefill_gfx906.cu`** (363 lines, new file) — copied
   verbatim. W4A8 grouped GEMM with `block_size_m=8`, `v_dot4_i32_i8` ILP4
   inner loop, dynamic per-(row,group-of-128) activation quantization.
   Self-contained: only depends on `gfx906_dot4.h` (verified present,
   functionally identical).
2. **`csrc/rocm/ops.h`** — added `moe_gptq_gemm_w4a8_gfx906` declaration
   (identical 14-arg signature to existing `moe_gptq_gemm_gfx906`).
3. **`csrc/rocm/torch_bindings.cpp`** — registered the op with matching
   schema string.
4. **`CMakeLists.txt`** — added `w4a8_moe_prefill_gfx906.cu` to
   `VLLM_ROCM_EXT_SRC` (explicit list, no glob).
5. **`vllm/model_executor/layers/fused_moe/experts/gfx906_w4a16_moe.py`** —
   added `_use_w4a8_prefill()` gate + conditional call sites at gemm1 and
   gemm2. Default **OFF** (`VLLM_GFX906_W4A8_MOE_PREFILL=0`) pending PPL A/B —
   dodoist ships default-on but this is W4A8 (dynamic int8 activation
   quant), not bit-equal to the W4A16 path.

## Gate conditions

The w4a8 path fires only when ALL hold:
- `VLLM_GFX906_W4A8_MOE_PREFILL=1` (default off)
- `block_size_m == 8` (prefill bucket, em > 512)
- `zero_offset == 0` (symmetric quant)
- `size_k % 128 == 0` and `size_k // 128 == groups` (group-128)
- `size_n % 512 == 0`
- `moe_gptq_gemm_w4a8_gfx906` op is registered

## Model benefit analysis

| Model | Shapes | Fires? |
|---|---|---|
| **Qwen3.5-35B-A3B-AWQ** (flagship) | E=256, topk=8, hidden=2048, moe_intermediate=512, group-128. gemm1 K=2048/N=1024 (groups=16, N=2×512 ✅); gemm2 K=512/N=2048 (groups=4, N=4×512 ✅) | **YES — all gates pass** |
| Gemma-4-26B-A4B-AWQ | group-32, gemm1 N=1408, gemm2 N=2816 (neither %512) | NO — gate fails |
| NemoChonk-Nano-95B-A7B | MXFP4 expert class, different path | N/A |

## Code review findings (agent review, 2026-12-22)

- **Portable, low-risk, ~4 small file changes.** The .cu is self-contained;
  `gfx906_dot4.h` dependency verified present and functionally identical.
- **No symbol collision**: dodoist defines its quantizer locally as
  `moe_quantize_act_kernel` in `namespace vllm::w4a8_moe_gfx906`; our
  `.cuh` names its own `static w4a8_quantize_act_kernel`.
- **Correctness**: our `apply()` unconditionally zeroes `w1_out` and
  `output` — required and sufficient (gemm1 direct-store skips padding
  rows; gemm2 uses atomic-add).
- **Caveats**: (1) numerics change — W4A8 not bit-equal to W4A16; gate
  default-OFF pending PPL A/B. (2) Capture safety — op allocates
  `aq`/`ascale`/`asum` via `torch::empty` internally; sizes are static per
  graph so capture should be safe, but validate under FULL decode-graph
  capture given REL30-1 history. (3) Perf claim unvalidated on this fork —
  require serving A/B before quoting speedup.

## Evidence

Build succeeded (2026-12-22): `w4a8_moe_prefill_gfx906.hip.o` compiled,
`moe_gptq_gemm_w4a8_gfx906` symbol present in `_rocm_C.abi3.so`, op
registered and accessible via `torch.ops._rocm_C` after
`current_platform.import_kernels()`. Env var `VLLM_GFX906_W4A8_MOE_PREFILL`
registered in `envs.py` (default off).

Serving A/B on Qwen3.5-35B pending — requires booting that model with
`VLLM_GFX906_W4A8_MOE_PREFILL=1` and comparing prefill throughput + PPL
against the default W4A16 path.
