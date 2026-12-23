# D906 FP16 MoE GEMV port — 2-kernel Triton fast path for unquantized FP16 MoE

> Branch `gfx906/port-fp16-moe-gemv` off `gfx906/v0.36.0-custom-ar` · 2026-12-22 ·
> roadmap D906-4, issue #96. Source: `DodoidOfficial/project-906`
> (Apache-2.0), file `vllm/model_executor/layers/fused_moe/gfx906_fp16_moe_gemv.py`
> (156 lines).

**VERDICT:** `OPEN` — code ported with correctness fix, default **OFF**
pending serving A/B. **GATE:** serving A/B on an unquantized FP16 MoE model
at decode M≤4 with `VLLM_GFX906_FP16_MOE_GEMV=1` vs `=0`.

## HYPOTHESIS

If the dodoist 2-kernel FP16 MoE GEMV is ported and enabled for unquantized
FP16 MoE layers at decode M≤4, then decode throughput improves because the
kernel reads each selected expert's weights once (bandwidth-optimal) vs the
padded/aligned GEMM chain's redundant work.

## What was done

1. **`vllm/model_executor/layers/fused_moe/gfx906_fp16_moe_gemv.py`** (156
   lines, new file) — copied from dodoist with one **critical correctness
   fix**: added `e = tl.maximum(e, 0)` guard in both kernels (K1
   `_fp16_moe_w1_silu_kernel` and K2 `_fp16_moe_w2_reduce_kernel`) to handle
   `topk_ids=-1` padding rows under `FusedMoEActivationFormat.PaddedStandard`
   / CUDA-graph capture. Without this fix, `e=-1` reads before the weight
   buffer → potential IMA.
2. **`vllm/model_executor/layers/fused_moe/experts/triton_moe.py`** — added
   gated call site in `TritonExperts.apply()` after `moe_problem_size()`.
   All d906 gates kept verbatim (M≤4, fp16, SiLU-only, no router-weight-on-
   input, no expert_map, no quant, no LoRA, N_half≤512 power-of-2, N_half%8==0,
   K%128==0, K%16==0, w1.shape[1]==2*N_half).
3. **`vllm/envs.py`** — registered `VLLM_GFX906_FP16_MOE_GEMV` (default
   **OFF** — changed from dodoid's default-on since this is an unvalidated
   code path on our fork; dodoid's default was for their tested deployment).

## Code review findings (agent review, 2026-12-22)

- **Portable, near-mechanical.** Pure Triton + torch, no C++/HIP build deps.
  No `tl.dot`, TMA, or cluster features — nothing version-sensitive.
- **Critical fix applied**: `topk_ids=-1` padding guard. The fork uses
  `FusedMoEActivationFormat.PaddedStandard` (dodoist: `Standard`); under
  CUDA-graph capture and DP/all2all paths, inactive rows get `topk_ids=-1`.
  K1 dereferences `e` unchecked → `w1_ptr + (-1)*stride_we` reads before the
  weight buffer. Fix: clamp `e = max(e, 0)` — pad-row outputs are discarded
  downstream, real rows are independent.
- **Return contract safe**: writing final `[M,K]` into `output` and returning
  `None` matches the standard path — `_finalize` runs
  `TopKWeightAndReduceNoOP` (true no-op).
- **Gates are load-bearing**: kernels have no bounds masks. All d906 gates
  kept verbatim.

## Model benefit analysis

| Model | MoE quant | Fires? |
|---|---|---|
| NemoChonk-Nano-95B-A7B | MXFP4 (all 28 MoE layers + MTP draft) | **NO** — never reaches `TritonExperts` |
| Qwen3.5-35B-A3B-AWQ | W4A16 (GPTQ) | NO — quantized path |
| Unquantized FP16 MoE models | None (fp16) | **YES** — if M≤4, SiLU, shapes pass gates |

NemoChonk's MTP draft layer uses `Gfx906Mxfp4MoEMethod` (MXFP4), not FP16.
The FP16 GEMV kernel only hooks `UnquantizedFusedMoEMethod`→`TritonExperts`.

## Evidence

Code ported and syntax-verified. No build required (pure Python/Triton).
Serving A/B pending — requires an unquantized FP16 MoE model checkpoint.
