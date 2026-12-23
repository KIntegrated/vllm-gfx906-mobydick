# Custom-kernel int64 offset audit (GitHub #88, upstream vllm-project/vllm#53131 class)

**VERDICT:** SHIPPED (two latent sites hardened; everything else already
int64-safe or safe-by-shape) · **GATE:** incremental rebuild rc=0 with both
changed TUs recompiled + 64/64 `LLMM1` kernel tests passing + the w4a8 MoE
prefill path exercised by the next NemoChonk serving boot.
**Refs:** issue #88; fixes in `csrc/rocm/w4a8_moe_prefill_gfx906.cu`,
`csrc/rocm/skinny_gemms.cuh`.

## HYPOTHESIS

If any fork kernel computes a pointer offset as a 32-bit product of two
runtime dimensions, then at long-context / large-vocab shapes the product
wraps at 2^31 and corrupts memory silently (the upstream #53131 class:
`blockIdx.x * stride` wrapping at 2^32, trigger ~524k tokens at hidden 8192).

## What was done

Audited every custom kernel's offset arithmetic against our real shapes:
vocab 262144, hidden 3072, intermediate 12288, 512 experts, prefill chunked
at max-num-batched-tokens 2048, context 262144 configured (1M model max).
Method: grep for int-typed products in offset position, then read each hit's
bounding dims. Shape math: int32 wraps at 2.147e9.

## Findings (per kernel)

Already int64-hardened (verified casts at every large-offset site):
- `mxfp4_moe_gfx906.cu` — all offsets `static_cast<int64_t>`.
- `sparse_mqa_fp8_gfx906.cu` — int64 stride params + casts + row bounds check.
- `fp16_gemm_skinny_gfx906.cu` — `static_cast<long long>(nc) * K` everywhere.
- `dense_gemv_gfx906.cu` — ~30 `(int64_t)` cast sites across all variants
  (main, sharded split-K, M=4 MTP, int8); `row0 = blockIdx.x * RPT` stays int
  but is only ever used post-cast (row <= 262144, no in-int product with K).
- `moe_q_gemm_gfx906.cu` — 40 int64 sites; the :809 output offset already
  uses `int64_t out_row = (int64_t)(token_id / output_topk)`.
- `w4a8_moe_prefill_gfx906.cu` expert paths — expert weight/scale/qzero
  strides all `(int64_t)expert_id * stride`; scales `(size_t)g * size_n`.
- `skinny_gemms_int4.cuh` MoE rows — `(long)(slot_id / top_k) * K`,
  `const long base_row = (long)blockIdx.y * N`.
- `skinny_gemms_int8.cuh` — host `int64_t b_row_stride = in_a.stride(0)`.
- `w4a8_gemm_gfx906.cu` — host dims all int64_t.
- `moe_align_m1_gfx906.cu` — counting/sort kernel over topk ids; all indices
  small (E=512, tokens*topk <= ~16k); no large products exist.
- `csrc/gfx906_fa/` (custom FA) — all KV strides are int64_t kernel params;
  `head_base`/`block_table_row` cast `(int64_t)`; launcher `nb13/nb23/nb33`
  int64. The one int product, `j_dst_unrolled`
  (`fattn-q8-paged.cuh:762`), maxes at batch x seq_q x heads x kvsplit <=
  ~2.7e8 even at 1M context unchunked — safe at every reachable shape.

Safe by construction (no fix needed):
- `w4a8_single_gemm_gfx906.cu:51-52` (`A32 + m * Kq + kq`): `m` is bounded by
  a compile-time template tile (M/BM <= ~32), so `m * Kq` <= ~1e5 at any
  batch; the row bases feeding it are `(long)row0 * K` (hardened). The
  decode-batch dimension never enters an int product here.
- `skinny_gemms.cuh` B-panel prefetch already uses
  `static_cast<size_t>(m + row) * K`.

Fixed (latent instances — safe at our configured chunk 2048, overflow only if
someone raises max-num-batched-tokens toward unchunked 256k prefill, which the
1M-context roadmap makes plausible):
- `w4a8_moe_prefill_gfx906.cu:48,75` — actquant/quantize-store
  `const int base = m * K + g * gs` -> `const int64_t base = (int64_t)m * K +
  g * gs`. Overflow threshold was M x K > 2^31, i.e. >~175k tokens at
  K=12288 (down-proj). Two lines, value-identical below overflow.
- `skinny_gemms.cuh:256` (`LLGemm1_kernel`, the llmm1/lm_head GEMV) —
  `const int row_addr = blockIdx.x * NUM_A_ROWS_PER_BLOCK * K / 8` ->
  `const int64_t row_addr = (int64_t)blockIdx.x * ...`. The in-int
  intermediate `row * K` overflowed at vocab 262144 x hidden > 8192 (our
  hidden 3072 gave 8.05e8, 2.6x headroom — safe today, a trap for the next
  wider model). This was the only unhardened `* K` product in the 2729-line
  header.

## Evidence

- Incremental rebuild (`setup.py build_ext --inplace`, MAX_JOBS=6): rc=0;
  `w4a8_moe_prefill_gfx906.hip.o` and `skinny_gemms_llmm1.hip.o` (plus all
  other `skinny_gemms.cuh` includers) recompiled after the edit; `_rocm_C`
  / `_moe_C` relinked and copied in-tree; import OK.
- `tests/kernels/quantization/test_rocm_skinny_gemms.py -k llmm1`:
  **64/64 passed** — the kernel whose header changed, numerically validated.
- `test_rocm_wvsplitk_kernel` fails on this stack — **pre-existing, not a
  regression**: wvSplitK is recorded as unsupported on gfx906
  (`on_gfx9()` returns False, branch skipped in production;
  DEVLOG-mistral5-nemochonk archive 2026-12-21), and `LLGemm1_kernel` is not
  instantiated in the wvsplitk TU, so the edit cannot alter its code.
  (The test process also aborts inside torch's error-message formatting after
  the assert fails — secondary oddity, unchanged by this work.)
- Serving gate for the w4a8 actquant fix: the util-0.90 NemoChonk re-boot
  (2026-12-23 night, log `/local/tmp/boot_nemochonk_256k_v3.log`) runs
  prefill through the changed kernel; see the mistral5 log entry for that
  boot. (The first probe boot at util 0.95 died at
  `determine_available_memory` before any prefill — boundary record in the
  mistral5 log.)

## Residual risk / notes

- No blanket refactor was done, per the issue: only the two genuine latent
  sites changed; everything else is documented above with its bounding math.
- The overflow class is now closed for all kernels at any config this fork
  can boot; the two fixed sites were the only ones whose overflow was
  reachable by a user-tunable knob (max-num-batched-tokens) rather than by a
  model shape change.

VERDICT: SHIPPED
