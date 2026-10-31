# Dev log — Gemma-4 MoE: no-zero-point W4A16 expert kernel for gfx906

Branch: `gfx906/gemma4-moe-nzp` (from `gfx906/main` @ `934de9b910`, 2026-08-19)

## Goal

Serve Gemma-4-26B-A4B-AWQ's MoE layers (30 × {gemm1 N=1408 K=2816, gemm2
N=2816 K=704}, E=128, topk=8, AWQ-style W4A16 group-32 **symmetric, no zero
points**) on our `moe_gemm_q4` gfx906 kernel instead of Triton WNA16.

Target (the Gemma-4 onboarding item in `roadmap-more-models.md`): Triton
232.8 µs/call × 59.8 calls/step
(13.9 ms, 46% of GPU-busy) → ~60–90 µs/call class → ~10 ms/step recovered →
37.6 t/s → ~50–55 t/s class.

House gate sequence: format/repack probe → unit tests → PPL (chat-templated —
see traps) → greedy/token A/B → serving A/B (4 samples) → flagship regression.

## Known traps

- **Gemma-4 is a thinking-mode instruct model.** Raw continuation prompts
  degenerate into confident repetition loops. All quality gates (greedy / PPL)
  MUST use the chat template (`apply_chat_template` / chat API).
- Load recipe: fp16 (auto-fallback from bf16 config, `69f615b98a`),
  `HF_HUB_OFFLINE=1`, local snapshot
  `/local/cache/huggingface/hub/models--cyankiwi--gemma-4-26B-A4B-it-AWQ-4bit/snapshots/0ef577a5710035bd2d3a3f27e4f5cb2e86a9a9ba`.
- Baseline record: 37.6 t/s (graph, pp=2048/tg=256, 4 samples, util 0.95,
  max-seqs 32). KV pool 53,434 tokens.
- **PPL on this model is unreliable in our stack (both arms, see
  Experiments/PPL).** Gate on logprob A/B + coherent text instead.

## Phase 0 — format & dispatch study (DONE)

### On-disk quant format

- Tensors per routed expert: `weight_packed` int32 `[N, K/8]` (N-first,
  8×uint4 packed) + `weight_scale` fp16 `[N, K/32]`. **No zero-point tensor
  anywhere in the index** (confirmed: no `*zero*` / `*zp*` keys for MoE
  experts).
- Symmetric dequant derived by `benchmarks/kernels/gemma4_wna16_probe.py`:
  with scale s and packed uint4 q, `(q - 8) * s` matches vLLM's own
  compressed-tensors emulation reference (`_unpack_and_dequant_int4_gptq`)
  to 9.8e-4 (fp16 noise) across the expert; max|w|/scale p99 = 8.0 confirms
  the codes saturate at the uint4 midpoint → **codes are uint4b8 (0..15),
  zero point = 8, dequant = `(q-8)*scale`** (exactly what the Triton kernel
  does in its `not has_zp` branch: `b_zp_num = 8`).
- Repack: raw N-first layout; the loader transposes to K-first for the
  kernel. 200-cell random round-trip (pack→repack→dequant) OK.

### Oracle gate — exactly three blockers

`vllm/model_executor/layers/fused_moe/oracle/int_wna16.py`:
1. **Gate 1** required `may_have_zp` (AWQ-style stored zero points) — gemma4
   has none → rejected.
2. **Gate 2** rejected `isinstance(quant_config, (AutoGPTQConfig,
   QuantizationArgs))` — gemma4's compressed-tensors config surfaces as
   `QuantizationArgs` → rejected.
3. The gfx906 repack helper had no branch for the GPTQ-style K-first packed
   layout (only the AutoAWQ K-first and MoeWNA16 N-first shapes).

The repack already fabricated `0x88888888` (q=8) zero points when
`qzeros is None` — i.e. the C++ side already implements `(q-8)` dequant for
missing zp; only the Python-side gates and repack layout were missing.

### Kernel applicability

`csrc/rocm/moe_q_gemm_gfx906.cu` `moe_gemm_q4` handles gemma4's shapes:
gemm1 N=1408 = 5×256 + 128 (partial gridY N-block, covered by the existing
tail handling), K=2816/704 multiples of 64, group 32, em = topk = 8 →
M=1 decode path. No kernel changes needed.

## Code changes

- `oracle/int_wna16.py`
  - `_is_symmetric_no_zp()`: recognizes `QuantizationArgs` with
    `.symmetric` (compressed-tensors surface) as a no-zp W4A16 config.
  - Gate 1 relaxed: accept `may_have_zp` **or** symmetric-no-zp.
  - Gate 2 relaxed: GPTQ-style rejection now exempts symmetric-no-zp.
  - `_repack_w4a16_gptq_kfirst_layout()`: same exllama nibble shuffle as the
    existing AWQ K-first branch, collision-free layout detection
    (`w.shape[2] == N` distinguishes K-first from N-first), raises on
    asymmetric GPTQ (asymmetric no-zp is mathematically meaningless for us).
  - (Fixed a permute/reshape ordering bug found while writing the new
    branch: shuffle must happen on the packed axis before the K/N split.)
- `compressed_tensors_moe_wna16.py`
  - The fabricated-zp `replace_parameter` now fires on `GFX906_HIP` too
    (the fabricated `0x88888888` zp tensor must reach the op on gfx906, not
    just on the Triton path).
  - **Fixed a latent upstream bug**: `_setup_kernel` was not forwarding
    `backend=` to `make_wna16_moe_kernel`, so the gfx906 backend fell
    through to `assert experts_cls in allowed_experts` at load time. The
    other three `_setup_kernel` callers all pass it; this one was missed
    upstream. Without this, no gfx906 W4A16 MoE load could succeed.

## Experiments

All under `HIP_VISIBLE_DEVICES=0 FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 LD_LIBRARY_PATH=`,
`dtype=float16`, `enforce_eager=True`, `max_num_seqs=4`, util 0.9.

### Format/repack probe — PASS

`benchmarks/kernels/gemma4_wna16_probe.py`: repack + dequant matches the
vLLM emulation reference at 9.8e-4 (fp16 noise); 200-cell pack→repack→
dequant round-trip OK. (Committed, durable.)

### Unit tests — 58/58

- `tests/kernels/moe/test_gfx906_moe_gemm.py`: added a
  `gptq_kfirst_sym` layout case (per-case group size; gemma4-shape cases
  N=1408/K=2816 and N=2816/K=704 with gs=32, no zp) + a repack unit test.
  42/42.
- `tests/quantization/test_moe_wna16.py`: 16/16 (unchanged, still green with
  the `_setup_kernel` fix).

### PPL gate — INVALID on this model (documented, not a kernel signal)

Chat-templated PPL (`benchmarks/kernels/gemma4_chat_probe.py`, k=20
top-k protocol) returns **~1.3e6 in BOTH arms** (auto 1,289,863 / triton
1,396,470; re-run with a BOS-robust tokenization: 1,297,094 both ways —
the engine's prompt tokenization length matches, so it is not a
tokenization off-by-one).

Root investigation (triton arm, 20-token prompt, per-position
`prompt_logprobs`): at many prompt positions the model outputs **confident
garbage** (top-1 logprob -0.02 for tokens like " own", " ability" against
the template text), while at other positions it is near-certain on the right
token (" you" lp -0.11, "?" lp -0.035), and the actual token is in the
top-20 at every position (so a healthy sum would cap PPL at ~e^3). The
generated (decode-side) text is coherent in both arms. Conclusion: the
prefill-time logprobs path for this hybrid sliding-window + `k_eq_v`
attention on our stack is anomalous — equally in both MoE arms, so it is
**not** a signal about the MoE kernel. (Separate investigation, out of
scope here.) PPL is retired as a gate for this model.

### Numerical A/B (arms: `--moe-backend auto` → GFX906_HIP vs `triton`)

- 6-token greedy on one templated prompt: **token ids identical in both
  arms** (`[236777, 236789, 236757, 3490, 1822, 236764]`); top-20 overlap
  16–18/20, max |ΔLP| 0.5–4.5 — and in that prompt's flat-garbage prefill
  regime (top-1 logprob ~-20.7, i.e. ~1e-9) the top-20 boundary is
  arbitrary, so overlap is the meaningful metric.
- 12 chat-templated prompts × 64 tokens, logprobs=10, per-step comparison:
  - token match: 4/12 prompts 100% identical, mean 0.64 — divergence is
    from near-tie argmax flips (first-diff positions spread 0–61, consistent
    with softcap-30 + 262k-vocab hypersensitivity, not a constant offset).
  - **|ΔLP| of the sampled token at matching steps (n=491): median 0.0017,
    p90 0.071, p99 0.307, max 0.59** — fp16 accumulation-order noise.
  - top-10 set overlap at matching steps: median 1.00.
  - 128-token probe: coherent, on-topic text in **both** arms.

Verdict: the gfx906 kernel path computes the same MoE function as Triton
WNA16 to fp16 precision. (A systematic dequant error would show O(1–10)
signed |ΔLP|, not p99 0.31.)

### Serving A/B (the gate)

`docs/gfx906/_bench_gfx906.py`, graph mode (BENCH_EAGER=0), util 0.95,
pp=2048/tg=256, max-seqs 32, 4 samples; new `BENCH_MOE_BACKEND` env knob
added to the harness for the arm switch. Logs confirm the auto arm used
`'GFX906_HIP' WNA16 MoE backend` / `Gfx906WNA16Experts`.

| arm | samples (t/s) | mean |
|---|---|---|
| triton (baseline) | 37.836 / 37.808 / 37.797 / 37.791 | **37.81** |
| auto → gfx906 | 67.802 / 67.795 / 67.778 / 67.771 | **67.79** |

**Speedup 1.793×.** 37.81 → 67.79 t/s; step time 26.4 ms → 14.75 ms
(~11.6 ms/step recovered vs the 10 ms estimate). Both bands tight
(±0.02 t/s). Gemma-4 now decodes faster than the Qwen3.5-35B flagship.

### Flagship regression (oracle gate change could touch Qwen35)

Qwen3.5-35B-A3B-AWQ, same recipe: 66.322 / 66.308 / 66.249 / 66.211
(mean 66.27) — inside the standing band ~65.9–67.0. **No regression.**

## Verdict

**VERDICT: SHIPPED.** No kernel changes were needed — the C++ side already
implemented `(q-8)` dequant for missing zero points; the entire blocker was
Python-side (two oracle gates + one missing repack layout branch + one
latent `_setup_kernel` bug that would have crashed any gfx906 W4A16 MoE
load). Gemma-4-26B-A4B-AWQ: **37.81 → 67.79 t/s (1.793×)**, numerics at
fp16-noise level vs the Triton reference, flagship unaffected.

Follow-ups (not done here):
- The prefill-logprob anomaly on gemma4's hybrid attention (affects
  prompt_logprobs quality gates; both MoE arms equally).
- Triton `E=128,N=704` MoE config file for gfx906 (autotune warning) —
  now only relevant to non-gfx906-eligible models.

## Post-review no-zp gate hardening (2026-08-20)

The post-`180f030ee3` review flagged two fails-open paths in the symmetric
no-zp exemption. Both fixed on
`gfx906/no-zp-gate-hardening`:

- **`253942905c`** — `_is_symmetric_no_zp()` accepted *any* symmetric
  `QuantizationArgs`; a W8 / dynamic-scaled / odd-group-size /
  non-group-strategy checkpoint would pass the oracle and either crash
  late in the repack or mis-dequant silently. New
  `_gfx906_no_zp_reason()` (GFX906_HIP branch of
  `_backend_incompatibility_reason`) rejects symmetric no-zp configs
  that are not 4-bit, static (non-dynamic) scaled, group-strategy,
  and group size 32 or 128; they fall through to the Triton backend.
  (The kernel's per-32-K-slice group tracking would in fact accept any
  group size that is a multiple of 32; 32/128 are the checkpoint-
  validated values — widen the gate with a per-shape micro-bench, not
  by assumption.)
- **`5e3cf6d780`** — the symmetric exemption skipped the act-order
  check the GPTQ-style rejection carries. Per the compressed-tensors
  `ActivationOrdering` contract, `group` (and its `dynamic` alias)
  stores weights in original column order and requires a runtime g_idx
  reordering — which the kernel and the gfx906 repack do not implement
  (the repack drops g_idx), i.e. a silent mis-dequant. The helper now
  rejects `actorder in (group, dynamic)`; `weight`/`static` are
  format-identical to no activation ordering and keep passing, matching
  how the Marlin/Triton paths treat them. (The loader's pre-existing
  `assert actorder != "group"` in the non-Marlin branch would have
  crashed such a load anyway; the oracle gate now fails closed to
  Triton with a specific reason instead.)

Evidence: oracle-gate unit tests in `tests/quantization/
test_moe_wna16.py` — 25 passed (new: W8, dynamic, group-64, channel,
actorder=group, actorder=dynamic all rejected with specific reasons;
group-32/128 and actorder=weight accepted). The real gemma-4
checkpoint weight args still pass the gate at the real model shapes
(E=128, hidden 2816, moe_inter 704, group 32). Model path untouched
(oracle-level only): MoE kernel suites 48 passed (`test_gfx906_moe_
gemm.py` + `test_fused_topk.py`), WNA16 conversion suites 121 passed.
No serving A/B: the gate only changes backend selection for configs
that were previously unservable or silently wrong on gfx906; the
accepted gemma-4 path is unchanged.

## Post-review MED items (2026-08-20)

### MED-1 — fabricated zp tensor eliminated (`20df23b80f`)

The symmetric repack no longer materializes a `[E, G, N/8]`
`0x88888888` zp tensor (~16 MiB per gemma-4 MoE layer, ~0.45 GiB
across the ~29 MoE layers), nor streams it per group: the repack
returns `None`, the op wrapper passes an empty tensor, and both
kernels (base and the M=1 v2 re-tile) inline the constant zero point 8
(uint4 midpoint) when `b_qzeros` is null. `zero_offset` semantics are
unchanged; symmetric gfx906 layers now carry no `zero_point`
parameters (CPU still requires the tensor).

No-numeric-change evidence: the MED-2 re-run below is post-MED-1 and
agrees with the pre-MED-1 Numerical A/B record within run-to-run
variance (median |ΔLP| 0.0012 vs 0.0017, p90 0.071 both, p99 0.286 vs
0.307, first-diff spread 0–61 in both, same 4/12 fully-matching
prompts), and the kernel e2e suite exercises the nullptr path against
a torch reference with z = 8 (43 passed).

### MED-2 — first-diff vs prefill regime (numerics record)

Re-ran the 12-prompt × 64-token A/B with per-step logprobs and
per-position prompt logprobs
(`benchmarks/kernels/gfx906/gemma4_divergence_probe.py`; same
protocol and prompt set as the Numerical A/B):

- 8/12 divergent; 4/12 (indices 3, 7, 8, 9) 100% token-identical over
  all 64 tokens; mean match 0.633 — reproduces the original record
  (0.64, 4/12).
- First-diff positions `[14, 10, 60, 1, 38, 0, 61, 26]`: spread
  through the decode (median 20; only 2/8 in the first two steps) —
  **not** concentrated at the prefill→decode boundary.
- Prefill flatness per prompt (mean top-1 logprob over the model's own
  prompt tokens): −0.26…−0.43 for the divergent prompts vs
  −0.29…−0.56 for the non-divergent — overlapping ranges; the
  garbage-prefill regime (PPL section) does **not** correlate with MoE
  arm divergence.
- |ΔLP| of the sampled token at first-diff steps (median 0.031, max
  0.181) is inside the matching-step |ΔLP| band (median 0.0012, p99
  0.286, n=486); the tie gap at the diff (median 0.219, min 0.172) is
  a narrow but real top-1 lead.

Record: the divergence is a near-tie argmax flip in pure decode
(consistent with the softcap-30 + 262k-vocab hypersensitivity noted
above); the anomalous prefill logprob regime is equally present in
both arms and is not a driver of the divergence. Verdict unchanged: no
systematic dequant error.

Probe note: an early iteration of the probe ranked tokens by *most
negative* logprob (the 10th of the top-10) and reported 12/12
"divergences at position 0" — an artifact of comparing the arbitrary
top-10 tails across arms (the top-10 sets themselves match with
median overlap 1.00). The record above uses the true top-1, which is
the greedy sample.

### Serving (post-MED-1)

auto arm: 68.245 / 68.239 / 68.240 / 68.221 → **68.24 t/s mean**
(graph mode, util 0.95, pp 2048 / tg 256, max-seqs 32, 4 samples) vs
the original 67.79 band — holds, with the ~16 MiB/layer zp stream
gone. Triton arm unchanged by MED-1 (37.81 from the original A/B).

## 2026-10-31 — decode-step budget: the remaining block is the MoE (non-FA candidates measured, one refuted)

**VERDICT:** `NEUTRAL` for the lm_head / shared-expert workstream (no win available),
`OPEN` for the MoE (the only large block left)

**GATE:** graph-captured single-family microbenches at the model's exact shapes
(mclk 350 MHz in *both* standalone and serving, so DVFS is not a confounder),
plus the live-stack `--moe-backend triton` A/B. Logs `/local/tmp/bench_*`.

Per-family, M=1 (the decode shape), 100 graph replays each:

| family | ATen `F.linear` | **LLMM1 rpb4** (what the model runs) | tuned `dense_gemv_gfx906` (K padded 2816->3072) | W8A16 `dense_gemv_i8_gfx906` |
|---|---|---|---|---|
| lm_head (N=262144, K=2816) | 7.7 ms (192 GB/s) | **1.80 ms (818 GB/s)** | 1.89 ms (852 GB/s) -> 0.96x | 1.39 ms (533 GB/s) -> 1.30x |
| shared gate_up (N=4224, K=2816) | 549 us (43 GB/s) | **34.1 us (698 GB/s)** | 42.6 us -> 0.80x | 31.0 us (383 GB/s) -> 1.10x |
| q_proj (N=4096, K=2816) | 546 us (42 GB/s) | **33.0 us (699 GB/s)** | 39.3 us -> 0.86x | 31.5 us -> 1.05x |

Findings:

1. **The K-divisibility gap is real but harmless.** `dense_gemv_gfx906` needs
   `kchunk in {512,1024,2048,4096}` dividing K, and K=2816 = 11x256 divides none
   of them, so the tuned GEMV cannot be selected for this model — but the
   dispatcher already falls back to **LLMM1 rpb4**, which runs at 700-820 GB/s
   (80-85 % of the MI50 ceiling). The obvious "wire the tuned GEMV in" fix is a
   measured **loss** (0.80-0.96x), even before paying the K-padded weight copy.
2. **ATen's M=1 half GEMV (192 GB/s) is never used here** — it is what made the
   first pass look like a 4-13x opportunity. Do not benchmark this model's
   linears with `F.linear`.
3. **W8A16 is the only traffic-reducing option, and it is small**: half the bytes
   but only 383-533 GB/s of kernel efficiency, so net 1.05-1.30x: lm_head
   1.80 -> 1.39 ms and the 30 shared experts ~1.5 -> ~1.4 ms, i.e. **~0.5 ms/step
   (~4 %)** for an offline quantisation plus a quality gate. Not worth it alone.
4. **Softcap and the sampler are already noise**: tanh over 262144 = 11 us,
   greedy argmax = 21 us (0.3 % of a step). The monotone-softcap skip for greedy
   is still a correct micro-cleanup, not a perf item.

**Reconstructed budget for an 11.8-12 ms decode step** (measured pieces):

| block | ms/step | how |
|---|---|---|
| MoE (routed experts + routing + gather/scatter) | **~6 (50 %)** | step minus the measured rest; `--moe-backend triton` costs +14.6 ms/step |
| lm_head (fp16, LLMM1) | 1.8 | microbench |
| 30 shared experts (fp16, LLMM1) | ~1.5 | microbench x30 |
| attention linears (W4A16) | ~0.9 | 0.48 GB at ~q_gemm bandwidth |
| attention kernels (25 CUSTOM + 5 Triton) | ~1.5 | FA-vs-Triton A/B |
| softcap + sampler | 0.03 | microbench |

So the non-FA conclusion: **everything except the MoE is already within ~20 % of
a bandwidth-bound floor**, and the actionable list is MoE-side —
`VLLM_GFX906_MOE_BM/MOE_NPT/MOE_M1` sweep for (E=128, N=704, K=2816, top-8),
`C5` shared-expert chain fusion (150-250 us), `C7` persistent/cooperative MoE
block, and the Triton routing kernel.

Caveat recorded with the numbers: short-context decode varies **+-10 % per
process** on this box (the same default arm measured 85.0 and 94.4 t/s in two
boots), so anything below ~10 % needs interleaved, repeated boots to be believed.

### MoE knobs swept on the live stack (interleaved) — both inert, and the real gate is now named

**GATE:** `vllm serve` (fork defaults), 6 boots interleaved A,B,C,A,B,C
(default / `VLLM_GFX906_MOE_NPT=2` / `VLLM_GFX906_MOE_M1=0`), 256-token decode at
~40-token context, client-side ITL. Boots 16:43-17:03. Canary before the run:
**38.8 t/s** (healthy band 40-47, degraded <25) -> host not degraded.

| arm | rep 1 | rep 2 | mean |
|---|---|---|---|
| default (`GFX906_HIP` WNA16, legacy `<1,4>` M=1 tile) | 94.2 | 94.6 | **94.4 t/s** |
| `VLLM_GFX906_MOE_NPT=2` | 94.6 | 94.4 | 94.5 t/s |
| `VLLM_GFX906_MOE_M1=0` | 94.2 | 94.1 | 94.15 t/s |

Spread **+-0.25 t/s (0.3 %)** across 6 boots, so both knobs are inert for this
model, exactly as the code predicts:

- `VLLM_GFX906_MOE_BM` only pins the **mid bucket** (32 < em <= 512); gemma-4
  decode is `em = M*topk = 8` -> BM=1, so the knob cannot apply.
- The M=1 **v2** tile (the 26.8 -> 22.3 us/call win on Qwen) is shape-gated on
  `size_k % 256 == 0 && size_k <= 2048 && (size_k/groups) % 32 == 0`. gemma-4's
  two MoE calls are **gemm1 K=2816** (256-aligned, but **> 2048**) and **gemm2
  K=704** (`704/8 = 88`, not 32-aligned) — **both fail**, so this model runs the
  legacy tile on every MoE call and `VLLM_GFX906_MOE_M1` has nothing to switch.
- `VLLM_GFX906_MOE_NPT` re-tiles columns/thread at BM>=8 (prefill); at BM=1 it is
  a no-op, consistent with the 0.3 % arm spread.

Priority for any future MoE work on gemma-4 (in order):
1. **v2 M=1 tile for K=704** — needs a k-slice of 32 elements (K/32 = 22,
   group 32 -> aligned) instead of the current 8-wave/32-element layout; this is
   the gemm2 call that Qwen won 17 % on.
2. **v2 M=1 tile for gemm1 K=2816** — already 256-aligned; the blocker is only
   the `size_k <= 2048` cap (an 11 x 256 ksplit would fit the alignment math).
3. `C5` shared-expert chain fusion and `C7` persistent block, unchanged.

**Measurement-hygiene correction recorded with this run:** the earlier single-boot
85.0 t/s reading (same flags) was a cold-boot outlier. Under the interleaved
protocol the same default arm reads **94.1-94.6** across four boots, i.e. the
per-process spread here is ~0.3 %, not +-10 %. That also retires the earlier
"mixed backends cost 10 % at short context" claim: the fork default is at
**parity with all-`TRITON_ATTN` (94.4 vs 94.8)** at short context and at 2 k
(67.0 vs 67.4), with the +24 % prefill win intact.

### 2026-10-31 — v2 M=1 tile: K-wave generalization landed; K=704 is a measured loss, the >2048 cap lift is a capability win

**VERDICT:** step 1 `DEAD-END` (correct but 2.6 % slower), step 2 `SHIPPED`
(no gemma-4 shape benefits — recorded for the models that do)

**GATE:** 3 interleaved serving boots per arm (legacy `MOE_M1=0` vs the auto
selection), 256-token decode at ~40-token context, client-side ITL; plus
kernel-vs-reference numerics at the exact gemma-4 shapes.

What was implemented (`csrc/rocm/moe_q_gemm_gfx906.cu`):

- `SLICE` is now the LDS row **capacity** (384) and the wave count is chosen from
  the shape: wave w starts at `offset_k = w*size_k/NWAVES`, and the k-loop
  refreshes scale/zeros only when it lands exactly on a group boundary
  (`k == nextgroup`, `k += 32`), so the per-wave slice must be a multiple of 32.
  The old gate `size_k % 256 == 0 && size_k <= 2048` was just "8 waves of 256";
  it is replaced by `slice_ok(waves)` (slice multiple of 32 and <= 384).
- The kernel's LDS fill loop bound became runtime (`(slice_k+63)/64`).
- `VLLM_GFX906_MOE_M1_WAVES` / `VLLM_GFX906_MOE_M1_NPT` are the sweep knobs; auto
  selection keeps **8 waves only** (see below).

Measured (gemma-4-26B-A4B, decode 256 tok @ ~40 ctx, 3 interleaved boots each):

| arm | rep1 | rep2 | rep3 | mean |
|---|---|---|---|---|
| legacy `<1,4>` (`MOE_M1=0`) | 94.5 | 94.5 | 94.7 | **94.57 t/s** |
| v2, 2 waves (K=704 qualifies) | 91.8 | 92.7 | 91.8 | 92.10 t/s |

**Step 1 (K=704 by way of 2 waves) is a 2.6 % loss** — 2 waves x 11 column blocks
leaves most of the 60 CUs idle, and the call is latency-bound. It stays behind
the env knob and the auto path keeps the 8-wave tile, so gemma-4 is unchanged
(verified: 94.5 t/s and identical text after the change).

Numerics verified at the model's shapes (kernel vs dequantized reference,
gs=32): K=704 (2 waves) 1.84e-2, K=512 (8 waves) 1.91e-2, K=1024 1.70e-2 —
all at the legacy tile's own 1.7-2.0e-2 level.

**Step 2 (cap lift) numerics**: gemm2 shapes above the old cap now take v2
correctly — K=2304 (slice 288) 1.82e-2, K=2560 (320) 1.82e-2, K=2816 (352)
1.99e-2 — while K=2688 (slice 336, not a multiple of 32) still falls back
(1.72e-2). Gemma-4 has no such shape (its gemm1 K=2816 is `output_topk == 0`,
which the v2 tile does not serve by design), so step 2 is a capability grant for
models with `moe_intermediate` in {2304, 2560, 2816}.

Tests: two new cases in `tests/kernels/moe/test_gfx906_moe_gemm.py`
(`..._v2_gemma_shapes`, `..._v2_k_above_2048`) pin both the numerics and the
path selection; suite: **124 passed, 9 skipped**.

### 2026-10-31 — #77 lever 1 (v2 M=1 tile for gemm1): implemented, measured **neutral**

**VERDICT:** `NEUTRAL` — the kernel work is done and tested, the default stays off

**GATE:** 3 interleaved serving boots per arm (default vs
`VLLM_GFX906_MOE_M1_GEMM1=1`), 256-token decode at ~40-token context,
client-side ITL.

The v2 tile's direct-store epilogue (`output_topk == 0`) already existed; only
the gemm2-only dispatch gate kept gemm1 off it. gemm1 now has an opt-in route
through the same wave-selection helper (`launch_moe_gemm_q4_v2_by_waves`,
factored so the gemm2 and gemm1 sites cannot drift). gemma-4's gemm1 is
N=1408 = 11 x 128, so it needs NPT=2 (the NPT=4 column block is 256); that is
now chosen by divisibility.

| arm | rep1 | rep2 | rep3 | mean |
|---|---|---|---|---|
| default (`<1,2>` gemm1, marker 3) | 95.0 | 94.8 | 94.6 | **94.80 t/s** |
| v2 gemm1 (`MOE_M1_GEMM1=1`, marker 4) | 94.9 | 94.3 | 94.9 | 94.70 t/s |

A wash (-0.1 %, inside the 0.3 % arm spread): with NPT=2 the grid is 11 column
blocks, so 8 waves x 512 threads still leave most of the 60 CUs idle — the same
mechanism that made the 2-wave gemm2 variant lose. Numerics are identical to the
default tile (1.75e-2 vs reference for both at N=1408/K=2816).

Kept as opt-in (`VLLM_GFX906_MOE_M1_GEMM1`, plus `..._GEMM1_WAVES`), tests in
`test_gfx906_moe_gemm_m1_v2_gemm1_optin` cover both paths and the markers
(75 passed).
