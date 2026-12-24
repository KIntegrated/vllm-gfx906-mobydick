# Mistral 5 / NemoChonk-Nano-95B-A7B on gfx906 — serving record; most of the remaining gap to the dodoid fork is MoE non-kernel work (~73% at c=4)

> Branch `gfx906/v0.36.0-custom-ar` off `main` (1ae9fcc2db) · model
> `/biglocal/models/NemoChonk-Nano-95B-A7B-Preview` (identical to
> `mistralai/NemoChonk-Nano-95B-A7B-Preview`, snapshot `8b1fcd46`, 4 shards,
> 63.3 GB) · 2026-12-21 · roadmap `D906-3`/`D906-6`, issue #99.

**Model:** Mistral-5 architecture, 95B total / ~7B active. dim 3072, 72 layers,
512 routed experts (10 per token) with `expert_latent_dim` 768 and
`squared_relu_tanh_clamp_scale` 16.0, DSA sparse attention (`topk` 2048, 4 heads,
`fp8_indexer`) over a 1M context, `tekken.json` tokenizer. Checkpoint layout:
experts are real **MXFP4** (U8 + E8M0 scales), everything else is **BF16 + FP32
`qscale_weight`**.

**Rig:** 4x MI50 32 GB, ROCm 7.14, TP=4, ~26 GB/GPU.

---

> Archive pass 2 (2026-12-23): all 2026-12-22 and earlier-2026-12-23
> campaign sections moved to
> [`DEVLOG-mistral5-nemochonk-archive-2026-12-23.md`](DEVLOG-mistral5-nemochonk-archive-2026-12-23.md);
> 2026-12-21 sessions are in `...-archive-2026-12-21.md`. This file now
> holds only the four latest sections plus new entries.

## 2026-12-23 (afternoon) — Custom-AR default ON; MoE re-price on B2; moe_router seam; CACHE-INERT ABLATION ARMS found (dodoid morning arms invalid)

**VERDICT:** `SHIPPED` (custom-AR default flip, commit da623dc750; moe_router
seam, commit c574af3227) · `OPEN` (MoE non-kernel residual, now precisely
scoped) · methodology finding: dodoid's morning `moe`/`sparse_mixer` arm
numbers are **invalid** (cache-inert seams). **GATE:** serving wall-clock
A/B + device span, consistent-prompt protocol, med of 3, TP=4 MTP k=1.

### Custom-AR default flip — SHIPPED (user-approved)
- envs.py `VLLM_GFX906_CUSTOM_AR` default "0"→"1" (da623dc750). `=0` still
  forces RCCL; explicit `VLLM_CUSTOM_ALLREDUCE_ALGO` still overrides;
  `apply_gfx906_pull_default()` keeps the safe pull kernel as default
  selection (fail-closed unchanged).
- Verified with NO env var: boot logs "Using ['CUSTOM', 'PYNCCL'] ... for
  group 'tp:0'" (identical to dodoid production); c=1 **66.4** / c=4
  **152.2** tok/s, span **21.0 / 34.0 ms**, QA intact
  (log /local/tmp/gap_our_defaults.log = baseline **B2**).
- State vs dodoid: c=1 66.4 vs 72.1 (1.09x), c=4 152.2 vs 174.5 (1.14x);
  span 21.0 vs 16.6 / 34.0 vs 26.6 ms.

### Archive pass (repo rule: ~20–25 KB/devlog)
- Live log 184 KB → **71 KB**; settled 2026-12-21 sessions moved to
  `DEVLOG-mistral5-nemochonk-archive-2026-12-21.md` (116 KB) with an index;
  stale title (GDP-mixer dominance, since refuted) corrected. Nothing
  deleted; grep across docs/gfx906/ still reaches every number.

### MoE re-price on B2 (our arms; all windows complete, n>100)
Span clusters only (ablation craters acceptance → tok/s confounded; the
router arm's acceptance rose 1.77→1.97, inflating its tok/s to a meaningless
79/189 — read span only). Logs: gap_our_defaults.log (B2), gap_our_b2_moe.log,
gap_our_b2_moeexp.log, gap_our_b2_router.log.

| arm | c=1 span | c=4 span | marginal cost c=1 / c=4 |
|---|---|---|---|
| B2 baseline | 21.0 | 34.0 | — |
| `moe` (whole MistralLatentMoE) | 10.5 | 15.9 | **10.5 / 18.1 ms** |
| `moe_experts` (self.experts() call) | 13.1 | 21.1 | **7.9 / 12.9 ms** |
| `moe_router` (router only) | 21.3 | 32.5 | **~0 / 1.5 ms** |

- Arms nest monotonically (router 1.5 ⊂ moe_experts 12.9 ⊂ moe 18.1 at c=4)
  → internally consistent, seams all fired.
- **Seam-scope correction (shipped in c574af3227):** `reduce_results=True`
  puts the MoE all-reduce INSIDE `self.experts()`; our `moe_experts` seam
  skips router+prep+copies+kernels+AR (dodoid's sits inside `apply`, skipping
  only copies+kernel). Old comments claiming "the AR still runs" were wrong.
- Decomposition at c=4 (family 18.1 ms): expert kernel **5.4 ms** (microbench
  at production shape: 192.8 µs ours vs 197.1 µs theirs — equal, ×28 layers),
  router **1.5 ms**, **prep+copies+AR ≈ 6.0 ms**, scaffolding GEMMs
  (gate+down+norm+up+shared, no router/AR) **5.2 ms**. (The "ours is faster
  outside MoE" claim in the first version of this entry rested on the
  retracted morning dodoid family number — corrected below with the valid
  re-measurement: their non-MoE is 13.9 ms vs our 15.9 ms at c=4.)
- `gate`/`down_proj`/`up_proj` are all ReplicatedLinear → the only MoE
  collective is one small (M,768) AR inside `self.experts()`.

### METHODOLOGY FINDING: cache-inert ablation arms (dodoid morning arms invalid)
- dodoid's morning arm logs (gap_d906_abl_moe.log, gap_d906_abl_sparse.log):
  banner printed `ACTIVE ARMS ['moe']` but the seam's own audit print
  ("seam 'moe' ACTIVE", emitted by `on()` on first fire) appears **0 times**,
  and span == baseline (26.4–26.7 vs 26.6 ms). The seams sit in
  mistral_large5/nvidia/model.py decoder-layer code inside torch.compiled
  regions; the boots hit the torch compile cache
  (~/.cache/vllm/torch_compile_cache) written by the earlier baseline boot
  (model code unchanged), replaying the production graph — the seam Python
  never executed. Their `moe_experts`/`ar` seams (framework files, eager
  call sites) DID fire (4 audit prints = 4 workers), but their arm logs
  captured only ~1 min of bench each (c=4 window first, killed during c=1).
- Consequence: the recorded "dodoid moe family = 10.2 ms" and "AR tax
  10–12 ms on both forks" numbers are **invalid** and are retracted from
  the 2026-12-23 morning entries. Dodoid baseline numbers (span 16.6/26.6,
  72.1/174.5 tok/s) are production boots and remain valid.
- Our B2 arms are unaffected (real reductions, monotonic nesting; our
  model-code seams run in eager regions and fire at runtime).
- **Protocol fix:** gap_boot_our.sh + gap_boot_d906.sh now `rm -rf
  ~/.cache/vllm/torch_compile_cache` whenever VLLM_GFX906_ABLATE is set.
  Re-measurement of dodoid arms (moe, ar) with clean cache queued.
- Also found while auditing: dodoid's `routed_moe_overlap.py` and
  `all_reduce_wide_residual.py` are **untracked in their own repo** →
  ImportError fallbacks → their routed-MoE overlap pipeline and fused wide
  AR are dormant in every production boot (theirs and our benchmarks of
  theirs). Their published numbers never included those paths.

### Addendum: `ar` arm re-price on B2 with clean cache (D906-11)
- Boot gap_our_b2_ar2.log (cache cleared per the new protocol; banner
  ACTIVE ARMS ['ar']): span **16.3 ms c=1 / 26.3 ms c=4** vs B2 21.0/34.0
  → Python-level all-reduce tax with custom AR ON = **4.7 ms c=1 /
  7.7 ms c=4** (23% of the c=4 step). Acceptance cratered to 1.00 as
  expected (tok/s confounded, ignored). Down from the PYNCCL-era ~11.5 ms
  morning estimate — custom AR saved ~4 ms at c=4, but the broken-P2P SHM
  bounce transport still taxes every collective; ~330 Python-level ARs per
  step (op census) at ~20 µs each.
- The MoE family's prep+copies+AR residue (~6.0 ms) overlaps this total
  (the 28 small (M,768) MoE ARs are inside both arms); ARs outside MoE
  ≈ 6.5 ms at c=4.

### Addendum 2: finding #2 (their `on()` print breaks torch.compile) + VALID dodoid family number
- Clean-cache re-boot of dodoid's `moe` arm **crashed**:
  `torch._dynamo.exc.Unsupported: Failed to trace builtin operator 'print'`
  (log gap_d906_abl_moe2.log, rc=1). Their `gfx906_ablate.on()` contains the
  audit `print()` + a set mutation; inside a torch.compiled region dynamo
  cannot trace `print`, so every compiled-region arm is **unbootable on a
  clean cache** — and was only "measurable" on a warm cache because the hit
  skipped re-tracing entirely (seam inert, span == baseline, no crash). Their
  morning `moe`/`sparse_mixer` numbers were cache artifacts, not measurements.
  Our fork's pure-`on()` rule (no print in traced code) exists exactly for
  this reason; their fork had not learned it.
- Diagnostic patch applied to THEIR worktree (uncommitted, original backed
  up at /local/tmp/gfx906_ablate_d906_orig.py): `on()` now skips the audit
  print + mutation while `torch._dynamo.is_compiling()`. Eager-region seams
  keep their audit print; compiled-region seams trace cleanly.
- **Valid dodoid `moe` arm** (patched on(), clean cache, log
  gap_d906_abl_moe3.log, 632 timer lines, both windows complete, acceptance
  1.01 as expected): span **9.1 ms c=1 / 13.9 ms c=4** vs their baseline
  16.6/26.6 → **dodoid MoE family = 7.5 ms c=1 / 12.7 ms c=4** (the morning
  "10.2 ms" was wrong in both value and validity).
- **Corrected like-for-like gap decomposition** (c=4, total gap 7.4 ms):
  MoE family ours 18.1 vs theirs **12.7** → 5.4 ms of the gap; non-MoE ours
  15.9 vs theirs **13.9** → 2.0 ms. At c=1 (gap 4.4 ms): family 10.5 vs 7.5
  (3.0 ms), non-MoE 10.5 vs 9.1 (1.4 ms). With expert kernels microbench-
  equal (5.4 ms both), their non-kernel family ≈ **7.3 ms** vs our **12.7 ms**
  (router 1.5 + prep/copies/AR ~6.0 + scaffolding 5.2) — the port target is
  that 5.4 ms non-kernel family difference plus the 2.0 ms non-MoE difference
  (their AR tax re-run queued; our AR tax is 7.7 ms at c=4).
- Correction to the first version of this entry: "ours is faster outside
  MoE" was based on the retracted morning number; with the valid
  re-measurement our non-MoE step is 2.0 ms SLOWER than theirs at c=4.

### Addendum 3: `moe_apply` arm — apply cost EQUAL to dodoid; gap is outside apply
- New seam `moe_apply` (commit 8fa9030251) at the top of
  `Gfx906Mxfp4MoEMethod.apply`, mirroring dodoid's `moe_experts` semantics
  exactly (skips input casts/copies, align, kernel, scatter; router, prep,
  finalize, AR still run). Boot gap_our_b2_apply.log (clean cache, banner
  ACTIVE ARMS ['moe_apply']): span **19.6 ms c=1 / 28.0 ms c=4** vs B2
  21.0/34.0 → **apply = 1.4 ms c=1 / 6.0 ms c=4**.
- Like-for-like vs dodoid's valid `moe_experts` (6.3 ms c=4, morning, seam
  verified fired): **apply cost is EQUAL** (6.0 vs 6.3 ms) — copies+kernel
  are not the gap, consistent with the kernel microbench equality.
- **Complete c=4 family decomposition (ours, 18.1 ms):** router 1.5 +
  apply 6.0 + **framework prep + MoE AR 5.4** (＝ moe_experts 12.9 − apply
  6.0 − router 1.5) + scaffolding GEMMs 5.2 (＝ moe 18.1 − moe_experts
  12.9). Like-for-like non-apply family work: ours 18.1−6.0 = **12.1 ms**
  vs dodoid 12.7−6.3 = **6.4 ms** → the ~5.7 ms family gap lives in
  router+prep+AR+scaffolding, not in the expert math.

### Addendum 4: dodoid `ar` arm re-run (valid) — AR tax nearly equal, not the differentiator
- dodoid `ar` arm with patched on() + clean cache (log gap_d906_abl_ar2.log,
  640 timer lines, both windows): span **~12.5 ms c=1 / ~19-21 ms c=4**
  (within-rep drift from context growth at acceptance 1.0) vs their baseline
  16.6/26.6 → **dodoid AR tax ≈ 4.1 ms c=1 / ~6-7 ms c=4** vs our 4.7/7.7.
  Nearly equal → the broken-P2P AR tax is a shared cost, not the fork gap
  (morning conclusion confirmed with valid numbers).
- Remaining unknown split: our prep+AR 5.4 ms (framework prep vs the routed
  MoE AR). A combined `ar,moe` boot solves it arithmetically:
  span(ar,moe) = B2 − family − AR_tax + ARs_inside_family = 8.2 +
  ARs_inside_family (all c=4 ms), because the runner's reduces go through
  the hooked tensor_model_parallel_all_reduce (moe_runner.py:474/503/539).

### Addendum 5: combined `ar,moe` arm — 3.5 ms of our 7.7 ms AR tax sits inside the MoE family
- Boot gap_our_b2_armoe.log (VLLM_GFX906_ABLATE=ar,moe, clean cache, banner
  ACTIVE ARMS ['ar','moe']): span **8.0 ms c=1 / 11.7 ms c=4**.
- Arithmetic (all c=4 ms): span(ar,moe) = B2 − family − AR_tax +
  ARs_inside_family = 34.0 − 18.1 − 7.7 + X = 8.2 + X → **X = 3.5 ms** of
  AR cost inside the MoE family (routed latent-768 AR + shared-expert
  hidden-3072 AR, 56 collectives over 28 layers ≈ 62 µs each) vs ~15 µs
  each for the ~277 non-family ARs (4.2 ms). At c=1: X = 8.0 − (21.0 −
  10.5 − 4.7) = **2.2 ms**.
- So the family's collectives pay ~4x the per-AR price of the rest of the
  step (rendezvous stall absorbed after the big expert kernel is the
  suspected mechanism). Split of routed vs shared AR and the like-for-like
  comparison against dodoid's family-AR cost (their combined ar,moe boot
  running) decide the port target: AR latency/count/overlap vs framework
  prep + scaffolding.

### Next
- Our `ar` arm re-price: DONE (addendum above) → 4.7 ms c=1 / 7.7 ms c=4
  with custom AR on (D906-11).
- dodoid `moe` + `ar` arms re-run with clean cache (moe re-boot in
  progress, log gap_d906_abl_moe2.log; verify the seam audit print fires
  4x before trusting numbers) → valid like-for-like family/AR numbers →
  then decide the next port (candidates: framework prep reduction in the
  modular FusedMoE path, scaffolding GEMM regime, router kernel swap —
  eager says router kernels are within 6.5 µs/call, so router swap is NOT
  the gap).

VERDICT: SHIPPED — custom-AR default on (c=1 66.4 / c=4 152.2 tok/s, span
21.0/34.0 ms); moe_router seam (router = 1.5 ms at c=4, ~0 at c=1); MoE
re-price scopes the residual to prep+copies+AR ≈ 6.0 ms + scaffolding
5.2 ms + router 1.5 ms on top of the equal 5.4 ms kernel; devlog archive
pass (184→71 KB). Methodology: dodoid morning moe/sparse arms cache-inert
(invalid, retracted); boot scripts now clear the compile cache per ablation
boot; dodoid arm re-measurement queued. MoE residual OPEN.

## 2026-12-23 (evening) — Gate-GEMM port (dodoid tier 5a + fp16-weight config): c=1 66.4→79.5 tok/s (+19.5%), c=4 152.2→164.5 (+8%); we now BEAT dodoid at c=1

**VERDICT:** `SHIPPED` (commit 16e01ecf7c) — serving A/B is the gate and it is
decisive. **GATE:** serving wall-clock A/B + device span + acceptance + QA,
consistent-prompt protocol, med of 3, TP=4 MTP k=1.

### Root cause
- Our MoE router gate ran `force_fp32_compute=True`. On gfx906
  `GateLinear.__init__` has no specialized-kernel platform, so that flag
  forces **fp32 weight storage** and the hipBLAS fp32 fallback
  (`gate_linear.py`: `if force_fp32_compute and not can_use_specialized_kernels:
  params_dtype = torch.float32`). dodoid runs the gate with fp16 weight
  storage + `force_fp32_compute=False` + their tier 5a dispatching M≤4 to
  `dense_gemv_f32_m_gfx906` (fp16 operands, fp32 accumulation, fp32 out) —
  their in-code comment quantifies hipBLAS fp32 30.5 µs (M=3) / 45.7 µs
  (one row) vs the row-parallel kernel 11.7 / 7.5 µs.
- The kernel itself was already in our csrc (`csrc/rocm/dense_gemv_gfx906.cu`,
  ported earlier for the fp32 lm_head in `logits_processor.py`) — this was a
  dispatch/config port, not a kernel port.

### Changes (16e01ecf7c)
- `amd/moe.py`: gate construction matches dodoid verbatim
  (`params_dtype=torch.float16, force_fp32_compute=False`,
  `out_dtype=torch.float32` kept).
- `gate_linear.py`: new tier 6a before the F.linear fallback, guard verbatim
  from dodoid's tier 5a (out fp32, unquantized, fp16 weight+x, no bias,
  1≤M≤4, K%1024==0, N%4==0, on_gfx906, kernel present). At M>4 (c=4 verify)
  the gate falls through to tier 7 → our dispatch's ported skinny-fp16 tier,
  same as dodoid.

### Evidence
- Standalone dispatch microbench (launch-regime evidence, idle clocks;
  /local/tmp/gate_port_bench2.py): fp32-weight dispatch ~318 µs vs fp16-weight
  ~128 µs vs tier-6a kernel ~39 µs at M≤4 ([512,3072] gate shape). Numerics
  vs fp32 reference: max|diff| ~2e-3, rare near-tie topk flips (~2-4% of
  random rows) — dodoid runs this configuration in production.
- **Serving A/B (the gate), log /local/tmp/gap_our_gateport.log vs B2
  /local/tmp/gap_our_defaults.log:**

| metric | B2 (before) | gate port | dodoid |
|---|---|---|---|
| tok/s c=1 | 66.4 | **79.5** (+19.5%) | 72.1 |
| tok/s c=4 | 152.2 | **164.5** (+8.1%) | 174.5 |
| span c=1 | 21.0 ms | **17.1 ms** (−3.9) | 16.6 |
| span c=4 | 34.0 ms | **30.4 ms** (−3.6) | 26.6 |
| acceptance (med) | 1.65 | 1.63 (noise) | 0.656 rate |
| QA | 4/4 semantic | 4/4 semantic ("Seven"/"7" string artifact) | — |

- **c=1 is now FASTER than dodoid** (79.5 vs 72.1 tok/s; span 17.1 vs 16.6 ms
  ≈ parity). c=4 gap narrowed to 1.06x tok/s / 3.8 ms span (was 1.14x /
  7.4 ms). The gate was costing ~3.6-3.9 ms of step span — far more than the
  standalone ratios implied (production-regime fp32 fallback is worse than
  the idle-clock microbench suggested; standalone-≠-production again).
- docs/gfx906/README.md NemoChonk row updated (numbers + refuted IPC/CPU
  root-cause note replaced with the device-span conclusion).

### Remaining gap map (c=4, span 30.4 vs 26.6 = 3.8 ms)
- Family ARs: ours 3.5 ms vs theirs ~2.1 ms (~1.4 ms).
- Router+prep+scaffolding residual after the gate fix: re-price pending
  (the gate was inside the old 8.6 ms bucket).
- Non-family non-AR: ~2.4 ms (D906-10 territory).
- Apply (copies+kernel) and non-family ARs: equal between forks.

VERDICT: SHIPPED — gate-GEMM port (dodoid config + tier 6a): c=1 66.4→79.5
tok/s (beats dodoid 72.1), c=4 152.2→164.5 (dodoid 174.5), span 21.0/34.0 →
17.1/30.4 ms, acceptance and QA intact.

### Addendum 6: GDP mixer priced like-for-like — ours 7.55/10.6 ms vs theirs 6.25/9.05 ms (~1.3-1.6 ms gap)
- Scope correction first: our `gdp_mixer` arm sits inside the mixer op (preps
  + recurrent kernel only; qkv/norms/o_proj still run) while dodoid's
  `gdp_mixer` seam replaces the whole `self_attn` call at the decoder-layer
  call site. Added `gdp_full` (commit 43d1a7c363) at our call site mirroring
  their scope exactly.
- Our `gdp_mixer` (inner scope, log gap_our_b3_gdp.log, B3 baseline
  17.1/30.4): span 13.6/26.8 → inner mixer = **3.5 ms c=1 / 3.6 ms c=4**.
- dodoid `gdp_mixer` (full call scope, patched on() + clean cache, log
  gap_d906_abl_gdp.log, 608 timer lines): span ~10.35/~17.55 vs baseline
  16.6/26.6 → full GDP attention = **6.25 ms c=1 / 9.05 ms c=4** (34% of
  their c=4 step).
- Our `gdp_full` (scope-matched, log gap_our_b3_gdpfull.log): span ~9.55/
  ~19.8 vs B3 17.1/30.4 → full GDP attention = **7.55 ms c=1 / 10.6 ms c=4**.
- **Like-for-like GDP gap: ~1.3 ms c=1 / ~1.55 ms c=4** — ~41% of the
  remaining 3.8 ms c=4 gap. Updated remaining-gap map (c=4): GDP ~1.55 ms,
  family ARs ~1.4 ms (ours 3.5 vs theirs ~2.1, rough), family
  prep/scaffolding residual ~0.4 ms (post-gate estimate), non-family rest
  ~0.45 ms. Apply and non-family ARs measure equal between forks.
- Their `call_row_parallel` (sp_residual.py) checked and exonerated: active
  only in SP-residual mode, which their boot log confirms is off
  ("SP residual (gemm_rs) off ... not an SM100-family CUDA device"); falls
  through to `linear(x)` like ours. Shared-expert w1/w2 structure identical
  (ColumnParallel + RowParallel, reduce_results=True both).

### Addendum 7: GDP gap localized — recurrent kernel exonerated (ours is cheaper); gap is per-layer small-kernel overhead in the eager op region
- New seams: `gdp_op` (46845b7a79, whole custom op at its call site) and
  `gdp_recurrent` (fd2f0d4f08, only the FLA recurrent call inside
  `gated_delta_net_decode`; householder expansion and all preps still run).
- Measured (B3 baseline ours 17.1/30.4 ms; dodoid 16.6/26.6 ms; all clean
  cache, complete windows, span only):

| GDP component | ours c=1 / c=4 | dodoid c=1 / c=4 |
|---|---|---|
| full self_attn call (gdp_full / gdp_mixer) | 7.55 / 10.6 ms | 6.25 / 9.05 ms |
| custom op (gdp_op / gdp_kernel) | 3.7 / 3.7 ms | 2.25 / 2.05 ms |
| FLA recurrent kernel only (gdp_recurrent / gdp_kernel) | **1.45 / 1.55 ms** | 2.25 / 2.05 ms |
| everything except recurrent (derived) | 6.1 / 9.05 ms | 4.0 / 7.0 ms |

- **Our recurrent kernel is 0.5–0.8 ms CHEAPER than dodoid's** (same vendored
  FLA `fused_recurrent_gated_delta_rule`, same fp32 state dtype, same arg
  structure — verified statically). The entire ~1.55 ms c=4 GDP gap (and
  ~1.3 ms at c=1) is in the non-recurrent work around it.
- The non-recurrent gap (~2.1 ms at both concurrencies) is mostly FIXED
  per-step overhead: the M-scaled slope is identical between forks (both
  +~3 ms from c=1 to c=4), so the difference is per-layer small-kernel
  count in the eager op region (~66 µs/layer across 32 GDP layers), not
  GEMM dispatch — a wqkv_gate [4608,3072] and gate [512,3072] dispatch
  microbench through both forks' `rocm_unquantized_gemm` shows equal times
  (standalone, idle clocks: wqkv 158–174 vs 143–174 µs; gate 117–122 vs
  108–123 µs; /local/tmp/wqkv_dispatch_bench.py).
- Static code reading points at our pure-spec decode path processing FULL
  PADDED tensors with extra small kernels (`output.copy_(self._decode(...))`
  on unpadded-bounded work, `arange` + comparison + `masked_fill` per layer,
  `out=torch.empty_like` allocation in the conv call) while dodoid slices to
  real tokens with plain slice views (`spec_rows = slice(...)`), writes into
  a preallocated buffer, and zeroes only padding rows once. Their
  `call_row_parallel`, state dtype (both fp32 auto), eager-break regime
  (both ops `@eager_break_during_capture`) and conv call
  (`validate_data=False` is our default too) were checked and exonerated.
- PORT CANDIDATE (not yet attempted): make our pure-spec decode path slice
  to real tokens like dodoid (slice views instead of full-padded processing,
  preallocated output buffer, drop the per-layer arange/masked_fill/copy_),
  keeping graph-padding rows zeroed for replay. Correctness-sensitive;
  needs the serving A/B + QA gate. Estimated win up to ~1.5–2 ms/step.

## 2026-12-23 (late night) — Dodoid slice-to-real-tokens port: numerics SOUND; 4-kernel eager tail dropped from the GDP decode wrapper (c=1 79.5→81.4, c=4 164.5→166.9 tok/s)

**VERDICT:** SHIPPED · **GATE:** serving A/B vs B3 (79.5/164.5 tok/s, 17.1/30.4 ms span) + QA + acceptance; NemoChonk TP=4 MTP k=1, med of 3, fresh compile (log /local/tmp/gap_our_sliceline.log)

## HYPOTHESIS
If dodoid's slice-to-real-tokens decode path is numerically sound and our fixed GDP
gap is per-call eager wrapper overhead (not padding compute), porting their
caller-side slicing and dropping our arange/masked_fill tail closes part of the
op-level gap (our gdp_op 3.7/3.7 ms vs their gdp_kernel 2.25/2.05 ms) with
bitwise-identical real-row outputs.

## What was done
- Numerics review of dodoid's approach (their `nvidia/gdp.py` `_forward_core`,
  `_forward_spec`, `gated_delta_net_decode`): SOUND. Their callee tail is pure views
  (`output[0].unflatten(0, (-1, num_householder))[:, -1]`); callers pre-slice inputs
  to real tokens and zero graph-padding rows once per layer. Slicing removes only
  rows the offset-bounded kernels never read (conv bounded by query_start_loc,
  recurrent grid by cu_seqlens, state updates per-window slots, gate/expand preps
  row-wise); our old tail (`live = arange(tokens) < query_start_loc[-1]`;
  `masked_fill(~live)`) only ever modified padding rows. Metadata slices stay
  consistent (state_indices[:num_seqs], qsl[:num_seqs+1], accepted[:num_seqs]).
- CORRECTION to Addendum 7 above: dodoid's `gdp_kernel` seam sits at their
  custom-op CALL SITE and skips the WHOLE op (their gdp.py:1584) — not
  recurrent-only. Addendum 7's "our recurrent is 0.5–0.8 ms cheaper than dodoid's"
  compared mismatched scopes and is RETRACTED. Valid like-for-like pairs: whole op
  ours 3.7/3.7 vs theirs 2.25/2.05 ms (+1.45/+1.65 ms); mixer region 7.55/10.6 vs
  6.25/9.05 ms (+1.3/+1.55 ms). Our recurrent-only seam (1.45/1.55 ms) has no
  dodoid equivalent.
- Root cause found: per-call kernel inventory of the fused decode path is IDENTICAL
  between forks (prep 1 fused launch, gdp_gates 1, expand 4, qsl*updates 1,
  repeat_interleave 1, accepted*updates 1, FLA recurrent 1, copy_ 1, zero_ 1 if
  padding) except our `gated_delta_net_decode` tail — arange + lt + logical_not +
  masked_fill = 4 extra eager launches per GDP layer-call plus one extra
  full-tensor materialization before the copy_. The op is
  `@eager_break_during_capture`, so every wrapper kernel is a real per-step launch.
  Gap equal at c=1 and c=4 while graph padding exists only at c=1 (capture sizes
  [4,8,16]; c=4 draft/verify exact) → launch overhead, not padding compute.
- Port (amd/gdp.py, +42/−14): tail removed (`return output[0, updates-1::updates]`,
  a strided view — no materialization, no kernels); pure-spec branch, mixed branch
  and non-spec decode-only branch now slice inputs to real tokens (same metadata
  fields the fused path uses) and zero padding rows once per layer; fused path and
  prefill-path decode call were already sliced. Padding-zero invariant for graph
  replay preserved (caller-side zero_, same as dodoid). Cake fast path exonerated
  as a port candidate: CUDA-only (`_cake_supports_windows` requires `is_cuda()`);
  `verify_glue` (VLLM_MISTRAL_GDN_VERIFY_GLUE) off by default, unset in their boot
  script — their production runs the same FLA path as us.
- Side finding (queued, not ported): their `gdn_decode_prep` conv casts products to
  fp32 (`s0.to(tl.float32) * w0.to(tl.float32)`), ours multiplies in native dtype —
  both comments claim bitwise match to `_causal_conv1d_update_kernel`; one is
  wrong. Numerics review item; not the fixed-gap driver (gap is row-count
  independent).

## Evidence
- A/B vs B3 (fresh compile both sides): c=1 **81.4 tok/s** (reps 81.4/81.2/81.4),
  span cluster **16.54 ms** (n=200) vs B3 17.10 (n=228) → **−0.56 ms**; c=4
  **166.9 tok/s** (166.6/167.4/166.9), span **29.91 ms** weighted (clusters 29.82
  n=127 + 30.12 n=57) vs B3 30.44 (n=188) → **−0.53 ms**. tok/s +2.4% / +1.5%;
  acceptance flat (tok/s gain ≈ span gain at both c). QA 3/4 raw = 4/4 semantic
  (the one BAD is the known `Seven` vs `7` string-match artifact, same as baseline).
- Measured tail cost ~0.5 ms/step → eager launch here is ~5 µs (4 kernels × ~26
  GDP layer-calls), not the 15–25 µs previously assumed; the residual GDP gap
  (~1.0 ms) is therefore NOT launch count alone.
- New state vs dodoid (same rig/protocol): c=1 span 16.54 vs 16.6 ms — PARITY (and
  81.4 vs 72.1 tok/s, we lead); c=4 span 29.9 vs 26.6 ms → **~3.3 ms remaining**,
  tok/s 166.9 vs 174.5. Updated c=4 gap map: GDP wrapper residual ~1.0 ms (was
  ~1.55), family ARs ~1.4 ms, family prep/scaffolding ~0.4 ms, non-family rest
  ~0.45 ms.

VERDICT: SHIPPED

## 2026-12-23 (night 2) — Family-AR split attempt: routed AR ~1.3–1.5 ms (caveated); ablation-arm spans are clock-distorted vs production; same-day boot drift only ~0.1–0.2 ms

**VERDICT:** OPEN (split indicative) · **GATE:** none passed — methodology session; any port from this needs a serving A/B · logs `/local/tmp/gap_our_b4_{prod2,armoeexp,moeexp,ar}.log`

## HYPOTHESIS
If the ~3.5 ms family-AR cost (B2 `ar,moe` boot) splits into a small routed AR and a
large shared AR, the port target is shared-AR deferral/fusion; if the routed AR
dominates, it is routed-AR overlap. Measured with a same-session arm set
(`ar,moe_experts` combined + `moe_experts` + `ar` + production re-baseline, all clean
cache, time-series span medians via `/local/tmp/span_phases.py`).

## What was done / Evidence (all c=1 / c=4 ms, span medians, today ~17:30–18:15 UTC)
- Production re-baseline (S0): **16.43 / 29.75** (tok/s 82.8 / 168.6) vs yesterday's
  16.54 / 29.91 → **same-day boot-to-boot drift only ~0.1–0.2 ms for this model**
  (the ~4.8 ms floor in `DEVLOG-step-timer.md` was measured on dense-27B; do not
  import it blindly, but cross-session arm arithmetic remains unreliable).
- Arm spans: `ar,moe_experts` **9.08 / 14.03**; `moe_experts` **12.46 / 20.48**;
  `ar` **11.76 / 21.80**. QA probe on the combined-ablated server: 0/4 degenerate
  output → seams verified firing (tok/s under ablation is acceptance-confounded,
  ignored per protocol).
- Derived: E (inside `experts()`) = S0 − span_me = **3.97 / 9.27**; A (all ARs) =
  **4.67 / 7.95** (matches B2's 4.7/7.7 → AR tax invariant, methodology cross-check
  passes); **R (routed AR inside `experts()`) = E + A − drop = 1.29 / 1.50**
  (28 collectives ≈ 46–54 µs each); E−R (router+prep+kernels) = **2.68 / 7.77**;
  A−R (shared + non-family ARs) = **3.38 / 6.45**. With B2's non-family ~4.2 ms
  invariant, shared AR ≈ 2.0–2.3 ms (c=4) — family ARs pay ~4–5× the non-family
  per-collective price (~15 µs) on tiny tensors (12 KB routed / 49 KB shared at
  c=4) → latency/rendezvous-bound, not bandwidth.
- Static: both forks issue the same family AR count (routed AR inside `experts()`
  via FusedMoE reduce_results=True + shared AR inside `shared_experts()` = 2/layer
  × 28 = 56); dodoid's explicit-AR `routed_epilogue` is SP-residual-only (off here).

## FINDING 1 — ablation-arm spans are clock-distorted vs production (measured)
- `rocm-smi` sampled every 2 s during each bench: production bench runs mostly at
  **sclk 1800/1711, mclk 1000 (pegged)**; ablated benches run substantially at
  **sclk 1556/1339 (74–86% of max), mclk 800–1000** (logs `/local/tmp/clocks_*.txt`).
- Consequence: arm costs derived as S0 − span_arm are **underestimates**, and
  out-of-seam savings get masked under ablation — the gate port's ~3.6 ms saving is
  visible in production (B2→B3: 34.0→30.4) but only ~0.6 ms under `moe_experts`
  ablation (21.1→20.48). This explains the apparent "E shrink" (B2 12.9 → today
  9.27): the gate port verifiably touched only `self.gate` (outside `experts()`),
  so E cannot have really shrunk; the ablated-boot downclocking inflates span_me
  and hides the saving. R's bias direction is indeterminate (inflated spans enter
  with signs −,−,+) → treat R as indicative, not precise.
- Protocol implication: future arm sessions should pin clocks
  (`sudo rocm-smi --setsclk/--setmclk`) or treat arm-vs-S0 deltas as lower bounds;
  differences BETWEEN ablated boots (similar load → similar clocks) are the most
  trustworthy quantities (E−R, A−R above are S0-free).

## FINDING 2 — measurement protocol additions (this session)
- Time-series span assignment: `/local/tmp/span_phases.py <log> <bench.txt>
  <benchstart> 1,4` — bench output wrapped with `date -u +%H:%M:%S` per JSON line;
  **use medians** (phase-boundary bleed ±1 s contaminates means/p10/p90; rep0-c1
  bundles into the excluded warmup phase).
- QA probe against an ablated server verifies seam firing (degenerate output =
  fired); banner alone only proves env parsing.
- Clock sampling (`rocm-smi --showclocks` every 2 s) during every bench from now on.

## Port implications (queued, need serving A/B gates)
- Family ARs are latency-bound: candidates are (a) overlap family ARs with
  subsequent compute (dodoid's overlap pipeline is the design reference but is
  untracked/dormant in their repo), (b) defer/fuse the shared-expert AR (the routed
  AR cannot move — the latent norm is nonlinear and must see the reduced sum),
  (c) reduce rank skew after the big expert kernel. None attempted yet.

VERDICT: OPEN

## 2026-12-23 (night 3) — GDP conv numerics adjudicated: ours is bitwise-correct; dodoid's fp32 products are NOT (backlog item)

**VERDICT:** DEAD-END (for porting dodoid's fp32-cast conv products) ·
**GATE:** `docs/gfx906/_gdn_conv_numerics.py`, single GPU, 6 configs
(fp16/bf16 x 3 shapes).

**HYPOTHESIS:** If the FLA `_causal_conv1d_update_kernel` reference multiplies
conv taps in the native dtype, then our amd `gdp_decode_prep` (`acc += s0*w0`)
matches it bitwise and dodoid's fp32-cast variant (`s0.to(tl.float32) *
w0.to(tl.float32)`) diverges — both comments claim bitwise match, so one is
wrong.

**Evidence:**
- Static: the reference loads states/weights in native dtype (no fp32 cast)
  and accumulates `acc += matrix_x * matrix_w` into an fp32 accumulator —
  exactly our pattern.
- Empirical (real kernels, identical inputs): our `gdn_decode_prep` conv
  output **and** updated conv state are **bitwise identical** to
  `causal_conv1d_update` in all 6 configs (max|diff| = 0).
- Product-semantics emulation: the reference sits consistently closer to the
  native-product emulation than the fp32-product one (e.g. bf16 seed 0:
  1.23e-3 vs 1.30e-3); dodoid's variant would diverge per step by
  ~8e-5 (fp16) to ~2e-3 (bf16).
- Test-harness trap recorded: `NULL_BLOCK_ID = 0`, so `state_indices`
  containing slot 0 makes both kernels skip that row silently — the probe
  passes `null_block_id=-1`.

**Why not port:** dodoid's fp32 products are more precise in isolation but
break bitwise parity with the reference our whole validation stack (PPL
probes, QA) is built on, for no measured gain. Our comment is the truthful
one; dodoid's "FP32 products ... match bitwise" comment is incorrect.

VERDICT: DEAD-END

## 2026-12-23 (night 3) — 256k/vision boot script + vision crash fix (catch-up entries)

**VERDICT:** SHIPPED · **GATE:** boot log + image request (re-test pending at
the time of writing; see the util-0.95 entry below).

- `docs/gfx906/_boot_nemochonk_256k_vision.sh` (commit `5bf091003e`): 256k
  context, vision automatic via the Pixtral wrapper, MAX_SEQS env (default 8,
  fall back 4), mixed-window scheduling env knobs, PP_PHASE_PACK=2 (inert at
  PP=1). Anti-wedge env identical to `_boot_nemochonk_tp4.sh`.
- Vision crash found on first image request: `AttributeError:
  'EncoderCache' object has no attribute 'update_encoder_input_updates'`
  at `vllm/v1/worker/gpu/model_runner.py:2105` — a semantic merge bug from
  the v0.36.0rc1 train (class + CPU caller use `update_encoder_inputs`, same
  signature). Fixed with a one-word rename, commit `07ef02eac0` (core file;
  no other stale callers; pre-existing lint only). Engine had died on the
  request; the fix was never re-tested with an image before the session was
  aborted — re-verification rode along on the util-0.90 re-boot (v3 log,
  `_vision_smoke_nemochonk.py`).

VERDICT: SHIPPED

## 2026-12-23 (night 3) — Extensible KV cache sizing on the 256k boot (issue #81, util 0.90 record)

**VERDICT:** OPEN (sizer margins documented; util boundary measured — see the
follow-up entry: 0.95 fails, bracket [0.90, 0.95)) · **GATE:** boot logs
`/local/tmp/boot_nemochonk_256k_v2.log` (util 0.90) and
`boot_nemochonk_256k_u095.log` (util 0.95, failed).

**Numbers (util 0.90, 32 GB cards, 2026-12-23 19:47 UTC):** available KV
memory 10.71 GiB/GPU (pre-warmup profiler line); extensible sizer after
warmup: 14.19 GiB free, 2.26 GiB allocated transient peak, 4.0 GiB torch
reservation growth kept free in full, ROCm margin floor 2 GiB + 1 GiB
non-torch reserve; committed **4277 blocks = 7.57 GiB**; served pool
**1,354,094 tokens, max concurrency 5.17x @ 262144**. Encoder cache 3025
image tokens (0.02 GiB).

**Arithmetic (reconstructed through `measure_kv_cache_bytes`):** non-KV used
~17.2 GiB; the binding term at util 0.90 is `requested - non_kv_used`
(~11.6 GiB) vs headroom-margin (~12.2 GiB); after keeping max(2.26, 4.0) =
4.0 GiB free, ~7.6 GiB commits. The ">=1 GiB withheld" warning correctly did
**not** fire: withheld vs unset-util is only ~0.6 GiB (util 0.95/unset would
gain ~0.6 GiB ≈ +8 % KV, headroom-bound — not the 3.1 GiB gap between the
10.71 GiB profiler line and the 7.57 GiB commit, which is the sizer's
deliberate margins, not the util cap).

**Escape hatches verified in source:** `--no-enable-extensible-kv-cache`,
explicit util; the warning text itself tells users to leave util unset when
nothing unmeasured shares the GPU. `serving_transient_gib` is unrelated (amd
kernel-route transient declaration, not the sizer reserve).

VERDICT: OPEN

## 2026-12-23 (night 3, late) — util 0.95 boot FAILS: OOM boundary bracketed [0.90, 0.95) (issue #81)

**VERDICT:** DEAD-END (for raising gpu_memory_utilization past 0.90 on this
config) · **GATE:** boot log `/local/tmp/boot_nemochonk_256k_u095.log`
(2026-12-23 20:02-20:10 UTC).

**HYPOTHESIS:** If the extensible sizer sizes purely from measured
post-warmup memory, then util 0.95 should boot and gain the ~0.6 GiB the
arithmetic says the 0.90 cap withholds.

**Evidence AGAINST:** the boot dies at `determine_available_memory`
(20:10:10) — model load completed fine (15.12 GiB, 393 s), then worker
VllmWorker-0 suffers a **silent signal death** (exit code None, no worker
traceback; EngineCore side is only the cascade `RuntimeError: cancelled`
via shm_broadcast). Ruled out with evidence: host OOM (no oom-kill in
dmesg, ~25 GB free), GPU page fault (last `VM_L2_PROTECTION_FAULT` at
dmesg 54325 s ≈ 10:56 UTC, nine hours earlier; none during the boot),
wedge (rocm-smi healthy afterwards, VRAM fully released).

**Mechanism (inferred, not proven):** the profile/warmup run inside
`determine_available_memory` still scales with `gpu_memory_utilization`;
at 0.95 its allocation request exceeds physical free VRAM and the worker
aborts inside native code before any Python exception can be logged. The
sizer's "no headroom needed below 1.0" guarantee covers the final sizing,
not the profile run that precedes it.

**Consequence:** keep `--gpu-memory-utilization 0.90` in
`_boot_nemochonk_256k_vision.sh`; the ~0.6 GiB theoretical util headroom is
not reachable by raising the knob. Boundary bracket [0.90 works, 0.95
fails]; 0.92/0.93 untested. The 3.1 GiB gap between the 10.71 GiB profiler
line and the 7.57 GiB commit remains the sizer's deliberate margins
(2 GiB ROCm floor + 1 GiB non-torch reserve + 4.0 GiB torch reservation
growth kept free), not the util cap.

VERDICT: DEAD-END

## 2026-12-23 (night 3, late) — v3 re-boot on the rebuilt extension: vision fix VERIFIED, KV identical, kernel gate scoped

**VERDICT:** SHIPPED (vision fix verified end-to-end; rebuilt extension
healthy) · **GATE:** `/local/tmp/boot_nemochonk_256k_v3.log` +
`docs/gfx906/_vision_smoke_nemochonk.py` output (2026-12-23 20:25 UTC).

- Boot at util 0.90 on the extension rebuilt with the #88 fixes: startup
  complete 20:24:58. KV sizing **identical** to the pre-fix v2 boot —
  1,354,094 tokens, 5.17x @ 262144, 14.19 GiB free / 4.0 GiB kept /
  2.26 GiB peak — the width-only kernel changes did not perturb memory
  behavior.
- **Vision re-verification** (owed from the aborted session): text control
  http 200 in 0.9 s ("Paris"); **image request http 200 in 2.6 s with 575
  prompt tokens** — the encoder + encoder-cache path runs and the pre-fix
  `AttributeError: 'EncoderCache' object has no attribute
  'update_encoder_input_updates'` is gone. Caveat, honestly recorded: the
  sample image's completion was degenerate repetitive text — the
  request-level fix is verified, vision *quality* is not (needs a proper
  eval with an in-distribution image).
- **Kernel serving gate, scoped honestly:** prefill + decode ran on all 4
  workers, steptimer `span=15.90 ms` (matches the known ~16 ms c=1 decode
  step). NemoChonk's experts are MXFP4 (`Gfx906Mxfp4MoEMethod`, 29 layers),
  so the **w4a8 actquant fix is not on this model's path** — its validation
  remains rebuild + value-identity-below-overflow + the 64 LLMM1 tests, and
  it gets its own serving gate on the next w4a8-quantized model boot. The
  lm_head path did run (logits every decode step).
- Server left running on port 8320 for inspection; kill with
  `pkill -9 -f "VLLM::[E]ngineCore"; pkill -9 -f "VLLM::[W]orker"`.

VERDICT: SHIPPED

## 2026-12-24 — OpenAI-style tool calls enabled on the 256k boot (config gap, not a bug)

**VERDICT:** SHIPPED · **GATE:** live probe before/after on port 8320
(`--enable-auto-tool-choice --tool-call-parser mistral`, commit 2a26108e4a).

An agent (pi) reported tool calls arriving as Mistral `[TOOL_CALLS]…` text in
`content` with `tool_calls: null`. Reproduced on the running server
(content=`[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}`, tool_calls=null) —
the boot script set no tool parser. Added `--enable-auto-tool-choice
--tool-call-parser mistral` to `_boot_nemochonk_256k_vision.sh` (parser
registered as `mistral` → MistralToolParser, `vllm/tool_parsers/__init__.py`;
flags at `vllm/entrypoints/common/cli_args.py:130,136`), restarted, and the
same probe now returns `tool_calls=[{id, type: function, function:
{name: get_weather, arguments: "{\"city\": \"Paris\"}"}}]`. Without a parser,
raw text in content is vLLM's intended behavior — operator config gap.

Open follow-up seen during retest: 6 requests from the agent host failed with
`grammar rejected tokens [0]` (constrained decoding engaged — host-timer shows
a `grammar_bitmask` region) while most requests return 200; a
`response_format: json_object` probe did NOT reproduce it, so the failing
requests likely carry `json_schema` response_format or strict tool schemas.
Reasoning `[THINK]…[/THINK]` also still rides in `content` (separate
reasoning-parser knob if wanted).

VERDICT: SHIPPED

## 2026-12-24 — Sparse-MQA torch fallback OOM at long context: fixed by KV-slicing (commit c23a033fce)

**VERDICT:** SHIPPED · **GATE:** `test_fp8_mqa_logits_torch_large_shape_bounded_memory`
(captures the before/after below) + numerical probes.

An agent load (~100 requests, concurrent image prefills) OOM-killed the 256k
boot at 07:16 UTC: workers died allocating 2.0–2.5 GiB in
`fp8_mqa_logits_torch` (`vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`),
the pure-torch fallback that `rocm_fp8_mqa_logits` takes on this box (no
AITER installed). Root cause: the fallback materializes two [H, M, N] fp32
tensors (score, then relu×weights) — H× the [M, N] output that the indexer
chunk splitter budgets via `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (512 MB) —
so a budget-compliant chunk still peaked at ~4× budget and OOMed once
concurrent prefills filled the sizer's transient headroom (2.09 GiB free at
death; torch capped at 22.25 GiB by the extensible-KV sizer).

Fix: above the budget, compute the same equations in KV slices
(`_fp8_mqa_logits_torch_sliced`), peak = output + one ~64 MiB slice; at or
under the budget the monolithic path is untouched. Evidence:
- base FAILS the new test: "peak 1696 MiB exceeds output 128 MiB + 256 MiB
  slack" (M=256 H=4 N=131072); fixed passes (peak 250 MiB).
- Output bitwise-identical to the monolithic reference at M≤256 shapes
  tested; at M=2048 N=131072 max abs diff 4.8e-7 (fp32 ulp) with identical
  topk-2048 sets in 2048/2048 rows; peak 1.1 GiB vs 12.5 GiB monolithic.
- Also narrowed the test module's AITER gate to the AITER-dependent test —
  the module-level skip was silencing pure-torch tests on AITER-less ROCm
  boxes (this one; AITER is not installed here, so the torch fallback is
  the only path that runs in production on this stack).

VERDICT: SHIPPED

## 2026-12-24 — Grammar-reject HTTP 500s: guidance+lark routing root-caused; graceful-stop fix shipped; debug-print artifact documented

**VERDICT:** SHIPPED (fix) · **GATE:** `test_grammar_reject_stops_request_with_partial_output`
in `tests/v1/core/test_scheduler.py` — fails on base
(`assert FINISHED_ERROR == FINISHED_STOPPED`), passes with the fix; 5/5
grammar scheduler tests green; clean-boot probe matrix pending at write time.

Symptom: agent (pi) requests carrying `response_format` (esp. with images)
returned HTTP 500; the clean-server log showed `grammar rejected tokens [0]`
→ `FINISHED_ERROR`. Investigation findings:

1. **Routing**: with `--tool-call-parser mistral` on a tekken tokenizer,
   `MistralToolParser.adjust_request` (`vllm/parser/mistral.py`) injects a
   mistral-common **lark grammar** into every tools/response_format request
   (`structured_outputs = StructuredOutputsParams(grammar=lark)`), and
   `SamplingParams._validate_structured_outputs` routes lark+tekken+`auto`
   to the **guidance** backend (`vllm/sampling_params.py` ~1390). So
   structured output on this server is llguidance enforcing mistral chat
   grammars — not xgrammar JSON schemas. Schemas with xgrammar-unsupported
   features (pattern+length bounds) also fall back to guidance under `auto`.
2. **Grammar shape**: mistral-common chat grammars permit free text
   (`content: (/(.|\n)+/)+`, `think: <[34]> content <[35]>`); llguidance
   masks in those states allow ~260k/262144 tokens but exclude nearly all
   special tokens (fresh state allows only `[TOOL_CALLS]`=9, `[THINK]`=34).
   Mask/accept consistency fuzz: 0 mismatches in ~12k mask-allowed tokens
   across 3 states; token 0 (`<unk>`) is mask-excluded AND accept-rejected.
   Consequence: `response_format` is only softly enforced for this model —
   the model may legitimately ramble `[THINK]` free text instead of JSON.
3. **Instrumentation artifact (lesson)**: our GDBG debug print called
   `list(tokens_to_mask)` where `tokens_to_mask` is a lazy
   `chain(req_tokens, (-1,))` — consuming the iterator so the fill loop ran
   zero iterations, bitmask rows stayed at init -1 (all-ones), the model
   free-ran, and the post-hoc accept rejected → 500. All v5–v8
   "deterministic repros" were contaminated by this; without the env var the
   same code writes real masks (verified in-process through the full
   `StructuredOutputManager` path). Never consume lazy iterators in debug
   prints.

Fix (`vllm/v1/core/sched/scheduler.py`, `update_from_output`): a post-hoc
grammar reject now stops the request **gracefully** — `FINISHED_STOPPED`,
finish_reason "stop", partial output kept, warning log — instead of
`FINISHED_ERROR` → HTTP 500. Rejects are reachable in production (permissive
free-text grammar states, spec-decode mask timing), and losing the whole
response to an internal error helps no one. Existing test
`test_abort_request_when_structured_output_fsm_cannot_advance` renamed to
`test_grammar_reject_stops_request_with_partial_output` with updated
assertions (status/finish_reason); failure-before-fix shown above.

## HYPOTHESIS — clean-server reject mechanism under agent load

If the model sampled mask-excluded token 0 on the *clean* server (no debug
env), then a stale/all-ones bitmask row was applied to an active logit
position — candidate: spec-decode deferred-step mask timing
(`has_structured_output_spec_decode` path in `vllm/v1/engine/core.py`), where
the bitmask can be computed before draft tokens are known while the worker
has draft+bonus logits. Not reproduced locally (single-request steps align);
Fix B makes any such reject non-fatal regardless.

**GATE:** after the clean reboot, run the agent-style concurrent probe
matrix; grep for `Grammar rejected tokens` warnings.

VERDICT: OPEN

VERDICT: SHIPPED

### v9 clean-boot verification (2026-12-24, commit 654bfe9eba)

Clean boot (no debug env) + probe matrix (`/local/tmp/probe_matrix_v9.sh`):
text+tools+response_format 200; tool-call probe 200 with parsed
`tool_calls=[{...}]`; image+response_format (OOD test image) **200** (was a
deterministic 500 on the debug-contaminated boots); plain image 200; 8-way
parallel image+response_format **all 200**. Log shows 10 `Grammar rejected
tokens [0]` **warnings** — all on image requests — each now a graceful stop
(finish_reason "stop", partial output) instead of HTTP 500. Local state-walk
of the mistral chat grammars (plain/tools/tools+rf) finds **no state where
token 0 (`<unk>`) is mask-allowed**, and mask/accept agree on every token
tested — so the live `<unk>` sampling means the bitmask row applied to that
logit position was stale/missing (spec-decode deferred-step timing remains
the prime suspect; image requests reject ~1–2 steps in, text requests never
did). Also established: with `--tool-call-parser mistral` **every** request
gets a mistral-common lark grammar (plain requests included —
`tool_choice:"none"` + `response_format:{"type":"text"}` still yields
`start: body; body: think? content`), so all generation on this server runs
under llguidance. Output-quality consequence: OOD images get early graceful
stops with junk content; in-distribution images (agent's own) untested.
