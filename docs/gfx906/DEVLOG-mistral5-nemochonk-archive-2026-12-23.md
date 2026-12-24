# Archive — Mistral 5 / NemoChonk dev log, 2026-12-22/23 campaign sessions

Settled history moved out of
[`DEVLOG-mistral5-nemochonk.md`](DEVLOG-mistral5-nemochonk.md) on 2026-12-23
(archive pass 2) to bring the live log back toward its ~20-25 KB budget
(`docs/gfx906/AGENTS.md` merge-train rule 1). Nothing is deleted; grep across
`docs/gfx906/` still reaches every entry and every number. The live log keeps
the four most recent sections (custom-AR default-on, Gate-GEMM port, the
slice-to-real-tokens port, and the night-2 family-AR/protocol findings) plus
new entries; everything 2026-12-22 and the earlier 2026-12-23 campaign
sections lives here.

## 2026-12-21 (archived) — bring-up + first attribution round

Full text moved to
[`DEVLOG-mistral5-nemochonk-archive-2026-12-21.md`](DEVLOG-mistral5-nemochonk-archive-2026-12-21.md)
(2026-12-23 archive pass; the live log had grown to 184 KB vs the 20–25 KB
budget). Index of the archived sections, with verdicts as later corrected:

- **bring-up status** — SERVES coherently (boot fixes: the attention output
  was never written; the packed-layout weight loader). Still valid.
- **performance: attributing the decode step** — the deep-dive round (step
  timer, op inventory, dense-dispatch fixes, W4A8 kernel bench, ablation seams
  ported + tested). Its headline "GDP mixer is 40–46 ms" was a PIECEWISE
  host-dispatch artifact (corrected same day) and was fully refuted on
  2026-12-23 (device-span triangulation: the dodoid gap is GPU-side, inside
  the MoE family). The shipped sub-results (indexer-logits gate widening,
  dense-dispatch fixes, fp32-head dispatch fix, ablation seams) remain
  load-bearing.
- **measurement correction and the fused-kernel port** — timer methodology
  fix (`_ablate_measure.py` scrapes /metrics for true ms/step); the
  `gdp_mixer` delta was host dispatch.
- **FULL ablation round, paused** — MoE + wide_residual are the measured cost;
  the wide_residual delta was later shown to be a zero-input artifact.
- **small-M confirmed; ablation arms confounded** — the c=1 vs c=2 gap is
  small-M; tok/s under ablation is confounded by acceptance (hence: read
  ms/step only, never tok/s).
- **CONCURRENCY SCALING** — SHIPPED: c=4 / max_num_seqs=4 is the production
  shape; ms/step 47.3→22.9 as concurrency goes 1→4 (verify batch M fills the
  GPU); W4A8 behind `VLLM_GFX906_W4A8=1` measured ~0% at c=1 (noise).

## 2026-12-22 — Dodoid fork (project-906) built and benchmarked: their kernels are 1.3-1.9x faster than ours

**VERDICT:** `SHIPPED` — the comparison is done and the result is decisive.
**GATE:** 512-token generation tok/s at c=1/2/4, same client methodology both sides.

Built `DodoidOfficial/project-906` (ref `d906/main`, commit `61a8baa77a`,
upstream v0.32.0+1189) as a worktree at `/local/git/vllm-d906`, compiled with
our ROCm 7.14 + venv (`PYTORCH_ROCM_ARCH=gfx906`, MAX_JOBS=6, ~15 min, rc=0).
Runs via `PYTHONPATH=/local/git/vllm-d906` + our venv python — their
`torch==2.13.0` pin matches our `2.13.0+gfx906.*`, transformers 5.18.0 is in
their `>=5.16.1,<5.20.0` range.

### Four code fixes were needed to boot their fork on our stack

Each fix ports a guard our fork already has (their v0.32.0 base predates them):

1. **`rocm.py` `is_fully_connected`**: amdsmi returns 0 processor handles on
   TheRock/ROCm 7.14 after torch import. Their code indexed the empty list
   directly → `IndexError` at worker init. Added the same
   `len(all_handles) <= max(ids)` guard our fork has; returns False (falls
   back to RCCL) instead of crashing.
2. **`sp_residual.py`**: `_active_sp.get()` (a `ContextVar.get()`) is
   untraceable by Dynamo. Our fork guards it with `_active_sp_depth` (a plain
   int global): `_active_sp.get() if _active_sp_depth else None`. Ported the
   guard + the depth increment/decrement in `active()`.
3. **`mtp.py`**: when `has_shortcut`, the residual is consumed by the latent
   shortcut AFTER `post_attention_layernorm`. Their code called the norm
   (which uses `fused_add_rms_norm.maybe_inplace`, donating the residual) →
   inductor's `inplace_functionalization` pass raised "input used again after
   maybe_inplace node." Our fork calls `ir.ops.fused_add_rms_norm` (default
   overload, non-donating) directly in this case. Ported.
4. **`gdp.py` `_register_jit_warmup`**: their `gdp.py` passes
   `groups_per_row=` to `LayerNormFwdKernel.register_warmup`, but their
   vendored `layernorm_guard.py` is older than that API → `TypeError`. Removed
   the unsupported kwarg (warmup key coverage only, not correctness).

### The "wedge" is memory thrashing, not a deadlock

Their fork consistently logged `No available shared memory broadcast block
found in 60 seconds` during boot with MTP enabled. Root cause: **4 TP workers
× ~5 GB RSS = 20 GB on a 15 GB RAM box**. The MTP drafter adds per-worker
memory (own embedding table + decoder layer + lm_head), pushing past the RAM
limit. The system swap-thrashes (6/7 GB swap used, I/O pressure 20%, workers
in `D` state at 227% CPU with 0% GPU), the boot takes so long that the
engine-core SHM broadcast times out.

This is the "host-RAM headroom precondition" from `docs/gfx906/README.md`
("Run this box: the anti-wedge env knobs"), not a code defect. Mitigations
that worked:
- `NCCL_P2P_DISABLE=1` + `GPU_PINNED_MIN_XFER_SIZE=4194304` (anti-wedge knobs)
- Drop caches before boot (`sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`)
- Kill `VLLM::EngineCore` zombies between attempts (they hold VRAM/RAM)
- For MTP k=2: reduced memory config (gmu 0.85, max-len 4096, capture [4,8])

### P2P fails at the hardware level on this box

Investigated per user request. Topology: i7-6850K (Broadwell-E HEDT) on
X99/C610, 4x MI50 each behind 2 PCIe switches (AMD 14a0+14a1), spread across
3 root ports (00:01.0, 00:02.0, 00:03.0+03.2 bifurcated).

- **ACS is NOT the problem**: the custom `6.8.12-acso` kernel has the ACS
  override active — all root-port ACS control bits read disabled. IOMMU is
  passthrough (`iommu=pt`).
- **REBAR is already at 32 GB** on all 4 cards (BAR0 current size = 32 GB).
- **`rocminfo` shows every GPU's VRAM pool as `Accessible by all: FALSE`** —
  no cross-GPU P2P DMA at the HSA level.
- **Root cause**: the X99 root complex does not route P2P DMA between devices
  on different root ports at the hardware level. Consumer HEDT chipsets lack
  the routing fabric server chipsets have. The HSA runtime's P2P-IPC handshake
  (`Runtime::IPCClientImport` + socket `poll()`) fails and threads spin
  forever — the "CPU stuck-threads" in their `cpu-stuck-threads.md`.
- **`NCCL_P2P_DISABLE=1` is necessary** on this box: without it the boot
  wedges during worker init (before compilation). The A/B the user requested
  is moot — there is no "without" performance to measure.
- **VBIOS lead (uninvestigated)**: our VBIOS is `113-D1640200-043`; the
  `RECON-joe2gaan-localaiservers.md` doc records another host with working
  P2P on custom VBIOS `113-D1631700-111`. Flashing VBIOS is risky and was not
  attempted.

### Performance: their kernels are 1.3-1.9x faster than ours

512-token generations, `NCCL_P2P_DISABLE=1`, `GPU_PINNED_MIN_XFER_SIZE=4194304`,
TP=4, same client methodology both sides:

| config | c=1 | c=2 | c=4 |
|---|---|---|---|
| **Dodoid: compile+capture, NO MTP** | **57.0** | **99.5** | **155.9** |
| **Dodoid: MTP k=1** | **82.2** | **110.9** | **140.8** |
| Dodoid: MTP k=2 (reduced mem) | 82.5 | 104.9 | 45.7* |
| **Our fork: MTP k=3 + W4A8 + fp16** | 42.7 | 66.3 | 91-94 |

`*` c=4 k=2 unreliable — memory thrashing during measurement.

**Speedup vs our fork:** no-MTP 1.34x/1.50x/1.66x (c=1/2/4); MTP k=1
**1.92x/1.67x/1.47x**. Their no-MTP c=1 (57.0) already exceeds our best c=1
(42.7 with MTP k=3+W4A8+fp16 head). Their MTP k=1 c=1 (82.2) exceeds their
own published 73-81 tok/s TP4 target.

**MTP k=1 is the sweet spot, k=2 adds nothing.** k=1 gives 1.44x over no-MTP
at c=1 (82.2 vs 57.0) but hurts at c=4 (140.8 vs 155.9) — the classic
spec-decode tradeoff: helps when latency-bound, hurts when throughput-bound.
k=2 matches k=1 at c=1 (82.5 vs 82.2) — the extra draft pass overhead cancels
any acceptance gain. Our fork found k=3 optimal; their drafter has different
acceptance characteristics.

### What this means for our fork

Their base kernels + compilation are 1.3-1.7x more efficient than ours at
identical config (no-MTP comparison isolates kernels from spec decode). The
gap is NOT primarily about MTP, W4A8, or the fp16 head — it is in the
foundational kernel/compile layer. Candidate sources to investigate (not yet
isolated): their `dense_gemv_m4_gfx906` split-K single-pass default, their
fused `gdp_decode_prep`/`gdp_gates` Triton kernels, their MXFP4 MoE kernel
version, or their compilation config. Porting their kernel improvements to our
fork is the highest-value next step.

### Kernel port results (2026-12-22, same session)

**VERDICT:** `SHIPPED` — two ports landed, both measured end-to-end.
**GATE:** 512-token generation tok/s, median of 3-5 runs, same client.

The kernel diff between the forks revealed the gap is mostly **defaults, not
new kernels**: their extra HIP kernels (`fp16_gemm_skinny`, `mla_multitoken`,
`moe_m9_full`, `sparse_mqa_fp8`, `w4a8_moe_prefill`) are not referenced in the
Mistral model code. The MoE and W4A8 kernels are byte-identical (already
ported). The actionable differences:

**Port 1 — `dense_gemv_m4_gfx906` single-pass split-K default** (commit
`92676664bd`). Their C++ dispatch defaults to single-pass (grid.y=1,
shards_per_block=ksplit, no out.zero_()); ours defaulted to CAS tiling. The
kernel code was already identical — only the default lambda changed.
`VLLM_GFX906_GEMV_M4_SPLITK=1` restores CAS. Their kernel-level measurements
showed 0-31% on decode shapes; end-to-end the improvement compounds across
all dense GEMM calls per step:

| concurrency | before (CAS) | after (single-pass) | delta |
|---|---|---|---|
| c=1 | 42.7 | **~64.5** (median of 5) | **+51%** |
| c=2 | 66.3 | **~74.0** (median of 4) | +12% |
| c=4 | 91-94 | ~83 (median of 5) | within noise* |

\* c=4 uses the M=16 W4 skinny path, not the changed M=2-4 path.

**Port 2 — `dense_gemv_f32_m_gfx906` FP32-output GEMV** (commit `23858b3dbc`).
New kernel + launcher (~160 lines) + op registration + Python dispatch in
`LogitsProcessor._apply_head`. Enables the checkpoint's recommended fp32
lm_head without the 4.4x `torch.mm(out_dtype=float32)` penalty:

| head config | c=1 tok/s | vs old fp32 |
|---|---|---|
| fp32 + torch.mm (old) | 39.4 | — |
| **fp32 + f32 kernel (new)** | **~55.9** (median of 3) | **+42%** |
| fp16 + GEMV single-pass | ~64.5 | +64% vs old fp32 |

QA probes pass under fp32+f32 kernel (Tokyo/Four/Blue correct). The f32
kernel saves ~1.84 ms/head-call × 4 calls/step (k=3) ≈ 7.4 ms/step, matching
the observed 25.4→17.9 ms/step almost exactly — confirming the kernel is
active and providing the expected speedup.

**Remaining port candidates** (not yet done): partial K-shard masking (K=768,
K=384 run natively instead of padding/triton fallback — their comment: 26.0 us
triton vs 10-11 us GEMV on 3072x768); `fp16_gemm_skinny_gfx906` evaluation
against our lm_head path; `gate_linear.py` fp32 router dispatch.

## 2026-12-22 (follow-up) — NCCL_P2P_DISABLE A/B on our fork: flag is faster at RCCL level, neutral end-to-end

**VERDICT:** `SHIPPED` — enable `NCCL_P2P_DISABLE=1` by default on this box.
**GATE:** RCCL direct microbenchmark + 512-token serving A/B, same client.

The user asked whether `NCCL_P2P_DISABLE=1` (the anti-wedge knob from
`docs/gfx906/README.md`) costs performance on our fork, since our custom AR
bypasses RCCL for the hot path. A/B result:

**RCCL direct microbenchmark** (launch-regime evidence): the flag is **20-83%
FASTER** across message sizes. P2P is broken at the hardware level on this box
(X99 root complex does not route P2P DMA across root ports — see the dodoid
comparison entry above), so the "P2P" transport was actually falling back to a
broken path with retries. `NCCL_P2P_DISABLE=1` forces the SHM bounce transport
directly, avoiding the broken path entirely.

**End-to-end serving** (512-token generations, the gate): negligible difference
(~63.6 tok/s without vs ~67.6 with, within run-to-run noise). Our custom AR
(non-NCCL group) handles the hot path, so RCCL only runs for fallback
collectives where the difference doesn't move the needle.

**Recommendation:** keep `NCCL_P2P_DISABLE=1` set. It helps the NCCL fallback
path (20-83% faster there), doesn't hurt the custom AR hot path, and prevents
the HSA P2P-IPC handshake wedge during worker init.

## 2026-12-22 (late) — Port 3: partial K-shard masking — K=768/K=384 now run natively on GEMV

**VERDICT:** `SHIPPED` — committed `a0ac8df4eb`. K=384 clearly wins (was triton
fallback); K=768 roughly neutral vs the old zero-padding (both ~25% waste, but
native avoids the padding memory and per-call activation pad).
**GATE:** 512-token generations, single consistent prompt repeated (eliminates
prompt-length variance), median of 3 runs, fp32 head (model-card recommendation).

Ported the dodoid fork's partial K-shard masking. Three kernel variants
(`dense_gemv_m_kernel` M=1-3, `_rt` M=4, `_m16` M=5-16) now mask lanes past K
in the partial last shard (`inb = k0 + t*8 < K`); the launcher drops
`TORCH_CHECK(K % kchunk == 0)` and uses ceiling division for ksplit. The
Python dispatch accepts any K % 8 == 0, and `_gemv_m4_kchunk` picks the
smallest kchunk >= K for non-divisor K (ksplit=1: one block with masked lanes
beats ksplit=2 with a single wavefront on gfx906).

The K=768 zero-padding in `amd/moe.py` (weight pad at load + activation pad
per call) is removed — no longer needed.

**Confirmed in boot log:**
- `dense_gemv_m4_gfx906(m=3072,k=768,kchunk=1024)` — routed up-proj, was
  zero-padded to K=1024 before
- `dense_gemv_m4_gfx906(m=3072,k=384,kchunk=512)` — GDP o_proj, was falling
  to `triton_matmul` (26.0 us vs 10-11 us GEMV per dodoid's measurement)

**End-to-end (512 tokens, consistent prompt, median of 3):**

| config | c=1 | c=2 | c=4 |
|---|---|---|---|
| fp16 head + ports 1+3 | 41.1 | 66.4 | 99.0 |
| **fp32 head + ports 1+2+3** | **40.2** | **61.8** | **93.3** |

fp32 head costs ~2-7% vs fp16 head — expected: fp32 logits are 2x the bytes
(256 KB vs 128 KB per token at vocab 65536). The user prefers fp32 head per
the model card; the quality benefit justifies the small perf cost.

**Benchmark methodology note:** the earlier measure script used different
prompts per concurrency level, causing high variance (sequences finished at
292-506 tokens instead of 512). Replaced with a single consistent prompt
repeated — all sequences now generate exactly 512 tokens, eliminating the
variance. All future measurements use this methodology.

## 2026-12-22 (evening) — GDP mixer investigation: decay/beta projection runs eager in our fork, graph-captured in dodoid

**VERDICT:** `OPEN` — identified a structural difference in the GDP attention path;
port not yet attempted. **GATE:** ms/step A/B with `VLLM_GFX906_STEP_TIMER=1`,
`VLLM_GFX906_ABLATE=gdp_mixer` vs production, same boot config.

### What was investigated

Comparing our `mistral5/amd/gdp.py` against dodoid's
`mistral_large5/nvidia/gdp.py` to find why their no-MTP c=1 (57.0 tok/s, old
methodology) exceeds our best c=1. Ruled out as differentiators:

- **Recurrent Triton kernel**: `gdn.py` is byte-identical between forks (0 diff
  lines). Both call the same upstream `fused_recurrent_gated_delta_rule`.
- **`@eager_break_during_capture` on the GDP op**: both forks have it.
- **`_use_fused_decode_prep`**: both return False under PIECEWISE mode (our
  production config is `FULL_AND_PIECEWISE`).
- **`fp16_gemm_skinny_gfx906`**: exists in dodoid, not in our fork, but the
  lm_head shape (m=16384/rank at TP=4, k=3072) does not qualify for their
  dispatch at decode (needs m>=32768 for n=2..7, or k>=16384). Not actionable
  for NemoChonk.

### The structural difference: decay/beta projection placement

**Dodoid** separates the decay/beta projection into its own custom op
`mistral_large5_gdp_decay_beta` (NOT `@eager_break_during_capture`), which runs
**inside the compiled graph**. The eager-break op
`mistral_large5_gdp_attention` receives pre-computed `decay, beta` as arguments
and only runs the recurrent/conv work eagerly. Their `_decay_beta` method does
not read attention metadata, so it is graph-capture-safe.

**Ours** computes `self.w_decay_beta(hidden_states)` inside `_forward_core`,
which is called from the `@eager_break_during_capture`-decorated
`mistral5_amd_gdp_attention` op. The projection runs **eagerly**, outside the
CUDA graph — paying dispatch overhead and missing graph optimizations on every
decode step.

### Port plan (not yet implemented)

1. Add `_decay_beta` method to `MistralGDPAttention` (wraps `self.w_decay_beta`)
2. Add `mistral5_amd_gdp_decay_beta` custom op (NOT eager-break) with fake_impl
   for torch.compile
3. Modify `mistral5_amd_gdp_attention` to take `decay, beta` as additional args
4. Modify `_forward_core` to accept pre-computed `decay, beta` instead of
   computing `gate_logits` internally
5. Update `forward` to call the decay_beta op first (in-graph), split into
   decay/beta, then pass to the eager-break attention op

### Other notes

- Dodoid's model implementation is significantly larger: gdp.py 2.6x,
  sparse_mqa_triton.py 3.6x, mxfp4_routed_experts.py 3.9x ours. They use
  `MistralLarge5ForConditionalGeneration`; we use
  `Mistral5ForConditionalGeneration` — fundamentally different model code.
- The ablation system (`vllm/gfx906_ablate.py`) parses its mask at import time:
  one boot per arm (~10 min each). Read ms/step
  (`VLLM_GFX906_STEP_TIMER=1`), never tok/s — ablating changes logits, hence
  accept length, hence t/s confounds the measurement.
- ROADMAP D906-7 remains OPEN: how much of the GDP mixer's ~40-46 ms
  PIECEWISE-step cost survives under FULL cudagraph mode is still unknown.

## 2026-12-22 (night) — MTP k=1 beats k=3 by +17-23% at c=2/c=4; step timer shows TP rank imbalance

**VERDICT:** `SHIPPED` — switch production to MTP k=1 (boot config change only).
**GATE:** 512-token generations, single consistent prompt, median of 3 runs,
fp32 head, `FULL_AND_PIECEWISE`, same client methodology.

### MTP k=1 vs k=3 (fp32 head, all kernel ports active)

| config | c=1 | c=2 | c=4 |
|---|---|---|---|
| MTP k=3 (previous default) | 40.2 | 61.8 | 93.3 |
| **MTP k=1** | **40.9** | **72.5** | **114.7** |
| delta | +2% | **+17%** | **+23%** |

k=1 matches k=3 at c=1 (latency-bound, draft overhead amortized) but wins
clearly at c=2 and c=4 (throughput-bound, fewer draft passes = more verify
width per step). This mirrors the dodoid fork's finding that k=1 is their
sweet spot. **Action: change the production boot config from
`num_speculative_tokens: 3` to `1`.**

### Step timer data (first measurement, `VLLM_GFX906_STEP_TIMER=1`)

Per-rank ms/step at c=4, MTP k=1 (2650-2850 steps sampled):

| rank | wall ms/step | prep_inputs | attn_metadata | gen_draft | unaccounted |
|---|---|---|---|---|---|
| TP0 | 9.9-13.7 | 0.06-0.08 | 3.3-4.7 | 0.4-0.7 | 6.0-8.2 |
| TP1 | 7.0-7.4 | 0.06-0.10 | 2.0-2.2 | 0.3-0.4 | 4.5-4.8 |
| TP2 | 8.2-12.4 | 0.06 | 2.5-4.4 | 0.4-0.5 | 5.3-7.5 |
| TP3 | 6.9-8.0 | 0.06-0.07 | 2.0-2.4 | 0.4 | 4.5-5.2 |

**TP0 and TP2 are consistently ~1.5-2x slower than TP1 and TP3.** The step
time is set by the slowest rank (all-reduce synchronization), so this
imbalance directly costs throughput. Candidate causes: PCI topology
(TP0/TP2 on root ports with slower SHM bounce paths), asymmetric attention
metadata CPU work, or lm_head placement. Not yet investigated.

**`unaccounted` (model forward) is 65-75% of wall time** — this is where the
GDP mixer, MoE, and attention kernels run. `attn_metadata` (CPU-side) is
2.0-4.7 ms and also significant. `prep_inputs` and `gen_draft` are negligible.

### TP imbalance investigation (follow-up to step timer entry)

Ruled out as causes of the TP0/TP2 vs TP1/TP3 wall-time imbalance:

- **GPU clocks under load**: all four boost identically (fclk=1278, mclk=1000,
  sclk=1800, socclk=971 MHz). The earlier reading showing GPUs 0-2 at idle
  clocks was taken between benchmark runs — not representative.
- **PCIe link width/speed**: all four negotiate x16 at 16.0 GT/s (sysfs
  `current_link_width`). rocm-smi's x8 reading is the ASPM idle state, not the
  loaded state.
- **NUMA**: single NUMA node (12 CPUs, all on node 0).

The imbalance remains unexplained. The step timer measures wall time
independently per rank; in a collective-synchronized system the per-step wall
time should be identical across ranks. Either the timer's measurement
boundaries are misaligned across ranks, or there is genuine asymmetric work
(attention metadata CPU preparation varies 2.0-4.7 ms across ranks). Not
actionable without deeper instrumentation.

## 2026-12-22 (late night) — GDP decay/beta separation port: performance-neutral; step-timer methodology constraints documented

**VERDICT:** `SHIPPED` (architectural cleanliness) / `NEUTRAL` (performance).
Committed `fdc3c02ad0`. **GATE:** 512-token generations, single consistent
prompt, median of 3 runs, MTP k=1, fp32 head.

### The port

Separated the `w_decay_beta` projection from the `@eager_break_during_capture`
region into its own graph-captured custom op `mistral5_amd_gdp_decay_beta`,
matching the dodoid fork's `mistral_large5_gdp_decay_beta` design. The
eager-break op `mistral5_amd_gdp_attention` now receives pre-computed
`gate_logits` and only runs the recurrent/conv work. QA probes pass
(2+2=4, capital=Paris, sky=blue).

### Result: performance-neutral within noise

| config | c=1 | c=2 | c=4 |
|---|---|---|---|
| Before GDP port (MTP k=1) | 40.9 | 72.5 | 114.7 |
| **After GDP port (MTP k=1)** | **38.1** | **74.3** | **116.9** |
| delta | -7%* | +2% | +2% |

\* within noise. The `w_decay_beta` projection is a skinny GEMM on [1-4
tokens, 3072] at decode — too small for the eager-vs-graph dispatch difference
to matter against the ~7-12 ms step time.

### Critical methodology finding: boot-to-boot drift floor ~4.8 ms

From `DEVLOG-step-timer.md`: two identical-code baseline boots measured 53.89
and 58.70 ms/step — a **~4.8 ms drift floor**. One boot per arm cannot resolve
anything smaller. Arms must be **interleaved** (A/B/A), not sequential.

Additional constraints from the same doc:
- Under `cudagraph_mode=FULL`, the step timer's `wall` is host dispatch only
  (`unaccounted` goes negative) — use PIECEWISE for arm deltas.
- Client-observed tok/s (our benchmark methodology) is more reliable than the
  step timer for end-to-end comparisons, but still subject to boot drift.

**Implication:** the GDP port's effect (if any) is smaller than the drift
floor and cannot be resolved with single-boot measurements. Future optimization
A/Bs need either interleaved methodology or effects larger than ~5 ms/step.

### Current best config (all ports + MTP k=1 + fp32 head)

| concurrency | tok/s (median of 3) |
|---|---|
| c=1 | ~38-41 |
| c=2 | ~72-74 |
| c=4 | ~112-119 |

Starting point (before any ports, old methodology): c=1=42.7, c=2=66.3,
c=4=91-94. The c=4 improvement is ~+25% (114.7 vs 91-94, though methodologies
differ). The c=1 number is not directly comparable due to the methodology
change (old: variable-length prompts; new: consistent 512-token prompt).

## 2026-12-23 — CPU bottleneck identified: 6 cores oversubscribed by TP=4; custom AR neutral at TP=4

**VERDICT:** `SUPERSEDED` (2026-12-23, device-span entry at tail) — CPU upgrade recommended. Custom AR `NEUTRAL` at TP=4.
**GATE:** per-core CPU load (mpstat), per-process CPU (ps), step timer
per-rank breakdown, 512-token tok/s A/B.
> SUPERSEDED: worker host wall (6.9-12.9 ms) is far below device span
> (~50 ms) — the CPU does not pace the step; the GPU does.

### CPU is the bottleneck

The i7-6850K has 6 cores / 12 threads. During inference:

- **Each TP worker uses ~240% CPU** (2.4 cores) — 4 workers = ~9.6 cores
  demanded on a 6-core system. Heavily oversubscribed.
- **Per-core load (mpstat)**: 8 of 12 threads at ~100% (CPUs 0,1,4,5,6,8,9,11),
  4 mostly idle (CPUs 2,3,7,10). The scheduler cannot distribute 9.6 cores of
  demand across 6 physical cores evenly.
- **TP0 is consistently the slowest rank**: its CPU-side `attn_metadata`
  preparation takes 4.1 ms vs 2.1-2.5 ms for TP2/TP3. This is a CPU
  scheduling artifact — TP0's threads get less core time, so its host-side
  work takes longer wall-clock. The step time is set by the slowest rank
  (all-reduce synchronization), so this directly costs throughput.

This validates the user's hypothesis: **a CPU with more cores would reduce
the oversubscription and potentially fix the TP rank imbalance.** The incoming
RAM upgrade will also help (reduces swapping during weight load).

### Custom AR (VLLM_GFX906_CUSTOM_AR=1) at TP=4: performance-neutral

First TP=4 measurement of the custom all-reduce (ROADMAP D906-2 had only
TP=2 data: 1.118x on dense 27B AWQ). Result on NemoChonk TP=4:

| config | c=1 | c=2 | c=4 |
|---|---|---|---|
| PYNCCL only (baseline) | 38.1 | 74.3 | 116.9 |
| **Custom AR (2stage_pull_fused)** | **41.2** | **76.7** | **111.7** |
| delta | +8%* | +3%* | -4%* |

\* all within noise. The custom AR's GPU-side benefits are offset by its
CPU coordination overhead on this CPU-oversubscribed system. The TP=2 dense
27B win (1.118x) does not transfer to TP=4 MoE on a 6-core box. **Default
stays OFF** (PYNCCL only) until a CPU upgrade allows a fair test.

### Step timer with custom AR (TP imbalance persists)

| rank | wall ms/step | attn_metadata |
|---|---|---|
| TP0 | 11.0-12.3 | **4.1** |
| TP1 | 9.4-10.3 | 3.0-3.8 |
| TP2 | 6.8-8.2 | 2.1-2.5 |
| TP3 | 6.7-9.1 | 2.1-3.2 |

TP0's `attn_metadata` is consistently ~2x TP2's — the CPU scheduling
imbalance is independent of the all-reduce backend.

## 2026-12-23 — Dodoid fork port candidate survey: remaining candidates exhausted

**VERDICT:** `OPEN` — one remaining candidate (fused wide residual); most paths
evaluated and rejected. **GATE:** n/a (survey, not a measurement).

### Evaluated and rejected

| Candidate | Verdict | Reason |
|---|---|---|
| `fp16_gemm_skinny_gfx906` | REJECTED | lm_head shape (m=16384/rank, k=3072) doesn't meet dispatch thresholds at decode (needs m>=32768 for n=2..7, or k>=16384) |
| `sparse_mqa_fp8_gfx906` (HIP) | REJECTED | ROADMAP: ours is already faster per layer; both forks use Triton for Mistral anyway |
| `mla_multitoken_gfx906` | REJECTED | Not referenced in dodoid's Mistral model code |
| `moe_m9_full_gfx906` | REJECTED | Not referenced in dodoid's Mistral model code |
| `w4a8_moe_prefill_gfx906` | REJECTED | Not referenced in dodoid's Mistral model code |
| Cake path (`gated_delta_net_decode_fp32_state`) | REJECTED | Requires `current_platform.is_cuda()` — NVIDIA-only FlashInfer kernel, not available on ROCm/gfx906 |
| Custom AR at TP=4 | NEUTRAL | CPU coordination overhead offsets GPU gains on 6-core oversubscribed system |
| GDP decode prep extra kernels | NOT ACTIONABLE | Fused path disabled under PIECEWISE (our production mode) |
| `sp_residual.py` differences | NOT APPLICABLE | NVIDIA path only; AMD path uses `wide_residual.py` |
| `mxfp4_routed_experts.py` differences | NOT APPLICABLE | MMA scales, Hopper optimizations — NVIDIA-specific |

### Remaining candidate: fused wide residual write+read+norm

Dodoid's `wide_residual.py` (590 lines vs our 289) has
`_fused_wide_write_read_rms_norm` — a single kernel that fuses the wide
residual write from layer N with the read+RMSNorm from layer N+1. Our
implementation uses separate `_wide_write_kernel` and
`_wide_read_rms_norm_kernel` launches.

Potential saving: ~1 kernel launch per layer per step × 72 layers ≈ 72 fewer
launches/step. At ~5-10us/launch ≈ 0.4-0.7 ms/step (~5% of a 7-12 ms step).
Requires understanding the cross-layer execution flow to implement correctly.

### Root cause of remaining gap vs dodoid

The dodoid fork uses `MistralLarge5ForConditionalGeneration` — a fundamentally
different model implementation from our `Mistral5ForConditionalGeneration`.
Their model code is 2-4x larger (gdp.py 2.6x, sparse_mqa_triton.py 3.6x,
mxfp4_routed_experts.py 3.9x) with more sophisticated optimizations throughout.
The gap is not in individual kernels but in the aggregate of many small
optimizations across the entire model forward pass. Closing it would require
porting large portions of their model code, not individual kernels.

### Hardware constraint

The 6-core i7-6850K is oversubscribed by TP=4 (each worker needs ~2.4 cores,
4 workers = ~9.6 cores demanded). This causes the TP rank imbalance (TP0
consistently ~1.5-2x slower) and limits the effectiveness of CPU-coordinated
optimizations like custom AR. A CPU upgrade is the highest-leverage next step.

## 2026-12-23 — Beyond mistral5: host timer + gfx906_fence diagnostic tools worth porting

**VERDICT:** `OPEN` — two high-value port candidates identified outside the
mistral5 model code. **GATE:** n/a (survey).

### Everything else is already a superset

Outside the mistral5 model code, our fork is already ahead of dodoid in
nearly every area:

| Area | Dodoid | Ours | Status |
|---|---|---|---|
| csrc files | 184 | 286 | We have more |
| `utils.py` | 1231 lines | 1560 lines | Superset, no missing functions |
| Custom ops | 189 | 145+17 | Theirs are CPU-only/PP/XPU; ours has 17 they lack |
| Skills | 14 | 19 | Superset |
| docs/gfx906/ | ~150 files | ~155 files | Superset |
| `custom_all_reduce.cuh` | 919 lines | 919 lines | Already ported (attribution header only diff) |
| `rocm.py` | 1858 lines | 1994 lines | Version differences (v0.32 vs v0.36 base) |
| `compilation.py` | 1587 lines | 1749 lines | Same gfx906 spec-decode config |

Dodoid-only csrc files (`marlin_int4_fp8_preprocess`, `pp_handoff`,
`selective_scan_fwd`, `topk_softplus_sqrt_kernels`, `skinny_gemms_int4`) are
all either CPU-only, pipeline-parallel, XPU-only, or unreferenced in Python.

### Port candidate 1: `VLLM_GFX906_HOST_TIMER` (402-line module)

`dodoid/vllm/gfx906_host_timer.py` — EngineCore host-region timer that
profiles schedule, exec_submit, wait_model, update_from_output, etc. Created
specifically to diagnose a ~7ms host gap on the speculative path that no
existing instrument could attribute. Features:
- Per-region `time.perf_counter()` around named engine-loop regions
- Anomaly detection: over_attribution, outside_step, open_at_close, nested
- Coverage reporting: "attributed X of Y ms (Z%)"
- Self-pricing: median cost of an empty region printed with results
- Refuses to print aggregates below `VLLM_GFX906_HOST_TIMER_MIN` samples

**Directly relevant to our CPU bottleneck finding** — would show exactly
where the ~2.4 cores/worker of CPU time goes in the engine loop.

Requires: the module + integration in `vllm/v1/engine/core.py` (~15 lines).

### Port candidate 2: `tools/gfx906_fence/` (28 diagnostic tools)

Standalone tools that need no vLLM code changes. Highest-value:

- **`hip_trace.c`** (1043 lines) — LD_PRELOAD shim interposing HIP entry
  points (launch, graph_launch, sync, memcpy, memset, event). Reports counts,
  means, maxima, percentiles. **Works without rocprofiler-sdk** (which
  collects zero records on this box). Kernel-name census mode via dladdr.
  Their comment reveals: **"555,724 eager launches per rank (~1,111 per
  decode step) inside a step that cudagraph stats insist is FULL-graphed"** —
  exactly the kind of host-side launch overhead that would explain our CPU
  bottleneck on a 6-core box.
- `capture_probe.py` — boot to graph capture without loading weights
- `hang_snapshot.py` — catch TP worker freezes in the act
- `pcie_bw_sampler.py` — per-GPU PCIe byte counters from amdgpu sysfs
- `decode_byte_model.py` — decode step byte attribution per module
- `unbilled_bill.py` — price unbilled graph node population by name
- `ceilings.py` — byte-and-cycle performance ceilings
- Test gates: `test_hip_trace.py`, `test_graph_inventory.sh`,
  `test_seg_timer.sh`, `run_gates.sh`

### Deployment topology difference

Dodoid serves Mistral Large 5 with **TP=4 × PP=2 on 8 GPUs** (pipeline
partition `22,18`), MTP k=2, max-model-len 1048576. We use TP=4 on 4 GPUs,
MTP k=1, max-model-len 8192. Their topology spreads CPU load across 8
processes instead of 4 — relevant context for our CPU bottleneck finding.

## 2026-12-22 — Diagnostic boot: host timer + hip_trace on NemoChonk

**VERDICT:** `OPEN` — diagnostics captured; `step_with_batch_queue` sub-region
instrumentation added but not yet measured. **GATE:** serving A/B at c=4,
TP=4, MTP k=1, fp32 head, FULL_AND_PIECEWISE.

### What was done

Ported and validated two diagnostic tools from dodoid, then ran a full
diagnostic boot with all instruments enabled simultaneously:

1. **`tools/gfx906_fence/`** — LD_PRELOAD HIP interposition shim. Required
   three fixes for ROCm 7.14: explicit `dlopen` of libamdhip64 (pytorch
   dlopens with RTLD_LOCAL so `RTLD_NEXT` returns NULL), `hipLaunchKernelExC`
   moved to correct version node (hip_6.5), include path `/opt/rocm/include`.
   Test gate passes: eager (62), census (22), graph replays (25+10) all captured.
2. **`vllm/gfx906_host_timer.py`** — EngineCore host-region timer, integrated
   into `core.py`. Region wrappers added to both `step()` and
   `step_with_batch_queue()`.
3. **Env vars registered** in `envs.py`: `VLLM_GFX906_HOST_TIMER`,
   `VLLM_GFX906_HOST_TIMER_EVERY`, `VLLM_GFX906_STEP_TIMER`,
   `VLLM_GFX906_STEP_TIMER_EVERY`.

Boot config: TP=4, MTP k=1, fp32 head, FULL_AND_PIECEWISE, c=4 benchmark.
Log: `/local/tmp/our_diag.log`. Hip trace: `/tmp/hip_serve.txt` (34K lines).

### Finding 1: `step_with_batch_queue` is the active path — `step()` wrappers were dead

The newer vLLM always creates a batch queue, so `self.step_fn` is
`step_with_batch_queue`, not `step`. The region wrappers originally added to
`step()` never fired. Host timer confirmed: `step_fn=step_with_batch_queue`.

Sub-region wrappers added to `step_with_batch_queue()` covering: `schedule`,
`exec_submit`, `grammar_bitmask`, `sample_tokens_submit`, `wait_model`,
`aborts`, `update_from_output`, `attach_details`, `deferred_step`.

### Finding 2: EngineCore host step time is 48-51ms and growing

Host timer (EngineCore process, every 50 steps):

| steps | step total med | step_fn med | output_enqueue | post_step |
|-------|---------------|-------------|----------------|-----------|
| 150   | 48.841 ms     | 48.794 ms   | 0.017 ms       | 0.001 ms  |
| 200   | 49.477 ms     | 49.335 ms   | 0.017 ms       | 0.001 ms  |
| 250   | 50.229 ms     | 50.003 ms   | 0.017 ms       | 0.001 ms  |
| 300   | 51.083 ms     | 50.983 ms   | 0.016 ms       | 0.001 ms  |

`step_fn` (the `step_with_batch_queue` call) is **99.5-99.9%** of step time.
The step time **grows ~2.3ms per 100 steps** — suggests accumulation or
memory pressure. Worker GPU time is only 7-12ms (step timer), so the EngineCore
host sees 4-6x the worker GPU time. This gap is the prime suspect for the
CPU bottleneck.

### Finding 3: hip_trace — 847K eager launches vs 692 graph launches per worker

Final per-worker totals (all 4 workers nearly identical):

| metric | value | notes |
|--------|-------|-------|
| launch | 847,634-847,744 | eager kernel launches (cumulative) |
| graph_launch | 692 | graph replays |
| sync | 588 | p50=3.5-3.8us, **p99=35-108ms**, **max=3.3s** |
| memcpy | 12,036-12,097 | p50=5.3us |
| memset | 104 | |
| event | 2,236 | p50=2.5us |

Eager-to-graph ratio ~1,225:1. Most eager launches are from model load +
graph capture + warmup, but the delta during serving still shows ~300-360
eager launches/sec/worker alongside ~17-22 graph launches/sec/worker.

The **sync p99 of 35-108ms** and **max of 3.3 seconds** are pathological.
These are almost certainly from model loading / graph capture (one-time), but
the p99 during serving needs investigation.

### Finding 4: CPU oversubscription confirmed at 220% per worker

`ps` during serving shows all 4 TP workers at **~220% CPU each** = ~8.8 cores
demanded on a 6-core/12-thread i7-6850K. This matches the earlier finding of
~2.4 cores/worker. The CPU upgrade is the highest-leverage next step.

Step timer per-worker wall times (this boot):
- TP0: 9.1-10.4ms, attn_metadata 3.4-3.8ms
- TP1: 10.6ms, attn_metadata 3.3-3.4ms
- TP2: 6.8-7.4ms, attn_metadata 2.0-2.7ms (fastest)
- TP3: 11.2-11.6ms, attn_metadata 4.1-5.2ms (slowest this boot)

Rank imbalance varies per boot — confirms CPU scheduling artifact, not hardware.

### Finding 5: Benchmark unaffected by diagnostics

c=4 = **116.1 tok/s** — consistent with baseline ~112-119 tok/s. The
diagnostic instruments (host timer, step timer, hip_trace LD_PRELOAD) do not
measurably impact serving throughput.

### Next steps

1. Reboot with the new `step_with_batch_queue` sub-region wrappers to get
   the schedule/exec_submit/wait_model/update_from_output breakdown of the
   48-51ms EngineCore host step time.
2. Investigate the growing step time trend (48.8 → 51.1ms over 300 steps).
3. Run hip_trace with `GFX906_HIP_TRACE_CENSUS=1` for kernel-name census.
4. CPU upgrade + more RAM incoming — re-measure after hardware change.

## 2026-12-22 (evening) — wait_model is 97% of EngineCore host step time

**VERDICT:** `SUPERSEDED` (2026-12-23, device-span entry at tail) — root cause of the EngineCore↔worker gap identified as
IPC + CPU scheduling overhead in `wait_model`. **GATE:** serving A/B at c=4,
TP=4, MTP k=1, fp32 head, FULL_AND_PIECEWISE.
> SUPERSEDED: device span shows wait_model ≈ GPU device time on both forks
> (51.4≈50 ms ours, 24.4≈26.8 ms dodoid); the gap is GPU-side, not IPC.

### Sub-region breakdown of step_with_batch_queue (n=900 steps)

| Region | med | % of step |
|--------|-----|-----------|
| **wait_model** | **41.78 ms** | **97.2%** |
| exec_submit | 0.30 ms | 0.7% |
| schedule | 0.28 ms | 0.7% |
| update_from_output | 0.11 ms | 0.2% |
| sample_tokens_submit | 0.07 ms | 0.2% |
| output_enqueue | 0.02 ms | 0.0% |
| aborts / attach_details / grammar_bitmask / post_step | <0.01 ms | <0.1% |

**Step EXCLUDING wait_model: 1.2 ms.** All actual host-side work (schedule,
exec_submit, update_from_output, etc.) takes only 1.2ms. The remaining 41.8ms
is pure blocking wait on the model output future.

### What this means

Worker GPU time is 7-12ms (step timer). EngineCore `wait_model` is 41.8ms.
The ~30-35ms gap is IPC round-trip + CPU scheduling delay between EngineCore
and the 4 TP workers, inflated by the 6-core/12-thread oversubscription
(each worker at ~220% CPU = ~8.8 cores demanded).

On an unloaded system, the EngineCore→worker→EngineCore IPC round-trip should
be ~1-2ms. At 30-35ms, the CPU contention is adding ~20-30x latency to every
step's coordination overhead.

### Boot time impact of low RAM

Model loading took **477 seconds** (vs ~120-180s normal) due to swapping —
each worker used ~6.6GB RSS + ~1.1GB swap, totaling ~26GB on a 15GB RAM +
8GB swap system. The incoming RAM upgrade should dramatically reduce boot
time and may also reduce the `wait_model` overhead by eliminating swap I/O
from the critical path.

### Benchmark (this boot)

c=1: 39.5 tok/s · c=2: 74.4 tok/s · c=4: **114.2 tok/s** — consistent with
baseline. Diagnostics remain perf-neutral.

## 2026-12-22 (late) — 32GB RAM upgrade: boot faster, serving unchanged

**VERDICT:** `NEUTRAL` — RAM upgrade helps boot time (~14%) but not serving
performance. CPU remains the bottleneck. **GATE:** serving A/B at c=1/c=4,
TP=4, MTP k=1, fp32 head, FULL_AND_PIECEWISE.

### What changed

System RAM upgraded from 15GB to 32GB. Swap went from 6.7GB used (thrashing)
to ~4.4GB total (leftover from initial burst, not growing).

### Results

| metric | 15GB RAM | 32GB RAM | delta |
|--------|----------|----------|-------|
| Model load time | 477s | 408s | **-14%** |
| c=1 tok/s (median of 3) | 39.5 | 35.4 | ~-10% (noise) |
| c=4 tok/s (median of 3) | 114.2 | 118.9 | ~+4% (noise) |
| wait_model med | 41.8ms | 46.8ms | ~+12% (noise) |
| Step excl. wait_model | 1.2ms | 1.1-1.4ms | unchanged |

### Conclusion

The RAM upgrade eliminates swap thrashing during boot (477s → 408s) but does
**not** improve serving performance. `wait_model` remains at ~42-47ms — the
IPC round-trip + CPU scheduling overhead is unchanged because the 6-core CPU
is still oversubscribed (4 workers at ~220% CPU each = ~8.8 cores demanded).

**The CPU upgrade is the only remaining hardware lever for serving
performance.** The RAM upgrade was still worthwhile — it eliminates swap I/O
as a confounding factor and reduces boot time.

## 2026-12-23 — Device-span triangulation: the gap to dodoid is GPU-side, not CPU/IPC; the acceptance gap is refuted

> **RETRACTED (2026-12-23 afternoon, see the entry at the tail):** the dodoid
> arm numbers in this entry (ar ~10.2 ms, MoE family ~10 ms, scaffolding
> ~3.7 ms, sparse_mixer 16.6 ms) are invalid. Their `moe`/`sparse_mixer`
> seams never fired (torch compile cache hit replayed the production graph;
> zero seam audit prints, span == baseline), and their `ar`/`moe_experts`
> logs captured only ~1 min of bench with the c=1 baseline window (16.6 ms)
> misread as an arm result. Our morning arm numbers here (ar ~11.5 ms, MoE
> ~22 ms) came from the pre-fix timer methodology and are superseded by the
> B2 re-price at the tail (family 18.1 ms; router 1.5; prep+copies+AR ~6.0;
> scaffolding 5.2). The baseline spans (ours ~50 ms then, 34.0 ms on B2;
> dodoid 26.6 ms) and the GPU-side conclusion remain valid.

**VERDICT:** `OPEN` — root cause of the gap identified (our device step is 1.85x
dodoid's; ~23 ms/step of extra GPU work is the entire gap). Fix pending.
**GATE:** served triangulation (worker span + wall, EngineCore wait_model,
/metrics acceptance, client tok/s) on BOTH forks, same day, same methodology:
TP=4, MTP k=1, single consistent 512-token prompt, `usage.completion_tokens`,
median of 3, interleaved c=1/c=4, 32 GB RAM. Logs: `/local/tmp/gap_d906_mtp1_f32.log`,
`/local/tmp/gap_our_mtp1.log`.

### HYPOTHESIS (refuted) — "wait_model 41.8 ms vs worker 7-12 ms = IPC round-trip + CPU scheduling; the CPU upgrade is the lever"

If the EngineCore↔worker gap were host-side, the worker **device** span would
match the host wall (~10 ms) and wait_model would exceed it by ~30 ms of IPC.
Measured: span is 49.5-51.1 ms — the gap is device time, not IPC.

### What was done

1. **Ported dodoid's full step-timer capabilities** into our module (commit
   `7863b402b3`): CUDA-event **device span** around the step bracket
   (`VLLM_GFX906_STEP_TIMER_SPAN`, default on, async harvest, skips during
   capture), `VLLM_GFX906_STEP_TIMER_SYNC=1` mode, wall-clock report cadence,
   atexit `final=1` flush. Our previous port was a stripped 167-line
   host-only version of their 509-line original — and the host-only `wall`
   was what the "worker GPU time 7-12 ms" quotes rested on. Their module docs
   document exactly this trap (a 33.9 ms host-only reading against a ~107 ms
   actual GPU step).
2. **Re-baselined both forks same day, same methodology.** The old dodoid
   numbers (c=1=82.2, c=4=140.8) used the variable-prompt script; the new
   consistent-prompt numbers below supersede them.
3. Captured on both forks: client tok/s, `/metrics` spec-decode acceptance
   counters, worker step timer (wall **and** span), EngineCore host timer.

### Evidence — the triangulation table

| metric | dodoid (v0.32.0+1189) | ours (v0.36.0) | ratio |
|---|---|---|---|
| tok/s c=1 (med of 3) | **72.1** (73.0/71.0/72.1) | **35.1** (35.1/38.1/33.7) | 2.05x |
| tok/s c=4 (med of 3) | **174.5** (174.5/181.1/172.9) | **106.1** (106.1/104.7/107.7) | 1.64x |
| acceptance (accepted/drafted) | 3065/4671 = **0.656** | 3043/4692 = **0.649** | ~1.00x |
| worker wall (host submission) | 3.6-6.4 ms | 6.9-12.9 ms | ~1.7x |
| **worker span (device)** | **26.8 ms** (all ranks identical) | **49.5-51.1 ms** | **1.85x** |
| EngineCore wait_model | 24.4 ms | 51.4 ms | 2.1x |
| step excl. wait_model | 0.58 ms | 1.56 ms | — |
| implied c=1 step (tok/s ÷ accept len) | 23.0 ms | 47.0 ms | 2.0x |

### Findings

1. **The "~1.8x acceptance gap, draft-model quality, not fixable" claim is
   REFUTED.** Acceptance is 0.649 vs 0.656 — identical, as expected for the
   same checkpoint at k=1. The entire gap is step time.
2. **Both forks are GPU-paced.** `span >> wall` on both; `wait_model ≈ span`
   on both (24.4≈26.8 theirs, 51.4≈50 ours). The EngineCore is pure
   GPU-waiting on both forks; IPC overhead is small on both (step excluding
   wait_model: 0.58 vs 1.56 ms).
3. **The "CPU bottleneck / IPC round-trip root cause" conclusion is
   REFUTED** (supersedes the 2026-12-22 evening and 2026-12-23 CPU entries
   below). Our host wall (6.9-12.9 ms) is far below our span (~50 ms) — the
   CPU would need to be ~4x slower to pace the step. This also explains the
   old 12-core/64 GB rig observation (same busy-wait spinning, no perf
   impact): the GPU paced the step all along; the spinning never mattered.
4. **The gap is ~23 ms/step of extra GPU work** (50 vs 27 ms device time at
   identical batch shapes, checkpoint, and k). Where it goes is the open
   question — served ablation pricing via span delta is next (gdp_mixer arm
   first; baseline span 49.5-51.1 ms this session, drift floor ~4.8 ms).
5. **Head-dtype confound, now measured:** dodoid's `ParallelLMHead` ignores
   `hf_overrides head_dtype` (boot log: lm_head loads into fp16 param
   regardless) — their fork structurally cannot run the fp32 head our model
   card recommends. The fp32 head costs us ~2-7% (own A/B, 2026-12-22) —
   small against the 2x gap, but note it in any parity claim.
6. **Methodology supersession:** old dodoid c=1=82.2/c=4=140.8 (variable
   prompts) → new c=1=72.1/c=4=174.5 (consistent prompt). All future
   comparisons use the consistent-prompt script
   (`/local/tmp/gap_bench.py`).

### Superseded entries (markers added in place)

- "wait_model is 97% of EngineCore host step time" (2026-12-22 evening) —
  IPC/CPU root cause refuted by finding 3.
- "CPU bottleneck identified: 6 cores oversubscribed" (2026-12-23) — refuted
  by finding 3; the TP rank imbalance in host wall is real but does not pace
  the step.
- "c=1 gap decomposes into ~1.4x step time and ~1.8x acceptance" — the
  acceptance half is refuted by finding 1.

### Served ablation pricing (span delta, same session, drift floor ~4.8 ms)

Baseline span 49.5-51.1 ms (production boot above). Each arm one boot,
`VLLM_GFX906_ABLATE=<arm>`, read **span** (device ms/step) — never tok/s
(ablating changes logits → acceptance craters → tok/s confounded; measured:
gdp_mixer arm tok/s 71.7 vs 106 baseline despite *less* work).

| arm | span (device) | delta vs baseline | family cost |
|---|---|---|---|
| `gdp_mixer` | 46.4-49.6 ms | ~2-4 ms | GDP mixer ≈ 2-4 ms — **not the gap** (the old ~40-46 ms estimate was tok/s-confounded) |
| `moe` | **27.9 ms** | **~22 ms** | **latent MoE ≈ 22 ms — the dominant family** |

Our span minus MoE (~28 ms) ≈ dodoid's *entire* step (26.8 ms). Two readings,
to be disambiguated by pricing `moe` on the dodoid fork (its ablate system has
the same arm): (a) their MoE costs the same ~22 ms and our *non-MoE* work is
inflated (~28 ms vs their ~5 ms), or (b) their MoE is nearly free (overlap
path — their seam comment warns "a run with routed-MoE overlap on must not use
this arm") and our MoE scaffolding is the gap. Logs:
`/local/tmp/gap_our_abl_gdp.log`, `/local/tmp/gap_our_abl_moe.log`,
`/local/tmp/gap_d906_abl_moe.log`.

### moe_experts arm — experts vs scaffolding split (2026-12-23, cont.)

| arm | ours span | ours delta | dodoid span | dodoid delta |
|---|---|---|---|---|
| production | 49.5-51.1 | — | 26.8 | — |
| moe (whole family) | 27.9 | ~22 ms | 16.6 | ~10 ms |
| moe_experts | 37.5 | ~12.5 ms | 20.5 | ~6.3 ms |

Reading (seam asymmetry noted: our moe_experts seam skips the whole
`self.experts()` call incl. top-k routing; theirs skips only the quant-method
apply body — align+GEMMs+scatter — with top-k still running in the framework):

- **Expert math: ours ~12.5 ms (incl. top-k) vs theirs ~6.3 ms (excl. top-k)** —
  same `mxfp4_moe_decode_gfx906` op on both forks, so the residual difference
  is call context or top-k cost, not the kernel.
- **MoE scaffolding (gate, down/up proj, latent norm, shared expert, ARs):
  ours ~9.5 ms vs theirs ~3.7 ms (theirs incl. top-k).**
- Their moe_experts seam firing confirms `Gfx906Mxfp4MoEMethod` is their active
  quant method on gfx906 (same as ours).
- Logs: `/local/tmp/gap_our_abl_moeexp.log`, `/local/tmp/gap_d906_abl_moeexp.log`.
- Next: `ar` arm on both forks (identical seam in `communication_op.py` on
  both) to price the all-reduce total — prime scaffolding suspect.

### ar arm — all-reduce tax is SHARED, not the differentiator (2026-12-23, cont.)

| arm | ours span | ours delta | dodoid span | dodoid delta |
|---|---|---|---|---|
| production | 49.5-51.1 | — | 26.8 | — |
| ar (Python-level `tensor_model_parallel_all_reduce` only) | 37.7-38.9 | **~11.5 ms** | 16.6 | **~10.2 ms** |

Both forks pay ~10-12 ms/step of all-reduce tax over the broken-P2P SHM
bounce transport (NCCL_P2P_DISABLE=1) — the seam covers only the Python
helper, so custom-op-internal reduces are additional on both sides. **ARs are
not the fork gap**; they are a shared ~20-25%-of-step tax that lifting (P2P
fix via VBIOS, or AR-count fusion — our tree carries dodoid's
`all_reduce_wide_residual.py`, unused by the amd path) would win on BOTH
forks. Logs: `/local/tmp/gap_our_abl_ar.log`, `/local/tmp/gap_d906_abl_ar.log`.

### Gap decomposition summary (c=4 decode, device span, 2026-12-23)

| component | ours | dodoid | gap |
|---|---|---|---|
| **total step (device span)** | **~50 ms** | **26.8 ms** | **~23 ms** |
| Python-level all-reduces | ~11.5 ms | ~10.2 ms | ~1 ms (shared tax, not the gap) |
| MoE family (incl. its ARs) | ~22 ms | ~10 ms | ~12 ms |
| — expert math (+top-k in our seam) | ~12.5 ms | ~6.3 ms (+top-k in remainder) | ~4-6 ms |
| — scaffolding (gate/proj/norm/shared/ARs) | ~9.5 ms | ~3.7 ms (incl. top-k) | ~6 ms |
| GDP mixer | ~2-4 ms | unpriced | small |
| non-MoE rest (sparse-MQA attention, dense FFN, drafter, lm_head, norms) | ~25 ms | ~16.8 ms | ~8-11 ms (attention unpriced; sparse_mixer arm running) |

Reading: the fork gap is death-by-a-thousand-cuts across the MoE path
(same expert op, same forward structure — the difference is aggregate
call-context and scaffolding efficiency) plus an unpriced non-MoE remainder
dominated by the sparse-MQA attention path (their `sparse_mqa_triton.py` is
3.6x ours and their boot logs a HIP fp8 paged-MQA logits indexer kernel).
The shared AR tax (~10-12 ms/step both forks) is the largest single
actionable win available to BOTH forks and is tracked separately (P2P/VBIOS
lead; AR fusion via the in-tree `all_reduce_wide_residual.py`).

### sparse_mixer arm (dodoid) + seam-asymmetry notes (2026-12-23, cont.)

- **dodoid sparse_mixer: span 16.6 ms vs 26.8 ms production → their whole
  sparse-MQA DSA mixer (indexer + paged MQA kernel + o_proj, incl. its AR)
  costs ~10.2 ms** — their largest family, tied with MoE. Log:
  `/local/tmp/gap_d906_abl_sparse.log`.
- **Seam asymmetry correction — our `gdp_mixer` seam understates the GDP
  family.** Ours sits inside `_forward_core` (prices only the recurrent/conv
  inner work; the qkv projection and o_proj run outside it). Their
  `gdp_mixer` seam sits at model level and prices the WHOLE mixer (qkv +
  preps + recurrent + o_proj). Our "GDP ≈ 2-4 ms" is therefore a lower
  bound on the family, not the family price. Same class of asymmetry as
  moe_experts (ours skips top-k, theirs does not).
- Added a matching `sparse_mixer` seam to our amd model (commit
  `46a0b909ec`) to price our attention family the same way.

### sparse_mixer arm (ours) — attention is the largest family gap (2026-12-23, final)

- **ours sparse_mixer: span 30.9 ms vs ~50 ms baseline → our whole sparse-MQA DSA
  mixer costs ~19 ms** vs dodoid ~10.2 ms (16.6 vs 26.8) — a **~9 ms gap, the single
  largest family gap**. Matching model-level seams both forks (ours added in
  `46a0b909ec`). Log: `/local/tmp/gap_our_abl_sparse.log`.
- **Final decomposition (c=4 decode, device span):** total ~50 vs 26.8 ms
  (~23 ms gap) = attention ~9 ms + MoE ~12 ms (experts math ~4-6 + scaffolding ~6,
  seam-asymmetry caveats apply) + small remainder. Python-level ARs ~11.5 vs ~10.2 ms
  are a **shared** broken-P2P tax, not the fork gap — lifting them (P2P/VBIOS or AR
  fusion via the in-tree `all_reduce_wide_residual.py`) wins on BOTH forks.
- **Port priority (ROADMAP D906-8):** attention path first (~9 ms), then MoE
  scaffolding/experts call-context (~12 ms with caveats), then the shared AR tax.
- Verdict for the measurement phase: `SHIPPED` (methodology + instrument + decomposition
  all recorded); the port phase opens under D906-8.

## 2026-12-23 — Cross-model diagnostic: Qwen3.5-35B-A3B-AWQ on both forks (foundation vs model-code gap)

**VERDICT:** `SHIPPED` — the fork gap is mostly Mistral-5-model-code-specific, but a
~1.25x foundational drag exists on standard models too; our worker host dispatch is
~2.5x heavier (not pacing today, becomes the ceiling after GPU ports). **GATE:**
same protocol both forks (TP=4, plain decode, no MTP, FULL_AND_PIECEWISE [4,8,16],
max-len 8192, consistent 512-token prompt, median of 3), device span + host timer +
client tok/s. Logs: `/local/tmp/diag_q35_our.log`, `/local/tmp/diag_q35_d906.log`.

### Why this experiment
Hypothesis under test: "our fork is inherently defective in kernel launches / the
foundation" vs "the NemoChonk gap is Mistral-5-model-code-specific". Qwen3.5-35B-A3B-AWQ
exercises standard attention + GDN linear attention (FLA kernel family) + standard
AWQ MoE + AR + lm_head — none of the latent-MoE / sparse-MQA / GDP-wrapper paths.

### Results (plain decode, TP=4, identical protocol)

| metric | ours | dodoid | ratio |
|---|---|---|---|
| tok/s c=1 (med of 3) | 68.7 | 83.7 | 1.22x |
| tok/s c=4 (med of 3) | 241.0 | 298.8 | 1.24x |
| worker span (device) | 14.2 ms | 11.1 ms | 1.28x |
| worker wall (host) | 6.4-7.2 ms | 2.4-3.1 ms | ~2.5x |
| EngineCore wait_model | 13.3 ms | 10.7 ms | 1.24x |
| step excl. wait_model | 1.29 ms | 1.16 ms | ~1.1x |

### Reading
1. **Both forks are GPU-paced on the standard model too** (span >> wall; wait_model
   ≈ span on both: 13.3≈14.2 ours, 10.7≈11.1 theirs). The "inherently defective
   kernel launches" hypothesis is refuted as the primary explanation — our EngineCore/
   IPC path is nearly identical (1.29 vs 1.16 ms excl. wait_model).
2. **The gap shrinks from 1.64-2.05x (NemoChonk) to 1.22-1.28x (Qwen3.5)** — most of
   the NemoChonk gap lives in the Mistral-5-specific paths (sparse-MQA mixer, latent
   MoE), confirming the D906-8 port direction.
3. **A ~1.25x foundational drag remains** on standard models (span 14.2 vs 11.1 ms) —
   unlocalized; candidates: attention backend (our custom GFX906_FA vs theirs), AWQ
   kernel dispatch, compile config. Follow-up: per-family ablation on Qwen3.5.
4. **Our worker host dispatch is ~2.5x heavier** (wall 6.4-7.2 vs 2.4-3.1 ms, mostly
   unaccounted host time) — not pacing today (span >> wall on both models) but it
   becomes the ceiling once GPU-side ports land. Track as a post-port risk.
5. Confounds noted: Qwen3.5 is a VL+GDN hybrid (exercises the FLA kernel family and
   standard AWQ MoE, not latent MoE/sparse-MQA); AWQ dispatch may differ between
   forks; model code differs by v0.36-vs-v0.32 upstream drift (qwen3_5.py 122 diff
   lines, structural). A gap here proves "gap outside Mistral-5 code", not
   specifically "kernel launches"; parity would have cleared the foundation.

## 2026-12-23 — Kernel microbench: our production MQA decode kernel is 31-40x slower per call than dodoid's HIP kernel

**VERDICT:** `SUPERSEDED` — the per-kernel numbers in this entry came from a
flawed microbench geometry (kv had one row per page while indices were token
positions, so ~98% of indices were out of range; their HIP kernel skips OOB
rows, ours ran the dots anyway). Corrected numbers, the port, and the serving
A/B are in the next entry ("Microbench v2 correction + D906-8 port"). The
port direction itself was confirmed. Original gate note: **GATE:**
standalone microbench at NemoChonk decode shapes (their prebuilt `_rocm_C.abi3.so`
vs our Triton wrappers, identical ABI), then serving A/B. Scripts:
`/local/tmp/bench_d906_kernels.py`, `/local/tmp/bench_d906_decode.py`.

### Why the earlier survey rejection was wrong
The port-candidate survey rejected `sparse_mqa_fp8_gfx906` with "ours is already
faster per layer; both forks use Triton for Mistral anyway". Both claims are false:
their boot log shows `SparseMQA FP16 decode backend: gfx906 HIP
(sparse_mqa_fp16_decode_gfx906)` and `gfx906 paged indexer logits backend: HIP v2
(fp8_paged_mqa_logits_gfx906_v2, block_size=256)`; ours runs Triton
(`MISTRAL_SPARSE_MQA_AMD`, "decode/prefill path is Triton").

### Microbench results (M=8 = c=4 k=1 decode shape, H=4 local heads, D=256, blk=64)

| kernel | us/call (M=8) |
|---|---|
| dodoid HIP `sparse_mqa_fp16_decode_gfx906` | **27-35** |
| ours Triton `triton_sparse_mqa_fwd` (fp16 variant) | 705-734 |
| ours Triton `triton_sparse_mqa_fp8_fwd` (**production path**, fp8_ds_mla cache) | **1078-1083** |
| dodoid `fp8_paged_mqa_logits_gfx906_v2` (indexer logits) | 12-25 (ctx 512-8192) |
| dodoid `SparseIndexerTopk._per_row` | ~112 (constant; reads full max_model_len width) |
| upstream `top_k_per_row_decode` | 10-82 (ctx-dependent) |

- Indexer logits/topk kernels are **not** the gap (µs-scale both sides; their topk
  is actually slower than upstream at short context). The gap is the **MQA decode
  attention kernel**.
- Root causes visible in source: our Triton kernel is "bf16 by construction" and
  gfx906 (CDNA1) has **no native bf16 arithmetic**; it also runs generic split-k
  scheduling with fp32 split stores. Their kernel is hand-written wave64 HIP with
  native fp16 dot2. The fp8 variant additionally dequantizes fp8→bf16 in-kernel.
- Their wrapper ABI is **identical** to ours — `(q, kv, indices, sm_scale,
  attn_sink, topk_length, out)` — so the port can be a drop-in kernel swap at our
  call site, not a backend-machinery port (their 6667-line ops/backend files are
  NOT needed for the decode kernel).
- Their production runs the **fp16** HIP kernel (boot log line prints under
  `not self.is_fp8`); our production runs the fp8 Triton variant
  (`is_fp8 = kv_cache_dtype == "fp8_ds_mla"`).

### Arithmetic against serving
~9 sparse-layer decode calls/step (8 target layers at M=8 + 1 drafter layer):
ours ~9ms/step in decode kernels alone vs theirs ~0.3ms — **~8-9ms of the ~23ms
total gap is this one kernel**. Port plan: (1) immediate A/B `--kv-cache-dtype
bfloat16` (our config.py applies fp8_ds_mla only when cache_dtype=="auto" and the
comment says "pass --kv-cache-dtype to override") — expect 1080→705us/call;
(2) port `sparse_mqa_fp16_decode_gfx906` (MIT-licensed file — preserve SPDX +
attribution) + op registration + dispatch swap at our call site, adding "float16"
to our backend's supported_kv_cache_dtypes — expect 705→~30us/call.

## 2026-12-23 — Microbench v2 correction + D906-8 port: gfx906 HIP fp8 sparse-MQA decode kernel shipped (bitwise parity; c=4 106→147 tok/s)

**VERDICT:** `SHIPPED` — the ported HIP kernel is bitwise-identical to dodoid's
prebuilt and closes ~60% of the device-span gap. **GATE:** serving wall-clock
A/B (consistent-prompt protocol, med of 3) + device span; standalone numbers
below are launch-regime evidence only. Logs: `/local/tmp/gap_our_hip1.log`
(port on), `/local/tmp/gap_our_hip0.log` (env-gated off arm).

### Correction: the v1 microbench geometry was wrong
v1 (`/local/tmp/bench_d906_decode.py`) built kv with one row per PAGE while
indices were token positions → ~98% of indices were >= seq_kv. Their HIP
kernel `continue`s on out-of-range rows (it measured mostly loop overhead,
27-35us); our Triton kernel masked the loads but still ran the dots (its
numbers were approximately valid). v2 (`/local/tmp/bench_d906_decode2.py`)
mimics production exactly: kv = flat row view `[num_rows, 1, W]` (one row per
token position), indices = valid global rows in `[0, ctx)`, topk_length =
min(2048, ctx).

### v2 results (M=8, ctx=2048, topk=2048, H=4 local, D=256 — production decode)

| kernel | us/call | correctness rel (M=2, ctx=256) |
|---|---|---|
| dodoid HIP fp8 `sparse_mqa_fp8_decode_gfx906` | **117.9** | 3.5e-04 |
| dodoid HIP fp16 `sparse_mqa_fp16_decode_gfx906` | 108.9 | 3.3e-04 |
| ours Triton fp8 (PRODUCTION) | 1123.2 | 1.8e-03 |
| ours Triton fp16 | 774.7 | 2.6e-03 |

Prefill chunk shape (M=512, ctx=2048): theirs-fp8 3712us vs ours-fp8 36826us —
the HIP kernel is ~10x faster there too, so no decode-only gate was needed.
~9 sparse-layer calls/step x (1123-118)us ≈ **9.0ms/step** predicted; the
measured span drop was larger (below) because prefill chunks and the drafter
layer speed up too.

### float16-cache experiment: root cause + abandonment
Booting with `--kv-cache-dtype float16` (to select the faster fp16 Triton
variant) faulted all 4 GPUs in warmup: `at::native::direct_copy_kernel_cuda`
with a bf16 destination, grid.x=211340416 (~216GB of copies). Root cause:
`_run_sparse_mqa` (amd/sparse_mqa_triton.py) does `kv = kv.to(torch.bfloat16)`
on the `flat_kv_row_view` as_strided view, which under the BLHNC layout spans
ALL layers' rows between this layer's blocks — the copy materializes the
entire shared cache per call and runs OOB. (Both fp8 and float16 boots use
BLHNC; layout was not the differentiator.) Since fp8 HIP (117.9us) ≈ fp16 HIP
(108.9us), switching cache dtype buys ~8% and doubles KV footprint — not worth
it. Reverted the two float16-enabling commits (e795c6b1ff, 63a31db05f); the
float16 cache path is rejected at validation again.

### Cache-dtype defaults divergence (why the forks ran different kernels)
Ours (model_executor/models/config.py:2151): auto → fp8_ds_mla on ALL
platforms ("halve KV-cache footprint"). Dodoid (config.py:1169): auto →
fp8_ds_mla only on CUDA; on gfx906 auto stays 16-bit → their production runs
the fp16 HIP kernel. We keep our fp8 default and ported the **fp8** HIP
kernel — a drop-in at our existing production call site, no default change.

### The port
- `csrc/rocm/sparse_mqa_fp8_gfx906.cu` copied from dodoid (MIT; attribution
  header added; body byte-identical; contains both fp8+fp16 launchers;
  `v_dot2_f32_f16` asm guarded by `#if defined(__gfx906__)` → portable).
- CMakeLists `VLLM_ROCM_EXT_SRC` + `csrc/rocm/ops.h` declarations +
  `csrc/rocm/torch_bindings.cpp` registrations (schema mirrors dodoid;
  unguarded like the other gfx906 ops).
- `amd/sparse_mqa.py`: `_gfx906_sparse_mqa_fp8_fwd` wrapper (input guards
  mirror dodoid's; per-call Triton fallback), selected in `SparseMQAImpl`
  when is_fp8 and on_gfx906() and `VLLM_GFX906_SPARSE_MQA != "0"` (default
  on) and the op exists; logs "SparseMQA FP8 decode backend: gfx906 HIP".
- Build: MAX_JOBS=6, PYTORCH_ROCM_ARCH=gfx906, rc=0 (~4 min incremental).

### Parity (standalone, launch-regime evidence)
`/local/tmp/parity_sparse_mqa.py` run as two processes (both extensions
register into `torch.ops._rocm_C`, so they cannot coexist in one process): our
built op vs dodoid's prebuilt .so on identical fixed-seed inputs —
**bitwise-identical** out/max_logits/lse at M=2/8/64/512; correctness vs a
dense fp32 reference rel ~4e-04 (the fp8 quantization floor) at every M;
timing 110.1us vs their 110.7us at M=8/ctx=2048.

### Serving A/B (THE gate) — NemoChonk TP=4, MTP k=1, consistent 512-token prompt, med of 3

| metric | ours baseline (Triton fp8) | ours + HIP port | dodoid |
|---|---|---|---|
| tok/s c=1 | 35.1 | **59.1** (1.68x) | 72.1 |
| tok/s c=4 | 106.1 | **147.2** (1.39x) | 174.5 |
| device span c=4 window | ~47-51 ms | **35.3 ms** | 26.6 ms |
| device span c=1 window | ~33.4 ms | **23.4 ms** | 16.6 ms |
| spec-decode acceptance | 0.649 | 0.665 | 0.656 |

- Remaining gap to dodoid: c=1 1.22x (was 2.05x), c=4 1.19x (was 1.64x);
  span gap at c=4: 8.7ms (was ~21ms) — **~60% of the span gap closed** by this
  one kernel.
- QA probes (96-token budget; the model emits [THINK] blocks): 2+2→"Four",
  capital of France→"Paris", sky→"Blue", days/week→"Seven" — all correct.
- Acceptance unchanged (0.665 vs 0.649 baseline) — the kernel swap does not
  perturb spec decode.
- Env-gated off arm (`VLLM_GFX906_SPARSE_MQA=0`, log gap_our_hip0.log): c=4
  **105.5/108.9 tok/s** (2 reps) — back to the 106.1 baseline — and zero
  "SparseMQA FP8 decode backend" log lines. Attribution proven: the entire
  win comes from the HIP kernel, and the env knob is a working kill switch.

### Remaining gap items (updated priority)
1. **MoE family ~12ms/step** (experts ~4-6ms + scaffolding ~6ms) — D906-9, now
   the largest single family gap.
2. **Foundational ~1.25x drag** on plain models (Qwen3.5 diagnostic) —
   unlocalized; our worker host dispatch is ~2.5x heavier (post-port ceiling
   risk once GPU-side gaps close).
3. Shared Python-level AR tax ~11.5ms/step (broken P2P, both forks) — D906-11.

VERDICT: SHIPPED — HIP fp8 sparse-MQA decode kernel ported, bitwise parity
with dodoid, c=4 106.1→147.2 tok/s (dodoid 174.5), span 47-51→35.3ms
(dodoid 26.6ms); ~60% of the span gap closed; acceptance and QA intact.

## 2026-12-23 — D906-9: MoE-gap localization, skinny-GEMM port (c=4 147→153 tok/s), custom-AR measurement, widened-guard DEAD-END

**VERDICT:** `SHIPPED` (skinny port, their verbatim guard) · `DEAD-END`
(widened guard) · `OPEN` (MoE scaffolding residual). **GATE:** serving
wall-clock A/B + device span, consistent-prompt protocol, med of 3.

### Localization: the MoE code is near-identical; the differences are dispatch defaults
- Model: 32 GDP + 28 MoE + 8 sparse-attn layers (+1 MoE drafter); MoE = 512
  experts top-10, latent 768, intermediate 4096, 1 shared expert,
  routed_scale 3.16, router_bias_space=score, clamp 16.0.
- moe.py forward, experts apply (gfx906_mxfp4.py), router (both Triton),
  RoutedExperts.forward_modular, MoERunner forward: equivalent both forks for
  this config. Eager microbench (/local/tmp/moe_ops_bench.py): router 81.1 vs
  74.6us/call (M=8, E=512, topk=10); all raw ops within noise. Our router
  kernel's _MAX_TOKENS=1/_MAX_TOPK=8 bounds are only in
  can_use_sigmoid_bias_flat_topk — amd/moe.py's guard bypasses them, so
  production (M=8, topk=10) runs it anyway (81us, constant in M); not the gap
  (6.5us x 28 layers = 0.18ms).
- Op census (VLLM_GFX906_OP_INVENTORY=1, log /local/tmp/gap_our_opinv.log):
  all linears route through vllm.rocm_unquantized_gemm; top weight stream is
  K=3072 N=4608 (GDP wqkv_gate, 32 calls/step, 3456 MiB/trace); MoE shapes
  gate K=3072 N=512, down K=3072 N=768, up K=768 N=3072, shared K=3072 N=1024
  / K=1024 N=3072; all_reduce vllm.all_reduce.default x1000 (shapes (8,3072)
  x288, (4,3072) x288); ATen elementwise population negligible (89 MiB/trace).
- TWO dispatch-default differences vs dodoid:
  1. Their rocm_unquantized_gemm_impl has a default-on VLLM_GFX906_SKINNY_FP16
     tier (fp16_gemm_skinny_gfx906) that ours lacked.
  2. Their production boots with CUSTOM all-reduce first in dispatch order
     ("Using ['CUSTOM', 'PYNCCL'] ... for group 'tp:0'"); ours PYNCCL only.

### Experiment 1: VLLM_GFX906_CUSTOM_AR=1 (no code change; their default, our D906-2 port)
- c=1: 59.1→**64.6 tok/s (+9%)**, span 23.4→**21.0ms**. c=4: **neutral**
  (147.4 vs 147.2 tok/s clean re-bench after build contention cleared; span
  35.5 vs 35.3ms). QA probes intact; acceptance within noise. Log
  /local/tmp/gap_our_customar.log.
- Recommendation: flip our default on to match theirs (c=1 win, c=4 neutral,
  correctness verified) — left OFF pending user review of the default.

### Experiment 2: port fp16_gemm_skinny_gfx906 + dispatch tier — SHIPPED
- csrc/rocm/fp16_gemm_skinny_gfx906.cu (MIT, 715 lines, attribution header,
  body byte-identical): wave64 skinny-M fp16 GEMM (out[M,N]=x[M,K]@w[N,K].T),
  LDS-staged activations, native v_dot2_f32_f16, deterministic (fixed
  reduction order, no atomics → graph-replay bit-identical). Generic:
  M in [1,9], K%8==0, any N; the cfg picker is a piecewise rule tuned on
  their models (falls through to default cfgs for NemoChonk shapes).
- Wired: VLLM_ROCM_EXT_SRC + ops.h + torch_bindings + the dispatch tier in
  rocm_unquantized_gemm_impl verbatim (env VLLM_GFX906_SKINNY_FP16 default
  "1"; fp16, 1<=n<=9, k%8==0, k>=16384 or (n>=2 and m>=32768) or (n>=8 and
  m>=4096)). On NemoChonk only K=3072 N=4608 @ M>=8 qualifies.
- Parity: **bitwise-identical** vs their prebuilt .so on 7 shapes
  (/local/tmp/skinny_parity.py; skinny_parity_{ours,theirs}.pt).
- Serving A/B (custom AR off, log /local/tmp/gap_our_skinny.log): c=4
  147.2→**153.4 tok/s**, span c=4 35.3→**33.6ms (-1.7ms)**; c=1 ~neutral
  (61.0 vs 59.1 — the guard does not fire at M=2 for our fp32 lm_head); QA
  intact; acceptance 0.661 vs 0.665. Remaining gap: c=4 **1.14x** tok/s
  (153.4 vs 174.5, was 1.19x), span 33.6 vs 26.6ms (7.0ms, was 8.7ms).

### Experiment 3: widened skinny guard — DEAD-END
- Eager matrix (/local/tmp/skinny_matrix.py, chain-vs-skinny, M=2/4/8 x 13
  shapes incl. edge shapes N=132/256, K=128): skinny won everywhere measured
  (1.2-7x; two noise-level ties) — MoE shapes gate 58→38, down 62→47, up
  62→17, shared 63→47/62→32us; GDP o_proj K=384 N=3072 60→9us.
- Widened the guard to all bias-free fp16 M<=9 GEMMs (+ [N,K]-convention
  check) and booted (log /local/tmp/gap_our_skinny2.log): **c=1 REGRESSED**
  (61.0→55.2 tok/s, span 23.4→25.3ms +1.9ms) and **c=4 did not improve**
  (154.6 vs 153.4 tok/s noise; span 33.9 vs 33.6ms). Reverted to their
  verbatim guard (committed state).
- Lesson (matches the standalone-≠-production trap in dvfs-mi50.md): eager
  chain numbers at M<=4 sit on a DVFS-depressed ~62us floor, so the eager
  ratios overstated skinny's win; in the production clock regime our M<=4
  GEMV leg is faster than skinny. Their conservative guard is correct for
  this model. VERDICT: DEAD-END — do not widen without a serving A/B per
  shape family.

### MoE scaffolding residual — OPEN
- The pre-D906-8 decomposition (moe ~22ms vs ~10ms — the dodoid ~10 ms is
  RETRACTED, cache-inert seam; see the afternoon entry at the tail) carried
  seam asymmetries
  (our moe_experts seam skips router+AR+framework prep; theirs skips only
  apply). GEMM kernels, router, apply and framework forwards all measure
  equivalent both forks; custom AR is c=4-neutral; the ATen elementwise
  population is negligible. Next: re-price the moe/moe_experts arms on the
  current build (post-D906-8 + skinny) before porting anything else into MoE.

VERDICT: SHIPPED — skinny GEMM port (their guard) c=4 147.2→153.4 tok/s,
span 35.3→33.6ms, bitwise parity, QA/acceptance intact; custom AR measured
(c=1 +9%, c=4 neutral, default flip recommended); widened guard DEAD-END
(c=1 +1.9ms span regression, reverted); MoE residual OPEN pending re-price.

---

> Archive pass 3 (2026-12-24): the 2026-12-23 sections the
> live log kept after pass 2 (custom-AR default-on, Gate-GEMM port,
> slice-to-real-tokens port, night-2 family-AR/protocol findings,
> and the five night-3 sections) moved here to bring the live log
> back under its ~20-25 KB budget. Nothing deleted; grep across
> `docs/gfx906/` still reaches every entry and number.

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
