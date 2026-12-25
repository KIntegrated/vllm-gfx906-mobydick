# gfx906 roadmap — open work, priority-ordered

**Open work is tracked as GitHub issues** on
[`KIntegrated/vllm-gfx906-mobydick`](../../issues). This file is the ordered
index: one entry per open item, with the issue link, the deliverable and the
gate. Item IDs (C*, G*, L*, N*, U*, HK*, QSA-FN-*, MTP-*, …) are stable across
reorganizations — cite them, not filenames.

- **Closed work → [`CHANGELOG.md`](CHANGELOG.md)** (positive/negative verdicts,
  rejected and superseded items). Closed items must not appear here.
- **Parked work → [`REFRIGERATOR.md`](REFRIGERATOR.md)** (parked with a reopen
  gate; no issues are opened for these).
- **Closed negatives → [`DEAD-ENDS.md`](DEAD-ENDS.md)**.

**Workflow contract:** create an issue for new work; close it only together
with a `CHANGELOG.md` entry and the removal of its line here. Measurements
follow `AGENTS.md` (identical prompts, `prompt_sha1` asserted, interleaved
arms, mclk logged).

Reference workload: Qwen3.5-35B-A3B-AWQ on one MI50 — 40 MoE layers,
E=256, topk=8, hidden=2048, W4A16 group-128 experts; B=1 decode step
≈ 15 ms at 66.5 t/s. Priority = expected gain × confidence ÷ effort+risk.

## Now — user-requested / high priority

### QSA-FN-9 — land Qwen3.8-Flash-Next PR #2 and close the validation · [#4](../../issues/4)

External tester gate met: 4× MI50, TP=4, fp16, 147 456 ctx, MTP k=3, PLE table
mmapped to host RAM → **46.8 t/s B=1**. Their six commits are cherry-picked onto
`gfx906/qsa-fn` under their authorship; ours are the cleanups. **Remaining:**
land PR #2, and the PLE comparison (QSA-FN-15). **Gate:** PR #2 review discharge
+ QSA-FN-15; QSA-FN-7 non-regression stays green. Refs:
`REVIEW-pr2-qsa-fn.md`, `DEVLOG-qwen38-flash-qsa.md`.

**2026-12-12:** Flash-Next serves **coherently** on `main` at TP=4 + MTP k=3 +
cudagraphs (KV 337,148 tokens) after the PLE-residual fix (`0a27c06bef`):
`2+2=` corrects the false premise, `The capital of France is` -> `Paris`.
Client-side decode 15.8 / 28.6 / 21.5 t/s (mean **21.9**), ITL 98-107 ms. The
gap to the tester's 46.8 t/s is the disk-streamed PLE on a 16 GB host, i.e.
QSA-FN-15/B, not the model path.

### QSA-FN-13 — report the pinned-id hazard upstream (#57497) · [#8](../../issues/8)

Two PLE id-bug classes (stale/uninitialised pinned ids; the capture-time
`0xff80ff80…` variant) transfer to upstream's pinned mechanism. **Deliverable:** a
comment/issue on `vllm-project/vllm#57497` with the mechanism and the
fold-and-warn recommendation. Cheap, upstream value.

### QSA-FN-15 — PLE offload comparison (bespoke mmap vs upstream pinned/UVA) · [#9](../../issues/9)

Decides whether the tester's `MmapShardedNGramEmbedding` survives QSA-FN-11.

**Arm A is closed as a dead-end** (2026-10-05, `DEAD-ENDS.md`): the generic UVA path cannot express
this table. With `--cpu-offload-gb 24 --cpu-offload-params ngram_embedding` the flags are accepted
(`'cpu_offload_params': ['ngram_embedding']`) and the path engages (`Offloader set to UVAOffloader`
per worker) — yet the KV cache (**72,089 tokens**) and the VRAM footprint (**27,956/27,996 MiB**)
are byte-for-byte the no-flag arm's, and decode is inside the 2.4 % interleave drift. The table is
CPU-resident by design: `MmapShardedNGramEmbedding` maps the shard files directly, every rank shares
one page-cache copy, and `set_shard()` refuses anything but CPU tensors — the shards "are not
parameters", so a per-parameter offloader has nothing to move. The mmap *is* the offload.

**Arm B remains open, and it is why this item stays**: the deciding datum is pinned host RAM
(26 GiB now) vs page cache, on the tester's 128 GB box. This host has 46 GB, so no honest
eviction-pressure experiment exists here — the only local contribution is the served host-memory
profile. Ref: `DEVLOG-qwen38-flash-qsa.md` (2026-10-05).

**2026-12-12 — the fork's arm now carries a demonstrated cost.**
`MmapShardedNGramEmbedding` sits on a **pre-#60021 base**: the fork's file is
+466/-118 against that base, of which ~376 lines are the mmap graft, while
upstream rewrote the same file (`e2414ec1db` #60021: +279/-592). That
divergence has produced a real bug: the #60021 merge took upstream's *caller*
(which no longer adds the residual) while the fork resolved the *callee* to its
own side (which does not add it either), so the residual stream was replaced by
the PLE contribution at the PLE layer — confident garbage from **every**
Qwen4Exp checkpoint, at every precision. Fixed in `0a27c06bef`, pinned by
`tests/models/qwen4_exp/test_ple_residual_contract_amd.py`. The mmap is still the
only implementation that fits a 16 GB host (upstream's amd path is pinned/UVA
and a 95 GiB table cannot be pinned here), so the answer is not "delete it" but
"re-base it": implement the streaming behind upstream's current amd PLE seam
(`supports_prefetch` / the pinned-UVA op) instead of forking the whole file.
Decline → the next upstream PLE change re-opens this class of bug.

**PR #53 is that same fork one release earlier**, and it is triaged in
[`REVIEW-pr53-ple-integration.md`](REVIEW-pr53-ple-integration.md): a second,
competing PLE architecture on a **v0.30** base that holds a host-side n-gram id
mirror (`ple_hostids`, +935) and read-ahead (`ple_prefetch`, +463) which `main`
lacks — while `main`'s own `ple_layer.py:1487` documents that it must pay a
**synchronous D2H copy per PLE call** (`non_blocking=False`, or the host reads
stale ids). That is the item's real prize. Harvest H1-H3, evaluate H4, and close
the PR; do not merge the rewrite.

### UP-1 — upstream the mamba `align` seed fix (V2-MAMBA-1) · [#10](../../issues/10)

One line (+assert) in `mamba_hybrid.py` `add_request`; the bug is live upstream
and only masked there. Lead the PR with the failing unit test (no GPU model
needed). Human owner required (`AGENTS.md` §1). Ref:
`DEVLOG-v2-mamba-align.md`.

### UP-2 — upstream fp16 QSA for Qwen3.8-Flash-Next · [#11](../../issues/11)

Feature, not bugfix; on gfx906 also a 4.4× kernel win. Shared
`common/qsa_cache.py` edits must stay dtype-general (no CUDA path change); the
upstream copy has moved (103/25). Needs a model eval arm we cannot run here.

### U6 — upstream the DFlash context-KV row-0 fix · [#57](../../issues/57)

Upstream regression (#57632): the drafter's context KV is stored from row
`num_context` instead of row 0, so a prefill step never writes its first rows and
draft acceptance collapses to 1.0 on prompts above ~4k. One-line fix in
`dflash/speculator.py`, validated here (6.4k: 1.0 → 3.75–5.94/step); issue text,
diff and model-eval numbers are pre-written in [#57](../../issues/57). Human
submitter required (`AGENTS.md` §1). Ref: `UPSTREAM-dflash-context-kv.md`.

**2026-10-19 re-check (upstream/main `dde9aca41c`):** refactored, hole survives —
`propose()`'s FULL branch became `_prepare_graph_replay()` (owns
`[num_context, num_target_tokens)`) while the captured `_prepare_graph_forward()`
owns `[0, num_context)`, so the fix has the same one-line shape. Patch rebased to
current main (`/local/tmp/u6-dflash-context-kv-row0.patch`), duplicate check
re-run (none; #47930/#61261/#60174/#57032/#51581 all different), issue body ready.
Left: post it. The acceptance numbers are from the **pre-refactor** shape — say so
in the report (the persistence is code inference, not a re-measurement).

## Next — 0.35-post (v0.35.0 merge follow-ups)

### V35-1 — port the three modify/delete fork patches, then accept upstream's deletions · [#93](../../issues/93) — **DONE 2026-12-20**

Upstream v0.35 deletes `vllm/v1/worker/gpu_model_runner.py` (MRV1),
`vllm/v1/spec_decode/llm_base_proposer.py` and
`requirements/build/rocm.txt`; the fork patches all three, so the merge kept ours. Each
carries real work to port first: **Resolved 2026-12-20** — two of the three needed no port at all:

- MRV1 deleted. Its only fork patch was three `gfx906_step_timer.region` hooks; two were
  already on MRV2 and the third (`gen_draft`) is now wrapped around MRV2's single
  `speculator.propose` call site — no per-subclass wrapper needed. First reading:
  `gen_draft` = 19.38 of a 42.01 ms/step k=3 step (46 %), budget still balanced. The dead
  `batchdesc_probe.py` was removed with it.
- `llm_base_proposer.py` deleted with **nothing to port**: v0.35 removed the drafter
  metadata allowlist entirely (`Gfx906FAMetadata` never appears on the V2 path), and the
  `rocm_aiter_fa` hardening is upstreamed (the backend imports the guarded
  `vllm._aiter_ops.rocm_aiter_ops`).
- `requirements/build/rocm.txt` deleted; upstream folded it into `requirements/rocm.txt`
  and the fork's copy was only commented manual pins — the guidance moved to `running.md`
  §0 / `README.md`.

The work also surfaced a **cross-file merge bug** (`use_eagle()` removed upstream while
`arg_utils.py` still called it) that only a live serve could find; `post-merge-sweep.sh`
check 7 now guards the class. See the merge sheet. Details: the #93 comment and
`MERGE-0.35.0-review.md`.

### V35-2 — re-inspect the low-batch (`n <= 16`) ROCm GEMM routing · [#94](../../issues/94)

**Cross-target half DONE 2026-12-20**: the arm is now
`on_gfx906() and n <= 16 and bias is None`, so non-906 ROCm targets keep upstream's
contract (wvSplitK for `n <= 5` above, torch's hipBLAS otherwise). Zero local behaviour
change — gfx906 is unaffected — and the two tests that pinned the old cross-target
behaviour were **restored to upstream's assertions** rather than left adapted. Suite: 52
passed / 6 skipped.

**Still open:** measure the *gfx906* low-batch shapes (`n` 2..4 spec-draft steps, and
5..16) against hipBLAS, to decide whether the `triton_matmul` leg and the `m == 5120`
carve-out are right on this target.

### V35-4 — re-baseline the perf bands on the current box · [#95](../../issues/95)

The recorded dense-prefill (277.7 t/s) and MoE-decode (65.9-67.0) bands do not reproduce
on `main` *or* the merged line any more - both are 12-16 % under - so they are currently
a trap for merge-vs-record comparisons. Re-measure and record the host config next to
each number (logical CPUs, RAM, CPU governor, DPM/mclk state, request count), and
annotate the `~278 tok/s everywhere` line in the docs. Merge-vs-merge on the same boot
stays valid meanwhile.

### V35-3 — TP=4 serving bring-up on the merged line · [#15](../../issues/15)

Post-merge TP=4 verification is deliberately deferred: Flash-Next TP=4 is fragile on
this rig, and the intended model needs a base *beyond* 0.35.0, so TP=4 waits until after
that merge. A different model at TP=4 is an acceptable stand-in for the infrastructure
check. TP=2 is green on the merged line (dense 27B AWQ: TTFT 0.22-0.26 s, 38.05 t/s
decode, coherent; `MERGE-0.35.0-review.md`).

## Next — 0.36-post (v0.36.0rc1 merge follow-ups)

Working record: [`MERGE-0.36.0-review.md`](MERGE-0.36.0-review.md). Merged on
`gfx906/v0.36.0` (`850cfdf489`, 98 conflicts); gates green (sweep 8/8, build rc=0,
dense PPL 14.3942, TP=2 + MTP k=3 smoke PASS at **69.15 tok/s** = 1.70x over plain,
canonical client, 0.04 % order effect).

### V36-1 — land the four model patches on the 0.36 branch · [#99](../../issues/99) — **DONE 2026-12-20**

All four applied and validated on `gfx906/v0.36.0` (`a23aa2c26b` base, `993eb97f2f`,
`4ff600ccb1`, `ece9c17777`). No `create_conv_temporal_state_spec` shim is needed here —
0.36 already ships `MultiComponentSpec`. **Result: the package imports 28/29 modules**
(the miss is the CUDA-only CuTeDSL all-reduce) and `tests/models/mistral` collects
**244 tests, 0 errors**. Three lessons, all recorded in the commits:

- `git apply -3` **cannot perform a rename whose source is only staged, not committed** —
  it created the new paths and left all 12 old ones behind. #75326+#75400 were therefore
  committed first to give #75716 a pre-image.
- #75716 predates #75400, so it renames only what it knows: the 12 `amd/` modules stayed
  in `mistral_large5/`. Moved and renamed in one pass.
- The rename has a **third namespace family**, `ml5` (`get_ml5_layer_specs` →
  `get_mistral5_layer_specs`), which a `mistral_large5`/`MistralLarge5` rewrite misses — it
  cost 3 test-collection errors and 5 module-import failures before the import sweep found
  it. An import sweep of the new package is the cheap gate for this class of port.

Still worth asking upstream to cherry-pick `#75326` into `releases/v0.36.0`, as they did
for Mistral Large 4 (`fa87f894e9`). Runtime validation (first light on a real checkpoint)
stays open under #99.

### V36-2 — settle the GPTQ/Exllama carve-out as a permanent decision · [#97](../../issues/97)

Upstream #73517 deleted the stack the fork's dense AWQ path uses; it is carried
keep-ours, with four headers restored that vanished **without a conflict marker**.
Make the workaround list discoverable so the next merge cannot drop it silently.

### V36-3 — decide the QSA top-k policy on ROCm (`portable` vs aiter) · [#98](../../issues/98)

The last of the 4 remaining QSA failures, and a policy difference rather than merge
fallout: the fork deliberately pins the portable top-k on gfx906, upstream's merged
selection prefers aiter. An `on_gfx906()` guard satisfies both.

### V36-4 — merge the 0.36 **stable** increment, then promote to `main`

`v0.36.0` will land as commits on `releases/v0.36.0` on top of the rc tip (0.35.0
gained 2 post-tag pins; 0.34.0rc1 → 0.34.0 was 19 commits). Merge that increment,
re-gate, then fast-forward `main` and tag `gfx906/v0.36.0-final`.

Still open from the 0.35 train: **V35-3** TP=4 bring-up (#15) and **V35-4**
re-baselining the perf bands (#95) — the corrected TP=2 MTP/plain pair above is the
first entry, measured with the canonical client.

## Next — downstream port-back (`DodoidOfficial/project-906`)

Recon: [`RECON-project-906.md`](RECON-project-906.md). Their fork is based on one of
our own commits (`72293803f1`) and carries **213 commits / 230 files** we do not
have (`+52,380 / −1,595`), focused on DCP + concurrent serving with GLM-5.3-Flash
as the headline. Port per change with attribution (repo URL + Apache-2.0 in the
code, the README's "Ported optimizations" section, the commit message), and
**re-derive rather than apply** anything in a file we share with upstream — their
copy is pre-0.34.

### D906-1 — systematic port-back from `DodoidOfficial/project-906` · [#96](../../issues/96)

Umbrella. Recon done: inventory, method, risks and the NemoChonk open question are
in the recon doc. **NemoChonk now boots** on this rig (TP=4, 4x MI50, 26 GB/GPU) — see
D906-3 for the MXFP4 MoE kernels that made it possible. **D906-6 is DONE** — the
model now produces coherent text; see `DEVLOG-mistral5-nemochonk.md`.

**Gap decomposition 2026-12-23 (device-span ablation; CORRECTED same day — the
morning dodoid arm numbers were cache-inert, see devlog afternoon entry):** our
step ~50 ms device vs dodoid 26.8 ms at session start. All-reduces cost
~10-12 ms/step on both forks per the morning arms — **that dodoid number is
retracted** (seam never fired); re-measurement queued. Both forks are GPU-paced
(`wait_model ≈ span`); the earlier CPU/IPC-bottleneck and acceptance-gap
explanations are refuted (acceptance 0.649 vs 0.656). Full table in
`DEVLOG-mistral5-nemochonk.md` (2026-12-23). Priority order: **D906-8 (attention
path) → MoE non-kernel residual → shared AR tax (helps both forks)**.

**Progress 2026-12-23 (same methodology, med of 3, TP=4 MTP k=1):** D906-8 SHIPPED
(HIP fp8 sparse-MQA kernel, bitwise parity): c=4 106.1→147.2 tok/s, span ~50→35.3ms.
D906-9 skinny-GEMM port SHIPPED (`fp16_gemm_skinny_gfx906`, their verbatim guard,
bitwise parity): c=4 147.2→**153.4 tok/s**, span 35.3→**33.6ms**; dodoid 174.5 /
26.6ms → remaining gap **1.14x tok/s, 7.0ms span**. Custom AR measured
(`VLLM_GFX906_CUSTOM_AR=1`, their default): c=1 +9% (59.1→64.6, span 23.4→21.0ms),
c=4 neutral — default flip recommended, pending review. Widened skinny guard
DEAD-END (c=1 +1.9ms span regression, reverted; eager ratios did not transfer —
DVFS). MoE code-localization found the forks near-identical (GEMMs, router, apply,
framework forwards all equivalent); the MoE residual needs a re-price of the
moe/moe_experts arms on the current build before further ports. Details:
`DEVLOG-mistral5-nemochonk.md` 2026-12-23 entries.

**Progress 2026-12-23 afternoon (B2 baseline = new defaults):** custom-AR
default flipped ON (da623dc750, user-approved; no-env boot dispatch identical
to dodoid): c=1 **66.4** / c=4 **152.2** tok/s, span **21.0/34.0 ms** → gap to
dodoid now **1.09x c=1 / 1.14x c=4**. MoE re-price on B2 (arms nest
monotonically, all windows complete): family **18.1 ms** at c=4 = expert
kernel 5.4 (microbench-equal to dodoid) + router **1.5** (new `moe_router`
seam, c574af3227; ~0 at c=1) + **prep+copies+AR ≈ 6.0** + scaffolding GEMMs
**5.2**; non-MoE step ours 15.9 ms vs theirs 13.9 ms (valid re-measurement;
the earlier "ours faster outside MoE" claim rested on the retracted morning
number) — **~73% of the remaining gap is MoE non-kernel work, ~27% non-MoE**.
Methodology
finding: dodoid's morning `moe`/`sparse_mixer` arms were **cache-inert**
(torch compile cache replayed the production graph; seam audit prints zero)
— those numbers retracted; both boot scripts now clear
`~/.cache/vllm/torch_compile_cache` per ablation boot. Also: dodoid's
`routed_moe_overlap.py`/`all_reduce_wide_residual.py` are untracked in their
own repo → their overlap pipeline is dormant in all production boots. Next:
our `ar` arm re-price (D906-11) + dodoid `moe`/`ar` re-runs with clean cache,
then port at the prep/scaffolding residue.

### D906-6 — make NemoChonk produce coherent text · [#96](../../issues/96) — **DONE 2026-12-21**

Resolved: our own gfx906 fp16 staging in `_run_sparse_mqa` replaced the caller's
`out` with a bf16 copy, wrote the copy, and returned a third tensor while the caller
discarded it — so the attention output was never written and the model decoded from
stale allocator memory (garbage text, repeated `[THINK]`, and exactly 3 NaN out of
reclaimed VRAM). Found with a 4-second GPU microbenchmark rather than a model boot.
Regression test `tests/models/mistral/test_mistral5_sparse_mqa_fp16_out.py`; two-prompt
greedy smoke now coherent and the stage probe reports no NaN.

**Progress 2026-12-21 (b): the non-expert linears were the first defect.**

The checkpoint publishes routed experts as real OCP MXFP4 (U8 + U8 E8M0 per 32) and
**everything else as BF16 + FP32 `qscale_weight`**. Our config sent those BF16
projections down modelopt's MXFP8 path (fp8 weights + an fp8 GEMM gfx906 does not have)
merely because `params.json` carries a `quantization` block. Serving them in fp16 — as
the fork's doc describes ("the rest of the model is served in FP16") — is `3f3b39c18d`.

**Effect: the model emits real tokens now** instead of empty strings, and the NaN is no
longer immediate. Early layers are clean and finite (amax 1020–3786, i.e. fp16 outliers
but not overflow). The first non-finite value has moved to **`attn_out`** — the GDP
attention output — so the remaining defect is in the attention path.

**Instrument:** the decoder layer now has an env-gated stage probe
(`VLLM_GFX906_NAN_PROBE=1`) reporting amax/nan/inf after each stage. This was necessary
because module-level forward hooks are blind to the model's fused kernels — they are
plain functions, not Modules — which is why the first probe stopped at `RMSNormGated`
and mis-attributed the cause to the norm (its own math is fp32; see
`_fla_rms_norm_gated` / `layernorm_guard.py`, which loads as `.to(tl.float32)`).

**Not our bug, but worth knowing:** the fork's `dd18712e01` (flat indexer K cache read as
16x16 preshuffled) is a *long-context* defect — below 2048 tokens the top-k keeps every
token, so short prompts behave normally. Our NaN is at a 27-token prompt, so it is a
different fault; that layout fix is still worth porting before long-context work.

**Progress 2026-12-21 (c): the NaN is inside the sparse (DSA) attention call.**

The stage probe now labels each layer, and the trace is unambiguous:

```
[STAGE] Mistral5DecoderLayer#0  attn_residual_write  amax=1077  nan=0
[STAGE] Mistral5DecoderLayer#1  attn_residual_write  amax=1014  nan=0
[STAGE] Mistral5DecoderLayer#2  moe_update           amax=3970  nan=0
[STAGE] MistralSparseMQAAttention#3  dsa_attn_out    amax=nan   nan=3   <- first NaN
[STAGE] MistralSparseMQAAttention#3  dsa_o_proj      amax=nan   nan=3072
```

Layers 0–2 (GDP) are clean and finite. The first NaN is in layer 3 — the first
**sparse** layer — at `self.attn(q, k, v)`, and only **3 elements** of it. `dsa_q`,
`dsa_k`, `dsa_v` and the indexer's top-k buffer never trip, so the projections, the
norm, the MoE and the indexer are all exonerated; `dsa_o_proj` and every later stage
are propagation. So the fault is in `SparseMQAImpl.forward` →
`triton_sparse_mqa_fp8_fwd` over the fp8 DS MLA KV cache.

Three elements is a small, specific corruption, not a systemic one — the shape of a
wrong or uninitialised read rather than an arithmetic overflow (in fp16 the ceiling
is 65504 and the clean layers sit at 1014–3970). Prime suspect: an E4M3 byte that
decodes to NaN — `e4m3fn` reserves exp=1111/mant=111 for NaN, and the read path
(`_read_half` in `sparse_mqa_triton.py`) does a bitcast-and-multiply, so a
never-written byte gives NaN rather than garbage-but-finite.

**Progress 2026-12-21 (d): the NaN is produced by the sparse-MQA kernel itself, and the
selection feeding it is near-empty.**

Probing inside `SparseMQAImpl.forward` (the call that produces the first NaN):

```
[MQA] tokens=4 topk=2048 idx_min=-1 idx_max=38401 idx_neg=8186 rows=24530304
      cnt_min=1 cnt_max=2 cnt_mean=1.5
[MQA] sampled=6 k_nan_bytes=0 k_zero=0 scale_nan=0 scale_zero=0
[STAGE] SparseMQAImpl#3 mqa_out amax=nan nan=3
```

Three things follow:

1. **The kernel is the producer, not its inputs.** `mqa_out` carries the same 3 NaN as
   `dsa_attn_out`, and the referenced KV rows are **clean**: no e4m3fn NaN bytes
   (0x7F/0xFF) in the 256-byte K region, and no NaN or zero fp32 scales in the
   16-byte tail at byte 512. So the uninitialised-KV-byte theory is dead.
2. **The selection is nearly empty.** Only 6 of 4x2048 = 8192 index slots are >= 0;
   every other one is **-1**, and the kernel is told `topk_length` of 1-2. Counts do
   vary run to run (32/33/34, 3/4/5, and the 1-2 above), but a query attending to
   1-2 KV entries at 27 tokens of context is not attention - it is the mechanism
   behind the degenerate `[THINK]` output.
3. **A near-empty masked softmax explains the NaN**: with so few valid entries, a
   row whose entries all mask out gives `softmax` over an all-`-inf` vector, which is
   NaN. The signature is stable (always exactly 3 elements, across sparse layers).

**Progress 2026-12-21 (e): the near-empty selection is in the fp8 indexer path, and
the fork's indexer-layout fix is MISSING from our tree.**

Probing `_bf16_indexer` (the `keep`/`-inf` selection) produced **no output at all** -
so that is not the path in use. The checkpoint sets `dsa.fp8_indexer: true`, so the
running path is:

```
mistral5_amd_indexer_k_cache_write(k, cache, prefix, k_amax_floor)
mistral5_amd_indexer_q_quant_scale(q, weights, ...)   -> q_fp8
self.indexer_op.forward_hip(hidden_states, q_fp8, None, scaled_weights)
```

**And the cache-layout defect their `dd18712e01` fixes is present here:**

- our `_cache_indexer_k` writes the indexer K cache **flat**
  (`tl.store(block + pos * DIM + cols, ...)`, token-major, scales in a per-block
  tail);
- `indexer_cache_preshuffled` appears **nowhere** in our tree, so the reader keeps
  the `getattr(k_cache, "indexer_cache_preshuffled", True)` default and addresses
  those flat rows as if they were the 16x16 SHUFFLE layout that GLM's kpool and
  DeepSeek's `indexer_k_quant_and_cache_triton` writers produce.

Their fix is three files: `rocm_aiter_mla_sparse.py` (thread a `preshuffle`
parameter through the gfx906 logits kernels, log it, and make `cache_layout="NORMAL"`
when the rows are flat), `sparse_attn_indexer.py` (read the flag off the cache and
pass it down), and the model's cache module (declare
`indexer_cache_preshuffled = False`). Ours also needs the flag on
`MistralIndexerCache` in `amd/indexer.py`.

**Honest caveat:** their documented symptom is a *scrambled* selection above
`dsa.topk` (2048) with short prompts behaving normally, whereas ours is a
*near-empty* one (1-2 valid of 2048) at 27 tokens. A layout mismatch gives
wrong-but-finite scores, not the `-inf` implied by `-1` entries, so the layout bug
is real and must be fixed, but it may not be the whole explanation of the empty
selection. Port it, then re-run the `[MQA]`/`[IDX]` probes to see what moves.

**Progress 2026-12-21 (f): BOTH of the last two leads are retracted. Read this before
acting on (e).**

**(e) was wrong: we do not lack the layout contract - we spell it differently.**
Grepping for their *identifier* (`indexer_cache_preshuffled`, absent) is not the same
as grepping for the *capability*. Our 0.36 merge already landed the same contract:
`cache_layout` (`"NORMAL"` = block-flat, per `_indexer_k_is_c4a_block_flat`), plus
`indexer_k_cache_is_shuffled(block_size)` and `_unshuffle_indexer_k_values`, whose
docstring states the goal verbatim: *"so a writer and its readers cannot disagree on
the layout."* And it is **declared on the path that actually runs**:

- fp8 `SparseAttnIndexer(...)` in `Mistral5Indexer.__init__` - `cache_layout="NORMAL"`;
- the bf16 `_BF16IndexerMetadata` builder - `cache_layout="NORMAL"`.

Their `indexer_cache_preshuffled = False` is the v0.32-era spelling of our
`cache_layout="NORMAL"`, on the same reader, for the same flat writer. **Do not port
it** - it would add a second, overlapping layout contract and a redundant
`preshuffle` kwarg on kernels that already carry a `LAYOUT` constexpr. This is the
identifier-vs-capability error, the same class as the `ml5` namespace miss.

**(d) was also wrong: the selection is not near-empty, it is correctly causal.**
The counts ran 1,2,3,4,5,32,33,34 across calls, and the 4-token call carried **6**
valid indices in total - `sum([1,1,2,2]) = 6`. Position 0 sees 1 predecessor,
position 3 sees 2: that is causal masking, exactly as it must be, and the `-1`s are
the expected padding for `keep = 2048` against a ~27-token context. The earlier
`-inf`/`-1` reading was additionally drawn from the **bf16** branch, which does not
execute under `dsa.fp8_indexer: true`, so it said nothing about the fp8 path anyway.

**Net after the retractions - a tighter problem than before.** Given a *clean*
selection and *clean* KV bytes (no e4m3fn NaN, no NaN/zero scales), the sparse MQA
kernel still emits exactly **3 NaN elements**. Both data-plumbing explanations are
dead, so the fault is in the kernel's own math or its masking - the standing
candidate is the all-masked-row softmax (all `-inf` -> NaN), and with it the
fp8 dequant/scale path. The one item worth taking from their commit is
diagnosability, not code: they log `preshuffle=%s` beside the kernel-selection line,
while our layout decision is invisible at runtime - which is exactly why this took
several boots of guessing. Worth adding here on its own merits.

Instrumentation: `amd/_dbg.py` + probes in `amd/model.py`, `amd/gdp.py` and
`amd/sparse_mqa.py`, gated by `VLLM_GFX906_NAN_PROBE=1` and wrapped so a diagnostic
cannot kill the run. **REMOVED 2026-12-21** (`a09ef5b3c1`; a dead `_NAN_PROBE` line and
its `import os` were missed then and removed in `4dac1c1bc5`'s follow-up). D906-6 is DONE.

### D906-7 — the decode step is dominated by the GDP mixer's eager break · [#96](../../issues/96) — **SUPERSEDED 2026-12-23 (device-span ablation)**

~~Measured by ablation (interleaved serve A/B/A, `_ablate_measure.py --min-steps 60`): the GDP
mixer is **~40-46 ms of a ~57-64 ms PIECEWISE step** (~70 %); removing all 28-29 MoE layers
moved ~0-2.6 ms and 200 all-reduces moved nothing, so the step is not set by captured kernel
throughput.~~ **REFUTED 2026-12-23**: that ablation read tok/s, which acceptance changes
confound (ablating the mixer craters acceptance, so tok/s falls even when the step gets
cheaper). Re-priced with the device-span step timer (CUDA-event bracket, commit
`7863b402b3`): the `gdp_mixer` arm moves span only **~2-4 ms** (46.4-49.6 vs 49.5-51.1 ms
baseline). Caveat: our seam sits inside `_forward_core` and prices only the recurrent/conv
inner work — the whole-mixer price (qkv+o_proj incl.) is unpriced on our side; dodoid's
model-level seam prices the whole mixer. The step is GPU-paced but **not** by the GDP mixer:
the dominant families are the MoE (~22 ms ours vs ~10 ms dodoid) and the sparse-MQA
attention mixer (~19 ms ours vs ~10.2 ms dodoid) — see D906-8. See
`DEVLOG-mistral5-nemochonk.md` (2026-12-23 entries).

### D906-8 — port the sparse-MQA attention path (largest family gap) · [#96](../../issues/96) — **DONE 2026-12-23 (HIP fp8 decode kernel shipped)**

Device-span ablation (matching model-level `sparse_mixer` seams both forks, commit
`46a0b909ec` on ours): our attention mixer costs **~19 ms/step** (span 30.9 vs ~50 ms
baseline) vs dodoid **~10.2 ms** (16.6 vs 26.8) — a **~9 ms gap, the single largest
family gap**. Their implementation is 3.6x our file size (`sparse_mqa_triton.py`) and
their boot logs a HIP fp8 paged-MQA logits indexer kernel
(`fp8_paged_mqa_logits_gfx906_v2` via `rocm_aiter_mla_sparse.py`) that ours lacks.
Scope the port: indexer kernel, paged MQA kernel dispatch, o_proj arrangement. Gate:
serving A/B at c=1/c=4 with the consistent-prompt script + span delta. See
`DEVLOG-mistral5-nemochonk.md` (2026-12-23).

**Resolution:** the gap was ONE kernel, not the backend machinery. Ported dodoid's
`csrc/rocm/sparse_mqa_fp8_gfx906.cu` (MIT, wave64 HIP, native fp16 dot2 + in-kernel
e4m3fn dequant) with op registration and a guarded dispatch wrapper in
`amd/sparse_mqa.py` (env `VLLM_GFX906_SPARSE_MQA`, default on, per-call Triton
fallback) — a drop-in at our existing fp8_ds_mla call site, no cache-default change.
Bitwise-identical outputs vs their prebuilt .so; serving: c=4 **106.1→147.2 tok/s**
(dodoid 174.5), c=1 35.1→59.1 (dodoid 72.1), span c=4 ~47-51→**35.3ms** (dodoid
26.6ms) — ~60% of the span gap closed; acceptance 0.649→0.665, QA intact. The indexer
kernels were measured and rejected (µs-scale both sides; their topk is slower than
upstream at short ctx). Their fp16 HIP variant is compiled in but unwired (needs a
float16 cache; fp8 HIP ≈ fp16 HIP so not worth the footprint). Full entry:
`DEVLOG-mistral5-nemochonk.md` 2026-12-23 "Microbench v2 correction + D906-8 port".

### D906-2 — port the custom all-reduce (one-shot / two-shot pull) · [#96](../../issues/96) — **DONE 2026-12-20**

Ported on `gfx906/v0.36.0-custom-ar` and **validated on this box**: with
`VLLM_GFX906_CUSTOM_AR=1` the engine logs `Using ['CUSTOM', 'PYNCCL'] all-reduce backends
… for group 'tp:0'`, the output is **byte-identical** to the RCCL arm (`out_sha1`
`41b7f6cfae46`, 3/3 reps — so no silent-zero path), and decode is **45.5 vs 40.75 t/s =
1.118×** (TP=2, dense 27B AWQ, 256 tokens). Their 8.7× is an 8-rank figure at a larger
payload. Default stays **OFF** here until it is measured at more shapes; their tree
defaults it on.

The port exposed and fixed a latent crash: `RocmPlatform.is_fully_connected` indexed
`amdsmi_get_processor_handles()` unchecked, so on a broken-amdsmi boot the first
custom-AR query killed the engine with `IndexError` (amdsmi was `NOT_INIT` on this
boot); it now fails closed, leaving collectives on RCCL.

Still open: TP=4 measurement, and a wider payload sweep to pick between `2stage_pull_fused`
and `1stage_pull` (theirs cross over at ~32 KiB).

### D906-3 — evaluate the W4A8 kernels + load-time requant hook · [#96](../../issues/96) — **MoE half DONE 2026-12-20; W4A8 bench-ported, not wired**

The W4A8 kernels are ported and measured (`ab757b80d1`): `w4a8_single_gemm_gfx906` is 2.5-4.2x
faster than fp16 at production shapes, but the win lands on the ~9 % byte effect, not the gap, so
it is not the priority while D906-7 is open. Wiring needs the `gfx906_quant_w4a8.py` requant hook.
Their sparse-MQA HIP kernel is deliberately **not** ported (ours is faster per layer).

The **MoE** half is ported and is what got NemoChonk to boot: `gfx906_dot4.h` +
`mxfp4_moe_gfx906.cu` give a W4A16 decode path (half2 LDS LUT + `v_dot2_f32_f16`) and a
**W4A8** grouped prefill path (`v_dot4_i32_i8`), reading the packed MXFP4 checkpoint
layout directly — no requantization at all. Wrapped by
`quantization/gfx906_mxfp4.py`, which also carries a pure-PyTorch dequant reference
(`VLLM_GFX906_MXFP4_MOE_MODE=ref`) for A/B against the kernels.

NOT ported yet: their **dense/linear** W4A8 (`w4a8_single_gemm_gfx906`, the
`gfx906_quant_w4a8.py` load-time requant hook) and the sparse-MQA HIP kernels
(`sparse_mqa_fp8_gfx906.cu`) — we currently take the Triton sparse-MQA path with a
bf16 cast instead.

### D906-4 — survey the decode/prefill kernels and tooling · [#96](../../issues/96)

M4/M5/M6 + M7 crossover dispatch, `mla_multitoken_gfx906`, `moe_m9_full_gfx906`,
`fp16_gemm_skinny_gfx906`, streaming/tiled top-k; plus 38 `tools/gfx906_fence`
files and 19 `benchmarks/kernels/gfx906/*`. Take the tooling cheaply; measure each
kernel before porting it.

### D906-5 — assess DCP against the core-file policy · [#96](../../issues/96)

~4× KV capacity over plain TP4, but it edits `vllm/v1/core/*` and the scheduler.
Decide scope after D906-2/3, and do not start from their pre-0.34 diff.

### D906 porting session 2026-12-22 — four features ported and MERGED

Four features ported from dodoid project-906, each with its own devlog.
**All merged to `gfx906/v0.36.0-custom-ar` on 2026-12-23.** All default OFF.
**None benefit NemoChonk** (MXFP4 path, DCP=1, CPU/IPC-bound) — they
target other models or deployment scenarios.

| Feature | Status | Default | Benefits |
|---|---|---|---|
| W4A8 MoE prefill | **MERGED**, build verified | OFF | Qwen3.5-35B-AWQ (flagship) |
| FP16 MoE GEMV | **MERGED**, syntax-verified | OFF (fixed from dodoid's ON) | Unquantized FP16 MoE models |
| DCP gfx906 | **MERGED**, module only | OFF | Future DCP>1 (AITER blocker) |
| Mixed windows | **MERGED**, A/B measured | OFF | Mixed workloads (NEUTRAL) |

Devlogs: `DEVLOG-d906-w4a8-moe-prefill.md`, `DEVLOG-d906-fp16-moe-gemv.md`,
`DEVLOG-d906-dcp-gfx906.md`, `DEVLOG-d906-mixed-windows.md`.

**Key findings:**
- W4A8 prefill: benefits Qwen3.5-35B-AWQ (all gates pass: group-128, N%512==0,
  BM=8). Build verified — symbol in `_rocm_C.abi3.so`.
- FP16 MoE GEMV: critical `topk_ids=-1` padding guard fix applied (IMA
  prevention). Default changed from dodoid's ON to OFF — unvalidated on our fork.
- DCP gfx906: **AITER precedence blocker** — `ca_comm` is None when AITER
  custom AR is enabled (default on ROCm). Needs `VLLM_ROCM_USE_AITER_CUSTOM_AR=0`.
  Call-site wiring deferred (DCP=1 in our deployment).
- Mixed windows: A/B measured **NEUTRAL** — ~7% TTFT improvement offset by
  ~4-9% decode throughput cost. Consistent with CPU/IPC-bound bottleneck.

## Next — 0.30-post and 0.31

### QSA-FN-10 — next tester measurement list · [#5](../../issues/5)

Prefill breakdown, MTP depth k=2/3/4, long-context quality, drafter graphs,
prefix caching at 147k — one ~30 min session on the tester's box.

### QSA-FN-11 — adopt upstream's official PLE CPU offload · [#6](../../issues/6)

Blocked on a 0.30.1-based line (`vllm-project/vllm#57497`). Verify
`VLLM_PLE_CPU_OFFLOAD=1` engages with the tiny rig, port #57497's AMD half,
validate on the real checkpoint, then delete the bespoke mmap path.

**2026-12-12 — the upstream side has moved; restated.** #57497's AMD half landed
as **`e2414ec1db` "Use fused PLE Triton kernels on the AMD backend" (#60021)**,
which is in v0.33.0, v0.34.0 and upstream/main alike. Upstream's amd PLE now has
`engram_config.cpu_offload`, `weight.is_pinned()`, `supports_prefetch` and a
dedicated pinned-UVA op (`qwen4_exp_amd_ple_ngram_embedding_pinned`), plus
sequence parallelism (`amd/ops/sequence_parallel.py`), fp8 shards and
`qsa_indexer.py`. **What upstream still lacks on the amd path is disk
streaming:** #59958's `disk_offload` is nvidia-only (`nvidia/ngram_embedding.py`,
+264) and the `common/` delta is only the `bind_file_shards` hook. So on this box
"adopt upstream" means **porting the mmap onto that seam**, not deleting the
fork's path — and doing so also inherits upstream's amd work the fork currently
forgoes (SP, fp8, prefetch).

**The acceptance suite already exists.** Upstream's
`tests/models/qwen4_exp/test_ple.py` fails **24** cases against the fork's
pre-#60021 amd PLE — `test_fused_conv_correctness[amd-fused-*]`, the fp8
shard-load cases, the pinned-prefetch cases and the compile/cudagraph writeback
cases. Those 24 are the definition of done for this item.
**Gate:** 24 green on gfx906 + the PPL gate.

### U30-1 — Nemotron-H: separate/quantized MTP lm_head + latent-MoE TP>1 AR · [#12](../../issues/12)

Re-run the Nemotron TP=2 decode A/B on the 0.30 base; confirm the lm_head loads
and whether #52301's ~13 % skip fires under EP. **Gate:** decode t/s + PPL
26.96–27.02.

### ~~U30-2 — persistent top-k on low-shared-memory GPUs~~ · [#13](../../issues/13) · PARKED

Closed 2026-10-26: the census answered the question and the remainder is
unreachable here. gfx906's 64 KiB LDS cannot take `sampled_topk` (needs ≥144 KiB
optin) or `FilteredTopK` (≥128 KiB), so the chunked cooperative
`persistent_topk_kernel` runs on **every** call (8/6/5 CTA groups per 64k-column
row for rows ≤4/≤8/>8) rather than the single-pass large-LDS paths. That is
device-inherent, not a bug. Reopen **only** when a QSA checkpoint is servable
locally — then attribute the indexer's share of a 64k decode step (ms/step,
mclk 1000) and decide whether a 48 KiB single-pass variant pays. Ref:
`DEVLOG-u30-2-persistent-topk.md`.

### ~~U30-3 — W4A16 packed zero-points for Gemma-4 AWQ~~ · [#14](../../issues/14) · CLOSED 2026-10-31

Evaluated, non-applicable: the MoE checkpoint has **no** zero points (symmetric), and
the dense asymmetric one must stay on Exllama — forcing the Triton WNA16 rail where
#54965 lives measured **2.8 t/s vs 25.7** (9.2x slower). Ref: `DEVLOG-gemma4-dense.md`.

### GEMMA4-31B-SCALE — prefill at length and B=4 do not scale · [#78](../../issues/78)

TP=2 has the capacity (231k-token pool at maxlen 131072) but prefill falls
383 -> 200 -> 142 -> **91 tok/s** at 3.8k/16k/31k/62k tokens (Triton attention on
all 60 layers, no custom FA possible for hd 512) and B=4 aggregates **20.6 t/s**,
below the 27.7 t/s single request. Port upstream **#60317** first (it targets
exactly these shapes), then attribute B=4 per kernel.

### KVLAYOUT-2 — packed-KV `auto` gate is capacity-only · [#75](../../issues/75)

`GFX906_FA_PACKED=auto` decides on predicted capacity gain alone; on
window-dominated hybrids (gemma-4: 25/30 layers window 1024) the packed/Q8 read
path costs 30 % of short-context decode and ~9 % at 2 k against the alias layout
(measured 2026-10-31, `DEVLOG-gemma4-attn-backends.md`). Decide whether `auto`
should consider the window fraction, or take a per-family override; the
documented stopgap is `GFX906_FA_LEGACY=1` for decode-heavy gemma-4.

### TP-1 — TP-scaling probe (prefill + decode vs TP) · [#15](../../issues/15)

TP=2 is the ceiling on 2× MI50. Two wedge-light TP=1 loads at pp ∈ {32768,
65536} × tg 256, greedy and MTP k=3; the 120k point does not fit TP=1. **Gate:**
prefill TTFT ratio + long-ctx decode scaling vs the recorded TP=2 anchors. Ref:
`ttft-prefill-stall.md` §13.11.

### FA-COVER-2 — remaining CUSTOM-FA coverage classes · [#16](../../issues/16)

`FA-COVER-1` mapped the fallbacks and shipped the guard + head-size padding;
what remains is the **text-path head-dim padding** (61 census rows), attention
sinks (72) and encoder attention (36). Ref: `DEVLOG-fa-coverage.md`,
`tools/fa_coverage.py`.

### MBT-1r — residual own-context per-token KV streaming · [#17](../../issues/17)

FIX-H2 cut the B=4/120k wall 75.3 → 44.8 min; the residual ~1.2 ks slope is the
own-context per-token streaming. Also re-anchor the published B=1 prefill sweep
(one point, 64k). Ref: `ttft-prefill-stall.md` §13.14/§13.16.1.

### MTP-1b — remaining Qwen3.8 MTP optimization opportunities · [#18](../../issues/18)

Candidate list cross-checked against `DEAD-ENDS.md` and the spec-decode / FA
dev logs (2026-09-27; full table in the issue). **Covered, do not re-open:**
SYV-2 (our n-gram/prompt-lookup drafter probe is a 0.68× dead-end; the
block-extension form is SYV-12, parked) and SYV-9 (the FA already runs int8 Q8
K at full rate; the Q-side is C6, rejected; the format upside is M6 Part C,
refrigerated). **Partial:** CAT-2 (GQA head packing already shipped; only
head-dim Split-D remains) and J2G-5 (a tuned AMD_GFX906 MoE config already
ships in-tree). **Not applicable:** CAT-4 (the source XQA change has no
counterpart; wide aligned loads are already our latency-hiding rule). **Open:**
SYV-7b, CAT-5, CAT-6 (profile first), J2G-2/3/4/6/7, and SYV-11 + CAT-3 — the
last two blocked by the custom FA's fp16-only `supported_kv_cache_dtypes`.
`MTP-1a`/`MTP-1b-0` are closed (k=2 wins at long context once the `kv_split`
clamp is fixed).

### MTP-1c — dynamic MTP depth / per-request policy · [#19](../../issues/19)

Design work only until MTP-1b shows a real remaining static win; the fork's
dynamic-SD keys on batch tokens, not context length. **Gate:** beat the best
static config on a mixed-context workload.

### C5 — fuse the shared-expert chain · [#21](../../issues/21)

One chain kernel removes two launches per layer (~150–250 µs after the
critical-path discount). Bit-correctness + serving A/B. Ref:
`DEVLOG-moe-m1-sprint.md`.

### N2 — B>1 FA direct store · [#22](../../issues/22)

Store directly into `[B,Hq,D]` for batched single-token decode; B=1 is already
copy-free. Ref: `DEVLOG-fa-attention.md`.

### ~~INT8-PACKED-1~~ · [#23](../../issues/23) · CLOSED 2026-10-26

INT8 W8A16 27B serves and gates (chat gate confident, 13.43 t/s at pp2048/tg256 —
the expected ~2x weight-byte cost vs AWQ-INT4's ~25.6). The MTP `embed_tokens`
wiring gap is fixed but latent: this checkpoint has zero `mtp`/`draft` keys, so
the DFlash2-INT8 pairing arm needs a checkpoint that ships a drafter.
Ref: `DEVLOG-int8-packed.md`.
### MUSE-2 — Muse-Glimmer + official DFlash assistant · [#25](../../issues/25) — **closed 2026-10-19**

B=4 measured (acceptance **2.95**, same distribution as B=1; aggregate decode
**60–62 t/s** vs 39–43 at B=1, wall 23–28 t/s with a 10–13 s TTFT), TP=1
**infeasible** — every knob fails at load on the drafter's 2.51 GiB embedding
(`qwen3_dflash.py:822`), so TP=2 stays the shape — and the
`TORCHINDUCTOR_DYNAMIC_SCALE_RBLOCK=0` workaround is dropped: stock Triton 3.8.0
needs neither, verified in-process with a cold cache. Refs:
`DEVLOG-muse-glimmer.md`, `DEVLOG-fa-noncausal.md`.

### FA-STRUCT — remaining FA decode headroom (structural) · [#28](../../issues/28)

KV re-read elimination across q-tiles (~6–9 %), online-softmax rescale batching
(~2.5–4 %), and the PPL-gated M6 Q4-KV bet, plus four housekeeping items.
Ref: `DEVLOG-fa-verify-sq8.md`, `DEVLOG-fa-kernel-batches.md`.

### GEMMA4-MOE — remaining MoE levers for gemma-4 · [#77](../../issues/77)

The 26B-A4B decode step is ~50 % MoE (measured 2026-10-31, `DEVLOG-gemma4-moe.md`).
Ranked: the **v2 M=1 tile for gemm1** (the kernel's `output_topk == 0` epilogue
already exists, only the dispatch gate blocks it), a **2-wave x NPT=2** sweep for
K=704 (the plain 2-wave variant measured -2.6 %), then C5 (#21) / C7 (#29) /
routing attribution.

### C7 — persistent/cooperative MoE block · [#29](../../issues/29)

Verify HIP cooperative-launch support and resident-grid capacity on Vega 20
first; follows C1–C3.

## Next — 0.32-post (ports mined from upstream v0.32.0)

Release basis: `RELEASE-0.32.0-final.md`; resolution record:
`MERGE-0.32.0-review.md` §4 (porting opportunities) and §5 (breaking changes).
Closed from this train already: P32-1 (#60), P32-3 (#62), P32-4 (#63),
P32-6 (#67), P32-7 (#65), P32-8 (#66), P32-2 (#61), P32-10 (#70), and the
two load failures P32-9 (#68, #69).

### P32-2 — adopt upstream's int4/int8 per-token-head KV · [#61](../../issues/61)

#56198 / #57057 rework KV dtype so per-token-head formats become cache
*formats*. Supersedes LAB-5's plan, and is now also the home for the packed
cell as a first-class format (see P32-1's close). Gate: PPL within the probe's
spread + a served capacity/payload A/B.

## Next — 0.31-post (ports from `0c33/mi50-vllm-lab`)

Recon: `RECON-mi50-vllm-lab.md`. Ported already: the fp16 residual rescale
(`cc9e994ac9`), the non-causal sliding window (`3161af4cda`) and the
`triton_attn` `getattr(..., None)` form (`a7b29d3c4c`). Every port keeps the
attribution rule: repo URL + license in the code, the README's "Ported
optimizations" section, and the commit message.

### LAB-5 — int8 per-token-head KV 200k agent profile · [#49](../../issues/49)

`KV_DTYPE=int8_per_token_head` + TRITON_ATTN + 128 softmax segments, 204800 ctx,
one long sequence, prefix caching on. The `triton_attn` half is in; decide
whether int8 KV is worth it on 32 GB cards.

### ~~LAB-6 — per-region step timer~~ · [#50](../../issues/50) · DONE

Adopted 2026-10-26: `vllm/gfx906_step_timer.py` (opt-in, graph-safe, ~0.3 us/step).
First reading is negative and useful — host prep (`prep_inputs` + `attn_metadata`)
is **~1 % of an MTP k=3 step** (0.9 ms of 95 ms), so the step is GPU-bound.
Hooked on both runners after the gate caught V1-only hooks reporting zero.
`gen_draft` (V2: `speculator.propose`) and the forward call stay unaccounted on
V2. Ref: `DEVLOG-step-timer.md`.

`prep_inputs` / `attn_metadata` / `ctx_kv` / `gen_draft` ms/step regions — the
resolution our spec A/Bs keep missing. Only if graph-safe and <1 % overhead.


## Later / backlog

### NEMO-TTFT — long-context TTFT/prefill campaign · [#102](../../issues/102)

Characterized 2026-12-24 (devlog `DEVLOG-mistral5-nemochonk.md` follow-up 4):
decode is healthy at all context lengths (23 ms/step @2.7k, 28 ms @34k); the
client-timeout cause is TTFT — 34,207-token prompt → 55.4 s idle / 129.8 s
under load (~617 tok/s), prefill chunked at **2048 tokens forced by the
spec-decode settings** (boot-log warning suggests raising
`max_num_batched_tokens`). **Update (follow-up 5): prefix caching flipped ON
in the 256k boot (v18) — repeat-prefix TTFT 57.4 s → 1.8 s (32x), needle 3/3
under cache reuse; multi-round agent traffic now only prefills the suffix.
Cold single-prompt TTFT unchanged.** **Update (follow-up 6): prefill A/B vs
dodoid, client-measured, matched configs, clocks pinned — TTFT ours vs dodoid:
1,999 tok 1.735 vs 1.569 s (1.11x); 7,959 tok 8.124 vs 6.566 s (1.24x);
33,810 tok 53.537 vs 30.070 s (1.78x). Gap widens with context → the loss is
in the context-dependent component (indexer full-context scan + sparse-MQA
prefill path), not per-token GEMM/MoE. Port candidates: (a) their
shared-bf16-workspace prefill dequant with crossover
(`_ROWS_PER_PREFILL_QUERY=256`) vs our per-query fp8 Triton; (b) their fused
indexer Q-quant+scale+topk-clear kernel vs our separate `topk.fill_(-1)` +
`torch.topk` over full-context logits; (c) long-context decode gap (67 vs
50-52 t/s @34k, same family).** Next: isolate with `gfx906-op-inventory` +
microbenches at production geometry (D906-8 pattern), then port the winner.
Also open: (1) A/B `max_num_batched_tokens=8192` vs the spec cap
(cold-prefill win); (2) pi client-side first-token timeout config;
(3) MTP drafter prefill overhead (~10-15% of chunk time,
`gen_draft` 0.3-0.44 s/chunk). **Update (follow-up 7, 2026-12-24 late):
8192 A/B done — DEAD-END (1.6-1.7x worse; 2048 was our own boot flag, not
spec-forced). Root cause found via a new env-gated phase timer
(`VLLM_GFX906_PHASE_TIMER=1`): gfx906 prefill scored the indexer with the
pure-torch reference (`fp8_mqa_logits_torch`, [H,M,N] fp32 with 32 padded
heads + hundreds of slices). Ported dodoid's `fp8_mqa_logits_tiled`
(`VLLM_GFX906_MQA_LOGITS_TILED`, enabled in the production boot script):
34k TTFT 53.5 → 38.9 s (-27%), gap to dodoid 1.78x → 1.29x, QA 4/4,
needle 3/3. Numerics caveat flagged (fp32 accum can flip ~3% near-tie
top-k selections). Remaining 1.29x unattributed (gather, top_k_per_row,
MoE/GDP prefill); decode-side candidate: their v2 paged HIP logits kernel
(`fp8_paged_mqa_logits_gfx906_v2`) for the 67 vs 50-52 t/s @34k decode gap;
1024-token chunks untested.** **Update (follow-up 8, 2026-12-25): attribution
campaign with op-internal phase sub-tags (eager diagnostic boot, tiled ON,
clocks pinned) — prefill `idx_logits` 9→126 ms/call linear in ctx (~10.4 s of
40.9 s eager TTFT), gather/topk small (HIP top-k port deprioritized); decode
`idx_dlogits` 0.20→0.70 ms/call ≈ +5.6 ms/step = the decode gap. Root cause
for both: our `n_heads_padded = max(32, …)` puts 28 zero heads through the
logits kernels (8× waste) where dodoid pads only for DeepGEMM (Hopper/
Blackwell-only) and runs H=4 on gfx906. Fix designed (platform-aware padding
+ decode-kernel head-loop restructure), awaiting validation boot; v2 HIP
kernel stays parked unless post-fix decode still gaps.** **Update (follow-up 9,
2026-12-25): de-padding fix SHIPPED (`0b30222f94`) — platform-aware
`n_heads_padded` (gfx906 → 4) + decode-kernel per-head mul-reduce branch for
NUM_HEADS<16. Standalone: prefill tiled kernel bit-identical, 6.5x @34k;
decode kernel top-k overlap 1.0000, 3.1x @34k. Engine (same protocol as the
A/B arms): TTFT 1.565/6.563/**29.97** s vs dodoid 1.569/6.566/30.07 —
**prefill parity at all lengths**; decode @34k c=1 63.9-65.7 vs dodoid
66.8-67.0 t/s (~97%, was 81%). QA 4/4, needle 3/3 @33.9k. Open: README
c=1/c=4 records pre-date the fix; c=4 long-ctx decode re-measure needs a
staggered-start probe design; v2 HIP kernel parked; 1024-token chunks.**

### LING-1 — Ling-3.0-tiny onboarding (L1–L5) · [#30](../../issues/30)

`BailingMoeV3ForCausalLM`, ~7.5 B BF16: load, profile, then decide on a W16A16
expert kernel, routing specialization and the KDA/MLA workstreams. Stop rule: a
hard MLA/KDA blocker parks Ling.

### NH-LEFT — Nemotron-3.5-Lightning leftovers · [#31](../../issues/31)

NH-4 default flip (after a non-GEMV-bound config), NH-2′ M≤6 revival, NH-6,
TP=2 validation, the batched fp32 GEMV, and the 6 GQA layers on ROCM_ATTN.
Ref: `DEVLOG-nemotron-h.md`.

### HK-1 — drop the legacy env sourcing from `/local/git/AGENTS.md` · [#27](../../issues/27)

In-repo recipes are done; the remaining edit is the protected file plus the
session `canary.sh` line.

### ~~GEMMA4-1f — templated reference gate for Gemma-4 / Muse-Glimmer~~ · [#24](../../issues/24) · CLOSED 2026-10-26

`ift_chat_gate.py` is the gate (`a349f0cdda`): `BENCH_SAVE_REF`/`BENCH_REF`,
top-1 exact + <= 0.5 nats, verified in both directions.

### ~~GEMMA4-TP2 — dense 31B at TP=2~~ · done 2026-10-31

TP=1 was capacity-dead (6,274-token pool); TP=2 gives 106,083 tokens at maxlen
32768, 383 tok/s prefill (2.2x) and +52 % decode at 2 k. Ref:
`DEVLOG-gemma4-dense.md`.

### GEMMA4-3 — dense MTP is a measured 2x loss · [#76](../../issues/76)

Acceptance is fine (2.35 at k=2) but a k+1-row verify step costs ~3.7x a greedy
step, so MTP runs at 0.46-0.54x. Needs a per-kernel attribution (rocprofv3)
before any q_len>1 work is worth doing. Ref: `DEVLOG-gemma4-dense.md`.

### UPR-1 — upstream queue (vLLM): U1–U5 · [#32](../../issues/32)

fastsafetensors GDS fallback, hipify in-source guard, GemmaRMSNorm fused
dispatch, asymmetric W4A16 qzeros repack, review hardening. Human owner + §1
duplicate checks per item.

### UPR-2 — upstream queue (ROCR/TheRock): ROCR-1, ROCR-2 · [#33](../../issues/33)

`IPCRecvHandle` EOF spin and the EventPool permanent allocation latch. Ref:
`cpu-stuck-threads.md`.

### UPR-3 — report upstream: top-k kernel memory corruption above width 8192 · [#37](../../issues/37)

`top_k_per_row_decode` (runtime `topK`) raises an illegal memory access at selection widths
12288/16384 instead of a clean error; 8192 is verified good, so upstream's `{512, 2048}`
config rule is hiding a safety limit behind a geometry reason. Evidence in
`DEVLOG-wht1-qsa-topk.md`.

## Standing requirements (not issues)

- **QSA-FN-7 — non-regression gate** runs with every QSA item: FA suite,
  in-process PPL on Qwen3.8-27B-AWQ-INT4 (recorded **10.5472**, 0 top-20
  misses; do not use Qwen3.5-27B, which reads 14.3750), Nemotron band
  26.96–27.02, MoE 35B `_bench_gfx906.py` pp2048/tg256. Any QSA change to a
  shared file also needs a bf16 arm.
- **Measurement hygiene** — `docs/gfx906/AGENTS.md` (identical prompts,
  `prompt_sha1`, interleaved arms, mclk, fresh-boot canary). The 2026-09-13/15
  lessons are the reason this is a standing rule, not a per-item note.

## Open questions

- Why does the Q8 side-buffer KV read path win big with MTP k=3
  (−15.5 %/−19.1 % ms/step at 64k/120k) but lose ~6 % at B=1 greedy decode?
  Both same-boot, acceptance unchanged; the sector-waste theory does not
  predict the spec-decode win. (Matters only for a non-spec-decode default;
  `DEVLOG-fa-legacy0-b1-decode.md`.)
- What exact call site accounts for the remaining roughly 158 µs/step of
  MoE-adjacent `[1,2048]` copies?
- What is llama.cpp's component-level kernel budget on the same MI50?
- Does `topkGating`'s cost come from structure or a hidden memory round trip?
  (feeds C1)
