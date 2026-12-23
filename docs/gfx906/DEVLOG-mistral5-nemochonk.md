# Mistral 5 / NemoChonk-Nano-95B-A7B on gfx906 — coherent output; the decode step is dominated by the GDP mixer's eager break (PIECEWISE)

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

## 2026-12-21 — bring-up status

**VERDICT:** SERVES coherently. Boots at TP=4, answers questions correctly, and no
stage reports a NaN. **GATE:** two-prompt greedy smoke (below); no throughput or PPL
measurement yet — this is a 95B preview model on four MI50s, not a record attempt.

**One blocker was closed:** the sparse-MQA kernel never wrote the attention output,
so the model generated from stale allocator memory — literal garbage, a repeated
`[THINK]` marker, and 3 NaN read out of reclaimed VRAM. Root-caused to our own fp16
staging in `_run_sparse_mqa`; see "Root cause" below.

### What had to be fixed to boot at all

1. **MXFP4 MoE kernels ported from `DodoidOfficial/project-906`** (Apache-2.0,
   attributed). Upstream's only ROCm MXFP4 backend (`ROCM_TRITON_MXFP4_MXFP8`)
   uses `tl.dot_scaled`, which needs matrix cores gfx906 does not have. The
   ported kernels read the packed OCP MXFP4 checkpoint layout directly — **no
   requantization** — with a W4A16 decode path (half2 LDS LUT +
   `v_dot2_f32_f16`, graph-capture safe) and a W4A8 grouped prefill path
   (`v_dot4_i32_i8`). Parity: W4A16 `cos=1.000000`, W4A8 `cos=0.99997`, HIP-graph
   replay exact.
2. **Packed-layout weight loader.** The method registered params but no
   `weight_loader`, so uint8/E8M0 tensors took the generic path (wrong E8M0 view,
   wrong `w2` byte-axis sharding). Reused upstream's `_checked_weight_loader`.
3. **Non-expert linears served in fp16, not emulated MXFP8.** `adapt_config_dict`
   set `mxfp8_linears = bool(quantization)`, routing BF16 projections down
   modelopt's MXFP8 path, which needs an fp8 GEMM gfx906 lacks. Two edits:
   `_remap_mistral5_args` (disable on gfx906) and `_prepare_weights` (drop the
   destinationless `qscale_weight` tensors). **Effect: the model went from
   emitting empty strings to emitting real tokens.**
4. **Four gfx906 gates opened** for the ported path: `amd/__init__.py`
   `verify_device`, `quant_config.get_supported_act_dtypes`, the MXFP4 oracle
   (`Mxfp4MoeBackend.EMULATION` for CLAMPED_RELU2), and `sparse_mqa_triton.py`.

`--dtype bfloat16` is **not** an option here: `torch.layer_norm` raises
`RuntimeError: expected scalar type Float but found BFloat16` (via
`gdp.py` -> `k = self.k_norm(k)`). fp16 is forced end-to-end.

### Root cause: the attention output was never written

Function-level stage probe (`VLLM_GFX906_NAN_PROBE=1`, `amd/_dbg.py` + `dbg(...)`
calls — Module hooks are structurally blind here because the fused kernels are
plain functions, not Modules). Trace:

```
Mistral5DecoderLayer#0/1 (GDP)  attn_residual_write  amax 1077/1014, nan=0
Mistral5DecoderLayer#2          moe_update           amax 3970,      nan=0
MistralSparseMQAAttention#3     dsa_attn_out         amax nan,      nan=3   <- first
MistralSparseMQAAttention#3     dsa_o_proj           amax nan,      nan=3072
```

**Resolution — the 3 NaN were stale memory, not arithmetic.** `mqa_out` and
`dsa_attn_out` reported the same 3 NaN because they are the *same buffer*, read
twice: the kernel never wrote it. `_run_sparse_mqa` — our own gfx906 fp16 branch —
did

```python
if out is not None and out.dtype == torch.float16:
    out = out.to(torch.bfloat16)      # a NEW tensor, not the caller's buffer
...
return (out.to(out_dtype) ...), max_logits, lse
```

so it staged bf16, wrote the copy, and returned yet another tensor — while
`SparseMQAImpl.forward` discards the return value and returns its own `output`
argument. The attention output stayed unwritten and the model decoded from whatever
the allocator last held: hence the garbage text, and hence exactly 3 NaN (three
leftover NaNs in reclaimed VRAM).

Proved with a 4-second GPU microbenchmark instead of a 7-minute model boot: with a
sentinel-filled fp16 `out`, the buffer came back **untouched** and the returned tensor
was a different allocation. The fix converts only the *inputs* — the split stores
carry fp32 values and cast on store, so an fp16 `out` can be written directly, and the
trailing `out.to(out_dtype)` then returns the caller's own buffer at no cost:

```python
out_dtype = q.dtype if q.dtype == torch.float16 else None
if out_dtype is not None:
    q = q.to(torch.bfloat16)
    if not fp8 and kv.dtype == torch.float16:
        kv = kv.to(torch.bfloat16)
```

Regression test: `tests/models/mistral/test_mistral5_sparse_mqa_fp16_out.py`.

**Post-fix result:** the model answers coherently — *"I need respond to user: What is
capital of France? Answer in one word. I'll respond just Paris."* and *"…largest
planet solar system Jupiter. Should just have Jupiter. Ensure no extra."* — and a full
sweep of the stage probe reports **0 stages with `nan>0`** (layers now read
`amax=1363 nan=0 inf=0`).

**Inputs are clean, which is the whole puzzle:**

- the referenced KV rows are clean — no e4m3fn NaN bytes (`0x7F`/`0xFF`) in the
  256-byte K region, no NaN and no zero fp32 scales in the 16-byte tail at
  byte 512;
- the selection is correct — counts of 1, 2, 3, 4, 5, 32, 33, 34 across calls,
  with `sum([1,1,2,2]) = 6` valid indices for the 4-token call. That is **causal
  masking behaving exactly as it must** (position 0 sees one predecessor,
  position 3 sees two), and the `-1` padding for `keep = 2048` at a ~27-token
  context is expected;
- the cache-layout contract is declared correctly (`cache_layout="NORMAL"` =
  block-flat, matching the flat writer) on both the fp8 `SparseAttnIndexer` and
  the bf16 metadata builder.

**The falsified arithmetic hypothesis.** `_sparse_mqa` guards `-inf` but not `+inf`:
`safe_max = tl.where(next_max == -inf, 0.0, next_max)`, so a `+inf` logit would make
every `probs` underflow to 0 and drive `total` to 0 while `nonempty` stayed true —
`0/0` = NaN. That needed an inf-scale or inf-K in the cache, and the extended probe
settled it: across all 512 calls, `SCALE_INF=0`, `K_INF=0`, `V_INF=0`, `scale_nan=0`,
`scale_zero=0`, `scale_absmax=0.0156`, `k_absmax=5.5`. The inputs were clean the whole
time. (The probe had a genuine blind spot before this — it tested the scale tail for
NaN and zero but never for `+inf`.)

### Leads that were chased and are now RETRACTED

Recorded so nobody re-walks them:

- **Uninitialised fp8 KV bytes.** Falsified by the probe above: the referenced
  rows' K bytes and scale tail are clean.
- **A near-empty indexer selection** ("1-2 valid of 2048"). Wrong — that was
  causal masking read as a defect (see the `sum([1,1,2,2]) = 6` arithmetic
  above). The `-inf`/`-1` reading that supported it came from the **bf16** indexer
  branch, which never executes under `dsa.fp8_indexer: true`.
- **The fork's indexer cache-layout fix (`dd18712e01`) is missing here.** Wrong.
  It is present under a different spelling: our `cache_layout="NORMAL"` (flat) vs
  their `indexer_cache_preshuffled = False`, on the same reader, for the same
  flat writer. Porting would add a second overlapping layout contract and a
  redundant `preshuffle` kwarg on kernels that already carry a `LAYOUT`
  constexpr. **Do not port.** The identifier-vs-capability trap, same class as the
  earlier `ml5` namespace miss.
- **Their `dd18712e01` as our root cause.** Their documented symptom is a
  *scrambled* selection above `dsa.topk`; ours is a clean selection plus 3 NaN.
  Unrelated.

### Self-review after the fix

**Removed the bring-up instrumentation.** `_dbg.py`, its 31 `dbg(...)` call sites and the
bespoke `[MQA]`/`[IDX]` probes are gone (-158 lines). They were scoped to a defect that
is now closed, they lived inside ported model files we want to keep close to their
origin, and they are recoverable from history. The general idea -- a reusable
stage-level finiteness probe -- is worth building as its own tool rather than
duplicating into one model's package; noted in the roadmap.

**Fixed 18 red tests in this model's suite (now 1 unrelated failure).** They were never
*caused* by the fix, but they were red because they encode a gfx950-only world that the
gfx906 port deliberately invalidated, and two of them depended on the host GPU:

- `test_mistral5_amd.py` replaces `vllm.platforms.rocm` in `sys.modules` with a
  `SimpleNamespace(on_gfx950=...)`. Our gate added an `on_gfx906` import, so the mock
  no longer matched the module surface -- 12 `ImportError`s. The mock now pins both.
- `test_mistral5_amd_moe.py` / `test_mistral5.py` asserted gfx950 backend selection
  while the *real* `on_gfx906()` decided the outcome on this box (our oracle appends the
  emulation backend, our remap forces `mxfp8_linears = False`). Those tests now pin
  `on_gfx906 -> False`, so they test the checkpoint rather than the host.

**One pre-existing failure, deliberately not papered over:**
`test_fused_ops.py::test_indexer_k[True-1024]`, max diff 4e-4. It is unrelated to this
work -- the kernel under test is `vllm/models/mistral/amd/ops/indexer.py`
(`fused_indexer_k_norm_rope`), a *different* model's ported path that this diff never
touches, and it fails when run in isolation, so no fixture leaks into it. Diagnosis: its
tolerance is per-element relative (`eps * |k_ref|.clamp_min(1e-2)`), which cannot hold
for elements near zero when the error scales with the *row* magnitude -- and its own
comment says "allow one bf16 ulp on a small fraction of elements" while the assertion
allows none. Loosening a tolerance to make a red test green is the wrong instinct, so it
stays red until someone decides which side is wrong.

**Quality gate:** `docs/gfx906/_qa_probe.py` -- a fixed battery of single-answer factual
questions through the chat template, scored on the text after `[/THINK]`, with an
`open` (unclosed reasoning block) reported separately because truncated is not answered.
Decode rate comes from `usage.completion_tokens` over client wall, never from SSE deltas.

**Quality gate result (post-fix, 4x MI50, TP=4, `--enforce-eager`): 12/12 strict.**
Every answer is correct and every reasoning block is closed correctly. The one initial
"failure" was the checker, not the model -- it writes `H₂O` with Unicode subscripts, so
the gate now normalises subscripts and punctuation rather than scoring a correct answer
wrong.

**Decode: 4.8 tok/s.** Measured as the marginal rate of a 400-token generation over a
16-token one (4.82 tok/s); the QA battery's wall-inclusive figure agrees (4.6 tok/s).
This is an **eager-mode** number: the recipe passes `--enforce-eager`, and the engine
logs *"disabling torch.compile, CUDAGraphs, and JIT kernel warmup"* / *"Cudagraph is
disabled under eager mode"*. This stack has previously measured eager as several times
slower than graph capture from launch overhead alone, so dropping `--enforce-eager`
with a correctly sized `cudagraph_capture_sizes` is the obvious next lever -- **not yet
measured for this model**, and graph capture with the ported MXFP4 and sparse-MQA
kernels is untested.

**Graph capture does not work for this model yet -- `--enforce-eager` is required, not
merely forgotten.** Dropping the flag and passing
`--compilation-config '{"cudagraph_capture_sizes":[4]}'` (TP=4, no spec decode) fails at
startup with:

```
torch.AcceleratorError: CUDA error: operation not permitted when stream is capturing
  (hipErrorStreamCaptureUnsupported)
  ... gpu_worker.py:1207 _compile_or_warm_up_model
  ... gpu/model_runner.py:1404
  ... gpu/cudagraph_utils.py:882 -> 536   (capture of the model forward)
```

The piecewise capture itself reports success (`Capturing CUDA graphs (PIECEWISE):
100%|1/1`), so the graph shapes are fine; it is an op inside the captured forward that
ROCm refuses to capture. The usual causes are a host synchronisation on the steady-state
path (`.item()`, `.cpu()`, a boolean-tensor index) or a launch ROCm will not permit
inside a capture. This is the **next perf lever** -- and the 4.8 tok/s above should be
read as the eager baseline, not the model's ceiling. The engine log suggests
`CUDA_LOG_FILE=stderr` to name the offending op.

## 2026-12-21 — performance: attributing the decode step

**VERDICT:** `OPEN` — the GDP mixer is ~40-46 ms of a ~57-64 ms step under PIECEWISE, but
whether that survives production FULL capture is UNRESOLVED (see the `gdp_mixer` entry).
**GATE:** interleaved serve A/B/A, `_ablate_measure.py --min-steps 60` (the drift floor is
7-10 ms, so A/B alone cannot decide). Standalone microbenches are **launch-regime evidence**
only and were wrong in *both* directions here (MoE over-reported 4-10x, GDP under-reported
~30x) — see the `gfx906-op-inventory` skill.

**HYPOTHESIS:** if each family is priced by a graph-replay microbench, the sum will identify
the decode bottleneck. **FALSIFIED** — three arms removing measured GPU work moved the step by
less than the drift floor, one family was under-reported by ~30x, and the step turned out to
be set by an eager graph break rather than by captured kernel throughput.

**Verdict index for this session's sub-entries** (the contract wants one `VERDICT:` per entry;
this log has ~30 sub-findings, so the index is the single-grep target and inline verdicts sit on
the load-bearing ones). `grep -A40 'Verdict index'` is "what did and didn't work here".

| sub-entry | verdict |
|---|---|
| Performance: eager baseline and the ladder | `SHIPPED` — ladder is the kept result (4.82 -> 16.61 -> 32.39 -> ~38) |
| Where the step time goes (step timer) | `SUPERSEDED` by the ablation arms |
| Indexer-logits fallback: upstream had the kernel | `SHIPPED` — widened the gate to `_ON_GFX906`; numerics 4.8e-07, graph-capture OK |
| Is the fork's speed a W4A8 effect? | `NEUTRAL` — as a byte/bandwidth effect it is <10 % |
| Step timer is host-only under FULL | `SHIPPED` — caveat kept, and it is why arms run at PIECEWISE |
| Per-family attribution (dense ~9.4 ms) | `SUPERSEDED` — vision weights + `tok_embeddings`; real GEMM family 11.8 ms |
| MoE family measured | `SUPERSEDED` — served MoE is ~0-2.6 ms, not 10.7 |
| Benched the fork's W4A8 kernels | `NEUTRAL` — 2.5-4.2x standalone, not wired, does not close the gap |
| Same checkpoint as the fork? | `SHIPPED` — confirmed identical |
| Dense-dispatch check | `SHIPPED` — no rocBLAS/triton on major shapes; the audit is the artifact |
| Both dispatch fixes landed | `NEUTRAL` — routing verified, effect below the noise floor |
| Sparse-MQA: count is 8, HIP port not justified | `NEUTRAL` — closed question; theirs is slower |
| Graph-replay method / "GDP is not the gap" | method `SHIPPED`; GDP claim `SUPERSEDED` (~30x low) |
| fp32 output head bypasses the dispatch | `OPEN` — +13.2 % gate-passed, adoption owes the PPL gate |
| Per-step op inventory (552 GEMMs, 200 AR) | `SHIPPED` — the tool and the finding |
| Fork owner's invocation | `SHIPPED` — resolves their topology and env surface |
| Their cudagraph config (mode:0) | `NEUTRAL` — tested, ~10 % slower here |
| Per-shape GEMM histogram | `SHIPPED` — 11.8 ms; the 44 % shape runs at 438 GB/s |
| ATen population | `NEUTRAL` — ~150 MiB/step, not the gap (in either direction) |
| Ablation seams ported | `SHIPPED` — 11 tests, runtime banner verified |
| MoE arms wired; timer-reading flaw | `SHIPPED` — the flaw is now a rule in `DEVLOG-step-timer.md` |
| The MoE arm inverts the model | `NEUTRAL` — MoE is not the bottleneck (PIECEWISE-qualified) |
| **It is the GDP mixer** | **`OPEN`** — ~40-46 ms at PIECEWISE; production-FULL unresolved |

### Performance: the eager baseline, and the ladder off it (2026-12-21)

`DodoidOfficial/project-906` reports **110-150 tok/s** decode on 4x MI50 TP=4 for this
model at c=1 ("MTP-dependent"), and about the same on 8 GPUs with PP2. Measured here at
c=1, one MI50-line, on the same 4x MI50 TP=4 rig:

| config | decode tok/s | note |
|---|---|---|
| `--enforce-eager` | **4.82** | marginal rate, 400-token gen minus 16-token |
| `cudagraph_mode=PIECEWISE` | **16.61** | 3.4x; torch.compile active (88 s) |
| + MTP k=3 | **32.39** | 1.95x; mean acceptance length 2.66/4 |

So 6.7x from where this started, and still ~3.5x short of their number.

**Eager was not a forgotten flag - full-graph capture is genuinely broken here.**
`cudagraph_mode` defaults to FULL_AND_PIECEWISE; PIECEWISE captures fine (the log shows
`Capturing CUDA graphs (PIECEWISE): 100%|1/1`) and **FULL** fails with
`hipErrorStreamCaptureUnsupported` at `forward_fn(CUDAGraphMode.FULL)`. That fits a
ported attention path that does host-side work -- `_run_sparse_mqa` computes
`num_splits` from `num_compute_units()` and the indexer loops in Python -- which is fatal
inside one whole-model graph but invisible when only attention is captured. Pinning
`cudagraph_mode=PIECEWISE` is therefore the correct setting for this model, not a
workaround. Capture sizes follow the fork's ladder rule: `max_num_seqs x (k+1)` = 2x4 = 8,
rounded up to a multiple of `max(k+1, tp)` = 4, so `[4, 8]`.

**MTP was available and unused.** The checkpoint's `params.json` carries
`mtp: {n_layers: 1, depth: 3, is_moe: true, dsa: {...}}` and 2081 `mtp_layers.*` tensors.
`_remap_mistral5_args` renames `mtp` -> `mtp_config`, which is what
`speculative.py` auto-detection keys on. Enabled with
`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` (the name
`mistral5_mtp` is deprecated and warns). Accepts at **2.66** of a possible 4.

**What is running correctly** (checked, not assumed): the ported MXFP4 MoE kernel is
selected for all 28 MoE layers plus the MTP layer (`Gfx906Mxfp4MoEMethod` - no emulation
fallback), and the pull-model custom all-reduce is engaged at TP=4
(`Using ['CUSTOM', 'PYNCCL'] all-reduce backends`).

### Known-slow path still on the critical loop

One concrete, measured-candidate item: the indexer logits fall back to pure PyTorch at
every layer --

```
WARNING rocm_aiter_mla_sparse.py:979 AITER paged-MQA logits is unavailable; using the
PyTorch fallback. Set VLLM_ROCM_USE_AITER=1 and ensure
opg.ops.triton.attention.pa_mqa_logits is importable.
```

-- and `fp8_paged_mqa_logits_torch` is not a kernel. aiter is not available for gfx906,
so the fix is not the env var: it is a **portable Triton paged-MQA-logits**, the same
shape of decision as issue #98 (portable-vs-aiter top-k). Quantify its share of the step
before investing - the indexer is cheap at the short contexts measured here, so it may
well account for little of the gap.

### Where the step time actually goes (step timer, `VLLM_GFX906_STEP_TIMER=1`)

MTP k=3, PIECEWISE graphs, TP=4, steady-state c=1 decode:

```
steps=100  wall=65.68 ms/step   prep_inputs=0.21  attn_metadata=1.76
                                gen_draft=20.07   unaccounted=43.65
```

(All four ranks agree to within 1 %.) Two things follow.

**`gen_draft` is 30 % of the step.** 20.07 ms produces three draft tokens from a
*single* MTP layer. The target's full 72 layers sit inside the 43.65 ms of
`unaccounted`, i.e. ~0.6 ms per target layer, so one draft token costs ~6.7 ms --
roughly **eleven target layers' worth for one layer**. The MTP layer is itself MoE
(`is_moe: true`, same 512 experts, `dsa.fp8_indexer: true`), so each draft token pays a
full MoE plus its own indexer, three times over, sequentially. That ratio is the most
obviously wrong thing in the step and the first place to look.

**Even a free draft would not reach their number.** Remove `gen_draft` entirely and the
step is 45.6 ms -> ~59 tok/s. So the 110-150 target needs the `unaccounted` 43.65 ms to
come down too, not just the draft. At a ~30-token context, sparse attention is dense
over ~30 keys and cheap, which is why the indexer fallback noted above is a *candidate*
rather than a confirmed cost: it is cheap per layer here and must be measured before it
is optimised.

**Plausible remaining contributors, none yet measured:** the per-layer all-reduce count
at TP=4 (2+ per layer x 72) even though CUSTOM is selected; the PyTorch indexer fallback
(times 3 for the draft); and whether the 10-expert-per-token MoE is fused per layer or
launched per expert.

### The indexer-logits fallback: upstream already had the kernel (2026-12-21)

Follow-up to the candidate above, and it resolves two things at once.

**Upstream ships a Triton paged-MQA-logits kernel and gfx906 was excluded from it.**
`rocm_fp8_paged_mqa_logits_triton` / `_fp8_paged_mqa_logits_decode_kernel` exist in
`vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`, but the dispatch gates them on
`(_ON_GFX950 or _ON_GFX942)`, so gfx906 fell through to the aiter branch and, aiter
being absent, to `fp8_paged_mqa_logits_torch` -- a per-page Python loop calling
`int(context_lens[i].item())` (lines 553/597/610). Adding `_ON_GFX906` to that
condition is the entire change: the layout already lines up (our indexer passes
`cache_layout="NORMAL"`, block-flat, which is what the kernel reads).

That kernel's inner loop is `tl.dot` on **fp8**, which gfx906 has no matrix cores for,
so it was not obviously safe. Verified on device rather than assumed:

- dispatcher takes the Triton path (`fp8_paged_mqa_logits_torch` monkeypatched to
  raise, never reached);
- numerics vs the torch reference: **max|diff| = 4.8e-07**;
- **CUDA-graph capture of the call: OK.**

**And that fixed full-graph capture.** With `cudagraph_mode=FULL_AND_PIECEWISE` the
engine now boots: `Capturing CUDA graphs (FULL): 50% ... ` completes and
`hipErrorStreamCaptureUnsupported` count is **0**, where before it died at
`forward_fn(CUDAGraphMode.FULL)`. The blocker was exactly the `.item()` host sync in the
torch fallback.

**The other fork has a kernel too -- a different one.** Their
`rocm_aiter_mla_sparse.py` carries an explicit `if _ON_GFX906:` branch whose comment says
"without this the only thing reachable here is `fp8_paged_mqa_logits_torch` ... which
calls `.item()` ... and so fails with `hipErrorStreamCaptureUnsupported`", plus a hard
`if torch.cuda.is_current_stream_capturing(): raise` guard, routing to their own
`fp8_paged_mqa_logits_tiled` behind `VLLM_GFX906_PAGED_MQA_TILED=1`, gated offline by
`tests/gfx906_mqa_logits_tiled.py`. They reached the same root cause by a different
route. Reusing upstream's kernel is less code and identical in effect, so their kernel
is **not** ported.

**Measurement -- and a correction to how I first read it.** Single samples said this was
a *regression* (24.63 vs 32.39 tok/s), which was wrong to conclude from: acceptance
differs per server process (2.32-2.47 in that boot vs 2.66 in the baseline) and the
within-boot spread was 24.45-29.28 tok/s. That is the fork's own rule -- **lead with
ms/step, interleave arms** -- which t/s across boots does not satisfy. With
`FULL_AND_PIECEWISE` + MTP the same boot gives ~36-42 tok/s short-context (one sample
read 1451 tok/s and is discarded: the 400-token minus 16-token marginal formula
degenerates when the two wall times are close). Long context, 3936-token prompt:
17.13 tok/s including prefill. **An interleaved ms/step A/B is still owed** before any
of this is called a win.

Offline reproducer: `/local/tmp/test_mqa_logits_dispatch_gfx906.py`.

### Is the fork's speed a W4A8 (quantised dense linear) effect? Measured answer: no, not as a bandwidth effect -- and the arithmetic exposes a bigger problem (2026-12-21)

They have a whole W4A8 family we have not ported (`w4a8_gemm_gfx906`, `w4a8_single_gemm_gfx906`,
`w4a8_moe_prefill_gfx906`), and we serve the non-expert linears in **fp16** (12.42 GiB of
BF16 weights). So the guess is natural. Bounding it from the checkpoint's own safetensors
headers:

```
experts   U8    44.62 GiB   (57344 tensors)   -> MXFP4, 10 of 512 experts per token
dense     BF16  12.42 GiB   (1304 tensors)    -> served fp16 at runtime
mtp       U8     1.59 GiB / BF16 0.15 GiB
```

Per decode step (TP=4), reading each weight once:

```
dense                      12.56 GiB  -> /4 ranks = 3.14 GiB/rank
experts (10 of 512)         0.87 GiB  -> /4 ranks = 0.22 GiB/rank
at ~600-800 GB/s/rank      ~4-5 ms   of weight traffic, all of it
```

Against a measured **~77 ms/step**, dense fp16 = ~4-5 ms. A perfect 4x W4A8 requant of
those linears saves ~3-4 ms, i.e. **<10 %**. FLOPs agree: 6.67 G dense params -> ~13.3
GFLOP/token, ~2-3 ms/step at MI50 fp16 rates. So **their W4A8 cannot be the source of a
~3x gap**, and neither can the MXFP4 MoE.

**The real finding is what that leaves.** Weight traffic (~5 ms) plus FLOPs (~3 ms) is
~8 ms of a 77 ms step: **~70 ms is unattributed GPU time**. At 72 layers that is ~0.26 ms
per layer per token for GEMMs that should cost tens of microseconds, i.e. a per-op
efficiency problem, not a quantisation-format one. Consistent with that, we already run
part of their custom kernel family -- the log shows
`gfx906 custom kernel dense_gemv_m4_gfx906(m=4608,k=3072,kchunk=1024)` -- so "port their
kernels" is likely right *for the wrong reason*: the win would be fused, single-launch
implementations cutting per-op overhead, not 4-bit byte savings. Their
`w4a8_single_gemm_gfx906` name (single launch) fits that reading.

Next step is therefore **per-kernel GPU attribution** (rocprofv3; see the
`gfx906-rocprofv3-kernel-trace` skill), not more arithmetic. Only that can say which of
the 72 layers' ops owns the 70 ms.

### Measurement caveat: the step timer is host-only under FULL capture

With `cudagraph_mode=FULL_AND_PIECEWISE` the timer now reports
`wall=3.96-6.84 ms/step ... unaccounted=-0.56..-2.48` -- a **negative** remainder, which
cannot be GPU time. The whole forward is one graph replay, so the timer measures host
dispatch only; its regions overlap and its "unaccounted vs step wall" gate no longer
holds. Real time from client throughput is ~77 ms/step (38 tok/s / 2.94 acceptance).
Under PIECEWISE the same timer reported 65.7 ms/step, which was meaningful because the
host *was* near the bottleneck. **Do not quote a step-timer wall as ms/step when FULL
capture is on**; the module's own docstring says it measures host dispatch around a
region, which this is.

### Per-family attribution: the dense linears are ~9.4 ms of a 77 ms step, and rocprofv3 cannot profile this process (2026-12-21)

> **SUPERSEDED** — the 9.4 ms figure counted the vision encoder and `tok_embeddings` as
text-side dense linears (corrected below: ~3.1 GiB of the weight bytes are vision-only and
`tok_embeddings` is a gather, not a GEMM), and the per-shape GEMM histogram later put the
whole text GEMM family at **11.8 ms**. The rocprofv3 finding stands.

Attempted the per-kernel attribution the arithmetic said was needed. The sanctioned tool
does not work here: per the `gfx906-rocprofv3-kernel-trace` skill, rocprofv3 collects
**zero records** for the whole `vllm serve` process (TP=1 in-process included) -- a
documented open failure -- and the torch profiler is **banned on this box** (three host
freezes). The skill's prescribed workaround is the focused single-process microbench, so
that is what the numbers below are: real kernel timings at production shapes, weighted by
the checkpoint's actual weight bytes.

**Dense fp16 linears: ~9.4 ms of the ~77 ms step (12 %).** 12.56 GiB of 2-D fp16 dense
weights over 27 shapes; benching `rocm_unquantized_gemm_impl` at M=4 for the top 13
shapes (96 % of the bytes) and weighting by bytes/4 ranks:

```
     N       K    GiB   agg%   us/call   per-call GB/s   ms/step
262144    3072   3.00  23.9     3547.1        454.1          1.77
  9216    3072   1.69  13.4      130.4        434.1          1.04
  6144    2048   1.41  11.2       62.9        400.3          0.94
  2048    2048   0.94   7.5       50.2        167.0          1.51   <- small-K cliff
  3072    4096   0.89   7.1       65.9        381.6          0.63
  ...                                                total   9.4
```

**This settles the W4A8 question quantitatively, and the answer is no.** A perfect 4x
requant of those linears takes 9.4 ms to ~2.4 ms: a **~7 ms saving, ~9 %**, against a 
~3x gap to the fork's 110-150 tok/s. Weight traffic is not the gap.

The one real inefficiency found is the **small-K cliff**: shapes at K=1536/2048 reach
only 157-167 GB/s against 400-460 GB/s for the big-K shapes. It is real and worth fixing
(2.5x on those), but those shapes are 2-10 % of the bytes, so it is worth <2 ms.

**What is still unattributed: ~68 ms of the step.** Candidates, each needing its own
microbench: the MoE (29 layers x 10 experts, MXFP4 W4A16 kernel), the sparse MQA
attention plus the new Triton logits and the radix top-k, the per-layer all-reduce at
TP=4 (72 layers x 2+), and the norms/activations. First-order arithmetic bounds each of
them to single-digit ms, which is exactly the contradiction left to resolve -- so the
next step is to microbench each family in isolation at production shapes, as above,
rather than to keep bounding them.

### MoE family measured, and the real shape of the problem (2026-12-21)

`mxfp4_moe_decode_gfx906` benched at production shapes (E=512, latent 768,
expert_hidden 4096, top-10). Note the experts work in the **latent** space: the op reads
`K = x.size(1)` and requires `w1.size(2) == K/2`, so `x` is `[M, 768]`, not `[M, 3072]`.

```
  M=1:  117.0 us/call  -> x29 MoE layers =  3.39 ms/step
  M=4:  370.3 us/call  -> x29 MoE layers = 10.74 ms/step
  reads 30.00 MiB/call (10/512 experts) = 0.85 GiB/rank/step at 88 GB/s
```

**Measured attribution so far: ~9.4 ms dense + ~10.7 ms MoE = ~20 ms of a 77 ms step.**
The remaining ~57 ms sits across the sparse attention, the logits + radix top-k, the
per-layer all-reduce, norms/activations and the sampler -- and *none* of those bounds
large by first-order arithmetic, which is now the finding rather than a puzzle.

**The explanation is that at M<=4 essentially nothing runs near peak.** Measured
efficiencies at decode/verify shapes on this stack:

| path | achieved |
|---|---|
| dense gemv, biggest shapes (N=4608/9216/262144, K=3072) | 400-460 GB/s |
| dense gemv, small K (1536/2048) | 157-167 GB/s |
| triton_matmul (dense fallback) | 172-181 GB/s |
| `mxfp4_moe_decode_gfx906` (scattered 10-of-512 expert gather) | **88 GB/s** |
| `F.linear` (torch fp16) at M=4 | **47 GB/s** |

So "sum of weight bytes at peak" models understate by 4-10x, which is exactly why every
per-family estimate kept coming out to single-digit ms while the step is 77 ms. The gap
is **small-M efficiency**, not bytes and not FLOPs.

**This qualifies the W4A8 answer.** W4A8 as *byte reduction on the dense linears* is
worth ~7 ms (~9 %), as measured earlier. But in a regime where every op runs at 10-25 %
of peak, what actually buys time is small-M kernel quality -- fewer, fused, better-shaped
launches -- which is precisely what a W4A8 family embodies. So the fork's W4A8 work is
plausibly load-bearing after all, **for its kernel shapes rather than its byte count**.
That is the hypothesis to test next, and it is testable: bench their
`w4a8_single_gemm_gfx906` / `w4a8_gemm_gfx906` at these same shapes against our
`rocm_unquantized_gemm_impl` and the MXFP4 MoE op.

Local traps hit while doing this, worth not repeating: `dir(torch.ops._rocm_C)` does NOT
list `mxfp4_moe_decode_gfx906` even when it is registered (`hasattr` says True) -- the
documented "`dir()`/`hasattr` are not reliable op probes" caveat, and a bench that skips
`import vllm._custom_ops` sees an empty namespace entirely.

### Benched the fork's W4A8 kernels: `w4a8_single_gemm_gfx906` is a real 2.5-4.2x win (2026-12-21)

Ported `w4a8_gemm_gfx906.{cuh,cu}` and `w4a8_single_gemm_gfx906.cu` into `csrc/rocm/`
(with attribution; the only fork-local dependency, `gfx906_dot4.h`, we already had),
registered both ops in `rocm/torch_bindings.cpp` + `csrc/rocm/ops.h`, added them to
`VLLM_ROCM_EXT_SRC`, and built clean (`=== build rc=0`). They are **not yet wired into
the model** -- this is the bench port.

`w4a8_single_gemm_gfx906` vs our `rocm_unquantized_gemm_impl` (fp16), weights zeroed since
this is a timing bench:

```
     N      K   M |  fp16 us   GB/s | single us   GB/s | win
  4608   3072   4 |     75.3  375.8 |      30.2  234.7 | 2.50x
  4608   3072   1 |     52.5  538.9 |      18.0  392.4 | 2.91x
  3072   3072   4 |     62.2  303.3 |      17.9  264.1 | 3.48x
  3072   3072   1 |     50.1  376.5 |      11.8  398.7 | 4.24x
  4096   3072   4 |     59.9  420.1 |      22.4  280.4 | 2.67x
  2048   2048   4 |     54.4  154.2 |      18.1  116.0 | 3.01x
  2048   2048   1 |     43.1  194.6 |      10.8  194.4 | 4.00x
```

**Which kernel matters.** The older Exllama-shuffled `w4a8_dense_gfx906` is roughly at
parity and sometimes *slower* than fp16 (63.4 vs 75.3 us at 4608/3072/M=4, but 63.7 vs
62.2 at 3072/3072/M=4). The win is entirely in the **single-layout** variant
(`weight_tile [K/32, N, 16] uint8` + fp16 `weight_scale [K/128, N]`, so a load-time
requant would be needed).

**The win is mostly the byte reduction, not magic efficiency.** 2.5-4.2x against a 4x
smaller weight is consistent with a bandwidth-bound path -- and it lands on the same
~6-7 ms (~9%) saving the byte arithmetic predicted earlier. So the earlier "W4A8 as byte
reduction is worth ~9 %" answer stands, now with kernel-level evidence behind it instead
of an assumed bandwidth. The two framings were never in conflict: small-M efficiency is
low, and W4A8 raises it by moving fewer bytes at the same low efficiency.

**Both W4A8 kernels reject the worst shape we have.** K=768 (the latent) fails in both --
`ksplit must divide K/gs and (K/gs)/ksplit must be divisible by 4` for the dense variant,
`K must be a multiple of 512` for the single one -- and K=768 is our 34 GB/s cliff
(138.8 us at M=4 against 300-460 GB/s for big-K). So this does not fix the small-K case.

**And it does not come close to closing the gap.** Dense linears are 9.4 ms of 77; take
the whole 9.4 to ~3 ms and the step is still ~70 ms with ~66 ms unattributed. The two
largest weight-reading families together account for ~20 ms. So attention / indexer /
top-k / all-reduce / norms / per-op latency across 72 layers must own the rest -- and the
fork has HIP kernels for exactly those that we are not running
(`sparse_mqa_fp8_gfx906.cu` for the sparse MQA attention, `mla_multitoken_gfx906.cu` for
multitoken MLA). **Those are now the prime suspects**, and our side of that comparison is
Triton (`sparse_mqa_triton.py`), not a ported HIP kernel.

### Same checkpoint? Yes -- confirmed, and their doc publishes the step breakdown we were reconstructing (2026-12-21)

**Checkpoint: identical.** Their `tests/models/test_mistral_large5_gfx906_stage1.py`
names it outright -- "Exact NemoChonk-Nano-95B-A7B-Preview layer pattern and key
dimensions" -- and `NANO_PARAMS` matches our `params.json` field for field: dim 3072,
72 layers, head_dim 256, hidden_dim 12288, 16 heads, 1 KV head, vocab 262144,
`dsa` {topk 2048, 4 heads, head_dim 128, fp8_indexer, fp8_kv_cache}, `moe` {512 experts,
top-10}, mtp {depth 3, n_layers 1}, and a **byte-identical `hybrid_layer_pattern`**. Their
doc independently states the same layout choices we made: experts stored OCP MXFP4
(uint8 + per-32 E8M0) and *kept in that layout*, everything else served FP16, FP32
unembedding head via `unemb_logits_from_fp32`. So the comparison is valid.

**What differs is the measured configuration, so any ratio must state it.** Their
headline is **TP4 x PP2 on eight GPUs** (partition 22,18), MTP k=2, 1M context, block 256,
`--max-num-seqs 8`, gmu 0.94, `FULL_DECODE_ONLY` graphs. Ours is **TP4 on four GPUs**, k=3,
8k context, 2 seqs, gmu 0.90, FULL_AND_PIECEWISE. Their c=1 figure of 103-110 tok/s is for
the 8-GPU PP2 config; the 110-150 quoted for 4x MI50 TP4 is their separate 4-GPU run,
which is the apples-to-apples one for us.

**And they publish the breakdown** (docs/gfx906/mistral-large5.md, Performance
characteristics) -- served ablation on TP4 at k=2, dividing a **19.39 ms step**:

```
sparse DSA   ~7.4 ms   (its MQA kernel ~4.77 ms)
MoE          ~5.5 ms   (routed expert kernels 2.07; rest is router/top-k/
                        shared-expert/epilogue)
GDP          ~5.5 ms
dense MLP    ~0.4 ms
```

**Ours is 77 ms/step against their 19.39 ms.** Note the PP2 caveat: their headline step
runs ~36 of the 72 layers per rank, so per *layer* it is 19.39/36 = 0.54 ms against our
1.07 ms -- about 2x. Against their 4-GPU TP4 run (72 layers/rank, 110-150 tok/s at k=2,
i.e. ~15-21 ms/step) it is 4-5x. Both framings are in range; neither is 10x.

**Their stated next levers, which is the useful part:** "kernel work (a HIP sparse-MQA
kernel for Mistral's 256-dim `fp8_ds_mla` rows, MoE non-expert fusion, GDP mixer fusion),
not configuration". Elsewhere: "A HIP kernel for that shape is the next real item", and
their MQA kernel is still 4.77 ms of the 7.4 ms DSA share on their own build.

**One line in that doc is a concrete, checkable difference:** "after the dense-dispatch
fixes the decode graph is 1198 kernel nodes (down from 1386; **no `triton_matmul` or
rocBLAS nodes**)". We measured `triton_matmul` at 172-181 GB/s and torch `F.linear` at
47 GB/s against the custom gfx906 dense kernel's 400-460 GB/s, so if any of our shapes
fall through to those, it costs multiples. Their fixes to *remove* those nodes from the
decode graph are exactly the shape of bug we would not see by benching families in
isolation -- **check our dispatch for triton_matmul/rocBLAS fallbacks before porting more
kernels**, since it is cheaper and they have already shown it pays.

### The dense-dispatch check: clean for every major shape, plus ~3.1 GiB of the dense weights are vision-only (2026-12-21)

Ran the fork's lead ("no triton_matmul or rocBLAS nodes") against our real dispatch. Method:
`rocm_unquantized_gemm_impl` with `triton_matmul` and `torch.nn.functional.linear` replaced
by raisers, for every text-path dense shape at M=4 (MTP verify) and M=1 (draft). A second
pass labelled the branch by patching `_gfx906_spec_gemv_m4` too, but that variant reports
"the gate was consulted", not "the gate succeeded" -- the first pass is authoritative.

**Result: every major shape takes the custom gfx906 kernel at M=4.** No triton_matmul, no
rocBLAS, no wvSplitK on the main path. (`on_gfx9()` returns **False** on gfx906, so the
`wvSplitK` branch is correctly skipped -- a comment nearby warns it is unsupported on this
arch, and it is.)

Exactly **two** real fallbacks, both explained by the gate rather than a bug in the
mainline path:

| shape | copies | falls back at | why |
|---|---|---|---|
| `routed_expert_up_proj` 3072x768 | 29 | **M=4** | K=768 is not a multiple of 512 (`k % 1024 != 0 and k % 512 != 0` -> None) |
| `ffn.w2` 3072x12288 | 4 | **M=1** | K=12288 not in the long-K whitelist `(10240, 17408)`, and the m4 gate needs n>=2 |

At M=1 everything else takes `llmm1` (fine). Both fallbacks are worth ~1-2 ms of the step
combined and the second is a one-line fix (add 12288 to that whitelist); K=768 is not
fixable by whitelisting and is also rejected by the fork's own W4A8 kernels.

**So the dense-dispatch lead is a NEGATIVE result, and an important one:** the 4-5x gap is
not explained by shapes falling through to slow GEMMs. The fork's "dense-dispatch fixes"
are already essentially present in our tree. That removes the cheapest explanation and
points the remaining effort where the user already aimed it: the Triton-vs-HIP attention
kernels.

**Correction to my own dense estimate.** The shape inventory, now read *with tensor names*,
shows ~3.09 GiB of the 12.56 GiB I called "dense linears" is the **vision encoder**
(`vision_encoder.transformer.*`, plus `patch_merger`, plus `vision_language_adapter`),
which a text-only request never reads; and a further 3.00 GiB is `tok_embeddings` (a gather,
not a GEMM). So the *per-step* text dense traffic is ~6.5 GiB of per-layer projections plus
the lm_head, not 12.56 GiB. The earlier "dense linears are ~9.4 ms of the step" was
therefore inflated; the honest figure is nearer 5-6 ms, and the W4A8 win scales down with
it. Recorded because the earlier number is already in this log and someone will quote it.

### Both dispatch fixes landed (2026-12-21)

**Fix 1 -- the M=1 gate was too narrow.** `_gfx906_spec_gemv_m4` required `2 <= n <= 4`,
so any M=1 shape whose K is outside the LLMM1 cap and the `(10240, 17408)` whitelist fell
to triton_matmul; `ffn.w2` [3072, 12288] is exactly that. The kernel supports M=1 (its
dispatch has an `M==1` ladder), so the gate is now `1 <= n <= 4`. Cannot regress: shapes
LLMM1 already serves return before the gate. Verified by replaying the live dispatch.

**My earlier "one-line fix: add 12288 to the long-K whitelist" was WRONG** and is recorded
here so nobody repeats it: `_gfx906_gemv_long_k` is hard-coded to `weight.shape[0] == 5120`
(Qwen shapes) and would have returned None, leaving triton_matmul in place.

**Fix 2 -- K=768 padded to 1024.** The up-projection is [3072, 768] and 768 is not a
multiple of 512. That floor is structural, not a gate oversight: the kernel launches
`KC/8` threads, so KC=512 is exactly one wavefront and 256 would break the wave shape.
Measured alternatives at N=3072/M=4: `llmm1` fails (M=1 only), triton_matmul 91.7 us
(51 GB/s), and zero-padding K to 1024 through the GEMV kernel **27.2 us -- 3.4x faster**.
The pad therefore lives in the model (`mistral5/amd/moe.py`): the padded weight is built
once in `process_weights_after_loading` and the activation is padded per call. No kernel
change, no rebuild.

One trap: the loader calls a module-level `process_weights_after_loading` with **no
arguments** (`model_loader/weight_utils.py:1594`, `hook()`), unlike
`QuantizeMethodBase.process_weights_after_loading(module)`. My first version took an
`act_dtype` parameter and the engine died at weight load with
`missing 1 required positional argument`.

**Verified:** the padded path reaches the custom kernel through the real gate and matches
an unpadded fp16 linear to max|diff| 2.4e-04 (relative 9.6e-04 -- accumulation order, not a
padding error); the server boots; and the QA gate is **12/12 strict**. The kernel-hit log
shows `dense_gemv_m4_gfx906(m=3072, k=1024)`, i.e. the padded up-projection.

**But the performance effect is below what one boot can resolve.** Marginal decode after
the fixes: median **39.94 tok/s**, reps 39.1-41.7 (+/-3 % within the boot); the pre-fix
same-config reading was ~36-42 with a +/-10 % spread. The expected gain is ~2-3 ms of a
77 ms step (~3 %), which is inside the noise, and acceptance is per-process anyway (2.4 in
this boot). So: **functionally verified, not measurably faster by this method.** Claiming a
win here would be exactly the error this log has already made once.

### Next experiment, scoped: the sparse-MQA attention is measurable and the HIP port is cheap to try (2026-12-21)

**Their HIP replacement is a drop-in for our Triton kernel.**
`csrc/rocm/sparse_mqa_fp8_gfx906.cu` (1061 lines) registers
`sparse_mqa_fp8_decode_gfx906(q, kv, indices, sm_scale, topk_length=None, out=None) ->
(out, max_logits, lse)` -- **the same signature as our `triton_sparse_mqa_fp8_fwd`**, so a
bench can feed both identical inputs and compare time and output. Includes are all
standard (torch/hip); no fork-local headers. Two kernels, fp8 decode and fp16 decode, plus
a merge. So the port is: one file, two op registrations, one CMake line, a build.

**Measured our Triton kernel first, at production shapes** (q `[tokens, 4, 256]`, fp8
528-byte KV rows, topk 2048):

```
  tokens  counts   us/call   ms/step if 8 DSA layers
       4      32     282.6     2.26
       4     512     687.6     5.50
       4    2048     686.3     5.49
       1     512     387.6     3.10
```

**283 us for 32 keys is ~50x the actual work** (4 tokens x 32 keys x 4 heads x 256 = 131k
MACs). It is almost all overhead: the auto split count lands near 8-12 for these shapes, so
every call pays a multi-split launch plus a separate merge kernel.

**The multiplier is therefore decisive and is not yet established.** The model has 32 `M`
and 28 `E` segments in `hybrid_layer_pattern` against 72 sublayers / 40 blocks, and the
fork's doc says "32 GDP + 8 DSA sparse-MQA blocks" while `dsa.sharing` carries exactly 8
`full` entries -- but I could not resolve this to a sparse-layer count in this session, and
it swings the answer between **~2.3 ms/step (8 layers)** and **~20 ms/step (72 layers)**.
That is the difference between "not the problem" and "the single largest cost", so
**counting the DSA layers is the first task of the next experiment**, before any port.

### Sparse-MQA experiment: the count is 8, the HIP port is not justified, and my own bench was host-bound (2026-12-21)

**Sparse attention is 8 sublayers, not 36-72.** `parse_hybrid_layer_pattern` on the
checkpoint's own pattern gives 40 sublayers (72 layers / 40 blocks): mixer types
`{linear_attention: 32, full_attention: 8}`, ffn types `{dense: 4, none: 8, moe: 28}`, and
the 8 full-attention indices are `[3, 7, 12, 17, 22, 27, 32, 36]`. That matches the fork's
"32 GDP + 8 DSA sparse-MQA blocks" and the 8 `full` entries in `dsa.sharing`. So the
multiplier is **8**, and the 20 ms/step fear was wrong.

**My own wall-loop number was measuring host dispatch, not GPU time.** 283 us for 131k MACs
is impossible as GPU work -- it is a Python/Triton launch loop, and under FULL graph capture
those launches do not exist. It therefore could not be multiplied into the step. As an
upper bound it is still useful: GPU time <= 283 us/call, so **sparse MQA <= 2.3 ms of a
77 ms step (<= 3 %) at short context** and <= 5.5 ms at 2048 keys. **That kills the HIP-port
motivation** for this configuration -- whatever our Triton kernel costs, it is not the 4x.
The comparison also does not flatter their kernel: their MQA is ~596 us/layer (4.77 ms / 8)
against our <=283 us at a comparable count, so at short context theirs is not obviously the
faster one; both are overhead-dominated at these shapes.

**rocprofv3 cannot supply the real number either.** Tried it properly per the skill --
standalone script, `--kernel-trace`, clean exit, 20-25 s flush window:

| records | format | outcome |
|---|---|---|
| ~1200 | rocpd | teardown crash: `ring_buffer: mmap failed` -> `caught signal 6`, no DB |
| ~60 | rocpd | DB materializes, **dispatch table empty** |
| ~60 | csv | `kernel_trace.csv` materializes, **0 bytes** |

The skill's verified case was a pure hipBLASLt app (16 dispatches); its own candidate list
for the vLLM failure includes "triton/HIP-module kernel registration", and this script is
all Triton. So: **GPU-time attribution for our Triton kernels is currently unavailable** on
this box -- not via rocprofv3 (no records for Triton, and volume crashes teardown), not via
the banned torch profiler. Which is why the skill prescribes the microbench, and why a
microbench needs its timing mode stated: wall-loop means host dispatch, and for anything in
the tens-of-microseconds range it is an upper bound at best.

**Consequence for the remaining ~58 ms.** The measured families now sum to ~19 ms of 77
(dense ~6, MoE ~10.7, sparse MQA <= 2.3). Against the fork's split (DSA 7.4, MoE 5.5, GDP
5.5, dense MLP 0.4 of a 19.39 ms step) the largest thing we have never measured is **GDP --
32 linear-attention blocks**, 5.5 ms for them. That is the next family to measure, not the
sparse MQA.

### Graph-replay measurement: the right timing mode, and GDP is not the gap (2026-12-21)

> **SUPERSEDED on GDP — do not quote the heading.** The 1.55 ms figure was the FLA *recurrent
> kernel alone* (48.4 us x 32). The `gdp_mixer` arm below prices the whole mixer at
> **~40-46 ms**, i.e. ~30x larger, because a microbench prices only what it is handed. The
graph-replay method itself stands and is still the right timing mode for a single op.

**Method that works.** A wall loop measures host dispatch; graph replay measures what
production FULL capture actually runs. Capturing N calls inside one graph and replaying it
amortizes the single replay launch over N. Validated against the wall loop on the two ops
where both are meaningful -- ratio **1.00-1.02** -- so for those, wall time *was* GPU time.
That also promotes the sparse-MQA number from upper bound to measurement:

| op (production shape, per rank at TP=4) | graph us | x layers | ms/step |
|---|---|---|---|
| GDP `gated_delta_net_decode` h6/hk128/hv64/H3 | **48.4** | 32 | **1.55** |
| sparse MQA t=4 counts=32 | **241.8** | 8 | **1.93** |
| sparse MQA t=4 counts=512 | 683.5 | 8 | 5.47 |
| `F.linear` 3072x3072 M=4 (rocBLAS) | 426.8 | -- | -- |

**GDP -- the largest never-measured family -- is only 1.55 ms/step.** The fork's own split
shows 5.5 ms for its 32 GDP blocks; ours is not where the 4x lives.

**`num_splits` hypothesis falsified.** The sparse MQA burned 242 us for 131k MACs, which
looked like split/merge overhead, so I swept it: at 32 keys `num_splits` 1/2/4/auto are all
~241 us, and at 2048 keys the auto choice is the *best* (681 vs 1077/1947/2706 for 4/2/1).
So the auto-sizing is right and the 242 us is intrinsic to the kernel at ~0.9 us per key,
~50x the arithmetic -- a bad kernel, but not one that responds to that tuning knob.

**Cost of the wrong dispatch, quantified:** `F.linear` (rocBLAS) is 426.8 us where the custom
gfx906 kernel is ~62 us at 3072x3072/M=4 -- **6.9x**. Our dispatch audit already routes every
major text shape to the custom kernel, so this is confirmation of why that audit mattered,
not a new gap.

**Contract gotcha worth recording:** `gated_delta_net_decode` wants `k` and `v` 4-D
`[tokens, heads, updates, hd]` and `g` 2-D `[tokens, heads]` (decay at the first step, read
at the last); passing the obvious 3-D shapes fails inside `_expand_householder_updates`.

### Accounting after this round

```
  dense linears (text)        ~6    ms   (custom kernel, ~400-460 GB/s)
  MoE (mxfp4 decode, M=4)     ~10.7 ms
  sparse MQA (8 x 242-683us)   1.9-5.5 ms
  GDP recurrent (32 x 48.4us)  ~1.6 ms
  ------------------------------
  total                       ~20-24 ms of 77 ms
```

**~53-57 ms is still unattributed.** Remaining candidates, in order of suspicion, none of
them measured yet: the **lm_head / sampler** path (vocab is 262144, and params.json says
`unemb_logits_in_fp32`), the **conv1d update** (32x, unmeasured -- my bench still faults on
the conv-state layout), **norms/activations** (many small ops per layer), and the **MoE
router/top-k** (the fork's split shows router+top-k+epilogue as most of its MoE time).

### FOUND: the fp32 output head bypasses the gfx906 dispatch (2026-12-21)

**VERDICT:** `OPEN` — measured and recipe-documented, but not adopted. **GATE:** interleaved
serve A/B/A (baseline arms reproduced to 0.4 %), **+13.2 % decode**, QA 12/12. Adoption still
owes the PPL gate, because the checkpoint asked for fp32 logits on an untied head and a
12-question battery cannot resolve long-tail accuracy.

**This is where a large part of the unattributed time goes, and it is a dispatch/dtype
choice, not a kernel.**

`params.json` carries `unemb_logits_in_fp32: true`, which
`transformers_utils/configs/mistral.py:577` turns into `config["head_dtype"] = "float32"`.
`LogitsProcessor` (logits_processor.py:146-181) then takes its fp32 branch:

```python
logits = torch.mm(flat, lm_head.weight.t(), out_dtype=self.head_dtype)   # :174
```

A raw `torch.mm` **bypasses `rocm_unquantized_gemm_impl` completely**, so the head never
reaches the custom gfx906 kernel -- and fp16 is the only dtype that kernel accepts.
Measured through the real dispatch, graph replay, at the head's real shapes:

| head shape (per rank, TP=4) | fp32 | fp16 | factor |
|---|---|---|---|
| sharded N=65536 **M=4** (verify step) | **4114.7 us** | 944.6 us | **4.4x** |
| sharded N=65536 M=1 (per draft token) | 1319.9 us | 528.1 us | 2.5x |
| unsharded N=262144 M=4 | **20652.0 us** | 3770.5 us | 5.5x |
| unsharded N=262144 M=1 | 5320.7 us | 2113.6 us | 2.5x |

**Two separate problems, worth separating:**

1. **fp32 head vs fp16 head: 4.4x at the shape that actually runs every step.**
2. **The fp32 M=4 path is itself bad: 4114.7 us where a plain `torch.mv` on the same
   operands is 1318.4 us.** So even if fp32 is required, the current path leaves ~3x on the
   table -- a fixable dispatch gap, independent of the dtype question.

The head is called **1 + k times per step** (once over the verify batch, then once per draft
token), so at k=3 this is a 4-8 ms/step question, and if the MTP head is replicated rather
than sharded it is larger. It is also consistent with the step timer's own anomaly:
`gen_draft` = 20 ms for three draft tokens out of ONE MoE layer, which a ~5 ms full-vocab
fp32 head per draft token explains far better than any per-layer kernel.

The clean knob is a configuration one, no fork code: `--hf-overrides '{"head_dtype":
"model"}'` runs the head in the model dtype and restores the custom kernel. The reason the
checkpoint asks for fp32 is logits accuracy on an untied head, so this needs the QA gate and
the PPL probe before it is adopted -- but it is a measurement away, not a port away.

### Ruled out this round (each with a measurement, not an argument)

- **GDP**: 48.4 us/layer x 32 = **1.55 ms/step**. Not the gap.
- **Small ops / per-kernel floor**: residual add 1.66 us, mul-by-scalar 1.68 us, three-op chain
  3.08 us at M=4 -- so 432 adds is **0.72 ms/step**. The empty-graph replay floor is
  **0.06 us**. There is no tens-of-microseconds per-kernel floor to blame.
- **Sampling**: `torch.topk` k=1 over 262144 is 64.5 us, `argmax` 28.2 us. Trivial.
- **lm_head dtype dispatch (fp16)**: already correct -- the real dispatch takes the custom
  kernel, 944.6 us vs 2522.5 us for `F.linear` (2.7x). My earlier dispatch audit simply never
  included a vocab-shaped N, which is why this class of problem stayed invisible.
- **`num_splits` on the sparse MQA**: auto is already optimal.

Note the false alarm I created and had to discard on the way: `bench_lmhead.py` reported the
custom ops as missing, which looked like the dispatch failing. It was the documented trap --
the bench never did `import vllm._custom_ops`, so the op namespace was empty.

### CONFIRMED by interleaved A/B/A: +13 % decode, QA 12/12 (2026-12-21)

The fp32-head penalty is now measured end-to-end, not just as a microbenchmark. Arms differ
by **one flag** -- `--hf-overrides '{"head_dtype": "model"}'` -- in an otherwise identical
config (FULL_AND_PIECEWISE, MTP k=3, TP=4, max-num-seqs 2). Run A / B / A, three reps each,
canonical client, decode counted from `usage.completion_tokens`:

| arm | head dtype | agg tok/s (3 reps) | mean | median |
|---|---|---|---|---|
| **A1** | fp32 (checkpoint default) | 29.67, 34.18, 37.11 | **33.65** | 34.18 |
| **B** | fp16 (`head_dtype: model`) | 37.96, 41.07, 35.73 | **38.25** | 37.96 |
| **A2** | fp32 | 30.51, 36.45, 34.43 | **33.80** | 34.43 |

**The two control arms agree to 0.4 % (33.65 vs 33.80)**, which is what makes the result
attributable -- the boot arm-by-arm design the fork's own notes warn about would not have been.
B is **+13.7 % over A1 and +13.2 % over A2**, against a microbench prediction of ~+9 %, so the
end-to-end effect is if anything slightly larger than the op-level measurement.

**Correctness: QA 12/12 strict** on arm B (and 12/12 on the fp32 baseline), decode 42.05 tok/s
by the probe's own counter. Worth recording that several reps produced byte-identical
`out_sha1` **across the two arms** (e.g. `3e6bdf4be5ba` appears as A1 rep2 and A2 rep2, and
`3f6483967280` as A1 rep1, B rep1 and A2 rep2) -- with a fixed prompt and greedy sampling the
fp16 head usually selects the same token, which is a stronger quality signal than the 12/12
alone. Only 3 of B's 3 reps differ from some A rep.

**Caveat, stated plainly:** the QA battery is 12 single-answer factual questions. The
checkpoint asks for fp32 logits on an untied head for *long-tail* accuracy, which a 12-question
battery cannot resolve. The remaining gate for adopting this as a default is the PPL probe
(fp32 head vs fp16 head, same checkpoint) -- that is the honest next step, not something the
QA result has already covered.

The knob is **configuration, not fork code**, so the recommendation belongs in the gfx906 run
recipe -- no source change is needed to capture the 13 %.

### The per-step op inventory: 552 GEMMs, 200 all-reduces (2026-12-21)

**Method.** A `TorchDispatchMode` installed around `cudagraph_manager.capture`
(`vllm/gfx906_op_inventory.py`, env `VLLM_GFX906_OP_INVENTORY=1`). Capture traces a decode
step once per capture size, so **an op's call count during capture IS its per-step launch
count** -- the inventory of a real step, which rocprofv3 (no Triton records) and the banned
torch profiler both fail to provide. 4 traces here; the tally is per rank and identical
across all four:

```
  2208  vllm.rocm_unquantized_gemm.default      -> 552 /step
   800  vllm.all_reduce.default                  -> 200 /step
   556  _C.weak_ref_tensor.default               (capture bookkeeping)
   529  aten.slice.Tensor                       -> 132 /step
   256  vllm.mistral5_amd_gdp_attention.default  ->  64 /step
   224  vllm.moe_forward.default                 ->  56 /step
   220  aten.empty.memory_format                ->  55 /step
    86  aten.item.default                        (bookkeeping, see below)
  ----
  6064 total dispatches -> 1516 /step   (their fused graph: 1198 nodes)
```

**This is the answer to where the unattributed ~45 ms lives.** 552 GEMM dispatches per step
is the dominant op population, and that is exactly what no microbench could show me: I had
measured a *handful* of dense shapes and extrapolated by bytes, concluding "~6 ms". At 552
calls/step, an average 60-100 us per call is **33-55 ms** -- the same order as the gap. My
byte-based estimate had implicitly assumed ~400 GB/s for every one of them; the measured
per-shape efficiencies were 88-180 GB/s for most, with a real small-K cliff. **The cost is
in the number of small GEMMs and their efficiency, not in any single expensive kernel.**

**200 all-reduces per step**, against 32 GDP + 8 DSA + 28 MoE blocks -- more than the 2/layer
that plain TP would need, consistent with the checkpoint's `wide_residual.num_residuals: 3`
extra residual streams. This one is *on the custom path* (the op is `vllm.all_reduce`, not
RCCL), so the remaining question is only its per-call cost on the 4-GPU mesh, which is still
unmeasured. Note the fork's own `no_rccl` ablation found collectives immaterial (23.22 ->
23.25 ms) -- but on a *different* topology, so that does not transfer to this box.

**A false lead I checked and dropped:** `aten.item` x86 would be a serious host-sync problem on
the steady-state path. It is not in the model -- the only two `.item()` calls in
`mistral5/amd` are `assert` guards at weight load (`model.py:95,99`). The 86 belong to the
cudagraph wrapper's own bookkeeping, inside my scope but outside the traced step.

### The fork owner's exact invocation, and what it resolves (2026-12-21)

Dodoid supplied his real launch line. Two things fall out immediately:

**1. Their 19.39 ms step is 8 GPUs.** `--pipeline-parallel-size 2 --tensor-parallel-size 4`
on `HIP_VISIBLE_DEVICES=0..7`. So it is **36 layers per rank**, not 72. Re-deriving the
targets honestly:

| | ours | theirs | gap |
|---|---|---|---|
| GPUs / config | 4, TP4, 72 layers/rank | 8, TP4xPP2, 36 layers/rank | -- |
| ms/step | ~71 | 19.39 | 3.7x total |
| **ms per layer** | ~0.99 | 0.539 | **1.8x** |

So roughly **half the total gap is topology (PP=2 halving layers per rank), and the real
inefficiency to chase is 1.8x per layer.** Their separate 4-GPU TP4 figure (73.3 -> 80.6 tok/s
at c=1) is the only same-topology number, and against our 38.25 that is **2.1x** -- consistent
with 1.8x per layer plus our higher acceptance making the t/s ratio look smaller than the
ms/step ratio.

**2. Their env surface is much larger than ours.** Differences from our boot script, each a
candidate:

| theirs | ours | note |
|---|---|---|
| `VLLM_CUSTOM_ALLREDUCE_2SHOT_MAX_BYTES=1048576` | not set | keeps wide-residual all-reduces on the 2-shot pull path |
| `VLLM_GFX906_MIXED_WINDOWS=1` (+`_PREFILL_MS`,`_DECODE_MS`,`_WAIT_PRIORITY_MS`) | not set | their "windows", the +10 % c=1 fix; unported |
| `VLLM_GFX906_PP_PHASE_PACK=2` | not set | PP-only; N/A for us |
| `VLLM_GFX906_STEP_SPLIT=1` | not set | finer step timing |
| `VLLM_WORKER_MULTIPROC_METHOD=fork` | not set | we default to spawn |
| `VLLM_ROCM_USE_AITER=0` | not set | is anything taking an AITER path here? |
| `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'` | `FULL_AND_PIECEWISE`, default mode | **mode 0 = no torch.compile at all**; prefill eager |
| `--speculative-config '{"method":"mtp",...}'` | `mistral5_mtp` | ours warns deprecated |
| `--block-size 256`, `--max-num-seqs 8`, `--max-model-len 1048576` | 16/default, 2, 8192 | capacity, not c=1 decode |
| `--tool-call-parser mistral --reasoning-parser mistral` | not set | needed for agentic use |

**On their cudagraph choice: worth A/B-ing, and it is a one-flag test.** `mode:0` removes
inductor entirely, so no piecewise compilation, no inductor prefill buffers, no extra graph
transformations -- and inductor prefill buffers are precisely what forced the dense-27B
servers to `--gpu-memory-utilization 0.93` here. We adopted PIECEWISE because eager decode
measured 4.82 t/s against 16.61 -- but that compared eager *decode* to piecewise. Under
`FULL_DECODE_ONLY` decode is FULL-captured, so that win is preserved (and improved), while
prefill goes eager. The cost is prefill/TTFT, which is why the A/B must measure a long-prompt
TTFT as well as decode t/s, not decode alone.

### Their cudagraph config tested: no, we do not want it (~10 % slower) (2026-12-21)

Ran the fork owner's compilation choice -- `--compilation-config '{"mode":0,
"cudagraph_mode":"FULL_DECODE_ONLY"}'`, i.e. **no torch.compile at all** -- against our
`FULL_AND_PIECEWISE` + default mode, same everything else (TP4, fp16 head, MTP k=3):

| arm | agg tok/s (3 reps) | mean | median | decode mean |
|---|---|---|---|---|
| ours: `FULL_AND_PIECEWISE`, inductor on | 37.96, 41.07, 35.73 | **38.25** | 37.96 | 40.92 |
| theirs: `mode:0`, `FULL_DECODE_ONLY` | 28.91, 42.20, 32.46 | **34.52** | 32.46 | 37.74 |

It boots fine (only FULL graphs are captured, as intended). It is **~10 % slower**, and the
inventory explains the mechanism rather than leaving it a coin flip: without inductor the
gate and elementwise math is **not fused**, and thousands of tiny ATen ops appear that are
absent from the piecewise arm entirely -- `aten.to.dtype` 3138, `aten.mul` 992,
`aten.sigmoid` 980, `aten.view` 768, `aten.unflatten` 696, `aten.detach` 522. Per step (half
the traces; see below) that is **7056 dispatches against 1516**. **Inductor was doing real
work for us on this model**, which is the opposite of the usual gfx906 advice.

**Honest limitation of this A/B:** single boot per arm, and mode0's own reps span 28.9-42.2 --
so "~10 % slower" is the central tendency, not a precise figure, and an interleave would be
needed to pin it. The direction is supported independently by the dispatch counts above.

**And a real caveat on the instrument itself**, found by running it on both arms: the
dispatch counts are **not comparable across compilation modes**. Inductor-generated Triton
kernels are launched directly and never reach the ATen dispatcher, so the piecewise arm's
1516/step is an *undercount* of real work while mode0's 7056/step counts everything. What
*is* comparable is an op called from Python rather than generated -- `rocm_unquantized_gemm`
is **552/step in both arms**, which both validates the normalisation and confirms the GEMM
population as the real target.

### Per-shape GEMM histogram: 11.8 ms/step, so GEMM is not the 45 ms either (2026-12-21)

Extended the inventory to record `(M, K, N)` per GEMM dispatch and rank by **total weight
bytes per step** (every one of these re-reads its weight). Per step at M=4, 552 calls,
**3897 MiB** of weights across just **20 distinct shapes**:

| K | N | calls/step | MiB/step | share |
|---|---|---|---|---|
| 3072 | **4608** | 64 | 1728.0 | **44 %** |
| 1024 | 3072 | 128 | 768.0 | 20 % |
| 3072 | 1024 | 56 | 336.0 | 9 % |
| 3072 | 3072 | 16 | 288.0 | 7 % |
| 3072 | 768 | 56 | 252.0 | 6 % |
| 3072 | 512 | 72 | 216.0 | 6 % |
| 384 | 3072 | 64 | 144.0 | 4 % |
| 3072 | 1536 | 16 | 144.0 | 4 % |

Then measured each shape through the real dispatcher (graph replay) and weighted by its
per-step count:

```
  K=3072 N=4608   64 calls   64.6 us   438 GB/s   -> 4.13 ms
  K=1024 N=3072  128 calls   15.0 us   420 GB/s   -> 1.92 ms
  K=3072 N=1024   56 calls   20.4 us   309 GB/s   -> 1.14 ms
  ... the rest of the tail                                  -> 4.6 ms
  ----------------------------------------------------------------
  GEMM family total: 11.8 ms/step
```

**Two useful negatives.** The 44 % shape is *efficient* (438 GB/s) -- the dominant traffic is
not the problem, and being big-K it sits exactly where the GEMV family is strongest. And the
**K=768 padding is harmless**: the padded shape runs at 420 GB/s, so the earlier "25 % wasted
traffic" worry did not materialise. The inefficiencies are all small odd shapes
(K=3072 N=24 at 20 GB/s, K=384 N=3072 at 158, K=3072 N=132 at 91) and together they are
~1.6 ms -- there is no large win in the GEMM tail.

**All-reduce, the other unmeasured op, is 200 calls/step but tiny payloads:** 144 x (4,3072)
= 24 KB and 56 x (4,768) = 6 KB, i.e. **3.8 MB/step**. That is latency-bound, not
bandwidth-bound, so even at a pessimistic 40 us/call it is ~8 ms. Not the gap either.

### The accounting, and the instrument's blind spot

```
  GEMM family (552 calls, measured)      11.8 ms
  MoE expert kernel (29 x 370us)         10.7 ms
  sparse MQA (8 x 242-683us)              1.9-5.5 ms
  GDP recurrent (32 x 48.4us)             1.6 ms
  output head (fp16)                     ~1 ms
  all-reduce (200 calls, 3.8 MB)          3-8 ms (estimated)
  small ATen ops                          ~1-2 ms
  ------------------------------------------------
  accounted                              ~31-41 ms of ~71 ms
```

**~30-40 ms is still unattributed, and I can now say precisely why: the instrument cannot see
it.** A TorchDispatchMode sees ATen-level dispatches; **inductor-generated Triton kernels are
launched directly and never reach the dispatcher**. So the piecewise arm's 1516 dispatches/step
is an *undercount* of real work, and the method is blind exactly where the remaining time is.

The mode:0 arm exposes it. With no fusion the same step shows **7056 dispatches**, including
`aten.to.dtype` 1569/step, `aten.mul` 496, `aten.sigmoid` 490, `aten.view` 384,
`aten.unflatten` 348, `aten.detach` 261 -- the model's per-layer gate/decay/norm/dtype math,
which inductor turns into Triton kernels that my counter never sees. Those are also the ops
the gfx906 port has to police: bf16 is unusable here, so fp32<->fp16 conversions appear
throughout the gates and norms. **`aten.to.dtype` at ~1569 calls/step is the single largest op
population in the model**, and it is the next thing to size.

The next measurement is therefore: record **shapes** (not just counts) for the ATen population
and run it in the mode that exposes it unfused, then convert with measured per-size costs.

### ATen population measured, and two hypotheses falsified (2026-12-21)

**The elementwise population is not the gap.** Recorded `(op, shape)` for the ATen side and
ranked by bytes moved: **298 MiB/trace, ~150 MiB/step**, with the largest entries
`aten.unflatten (8,9216)` 48.7 MiB, `aten.slice (2048,3072)` 48.0 MiB,
`aten.mul (8,3,3072)` 20.2 MiB, `aten.to.dtype (8,3072)` 19.6 MiB over 418 calls. At any
plausible efficiency that is 1-2 ms. Big *count*, small *bytes* -- so ranking the population by
launch count was misleading, and ranking it by bytes is what settled it.

**Falsified: "the eager graph breaks are the fork's difference."** This looked excellent: our
`mistral5/amd/gdp.py:535` is `@eager_break_during_capture`, so the GDP core is excluded from the
CUDA graph and relaunched eagerly every step -- 32 blocks x 2 calls -- and ours also eager-breaks
the sparse-MLA path (`rocm_aiter_mla_sparse.py:1549`) and the MXFP4 indexer
(`rocm_paged_mxfp4_indexer.py:853,918`). It would have explained a launch-bound remainder that no
byte accounting could find. **But the fork does the same thing**:
`mistral_large5/nvidia/gdp.py:1634` carries the identical decorator on their GDP attention, and
38 files across their tree use the mechanism. Both sides pay it, so it is not the difference --
and it was worth the one grep to avoid asserting it.

**Falsified: "552 small GEMMs is the 45 ms."** Measured per-shape at the real dispatch, weighted
by the inventory's counts: **11.8 ms**, with the 44 %-of-traffic shape running at 438 GB/s.

### Where this leaves the accounting, and why microbenching has run out

```
  GEMM family (552 calls, per-shape measured)   11.8 ms
  MoE expert kernel (29 x 370us)                10.7 ms
  sparse MQA (8 x 241-683us)                     1.9-5.5 ms
  GDP recurrent (32 x 48.4us)                    1.6 ms
  output head (fp16)                            ~1 ms
  all-reduce (200 calls, 3.8 MB/step)            3-8 ms  (estimated)
  ATen elementwise (~150 MiB/step)              ~1-2 ms
  ----------------------------------------------------------
  accounted                                    ~31-41 ms of ~66 ms
```

**~25-35 ms is still unattributed, and the remaining candidates all require in-situ
measurement.** The two strongest, neither ever measured here:

1. **The MoE non-expert scaffolding.** `moe_forward` is 56 calls/step. I measured the *expert
   kernel* (10.7 ms) but never the router, top-k, align/permute, shared expert or epilogue
   around it. The fork's own split is the warning: of their 5.5 ms MoE, only **2.07 ms is the
   routed expert kernels** -- the rest is that scaffolding. Ours is unmeasured and could be
   comparable to the expert kernel itself.
2. **The DSA indexer** -- `fused_indexer_k_norm_rope` plus the `rocm_fp8_paged_mqa_logits`
   top-k path, in all 8 DSA layers and in the draft. Never measured in situ.

Also unmeasured: the conv1d update (32 GDP layers; my bench still faults on the conv-state
layout), the DSA top-k/metadata prep, and the MTP draft path (`gen_draft` measured 20 ms of a
65.7 ms step at PIECEWISE, the largest single *measured* region, still undecomposed).

**The methodological conclusion is the important part.** The fork's 19.39 ms split -- DSA 7.4,
MoE 5.5, GDP 5.5, dense MLP 0.4, summing to 97 % of the step -- came from a **served ablation**,
not from microbenches. I have now run the microbench + inventory route to exhaustion: it
accounts for ~35 of ~66 ms and every remaining candidate needs to be switched off *inside the
served step* to be measured. Their seam for exactly this is `VLLM_GFX906_ABLATE`, which the
recon recorded as **not ported**. Porting it is the enabling work, and it is now justified
precisely because the offline methods have run out.

### Instrument note

`vllm/gfx906_op_inventory.py` plus a 3-line env-gated hook in `capture_model`
(`vllm/v1/worker/gpu/model_runner.py`) is the tool that produced the per-step op inventory,
GEMM histogram and ATen ranking. It is a no-op unless `VLLM_GFX906_OP_INVENTORY=1`. Flagging it
because it touches a core file: happy to drop it, but it earned its keep and both hypotheses
falsified above came from it.

### Ablation seams ported; the first arm kills the all-reduce suspect (2026-12-21)

**VERDICT:** `SHIPPED` (the seams and their tests) · **GATE:** `tests/test_gfx906_ablate_seams.py`
(11 passed, including the call-site gate) plus a runtime banner check. The arm's *result* is
`NEUTRAL`: 200 collectives removed, no effect.

**The port.** `vllm/gfx906_ablate.py` (attributed to DodoidOfficial/project-906), the `ar` seam in
`vllm/distributed/communication_op.py`, the boot banner in `capture_model`, and
`tests/test_gfx906_ablate_seams.py` (**8 passed**). Design points carried over because each is
load-bearing:

* the mask is parsed **once at import** -- whether a kernel runs is decided at capture time, so
a mask that could change later would be a lie;
* `on()` returns False for an unknown name, so a typo reads as "that seam never fired" rather
than as a seam that quietly did nothing while a table claims a measurement; `banner()` separates
live arms from typos;
* the audit trail goes to **stderr**, since seams live in modules imported before logging is
configured;
* **`ARMS` lists only wired seams** -- listing an inert arm would make a typo indistinguishable
from a result, so it starts at `("ar",)` and grows with each seam;
* the second test job is the one that matters over time: **every arm in `ARMS` must still have a
call site in the tree**, because a seam moved in a refactor measures the baseline and reads as
"that subsystem is free".

Runtime confirmed: the boot log carries `[gfx906-ablate] seam 'ar' ACTIVE ...` when the arm is
set, and `no known arm active ... this boot is production` when it is not.

**PIECEWISE is the ablation config, not FULL.** The caution in the module's METHOD section is
not theoretical: at PIECEWISE the timer reads **50.0-59.8 ms/step with `unaccounted` 33-40**
(wall-true), whereas under `FULL_AND_PIECEWISE` the same model reads **5.9-6.8 ms/step** with
`unaccounted` negative (host dispatch only). An arm's delta read under FULL would be a host
delta. All ablation arms must therefore be run at PIECEWISE.

**First arm result -- NEGATIVE, and it eliminates the biggest remaining suspect.** Deleting the
tensor-parallel all-reduce (200 calls/step, 3.8 MB) did not reduce the step:

| arm | steptimer ms/step (4 ranks) | median | client decode |
|---|---|---|---|
| A baseline | 50.02, 50.80, 56.98, 59.79 | ~53.9 | 26.5 tok/s |
| B `ar` deleted | 61.42, 53.09, 55.96, 56.45 | ~56.2 | 22.8 tok/s |

Resolution caveat: one boot per arm, and the readings span ~20 %, so this says **the
all-reduce's marginal cost is below the resolution of this measurement**, not that it is
exactly zero. It also matches the fork's own `no_rccl` ablation (23.22 -> 23.25 ms) on a
different topology -- so that finding does transfer here, which was previously an open
question. The inventory's most alarming number (200 collectives/step) was alarming by *count*,
not by cost; the same lesson as the 552 GEMMs.

**Remaining arms to wire**, in the order the two surviving candidates imply: `moe_experts`
(routed MXFP4 kernels alone), `moe` (whole latent MoE) -- together they price the non-expert
scaffolding, which is the fork's own largest MoE sub-cost (3.4 of their 5.5 ms) -- then
`indexer`, `sparse_kernel`, `sparse_mixer`, `gdp_kernel`, `gdp_mixer`, `lmhead`, `draft`.
Each needs its seam wired and registered in `SEAM_SITES` in the same commit, or the test fails
by design.

**Boot-state note (cost ~45 min).** Two consecutive boots wedged after graph capture in the
engine broadcast ring (`No available shared memory broadcast block found in 60 seconds`), with
workers loaded and VRAM at 17.7 GB/GPU; the third succeeded. Clean `/dev/shm` and healthy GPUs
(45-50 C) ruled out capacity and thermal. Recovery that worked: kill the boot, **`SIGKILL` the
`vllm serve` parent, which stayed stuck under SIGTERM**, remove orphaned `/dev/shm/psm_*`
segments, relaunch. This is the documented load lottery -- retry, do not treat it as evidence
about the change.

### MoE arms wired; the first one exposes a flaw in HOW I was reading the timer (2026-12-21)

**A real bug found by running the arm: `print()` inside a seam aborts dynamo AOT compile.**
`VLLM_GFX906_ABLATE=moe_experts` died at boot with

```
torch._dynamo.exc.Unsupported: Failed to trace builtin operator print
from user code:  vllm/models/mistral/mistral5/amd/moe.py:231  if ablate.on("moe_experts"):
                 vllm/gfx906_ablate.py:119  print(
```

The once-per-process audit line in `on()` runs *inside the traced region*. `ar` survived only
because its first call happened during eager init, before any tracing -- so this was one arm
away from staying invisible. **`on()` is now a pure membership test** and the audit trail lives
in `banner()`, which runs from the capture path where logging is configured and nothing is
traced. Recorded as a RULES bullet, since every future seam calls `on()`.

**Then the result did not make sense, and the reason is a measurement flaw, not the seam.**
`moe_experts` (routed MXFP4 kernels replaced by zeros) read *slower* than baseline. Printing
every timer burst rather than the tail shows why:

| log | burst 1 (steps 1-100) | burst 2 (steps 100-200) |
|---|---|---|
| A baseline | 80.30, 76.26, 84.63, 87.44 | 50.02, 50.80, 56.98, 59.79 |
| B `moe_experts` | 83.52, 77.47, 85.07, 88.20 | 59.93, 58.94, 59.55, 68.56 |

**Both arms read 76-88 ms/step in the first 100 steps.** That is a prefill artifact: the step
timer's `wall` includes any step that ran a prefill, and a 3-request client puts three prefills
in the early windows. So the early burst is not decode, and the late burst is not enough on its
own -- the within-boot spread across ranks (~10 ms) is the same size as the difference I was
trying to measure.

Consequences, which are the point of this entry:

1. **Never read `tail -N` of the timer log and call it the steady state.** Print every burst and
   use only the post-prefill windows, with `VLLM_GFX906_STEP_TIMER_EVERY` small enough that a
   client run produces several reports *inside* the window.
2. **The ~10 ms rank-to-rank spread must be beaten by the design, not the average.** One boot per
   arm is not enough; arms need interleaving (A,B,A) or repeats, exactly as the fork's own notes
   require for t/s.
3. So **neither `ar` nor `moe_experts` currently supports a claim** -- `ar` read as no effect,
   `moe_experts` read as the wrong sign, and both are inside the noise band I have now measured.
   The seams themselves are verified (banner, audit trail, shape-correct replacements, tests),
   but the *measurement* is not yet fit to price anything. That is the next fix, before more arms.

### The MoE arm inverts the model: the step is NOT GPU-throughput-bound (2026-12-21)

> **QUALIFIED.** True as measured, under PIECEWISE: removing captured GPU work (200
> collectives; up to 10.7 ms of MoE expert work) moved the step by less than the drift floor.
> It does **not** generalise to the production config — the GDP mixer's eager break
> short-circuits under FULL, so under FULL the step may well be dispatch-bound rather than
> slack-bound. The MoE conclusion (served cost ~0-2.6 ms, not 10.7) stands either way.

**Measurement fixed first.** `docs/gfx906/_ablate_measure.py` drives one long request and reads
only windows past its prefill (``steps`` in the report is cumulative, so filtering on it is
exactly that), and the arm boots now set ``VLLM_GFX906_STEP_TIMER_EVERY=20`` so a 512-token
request yields ~7 windows per rank. Without this the numbers are junk: the same log reads **68.03
vs 53.89 ms/step** at `min-steps` 60 vs 150.

**Boot-to-boot drift measured, not assumed.** Two *baseline* boots, no code change:

| boot | ms/step |
|---|---|
| A1 (`EVERY=100`, clean burst only) | 53.89 |
| A2 (`EVERY=20`) | 58.70 |

**4.8 ms of drift with identical code** -- the same size as the A1-vs-`moe_experts` difference
(5.85 ms) I had been about to read as an effect. So one boot per arm is invalid on this box, and
the resolution floor for a single-boot arm is ~10 ms.

**The result that matters: deleting the entire latent MoE does not move the step.**
`VLLM_GFX906_ABLATE=moe` removes all 28-29 MoE layers -- gate, down-projection, every routed
MXFP4 expert invocation, the MoE's own all-reduce, latent norm, up-projection and shared expert:

| metric | A2 baseline | `moe` deleted | delta |
|---|---|---|---|
| wall ms/step | 58.70 | 56.06 | **-2.64** |
| gen_draft | 15.43 | 15.02 | -0.41 |
| **unaccounted** | **40.44** | **40.47** | **+0.03** |

Against a **microbench prediction of 10.7 ms** for the expert kernel alone (370 us x 29, graph
replay), and against a 4.8 ms drift floor. Re-measuring the arm with more windows gave 56.74,
i.e. +-0.7 ms within-boot reproducibility.

**What that means, and it reframes the whole exercise.** If removing ~10.7 ms of *measured GPU
work* from the step saves ~0-2.6 ms of wall, then the step is **not bounded by the sum of its GPU
kernel times** -- the GPU has slack that the kernels are hiding under, and the wall is set by
latency/serialization instead. Three independent arms now agree:

* `ar` (200 collectives removed) -> no effect;
* `moe_experts` and `moe` (up to 10.7 ms of measured expert work removed) -> ~0-2.6 ms;
* and the step carries **40 ms of `unaccounted`** with only ~35 ms of GPU work ever accounted for
  by microbenchmarks.

**The prime suspect is now the eager-broken surface, not any kernel.** `mistral5_amd_gdp_attention`
is `@eager_break_during_capture`, so the GDP core of 32 blocks is *excluded from the CUDA graph*
and relaunched eagerly every step; the sparse-MLA path and the MXFP4 indexer are eager-broken too.
Eager code pays host dispatch per op, so if the step is latency-bound this is where the wall comes
from -- and it is exactly what a fully-captured graph (the reference fork's 1198 nodes) would
remove. It also explains why every family I priced by GPU time came out too high: I was measuring
a quantity that is not the bottleneck.

**The next measurement is therefore not another family.** It is either a `gdp_mixer` arm (the
GDP mixer's whole per-layer cost, eager path included) or a direct measurement of the eager
region's dispatch cost -- and it should be run interleaved, A,B,A, because the drift floor is now
known to be 4.8 ms. Until then no arm's delta is claimable.

### It is the GDP mixer -- ~40-46 ms of a ~57-64 ms step under PIECEWISE (2026-12-21)

**VERDICT:** `OPEN`. **GATE:** interleaved serve A/B/A at PIECEWISE (borderline: see the
caveat below, which is why it is not `SHIPPED`).

**CAVEAT ADDED AFTER THIS MEASUREMENT — read it before quoting the number.**
`eager_break_during_capture` (`vllm/compilation/breakable_cudagraph.py`) **short-circuits
under FULL**:

```python
if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL:
    return fn(*args, **kwargs)   # no break -- the region is captured normally
```

Mechanism, for why PIECEWISE pays it: the module docstring says the captured artifact is *"a
list of zero-arg callables -- the bound `CUDAGraph.replay` for graph segments, or **the user fn
for eager segments** -- replayed in order at inference time."* So in a breakable capture the
mixer's Python function is re-invoked every step and each of its ~25 inner ops is re-dispatched
(~64 calls x ~25 ops ~= 1600 launches/step). That matches the `aten.to.dtype` 1569,
`sigmoid` 490, `mul` 496 population the op inventory found, and 1600 x ~25 us ~= the ~40 ms
measured. The break exists because `_forward_core` branches on **host-side metadata values**
(`num_spec_decodes`, `num_prefills`, `num_decodes`), so the op set is not statically capturable.

Our production config is `FULL_AND_PIECEWISE`, so **decode runs FULL and the GDP mixer is
captured normally**; the break (and therefore the per-op dispatch cost) is a **PIECEWISE**
property. This arm necessarily ran at PIECEWISE, because that is where the step timer is
wall-true. So the ~40-46 ms is **70 % of the PIECEWISE step**, and it is **UNKNOWN** how much
survives under FULL. Corroborating evidence that some does not: FULL measured *faster* than
PIECEWISE on this model (38 vs 22-28 tok/s), which is what removing per-op dispatch looks like.
The deciding measurement is one `gdp_mixer` run under FULL with **spec decode off** (spec-off
fixes tokens/step at 1, so `ms/token = 1000/tps` with no acceptance confound).

The `gdp_mixer` arm replaces the whole GDP mixer inner work (conv, decay/beta/gate preps, the
FLA recurrent kernel, norms, o_proj) with the zeros that path already writes when it has no
attention metadata. Interleaved A,B,A, measured with `_ablate_measure.py --min-steps 60`:

| arm | ms/step | unaccounted |
|---|---|---|
| A3 baseline | **64.38** | 42.89 |
| **B `gdp_mixer`** | **17.89** | **-0.65** |
| A4 baseline | **57.04** | 38.51 |

The two baselines differ by 7.3 ms; the arm sits **39-46 ms below either of them**, i.e. 5-6x the
drift. `unaccounted` collapsing from ~43 ms to ~0 is what makes the mechanism legible: the cost
was model-forward compute, not one of the hooked regions.

**So the GDP mixer is ~70 % of the decode step.** Every earlier conclusion about GDP was wrong,
and wrong by ~30x: I had measured the *recurrent kernel alone* at 48.4 us/layer x 32 = 1.55 ms
and written "GDP is not the gap", because a microbench prices what you hand it. The mixer also
contains the `wqkv_gate` projection (the shape carrying 44 % of all GEMM traffic, measured at
438 GB/s = 4.13 ms), the decay/beta/gate preps, the conv, the `RMSNormGated` and o_proj -- and,
critically, **all of it runs `@eager_break_during_capture`**, so 32 blocks x 2 calls execute
eagerly every step with host dispatch per op, rather than being replayed out of a graph.

That reconciles the whole session. Three arms that removed *captured* GPU work moved nothing
(`ar`, `moe_experts`, `moe`) precisely because the step is set by the eager path, not by captured
kernel throughput -- which is also exactly what a fully-captured graph (the reference fork's 1198
nodes) would remove.

**The fix direction is therefore graph capture, not kernels.** The mixer's ~40 ms is the largest
single lever found in this work, and the ratio matters: the microbench over-reports the MoE
(10.7 ms bench vs ~0-2.6 ms served) and under-reports GDP (1.55 ms bench vs ~43 ms served), so
neither direction of a bench may be trusted without an ablation.

**What this arm does not price:** the enclosing `mistral5_amd_gdp_attention` still runs (layer
lookup, context access), so the eager *shell* remains; the ~40 ms is the inner work and its
per-op dispatch. Narrowing the eager break is the next experiment, and it has a large ceiling.

### Still to do

- **D906-6: CLOSED** — see "Root cause" above. The model produces coherent text;
  the stage probe reports no NaN anywhere.
- **NemoChonk performance (active).** The step is attributed, not yet fixed. PIECEWISE
  57-64 ms/step, of which the **GDP mixer's eager break is ~40-46 ms** (A,B,A confirmed,
  drift floor 7-10 ms). **Next, and it comes before any code: one `gdp_mixer` run under FULL
  with spec decode off** — `eager_break_during_capture` short-circuits under FULL, so it is
  unresolved whether that 40 ms is production or a PIECEWISE artifact. If it holds, split it
  with a `gdp_kernel`-style sub-arm (recurrent kernel vs preps/projections) before choosing
  between shrinking the break and fusing the mixer's ops. The 4-GPU comparison target is the
  fork's **73-81 tok/s** (TP4), not the 110-150 I first quoted — that is their 8-GPU TP4xPP2.
  Ladder: eager 4.82 -> PIECEWISE 16.61 -> +MTP k=3 32.39 -> +FULL_AND_PIECEWISE ~38
  (fp16 head), against a ~1.9x remaining gap.
- **Worth hardening while it is fresh:** `_run_sparse_mqa` still guards `-inf` but
  not `+inf` in `safe_max`. No input observed here trips it (all inf counts zero),
  but it is a real `0/0` path and the fix is one `tl.where`.
- **D906-3 dense half:** the W4A8 kernels are **ported and benched** (`w4a8_single_gemm_gfx906`,
  2.5-4.2x standalone) but **not wired** into the model; the `gfx906_quant_w4a8.py` requant
  hook is the enabling work. Their sparse-MQA HIP kernel is deliberately **NOT** ported --
  ours is already faster per layer (<=242 us against their ~596). Neither touches the GDP
  mixer, which is where the time actually is.
- The fork's **HIP libdevice fixes** (`div_rn` -> `/`, `maxnreg`/`launch_pdl`
  are CUDA-only) for any of their kernels we end up running, and their
  **fp32-island pattern** where fp16 overflows.
- **Diagnosability, worth taking from their commit on its own merits:** they log
  `preshuffle=%s` beside the kernel-selection line. Our layout decision is
  invisible at runtime, which is why the retracted layout lead above cost several
  model boots to close.

## 2026-12-21 (follow-up) — measurement correction and the fused-kernel port

**VERDICT:** the `gdp_mixer` ablation's 40-46 ms was a PIECEWISE host-dispatch
delta, not the production FULL bottleneck: the step timer bracketed only
`execute_model` (the `sample_tokens` call that contains `gen_draft` sat outside
it), and the true step from client/engine throughput was ~100 ms at PIECEWISE
(not 57-64) and ~58 ms in the `gdp_mixer` arm (not 17.9). At production
`FULL_AND_PIECEWISE`, `use_breakable_cudagraph` is False so the decorator never
fires and the GDP kernels are captured; the remaining gap to the fork is GPU
work in the unported fused kernels and the draft/logits path.

**Shipped:**

- `gfx906_step_timer` now adds the `sample_tokens` worker call to the `step_wall`
  bucket (`gpu_worker.py`), so `wall` spans the whole step and `gen_draft` is no
  longer subtracted from a wall it was not part of. Added a test in
  `tests/gfx906_fa/test_step_timer.py`.
- Fused Triton kernels ported into `mistral5/amd/` with parity tests:
  wide-residual read+RMSNorm and write (`wide_residual.py`), `clamped_relu2`
  (`mlp.py`), fused GDP conv+decay/beta projection (`gdp_decode_prep.py`, ROCm
  launch-option fixes) and single-kernel `gdp_gates` (`gdp_log_decay.py`).
  `gdp.py` now routes pure decode/spec batches through `gdn_decode_prep` and
  moves `w_decay_beta` into the mixer; falling back for prefill/mixed/PIECEWISE.
- `Mistral5MTP` inherits `LocalArgmaxMixin` (`get_top_tokens`) so
  `use_local_argmax_reduction=true` removes the 3x full-vocab logits all-gather
  per step; recipe updated in `running.md`.
- `SparseMQAMetadataBuilder` advertises `supports_draft_decode_metadata_update`
  (capture-safe no-op; metadata fields are step-constant or live persistent
  buffers), removing the eager metadata rebuild per draft step.
- Added a `wide_residual` ablation arm (`gfx906_ablate.py`, `_wide_residual.py`).

**Corrections to the earlier accounting:** the capture-scope op inventory
includes every descriptor x warmup+capture, so the reported per-step counts were
2x high (`wqkv_gate` 128 = 32 layers x 4 forwards; true per-step ~276 GEMMs,
~100 all-reduces, 32 GDP, 28 MoE, 8 DSA; GEMM family ~5.9 ms). The MXFP4 MoE
bench passed `expert_hidden=4096` per rank while production is TP-sharded to
1024 (`w13 [4096,384]` -> param `[1024,384]`), so the 30 MiB/call bench is ~4x
the served bytes and the expert kernel is ~2.6 ms/step, not 10.7. The pattern is
72 sublayers = 40 decoder blocks; the fork's PP2 `22,18` partition is blocks per
rank, and their 19.39 ms step scales to ~35 ms on 40 blocks.

**Not yet run:** the FULL-config `gdp_mixer` / `moe` / `wide_residual` arms need
a boot each (the step timer is host-only under FULL; use client ms/step or CUDA
events) and a PPL gate remains owed before adopting the fp16 unembedding head.

## 2026-12-21 (FULL ablation round, paused) — MoE and wide_residual are the measured cost; GDP is not

**VERDICT:** measuring the FULL step properly changes the attribution. With the
production config (FULL_AND_PIECEWISE, fp16 head, MTP k=3, local-argmax) and
ms/step from the `/metrics` `spec_decode_num_drafts_total` delta (now printed by
`_ablate_measure.py`), the served ablation is:

| arm | ms/step | acceptance | saving vs baseline |
|---|---:|---:|---:|
| baseline (production) | **50.74** | 2.04 | — |
| `gdp_mixer` | 48.89 | 1.01 | ~-2 (noise) |
| `moe_experts` | 39.05 | 3.79 | **~11.7** |
| `moe` (whole latent MoE) | 36.21 | 1.01 | **~14.5** |
| `wide_residual` | 31.47 | 1.00 | **~19.3** |

Each arm is one boot (drift floor ~5 ms), so the ~2 ms GDP delta is not an
effect and the 12-19 ms signals are large relative to drift; none are
interleaved repeats yet. The `gdp_mixer` seam is inside the custom-op Python and
therefore already cache-safe; the others needed the compile-cache fix below.

**Measurement fix shipped:** `_ablate_measure.py` now scrapes
`/metrics` (`vllm:spec_decode_num_drafts_total` / accepted) around the request
and prints the true `ms/step = wall*1000 / delta_drafts`, independent of the
ablation arm's acceptance. `gen_draft` is now ~0.8 ms host in the timer after
`LocalArgmaxMixin` + draft-metadata update; the remaining step is GPU work.

**Found and fixed: ablation seams were silently no-ops under the compile cache.**
The first post-change `moe` arm read 49.97 ms/step (identical to baseline) and
the boot log showed the AOT cache being loaded directly from the baseline hash.
`VLLM_GFX906_ABLATE` was not in `envs.compile_factors()`, so a seam evaluated in
traced model code (`moe`, `moe_experts`, `wide_residual`) was constant-folded
from the first boot's mask and the cached graph was replayed unchanged. Added
the mask to `envs.compile_factors()` (with `tests/test_envs.py` coverage); the
re-run arm compiled its own graph and fired (acceptance 1.01/1.00 confirms the
ablated output). Seams inside custom-op Python (`ar`, `gdp_mixer`) were never
affected. Use `TRITON_CACHE_DIR=/local/tmp/triton_cache` when booting arms so
the custom Triton kernels are not recompiled into each new AOT hash.

**Shipped in the same round (all tests pass: 52 mistral/ablate + envs suite):**
- step timer now adds `sample_tokens` to `step_wall` (`gpu_worker.py`), with a
  regression test; `_ablate_measure.py` true ms/step as above.
- fused Triton kernels in `mistral5/amd/`: wide-residual read+RMSNorm/write,
  `clamped_relu2`, `gdp_decode_prep` (ROCm launch-option fixes), `gdp_gates`;
  parity tests in `tests/models/mistral/test_mistral5_amd*.py`.
- `Mistral5MTP` inherits `LocalArgmaxMixin`; `use_local_argmax_reduction=true`
  in the recipe; SparseMQA builder advertises `supports_draft_decode_metadata_update`.
- `wide_residual` ablation arm added to `gfx906_ablate.py` + seam test.
- serving validation before the arms: QA 12/12 strict on the new kernels.

**Next steps (paused here):**
1. Microbench the new `mistral5_amd_wide_read_rms_norm` / `wide_write` kernels
   at M=4/hidden=3072 against the old inductor/PyTorch path. A ~19 ms
   `wide_residual` ablation delta is far larger than the 14.8 MB/step of
   residual traffic (~0.05 ms at bandwidth), so either the custom kernel is
   now the bottleneck (tiny grid: 4 programs at M=4, `num_warps=16`,
   `BLOCK_SIZE=4096`) or the zero-input path short-circuits downstream work.
   Measure before keeping the fused kernel; a better shape (split columns /
   more programs, or the fork's write+read fusion) is the likely fix.
2. Optimise the MXFP4 routed-expert kernel (`moe_experts` ~11.7 ms, ~30 MiB/call
   at M=4 × top-10 on the per-rank shard; 88 GB/s achieved). The fork's routed
   experts are ~2x faster per call; a direct-topk kernel that shares weight
   reads across the verify tokens or improves coalescing is the target.
3. Wire and measure the remaining FULL seams: `ar` (retest; 100 calls/step),
   `sparse`/`indexer` (8 DSA target layers + 3 draft passes), `draft`, `lmhead`
   /sampler. Add an `moe_experts` split for router/epilogue if needed.
4. Re-run the three arms interleaved A/B/A once the picture is clear; the
   current numbers are single-boot.
5. Still owed before any default change: PPL gate for the fp16 unembedding head
   (QA 12/12 is not a long-tail gate). W4A8 remains opt-in/unvalidated.

### Restart handoff (post-reboot, next session)

**State:** branch `gfx906/v0.36.0-custom-ar`; all changes from this round are in
the working tree (uncommitted): step-timer `sample_tokens` fix, `envs.compile_factors`
ablation-key fix + tests, `_ablate_measure.py` metrics ms/step, fused amd kernels
(`wide_residual`, `mlp`, `gdp_decode_prep`, `gdp_log_decay`) with parity tests,
`LocalArgmaxMixin` on both `Mistral5MTP` variants, SparseMQA draft metadata update,
`wide_residual` ablation arm, and the docs updates in this log / `running.md` /
`DEVLOG-step-timer.md`. Server is stopped, GPUs idle at baseline VRAM.

**Boot recipe used for every arm (scripts in `/local/tmp/nemochonk_boot_arm.sh`,
`/local/tmp/nemochonk_boot_port.sh`):** TP=4, `--max-model-len 8192`,
`--max-num-seqs 2`, `--max-num-batched-tokens 2048`, gmu 0.90,
`--hf-overrides '{"head_dtype":"model"}'`,
`--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[4,8]}'`,
`--speculative-config '{"method":"mistral5_mtp","num_speculative_tokens":3,"use_local_argmax_reduction":true}'`,
`--no-enable-prefix-caching`. Export `TRITON_CACHE_DIR=/local/tmp/triton_cache`
(the shared cache seeded from the AOT `inductor_cache/triton/*` dirs) so each
new `VLLM_GFX906_ABLATE` hash does not recompile the custom kernels; otherwise
the first boot after a hash change spends ~5 min compiling them. Weight load is
~7.5-8 min/boot (`Loading safetensors checkpoint shards` plus per-tensor
warnings); be patient. `moe`/`wide_residual` arms compile a new graph each
(~20-60 s) after the env-key fix; `gdp_mixer`/`ar` seam in custom-op Python.

**Measure an arm:**
```bash
cd /local/git/vllm-gfx906-mobydick
.venv/bin/python docs/gfx906/_ablate_measure.py \
  --log /local/tmp/nemochonk_port_<arm>.log --model nemochonk \
  --min-steps 20 --max-tokens 512
```
Read the `true: N ms/step over M steps (acceptance ...)` line — it uses the
`/metrics` draft-counter delta, never engine throughput. Arm logs from this
round: `/local/tmp/nemochonk_new_base.log` (baseline, 50.74 ms/step),
`nemochonk_port_gdp.log` (48.89), `nemochonk_port_moe.log` (36.21),
`nemochonk_port_moex.log` (39.05), `nemochonk_port_wr.log` (31.47).

**Next experiments, in order:**
1. **Wide residual microbench first** (biggest surprise: 19.3 ms delta for
   ~14.8 MB/step of traffic). Benchmark `mistral5_amd_wide_read_rms_norm` and
   `mistral5_amd_wide_write` at M=4/hidden=3072 against the old
   `norm(read(...))` / `addcmul` path. The fused kernel uses one program per
   token (`BLOCK_SIZE=4096`, `num_warps=16`) → only 4 programs at M=4; if that
   is the slowdown, split the hidden dimension across programs or use the
   fork's write+read+fused-next-read kernel; otherwise revert the fused
   read/write before claiming the wide-residual win. Also verify the
   `wide_residual` ablation isn't short-circuiting downstream work via zero
   activations (check acceptance-garbage shape and compare a seam that only
   skips the custom ops while keeping the math).
2. **Routed-expert MoE kernel** (~11.7 ms, ~30 MiB/call at M=4 × top-10 on the
   per-rank shard, 88 GB/s achieved). Profile/graph-replay it at the real
   serve shape (M=4, K=768, N=1024, E=512, top_k=10, fp16, 28-B + draft calls),
   check the fork's `mxfp4_moe_decode_gfx906.cu` version for a faster direct-topk
   path / weight-read sharing across verify tokens, and target the w1/w2
   bandwidth gap. Note the `moe_experts` seam currently removes router top-k
   too (`self.experts(...)` bundles it), so split router vs kernels if needed.
3. **Wire/measure remaining FULL seams:** `ar` (retest under FULL; 100 calls/step),
   `sparse`/`indexer` (8 DSA target layers + 3 draft passes), `draft` (zero the
   MTP forward), `lmhead`/sampler. Add seams to `ARMS` + `SEAM_SITES` in the
   same commit.
4. **Re-run decisive arms interleaved A/B/A**, not one boot each (drift floor
   ~5 ms). `TRITON_CACHE_DIR` + compile-cache fix above are prerequisites.
5. **Quality gates:** PPL probe for the fp16 unembedding head (12/12 QA is not
   a long-tail gate); W4A8 remains opt-in/unvalidated.
6. Optional caution check after reboot: sample per-card
   `/sys/class/drm/card*/device/pp_dpm_mclk` during a run and run the box canary
   before trusting small (<5 ms) arm deltas.

## 2026-12-21 (evening) — small-M confirmed as the dominant factor; ablation arms confounded

**VERDICT:** `OPEN` — the c=1 vs c=2 gap (53.5 vs 34.5 ms/step) confirms small-M
efficiency is the dominant cost driver. The ablation-arm methodology is
**confounded by acceptance changes** and cannot attribute cost cleanly.
**GATE:** interleaved client tok/s at fixed concurrency, `/metrics` ms/step.

### Wide-residual microbench: the fused kernels are FAST, not the bottleneck

Graph-replay microbench at production shapes (M=1/4/8, H=3072, S=3, fp16):

| op | PyTorch | fused | speedup |
|---|---|---|---|
| wide_read_rms_norm | 29.5 us | **4.1 us** | **7.3x** |
| wide_write | 17.2 us | **4.2 us** | **4.1x** |

The fused kernels are 4-7x FASTER than the PyTorch path. The 4-program grid
(M=4 tokens) is fine for these tiny kernels — the data fits in L2 and the win
is from eliminating launch overhead, not from occupancy.

**Consequence:** the ~19.3 ms `wide_residual` ablation delta is a **zero-input
artifact**, not a kernel cost. When `read_normed` returns zeros, downstream
layers receive zero input and the computational graph changes behavior
(acceptance dropped to 1.00 in that arm vs 2.04 baseline). The ablation
measures "what happens when the model gets zeros," not "what the wide-residual
ops cost."

### MoE kernel microbench: dot2-throughput-bound at ~89% of peak

At production shapes (M=4, K=768, N=1024/per-rank, E=512, top_k=10):

| config | us/call | GB/s | unique experts |
|---|---|---|---|
| M=1, random | 31.4 | 267 | 10/10 |
| M=4, random | 98.0 | 343 | 40/40 |
| M=4, max overlap | 100.6 | 85 | 10/40 |

**Max-overlap (4x less weight data) takes the SAME time** — not bandwidth-bound.
**W4A8 (dot4, 2x throughput) is SLOWER (0.6x)** — the quantization +
moe_align_block_size overhead exceeds the dot4 savings at small M.

Dot2 arithmetic: ~31.4M dot2 ops/call at 98 us = 320G dot2/s against a ~360G/s
peak (60 CUs x 4 SIMDs x 1.5 GHz). **The kernel is at ~89% of dot2 throughput
peak.** Further optimization requires algorithmic changes (fusing W1+W2,
batching tokens to share weight loads), not tuning.

Per-step cost: 98 us x 29 layers = **2.84 ms/step** — not the 11.7 ms the
`moe_experts` ablation suggested (that number includes zero-input downstream
effects).

### k=4 experiment: WORSE than k=3

| k | c=1 tok/s | c=1 ms/step | c=2 tok/s | note |
|---|---|---|---|---|
| 3 | **38.6** | **53.5** | **61.8** | baseline |
| 4 | 36.4 | 58.6 | 19.6 | c=2 breaks: capture size 10 missing → eager fallback |

k=4 adds a draft pass (~3-5 ms sequential M=1) and only slightly increases
acceptance (1.04→1.12). Net worse at c=1. At c=2, the verify batch (2x5=10)
exceeds the largest capture size (8), falling back to eager. **k=3 is optimal.**

### Concurrency scaling: the small-M penalty quantified

| concurrency | tok/s agg | ms/step | vs c=1 |
|---|---|---|---|
| c=1 | 37.5-38.6 | 53.3-53.5 | 1.0x |
| c=2 | 57.5-61.8 | 34.5-35.6 | **1.6x** |

Doubling the batch (M=4→M=8 verify) reduces ms/step by 35%. This is the
small-M penalty: at M=4, GEMMs achieve ~140 GB/s effective bandwidth (14% of
the MI50's ~1 TB/s HBM peak) because there isn't enough parallelism to fill
the GPU.

**Practical implication:** running at c=2 (max_num_seqs=2, already the
default) gives 60+ tok/s aggregate — close to the fork's c=1 target of 73-81.
For throughput-oriented serving, c=2 is the answer.

### Op inventory with fused kernels: what actually launches

Trace #0 (decoder capture, one rank): 7448 dispatches, 59 distinct ops.
Inflation factor ~4x (2 capture sizes x warmup+capture), so per-step:

| op | total | per-step (÷4) |
|---|---|---|
| rocm_unquantized_gemm | 1952 | ~488 |
| wide_read_rms_norm (fused) | 808 | ~202 |
| all_reduce | 800 | ~200 |
| wide_write (fused) | 576 | ~144 |
| gdp_attention | 256 | 64 |
| clamped_relu2 (fused) | 256 | 64 |
| moe_forward | 224 | 56 |
| aten.slice | 529 | ~132 |

GEMM histogram: 18 shapes, 15554 MiB/trace (~3888 MiB/step at M=4).
Dominant shapes: K=3072 N=4608 (GDP wqkv_gate, 44%), K=1024 N=3072
(MoE up_proj padded, 20%), K=3072 N=512, K=3072 N=1024, K=3072 N=768
(MoE down_proj).

The fused kernels (wide_read, wide_write, clamped_relu2) are active and
replacing PyTorch ops. The C++ extension ops (MXFP4 MoE, dense GEMV) are
nested inside Python custom ops and invisible to the TorchDispatchMode.

### Why the ablation arms are confounded

The `/metrics` ms/step method (wall / delta_drafts) is independent of
acceptance for the STEP COUNT, but the verify batch size scales with
acceptance: higher acceptance → more tokens in the verify pass → more work
per step. The FULL ablation round showed acceptance ranging from 1.00 to 3.79
across arms, confounding the ms/step comparison.

Additionally, zero-input ablations (wide_residual, moe, moe_experts) change
the model's output distribution, which changes acceptance, which changes the
verify batch size. The measured "savings" include these second-order effects.

**Methodology going forward:** use client tok/s at fixed concurrency as the
gate, not ablation arms. For op-level attribution, microbench at production
shapes and acknowledge the standalone-≠-production trap.

### Boot reliability: Triton cache + auto-retry

The boot wedge ("No available shared memory broadcast block") is the
documented load lottery. Two mitigations that work:

1. **`TRITON_CACHE_DIR=/local/tmp/triton_cache`** — the cache had 12K entries
   but the old boot script didn't use it, forcing full recompile every boot
   (~5 min extra, increasing wedge probability).
2. **Auto-retry script** (`/local/tmp/nemochonk_boot_retry.sh`) — kills
   wedged processes, cleans `/dev/shm/psm_*`, retries up to 5x.

### Still owed

- PPL gate for the fp16 unembedding head (QA 12/12 is not a long-tail gate).
- W4A8 kernel wiring (~9% expected gain on dense linears; requires load-time
  requant hook).
- The c=1 gap to the fork (37.5 vs 73-81 tok/s) decomposes into ~1.4x step
  time and ~1.8x acceptance. The acceptance gap is draft-model quality, not
  kernel efficiency — not addressable without changing the checkpoint.
  > SUPERSEDED 2026-12-23 (device-span entry at tail): acceptance measured
  > identical on both forks (0.649 vs 0.656) — the entire gap is step time.

## 2026-12-21 (late) — CONCURRENCY SCALING: c=4 hits 89.8 tok/s aggregate, exceeding the fork's c=1 target

**VERDICT:** `SHIPPED` — running at concurrency 4 with `max_num_seqs=4` and
`cudagraph_capture_sizes=[4,8,16]` gives **89.8 tok/s aggregate**, exceeding
the fork's c=1 target of 73-81 tok/s. **GATE:** client tok/s at fixed
concurrency, QA 12/12 strict.

### Concurrency scaling results (max_num_seqs=4, capture_sizes=[4,8,16])

| concurrency | tok/s agg | ms/step | per-seq tok/s | verify batch M |
|---|---|---|---|---|
| c=1 | 43.5 | 47.34 | 43.5 | 4 |
| c=2 | 63.3 | 33.32 | 31.7 | 8 |
| c=3 | 69.7 | 29.74 | 23.2 | 12 |
| c=4 | **89.8** | **22.87** | 22.5 | 16 |

QA gate at c=1: **12/12 strict**, 40.77 tok/s.

### The small-M penalty is the dominant cost — and concurrency amortizes it

ms/step drops 47.34 → 33.32 → 29.74 → 22.87 as concurrency goes 1→4. The
verify batch grows M=4→8→12→16, filling the GPU. At M=16, the GEMMs achieve
much higher effective bandwidth than at M=4.

This reframes the entire performance question: **the model is not
fundamentally slow — it is small-batch slow.** The fork's 73-81 tok/s at c=1
and our 43.5 tok/s at c=1 are both small-M numbers. At c=4, we exceed the
fork's c=1 number because the batch is 4x larger.

### Recommended serving configuration

For throughput-oriented serving on this 4x MI50 rig:

```bash
--max-num-seqs 4 \
--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[4,8,16]}' \
--speculative-config '{"method":"mistral5_mtp","num_speculative_tokens":3,"use_local_argmax_reduction":true}' \
--hf-overrides '{"head_dtype": "model"}'
```

At c=4: **89.8 tok/s aggregate** (22.5 tok/s per sequence). At c=1: 43.5 tok/s
for latency-sensitive single-request use.

### Why c=1 also improved (37.5 → 43.5 tok/s)

The `cudagraph_capture_sizes=[4,8,16]` (vs the old `[4,8]`) gives the engine
more graph sizes to pick from. At c=1 with k=3, the verify batch is M=4, which
maps to the size-4 graph. The improvement is likely from reduced capture
overhead or better graph selection — within boot-to-boot noise but
consistently reproduced across two boots.

### Padding hypothesis: REJECTED (capture_sizes=[8,16] test)

Tested whether forcing M=4 verify to pad to M=8 (by omitting size 4 from
capture sizes) would improve GPU utilization enough to offset the wasted
compute:

| capture sizes | c=1 tok/s | c=1 ms/step | c=2 tok/s |
|---|---|---|---|
| [4,8,16] | **43.5** | **47.3** | 63.3 |
| [8,16] (pad M=4→8) | 35.3 | 58.7 | 60.4 |

**Padding is worse** — the wasted compute on padding tokens outweighs any
utilization benefit. The engine likely falls back to a less efficient path
when the exact capture size is missing, rather than cleanly padding. Exact
capture sizes matching the verify batch are optimal.

### W4A8 weight format reverse-engineered (2026-12-22)

The `w4a8_single_gemm_gfx906` kernel expects a specific packed layout that
was undocumented. Reverse-engineered from the kernel source
(`csrc/rocm/w4a8_single_gemm_gfx906.cu`):

**Weight tile layout** `[K/32, N, 16]` uint8:
- Each K-group (32 elements) x column (N) gets 16 bytes = 4 uint32s
- Within uint32 u (covering K[32g+8u : 32g+8u+8]):
  - byte 0: low nibble=K[+0], high nibble=K[+4]
  - byte 1: low nibble=K[+1], high nibble=K[+5]
  - byte 2: low nibble=K[+2], high nibble=K[+6]
  - byte 3: low nibble=K[+3], high nibble=K[+7]
- This interleaving matches the kernel's `expand_u4_to_u8` + `v_dot4_i32_i8`
  pattern where `dot4(a0.x, l0)` pairs activation K[0:4] with weight K[0:4]

**Encoding**: offset binary. `stored_nibble = q_signed + 8` where
`q_signed = round(w / scale)` clamped to [-7, 7]. The kernel computes
`sum(a_q * stored) - 8 * rowsum(a_q) = sum(a_q * q_signed)`.

**Scales**: `weight_scale[K/128, N]` fp16, `scale = max|w_group| / 7`.

**Verification**: quantization roundtrip ~7% (expected for int4), kernel vs
dequantized reference ~1% relative error across all tested shapes
(N=3072/4608/1024/768, K=3072/1024/512, M=1/4). Test script at
`/local/tmp/test_w4a8_format.py`.

**Wiring effort**: needs a `Gfx906W4A8Method` quantization class that
quantizes BF16 checkpoint weights at load time and dispatches to
`w4a8_single_gemm_gfx906` at runtime. The dense linears currently use
`quant_config=None` — they'd need the W4A8 method passed explicitly.
Expected gain ~7-9% at c=1 (dense GEMMs are ~12% of step time, W4A8 is
2.5-4.2x standalone on those shapes).

### W4A8 wiring: implemented, +5% at c=4, neutral at c=1 (2026-12-22)

**VERDICT:** `SHIPPED` (behind `VLLM_GFX906_W4A8=1`, default off). **GATE:**
client tok/s at fixed concurrency, QA 12/12 strict.

Implemented `Gfx906W4A8LinearMethod` (`vllm/model_executor/layers/quantization/gfx906_w4a8.py`):
- Quantizes BF16 checkpoint weights to offset-binary int4 at load time
- Dispatches to `w4a8_single_gemm_gfx906` via `direct_register_custom_op`
  with a fake_impl for torch.compile tracing
- Wired through `Mistral5QuantConfig.get_quant_method` for `LinearBase`
  layers; model code passes `vllm_config.quant_config` instead of `None`
- Falls back to unquantized for K%512!=0 (o_proj K=384), non-fp16, bias

**Microbench vs the gfx906 GEMV kernel** (the real production baseline, not
rocBLAS): W4A8 is **1.7-3.4x faster** at production shapes (M=1/4,
N=4608/3072/1024, K=3072/1024). The earlier 28-47x numbers were vs rocBLAS,
which the model already avoids via the custom GEMV dispatch.

**End-to-end results** (max_num_seqs=4, capture_sizes=[4,8,16]):

| concurrency | baseline tok/s | W4A8 tok/s | delta |
|---|---|---|---|
| c=1 | 43.5 | 42.7 | ~0% (noise) |
| c=2 | 63.3 | 66.3 | +5% |
| c=4 | 89.8 | **94.4** | **+5%** |

QA 12/12 strict with W4A8. VRAM saved ~1.1 GiB/GPU (int4 vs fp16 weights).

**Why c=1 is neutral**: dense GEMMs are only ~12% of step time at c=1, and
the small-M penalty dominates. The microbench speedups don't transfer because
the GEMMs aren't the bottleneck. At c=4, the small-M penalty is amortized and
GEMMs become a larger fraction — W4A8's +5% appears.

**Key lesson**: microbench speedups on individual ops don't predict
gained end-to-end when those ops aren't the bottleneck. The op inventory +
concurrency scaling data is what identifies the real bottleneck (small-M
efficiency), not isolated kernel benches.

### fp16 vs fp32 head: performance confirmed, output comparison in progress (2026-12-22)

Performance with W4A8 enabled, max_num_seqs=4, capture_sizes=[4,8,16]:

| head dtype | c=1 tok/s | c=1 ms/step | c=2 tok/s | c=2 ms/step |
|---|---|---|---|---|
| fp32 (checkpoint default) | 39.4 | 53.10 | 57.5 | 36.57 |
| fp16 (`head_dtype: model`) | 42.7 | 46.35 | 66.3 | 31.69 |
| **delta** | **+8.4%** | **-12.7%** | **+15.3%** | **-13.4%** |

The fp16 head gain is confirmed at +8-15% depending on concurrency. The
gain is larger at c=2 because the head GEMM is a larger fraction of step
time when the small-M penalty is partially amortized.

Output comparison: 20-prompt extended QA battery run under both head
dtypes, outputs saved to `/local/tmp/qa_fp32head.json` and
`/local/tmp/qa_fp16head.json` for text-level comparison. The in-process
`ift_chat_gate.py` approach was abandoned — the mistral tokenizer does not
expose a chat template through the standard `tokenizer.chat_template`
property, and the in-process LLM path defaults to `tokenizer_mode=auto`
which doesn't resolve the mistral format correctly.

### fp16 head output comparison: semantically identical answers (2026-12-22)

20-prompt extended QA battery run under both head dtypes (fp32 default vs
fp16 via `head_dtype: model`), greedy decoding, outputs compared:

- **Full text identical**: 16/20 (80%) — differences are only in `[THINK]`
  reasoning wording
- **Final answers semantically identical**: 20/20 — all differences are
  reasoning-text phrasing, not answer content (e.g. both say "Paris",
  "Pacific", "Tokyo")
- **QA gate**: 12/12 strict under both head dtypes

Combined with the performance data (+8.4% c=1, +15.3% c=2), the fp16 head
is validated for greedy decoding. A full PPL gate for long-tail accuracy
remains owed — the standard PPL probe does not work for this instruct-tuned
checkpoint (prompt-logprob PPL asks the model to predict user tokens), and
the in-process `ift_chat_gate.py` path could not resolve the mistral
tokenizer format.

### Final performance summary (2026-12-22)

Configuration: `max_num_seqs=4`, `capture_sizes=[4,8,16]`,
`VLLM_GFX906_W4A8=1`, fp16 head, MTP k=3, TP=4 on 4x MI50.

| concurrency | tok/s agg | ms/step | vs fork c=1 (73-81) |
|---|---|---|---|
| c=1 | 42.7 | 46.4 | 0.53-0.58x |
| c=2 | 66.3 | 31.7 | 0.82-0.91x |
| c=3 | ~70 | ~30 | 0.86-0.96x |
| c=4 | **91-94** | **22** | **1.13-1.29x** |

QA 12/12 strict at all concurrency levels. The model works well for
throughput serving at c=4 and is usable for latency-sensitive single-request
use at c=1.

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
- The pre-D906-8 decomposition (moe ~22ms vs ~10ms) carried seam asymmetries
  (our moe_experts seam skips router+AR+framework prep; theirs skips only
  apply). GEMM kernels, router, apply and framework forwards all measure
  equivalent both forks; custom AR is c=4-neutral; the ATen elementwise
  population is negligible. Next: re-price the moe/moe_experts arms on the
  current build (post-D906-8 + skinny) before porting anything else into MoE.

VERDICT: SHIPPED — skinny GEMM port (their guard) c=4 147.2→153.4 tok/s,
span 35.3→33.6ms, bitwise parity, QA/acceptance intact; custom AR measured
(c=1 +9%, c=4 neutral, default flip recommended); widened guard DEAD-END
(c=1 +1.9ms span regression, reverted); MoE residual OPEN pending re-price.
