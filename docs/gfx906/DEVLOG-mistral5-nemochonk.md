# Mistral 5 / NemoChonk-Nano-95B-A7B on gfx906 — boots and emits tokens; one NaN left in the sparse-MQA kernel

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

### Still to do

- **D906-6: CLOSED** — see "Root cause" above. The model produces coherent text;
  the stage probe reports no NaN anywhere.
- **Worth hardening while it is fresh:** `_run_sparse_mqa` still guards `-inf` but
  not `+inf` in `safe_max`. No input observed here trips it (all inf counts zero),
  but it is a real `0/0` path and the fix is one `tl.where`.
- **D906-3 dense half:** the W4A8 dense GEMM (`w4a8_single_gemm_gfx906`,
  `gfx906_quant_w4a8.py` requant hook) and the sparse-MQA HIP kernels
  (`sparse_mqa_fp8_gfx906.cu`) are not ported.
- The fork's **HIP libdevice fixes** (`div_rn` -> `/`, `maxnreg`/`launch_pdl`
  are CUDA-only) for any of their kernels we end up running, and their
  **fp32-island pattern** where fp16 overflows.
- **Diagnosability, worth taking from their commit on its own merits:** they log
  `preshuffle=%s` beside the kernel-selection line. Our layout decision is
  invisible at runtime, which is why the retracted layout lead above cost several
  model boots to close.
