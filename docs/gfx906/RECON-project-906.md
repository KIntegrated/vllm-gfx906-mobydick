# Recon — `DodoidOfficial/project-906` (downstream fork)

Source-of-truth for the port-back program in [issue #96](../../issues/96) /
roadmap **D906-1**. Recon done 2026-12-20.

[`DodoidOfficial/project-906`](https://github.com/DodoidOfficial/project-906) is
an Apache-2.0 fork of *this* repo that has diverged with a large body of
gfx906 work we do not have. It is a **downstream** fork: their fork point
`72293803f1` ("H1 fully harvested") is one of our own commits.

## How to get it

```bash
git fetch --no-tags https://github.com/DodoidOfficial/project-906 \
    main:refs/remotes/d906/main      # ~2 s: objects are shared with ours
```

Tip at recon: `992928c715` (2026-12-18). Single branch (`main`); no issues or
PRs of their own.

## Scale

Measured against **their** fork point, not against `main` — a `main..d906/main`
diff is useless (7144 files, −1.2M lines, almost all upstream drift, since their
tree predates 0.34/0.35/0.36).

| | |
|---|---|
| their own commits | **213** (2 merges) |
| files changed | **230** — `+52,380 / −1,595` |
| added / modified | 156 / 74 |
| tests added | 61 |
| `tools/gfx906_fence` | 38 |
| `benchmarks/kernels/gfx906` | 19 |
| new `vllm/` top-level modules | 11 |
| new `csrc/rocm` kernels | 8 |

Their headline workload is **GLM-5.3-Flash** (community W4A16-MTP checkpoint,
~178 GiB), TP4+PP2+DCP4 over 8× MI50, 1M ctx, 48–65 t/s c=1. Their stated
focus beyond model support is **DCP + concurrent serving** (scheduler changes to
hold decode responsiveness under 1000 ms+ prefill batches).

## Inventory

### 1. Custom all-reduce — highest value

`csrc/custom_all_reduce.cu` / `.cuh`, `csrc/custom_collective_common.cuh`,
`vllm/distributed/device_communicators/custom_all_reduce.py`,
`vllm/distributed/communication_op.py`.

- `VLLM_GFX906_CUSTOM_AR=1` opt-in; also lets it past the `>2`-PCIe-only-ranks
  check (`custom_all_reduce: let VLLM_GFX906_CUSTOM_AR past the >2-PCIe-only-ranks check too`).
- Pull-model **one-shot** (`feat(gfx906): pull-model one-shot all-reduce, 3.5x
  faster than RCCL at the decode payload`) then **two-shot** (`8.7x over RCCL at
  the decode payload`; `1471a637d5` measures 2.75× at 144 KiB, 2.44× at 192 KiB,
  exact at every size).
- Their own analysis bounds it by PCIe topology (`feat(tools): clock/link
  sidecar sampler; docs(gfx906): PCIe topology bounds all-reduce`).
- Also reused as the DCP transport: `d09e0ffc1b`, `2dc0dcee1f`, `466c439adf`.

Directly relevant: our TP=2/TP=4 work currently uses RCCL.

### 2. W4A8 dense/MoE + load-time requantization

`csrc/rocm/w4a8_gemm_gfx906.cu` / `.cuh`, `w4a8_single_gemm_gfx906.cu`,
`w4a8_moe_prefill_gfx906.cu`, `csrc/rocm/gfx906_dot4.h`,
`vllm/gfx906_quant_w4a8.py`, `vllm/gfx906_quant_w8.py` (commit `7611d8bdf0`).

`gfx906_quant_w4a8.py`'s own docstring: it quantizes selected *unquantized*
BF16 linears per 128-K group "using the same symmetric int4 convention as the
compressed-tensors checkpoint (scale = max_abs / 7.5, signed q in [−8,7], stored
unsigned nibble q+8)", repacks to a single-layout tile `[K/32, N, 16]` uint8 +
fp16 scale `[K/128, N]`, drops the BF16 weight, and dispatches **all** M
(decode and prefill) to `w4a8_single_gemm_gfx906`.

This is the same class of problem as our MXFP4→W4A16 NemoChonk work, and may
replace the planned `kInt4Static32Asym` online MoE method. Supporting work:
`06c9e44154` (dot4 primitives + W4A8 numerics gate), `4fb6c74b92` (dot4 and the
int4→int8 unpack verified on hardware), `575a8934ff`/`69e3d2b7ae` (the inner-loop
bench that decides the lever, and the dot8 path).

### 3. Decode / prefill kernels

`csrc/rocm/mla_multitoken_gfx906.cu` (M4/M5/M6 with M7 crossover dispatch),
`moe_m9_full_gfx906.cu`, `fp16_gemm_skinny_gfx906.cu`,
`vllm/v1/attention/backends/mla/gfx906_mla_sparse.py`,
`vllm/models/glm5next/amd/{streaming_topk,tiled_topk}.py`,
`vllm/model_executor/layers/fused_moe/gfx906_fp16_moe_gemv.py`,
`vllm/model_executor/layers/fused_moe/configs/E=288,N=256,device_name=AMD_GFX906.json`.

Some is GLM-5.3-specific (sparse MLA/DSA indexer, `fp8_paged_mqa_logits_gfx906`,
KDA, mHC) and may not generalise; the GEMV / skinny-GEMM / MoE variants may.

### 4. DCP (decode context parallelism)

`vllm/v1/attention/ops/{dcp,dcp_gfx906}.py`, fused DCP combine
(`8956d06870`, `7caec461ef`, `727341671b`, `3bc57dcd9c`, `ea9532af2b`), query
replication (`e0976c1e88`), plus KV/scheduler plumbing
(`vllm/v1/core/{block_pool,kv_cache_coordinator,single_type_kv_cache_manager}.py`,
`vllm/v1/kv_cache_interface.py`). Claimed ~4× KV capacity over plain TP4 at a
small throughput cost.

Large and invasive; it edits `vllm/v1/core/*` and the scheduler, so it needs
care against the core-file policy — and their copy of those files is pre-0.34.

### 5. Tooling and instrumentation

38 `tools/gfx906_fence/*`, 19 `benchmarks/kernels/gfx906/*` (AR ceiling and
isolation, decode-node cost, rank-rate asymmetry, sparse decode/prefill pieces,
`kv_capacity_model.py`), `vllm/gfx906_{step_timer,region_timer,host_timer,
step_split,skew_log,mem_attrib,ablate,att,mhc,triton_map}.py`, and
`docs/gfx906/{diagnostics,tools}.md`. Cheap to take, no runtime risk — note we
already have `gfx906_step_timer.py` and the `_wait_for.py` waiter from the same
lineage.

## Method (per port)

1. Cite the source commit and keep attribution: repo URL + Apache-2.0 in the
   code, the README "Ported optimizations" section, and the commit message —
   same rule as the `0c33/mi50-vllm-lab` ports.
2. **Re-derive, do not apply**, for any file we share with upstream: their copy
   is against a pre-0.34 tree.
3. Gate with our own instruments: `ppl_probe.py` for numerics, and for speed an
   interleaved serving A/B (identical prompts, `prompt_sha1` asserted, mclk
   logged) — never a single sample, never an engine-reported throughput line.

## Risks / cautions

- Their README states most new work is **LLM-generated** (including by models
  served by the fork), so every claim needs our own measurement before trust.
- Several of their kernels are validated only on their GLM-5.3 shape.
- Their tests (61 new) may encode their topology (8 GPUs, DCP) rather than ours.

## Open question — NemoChonk

**NemoChonk appears nowhere in their tree** — not by name, not as a model, a
config or a note. `A7B` / `95B` match only upstream binary assets
(`swagger-ui-bundle.js`, `.svg`, `.png`). The W4A8 load-time requant hook (§2) is
the plausible mechanism by which an otherwise-unservable checkpoint could run on
gfx906; confirm with the fork owner what exactly was made to work before
treating "NemoChonk on MI50" as a source of ready-made changes.
