---
name: gfx906-op-inventory
description: "Inventory what a decode step actually launches on the gfx906 MI50 stack, to find WHERE the step time goes and WHAT to benchmark. Use when asked \"where does the time go\", when attributing a slow serving step to op families, when rocprofv3 returns no records (Triton kernels) or the torch profiler is unavailable, when you need the per-step GEMM shape histogram or op launch counts, or before writing microbenches so that the ones you write cover the ops that matter. Complements the microbench and serving-benchmarking skills: this one reports launch counts and byte totals, not times. Validated 2026-12-21 on NemoChonk-Nano-95B-A7B (TP=4, MI50)."
---

# Per-op inventory of a captured decode step (gfx906)

`vllm/gfx906_op_inventory.py` counts ATen dispatches **while the CUDA graph is being
captured**. Capture traces a decode step once per capture size, so an op's call count during
capture *is* its per-step launch count. This is the only per-op view of a real step on this
box: `rocprofv3` returns no records for Triton kernels and the torch profiler is banned
(see the `gfx906-rocprofv3-kernel-trace` skill).

Use it to decide **what to bench**, then bench it — this tool reports counts and bytes, never
times.

## TL;DR

```bash
# add to any run_server / vllm serve invocation
VLLM_GFX906_OP_INVENTORY=1 VLLM_LOGGING_LEVEL=INFO
# optional: rows per section (default 40), sections (default ops,gemm,aten),
# extra ops to record shapes for
VLLM_GFX906_OP_INVENTORY_TOP=30
VLLM_GFX906_OP_INVENTORY_SECTIONS=ops,gemm
VLLM_GFX906_OP_INVENTORY_SHAPE_OPS=vllm.some_model_attention.default
```

Everything logs with the prefix `GFX906-OPINV` (per rank, so grep one rank):

```bash
grep -a 'GFX906-OPINV' server.log | grep -a 'decoder-capture' | sed 's/.*OPINV/  OPINV/'
```

Three tallies come out: dispatch counts per op (custom vs ATen), a **weight-byte-ranked GEMM
histogram**, and the **ATen population ranked by bytes moved**.

## Reading it

Counts cover *every* trace in the scope (each capture size x each graph mode) and every rank
that logs. The exit summary prints how many traces ran and a `moe_forward` fingerprint per
trace, which is how you tell the M=4 trace from the M=8 one — then divide.

```bash
# per-step figure = counts / (traces at that batch size)
grep -a 'GFX906-OPINV.*trace(s)\|GFX906-OPINV   #' server.log | sed 's/^/  /'
```

Rank by bytes, not by call count. A high-count op at 150 MiB/step is noise; a low-count op at
3 GiB/step is the target:

| tally | rank by | then |
|---|---|---|
| GEMM histogram | `calls x N x K x 2` (weights re-read every call) | bench each shape (**graph replay**, see below) |
| ATen population | `calls x numel x itemsize` | bench only if it is large |
| dispatch counts | — | use to spot something you did not expect (a fallback kernel, a stray `.item()`) |

**Bench the shortlist with graph replay, not a wall loop** — a wall loop measures host
dispatch, which FULL capture removes; capturing N calls into one graph and replaying amortizes
the launch and gives per-call GPU time. See the `kernel-microbenchmark` and
`mi50-serving-benchmarking` skills.

## Limitations (each one bit during development)

- **Inductor blindness.** The tool sees ATen dispatches; **inductor-generated Triton kernels
  launch directly and never reach the dispatcher.** Under a compiled config the counts
  therefore *undercount* real work and are **not comparable with an uncompiled run**: the same
  model logged 1516 dispatches/step compiled vs 7056/step with `{"mode":0}` — the difference
  is fusion, not work. Only an op called from Python (a custom op such as
  `vllm.rocm_unquantized_gemm`) is comparable across compilation modes; use that as the
  invariant when normalising.
- **Bytes are a proxy, never a time.** Convert with a measured efficiency for that shape; the
  achieved GB/s varies 20-440 across shapes on this box.
- A large *count* of small ops can be small in bytes and vice versa, so report whichever the
  question needs — the same population looked alarming by count and irrelevant by bytes.
- The hook lives in `capture_model` (`vllm/v1/worker/gpu/model_runner.py`), 3 lines, env-gated,
  no-op when off. It is there for the same reason the step timer's `region(...)` hooks are.

## A bench prices a kernel, not its marginal step cost

The inventory tells you *what* to bench. A bench tells you what a kernel costs **in
isolation**, and that can miss the in-situ cost by an order of magnitude **in either
direction** -- both measured here on 2026-12-21, same model, same day:

| family | microbench | served ablation | error |
|---|---|---|---|
| latent MoE (28-29 layers) | 10.7 ms (expert kernel alone) | ~0-2.6 ms | **over** |
| GDP mixer (32 blocks) | 1.55 ms (recurrent kernel alone) | **~40-46 ms** | **under, ~30x** |

Why each goes wrong:

* **Over**: a step can have slack, so deleting GPU work inside a captured graph saves less wall
  time than the kernel times imply. Three arms in a row (`ar`, 200 collectives; `moe_experts`;
  `moe`) removed work and moved the step by less than the drift floor.
* **Under**: a bench prices only what you handed it, and it cannot see *how the surrounding ops
  are dispatched*. GDP's recurrent kernel is 1.55 ms, but the mixer runs
  `@eager_break_during_capture`, so its projections, gates, conv and norms are host-dispatched
  every step instead of replayed from a graph -- and the family as served is ~40 ms.

So a microbench **ranks** suspects; only an interleaved served ablation prices one. Because the
boot-to-boot drift floor here is ~7-10 ms (baseline boots measured at 53.89, 57.04, 58.70 and
64.38 ms/step within one session), a single-boot A/B cannot resolve anything smaller -- run
A,B,A. If the ablation does not reproduce the bench's prediction, **that disagreement is the
result**: it tells you the bottleneck is submission/dispatch or slack, not kernel throughput.

One gotcha when benching the ops you find: `torch.ops._rocm_C` is **empty** unless the process
did `import vllm._custom_ops`. A bench that omits it reports every custom op as missing, which
reads exactly like a dispatch bug.

## Worked example (NemoChonk-Nano-95B-A7B, TP=4, 2026-12-21)

The question was "why is our step ~3x the fork's". The inventory produced, per step:

```
552  vllm.rocm_unquantized_gemm      -> 20 distinct shapes, 3897 MiB of weights
200  vllm.all_reduce                  -> 144x(4,3072) 24KB + 56x(4,768) 6KB = 3.8 MB
 64  mistral5_amd_gdp_attention
 56  moe_forward
```

Two hypotheses died on the measurements, which is the point of using it:

- **"552 small GEMMs is the gap."** Measuring each shape through the real dispatcher and
  weighting by the counts gave **11.8 ms**, not 45 — and the shape carrying **44% of all
  traffic ran at 438 GB/s** (big-K, exactly where the GEMV family is strong). Ranking by
  call count was the misleading move.
- **"The eager graph breaks are the difference."** `mistral5/amd/gdp.py` is
  `@eager_break_during_capture`, so the GDP core escapes the graph — but one grep showed the
  fork does the identical thing (`mistral_large5/nvidia/gdp.py:1634`).

What survived: the accounting closed to ~35 of ~66 ms, and the remainder needs ops switched
off *inside the served step* — a served ablation, not more microbenches. Knowing where the
time-bearing ops are is what makes that ablation cheap to target.

## See also

- `gfx906-rocprofv3-kernel-trace` — the per-kernel route, and why it fails for Triton here
- `mi50-serving-benchmarking` — turning a served run into a trustworthy t/s or ms/step figure
- `kernel-microbenchmark` — graph-replay and CUPTI timing of the shortlist
- `docs/gfx906/DEVLOG-mistral5-nemochonk.md` — the full worked example
