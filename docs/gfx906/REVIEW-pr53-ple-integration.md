# PR #53 triage — the parallel PLE line, and what to harvest from it

> Triage of `KIntegrated/vllm-gfx906-mobydick#53` (head
> `gfx906/v0.30.0-ple-integration`, base `gfx906/v0.30.0`; 19 commits, 64 files,
> last touched 2026-10-18). Reviewer: this session, 2026-12-12.
> **Verdict: do not merge as-is — it is a second, competing PLE architecture on a
> two-release-old base. Harvest three groups into `main`, then close it.**
>
> **Guiding principle** (maintainer, 2026-12-12): the primary target is **official
> ROCm for gfx906**. Do not carry fixes whose purpose is to work around a broken
> local environment — a shim is acceptable only if it is provably passive *and*
> costs no version-specific maintenance. That removed the amdsmi shim from the
> harvest (H1); its premise measured false on the current stack.

## Headline

`main` and PR #53 are **two independent solutions to the same problem**, not a
stale and a fresh copy of one. Both carry a
`tests/models/qwen4_exp/test_ple_mmap_shards.py` and they have **diverged**
(`main` 567 lines, PR #53 157); both carry a `csrc/rocm/dense_gemv_gfx906.cu`
(1436 vs 1474). `main`'s line is the one validated end to end (Qwen3.8-Flash-Next,
TP=4, MTP k=3, production config, coherent, 21.9 t/s), so it is the architecture
that stands. PR #53 is nonetheless not empty — it holds four things:

1. **`ple_hostids.py` (+935) — a host-side n-gram id mirror.** It targets a cost
   that `main`'s architecture documents in its own source as unavoidable (§below).
2. **`ple_prefetch.py` (+463) — PLE read-ahead.** Untouched ground on `main`, and
   the obvious lever for a disk-streamed table.
3. **An orthogonal set** that `main` never received: `VLLM_GFX906_DETERMINISTIC`
   (three gfx906 kernel changes) and a diagnostic logging commit. *(A fourth
   candidate here, the amdsmi asic-info ABI overflow shim, was dropped — its
   premise is stale on the current official stack; see H1.)*
4. **~5000 lines of PLE tests** (12 files) that `main` lacks entirely.

## The finding that matters: `main` pays a forced sync per PLE call

`vllm/models/qwen4_exp/amd/ple_layer.py:1487` on `main`:

```python
pinned_ids.copy_(ngram_ids, non_blocking=False)
```

The comment above it records that this *must* stay synchronous: the mmap lookup
runs on the **host**, `non_blocking=True` is only stream-ordered, and a stale or
uninitialised `_pinned_ngram_ids` indexes outside the shard table — "which is
what killed the engine at 00:26 / 00:31 with 'index out of range in self'".

So `main`'s PLE is: **device id computation → forced synchronous D2H copy → host
mmap lookup → H2D copy back.** The sync is not an oversight; it follows from
computing the ids on the device. `ple_hostids` removes the cause by mirroring the
id computation on the host, which is the only way to delete the sync without
reintroducing the stale-id hazard that QSA-FN-13 tracks. That makes this the most
valuable item in the PR, and it bears directly on the ~90 ms ITL: it is a
per-step, per-PLE-layer host round-trip.

## Dispositions

| commit | what | disposition |
|---|---|---|
| `f36154970e` | dense GEMV kernel + c4 layer-0 MoE quant path | c4 half **already on main**; GEMV → H1 |
| `59a3c9cfa2` | `ple_hostids.py` (+935) | **HARVEST** (H2, highest value) |
| `da648e334b` | PLE core onto v0.30 (`ple_layer.py` +1820/-50 + 7 tests) | rewrite **conflicts**; harvest tests (H3) |
| `9c104745c3` | `ple_prefetch.py` (+463) + test | **HARVEST** (H2) |
| `cadf205dd9` | PLE arm of `model_state.py` (+2401) + 4 wiring sites | **EVALUATE** |
| `91a6d9317d` | QSA group onto v0.30 | **DROP** — main has the QSA work |
| `9c50ae0abf` | config guards + runner wiring + rocm platform (+308) | **HARVEST** the guard + tests (H1) |
| `491ecb5051` | fork tools + devlog (+2920 ROADMAP) | **DROP** — v0.30-era snapshot |
| `3a2415c20f` | `draft_tokens_handler` guard | **SUPERSEDED** — main creates it in `__init__` (`model_runner.py:452`, def at 336) |
| `db46347126` | amdsmi asic-info overflow shim (+3 files) | **DROP** — premise measured stale (H1) |
| `83f9a83d15` | GEMV reduce launch on one line for hipify | **HARVEST** (H1, trivial) |
| `680e265b4f` | PLE shard split refuses only a shortfall | **ALREADY ON MAIN** (in `dba2e7df55`) |
| `cd46ded708` | PLE shard-count wording | skip (trivial) |
| `9a26ab35dc` | kernel-switch + first-use logging (+58) | **HARVEST** (H1) |
| `968b9ba6a9` | GEMV split-K fold, fixed shard order | **HARVEST** (H1, DETERMINISTIC) |
| `c4128f8605` | QSA top-k reference path behind a row cap | **HARVEST** (H1, DETERMINISTIC) |
| `5838822d98` | MoE exact int32 accumulation | **HARVEST** (H1, DETERMINISTIC) |
| `46bb2a36a3` | PLE host staging keeps full cudagraphs | effect **already on main**; harvest the test (H1) |
| `03c547c86e` | out-of-vocab counting; never lose the FINAL line | **HARVEST** with `ple_hostids` (H2) |

## Harvest plan

**H1 — orthogonal, low risk.** `VLLM_GFX906_DETERMINISTIC` (3 kernel commits); the
kernel-switch logging; the hipify one-liner. All are edits to the fork's *own*
gfx906 code rather than to a third-party binding, and none touch the PLE
conflict. `46bb2a36a3`'s config guard is tied to the `ple_hostids` architecture —
take it only if H2 lands.

**Landed 2026-12-12** (ports onto `main`, original author preserved):

| item | landed as | verification |
|---|---|---|
| kernel-switch logging (`9a26ab35dc`) | `c98b8c1dfa` | `/local/tmp/probe_gfx906_kernel_log.py` — 3/3 (once per process; `<unset>` printed explicitly; hit log once per kernel name) |
| QSA reference top-k route (`c4128f8605`) | `8f57b85668` | `/local/tmp/probe_qsa_topk_route.py` — 10/10 (auto vs torch backend, non-CUDA, the capability-12.0 exclusion, stride%4, and the reference row cap) |
| MoE exact int32 accumulation (`5838822d98`) | `649a4b2c73` | `tests/kernels/moe/test_gfx906_moe_gemm.py` in both arms (the flag is read once per process): flag **OFF** 77 passed / 5 skipped; flag **ON** 69 passed / 6 skipped / 7 failed (below). The feature's own cases pass in the flag-ON arm: `deterministic_repeat[1-1,4-1,8-4,64-16]` (`torch.equal`, not `allclose`) and `deterministic_skips_v2_tile`. |
| GEMV split-K fold (`968b9ba6a9`) | `d62211ca17` | `tests/model_executor/layers/test_rocm_unquantized_gemm.py` in both arms: flag **OFF** 35 passed / 4 skipped, flag **ON** 36 passed / 3 skipped. RED CONTROL: M=2 K=2048 kc512 gives 8 distinct results in 8 repeats without the flag, bit-identical with it. |

Ports rather than cherry-picks: the files have drifted (main's `qsa.py`
is 5 lines ahead of that commit's parent, but `dense_gemv_gfx906.cu` and
`moe_q_gemm_gfx906.cu` are further), and `git cherry-pick` cannot be used —
`c4128f8605^` is `968b9ba6a9`, so a 3-way pick tries to replay the split-K kernel
commit first.

Landing the MoE item needed a scoped rebuild, and the scope matters on a 16 GB
host: `ninja _rocm_C.abi3.so -j2` is **8 steps / 54 s** (ccache absorbs the
unchanged objects; the full pending set was 42 objects and is not needed), then the
`.so` is copied into the source tree. Peak RAM stayed at ~10 GiB available at `-j2`.

**The 7 flag-ON failures are inherent to the commit, not the port** — verified
absent from both PR #53's and `main`'s copy of the file. `m1_shape_gate`,
`m1_v2_gemma_shapes` and `m1_v2_k_above_2048[2304/2560/2816]` assert the v2 M=1 tile
is *selected*, which the flag bypasses by design; `expect_v2 = (K2 // 8) % 32 == 0
and K2 // 8 <= 384` is true for 2304 and false for 2688, which is exactly why
`[2688]` still passes. Two sibling v2 tests *are* guarded with `skipif(_DET)`. The
same guard would make the file green in both arms, and is left out deliberately:
silencing them changes what the flag-ON arm asserts.

`83f9a83d15` turned out to be **already present on main** in equivalent form, so it
is a no-op. `git apply -3` for the split-K commit gave **8 conflicts, all of them
formatting-only on main's side** (main carries the same code reindented and
reflowed), so every region resolves to the commit's block; re-indenting the macro
block to main's 2-space style with the restored backslash column halved the
cosmetic diff (195/130 → 145/80). The commit shipped **no test** — the `.cu` was
its only artifact — so one was added in the house two-arm shape, with a RED CONTROL
that fails if the jitter ever stops being visible. That closes H1:
`VLLM_GFX906_DETERMINISTIC` is complete on both halves.

**Recorded for the next change to this file:** `csrc/rocm/dense_gemv_gfx906.cu` is
**not clang-format-clean** under the version `.pre-commit-config.yaml` pins
(v21.1.2, verified with that exact binary from PyPI) — formatting it adds **329
lines** of unrelated churn. Formatting the file is therefore the wrong default here;
match the surrounding style by hand.

*Dropped from H1 by the guiding principle:* the amdsmi asic-info ABI overflow shim
(`amdsmi_abi.py` 237 lines, plus a 248-line test, a 213-line probe and a wrapper on
the call path). It contained a **real** defect — on 2026-10-02 the amdsmi binding
allocated 456 B while `libamd_smi.so.26.2.1` wrote 812 B, overrunning an adjacent
pymalloc cell (the source of ~2-in-11 MTP + CUDA-graph boot failures) — but on the
current official stack the premise is **stale**:

| measured 2026-12-12 | value |
|---|---|
| amdsmi python pkg | 26.4.0+cf23b640bc |
| native library | `/opt/rocm/core-10.1/lib/libamd_smi.so.27.1.0` |
| binding `amdsmi_asic_info_t` | 896 B |
| **native write extent** | **896 B — 0 B past the struct** |
| decoded fields | `device_id='0x66a0'`, `num_compute_units=60`, `target_graphics_version='gfx906'` (were `'N/A'`, `0`, `'gfx0'`) |
| `PYTHONMALLOC=debug` | silent (was `bad trailing pad byte`) |

Both sides grew and now agree (allocation 456→896 B, write 812→896 B). Porting it
would pad a correct struct, wrap the call for a watchdog that can no longer fire,
and carry a version-pinned `MEASURED_NATIVE_WRITE` indefinitely. The measurement
above is the record; the shim is not carried.

**H2 — PLE performance.** `ple_hostids.py` + `ple_prefetch.py` onto `main`'s mmap
path, including `03c547c86e`'s out-of-vocab accounting. Hypothesis: the forced D2H
sync costs measurable per-step time at B=1. **GATE:** serving ITL / ms-per-step
A/B, interleaved, identical prompts (`prompt_sha1` asserted), >=3 reps, mclk
logged, `pp_actual` recorded.

**H3 — test corpus.** The 12 absent PLE test files as an acceptance corpus for
whatever PLE work follows (`test_ple_hostids*`, `test_ple_host_stage`,
`test_ple_prefetch`, `test_ple_capture_*`, `test_ple_fastgather`, `test_ple_prof`,
`test_ple_qsl_stale_tail`).

**H4 — decide.** `cadf205dd9`'s `model_state.py` arm and the
`v1/worker/gpu/model_states/*` wiring: `main` has its own equivalent; compare
before porting anything.

## Why not merge the PLE rewrite

`da648e334b` is +1820/-50 on `ple_layer.py` against a **v0.30** base, while
`main`'s file has since taken the whole 0.31/0.32/0.33 train plus the mmap line
and the `#60021` residual fix. There is no merge available, only a rewrite — and
the architecture it rewrites to has never been validated on Flash-Next. The
consolidation target stays what QSA-FN-11/15 already say: **upstream's post-#60021
amd PLE, with the streaming behind its `supports_prefetch` seam.**

VERDICT: OPEN — H1 fully harvested (H1a/H1b/H1c/H1d landed and validated); H2
(`ple_hostids` + `ple_prefetch`) and H3/H4 remain, and PR #53 should be closed once
they are decided. The amdsmi shim and the PLE rewrite are dropped.
