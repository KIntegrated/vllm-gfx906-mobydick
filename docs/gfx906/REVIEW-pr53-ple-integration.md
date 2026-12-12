# PR #53 triage — the parallel PLE line, and what to harvest from it

> Triage of `KIntegrated/vllm-gfx906-mobydick#53` (head
> `gfx906/v0.30.0-ple-integration`, base `gfx906/v0.30.0`; 19 commits, 64 files,
> last touched 2026-10-18). Reviewer: this session, 2026-12-12.
> **Verdict: do not merge as-is — it is a second, competing PLE architecture on a
> two-release-old base. Harvest four groups into `main`, then close it.**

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
3. **An orthogonal set** that `main` never received: the amdsmi asic-info ABI
   overflow shim, `VLLM_GFX906_DETERMINISTIC` (three kernel changes) and a
   diagnostic logging commit.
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
| `db46347126` | amdsmi asic-info overflow shim (+3 files) | **HARVEST** (H1) |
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

**H1 — orthogonal, low risk.** `amdsmi_abi.py` + `tests/platforms/test_amdsmi_abi_pad.py`
+ `tools/gfx906/probe-amdsmi-overflow.py`; `VLLM_GFX906_DETERMINISTIC` (3 kernel
commits); the kernel-switch logging; the hipify one-liner; the config guard and
its tests. None of these touch the PLE conflict. The amdsmi shim is the cheapest
real win — this box is a broken-amdsmi environment and `main` imports amdsmi
directly with no ABI shim (the `with_amdsmi_context` fix on `main` addresses a
different symptom, the `shut_down` status, not a struct overflow).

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

VERDICT: OPEN — harvest H1/H2/H3, evaluate H4, then close PR #53 as superseded.
