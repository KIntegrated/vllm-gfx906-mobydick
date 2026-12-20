# Porting Mistral 5 NemoChonk onto 0.35.0 — effort assessment (2026-12-20)

**Question.** Rather than merge 0.36.0rc1 (1051 commits, 3894 files, +417k/−86k, 98
conflicts, and a *one-way* move of the fork's base onto trunk), how much work is it to
bring the wanted model — PR #75856 and its dependencies — onto the current 0.35.0 line?

**Short answer.** The model port is roughly **an order of magnitude less work than the
rc merge, and it is reversible**. The patches apply to 0.35.0 with **0 failed hunks**;
the real work is a handful of small absent modules plus one dependency bump. What the
numbers below do *not* cover — and what dominates either path — is making an
MXFP8/MXFP4 sparse-MQA model run on **gfx906**, which has no FP8 hardware.

## The PR chain (measured, not read off the descriptions)

| PR | what | state | patch | files |
| -- | ---- | ----- | ----- | ----- |
| **#75326** | base model: Mistral 5 NemoChonk (Nano + Flash) | **merged** 2026-12-18 | +12 146/−50 (12 985 diff lines) | 57 |
| **#75400** | ROCm enablement, gfx950/MI355X | open | +5 434/−69 (6 216 lines) | 37 |
| **#75856** | ROCm enablement, gfx942/MI300X (the target) | open | +54/−9 (225 lines) | 6 |

Total: ~100 files, ~19 400 patch lines. Note #75326 merged **two days after** rc1 was
cut, which is why the model is on neither 0.35.0 nor rc1 — and why the fork's 0.35.0
code is *close* to its base.

### Does it apply to 0.35.0?

`git apply --check --3way` of each PR's own diff against the promoted `main`:

```
pr75326: 0 failed hunks   (1 file absent: tools/pre_commit/ty-baseline.json — CI only)
pr75400: 0 failed hunks   (absent: the files pr75326 adds — ordering only)
pr75856: 0 failed hunks   (absent: the files pr75326 adds — ordering only)
```

Applied in order (#75326 → #75400 → #75856) the surface is new-file-dominated, so
conflict risk is low: this is an additive port, not a merge.

### Missing infrastructure (the actual cost)

Of 134 `vllm.*` modules the port imports, 97 exist on 0.35.0 and **32 are added by the
port itself**. Genuinely absent:

| module | note |
| ------ | ---- |
| `vllm._flashmla_C` | guarded (`try/except`) — CUDA-only, harmless |
| `vllm.third_party.flashmla.flash_mla_interface` | guarded — CUDA-only (#75680), harmless |
| `...fused_moe.experts.flashinfer_cutedsl_mxfp4_moe` / `..._tactics` | FlashInfer, CUDA-only — guard or skip |
| `...fused_moe.experts.rocm_triton_mxfp4_moe` | **the one real ROCm gap** — from open PR #75880 |
| `vllm.models.mistral.common.layer_pattern` | small Mistral helper, from a satellite |

Plus one **hard dependency**: `mistral_common` must go **1.11.7 → 2.0** (PR #75658,
+17/−17, 9 files); the fork's venv has 1.11.7 today.

Satellites, by necessity: #75658 (required), #75880 (ROCm MXFP4 MoE, required for the
ROCm path), #75718 (MTP correctness fix, required for MTP), #75369/#75372 (HiSparse
sparse-MQA — optional unless that path is used). #75680 (FlashMLA) is CUDA-only: skip.

## The two paths compared

| | 0.36.0rc1 merge | focused model port |
| -- | -- | -- |
| surface | 1051 commits, 3894 files, +417k/−86k | 3 PRs (+4 deps), ~100 files, ~19.4k lines |
| conflicts / failed hunks | 98 conflicts (37 CI-only, 61 code) | **0 failed hunks** |
| fork's base | moves to **trunk** (one-way; later release-branch merges will conflict) | **stays on the released 0.35.0 line** |
| reversibility | effectively none | a branch can be dropped |
| risk | trunk-grade instability + re-absorbs ~1000 trunk commits | a small set of small absent modules |

## The dominant cost is gfx906, and no base choice changes that

The model is **MXFP8/MXFP4-quantized sparse-MQA with an FP8 sparse-MQA KV cache**;
every ROCm PR above targets **CDNA (gfx942/gfx950)** and assumes FP8. This box is
**gfx906/MI50: no FP8, no matrix cores**. So a port that loads on MI50 is a *separate*
project from either base decision:

- an INT4/AWQ quant path for a brand-new architecture (no such checkpoint exists), and
- `MISTRAL_SPARSE_MQA` + MXFP4-expert emulation tuned for GCN5.

That is the same class of work as the fork's existing per-model bring-ups — and it is
worth doing on whichever base, but it must not be confused with the port itself.

## Recommendation

1. **Take the focused port, not the rc merge.** It delivers the requested model, avoids
   a one-way trunk absorption, and its measurement above says the mechanics are cheap.
2. **Sequence**: branch from `main`; apply #75326 → #75400 → #75856; then #75658
   (`mistral_common` 2.0) and #75880; resolve the ~5 absent modules; run the sweep
   (now including check 7) and a live serve — the 0.35.0 train's real bug passed every
   static and PPL check.
3. **Keep the gfx906 bring-up as its own effort with its own gate** (AWQ/INT4 path +
   sparse-MQA on GCN5), and decide the hardware target explicitly before promising a
   serving number.
4. If 0.36 trunk features are wanted *beyond* this model later, revisit the rc merge
   then — the port does not foreclose it, whereas the merge would.
