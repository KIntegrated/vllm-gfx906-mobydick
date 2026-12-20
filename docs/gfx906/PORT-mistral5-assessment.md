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


# Addendum — is `urakozz/...-W4A16-g64-AutoRound` a good base for the port? (2026-12-20)

**Short answer: no, not on its own — but it is a useful half, and it names the missing
piece precisely.** It is a *partial* requant served with a recipe, not a gfx906-ready
checkpoint.

What the repository actually contains (native Mistral format — `params.json` +
`tekken.json`, **no `config.json`**):

| | |
| -- | -- |
| size | 60.4 GB, 5 shards, 61 309 tensors |
| `quantization_config` | `quant_method: auto-round`, `bits 4`, `group_size 64`, `sym`, `packing_format: auto_round:auto_gptq` |
| **INT4-format tensors** | **672 of 61 309 = 1.10 %** (`.qweight`/`.qzeros`/`.scales` × the 224 GDN linears) |
| everything else | `.weight` + `.weight_scale` — the **512 MoE experts remain MXFP4**, the DSA indexer stays FP8 (`fp8_indexer: true`, `quantize_indexer_q_projection: true`) |
| `params.json` still declares | `qformat_weight: fp8_e4m3` (BLOCK, ue8m0 scales) + `converted.PackMxfp4RoutedExperts: true` |
| MTP | present, `depth: 3`, `is_moe: true` (matches the fork's MTP k=3 default) |

The README says it plainly: **224 linears = 32 gated-delta blocks × 7 projections** are
quantised, and "the release's other FP8 and MXFP4 linears" are run as-is.

Why that is the wrong half for this box: the gated-delta linears are the part gfx906
*can* already do — and the 95B bulk (the MXFP4 experts) plus the FP8 indexer are exactly
what it cannot. The checkpoint also does not reduce the port's code needs: native format
still means the mistral5 model code **plus `mistral_common` 2.0**.

Checked the neighbours too: there is **no AWQ** NemoChonk, and the only other INT4-tagged
repo (`akumaburn/...-LiberShift-W4A16-INT4`) has **0 %** INT4-format tensors (experts are
`.weight` + `.weight_scale`, same MXFP4 native metadata, and no `quantization_config`).
GGUF/EXL3/MLX variants are irrelevant to vLLM-on-gfx906.

### When it *becomes* a good base

If the fork accepts the MXFP4-expert work, this checkpoint is a reasonable starting
point: it already gives (a) a working INT4/GPTQ-format path for 224 of the linears on the
same packing the fork's `auto_gptq` + WNA16 kernels use, and (b) a published recipe
(`nemochonk_gdn_recipe.json`, Hadamard rotations) to extend. Note `expert_hidden_dim =
4096`, so g64 sharding divides cleanly for TP — unlike the Nemotron g64 case that needed
`--enable-expert-parallel`.

The two real options for the experts:

1. **Re-quantise the experts to W4A16** (AutoRound/GPTQ g64) — a 95B job (400 iters × 960
   samples on ~60 GB of weights); feasible on 4× MI50 in principle, but a project of its
   own, and AutoRound support on ROCm has to be established first.
2. **Emulate MXFP4→fp16/W4A16 on the fly** with a gfx906 MoE kernel — the fork's own
   specialty; `rocm_triton_mxfp4_moe` (open #75880) is the CDNA analogue of exactly this,
   and would be the thing to port/adapt. The indexer then also needs an fp16/dequantised
   path (`cache_layout="NORMAL"`, per #75856).

Either way the port of the *model code* (the three PRs) is unchanged and still the cheap
first step; this checkpoint only changes what the weights do once they load.


# Port branch — applied state (2026-12-20)

Branch **`gfx906/v0.35.0-mistral5`** from the promoted `main` (`1ae9fcc2db`). The PR
chain landed, and **the chain is not the one the file lists suggest**.

## Applied, in this order

| # | PR | what | conflicts |
| - | -- | ---- | --------- |
| 1 | #75326 | base model (creates `mistral_large5/` + `common/`) | 3 |
| 2 | #75400 | ROCm gfx950 (patches `mistral_large5/*`) | 4 |
| 3 | **#75716** | **"[Model] Rename Mistral Large 5 to Mistral 5"** — a dependency none of the three named PRs mentions | 2 |
| 4 | #75856 | gfx942 (targets the renamed `mistral5/*`) | 2 |

11 conflicts, all resolved; markers clean; sweep PASS; import smoke ok.

**The trap this exposed.** #75716 merged 2026-12-19, *after* the base model, and renames
`mistral_large5/` → `mistral5/`. The two ROCm PRs were authored before it, so #75400
patches `mistral_large5/*` while #75856 patches `mistral5/*` — they cannot both be applied
in their own order. Resolution: `git mv` the tree after #75400 (preserving its edits),
apply the rename's non-tree parts, then apply the mechanical in-tree identifier rename
(`mistral_large5`→`mistral5`, `MistralLarge5`→`Mistral5`, `mistral_large_5`, `MISTRAL_LARGE5`).

**And blind `--theirs` would have silently dropped code.** Upstream's rename patch is
based on a pre-#75400 tree, so for `vllm/config/compilation.py` it offers
`vllm::mistral5_gdp_attention` where ours holds *two* entries — including
`vllm::mistral5_amd_gdp_attention`, which #75400 added. Same pattern in the recipe
(`mi355x: supported`) and the test file (`rocm` parametrisation + `monkeypatch`). Those
were resolved as **unions**, not theirs. This is the #93 lesson one level up: a
later-authored patch is not a newer state.

## What remains

1. **`mistral_common` 1.11.7 → 2.0** (#75658) — hard requirement. The checkpoint is native
   Mistral format (`params.json` + `tekken.json`, no `config.json`).
2. **Five absent modules**, only one ROCm-relevant: `...experts.rocm_triton_mxfp4_moe`
   (open #75880); the rest are CUDA-only FlashMLA/FlashInfer, guarded.
3. **The gfx906 bring-up** — unchanged by this port and still the dominant effort (the
   MXFP4 experts + FP8 indexer; see the checkpoint addendum above).
4. **Runtime validation** — nothing here has been loaded yet: no weights are on disk
   (60.4 GB) and the model code needs (1) before it can even parse a config.


# `mistral_common` and the trunk-infrastructure gap (2026-12-20, cont.)

## mistral_common: it is **not** 2.0

The "bump to 2.0" was my inference from the patch text; #75658 is a **still-open draft**
whose own body says 2.0 is unnecessary: #75326 merged on `mistral_common >= 1.13.0`,
because the v15 tokenizer and `max` reasoning effort it needs are already in 1.13.0.

- `requirements/common.txt` on `main` — and after the port — already says
  `mistral_common[image] >= 1.13.0`.
- The **venv** was stale at 1.11.7. Installed **1.13.1** (latest release; PyPI also has
  2.0.0rc1 as a prerelease only). Imports fine; the tokenizer/protocol entry points load.

So: an install, not a code change — and no prerelease pin, which #75658's body notes would
break `uv pip install vllm` with older uv (it silently resolves an older vLLM instead).

## The real remaining work is **trunk infrastructure the PRs silently use**

`gh pr diff` is a diff against the PR's *base* — trunk. Anything the PRs use that landed
on trunk from *other* merged PRs is context, not an addition, so it is **invisible in the
patch**. The 0.35 base is from the release branch, which meets trunk ~1000 commits
earlier. Result: the patches apply with 0 failed hunks and still need code that is absent.

Measured by importing every module of the ported tree (26 of 30 import cleanly):

| gap | blocks | size |
| --- | ------ | ---- |
| `mamba_utils.create_conv_temporal_state_spec` | `gdp`, `model`, `mtp` | **not one function**: its types `MambaSpec` / `ComponentSpec` / `ConvComponentSpec` are absent too, and `mamba_utils.py` is +187/−39 behind trunk — the mamba component-KV-layout infrastructure |
| `modular_kernel.Mxfp4MoEWeights` | `rocm_triton_mxfp4_moe` (the expert path) | part of the same MXFP4-expert story |
| `cuda` (CuTeDSL file) | `_all_reduce_wide_residual_cutedsl` | CUDA-only, irrelevant here |

This also re-reads the earlier static scan: the "5 absent modules" were the *same
phenomenon* seen from the other side.

**Consequence for the decision.** The port is still far smaller than the rc merge, but it
is not free: it now requires backporting core mamba/KV-layout infrastructure onto a file
the fork has already modified. That is exactly the infrastructure the rc *has*. Worth a
deliberate re-look at the two options with this number in hand.

## Also fixed while here

The `git mv` shortcut that preserved #75400's edits left a **third rename form**
unapplied: the rename PR also maps the `ml5` family (`get_ml5_layer_specs`,
`prepare_ml5_weights`, `map_ml5_weight_name`, `is_ml5`, `_ml5_*_params`, …). Applying
`mistral_large5`/`MistralLarge5` was not enough — `common/layer_pattern.py` exports
`get_mistral5_layer_specs` while the excluded tree still called `get_ml5_layer_specs`.
Renamed, and #75400's four pre-rename AMD test files (`test_mistral_large5_amd*.py`,
which the rename PR does not know about — upstream will hit the same thing when #75400
lands) are renamed and updated too.


# The MXFP4 emulation path: exactly what to wire (2026-12-20)

**Question.** What `process_weights_after_loading` / oracle wiring would the gfx906 MoE
need to consume the checkpoint's E2M1+E8M0 experts directly?

## What the checkpoint actually stores (read from the safetensors header)

| tensor | dtype | shape | meaning |
| ------ | ----- | ----- | ------- |
| `layers.N.experts.M.w1.weight` | **U8** | `[4096, 384]` | E2M1 packed 2/byte — logical `[4096, 768]` |
| `layers.N.experts.M.w1.weight_scale` | **U8** | `[4096, 24]` | **E8M0**, one byte per 32-element block (768/32 = 24) |
| `layers.N.experts.M.w2.*` | U8 | `[768, 192]` / `[768, 12]` | the same, `4096 → 768` |
| `layers.N.attention.*`, `shared_experts.*` | **BF16** | e.g. `[4096, 3072]` | plus an unused `qscale_weight` F32 `[out, 96]` |

Two structural facts that decide the design:

1. The expert MLP is **ungated**: `w1` (`768→4096`), `w2` (`4096→768`) only — no `w3`,
   matching `ffn_type: squared_relu`. The existing gfx906 WNA16 experts are already the
   non-gated `w1`/`w2` shape, so no gating plumbing is needed.
2. **The attention/linear weights are BF16 in the file**, not FP8 — the `params.json`
   `qformat_weight: fp8_e4m3` is metadata (`qscale_weight`), not the storage format.

## Why the native path cannot run here

The CDNA kernel (`rocm_triton_mxfp4_moe.py`) is one line of arithmetic and one of
plumbing — the arithmetic is:

```python
acc = tl.dot_scaled(a, a_s, "e4m3", w.T, w_s, "e2m1", acc=acc)
```

`tl.dot_scaled` with `e2m1` operands is a **hardware scaled-MMA** (CDNA3/4, Blackwell).
gfx906 has no MFMA and no scaled MMA, so MXFP4 cannot execute natively. The bits have to
be expanded and fed to a normal fp16/int4 GEMM.

## The wiring, and why it is smaller than it looks

`vllm/models/mistral/mistral5/quant_config.py` **already has the hook**:

```python
if isinstance(layer, RoutedExperts):
    if current_platform.is_rocm():
        return rocm_mxfp4.MistralMxfp4Mxfp8MoEMethod(layer.moe_config)  # gfx950
    return Mxfp4MoEMethod(layer.moe_config)
```

and the ROCm class (`amd/mxfp4_routed_experts.py`, 146 lines) is the template. So the
gfx906 path is a sibling of that class, not a new subsystem:

1. **`Mistral5QuantConfig.get_quant_method`** — add an `on_gfx906()` branch returning the
   new method class instead of `MistralMxfp4Mxfp8MoEMethod`.
2. **`create_weights`** — allocate the *native* MXFP4 params (U8 packed + U8 E8M0 scales),
   exactly as the AMD method does, so the checkpoint loads without transformation.
3. **`process_weights_after_loading`** — the only new arithmetic. Unpack E2M1 (a 16-entry
   LUT) → apply the E8M0 scale (`2**(b-127)`, one per 32) → requantize to **W4A16 group-64**
   (per-64 absmax, int4, int32-packed + bf16 scales), in place. This is the same shape of
   code as the fork's existing `_process_weights_gfx906` in `int_wna16.py`.
4. **`get_fused_moe_quant_config`** — report **W4A16 keys** instead of `kMxfp4Static`, so
   the oracle selects the fork's existing `Gfx906WNA16Experts`.
5. **The GEMM is then unchanged** — the gfx906 WNA16 experts path does the work. **No new
   kernel.**

Plus one second, easy wire-up: force the linear branch to **unquantized** on gfx906
(`mxfp8_linears` → False), since MXFP8 is equally unsupported here — and the file stores
those weights as BF16 anyway, so nothing needs converting.

## Consequences, good and bad

- The `Mxfp4MoEWeights` backport listed earlier **becomes unnecessary** for the gfx906
  path: it exists for the CDNA Triton class we would not use. (Its sibling dependency,
  `mamba_utils.create_conv_temporal_state_spec`, is unrelated and still required.)
- Memory: both ends are ~4.25 bpw, so the experts stay ~63 GB → **TP=4 fits**, with
  headroom for KV.
- **The one real risk is fidelity**: E2M1 (per-32 power-of-two scale) → int4 (per-64
  absmax) is a 4-bit-to-4-bit requantization, so it is bounded but lossy. That is
  measurable here with the fork's own PPL probe and a GSM8K run — which is the reason to
  do it on this box rather than rent cloud for a calibrated conversion first.
- Effort: roughly the size of the 146-line AMD sibling plus a branch — **days**, not
  weeks, with the numeric risk being the thing to measure rather than the code volume.


# MXFP4 -> W4A16 on gfx906 is mostly already built (2026-12-20)

Following the wiring above turned up a **first-class online-requantization framework**
that does nearly all of it already:

- `vllm/model_executor/layers/quantization/online/` — `int4.py`, `mxfp4.py`,
  `moe_base.py`, `requantization.py`. `OnlineMoEMethodBase` loads the *source* weights on
  meta (`create_requantization_source_weights`), dequantizes them, and quantizes to the
  target one group of experts at a time (`iter_weights_for_quantization`), so peak memory
  is the quantized model plus one layer. `skip_checkpoint_backend_selection()` is applied
  to the source, which is exactly the "don't select an MXFP4 kernel" problem.
- Requested purely by config: `QuantizationConfigArgs` (`{linear, moe, ignore, targets}`),
  string names from `QUANT_KEY_NAMES`, composed onto the checkpoint config
  (`weight_utils.maybe_compose_online_quantization`) and consulted ahead of weight loading
  (`base_config.py:338`, `fused_moe/utils.py:123`).
- `_ONLINE_MOE_METHODS[kInt4Static32] = Int4PerGroup32OnlineMoEMethod` — "symmetric int4
  weight-only MoE, one scale per 32 input channels, on the WNA16 MoE oracle".

## Measured selection on this box (no weights needed)

With the Mistral 5 expert shape (`hidden 768 -> intermediate 4096`, 512 experts,
`CLAMPED_RELU2_NO_MUL`, clamp 16.0):

| config key | oracle result | experts |
| ---------- | ------------- | ------- |
| `int4_per_group_32` | `WNA16MoEBackend.EMULATION` | `Int4EmulationTritonExperts` (Triton fallback) |
| `int4_per_group_32_asym` | **`WNA16MoEBackend.GFX906_HIP`** | **`Gfx906WNA16Experts`** |

`_get_priority_backends()` already puts `GFX906_HIP` **first**; the only thing that
rejects it for the symmetric key is `_backend_incompatibility_reason`:
`"zero points are required (AWQ-style checkpoints)"`. The asym key satisfies it, and
`Gfx906WNA16Experts._supports_quant_scheme` already lists the `...32Asym` key.

## What is left, precisely

1. **A `kInt4Static32Asym` online MoE method.** `_ONLINE_MOE_METHODS` has only the
   symmetric `kInt4Static32`; the asym *helper* already exists
   (`quantize_uint4_per_group_asym`, `online/int4.py:65`, plus a stacked-experts variant at
   :148). So this is a class mirroring `Int4PerGroup32OnlineMoEMethod` that quantizes with a
   zero point and calls `select_wna16_moe_backend(..., may_have_zp=True)`, plus one registry
   line. ~80 lines.
2. **Done:** `Gfx906WNA16Experts._supports_activation` now accepts
   `CLAMPED_RELU2_NO_MUL` — the kernel is activation-agnostic (`apply_moe_activation`
   handles it, taking the limit from `moe_config.activation_clamped_relu2_limit`, and
   `is_gated` is False so N is not halved).
3. Then the config is
   `{"moe": {"weight": "int4_per_group_32_asym", "activation": null}}`, with the linear half
   left unquantized (the file stores those weights as BF16 anyway).

**Useful negative result:** the *symmetric* key does not fail — it silently selects the
Triton emulation backend. That means the model can be brought up **today** on this box via
`{"moe": {"weight": "int4_per_group_32", "activation": null}}`, running the slow fallback,
which makes a correctness/AQ first-light possible before any new code lands.


# The mamba-spec blocker, solved with a shim (2026-12-20)

`amd/gdp.py` imports `create_conv_temporal_state_spec` (upstream: name a conv state's
Q/K/V parts as components so each can be sharded across TP). Its types
(`ComponentSpec`/`MultiComponentSpec`/`ConvComponentSpec`) live in trunk's
`v1/kv_cache_interface.py`, which is **+437/−93** against this fork's base — a core
KV-component-spec refactor, not a copyable block. The fork does have `MambaSpec` (with
`tp_replicated`) and `MambaStateDtypeCalculator`/`is_conv_state_dim_first`, so the shim
needs **no** component types.

Upstream's first statement returns `spec` unchanged when the page is TP-replicated, and on
one rank there is nothing to shard. So the shim returns `spec` at TP=1 and raises
`NotImplementedError` otherwise — fail-closed, because a wrong component layout would be
silent corruption. (The fork's GDN layers do not override `is_kv_cache_tp_replicated`, so
`tp_replicated` is False here and cannot be the test; TP size is.)

**Result: the ported model tree now imports 29/30 modules**, the sole failure being
`_all_reduce_wide_residual_cutedsl` (`No module named 'cuda'` — a CUDA-only CuTeDSL file,
irrelevant on ROCm). The mistral suite collects 174 tests with zero errors, and
`test_mistral5_component_spec_shim.py` pins the TP=1 behaviour and the refusal.

This is a **TP=1-only** enabler for first-light. TP>1 needs the real
`kv_cache_interface.py` component-spec machinery backported, which is the same
infrastructure the rc merge would bring — the honest cost of the port, and the main input
to the base decision.

## Checkpoint storage (2026-12-20)

`/biglocal` was 95% full holding a 176 GB `models--cyankiwi--Qwen3.8-Flash-Next-AWQ-INT4`
cache entry (the only copy; removed on request, re-downloadable). That took `/biglocal`
to **189 GB free**. The NemoChonk base (`mistralai/NemoChonk-Nano-95B-A7B-Preview`,
63.3 GB, native Mistral format) downloads to
`/biglocal/models/NemoChonk-Nano-95B-A7B-Preview` — local storage, because loading is
mmap/random-access heavy and `~/.cache/huggingface` resolves to NFS.
