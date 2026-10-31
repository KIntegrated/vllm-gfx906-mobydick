# Gemma-4 attention backends — per-layer heterogeneous dispatch works; mm-prefix is the missing capability; decode prefers the alias KV layout

> `gfx906/v0.32.1` · model `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` · 2026-10-31 ·
> roadmap `P3` (backend structure), continued in issue #73 (`CUSTOM FA: mm_prefix`)

**VERDICT:** `OPEN`

**GATE:** serving over HTTP, TP=1, `HIP_VISIBLE_DEVICES=0`, `--dtype float16`,
util 0.90, `--max-model-len 8192`, bt4096, graphs `[1,2,4]`, client-side timing
only (engine log rates ignored). Decode = 256 tokens streamed, ITL mean; prefill
= fresh unique-nonce prompt (~3.78 k tokens), TTFT / actual prompt tokens.

---

## HYPOTHESIS

gemma-4 forces `TRITON_ATTN` for the whole model because
`Gemma4Config.verify_and_update_config` sees heterogeneous head dims
(256 sliding / 512 full) and no FA4. If the force is relaxed, each layer's
selector call (`Attention.__init__` → `get_attn_backend(head_size=…,
has_sliding_window=…)`) and the runner's per-backend `AttentionGroup` split
(`gpu_model_runner.initialize_attn_backend`) should give the 25 hd-256 sliding
layers the custom gfx906 FA while the 5 hd-512 layers stay on Triton — and that
should be faster, because 83 % of the layers would then use the tuned kernel.

Repro: `VLLM_GFX906_GEMMA4_MIXED_ATTN=1` relaxes the force (local, uncommitted).

## What was done

- Added the env-gated relaxation (`vllm/envs.py`,
  `vllm/model_executor/models/config.py`); default off.
- Served three arms on the same checkpoint, all text-only where the arm needs it:
  1. **Triton** (today's default, MM enabled),
  2. **mixed, packed KV + Q8 side buffer** (default KV path),
  3. **mixed, alias KV layout** (`GFX906_FA_LEGACY=1`, packed off → supplied
     by the new guard once `packed × LEGACY=1` was rejected).
- Found and fixed a landmine on the way: `GFX906_FA_LEGACY=1` with
  `GFX906_FA_PACKED` on auto selected the packed cell and then died mid-boot in
  the gather with `RuntimeError: key_cache must be fp16`. `_packed_spec()` now
  raises a reasoned `NotImplementedError`, so auto mode falls back to the alias
  layout (`gfx906 FA: packed KV layout unavailable, using the alias layout
  (SlidingWindowSpec: …)`) and an explicit `GFX906_FA_PACKED=1` fails legibly.

## Evidence — FOR

1. **The mechanism works end to end.** With the force relaxed and MM *enabled*,
   every layer is still rejected — `CUSTOM: [partial multimodal token full
   attention not supported]`, `CUSTOM: [head_size not supported, …]` — because
   `is_mm_prefix_lm` is set for multimodal gemma-4. With all modalities
   configuration-disabled (`--limit-mm-per-prompt '{"image": 0, "video": 0,
   "audio": 0}'`) the log shows
   `Disabled mm_prefix attention mode because multimodal inputs are
   configuration-disabled` and then
   `Overriding with CUSTOM out of potential backends: ['CUSTOM', 'ROCM_ATTN',
   'TRITON_ATTN']` — i.e. the 25 sliding layers get the custom FA, the 5 hd-512
   layers warn `head_size not supported` and stay on Triton, two KV cache groups
   with different layouts (`LBHNC` mixed vs `LBNHC` Triton-only) coexist, graphs
   capture, and the server answers `Paris` / the Rayleigh-scattering explanation
   **text-identical to the Triton arm**.
2. **Prefill gains ~24 %** at 3.8 k: 865–870 tok/s → 1072–1075 tok/s
   (reproduced 1030–1095 on the alias-layout arm).

## Evidence — AGAINST

| arm | prefill 3.8 k | decode 40 tok ctx | decode ~2 k ctx | decode ~7 k ctx |
|---|---|---|---|---|
| Triton everywhere (today) | 865–870 tok/s | 94.8 t/s | 67.4–67.5 t/s | 67.4–67.5 t/s |
| mixed, packed KV + Q8 read | 1072–1075 | 66.6 | 61.3–61.4 | — |
| mixed, **alias** KV (`LEGACY=1`) | 1030–1095 | 87.4 | **68.6–68.8** | — |

- **The packed/Q8 read path is the entire decode regression**: with the alias
  layout the mixed arm is *above* Triton at 2 k (+1.8 %) and only 7.8 % below it
  at 40-token context; with packed+Q8 it is 9 % and 30 % below.
- **Structural reason, not a tuning artifact:** 25 of 30 layers are
  `sliding_attention` with `sliding_window=1024`, so their KV scan is bounded —
  decode rate is flat from 2 k to 7 k (67.4–67.5 on Triton) and the Q8/packed
  read path, tuned for long KV scans (`DEVLOG-fa-legacy0-b1-decode.md`), has
  nothing to save and pays its per-step overhead instead.
- **Vision is still excluded**: image/audio/video must be disabled to reach
  CUSTOM at all, so this configuration cannot serve images. That is issue #73
  (implement `mm_prefix` in the CUSTOM FA); until it lands, gemma-4 VL stays on
  Triton regardless.
- Short-context decode stays behind Triton in every mixed arm (matches the
  recorded "Triton is 0.8–2.6 % faster at ≤512 tok", here larger because the
  mixed arm pays both layouts' metadata).

## Follow-ups

- **#73** — mm-prefix (bidirectional image span) support in the CUSTOM FA: the
  only path to CUSTOM on VL gemma-4. Implementation sketch is in the issue
  (metadata via `compute_mm_prefix_range_tensor`, predicate in
  `csrc/gfx906_fa/kernel/fattn-q8_hip.cuh` inline-causal level 3a).
- Once #73 lands, re-run this table with MM **enabled**; the expected arm is
  mixed + alias KV (packed off) for decode-heavy use, and the packed arm only if
  a long-context corpus shows the Q8 read path paying off on the hd-512 layers.
- Prefill-only workloads can take the +24 % today (text-only) — worth a serving
  recipe if a long-prompt/text-only use case appears.
- Env knob + relaxation are **uncommitted** in the working tree; commit them
  with this log if the direction is kept.

## VERDICT: `OPEN` — per-layer heterogeneous attention backends work mechanically
on gfx906 (CUSTOM on the hd-256 sliding layers, Triton on the hd-512 full
layers, coherent output, graphs captured) and win 24 % on prefill, but the
packed/Q8 KV read path costs 9–30 % of decode on this sliding-window-dominated
model; with the alias KV layout the arm is ≥ Triton at 2 k. VL gemma-4 cannot
use it at all until `mm_prefix` is implemented (#73).

## 2026-10-31 (later) — issue #73 option B implemented

**VERDICT:** `OPEN` (works; the torch.compile path is the remaining blocker)

**GATE:** kernel-vs-torch numeric test + the gemma-4 VL image prompt in eager serving.

What landed (uncommitted at time of writing; see the commit for the final list):

- `gfx906_mm_span_allows()` in `csrc/gfx906_fa/kernel/gfx906-common.cuh`; both live
  kernels (`fattn-q8.cuh`, `fattn-q8-paged.cuh` — the `*_hip.cuh` copies are
  gitignored leftovers and were not touched) take `mm_ranges` / `mm_max_ranges` /
  `mm_clamp_sw` and apply `(causal AND window) OR in-span` with the gemma-4
  window clamp, matching the Triton `apply_mm_prefix` rule and its **inclusive**
  bounds.
- Launcher + pybind (`gfx906_fa_launcher.cu`, `gfx906_fa.cpp`): `mm_prefix_range`
  `[B, R, 2]` int32, validated, nullptr when absent.
- Backend: `Gfx906FAMetadata.mm_prefix_range`, built from
  `common_attn_metadata.mm_req_doc_ranges` via the upstream
  `compute_mm_prefix_range_tensor`; `supports_mm_prefix()` → `True`; the impl
  forwards the tensor **only when it exists** (a text-only step keeps the exact
  call shape it had before).

Gate results:

| gate | result |
|---|---|
| kernel vs torch ref, causal-only control | rel_err 2.4e-3 (Q8 noise) |
| kernel vs torch ref, span without clamp | rel_err 2.4e-3 |
| span vs causal-only output delta | **26.5 %** (the span really binds) |
| kernel vs torch ref, span + window 16 + clamp | rel_err 2.1e-3 |
| gemma-4-26B VL, CUSTOM on 25 sliding layers, image prompt (eager) | `A red triangle, a blue circle, a green rectangle, and the number 42.` — **text-identical to the TRITON baseline**; control image negative; `Paris` unchanged |

Remaining blocker (the reason the knob stays default-off): **CUSTOM + mm + torch.compile** dies during the
profiling/dummy run with `AttributeError: 'NoneType' object has no attribute 'size'`
from dynamo's pre-graph `call_size` inside `Gemma4Model.forward`.

Narrowed, not yet fixed:

- Eager is correct (the gates above), and text-only + CUSTOM + compile is unchanged,
  so the trigger is the mm-enabled compiled path.
- Making our Python call opaque (`@torch._dynamo.disable` around the mm branch of
  `forward_paged`) did **not** help — dynamo was not tracing that call.
- Most likely mechanism: `Gemma4MultimodalModel._clear_mm_prefix_for_full_attn_layers()`
  sets `metadata.mm_prefix_range = None` **for the full-attention layers only**, so
  inside one compiled backbone graph the very same metadata attribute is a Tensor
  for the 25 CUSTOM sliding layers and `None` for the 5 Triton layers; dynamo's
  attribute guard then runs `call_size(None, i)`. With TRITON everywhere the
  attribute is uniformly cleared, which is why that arm boots.
- **The crash is flaky, and the compiled path does work.** Of five boots of the
  same config, two came up and served correctly (including the full vision gate
  in `graph` mode, logs `/local/tmp/serve_gemma4_mm4.log`,
  `/local/tmp/mm_repro_1.log`) and three died in the profile run. Instrumenting
  dynamo's `call_size` with a `None` guard (no behaviour change) booted 2/2 and
  never printed a hit, so the failure is a cold-trace interleaving, not a
  deterministic guard: treat it as a *boot-reliability* bug in the compiled mm
  path, not a correctness bug (eager and the two successful compiled boots give
  identical answers).
- ~~Shape-churning span tensor~~ **falsified**: a persistent
  `[max_num_seqs, 8, 2]` int32 buffer filled in place (and the matching C++
  `size(0) >= batch` validation) still failed 1/1. Kept anyway — it removes the
  per-step `async_tensor_h2d` allocation, and the eager arm with it passes the
  vision gate unchanged.
- ~~dynamo tracing our Python~~ **falsified**: ROCm sets
  `opaque_attention_op() = True` (`use_direct_call = False`), so the impl runs
  inside the opaque op; a `@torch._dynamo.disable` wrapper on the mm branch
  changed nothing. `TORCHDYNAMO_SUPPRESS_ERRORS=1` does not rescue the boot
  either.
- Boot-rate attribution today (same flags, knob the only difference):
  **TRITON + mm 2/2 OK**, **CUSTOM + mm 2/5 OK**, CUSTOM text-only 3/3 OK,
  CUSTOM + mm + `--enforce-eager` 1/1 OK (vision gate passed). Tracked as
  issue **#74** with the next diagnostic steps (dynamo trace logging to name the
  offending `.size(i)`).

## 2026-10-31 (final) — knob default-on: measured A/B, and #74 closed by mitigation

**VERDICT:** `SHIPPED` (per-layer backends for gemma-4, opt-out env knob; the
compiled-boot crash is mitigated, root cause still unexplained — issue #74)

**GATE:** serving, TP=1, util 0.90, maxlen 8192, bt4096, max-num-seqs 4, graphs
`[1,2,4]`, **multimodal enabled** (image prompts), templated chat, client-side
timing only.

Packaged A/B (same checkpoint, same prompts; Triton arm = today's default):

| arm | prefill 3.8 k | decode ~40 tok | decode ~2 k | vision gate |
|---|---|---|---|---|
| `TRITON_ATTN` everywhere | 865–870 tok/s | **94.8 t/s** | 67.4–67.5 t/s | pass |
| mixed 25 CUSTOM + 5 Triton, packed KV | 1072–1075* | 65.9 | — | pass |
| mixed 25 CUSTOM + 5 Triton, **alias KV** (`GFX906_FA_LEGACY=1`) | **1082–1083** | 85.3 | **67.5–67.6** | pass |

\* packed-arm prefill was measured on the text-only recon arm; the mm-enabled
packed arm only contributed the decode number.

Reading: the custom FA is a **+25 % prefill win at decode parity at 2 k** with the
alias KV layout, and a 10 % loss at 40-token context. With the packed KV layout
(the `auto` default) it loses 30 % of short-context decode — the sliding-window
structure (25/30 layers window 1024) gives the Q8/packed read path nothing to
amortise. Recommendation recorded: decode-heavy gemma-4 serving on gfx906 should
run `GFX906_FA_LEGACY=1` to keep the alias layout.

**Boot reliability (issue #74)**: with `VLLM_COMPILE` the multimodal + mixed-backend
boot crashed in the profiling run in 3 of 5 attempts (`dynamo call_size` on
`None`), and the offending `.size(i)` could not be named — dynamo logging and a
no-op `call_size` instrumentation both perturbed it away, `TORCHDYNAMO_SUPPRESS_ERRORS`
did not rescue it, and the persistent-span-buffer fix did not help. **Mitigation
shipped**: when the mixed-backend path is active for a *multimodal* gemma-4
(`is_mm_prefix_lm`), `Gemma4Config.verify_and_update_config` raises the
compilation mode from the default `VLLM_COMPILE` to `DYNAMO_TRACE_ONCE`
(single dynamo trace, no guard re-evaluation). Text-only deployments keep the
default. Observed since: **5/5 boots OK** (5 sequential mode-2 boots, each passing
the vision gate in graph mode).

## 2026-10-31 (regression check) — the new KV policy does not touch the flagship

**VERDICT:** `NEUTRAL` (no change; the recorded band is stale for this build line)

**GATE:** `docs/gfx906/_bench_gfx906.py`, Qwen3.5-35B-A3B-AWQ, pp2048/tg256,
graph mode, util 0.95, `BENCH_MAX_SEQS=32`, default (V2) runner, 3-4 samples.

The #75 change (window-aware KV layout + per-layer attention default) only fires
on models whose config is window-dominated, so Qwen3.5-35B (DeltaNet + full
attention, no sliding layers) must be untouched. Measured A/B on the same build
lineage, same boot state:

| tree | samples (t/s) | mean |
|---|---|---|
| pre-change (`dd47531e3a` reverted, Python only) | 61.757 / 61.537 / 61.646 | 61.65 |
| **current (with #75 + knob default)** | 62.143 / 62.165 / 62.097 | 62.14 |

So the policy costs nothing here (+0.8 %, inside the process-to-process spread),
and the layout log confirms the mechanism: `packed KV layout enabled`, no
window rule, no read-path override.

**The 65.9-67.0 band in `AGENTS.md`/`README.md` is not reachable on this build:**
the current tree reads ~62 with the *same instrument and flags* both with and
without today's changes, so it is a 0.28-lineage record, not a regression.
`VLLM_USE_V2_MODEL_RUNNER=0` is not a valid control any more (the V1 runner is
removed upstream in 0.32.0): pinning it dies in a dynamo compiler error.
