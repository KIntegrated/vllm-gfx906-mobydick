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
