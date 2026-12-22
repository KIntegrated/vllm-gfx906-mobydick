# D906 mixed prefill/decode window scheduler — coarse time-sliced scheduling

> Branch `gfx906/port-mixed-windows` off `gfx906/v0.36.0-custom-ar` · 2026-12-22 ·
> roadmap D906-5, issue #96. Source: `DodoidOfficial/project-906`
> (Apache-2.0), changes to `vllm/v1/core/sched/scheduler.py` (~57 lines).

**VERDICT:** `OPEN` — code ported, pending serving A/B. **GATE:** serving
A/B with mixed prefill/decode workload at `VLLM_GFX906_MIXED_WINDOWS=1` vs
`=0`. Default OFF.

## HYPOTHESIS

If prefill and decode are scheduled in separate time windows (instead of
mixing in the same step), then mixed-workload throughput improves because
prefill and decode have very different compute characteristics on gfx906 —
mixing them in one batch causes padding waste and cache thrashing.

## What was done

Ported from dodoist (`DodoidOfficial/project-906`, Apache-2.0):

1. **`vllm/v1/core/sched/scheduler.py`** — core file, ~57 lines changed:
   - `_mixed_window_prefill_stalled()` helper (module level): detects when
     a prefill window stalls because waiting requests can't be admitted
   - `__init__`: `_mw_*` fields (mode, work counter, time windows) and
     `_gf_*` fields (PP phase pack)
   - `schedule()`: mode selection logic (prefill/decode/both/neither),
     running-loop filter (skip requests not matching current mode),
     waiting-loop guard (no new prefills during decode mode), work tracking
     (linear model: `a + b*tokens` for prefill, fixed step for decode),
     stall detection, phase assignment
   - `_gf_assign_phases()` method: staggers decode requests across PP stages
2. **`vllm/gfx906_skew_log.py`** (57 lines, new file) — diagnostic logging
   module (dependency of the scheduler changes)
3. **`vllm/envs.py`** — registered `VLLM_GFX906_MIXED_WINDOWS`,
   `VLLM_GFX906_MIXED_PREFILL_MS`, `VLLM_GFX906_MIXED_DECODE_MS`,
   `VLLM_GFX906_MIXED_WAIT_PRIORITY_MS`, `VLLM_GFX906_PP_PHASE_PACK`
   (all default OFF)

## How it works

- **Mode selection**: Each step, the scheduler determines if decode work is
  ready (any running request past prefill), prefill work is ready (any
  running request still prefilling or any waiting request), both, or neither.
- **Time windows**: When both are ready, the scheduler alternates between
  prefill-only and decode-only modes based on accumulated work time vs
  configured windows (`VLLM_GFX906_MIXED_PREFILL_MS` default 1000ms,
  `VLLM_GFX906_MIXED_DECODE_MS` default 1000ms).
- **Wait priority**: A waiting request can cut a decode window short after
  `VLLM_GFX906_MIXED_WAIT_PRIORITY_MS` (default 50ms) so its TTFT doesn't
  wait out a full decode window.
- **Work tracking**: `_mw_work` accumulates estimated work time using a
  linear model (`_mw_prefill_a + _mw_prefill_b * tokens` for prefill,
  `_mw_decode_step` per decode step). Only advances on non-empty steps.
- **Stall detection**: If a prefill window schedules nothing but decode work
  is waiting, falls back to decode mode on the next step.
- **PP phase pack** (`VLLM_GFX906_PP_PHASE_PACK`): Staggers decode requests
  across PP stages (only fires when PP>1).

## Env vars

| Var | Default | Purpose |
|---|---|---|
| `VLLM_GFX906_MIXED_WINDOWS` | `0` | Enable mixed window scheduling |
| `VLLM_GFX906_MIXED_PREFILL_MS` | `1000` | Prefill window duration (ms) |
| `VLLM_GFX906_MIXED_DECODE_MS` | `1000` | Decode window duration (ms) |
| `VLLM_GFX906_MIXED_WAIT_PRIORITY_MS` | `50` | Min decode slice before waiting req cuts in |
| `VLLM_GFX906_MIXED_PREFILL_A` | `0.235` | Prefill work model: constant term |
| `VLLM_GFX906_MIXED_PREFILL_B` | `0.00107` | Prefill work model: per-token term |
| `VLLM_GFX906_MIXED_DECODE_STEP_MS` | `35` | Decode work per step (ms) |
| `VLLM_GFX906_PP_PHASE_PACK` | `0` | PP phase pack size (0=off, 2=recommended) |

## Code review notes

- **Core file change**: `scheduler.py` is a core file per the contribution
  policy. Changes are env-gated (default OFF) and additive — no existing
  code paths modified when the feature is disabled.
- **Version divergence**: dodoist is based on v0.32.0+1189, ours is v0.36.0.
  The scheduler structure differs (our waiting loop uses `while True:` with
  internal breaks vs dodoist's `while token_budget > 0`). The port adapts
  the decode-mode guard to our loop structure.
- **`gfx906_skew_log` dependency**: Used for diagnostic logging only. Not
  wired into the scheduler (the dodoist `_skew.log_sched()` call was not
  ported — it's diagnostic-only).

## Model benefit analysis

| Workload | Benefits? |
|---|---|
| NemoChonk pure decode (c=1/c=4) | NO — no prefill/decode mixing |
| NemoChonk mixed (new requests arriving during decode) | MAYBE — needs A/B |
| PP>1 deployments | MAYBE — phase pack staggers decode across stages |

Our current bottleneck is CPU/IPC overhead (wait_model = 97% of step time),
not scheduling efficiency. This feature targets a different bottleneck.

## Evidence

Code ported and syntax-verified. Serving A/B pending — requires a mixed
prefill/decode workload to exercise the window switching.
