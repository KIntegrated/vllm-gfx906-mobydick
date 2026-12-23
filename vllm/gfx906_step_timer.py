# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Per-region ms/step budget instrumentation (LAB-6 / #50).

The fork's A/B discipline leads with **ms/step** because acceptance and t/s are
chaotic on this stack, but every spec-decode argument so far has had to infer the
step budget from totals (tokens/step x t/s) instead of measuring it in parts. This
module measures the parts.

Design constraints, both from #50's gate:

* **Graph-safe.** Only ``time.perf_counter()`` and async CUDA event records on the
  calling thread: no synchronisation in the steady state, no allocations in the
  disabled path. Event pairs are skipped while a stream is capturing, so nothing
  here can perturb capture or replay.
* **Opt-in and cheap.** ``VLLM_GFX906_STEP_TIMER=1`` enables it; disabled, each
  region is one ``if`` and a shared no-op context manager (~40 ns). Enabled, a
  region costs two perf_counter calls plus a float add (~1 us).

Three quantities are reported, and they answer different questions:

* ``wall=`` -- host submission time around the step bracket (no device sync).
  On a host-bound step this is the step cost; on a step whose launches got
  cheap it understates the GPU and must not be quoted as GPU time.
* ``span=`` -- device-side bracket: a CUDA event pair around the same region,
  median and p95 over the window, harvested asynchronously. ``span >> wall``
  means a device backlog (the GPU paced the step); ``span ~= wall`` means the
  host paced it. Event pairs are skipped during capture (``skips:capturing``).
* ``mode=synced`` -- with ``VLLM_GFX906_STEP_TIMER_SYNC=1`` the device is
  synchronised at the end of each timed step (inside the bracket), so ``wall``
  includes GPU completion. This destroys host/GPU overlap: use it to learn what
  the GPU costs, never as a serving measurement, and never compare a synced
  number to an unsynced one.

``wall`` sums the two worker calls that make up an engine step: the
``execute_model`` bracket (``step()``) and the ``step_wall`` region around
``sample_tokens`` (LM head, sampler, draft proposal). Both land in the same
``step_wall`` bucket.

Reporting: every ``VLLM_GFX906_STEP_TIMER_EVERY`` steps (default 100) or
``VLLM_GFX906_STEP_TIMER_SECONDS`` seconds (default 15), whichever comes first,
a one-line table is emitted at INFO with the mean ms per region plus the
unattributed remainder against the measured step wall. A final ``final=1``
report is flushed at exit so a short bench never loses its last window.

Read a window with care: a window containing a prefill step is contaminated,
the boot-to-boot drift floor is ~4.8 ms, and under ``cudagraph_mode`` FULL the
host-only wall is dispatch only -- check ``span`` before quoting ``wall``.
See ``docs/gfx906/DEVLOG-step-timer.md``.

Typical use from a bench or a serving run::

    VLLM_GFX906_STEP_TIMER=1 VLLM_GFX906_STEP_TIMER_EVERY=50 vllm serve ...
"""

import os
import atexit
import time
from collections.abc import Iterator
from contextlib import contextmanager

from vllm.logger import init_logger

logger = init_logger(__name__)

# Reporting order; anything a future hook adds is appended after these rather
# than silently dropped from the line.
_REGIONS = (
    "prep_inputs",
    "attn_metadata",
    "ctx_kv",
    "gen_draft",
)


def _flag(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _device_sync() -> str:
    """Block until the device is idle. Returns an outcome tag, never raises.

    Synchronising a stream while it is being captured invalidates the capture,
    so the guard lives in exactly one place.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return "no-device"
        if torch.cuda.is_current_stream_capturing():
            return "capturing"
        torch.cuda.synchronize()
    except Exception:
        return "error"
    return "synced"


class _StepTimer:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sums: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.steps = 0
        self.last_report_step = 0
        self.enabled = _flag("VLLM_GFX906_STEP_TIMER", "0") == "1"
        self.sync = _flag("VLLM_GFX906_STEP_TIMER_SYNC", "0") == "1"
        self.span = _flag("VLLM_GFX906_STEP_TIMER_SPAN", "1") == "1"
        try:
            self.every = max(1, int(_flag("VLLM_GFX906_STEP_TIMER_EVERY", "100")))
        except ValueError:
            self.every = 100
        try:
            self.report_seconds = max(1.0, float(
                _flag("VLLM_GFX906_STEP_TIMER_SECONDS", "15")))
        except ValueError:
            self.report_seconds = 15.0
        self.last_report_wall = time.monotonic()
        self.finalized = False
        self.syncs = 0
        self.sync_skips: dict[str, int] = {}
        self.span_ms: list[float] = []
        self.span_skips: dict[str, int] = {}
        self._pending: list = []
        self.span_error = ""

    def _span_begin(self):
        """Record ev0, or return None with a named reason. Never raises."""
        if not self.span or self.span_error:
            return None
        try:
            import torch
            if not torch.cuda.is_available():
                self.span_skips["no-device"] = self.span_skips.get("no-device", 0) + 1
                return None
            if torch.cuda.is_current_stream_capturing():
                self.span_skips["capturing"] = self.span_skips.get("capturing", 0) + 1
                return None
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            return (ev0, ev1)
        except Exception as exc:
            self.span_error = f"{type(exc).__name__}: {exc}"[:120]
            self.span = False
            logger.warning("gfx906 steptimer: device span disabled (%s)",
                           self.span_error)
            return None

    def _span_end(self, pair) -> None:
        if pair is None:
            return
        ev0, ev1 = pair
        try:
            ev1.record()
        except Exception as exc:
            self.span_error = f"record: {type(exc).__name__}: {exc}"[:120]
            self.span = False
            return
        self._pending.append((ev0, ev1))
        self._span_harvest(blocking=False)

    def _span_harvest(self, blocking: bool) -> None:
        if not self._pending:
            return
        if blocking:
            # Safe only at teardown/final report: a sync anywhere else would
            # serialize the pipeline being measured.
            try:
                import torch
                torch.cuda.synchronize()
            except Exception:
                pass
        still = []
        for p in self._pending:
            try:
                if blocking or p[1].query():
                    self.span_ms.append(p[0].elapsed_time(p[1]))
                else:
                    still.append(p)
            except Exception:
                self.span_skips["elapsed-failed"] = (
                    self.span_skips.get("elapsed-failed", 0) + 1)
        self._pending = still
        if len(self._pending) >= 512:
            self.span_skips["dropped"] = self.span_skips.get("dropped", 0) + 256
            self._pending = self._pending[-256:]

    @contextmanager
    def region(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            self.sums[name] = self.sums.get(name, 0.0) + (time.perf_counter() - start)
            self.calls[name] = self.calls.get(name, 0) + 1

    @contextmanager
    def step(self) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        pair = self._span_begin()
        try:
            with self.region("step_wall"):
                yield
                if self.sync:
                    # Inside the timed region on purpose: a sync after the
                    # clock stops would measure exactly what it is meant to fix.
                    outcome = _device_sync()
                    if outcome == "synced":
                        self.syncs += 1
                    else:
                        self.sync_skips[outcome] = (
                            self.sync_skips.get(outcome, 0) + 1)
            self._span_end(pair)
        finally:
            pass
        self.steps += 1
        now = time.monotonic()
        if (self.steps >= self.last_report_step + self.every
                or now - self.last_report_wall >= self.report_seconds):
            self.report()
            self.last_report_step = self.steps
            self.last_report_wall = now

    def report(self, final: bool = False) -> None:
        if not self.enabled or self.steps == 0:
            return
        window = self.steps - self.last_report_step
        if window <= 0:
            return
        if final:
            self._span_harvest(blocking=True)
        wall = self.sums.get("step_wall", 0.0) / window * 1e3
        accounted = 0.0
        parts = []
        names = [n for n in _REGIONS if n in self.sums]
        names += sorted(n for n in self.sums if n not in _REGIONS and n != "step_wall")
        for name in names:
            per_step = self.sums[name] / window * 1e3
            accounted += per_step
            parts.append(f"{name}={per_step:.2f}")
        parts.append(f"unaccounted={wall - accounted:.2f}")
        if self.sync:
            mode = "synced" if self.syncs else "host-only(sync-never-ran)"
        else:
            mode = "host-only"
        if self.sync_skips:
            mode += "(skips:" + ",".join(
                f"{k}={v}" for k, v in sorted(self.sync_skips.items())) + ")"
        span_txt = ""
        if self.span_ms:
            v = sorted(self.span_ms)
            med = v[len(v) // 2]
            p95 = v[min(len(v) - 1, int(0.95 * (len(v) - 1)))]
            span_txt = f" span={med:.2f} span_p95={p95:.2f} span_n={len(v)}"
        elif self.span and not self.span_error:
            span_txt = " span=NA"
        if self.span_skips:
            span_txt += "(skips:" + ",".join(
                f"{k}={v}" for k, v in sorted(self.span_skips.items())) + ")"
        if self.span_error:
            span_txt += f" span-disabled({self.span_error})"
        logger.info(
            "gfx906 steptimer: steps=%d window=%d wall=%.2f ms/step"
            + span_txt + " mode=%s%s  %s",
            self.steps,
            window,
            wall,
            mode,
            " final=1" if final else "",
            " ".join(parts),
        )
        # The window restarts so a long run keeps reporting recent behaviour.
        self.sums.clear()
        self.calls.clear()
        self.syncs = 0
        self.sync_skips = {}
        self.span_ms = []
        self.span_skips = {}


TIMER = _StepTimer()


def _flush_on_exit() -> None:
    """Never let the last window die with the process (final=1 token)."""
    try:
        if (TIMER.enabled and not TIMER.finalized
                and TIMER.steps > TIMER.last_report_step):
            TIMER.report(final=True)
            TIMER.finalized = True
    except Exception:
        pass


atexit.register(_flush_on_exit)


def enabled() -> bool:
    return TIMER.enabled


def region(name: str):
    """Time a named region. No-op unless ``VLLM_GFX906_STEP_TIMER=1``."""
    return TIMER.region(name)


def step():
    """Bracket one engine step; drives the periodic report."""
    return TIMER.step()
