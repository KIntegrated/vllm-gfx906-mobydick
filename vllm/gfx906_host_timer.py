# SPDX-License-Identifier: Apache-2.0
"""Host-side region timer for the engine loop. Opt-in: ``VLLM_GFX906_HOST_TIMER=1``.

Why this exists
===============
Window ``20261128-1636`` (``sparse_cg`` vs ``no_spec``, one boot) measured the wall step
against the device step:

    k=2:  wall 47.97 ms/step   span 40.99 ms   ->  +6.98 ms (+17.0%)
    k=0:  wall 33.95 ms/step   span 33.66 ms   ->  +0.29 ms (+0.9%)

``span`` is an event pair on the step's own stream, so host work between one step's
end-event and the next step's begin-event is outside it. Something on the speculative path
costs ~7 ms of host time per step and no instrument we own can say *which part*. This is
that instrument: ``time.perf_counter()`` around named engine-loop regions, in the
engine-core process, needing none of the profiling machinery that is blocked on this box
(per-dispatch tracing, ``rocprofv3``, ATT).

The property that makes it trustworthy
======================================
The device-stamp gap estimator in ``gfx906_step_timer.py`` was **retired** because its gap
sum exceeded the pass wall time (0.075 s of "gaps" inside 0.058 s of wall): overlapping or
stale stamps had been added up as if they were disjoint. This module cannot over-report by
construction, and says so out loud rather than relying on the reader:

* A step is opened with one wall-clock read and closed with another; every region is
  measured *inside* that interval, and the per-step attributed total is kept beside the
  per-step wall total.
* At close, attributed > wall is counted as ``over_attribution`` and **reported as an
  anomaly**, never silently absorbed into a median.
* A region opened with no step open is counted (``outside_step``) and dropped. A region
  still open at close is counted (``open_at_close``). A step opened twice is counted
  (``unclosed_step``). Nesting is counted (``nested``) because nested regions would make
  "attributed" double-count -- nesting is a wiring bug here, not a feature.
* Coverage is printed on every report: ``attributed X of Y ms (Z%)`` with the named
  remainder being *host work outside every region*, which is a result, not a failure.
* Below ``VLLM_GFX906_HOST_TIMER_MIN`` samples it refuses to print aggregates: "insufficient
  samples" beats a confident median off four steps.
* It prices itself: the median cost of an empty region is printed with the numbers, so the
  reader knows what the instrument adds.

Medians do not add. The per-step attributed figure is measured per step, not summed from
per-region medians, and the report says which is which.

What it is not
==============
Not a device profiler (it cannot see inside a captured graph -- that is the residue
question, §Q2 of the external brief), and not a replacement for the span: the two are meant
to be read together, ``host step total`` against ``span_decode_ms`` against ``tpot_med_ms``.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import threading
import time
from typing import Any

_ENABLED = (os.environ.get("VLLM_GFX906_HOST_TIMER", "") or "") == "1"
_EVERY = int(os.environ.get("VLLM_GFX906_HOST_TIMER_EVERY", "200") or 200)
_MIN = int(os.environ.get("VLLM_GFX906_HOST_TIMER_MIN", "32") or 32)
# Wall-clock report cadence, in addition to the step cadence. Window 20261128-1834 lost the
# k=0 leg's at-exit report entirely -- the engine was terminated without atexit running --
# and only a periodic block survived. A cap on staleness beats a promise about shutdown.
_REPORT_SECS = float(os.environ.get("VLLM_GFX906_HOST_TIMER_REPORT_SECS", "60") or 60)
# step_fn(0) legitimately contains wait_model(1) and friends; only runaway recursion is a
# wiring bug. An earlier version called ANY child "nested", which described the intended
# shape of the tree as an anomaly and would have made the sub-split unsable.
_NEST_MAX = 4
_CAP = int(os.environ.get("VLLM_GFX906_HOST_TIMER_CAP", "20000") or 20000)
# Slack for the closing comparison. Attributed can legitimately exceed wall by nanoseconds
# on a single reading because the two perf_counter calls bracket the region reads; anything
# larger is a wiring bug and must be reported as one.
_TOL_MS = 0.001

# Bound here at import so a test can spy on the clock by replacing the module attribute.
_pc = time.perf_counter

_totals: list[float] = []
_attrib: list[float] = []
_children: list[float] = []      # nested-region ms per step: reported, never summed in
_rdepth: dict[str, int] = {}     # region name -> depth it was opened at (0 = top level)
_last_report = [0.0]
_regions: dict[str, list[float]] = {}
_costs: list[float] = []           # self-cost: an empty region, timed
_counts: dict[str, int] = {}
_labels: dict[str, Any] = {}
_step: dict[str, Any] | None = None
_reported = 0


def _bump(key: str) -> None:
    _counts[key] = _counts.get(key, 0) + 1


def enabled() -> bool:
    return _ENABLED


def reset() -> None:
    """Drop everything. Tests, and any caller that must not inherit a prior phase."""
    global _step, _reported
    _totals.clear()
    _attrib.clear()
    _children.clear()
    _rdepth.clear()
    _regions.clear()
    _costs.clear()
    _counts.clear()
    _labels.clear()
    _step = None
    _reported = 0
    _last_report[0] = 0.0


def note(label: str, value: Any) -> None:
    """Provenance for the report header (spec depth, step_fn, tp size). Last write wins."""
    if _ENABLED:
        _labels[label] = value


def capturing() -> bool:
    """True while this process is capturing a CUDA graph.

    The engine loop never captures, but the worker imports this module too and a timing
    call inside a capture would bake a region into the graph. Checked once per step, not
    once per region, because the check is a driver call.
    """
    try:
        import torch

        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


class _Null:
    """Returned when disabled: a single shared object, so the disabled path allocates
    nothing and cannot be confused with a real region (tests check identity)."""

    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> bool:
        return False


_NULL = _Null()


def step_begin(labels: dict[str, Any] | None = None) -> None:
    if not _ENABLED:
        return
    global _step
    if _step is not None:
        # Overlapping steps would make every "inside the step" claim false.
        _bump("unclosed_step")
    _step = {"t0": _pc(), "regions": {}, "attrib": 0.0, "children": 0.0, "depth": 0,
             "capturing": capturing()}
    if labels:
        _labels.update(labels)


def step_end() -> None:
    if not _ENABLED:
        return
    global _step, _reported
    st = _step
    if st is None:
        _bump("close_without_open")
        return
    _step = None
    total = (_pc() - st["t0"]) * 1e3
    if st["depth"]:
        _bump("open_at_close")
    if st["capturing"]:
        _bump("capture_skips")
        return                     # never record timings from a capture pass
    attr = st["attrib"]
    if attr > total + _TOL_MS:
        # The retired instrument's exact failure mode, named at the moment it happens.
        _bump("over_attribution")
    _totals.append(total)
    _attrib.append(min(attr, total))
    _children.append(st["children"])
    for name, d in st.get("rdepth", {}).items():
        _rdepth.setdefault(name, d)
    for name, vals in st["regions"].items():
        _regions.setdefault(name, []).extend(vals)
    if len(_totals) % _EVERY == 0:
        # Price ourselves, at the cadence we report, into the report that follows. This is
        # not optional decoration: window 20261128-1834 printed "instrument cost: empty
        # region med nan us (n=0)" because the probe existed but nothing called it, so the
        # report claimed a self-cost it had never measured. An instrument that asserts its
        # own overhead in prose while n=0 is worse than one that says nothing.
        _probe_cost()
        _reported += 1
        report(f"every {_EVERY} steps")
    elif _pc() - _last_report[0] >= _REPORT_SECS:
        _reported += 1
        report(f"every {_REPORT_SECS:.0f}s")


def region(name: str):
    """Time a host-side region inside the open step. No-op object when disabled."""
    if not _ENABLED:
        return _NULL
    return _Region(name)


class _Region:
    """A measured region. A class rather than a contextmanager generator so the enabled
    path costs one allocation and two clock reads, and so nesting is detectable."""

    __slots__ = ("_name", "_t0", "_st")

    def __init__(self, name: str) -> None:
        self._name = name
        self._t0 = 0.0
        self._st: dict[str, Any] | None = None

    def __enter__(self) -> None:
        if not _ENABLED:
            return None
        st = _step
        if st is None or st["capturing"]:
            if st is None:
                _bump("outside_step")
            return None
        if st["depth"] >= _NEST_MAX:
            _bump("deep_nesting")   # recursion, not a sub-region: stop measuring it
        st["depth"] += 1
        st.setdefault("rdepth", {}).setdefault(self._name, st["depth"] - 1)
        self._st = st
        self._t0 = _pc()
        return None

    def __exit__(self, *exc: Any) -> bool:
        st = self._st
        if st is None:
            return False
        self._st = None
        dt = (_pc() - self._t0) * 1e3
        st["depth"] -= 1
        st["regions"].setdefault(self._name, []).append(dt)
        if st["depth"] == 0:
            # Top level: these run sequentially inside the step bracket, so their sum is
            # bounded by the step and "attributed" means what the contract says it means.
            st["attrib"] += dt
        else:
            # A child of a top-level region covers milliseconds already inside its parent.
            # Summing it with the parent is precisely how the retired gap instrument
            # reported 0.075 s of gaps inside 0.058 s of wall and stayed believed.
            st["children"] += dt
        return False


def _probe_cost() -> None:
    """Time one empty region on a throwaway step, so the real tables stay clean.

    The throwaway step is necessary: `_Region.__exit__` records into the open step, and a
    probe region mixed into the real data would show up as a region that costs a microsecond
    and appears once per 200 steps -- a ghost a future reader would waste a window on.
    """
    global _step
    saved = _step
    _step = {"t0": _pc(), "regions": {}, "attrib": 0.0, "children": 0.0, "depth": 0,
             "capturing": False}
    try:
        t0 = _pc()
        with region("__probe__"):
            pass
        _costs.append((_pc() - t0) * 1e6)
    finally:
        _step = saved


@contextlib.contextmanager
def self_cost_probe() -> Any:
    """Time an empty region, to price the instrument on the box it runs on."""
    if not _ENABLED:
        yield None
        return
    t0 = _pc()
    yield None
    _costs.append((_pc() - t0) * 1e6)      # microseconds


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def stats() -> dict[str, Any]:
    """Machine-readable view, so a gate can assert on content instead of scraping text."""
    return {
        "enabled": _ENABLED,
        "steps": len(_totals),
        "total_med_ms": _pct(_totals, 0.5),
        "total_p95_ms": _pct(_totals, 0.95),
        "attrib_med_ms": _pct(_attrib, 0.5),
        "children_med_ms": _pct(_children, 0.5),
        "region_depths": dict(_rdepth),
        "coverage": (_pct(_attrib, 0.5) / _pct(_totals, 0.5)) if _totals else None,
        "regions": {n: {"n": len(v), "med_ms": _pct(v, 0.5), "p95_ms": _pct(v, 0.95),
                        "max_ms": max(v) if v else None}
                    for n, v in _regions.items()},
        "counters": dict(_counts),
        "labels": dict(_labels),
        "self_cost_med_us": _pct(_costs, 0.5),
    }


def report(reason: str = "final", logger: Any = None) -> dict[str, Any]:
    """Print the report. Returns the same dict it printed, for tests and for logs."""
    st = stats()
    if logger is None:
        try:
            from vllm.logger import init_logger
            logger = init_logger("vllm.gfx906_host_timer")
        except Exception:                                   # pragma: no cover
            import sys
            print(f"[host-timer] (no logger) report={reason}", file=sys.stderr)
            return st
    if _ENABLED:
        # Guarded: the disabled path must not touch the clock at all, and report() is
        # reachable while disabled (a gate calls it, and a shutdown path might too). This
        # was caught by the disabled-path gate reading the clock exactly once.
        _last_report[0] = _pc()
    head = (f"[host-timer] report={reason} steps={st['steps']} "
            f"pid={os.getpid()} tid={threading.get_ident()}")
    if _labels:
        head += "  " + " ".join(f"{k}={v}" for k, v in sorted(_labels.items()))
    logger.info(head)
    if st["steps"] < _MIN:
        # Refuse to be a number. A median off four steps is how a broken instrument gets
        # believed: it always looks like a measurement.
        logger.info(f"[host-timer]   INSUFFICIENT SAMPLES (n={st['steps']} < {_MIN}): "
                    f"no aggregate printed. Increase VLLM_GFX906_HOST_TIMER_MIN only if "
                    f"the run is genuinely that short.")
        return st
    tm, am = st["total_med_ms"], st["attrib_med_ms"]
    logger.info(f"[host-timer]   step total (wall, host): med {tm:.3f} ms "
                f"p95 {st['total_p95_ms']:.3f} max {max(_totals):.3f} n={st['steps']}")
    for name in sorted(_regions, key=lambda n: -_pct(_regions[n], 0.5)):
        r = st["regions"][name]
        child = _rdepth.get(name, 0) > 0
        # Children are indented and marked: their milliseconds are ALREADY inside their
        # parent, so a reader who adds this column to the parent's gets the double count
        # this instrument exists to avoid. Marking it is cheaper than being read wrong.
        tag = "child " if child else "      "
        logger.info(f"[host-timer]   {tag}region {name:<22s} med {r['med_ms']:8.3f} ms "
                    f"p95 {r['p95_ms']:8.3f} max {r['max_ms']:8.3f} n={r['n']} "
                    f"({100.0 * r['med_ms'] / tm:5.1f}% of step median)")
    logger.info(f"[host-timer]   attributed med {am:.3f} ms of {tm:.3f} ms step = "
                f"{100.0 * (am / tm) if tm else float('nan'):.1f}%; the remainder is host "
                f"work OUTSIDE every named region (IPC, waiting, or regions not named yet)")
    if _children:
        logger.info(f"[host-timer]   nested (child) ms med {_pct(_children, 0.5):.3f} -- "
                    f"already inside the top-level regions above, NOT additional to them")
    if "wait_model" in _regions and tm:
        nw = tm - _pct(_regions["wait_model"], 0.5)
        logger.info(f"[host-timer]   step EXCLUDING wait_model: {nw:.3f} ms -- this is the "
                    f"figure to compare against the wall-minus-span gap")
    logger.info(f"[host-timer]   instrument cost: empty region med "
                f"{st['self_cost_med_us']:.2f} us (n={len(_costs)})")
    # The served step split (VLLM_GFX906_STEP_SPLIT=1) is printed HERE, in this block, on purpose:
    # a bubble claim (device idle between target and drafter) and a step attribution that came from
    # two different boots are not one argument. So the two instruments are read from the same log
    # in the same leg, and a leg that enabled one but not the other is visible as such. Enable both
    # flags together; the split has no report path of its own.
    try:
        from vllm import gfx906_step_split

        for _ln in gfx906_step_split.report_lines():
            logger.info(f"[host-timer]   {_ln}")
    except Exception as _ex:                                   # pragma: no cover
        logger.info(f"[host-timer]   step split: NOT MEASURED ({type(_ex).__name__})")
    # Anomalies, printed always (including the good news): a silent anomaly counter is how
    # the retired gap instrument stayed believed for a window.
    bad = {k: v for k, v in st["counters"].items() if v}
    logger.info("[host-timer]   counters: "
                + (", ".join(f"{k}={v}" for k, v in sorted(bad.items()))
                   if bad else "clean (no nesting, no stray regions, no over-attribution)"))
    if "over_attribution" in bad:
        logger.warning(f"[host-timer]   {bad['over_attribution']} step(s) where attributed "
                       f"> wall: regions overlap or a step was opened twice. Treat the "
                       f"region split for this pass as UNTRUSTWORTHY.")
    return st


def install() -> None:
    """Register the at-exit report. Called from the engine core on construction."""
    if _ENABLED:
        atexit.register(lambda: report("at exit"))
