#!/usr/bin/env python3
"""Turn ATT collector logs into a per-kernel device-time table.

The collector prints one row per wave: `[att pid=N] RECORD se=.. cu=.. simd=.. wave=.. begin=.. end=..
dur=.. entry=0x.. kernel=..`. In a TP8 window eight ranks write one log, which is why every row carries a
pid and why this tool splits by pid first and kernel second.

Durations come out of the decoder in **gfx clock ticks**, not nanoseconds. The conversion is an explicit
assumption printed in the header (this box's windows pin sclk, so the default is 1.725 GHz) rather than a
silent constant -- a duration quoted without its clock is not a duration.

The span bracket tells us how many steps the records cover (`[att-hook] pid=N ... steps_traced=K`), which
is what makes a per-step column possible at all. Without it we can report totals but not per-step cost,
and this tool says so rather than dividing by a guessed number.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict

REC = re.compile(
    r"\[att(?:\s+pid=(?P<pid>\d+))?\]\s+RECORD\b.*?\bdur=(?P<dur>\d+)\b"
    r"(?:.*?\bentry=(?P<entry>0x[0-9a-fA-F]+))?(?P<rest>.*)$"
)
PID_ANY = re.compile(r"\[att(?:\s+pid=(?P<pid>\d+))?\]")
TOTALS = re.compile(r"TOTALS:\s+(?P<w>\d+)\s+wave record\(s\),\s+(?P<nz>\d+) with nonzero")
FILL = re.compile(r"BUFFER FILL:\s+(?P<bytes>\d+)\s+B written of\s+(?P<mb>\d+)\s+MiB\s+=\s+(?P<pct>\d+)%")
SPAN = re.compile(r"\[att-hook\]\s+pid=(?P<pid>\d+).*?SPAN CLOSED.*?steps_traced=(?P<steps>\d+)")
HOOK_INERT = re.compile(r"\[att-hook\]\s+pid=(?P<pid>\d+).*?(INERT|refused|abandoned)")
NAME = re.compile(r"kernel=(?:codeobj_addr=)?(\S+)?\s*\(?([^()]{4,60})\)?")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--ghz", type=float, default=1.725,
                    help="gfx clock assumed when converting ticks to ns (default: this box's pinned sclk)")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    tick_ns = 1.0 / args.ghz
    per_kernel = defaultdict(lambda: [0, 0])   # (pid, entry) -> [count, ticks]
    per_pid_records = defaultdict(int)
    totals_seen = {}
    fill_pct = {}
    steps = {}
    inert_pids = set()
    untagged = 0

    for path in args.logs:
        with open(path, errors="replace") as fh:
            for line in fh:
                m = SPAN.search(line)
                if m:
                    steps[int(m.group("pid"))] = int(m.group("steps"))
                    continue
                m = HOOK_INERT.search(line)
                if m and m.group("pid"):
                    inert_pids.add(int(m.group("pid")))
                m = FILL.search(line)
                if m:
                    fill_pct[max(steps, default=0)] = int(m.group("pct"))
                    continue
                m = TOTALS.search(line)
                if m:
                    pm = PID_ANY.search(line)
                    totals_seen[int(pm.group("pid")) if pm and pm.group("pid") else -1] = (
                        int(m.group("w")), int(m.group("nz")))
                    continue
                m = REC.search(line)
                if not m:
                    continue
                pid = m.group("pid")
                if pid is None:
                    untagged += 1
                    continue
                pid = int(pid)
                dur = int(m.group("dur"))
                if dur <= 0:
                    continue
                entry = m.group("entry") or "?"
                per_kernel[(pid, entry)][0] += 1
                per_kernel[(pid, entry)][1] += dur
                per_pid_records[pid] += 1

    print(f"[att-report] clock assumption: {args.ghz} GHz -> 1 tick = {tick_ns:.4f} ns "
          "(durations are gfx clock ticks; state this clock with any quoted number)")
    if untagged:
        print(f"[att-report] WARNING: {untagged} record rows carry no pid -> they are EXCLUDED. "
              "Per-device attribution is impossible for them; rebuild the collector with pid on every line.")
    if inert_pids:
        print(f"[att-report] hook reported INERT/abandoned for pids={sorted(inert_pids)} -- any totals "
              "from those ranks cover a partial span at best.")

    pids = sorted({p for p, _ in per_kernel})
    if not pids:
        print("[att-report] NO RECORDS. That is an instrument failure, not a fast step: either nothing "
              "was armed, the buffer was empty, or the parser missed every row. Check TOTALS lines above.")
        return 1

    for pid in pids:
        n = per_pid_records[pid]
        span = steps.get(pid)
        print(f"\n=== pid={pid}: {n} records with nonzero duration"
              f"{f', span={span} steps' if span else ', span UNKNOWN (no SPAN CLOSED line)'} ===")
        tot_ticks = sum(v[1] for (p, _), v in per_kernel.items() if p == pid)
        if not span:
            print("    per-step columns suppressed: steps_traced is unknown, so dividing would invent "
                  "a denominator. Look for the [att-hook] SPAN CLOSED line for this pid.")
        rows = sorted(((v[0], v[1], e) for (p, e), v in per_kernel.items() if p == pid),
                      key=lambda r: -r[1])[:args.top]
        print(f"    {'kernel entry':<20} {'n':>7} {'mean ns':>10} {'total ms':>10} "
              f"{'per-step us':>12} {'share':>7}")
        for cnt, ticks, entry in rows:
            ns_mean = ticks * tick_ns / cnt
            tot_ms = ticks * tick_ns / 1e6
            per_step = f"{ticks * tick_ns / span / 1e3:12.1f}" if span else f"{'-':>12}"
            print(f"    {entry:<20} {cnt:>7} {ns_mean:>10.0f} {tot_ms:>10.3f} {per_step} "
                  f"{100.0 * ticks / tot_ticks:>6.1f}%")
        w, nz = totals_seen.get(pid, (None, None))
        if w is not None and nz == 0:
            print("    TOTALS says zero records for this pid while rows exist -- the parser and the "
                  "collector disagree; trust neither until that is resolved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
