#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Read a window's per-rank hip_trace files and report per-RANK numbers.

Why per rank and not the pooled summary: the summary pools counts and totals (those are
extensive, pooling is fine) but can only report worst-rank percentiles, and "one rank
stalled" versus "every rank stalled" are different diagnoses -- this box freezes one rank
at a time. Summing files is also wrong if you sum every block, since each rank's counters
are cumulative and every tick reprints them: only the last block per file is a total.

Any per-step figure printed here needs a step count, which the shim cannot see. So the
step count is an ARGUMENT, taken from the steptimer line in server.log, and every derived
row says which denominator it used. Never divide a per-step figure by acceptance length to
invent a throughput.

  python3 tools/gfx906_fence/hip_trace_report.py <dir with hiptrace_*.txt> [--steps 500]
"""
from __future__ import annotations
import argparse
import re
import statistics
from pathlib import Path

ROW = re.compile(
    r"^\s+(?P<cat>\w+)\s+n=\s*(?P<n>\d+)\s+total=\s*(?P<tot>[\d.]+)\s+ms\s+"
    r"mean=\s*(?P<mean>[\d.]+)\s+us\s+p50=\s*(?P<p50>[\d.]+)\s+us\s+"
    r"p90=\s*(?P<p90>[\d.]+)\s+us\s+p99=\s*(?P<p99>[\d.]+)\s+us\s+"
    r"max=\s*(?P<max>[\d.]+)\s+us")
CATS = ("graph_launch", "launch", "sync", "memcpy", "memset", "event")


def last_block(text: str) -> list[str]:
    """Counters are cumulative and reprinted every tick, so the LAST block is the total.
    Summing blocks would multiply every count by the number of ticks."""
    blocks: list[list[str]] = [[]]
    for line in text.splitlines():
        if line.startswith("[hip-trace]"):
            blocks.append([])
        else:
            blocks[-1].append(line)
    return blocks[-1] if len(blocks) > 1 else []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--steps", type=int, default=0,
                    help="steps from the steptimer line (steps=N) in server.log; without "
                         "it no per-step column is printed")
    ap.add_argument("--cats", default=",".join(CATS))
    a = ap.parse_args()

    files = sorted(Path(a.dir).glob("hiptrace_*.txt"))
    if not files:
        print(f"no hiptrace_*.txt in {a.dir} -- a missing tracer must be reported as "
              f"missing, never as zero host time")
        return 1
    cats = [c for c in a.cats.split(",") if c]
    ranks: dict[str, dict[str, dict[str, float]]] = {}
    empty = 0
    for f in files:
        rows: dict[str, dict[str, float]] = {}
        for line in last_block(f.read_text(errors="replace")):
            m = ROW.match(line)
            if m and m.group("cat") in cats:
                rows[m.group("cat")] = {k: float(m.group(k)) for k in
                                        ("n", "tot", "mean", "p50", "p90", "p99", "max")}
        if not rows:
            empty += 1          # client/loader processes: the shim loaded, no HIP calls
            continue
        pid = f.stem.rsplit("_", 1)[-1]
        ranks[pid] = rows
    if not ranks:
        print(f"{len(files)} files, none with rows: the tracer loaded everywhere and "
              f"measured nothing -- treat as a failed measurement")
        return 1

    print(f"{Path(a.dir)}: {len(ranks)} ranks with data, {empty} files with none "
          f"(client/loader processes -- counted as absent, not zero)")
    hdr = f"{'rank':>8} {'category':>13} {'n':>10} {'total_ms':>10} {'mean_us':>10} " \
          f"{'p50_us':>10} {'p90_us':>11} {'p99_us':>11} {'max_us':>11}"
    print(hdr)
    for pid in sorted(ranks, key=lambda p: int(p)):
        for c in cats:
            r = ranks[pid].get(c)
            if not r:
                continue
            print(f"{pid:>8} {c:>13} {int(r['n']):>10,} {r['tot']:>10.1f} {r['mean']:>10.2f} "
                  f"{r['p50']:>10.2f} {r['p90']:>11.2f} {r['p99']:>11.2f} {r['max']:>11.2f}")

    print("\nspread across ranks (min..max), which is the question 'is this one rank or all "
          "eight?':")
    for c in cats:
        have = [(int(r[c]["n"]), r[c]["tot"], r[c]["p90"]) for r in ranks.values() if c in r]
        if not have:
            continue
        ns = [h[0] for h in have]
        tots = [h[1] for h in have]
        p90s = [h[2] for h in have]
        print(f"  {c:>13} n {min(ns):,}..{max(ns):,} (median {int(statistics.median(ns)):,})   "
              f"total_ms {min(tots):.1f}..{max(tots):.1f}   "
              f"p90_us {min(p90s):.1f}..{max(p90s):.1f}")

    if a.steps:
        # Every row below is per RANK, divided by the SAME step count, and assumes the
        # traced process spent those calls inside the measured steps and not in boot,
        # capture or the memory-profile run. That assumption is stated, not verified: the
        # shim has no phase markers. Read the derived columns as an upper bound.
        print(f"\nderived per rank using steps={a.steps} "
              f"(UPPER BOUND: includes boot/capture/profile work)")
        print(f"{'rank':>8} {'category':>13} {'calls/step':>11} {'host_ms/step':>13}")
        for pid in sorted(ranks, key=lambda p: int(p)):
            for c in cats:
                r = ranks[pid].get(c)
                if not r:
                    continue
                print(f"{pid:>8} {c:>13} {r['n'] / a.steps:>11.2f} "
                      f"{r['tot'] / a.steps:>13.2f}")
    print("\nno throughput is printed here by design: ms/step must never be divided by "
          "acceptance\nlength to invent one. Throughput comes from client-side timing only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
