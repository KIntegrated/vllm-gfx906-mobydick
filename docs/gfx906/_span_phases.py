#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Assign gfx906 step-timer ``span=`` lines to bench phases via TIME SERIES.

Why this exists: the standard gap bench alternates concurrencies per rep
(c=1, c=4, c=1, c=4, ...), so a plain histogram of ``span=`` values cannot
tell which concurrency a window belonged to -- and histogram bucketing also
mixes in boot/warmup windows. This script aligns the server log's timer
lines (second-resolution timestamps) with the client bench's per-rep JSON
lines (each printed at its phase END) and reports per-phase and
per-concurrency span statistics.

Protocol rules baked in (see mi50-serving-benchmarking skill §8):
- USE MEDIANS. Phase boundaries are only second-resolution and the server
  lags the client slightly, so lines within ~1 s of a boundary can bleed
  from the neighbouring phase; means and p10/p90 pick that up, medians
  don't.
- The first phase (bench start -> first JSON line) bundles the warmup rep
  with rep0's first concurrency and is excluded.
- Read ``span`` (device event pair), never ``wall`` (host dispatch only
  under FULL cudagraph mode), and never tok/s under ablation (acceptance
  is confounded -- verify seams fired with the QA probe instead).

Usage:
  # client side, while the server runs:
  date -u +%H:%M:%S > benchstart.txt
  python _gap_bench.py <port> <model> 1,4 3 | while IFS= read -r l; do
      echo "$(date -u +%H:%M:%S) $l"; done | tee bench.txt
  # analysis:
  python _span_phases.py <server.log> bench.txt "$(cat benchstart.txt)" 1,4
"""

import json
import re
import sys
from statistics import median


def to_sec(hhmmss: str) -> int:
    h, m, s = hhmmss.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


SPAN_RE = re.compile(
    r"INFO \d\d-\d\d (\d\d:\d\d:\d\d) \[gfx906_step_timer[^\]]*\].*?span=([0-9.]+)"
)


def main() -> None:
    log_path, bench_path, start_s = sys.argv[1], sys.argv[2], sys.argv[3]
    concs = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1,4").split(",")]

    # Bench phase boundaries: JSON line i is printed at the END of phase i.
    bounds = [to_sec(start_s)]
    phase_c = [-1]
    with open(bench_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ts, payload = line.split(" ", 1)
            bounds.append(to_sec(ts))
            phase_c.append(json.loads(payload)["c"])
    phases = [
        (bounds[i - 1], bounds[i], phase_c[i]) for i in range(1, len(bounds))
    ]

    rows = []
    with open(log_path, errors="ignore") as f:
        for line in f:
            m = SPAN_RE.search(line)
            if m:
                rows.append((to_sec(m.group(1)), float(m.group(2))))

    print(f"timer lines parsed: {len(rows)}; phases: {len(phases)}")
    per_c: dict[int, list[float]] = {}
    for idx, (p0, p1, c) in enumerate(phases):
        # Drop lines within 1 s of the phase START (boundary bleed).
        vals = sorted(s for (t, s) in rows if p0 + 1 < t <= p1 and s < 200)
        if idx == 0:
            print(f"warmup+rep0-{concs[0]} (excluded): n={len(vals)}")
            continue
        if not vals:
            print(f"phase{idx} c={c} [{p0},{p1}]: n=0")
            continue
        n = len(vals)
        print(
            f"phase{idx} c={c} [{p0},{p1}]: n={n} "
            f"mean={sum(vals) / n:.2f} median={median(vals):.2f} "
            f"p10={vals[n // 10]:.2f} p90={vals[(9 * n) // 10]:.2f}"
        )
        per_c.setdefault(c, []).extend(vals)

    print("=== per concurrency (all reps pooled; trust the median) ===")
    for c, vals in sorted(per_c.items()):
        vals.sort()
        n = len(vals)
        print(
            f"c={c}: n={n} mean={sum(vals) / n:.2f} median={median(vals):.2f} "
            f"p10={vals[n // 10]:.2f} p90={vals[(9 * n) // 10]:.2f}"
        )


if __name__ == "__main__":
    main()
