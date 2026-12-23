#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
#
# Alternating-concurrency decode bench (pairs with _span_phases.py).
# Usage: _gap_bench.py <port> <model> <concs e.g. 1,4> [reps]
# Wrap output with timestamps for _span_phases.py:
#   date -u +%H:%M:%S > benchstart.txt; _gap_bench.py 8320 nemochonk 1,4 3 \\
#     | while IFS= read -r l; do echo "$(date -u +%H:%M:%S) $l"; done | tee bench.txt
"""Apples-to-apples decode benchmark: SINGLE consistent prompt, exact 512 tokens,
usage.completion_tokens for counting (never chunk counting). Usage:
  gap_bench.py <port> <model_name> <concurrency> [reps]
Prints one JSON line per rep: agg tok/s, per-seq tok/s, tokens, wall."""
import concurrent.futures as cf
import json
import sys
import time
import urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "8320"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "nemochonk"
BASE = f"http://localhost:{PORT}"
PROMPT = ("Write a detailed explanation of how photosynthesis works, covering "
          "light reactions and the Calvin cycle.")

def chat(max_tokens=512):
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps({
            "model": MODEL,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": max_tokens,
            "temperature": 0,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as resp:
        data = json.loads(resp.read())
    wall = time.perf_counter() - t0
    usage = data.get("usage", {})
    return usage.get("completion_tokens", 0), wall

def measure(concurrency, max_tokens=512):
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = list(ex.map(lambda _: chat(max_tokens), range(concurrency)))
    total_wall = time.perf_counter() - t0
    total_tokens = sum(r[0] for r in results)
    return {
        "c": concurrency,
        "tokens": total_tokens,
        "wall_s": round(total_wall, 2),
        "agg_tok_s": round(total_tokens / total_wall, 1),
        "per_seq": [round(r[0] / r[1], 1) for r in results],
    }

if __name__ == "__main__":
    concs = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 4]
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    # warmup rep (JIT + clocks ramp), not recorded
    measure(concs[0], max_tokens=64)
    for rep in range(reps):
        for c in concs:
            r = measure(c, max_tokens=512)
            r["rep"] = rep
            print(json.dumps(r))
            sys.stdout.flush()
