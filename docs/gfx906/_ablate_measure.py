#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Read an ablation arm's ms/step from the gfx906 step timer, pinned to pure decode.

Why this exists: the step timer's ``wall`` includes any step that ran a prefill, and a
report covers ``STEP_TIMER_EVERY`` steps, so a single prefill step inside a window
inflates that window -- which is what produced an apparent ~10 ms rank-to-rank spread
and made two ablation arms read backwards (see ``DEVLOG-mistral5-nemochonk.md``).

The fix is to drive ONE long request and read only the windows that are past its
prefill. ``steps`` in the report is cumulative, so filtering on it is exactly that.
Run the arm with ``VLLM_GFX906_STEP_TIMER_EVERY=20`` so a 512-token request yields
many windows.

Metric: prefers ``span=`` (the device event pair) when the timer emits it and
falls back to ``wall=``. Under FULL cudagraph mode ``wall`` is host dispatch
only and must not be quoted as GPU time (DEVLOG-step-timer.md). For benches
that alternate concurrencies per rep, use ``_span_phases.py`` instead -- this
tool assumes one long request. Sample clocks during the bench and pin them
(``gfx906_perf.sh on``) for arms compared against production: light-load
ablated boots downclock and inflate their spans (dvfs-mi50.md).

Usage: _ablate_measure.py --log <server.log> --model <served-name> [--min-steps 60]
[--max-tokens 512] [--url http://127.0.0.1:8000]

Prints one summary line, plus the per-rank medians. Compare medians ACROSS BOOTS ONLY
with the arms interleaved: one boot per arm cannot separate an arm's effect from the
boot.
"""

import argparse
import json
import re
import statistics
import time
import urllib.request

# steps=40 window=20 wall=6.70 ms/step span=16.48 span_p95=42.78 span_n=19 \ 
#   mode=host-only prep_inputs=0.06 attn_metadata=1.94 gen_draft=0.65 unaccounted=4.05
# (window=/span= are optional -- older timer lines lack them)
LINE = re.compile(
    r"steptimer: steps=(\d+)(?: window=\d+)? wall=([\d.]+) ms/step"
    r"(?: span=([\d.]+))?"
    r".*?prep_inputs=([\d.]+) attn_metadata=([\d.]+) "
    r"gen_draft=([\d.]+) unaccounted=(-?[\d.]+)"
)
RANK = re.compile(r"\((?:Worker_TP\d*|Worker|APIServer) pid=(\d+)\)")


def drive(url: str, model: str, max_tokens: int, timeout: float) -> float:
    body = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Write a long, detailed essay about the sea."}
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        json.loads(r.read())
    return time.time() - t0


def scrape_spec(url_base: str) -> tuple[float, float]:
    """(drafts, accepted_tokens) counters from the API /metrics endpoint.

    One MTP propose round per engine step, so the draft-counter delta is the
    exact number of decode steps in a request -- the only timing-independent
    way to get ms/step from a served request (acceptance changes with the
    ablation arm, so tokens/s cannot be compared).
    """
    try:
        with urllib.request.urlopen(f"{url_base}/metrics", timeout=10) as r:
            text = r.read().decode()
    except Exception:
        return 0.0, 0.0
    drafts = accepted = 0.0
    for line in text.splitlines():
        if line.startswith("vllm:spec_decode_num_drafts_total"):
            drafts = float(line.rsplit(" ", 1)[-1])
        elif line.startswith("vllm:spec_decode_num_accepted_tokens_total"):
            accepted = float(line.rsplit(" ", 1)[-1])
    return drafts, accepted


def collect(
    path: str, min_steps: int
) -> tuple[dict[int, list[tuple[float, tuple[float, ...]]]], bool]:
    by_rank: dict[int, list[tuple[float, tuple[float, ...]]]] = {}
    used_span = False
    with open(path, errors="ignore") as f:
        for line in f:
            m = LINE.search(line)
            if not m:
                continue
            g = m.groups()
            steps = int(g[0])
            if steps < min_steps:  # prefill-contaminated window
                continue
            wall = float(g[1])
            # span (device event pair) is the GPU metric; wall is host dispatch.
            used_span = used_span or g[2] is not None
            metric = float(g[2]) if g[2] is not None else wall
            regions = (wall, float(g[3]), float(g[4]), float(g[5]), float(g[6]))
            rank = RANK.search(line)
            by_rank.setdefault(int(rank.group(1)) if rank else 0, []).append(
                (metric, regions)
            )
    return by_rank, used_span


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--min-steps", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=1800.0)
    a = ap.parse_args()

    base_url = a.url.rsplit("/v1/", 1)[0]
    drafts0, accepted0 = scrape_spec(base_url)
    wall = drive(a.url, a.model, a.max_tokens, a.timeout)
    drafts1, accepted1 = scrape_spec(base_url)
    drafts = drafts1 - drafts0
    accepted = accepted1 - accepted0
    print(f"  client: 1 request, {a.max_tokens} tokens in {wall:.1f}s")
    if drafts > 0:
        print(
            f"  true: {wall * 1000 / drafts:.2f} ms/step over {int(drafts)} steps"
            f" (acceptance 1+{accepted / drafts:.2f} = {1 + accepted / drafts:.2f})"
        )
    else:
        print(
            f"  true: {wall * 1000 / max(1, a.max_tokens):.2f} ms/token"
            " (no spec-decode counter delta)"
        )
    by_rank, used_span = collect(a.log, a.min_steps)
    if not by_rank:
        print(f"  NO timer windows with cumulative steps >= {a.min_steps}")
        raise SystemExit(1)
    metric_name = (
        "span (device)" if used_span else "wall (host dispatch -- NOT GPU time)"
    )

    all_walls: list[float] = []
    print(f"  {'rank pid':>10} {'n':>3} {'median':>8} {'min':>7} {'max':>7}")
    for rank, rows in sorted(by_rank.items()):
        w = [r[0] for r in rows]
        all_walls += w
        print(
            f"  {rank:>10} {len(w):>3} {statistics.median(w):>8.2f} "
            f"{min(w):>7.2f} {max(w):>7.2f}"
        )
    med = statistics.median(all_walls)
    spread = max(all_walls) - min(all_walls)
    print(
        f"  ms/step [{metric_name}]: median {med:.2f}  (n={len(all_walls)} windows, "
        f"range {min(all_walls):.2f}-{max(all_walls):.2f} = {spread:.2f} ms)"
    )
    # r[1] == (wall, prep_inputs, attn_metadata, gen_draft, unaccounted); wall is above.
    for i, name in enumerate(
        ("wall", "prep_inputs", "attn_metadata", "gen_draft", "unaccounted")
    ):
        if name == "wall":
            continue
        vals = [r[1][i] for rows in by_rank.values() for r in rows]
        print(f"    {name:<14} median {statistics.median(vals):.2f}")


if __name__ == "__main__":
    main()
