#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Factual QA gate for a served instruction-tuned model.

Two of this repo's quality-gate rules drive this: an IFT checkpoint must be probed
through its own chat template (a raw-text probe measures nothing), and a throughput
number is a speed signal, not a correctness one. So: a fixed battery of
single-answer questions at temperature 0, through /v1/chat/completions, scored on
whether the expected answer actually appears.

Reasoning templates emit a think block; the answer is taken from *after* the closing
marker. A response that never closes the block is reported as `open` and does not
count as a pass -- truncated is not answered.

Decode rate is computed from `usage.completion_tokens` over client wall time. Never
count SSE deltas: one delta is one engine *step*, so a delta count under-reports by
the acceptance length (see the mi50-serving-benchmarking skill, section 1.2).

  _qa_probe.py --model <served-name> [--url ...] [--max-tokens 200]
"""

import argparse
import json
import re
import sys
import time
import urllib.request

BATTERY = [
    ("What is the capital of France? Answer with one word.", "paris"),
    ("What is the capital of Japan? Answer with one word.", "tokyo"),
    ("Which planet is the largest in the solar system? One word.", "jupiter"),
    ("What is 2 + 2? Answer with the number only.", "4"),
    ("What is the chemical formula for water? Formula only.", "h2o"),
    ("How many days are there in a week? Number only.", "7"),
    ("What is the opposite of hot? One word.", "cold"),
    ("Who wrote Romeo and Juliet? Surname only.", "shakespeare"),
    ("What is the largest ocean on Earth? One word.", "pacific"),
    ("How many legs does a spider have? Number only.", "8"),
    ("What colour is the sky on a clear day? One word.", "blue"),
    ("How many hours are in a day? Number only.", "24"),
]

CLOSE = re.compile(r"\[/THINK\]", re.I)
# Subscript digits and punctuation: the model writes H2O as H₂O, and a gate that
# scores that as wrong is measuring the checker, not the model.
_SUBSCRIPT = str.maketrans(
    "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089", "0123456789"
)
_STRIP = str.maketrans("", "", " \t.,!:;\"'*`()[]")


def normalize(text):
    """Case, subscript and punctuation insensitive, for substring matching."""
    return text.translate(_SUBSCRIPT).translate(_STRIP).lower()


def ask(url, model, prompt, max_tokens, timeout):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    dt = time.time() - t0
    choice = d["choices"][0]
    usage = d.get("usage") or {}
    return (
        choice["message"].get("content") or "",
        usage.get("completion_tokens") or 0,
        dt,
        choice.get("finish_reason"),
    )


def split_think(text):
    """(answer, closed) -- answer past the last [/THINK], else the whole text."""
    parts = CLOSE.split(text)
    return (parts[-1].strip(), True) if len(parts) > 1 else (text.strip(), False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    passed = strict_fail = 0
    toks = 0
    wall = 0.0
    print(f"  {'res':6} {'prompt':46} answer")
    for prompt, expect in BATTERY:
        try:
            content, ctoks, dt, fin = ask(
                args.url, args.model, prompt, args.max_tokens, args.timeout
            )
        except Exception as e:
            print(f"  {'ERROR':6} {prompt[:46]:46} {type(e).__name__}: {str(e)[:40]}")
            strict_fail += 1
            continue
        toks += ctoks
        wall += dt
        answer, closed = split_think(content)
        hit = normalize(expect) in normalize(answer)
        if hit and closed:
            passed += 1
            res = "PASS"
        else:
            strict_fail += 1
            res = "open" if not closed else "FAIL"
        note = "" if closed else f"  (no [/THINK], finish={fin})"
        print(f"  {res:6} {prompt[:46]:46} {answer[:60]!r}{note}")

    n = len(BATTERY)
    print(
        f"\n  accuracy: {passed}/{n} strict "
        f"({100.0 * passed / n:.0f}%), {strict_fail} not-passed"
    )
    if wall and toks:
        print(
            f"  decode:   {toks / wall:.2f} tok/s over {toks} completion tokens "
            f"({wall:.1f}s client wall, {n} requests)"
        )
    return 0 if passed == n else 1


if __name__ == "__main__":
    sys.exit(main())
