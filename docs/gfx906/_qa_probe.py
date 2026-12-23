#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
#
# QA probe + seam-firing check for ablation boots. Usage:
#   _qa_probe.py [port] [model]
# Production: expect 4/4 semantically (the "7" probe answers "Seven" -- a
# string-match artifact, not a regression). Ablated boot: degenerate
# output (repeated tokens, garbage) = seams VERIFIED firing; coherent
# output = seams did NOT fire (cache-inert arm -- clear the compile cache).
"""QA probes against our fork server (port 8320): short factual answers.
Usage: qa_probe.py [port]"""
import json
import sys
import urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "8320"
BASE = f"http://localhost:{PORT}"

PROBES = [
    ("What is 2+2? Answer in one word.", "4"),
    ("What is the capital of France? Answer in one word.", "Paris"),
    ("What color is the sky? Answer in one word.", "blue"),
    ("How many days are in a week? Answer in one word.", "7"),
]

def chat(prompt, max_tokens=96):
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps({
            "model": "nemochonk",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"].strip()

ok = 0
for prompt, expect in PROBES:
    try:
        ans = chat(prompt)
        good = expect.lower() in ans.lower()
        ok += good
        print(f"  [{'OK' if good else 'BAD'}] expect={expect!r} got={ans!r}")
    except Exception as e:
        print(f"  [ERR] {prompt!r}: {type(e).__name__}: {str(e)[:120]}")
print(f"QA: {ok}/{len(PROBES)} correct")
