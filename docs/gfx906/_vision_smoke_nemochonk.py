# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
#
# Vision smoke test for the NemoChonk 256k boot (2026-12-23): one text-only
# control request, then one image request — the image request is the
# re-verification gate for the EncoderCache.update_encoder_inputs rename
# (commit 07ef02eac0; the pre-fix engine died with AttributeError:
# 'EncoderCache' object has no attribute 'update_encoder_input_updates').
#
# Run against a live server: .venv/bin/python docs/gfx906/_vision_smoke_nemochonk.py
# Env: VISION_SMOKE_PORT (default 8320), VISION_SMOKE_IMAGE (default the
# gemma4 test PNG in /local/tmp), VISION_SMOKE_MODEL (default nemochonk).

import base64
import json
import os
import time

import requests

PORT = os.environ.get("VISION_SMOKE_PORT", "8320")
MODEL = os.environ.get("VISION_SMOKE_MODEL", "nemochonk")
IMAGE = os.environ.get("VISION_SMOKE_IMAGE", "/local/tmp/gemma4_vision_test.png")
BASE = f"http://127.0.0.1:{PORT}/v1/chat/completions"


def img_b64(p):
    return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()


def ask(name, content, max_tokens=64):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    t0 = time.time()
    r = requests.post(BASE, json=payload, timeout=900)
    dt = time.time() - t0
    print(f"===== {name}  http={r.status_code}  wall={dt:.1f}s")
    if r.status_code != 200:
        print(r.text[:1500])
        return False
    j = r.json()
    print("usage:", json.dumps(j.get("usage")))
    print("content:", repr(j["choices"][0]["message"].get("content"))[:600])
    return True


ok = ask("text-only control", "What is the capital of France? One word.")
ok &= ask(
    "vision image request",
    [
        {"type": "text", "text": "Describe this image in one short line."},
        {"type": "image_url", "image_url": {"url": img_b64(IMAGE)}},
    ],
)
print("VISION SMOKE:", "PASS" if ok else "FAIL")
