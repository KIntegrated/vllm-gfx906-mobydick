# SPDX-License-Identifier: Apache-2.0
"""Opt-in JSONL instrumentation for PP/scheduler skew analysis.

Enable with VLLM_GFX906_SKEW_LOG_DIR=<dir> (and optional VLLM_GFX906_SKEW_TAG).
Disabled: all helpers return immediately. Never raises into the engine.
"""
from __future__ import annotations

import json
import os
import time

_LOG_DIR = os.environ.get("VLLM_GFX906_SKEW_LOG_DIR", "")
_TAG = os.environ.get("VLLM_GFX906_SKEW_TAG", "run")
_HANDLES: dict[str, object] = {}


def enabled() -> bool:
    return bool(_LOG_DIR)


def _write(key: str, obj: dict) -> None:
    if not _LOG_DIR:
        return
    try:
        h = _HANDLES.get(key)
        if h is None:
            os.makedirs(_LOG_DIR, exist_ok=True)
            h = open(os.path.join(_LOG_DIR, key + ".jsonl"), "a", buffering=1)
            _HANDLES[key] = h
        h.write(json.dumps(obj, separators=(",", ":")) + "\n")
    except Exception:
        pass


def sched_key() -> str:
    return f"{_TAG}_sched_{os.getpid()}"


def worker_key(pp: int, tp: int) -> str:
    return f"{_TAG}_worker_pp{pp}_tp{tp}_{os.getpid()}"


def log_sched(**fields) -> None:
    if not _LOG_DIR:
        return
    fields["ts"] = time.time()
    _write(sched_key(), fields)


def log_worker(pp: int, tp: int, **fields) -> None:
    if not _LOG_DIR:
        return
    fields["ts"] = time.time()
    fields["pp"] = pp
    fields["tp"] = tp
    _write(worker_key(pp, tp), fields)
