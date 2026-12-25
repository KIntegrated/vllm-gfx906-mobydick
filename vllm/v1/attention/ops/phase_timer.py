# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Env-gated CUDA-event phase timer for prefill/decode attribution diagnostics.

Enabled with VLLM_GFX906_PHASE_TIMER=1 (default off, no steady-state cost).
Records CUDA events around named phases and logs mean ms per call every
FLUSH events (VLLM_GFX906_PHASE_TIMER_FLUSH, default 400). No-ops during
CUDA-graph capture. Eager-only diagnostic: use with --enforce-eager so the
Python phase markers execute per call, and keep the timer OFF in compiled
boots — with it enabled, dynamo cannot trace
torch.cuda.is_current_stream_capturing() inside fullgraph capture and the
boot fails (seen 2026-12-25).
"""
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_FLUSH = int(os.environ.get("VLLM_GFX906_PHASE_TIMER_FLUSH", "400"))


class PhaseTimer:
    def __init__(self) -> None:
        self.enabled = os.environ.get("VLLM_GFX906_PHASE_TIMER", "0") == "1"
        self.pending: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self.counts: dict[str, int] = {}

    def begin(self):
        if not self.enabled or torch.cuda.is_current_stream_capturing():
            return None
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def end(self, tag: str, begin) -> None:
        if begin is None:
            return
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.pending.append((tag, begin, e))
        self.counts[tag] = self.counts.get(tag, 0) + 1
        if len(self.pending) >= _FLUSH:
            self.flush()

    def flush(self) -> None:
        torch.accelerator.synchronize()
        sums: dict[str, float] = {}
        for tag, a, b in self.pending:
            sums[tag] = sums.get(tag, 0.0) + a.elapsed_time(b)
        parts = " ".join(
            f"{tag}={sums[tag] / self.counts[tag]:.2f}ms(x{self.counts[tag]})"
            for tag in sorted(sums)
        )
        logger.info("gfx906 phase-timer: %s", parts)
        self.pending.clear()
        self.counts.clear()


PHASES = PhaseTimer()