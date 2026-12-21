# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Temporary instrumentation: count dispatches during CUDA-graph capture.

A decode step is traced once per capture size, so an op's call count during capture IS
its per-step launch count. This matters because the per-op inventory of a real step is
otherwise unobservable on this stack: rocprofv3 yields no records for Triton kernels and
the torch profiler is unusable here, which leaves isolated microbenches -- and those
cannot see ops nobody thought to bench.

The tally also separates custom (``_rocm_C::``/``_C::``) dispatches from ATen ones, so
"is anything still on rocBLAS/triton in the captured graph" is answered by inspection.

Enabled by VLLM_GFX906_OP_INVENTORY=1; a no-op otherwise.
"""

import collections
import os
from contextlib import contextmanager

from torch.utils._python_dispatch import TorchDispatchMode


class OpInventory(TorchDispatchMode):
    def __init__(self) -> None:
        self.counts: collections.Counter[str] = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[str(func)] += 1
        return func(*args, **(kwargs or {}))


@contextmanager
def op_inventory_scope(label: str):
    if os.environ.get("VLLM_GFX906_OP_INVENTORY", "0") != "1":
        yield
        return
    from vllm.logger import init_logger

    logger = init_logger(__name__)
    inv = OpInventory()
    try:
        with inv:
            yield
    finally:
        counts = inv.counts
        custom = sum(
            c
            for k, c in counts.items()
            if k.startswith(("_rocm_C::", "_C::", "vllm::"))
        )
        logger.info(
            "GFX906-OPINV %s: %d dispatches (%d custom), %d distinct ops",
            label,
            sum(counts.values()),
            custom,
            len(counts),
        )
        for name, c in counts.most_common(80):
            logger.info("GFX906-OPINV %s %7d  %s", label, c, name)


def capture_with_inventory(manager, *args, **kwargs):
    """Forward to manager.capture under the inventory scope, so the call site
    stays a single-line change and nothing needs reindenting."""
    with op_inventory_scope("decoder-capture"):
        return manager.capture(*args, **kwargs)
