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

_GEMM = "vllm.rocm_unquantized_gemm.default"
_SHAPE_OPS = frozenset(
    {
        _GEMM,
        "vllm.moe_forward.default",
        "vllm.all_reduce.default",
        "vllm.mistral5_amd_gdp_attention.default",
    }
)


class OpInventory(TorchDispatchMode):
    def __init__(self) -> None:
        self.counts: collections.Counter[str] = collections.Counter()
        self.shapes: collections.Counter[tuple] = collections.Counter()
        # (op, shape) -> [count, numel, itemsize]; lets elementwise cost be
        # ranked in bytes rather than assumed.
        self.aten: dict[tuple, list] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        self.counts[name] += 1
        if name in _SHAPE_OPS:
            sig = _shape_sig(name, args)
            if sig is not None:
                self.shapes[(name, sig)] += 1
        elif name.startswith("aten."):
            t = next((a for a in args if hasattr(a, "shape") and a.numel()), None)
            if t is not None:
                key = (name, tuple(t.shape))
                rec = self.aten.setdefault(key, [0, t.numel(), t.element_size()])
                rec[0] += 1
        return func(*args, **(kwargs or {}))


def _shape_sig(name: str, args) -> tuple | None:
    """Shape key for an interesting op: (M, K, N) for the GEMM, per-arg shapes else."""
    try:
        if name == _GEMM:
            x, weight = args[0], args[1]
            return (x.numel() // x.shape[-1], weight.shape[1], weight.shape[0])
        return tuple(tuple(t.shape) for t in args if hasattr(t, "shape"))
    except Exception:
        return None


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

        # Weight-bound GEMMs: rank shapes by total weight bytes per captured trace,
        # which is the cost driver (every one of them re-reads its weight).
        rows = []
        for (name, sig), c in inv.shapes.items():
            if name == _GEMM:
                m, k, n = sig
                rows.append((c * n * k * 2, c, m, k, n))
        rows.sort(reverse=True)
        logger.info(
            "GFX906-OPINV %s GEMM: %d distinct shapes, %.0f MiB of weights per trace",
            label,
            len(rows),
            sum(r[0] for r in rows) / 2**20,
        )
        for total, c, m, k, n in rows[:30]:
            logger.info(
                "GFX906-OPINV %s  %6d calls  M=%-3d K=%-6d N=%-6d  %8.1f MiB/trace",
                label,
                c,
                m,
                k,
                n,
                total / 2**20,
            )
        for (name, sig), c in inv.shapes.most_common():
            if name != _GEMM:
                logger.info("GFX906-OPINV %s  %6d calls  %s %s", label, c, name, sig)

        # ATen population ranked by bytes moved per trace -- the elementwise cost.
        aten = sorted(
            inv.aten.items(),
            key=lambda kv: kv[1][0] * kv[1][1] * kv[1][2],
            reverse=True,
        )
        logger.info(
            "GFX906-OPINV %s ATen: %d distinct (op, shape), %.0f MiB moved per trace",
            label,
            len(aten),
            sum(r[0] * r[1] * r[2] for _, r in aten) / 2**20,
        )
        for (name, shape), (c, numel, esz) in aten[:35]:
            logger.info(
                "GFX906-OPINV %s  %6d calls  %-28s %-20s %8.1f MiB/trace",
                label,
                c,
                name,
                str(shape),
                c * numel * esz / 2**20,
            )


def capture_with_inventory(manager, *args, **kwargs):
    """Forward to manager.capture under the inventory scope, so the call site
    stays a single-line change and nothing needs reindenting."""
    with op_inventory_scope("decoder-capture"):
        return manager.capture(*args, **kwargs)
