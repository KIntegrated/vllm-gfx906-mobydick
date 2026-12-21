# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Per-op inventory of a captured decode step (gfx906).

Records what a decode step actually *launches*, by counting ATen dispatches while the
CUDA graph is being captured: capture traces the step once per capture size, so an op's
call count during capture **is** its per-step launch count. Three tallies are reported:

* every dispatched op, with custom (``_rocm_C::``/``_C::``/``vllm::``) separated, so
  "what is still on rocBLAS/triton in the captured graph" is inspection, not guess;
* a **weight-byte-ranked GEMM histogram** (``M``/``K``/``N``): these ops re-read their
  weight every call, so ``calls x N x K x 2`` is what to rank them by;
* the **ATen population ranked by bytes moved**: for the elementwise/norm/dtype work,
  the analogue of the GEMM histogram.

Why this exists: on this stack the per-op cost of a real step is otherwise
unobservable. ``rocprofv3`` yields no records for Triton kernels and the torch profiler
is banned, which leaves isolated microbenches -- and those cannot see ops nobody thought
to bench. Use this to find *what to bench*: it reports launch counts and byte totals,
not times.

**Limitations, all of which bit during development:**

* It sees ATen-level dispatches. **Inductor-generated Triton kernels launch directly and
  never reach the dispatcher**, so under a compiled config the counts *undercount* real
  work and are not comparable with an uncompiled run. An op called from Python (a custom
  op such as ``vllm.rocm_unquantized_gemm``) *is* comparable across modes.
* Counts cover *all* traces in the scope (every capture size, both graph modes, and
  every rank that logs). The exit summary prints how many ran; identify a trace's batch
  size by its ``moe_forward`` count, then divide for per-step figures.
* Byte totals are a cost *proxy*: rank by them, then measure.

Env knobs:

``VLLM_GFX906_OP_INVENTORY=1``
    enable (anything else is a no-op)
``VLLM_GFX906_OP_INVENTORY_TOP=N``
    rows per section (default 40)
``VLLM_GFX906_OP_INVENTORY_SECTIONS=ops,gemm,aten``
    which sections to log (default all)
``VLLM_GFX906_OP_INVENTORY_SHAPE_OPS=a,b``
    extra op names to record per-arg shapes for, for models whose attention or
    are not in the default set

Documented in ``.agents/skills/gfx906-op-inventory/SKILL.md``.
"""

import atexit
import collections
import os
from contextlib import contextmanager

from torch.utils._python_dispatch import TorchDispatchMode

GEMM_OP = "vllm.rocm_unquantized_gemm.default"

# Ops whose per-arg shapes are worth recording alongside their counts. The first three
# are generic; the GDP attention is this fork's Mistral-5 mixer, added because it is the
# largest per-layer custom op there. Extend with VLLM_GFX906_OP_INVENTORY_SHAPE_OPS.
_DEFAULT_SHAPE_OPS = (
    GEMM_OP,
    "vllm.moe_forward.default",
    "vllm.all_reduce.default",
    "vllm.mistral5_amd_gdp_attention.default",
)


def _enabled() -> bool:
    return os.environ.get("VLLM_GFX906_OP_INVENTORY", "0") == "1"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _shape_ops() -> frozenset[str]:
    extra = os.environ.get("VLLM_GFX906_OP_INVENTORY_SHAPE_OPS", "")
    return frozenset(_DEFAULT_SHAPE_OPS) | {s for s in extra.split(",") if s}


def _sections() -> set[str]:
    raw = os.environ.get("VLLM_GFX906_OP_INVENTORY_SECTIONS", "ops,gemm,aten")
    return {s.strip() for s in raw.split(",") if s.strip()}


class OpInventory(TorchDispatchMode):
    """Counts dispatches; records shapes for the configured ops and ATen byte totals."""

    def __init__(self) -> None:
        self.counts: collections.Counter[str] = collections.Counter()
        self.shapes: collections.Counter[tuple] = collections.Counter()
        # (op, shape) -> [count, numel, itemsize], so elementwise cost can be ranked in
        # bytes rather than assumed from call count.
        self.aten: dict[tuple, list] = {}
        self._shape_ops = _shape_ops()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        self.counts[name] += 1
        if name in self._shape_ops:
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
    """Shape key: (M, K, N) for the GEMM, otherwise the per-arg shapes."""
    try:
        if name == GEMM_OP:
            x, weight = args[0], args[1]
            return (x.numel() // x.shape[-1], weight.shape[1], weight.shape[0])
        return tuple(tuple(t.shape) for t in args if hasattr(t, "shape"))
    except Exception:
        return None


_TRACES: list[tuple[int, str, int, int]] = []


def _summarize() -> None:
    if not _TRACES:
        return
    from vllm.logger import init_logger

    logger = init_logger(__name__)
    logger.info("GFX906-OPINV %d trace(s) captured in this process", len(_TRACES))
    for idx, label, total, moe in _TRACES:
        logger.info(
            "GFX906-OPINV   #%d %s: %d dispatches, moe_forward=%d (batch fingerprint)",
            idx,
            label,
            total,
            moe,
        )


@contextmanager
def op_inventory_scope(label: str):
    """Tally dispatches inside this block; log the report on exit."""
    if not _enabled():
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
        top = _env_int("VLLM_GFX906_OP_INVENTORY_TOP", 40)
        sections = _sections()
        _TRACES.append(
            (
                len(_TRACES),
                label,
                sum(counts.values()),
                counts.get("vllm.moe_forward.default", -1),
            )
        )

        custom = sum(
            c for k, c in counts.items() if k.startswith(("_rocm_", "_C::", "vllm::"))
        )
        logger.info(
            "GFX906-OPINV %s trace #%d: %d dispatches (%d custom), %d distinct ops",
            label,
            len(_TRACES) - 1,
            sum(counts.values()),
            custom,
            len(counts),
        )
        if "ops" in sections:
            for name, c in counts.most_common(top):
                logger.info("GFX906-OPINV %s %7d  %s", label, c, name)

        # Weight-bound GEMMs, ranked by the bytes they re-read every call.
        if "gemm" in sections:
            rows = []
            for (name, sig), c in inv.shapes.items():
                if name == GEMM_OP:
                    m, k, n = sig
                    rows.append((c * n * k * 2, c, m, k, n))
            rows.sort(reverse=True)
            logger.info(
                "GFX906-OPINV %s GEMM: %d shapes, %.0f MiB of weights per trace",
                label,
                len(rows),
                sum(r[0] for r in rows) / 2**20,
            )
            for total, c, m, k, n in rows[:top]:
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
                if name != GEMM_OP:
                    logger.info(
                        "GFX906-OPINV %s  %6d calls  %s %s", label, c, name, sig
                    )

        # ATen population, ranked by bytes moved: the elementwise analogue of the GEMM
        # histogram, i.e. cost-proportional for ops that touch no weight.
        if "aten" in sections:
            aten = sorted(
                inv.aten.items(),
                key=lambda kv: kv[1][0] * kv[1][1] * kv[1][2],
                reverse=True,
            )
            logger.info(
                "GFX906-OPINV %s ATen: %d (op, shape), %.0f MiB moved per trace",
                label,
                len(aten),
                sum(r[0] * r[1] * r[2] for _, r in aten) / 2**20,
            )
            for (name, shape), (c, numel, esz) in aten[:top]:
                logger.info(
                    "GFX906-OPINV %s  %6d calls  %-28s %-20s %8.1f MiB/trace",
                    label,
                    c,
                    name,
                    str(shape),
                    c * numel * esz / 2**20,
                )


if _enabled():
    atexit.register(_summarize)


def capture_with_inventory(manager, *args, **kwargs):
    """Forward to ``manager.capture`` under the inventory scope.

    A thin forwarder so the call site in the model runner stays one line and needs no
    reindenting, mirroring how ``gfx906_step_timer.region`` is used there.
    """
    with op_inventory_scope("decoder-capture"):
        return manager.capture(*args, **kwargs)
