#!/usr/bin/env python3
"""Run a script with the Triton address->name map active, writing into the hip_trace file.

The implementation lives in ``vllm/gfx906_triton_map.py`` (it has to -- a TP8 worker must install
it before it loads any kernel, whether the worker was forked or spawned). This file is only the
offline entry point for single-process benches and probes::

    GFX906_HIP_TRACE_FILE=~/tr/%p.txt VLLM_GFX906_TRITON_MAP=1 \\
      python tools/gfx906_fence/triton_symbol_map.py benchmarks/kernels/gfx906/bench_...py

It loads the module by path rather than via ``import vllm``: pulling in the package costs ~12 s
of torch/vllm import on this box for no benefit here, and a runner that is slow gets skipped.
"""
from __future__ import annotations

import importlib.util
import os
import runpy
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_MOD = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "vllm", "gfx906_triton_map.py")


def _load():
    spec = importlib.util.spec_from_file_location("gfx906_triton_map", _MOD)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load { _MOD }")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: triton_symbol_map.py SCRIPT [args...]")
    script = sys.argv[1]
    mod = _load()
    if not mod.bootstrap():
        # Say it out loud. A run that produced no symbol map yields an inventory of bare
        # addresses, which reads like "the graph is full of anonymous kernels" instead of
        # "the instrumentation did not start".
        print("[triton-symbol-map] NOT installed -- inventory will be unnamed", flush=True)
    # Drop this wrapper's argv so the target's argparse sees only its own arguments.
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
