#!/usr/bin/env python3
"""Price the UNBILLED node population by name composition, not by one average node cost.

The bill has ~3,000 nodes per step that no row prices -- casts, fills, pow/mean/rsqrt, residual adds. The
question they have to answer is how many milliseconds those are, because that decides how much of the 12.85 ms
in-span residue is left for the "billed kernels are slower in situ" hypothesis.

Two measured inputs, both offline, no boot:

  1. COUNTS per kernel name, per layer-pass, from a capture probe run on a ONE-layer model of a chosen layer
     class (`tools/gfx906_fence/run_class_probe.sh kda_moe`). One layer, so the count per graph IS the count per
     layer: the divisor comes from mHC pairs (2 per layer) and is cross-checked by the KDA and MoE markers.
     A mixed multi-layer graph cannot do this -- a captured graph's node list is not in execution order (all
     8 `_mix_sink` nodes precede all 3 KDA nodes in the real-hidden 4-layer graph), so it cannot be cut into
     layers.
  2. MICROPRICE per kernel name, from `bench_unbilled_node_cost.py` at served shapes (rows=3, hidden 4096).

A node name with no bench counterpart is priced at the measured elementwise median and COUNTED in the
`fallback` share printed at the end -- the estimate never silently borrows a price it did not measure.
Kernels that a §5 row already prices (gemm, attention, mhc, moe, kda, all-reduce) are excluded, so nothing is
priced twice.

Usage:
  python tools/gfx906_fence/unbilled_bill.py --trace-dir capture_probe/cls_kda_moe/traces \
      --config capture_probe/cls_kda_moe/tiny/config.json --layers-target 45
"""
from __future__ import annotations

import argparse
import os
import collections
import importlib.util
import re
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]      # this file lives in tools/gfx906_fence/
BENCH = REPO / "benchmarks" / "kernels" / "gfx906" / "bench_unbilled_node_cost.py"
TOOL = REPO / "tools" / "gfx906_fence" / "symbolize_trace.py"

# name fragment -> bench op that prices it. Ordered: first match wins, so put specific before general.
PRICE_BY = [
    ("float16tofloat32_copy", "cast_up"),
    ("float16_copy", "cast_down"),
    ("float32_copy", "cast_down"),
    ("FillFunctor", "fill"),
    ("pow_tensor_scalar", "pow2"),
    ("MeanOps", "mean_row"),
    ("rsqrt_kernel", "rsqrt_small"),
    ("CUDAFunctorOnSelf_add", "add_f16"),
    ("CUDAFunctor_add", "add_f16"),
    ("launch_clamp_scalar", "clamp"),
    ("sigmoid_kernel", "sigmoid_hc"),
    ("MulFunctor", "mul_scalar"),
]
# Already priced by a §5 row, or not a kernel we may touch: never add these to the unbilled bill.
BILLED = ("gemm", "Cijk", "cublas", "triton_matmul", "attention", "mla", "gqa", "mqa_logits", "concat_and_cache",
          "moe", "topk", "sort", "act_and_mul", "sinkhorn", "_mix_sink", "_layer_in", "_pre_mixes",
          "fused_recurrent", "causal_conv1d", "nccl", "rccl", "all_reduce", "memcpy", "Memset",
          "indexer", "qsa")


def load_symbolizer():
    spec = importlib.util.spec_from_file_location("symbolize_trace", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bench_prices(py: str) -> tuple[dict[str, float], float]:
    """{op: us/node (chained)}, plus the median over real (non-empty) ops used as the named fallback."""
    r = subprocess.run([py, str(BENCH), "--iters", "25", "--warm-seconds", "4", "--max-seconds", "400"],
                       capture_output=True, text=True, timeout=1800)
    out = r.stdout + r.stderr
    prices: dict[str, float] = {}
    for ln in out.splitlines():
        m = re.match(r"^\s{2}(\S+)\s+\d+(/\d+)?\s+([\d.]+|nan)\s+([\d.]+|nan)", ln)
        if m and m.group(4) != "nan":
            per = float(m.group(4))
            prices[m.group(1)] = per
    if "empty" not in prices:
        raise SystemExit("the bench did not print its empty-node floor; refusing to price nodes without it:\n"
                         + out[-800:])
    real = [v for k, v in prices.items() if k != "empty"]
    fill = statistics.mean([prices[k] for k in ("fill_f16", "fill_f32", "fill_i64") if k in prices]
                           or [prices["empty"]])
    prices["fill"] = fill
    med = statistics.median(real) if real else float("nan")
    return prices, med


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", default=str(Path(os.environ.get("GFX906_PROBE_DIR", str(Path.cwd() / "capture_probe"))) / "cls_kda_moe" / "traces"))
    ap.add_argument("--config", default=str(Path(os.environ.get("GFX906_PROBE_DIR", str(Path.cwd() / "capture_probe"))) / "cls_kda_moe" / "tiny" / "config.json"))
    ap.add_argument("--phase", default="target_capture",
                    help="which capture phase to read the layer from (target_capture or spec_decode)")
    ap.add_argument("--layers-target", type=int, default=45, help="layers in the served target model")
    ap.add_argument("--drafter-passes", type=int, default=2, help="MTP draft passes per step (k=2 -> 2)")
    ap.add_argument("--ar-per-step", type=int, default=96, help="collectives per step, launched OUTSIDE the "
                    "captured graphs (the real-hidden run shows no AR node inside any target graph)")
    ap.add_argument("--subtract-trace", default="",
                    help="a SECOND trace dir whose graphs are this one's plus one extra layer of another "
                         "class. Kernel NAMES are additive across layers, so per-name counts of the second "
                         "graph minus the first give the extra layer's population without segmenting "
                         "anything. Graphs pair by capture order (the bucket sequence is stable across "
                         "probe runs -- the drafter's 12 graphs came out identical in every probe dir).")
    ap.add_argument("--subtract-config", default="")
    ap.add_argument("--inherit-share", type=float, default=75.0,
                    help="the unbilled share inherited for classes with no one-layer graph (measured 75%% on "
                         "KDA+MoE, 84%% on the drafter). Subtraction replaces this assumption with a count.")
    ap.add_argument("--python", default=str(REPO / ".venv" / "bin" / "python"))
    args = ap.parse_args()

    st = load_symbolizer()

    # Read the traces FIRST. The bench costs ~40 s of GPU time and this tool's most likely failure is being
    # aimed at a trace that cannot answer it, so that case must be discovered before anything is warmed.
    libs: dict = {}
    symt: dict = {}
    graphs: list = []
    for f in sorted(Path(args.trace_dir).glob("trace_*.txt")):
        l, _k, gs, _m, s = st.parse_trace(f.read_text(errors="replace"))
        libs.update(l)
        symt.update(s)
        graphs += gs
    cfg = st.model_shape(args.config)
    tables: dict = {}

    def name_of(key: str) -> str:
        if key.startswith("module:"):
            return symt.get(key[7:], key)
        m = re.match(r"lib:([^+]+)\+0x([0-9a-f]+)$", key)
        if not m:
            return key
        return st.resolve(libs, m.group(1), int(m.group(2), 16), tables)[0] or key

    single: list = []
    skipped_multi = 0
    for g in graphs:
        if g.get("phase", "?") != args.phase:
            continue
        lp, _mk, _nt = st.layer_passes(g["nodes"], lambda nm: st.resolve_name(nm, {}, symt), cfg)
        if lp == 1:
            single.append(g)
        else:
            skipped_multi += 1
    if not single:
        print(f"  NOT MEASURED: no single-layer {args.phase} graph in {args.trace_dir} "
              f"({skipped_multi} graph(s) of that phase were skipped as multi-layer or unattributable).")
        print("  A mixed multi-layer graph cannot be averaged into a per-layer rate: a captured graph's node "
              f"list is not in execution order, so per-CLASS counts need a one-layer model of that class "
              f"(tools/gfx906_fence/run_class_probe.sh kda_moe). No bench run was spent to find this out.")
        return 2

    def collect(trace_dir: str, cfg_path: str, expect: int = 1):
        """Per-graph name-counters for `args.phase`, paired by capture order, plus their node totals.

        `expect` is how many layer-passes the graphs in this directory must cover. Subtraction needs a
        MATCHED pair -- a 1-layer graph and a 2-layer graph of the same class -- and requiring lp == 1 on
        both sides (which this did) refuses the mode's own use case, because the larger graph of the pair
        is never the 1-layer one.
        """
        lb: dict = {}
        sy: dict = {}
        gs: list = []
        for f in sorted(Path(trace_dir).glob("trace_*.txt")):
            l, _k, g, _m, s = st.parse_trace(f.read_text(errors="replace"))
            lb.update(l)
            sy.update(s)
            gs += g
        cg = st.model_shape(cfg_path) if cfg_path else {}

        def nmo(key: str) -> str:
            if key.startswith("module:"):
                return sy.get(key[7:], key)
            m = re.match(r"lib:([^+]+)\+0x([0-9a-f]+)$", key)
            if not m:
                return key
            return st.resolve(lb, m.group(1), int(m.group(2), 16), tables)[0] or key

        out = []
        for g in gs:
            if g.get("phase", "?") != args.phase:
                continue
            lp, _mk, _nt = st.layer_passes(g["nodes"], lambda nm: st.resolve_name(nm, {}, sy), cg)
            if lp != expect:
                continue
            c: collections.Counter = collections.Counter()
            for cnt, key in g["nodes"]:
                c[nmo(key)] += cnt
            out.append((lp, c))
        return out

    def price_of(counter: collections.Counter, prices: dict, med: float):
        """(unbilled nodes, all nodes, weighted us, named nodes, worst per-name detail)."""
        un = tot = usum = named = 0.0
        rows = []
        for nm, cnt in counter.items():
            if any(b.lower() in nm.lower() for b in BILLED):
                continue
            op = next((o for frag, o in PRICE_BY if frag in nm), None)
            us = prices.get(op) if op else None
            if us is None:
                us = med
            else:
                named += cnt
            un += cnt
            usum += cnt * us
            rows.append((cnt, nm, op or "median(fallback)", us))
            tot += cnt
        return un, tot, usum, named, rows

    if args.subtract_trace:
        base = collect(args.trace_dir, args.config, 1)
        over = collect(args.subtract_trace, args.subtract_config or args.config, 2)
        if not base or not over:
            print("  NOT MEASURED: subtraction needs a matched pair -- a 1-layer graph in the first dir "
                  f"({len(base)} found) and a 2-layer graph of the SAME class in the second "
                  f"({len(over)} found). Subtracting an MLA layer's graph from a KDA layer's graph, or "
                  "comparing graphs of different capture buckets, measures nothing.")
            return 2
        if len(base) != len(over):
            print(f"  NOT MEASURED: cannot pair captures -- {len(base)} graphs in the base, "
                  f"{len(over)} in the subtrahend. Pairing by index across different capture counts is "
                  f"exactly the silent bucket mismatch this guard exists to stop.")
            return 2
        prices, med = bench_prices(args.python)
        print("=== per-name subtraction: the extra layer's population, no segmentation needed ===")
        print(f"  base {args.trace_dir}\n  over {args.subtract_trace}")
        deltas = []
        all_neg = []
        for (i, (_lp, b)), (_lp2, o) in zip(list(enumerate(base)), over):
            d = collections.Counter(o)
            for k, v in b.items():
                d[k] -= v
            neg = {k: v for k, v in d.items() if v < 0}
            # Bucket mismatch shows up as NEGATIVE per-name counts: the same layer costs 85 in one graph and
            # 87 in another, so a name can appear more often in the base than in the larger graph. The NET is
            # robust to that; a per-name row is not, so negatives are reported, not quietly clipped.
            all_neg += [(i, k, v) for k, v in neg.items()]
            deltas.append(d)
        net = collections.Counter()
        for d in deltas:
            net += d
        for k in list(net):
            net[k] /= len(deltas)
        un, tot, usum, named, rows = price_of(net, prices, med)
        nneg = len(all_neg)
        worst = min((v for _i, _k, v in all_neg), default=0)
        print(f"\n  paired graphs: {len(deltas)}; net extra layer = {sum(net.values()):.1f} nodes, "
              f"of which {un:.1f} unbilled ({100.0 * un / max(1.0, sum(net.values())):.0f}%)")
        print(f"  no-negative-diff guard: {nneg} negative per-name entries across all pairs, worst {worst} "
              f"(negative counts are bucket mismatch, NOT a kernel that runs backwards)")
        if nneg:
            print("    " + "; ".join(f"{k.split('<')[0][:30]}{v:+d}" for _i, k, v in all_neg[:6]))
            print("    -> trust the NET and the weighted price; do NOT quote a per-name row whose own value "
                  "came from a name listed above.")
        print(f"  composition-weighted: {usum / 1000.0:.3f} ms for the extra layer "
              f"({usum / max(1.0, un):.3f} us per unbilled node), {named:.0f}/{un:.0f} named by a measured op")
        print("  top names in the extra layer:")
        for cnt, nm, op, us in sorted(rows, key=lambda r: -r[0])[:10]:
            print(f"    {re.sub('<.*', '', nm)[:52]:52s} {cnt:6.1f} {op:>16s} {us:7.3f}")
        inherit = sum(net.values()) * (args.inherit_share / 100.0)
        print(f"\n  inherited share was {args.inherit_share:.0f}% -> {inherit:.1f} nodes/layer; measured is "
              f"{un:.1f} ({100.0 * un / max(1.0, sum(net.values())):.0f}%). Over {args.layers_target} layers of "
              f"this class that is {(un - inherit) * args.layers_target * (usum / max(1.0, un)) / 1000.0:+.2f} ms "
              f"on the step -- which is the number the inheritance assumption was worth.")
        return 0

    prices, med = bench_prices(args.python)
    print("=== unbilled node bill, priced by name composition ===")
    print(f"  bench prices (us/node, chained): " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(prices.items())))
    print(f"  fallback for unnamed elementwise nodes: the measured median {med:.3f} us")

    per_layer: collections.Counter = collections.Counter()
    n_graphs = len(single)
    for g in single:
        for c, key in g["nodes"]:
            per_layer[name_of(key)] += c
    for k in list(per_layer):
        per_layer[k] /= n_graphs

    unbilled: dict[str, tuple[float, str, float]] = {}
    fallback_nodes = 0.0
    total_nodes = 0.0
    for nm, cnt in per_layer.items():
        low = nm
        if any(b.lower() in low.lower() for b in BILLED):
            continue
        op = next((o for frag, o in PRICE_BY if frag in nm), None)
        us = prices.get(op) if op else None
        if us is None:
            us = med
            fallback_nodes += cnt
        unbilled[nm] = (cnt, op or "median(fallback)", us)
        total_nodes += cnt

    print(f"\n  {args.phase}: {n_graphs} one-layer graphs; per layer-pass the unbilled population is "
          f"{total_nodes:.1f} nodes of {sum(per_layer.values()):.0f} total "
          f"({100.0 * total_nodes / max(1, sum(per_layer.values())):.0f}% of nodes, 0% of the bill)")
    print(f"  {'kernel (truncated)':52s} {'/layer':>7s} {'priced as':>16s} {'us/node':>8s}")
    for nm, (cnt, op, us) in sorted(unbilled.items(), key=lambda kv: -kv[1][0])[:14]:
        print(f"  {re.sub('<.*', '', nm)[:52]:52s} {cnt:7.1f} {op:>16s} {us:8.3f}")

    per_layer_us = sum(c * us for c, _op, us in unbilled.values())
    named = total_nodes - fallback_nodes
    print(f"\n  composition-weighted price: {per_layer_us / 1000.0:.3f} ms per layer-pass "
          f"({per_layer_us / max(1.0, total_nodes):.3f} us per unbilled node)")
    print(f"  named by a measured bench op: {named:.0f}/{total_nodes:.0f} nodes "
          f"({100.0 * named / max(1.0, total_nodes):.0f}%); the rest ride the median")

    # Project to the served step. Only the class this trace measured is exact; the other layer classes are
    # bounded, and that is printed rather than hidden.
    for label, mult in (("target layers", args.layers_target), ):
        step = per_layer_us / 1000.0 * mult
        print(f"\n  if every target layer cost this much: {step:.2f} ms/step over {mult} layers")
        print(f"    residue 12.85 ms would leave {12.85 - step:.2f} ms unexplained "
              f"({(12.85 - step) / mult * 1000:.0f} us per layer-pass for the in-situ question)")
    lo = per_layer_us / 1000.0 * (args.layers_target * 0.69)      # KDA+MoE share, measured class
    hi = per_layer_us / 1000.0 * args.layers_target
    print(f"  honest interval: {lo:.2f}-{hi:.2f} ms/step. The low end charges the measured class only "
          f"(31 of {args.layers_target} layers are KDA+MoE) and gives the other 14 layers nothing; the high "
          f"end charges all 45 at the MoE-layer rate, which over-bills the 3 dense-MLP layers.")
    print(f"  plus the drafter: {args.drafter_passes} passes at its own rate (run --phase spec_decode to "
          f"measure it, do not reuse the target's), and {args.ar_per_step} collectives whose kernels are NOT "
          f"graph nodes (no AR node appears inside any captured target graph), so they are not double counted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
