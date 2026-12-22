#!/usr/bin/env python3
"""Join a hip_trace graph inventory with the Triton symbol map into a readable bill of materials.

The shim enumerates a captured graph and prints, per distinct kernel, `# kernel <count> <name>`,
where <name> is a demangled host symbol when `dladdr` can find one and `module:0x...` when the
kernel is a module load (every Triton kernel, and every aiter/composable-kernel .hsaco). The
Python side (`triton_symbol_map.py`) appends `# sym func=0x... name=...` records for the handles
Triton loaded. This script puts them back together.

It exists because the two halves are useless separately, and because a join that lives only in a
shell heredoc in someone's transcript becomes a different join every time it is retyped -- which
is how "6 of 9 kernels anonymous" ends up read as "the graph is mostly unnamed torch work".

Read this output as a BILL OF MATERIALS, not as a cost. Node counts say what the step is built
from; they say nothing about how long anything takes. Per-kernel time still needs either the
profiler (unavailable on this GPU -- see docs/gfx906/glm53-flash.md) or offline pricing of the
named kernels at real shapes. A count masquerading as a percentage is the specific way this tool
could mislead.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from collections import Counter, defaultdict

SYM_RE = re.compile(r"func=(0x[0-9a-f]+)(?:\s+mod=(0x[0-9a-f]+))?(?:\s+name=(\S+))?")



_nm_cache: dict[str, list[tuple[int, int, str]]] = {}


def _lib_syms(path: str) -> list[tuple[int, int, str]]:
    """(start, size, demangled name) for a shared library, via nm. Cached per library.

    dladdr refuses to return hidden/local symbols, so an address inside a .so can be anonymous
    in-process and perfectly nameable out-of-process. nm sees both; --defined-only keeps
    undefined imports from producing a "match" for everything at address 0.
    """
    if path in _nm_cache:
        return _nm_cache[path]
    import subprocess
    out: list[tuple[int, int, str]] = []
    for args in (["nm", "-C", "--defined-only", "-S", path],
                 ["nm", "-C", "--defined-only", path]):
        try:
            r = subprocess.run(args, capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode != 0 and not r.stdout:
            continue
        for ln in r.stdout.splitlines():
            f = ln.split(None, 3)
            if len(f) < 3 or f[0] == path or f[-1] in ("U", "w"):
                continue
            try:
                if len(f) >= 4:
                    a = int(f[0], 16); sz = int(f[1], 16); nm2 = f[3]
                else:
                    a = int(f[0], 16); sz = 0; nm2 = f[2]
            except ValueError:
                continue
            if f[2] if len(f) >= 4 else None:
                pass
            out.append((a, sz, nm2.strip()))
        if out:
            break
    out.sort()
    _nm_cache[path] = out
    return out


def resolve_offset(libname: str, off: int, libmap: dict[str, str]) -> str | None:
    path = libmap.get(libname)
    if not path or not os.path.exists(path):
        return None
    syms = _lib_syms(path)
    if not syms:
        return None
    best = None
    for a, sz, nm2 in syms:
        if a <= off and (sz == 0 or off < a + sz):
            if best is None or a > best[0]:
                best = (a, nm2)
    return f"{best[1]}" if best else None


def _add(dst: Counter, key, n: int) -> None:
    dst[key] += n


def phase_table(graphs) -> None:
    """Per capture phase: how many graphs, and which all-reduce they replay.

    A graph is not free to choose at replay time -- this table IS the all-reduce policy for each
    phase, frozen at capture. `unmarked` means the run predates the marks or the mark never fired;
    it is printed rather than hidden so an old trace is never read as a phase.
    """
    import collections as _c
    agg = _c.defaultdict(lambda: dict(n=0, nodes=0, pull=0, rccl=0, none=0, sizes=set()))
    for g in graphs:
        ph = g.get("phase", "unmarked")
        k = g["kernels"]
        a = agg[ph]
        a["n"] += 1
        a["nodes"] += sum(k.values())
        a["sizes"].add(sum(k.values()))
        has_pull = any("cross_device_reduce" in n for n in k)
        has_rccl = any("nccl" in n.lower() for n in k)
        if has_pull:
            a["pull"] += 1
        if has_rccl:
            a["rccl"] += 1
        if not has_pull and not has_rccl:
            a["none"] += 1
    print("\n# per capture phase (the all-reduce shown is what the graph REPLAYS, chosen at capture)")
    print(f"{'phase':18} {'graphs':>6} {'nodes':>7} {'w/ pull':>8} {'w/ RCCL':>8} {'no AR':>6}  kernel_nodes/graph")
    for ph in sorted(agg, key=lambda x: -agg[x]["n"]):
        a = agg[ph]
        sizes = ",".join(str(x) for x in sorted(a["sizes"])[:6])
        print(f"{ph:18} {a['n']:6d} {a['nodes']:7d} {a['pull']:8d} {a['rccl']:8d} {a['none']:6d}  {sizes}")


def parse(paths):
    """Return (graphs, kernels_by_graph, syms, symmap_headers)."""
    graphs = []                      # list of dicts, one per '# graph' record seen
    libmap: dict[str, str] = {}
    syms: dict[str, str] = {}
    sym_headers = []
    cur = None
    pending = None                   # (count, name) awaiting the graph it belongs to
    # Which capture phase we are inside, per trace file. The all-reduce algorithm is chosen by
    # Python on the CAPTURE path and frozen into the graph, so "which graphs use the pull two-shot"
    # is only answerable if a graph knows whether it is target decode, drafter decode or prefill.
    # The shim cannot say this; vllm's Python side marks it (gfx906_triton_map.mark).
    phase = "unmarked"
    for path in paths:
        try:
            fh = open(path, errors="replace")
        except OSError as exc:
            print(f"skip {path}: {exc}", file=sys.stderr)
            continue
        with fh:
            for ln in fh:
                if not ln.startswith("# "):
                    continue
                p = ln.split()
                if len(p) >= 2 and p[1] == "mark":
                    for tok in p[2:]:
                        if tok.startswith("phase="):
                            phase = tok.split("=", 1)[1]
                elif len(p) >= 2 and p[1] == "graph":
                    d = dict(x.split("=", 1) for x in p[2:] if "=" in x)
                    d["file"] = os.path.basename(path)
                    d["phase"] = phase
                    d["kernels"] = Counter()
                    graphs.append(d)
                    cur = d
                elif len(p) >= 3 and p[1] == "kernel":
                    try:
                        cnt = int(p[2])
                    except ValueError:
                        continue
                    nm = " ".join(p[3:])
                    pending = (cnt, nm)
                    if cur is not None:
                        _add(cur["kernels"], nm, cnt)
                elif len(p) >= 2 and p[1] == "sym":
                    m = SYM_RE.search(ln)
                    if m and m.group(3):
                        syms[m.group(1)] = m.group(3)
                elif len(p) >= 3 and p[1] == "libmap":
                    libmap[p[2]] = " ".join(p[3:])
                elif len(p) >= 2 and p[1] == "symmap":
                    sym_headers.append((os.path.basename(path), ln.strip()))
    return graphs, syms, sym_headers, libmap


def resolve(name: str, syms, libmap=None) -> tuple[str, bool]:
    if name.startswith("lib:"):
        head, _, hexoff = name[4:].rpartition("+0x")
        if libmap is not None and hexoff:
            try:
                r = resolve_offset(head, int(hexoff, 16), libmap)
            except ValueError:
                r = None
            if r:
                return (f"{r}  [{head}]", True)
        return (name, False)
    if name.startswith("module:"):
        addr = name[len("module:"):]
        return (syms.get(addr, f"{addr} (unresolved)"), addr in syms)
    return (name, True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="*", help="hip_trace files; globs are expanded")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--aggregate", action="store_true",
                    help="one merged bill of materials instead of one section per graph. A "
                         "TP8 boot with several capture sizes produces hundreds of graphs; 256 "
                         "sections is not a report, and a report nobody reads is a measurement "
                         "nobody made.")
    ap.add_argument("--resolve-only", action="store_true",
                    help="print unresolved addresses even when nothing resolved")
    a = ap.parse_args()
    paths: list[str] = []
    for t in a.traces:
        paths.extend(sorted(glob.glob(t)) if any(c in t for c in "*?[") else [t])
    if not paths:
        print("no trace files given", file=sys.stderr)
        return 2
    graphs, syms, headers, libmap = parse(paths)
    phase_table(graphs)   # always: this is the question the inventory exists to answer
    print(f"traces={len(paths)} graphs={len(graphs)} symbols={len(syms)} "
          f"symmap_writes={len(headers)}")
    if not graphs:
        print("NO GRAPH INVENTORY in these traces. Either the run never captured (check "
              "VLLM_GFX906_SPARSE_CG / enforce_eager) or GFX906_HIP_TRACE_GRAPHS was not set. "
              "Absence of graphs here is a real result, not a missing file.", file=sys.stderr)
        return 1
    if not syms:
        print("NO SYMBOL MAP: every module kernel will read as an address. Load "
              "triton_symbol_map.bootstrap() in the process that captures.", file=sys.stderr)
    tot_nodes = sum(int(g.get("kernel_nodes", 0)) for g in graphs)
    print(f"total kernel nodes across graphs: {tot_nodes}")
    if a.aggregate:
        merged: Counter = Counter()
        unres: Counter = Counter()
        ranks: Counter = Counter()
        for g in graphs:
            ranks[g["file"]] += 1
            for nm, cnt in g["kernels"].items():
                r, ok = resolve(nm, syms, libmap)
                _add(merged if ok else unres, r, cnt)
        import collections
        per_rank = collections.Counter({f: int(g.get("kernel_nodes", 0)) for f, g in
                                        zip((g["file"] for g in graphs), graphs)})
        print(f"\nAGGREGATE over {len(graphs)} graph(s) in {len(ranks)} rank file(s); "
              f"nodes/rank median={sorted(per_rank.values())[len(per_rank)//2] if per_rank else 0}")
        print(f"unresolved nodes: {sum(unres.values())} in {len(unres)} addrs")
        print("(counts are NODES summed over all captured graphs -- NOT time, and NOT a "
              "per-step figure unless every graph counted is one step)\n"
              f"{'nodes':>8}  kernel")
        for nm, cnt in merged.most_common(a.top):
            print(f"{cnt:>8}  {nm[:104]}")
        return 0
    for i, g in enumerate(graphs):
        kn = int(g.get("kernel_nodes", 0))
        print(f"\n[graph {i}] file={g['file']} nodes={g.get('nodes')} kernel_nodes={kn} "
              f"distinct={g.get('distinct_kernels')} via={g.get('via')}")
        named = Counter()
        unresolved = Counter()
        for nm, cnt in g["kernels"].items():
            r, ok = resolve(nm, syms, libmap)
            _add(named if ok else unresolved, r, cnt)
        shown = 0
        for nm, cnt in named.most_common(a.top):
            print(f"   x{cnt:<5} {nm[:110]}")
            shown += 1
        if unresolved:
            u = sum(unresolved.values())
            print(f"   -- unresolved module addrs: {u} node(s) in {len(unresolved)} addrs --")
            if a.resolve_only or not named:
                for nm, cnt in unresolved.most_common(12):
                    print(f"   x{cnt:<5} {nm[:110]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
