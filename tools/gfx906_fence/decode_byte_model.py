#!/usr/bin/env python3
"""Where the decode step's BYTES come from, per module, as a function of rows per step.

Why this exists instead of another window: the step is 67.67 ms at 3 rows and 91.30 ms at 5 rows, and two
explanations were on the table. They imply different code. This file settles the byte half of it from the
checkpoint itself -- no boot, no profiler, nothing to go wrong at runtime.

The correction that motivated it
--------------------------------
The standing floor ("2.81 GiB/rank/token, 4.0 ms, so we are 10x off") charged every token with the WHOLE
routed-expert pool divided by TP. That is wrong by ~k: a token touches `num_experts_per_tok` experts per
MoE layer, not `n_routed_experts`. Recomputed here from tensor headers rather than from memory.

Rows are the interesting part
-----------------------------
A speculative-verify step runs `rows = 1 + num_speculative_tokens` tokens together, and each row routes to
its OWN experts. So a step does NOT read 8 experts per layer; it reads the *union* over rows. With N
experts and k chosen per token, the expected union under independent routing is

    E(r) = N * (1 - (1 - k/N)**r)

at N=288, k=8 that is E(1)=8, E(3)~23.5, E(5)~37.9 -- amortisation across rows is weak because the expert
pool is huge. Real routing correlates between adjacent verify positions, which REDUCES the union, so
`E(r)` is an upper bound on distinct experts and the bytes below are an upper bound. The floor is the
r=1 value scaled by "no sharing at all" vs "perfect sharing"; both are printed.

Usage: decode_byte_model.py [--model DIR] [--rows 1 3 5] [--bw-gbps 751] [--tp 8]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
from collections import defaultdict

DT = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
      "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "I64_": 8}


def header_of(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n).decode("utf-8"))


def classify(name: str) -> str:
    n = name.lower()
    if "experts." in n and "shared" not in n:
        return "routed_expert"
    if "shared_expert" in n or "shared_mlp" in n:
        return "shared_expert"
    if "e_score_correction" in n or "gate.w" in n or "router" in n or ".gate." in n:
        return "router"
    if "indexer" in n or "index_proj" in n or "index_" in n:
        return "indexer"
    if re.search(r"\b(hc|mhc|hyper)_", n) or "mhc" in n or "_hc_" in n or "hc_" in n:
        return "mhc"
    if "mtp." in n or "mtp_" in n or "nextn" in n:
        return "mtp"
    if "embed" in n or "lm_head" in n:
        return "embed_or_head"
    if "self_attn" in n or "q_a_proj" in n or "kv_a" in n or "q_b_proj" in n or "kv_b" in n \
       or "o_proj" in n or "q_proj" in n or "k_proj" in n or "v_proj" in n or "input_attn" in n:
        return "attention"
    if re.search(r"mlp\.(gate|up|down)_proj", n):
        return "dense_mlp"
    if "norm" in n:
        return "norm"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("GFX906_MODEL", "/llm/vllm/GLM-5.3-Flash-W4A16-MTP"))
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--bw-gbps", type=float, default=751.0,
                    help="measured unidirectional copy rate on this box (751 GB/s)")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--topk", type=int, default=2048, help="index_topk: keys the sparse path reads")
    ap.add_argument("--layers-attribute", type=int, default=1)
    args = ap.parse_args()

    shards = sorted(glob.glob(os.path.join(args.model, "*.safetensors")))
    if not shards:
        print(f"FAIL: no safetensors under {args.model}")
        return 1

    tens = {}
    for sh in shards:
        for k, v in header_of(sh).items():
            if k == "__metadata__":
                continue
            prod = 1
            for d in v["shape"]:
                prod *= d
            tens[k] = (prod * DT.get(v["dtype"], 2), v["shape"], v["dtype"])

    cfg = {}
    cpath = os.path.join(args.model, "config.json")
    if os.path.exists(cpath):
        cfg = json.load(open(cpath))
    N = cfg.get("n_routed_experts", 288)
    K = cfg.get("num_experts_per_tok", 8)
    L = cfg.get("num_hidden_layers", 45)
    dense_first = cfg.get("first_k_dense_replace", 3)
    moe_layers = max(L - dense_first, 0)

    mod = defaultdict(float)
    for name, (nb, _sh, _dt) in tens.items():
        mod[classify(name)] += nb
    total = sum(mod.values())

    # Per-layer, per-module bytes: divide by the layer count that actually holds that module.
    per_layer = {
        "routed_expert": mod["routed_expert"] / max(moe_layers, 1),
        "shared_expert": mod["shared_expert"] / max(moe_layers, 1),
        "router": mod["router"] / max(moe_layers, 1),
        "attention": mod["attention"] / L,
        "indexer": mod["indexer"] / L,
        "mhc": mod["mhc"] / L,
        "dense_mlp": mod["dense_mlp"] / max(dense_first, 1),
        "norm": mod["norm"] / L,
    }
    # One expert's weights (the unit that a row can force to be read).
    n_expert_instances = len({re.match(r"^(.*?)\.experts\.(\d+)\.", k).group(0)
                              for k in tens if ".experts." in k and "shared" not in k
                              and re.match(r"^(.*?)\.experts\.(\d+)\.", k)}) or (moe_layers * N)
    expert_bytes = mod["routed_expert"] / n_expert_instances

    GiB = 2**30
    print(f"model={args.model}")
    print(f"tensors={len(tens)}  total={total / GiB:.1f} GiB  layers={L} (dense {dense_first}, MoE {moe_layers})")
    print(f"experts: N={N} k={K}  expert instances={n_expert_instances}  "
          f"per-expert={expert_bytes / 2**20:.2f} MiB  per MoE layer pool={per_layer['routed_expert'] / 2**20:.0f} MiB")
    print("\nmodule totals and per-layer bytes (all ranks, before TP division):")
    for m in ("routed_expert", "attention", "shared_expert", "indexer", "mhc", "dense_mlp",
              "router", "norm", "embed_or_head", "mtp", "other"):
        if mod.get(m):
            pl = per_layer.get(m)
            print(f"  {m:14s} {mod[m] / GiB:8.2f} GiB" +
                  (f"   per layer {pl / 2**20:8.2f} MiB" if pl else ""))

    # Per-step weight bytes as a function of rows: the expert union is the only row-dependent term.
    fixed_w = (per_layer["attention"] + per_layer["indexer"] + per_layer["mhc"] +
               per_layer["shared_expert"] + per_layer["router"] + per_layer["norm"]) * L + \
              per_layer["dense_mlp"] * dense_first
    fixed_w += mod.get("embed_or_head", 0.0) * 0  # lm_head reads weights once per step, added below
    lm = mod.get("embed_or_head", 0.0)

    kv_bytes_row = args.topk * (cfg.get("kv_lora_rank", 512) + 64) * 2 * L   # sparse path reads topk keys
    idx_bytes_row = args.topk * 128 * 2 * L                                   # indexer scans keys (fp16 est)

    print(f"\nrow-independent per step: weights {(fixed_w + lm) / 2**20:.0f} MiB (all ranks) / "
          f"{(fixed_w + lm) / args.tp / 2**20:.0f} MiB per rank")
    print(f"per row: KV read {kv_bytes_row / 2**20:.0f} MiB, index scan {idx_bytes_row / 2**20:.0f} MiB "
          f"(all ranks; sparse path reads index_topk={args.topk} keys, NOT the whole context)")

    print(f"\nper-rank bytes and floor at {args.bw_gbps:.0f} GB/s over TP={args.tp} "
          f"(expert union E(r)=N(1-(1-k/N)^r), an UPPER bound on distinct experts):")
    print(f"  {'rows':>4} {'E(r) experts/layer':>18} {'expert GiB/rank':>16} "
          f"{'other GiB/rank':>15} {'total GiB/rank':>15} {'floor ms':>9} {'floor ms/token':>14}")
    for r in args.rows:
        E = N * (1.0 - (1.0 - K / N) ** r)
        exp_b = per_layer["routed_expert"] * moe_layers * (E / N)
        other = fixed_w + lm + r * (kv_bytes_row + idx_bytes_row)
        tot = (exp_b + other) / args.tp
        floor_ms = tot / (args.bw_gbps * 1e9) * 1000.0
        print(f"  {r:>4} {E:>18.1f} {exp_b / args.tp / GiB:>16.3f} {other / args.tp / GiB:>15.3f} "
              f"{tot / GiB:>15.3f} {floor_ms:>9.2f} {floor_ms / r:>14.2f}")

    if len(args.rows) >= 2 and 3 in args.rows and 5 in args.rows:
        def tot_of(r):
            E = N * (1.0 - (1.0 - K / N) ** r)
            exp_b = per_layer["routed_expert"] * moe_layers * (E / N)
            other = fixed_w + lm + r * (kv_bytes_row + idx_bytes_row)
            return (exp_b + other) / args.tp
        d_bytes = tot_of(5) - tot_of(3)
        print(f"\nmarginal 3->5 rows: {d_bytes / 2 / 2**20:.0f} MiB per additional row per rank")
        for meas in (11.82,):
            print(f"  observed marginal {meas:.2f} ms/row  => implied bandwidth "
                  f"{d_bytes / 2 / (meas / 1000.0) / 1e9:.0f} GB/s "
                  f"({100.0 * (d_bytes / 2 / (meas / 1000.0) / 1e9) / args.bw_gbps:.0f}% of the "
                  f"{args.bw_gbps:.0f} GB/s measured copy rate)")
            print(f"  if the step were running AT {args.bw_gbps:.0f} GB/s the marginal row would cost "
                  f"{d_bytes / 2 / (args.bw_gbps * 1e9) * 1000.0:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
