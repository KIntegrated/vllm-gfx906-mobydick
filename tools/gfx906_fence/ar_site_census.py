#!/usr/bin/env python3
"""Collective (all-reduce) census for the GLM-5.3-Flash decode step -- offline, no boot.

Why this exists
===============
The decode cost bill prices `all-reduce bytes/compute` and `AR peer-wait (spin share)` as two lines,
and BOTH were multiplied by a collectives-per-step figure that had never been measured. The record
carried three numbers for it:

  * 90/step  -- "2 per layer x 45 layers", structural, assumed;
  * ~292/step -- `1,061,489 collectives per rank / steps`, which `docs/gfx906/glm53-flash.md`
    itself disqualifies two sentences before using it (the counter is cumulative over the whole
    process: capture replays and warm-up included);
  * ~4 collectives per graph at real dims -- measured by `capture_probe.py --layers 4`, which is
    ~1/layer and therefore disagreed with the structural count until you notice WHICH graphs those
    were: the 4-collective classes are drafter-sized, and the 293-node prefill class of that same
    4-layer probe contains **9 collectives**, i.e. ~2/layer, agreeing with the structural count.

At 47.5 us of measured peer-wait per collective, that factor-3 spread is 4.3 vs 13.9 ms per step --
comparable to the whole residue the external brief is about. So the count gets measured from the
code, once, repeatably, instead of being inherited by a bill line.

Method: count the collective call sites that the ACTIVE path actually reaches (conditions resolved
from the checkpoint config and the parallel config, not from hope), multiply by the layer counts in
the checkpoint config, and multiply by the number of model passes per engine step (target verify
plus one drafter pass per speculative token). It is static analysis: it counts REACHABLE sites, so
it is an upper bound on the number of collectives and it is exact so long as no site is data-
conditional. Both caveats are printed, not hidden.

Cross-check baked in: `--layers 4` implies N collectives for the probe model; the measured probe
figure (9 in the prefill class) is compared and the tool says AGREE or DISAGREE rather than letting
a future edit silently change the arithmetic that the bill is built on.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = os.environ.get("GFX906_MODEL", "/llm/vllm/GLM-5.3-Flash-W4A16-MTP")

# (label, file, regex for a site that issues one collective per forward, per-layer or per-model)
SITES = [
    # `attn_layer` / `kda_layer`, NOT `layer`: a decoder layer is one class OR the other
    # (45 = 11 deepseek_sparse_attention + 34 linear_attention here). Summing both sites over all
    # 45 layers counts 45 collectives that do not exist -- which is exactly what the first version
    # of this tool did, and the probe cross-check is what caught it (14 expected vs 9 measured).
    ("attention.o_proj", "vllm/models/glm5next/common/attention.py",
     r"self\.o_proj\s*=\s*RowParallelLinear\(", "attn_layer"),
    ("kda.o_proj", "vllm/models/glm5next/common/kda.py",
     r"self\.o_proj\s*=\s*RowParallelLinear\(", "kda_layer"),
    ("mlp.down_proj", "vllm/models/glm5next/common/model.py",
     r"self\.down_proj\s*=\s*RowParallelLinear\(", "dense_layer"),
    # The MoE's final reduce lives in the runner, and whether it fires is conditional: see
    # _maybe_reduce_shared_output / _maybe_reduce_routed_output_before_transform /
    # _maybe_reduce_final_output. Counted once per MoE layer, because with a non-SP, non-all2all
    # TP path the routed and shared outputs are summed and reduced together -- UNLESS a latent
    # output transform that does not commute with the TP sum forces an early reduce, which would
    # make it two. `latent_moe` below is what distinguishes them.
    ("moe.final_reduce", "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
     r"^\s+fused_output = tensor_model_parallel_all_reduce\(fused_output\)", "moe_layer"),
    ("moe.shared_reduce", "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
     r"^\s+shared_output = tensor_model_parallel_all_reduce\(shared_output\)", "moe_layer_cond"),
    # The MTP block's embedding reduce (vocab-parallel embeddings are reduced across TP).
    # One collective written as a ternary: `parallel_group.all_reduce(x) if group else
    # tensor_model_parallel_all_reduce(x)`. Matching the two names separately counts it twice, so
    # the pattern requires the ternary shape. If it ever becomes two sequential collectives the
    # pattern stops matching and the census FAILS rather than quietly undercounting.
    ("mtp.embedding_reduce", "vllm/model_executor/layers/vocab_parallel_embedding.py",
     r"self\.parallel_group\.all_reduce\(output_parallel\)\s*\n\s*if self\.parallel_group"
     r" is not None\s*\n\s*else tensor_model_parallel_all_reduce", "model"),
    # logits: a gather, not an all-reduce -- counted separately because the spin counter does not
    # see it and a bill that calls every collective an "all-reduce" overstates what it measured.
    ("logits.gather", "vllm/model_executor/layers/logits_processor.py",
     r"tensor_model_parallel_gather\(", "model"),
]

# Peer-wait per collective, measured in situ by the AR spin counter on 20261127-2109
# (35.9 us phase A + 11.6 us phase B). INHERITED: measured on an older mHC/AR configuration, and
# labelled as inherited wherever this tool prints it.
US_PER_COLLECTIVE = 47.5


def read_cfg(model_dir: str) -> dict:
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    return cfg.get("text_config", cfg)


def site_count(root: Path, rel: str, pattern: str, label: str) -> int:
    """Count a site, and refuse to report zero.

    A missing file is not zero sites, and a site that stops matching is a code change rather than a
    free step: returning 0 in either case shrinks the census toward whatever number the bill
    already assumed, which is the failure this tool exists to prevent. Both raise."""
    p = root / rel
    if not p.exists():
        raise FileNotFoundError(rel)
    n = len(re.findall(pattern, p.read_text(), flags=re.M))
    if n == 0:
        raise ValueError(f"collective site {label!r} no longer matches anything in {rel}: the code "
                         f"moved. Refusing to report a smaller count.")
    return n


def census(model_dir: str, spec_k: int, root: Path = REPO) -> dict:
    cfg = read_cfg(model_dir)
    layers = int(cfg["num_hidden_layers"])
    mtp_layers = int(cfg.get("num_nextn_predict_layers", 0))
    dense = int(cfg.get("first_k_dense_replace", 0))
    moe = layers - dense
    latent_moe = bool(cfg.get("moe_latent_size") or cfg.get("latent_moe_size"))
    layer_types = cfg.get("layer_types") or []
    if layer_types and len(layer_types) != layers:
        raise ValueError(f"layer_types has {len(layer_types)} entries but num_hidden_layers is "
                         f"{layers}; refusing to guess which layers reduce what")

    counts = {}
    for label, rel, pat, scope in SITES:
        counts[label] = {"sites": site_count(root, rel, pat, label), "scope": scope}

    # Per model pass, target:
    #   every layer reduces its attention/KDA output projection;
    #   dense layers reduce their MLP down projection, MoE layers their final reduce.
    # Class-aware: 11 sparse-attention layers reduce through attention.o_proj, the 34
    # linear-attention layers through kda.o_proj. A per-layer sum over BOTH sites invents
    # collectives; neither site alone undercounts them.
    attn = layer_types.count("deepseek_sparse_attention")
    kda = layer_types.count("linear_attention")
    if layer_types and attn + kda != layers:
        raise ValueError(f"layer_types classes cover {attn + kda} of {layers} layers")
    target = (counts["attention.o_proj"]["sites"] * attn
              + counts["kda.o_proj"]["sites"] * kda
              + counts["mlp.down_proj"]["sites"] * dense)
    if latent_moe:
        target += counts["moe.final_reduce"]["sites"] * moe * 2
    else:
        target += counts["moe.final_reduce"]["sites"] * moe
    # The shared-expert reduce only fires when the routed output was already reduced by something
    # else (combine kernel, or a non-commuting latent transform). In this configuration neither
    # holds, so it is a reachable-but-not-taken site: counted in the bracket, not in the point value.
    shared_if_taken = counts["moe.shared_reduce"]["sites"] * moe

    # Per drafter pass: the MTP block looks like `mtp_layers` ordinary layers, plus the embedding
    # reduce, which runs once per pass because the drafter re-embeds its own input.
    per_drafter = (counts["attention.o_proj"]["sites"]
                   + counts["mlp.down_proj"]["sites"]) * max(mtp_layers, 1)
    per_drafter += counts["mtp.embedding_reduce"]["sites"]
    drafter_passes = max(spec_k - 1, 0)      # k tokens verified = the sampled token + (k-1) drafts

    point = target + per_drafter * drafter_passes
    upper = point + shared_if_taken
    return {
        "model": model_dir,
        "config": {"layers": layers, "attn_layers": attn, "kda_layers": kda,
                   "dense_layers": dense, "moe_layers": moe,
                   "mtp_layers": mtp_layers, "spec_k": spec_k, "latent_moe": latent_moe},
        "sites": counts,
        "per_pass_target": target,
        "per_pass_drafter": per_drafter,
        "drafter_passes": drafter_passes,
        "collectives_per_step": point,
        "collectives_per_step_upper": upper,
        "peer_wait_ms_inherited": point * US_PER_COLLECTIVE / 1000.0,
        "peer_wait_ms_upper": upper * US_PER_COLLECTIVE / 1000.0,
        "us_per_collective": US_PER_COLLECTIVE,
        "caveats": [
            "static reachable-site count: an upper bound if a site is data-conditional",
            f"us_per_collective={US_PER_COLLECTIVE} is INHERITED from the 20261127-2109 spin run "
            "(older mHC/AR configuration), not measured at today's kernels",
            "the logits gather is a collective but NOT an all-reduce; the spin counter does not "
            "see it, so it is excluded from peer-wait arithmetic",
        ],
    }


def probe_agreement(model_dir: str, root: Path = REPO, probe_layers: int = 4,
                    probe_measured: int = 9) -> tuple[int, int, bool]:
    """What the 4-layer capture probe should have contained, vs what it did contain."""
    cfg_json = read_cfg(model_dir)
    layer_types = cfg_json.get("layer_types") or []
    c = census(model_dir, spec_k=1, root=root)
    cfg = c["config"]
    # The probe truncates the model to the FIRST `probe_layers` layers, so the classes it kept are
    # the first `probe_layers` entries of layer_types -- not a uniform sample. Getting that wrong
    # makes the cross-check disagree for a reason that has nothing to do with the census.
    head = layer_types[:probe_layers]
    attn = head.count("deepseek_sparse_attention")
    kda = head.count("linear_attention")
    dense = min(cfg["dense_layers"], probe_layers)
    moe = probe_layers - dense
    expect = (c["sites"]["attention.o_proj"]["sites"] * attn
              + c["sites"]["kda.o_proj"]["sites"] * kda
              + c["sites"]["mlp.down_proj"]["sites"] * dense
              + c["sites"]["moe.final_reduce"]["sites"] * moe
              + c["sites"]["mtp.embedding_reduce"]["sites"])
    return expect, probe_measured, abs(expect - probe_measured) <= 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--spec-k", type=int, default=3,
                    help="verify width M (tokens per step incl. the sampled one); k=2 drafts -> 3")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    try:
        c = census(a.model, spec_k=a.spec_k)
        expect, measured, ok = probe_agreement(a.model)
    except FileNotFoundError as exc:
        print(f"CENSUS FAILED: source file not found: {exc}\n"
              "A missing file is NOT zero collective sites -- the bill would silently inherit the "
              "old number. Fix the path or the pattern before trusting any output.", file=sys.stderr)
        return 2
    c["probe_check"] = {"expected_for_probe_layers": expect, "measured_in_probe": measured,
                        "agree": ok}
    if a.json:
        print(json.dumps(c, indent=2))
        return 0
    print(f"model {c['model']}  layers={c['config']['layers']} "
          f"(attn {c['config']['attn_layers']} + kda {c['config']['kda_layers']}) "
          f"dense={c['config']['dense_layers']} moe={c['config']['moe_layers']} "
          f"mtp={c['config']['mtp_layers']} spec_k={c['config']['spec_k']}")
    print("\ncollective sites (reachable, per scope):")
    for label, v in c["sites"].items():
        print(f"  {label:<22} {v['sites']:>2}  [{v['scope']}]")
    print(f"\n  target pass           {c['per_pass_target']:>4} collectives")
    print(f"  drafter pass x{c['drafter_passes']}      {c['per_pass_drafter']:>4} collectives")
    print(f"  PER STEP            {c['collectives_per_step']:>4} "
          f"(upper bound {c['collectives_per_step_upper']})")
    print(f"\n  peer-wait at the INHERITED {c['us_per_collective']} us/collective: "
          f"{c['peer_wait_ms_inherited']:.2f} ms/step "
          f"(upper {c['peer_wait_ms_upper']:.2f} ms)")
    print(f"\nprobe cross-check: a {4}-layer pass should hold {expect} collectives; "
          f"capture_probe measured {measured} -> {'AGREE' if ok else 'DISAGREE'}")
    print("\ncaveats:")
    for note in c["caveats"]:
        print(f"  - {note}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
