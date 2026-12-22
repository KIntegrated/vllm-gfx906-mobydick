#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bring-up harness: a tiny GLM-5.3-Flash (`glm5_next`) config for gfx906 dev.

The real checkpoint is 177.7 GiB W4A16 and needs all 8 MI50s at TP=8, so every
dtype/kernel landmine on the GLM-5.3-Flash path costs a ~4 minute 8-GPU boot to
find. This writes a `config.json` that keeps the **architecture identical**
(mHC hyperconnection, the KDA/DSA layer mix, the MLA geometry, the kpool
indexer, the 288-way MoE shrunk to a few experts, dense prefix layers) and
shrinks only the dimensions, so the model builds and runs on ONE MI50 in fp16
-- the same dtype the real model is forced to here (gfx906 has no BF16).

Weights come from `--load-format dummy` (random init): this is an
**execution harness, not a quality gate**. It answers "does the fp16 path
execute", not "is the output right".

Proven with this harness on gfx906 (fp16, one MI50, dummy weights): mHC, KDA,
W4A16 compressed-tensors MoE + dense MLPs, MLA (dense mode), and the MTP draft
with num_speculative_tokens=2 -- boot plus a 200-OK /v1/completions.

Build + run (the flags below are what those runs used):

    python tools/gfx906_fence/glm53_tiny_model.py /tmp/glm53-tiny \
        --real-mla-dims --quant --mtp

    HIP_VISIBLE_DEVICES=0 VLLM_GLM5NEXT_DENSE_MLA=1 \
    .venv/bin/vllm serve /tmp/glm53-tiny \
        --load-format dummy --tensor-parallel-size 1 --dtype float16 \
        --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
        --max-model-len 512 --max-num-batched-tokens 128 --max-num-seqs 2 \
        --gpu-memory-utilization 0.18 --no-enable-prefix-caching --enforce-eager

    curl http://127.0.0.1:8100/v1/completions -d '{"model":"/tmp/glm53-tiny",
        "prompt":"The capital of France is","max_tokens":8,"temperature":0}'

`VLLM_GLM5NEXT_DENSE_MLA=1` is required: gfx906 has no sparse-MLA backend (see
models/glm5next/common/attention.py::_dense_mla_requested).

Keep the layer-type mix (KDA first, DSA/MLA after) and the dense/sparse MLP mix
when shrinking: those select the KDA kernels, the MLA backend and the MoE path.
Shrink *counts*, never head dimensions -- the MLA prefill backend validates the
exact (qk_nope, qk_rope, v) triple, which is why `--real-mla-dims` exists.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# Architecture-bearing fields deliberately NOT touched; everything else in the
# real text_config is inherited as-is so unknown keys stay valid.
SHRINK = {
    "num_hidden_layers": 4,  # last two = DSA/MLA, first two = KDA
    "hidden_size": 256,
    "intermediate_size": 512,
    "moe_intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "linear_num_heads": 2,
    "linear_head_dim": 128,
    "index_n_heads": 4,
    "index_topk": 64,
    "index_kpool": 4,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "n_shared_experts": 1,
    "first_k_dense_replace": 2,
    "num_nextn_predict_layers": 0,  # no MTP head unless --mtp
    "max_position_embeddings": 8192,
}

# Head/reduction dimensions: shrunk by default for speed, but only
# --real-mla-dims keeps the values that the MLA/indexer kernels validate.
MLA_DIMS = (
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "kv_lora_rank",
    "q_lora_rank",
    "index_head_dim",
    "indexer_rope_interleave",
    "rope_parameters",
)

# Per-layer schedules are truncated to num_hidden_layers, not scaled.
PER_LAYER = ("layer_types", "mlp_layer_types", "indexer_types")

TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--real", type=Path,
                    default=Path("/llm/vllm/GLM-5.3-Flash-W4A16-MTP"))
    ap.add_argument("--real-mla-dims", action="store_true",
                    help="keep the real head/MLA dimensions (needed for the "
                         "MLA prefill backend to accept the config)")
    ap.add_argument("--quant", action="store_true",
                    help="keep the real compressed-tensors W4A16 config so the "
                         "gfx906 WNA16 GEMM paths are exercised")
    ap.add_argument("--layers", type=int, default=None,
                    help="override SHRINK's num_hidden_layers. 4 layers answers 'what is in a "
                         "layer'; 12-45 answers 'what is a step'. Costs VRAM linearly.")
    ap.add_argument("--experts", type=int, default=None,
                    help="override n_routed_experts. This is the field that makes the real "
                         "checkpoint 177.7 GiB: 288 experts x 45 layers. Cutting experts while "
                         "keeping every other dimension real is how you afford many layers here.")
    ap.add_argument("--real-hidden", action="store_true",
                    help="keep the REAL hidden_size / intermediate_size / moe_intermediate_size. "
                         "Without this the tiny model runs at hidden=256, so every GEMM shape is "
                         "fiction and the kernel TIMES cannot be compared against offline prices "
                         "at 4096 -- only the kernel IDENTITY and per-kernel launch latency can. "
                         "Say which mode a number came from.")
    ap.add_argument("--index-topk", type=int, default=None,
                    help="override index_topk (the DSA sparse-attention fan-out)")
    ap.add_argument("--mtp", action="store_true",
                    help="expose the MTP draft head (adds model_type/arch "
                         "normalization that SpeculativeConfig keys on)")
    args = ap.parse_args()

    real_cfg = json.loads((args.real / "config.json").read_text())
    real_text = real_cfg["text_config"]
    text = dict(real_text)

    # SHRINK is the default profile; the flags above override it. Copy rather than mutate: this
    # module-level dict is shared by the PER_LAYER truncation below, and writing to it made the
    # truncation length depend on whether a previous run had passed --layers.
    shrink = dict(SHRINK)
    if args.layers:
        shrink["num_hidden_layers"] = args.layers
    if args.experts:
        shrink["n_routed_experts"] = args.experts
    if args.index_topk:
        shrink["index_topk"] = args.index_topk
    if args.real_hidden:
        # Dropping the key leaves the checkpoint's own value in place, which is what "real" means
        # here -- it is not a shrink, it is the absence of one.
        for key in ("hidden_size", "intermediate_size", "moe_intermediate_size"):
            shrink.pop(key, None)
    for key, value in shrink.items():
        if key not in text:
            print(f"  note: {key} not in the real text_config, using default")
        text[key] = value
    if args.real_mla_dims:
        for key in MLA_DIMS:
            if key in real_text:
                text[key] = real_text[key]
    # quantization_config lives at the TOP level of the real config, not inside text_config, so the
    # old `text.pop(...)` was a no-op and --quant silently produced an UNQUANTIZED model. Every
    # graph inventory taken with it inventoried plain fp16 GEMMs instead of the compressed-tensors
    # W4A16 kernels the checkpoint actually serves -- a bill of materials for a model we do not run,
    # from a run that printed "quantization_config kept". Copy it where it actually goes, and
    # assert the fact rather than the flag.
    real_q = real_cfg.get("quantization_config") or real_text.get("quantization_config")
    text.pop("quantization_config", None)
    if args.quant:
        if not real_q:
            raise SystemExit("--quant requested but the real config carries no "
                             "quantization_config; refusing to generate an unquantized model "
                             "that would then be read as W4A16")
        text["quantization_config"] = real_q

    for key, value in shrink.items():
        if key not in text:
            print(f"  note: {key} not in the real text_config, using default")
        text[key] = value
    if args.real_mla_dims:
        for key in MLA_DIMS:
            if key in real_text:
                text[key] = real_text[key]
    if args.mtp:
        text["num_nextn_predict_layers"] = real_text.get(
            "num_nextn_predict_layers", 1)
    for key in PER_LAYER:
        if isinstance(text.get(key), list):
            # Truncate to the CONFIGURED layer count (text, not SHRINK) so a --layers override
            # keeps the real per-layer type schedule aligned with the model it describes. At
            # --layers 45 this is a no-op and the true KDA/MLA/MoE interleaving survives.
            text[key] = text[key][: int(text["num_hidden_layers"])]

    # Text-only: the ViT tower and the mm wrapper are not what is under test,
    # and the wrapper needs its own (unquantized) vision config.
    cfg = text
    cfg["architectures"] = ["Glm5NextForCausalLM"]
    cfg.pop("vision_config", None)
    if args.mtp:
        # SpeculativeConfig.hf_config_override only rewrites the draft when the
        # checkpoint's model_type is the wrapper's ("glm5_next"); the flattened
        # text config says "glm5_next_text" and MTP then fails to resolve with
        # "Unsupported speculative method: 'mtp'". The real checkpoint is the
        # wrapper, so mimic it here.
        cfg["model_type"] = "glm5_next"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    for name in TOKENIZER_FILES:
        src = args.real / name
        if src.exists():
            shutil.copy2(src, args.out_dir / name)

    print(f"wrote {args.out_dir}/config.json")
    for key in (*SHRINK, *MLA_DIMS, *PER_LAYER):
        real_val = real_text.get(key)
        if isinstance(real_val, list):
            real_val = f"{real_val[:4]}...({len(real_val)})"
        print(f"  {key:28} {real_val} -> {cfg.get(key)}")
    print(f"  {'hidden_size':28} "
          f"{text.get('hidden_size')}{'  (REAL)' if args.real_hidden else '  (shrunk)'}")
    print(f"  {'n_routed_experts':28} {text.get('n_routed_experts')} of "
          f"{real_text.get('n_routed_experts')}  layers={text.get('num_hidden_layers')} of "
          f"{real_text.get('num_hidden_layers')}")
    # Print WHAT IS IN THE FILE, not what was asked for. The previous line printed
    # `'kept' if args.quant` and was true of the command line while the file on disk had no
    # quantization_config at all.
    got_q = text.get("quantization_config") or {}
    print(f"  {'quantization_config':28} "
          f"{'PRESENT quant_method=' + str(got_q.get('quant_method')) if got_q else 'ABSENT'}"
          f"{'  (requested, absent -> BUG)' if args.quant and not got_q else ''}")
    if args.quant and not got_q:
        raise SystemExit("refusing to write a config that claims --quant but has no "
                         "quantization_config")
    return 0


if __name__ == "__main__":
    sys.exit(main())
