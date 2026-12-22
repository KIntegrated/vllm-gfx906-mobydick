#!/usr/bin/env bash
# Per-class node counts by SUBTRACTION, for classes a single-layer model cannot express.
#
# Why: a 1-layer model whose only layer is sparse-attention does not boot -- EngineCore dies with
# `AssertionError: no mamba layers in the model` (the MTP/gdn path wants at least one linear-attention layer).
# So MLA+MoE cannot be captured alone. But kernel nodes are additive across layers, so a 2-layer graph holding
# [KDA+MoE, MLA+MoE] gives the MLA class as (total - 86), with 86 measured independently from the one-layer
# KDA+MoE model. Same trick for KDA+dense.
#
# Each run prints the per-graph census; the arithmetic happens in the summary line at the end.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
GEN=$HERE/glm53_tiny_model.py
PY=$REPO/.venv/bin/python
MODEL=${GFX906_MODEL:-/llm/vllm/GLM-5.3-Flash-W4A16-MTP}
PROBE_ROOT=${GFX906_PROBE_DIR:-$PWD/capture_probe}
source "$REPO/tools/gfx906_debian/env.sh"

SPEC=${1:-kda_dense+kda_moe}                     # classes joined by '+', one layer each
IFS='+' read -r -a CLS <<< "$SPEC"
LT=""; MLP=""
for c in "${CLS[@]}"; do
  case "$c" in
    kda_dense) LT="$LT linear_attention";              MLP="$MLP dense"  ;;
    kda_moe)   LT="$LT linear_attention";              MLP="$MLP sparse" ;;
    mla_moe)   LT="$LT deepseek_sparse_attention";     MLP="$MLP sparse" ;;
    mla_dense) LT="$LT deepseek_sparse_attention";     MLP="$MLP dense"  ;;
    *) echo "unknown class $c (kda_dense|kda_moe|mla_moe|mla_dense)"; exit 2 ;;
  esac
done
NAME=$(echo "$SPEC" | tr '+' '_')
OUT=$PROBE_ROOT/cmb_$NAME
rm -rf "$OUT"; mkdir -p "$OUT/tiny"
$PY "$GEN" "$OUT/tiny" --real "$MODEL" --real-mla-dims --quant --mtp \
   --layers ${#CLS[@]} --experts 8 --real-hidden > "$OUT/gen.log" 2>&1 || { echo gen failed; exit 1; }

$PY - "$OUT/tiny/config.json" "$LT" "$MLP" <<'PY'
import json, sys
path, lt, mlp = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
c = json.load(open(path))
c["num_hidden_layers"] = len(lt)
c["layer_types"] = lt
c["mlp_layer_types"] = mlp
c["first_k_dense_replace"] = sum(1 for m in mlp if m == "dense")
json.dump(c, open(path, "w"), indent=1)
print("combo:", list(zip(lt, mlp)))
PY

$PY "$REPO/tools/gfx906_fence/capture_probe.py" --real-hidden --tp 1 --layers ${#CLS[@]} --experts 8 \
   --gpu-blocks 256 --gmu 0.10 --min-free-ram-gib 12 --min-free-gib 3 --requests 1 \
   --deadline 900 --min-nodes 4 --out "$OUT" > "$OUT/probe.log" 2>&1
echo "=== $NAME: probe rc=$? ==="
sed -n '/captured-graph composition/,/bill of materials/p' "$OUT/probe.log" | head -10
$PY "$REPO/tools/gfx906_fence/symbolize_trace.py" "$OUT/traces" --config "$OUT/tiny/config.json" \
   --layers ${#CLS[@]} --top 0 2>&1 | grep -E "target_capture:|divisor|layer-pass|kernel_nodes/graph|/layer-pass" | head -16
echo "  subtract the independently measured classes to get the unknown one; do NOT average this graph's"
echo "  node count into a per-layer rate -- it mixes classes on purpose."
