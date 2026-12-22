#!/usr/bin/env bash
# Re-run a class/combo probe at the SERVED index_topk (2048), because every census probe so far ran at 64.
# This is the axis the sparse-attention split-K tuning turns on, so it is the one config axis that can add or
# remove graph nodes in the 11 MLA layers. Usage: run_topk_probe.sh <class-spec> <index-topk>
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
GEN=$HERE/glm53_tiny_model.py
PY=$REPO/.venv/bin/python
MODEL=${GFX906_MODEL:-/llm/vllm/GLM-5.3-Flash-W4A16-MTP}
PROBE_ROOT=${GFX906_PROBE_DIR:-$PWD/capture_probe}
source "$REPO/tools/gfx906_debian/env.sh"
SPEC=${1:-kda_moe}; TOPK=${2:-2048}
NAME=$(echo "$SPEC" | tr '+' '_')
IFS='+' read -r -a CLS <<< "$SPEC"
LT=""; MLP=""
for c in "${CLS[@]}"; do
  case "$c" in
    kda_dense) LT="$LT linear_attention";          MLP="$MLP dense"  ;;
    kda_moe)   LT="$LT linear_attention";          MLP="$MLP sparse" ;;
    mla_moe)   LT="$LT deepseek_sparse_attention"; MLP="$MLP sparse" ;;
    *) echo "unknown class $c"; exit 2 ;;
  esac
done
OUT=$PROBE_ROOT/tk${TOPK}_$NAME
rm -rf "$OUT"; mkdir -p "$OUT/tiny"
$PY "$GEN" "$OUT/tiny" --real "$MODEL" --real-mla-dims \
   --quant --mtp --layers ${#CLS[@]} --experts 8 --real-hidden --index-topk "$TOPK" > "$OUT/gen.log" 2>&1 || {
    echo "gen failed"; tail -5 "$OUT/gen.log"; exit 1; }
$PY - "$OUT/tiny/config.json" "$LT" "$MLP" <<'PY'
import json, sys
path, lt, mlp = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
c = json.load(open(path)); c["num_hidden_layers"] = len(lt)
c["layer_types"] = lt; c["mlp_layer_types"] = mlp
c["first_k_dense_replace"] = sum(1 for m in mlp if m == "dense")
json.dump(c, open(path, "w"), indent=1)
print("combo:", list(zip(lt, mlp)), "index_topk:", c.get("index_topk"))
PY
$PY $REPO/tools/gfx906_fence/capture_probe.py --real-hidden --tp 1 --layers ${#CLS[@]} --experts 8 \
   --gpu-blocks 256 --gmu 0.10 --min-free-ram-gib 12 --min-free-gib 3 --requests 1 \
   --deadline 900 --min-nodes 4 --out "$OUT" > "$OUT/probe.log" 2>&1
echo "=== tk${TOPK} $NAME rc=$? ==="
sed -n '/captured-graph composition/,/bill of materials/p' "$OUT/probe.log" | head -8
$PY $REPO/tools/gfx906_fence/symbolize_trace.py "$OUT/traces" --config "$OUT/tiny/config.json" \
   --layers ${#CLS[@]} --top 0 2>&1 | grep -E "target_capture:|kernel_nodes/graph" | head -4
