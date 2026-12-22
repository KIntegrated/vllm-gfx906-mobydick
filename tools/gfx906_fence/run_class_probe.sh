#!/usr/bin/env bash
# Measure kernel nodes per LAYER, per layer CLASS, at real hidden sizes.
#
# Why single-class single-layer models: a captured graph's node list is NOT in execution order (in the
# real-hidden 4-layer graph all 8 _mix_sink nodes precede all 3 KDA nodes), so a mixed graph cannot be cut
# into layers to get per-class counts. And a 45-layer probe OOMs beside the resident server -- weights alone
# came to 17.4 GiB at real hidden. One layer of one class is the smallest thing that measures the thing: the
# divisor is then the mHC pair count (2 per layer), and node count does not depend on expert count, so 8
# experts is as good as 288 for a census.
#
# Each run: generate a 1-layer real-dims config, patch its layer_types/mlp_layer_types to the class wanted,
# run the capture probe against that directory, then symbolise with the patched config as provenance.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
GEN=$HERE/glm53_tiny_model.py
PY=$REPO/.venv/bin/python
MODEL=${GFX906_MODEL:-/llm/vllm/GLM-5.3-Flash-W4A16-MTP}
PROBE_ROOT=${GFX906_PROBE_DIR:-$PWD/capture_probe}
source "$REPO/tools/gfx906_debian/env.sh"

CLASS=${1:-kda_moe}
case "$CLASS" in
  kda_dense) LT=linear_attention;              MLP=dense;  ;;
  kda_moe)   LT=linear_attention;              MLP=sparse; ;;
  mla_moe)   LT=deepseek_sparse_attention;     MLP=sparse; ;;
  mla_dense) LT=deepseek_sparse_attention;     MLP=dense;  ;;
  *) echo "unknown class $CLASS"; exit 2 ;;
esac

# Optional dispatch regime, so a captured graph can be A/B'd against the same tiny model:
#   VLLM_GFX906_GEMVM_KC_NOSPLIT=1 tools/gfx906_fence/run_class_probe.sh kda_moe
# Forwarded EXPLICITLY and re-exported after sourcing the repo environment rather than left to
# inheritance -- that script exports its own environment, and `capture_probe.py` spawns the serve,
# so a var that merely survives the shell is not a var you have proven reached the engine. The
# output directory is suffixed so the baseline run is never overwritten: an A/B where the second
# arm clobbers the first arm's artefacts is not an A/B.
NOSPLIT=${VLLM_GFX906_GEMVM_KC_NOSPLIT:-}
SFX=""
if [ "$NOSPLIT" = "1" ]; then SFX="_nosplit"; fi

OUT=$PROBE_ROOT/cls_$CLASS$SFX
rm -rf "$OUT"; mkdir -p "$OUT/tiny"
$PY "$GEN" "$OUT/tiny" --real "$MODEL" --real-mla-dims --quant --mtp \
   --layers 1 --experts 8 --real-hidden > "$OUT/gen.log" 2>&1 || { echo "gen failed"; tail -5 "$OUT/gen.log"; exit 1; }

$PY - "$OUT/tiny/config.json" "$LT" "$MLP" <<'PY'
import json, sys
path, lt, mlp = sys.argv[1], sys.argv[2], sys.argv[3]
c = json.load(open(path))
c["num_hidden_layers"] = 1
c["layer_types"] = [lt]
c["mlp_layer_types"] = [mlp]
c["first_k_dense_replace"] = 0 if mlp == "sparse" else 1
json.dump(c, open(path, "w"), indent=1)
print("patched:", lt, mlp)
PY

if [ "$NOSPLIT" = "1" ]; then export VLLM_GFX906_GEMVM_KC_NOSPLIT=1; fi
echo "=== regime: VLLM_GFX906_GEMVM_KC_NOSPLIT=${NOSPLIT:-<unset>} -> $OUT ==="
$PY "$REPO/tools/gfx906_fence/capture_probe.py" --real-hidden --tp 1 --layers 1 --experts 8 \
   --gpu-blocks 256 --gmu 0.10 --min-free-ram-gib 12 --min-free-gib 3 --requests 1 \
   --deadline 900 --min-nodes 4 --out "$OUT" > "$OUT/probe.log" 2>&1
RC=$?
echo "=== $CLASS: probe rc=$RC ==="
sed -n '/captured-graph composition/,/bill of materials/p' "$OUT/probe.log" | head -12
$PY "$REPO/tools/gfx906_fence/symbolize_trace.py" "$OUT/traces" --config "$OUT/tiny/config.json" \
   --layers 1 --top 0 2>&1 | sed -n '/per-graph class census/,$p' | head -30
