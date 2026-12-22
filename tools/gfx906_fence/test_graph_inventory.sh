#!/usr/bin/env bash
# Gate for the captured-graph kernel inventory (hip_trace.c graph_inventory()).
#
# Why a gate exists for this at all: an LD_PRELOAD wrapper whose symbol version does not match
# the runtime's export binds for NOTHING and reports nothing (the map file documents how the
# original tracer counted 3 of 40 launches that way). A silent-zero inventory is indistinguishable
# from "the step launches nothing I care about", which is the exact blind spot the instrument was
# built to remove. So this script does not merely check that it runs -- it asserts that a real
# captured graph produced node lines, and that the kernel names are real symbols rather than '?'.
#
# No boot, no window, no multi-GPU, a few seconds of one device.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SO=${SO:-$HERE/libgfx906_hip_trace.so}
WORK=${WORK:-$HOME/probe_graph_inv}
PYB="$REPO/.venv/bin/python"

[ -e "$SO" ] || { echo "FAIL: $SO missing -- run build_hip_trace.sh first"; exit 1; }
mkdir -p "$WORK" && cd "$WORK" || exit 1     # NOT /tmp: a stray /tmp/torch.py shadows real torch
cat > cap.py <<'PY'
import torch
torch.cuda.init()
s = torch.cuda.Stream()
x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
y = torch.randn(256, 256, device="cuda", dtype=torch.float16)
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        z = x @ y + x            # >=2 distinct kernels per iteration, inside the capture
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    for _ in range(4):
        z = x @ y + x
g.replay()
torch.cuda.synchronize()
print("captured and replayed ok")
PY
TRACE="$WORK/graph_trace.txt"
rm -f "$TRACE"
# LD_PRELOAD AFTER the env script: the script exports its own LD_PRELOAD and would drop the shim.
[ -f "$REPO/tools/gfx906_debian/env.sh" ] && source "$REPO/tools/gfx906_debian/env.sh" >/dev/null 2>&1
# APPEND, never replace. The environment script already preloads the NCCL shim, and
# libtorch_hip.so resolves `ncclCommResume` from it -- overwriting LD_PRELOAD makes torch fail
# to import at all, which looks like a broken tracer and is a broken test invocation.
LD_PRELOAD="$SO${LD_PRELOAD:+:$LD_PRELOAD}" GFX906_HIP_TRACE_FILE="$TRACE" \
  GFX906_HIP_TRACE_GRAPHS=1 \
  GFX906_HIP_TRACE_EVERYSEC=0 timeout 300 "$PYB" cap.py 2>&1 | tail -2
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then echo "FAIL: capture run exited $rc"; exit 1; fi
grep -c "" "$TRACE" >/dev/null || { echo "FAIL: no trace file"; exit 1; }

GRAPH_LINES=$(grep -c '^# graph ' "$TRACE" || true)
KERNEL_LINES=$(grep -c '^# kernel ' "$TRACE" || true)
NAMED=$(grep '^# kernel ' "$TRACE" | grep -vc ' ?$' || true)
TOTAL=$(grep '^# kernel ' "$TRACE" | awk '{s+=$3} END {print s+0}')
echo "graph inventories : $GRAPH_LINES"
echo "kernel name lines : $KERNEL_LINES (named: $NAMED), launches inventoried: $TOTAL"
grep '^# graph ' "$TRACE" | head -3 | cut -c1-120
grep '^# kernel ' "$TRACE" | head -6 | cut -c1-120

fail=0
[ "$GRAPH_LINES" -ge 1 ] || { echo "FAIL: no '# graph' inventory line -- the instantiate wrapper" \
  "is not binding (symbol version drift is the usual cause; see hip_trace.map)"; fail=1; }
[ "$KERNEL_LINES" -ge 1 ] || { echo "FAIL: inventory produced no '# kernel' lines"; fail=1; }
[ "$TOTAL" -ge 8 ] || { echo "FAIL: inventoried only $TOTAL kernel nodes; the capture holds at" \
  "least 8 (4 iterations x {gemm, add}). An undercount here means node enumeration stopped" \
  "early, and a partial inventory reads like a small step."; fail=1; }
[ "$NAMED" -ge 1 ] || { echo "FAIL: every kernel came back unnamed. Triton module kernels can" \
  "legitimately be address-only, but a torch GEMM captured in the same graph has a host stub," \
  "so zero names means dladdr resolution is broken."; fail=1; }
if [ "$fail" = 0 ]; then echo "GRAPH-INVENTORY GATE: PASS"; exit 0; fi
echo "GRAPH-INVENTORY GATE: FAIL"; exit 1
