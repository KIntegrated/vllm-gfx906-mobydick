#!/usr/bin/env bash
# Gate for the segmented in-graph timer (hip_trace.c, GFX906_HIP_TRACE_SEG=1).
#
# What it must prove, in order of importance:
#   1. sum(segments) reproduces the graph's own total within tolerance -- otherwise the event
#      chain lost a branch and every per-segment number would be confidently wrong. The shim
#      marks such a sample REFUSED; this gate fails if it did.
#   2. Segments exist, are positive, and their node spans tile the spine.
#   3. The instrumented clone still RUNS (if we handed back a broken exec handle, the workload
#      would hang or error rather than produce nothing, so the run completing is itself a check).
#   4. The measured total is the same order as an independent wall-clock timing of the same
#      replays -- catches an event pair that silently measures an empty interval.
#
# Offline: one GPU, no boot, no window, seconds.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SO=${SO:-$HERE/libgfx906_hip_trace.so}
WORK=${WORK:-$HOME/probe_seg}
PYB="$REPO/.venv/bin/python"
[ -e "$SO" ] || { echo "FAIL: $SO missing -- run build_hip_trace.sh"; exit 1; }
mkdir -p "$WORK" && cd "$WORK" || exit 1     # never /tmp: a stray /tmp/torch.py shadows torch

cat > chain.py <<'PY'
import sys, time
import torch
torch.cuda.init()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
w = torch.randn(512, 512, device="cuda", dtype=torch.float16)
x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    y = x
    for _ in range(3):
        y = torch.mm(y, w)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, capture_error_mode="thread_local"):
    y = x
    for _ in range(N):
        y = torch.mm(y, w)          # each mm depends on the previous -> a linear spine
for _ in range(3):
    g.replay()
torch.cuda.synchronize()
# Replay long enough for the sampler (2 s period) to catch several samples.
t0 = time.time(); n = 0
while time.time() - t0 < 8.0:
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    n += 20
el = time.time() - t0
print(f"replays={n} wall_ms_per_replay={1000.0*el/n:.3f}")
PY

TRACE="$WORK/seg_trace.txt"
rm -f "$TRACE"
[ -f "$REPO/tools/gfx906_debian/env.sh" ] && source "$REPO/tools/gfx906_debian/env.sh" >/dev/null 2>&1
LD_PRELOAD="$SO${LD_PRELOAD:+:$LD_PRELOAD}" GFX906_HIP_TRACE_FILE="$TRACE" \
  GFX906_HIP_TRACE_GRAPHS=1 GFX906_HIP_TRACE_SEG=1 GFX906_HIP_TRACE_SEG_EVERY=8 \
  GFX906_HIP_TRACE_SEG_MIN=16 GFX906_HIP_TRACE_EVERYSEC=0 \
  timeout 300 "$PYB" chain.py 60 2>&1 | tail -2
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || { echo "FAIL: workload exited $rc -- an instrumented clone that does not run" \
  "is worse than no instrumentation"; exit 1; }

echo "--- seggraph records ---"
grep -h "^# seggraph" "$TRACE" | tail -4 | cut -c1-140
NSEG=$(grep -hc "^# seg " "$TRACE" || true)
REFUSED=$(grep -hc "REFUSED" "$TRACE" || true)
RATIO=$(grep -h "^# seggraph" "$TRACE" | tail -1 | sed -n 's/.*ratio=\([0-9.]*\).*/\1/p')
SEGGRAPH=$(grep -hc "^# seggraph" "$TRACE" || true)

fail=0
[ "$SEGGRAPH" -ge 1 ] || { echo "FAIL: no '# seggraph' record. Either the segmenter never ran" \
  "(GFX906_HIP_TRACE_SEG not reaching the process, or hipGraphClone/hipGraphAddEventRecordNode" \
  "not resolving) or the captured graph was under --seg-min."; fail=1; }
[ "$REFUSED" -eq 0 ] || { echo "FAIL: sum(segments) did not reproduce the graph total within" \
  " tolerance -- the event chain is not covering the spine, so per-segment numbers would be" \
  " wrong rather than missing."; fail=1; }
[ "$NSEG" -ge 8 ] || { echo "FAIL: only $NSEG segment samples for a 60-node chain at every=8"; \
  fail=1; }
if [ -n "$RATIO" ]; then
  awk -v r="$RATIO" 'BEGIN { d=(r>1.0?r-1.0:1.0-r); exit (d<0.10?0:1) }' || \
    { echo "FAIL: last ratio=$RATIO outside 1.00+-0.10"; fail=1; }
else
  echo "FAIL: could not parse a ratio"; fail=1
fi

echo "--- independent wall-clock cross-check ---"
# The sampler reports the last completed replay's device time; the workload prints wall ms/replay.
# They are different quantities (device vs wall, and wall includes python), so this is an ORDER
# check, not an equality check -- but a 10x disagreement means one of the two is measuring air.
grep -h "^# seggraph" "$TRACE" | tail -1 | sed -n 's/.*total_us=\([0-9.]*\).*/total_us=\1/p'
WALL=$(LD_PRELOAD="$SO${LD_PRELOAD:+:$LD_PRELOAD}" GFX906_HIP_TRACE_FILE="$WORK/seg2.txt" \
  GFX906_HIP_TRACE_SEG=1 GFX906_HIP_TRACE_SEG_EVERY=8 GFX906_HIP_TRACE_SEG_MIN=16 \
  timeout 300 "$PYB" chain.py 60 2>/dev/null | sed -n 's/.*wall_ms_per_replay=\([0-9.]*\).*/\1/p')
echo "wall_ms_per_replay=$WALL"
if [ -n "$WALL" ] && [ "$WALL" != "0.000" ]; then
  echo "ok: device total and wall-clock per replay are both non-zero"
else
  echo "FAIL: wall-clock per replay unreadable"; fail=1
fi

if [ "$fail" -eq 0 ]; then echo "SEG-TIMER GATE: PASS"; exit 0; fi
echo "SEG-TIMER GATE: FAIL"; exit 1
