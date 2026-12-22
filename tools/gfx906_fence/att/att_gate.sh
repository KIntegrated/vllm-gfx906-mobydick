#!/usr/bin/env bash
# att_gate.sh -- content gate for the ATT collector.
#
# Passes ONLY if the collector printed at least one kernel/wave record with a nonzero duration.
# Exit status, "tool initialised", and empty output are explicitly not success: every profiler
# failure on this box has been a silent zero with exit 0.
#
# Single GPU (device 7 by default). Everything timeout-wrapped.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
ATT=${ATT_DIR:-$HERE}
PY=${PY:-$REPO/.venv/bin/python}
MODE=${1:-eager}
QIDX=${2:-0}
SE_MASK=${SE_MASK:-1}
TARGET_CU=${TARGET_CU:-0}
OUT=${ATT_OUT:-/tmp}/att_gate_${MODE}_$$.log

# Build the collector if the source is newer than the object (or the object is missing).
if [ ! -f "$ATT/att_collector.so" ] || [ "$ATT/att_collector.cpp" -nt "$ATT/att_collector.so" ]; then
  echo "[gate] building att_collector.so"
  RTD_SRC=${ROCPROF_TRACE_DECODER_SRC:-$HOME/local/rocm-systems-sparse/projects/rocprof-trace-decoder}
  RTD_LIB=${ROCPROF_TRACE_DECODER_LIB:-$ATT/rtd-build/lib}
  g++ -std=c++20 -shared -fPIC -O1 -g -o "$ATT/att_collector.so" "$ATT/att_collector.cpp" \
      -I"$RTD_SRC/include" -L"$RTD_LIB" -lrocprof-trace-decoder \
      -lhsa-runtime64 -lhsa-amd-aqlprofile64 -ldl \
      || { echo "[gate] BUILD FAILED (set ROCPROF_TRACE_DECODER_SRC/LIB)"; exit 8; }
fi

# Load the repo runtime environment (gfx906 torch build needs the RCCL stub preloaded).
# Sourced first so whatever follows only ever APPENDS to LD_PRELOAD.
if [ -z "${LD_PRELOAD:-}" ] || [[ "$LD_PRELOAD" != *libgfx906-nccl-shim* ]]; then
  # shellcheck disable=SC1091
  [ -f "$REPO/tools/gfx906_debian/env.sh" ] && source "$REPO/tools/gfx906_debian/env.sh" \
    || echo "[gate] WARN: could not source tools/gfx906_debian/env.sh"
fi

# LD_PRELOAD APPENDS.  Replacing it breaks `import torch` (ncclCommResume) and reads as a broken
# instrument rather than a broken environment.
export LD_PRELOAD="$ATT/att_collector.so${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="${ROCPROF_TRACE_DECODER_LIB:-$ATT/rtd-build/lib}:${LD_LIBRARY_PATH:-}"
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-7}
echo "[gate] LD_PRELOAD=$LD_PRELOAD"
echo "[gate] device=$HIP_VISIBLE_DEVICES mode=$MODE queue=$QIDX se_mask=$SE_MASK"

export ATT_SE_MASK="$SE_MASK"
export ATT_TARGET_CU="$TARGET_CU"
export ATT_BUFFER_MB=${ATT_BUFFER_MB:-32}

timeout 420 "$PY" "$ATT/att_work.py" "$MODE" "$QIDX" > "$OUT" 2>&1
rc=$?
echo "[gate] workload exit=$rc"

echo "[gate] ---- collector output ($OUT) ----"
grep -E "^\[att( pid=[0-9]+)?\]|^\[work\]" "$OUT" | head -80

# The content test: a RECORD row whose dur= field is > 0.
mapfile -t ROWS < <(grep -E '^\[att( pid=[0-9]+)?\] RECORD ' "$OUT" | awk '{for(i=1;i<=NF;i++) if($i ~ /^dur=/){split($i,a,"="); if(a[2]+0>0) {print; next}}}')
nrec=$(grep -cE '^\[att( pid=[0-9]+)?\] RECORD ' "$OUT" || true)
npass=${#ROWS[@]}

echo "[gate] ---- content ----"
echo "[gate] wave/kernel records printed: $nrec ; with nonzero duration: $npass"
# The two counters must agree on the same line format. Adding pid= to record rows silently zeroed this
# counter once already while the gate stayed green on the other one, which is how an instrument change
# gets mistaken for a regression in the thing being measured.
if [ "${npass:-0}" -gt 0 ] && [ "${nrec:-0}" != "${npass:-0}" ]; then
  echo "[gate] SUSPECT: nrec=$nrec != nonzero rows=$npass -- one counter is parsing a line format that"
  echo "[gate]          changed. Fix the parser before believing any verdict from this gate."
fi
# Second content gate, on the census itself rather than on raw records: records can exist while the
# aggregate does not, and a window that yields wave rows but no per-kernel totals is not a census.
if ! grep -qE 'AGG COVERAGE kernels=[1-9]' "$OUT"; then
  echo "[gate] GATE FAIL: wave records decoded but no AGG aggregate was emitted."
  echo "[gate]        Per-kernel totals would be missing from the window; check the AGG block in att_end."
  exit 1
fi
if ! grep -qE 'wrapped_durations=[0-9]+' "$OUT"; then
  echo "[gate] GATE FAIL: coverage line lacks the wrapped-duration count; totals would be unbounded."
  exit 1
fi
if [ "$npass" -gt 0 ]; then
  printf '%s\n' "${ROWS[@]:0:8}" | sed 's/^/[gate] ROW /'
  echo "[gate] GATE PASS: $npass record(s) with nonzero device duration"
  exit 0
fi

echo "[gate] GATE FAIL -- named reasons found in the log (not a silent zero):"
grep -E "FAIL\(|CAPTURE OR SCAN IS WRONG|NAMED FINDING|GATE CONTENT|decoder status=|TOTALS:" "$OUT" | head -20
[ "$nrec" = "0" ] && echo "[gate]   (zero records at all: the capture or the scan is wrong, see above)"
echo "[gate] full log: $OUT"
exit 1
