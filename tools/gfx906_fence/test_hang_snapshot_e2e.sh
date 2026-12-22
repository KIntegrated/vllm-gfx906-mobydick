#!/bin/bash
# End-to-end check of hang_snapshot.py against a process genuinely spinning in
# sched_yield -- the exact signature that real captures mislabelled a frozen-CPU host
# defect. The corrected tool must call it BUSY_WAIT, not FROZEN_RIP, and must save maps
# so gdb's unsymbolized `??` libc frames stay resolvable afterwards.
# The stall line is appended AFTER the watchdog attaches: it follows the log from EOF,
# so a pre-existing line is (correctly) treated as stale from an earlier arm.
set -u
D=/tmp/hangtest
rm -rf $D; mkdir -p $D
: > $D/server.log
python3 -c '
import os, time
t = time.time()
while time.time() - t < 150:
    os.sched_yield()
' &
SPIN=$!
sleep 1
python3 -c 'import time; time.sleep(200)' &  # a BLOCKED publisher: state S, 0% CPU
ENG=$!
printf '(Worker_TP0 pid=%s) INFO 11-22 02:00:00 [kv_cache_utils.py:1]\n' "$SPIN" >> $D/server.log
printf '(EngineCore pid=%s) INFO 11-22 02:00:01 [core.py:1]\n' "$ENG" >> $D/server.log

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
"$REPO/.venv/bin/python" "$HERE/hang_snapshot.py" \
  --log $D/server.log --stall-after 4 --interval 2 --out $D/cap > $D/wd.log 2>&1 &
WD=$!
sleep 4
printf '(APIServer pid=%s) INFO: Avg generation throughput: 0.0 tokens/s, Running: 1 reqs\n' "$SPIN" >> $D/server.log
sleep 30
kill $WD $SPIN $ENG 2>/dev/null
wait 2>/dev/null

echo "--- watchdog log ---"; tail -5 $D/wd.log | cut -c1-150
C=$(ls -td $D/cap/*/ 2>/dev/null | head -1)
if [ -z "$C" ]; then echo "RESULT: no capture produced"; exit 1; fi
echo "--- files: $(ls $C | tr '\n' ' ')"
echo "--- maps saved: $(ls $C | grep -c maps_)"
echo "--- pc_summary ---"
head -c 1500 "$C/pc_summary.txt" 2>/dev/null | cut -c1-170
echo
if [ ! -f "$C/gdb_bt_EngineCore.txt" ]; then
  echo "RESULT: FAIL - blocked EngineCore got no backtrace (CPU-ordered selection bug)"
  exit 1
fi
if grep -q "FROZEN_RIP" "$C/pc_summary.txt" && grep -q "0xfffff000" "$C/pc_summary.txt"; then
  echo "RESULT: FAIL - syscall-retry instruction misclassified as FROZEN_RIP"; exit 1
fi
if grep -q "BUSY_WAIT" "$C/pc_summary.txt" 2>/dev/null; then
  echo "RESULT: PASS - spin loop classified BUSY_WAIT (peer/engine), not FROZEN_RIP (host)"
else
  echo "RESULT: FAIL - classification did not distinguish the spin loop"
fi
