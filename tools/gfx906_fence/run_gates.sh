#!/usr/bin/env bash
# run_gates.sh -- run every gfx906 offline gate and report one verdict.
#
# WHY THIS EXISTS. `pytest tests/gfx906_*.py` does not work and cannot be made to
# work: several of these files are SCRIPT gates -- they execute at import and end in
# sys.exit()/raise SystemExit(), which under pytest is a SystemExit raised during
# collection, i.e. INTERNALERROR with no summary at all. The failure is silent in the
# worst way: the run looks like it happened, and every gate in the directory -- the
# green ones included -- reported nothing. That is how a suite of ~100 gates got
# replaced by an eyeballed subset.
#
# So: try pytest on each file (the right harness for the test-style gates, and it
# gives per-assertion failures), and when the measured result is "pytest could not
# run this" re-run it as a script. Classification is by OUTPUT CONTENT, never by exit
# status -- a gate that exits 0 having measured nothing is not a pass.
#
# THE FAST PATH, USE IT. A full sweep costs minutes and is the wrong tool while you are fixing one
# gate. Pass file names (or basenames) to run a subset:
#
#   tools/gfx906_fence/run_gates.sh tests/gfx906_ceilings.py   # one gate, seconds
#   tools/gfx906_fence/run_gates.sh --cached                      # full sweep, skipping gates that last
#                                                                 # PASSED on this exact code
#   tools/gfx906_fence/run_gates.sh --list                        # what a sweep would cover
#
# `--cached` skips a gate only when the repository's CODE fingerprint is byte-identical to the one it
# passed on: HEAD sha, plus the content of every modified or untracked non-doc file, plus the runtime
# env script. Editing prose therefore costs nothing, and editing any code invalidates every skip -- the
# cache never claims to know which gate a given file affects, because getting that guess wrong is how a
# suite starts lying. It caches PASS only: a failure or a NOT MEASURED is always re-run. Use `--force`
# after changing anything outside the tree (a venv, ROCM_PATH, an env default).
#
# Measured reason this exists: the sweep became the turn-closing ritual and then got re-run every time a
# gate went red, which is the "one more boot to check" mistake moved to a smaller clock.
#
# Never run here, and listed rather than silently skipped:
#   gfx906_custom_ar_pull.py  -- mp.spawn across all 8 GPUs. It steals the resident
#                               llama-server (which is tensor-split across every
#                               device) and a wedged child outlives its parent. Run it
#                               by hand with --max-seconds and --hang-guard.
#   gfx906_pcie_bw.py          -- saturates DMA links; needs a quiet box and a bound.
set -uo pipefail

# Wall clock starts BEFORE the environment probes, because those are minutes of real cost on a cold
# shell and a runner that reports "wall: 0s" for a six-second run teaches its reader to distrust it.
START_NS=$(date +%s%N)
SELF=$(readlink -f "${BASH_SOURCE[0]}")

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
ENV_SCRIPT="$REPO/tools/gfx906_debian/env.sh"
# GATE_PY runs the gates with a specific interpreter. It exists for the runner's own gate
# (tests/gfx906_gate_runner.py), which builds a throwaway repo to test the runner against -- and
# a symlinked .venv/bin/python there is useless, because a venv resolves its site-packages from
# the directory its interpreter sits in, so the fake repo gets "torch does not import" and every
# verdict in the run means nothing.
PY="${GATE_PY:-$REPO/.venv/bin/python}"
PER_GATE_TIMEOUT=${PER_GATE_TIMEOUT:-420}
EXCLUDE="gfx906_custom_ar_pull.py gfx906_pcie_bw.py"

USE_CACHE=0; FORCE=0; LIST_ONLY=0; PARALLEL=0; ONE_MODE=0; SUBSET=()
for a in "$@"; do
  case "$a" in
    --cached) USE_CACHE=1 ;;
    --force)  FORCE=1; USE_CACHE=0 ;;
    --list)   LIST_ONLY=1 ;;
    --parallel) PARALLEL_NEXT=1 ;;
    --one)    ONE_MODE=1 ;;
    *) if [ "${PARALLEL_NEXT:-0}" = 1 ]; then PARALLEL="$a"; PARALLEL_NEXT=0;
         else SUBSET+=("$a"); fi ;;
  esac
done
set -- ${SUBSET[@]+"${SUBSET[@]}"}

cd "$REPO" || { echo "no repo at $REPO"; exit 2; }
[ -x "$PY" ] || { echo "no venv at $PY (source tools/gfx906_debian/env.sh elsewhere)"; exit 2; }

# Environment before verdicts. The venv's torch resolves RCCL symbols out of
# /usr/lib/x86_64-linux-gnu, which tools/gfx906_debian/env.sh is what puts on
# LD_LIBRARY_PATH. Run this without it and `import torch` fails with
# `libtorch_hip.so: undefined symbol: ncclCommResume` -- which presents as ~23 red
# gates across unrelated files, indistinguishable on screen from having broken 23
# things. Measured, not assumed: try the import, source only if it failed, and if it
# STILL fails report NOT MEASURED and refuse to produce verdicts, because an
# environment error is not a code result and a red gate nobody can act on is worse
# than no gate.
if [ "$ONE_MODE" = 1 ]; then
  # A child of a parallel dispatch: the parent already proved the environment, and paying the
  # `import torch` probe per child would make parallelism slower than the serial sweep it replaces.
  [ -f "$ENV_SCRIPT" ] && . "$ENV_SCRIPT"
elif ! "$PY" -c "import torch" >/dev/null 2>&1; then
  [ -f "$ENV_SCRIPT" ] && . "$ENV_SCRIPT"
fi
if [ "$ONE_MODE" = 0 ] && ! "$PY" -c "import torch" >/dev/null 2>&1; then
  echo "NOT MEASURED: torch does not import here, so no gate result below would mean anything." >&2
  "$PY" -c "import torch" 2>&1 | tail -3 >&2
  echo "Fix the environment (source tools/gfx906_debian/env.sh) and re-run. Nothing here is a code result." >&2
  exit 3
fi

pass=0; fail=0; notrun=0; cached=0; NOTRUN_NAMES=""
# An exclusion is a DECISION and a no-verdict gate is a DEFECT. They used to share one
# counter, which inflated "not-measured" with the two GPU-heavy gates we skip on purpose and
# worse, left them unnamed -- so a real gate that never prints a verdict hid inside the
# same number. Count them separately and name both groups.
excl=0; EXCL_NAMES=""
FAILF=${GATE_FAIL_FILE:-/tmp/run_gates.fails}
TIMES=${GATE_TIMES_FILE:-/tmp/run_gates.times}
: > "$FAILF"
: > "$TIMES"
: > /tmp/run_gates.times

# --- code fingerprint and cached skips -------------------------------------------------------------
# The fingerprint deliberately knows NOTHING about which gate depends on which file. It answers one
# question -- has any CODE changed since this gate last passed -- and any code change invalidates every
# entry. Prose (.md/.txt) is excluded because it cannot change what a gate measures; the runtime env script
# is included because it decides whether `import torch` works at all. Code identity is blob ids, not the
# commit sha, so a prose-only commit keeps its skips and a code commit loses them.
CACHE=${GATES_CACHE:-$REPO/.git/gfx906-gates-cache.json}
FP=unknown
if [ -d "$REPO/.git" ]; then
  FP=$("$PY" - <<'PY'
import hashlib, os, subprocess
h = hashlib.sha256()


def run(*a):
    try:
        return subprocess.run(a, capture_output=True, text=True, cwd=os.getcwd()).stdout
    except Exception:
        return ""


# Code identity = the GIT BLOB HASH of every non-doc file present in the worktree, tracked or not, plus the
# names of any deleted-but-tracked code files. Three things this deliberately refuses to do:
#   * hash HEAD's commit sha -- the first version did, so committing a prose edit invalidated every skip,
#     which is exactly the case this mode exists for;
#   * distinguish tracked from untracked -- the second version hashed tracked files by blob id and untracked
#     ones by content, so a plain `git add` of an untouched file changed the fingerprint and killed every
#     skip for no change in code (a test caught that, not a review);
#   * guess which gate any file affects. Any code change invalidates every entry.
# Prose (.md/.txt) is excluded because it cannot change what a gate measures; the runtime env script is
# included because it decides whether `import torch` works at all.
CODE_SUFFIX = (".py", ".sh", ".c", ".h", ".cu", ".cuh", ".cpp", ".tsv", ".json", ".map", ".toml", ".cfg")
work = [ln for ln in run("git", "ls-files", "-c", "-o", "--exclude-standard").splitlines()
        if ln.endswith(CODE_SUFFIX) and os.path.exists(ln)]
pairs = sorted(work)
try:
    r = subprocess.run(["git", "hash-object", "--no-filters", "--stdin-paths"],
                       input="\n".join(pairs), capture_output=True, text=True, cwd=os.getcwd())
    digests = r.stdout.split()
except Exception:                                              # noqa: BLE001
    digests = []
if len(digests) == len(pairs):
    h.update("\n".join(f"{a} {b}" for a, b in zip(pairs, digests)).encode())
else:
    # Cannot line the digests up with the paths. Fall back to the conservative direction: a fingerprint
    # that changes costs a re-run, a fingerprint that wrongly persists serves a stale PASS.
    h.update(b"hash-object-mismatch:" + str(len(pairs)).encode() + b":" + str(len(digests)).encode())
    for a in pairs:
        h.update(a.encode())
        try:
            with open(a, "rb") as f:
                h.update(f.read())
        except OSError:
            h.update(b"<gone>")
# Deletions are invisible to ls-files once the file is gone from the index, so take them from status.
for line in run("git", "status", "--porcelain").splitlines():
    if line.startswith((" D", "D ")) and line[3:].strip().endswith(CODE_SUFFIX):
        h.update(b"DELETED:" + line[3:].strip().encode())

print(h.hexdigest()[:16])
PY
) || FP=unknown
fi

cache() {   # cache get <gate> | cache put <gate>
  # `get` needs an existing cache; `put` must be able to create one. Requiring the file for both meant
  # the cache was never written, so --cached silently skipped nothing while the summary stayed tidy.
  [ "$1" = put ] || [ -f "$CACHE" ] || return 0
  "$PY" - "$CACHE" "$1" "$2" "$FP" <<'PY' 2>/dev/null
import json, os, sys
path, cmd, gate, fp = sys.argv[1:5]
d = {}
if os.path.exists(path):
    try:
        d = json.loads(open(path).read())
    except Exception:
        d = {}
if cmd == "get":
    e = d.get(gate)
    print("PASS" if (e and e.get("fp") == fp and e.get("verdict") == "PASS") else "")
elif cmd == "put":
    d[gate] = {"fp": fp, "verdict": "PASS"}
    try:
        open(path, "w").write(json.dumps(d, indent=0, sort_keys=True))
    except OSError:
        pass
PY
}

if [ "$#" -gt 0 ]; then
  # Named subset, so a red gate can be re-read without paying for the whole suite.
  FILES=$(for a in "$@"; do b=$(basename "$a"); [ -f "tests/$b" ] && echo "tests/$b"; done | sort)
else
  FILES=$(ls tests/gfx906_*.py tests/test_gfx906_*.py 2>/dev/null | sort)
fi
if [ "$ONE_MODE" = 1 ]; then
  if [ "${#SUBSET[@]}" -ne 1 ]; then echo "--one needs exactly one gate file" >&2; exit 2; fi
  b=$(basename "${SUBSET[0]}"); [ -f "tests/$b" ] || { echo "no tests/$b" >&2; exit 2; }
  FILES="tests/$b"
  # A child never touches the shared /tmp paths: it writes only inside its own result directory.
  RES_DIR=${GATE_RES_DIR:?child mode needs GATE_RES_DIR from the parent}
  FAILF="$RES_DIR/$b.fail"
  TIMES="$RES_DIR/$b.times"
  : > "$FAILF"
else
if [ "$LIST_ONLY" = 1 ]; then
  echo "a full sweep would run:"; echo "$FILES" | sed 's/^/  /'
  echo "code fingerprint: $FP"
  exit 0
fi

fi

SWEEP_T0=$START_NS
if [ "$ONE_MODE" = 0 ] && [ "${PARALLEL:-0}" -gt 0 ] 2>/dev/null; then
  # PARALLEL dispatch. Children are this same script in --one mode: they skip the environment probe and
  # write ONE result file and ONE failure file each. Nothing shared, because N children interleaving
  # stdout is unreadable and N children writing one cache JSON corrupts it. The parent aggregates in
  # stable file order, so the report reads identically to a serial sweep -- that equivalence is the
  # acceptance test for this mode, and it is checked by tests/gfx906_gate_runner.py.
  # mktemp, not a fixed /tmp/run_gates.d. A fixed path is a live hazard: tests/gfx906_gate_runner.py is
  # a gate that RUNS this script, inherits GATE_RES_DIR through xargs, and would `rm -rf` the OUTER
  # sweep's result directory mid-run -- which is exactly how 18 gates came back "no result file" while
  # every verdict still printed, tidy as you please.
  RES_DIR=$(mktemp -d "${TMPDIR:-/tmp}/run_gates.XXXXXX")
  DISP=""
  for f in $FILES; do
    base=$(basename "$f")
    case " $EXCLUDE " in *" $base "*)
        printf '%-42s %s\n' "$base" "EXCLUDED (needs a quiet box / all 8 GPUs -- run by hand)"
        excl=$((excl + 1)); EXCL_NAMES="$EXCL_NAMES $base"; continue ;;
    esac
    if [ "$USE_CACHE" = 1 ] && [ "$FORCE" = 0 ] && [ "$FP" != unknown ] \
       && [ "$(cache get "$base")" = "PASS" ]; then
      printf '%-42s %s\n' "$base" "SKIP (cached PASS; code fingerprint unchanged)"
      cached=$((cached + 1)); continue
    fi
    DISP="$DISP $f"
  done
  # shellcheck disable=SC2086
  printf '%s\n' $DISP | xargs -P "$PARALLEL" -I{} \
    env GATE_RES_DIR="$RES_DIR" GATE_TIMES_FILE="$TIMES" bash "$SELF" --one {}
  for f in $DISP; do
    base=$(basename "$f"); res="$RES_DIR/$base.res"
    if [ ! -f "$res" ]; then
      printf '%-42s %s\n' "$base" "NOT MEASURED (parallel child wrote no result file)"
      notrun=$((notrun + 1)); NOTRUN_NAMES="$NOTRUN_NAMES $base"; continue
    fi
    IFS='|' read -r b2 verdict how n secs < "$res"
    printf '%-42s %-14s %s %s\n' "$b2" "$verdict" "($how)" "$n"
    printf '%s %s\n' "$secs" "$b2" >> "$TIMES"
    case "$verdict" in
      PASS) pass=$((pass + 1)); cache put "$b2" ;;
      FAIL*) fail=$((fail + 1)); [ -s "$RES_DIR/$base.fail" ] && cat "$RES_DIR/$base.fail" >> "$FAILF" ;;
      *) notrun=$((notrun + 1)); NOTRUN_NAMES="$NOTRUN_NAMES $base"
         [ -s "$RES_DIR/$base.fail" ] && cat "$RES_DIR/$base.fail" >> "$FAILF" ;;
    esac
  done
else
for f in $FILES; do
  base=$(basename "$f")
  if [ "$USE_CACHE" = 1 ] && [ "$FORCE" = 0 ] && [ "$FP" != unknown ] \
     && [ "$(cache get "$base")" = "PASS" ]; then
    printf '%-42s %s\n' "$base" "SKIP (cached PASS; code fingerprint unchanged)"
    cached=$((cached + 1))
    continue
  fi
  T0=$(date +%s%N)
  case " $EXCLUDE " in *" $base "*)
      printf '%-42s %s\n' "$base" "EXCLUDED (needs a quiet box / all 8 GPUs -- run by hand)"
      excl=$((excl + 1)); EXCL_NAMES="$EXCL_NAMES $base"; continue ;;
  esac

  out=$(timeout "$PER_GATE_TIMEOUT" "$PY" -m pytest "$f" --noconftest -q 2>&1)
  rc=$?
  # rc=5 is "no tests collected": the file is a script gate, which is neither a
  # failure nor a pass -- it means pytest is the wrong harness, so ask the script.
  if [ "$rc" = "5" ] || printf '%s' "$out" | grep -q "INTERNALERROR\|mainloop: caught unexpected SystemExit"; then
    # Script gate: pytest cannot collect it without aborting its own run.
    out=$(timeout "$PER_GATE_TIMEOUT" "$PY" "$f" 2>&1)
    rc=$?
    how=script
    if printf '%s' "$out" | grep -qiE "GATE: PASS|ALL CHECKS PASSED|ALL PASS\$|: PASS\$"; then
      verdict=PASS; pass=$((pass + 1))
    elif printf '%s' "$out" | grep -qiE "GATE: FAIL|FAIL \(|Traceback|Error"; then
      verdict=FAIL; fail=$((fail + 1)); printf '%s\n---\n' "$out" >> "$FAILF"
    else
      # Ran, produced no recognisable verdict: that is NOT MEASURED, not a pass.
      verdict="NOT MEASURED (no verdict line)"; notrun=$((notrun + 1))
      NOTRUN_NAMES="$NOTRUN_NAMES $base"
      printf '%s\n---\n' "$out" >> "$FAILF"
    fi
  else
    how=pytest
    # Content, not exit status -- but match the SUMMARY line, not any line: "5 passed"
    # plus a teardown error still prints "1 error", and a run that collected nothing
    # says nothing. The old pattern matched the word "error" anywhere in the file's own
    # text, which is how a green gate got reported as not-measured.
    if printf '%s' "$out" | grep -qE "[0-9]+ (failed|error)"; then
      verdict=FAIL; fail=$((fail + 1)); printf '%s\n---\n' "$out" >> "$FAILF"
    elif printf '%s' "$out" | grep -qE "[0-9]+ passed"; then
      verdict=PASS; pass=$((pass + 1))
    else
      verdict="NOT MEASURED (rc=$rc, no summary)"; notrun=$((notrun + 1))
      NOTRUN_NAMES="$NOTRUN_NAMES $base"
      printf '%s\n---\n' "$out" >> "$FAILF"
    fi
  fi
  n=$(printf '%s' "$out" | grep -oE "[0-9]+ passed" | tail -1)

  # A gate can be green and still not have run its own tests. Two ways that happened here:
  # a test appended BELOW the file's `if __name__ == "__main__":` runner is never executed
  # (2026-11-28: the k=0 gate printed "6 checks" while the file declared 7), and a gate
  # whose verdict line the runner does not recognise is reported NOT MEASURED, which people
  # route around. So: compare what the file DECLARES with what the gate SAYS it ran, and
  # fail on a shortfall. Gates that print no count are left alone -- inventing a number for
  # them would be the runner lying, not the gate.
  declared=$(grep -c '^def test_' "$f" 2>/dev/null || echo 0)
  ran=""
  if [ "$how" = "script" ]; then
    ran=$(printf '%s' "$out" | grep -oE '[0-9]+ [A-Za-z0-9_-]+ checks:' | head -1 | awk '{print $1}')
  else
    ran=$(printf '%s' "$out" | grep -oE '[0-9]+ passed' | tail -1 | awk '{print $1}')
  fi
  # Only ever applied to a gate that would otherwise be reported PASS. The first version
  # ran unconditionally and rewrote "1 failed, 14 passed" into "declared 15 tests, ran 14",
  # which buried a real assertion failure under a bookkeeping message -- strictly worse than
  # no guard, because the reader goes looking for a skipped test instead of a broken one.
  if [ "$verdict" = "PASS" ] && [ -n "$ran" ] && [ "$declared" -gt 0 ] 2>/dev/null && [ "$ran" -lt "$declared" ]; then
    pass=$((pass - 1))
    verdict="FAIL (declared $declared tests, ran $ran)"
    fail=$((fail + 1))
    printf 'declared=%s ran=%s file=%s\n---\n%s\n' "$declared" "$ran" "$f" "$out" \
      >> "$FAILF"
  fi
  # A child of a parallel dispatch keeps its verdict to its result file: printing here too would put
  # every gate on the log twice, and a log with duplicates cannot be diffed against a serial sweep.
  [ "$ONE_MODE" = 1 ] || printf '%-42s %-14s %s %s\n' "$base" "$verdict" "($how)" "${n:-}"
  NOW_NS=$(date +%s%N)
  SECS=$(awk -v a="$T0" -v b="$NOW_NS" 'BEGIN{printf "%.1f", (b-a)/1e9}')
  [ "$ONE_MODE" = 1 ] || printf '%s %s\n' "$SECS" "$base" >> "$TIMES"
  if [ $((NOW_NS - T0)) -ge 30000000000 ]; then
    printf '    ^ %ss -- slow; name this file to re-run just this one\n' "$SECS"
  fi
  if [ "$verdict" = PASS ] && [ "$ONE_MODE" = 0 ]; then cache put "$base"; fi
  if [ "$ONE_MODE" = 1 ]; then
    # One line per gate for the parent to aggregate: interleaved stdout from N children is unreadable
    # and a concurrent JSON cache write is a corrupt cache, so children only write their own file.
    printf '%s|%s|%s|%s|%s\n' "$base" "$verdict" "$how" "${n:-}" "$SECS" \
      > "$RES_DIR/$base.res"
    exit 0
  fi
done
fi

WALL=$(awk -v a="$START_NS" -v b="$(date +%s%N)" 'BEGIN{printf "%.0f", (b-a)/1e9}')
PROBE_NOTE=" (includes the environment probes)"
echo
# A cached sweep used to read "gates: 0 pass, 0 fail, ... 44 cached-skip", which looks like nothing
# passed when it means nothing was re-run. Count them together and label the split, so the line
# says how much was measured now and how much is inherited from a PASS at this fingerprint.
echo "gates: $((pass + cached)) pass ($pass measured now, $cached inherited from a PASS at this fingerprint), $fail fail, $notrun produced no verdict, $excl excluded by design"
echo "wall: ${WALL}s${PROBE_NOTE}   code fingerprint: $FP"
if [ -s "$TIMES" ]; then
  echo "slowest: $(sort -rn "$TIMES" | head -3 | awk '{printf "%s=%ss ", $2, $1}')"
fi
if [ "$cached" -gt 0 ]; then
  echo "Skips are valid for CODE at this fingerprint only. Anything outside the tree (a venv,"
  echo "ROCM_PATH, an env default) needs --force."
fi
# Report every category BEFORE the failure exit: a red gate must not suppress the no-verdict
# names, because the suppression is what let a silent gate survive two sweeps.
if [ "$notrun" -gt 0 ]; then
  # Named, always. A single shared count with the exclusions is how a gate that never reports
  # a verdict survives two sweeps unnoticed.
  echo "no verdict from:$(printf '%s' "$NOTRUN_NAMES" | tr ' ' '\n' | grep -v '^$' | tr '\n' ' ')"
  echo "Those gates ran and said nothing verdict-shaped. That is a hole in the evidence, not a"
  echo "pass: a gate cannot be counted as protection until it prints GATE: PASS or"
  echo "GATE: FAIL (n checks)."
  [ -s "$FAILF" ] && echo "captured output: $FAILF"
fi
if [ "$excl" -gt 0 ]; then
  # Not a hole -- a choice, named. These need all 8 GPUs and are run by hand on a quiet box.
  echo "excluded by design:$(printf '%s' "$EXCL_NAMES" | tr ' ' '\n' | grep -v '^$' | tr '\n' ' ')"
fi
if [ "$fail" -gt 0 ]; then
  echo "FAILURES captured in $FAILF -- read them; a red gate is a finding, not something to"
  echo "re-run until it goes green."
  exit 1
fi
exit 0
