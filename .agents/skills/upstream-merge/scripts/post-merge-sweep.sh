#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
#
# Post-merge static sweep for the gfx906 fork. Run from anywhere inside the repo.
#
#   .agents/skills/upstream-merge/scripts/post-merge-sweep.sh [--imports]
#
# Checks (cheap -> slower):
#   1. no conflict markers anywhere in tracked files
#   2. tree-wide ruff F821 (undefined names) + F811 (redefinitions)
#   3. in-memory syntax compile of vllm/, tools/, tests/, benchmarks/ (no .pyc
#      writes, so it does not trip over root-owned __pycache__ dirs). While a
#      merge is open, files still carrying markers are excluded from 2-4 so the
#      signal is about files that were actually resolved.
#   4. duplicate top-level def/class scan over the files git flagged as conflicted
#   5. staging completeness while a merge is open: an edit made to a file that is
#      NOT in the conflict list (e.g. the new home of a file upstream moved) is
#      invisible to a staging loop that iterates that list
#   6. optional: import a set of merge-sensitive modules by name
#
# Exit non-zero on: conflict markers, any F821, a compile error, an unstaged edit
# outside the conflict list, or a failed --imports import. F811 and duplicate defs
# are reported but do not fail (they are sometimes pre-existing upstream; check
# attribution before deleting).
set -u

REPO=$(git rev-parse --show-toplevel 2>/dev/null) || {
  echo "not inside a git repo" >&2
  exit 2
}
cd "$REPO" || exit 2
PY="$REPO/.venv/bin/python"
RUFF=("$PY" -m ruff)
fail=0

echo "== 1. conflict markers"
if git grep -nE '^(<<<<<<<|>>>>>>>)' -- . >/tmp/pm-conflict-markers.txt 2>/dev/null; then
  echo "FAIL: conflict markers present:"; cat /tmp/pm-conflict-markers.txt; fail=1
else
  echo "ok"
fi
# Paths still carrying markers. Checks 2-4 exclude them: while a merge is open an
# unresolved file is *expected* to be broken, and that noise hides a broken
# resolution. Leave the list empty when the merge is closed.
git grep -lE '^<<<<<<<' -- . 2>/dev/null | sort -u >/tmp/pm-marked.txt
[ -s /tmp/pm-marked.txt ] && \
  echo "   (merge open: $(wc -l < /tmp/pm-marked.txt) file(s) still with markers - excluded from checks 2-4)"
true

echo "== 2. ruff F821 (undefined names)"
if ! "${RUFF[@]}" check --select F821 --output-format concise vllm/ tests/ \
      >/tmp/pm-f821-raw.txt 2>&1; then
  # Files still carrying markers are expected to fail while the merge is open;
  # drop them so the signal is about files that were actually RESOLVED.
  awk -v m=/tmp/pm-marked.txt 'NR==FNR { skip[$0]; next }
      /^Found [0-9]+ error/ { next }
      { p=$0; sub(/:.*/, "", p) } !(p in skip)' /tmp/pm-marked.txt /tmp/pm-f821-raw.txt \
    > /tmp/pm-f821.txt
  if [ -s /tmp/pm-f821.txt ]; then
    echo "FAIL: undefined names:"; cat /tmp/pm-f821.txt; fail=1
  else
    echo "ok ($(wc -l < /tmp/pm-marked.txt) marker file(s) excluded)"
  fi
else
  echo "ok"
fi

echo "== 3. ruff F811 (redefinitions)"
if ! "${RUFF[@]}" check --select F811 --output-format concise vllm/ tests/ \
      >/tmp/pm-f811-raw.txt 2>&1; then
  awk -v m=/tmp/pm-marked.txt 'NR==FNR { skip[$0]; next }
      /^Found [0-9]+ error/ { next }
      { p=$0; sub(/:.*/, "", p) } !(p in skip)' /tmp/pm-marked.txt /tmp/pm-f811-raw.txt \
    > /tmp/pm-f811.txt
  if [ -s /tmp/pm-f811.txt ]; then
    echo "WARN (check attribution; pre-existing upstream is possible):"
    cat /tmp/pm-f811.txt
  else
    echo "ok"
  fi
else
  echo "ok"
fi

echo "== 4. syntax compile vllm/ tools/ tests/ benchmarks/ (in memory)"
if ! PM_MARKED=/tmp/pm-marked.txt "$PY" - >/tmp/pm-compile.txt 2>&1 <<'PYEOF'
import os
import pathlib
import sys

skip = set(
    filter(None, open(os.environ.get("PM_MARKED", "/dev/null")).read().split("\n"))
)
bad = []
for root in ("vllm", "tools", "tests", "benchmarks"):
    for p in sorted(pathlib.Path(root).rglob("*.py")):
        if str(p) in skip:
            continue
        try:
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
        except SyntaxError as e:
            bad.append(f"{p}:{e.lineno}: {e.msg}")
        except (UnicodeDecodeError, OSError):
            pass
print("\n".join(bad) if bad else "ok")
sys.exit(1 if bad else 0)
PYEOF
then
  echo "FAIL: syntax errors:"; cat /tmp/pm-compile.txt; fail=1
else
  echo "ok"
fi

echo "== 5. duplicate top-level defs in conflicted files"
# /tmp/conflicts.txt is produced by the skill's step-0 command; fall back to the
# files git currently reports as unmerged if it is absent.
CONFLICTS=/tmp/conflicts.txt
if [ ! -s "$CONFLICTS" ]; then
  git diff --name-only --diff-filter=U > "$CONFLICTS" 2>/dev/null || true
fi
if [ -s "$CONFLICTS" ]; then
  while read -r f; do
    [ -f "$f" ] || continue
    dup=$(grep -oE '^(def|class) [A-Za-z_][A-Za-z0-9_]*' "$f" 2>/dev/null | sort | uniq -d)
    [ -n "$dup" ] && echo "WARN $f: $dup"
  done < "$CONFLICTS"
  echo "(done)"
else
  echo "no conflict list (run the skill's step-0 command to populate $CONFLICTS)"
fi

echo "== 6. staging completeness (edits outside the conflict list)"
if [ -f .git/MERGE_HEAD ]; then
  unstaged=$(git diff --name-only --diff-filter=ACMR 2>/dev/null | sort -u)
  if [ -z "$unstaged" ]; then
    echo "ok"
  else
    echo "unstaged while a merge is open (stage these; a resolution is not done until it is staged):"
    echo "$unstaged" | sed 's/^/  /'
    if [ -s "$CONFLICTS" ]; then
      hidden=$(comm -23 <(echo "$unstaged") <(sort -u "$CONFLICTS"))
      if [ -n "$hidden" ]; then
        echo "FAIL: edited outside the conflict list and not staged:"
        echo "$hidden" | sed 's/^/  /'
        fail=1
      fi
    fi
  fi
else
  echo "no merge in progress (skipped)"
fi

echo "== 7. no conflicted content was staged (a marker-bearing blob reads as resolved)"
# Resolving clears a path from the unmerged list, so `git add <dir>` mid-merge can
# stage a file that *still holds markers* and silently mark it done. The merge
# commit then contains conflict markers, which no worktree-only check sees.
if [ -f .git/MERGE_HEAD ]; then
  staged_bad=$(git ls-files -s | while read -r _ hash _ path; do
    git cat-file blob "$hash" 2>/dev/null | grep -q '^<<<<<<< ' && echo "$path"
  done)
  if [ -z "$staged_bad" ]; then
    echo "ok"
  else
    echo "FAIL: staged blob still contains conflict markers:"
    echo "$staged_bad" | sed 's/^/  /'
    fail=1
  fi
else
  echo "no merge in progress (skipped)"
fi

echo "== 8. config methods removed by the merge but still called"
# Catches a fork call site that references an upstream-removed API when the two
# sides of the removal live in different files (invisible to marker grep and to
# ruff). Real case: v0.35.0 removed SpeculativeConfig.use_eagle() while the
# fork's arg_utils.py still called it -> AttributeError on any hybrid + spec
# serve. Only runs while a merge is open (ours = HEAD, theirs = the worktree).
if [ -f .git/MERGE_HEAD ]; then
  # shellcheck disable=SC2016
  if ! "$PY" - <<'PYEOF'
import pathlib
import re
import subprocess
import sys

CONFIG_FILES = [
    "vllm/config/speculative.py",
    "vllm/config/cache.py",
    "vllm/config/vllm.py",
    "vllm/config/attention.py",
    "vllm/config/scheduler.py",
    "vllm/config/model.py",
]

def methods(text: str) -> set[str]:
    found = set(re.findall(r"^    def ([a-z][a-z_0-9]*)\(", text, re.M))
    return found - {"__init__"}

ours = subprocess.run(
    ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
).stdout.strip()
bad = []
for f in CONFIG_FILES:
    path = pathlib.Path(f)
    if not path.exists():
        continue
    before = subprocess.run(
        ["git", "show", f"{ours}:{f}"], capture_output=True, text=True
    ).stdout
    if not before:
        continue
    for m in sorted(methods(before) - methods(path.read_text())):
        # A literal '.' before the call: an unescaped dot matches the space in
        # prose such as "removed use_eagle()", which is a false positive.
        out = subprocess.run(
            ["grep", "-rn", rf"\\.{m}\\(", "--include=*.py", "vllm/", "benchmarks/", "tests/"],
            capture_output=True,
            text=True,
        ).stdout
        hits = [
            line
            for line in out.splitlines()
            if ".pyc" not in line
            and f"    def {m}(" not in line
            and not line.lstrip().startswith("#")
            and " #" not in line.split(":", 2)[-1]
        ]
        if hits:
            bad.append((f, m, hits))

if bad:
    print("removed config methods with surviving call sites:")
    for f, m, hits in bad:
        print(f"  {f}: {m}()")
        for line in hits[:3]:
            print(f"      {line.strip()}")
    sys.exit(1)
print("ok")
PYEOF
  then
    echo "FAIL: port the call site to the new API (or confirm it is dead code)"
    fail=1
  fi
else
  echo "no merge in progress (skipped)"
fi

if [ "${1:-}" = "--imports" ]; then
  echo "== 8. import smoke (merge-sensitive modules)"
  # shellcheck disable=SC2016
  if ! HIP_VISIBLE_DEVICES=0 FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
      "$PY" - <<'PYEOF'
import vllm  # noqa: F401
import vllm.config.attention  # noqa: F401
import vllm.config.vllm  # noqa: F401
import vllm.envs  # noqa: F401
import vllm.model_executor.layers.fused_moe.oracle.int_wna16  # noqa: F401
import vllm.model_executor.layers.utils  # noqa: F401
import vllm.model_executor.kernels.linear.mixed_precision  # noqa: F401
import vllm.model_executor.layers.quantization.auto_awq  # noqa: F401
import vllm.model_executor.layers.quantization.auto_gptq  # noqa: F401
import vllm.models.minimax_m3.amd.ops.index_topk  # noqa: F401
import vllm.models.minimax_m3.common.ops.index_topk  # noqa: F401
import vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse  # noqa: F401
import vllm.v1.sample.ops.topk_topp_sampler  # noqa: F401
print("imports ok")
PYEOF
  then
    echo "FAIL: import smoke"; fail=1
  fi
fi

echo
if [ "$fail" -eq 0 ]; then
  echo "post-merge sweep: PASS"
else
  echo "post-merge sweep: FAIL (see above)"
fi
exit "$fail"
