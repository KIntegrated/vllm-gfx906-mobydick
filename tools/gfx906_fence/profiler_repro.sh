#!/usr/bin/env bash
# 30-second, bootless repro for "rocprofv3 writes nothing". One GPU, no vLLM, no window.
# See docs/gfx906/glm53-flash.md for what this has already ruled out.
# Run from anywhere EXCEPT /tmp: a stray /tmp/*.py can shadow stdlib imports (it did, twice).
set -uo pipefail
D=${1:-$HOME/probe_tmp}
mkdir -p "$D" && cd "$D" || exit 1
cat > tiny_mm.py <<'PY'
import torch
a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
b = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
for _ in range(5): c = a @ b
torch.cuda.synchronize(); print("did work:", float(c.sum()))
PY
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$HERE/../gfx906_debian/env.sh" ] && . "$HERE/../gfx906_debian/env.sh" >/dev/null 2>&1
BIN=$HOME/local/rocprofiler-sdk/bin/rocprofv3
echo "== control: the app alone (if this is slow/fails, the tool is not your problem) =="
timeout 240 python3 tiny_mm.py; echo "  app exit=$?"
echo "== under rocprofv3 --kernel-trace =="
rm -rf out && mkdir out
timeout 400 "$BIN" --kernel-trace -f csv -d out -- python3 tiny_mm.py 2>&1 | grep -vE "simple_timer" | tail -2
n=$(find out -type f | wc -l)
echo "  output files: $n"
[ "$n" -eq 0 ] && echo "  REPRODUCED: tool exits 0, opens no output file, collects nothing"
