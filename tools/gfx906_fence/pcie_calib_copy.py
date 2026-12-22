#!/usr/bin/env python3
"""Move a known volume across one PCIe link, in a chosen direction, and report the achieved rate.

Used by `tests/gfx906_pcie_bw.py` to calibrate the sysfs `pcie_bw` counter against traffic whose volume
and direction are not in question. Kept separate from the test so the transfer can be run while the
sampler is sampling a different process' view of the same link.
"""
import sys
import time

import torch  # requires the venv python; the caller skips this test if it cannot import

dev = "cuda:0"
mode = sys.argv[1] if len(sys.argv) > 1 else "d2h"
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
n = 64 << 20

h = torch.empty(n, dtype=torch.uint8, pin_memory=True)  # pinned: a real DMA transfer, not a staged copy
d = torch.empty(n, dtype=torch.uint8, device=dev)
torch.cuda.synchronize()
t0, nb = time.time(), 0
while time.time() - t0 < secs:
    if mode == "h2d":
        d.copy_(h, non_blocking=True)
    else:
        h.copy_(d, non_blocking=True)
    torch.cuda.synchronize()
    nb += n
dt = time.time() - t0
print(f"CALIB {mode} bytes={nb} secs={dt:.3f} rate={nb / dt:.0f} B/s", flush=True)
