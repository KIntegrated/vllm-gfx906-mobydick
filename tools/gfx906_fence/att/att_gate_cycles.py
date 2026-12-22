"""What a window does that the toy gate does not: bracket MANY decode steps, one begin/end cycle per
step, on a queue HIP owns, thousands of times. A single successful bracket proves the plumbing; it does
not prove the cycle is repeatable, and an unrecoverable queue wedge mid-window is the worst way to learn
that. So: repeat the cycle and require records from EVERY cycle, not an aggregate.

Two traps this harness paid for, both recorded here so nobody re-pays them:

1. ORDER. The HIP compute queue is created lazily on first device use, so any CUDA work must happen
   before arming, or the trace attaches to a queue that never runs kernels.
2. SIGNATURE. att_init(se_mask, target_cu, sentinel, buffer_mb) -- qidx is an att_begin argument and is
   NOT part of att_init. Passing (qidx, se_mask, target_cu, ...) silently yields se_mask=0, which
   produces zero wave records from real work while every return code says success.
"""
import ctypes
import os
import sys
import torch

mode = sys.argv[1] if len(sys.argv) > 1 else "graph"

# Trap 1: warm the context so a compute queue exists before we arm.
torch.zeros(1, device="cuda")
torch.cuda.synchronize()

lib = ctypes.CDLL(None)
lib.att_init.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
lib.att_begin.argtypes = [ctypes.c_int]
lib.att_begin.restype = ctypes.c_int
lib.att_end.argtypes = [ctypes.c_char_p]
lib.att_end.restype = ctypes.c_int

CYCLES = int(os.environ.get("ATT_CYCLES", "20"))
WORK_PER_CYCLE = int(os.environ.get("ATT_WORK_PER_CYCLE", "5"))
qidx = int(os.environ.get("ATT_QIDX", "0"))
# Trap 2: positional order read off the working caller (att_work.py), not inferred.
lib.att_init(int(os.environ.get("ATT_SE_MASK", "1"), 0),
             int(os.environ.get("ATT_TARGET_CU", "0")), -1,
             int(os.environ.get("ATT_BUFFER_MB", "32")))

x = torch.randn(512, 512, device="cuda")


def work():
    return torch.relu(x @ x) * 1e-3


graph = None
if mode == "graph":
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        y0 = work()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y1 = work()

refused = []
for i in range(CYCLES):
    rc_b = lib.att_begin(qidx)
    if rc_b not in (0, -8):
        # An arm failure is not a skipped sample: it means nothing after this point is measured, so the
        # run must be reported as a failure rather than as 20 cycles that happened to be empty.
        refused.append((i, rc_b))
        print(f"[cycles] cycle={i} ARM REFUSED rc={rc_b} -> aborting harness", flush=True)
        break
    for _ in range(WORK_PER_CYCLE):
        if graph is None:
            y = work()
        else:
            graph.replay()
    torch.cuda.synchronize()
    rc_e = lib.att_end(b"cycle%d" % i)
    print(f"[cycles] cycle={i} begin_rc={rc_b} end_rc={rc_e}", flush=True)

print(f"[cycles] MODE={mode} cycles={CYCLES} arm_refusals={len(refused)} {refused[:3]}", flush=True)
print("[cycles] the log, not this line, decides the verdict: every cycle needs its own record block",
      flush=True)
