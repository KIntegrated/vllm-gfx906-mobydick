"""Bounded workload driven by the ATT collector (att_collector.so, LD_PRELOADed).

Not in /tmp: a stray /tmp/torch.py shadowed real torch on this box and made a profiler report a
clean run of a crash.

The collector is called through CDLL(None): the preloaded shim's symbols are in the global
namespace, so ctypes resolves them without a second dlopen.  att_begin()/att_end() bracket the
traced window from the same thread that submits the work, which is what keeps the queue insert
away from HIP's producer index.
"""
import sys
import ctypes
import time

import torch

mode = sys.argv[1] if len(sys.argv) > 1 else "eager"
qidx = int(sys.argv[2]) if len(sys.argv) > 2 else 0

lib = ctypes.CDLL(None)
lib.att_init.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
lib.att_init.restype = None
lib.att_begin.argtypes = [ctypes.c_int]
lib.att_begin.restype = ctypes.c_int
lib.att_end.argtypes = [ctypes.c_char_p]
lib.att_end.restype = ctypes.c_int

N = int(8)
dev = "cuda"
print(f"[work] device={torch.cuda.get_device_name(0)} mode={mode}", flush=True)

# A real allocation first: it is what makes HIP create its compute queues (which the shim records).
x = torch.randn(1024, 1024, device=dev)
y = torch.randn(1024, 1024, device=dev)
z = torch.zeros(1024, 1024, device=dev)
torch.cuda.synchronize()


def body(tag):
    global x, z
    for _ in range(N):
        z = torch.relu(x @ y) * 1e-3
        x = z + y
    s = x.sum()
    torch.cuda.synchronize()
    return float(s)


if mode == "graph":
    # Capture first, outside the traced window: capture itself dispatches nothing traceable.
    s_side = torch.cuda.Stream()
    s_side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_side):
        body("warmup")
    torch.cuda.current_stream().wait_stream(s_side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        z = torch.relu(x @ y) * 1e-3
    torch.cuda.synchronize()
    print("[work] graph captured", flush=True)

import os
se_mask = int(os.environ.get("ATT_SE_MASK", "1"), 0)
target_cu = int(os.environ.get("ATT_TARGET_CU", "0"))
buffer_mb = int(os.environ.get("ATT_BUFFER_MB", "32"))
lib.att_init(se_mask, target_cu, -1, buffer_mb)
rc = lib.att_begin(qidx)
print(f"[work] att_begin(qidx={qidx}) rc={rc}", flush=True)
if rc in (0, -8):
    t0 = time.time()
    if mode == "graph":
        for _ in range(N):
            g.replay()
        torch.cuda.synchronize()
        out = float(z.sum())
    else:
        out = body("eager")
    print(f"[work] {mode} phase done out={out:.3f} in {time.time()-t0:.3f}s", flush=True)
else:
    print(f"[work] SKIPPED workload: collector refused to arm (rc={rc})", flush=True)
rc2 = lib.att_end(mode.encode())
print(f"[work] att_end rc={rc2}", flush=True)
