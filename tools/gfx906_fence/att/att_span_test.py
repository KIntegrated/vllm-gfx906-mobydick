"""Span bracketing: ONE begin/end around many replays, which is the shape that passes reliably, versus
per-step brackets which deliver on the first cycle and then go quiet. Per-step boundaries then come from
the records themselves (a marker kernel per step, or the known per-step node count from the graph
inventory), not from re-arming the engine.

Reports the two numbers a window needs: records captured for the span, and how many trace-buffer bytes
that took -- because buffer sizing is a host-RAM question on this box, not a formality.
"""
import ctypes, os, torch
torch.zeros(1, device="cuda"); torch.cuda.synchronize()
lib = ctypes.CDLL(None)
lib.att_init.argtypes=[ctypes.c_int]*3+[ctypes.c_uint]
lib.att_begin.argtypes=[ctypes.c_int]; lib.att_begin.restype=ctypes.c_int
lib.att_end.argtypes=[ctypes.c_char_p]; lib.att_end.restype=ctypes.c_int
REPLAYS = int(os.environ.get("ATT_REPLAYS","40"))
lib.att_init(int(os.environ.get("ATT_SE_MASK","1"),0), int(os.environ.get("ATT_TARGET_CU","0")), -1,
             int(os.environ.get("ATT_BUFFER_MB","32")))
x = torch.randn(512,512,device="cuda")
def work(): return torch.relu(x@x)*1e-3
s=torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): work()
torch.cuda.current_stream().wait_stream(s)
g=torch.cuda.CUDAGraph()
with torch.cuda.graph(g): work()
rc=lib.att_begin(int(os.environ.get("ATT_QIDX","0")))
print(f"[span] begin rc={rc} replays={REPLAYS}", flush=True)
for _ in range(REPLAYS): g.replay()
torch.cuda.synchronize()
print(f"[span] end rc={lib.att_end(b'span')}", flush=True)
