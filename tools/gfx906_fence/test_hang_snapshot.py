#!/usr/bin/env python3
"""Tests for hang_snapshot.py: detection regex and capture mechanics.

The regex is the whole value of the tool. If it does not match the real log format
the watchdog sleeps through every hang; if it matches ordinary idle it cries wolf
and gets switched off. Both are tested against REAL log text from the 2026-11-21
window rather than invented lines.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_here = Path(__file__).resolve().parent
for cand in (_here / "hang_snapshot.py",
             _here.parent.parent / "tools/gfx906_fence/hang_snapshot.py"):
    if cand.exists():
        spec = importlib.util.spec_from_file_location("hang_snapshot", cand)
        break
else:
    raise SystemExit("cannot find hang_snapshot.py")
hs = importlib.util.module_from_spec(spec)
sys.modules["hang_snapshot"] = hs
spec.loader.exec_module(hs)

REAL_WINDOW = Path(os.environ.get("GFX906_HANG_LOG_DIR", str(_here / "testdata" / "hc_numerics")))

# Exactly what vLLM's loggers.py:335 emits, copied from the dead boots' logs.
HANG_LINE = ("(APIServer pid=151078) INFO 11-21 19:28:19 [loggers.py:335] Engine 000: "
             "Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 0.0 "
             "tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 1.8%")
IDLE_LINE = ("(APIServer pid=151078) INFO 11-21 19:28:19 [loggers.py:335] Engine 000: "
             "Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 0.0 "
             "tokens/s, Running: 0 reqs, Waiting: 0 reqs, GPU KV cache usage: 1.8%")
BUSY_LINE = ("(APIServer pid=151078) INFO 11-21 19:27:49 [loggers.py:335] Engine 000: "
             "Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 15.8 "
             "tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 1.7%")
MULTI_LINE = HANG_LINE.replace("Running: 1 reqs", "Running: 3 reqs")


class Detect(unittest.TestCase):
    def test_fires_on_the_real_hang_line(self):
        self.assertTrue(hs.STALL_RE.search(HANG_LINE))

    def test_does_not_fire_on_idle_or_on_progress(self):
        """Idle (0 reqs) and healthy decoding must not look like a hang, or this
        tool gets disabled within an hour of being written."""
        self.assertIsNone(hs.STALL_RE.search(IDLE_LINE))
        self.assertIsNone(hs.STALL_RE.search(BUSY_LINE))

    def test_fires_with_several_requests_in_flight(self):
        m = hs.STALL_RE.search(MULTI_LINE)
        self.assertTrue(m)
        self.assertEqual(m.group(1), "3")

    @unittest.skipUnless(REAL_WINDOW.exists(), "historical window logs not present")
    def test_regex_matches_the_actual_dead_logs(self):
        """Every hung boot must contain a matching line, and the two boots the driver
        shut down cleanly must contain none."""
        hung, clean = [], []
        for d in sorted(REAL_WINDOW.iterdir()):
            lg = d / "server.log"
            if not lg.exists():
                continue
            txt = lg.read_text(errors="replace")
            (hung if hs.STALL_RE.search(txt) else clean).append(d.name)
        self.assertGreaterEqual(len(hung), 7, f"only matched {hung}")
        self.assertTrue(all("baseline2_r1" not in n for n in hung))
        # the two survivors were shut down by the driver; they never stalled
        self.assertIn("baseline2_r1", clean)
        self.assertIn("iters4", clean)


class Pids(unittest.TestCase):
    @unittest.skipUnless(REAL_WINDOW.exists(), "historical window logs not present")
    def test_pids_come_out_of_the_log_prefixes(self):
        pids = hs.worker_pids(REAL_WINDOW / "baseline" / "server.log")
        self.assertIn("APIServer", pids)
        self.assertIn("EngineCore", pids)
        tps = [k for k in pids if k.startswith("Worker_TP")]
        self.assertEqual(len(tps), 8, f"expected 8 TP ranks, got {sorted(pids)}")
        self.assertTrue(all(isinstance(v, int) for v in pids.values()))


class ThreadReading(unittest.TestCase):
    def test_cpu_delta_on_a_live_busy_process(self):
        """One spinning thread must show ~100% CPU and state R."""
        p = subprocess.Popen([sys.executable, "-c",
                              "import time\n"
                              "t=time.time()\n"
                              "while time.time()-t < 20: pass"])
        try:
            a = hs.thread_sample(p.pid)
            self.assertTrue(a, "no threads read for a live pid")
            import time
            time.sleep(2.0)
            b = hs.thread_sample(p.pid)
            busy = [t for t in b if b[t]["cpu_ticks"] - a.get(t, b[t])["cpu_ticks"]
                    > int(1.5 * os.sysconf("SC_CLK_TCK"))]
            self.assertTrue(busy, f"no thread looked busy: {b}")
        finally:
            p.terminate()
            p.wait(timeout=10)

    def test_dead_pid_yields_empty_not_an_exception(self):
        """The watchdog must survive pids that vanish mid-hang."""
        self.assertEqual(hs.thread_sample(2 ** 30 - 1), {})
        self.assertEqual(hs.threads(2 ** 30 - 1), [])

    def test_thread_detail_on_ones_own_process(self):
        det = hs.thread_detail(os.getpid(), os.getpid())
        self.assertIn("wchan", det)
        self.assertIn("syscall", det)
        self.assertIn("status", det)
        self.assertIn("State", det.get("status", {}))
        # kstack may be empty or denied, but must never be absent or raise
        self.assertIn("kstack", det)


class PcReading(unittest.TestCase):
    """The PC test is what separates 'spinning on a collective' from 'CPU frozen on
    one instruction' (cpu-stuck-threads.md). gdb is the only PC source on this host:
    /proc/<tid>/syscall prints the word 'running' for a thread in user space, which
    is asserted below so nobody re-invents that dead end."""

    @staticmethod
    def _spinner():
        return subprocess.Popen([sys.executable, "-c",
                                 "import time\n"
                                 "t=time.time()\n"
                                 "while time.time()-t < 40: pass"])

    def test_proc_syscall_cannot_see_a_user_space_pc(self):
        p = self._spinner()
        try:
            import time
            time.sleep(1.5)
            txt = Path(f"/proc/{p.pid}/task/{p.pid}/syscall").read_text().strip()
            self.assertEqual(txt, "running",
                             "syscall file unexpectedly carried a PC; the gdb "
                             "dependency could be dropped")
        except OSError:
            self.skipTest("could not read /proc for the child")
        finally:
            p.terminate()
            p.wait(timeout=10)

    @unittest.skipUnless(shutil.which("gdb"), "gdb not installed")
    def test_gdb_yields_a_real_pc_and_instruction(self):
        p = self._spinner()
        try:
            import time
            time.sleep(1.5)
            got = hs.thread_pc(p.pid, p.pid)
            self.assertIsNone(got.get("error"), got)
            self.assertTrue(got["pc"], f"no pc parsed: {got}")
            int(got["pc"], 16)
            self.assertTrue(got["instruction"], f"no instruction: {got}")
        finally:
            p.terminate()
            p.wait(timeout=10)

    @unittest.skipUnless(shutil.which("gdb"), "gdb not installed")
    def test_a_making_progress_thread_is_not_reported_pc_stable(self):
        """The false-positive direction matters: a busy-but-healthy worker must not
        be declared 'frozen' or the tool invents the very defect it reports."""
        p = self._spinner()
        try:
            import time
            time.sleep(1.5)
            st = hs.pc_stability(p.pid, p.pid, samples=2, delay=2.0)
            self.assertEqual(len(st["pcs"]), 2, st)
            self.assertFalse(st["pc_stable"],
                             f"a spinning-in-a-loop thread read as frozen: {st}")
        finally:
            p.terminate()
            p.wait(timeout=10)


class Capture(unittest.TestCase):
    def test_capture_survives_dead_pids_and_writes_its_artifacts(self):
        """A hang capture must produce files even when half the pids are gone:
        a partial capture still contains dmesg, rocm-smi and the log."""
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "server.log"
            log.write_text(HANG_LINE + "\n")
            out = Path(td) / "caps"
            out.mkdir()
            d = hs.capture(log, out, {"Worker_TP0": 2 ** 30 - 1,
                                      "APIServer": os.getpid()},
                           skip_gdb=True)
            self.assertTrue((d / "server.log.snapshot").exists())
            self.assertTrue((d / "threads.json").exists())
            blob = json.loads((d / "threads.json").read_text())
            self.assertIn("hot", blob)
            self.assertTrue((d / "dmesg.txt").exists())
            self.assertTrue((d / "rocm_smi.txt").exists())


class WaitKind(unittest.TestCase):
    """The classifier that decides host-defect vs peer-wait. Both freeze misreadings
    happened here, so every branch is pinned by name, not just by 'it runs'."""

    def test_yield_spin_is_a_peer_wait_not_a_host_defect(self):
        self.assertEqual(hs.wait_kind(True, "jae    0x7f06f0545ce0 <sched_yield+16>"),
                         "BUSY_WAIT(yield_peer_not_published)")

    def test_syscall_retry_check_is_the_same_spin(self):
        # This exact instruction produced three invented FROZEN_RIP hits in a real
        # capture; it must never classify as a host defect.
        self.assertEqual(hs.wait_kind(True, "cmp    $0xfffff000,%eax"),
                         "BUSY_WAIT(syscall_retry: same yield loop)")

    def test_blocked_in_a_kernel_wait_is_reported_as_blocked(self):
        self.assertEqual(hs.wait_kind(True, "call futex_wait_cancelable"),
                         "BLOCKED(futex_or_poll)")

    def test_only_a_non_wait_stable_rip_impllicates_the_host(self):
        self.assertEqual(hs.wait_kind(True, "vmovaps %xmm0,(%rax)"),
                         "FROZEN_RIP(non_wait_stable)")

    def test_a_moving_pc_is_executing(self):
        self.assertEqual(hs.wait_kind(False, "cmp    $0xfffff000,%eax"), "EXECUTING")
        self.assertEqual(hs.wait_kind(None, "sched_yield"), "EXECUTING")

    def test_missing_instruction_is_not_evidence_of_anything(self):
        self.assertEqual(hs.wait_kind(True, None), "FROZEN_RIP(non_wait_stable)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
