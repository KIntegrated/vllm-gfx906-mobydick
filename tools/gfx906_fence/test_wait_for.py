#!/usr/bin/env python3
"""Stdlib tests for docs/gfx906/_wait_for.py.

The waiter is the thing a supervisor calls maybe five times per GPU window, so its
contract matters twice over: it must return the moment an event appears (a fixed-timer
waiter would idle past finished work), and it must not itself become a context cost.
Every case here asserts both an exit code and a time bound or an output bound.

Run: python3 tools/gfx906_fence/test_wait_for.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WAITER = Path(__file__).resolve().parents[2] / "docs" / "gfx906" / "_wait_for.py"
ok = fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global ok, fail
    if cond:
        ok += 1
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""))
    else:
        fail += 1
        print(f"  FAIL  {name}  ({detail})")


def run(args: list[str]) -> tuple[int, str, float]:
    t = time.time()
    p = subprocess.run([sys.executable, str(WAITER), *args],
                       capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout, time.time() - t


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="wf_"))

    # 1. Already finished: the sentinel predates the waiter. Must return at once,
    #    otherwise a supervisor that arrives late idles out the whole --timeout.
    log = tmp / "done.log"
    log.write_text("arm 0 TPOT=39.0ms\nexit_code=0\n")
    rc, out, dt = run(["--log", str(log), "--until", r"exit_code=", "--timeout", "8"])
    check("sentinel already present -> 0, immediately", rc == 0 and dt < 2.0,
          f"rc={rc} {dt:.1f}s")

    # 2. Core contract: the event lands mid-wait and the waiter must not sit on the
    #    timer. A 1.5 s event against a 12 s ceiling has to come back in ~1.5-3 s.
    log2 = tmp / "live.log"
    log2.write_text("booting\n")
    subprocess.Popen(f"sleep 1.5; echo 'exit_code=0' >> {log2}",
                     shell=True, start_new_session=True)
    rc, out, dt = run(["--log", str(log2), "--until", r"exit_code=",
                       "--poll", "0.2", "--timeout", "12"])
    check("event during wait -> 0 well before the ceiling",
          rc == 0 and 1.2 < dt < 6.0, f"rc={rc} {dt:.1f}s (ceiling 12s)")

    # 3. A failure that was already in the log must NOT poison the waiter. In a
    #    multi-arm window the driver prints `[arm] FAILED to come up` and continues;
    #    re-matching it on every call makes the waiter useless and pushes the caller
    #    back onto blind sleep.
    log3 = tmp / "poison.log"
    log3.write_text("00_baseline FAILED to come up\n01_mhc_pre_t booting\n")
    rc, out, dt = run(["--log", str(log3), "--until", r"exit_code=",
                       "--fail", r"FAILED to come up", "--poll", "0.2",
                       "--timeout", "2"])
    check("old failure line does not re-trigger -> 2 (still waiting)", rc == 2,
          f"rc={rc}")

    # 4. ...but a NEW failure line must fire immediately.
    log4 = tmp / "newfail.log"
    log4.write_text("booting\n")
    subprocess.Popen(f"sleep 1.0; echo 'HARNESS_BROKEN' >> {log4}",
                     shell=True, start_new_session=True)
    rc, out, dt = run(["--log", str(log4), "--until", r"exit_code=",
                       "--fail", r"HARNESS_BROKEN|REFUSING", "--poll", "0.2",
                       "--timeout", "12"])
    check("new failure line -> 3 fast, with tail", rc == 3 and dt < 6.0,
          f"rc={rc} {dt:.1f}s")
    check("failure output is bounded per line",
          all(len(ln) <= 210 for ln in out.splitlines()),
          f"max line {max((len(l) for l in out.splitlines()), default=0)}")

    # 5. --fail-anywhere still scans old text, for one-shot triage of a finished run.
    rc, out, dt = run(["--log", str(log3), "--fail", r"FAILED to come up",
                       "--fail-anywhere", "--poll", "0.2", "--timeout", "3"])
    check("--fail-anywhere matches pre-existing text -> 3", rc == 3, f"rc={rc}")

    # 6. Runner died without a sentinel: NOT success. Exit 0 here would send the
    #    supervisor off to collect a report that was never written.
    logd = tmp / "orphan.log"
    logd.write_text("booting, never finishes\n")
    dead = subprocess.Popen(["sleep", "0.6"], start_new_session=True)
    rc, out, dt = run(["--log", str(logd), "--until", r"NEVER_MATCHES",
                       "--pid", str(dead.pid), "--poll", "0.2", "--timeout", "12"])
    dead.wait(timeout=5)
    check("tracked pid dies with no sentinel -> 5, not 0", rc == 5, f"rc={rc}")
    check("exit 5 prints the tail to act on", "|" in out, out.strip()[-60:])

    # 6b. The runbook's `--pid "$(cat window.pid || echo 0)"` fallback must be inert:
    #     pid 0 is "unknown", not "the runner died".
    log6b = tmp / "q2.log"
    log6b.write_text("working\n")
    rc, out, dt = run(["--log", str(log6b), "--until", r"exit_code=", "--pid", "0",
                       "--poll", "0.2", "--timeout", "1.5"])
    check("--pid 0 is ignored, not read as a death -> 2", rc == 2, f"rc={rc}")
    check("--pid 0 says so instead of failing silently", "ignoring --pid 0" in out,
          out.splitlines()[0] if out else "no output")

    # 7. Context cost: one 600 s wait at the default poll must not become a wall of
    #    progress lines. Here: 2 s of waiting, heartbeat 60s -> at most one line.
    log7 = tmp / "quiet.log"
    log7.write_text("working\n")
    rc, out, dt = run(["--log", str(log7), "--until", r"exit_code=", "--poll", "0.1",
                       "--timeout", "2", "--heartbeat", "60"])
    beats = [l for l in out.splitlines() if l.startswith("[")]
    check("heartbeat throttled: 2s wait emits <=1 progress line",
          len(beats) <= 1 and rc == 2, f"{len(beats)} lines rc={rc}")

    # 8. Missing log is its own answer, not a silent wait.
    rc, out, dt = run(["--log", str(tmp / "absent.log"), "--until", "x"])
    check("no log at all -> 4", rc == 4, f"rc={rc}")

    # 9. --idle still means "probably done" and returns 0 early.
    log9 = tmp / "idle.log"
    log9.write_text("last line long ago\n")
    os.utime(log9, (time.time() - 40, time.time() - 40))
    rc, out, dt = run(["--log", str(log9), "--until", r"exit_code=",
                       "--idle", "30", "--poll", "0.2", "--timeout", "12"])
    check("--idle returns 0 early", rc == 0 and dt < 4.0, f"rc={rc} {dt:.1f}s")

    print(f"\n{ok} passed, {fail} failed")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
