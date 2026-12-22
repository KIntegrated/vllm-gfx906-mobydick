#!/usr/bin/env python3
"""hang_snapshot.py — catch a TP worker freeze IN THE ACT and record why.

WHY THIS EXISTS

On 2026-11-21, 7 of 9 GLM-5.3-Flash boots froze mid-decode. The engine did not
crash: generation throughput went to 0.0 tokens/s with a request still running, a
worker never printed again, and exactly 300 s later (VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)
the EngineCore's dequeue timed out and reported `RPC call to sample_tokens timed out`
/ EngineDeadError. That message is the *report*, not the cause.

The cause was never established, and afterwards it is unrecoverable: `sudo dmesg`
proved the kernel ring buffer was live (a written marker appeared with the correct
timestamp) and showed that amdgpu emitted **nothing** during any of the seven
freezes -- no ring timeout, no GPU reset, no page fault, no IH entry, no ECC event.
So this is not a GPU fault the driver noticed. The only known host defect with that
profile is docs/gfx906/cpu-stuck-threads.md: threads frozen on a single instruction
inside the HSA runtime's P2P-IPC handshake, ~100% user CPU each, **no kernel trace**,
not cleared by a reboot.

Reading a dead process is impossible, so the evidence has to be taken while the
engine is frozen and still alive. That window is ~300 s wide. This script watches a
server log for the stall signature and spends that window taking the measurements
that separate the three candidate causes:

    state R + ~100% CPU delta + empty kernel stack + constant rip  -> CPU-side stuck
                                                                      state (the doc's
                                                                      defect)
    state R + ~100% CPU + user stack inside a spin loop            -> software spin
                                                                      waiting on a peer
                                                                      flag that never
                                                                      becomes visible
    state S + non-empty wchan                                      -> blocked in a
                                                                      kernel wait, which
                                                                      is a DIFFERENT bug
                                                                      and would clear
                                                                      most of this list

Run it beside a window (it uses no GPU and no VRAM):

    hang_snapshot.py --log .../01_mhc_pre_t/server.log --out hang_captures/ &

Usage note: it must start BEFORE the window, and it must be a different process
from the one that owns the server, because a killed window owner takes its children
down with it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

WORKER_RE = re.compile(r"\((Worker_TP\d+|EngineCore|APIServer) pid=(\d+)\)")
# The unambiguous stall signature: a request is in flight and zero tokens came out.
# A slow step is NOT this; a step that never returns eventually is.
STALL_RE = re.compile(r"Avg generation throughput: 0\.0 tokens/s.*Running: ([1-9]\d*) reqs")


def read_tail(path: Path, pos: int) -> tuple[str, int]:
    try:
        with open(path, "r", errors="replace") as fh:
            fh.seek(pos)
            data = fh.read()
            return data, fh.tell()
    except OSError:
        return "", pos


def wait_kind(stable: bool | None, ins: str | None) -> str:
    """What a stable program counter actually means -- the crux of this whole tool.

    A stable RIP proves a tight loop, nothing more. Both misreadings of the
    2026-11-22 freezes came from treating pc_stable as evidence of a stuck CPU:

    * `jae <sched_yield+16>` is vLLM's intended wait (shm_broadcast spins in
      sched_yield), so it points at a peer/engine that never published.
    * `cmp $0xfffff000,%eax` is glibc's post-syscall error check, the instruction the
      same loop executes right after the syscall -- sampling there is the SAME spinner,
      not a second class of defect. Three bogus FROZEN_RIP hits came from that alone.

    FROZEN_RIP is therefore reserved for a stable RIP at something that is not a wait
    or a syscall stub, which is the only case that implicates the host.
    """
    ins = ins or ""
    if not stable:
        return "EXECUTING"
    if "sched_yield" in ins:
        return "BUSY_WAIT(yield_peer_not_published)"
    if "0xfffff000" in ins:
        return "BUSY_WAIT(syscall_retry: same yield loop)"
    if any(w in ins for w in ("futex", "poll", "epoll", "wait")):
        return "BLOCKED(futex_or_poll)"
    return "FROZEN_RIP(non_wait_stable)"


def worker_pids(path: Path) -> dict[str, int]:
    """Pids straight out of the log's own prefixes.

    Cheaper and steadier than scraping `ps`: the log already labels every line with
    its role and pid, and that survives pid reuse between boots better than a name
    match does.
    """
    pids: dict[str, int] = {}
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return pids
    for role, pid in WORKER_RE.findall(text):
        pids[f"{role}"] = int(pid)
    return pids


def threads(pid: int) -> list[int]:
    d = Path(f"/proc/{pid}/task")
    try:
        return [int(p.name) for p in d.iterdir() if p.name.isdigit()]
    except OSError:
        return []


def thread_sample(pid: int) -> dict[str, dict]:
    """Per-thread (state, utime+stime ticks). Two samples make a CPU delta."""
    out = {}
    for tid in threads(pid):
        try:
            stat = Path(f"/proc/{pid}/task/{tid}/stat").read_text()
        except OSError:
            continue
        # comm can contain spaces and parens; everything after the last ')' is fixed
        # field order, which is the only safe way to parse stat.
        try:
            rest = stat[stat.rindex(")") + 2:].split()
            out[str(tid)] = {
                "name": stat[stat.index("(") + 1:stat.rindex(")")],
                "state": rest[0],
                "cpu_ticks": int(rest[11]) + int(rest[12]),
            }
        except (ValueError, IndexError):
            continue
    return out


def thread_detail(pid: int, tid: int) -> dict:
    """Everything readable about one thread, including the kernel stack via sudo."""
    base = Path(f"/proc/{pid}/task/{tid}")
    d: dict = {}
    for name in ("wchan", "syscall", "status"):
        try:
            txt = (base / name).read_text(errors="replace").strip()
            if name == "status":
                keep = ("State", "Threads", "SigPnd", "VmRSS")
                picked = {}
                for ln in txt.splitlines():
                    key, sep, val = ln.partition(":")
                    if sep and key in keep:
                        picked[key] = val.strip()
                d[name] = picked
            else:
                d[name] = txt
        except OSError:
            pass
    try:
        p = subprocess.run(["sudo", "-n", "cat", str(base / "stack")],
                           capture_output=True, text=True, timeout=15)
        d["kstack"] = p.stdout.strip() or p.stderr.strip()[:120] or "empty"
    except (OSError, subprocess.SubprocessError) as ex:
        d["kstack"] = f"unavailable ({type(ex).__name__})"
    return d


PC_RE = re.compile(r"0x[0-9a-f]+(?=\b)", re.I)


def thread_pc(pid: int, tid: int) -> dict:
    """Instruction pointer and the instruction there, via gdb.

    This is the measurement that separates the two live hypotheses, and it is the
    only one /proc cannot give: `/proc/<tid>/syscall` prints the literal word
    "running" for a thread in user space (verified on this host), so there is no PC
    to read without attaching a debugger. `cpu-stuck-threads.md` established the
    defect by observing a *constant* rip on a trivial instruction for tens of
    minutes; sampling the PC twice is that same observation, and needs no py-spy.

    Note gdb attaches (SIGSTOP) for a moment. On an engine that has already frozen
    for minutes that costs nothing, but it is why this is opt-outable.
    """
    cmd = ["gdb", "-p", str(tid), "-batch", "-q", "-nx",
           "-ex", "set auto-load off",
           "-ex", "printf \"PC=%p\\n\", $pc",
           "-ex", "x/2i $pc"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=90)  # gdb -p wants the THREAD id, not the pid
    except FileNotFoundError:
        return {"error": "gdb not installed"}
    except subprocess.SubprocessError as ex:
        return {"error": f"{type(ex).__name__}"}
    out = p.stdout + p.stderr
    m = re.search(r"PC=(0x[0-9a-f]+)", out, re.I)
    insn = re.findall(r"^\s*0x[0-9a-f]+\s*(?:<[^>]*>)?:\s*(.+)$", p.stdout, re.M)
    return {"pc": m.group(1) if m else None,
            "instruction": insn[0].strip() if insn else None,
            "raw_tail": out[-400:] if not m else ""}


def pc_stability(pid: int, tid: int, samples: int = 2,
                 delay: float = 2.0) -> dict:
    """Is the PC standing still while the thread burns CPU? That IS the defect."""
    seen = []
    for i in range(samples):
        s = thread_pc(pid, tid)
        seen.append(s)
        if i + 1 < samples:
            time.sleep(delay)
    pcs = [s.get("pc") for s in seen if s.get("pc")]
    stable = len(pcs) >= 2 and len(set(pcs)) == 1
    return {"pcs": pcs, "pc_stable": stable if pcs else None,
            "instructions": [s.get("instruction") for s in seen],
            "errors": [s.get("error") for s in seen if s.get("error")],
            "detail": seen[-1] if not pcs else ""}


def run(cmd: list[str], out: Path, timeout: int = 60) -> None:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        body = (p.stdout or "") + (f"\n--stderr--\n{p.stderr}" if p.stderr else "")
    except FileNotFoundError:
        body = f"MISSING BINARY: {cmd[0]}"
    except subprocess.SubprocessError as ex:
        body = f"FAILED: {type(ex).__name__}: {ex}"
    out.write_text(body or "(empty)")


def capture(log: Path, out_root: Path, all_pids: dict[str, int],
            skip_gdb: bool = False) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = out_root / stamp
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(log, d / "server.log.snapshot")

    # 1. CPU delta over an interval: the doc's method for distinguishing a real
    #    stuck thread from a decaying compile burst (lifetime-average %CPU lies).
    before = {r: thread_sample(p) for r, p in all_pids.items()}
    time.sleep(3.0)
    after = {r: thread_sample(p) for r, p in all_pids.items()}
    hz = os.sysconf("SC_CLK_TCK")
    rows = []
    for role, b in before.items():
        a = after.get(role, {})
        for tid, bt in b.items():
            at = a.get(tid)
            if not at:
                continue
            pct = (at["cpu_ticks"] - bt["cpu_ticks"]) / (3.0 * hz) * 100.0
            rows.append({"role": role, "tid": tid, "name": at["name"],
                         "state": at["state"], "cpu_pct": round(pct, 1)})
    hot = [r for r in rows if r["cpu_pct"] >= 80.0 or r["state"] in ("R", "D")]
    (d / "threads.json").write_text(json.dumps(
        {"all": rows, "hot": hot, "hz": hz}, indent=1))

    # 2. The frozen candidates in detail. Cap it: /proc reads are cheap but a
    #    TP8 boot has hundreds of threads and a hang is not the time to be greedy.
    for r in hot[:12]:
        det = thread_detail(int(next(p for role, p in all_pids.items()
                                     if role == r["role"])), int(r["tid"]))
        (d / f"thread_{r['role']}_{r['tid']}.json").write_text(
            json.dumps({**r, **det}, indent=1))

    # 2b. The PC test, on the hottest few threads only: gdb attach on all 8 ranks
    #     with symbol loading can take minutes, and a hang capture should finish
    #     inside the ~300 s the engine has left.
    if not skip_gdb:
        by_role: dict[str, list[dict]] = {}
        for r in hot:
            by_role.setdefault(r["role"], []).append(r)
        # gdb is the slow part of a capture, so choose roles by what they can ANSWER,
        # not by how busy they are. Taking the hottest three systematically excluded
        # EngineCore, because the process that failed to publish work is by definition
        # not burning CPU while everyone else spins waiting for it -- which is exactly
        # the question this capture exists to answer. EngineCore and APIServer are
        # therefore always captured; the hot workers fill the rest of the budget.
        # Choose from all_pids, NOT from by_role: by_role is built from the CPU-hot
        # threads, and the process whose stack matters most -- the EngineCore that
        # publishes the work everyone waits on -- is blocked, so it is never hot and a
        # membership test against the hot set silently re-creates the very bias this
        # line was added to remove. That is why the 03:38 capture had EngineCore's maps
        # and pyspy entry but no gdb_bt_EngineCore.txt.
        wanted = [r for r in ("EngineCore", "APIServer") if r in all_pids]
        wanted += [r for r in by_role if r not in wanted]
        summary = []
        for role in wanted[:5]:
            rows = by_role.get(role, [])   # a blocked role may have no hot threads
            pid = all_pids[role]
            # No `info threads`: for a TP8 boot that is ~70 lines per role of output we
            # already have from /proc, and a capture has to finish inside the ~240 s a
            # frozen engine has left before the 300 s RPC timeout takes the process down.
            gdb = ["gdb", "-p", str(pid), "-batch", "-q", "-nx",
                   "-ex", "set auto-load off"]
            # Debug symbols, if they were fetched. Without them every libhsa frame is
            # `??` and the capture is uninterpretable; with them, gdb resolves names
            # and lines in place. Debian publishes exact-matching -dbgsym packages for
            # its own libhsa-runtime64 (this box runs Debian's 7.2.4+dfsg, NOT AMD's
            # repo build): fetch, `dpkg-deb -x`, and keep the .build-id tree here -- no
            # rebuild needed, and the Build ID must be checked against the installed
            # library before trusting a single frame.
            dbgdir = Path.home() / "local/dbgsym"
            if dbgdir.exists():
                gdb += ["-ex", f"set debug-file-directory {dbgdir}"]
            gdb += ["-ex", "thread apply all bt 15"]
            run(gdb, d / f"gdb_bt_{role}.txt", timeout=150)
            # For the roles that are BLOCKED (not hot) the /proc syscall line actually
            # resolves -- state R threads just print "running", which is why the 11:56
            # capture could show EngineCore inside ioctl() but not WHICH ioctl. For a
            # blocked thread it gives syscall nr + args; ioctl is 16, arg2 is the DRM or
            # AMDKFD request code, and arg1's fd resolves through /proc/pid/fd to
            # /dev/kfd or /dev/dri/renderD*, which is exactly the kfd-vs-amdgpu-DRM
            # question the backtrace cannot answer (libhsa is stripped: 1 symbol).
            lines = []
            for tid in threads(pid):
                try:
                    sc = Path(f"/proc/{pid}/task/{tid}/syscall").read_text().strip()
                    stt = Path(f"/proc/{pid}/task/{tid}/stat").read_text().split()
                    wch = Path(f"/proc/{pid}/task/{tid}/wchan").read_text().strip()
                except OSError:
                    continue
                fd = ""
                f = sc.split()
                if len(f) > 2 and f[0] == "16":
                    try:
                        fd = " -> " + str(Path(f"/proc/{pid}/fd/{f[1]}").resolve())
                    except OSError:
                        fd = " -> <fd gone>"
                com = ""
                try:
                    com = Path(f"/proc/{pid}/task/{tid}/comm").read_text().strip()
                except OSError:
                    pass
                lines.append(f"tid={tid} {com:<18} state={stt[2] if len(stt) > 2 else '?'} "
                             f"wchan={wch or '-':<20} syscall={sc[:64]}{fd}")
            (d / f"syscall_{role}.txt").write_text("\n".join(lines) + "\n")
            for r in rows[:2]:
                st = pc_stability(pid, int(r["tid"]))
                (d / f"pc_{role}_{r['tid']}.json").write_text(
                    json.dumps({**r, **st}, indent=1))
                summary.append((role, r["tid"], r["state"], r["cpu_pct"],
                                st.get("pc_stable"),
                                (st.get("instructions") or [None])[0]))
        # A stable RIP says the thread is in a tight loop. It does NOT say the machine
        # is stuck: a thread parked in a `sched_yield` retry loop is state=R, ~100% CPU
        # and pc_stable=True, which RIP-stability alone cannot separate from "frozen on
        # one instruction". Classify by the wait site, not by stability. Earlier
        # captures on this box were read as a frozen-CPU host defect on the strength of
        # pc_stable alone, and were wrong: the RIP was vLLM's own shm_broadcast spin.
        lines = ["role tid state cpu% pc_stable instruction wait_kind"]
        tally: dict[str, int] = {}
        for role_, tid_, state_, cpu_, stable_, ins_ in summary:
            k = wait_kind(stable_, ins_)
            tally[k] = tally.get(k, 0) + 1
            lines.append(f"{role_} {tid_} {state_} {cpu_} {stable_} {ins_} {k}")
        (d / "pc_summary.txt").write_text(
            "\n".join(lines)
            + "\n\nTALLY: "
            + (", ".join(f"{k}={v}" for k, v in sorted(tally.items())) or "none")
            + "\n\nHOW TO READ THIS: pc_stable=True alone is NOT a defect. A thread in"
              " a `sched_yield` retry loop is state=R, ~100% CPU and pc_stable=True while"
              " waiting correctly for a peer that never publishes -- vLLM spins that way"
              " in shm_broadcast (the reader busy-loop, and the writer's 'block not read"
              " by all readers' path). So BUSY_WAIT points at the peer or the engine,"
              " FROZEN_RIP points at the CPU/host, and EXECUTING means nothing is stuck"
              " there. gdb prints libc-internal frames as `??` because they are not"
              " dynamic symbols: resolve them using maps_<pid>_maps.txt as"
              " (frame_addr - map_start) = the libc file offset. Threads with state=S are"
              " not spinning at all -- check wchan.\n")
        print("[hang_snapshot] pc_summary.txt: "
              + "; ".join(f"{a}/{b} state={c} pc_stable={e}" for a, b, c, dd, e, f
                          in summary), flush=True)

    # 3. Standard tools, for the record and for cross-checking the /proc math.
    pids_arg = ",".join(str(p) for p in all_pids.values())
    run(["top", "-H", "-bn2", "-d", "1", "-p", pids_arg], d / "top_H.txt", 90)
    if shutil.which("py-spy"):
        for role, pid in all_pids.items():
            run(["py-spy", "dump", "--native", "--pid", str(pid)],
                d / f"pyspy_{role}.txt", 60)
    else:
        (d / "pyspy.txt").write_text(
            "py-spy present but KNOWN BROKEN on this host: 0.4.4 fails in "
            "PythonProcessInfo::new with 'Invalid argument (os error 22)' on both "
            "python 3.12 and 3.14, as self AND as root (ptrace_scope=0), on kernel "
            "7.1.13-p2p. Do not install or debug it; gdb is the only stack source "
            "here, and its `??` libc frames resolve via maps_<pid>_maps.txt. "
            "(the user-space stack of the waiting thread is the single most useful "
            "artefact in this capture, so its absence costs the diagnosis).")
    run(["rocm-smi", "--showall"], d / "rocm_smi.txt", 60)
    # gdb prints frames as "0xADDR in ?? () from libc.so.6" on this box: libc internal
    # functions are not dynamic symbols, so the name is unrecoverable from the core
    # dump alone. Saving the address maps makes the capture self-contained -- offline,
    # (frame_addr - mapping_start) is the file offset to look up in libc's disassembly.
    # Losing this is losing every backtrace in the capture.
    for pid in sorted(int(x) for x in all_pids.values()):
        for name in ("maps", "smaps_rollup"):
            try:
                shutil.copyfile(f"/proc/{pid}/{name}", d / f"maps_{pid}_{name}.txt")
            except OSError:
                pass

    # Is the GPU actually executing anything, or is a doorbell missing? This is the
    # single most discriminating datum available at a freeze and it costs three file
    # reads: busy 100% forever = a kernel is still running (real device hang, and the
    # driver simply never notices); busy 0% with clocks parked at idle = nothing was
    # ever dispatched, which is what a missed interrupt/doorbell looks like from
    # user space. rocm-smi is too slow and too coarse for this question, and its
    # --showclocks prints a clock LEVEL INDEX rather than a clock (see dvfs-mi50.md).
    try:
        lines = []
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]")):
            dev = card / "device"
            try:
                uev = (dev / "uevent").read_text()
            except OSError:
                continue
            # card0 here is the ASPEED BMC (PCI vendor 1a03): it has no GPU attributes
            # at all, and dumping dashes for it makes the capture look like the GPUs
            # reported nothing. Only AMD devices (vendor 1002) are interesting.
            if "PCI_ID=1002:" not in uev:
                continue

            def rd(name, _dev=dev):
                try:
                    return _dev.joinpath(name).read_text().strip()
                except OSError:
                    return "-"

            # gpu_busy_percent is the discriminator. This driver version has no
            # freq_gfxclk sysfs attribute (clocks come from the rocm_smi.txt capture,
            # remembering that --showclocks prints a level INDEX, not a clock).
            lines.append(
                f"{card.name} {dev.readlink().name if hasattr(dev,'readlink') else ''} "
                f"gpu_busy%={rd('gpu_busy_percent')} mem_busy%={rd('mem_busy_percent')} "
                f"vram_used={rd('mem_info_vram_used')} vram_total={rd('mem_info_vram_total')} "
                f"gtt_used={rd('mem_info_gtt_used')}")
        (d / "gpu_sysfs.txt").write_text("\n".join(lines) + "\n")
    except OSError as exc:
        (d / "gpu_sysfs.txt").write_text(f"unavailable: {exc}\n")

    # KFD's own view of each stalled process: queue count, queued events, VRAM. If a
    # process shows queues but the card shows 0% busy, work was enqueued and never ran.
    for role, pid in sorted(all_pids.items()):
        try:
            kdir = Path(f"/sys/class/kfd/kfd/proc/{pid}")
            rows = [f"{f.name} = {f.read_text().strip()[:200]}"
                    for f in sorted(kdir.iterdir()) if f.is_file()]
            (d / f"kfd_proc_{role}.txt").write_text("\n".join(rows) + "\n")
        except OSError:
            pass

    # Prove what the processes were actually configured with. Two windows today were
    # lost to an environment variable that silently did not reach a child process, so
    # "we tested HSA_ENABLE_INTERRUPT=0" is only a claim unless the capture shows it in
    # the process's own environ.
    for role, pid in sorted(all_pids.items()):
        try:
            raw = Path(f"/proc/{pid}/environ").read_bytes().decode("utf-8", "replace")
            keep = [kv for kv in raw.split("\0")
                    if kv.split("=", 1)[0].startswith(("HSA_", "HIP_", "ROCr", "VLLM_",
                                                       "GFX906", "RCCL", "LD_LIBRARY"))]
            (d / f"environ_{role}.txt").write_text("\n".join(sorted(keep)) + "\n")
        except OSError:
            pass

    run(["sudo", "-n", "dmesg"], d / "dmesg.txt", 60)
    # HSA topology / iommu settings are part of the defect's hypothesis space.
    run(["sudo", "-n", "cat", "/proc/cmdline"], d / "cmdline.txt", 15)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path,
                    help="the window's server.log (followed, not just read once)")
    ap.add_argument("--log-glob", action="store_true",
                    help="treat --log as a glob and follow the NEWEST match, "
                         "re-attaching as each arm boots. Needed by the window "
                         "runner, which cannot know per-arm log paths in advance.")
    ap.add_argument("--out", type=Path, default=Path("hang_captures"))
    ap.add_argument("--stall-after", type=float, default=60.0,
                    help="seconds of 0.0 tokens/s with a request in flight before "
                         "calling it a hang. Below ~30 s you will capture ordinary "
                         "prefill pauses and call them a defect.")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--no-gdb", action="store_true",
                    help="skip the debugger. Needed to tell a software spin from a "
                         "CPU frozen on one instruction (gdb is the only PC source "
                         "here: /proc/<tid>/syscall says 'running' for a thread in "
                         "user space), so skip it only if attaching a debugger to a "
                         "wedged GPU process is itself a risk you are managing.")
    ap.add_argument("--once", action="store_true",
                    help="capture on the first hang and exit")
    ap.add_argument("--kill-after", type=float, default=0.0,
                    help="seconds after capturing before SIGTERM-ing the boot. "
                         "0 = never kill (default; the window owner decides). "
                         "SIGTERM only: see cpu-stuck-threads.md on why -9 leaks "
                         "HSA state on this host.")
    args = ap.parse_args()

    if args.log is None:
        print("needs --log <path> (or --log --log-glob)", file=sys.stderr)
        return 2
    if not args.log_glob and not args.log.exists():
        print(f"no log yet at {args.log}; this script needs the window's log path",
              file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[hang_snapshot] watching {args.log}"
          f"{' (newest match)' if args.log_glob else ''}\n"
          f"                stall threshold {args.stall_after:.0f}s, "
          f"captures -> {args.out}/", flush=True)

    log = args.log
    pos = log.stat().st_size if log.exists() else 0
    stall_since: float | None = None
    captured = 0
    while True:
        if args.log_glob:
            # The window creates one log per arm and the runner cannot predict the
            # names, so follow whichever server.log is newest under the glob.
            try:
                import glob as _glob
                found = [Path(p) for p in _glob.glob(str(args.log)) if Path(p).exists()]
            except OSError:
                found = []
            newest = max(found, key=lambda p: p.stat().st_mtime) if found else None
            if newest is not None and newest != log:
                log = newest
                pos = 0            # attach from the top: the boot chatter is context
                stall_since = None
                print(f"[hang_snapshot] attached to {log}", flush=True)
        if not log.exists():
            time.sleep(args.interval)
            continue
        chunk, pos = read_tail(log, pos)
        if STALL_RE.search(chunk):
            stall_since = time.monotonic()
            print(f"[hang_snapshot] {time.strftime('%H:%M:%S')} stall signature "
                  f"seen (0.0 tokens/s, request in flight)", flush=True)
        elif stall_since and "Avg generation throughput:" in chunk:
            stall_since = None      # throughput resumed: it was a pause, not a hang

        if stall_since and time.monotonic() - stall_since >= args.stall_after:
            pids = worker_pids(log)
            if not pids:
                print("[hang_snapshot] log has no pid prefixes; cannot target "
                      "threads", file=sys.stderr)
                return 3
            if not any(threads(p) for p in pids.values()):
                # Nothing to learn: the processes are gone, /proc is empty, and a
                # capture now would only write dmesg and a log copy while looking
                # like evidence. Say so instead.
                print(f"[hang_snapshot] {time.strftime('%H:%M:%S')} stall seen but "
                      f"the workers are already gone -- too late to capture. Start "
                      f"this before the boot, not after the death.", flush=True)
                stall_since = None
                continue
            print(f"[hang_snapshot] hang confirmed after {args.stall_after:.0f}s. "
                  f"Capturing {len(pids)} processes "
                  f"({', '.join(pids)}) ...", flush=True)
            d = capture(log, args.out, pids, skip_gdb=args.no_gdb)
            captured += 1
            hot = json.loads((d / "threads.json").read_text())["hot"]
            print(f"[hang_snapshot] wrote {d}\n"
                  f"                {len(hot)} hot/blocked thread(s): "
                  f"{[(h['role'], h['tid'], h['state'], h['cpu_pct']) for h in hot[:6]]}",
                  flush=True)
            print(f"[hang_snapshot] triage in this order: pc_summary.txt wait_kind "
                  f"first -- BUSY_WAIT = a peer/engine that never published, FROZEN_RIP "
                  f"= the host, EXECUTING = nothing stuck there. thread_*.json 'kstack' "
                  f"only says where the KERNEL sees the thread: an empty kstack means it "
                  f"is running in user space, which is true of every spin loop and is "
                  f"NOT evidence of a CPU defect (that misreading cost a whole "
                  f"investigation). R + kstack in an ioctl = a driver wait; "
                  f"S + wchan = blocked elsewhere.",
                  flush=True)
            if args.kill_after > 0:
                time.sleep(args.kill_after)
                for role, pid in pids.items():
                    if role.startswith("Worker"):
                        # The engine's own supervisor handles the death; signal only
                        # the engine core process, never with -9.
                        try:
                            os.kill(pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        break
            stall_since = None
            if args.once:
                return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
