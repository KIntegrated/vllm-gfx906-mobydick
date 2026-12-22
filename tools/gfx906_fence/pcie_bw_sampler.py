#!/usr/bin/env python3
"""Per-GPU PCIe byte counter, read straight from amdgpu sysfs -- no vendor panel in the loop.

WHY THIS EXISTS
---------------
A panel reading of ~1 GiB/s "PCIe TX" on all eight GPUs during prefill was either a real finding about
the collectives or an artefact of the tool. nvtop reads the same kernel file this does (`nvtop` source,
`extract_gpuinfo_amdgpu.c`: `openat(sysfsFD, "pcie_bw", ...)`), and that source comment says of the
parse: "This is untested but should work when the file is populated by the driver." So the number needed
a calibration of its own before it could carry a conclusion.

WHAT `pcie_bw` IS, AND WHICH HALF IS BELIEVABLE
-----------------------------------------------
It reads `<received_packets> <transmitted_packets> <max_payload_bytes>`; bytes = packets * MPS. The
counters are per-read deltas, not cumulative, so a sample is the traffic during the read.

**A read BLOCKS for ~1.02 s.** The kernel takes its own one-second measurement window inside each read.
Consequences that are easy to get wrong, and one of which this sampler already did:
  * N devices sampled serially cost N seconds per sweep, so a "2 second" run performs ONE pass, gets no
    deltas, and reports zero egress -- which looks exactly like a quiet link. Devices are therefore
    sampled by one thread each, in parallel.
  * The window belongs to the reader, not to the caller: you cannot sample this faster than ~1 Hz per
    device, and a panel refreshing at 0.4 s is showing stale samples, not instantaneous ones.

Calibrated on this box (2026-11-27) with 64 MiB pinned copies in a loop on one device:

    D2H (GPU -> host): transmitted reached 28.2M packets ~ every read interval -> * 256 B = 7.2 GB/s,
                       against 6.7 GB/s measured by the copy itself.  EGRESS IS TRUSTWORTHY.
    H2D (host -> GPU): received peaked at 36,818 packets = 9 MB, against ~20 GB actually transferred.
                       INGRESS UNDERCOUNTS BY ~3 ORDERS OF MAGNITUDE.

Consequence, and it is the whole reason this file is written down rather than just used: **a small RX is
not evidence of an idle inbound link.** Only TX may be quoted as a rate. Anything that needs inbound
bytes must be measured at the API layer (the HIP trace shim records copies with sizes and directions).

Note also that link WIDTH must be read from the function that owns DMA, not the display function: the
eight compute functions here negotiate three x8 and five x16, while the display functions all report
16x@16GT. A panel that reads the latter will report the wrong topology.

USAGE
-----
    pcie_bw_sampler.py --seconds 30 --interval 0.5 --csv /tmp/pcie.csv
    pcie_bw_sampler.py --once
    pcie_bw_sampler.py --seconds 20 --summary-only      # just the per-BDF peak/mean egress

Run it beside a window to get egress per BDF on a timeline; it does not touch the GPUs.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time

PCIE_GLOB = "/sys/bus/pci/devices/*/pcie_bw"


def discover():
    """Every PCI function that exposes pcie_bw, with the width IT negotiated (not its sibling's)."""
    out = []
    for path in sorted(glob.glob(PCIE_GLOB)):
        d = os.path.dirname(path)
        bdf = os.path.basename(d)

        def rd(name, default="?"):
            try:
                with open(os.path.join(d, name)) as f:
                    return f.read().strip()
            except OSError:
                return default

        drm = "?"
        drmdir = os.path.join(d, "drm")
        if os.path.isdir(drmdir):
            try:
                drm = ",".join(sorted(os.listdir(drmdir)))
            except OSError:
                pass
        # `pcie_bw` lives on the display function, but that function's LnkSta reports 16x for all eight
        # cards here while the compute siblings show three x8 -- reading width from the same node as the
        # counter reproduces exactly the topology error this file warns about. Look at the sibling.
        dom, bus, dev = (bdf.split(":") + ["?"])[:3] if bdf.count(":") == 2 else ("?", "?", "?")
        sib = f"{dom}:{int(bus, 16) - 2:02x}:{dev}" if bus != "?" else "?"
        sibdir = os.path.join(os.path.dirname(d), sib)
        sib_w = "?"
        try:
            with open(os.path.join(sibdir, "current_link_width")) as f:
                sib_w = f.read().strip()
        except OSError:
            pass
        out.append(
            {
                "bdf": bdf,
                "path": path,
                "width": rd("current_link_width"),
                "sib": sib,
                "sib_width": sib_w,
                "speed": rd("current_link_speed"),
                "drm": drm,
            }
        )
    return out


def read_counter(path):
    try:
        with open(path) as f:
            parts = f.read().split()
        if len(parts) < 3:
            return None
        return int(parts[0]), int(parts[1]), int(parts[2])
    except (OSError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--csv", default="")
    ap.add_argument("--verbose", action="store_true", help="print every sample (1 Hz per device)")
    args = ap.parse_args()

    devs = discover()
    if not devs:
        print(f"PCIE-BW: FAIL no {PCIE_GLOB} anywhere -- this kernel does not expose the counter, "
              "so no per-link byte claim can be made from this box")
        return 1

    print(f"PCIE-BW {len(devs)} functions expose pcie_bw; widths as negotiated BY THAT FUNCTION:")
    for d in devs:
        print(f"  {d['bdf']} {d['drm']:34s} this_fn={d['width']}x  DMA-function({d['sib']})={d['sib_width']}x"
              f"  <- use the DMA width; this function's is the one panels get wrong")
    print("PCIE-BW CAVEAT (calibrated, not guessed): TX (transmitted by the GPU) matches measured copy "
          "rate; RX (received) undercounts host->GPU by ~1000x. Quote TX only.")

    if args.once:
        for d in devs:
            c = read_counter(d["path"])
            print(f"  {d['bdf']} raw={c}")
        return 0

    # One thread per device: a read blocks ~1 s inside the kernel, so a serial sweep cannot observe more
    # than one window per N-second run and would report zero traffic on a saturated link.
    import queue
    import threading

    w = None
    if args.csv:
        w = csv.writer(open(args.csv, "w", newline=""))
        w.writerow(["t", "bdf", "rx_pkts", "tx_pkts", "mps", "rx_Bps", "tx_Bps"])

    samples: "queue.Queue" = queue.Queue()
    stop = threading.Event()
    t0 = time.time()

    def poll(d):
        while not stop.is_set():
            t = time.time()
            c = read_counter(d["path"])          # blocks ~1.02 s by design
            if c is None:
                continue
            rx, tx, mps = c
            dt = max(time.time() - t, 1e-6)      # the window THIS sample covers, measured not assumed
            samples.put((t - t0, d["bdf"], rx, tx, mps, rx * mps / dt, tx * mps / dt))

    threads = [threading.Thread(target=poll, args=(d,), daemon=True) for d in devs]
    for th in threads:
        th.start()
    deadline = t0 + (args.seconds if args.seconds else 2.0)
    while time.time() < deadline:
        time.sleep(0.2)
    stop.set()
    for th in threads:
        th.join(timeout=3.0)

    agg = {}
    while True:
        try:
            t, bdf, rx, tx, mps, rbps, tbps = samples.get_nowait()
        except Exception:
            break
        if w:
            w.writerow([f"{t:.3f}", bdf, rx, tx, mps, f"{rbps:.0f}", f"{tbps:.0f}"])
        a = agg.setdefault(bdf, {"bytes": 0.0, "peak": 0.0, "n": 0, "sum_bps": 0.0})
        a["bytes"] += tx * mps
        a["sum_bps"] += tbps
        a["peak"] = max(a["peak"], tbps)
        a["n"] += 1
        if args.verbose:
            print(f"  t={t:6.2f}s {bdf} tx={tbps / 1e6:9.1f} MB/s (rx={rbps / 1e6:7.1f} MB/s UNRELIABLE)",
                  flush=True)

    print("PCIE-BW SUMMARY (egress only; ingress is not a rate -- see caveat above)")
    total = 0.0
    for d in devs:
        a = agg.get(d["bdf"])
        if not a or not a["n"]:
            print(f"  {d['bdf']} DMA={d['sib_width']}x  NO SAMPLES -- this is not the same as no traffic")
            continue
        mean = a["sum_bps"] / a["n"]
        total += a["bytes"]
        print(f"  {d['bdf']} DMA={d['sib_width']:>2}x  egress_total={a['bytes'] / 1e6:9.1f} MiB "
              f"mean={mean / 1e6:8.1f} MB/s peak={a['peak'] / 1e6:8.1f} MB/s samples={a['n']}")
    if not total:
        print("PCIE-BW note: zero egress on every function. Before concluding 'quiet', check that samples "
              "were actually taken (each read costs 1 s) -- zero samples and zero traffic are different.")
    print(f"PCIE-BW total egress over all functions: {total / 1e6:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
