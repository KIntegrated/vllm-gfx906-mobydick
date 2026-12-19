# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""PLE lookup cost on this box: random-4 KiB latency, and the lookup built on it.

The host-resident PLE n-gram lookup reads rows out of mmap'd safetensors shards, so
its serving cost is bounded by how fast the backing device serves scattered 4 KiB
pages. This measures both, without loading a model — which matters, because the only
checkpoint here with a PLE table (Qwen3.8-Flash-Next) needs TP=4, and four workers
staging 176 GB over-commits this host's 15.8 GiB of RAM (it hung the box 2026-12-19).

Run:
    BENCH_PLE_MODEL=/biglocal/cache/hf/hub/models--<org>--<name>/snapshots/<rev> \
        .venv/bin/python benchmarks/kernels/gfx906/ple_lookup_latency.py

Env:
    BENCH_PLE_MODEL  snapshot directory holding the sharded safetensors (required)
    BENCH_PLE_TRIALS random preads for the latency arm (default 200)
    BENCH_PLE_IDS    comma-separated id counts for the lookup arm (100,1000,5000)

Reports the random-4K latency cold and warm (the cold arm re-reads after
`drop_caches`, so it needs root), and the whole `forward` cost at each id count.
"""

import glob
import json
import os
import random
import statistics
import struct
import subprocess
import time

import numpy as np
import torch

MODEL = os.environ.get("BENCH_PLE_MODEL", "")
TRIALS = int(os.environ.get("BENCH_PLE_TRIALS", "200"))
ID_COUNTS = tuple(
    int(x) for x in os.environ.get("BENCH_PLE_IDS", "100,1000,5000").split(",")
)


def _shard_regions():
    """(path, offset at row 0, rows, row_bytes) for every ngram_embedding shard."""
    if not MODEL:
        raise SystemExit("set BENCH_PLE_MODEL to a checkpoint snapshot directory")
    regions, headers = [], 0
    for path in sorted(glob.glob(os.path.join(MODEL, "*.safetensors"))):
        with open(path, "rb") as handle:
            n = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(n))
        headers += n
        for name, meta in header.items():
            if "ngram_embedding.shard_" not in name or not isinstance(meta, dict):
                continue
            rows, dim = meta["shape"]
            regions.append((path, 8 + n + meta["data_offsets"][0], rows, dim * 2))
    total = sum(r[2] * r[3] for r in regions)
    print(
        f"  PLE shards: {len(regions)}  total {total / 2**30:.1f} GiB  "
        f"({headers / 1e6:.1f} MB of headers read)"
    )
    return regions


def _pread_latency(regions, trials, label):
    random.seed(7)
    fds, lat = {}, []
    for _ in range(trials):
        path, off, rows, row_bytes = random.choice(regions)
        fd = fds.setdefault(path, os.open(path, os.O_RDONLY))
        pos = off + random.randrange(rows) * row_bytes
        t0 = time.perf_counter()
        os.pread(fd, 4096, pos)
        lat.append((time.perf_counter() - t0) * 1e3)
    for fd in fds.values():
        os.close(fd)
    lat.sort()
    print(
        f"  {label:>16}: n={trials} median {statistics.median(lat):6.3f} ms  "
        f"p10 {lat[len(lat) // 10]:6.3f}  p90 {lat[9 * len(lat) // 10]:6.3f}"
    )
    return statistics.median(lat)


def _drop_caches():
    try:
        subprocess.run(["sync"], check=False)
        subprocess.run(
            ["sudo", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"],
            check=False,
            capture_output=True,
        )
        return True
    except OSError:
        return False


def main():
    regions = _shard_regions()
    print("\n  == 4 KiB random pread inside the PLE shards ==")
    warm = _pread_latency(regions, TRIALS, "cache-warm")
    cold = warm
    if _drop_caches():
        cold = _pread_latency(regions, TRIALS, "cold (dropped)")
    else:
        print("  (no root: cold arm skipped)")

    from vllm.models.qwen4_exp.amd import ple_layer

    _, _, rows, row_bytes = regions[0]
    dim = row_bytes // 2
    emb = ple_layer.MmapShardedNGramEmbedding(len(regions), rows, dim)
    for idx, (path, off, nrows, ndim) in enumerate(regions):
        # regions carry row BYTES (dim * 2); uint16 elements are half a row byte each
        arr = np.memmap(
            path, dtype=np.uint16, mode="r", offset=off, shape=(nrows, ndim // 2)
        )
        emb.set_shard(idx, torch.from_numpy(arr).view(torch.float16))
    emb.finalize_shard_layout(rows * len(regions))
    total_rows = rows * len(regions)

    print("\n  == whole lookup, fresh random ids (no model load) ==")
    print(f"  {'ids':>6}  {'ms':>8}  {'us/id':>7}  {'row0 us/id':>11}")
    for n in ID_COUNTS:
        ids = torch.randint(0, total_rows, (n,), dtype=torch.long)
        zeros = torch.zeros(n, dtype=torch.long)
        emb.forward(ids)
        t0 = time.perf_counter()
        for _ in range(5):
            torch.randint(
                0, total_rows, (n,), out=ids
            )  # fresh ids: same rows twice is a hit
            emb.forward(ids)
        dt = (time.perf_counter() - t0) / 5
        emb.forward(zeros)
        t0 = time.perf_counter()
        for _ in range(5):
            emb.forward(zeros)
        dz = (time.perf_counter() - t0) / 5
        print(
            f"  {n:>6}  {dt * 1e3:>8.2f}  {dt * 1e6 / n:>7.2f}  {dz * 1e6 / n:>11.2f}"
        )
    print(f"\n  cold random-4K = {cold:.3f} ms/row; a token costs (rows/token) x that.")
    print(
        "  The 320 B row still occupies a 4 KiB page, so the per-row cost is the page,"
    )
    print("  not the row: ~13x read amplification. See DEVLOG-qwen38-flash-qsa.md.")


if __name__ == "__main__":
    main()
