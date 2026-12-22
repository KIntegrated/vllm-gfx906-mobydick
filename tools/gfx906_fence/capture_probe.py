#!/usr/bin/env python3
"""Boot vLLM far enough to CAPTURE the decode graph, without loading a byte of weights.

Why this exists
---------------
The captured graph is the only trustworthy answer to "what is in a decode step" (kernel-level
profiling is unavailable on this GPU -- docs/gfx906/glm53-flash.md), and a
served window is a stupid way to ask that question: capture happens during boot, before a
single token is generated, so a window spends ~5 minutes and a boot-budget slot to reach a
point it passed anyway, and pays for a measurement we do not want.

So: reach capture, write the inventory, die. No serving, no benchmark, no timings -- and
therefore no requirement for a quiet box. A window exists to produce *timings*, which is why it
may have to stop other GPU services. This produces a node list from dummy
weights, where the tensor CONTENTS are irrelevant because a CUDA graph is captured from shapes.
It runs beside a live session.

What it does not fake
---------------------
* Real weights are 177.7 GiB, i.e. 22.2 GiB of the 32 GiB cards, and llama-server already holds
  ~25 GiB per card. So the full 45-layer model cannot be allocated beside it, dummy or not --
  allocation is allocation. This probe therefore runs the tiny-config model produced by
  tools/gfx906_fence/glm53_tiny_model.py: identical architecture (mHC, KDA, MLA, indexer, MoE, MTP),
  4 layers instead of 45, 8 experts instead of 288, `index_topk` 64 instead of 2048. It keeps the
  real W4A16 quantization config (`--quant`) so the captured GEMMs are the serving GEMMs. The
  result is a PER-LAYER bill of materials plus the once-per-step pieces; it is NOT a whole-step
  node count, and reading it as one would be the same category error as pricing a kernel from a
  guessed shape. Shrunken experts and index_topk change shapes, and therefore change split-K and
  tile-count decisions inside kernels -- the kernel IDENTITY is representative, the node COUNT is
  not, and nothing in this file should be quoted as a per-step total.
* `--load-format dummy` allocates real buffers with garbage values. Nothing here depends on
  values: the inventory is node topology. If a future capture path ever becomes data-dependent
  (a shape chosen from a tensor), the probe's own numbers would change with the seed, and the
  probe re-runs cheaply enough to notice that.
* Capture must be PROVEN, not assumed. This box has already produced a run where CUDA graphs were
  silently off (docs/gfx906/glm53-flash.md). PASS therefore requires graph
  inventory records with a plausible node count, not a happy log line.

Usage
-----
    python3 tools/gfx906_fence/capture_probe.py --layers 4 --deadline 1200
    python3 tools/gfx906_fence/capture_probe.py --dry-run     # plan only, no GPU work

Exit 0 on a proven capture, 1 on no capture, 2 on refused/unsafe start.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TINY_GEN = HERE / "glm53_tiny_model.py"
REAL_MODEL = os.environ.get("GFX906_MODEL", "/llm/vllm/GLM-5.3-Flash-W4A16-MTP")
VLLM = REPO / ".venv/bin/vllm"
PY = REPO / ".venv/bin/python"
HIP_TRACE_SO = Path(os.environ.get("GFX906_HIP_TRACE_SO", str(HERE / "libgfx906_hip_trace.so")))
HEALTH = "http://127.0.0.1:8000/health"
ENV_SCRIPT = REPO / "tools" / "gfx906_debian" / "env.sh"

# The serving environment, as promoted. These choose which kernels get captured, so a probe that
# omitted them would inventory a different model than the one we serve.
SERVING_ENV = {
    "VLLM_GLM5NEXT_DENSE_MLA": "0",       # sparse is the serving path, not the scaffold
    "VLLM_GLM5NEXT_DSA_FORCE": "1",
    "VLLM_GFX906_MQA_LOGITS_TILED": "1",
    "VLLM_GFX906_PAGED_MQA_TILED": "1",
    "VLLM_GFX906_SPARSE_CG": "1",         # without this there is no graph to inventory
    "VLLM_GFX906_SPARSE_FUSED_DRAFT": "1",
    "VLLM_GFX906_MHC_TRITON": "1",
    "VLLM_CUSTOM_ALLREDUCE_ALGO": "2stage_pull",
}


def host_mem_available_gib() -> float:
    """MemAvailable in GiB, or -1 if unreadable.

    A probe at real dims OOM-killed the resident inference server: 62 GiB host RAM, llama-server alone
    holding ~42.5 GiB of mapped weights, so an 8-worker TP8 boot competes with it and the OOM killer
    takes the largest RSS -- the model, not the probe. Losing that unit loses the caller's session, so
    this is a hard gate that refuses when the number cannot be read rather than hoping.
    """
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except (OSError, ValueError):
        return -1.0
    return -1.0


def http_code(port: int, path: str = "/v1/models", timeout: int = 5) -> int:
    """Is the PROBE's own server answering? Distinct from health(), which asks about the resident
    inference server on :8000 -- conflating the two is how a readiness check silently asks a
    different process (and here, raised TypeError out of the poll loop because `health()` takes no
    arguments at all)."""
    try:
        r = subprocess.run(["curl", "-s", "-m", str(timeout), "-o", "/dev/null",
                            "-w", "%{http_code}", f"http://127.0.0.1:{port}{path}"],
                           capture_output=True, text=True, timeout=timeout + 10)
        return int(r.stdout.strip() or 0)
    except Exception:
        return 0


def health() -> int:
    try:
        r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", HEALTH],
                           capture_output=True, text=True, timeout=15)
        return int(r.stdout.strip() or 0)
    except Exception:
        return 0


def free_vram_gib() -> float | None:
    """Least free VRAM across cards, in GiB, or None if unreadable.

    Checked because vLLM reads gpu-memory-utilization as a fraction of TOTAL and aborts at
    startup if the cards are not that free -- an abort that looks like a model bug and is really
    'someone else lives here'."""
    try:
        r = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"],
                           capture_output=True, text=True, timeout=60)
        d = json.loads(r.stdout)
    except Exception:
        return None
    vals = []
    for v in d.values():
        try:
            vals.append((int(v["VRAM Total Memory (B)"]) - int(v["VRAM Total Used Memory (B)"]))
                        / 2**30)
        except (KeyError, TypeError, ValueError):
            continue
    return min(vals) if vals else None


def refuse(reason: str) -> int:
    print(f"REFUSED: {reason}", flush=True)
    return 2


def preflight(args) -> int | None:
    """Safety gates, all of them cheap and all of them about the box hazard."""
    if not HIP_TRACE_SO.exists():
        return refuse(f"{HIP_TRACE_SO} missing -- run tools/gfx906_fence/build_hip_trace.sh. "
                      "Without the shim there is no inventory, only a boot.")
    if not TINY_GEN.exists():
        return refuse(f"{TINY_GEN} missing; the probe needs the tiny-config generator")
    if os.system("pgrep -f '[v]llm serve' >/dev/null 2>&1") == 0:
        return refuse("a vllm serve is already running (this probe uses port "
                      f"{args.port} and all 8 GPUs)")
    free = free_vram_gib()
    if free is not None and args.gmu <= 0:
        args.gmu = auto_gmu(free)
        print(f"[probe] gpu-memory-utilization set to {args.gmu} "
              f"(85% of {free:.1f} GiB free on the worst card)", flush=True)
    if free is None:
        print("[probe] could not read VRAM headroom (rocm-smi); continuing", flush=True)
    elif free < args.min_free_gib:
        return refuse(f"only {free:.1f} GiB free on the worst card; this probe needs "
                      f"~{args.min_free_gib:.1f} GiB per card for the tiny dummy-weight model. "
                      "llama-server holds ~25 GiB/card; the real 45-layer model needs 22.2 "
                      "GiB/card and cannot run beside it at all.")
    else:
        print(f"[probe] VRAM headroom: {free:.1f} GiB free on the worst card", flush=True)
    ram = host_mem_available_gib()
    print(f"[probe] host MemAvailable={ram:.1f} GiB (floor {args.min_free_ram_gib} GiB; the resident "
          "inference server holds ~42 GiB of mapped weights)", flush=True)
    if ram < args.min_free_ram_gib:
        print(f"CAPTURE-PROBE: REFUSED (nothing launched): host MemAvailable {ram:.1f} GiB is below "
              f"the {args.min_free_ram_gib} GiB floor. A TP8 probe needs host RAM as well as VRAM, "
              "and the kernel OOM killer takes the largest RSS -- which is llama-server, i.e. the "
              "caller's own session. Lower --layers or free host RAM; do not launch and hope.",
              flush=True)
        return 2
    h = health()
    if h != 200:
        return refuse(f"llama-server on :8000 is not healthy (got {h}). This probe must leave it "
                      "running -- it is the session that runs the probe. Fix that before adding "
                      "GPU load, not after.")
    return None


def tiny_model(args, out: Path) -> Path:
    """Generate (or reuse) the architecturally-identical tiny config."""
    cfg = out / "config.json"
    if cfg.exists() and not args.regen_model:
        # Reuse ONLY if the file on disk describes the model being asked for. It happily reused a
        # 12-layer real-hidden config for a run whose banner said `layers=4`, and then the run
        # "measured" a model nobody requested while every printed line looked self-consistent.
        # Comparing three fields is enough to catch the knobs this probe actually varies.
        want = {"num_hidden_layers": args.layers, "n_routed_experts": args.experts}
        try:
            have = json.loads(cfg.read_text())
        except (OSError, ValueError):
            have = {}
        # The generator flattens text_config onto the top level; read whichever shape is present so
        # this check does not silently compare against nothing.
        src = have if "num_hidden_layers" in have else have.get("text_config", {})
        mismatch = {k: (src.get(k), v) for k, v in want.items() if src.get(k) != v}
        # Quantization is part of the SHAPE of the measurement: an unquantized config inventories
        # fp16 GEMMs and every kernel name in the report is wrong for the served model. A config can
        # match on layer/expert counts and still be the wrong model, which is precisely how the
        # published 37k-node inventory was produced.
        if args.quant and "quantization_config" not in src:
            mismatch["quantization_config"] = ("ABSENT", "compressed-tensors")
        elif not args.quant and "quantization_config" in src:
            mismatch["quantization_config"] = ("PRESENT", "absent")
        if args.real_hidden and src.get("hidden_size") == 256:
            mismatch["hidden_size"] = (src.get("hidden_size"), "real")
        elif not args.real_hidden and src.get("hidden_size") not in (None, 256):
            mismatch["hidden_size"] = (src.get("hidden_size"), 256)
        if mismatch:
            print(f"[probe] config on disk does not match this request: "
                  f"{ {k: f'have {a} want {b}' for k, (a, b) in mismatch.items()} } -- "
                  f"regenerating instead of measuring the wrong model", flush=True)
        else:
            return out
    out.mkdir(parents=True, exist_ok=True)
    # The generator owns the architecture, and --layers/--experts/--real-hidden are passed THROUGH
    # to it rather than emulated here: it is the one that knows how to truncate the per-layer type
    # schedules to the layer count. A second copy of that logic is how a model ends up with a
    # schedule describing a different number of layers than it has.
    #
    # This pass-through was added by a patch that did not apply and asserted nothing, so the probe
    # printed `dims=real-dims layers=12` while generating a 4-layer hidden=256 model. Every number
    # from that run was for a model that did not exist as described. Print what is ASKED for and
    # the generator prints what it BUILT; compare them.
    # --quant is NOT optional for this purpose. Without it the generator drops
    # quantization_config, and the capture then inventories UNQUANTIZED GEMMs instead of the
    # W4A16 WNA16 kernels the checkpoint actually serves -- a bill of materials for a model we do
    # not run, produced by a run that looked completely healthy.
    cmd = [str(PY), str(TINY_GEN), str(out), "--real", Path(REAL_MODEL),
           "--real-mla-dims", "--quant", "--mtp"]
    if args.layers:
        cmd += ["--layers", str(args.layers)]
    if args.experts:
        cmd += ["--experts", str(args.experts)]
    if args.real_hidden:
        cmd += ["--real-hidden"]
    if args.index_topk:
        cmd += ["--index-topk", str(args.index_topk)]
    if args.regen_model:
        cmd += ["--regen-model"]
    print("[probe] generating tiny config:", " ".join(shlex.quote(str(c)) for c in cmd),
          flush=True)

    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    tail = (r.stdout + r.stderr).strip().splitlines()[-4:]
    print("\n".join(tail)[:900], flush=True)
    if cfg.exists():
        try:
            j = json.loads(cfg.read_text())
            print(f"[probe] tiny config: layers={j.get('num_hidden_layers')} "
                  f"experts={j.get('n_routed_experts')} "
                  f"topk={j.get('num_experts_per_tok')} mtp={j.get('num_nextn_predict_layers')} "
                  f"index_topk={j.get('index_topk')}", flush=True)
        except (OSError, ValueError):
            pass
    if r.returncode != 0 or not cfg.exists():
        raise SystemExit("tiny config generation failed; refusing to fall back to the real "
                         "model, which cannot be allocated beside llama-server")
    return out


def auto_gmu(min_free_gib: float, total_gib: float = 32.0) -> float:
    """gpu-memory-utilization that this machine can satisfy right now.

    vLLM refuses to start unless *free* VRAM >= gpu_memory_utilization * TOTAL, and it states the
    rule as a fraction of total -- which reads as "we have 32 GiB" to anyone who forgot that
    llama-server is holding ~25 GiB of it. The probe therefore sizes its own ask from measured
    free memory and takes 85% of it, leaving slack for activation and the graph pool. Without
    this the run dies with 'Free memory on device cuda:6 (2.87/31.98 GiB) on startup is less than
    desired' -- a memory-policy refusal that looks exactly like a model that cannot fit.
    """
    g = 0.85 * (min_free_gib / total_gib)
    return max(0.05, min(0.95, round(g, 3)))


def make_tp_compatible(cfg: Path, tp: int) -> list[str]:
    """Round head-like counts up to a multiple of TP in the GENERATED config.

    The tiny config shrinks heads (4 attention heads), and vLLM's SpeculativeConfig rejects
    `heads % tp != 0` -- a fair rule, since a tensor-parallel shard of 4 heads over 8 ranks is
    half a head each. Rounding the *generated artifact* is the right place for this: the
    generator owns architecture, this only reconciles it with the chosen TP.

    Printed field by field, because an inventory captured at 8 heads is not shaped like one
    captured at 64, and a silent shape edit is precisely how a probe ends up describing a model
    that nobody runs. Kernel IDENTITY survives this; node COUNTS and tile decisions do not.
    """
    try:
        j = json.loads(cfg.read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read {cfg}: {exc}")
    text = j.get("text_config", j)
    changes: list[str] = []
    for k, v in list(text.items()):
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            continue
        # ONLY head-like counts. Including "expert" here sounded reasonable and was wrong: it
        # rewrote num_experts_per_tok 2 -> 8 on an 8-expert model, i.e. every expert active,
        # which is a different MoE and would have been captured as one. Top-k and expert counts
        # are architecture; vLLM's TP rule is about sharding heads.
        if "head" not in k:
            continue
        if v % tp == 0:
            continue
        new = ((v + tp - 1) // tp) * tp
        text[k] = new
        changes.append(f"{k}: {v} -> {new}")
    if changes:
        cfg.write_text(json.dumps(j, indent=2) + "\n")
    return changes


def serve_argv(model_dir: Path, args) -> list[str]:
    """Serve argv: the serving path's structure, with the work removed.

    Flags that change graph STRUCTURE are kept (TP, spec-decode, sparse backend, mHC route).
    Flags that only produce throughput are shrunk (max-model-len, max-num-seqs), because the
    node list does not depend on them and memory does.
    """
    spec = {"method": "mtp", "num_speculative_tokens": args.spec_tokens}
    return [
        "serve", str(model_dir),
        "--served-model-name", "GLM-5.3-Flash",
        "--tensor-parallel-size", str(args.tp),
        "--load-format", "dummy",              # allocate, never read: no 117.5 s loader
        "--max-model-len", str(args.max_model_len),
        "--max-num-seqs", str(args.max_num_seqs),
        "--gpu-memory-utilization", str(args.gmu),
        # No --swap-space: this vLLM removed the flag and argparse dies on the whole boot.
        # Bound the KV pool EXPLICITLY. Without this, vLLM sizes KV as
        # (gpu_memory_utilization * total) - its_own_usage, which is a number computed as if the
        # machine were empty -- and then tries to allocate it. Beside llama-server that
        # allocation is the thing that OOMs, and the crash names the allocator, not the sizing
        # rule. Block count is the honest knob here: the probe never runs a request, so it needs
        # enough blocks to satisfy a dummy run, not a working set.
        "--num-gpu-blocks-override", str(args.gpu_blocks),
        "--skip-mm-profiling",
        "--speculative-config", json.dumps(spec),
        "--host", "127.0.0.1", "--port", str(args.port),
    ] + (["--enforce-eager"] if args.enforce_eager else [])
    if args.enforce_eager:
        # --enforce-eager turns off CUDA graphs; it does NOT turn off torch.compile. vLLM's
        # piecewise-compile path traces the module graph, and nn.Module forward hooks are invisible
        # to a traced call: the first region run installed 13 hooks per rank, ticked its collector
        # 279 times, and reported begun=0 -- hooks installed, never fired. Compilation mode NONE is
        # what makes the Python modules actually be called.
        argv += ["--compilation-config", json.dumps({"mode": 0})]
    # No "--no-enforce-eager": vLLM declares --enforce-eager as a store-true flag, so the
    # negative form is an argparse error and the whole boot dies on the command line. Omitting
    # the flag is what "graphs on" means here.


def drive_work(port: int, n_req: int, url_path: str = "/v1/completions") -> int:
    """Send small completion requests so there IS something to measure.

    This was not obvious and cost four runs. The region hooks are installed in
    compile_or_warm_up_model -- after the profiling/warmup forwards -- and in eager mode there is
    no capture pass afterwards. A probe that never sends a request therefore installs hooks on a
    model that is never run again: 13 hooks installed, collector ticking 278 times, begun=0. The
    instrument was fine; nothing was asked of it.
    """
    import json as _json
    import urllib.error
    import urllib.request
    body = _json.dumps({"model": "GLM-5.3-Flash", "prompt": "Hi.", "max_tokens": 24,
                        "temperature": 0.0}).encode()
    ok, why = 0, ""
    for i in range(n_req):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{url_path}", data=body,
                                    headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status == 200:
                    ok += 1
                    why = ""
                else:
                    why = f"HTTP {r.status}"
        except urllib.error.HTTPError as e:
            # The status alone is not enough to act on; vLLM puts the reason in the body.
            why = f"HTTP {e.code}: {e.read(400).decode(errors='replace')[:220]}"
            break
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            why = f"{type(e).__name__}: {e}"
            break
    if why:
        print(f"[probe] request failed after {ok} ok: {why}", flush=True)
    return ok


def graph_records(trace_glob: str):
    """Parse `# graph` / `# kernel` records straight out of the traces."""
    graphs, cur = [], None
    for path in sorted(glob.glob(trace_glob)):
        try:
            fh = open(path, errors="replace")
        except OSError:
            continue
        with fh:
            for ln in fh:
                p = ln.split()
                if len(p) > 2 and p[0] == "#" and p[1] == "graph":
                    d = dict(x.split("=", 1) for x in p[2:] if "=" in x)
                    d["file"] = os.path.basename(path)
                    d["_k"] = 0
                    graphs.append(d)
                    cur = d
                elif len(p) > 2 and p[0] == "#" and p[1] == "kernel" and cur is not None:
                    try:
                        cur["_k"] += int(p[2])
                    except ValueError:
                        pass
    return graphs


def survivors(proc: subprocess.Popen) -> list:
    """PIDs still alive in the probe's own process group.

    Uses `ps -g <pgid>` rather than pgrep -f: a pattern that appears in the caller's own command
    line matches the caller, and a kill loop built that way has SIGTERMed this shell before
    (documented box hazard).
    """
    try:
        pgid = os.getpgid(proc.pid)
    except (OSError, ProcessLookupError):
        return []
    try:
        r = subprocess.run(["ps", "-o", "pid=,stat=,", "-g", str(pgid)],
                           capture_output=True, text=True, timeout=15)
    except (subprocess.TimeoutExpired, OSError):
        return []
    out = []
    for line in r.stdout.splitlines():
        f = line.split()
        if len(f) >= 2 and f[0].isdigit() and "Z" not in f[1]:
            out.append(int(f[0]))
    return out


def kill_group(proc: subprocess.Popen, why: str) -> None:
    """TERM the process group, then the group again harder if it lingers.

    vLLM's teardown after a mid-capture kill is slow and noisy; that is expected and is not a
    bug to chase. What matters is that nothing keeps the cards: a wedged 8-rank job holds its
    devices and starves the serving session.
    """
    # NOTE the removed early `return` when the launcher had already exited. The launcher can exit
    # while its TP8 children keep running in the same process group -- which is exactly how one run
    # left `vllm serve` holding all 8 GPUs and port 8123 after the probe reported completion, and
    # how the next run then "correctly refused" while the leak sat invisible. Exit status of the
    # parent says nothing about the group.
    if proc.poll() is None:
        print(f"[probe] stopping server ({why})", flush=True)
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    for _ in range(40):
        if proc.poll() is not None:
            break
        time.sleep(1)
    else:
        print("[probe] still alive after 40 s of SIGTERM; sending SIGKILL to the group",
              flush=True)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    time.sleep(3)
    # VERIFY the teardown, and say so out loud either way. A probe that leaks a TP8 server does not
    # merely waste VRAM: it holds the devices the next measurement needs and occupies the port, so
    # the next run's readiness check sees a server that is not its own.
    left = survivors(proc)
    if left:
        print(f"[probe] TEARDOWN INCOMPLETE: {len(left)} process(es) still in the probe's group "
              f"pids={left[:12]}. Reap them before starting anything else -- and never kill -9 a "
              "PID you have not checked, never anything on port 8000 (the resident inference "
              "server).", flush=True)
    else:
        print("[probe] teardown verified: no processes left in the probe's group", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--real-hidden", action="store_true",
                    help="keep the real hidden_size / intermediate sizes. The default tiny "
                         "profile runs at hidden=256, which is fine for kernel IDENTITY and "
                         "launch latency and WRONG for kernel TIMES: a 4096-wide GEMM priced at "
                         "256 is fiction. Any number quoted from a run must name its mode.")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--spec-tokens", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=512)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--gmu", type=float, default=0.0,
                    help="0 = auto-size from measured free VRAM (see auto_gmu). Note the flag is "
                         "a fraction of TOTAL, so beside llama-server it is a ceiling on the "
                         "whole machine rather than a budget for us")
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--deadline", type=float, default=1500.0)
    ap.add_argument("--gpu-blocks", type=int, default=512,
                    help="explicit KV size; 512 blocks is ample for a dummy run and keeps the "
                         "allocation inside whatever the resident server left behind")
    ap.add_argument("--region-every", type=int, default=64,
                    help="emit a region ledger every N completed region samples")
    ap.add_argument("--requests", type=int, default=6,
                    help="completion requests to send in eager mode; hooks are installed after "
                         "warmup, so without requests there is nothing to time")
    ap.add_argument("--ready-grace", type=float, default=180.0,
                    help="how long to keep polling after the server is ready; the deadline is a "
                         "cap on a hung boot, not the expected runtime")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--min-free-ram-gib", type=float, default=28.0,
                    help="host RAM floor for a TP8 probe: the resident inference server holds ~42 "
                         "GiB of mapped weights and an OOM kill takes the largest RSS")
    ap.add_argument("--min-free-gib", type=float, default=2.0)
    ap.add_argument("--min-nodes", type=int, default=8,
                    help="a captured decode graph must hold at least this many kernel nodes")
    ap.add_argument("--out", default=os.environ.get("GFX906_PROBE_DIR", str(Path.cwd() / "capture_probe")))
    ap.add_argument("--index-topk", type=int, default=None,
                    help="DSA sparse-attention fan-out (real checkpoint: 2048)")
    ap.add_argument("--quant", action="store_true", default=True,
                    help="keep the checkpoint's quantization_config (default ON: an unquantized "
                         "capture inventories the wrong GEMM kernels and looks entirely healthy)")
    ap.add_argument("--no-quant", dest="quant", action="store_false")
    ap.add_argument("--regen-model", action="store_true",
                    help="regenerate tiny/config.json instead of reusing the file on disk. "
                         "Without this, a config change is SILENTLY IGNORED and the run measures "
                         "whatever model was generated last -- which is how a --layers 12 "
                         "--real-hidden run quietly ran the old 4-layer hidden=256 model.")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="no CUDA graphs: the graph inventory cannot pass, but the region timer "
                         "can. Regions exist only in eager execution, so this is the mode that "
                         "produces a per-module device-time ledger.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    trace_dir = out / "traces"
    mode = "real-dims" if args.real_hidden else "tiny(hidden=256: identity+latency only)"
    print(f"[probe] model=dummy layers={args.layers} experts={args.experts} dims={mode} "
          f"tp={args.tp} spec={args.spec_tokens}", flush=True)

    bad = preflight(args)
    if bad is not None:
        return bad

    model_dir = tiny_model(args, out / "tiny")
    for ch in make_tp_compatible(model_dir / "config.json", args.tp):
        print(f"[probe] TP reconciliation in tiny config: {ch}", flush=True)
    argv = serve_argv(model_dir, args)
    # The shim substitutes %p with each rank's pid; glob must therefore ask for the
    # SUBSTITUTED names. Passing the template ("trace_%p.txt") matches nothing, and the probe sat
    # out its entire deadline reporting "no capture" while 256 graph records sat on disk.
    trace_tmpl = str(trace_dir / "trace_%p.txt")
    trace_glob = trace_tmpl.replace("%p", "*")
    env = dict(os.environ)
    env.update(SERVING_ENV)
    env["HIP_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "fork"
    env["GFX906_HIP_TRACE_FILE"] = trace_tmpl
    env["GFX906_HIP_TRACE_GRAPHS"] = "1"
    env["GFX906_HIP_TRACE_EVERYSEC"] = "0"      # topology run: no host-time census wanted
    env["VLLM_GFX906_TRITON_MAP"] = "1"
    if args.enforce_eager:
        # Regions are bracketed in Python, so a captured graph replays without them; eager mode is
        # the only mode where the region timer has anything to say. Boot warmup runs real forwards,
        # so samples arrive without serving a single request.
        env["VLLM_GFX906_REGION_TIMER"] = "1"
        env["VLLM_GFX906_REGION_EVERY"] = str(args.region_every)
    # APPEND. The environment script preloads the NCCL shim that libtorch_hip resolves
    # ncclCommResume from; replacing LD_PRELOAD makes torch fail to import and the run looks
    # like a broken probe instead of a broken command line.
    env["LD_PRELOAD"] = " ".join(dict.fromkeys(
        [str(HIP_TRACE_SO)] + [p for p in (env.get("LD_PRELOAD") or "").split() if p]))

    if args.dry_run:
        print("[probe] dry run; argv would be:\n  ", " ".join(shlex.quote(x) for x in argv),
              flush=True)
        print(f"[probe] traces -> {trace_tmpl} (read back as {trace_glob})\n[probe] env adds: "
              f"{', '.join(sorted(SERVING_ENV))}, LD_PRELOAD={env['LD_PRELOAD']}", flush=True)
        print("[probe] no weights read, no KV filled, no requests served, llama-server untouched",
              flush=True)
        return 0

    trace_dir.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(trace_dir / "trace_*.txt")):
        os.unlink(f)
    log = open(out / "probe_server.log", "w")
    # The env script must be SOURCED (it sets LD_LIBRARY_PATH for rccl-gfx906 and LD_PRELOAD);
    # run through bash -lc so the child inherits exactly the serving environment.
    env_src = f"source {shlex.quote(str(ENV_SCRIPT))} >/dev/null 2>&1; " if ENV_SCRIPT.exists() else ""
    shell = env_src + " ".join(
        [shlex.quote(str(VLLM))] + [shlex.quote(a) for a in argv])
    t0 = time.time()
    proc = subprocess.Popen(["bash", "-lc", shell], stdout=log, stderr=subprocess.STDOUT,
                            env=env, preexec_fn=os.setsid, cwd=str(out))
    print(f"[probe] server pid={proc.pid}; log {out/'probe_server.log'}; deadline "
          f"{args.deadline:.0f}s", flush=True)

    captured: list[dict] = []
    reason = "deadline expired with nothing recorded"
    t_ready = None
    drove = 0
    FAILURE = ("EngineCore initialization failed", "EngineCore failed",
               "WorkerProc initialization failed", "Traceback (most recent call last)")
    try:
        while time.time() - t0 < args.deadline:
            if proc.poll() is not None:
                reason = f"server exited early rc={proc.returncode} (see probe_server.log)"
                break
            try:
                ltxt = (out / "probe_server.log").read_text(errors="replace")
            except OSError:
                ltxt = ""
            # Readiness is a 200 from /v1/models, not a log substring. "Starting vLLM server on
            # http://..." is printed BEFORE uvicorn binds, and treating it as ready produced twelve
            # "Connection refused" retries against a port nothing listened on -- while the log said
            # the app had started, so the two signals contradicted each other and neither was true.
            if t_ready is None and http_code(args.port, "/v1/models") == 200:
                t_ready = time.time()
                print(f"[probe] server ready at {t_ready - t0:.0f}s "
                      f"(deadline was {args.deadline:.0f}s)", flush=True)
            if args.enforce_eager:
                # A real ledger means a region line with a NON-ZERO sample count. Matching on
                # "region-timer" alone passed a run that measured nothing, because the
                # hooks-installed banner and the `regions=0` exit report both contain it.
                if re.search(r"region=\S+ n=[1-9][0-9]* ", ltxt):
                    reason = "region timer produced a ledger"
                    captured = [{"kernel_nodes": "0", "nodes": "n/a",
                                 "distinct_kernels": "n/a", "via": "eager"}]
                    break
                if t_ready is not None and drove == 0:
                    # The server answers /v1/completions a moment after "startup complete", so the
                    # first attempts can fail; retry quietly and report only real progress. The
                    # first version logged "drove 0" once per poll for minutes, which buried every
                    # line worth reading in the output.
                    drove = drive_work(args.port, args.requests)
                    if drove:
                        print(f"[probe] drove {drove} completion request(s) so regions have work "
                              f"to time", flush=True)
                    continue
                if any(sig in ltxt for sig in FAILURE):
                    reason = "server reported a boot failure"
                    break
                # Bounded post-ready wait. The deadline is a CAP on a hung boot, not the expected
                # runtime: every one of the first four eager runs consumed the entire deadline
                # because the loop had no other exit, which made a timeout indistinguishable from
                # a result and hid the fact that nothing was ever measured.
                if t_ready is not None and time.time() - t_ready > args.ready_grace:
                    reason = (f"ready {time.time() - t_ready:.0f}s ago with no ledger "
                              f"(drove {drove} requests)")
                    break
                time.sleep(3)
                continue
            graphs = graph_records(trace_glob)
            # A log line saying capture finished is evidence, not decoration: if the shim ever
            # stops binding, the probe must report "no inventory" rather than "no capture",
            # because those two failures mean opposite things about the engine.
            big = [g for g in graphs if int(g.get("kernel_nodes", 0)) >= args.min_nodes]
            if big:
                captured = big
                reason = (f"captured {len(big)} graph(s), max kernel_nodes="
                          f"{max(int(g['kernel_nodes']) for g in big)}")
                break
            if any(sig in ltxt for sig in FAILURE):
                reason = "server reported a boot failure"
                break
            if t_ready is not None and time.time() - t_ready > args.ready_grace:
                reason = ("ready {:.0f}s ago with no inventory".format(time.time() - t_ready))
                break
            time.sleep(5)
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        kill_group(proc, reason if not captured else "capture recorded; nothing to serve")
        log.close()

    graphs = graph_records(trace_glob)
    print(f"\n[probe] {reason}", flush=True)
    if args.enforce_eager:
        try:
            ltxt = (out / "probe_server.log").read_text(errors="replace")
        except OSError:
            ltxt = ""
        blocks = [ln for ln in ltxt.splitlines()
                  if re.search(r"region=\S+ n=[0-9]+ med_ms=", ln)
                  or "region-timer] reason=" in ln or "region_med_sum_ms" in ln
                  or "hooks installed" in ln]
        print(f"[probe] region-timer lines: {len(blocks)}", flush=True)
        for ln in blocks[-24:]:
            print("   " + ln.strip()[:118], flush=True)
        measured = [ln for ln in blocks if re.search(r"region=\S+ n=[1-9][0-9]* med_ms=", ln)]
        if not measured:
            print("\nCAPTURE-PROBE: FAIL (eager) -- no region ledger. Read the report line: "
                  "begun=0 means the hooks never fired (model runs through a traced/compiled path, "
                  "or the hooked names are not on it); begun>0 with regions=0 means samples were "
                  "taken and not collected. This probe passes --compilation-config mode=0 for "
                  "exactly that reason.", flush=True)
            return 1
        print("\nCAPTURE-PROBE: PASS (eager region ledger)", flush=True)
        h = health()
        print(f"[probe] llama-server health after run: {h} (must be 200)", flush=True)
        return 0 if h == 200 else 1
    print(f"[probe] graph records in traces: {len(graphs)}; elapsed {time.time()-t0:.0f}s",
          flush=True)
    for g in graphs[:8]:
        print(f"   {g['file']}: nodes={g.get('nodes')} kernel_nodes={g.get('kernel_nodes')} "
              f"distinct={g.get('distinct_kernels')} via={g.get('via')}", flush=True)

    if not captured and "less than desired" in (out / "probe_server.log").read_text(
            errors="replace"):
        print("[probe] this was a VRAM *policy* refusal, not an out-of-memory. "
              "gpu-memory-utilization is a fraction of TOTAL and llama-server holds most of it; "
              "re-run with --gmu below the free fraction, or shrink llama-server's KV cache.",
              flush=True)

    if not captured:
        try:
            logtxt = (out / "probe_server.log").read_text(errors="replace")
        except OSError:
            logtxt = ""
        if "Graph capturing finished" in logtxt:
            print("\n[probe] the SERVER REPORTS CAPTURE FINISHED but no inventory records were "
                  "found. That is an instrumentation failure, not an engine failure: check that "
                  "LD_PRELOAD reached the workers and that the graph-instantiate wrappers still "
                  "bind (tools/gfx906_fence/test_graph_inventory.sh).", flush=True)
    if not captured:
        print("\nCAPTURE-PROBE: FAIL -- no captured graph met --min-nodes "
              f"{args.min_nodes}. Read that as a result: either CUDA graphs did not engage "
              "(check VLLM_GFX906_SPARSE_CG, and see docs/gfx906/glm53-flash.md) "
              "or the tiny config took a different code path than serving.", flush=True)
        h = health()
        print(f"[probe] llama-server health after run: {h} (must be 200)", flush=True)
        return 1

    # Composition gate. `--min-nodes` asks "did ANY graph get big enough", which a drafter-only capture
    # satisfies: in the 2026-11-29 run every captured graph held exactly one KV write and one MoE align --
    # one layer-pass, the MTP drafter's -- while the target's graph, which on that config would carry four
    # KV writes and two MoE aligns, was never recorded. A probe that reports PASS on that has inventoried
    # the wrong component, and the per-layer node census built on it was 4x off. The divisor and the
    # attribution now come from the graphs themselves, not from a flag or from "capture finished" logging.
    composition_ok = None
    try:
        import glob as _glob
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location("symbolize_trace",
                                             REPO / "tools/gfx906_fence/symbolize_trace.py")
        _st = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_st)
        comp: dict = {}
        for tf in sorted(_glob.glob(str(trace_glob))):
            _libs, _k, gs, _m, symt = _st.parse_trace(open(tf, errors="replace").read())
            mcfg = _st.model_shape(model_dir / "config.json")
            for g in gs:
                lp, _mk, _nt = _st.layer_passes(g["nodes"], lambda nm: _st.resolve_name(nm, {}, symt), mcfg)
                key = (g.get("phase", "?"), lp)
                comp[key] = comp.get(key, 0) + 1
        if comp:
            print("\n[probe] captured-graph composition (layer-passes MEASURED from the graph's own markers "
                  "-- mHC pairs first, since every layer emits 2; KV writes count only sparse-attention "
                  "layers, so they are NOT a per-layer marker on a KDA model):", flush=True)
            for (ph, lp), n in sorted(comp.items()):
                print(f"    phase={ph:16s} layer_passes={lp}  graphs={n}", flush=True)
            composition_ok = sum(n for (ph, _l), n in comp.items()
                                 if ph == "target_capture") > 0
            if not composition_ok:
                print("[probe] NO captured graph is attributed to `target_capture`. This run inventoried "
                      "the drafter's layer, not the model being served: any per-layer node figure from it "
                      "describes the wrong component. Fix the capture (or the mark) before quoting it.",
                      flush=True)
    except Exception as _exc:                                    # noqa: BLE001
        print(f"[probe] composition check did not run ({type(_exc).__name__}: {_exc}) -- reporting that "
              "rather than assuming the served model was captured", flush=True)
        composition_ok = None

    print("\n[probe] bill of materials (counts are NODES, not time):", flush=True)
    subprocess.run([str(PY), str(REPO / "tools/gfx906_fence/join_inventory.py"), trace_glob,
                    "--top", str(args.top), "--aggregate"], check=False)
    h = health()
    print(f"\n[probe] llama-server health after run: {h} (must be 200)", flush=True)
    if composition_ok is False:
        print("CAPTURE-PROBE: FAIL(capture) -- graphs were captured, but none of them is the served "
              "model's decode pass. Treat every node figure above as about the drafter.", flush=True)
        return 1
    if composition_ok is None:
        print("CAPTURE-PROBE: PASS(capture), composition NOT MEASURED -- do not attribute these graphs "
              "to target or drafter without re-running the check", flush=True)
    print("CAPTURE-PROBE: PASS" if (h == 200 and composition_ok is not False) else
          "CAPTURE-PROBE: PASS(capture) BUT llama-server health lost -- restore before anything "
          "else", flush=True)
    return 0 if h == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
