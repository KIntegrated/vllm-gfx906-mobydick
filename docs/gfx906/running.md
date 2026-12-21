# Running & building the gfx906 fork

Quick reference so this doesn't have to be rediscovered. Two environments:
the **local editable `.venv`** (canonical since 2026-08-16, §0) and the
legacy **docker images** (§1–4). Hardware + toolchain selection + source
mount are the three things that consistently trip people up.

**Host:** single AMD MI60 (32 GB, gfx906). All examples use
`HIP_VISIBLE_DEVICES=0`. This is a **hostless ROCm** -> every container needs
`--device /dev/kfd --device /dev/dri` plus the video/render group IDs.

---

## 0. Local venv (canonical environment)

The serving benches moved out of docker on 2026-08-16. The `.venv` holds an
editable install of this repo; the compiled extensions live in-tree.

```bash
# /opt/rocm is the default ROCm toolchain on this box — no env sourcing
# needed (HK-1, confirmed 2026-08-29: serving boots + in-process suite +
# FA micro-bench all run without it). rocminfo resolves via /usr/bin.
```

- **Triton: stock upstream v3.8.0** (since 2026-09-15; upstream carries gfx906 as
  `ISAFamily::GCN5_1`, so the old ai-infos fork is only a rollback). Build recipe +
  the two build gotchas and the PyPI-wheel caveat: `README.md` ("TRITON 3.8.0").
  A fresh Triton *version* recompiles every Triton kernel it uses on first boot
  (~450 s with a cold cache) — one-time per version change.
- **torch is installed by hand, not from upstream's requirements** (2026-12-20):
  upstream v0.35.0 deleted `requirements/build/rocm.txt`, whose fork copy was
  where the manual-pin comments lived. This fork builds against the gfx906-native
  TheRock/ROCm 7.14 torch (`2.13.0+gfx906.2026xxxx`) instead of the AMD
  multi-arch wheel named in `requirements/rocm.txt`, plus stock upstream Triton
  v3.8.0 (above). Install/upgrade torch manually before `uv pip install -e .`;
  `amdsmi` is left to the ROCm stack rather than pinned to a wheel (a broken
  amdsmi is tolerated at import — see the amdsmi note below).
- **TP=2+ serving needs the HIP blocking-sync `.pth` shim, once per venv**
  (2026-08-25): without it, every TP worker permanently pegs 1-2 host
  cores at ~100%+ each for the life of the process (HIP's default
  `hipDeviceScheduleAuto` resolves to active-wait whenever GPU count <
  CPU thread count — true of almost any TP box — and the flag can only
  be flipped before the process's first HIP queue is created, so it
  must run before torch/vLLM import anything; see
  `degradation_details.md` 2026-08-25 for the full trace). One-time
  setup:

  ```bash
  cp docs/gfx906/gfx906-blocking-sync.pth .venv/lib/python3.12/site-packages/
  ```

  Then export `VLLM_GFX906_HIP_LIB_PATH` (the absolute path to your ROCm
  install's `libamdhip64.so`) alongside `LD_LIBRARY_PATH` in every launch
  — a bare SONAME search fails silently at this early point if
  `LD_LIBRARY_PATH` isn't already populated:

  ```bash
  export VLLM_GFX906_HIP_LIB_PATH=/opt/rocm/lib/libamdhip64.so.7
  ```
  (2026-08: ROCm 7.14 lives at `/opt/rocm`; the old custom
  `/opt/rocm-7.14` install was removed — update the path to match your
  install's `lib/`.)

  Set `VLLM_GFX906_HIP_BLOCKING_SYNC=0` to disable (e.g. if
  lowest-dispatch-latency active-wait matters more than idle CPU for a
  given deployment). This `.pth` file must be re-copied after any fresh
  `.venv` rebuild — it does not survive `uv venv`/`pip install -e .`.

- The system `/opt/rocm` libs are the wrong vintage (libhipsparse symbol
  mismatch; RCCL missing `ncclCommResume` until the 7.14 point release).
- `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` is **required** at import time:
  the venv's `flash_attn` is the `/local/git/flash-attention-gfx906` fork
  without a built C ext; the env selects the Triton-AMD path the ViT
  attention wrapper needs.
- **fastsafetensors** loads: `BENCH_LOAD_FORMAT=fastsafetensors`, 41 s vs
  117 s (2.6×). GDS is unsupported here; the fork's one-line fallback fix
  catches the bare `Exception`. Cost: +2.8 GiB live at init → needs
  `BENCH_GPU_UTIL=0.95` (dense bench uses 0.92 + explicit KV cap instead).
- MoE serving recipe: see `README.md` §Bench recipes. Dense 27B (NFS model,
  no fastsafetensors): `BENCH_GPU_UTIL=0.92 BENCH_KV_MEM=6442450944
  BENCH_MAXSEQS=8 BENCH_BATCHED_TOKENS=4096 BENCH_TEXT_ONLY=1`.

### Building the C/HIP extensions locally

- **`pip install -e .` does NOT compile** (PEP 517 editable flow only links
  the package). Use:

  ```bash
  # No env sourcing needed: /opt/rocm is the default toolchain (HK-1,
  # confirmed 2026-08-29 — build + serving + in-process suite run without
  # it; ROCm resolves to /opt/rocm by default when ROCM_PATH is unset).
  export PATH="$PWD/.venv/bin:$PATH"          # venv cmake must win
  # VLLM_VERSION_OVERRIDE: the branch tag `gfx906-main-pre-promotion` does not
  # parse as a version (setup.py's setuptools_scm step crashes on it); set it
  # to match the existing vllm/_version.py so the build proceeds.
  export VLLM_VERSION_OVERRIDE=0.28.0rc2
  FETCHCONTENT_BASE_DIR=/tmp/vllm-deps \
  HIP_VISIBLE_DEVICES=0 .venv/bin/python setup.py build_ext --inplace
  ```

- `FETCHCONTENT_BASE_DIR` is needed because the in-tree `.deps` is
  root-owned (docker-era); setup.py honours the env var. Reboots wipe
  `/tmp/vllm-deps`, so also export `TRITON_KERNELS_SRC_DIR` at the
  already-fetched package dir (in-tree `.deps/triton_kernels-src` is
  kept) to skip the ROCm/triton git clone:

  ```bash
  export TRITON_KERNELS_SRC_DIR=$PWD/.deps/triton_kernels-src/python/triton_kernels/triton_kernels
  ```
- `ccache` is wired in automatically by setup.py; incremental rebuilds are
  minutes, a full flag-change rebuild of all HIP objects ~5 min on 16 cores.
- **Extra HIP flags**: the `CMAKE_HIP_FLAGS` env var is NOT imported into
  the CMake cache by CMake. Either pass via `CMAKE_ARGS` (no spaces in the
  value; setup.py splits it) or edit
  `build/temp.linux-x86_64-cpython-312/CMakeCache.txt` directly
  (`CMAKE_HIP_FLAGS:STRING=...`) and re-run; ninja rebuilds every object
  whose flags changed.
- **Docker-originated build trees**: a `CMakeCache.txt` created inside
  docker (different ROCm/prefix paths) does not reconfigure cleanly with
  different host paths; delete it for a fresh configure.
- Verify an extension loads:
  `.venv/bin/python -c "import torch; from vllm import _gfx906_fa_C as e; print('OK', e.forward)"`

---

> **Before launching anything that loads weights on this box, read the anti-wedge
> env knobs in [`README.md`](README.md#run-this-box-the-anti-wedge-env-knobs-and-one-precondition):**
> `GPU_PINNED_MIN_XFER_SIZE` (ROCclr pin-in-place) and `NCCL_P2P_DISABLE` (the HSA
> P2P-IPC handshake), plus the drop-caches precondition. Two load-wedge families are
> configured away there; the recipes below assume both are in place.

## 1. Stable launch recipe

```bash
docker run --rm \
  --device=/dev/kfd --device=/dev/dri \
  --ipc host \
  --group-add 993 --group-add 44 \
  -e HIP_VISIBLE_DEVICES=0 -e HF_HUB_OFFLINE=1 \
  -v /data/cache/huggingface:/root/.cache/huggingface:ro \
  -v /tmp/bench:/bench \
  --entrypoint bash \
  <image> -c '...'
```

- `--group-add 993` (render) + `--group-add 44` (video) are required to
  enumerate the GPUs.
- `--ipc host` so the spawn'd engine-core shares memory.
- `HF_HUB_OFFLINE=1` + read-only `/data/cache/huggingface` mount = offline
  model loading. Switch the mount to read-write if a model isn't cached and
  you need to download it.
- Keep leftover processes dead: `VLLM::EngineCore` **hogs VRAM** after a
  crash/kill. Clean with:
  ```bash
  for pid in $(ps -eo pid,args | grep -iE "VLLM::EngineCore" | grep -v grep | awk '{print $1}'); do
    docker run --rm --pid=host --privileged docker.io/library/busybox:latest kill -9 "$pid"
  done
  ```

### Spec-decode capture ladder (the rule, both 0.28 and 0.29 lines)

`CompilationConfig.adjust_cudagraph_sizes_for_spec_decode` rounds every
**explicit** `cudagraph_capture_sizes` entry **up to a multiple of
`uniform_decode_query_len = k+1`** (MTP depth + 1), dedups, drops entries above
`max_cudagraph_capture_size`, and finally lowers that max to the last remaining
entry — so the list you pass is authoritative and nothing is auto-extended.

- **Size the ladder to `max_num_seqs × (k+1)`**, i.e. multiples of `k+1`:
  k=3 with `--max-num-seqs 4` → `[4,8,12,16]`; k=2 (width 3) → `[3,6,9,12]`;
  k=4 (width 5) → `[5,10,15,20]`; ngram n=5 (width 6) → `[6,12,18,24]`.
- **Under-sized lists fail silently**: `[1,2,3,4]` with k=3 collapses to `[4]`
  (B=1 only), so 2–4-request steps run eager — on TP=2 that is the ~7 t/s
  launch-overhead cliff. The generic `[1,2,3,4]` trimmed capture is correct
  **only** for spec-free serving (width 1).
- **TP does not enter the calculation** (token counts are global). Sequence
  parallelism does: with `enable_sp` and `tp > 1`, `multiple_of =
  max(k+1, tp)` and it must divide both — at tp=4 only k=1 (width 2) and k=3
  (width 4) are legal; k=2/4/5 raise `ValueError` at startup.
- Verified on both lines: the function is textually identical in
  `v0.28.0rc2` and `v0.29.0` (the table above reproduces exactly).

### Container images (this fork)

| image | code | ROCm | toolchain / arch override |
|-------|------|------|---------------------------|
| `aiinfos/vllm-gfx906-mobydick:v0.23.1rc0.x-rocm7.2.1-pytorch2.11.0` | upstream 0.23 | 7.2.1 | **`HSA_OVERRIDE_GFX_VERSION=9.0.6` REQUIRED** |
| `mixa3607/vllm-gfx906:0.26.0-rocm-7.2.1-kintegrated` | gfx906 0.26 | 7.2.1 | **`HSA_OVERRIDE_GFX_VERSION=9.0.6` REQUIRED** |
| `mixa3607/vllm-gfx906:0.27.99rc0-rocm-7.14-kintegrated` | gfx906 main | **7.14** | **NO HSA override** (7.14 has native gfx906) |

**Arch override rule:** the 7.2.1 images are built for a different arch and
need `-e HSA_OVERRIDE_GFX_VERSION=9.0.6`; the 7.14 image must **NOT** get that
env var.

### PyTorch / HIP interaction (7.14 gotcha)

On ROCm 7.14, importing torch breaks `amdsmi` (it returns 0 handles), so the
"detect ROCm via amdsmi" path is unreliable. This fork already detects ROCm
via `torch.version.hip` and derives the device name from the GCN arch — just be
aware if you see empty device/ROCm detection on 7.14.

---

### Numerics gate for instruction-tuned checkpoints (and merges)

`benchmarks/kernels/gfx906/ift_chat_gate.py` renders prompts through the model's
own chat template and reports per-prompt first-token top-k logprobs. A raw-text
PPL probe cannot gate these checkpoints at all (Gemma-4-*-it scores PPL 84261 on
raw text while answering correctly through its template), so this is the gate.

It also works as a **reference gate**, which is what makes it useful across builds:

```bash
# on the known-good build: record
BENCH_MODEL=<ckpt> BENCH_SAVE_REF=/local/tmp/ref_<model>.json \
    .venv/bin/python benchmarks/kernels/gfx906/ift_chat_gate.py
# on the candidate build: assert
BENCH_MODEL=<ckpt> BENCH_REF=/local/tmp/ref_<model>.json \
    .venv/bin/python benchmarks/kernels/gfx906/ift_chat_gate.py
```

Assertions: top-1 token id must match (hard), its logprob must stay within
`BENCH_REF_TOL` nats (default 0.5 — the measured INT8-W8A16 vs bf16 spread on this
box is <=0.4), and a continuation change is reported always but only asserted with
`BENCH_REF_STRICT=1` (quantization legitimately changes surface text). Exit 1 on
failure. Verified both ways: identical re-run → PASS, a one-id perturbation of the
reference → FAIL naming the prompt and both ids.

### Vision tower and text attention are chosen independently

`--mm-encoder-attn-backend` affects only the vision tower; `--attention-backend` /
`VLLM_ATTENTION_BACKEND` affects only the decoder. To take fp16-exact ViT attention
while keeping the fork's custom FA (and its packed KV) for the LLM:

```bash
vllm serve <vlm> --mm-encoder-attn-backend FLASH_ATTN
```

The custom ViT path quantises K to q8_0 (~0.9-2.6e-2 absolute error vs an fp32
reference, 20-25x the fp16 backends), which is the trade being opted out of here;
see FA-VIT-ACC (#72) and `DEVLOG-vit-window.md`.


### An fp32 output head bypasses the custom gfx906 kernel — check `head_dtype`

A checkpoint can ask for an fp32 lm_head (`unemb_logits_in_fp32: true`, which becomes
`head_dtype: float32`). `LogitsProcessor` then projects with a raw `torch.mm`, which
**bypasses `rocm_unquantized_gemm_impl` entirely** — and fp16 is the only dtype the custom
gfx906 kernel accepts. Measured on this box: the head costs **4114 us in fp32 vs 945 us in
fp16** at the shape that runs every decode step (N=65536, M=4, per rank at TP=4), and the
head runs once per step plus once per draft token, so it is a throughput-relevant choice.

On NemoChonk-Nano-95B-A7B-Preview an interleaved A/B/A (control arms reproduce to 0.4 %)
measured **+13.2 % decode** from running the head in the model dtype:

```bash
vllm serve <mistral5-ckpt> --hf-overrides '{"head_dtype": "model"}' ...
```

QA battery stays 12/12, and with greedy sampling most reps produce byte-identical output
across the two settings. The checkpoint's fp32 request is about long-tail accuracy on an
untied head, so gate adoption on a PPL comparison, not on a short factual battery. Note this
is configuration, not fork code — no rebuild is involved.

Separately, the fp32 M=4 path is itself poor: 4115 us where a plain `torch.mv` on the same
operands is 1318 us. Fixing that helps even when fp32 *is* required (see
`DEVLOG-mistral5-nemochonk.md`).

On the Mistral-5 path (`mistral5/amd/`) the gfx906 port now also wires the fused Triton
kernels and the draft fast path:

- fused wide-residual read+RMSNorm / write kernels (`mistral5/amd/wide_residual.py`),
  fused `clamped_relu2` (`mistral5/amd/mlp.py`), and fused GDP decode prep + gates
  (`mistral5/amd/gdp_decode_prep.py`, `gdp_log_decay.py`); all fall back to the
  PyTorch path for unsupported shapes and have parity tests in
  `tests/models/mistral/test_mistral5_amd*.py`;
- `Mistral5MTP` implements `LocalArgmaxMixin`, so greedy draft selection can all-reduce
  `(value, index)` pairs instead of gathering full 262k-vocab logits:

```bash
--speculative-config '{"method":"mistral5_mtp","num_speculative_tokens":3,"use_local_argmax_reduction":true}'
```

The SparseMQA AMD metadata builder advertises `supports_draft_decode_metadata_update`, so
the speculator records the draft metadata refresh in its graph instead of rebuilding it
eagerly on the host between draft steps.

**Concurrency scaling (2026-12-21):** NemoChonk is small-batch slow, not fundamentally
slow. At `max_num_seqs=4` with `cudagraph_capture_sizes=[4,8,16]`:

| concurrency | aggregate tok/s | ms/step |
|---|---|---|
| c=1 | 43.5 | 47.3 |
| c=2 | 63.3 | 33.3 |
| c=3 | 69.7 | 29.7 |
| c=4 | **89.8** | **22.9** |

For throughput serving, run c=4 (89.8 tok/s aggregate exceeds the reference fork's
c=1 target of 73-81). For latency-sensitive single-request use, c=1 gives 43.5 tok/s.
See `DEVLOG-mistral5-nemochonk.md` for the full analysis.

### Gemma-4 (VL): per-layer attention backends, and which KV layout to use

Gemma-4's 30 layers split into 25 `sliding_attention` (hd 256) and 5
`full_attention` (hd 512) layers, and the model config forces `TRITON_ATTN` for
the whole model because no backend was believed to handle both. The fork can
dispatch per layer instead (`DEVLOG-gemma4-attn-backends.md`, issue #73):

```bash
# per-layer: CUSTOM (custom gfx906 FA) on the 25 hd-256 sliding layers,
# TRITON_ATTN on the 5 hd-512 layers (unfixable: D=512 does not fit 64 KiB LDS)
VLLM_GFX906_GEMMA4_MIXED_ATTN=1 vllm serve <gemma-4 snapshot> ...

# decode-heavy serving: keep the alias KV layout — the packed/Q8 default costs
# 30 % of short-context decode on this window-dominated model
GFX906_FA_LEGACY=1 VLLM_GFX906_GEMMA4_MIXED_ATTN=1 vllm serve <gemma-4 snapshot> ...
```

Measured on the 26B-A4B MoE (one MI50, util 0.90, maxlen 8192, bt4096, graphs,
multimodal enabled, client-side timing):

| arm | prefill 3.8 k | decode ~40 tok | decode ~2 k |
|---|---|---|---|
| `TRITON_ATTN` everywhere (default) | 865–870 tok/s | **94.8 t/s** | 67.4–67.5 t/s |
| mixed + **alias** KV | **1082–1083** | 85.3 | **67.5–67.6** |
| mixed + packed KV (`auto`) | 1072–1075 | 65.9 | — |

Notes: with the knob on, a *multimodal* gemma-4 is served with
`DYNAMO_TRACE_ONCE` automatically (the `VLLM_COMPILE` boot is intermittently
unstable, issue #74); text-only deployments keep the default compile mode. Image
prompts work in every arm above (answers text-identical to the Triton baseline).

### Warm-up: it is a diagnostic, and it did NOT fix serving prefill

The in-process harness shows a first-call premium — 39.9 s the first time, 4.35 s
after, for an 11k-token prompt, at mclk 350/800/1000 alike. **The serving path
does not have that premium.** Two *identical* 12,754-token requests over HTTP,
back to back, measured **51.06 s and 50.95 s** on a dense-27B server
(`--max-num-seqs 1`, prefix caching off). Nothing was paid once; every long
prefill costs ~51 s, i.e. ~250 tok/s, against **4,330 tok/s** for the same length
in-process. That 10-17x serving-vs-in-process prefill gap is the real defect
(P32-10), and a warm-up cannot move it.

`_warmup_serve.py` stays as the tool that *distinguishes the two regimes* in one
run: if the second call is much faster, you are in the in-process/first-call
regime and warming up helps; if the two times match, your prefill is uniformly
slow and the cost is in the serving path.

```bash
.venv/bin/python docs/gfx906/_warmup_serve.py \\
    --model <served-name> --tokens 16384
```

Exit status 1 means the two calls were within 20 % of each other (or the prompt
missed the target length -- the reported `prompt_tokens` shows which).

## 2. GPU memory pressure

The MI60/MI50 has 32 GB. Current validated practice (2026-08):
`--gpu-memory-utilization 0.82` for spec-decoding serving, `0.93` for
dense TP=1 serving (0.95 OOMs on the second request with a warm
inductor cache — the warm-cache profiling peak is ~0.16 GiB lower than
cold), `0.95` for the in-process bench harness with an explicit KV
cap (`--kv-cache-memory-bytes`). See README §Recommended serving
configuration. Large fp16 models (Qwen3.6-27B = 52 G,
Qwen3.6-35B-A3B = 67 G) do **not** fit single-GPU.

---

## 3. Running a benchmark against the **installed** vLLM (no source shadow)

The `docker-bake` `vllm-v2` preset pins `VLLM_COMMIT` and builds from the
**remote GitHub** (`git fetch` over SSH), so images contain their own vLLM
install. To benchmark the image's vLLM exactly as shipped, **DO NOT** mount the
repo over it (that shadows the installed package with an un-compiled tree).
Instead mount only a `/bench` dir with the script:

```bash
mkdir -p /tmp/bench && cp <fork>/docs/gfx906/_bench_gfx906.py /tmp/bench/_b.py
docker run ... -v /tmp/bench:/bench <image> -c \
  "BENCH_PP=2048 BENCH_TG=256 BENCH_GPU_UTIL=0.85 BENCH_MAXLEN=3328 python3 -u /bench/_b.py 'QuantTrio/Qwen3.5-9B-AWQ'"
```

Full zero-ambiguity runner scripts lived here historically; the current
canonical runner is the local venv recipe in §0.

**Prompt format first:** these harnesses fill *raw text*. Valid for the
Qwen3.x/Nemotron/Ornith models the reference bands were measured on; **invalid for
instruction-tuned checkpoints (Gemma-4-*-it, Muse-Glimmer)**, where raw text returns
garbage that is not a defect, and the PPL probe cannot gate them even templated (its
protocol scores the user's own tokens). Use `benchmarks/kernels/gfx906/ift_chat_gate.py`
for those — templated generation + first-token top-k logprobs, comparable across
configurations — or a serving A/B. `_bench_gfx906.py` records the prompt form; see the
prompt-format note in `README.md`.

### `_bench_gfx906.py` env-var surface (W1 additions, 2026-08-26)

Core knobs (documented in the harness header): `BENCH_PP`, `BENCH_TG`,
`BENCH_GPU_UTIL`, `BENCH_MAX_SEQS`, `BENCH_SAMPLES`, `BENCH_EAGER`.
The W1 work (`DEVLOG-gdn-mixed-decode.md`) added:

- `BENCH_NREQS=<n>` — send `n` prompts as one batch (default 1).
- `BENCH_SPEC_CONFIG='<json>'` — speculative-decoding config for the
  harness engine (e.g. the production MTP config
  `{"method":"mtp","num_speculative_tokens":3}`; ngram is deprecated for now).
- `BENCH_CG_MAX=<n>` — cap the cudagraph capture sizes (use a multiple
  of `num_speculative_tokens + 1` for spec decode; e.g. 16 for MTP k=3 with 4
  requests, 12 for ngram n=5 with 2).
- `BENCH_MIXED=1` — with `BENCH_NREQS>=2`: request 0 gets a 2048-token
  repetitive filler (always drafts), the rest get the 190-token diverse
  sentence pool ending mid-sentence (rarely drafts) → spec-mixed
  batches on most decode steps. The W1 gate recipe:
  `BENCH_NREQS=2 BENCH_MIXED=1 BENCH_CG_MAX=12` + the ngram
  `BENCH_SPEC_CONFIG`, graph, 0.82, `BENCH_MAX_SEQS=4`, 4 samples/arm.

## 4. Developing against / modifying the vLLM **source**

For compiling and validating changes to the fork's Python/C++ (e.g. the custom
`CUSTOM` FA backend), source-mount the repo and put it on `PYTHONPATH` so the
editable/compiled tree wins over the image's installed copy:

```bash
docker run ... \
  -e PYTHONPATH=/workspace/vllm \
  -e VLLM_WORKER_MULTIPROC_METHOD=fork \
  -w /workspace/vllm -v "$PWD:/workspace/vllm" \
  <image> -c "cd /workspace/vllm && python3 -u /bench/your_test.py"
```

- `VLLM_WORKER_MULTIPROC_METHOD=fork` (not `spawn`) is required because vLLM's
  engine-core spawns a subprocess; spawn forces `__main__`-guard requirements.
  When the CUDA/HIP runtime is touched before `__main__`, vLLM may force
  `spawn` — guard with `if __name__ == "__main__"`.
- **Register third-party backends at module level** (not inside `main()`) so
  the spawn'd engine-core re-import sees them — e.g. the CUSTOM FA backend.
- The built `_gfx906_fa_C.cpython-312-*.so` lands in-tree and is gitignored; a
  build rebuilds it under `vllm/`.

### In-tree rebuild on ROCm 7.14 needs `CMAKE_PREFIX_PATH`

`setup.py build_ext --inplace` re-runs CMake configure, which fails in
`LoadHIP.cmake` with `Findrocm_smi.cmake not found` unless the ROCm cmake package
dir is on the path — ROCm 7.14 keeps it under the versioned root:

```bash
export CMAKE_PREFIX_PATH=/opt/rocm/core-7.14:/opt/rocm
```

With that set, an incremental rebuild of a single `csrc` change is ~5 minutes
(60 targets, `MAX_JOBS=10`). Verify the change reached a loaded extension rather
than trusting `rc=0`: the string you added should be in the `.so` —
`strings vllm/_rocm_C.abi3.so | grep <marker>` (note `skinny_gemms.cu` and the
other `csrc/rocm/*` kernels land in `_rocm_C`, not `_C_stable_libtorch`).

### Rebuilding the C/C++ extension in the 7.14 image

```bash
pip install cmake && apt install -y pkg-config
export PKG_CONFIG_PATH=/opt/rocm/core-7.14/lib/rocm_sysdeps/lib/pkgconfig  # libdrm for amdgpu-arch
# launch with --device /dev/kfd /dev/dri and -e PYTORCH_ROCM_ARCH=gfx906
pip install -e . --no-build-isolation --no-deps
```

Without cmake/pkg-config/PKG_CONFIG_PATH the `amdgpu-arch` probe fails and the
build produces no kernel/extension. Build the wheel for `gfx906`. Verify load:
`python3 -c "import torch; from vllm import _gfx906_fa_C as e; print('OK', e.forward)"`.

---

## 5. Platform / backend overrides for testing

- CUSTOM (gfx906 FA) is the **default** for attention on gfx906 (prefill
  AND decode); you don't pass `--attention-backend`.
- Escape back to stock: `--attention-backend ROCM_ATTN` (or
  `VLLM_ATTENTION_BACKEND=ROCM_ATTN`).
- Decode KV read path: the **Q8 side-buffer is the default since 2026-09-16**
  (`GFX906_FA_LEGACY=0`, FULL-capture-safe). The former "desyncs on warmup (garbage
  output)" warning against this path is obsolete — the side-buffer aliases K in place, so
  page copies and captured writes move both halves together, and it has now been verified
  on 0.29's fused KV layout: PPL **10.5472/10.5460** (vs 10.5472 for LEGACY=1 — within the
  probe's own ~0.001 run-to-run spread; 0 top-20 misses)
  and **−15.5 % / −19.1 % ms/step** with MTP k=3 at 64k/120k, acceptance unchanged. Set
  `GFX906_FA_LEGACY=1` for the LEGACY inline-Q8 path — the rollback, and ~6 % faster in
  the one regime where it wins (B=1 greedy decode; `DEVLOG-fa-legacy0-b1-decode.md`).