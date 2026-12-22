# ATT (thread-trace) collector for gfx906 — working, with content gate

Status: **works on this MI60/MI50 (gfx906) box.** `att_gate.sh` prints decoded wave records with
nonzero device durations, in both eager and CUDA-graph modes.

```
$ tools/gfx906_fence/att/att_gate.sh eager 0   # or: att_gate.sh graph 0
...
[att] TOTALS: 1792 wave record(s), 1792 with nonzero duration, longest=1609908 gfx-clock units
[gate] wave/kernel records printed: 400 ; with nonzero duration: 400
[gate] ROW [att] RECORD se=0 cu=6 simd=3 wave=0 begin=4028765020 end=4028831328 dur=66308 insts=0 entry=0x7fdcd7fbec00 ...
[gate] GATE PASS: 400 record(s) with nonzero device duration   (exit 0)
```

Verified deterministic: eager x2 and graph x2 in a row all `GATE PASS`, workload exit 0.

## Files

| path | role |
|---|---|
| `tools/gfx906_fence/att/att_gate.sh` | content gate. Passes **only** on a `RECORD ... dur>0` row. |
| `tools/gfx906_fence/att/att_work.py` | bounded toy workload (8× matmul+relu+sum on one GPU, `eager` or `graph`). |
| `tools/gfx906_fence/att/att_collector.cpp` / `.so` | the collector (LD_PRELOAD shim, C API: `att_init/att_begin/att_end`). Gate rebuilds it if the source is newer. |
| `tools/gfx906_fence/att/step0_version.c` | Step 0 version/reconciliation evidence (see below). |
| `librocprof-trace-decoder.so` | decoder built from `ROCm/rocm-systems`' rocprof-trace-decoder (0.2.3, `DISABLE_COMGR=ON`); set `ROCPROF_TRACE_DECODER_SRC` / `ROCPROF_TRACE_DECODER_LIB` or place it under `$ATT_DIR/rtd-build/lib`. |

Run: `./att_gate.sh [eager|graph] [queue_index]`, knobs `SE_MASK`, `TARGET_CU`, `ATT_BUFFER_MB`,
`ATT_MAX_RECORDS` (records printed per SE; all are still counted).

## Step 0 — producer vs decoder header revision (done before building)

* producer aqlprofile `1.0.0`, header `AQLPROFILE_VERSION_STRING 1.0.0`, `hsa_ven_amd_aqlprofile_version_major/minor 2.0`;
* producer writes gfx9 software header `legacy_version=0x11`, `gfx9_version2=4`
  (`aqlprofile` source `src/core/threadtrace.cpp:77-84,157-160`);
* decoder accepts `legacy_version ∈ {0x0,0x11}` and `gfx9_version2 ∈ [4,6]`
  (`.../rocprof-trace-decoder/source/trace_parser.cpp:161-162,204-206`,
  `include/rocprof_trace_decoder/trace_decoder_instrument.h:43-57`);
* **verdict: MATCH**, and confirmed empirically — the decoder reports `gfxip=9` and parses the stream.

## What it actually takes on gfx906 (each of these was a silent zero)

1. **Use v1 `hsa_ven_amd_aqlprofile_start`, not v2 `aqlprofile_att_create_packets`.** v2 hard-codes
   `vmIdMask = 0` and rejects `VM_ID_MASK` (`threadtrace.cpp:186`, `pm4/trace_config.h:33` vs
   `aql_profile.cpp:276-277`). A zero VMID mask traces nothing, forever, quietly.
2. **Queue submission recipe**: copy all but the first dword, release-store the header last, advance
   with `hsa_queue_add_write_index_relaxed`, then ring `queue->doorbell_signal` with
   `hsa_signal_store_screlease`. `hsa_queue_store_write_index_release` alone leaves the packet
   unconsumed. (`aqlprofile` source `test/integration/agent.cpp:192-212`.)
3. **The PM4 trace packet does not deliver its completion signal here.** The collector proves the CP
   consumed it with an in-order *alive-probe* barrier behind it (`queue-alive=1`).
4. **The header's DCU must equal the CU field the tokens carry — and that is not 0.** With
   `COMPUTE_UNIT_TARGET=0` the tokens report CU **1..15** (the whole traced SE). The decoder only
   stitches waves for `token.cu == header.DCU && sh == 0` (`source/gfx9/gfx9wave.cpp:433`), so a
   `DCU=0` header yields *zero wave records from 19 MB of real tokens*. The collector therefore
   decodes twice: pass 1 harvests the CU histogram from occupancy records, pass 2 re-decodes with
   `DCU` = busiest CU.
5. **`hsa_ven_amd_aqlprofile_iterate_data` returns raw per-SE tokens with no header** — the 8-byte
   gfx9 header must be prepended by the collector, using the producer's own bit layout.
6. **An ISA callback that returns an error kills waves, not just names**: `CodeService::GetInstruction`
   *throws* on a failed callback (`source/rocprof_trace_decoder.cpp:86-87`). Return a placeholder
   line with `memsize=4` instead.
7. **`parse_data` hands the *same* userdata to the SE-data callback and the record callback**
   (`source/rocprof_trace_decoder.cpp:114-151`) — one context struct must serve both (this segfaulted).
8. **Kernel entry VA comes from occupancy records, paired start→end per (cu,simd,slot)**. A map
   keyed on the slot alone gives "last kernel wins" (it made every record print the same kernel);
   occupancy is also flushed *after* the wave record, so waves must be buffered and resolved after
   the stream is parsed.
9. `LD_PRELOAD` must **append** — torch needs `/usr/local/lib/libgfx906-nccl-shim.so`
   (supplied by sourcing `tools/gfx906_debian/env.sh` first).

## Evidence produced

* SE buffer: ~19.8 MB tokens, ~8.8 MB nonzero, 1 SE (`se_mask=0x1`), 32 MiB host-locked buffer.
* decoder `status=0(SUCCESS)`, 52 176 occupancy events over 15 CUs, 1784 wave records for one CU,
  longest wave 1.65 M gfx clocks; zero-duration records: 0.
* Records carry `se/cu/simd/wave/begin/end/dur/entry`; `entry` is the real kernel entry VA, so every
  record is identified by code-object address.
* Kernel names are available on the opt-in path `ATT_DESC_READ=1` (see limits); example from such a
  run: `RECORD ... dur=66212 entry=0x7efe20016c00 kernel=Cijk_Ailk_Bljk_SB_GB_MT64x128x32_..._WGM1.kd
  @entry=0x7efe20016c00 desc=0x7fa90b0967c0 [descriptor+base fit]` — a real Tensile GEMM kernel.

## Known limits (named, not hidden)

* **Instruction records are empty (`insts=0`)** — the decoder was built `DISABLE_COMGR=ON`, and gfx9
  PC stitching needs real code-object/ISA services. Wave timing, durations and CU/SIMD/wave identity
  are unaffected.
* **Kernel names are opt-in and off by default** (`ATT_DESC_READ=1` to enable). Naming needs the
  kernel descriptor, which lives in device memory. Fetching it with `hsa_memory_copy` works for most
  descriptors, but some symbol-inventory addresses belong to since-unloaded code objects: the copy
  then faults the GPU VM and kills the process (seen as exit 139 mid-loop, losing already-decoded
  records). Determinism of the gate beat names, so the default path identifies by entry VA only.
  Even when it succeeds the fit is partial (2 of 7 traced PCs named in a typical eager run): the
  fetched descriptor blocks never contain the wave entry VA directly (9 blocks / ~100 KB scanned,
  zero hits), so names rest on a code-object-base fit rather than on a documented layout.
* Range-based name guesses are disabled on purpose: with `size==0` symbols the range test degenerated
  into "any symbol below pc" and named unrelated kernels.
* Whole SE is traced (`CU_SEL=0` does not narrow to one CU here); only the busiest CU is decoded per
  pass to keep decode time and log size bounded.
* `hsa_amd_iterate_load_executables` does not exist in this ROCm's headers; the inventory is built
  from `hsa_executable_load_agent_code_object` + post-`freeze` symbol iteration.
