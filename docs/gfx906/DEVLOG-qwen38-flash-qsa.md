# QSA-FN — Qwen3.8-Flash-Next (Qwen4Exp QSA) on gfx906

> Branch `gfx906/qsa-fn` off `gfx906/v0.29.0` · model `Qwen/Qwen3.8-Flash-Next`
> (`qwen4_exp`) · 2026-09-17 · roadmap [`QSA-FN-*`](ROADMAP.md) · pre-work
> evidence: [`RECON-qwen38-flash-qsa.md`](RECON-qwen38-flash-qsa.md) (the
> bf16-only site inventory, the ISA facts and the kernel timings live there; not
> restated per entry). Newest entry first.

## 2026-12-19 (i) — the PLE lookup is latency-bound on random 4 KiB reads: H2's lever is read-ahead

**HYPOTHESIS.** In ms/step terms the PLE's disk lookup is either *bandwidth*-bound (read-ahead
cannot help, and QSA-FN-15's mmap is near its floor) or *latency*-bound (in which case
`ple_prefetch` — PR #53's other half — is the lever).

**Why in-process rather than the serving arms.** The planned normal/row0/zeros
decomposition needs a Qwen4Exp boot, and the only checkpoint on this box (Flash-Next) needs
TP=4: four workers staging a 176 GB checkpoint over-commits 15.8 GiB of RAM and **hung the
host** once (2026-12-19, `degradation.md`). The lookup is host-side over mmap'd safetensors,
so it is measurable on its own — same shards, same disk, one process.

**What the table is.** `ple_embedding.ngram_embedding.shard_N.weight`, 128 shards of
[2500012, 160] bf16 — 0.75 GiB each, **95.4 GiB total**, and a row is only **320 B**.

**Measurements** (real shards on /biglocal; `/local/tmp/probe_random4k.py`,
`probe_ple_lookup.py`, `probe_ple_pieces.py`):

| quantity | value |
|---|---|
| raw `index_select` on a mmap'd shard, 1000 rows | 0.08 ms (83 ns/row) |
| 4 KiB random `pread` inside the PLE shards, cold | **median 0.31 ms** (p10 0.18, p90 0.48) — ~3300 random-4K IOPS |
| the same, cache-warm | 0.49 ms — no better; a 95 GiB table does not stay in a 16 GB box's cache |
| whole lookup, 1000 fresh random ids | 0.47 ms/row, and **row0 costs the same** |

**Conclusions.** The reads are **latency-bound, one 4 KiB page per row** (a 320 B row costs
a whole page — ~13x amplification, consistent with the earlier serving figure). The lookup
machinery is free beside that (83 ns/row), and `row0` matching `random` proves nothing in
the *code* path is the cost: it is the device's random-4K latency. Per token that is
(lookups/token) x ~0.3 ms — **~3 ms/token at 10 lookups, ~20 ms/token at 64** — and the
recorded serving traffic (0.255 MB/token) implies the upper half of that band. Against a
~90 ms step this is a **first-order** cost, not the ~1% my earlier bandwidth-only estimate
gave (it assumed ~850 MB/s sequential and ignored the page-per-row granularity).

So QSA-FN-15's decision flips on this measurement: the mmap is **not** near its floor, and
read-ahead is the lever — which is why `ple_hostids` and `ple_prefetch` are one system
rather than two, since prefetching needs next step's ids and the host-side mirror is what
makes them known early. The `ple_hostids` half also removes the forced synchronous D2H
(`ple_layer.py:1487`), but that is a microsecond-scale term next to this.

**Not measured, and not measurable here.** The cudagraph-mode half: a PLE model is
downgraded to PIECEWISE (`vllm/config/vllm.py:2156`, blocking D2H mid-graph) and the
escape hatch is *expected to fail capture* with `hipErrorStreamCaptureUnsupported`, so
full-vs-PIECEWISE cannot be priced without the hostids port. Treat H2's value as >= the
lookup term above.

VERDICT: OPEN — the PLE lookup is latency-bound at ~0.3 ms per random-4K row; read-ahead
(`ple_prefetch`, with `ple_hostids` as its enabler) is the justified next step.
GATE: served ITL / ms/step, interleaved arms, identical prompts (`prompt_sha1` asserted),
>=3 reps, on a host able to load a Qwen4Exp checkpoint at the TP the model needs.

## 2026-12-12 (h) — landed: the fix, its guard, and where the PLE consolidation stands

Landed `0a27c06bef` (the residual fix) and `1beeaadc60` (the contract test), and
restated the offload items in `ROADMAP.md` with this session's findings:

- **QSA-FN-9**: Flash-Next is coherent on `main` at TP=4 + MTP k=3 + graphs;
  client-side decode 15.8/28.6/21.5 t/s (mean 21.9), ITL 98-107 ms. The gap to
  the tester's 46.8 t/s is the disk-streamed PLE on a 16 GB host, not the model.
- **QSA-FN-11**: unblocked in shape but restated. #57497's AMD half is
  `e2414ec1db` (#60021) and is in v0.33.0/v0.34.0/upstream alike; upstream's amd
  PLE now has `cpu_offload`, pinned/UVA, `supports_prefetch`, SP, fp8 shards and
  `qsa_indexer.py`, but **not** disk streaming (#59958 is nvidia-only and the
  `common/` delta is only the `bind_file_shards` hook). Adopting it here means
  porting the mmap onto that seam. Acceptance suite: the 24 amd cases in
  upstream's `tests/models/qwen4_exp/test_ple.py`, currently failing.
- **QSA-FN-15**: the fork's pre-#60021 base has now produced a real bug (this
  one). The mmap remains the only implementation that fits a 16 GB host, so the
  answer is re-base, not delete — but the cost of not re-basing is now
  demonstrated rather than theoretical.

**Known test-infra wart (pre-existing, not from this work).** `amd/ops/hc.py`
and `nvidia/ops/hc.py` register the *same* custom-op names
(`qwen4_exp_grouped_gemma_rmsnorm`, `qwen4_exp_hc_silu`, `qwen4_exp_hc_gate_mix`,
`qwen4_exp_hc_combine`) unconditionally at import, so any pytest process that
imports both backends dies at collection with a duplicate-registration
`RuntimeError`. `pytest tests/models/qwen4_exp/` therefore cannot be collected as
a directory; the files pass individually. Not import-mode dependent (`prepend`,
`append` and `importlib` all fail) and not this box's stray plugins (reproduces
with `VLLM_PLUGINS=''`).

## 2026-12-12 (g) — the fix holds on Flash-Next (TP=4, MTP k=3, graphed): coherent, 21.9 t/s

The same one-line fix, on the original target, in the production config (default `SPEC` =
MTP k=3, cudagraphs, TP=4, util 0.91, ctx 147,456, seqs 3, MBT 4096; KV 337,148 tokens =
2.29x; boot ~22 min). Coherent, with working reasoning:

- `2+2=` -> `5` -> *"The user states \"2+2=5\". This is mathematically incorrect. 2+2=4, not
  5. I should politely correct this misconception while being straightforward."* ->
  `Actually, 2 + 2 = **4**, not 5.`
- `The capital of France is` -> `Paris. The capital of Germany is Berlin. ...`
- `Write one sentence about the sea.` -> a real reasoning trace and a real sentence.

Throughput, client-side raw SSE with `usage.completion_tokens` (3 distinct generative
prompts, 400 tokens each; the `openai` client's chunk parsing returns tuples against this
server, so the bench reads the SSE stream directly):

| rep | TTFT(s) | tokens | decode(s) | decode t/s | med ITL(ms) |
|---|---|---|---|---|---|
| 0 | 2.09 | 400 | 25.33 | 15.75 | 107.0 |
| 1 | 0.60 | 400 | 13.95 | 28.60 | 99.1 |
| 2 | 1.64 | 400 | 18.60 | 21.45 | 97.9 |

mean decode **21.94 t/s**, ITL ~98-107 ms. The 15.8-28.6 spread is the usual per-rep /
per-process chaos on this box, so n=3 is a headline, not a resolution. The tester's 46.8 t/s
reference is a RAM-resident bf16 box; the remaining gap is the disk-streamed PLE on a 16 GB
host.

## 2026-12-12 (f) — ROOT CAUSE: the PLE residual was dropped by a half-applied upstream refactor

**VERDICT:** `FIXED` (one line). `vllm/models/qwen4_exp/amd/model.py:305` called
`hidden_states = self.ple(...)` while the fork's amd PLE layer is the **pre-#60021**
implementation whose `forward` returns only the PLE *contribution*
(`gated_value.flatten(-2) + conv_output`). So at the PLE layer the residual stream was
**replaced** by the PLE contribution alone, discarding the whole hidden state for every
token. Upstream's `e2414ec1db (#60021)` changed caller and callee **together** — nvidia's
new callee adds it itself (`gated_output.add_(hidden_states)`; `hidden_states` is passed as
the short-conv residual) and the call site drops the `+`. The fork's merge took **only the
caller**, because its heavily-modified `amd/ple_layer.py` was resolved to its own side. The
`+` was present through `b09fd258f7` and disappeared with #60021.

Fix: `hidden_states = hidden_states + self.ple(...)`.

Evidence (Whittle, TP=2, `--enforce-eager`):

| prompt | before | after |
|---|---|---|
| `2+2=` | `} }} },/ /..]>>]></></>>` | `4, 3+2=5, 4+2=6, 5+2=7, ...` |
| `The capital of France is` | ` ``` </\n} ></>></` | `Paris.` |
| one sentence about the sea | `./ </}</'</.</..//.` | "The sea is a vast, powerful body of water..." |

This explains every earlier negative result. The damage lands at layer 2, upstream of
everything downstream, which is why eager and compiled were identical, why disabling both
QSA fusions was byte-identical, why the tokenizer, the MoE zero-point layout and the PLE
row mapping were all irrelevant, why two utterly unlike checkpoints (bf16 Whittle, AWQ
Flash-Next) failed the same way, and why stubbing the PLE embedding gave degenerate but
*structured* output (`!!!!` for zeros, `1enneen1111` for row0) rather than coherence.

**Lesson for the "fork PLE vs upstream" question.** The fork carries a *forked* pre-#60021
PLE — its own base plus a ~376-line mmap graft (net +466/-118) — against a file upstream
rewrote (#60021: +279/-592). A silent semantic drift of exactly this kind is the price; the
`no module ... kv_proj` load error was the same class of bug and was caught only because it
was loud.

## 2026-12-12 (f) — Whittle on main is garbage too: this is a main regression, not the AWQ artifact

**VERDICT:** `BISECTED`. `whittleOrg/Whittle-Qwen-3.8-35B-A3B` (`bf16-agentfix2`, bf16,
`Qwen4ExpForCausalLM`, 40 layers, hidden 2048, 180 experts, `split_ngram_parts 5`) — a
checkpoint `gfx906/wht1-qsa-topk` served coherently on this box — is **garbage on main + the
loading fixes**:

| prompt | wht1 (documented) | main (now) |
|---|---|---|
| `2+2=` | `4, 2+2+2=6, 2+2+2+2=8. So 4.` | `} }} },/ /..]>>]></></>> </>11>>/>>)>>...` |
| one sentence about the sea | a sensible sentence | `./ </}</'</.</..//.` |

The boot matched the documented run (KV 116,654 vs 117,964; TP=2 + EP=2, fp16, util 0.85,
maxlen 16384, seqs 2, MBT 512, `--enforce-eager`, no spec), so the launch config is not the
variable. **Two checkpoints of the same architecture that share nothing else — bf16 vs
AWQ-INT4, 40L/2048/180E vs 48L/2560/512E, `split_ngram_parts` 5 vs 128, `ForCausalLM` vs
`ForConditionalGeneration` — fail identically on main and work on their own validated
lines.** The AWQ artifact is exonerated; main's Qwen4Exp path regressed.

**Prime suspect, and it is specific:** `e2414ec1db [ROCm][Qwen4Exp] Use fused PLE Triton
kernels on the AMD backend (#60021)` rewrote `amd/ple_layer.py` — **784 lines changed, 592
deletions** — plus `amd/model.py` and `amd/mtp.py`, and moved `nvidia/ops/ple.py` to
`common/ops/ple.py`. It is the largest post-wht1 change to exactly the file the fork's
`MmapShardedNGramEmbedding` is grafted onto, and it is ROCm-tagged but was validated on
MI300-class parts. The PLE *embedding* stub ruled out only the row lookup; the rest of the
layer — the key/value projections, gate, conv and short-conv that #60021 rewrote — was never
stubbed.

**Next, and it is cheap now:** Whittle is a **2-GPU, ~10-minute reproducer on main**, so the
bisect no longer needs the 259-file wht1 rebuild. First step: stub
`Qwen4ExpPLELayer.forward`'s whole output rather than just the embedding, and re-run;
coherent ⇒ restore the wht1 PLE layer or gate the fused kernels off.

## 2026-12-11 (e) — eager, graph-free, no-spec: still garbage (the compile path is out)

**VERDICT:** `RULED OUT` — this fork's compile/graph machinery is not the cause. With
`--enforce-eager`, `SPEC=''` (no MTP drafter), no cudagraphs and no inductor — the engine
config reads `speculative_config=None`, `'enforce_eager': True` — the output is still
semantically meaningless:

| prompt | top-5 (logprob) |
|---|---|
| `The capital of France is` | `，` -2.27, `c` -2.50, `-code` -2.54, `cl` -2.68, `3` -3.03 |
| `2 + 2 =` | `\n` **-0.05**, `\\n` -3.21, `\n\n` -5.82 — 95 % confident in a newline, still no `4` |
| raw `The capital of France is` | `c\n\n\n` |
| chat (one word) | empty |

Note the failure got *more* confident, not less — a wrong computation faithfully executed.
KV pool 535,415 tokens (no drafter or graph buffers).

**Ruled out cumulatively:** the PLE row mapping, both QSA fusions, the tokenizer, the MoE
zero-point layout, and now the compile/graph/cudagraph/spec-decode path. What is left is the
eager forward itself or the weight dequantisation: the fork's amd/C++ drift since the last
coherent QSA state, or the AWQ artifact.

**Cheapest remaining discriminator, no rebuild:** serve an *already-validated* Qwen3.8 QSA
checkpoint on **main** — `logic65/Whittle-Qwen-3.8-35B-A3B`, which `gfx906/wht1-qsa-topk`
served coherently on this box at TP=2, and whose width clamp and PLE table remap are already
ancestors of main. Coherent there ⇒ main's Qwen4Exp path is fine and the
`cyankiwi/...-AWQ-INT4` artifact is the problem; garbage there ⇒ main regressed over the ~15
commits since wht1. 67 GB, and `/local` has 86 GiB free.

## 2026-12-11 (d) — cross-check vs the GGUF: the model is fine, this fork is broken

**VERDICT:** `EXTERNAL REFERENCE`. Strata (llama.cpp GGUF, `UD-Q4_K_XL`) on this box answers
the same prompts **correctly** — `Paris` and `4` — where this fork answers `，\n\n98What` and
`<|endoftext|>`. The model is servable here; the fault is on the vLLM side. The GGUF's own
metadata matches our `config.json` exactly (architecture `qwen4exp`, 48 layers, 512 experts,
topk 10, 24/2 heads, 262144 ctx, `embedding_length_per_layer_input: 160`), so it is not a
revision mismatch.

**Ruled out so far on the vLLM side:** the PLE row mapping (stub A/B), both QSA fusions (knobs,
byte-identical output), the tokenizer (round-trips; 248077 vs the config's 248320 is padding),
and the MoE zero-point layout — the checkpoint stores `weight_zero_point` as **int32-packed
`[80, 80]`** (`[E, G, N/8]`), exactly the AWQ qwords layout `_gfx906_asym_ct_reason`
documents, so `zp_dtype: torch.int8` in the quant config is only compressed-tensors metadata.
The gfx906 shape gate also passes: `intermediate_size/TP = 160`, `160 % 8 = 0`, `2560 % 32 = 0`,
and group size 32 is in the accepted set.

**Still open — the remaining axis is artifact vs fork-path.** The cross-check used a *different
conversion* (unsloth GGUF) from the one under test (`cyankiwi/...-AWQ-INT4`), so on its own it
does not clear the AWQ artifact. Separators, cheapest first:
  1. `--enforce-eager` / `--compilation-config '{"mode":0}'` — one boot; tests the compile /
     graph-partition / splitting-op path, which is this fork's own gfx906 machinery (the PLE op
     is a splitting op that runs eagerly with a blocking D2H). The serve script warns
     `enforce_eager` is a no-op inside `--speculative-config` on this build — drop `SPEC`.
  2. The `wht1-qsa-topk` boot (a 259-file C++ rebuild in both directions) — the last coherent
     QSA state.
  3. A TP=4 sharding check on the amd QSA/attention path (a wrong shard gives exactly this).

**Tried and abandoned:** `--moe-backend triton` is accepted (`TritonWNA16Experts` is selected),
but its JIT warmup (72 compile keys x 512 experts) does not finish inside the engine's
shm-broadcast timeout on this box, and the attempt drove the host into a **global OOM that killed
`hermes` (pid 2454)** and left four `VLLM::Worker_TP` processes holding 30 GiB/card until they
were killed by PID — their process name is not `python`, so a name-based kill misses them. No GPU
wedge and no reset; VRAM returned to baseline.

## 2026-12-11 (c) — QSA fusions and the tokenizer are exonerated; the artifact is the open axis

**VERDICT:** `RULED OUT` for both the fused QSA prepare and the fused pre-indexer, and for the
tokenizer. Upstream's ROCm fusions — `#59732` (QSA prepare carrying the main QK-norm/RoPE/gate
and KV write) and `#57947` (pre-indexer) — are **live on gfx906**, because unlike the
CUDA-gated `use_fused_qk_norm_rope_gate` neither carries a platform check (`attn_output_gate`
is true and `head_dim=256` is a power of two, so `use_fused_qsa_prepare` resolves true).
Switching both off changes nothing: the output is byte-identical (`，\n\n98What`), and
`2 + 2 =` still does not prefer `4`. The tokenizer round-trips (`Qwen3_5Tokenizer`, 248077 vs
the config's 248320, which is padding), so the prompts the model sees are correct.

**Escape hatches added and kept:** `VLLM_GFX906_QSA_FUSED_PREPARE=0`,
`VLLM_GFX906_QSA_FUSED_INDEXER=0`, plus a one-shot constructor log
(`QSA fusions: prepare=... (attn_output_gate=... head_dim=... fused_pre_indexer=...)`) —
without it, "off" and "was never on" are indistinguishable in a boot log.

**REFRAIMING, and it matters more than the next probe.** The serve recipe and the tester's
46.8 t/s run are for the **bf16** checkpoint — the recipe says so explicitly, and the fp16
instruction exists because the bf16 arm dies in `rocm_unquantized_gemm_impl`. We have been
debugging a **third-party AWQ-INT4 conversion** (`cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4`) that
neither the recipe nor the tester ever gated for quality. Ruled out so far on it: the PLE row
mapping, both QSA fusions, the tokenizer. Still not separated: (a) the fork's amd/C++ drift
since the last coherent QSA state (`gfx906/wht1-qsa-topk`), versus (b) the conversion itself.

**Cheapest discriminator:** an external reference on the same model. The Strata session serves
a coherent `Qwen3.8-Flash-Next` GGUF on this box, so one prompt through it decides "the fork is
broken" from "the artifact is broken" without another vLLM boot. Failing that, the
`wht1-qsa-topk` boot — note that checkout is a **259-file C++ rebuild in both directions**,
which is why it was not the first move.

## 2026-12-11 (b) — PLE-stub A/B: the PLE is not the (sole) corruption

**VERDICT:** `RULED OUT` as the single cause, and the cause is now *bounded*. Stubbing the
PLE lookup changes the output (the path is live and prompt-conditioned) but never restores
coherence — the model degenerates instead. The corruption is in the shared forward.

**GATE:** same serve/config as the entry below. A file-gated diagnostic was added to
`MmapShardedNGramEmbedding.forward` — `VLLM_GFX906_PLE_DEBUG=<path>` names a file whose
first word selects `zeros` (drop the PLE contribution) or `row0` (send every id to row 0);
it is read per call, so one boot covers every arm.

| arm | `The capital of France is` | `Water boils at a temperature of` |
|---|---|---|
| normal | `，\n\n98What` | `8;,y6igngingghtilignackingbanriprip` |
| zeros | `!!!!!!!!!!!!!!!!` | `!!!!!!!!!!!!!!!!` |
| row0 | `1enneen1111111111111` | `en111111111111111` |

Next-token distribution, normal arm (`echo` + `logprobs`):

| prompt | top-5 (logprob) |
|---|---|
| `The capital of France is` | `，` -1.30, `3` -1.71, `4` -2.52, `\|` -2.68, `\n\n` -2.97 — **no ` Paris`** |
| `… the capital of Germany is` | `2` -2.80, `4` -2.98, `5` -3.80 |
| `2 + 2 =` | `  ` -0.92, `<\|endoftext\|>` -1.01, `<\|im_end\|>` -1.88 — **` 4` not in the top 5** |

So the hidden states carry prompt-dependent signal — the distribution is not degenerate —
but the map from them to logits is semantically wrong. That rules out "the PLE row mapping
is off by N": a working forward with a bad PLE table would still answer `2 + 2 =` with `4`.

**Why the cause is bounded to a commit range.** `gfx906/qsa-fn` and `gfx906/wht1-qsa-topk`
are the last QSA states that served a Qwen3.8-family QSA model coherently on this box (the
latter is the Whittle arm, which has the mmap path, the config file and the PLE remap).
Since then main has taken ~15 commits touching the amd path, mostly upstream's ROCm QSA/PLE
refactors landing on top of the fork's mmap PLE: `#60021` (fused PLE Triton kernels on the
AMD backend), `#59732` (fused QSA prepare), `#57947` (fused pre-indexer), `#56322`
(sequence parallelism for Qwen3.8-Flash-Next), `#59945` (QSA head_dim), `#59528` (QSA ring),
plus the v0.31.0 and v0.32.0 merges. Separately, amd/model.py's `_EXTRA_WEIGHTS_MAPPER` and
`packed_modules_mapping` are **byte-identical to nvidia's** — the same copy that produced
the `ple.kv_proj` load failure, so other nvidia assumptions may have leaked in silently.

**Next:** bisect by construction, not by probing — boot `gfx906/wht1-qsa-topk` and serve the
same checkpoint. Coherent there ⇒ main regressed over those ~15 commits and the bisect is
the work; garbage there too ⇒ the checkpoint/conversion is the problem. Do that before any
more black-box work on main.

## 2026-12-11 — PLE shard mmap advice: 3.2x decode, 59x less disk (measured)

**VERDICT:** `SHIPPED`. The mmap PLE path never told the kernel how the table is
accessed, so every 320-byte row lookup paid the default mmap fault-around — measured
**239x read amplification** (488 MB read for 2.05 MB of rows). `madvise(MADV_RANDOM)`
on each shard drops it to the **13x** page-granularity floor, and on the real checkpoint
that turns a disk-bound decode into one 3.2x faster.

**GATE:** `cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4`, TP=4 + EP, fp16, V2 runner, util 0.91,
maxlen 147456, MTP k=3, 4x MI50 / 15 GiB RAM (`_serve_qsa_flash_gfx906.sh`), caches
dropped before the boot. Same harness, warmup + 4 reps of 128 tokens
(`/local/tmp/bench_after.py`):

| | before | after |
|---|---|---|
| decode | 3.49 t/s | **11.07 t/s** (10.36–11.66) |
| ITL | ~287 ms | **~90 ms** |
| disk / token | 15.10 MB | **0.255 MB** |

Isolated on one real shard (`/local/tmp/amp4.py`, 16 scattered 320 B rows per batch,
caches dropped) with the shipped helper: 239x (488.5 MB for 2.05 MB) -> 13x (26.6 MB).
Two cheaper-looking alternatives: `read_ahead_kb=0` on `sdb` gives the same 13x but is
device-wide (it also kills readahead for the 176 GB sequential load);
`vm.fault_around_bytes` does not exist on this kernel (6.8.12-acso).

**Implementation:** `_advise_random()` in `amd/ple_layer.py`, called from
`MmapShardedNGramEmbedding.set_shard`, advising the tensor's own page-aligned interior so
it can never spill onto a neighbouring mapping; `VLLM_GFX906_PLE_MADV=off` disables it.
Upstream's Engram PLE already advises its mapping
(`vllm/models/deepseek_v41/common/engram.py:911`, `MADV_HUGEPAGE`); this path had none.

**Limits / what is next:** decode is still ~4x off the RAM-resident band (46.8 t/s), but
the disk is no longer the wall — 0.255 MB/token is ~5 ms/token at the measured 56 MB/s,
while the residual ~90 ms ITL is host-side (blocking id D2H copy, the 128-shard mask
loop, CPU `index_select`). So **RAM is not the next lever for this box; host-side PLE work
is** — the served band should be attackable before buying 128 GB. Output is still
incoherent, unchanged by this (separate bug).

## 2026-12-06 — Flash-Next on `main`: loads + serves at TP=4, but disk-bound and incoherent

**VERDICT:** `SERVES-BUT-BROKEN`. After three amd-path fixes the real checkpoint loads
at TP=4 and answers `/health`, but the decode rate is **~3.5 t/s** (disk-bound by the
95.37 GiB PLE table on this 16 GiB-RAM box) and the output is **incoherent** — raw
`/v1/completions` too, so it is not a chat-template or parser artefact. TP=4 transport is
sound: a 4-GPU NCCL `all_reduce` passes in both a small and a 1024×64 shape, so the
corruption is in the model path, not the collectives.

**GATE:** `cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4` (`Qwen4ExpForConditionalGeneration`,
AWQ-INT4/group-32, 176 GiB, 38 shards) at TP=4 + EP, fp16, V2 runner, util 0.91,
`--max-model-len 147456`, MTP k=3, block 64 — the serve script's tester config, on
`main` + the fixes below. Client-side (`/local/tmp/qsa_report.py`,
`/local/tmp/diskcheck.py`): TTFT 3.8–28.7 s, decode **3.3–4.6 t/s** (ITL ~220–300 ms),
KV pool **340,112 tokens**; 96 decoded tokens cost **1.45 GB of `sdb` reads** (56 MB/s,
io-busy 4711 %) — the 95.37 GiB table cannot be cached in 16 GiB RAM, so every step
re-reads it from the SATA SSD. Engine acceptance 1.00 (MTP drafts never accepted).
4× MI50 sat at 29.7/32 GiB, and the 4-way cold `torch.compile` OOM-killed a worker
(global OOM, 16 GiB + 4 GiB swap) — a 16 GiB `/biglocal/swapfile` was added to boot.

**Three amd-path fixes were needed just to load it** (`gfx906/flash-next-serve` off
`main` `40502a1d24`): (1) `amd/ple_layer.py:24` imported
`vllm.transformers_utils.configs.qwen4_exp`, deleted on main by `e3cae8d2ac` — the
config now comes from `transformers`, as `family.py` already documents; (2)
`amd/model.py` carried NVIDIA's merged-`kv_proj` `WeightsMapper` /
`packed_modules_mapping` entries while amd's own PLE layer and the checkpoint are split
`key_proj`/`value_proj` (the upstream sync copied them across); (3)
`build_ple_shard_layout`'s #40 guard required the shard rows to *equal* the id space,
but this checkpoint pads each of the 128 shards to the runtime stride (2,500,012 →
320,001,536 rows vs a 320,001,446 id space; the trailing 90 rows are never addressed).
Relaxed to refuse only a shortfall (`total < vocab_size`), padding bounded to one row
per shard.

**Limits / open:** quality was never gated by the tester (the handover says so), so the
garbage may be a further amd-path bug, a bad bf16→fp16 cast, or a conversion problem —
not distinguished here. `qsa-fn` (the tester's branch) cannot run on this box either:
its PLE is device-resident (95.37 GiB / 4 = 23.8 GiB/rank + 21.8 GiB weights > 32 GiB)
and `--cpu-offload-gb` would need ~60 GiB of host RAM. **Residue:** the three fixes are
unvalidated beyond "it loads"; the padding relaxation is a judgement call on #40's
fail-closed guard.

## 2026-10-05 — QSA-FN-12 (cudagraph mode) and QSA-FN-15 arm A (PLE offload), decided on a real checkpoint

**VERDICT:** `DEAD-END` for full-graph capture of the Qwen4Exp path on this HIP ·
`SHIPPED` for the escape hatch `VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH` ·
`DEAD-END` for the generic per-parameter UVA path as a way to express the PLE table.

**GATE:** graph-serving A/B on `mi50-01` (2× MI50, gfx906), `logic65/Whittle-Qwen-3.8-35B-A3B`
served as `whittle`, TP=2 + `--enable-expert-parallel`, fp16, util 0.85, `--max-model-len 32768`,
`--max-num-seqs 2`, block 64, MBT 512, V2 runner, `backed_size_oblivious` dynamic shapes,
`FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`, 27B canary gate (38–39 t/s) before **every** arm.
Arms interleaved A1/B/A2/C/D via `/local/tmp/qsa12/driver.sh`; per-arm records in
`/local/tmp/qsa12/arms.jsonl` (numbers restated here — `/tmp` is not the record).

### HYPOTHESIS

1. *If* the `full → PIECEWISE` rewrite is only a caution written while no Qwen4Exp checkpoint
   would load here, *then* a real checkpoint will capture full graphs and the rewrite costs us
   decode t/s.
2. *If* the PLE table can be expressed by the generic UVA per-parameter offload path, *then*
   `--cpu-offload-gb 24 --cpu-offload-params ngram_embedding` will move bytes off the cards and
   change the KV cache budget.

### What was done

Arm B ran `-cc.cudagraph_mode=FULL_AND_PIECEWISE` **with** the new hatch (so the rewrite could
not silently undo the experiment); arm A1/A2 ran the shipped default; arm D ran the offload
flags. The hatch was added first precisely so (1) could be *measured* rather than argued.

### Evidence — FOR (hypothesis 1 refuted, hypothesis 2 refuted)

| arm | decode | prefill-6k | prefix reuse | KV cache | VRAM | offload log |
|---|---|---|---|---|---|---|
| A1 default | 25.76 t/s | 17.76 s | ×21.42 | 72,089 tok | 27,956/27,996 MiB | — |
| A2 default (control) | 26.38 t/s | 17.60 s | ×21.51 | 72,089 tok | same | — |
| B full graphs | **did not boot** — `hipErrorStreamCaptureUnsupported` at the first capture (691 s) | | | | | |
| D `--cpu-offload-gb 24 …` | 25.53 t/s | 18.34 s | ×21.17 | **72,089 tok** | **identical** | `Offloader set to UVAOffloader` |
| C prefix caching off | 26.32 t/s | 15.12 s | **×1.35** | **80,099 tok** | 27,956/27,996 MiB | — |

* **Hypothesis 1 is dead.** The capture was refused inside
  `vllm/v1/engine/core.py:308 → determine_available_memory()` — i.e. at the first graph build,
  not later in serving. `RuntimeError: Worker failed with error 'CUDA error: operation not
  permitted when stream is capturing` / `hipErrorStreamCaptureUnsupported`. Two same-box controls
  make it model-specific, not box-specific: the 27B canary logs `Capturing CUDA graphs (FULL):
  0/1` completing, and A1/A2 captured *this* checkpoint in PIECEWISE minutes earlier. The only
  variable is the requested mode.
* **Hypothesis 2 is dead.** Both halves fired and nothing moved: the flags were accepted
  (`'cpu_offload_gb': 24.0, 'cpu_offload_params': ['ngram_embedding']`), the path engaged
  (`Offloader set to UVAOffloader` per worker), and yet the KV cache and VRAM footprint are
  byte-for-byte A1's. A1 ships no offload lines at all.
* Interleave drift A1↔A2 is **2.4 %**, so D's −0.9 % decode is noise and is reported as such.

### Evidence — AGAINST / limits

* The alternative reading of hypothesis 2 — "the offload worked but the table is small" — is
  excluded by the KV cache figure: freeing 24 GiB would move it, and it did not move by a token.
* C is **answered** (re-run 22:41–22:57 the same night; the 20:19 wedge #111 had killed the first
  attempt — the resume driver re-ran only C, since D was already healthy). Prefix caching **off**
  does not move decode: **26.32 t/s** median (22.19/26.32/26.38) against A1 25.76 / A2 26.38, i.e.
  inside the 2.4 % interleave drift. It moves two other things: the KV pool rises 72,089 →
  **80,099 tokens (+11.1 %)** at the same 0.97 GiB available and the *same* VRAM footprint
  (27,956/27,996 MiB, byte-for-byte A1's), and reuse collapses — a repeated 2.2k-token prefix costs
  **3.825 s instead of 0.237 s** (×21.4 → ×1.35), so ~3.6 s per reuse. The 6k prefill reads 15.12 s
  against 17.76/17.60 with caching on; that direction is *not* expected, it is a single
  non-interleaved arm, and prefix caching on is what sets the mamba cache mode to `align` — recorded
  as an observation, not a win.
* `--gpu-memory-utilization` was held at 0.85 throughout (≥ 0.90 wedges GPU0 on this box).

### Why it failed

* Capture: the PLE n-gram lookup is a **host-side gather with a blocking D2H copy** (the shards
  are mmap'd on the host), and HIP refuses that inside a stream capture. The split-op guard keeps
  the op in the eager region, which is only meaningful in PIECEWISE.
* Offload: the table is not a GPU-resident parameter. `MmapShardedNGramEmbedding`
  (`vllm/models/qwen4_exp/amd/ple_layer.py:166`) is "CPU-resident … backed directly by mmap'd
  safetensors shard tensors, with no TP sharding and no copying"; every rank maps the same files
  and the page cache shares one physical copy across the node. `set_shard()` raises if a shard
  arrives on anything but CPU, and the shards "are not parameters" — so a per-parameter offloader
  finds nothing to move. The mmap layout *is* the offload.

### Interactions / superseded-by · Refrigerated residue

* Supersedes the "no loadable Qwen4Exp checkpoint here" caveat that gated QSA-FN-12 and QSA-FN-15
  in `ROADMAP.md`; those entries move to `CHANGELOG.md` (see below).
* The hatch is the durable part: a future HIP with capture support, or a reworked PLE gather that
  prefetches ahead of the graph (PR #34's `ple_prefetch.py`, not ours to land), can be re-measured
  with one environment variable instead of a patch.
* Refrigerated: pinned-vs-page-cache residency for the mmap is the *real* remaining shape of
  QSA-FN-15 — the decision datum needs the reporter's 128 GB machine (this box is 46 GB, so no
  honest eviction-pressure experiment exists here). Only the host-memory profile is contributable.
* Pruned to budget in the 2026-10-06 staleness pass (rule 1, `AGENTS.md`), which is also when the
  two PROBE/coverage entries below were compressed.

## 2026-09-27 (1) — the 0.30 merge check: one build break, one supersession

**VERDICT:** `SHIPPED` for the merge prep (both findings acted on).

**GATE:** the merge of `gfx906/qsa-fn` onto `gfx906/v0.30.0-final` resolves to 10
conflicts (8 docs, 2 code), builds, boots the tiny rig with MTP k=3 + the PLE host
table, serves 3/3 requests; `test_qsa_amd.py` 22, `test_qsa_reference.py` 19 (+52
skipped), the PR #2 harnesses 52.

### The PLE commit's `.cu` hunk is a build break, not a perf tweak

`csrc/rocm/dense_gemv_gfx906.cu` arrived with the mmap-PLE commit carrying a file-scope
`atomicAdd(__half*, __half)` in an anonymous namespace (plus a duplicate `hip_fp16.h`
include and a comment typo). Nothing in the PLE path uses it and on this toolchain it
**does not compile** — HIP already provides that overload, so the ksplit>1 epilogue's
call is ambiguous:

```
.../dense_gemv_gfx906.hip:621:7: error: call to 'atomicAdd' is ambiguous
```

Reproduced through the real build (ninja → hipify → clang++ with the build's flags), then
reverted and re-compiled clean. The call site is deliberate in the base ("compiler-lowered
fp16 atomicAdd … the HSA aperture violation on an odd 32-bit CAS was observed,
2026-08-23"), so the hunk was **dropped** rather than fixed: a hand CAS substitute would
swap the M<=4 GEMV rail's accumulation unmeasured, and belongs in its own change with its
own numerics/perf gate.

### The GC guard is superseded by upstream #54646 — no consolidation needed

The merge report's remaining item ("fold the tester's shadowing into `gc_utils.py`, or keep
two mechanisms") resolves to *neither*: the 0.30 line already does the job upstream.

- `vllm/utils/gc_utils.py::freeze_gc_for_cudagraph_capture` (`c28feab989`, "[Core][MRV2]
  Freeze gc during V2 CG capture; skip per-descriptor cleanup (#54646)") freezes +
  disables GC around capture.
- `vllm/compilation/breakable_cudagraph.py::_capture` skips its per-descriptor
  `gc.collect()` while GC is disabled (`if gc.isenabled():`) — the same insurance the
  tester's shadowing provided, at the call site that matters.

The 0.29 base (this branch) has neither the helper nor the skip, which is why the guard
was needed here and stays. On 0.30 it is off by default (`GFX906_GC_FREEZE=1` enables;
unset is byte-identical to upstream), so the merge carries no stacked behaviour. Residual,
not acted on: the guard's exit traversal (upstream's `finally` does `gc.unfreeze();
gc.collect()`) was the tester's crash site on 0.29; 0.30's release gates ran it clean.

## 2026-09-24 (1) — the PLE id guard: fold, warn, never refuse a boot

**VERDICT:** `SHIPPED` (fold-and-warn adopted from the tester's third revision, our one
local delta retained); the implementation decision behind the guard — their mmap host table
vs upstream's pinned/UVA offload — stays `OPEN` (QSA-FN-11).

**GATE:** `test_ple_mmap_shards.py` (24) + `tests/v1/worker/test_gfx906_gc_freeze.py` (28)
+ `test_qsa_amd.py` (22) = **74 passed**; the tiny rig boots with MTP k=1 and k=3 and logs
**no** out-of-range id.

### Why the guard changed shape

The cherry-picked guard (`6c26a8edd6`, raise on any out-of-range id) was itself the second
boot-breaker of the day on the tester's box, in two steps:

1. **`-1` is not corruption.** `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py`
   pre-fills `sample_idx_mapping` with `-1` for slots holding no real sample, and that
   tensor reaches the lookup on every MTP drafter warmup/capture. Their original reasoning
   enumerated only the ids the ngram arithmetic generates, not the other producer of the
   same tensor. Two boots died at `speculator.propose → qwen4_exp_amd_ple_ngram_embedding`.
2. **Unwritten pinned buffers are producers too.** Folding only the sentinel, keeping the
   raise, then died three more times on `0xff80ff80ff80ff80` repeated
   (`-35747867511423104`, `min == max`) arriving on the compile/graph path only — which is
   why `--enforce-eager` hid it.

The general lesson: **a guard that can refuse a boot has to be justified against producers
it cannot enumerate** — warn-and-fold by default, raise behind a flag.

### The adopted shape (theirs, verbatim)

One host-side range test over the whole tensor (ids are CPU) before the shard loop: every
out-of-range id folds onto row 0 with a warn-once per module carrying the span and count;
`VLLM_GFX906_PLE_STRICT=1` restores the raise. Folding rather than clamping matters: clamping a
large positive id would land on the *last* row, a real embedding and therefore a plausible wrong
answer, whereas row 0 costs one wrong row for slots whose result is discarded anyway.

### Our delta, and why their failure does not reproduce here

We keep `dummy_weights=` on top (a `--load-format dummy` load never delivers shard tensors, so a
missing shard serves zero rows instead of raising; a real load still raises).

Their poison run happened **without** our two gfx906 PLE fixes — their tip has neither the
splitting op in `vllm/config/vllm.py` nor the piecewise downgrade, so there the lookup sits inside
the captured graph and reads capture-time dummy inputs. On ours it is a splitting op and runs
outside the captured pieces, making the fold *defensive* rather than load-bearing — but
load-bearing for anyone serving this model without the splitting-op change. (Single tiny rig,
dummy weights, 4 layers: a weak proxy; the statement is about our configuration.)

### Interactions

- `dummy_weights` and the splitting-op/piecewise fixes are ours, made earlier.
- Their operational notes (BOOT_TRIES, VRAM reaper, `TVMFFI=disable`) are not carried; the
  generic part is in `DEVLOG-spec-decode.md` ("the GC guard").
- Upstream's pinned path stages ids through a pinned buffer too — the stale- and
  uninitialised-id hazard is worth reporting on `vllm-project/vllm#57497`.

## 2026-09-17 (1)–(5) — the QSA-FN sprint, settled (index)

Five items landed in one sprint, all `SHIPPED`; each has its full settlement entry in
`CHANGELOG.md`, so per the index rule (`AGENTS.md` rule 1) they are consolidated here — what
survives is what exists nowhere else: the FN-4 probe path and its gate figures, the FN-3 rig
constants and its three findings, and the residue. Pre-work evidence (bf16-only site inventory,
ISA facts, kernel timings) is in `RECON-qwen38-flash-qsa.md`; per-item detail in the CHANGELOG.

### 2026-09-17 (5) — QSA-FN-8: the tester bundle · `SHIPPED`

`docs/gfx906/qsa-tester-build/` (`README.md` + `make_patches.sh`, which derives the patch set from
committed state rather than hand-copying it and bundles tokenizer + tiny config so the smoke rig
needs no HF access) + artifact `/local/tmp/qsa-tester-build{,.tgz}` + `BUILD-INFO.txt`. **Gate:** a
clean base + the four patches (0001 fp16, 0002 the mamba `align` seed fix, 0003 the tiled indexer,
0004 the harness) serves the tiny rig and passes the sequence that used to fault — 4/4 `git apply`
clean against `gfx906/v0.29.0` (f79ebf2d44) reproducing **63 shipped files byte-for-byte**, and
0002/0003/0004 clean against upstream `releases/v0.30.0` (0001 needs `--exclude=…/qsa_cache.py`;
its five mechanical edits are listed in the README). The scratch-tree run was verified through
`/proc/<pid>/{cwd,environ}`; `v2mamba_repro.py … 1343 2015 4030` → 3/3 OK. **Limits:** quality and
serving numbers are the tester's (the ~60 GB W4A16 checkpoint + PLE table cannot be gated here);
re-run `make_patches.sh` after any commit in the four scopes. **Hazard:** `pkill -f <script>` killed
the tool's own shell — the pattern matched the command line; use a pidfile or a `[v]llm serve`
pattern.

### 2026-09-17 (4) — QSA-FN-4: the tiled indexer, fp16-gated · `SHIPPED`

Two CDNA hunks in `vllm/models/qwen4_exp/amd/ops/qsa.py` (`_qsa_mqa_paged_tiled_kernel` with
`BLOCK_M=16`, plus the dispatch carrying the uniform-request precondition inside the
`q.shape[0] >= 64` gate), and — the part the CDNA version lacks — the guard
`dot_is_native = q.dtype == torch.float16 or current_platform.supports_native_bf16`: the win is the
*hardware dot*, not the tiling, so gating on `supports_native_bf16` keeps CDNA's 6.57× and drops
the gfx906 regression. **Gate**
([`benchmarks/kernels/gfx906/probe_fn4_indexer_route.py`](../../benchmarks/kernels/gfx906/probe_fn4_indexer_route.py),
2048 rows, L=30720, uniform mapping, interleaved reps ×3, two runs agreeing to <1 %): fp16
**4061/4084 µs** against a 5424 µs per-row op = **1.35×/1.33×**, top-2048 agreement **1.00000**,
NRMSE 1.28e-07; bf16 selects the per-row route (1.00×, not the ungated kernel's 0.42×).
`test_qsa_amd.py` 16 → **22 passed** including `test_qsa_mqa_paged_route_selection`; same-boot
non-regression: FA 104 passed, PPL 10.5472 / 0 misses, MoE 35B 58.40 t/s. **Limit:** launch-regime
only — the indexer's serving share is not re-measured (dims 10–24× off), and when the route is not
taken the dispatch costs one device sync per prefill ≥ 64 rows.

### 2026-09-17 (3) — QSA-FN-2: the tester serve recipe · `SHIPPED`

`docs/gfx906/_serve_qsa_flash_gfx906.sh` (`start|wait|stop|report`) with two **required** gfx906
deviations: `VLLM_USE_V2_MODEL_RUNNER=1` (this model cannot run on V1 — the PLE inputs come from the
V2 model states) and, then, `--no-enable-prefix-caching` (retired 2026-09-17 with the V2-MAMBA-1
fix). Plus `--dtype float16` (no `--mamba-cache-dtype bfloat16`), maxlen 262144 native RoPE, block
64, seqs 4, bt 4096, ladder `[4,8,12,16]`, `method:"mtp"`, `qwen3_xml`/`qwen3` parsers,
expert-parallel; validated on the tiny rig with `--load-format dummy`. **Caveat:** with random
weights the chat message returns `content=None` with everything in `reasoning` — parser behaviour
on garbage; `content` vs `reasoning` on real output is the tester's to report, and nothing about
quality is implied.

### 2026-09-17 (2) — QSA-FN-3: the tiny-config harness · `SHIPPED`

`docs/gfx906/_qsa_tiny_model.py` keeps the **architecture identical** (four layer types, PLE with a
real ngram table, hyperconnection, QSA indexer + sparse attention, MTP) and shrinks only dimensions:
hidden 2560→256, 48→4 layers (QSA fraction stays 1/4), head_dim 256→64, E=512→8, MoE inter 640→64,
`ngram_vocab_size_base` 20 M→4096, max_position 262144→4096 — `compress_ratio` cannot be shrunk (the
config requires 512 or 2048) and `vocab_size` must stay 248 320. Served by
`_serve_qsa_tiny_gfx906.sh` with `--load-format dummy`. Weights are random, so it is an
**execution + A/B harness**: log `prompt_sha1`s, never quote its t/s as quality. **Baseline** (one
MI50, V2, prefix caching off): prefill 1321 tok **22 ms** (60.0 k tok/s), 2641 **42 ms**, 3961
**48 ms**; decode **B=1 563 / B=2 1023 / B=4 1994 t/s**. **Three findings:** (a) the model cannot run
on V1 at all — `Qwen4ExpModel.forward` takes `query_start_loc`/`ngram_context` with `None` defaults
and PLE raises `PLE inputs were not prepared`; the plumbing is V2's `Qwen4ExpModelState`, so the
house V1 pin is not an option for `qwen4_exp`; (b) with V2 + prefix caching on
(`mamba_cache_mode='align'`) `precopy_mamba_align_fused_kernel` faulted on a 2015-token prefill (grid
`[256,7,16]`, 1343-token prefills pass) → filed `V2-MAMBA-1`, **fixed the same day** as a wrong
divisor in `add_request`, not a kernel bug, workaround retired; (c) the bf16 arm is independently
broken (`rocm_unquantized_gemm_impl`, "Matrices A and B must have the same dtype" in the
hyperconnection chain), so the whole-model fp16-vs-bf16 A/B is unavailable and the kernel numbers
stand as the evidence. **Hygiene:** warm each batch shape — a one-time Triton-autotune storm
measured 6.5 t/s and 563 t/s in the same process — and pin `VLLM_PLUGINS=` (the venv carries five
stale profiler plugin entry points; A/B'd inert, B=1 466 vs 448).

### 2026-09-17 (1) — QSA-FN-1: fp16 enablement · `SHIPPED`

The reported failure was the gfx906 bf16→fp16 auto-fallback meeting QSA's bf16-only guards; the CDNA2
patch set did not fix it. **Guard/dtype generalisation only — no kernel code changed.**
`common/qsa_cache.py` gains `QSA_ACTIVATION_DTYPES`/`QSA_KV_CACHE_DTYPES` as the single source of
truth (`_BF16_PER_INT64` → `_ELEMS_PER_INT64`, same value 4; `bind_kv_cache` checks `self.dtype`);
`amd/qsa.py` / `amd/indexer_qsa.py` / `amd/ops/qsa.py` take `model_config.dtype` at every guard and
cache, including the attention activation guard that was **the reported error**; `amd/model.py` (×2)
+ `amd/mtp.py` (×1) pass it to `HyperConnectionConfig(params_dtype=…)` (pulled in from QSA-FN-2 —
HC linears must match the activations). `common/` stays dtype-general: it is shared with the NVIDIA
implementation, which is untouched. **Gate:** `tests/models/qwen4_exp/` both dtype arms **plus** the
FN-7 regression — FA suite 104 passed, PPL probe 10.5472, MoE 35B 58.30 t/s mean (= parity).
**Kernel win (launch-regime evidence, not the gate):** sparse attention 26.5 ms fp16 vs 116.5 ms
bf16 (**4.39×**), per-row indexer 5426 vs 6928 µs (1.28×). **Why it works:**
`v_dot2_f32_f16` is a real gfx906 instruction and Triton 3.8.0 (`GCN5_1`) emits it for fp16 dots,
while Vega20 has no bf16 instruction — a codegen fact, which is why guard edits alone bought the
win. **Limits:** no served request existed in this entry (the tiny rig covered it later); the
indexer's compress/store/selection kernels are not exercised in fp16; the config-shape plumbing
needed a VllmConfig fixture, which QSA-FN-3 provided. **Residue:** `QSAKeyStateCache`'s int64 packing
width is still hardcoded 4 (`8 // element_size` is the generic form, needed only for a 1-byte cache
dtype); `HyperconnectionConfig.params_dtype`'s default is now dead (all six sites pass it);
`mamba_cache_dtype` for this model is still pinned bf16 by the CDNA recipe.
