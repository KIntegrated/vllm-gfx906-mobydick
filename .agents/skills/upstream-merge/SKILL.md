---
name: upstream-merge
description: "Merge a new upstream vLLM release into the gfx906 fork (2x MI50, ROCm 7.14) and validate it. Use when starting or reviewing a `gfx906/vX.Y.Z` merge train, resolving merge conflicts against `upstream/releases/*`, triaging merge-induced breakage, or when a post-merge build/PPL/serving failure could be a semantic (non-conflicting) merge bug. Derived from the v0.28.0-v0.33.0 merges and the v0.35.0 train, 2026-08-26..2026-12-20."
---

# Merging an upstream vLLM release into the gfx906 fork

`main` is a permanent fork of `vllm-project/vllm`; each upstream release is
merged in on a `gfx906/vX.Y.Z` branch (see `docs/gfx906/AGENTS.md` merge-train
rules, and `docs/gfx906/MERGE-0.30.0-review.md` for the conflict-triage sheet).

**The one thing to internalise: a clean `grep '<<<<<<<'` proves nothing.**
Most of the real bugs found in the 0.28/0.29/0.30 merges were *semantic*
conflicts — places where git auto-merged happily but the result is wrong or
crashes, because upstream changed a signature/definition in one file while the
fork's caller sat in another. They were found by **building and running**, not
by reading conflict markers.

### 16. An upstream *removal* can orphan a fork call site in a different file

The sweep and the conflict list both work file-by-file, but a removal is a *pair*:
upstream deletes a symbol in file A while the fork calls it in file B. There is no
conflict, no marker, and ruff sees a valid attribute access, so nothing local catches
it — and a 3-way count of file A looks clean precisely because the fork never touched
it.

Real case, v0.35.0: upstream's `SpeculativeConfig` rework removed `use_eagle()`; the
fork's `arg_utils.py` (holding a backported Mamba+EAGLE retention fix) still called it,
so **every hybrid model + spec-decode serve failed at startup** with `AttributeError`.
It survived the marker sweep, ruff, the import smoke and the PPL gate framing — only the
live MTP run found it.

Guardrails, cheapest first:

- After resolving, **grep call sites for every name either side removed**, not just for
  names the merged files define. `post-merge-sweep.sh` check 7 does this for the config
  modules automatically (a method on `ours` that is gone from the resolved worktree and
  still has a non-comment call site fails the sweep). Run the sweep *before* committing.
- Then **run one real serving path per changed subsystem**. For an engine/config merge
  that means a live decode, not only an import smoke: an `AttributeError` on a config
  helper fires on the first request, not at import.
- When the replacement is a rename, prove equivalence instead of assuming it:
  `python -c "import ...; print(issubclass(MTPConfig, EagleConfig), MTPConfig.flag)"`
  settled `use_eagle()` → `uses_target_hidden_states` in one command (MTP inherits the
  flag from the EAGLE config, DSpark sets its own, ngram is False).


## When to use

- Starting the `gfx906/vX.Y.Z` merge train (branch cut + conflict resolution).
- Reviewing a completed merge before promotion.
- A post-merge failure (build, PPL probe, first serving init) that smells like
  merge fallout.

Do **not** use it for feature work on top of a merged base — that has its own
dev-log conventions (`docs/gfx906/AGENTS.md`).

## Pre-merge housekeeping (on `main`, before the branch exists)

Run these before cutting `gfx906/vX.Y.Z`; each has bitten a past train.

1. **Promote the current line to `main`.** `main` must be a strict ancestor of
   the line you are leaving, and you promote the **branch tip**, not the release
   tag (post-release fixes keep landing on the branch). Past promotions were
   fast-forwards, recorded in `CHANGELOG.md` with the hash:

   ```bash
   git fetch origin
   git rev-list --count gfx906/vOLD..main        # must be 0, or reconcile first
   git checkout main && git merge --ff-only gfx906/vOLD
   git push origin main
   ```
   An "orphan" commit on an older `gfx906/vX.Y.Z` branch is usually a re-authored
   duplicate already on `main` — `git log --grep <subject>` will find its twin.
2. **Working tree clean.** `git status --porcelain` empty; commit or remove
   stray untracked files so they do not ride along through the merge.
3. **Stale-verdict sweep** — `docs/gfx906/AGENTS.md` merge-train rule 6. Not
   optional; three times a stale comment has sent a session the wrong way.
4. **Decide the build stack.** Upstream usually moves torch / triton /
   transformers with the release. Keep the working gfx906 torch build, **record
   the gap** (which upstream optimizations it puts out of reach), and do not
   silently swap the toolchain.
5. **Cut the branch from the promoted `main`:**
   `git checkout -b gfx906/vX.Y.Z main`.
6. **Prune stale branches** (e.g. a lingering `gfx906/main`) so the topology
   stays obvious.

## Approach

### 0. Scope first (before touching the tree)

```bash
MB=$(git merge-base main upstream/releases/vX.Y.Z)
# CONFLICT COUNT — `merge-tree --name-only` also prints "Auto-merging" lines on
# stdout, so always filter for the marker (this miscounted 31 as 148 once):
git merge-tree --write-tree main upstream/releases/vX.Y.Z 2>&1 | grep -c '^CONFLICT'
git merge-tree --write-tree main upstream/releases/vX.Y.Z 2>&1 \
  | grep '^CONFLICT' | sed 's/.*Merge conflict in //' | sort -u > /tmp/conflicts.txt
```

Classify each conflict before resolving (the review sheet's classes):
**L** our live gfx906 code (hand-merge) · **G** our code gated off by default
(check the record — *off-by-default ≠ dead*) · **C** an upstream commit we
carry (take upstream's version) · **D** bindings/CI/test glue.

Per file: our deltas, their deltas, our substantive commits.

```bash
while read -r f; do
  echo "== $f"
  git diff --numstat $MB main -- "$f"
  git diff --numstat $MB upstream/releases/vX.Y.Z -- "$f"
  git log --no-merges --format='%h %s' main --not upstream/releases/vX.Y.Z -- "$f"
done < /tmp/conflicts.txt
```

**Shape decides whether a hunk-union is safe.** Classify each conflict by shape
before resolving — the L/G/C/D classes above describe *ownership*:

- **A - both sides added, disjoint** (new tests at EOF, new imports, new params):
  union the two sides. A union is only correct if both halves' symbols survive —
  after resolving, grep every name either side's code references.
- **R - one side replaced the other's structure** (a dispatch collapsed into one
  function, an if/elif chain reordered, a parameter list re-used): **never union
  hunk-by-hunk.** The text *between* two markers is common, so a union silently
  emits two `def`s sharing one body, or a kernel launch with the wrong argument
  list. Read the whole function and rewrite it.
- **M - modify vs delete**: a *decision*, not a resolution — file an issue and
  stage "keep ours" only as a placeholder (0.35.0: MRV1 removal, issue #93).
- **N - upstream renamed or moved it** (file, class, or method): port the fork's
  patch into the new home; the old path then vanishes from the conflict list.

**If a file the fork patches is *not* in the conflict list, suspect a move** —
otherwise you resolve nothing and the merge drops the fork's patch:

```bash
git log --format='%h %s' $MB..upstream/releases/vX.Y.Z --name-status -- <dir> | grep '^[ARD]'
git log --follow --oneline <path>
```

v0.35.0 split `skinny_gemms.cu` into a `.cuh` plus per-shape `.cu` files, moved
`sampler.cu`'s `top_k_per_row_decode` into `attention/dsa/topk/`, and renamed
`common/qsa_cache.py` -> `qsa_indexer.py` with class renames. The fork's guards had
to be re-ported into the new files, the CMake source list updated, and every stale
importer renamed.

Sequencing rules learned: **do not merge first**, and **not onto an rc** —
merge a released tag (`vX.Y.Z`), or you re-merge the same files when final lands.

### 1. Cut the branch and merge

```bash
git checkout -b gfx906/vX.Y.Z main
git merge --no-commit --no-ff vX.Y.Z    # stop and resolve by hand
```

For a pure upstream-carry file, `git checkout --theirs -- <f>` is right — but it
replaces the **whole file**, discarding any of our non-conflicting hunks in it.
Only do that when the whole file is a carry, which is a provenance question:

```bash
git log --format='%h %s' main -- <f>          # any fork commits? if yes, STOP
git merge-base --is-ancestor <newest> upstream/releases/vX.Y.Z
git diff --stat :2:<f> :3:<f>                 # is theirs a superset?
```

A **`NO` from `--is-ancestor` is not proof of divergence**: release branches
cherry-pick the same PR under a new hash, so find the twin and judge by the diff:

```bash
git log --grep='<PR subject>' upstream/releases/vX.Y.Z
```

### 2. Static sweep (before any build) — script: `scripts/post-merge-sweep.sh`

```bash
.agents/skills/upstream-merge/scripts/post-merge-sweep.sh
```

It runs: no conflict markers · tree-wide `ruff --select F821,F811` ·
in-memory syntax compile · a duplicate top-level `def` scan · "resolved modules
import". This is what caught the 0.29 merge's undefined names.

### 2b. Cross-check the release notes' breaking-changes list against the fork

```bash
gh release view vX.Y.Z --repo vllm-project/vllm | sed -n '/Breaking Changes/,/New Contributors/p'
```

For every removed symbol/env var/behavior, grep the fork for it. A removal the
merge took **without a conflict** can leave a fork guard or call site silently
dead — e.g. `CommonAttentionMetadata.seq_lens_cpu` removed in v0.30.0 (#55353)
left the fork's `#47042` chunked-continuation guard running through
`getattr(..., "seq_lens_cpu", None)`, which is now always `None`. Re-derive from
the replacement field (`seq_lens_cpu_upper_bound`) or delete the dead branch.
Also classify each item as *applies* / *not applicable* and record why.

### 3. Rebuild the C++/HIP extensions — mandatory, in-tree `.so` is tracked-out

The installed `.so` keeps the **old op schemas** after a merge that touches
`csrc/`, and the merged Python will call the new arity. Rebuild before trusting
any run (full recipe: `docs/gfx906/running.md` §0):

```bash
export PATH="$PWD/.venv/bin:$PATH"
export VLLM_VERSION_OVERRIDE=$(grep -oP "__version__ = '\K[^']+" vllm/_version.py)
export FETCHCONTENT_BASE_DIR=/tmp/vllm-deps
export TRITON_KERNELS_SRC_DIR="$PWD/.deps/triton_kernels-src/python/triton_kernels/triton_kernels"
MAX_JOBS=10 HIP_VISIBLE_DEVICES=0 .venv/bin/python setup.py build_ext --inplace
```

Then verify the schemas actually changed:

```bash
.venv/bin/python -c "import vllm, torch; print(torch.ops._C.gptq_gemm.default._schema)"
```

### 4. Runtime validation ladder (in order, cheap → expensive)

1. **Import the resolved modules by name** (`post-merge-sweep.sh`).
2. **The fork's own unit suites** for the touched areas — these encode fork
   invariants upstream's tests do not:
   `tests/quantization/test_moe_wna16.py`, `tests/test_config.py`,
   `tests/kernels/attention/test_minimax_m3.py`, `tests/models/minimax_m3/`.
3. **PPL gate probe** on **both a dense and an MoE** model (different quant
   paths) — the dense one gates `gptq_gemm`/`ExllamaLinearKernel`, the MoE one
   gates the WNA16 oracle + `moe_gptq_gemm_gfx906`:
   ```bash
   env VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 \
       FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE BENCH_DTYPE=float16 HIP_VISIBLE_DEVICES=0 \
       BENCH_MODEL=<ckpt> .venv/bin/python benchmarks/kernels/gfx906/ppl_probe.py
   ```
   Recorded bands: Qwen3.8-27B-AWQ-INT4 10.5472–10.5516 · Qwen3.5-35B-A3B-AWQ
   15.94–16.02 · Nemotron-3.5-Lightning-30B 26.96–27.02.
4. **Serving smoke / bench** (TP=2): `docs/gfx906/_serve_tp2_gfx906.sh` +
   `docs/gfx906/_bench_serve_grid_gfx906.py`, or `vllm bench serve`.

### 5. Commit what you validated, then record

- Commit the merge, then the fixes as **separate** commits, then the docs.
- **`git status` must be clean the moment you claim validation** — the 0.29
  merge validated a working tree whose fixes were never committed (`db19388a30`).
- Record in `docs/gfx906/CHANGELOG.md` (one dated entry) and append the outcome
  to the `MERGE-*review.md`; update `ROADMAP.md` UP-3.

## Lessons from past merges (each one cost a session)

1. **Rebuild before validating.** The 0.30 tree's `.so` still exposed
   `gptq_gemm(..., b_g_idx, ...)`; the merged Python passes 7 args, so the first
   AWQ/GPTQ call would have crashed. Query the op schema after every build.
2. **Undefined names from semantic conflicts.** 0.29 (`7e886d22bf`): a merged
   method kept one fork line inside upstream's rewrite → `NameError` on dummy-MM
   profiling (`qwen3_vl.py`); and the fork had deleted upstream internals that
   upstream's new indexer calls (`rocm_fp8_*` → 8× F821). Guard: tree-wide
   `ruff --select F821,F811`, not just the conflicted files.
3. **A signature change in file A breaks the fork's caller in file B, with no
   conflict.** 0.30: `_process_weights_gfx906` still returned a 14-tuple against
   the new 10-tuple API; `auto_awq.py` used the old `gptq_gemm`/`gptq_shuffle`
   arity; `envs.py` had lost an env var the fork's `arg_utils.py` still reads;
   `use_v2_model_runner`'s fork cases broke upstream's `SimpleNamespace` tests.
   Guard: import smoke + the feature's tests; a clean merge is not a correct one.
   The same shape needs no signature: v0.35.0 merged a *test* whose helper
   upstream had removed (`_is_dflash_candidate_draft`, MRV1 #63373), and an
   upstream hook read a member the fork's branch never creates
   (`fuse_indexer_wk_weights_proj` on gfx906). Both resolved without a marker.
   **After resolving a union, grep every name either side's code references.**
4. **Your own resolution is a prime suspect.** 0.29 produced a duplicated
   `dot22_8_f` declaration (caught by the C++ build); 0.30 produced
   `**score_kwargs, **_index_score_launch_kwargs()` — a duplicate `num_warps`
   keyword that only raises when the kernel is *executed*. Parsing is not
   running: exercise every resolved kernel launch. In 0.35.0 the worst
   near-miss was a resolution script rather than a conflict: an accidental empty
   replacement while *displaying* a hunk deleted live code, and a replacement
   that repeated a context line emitted a duplicate `def`. Keep read-only viewing
   separate from mutating helpers, and after each batch `ast.parse` every resolved
   `.py` — a marker-free file can still be broken.
5. **Fork tests are the spec for fork invariants — run them, and repair them.**
   The `AttentionConfig(indexer_kv_dtype="fp16")` test was red and exposed a
   latent dtype bug (the fork's Literal accepted `"fp16"` but nothing
   canonicalized it to `"float16"`). `test_fp32_kv_config.py` imported a helper
   that never existed, so it had *never collected*. A skip/deletion needs a
   reason naming what now covers the behaviour.
6. **Merging creates duplicates.** 0.30 had two dead `minimax_m3_index_decode`
   definitions and a byte-identical duplicate `test_dflash2_*`. Guard: the
   duplicate-`def` scan in the sweep.
7. **Upstream feature removal ≠ remove your orthogonal work.** #54809 removed
   GPTQ group/dynamic activation ordering across the whole quant stack; the fork
   adopted the removal but re-ported its **M=1 4-bit max-ilp** scheduling onto
   the new kernel skeleton (the twin in `q_gemm_m1_maxilp.cu`). Document the
   capability narrowing (gfx906 GPTQ act-order checkpoints no longer load).
8. **Keep a lockstep twin in lockstep.** `q_gemm_m1_maxilp.cu` is a renamed copy
   of the base 4-bit kernel; after the merge it must be re-synced *semantically*
   (the header's "normalized textual diff" will show cosmetic wrapping only —
   check that it is only wrapping).
9. **Re-check fork defaults after every release.** 0.29 made Model Runner V2
   upstream's default; the fork must keep `VLLM_USE_V2_MODEL_RUNNER=0` in every
   recipe. Same class: env vars upstream deletes, cudagraph capture ladders,
   registry duplicates. And when a merge *adopts* a fork optimization upstream,
   the fork's knob goes inert: v0.35.0 made the GDN `core_attn_out` zero-fill
   unconditional — what `GFX906_GDN_EMPTY_CORE_OUT` existed to skip — leaving the
   env var, the README table and the DEVLOG advertising a knob that does nothing.
   Scan the knobs a merge consumes.
10. **Off-by-default ≠ dead, and sweep stale verdicts first.** Check the record
    (ROADMAP/DEVLOG/DEAD-ENDS) before deleting a flag; fix code comments that
    assert a default or a "pending gate" the record has overtaken
    (`docs/gfx906/AGENTS.md` merge-train rule 6).
11. **Keep the build stack pinned.** 0.29: take upstream's `requirements/build/*`
    changes as a commented note, not as a silent toolchain swap.
12. **The merge must not be the first thing tested.** Land urgent upstreamable
    fixes first; a merge invalidates the base a tester is serving on.
13. **Staging is by conflict list; the fixes are not.** Resolving a moved file's
    new home leaves it unstaged, and a loop that `git add`s the conflict list never
    sees it — the 0.35.0 LLMM1 guard port sat unstaged until a
    `git diff --name-only` check caught it. `post-merge-sweep.sh` step 6 fails on
    this. `git checkout --merge -- <path>` restores a file from the index stages
    when a resolution goes wrong.
14. **Resolve the C++ half first and build early.** Doing `csrc/` + CMake before
    the Python work turns the extension build into a cheap correctness gate: in
    0.35.0 it caught the moved `skinny_gemms` sources, stale CMake entries, and a
    binding whose op upstream had removed (`selective_scan_fwd`, Mamba1 #68177) —
    all before any model was loaded.
15. **`resolve(path, idx, …)` takes the *n-th conflict still present*, so index 1 is
    the only correct index for a top-to-bottom batch.** Resolving 1, 2, 3 writes the
    second and third texts into the wrong sites — and it is silent: once the markers
    are gone the file still parses, so only a diff against the fork's own version
    shows it. Cost one scrambled `layers/utils.py` in 0.35.0, recovered with
    `git checkout --merge -- <path>`. Use
    `scripts/resolve_conflict.py first <path> '<expected first ours-line>' <file>`,
    which asserts the target before editing; `map` prints the hunk map first.

## Release, promotion & the next train

- **One `RELEASE-X.Y.Z.md` snapshot** per release: what it is (base, merge
  commit, conflict count), a gates table, and an explicit *not-validated* list.
- **One `MERGE-X.Y.Z-review.md`** per-file resolution sheet: structural changes,
  conflicts resolved (file / class L-G-C-D / shape A-R-M-N / resolution), remaining conflicts,
  porting opportunities, breaking changes that bite the fork, what is not
  testable on this box, the validation log, and next steps.
- **Promotion** advances `main` to the release-branch tip (fast-forward) and is
  recorded in `CHANGELOG.md`; fork releases are tagged `gfx906/vX.Y.Z-final`
  (see `git tag -l 'gfx906/*'`).
- **Choose the next base from a released tag, never an rc**, and prefer the
  newest release rather than merging several in sequence. `gh release list`
  plus `--json body` reads the notes; release notes omit or mislabel bugfixes,
  so re-check the ones you care about against the fetched tag's source.

## Repo hazards that bite during a merge session

- **`pkill -f "<script>"` matches your own command line** when the pattern
  appears in a heredoc you just wrote — kill by PID, or bracket the pattern
  (`vllm[ ]serve`). This killed an agent shell mid-command.
- **Launch long sessions detached** (`setsid nohup … < /dev/null &`) — tool
  aborts kill the whole process group, not just the child.
- **Disarm leftover profiling plugins** before measuring: armed
  `/local/tmp/mtp1/*_arm.cfg` (`agdn`, `pfk4`, `t1*`) install forward hooks that
  call `os.path.exists`/`open` inside the graph and break inductor AOT compile.
  Allowlist them away (`VLLM_PLUGINS=gfx906_fa`) for a clean compiled boot. The
  `syv9_phase` plugin used to make this a *correctness* requirement - it failed in
  `register()` on every boot from 0.35.0 on (it imported the upstream-deleted MRV1
  runner) - and was removed from the venv 2026-12-20.
- **`/tmp` is wiped on reboot** — put anything that must survive in `/local/tmp`.

## Definition of done

- [ ] No conflict markers; `post-merge-sweep.sh` clean.
- [ ] Extension rebuilt; op schemas match the merged Python.
- [ ] Fork unit suites for the touched areas green (with skips justified).
- [ ] PPL probe green on one dense + one MoE model, inside the recorded band.
- [ ] Serving smoke/bench on TP=2 (or the touched path) coherent.
- [ ] `git status` clean; merge + fixes + docs committed separately.
- [ ] `CHANGELOG.md` + `MERGE-*review.md` + `ROADMAP.md` updated; residual risks
      and untestable paths (VRAM-bound models, non-runnable architectures) named.
