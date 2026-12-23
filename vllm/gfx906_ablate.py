# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
#
# Ported from DodoidOfficial/project-906 (Apache-2.0),
# https://github.com/DodoidOfficial/project-906 -- design and rationale follow
# `vllm/gfx906_ablate.py` there, re-derived for this fork's seams and arm set.
"""Marginal-cost ablation seams for the gfx906 decode step.

WHY THIS EXISTS
    The per-kernel attribution routes are closed on this box: rocprofv3 returns no
    records for Triton kernels, and the torch profiler is banned. The remaining honest
    method is to delete a subsystem's GPU work, keep every shape, and re-measure the
    step; the difference is that subsystem's marginal cost in the production graph.

    Isolated microbenches cannot do this job: they measure a kernel in a different
    memory state, without the gather that feeds it and without the rendezvous stall a
    collective pays, and the two can disagree by a large factor. The op-inventory skill
    (``.agents/skills/gfx906-op-inventory/SKILL.md``) says *what* to ablate; this module
    measures it.

    A runtime toggle cannot work either: whether a kernel runs is decided at capture
    time, so the mask is parsed ONCE, at import, and each arm needs its own boot. Arms
    therefore cost one weight load each (~10 min on the 95B model) and there is no
    cheaper honest option.

METHOD
    One arm per boot. Read ``VLLM_GFX906_STEP_TIMER`` ms/step -- NEVER tokens/s:
    ablating anything changes the logits, hence the accept length, hence
    tokens-per-step, so t/s confounds exactly what is being measured. ms/step is robust
    because the verify width (M = 1 + N) and the draft-pass count are fixed per step
    regardless of acceptance.

    Caution on the timer: under ``cudagraph_mode`` FULL the step timer can measure host
    dispatch only (its regions overlap and ``unaccounted`` goes negative). Verify the
    timer against client throughput in the config being used BEFORE trusting an arm's
    delta, and prefer a config where the timer is known wall-true.

ARMS (``VLLM_GFX906_ABLATE``, comma-separated; unset = no seams = a byte-identical
production run)

    ar      tensor-parallel all-reduce, replaced by a clone. The clone is NOT an
            optimisation: returning ``input_`` itself would let the caller's in-place
            bias add scribble on a graph-static buffer under FULL capture. Consequence:
            this arm measures "collectives minus a ~24 KB copy", i.e. it slightly
            UNDERSTATES the collective cost.

    moe_experts
            everything inside the ``self.experts()`` call in
            MistralLatentMoE.forward: the router, the framework prep, the routed
            MXFP4 expert kernels and -- because ``reduce_results=True`` -- the MoE
            all-reduce. The gate, latent down-projection, latent norm, up-projection
            and shared expert still run, so ``moe`` minus this prices the
            scaffolding GEMMs alone (no router, no all-reduce).

    moe_router
            the router inside ``sigmoid_bias_routing`` (bias add, sigmoid, top-k,
            renormalization, guards, allocs), replaced by constant weights and
            token-strided expert ids. The ids stride across all experts on purpose:
            collapsing every token onto one expert would move the dispatch and
            silently shrink the experts kernel. Everything downstream -- prep,
            copies, expert kernels, all-reduce -- still runs, so ``moe_experts``
            minus this prices prep + copies + kernels + all-reduce.

    moe_apply
            the ``Gfx906Mxfp4MoEMethod.apply`` call alone (input casts/copies,
            align on prefill, the MXFP4 kernel, the scatter), replaced by zeros.
            Mirrors dodoid's ``moe_experts`` seam semantics exactly so both
            forks' arms compare like-for-like; router, framework prep, finalize
            and the all-reduce still run.

    gdp_mixer
            the whole GDP mixer inner work in ``MistralGDPAttention._forward_core``:
            conv, decay/beta/gate preps, the FLA recurrent kernel, the norms and o_proj.
            It does NOT remove the outer ``mistral5_amd_gdp_attention`` call, which is
            ``@eager_break_during_capture`` and still runs its layer lookup -- this arm
            prices the mixer's work and its inner ops' dispatch, not that shell.

    gdp_full
            the whole ``self.self_attn(...)`` GDP attention call in the decoder layer
            (qkv projection, preps, recurrent kernel, norms, o_proj), replaced by
            zeros. Mirrors dodoid's ``gdp_mixer`` seam scope exactly (their seam sits
            at the call site) for like-for-like comparison; ``gdp_mixer`` prices only
            the inner mixer work.

    gdp_op
            the whole ``mistral5_amd_gdp_attention`` custom op at its call site
            (conv, gate preps, FLA recurrent kernel, state plumbing), output
            zeroed. Mirrors dodoid's ``gdp_kernel`` seam scope exactly (their seam
            sits at their op call site); wqkv_gate, decay/beta, norms and o_proj
            still run on both sides.

    gdp_recurrent
            only the FLA recurrent kernel inside ``gated_delta_net_decode`` --
            the householder expansion and every prep around it still run.
            No dodoid equivalent: their ``gdp_kernel`` seam sits at their
            custom-op call site and skips the whole op (our ``gdp_op`` scope);
            an earlier revision of this note claimed otherwise and was
            retracted (DEVLOG-mistral5-nemochonk.md, 2026-12-23 late night).

    moe     the whole MistralLatentMoE: gate, down-projection, routed experts, its
            all-reduce, latent norm, up-projection and shared expert, replaced by the
            zeros it would have written. The MoE's own all-reduce goes with it, which is
            intended; the step shape is unchanged.

    wide_residual
            the three-stream wide-residual read+RMSNorm and write in
            ``mistral5/amd/wide_residual.py``: reads return zeros, writes clone the
            input streams. The surrounding norms/linears still run; prices the fused
            residual kernels (and their eager fallback) in the served step.

    Only wired seams are listed. A name that is not here is reported by ``unknown()``
    rather than silently doing nothing, so a typo can never masquerade as a measurement.

RULES FOR A SEAM
    * Off by default. ``on()`` returns False unless the arm is named.
    * The replacement must be shape-correct and allocation-only
      (``zeros_like``/``clone``): capture-safe, no host sync, no D2H.
    * Ablated output is garbage but finite. Never read a token diff from an ablated
      arm; only ms/step.
    * ``on()`` must stay PURE -- no ``print``, no I/O. It is called from dynamo-traced
      model code, and a ``print`` there aborts AOT compile (``Unsupported: Failed to
      trace builtin operator print``). The audit trail belongs in ``banner()``, which
      runs where nothing is being traced.
    * A seam that changes the *shape* of the step (draft pass count, verify width,
      number of collectives) invalidates the comparison -- say so in the arm's comment.

Not registered in ``vllm/envs.py``: every other ``VLLM_GFX906_*`` knob is read straight
from ``os.environ`` (``gfx906_step_timer._flag``), and this one must be readable before
``vllm.envs`` is importable from the low-level modules that carry seams.
"""

from __future__ import annotations

import os

#: Arms that are actually wired to a seam. Add a name only when its seam lands: an arm
#: listed but inert would make a typo indistinguishable from a measurement.
ARMS: tuple[str, ...] = (
    "ar",
    "moe",
    "moe_experts",
    "moe_apply",
    "moe_router",
    "gdp_mixer",
    "gdp_full",
    "gdp_op",
    "gdp_recurrent",
    "wide_residual",
    "sparse_mixer",
)

_RAW = os.environ.get("VLLM_GFX906_ABLATE", "") or ""


def _parse(raw: str) -> frozenset[str]:
    return frozenset(n.strip() for n in raw.replace(";", ",").split(",") if n.strip())


#: Parsed at import on purpose: capture freezes what runs, so a mask that could change
#: later would be a lie.
MASK = _parse(_RAW)
KNOWN = frozenset(ARMS)


def active() -> bool:
    """True if any arm is requested, including an unknown name."""
    return bool(MASK)


def on(arm: str) -> bool:
    """True iff ``arm`` is a known arm and is requested.

    **Pure on purpose.** This is called from inside dynamo-traced model code, and dynamo
    cannot trace builtin ``print``: a print here aborts AOT compile with
    ``Unsupported: Failed to trace builtin operator print``. That is not hypothetical --
    an audit line in this function cost a boot and survived only for the one arm whose
    first call happened during eager init, before tracing. The audit trail therefore
    lives in ``banner()``, which runs from the capture path where logging works and
    nothing is being traced.

    Unknown names are False by construction: a typo must read as "that seam never
    fired", never as a seam that quietly does nothing while a table claims a
    measurement. ``banner()`` reports the typos.
    """
    return arm in MASK and arm in KNOWN


def unknown() -> list[str]:
    """Requested names that no seam implements (typo guard)."""
    return sorted(MASK - KNOWN)


def banner() -> str:
    """One-line summary for the serve log."""
    live = sorted(MASK & KNOWN)
    if live:
        line = (
            f"[gfx906-ablate] ACTIVE ARMS {live} -- this boot measures marginal cost, "
            f"not production; read ms/step, never t/s (VLLM_GFX906_ABLATE={_RAW!r})"
        )
    else:
        line = (
            f"[gfx906-ablate] no known arm active (VLLM_GFX906_ABLATE={_RAW!r}) -- "
            f"this boot is production"
        )
    if bad := unknown():
        line += f"  |  UNKNOWN ARMS IGNORED: {bad}; known: {', '.join(ARMS)}"
    return line
