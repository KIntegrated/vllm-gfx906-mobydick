# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""TEMPORARY gfx906 bring-up diagnostic: per-stage NaN / fp16-ceiling probe.

Enabled by `VLLM_GFX906_NAN_PROBE=1` and inert otherwise. It exists because the
model's fused kernels are plain functions, not Modules, so a forward-hook probe
cannot see them - the first instrumented run stopped at `RMSNormGated`, which is
only the first *Module* to inherit a NaN created upstream of it.
"""

import os

import torch

ENABLED = bool(os.environ.get("VLLM_GFX906_NAN_PROBE"))
# fp16's ceiling is 65504; report well below it so the run is not swamped.
AMAX_LIMIT = float(os.environ.get("VLLM_GFX906_NAN_PROBE_AMAX", "1000"))

# Stable per-object ordinal, so layers are distinguishable even when they carry no
# prefix attribute (the sparse attention layer does not).
_IDX: dict[int, int] = {}


def _label_of(label: object) -> str:
    if isinstance(label, str):
        return label
    if label is None:
        return "?"
    return f"{type(label).__name__}#{_IDX.setdefault(id(label), len(_IDX))}"


def dbg(tag: str, tensor: object, label: object = None) -> None:
    """Report a stage whose output is non-finite or has a large outlier."""
    if not ENABLED or not isinstance(tensor, torch.Tensor) or not tensor.numel():
        return
    with torch.no_grad():
        amax = tensor.abs().amax().item()
        nan = int(torch.isnan(tensor).sum())
        inf = int(torch.isinf(tensor).sum())
    if nan or inf or amax > AMAX_LIMIT:
        print(
            f"[STAGE] {_label_of(label)} {tag} amax={amax:.4g} nan={nan} inf={inf}",
            flush=True,
        )
