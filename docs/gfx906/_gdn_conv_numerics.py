# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
#
# Numerical adjudication for the gdn_decode_prep conv product dtype
# (backlog item, 2026-12-23): our amd variant multiplies conv taps in the
# native dtype (`acc += s0 * w0`), dodoid's nvidia variant casts to fp32
# first (`acc += s0.to(tl.float32) * w0.to(tl.float32)`); both comments
# claim bitwise match to the FLA `_causal_conv1d_update_kernel` reference.
#
# Part A (empirical, real kernels, single GPU):
#   our gdn_decode_prep vs the FLA causal_conv1d_update reference on
#   identical inputs — bitwise equality of the silu conv output and the
#   updated conv state.
# Part B (semantics, torch emulation):
#   native-product vs fp32-product accumulation vs the reference output —
#   which product dtype the reference actually implements, and how far the
#   fp32-product variant lands from it.
#
# Run: HIP_VISIBLE_DEVICES=0 .venv/bin/python docs/gfx906/_gdn_conv_numerics.py

import torch

from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_update,
)
from vllm.models.mistral.mistral5.amd.gdp_decode_prep import gdn_decode_prep
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID  # noqa: F401


def emul_step(x, cs, w, fp32_products):
    """One single-token decode per row, torch emulation of the conv update.

    fp32_products=False: product rounded to native dtype, then accumulated
    in fp32 (triton `acc += s * w` semantics). fp32_products=True: inputs
    cast to fp32 before the multiply (dodoid's variant).
    """
    n_tok, dim = x.shape
    s = cs.clone()
    outs = torch.empty(n_tok, dim, dtype=torch.float32, device=x.device)
    for n in range(n_tok):
        xv = x[n]
        acc = torch.zeros(dim, dtype=torch.float32, device=x.device)
        for t, tap in enumerate((s[n, :, 0], s[n, :, 1], s[n, :, 2], xv)):
            if fp32_products:
                acc += tap.float() * w[:, t].float()
            else:
                acc += (tap * w[:, t]).float()
        outs[n] = acc / (1 + torch.exp(-acc))
        s[n] = torch.stack((s[n, :, 1], s[n, :, 2], xv), dim=1)
    return outs, s


def run(
    dtype, num_tokens=8, dim=128, hidden=64, num_heads=2, num_householder=1, seed=0
):
    dev = "cuda"
    torch.manual_seed(seed)
    num_rows = num_heads * (1 + num_householder)
    x0 = (torch.randn(num_tokens, dim, device=dev) * 0.5).to(dtype)
    cs0 = (torch.randn(num_tokens, dim, 3, device=dev) * 0.5).to(dtype)
    w = (torch.randn(dim, 4, device=dev) * 0.2).to(dtype)
    hs = torch.randn(num_tokens, hidden, device=dev).to(dtype)
    dbw = torch.randn(num_rows, hidden, device=dev).to(dtype)
    state_indices = torch.arange(num_tokens, dtype=torch.int32, device=dev)

    # --- Part A: real kernels -------------------------------------------
    # null_block_id=-1: inert sentinel (NULL_BLOCK_ID is 0, which would make
    # slot 0 a skipped padding row in both kernels).
    x_ref, cs_ref = x0.clone(), cs0.clone()
    out_ref = causal_conv1d_update(
        x_ref,
        cs_ref,
        w,
        bias=None,
        activation="silu",
        conv_state_indices=state_indices,
        null_block_id=-1,
    )
    x_ours, cs_ours = x0.clone(), cs0.clone()
    gdn_decode_prep(
        x_ours,
        cs_ours,
        w,
        state_indices,
        hs,
        dbw,
        num_heads,
        num_householder,
        -1,
    )
    eq_out = torch.equal(out_ref.float(), x_ours.float())
    eq_state = torch.equal(cs_ref, cs_ours)
    max_out = (out_ref.float() - x_ours.float()).abs().max().item()

    # --- Part B: product-dtype semantics ---------------------------------
    out_nat, _ = emul_step(x0, cs0, w, fp32_products=False)
    out_f32, _ = emul_step(x0, cs0, w, fp32_products=True)
    ref_f = out_ref.float()
    d_nat = (ref_f - out_nat).abs().max().item()
    d_f32 = (ref_f - out_f32).abs().max().item()
    d_nat_f32 = (out_nat - out_f32).abs().max().item()
    bit_nat = torch.equal(ref_f, out_nat)
    bit_f32 = torch.equal(ref_f, out_f32)

    print(f"dtype={dtype} tokens={num_tokens} dim={dim} seed={seed}")
    print(
        f"  A ours==reference bitwise: out={eq_out} state={eq_state} "
        f"(max|diff|={max_out:.3e})"
    )
    print(
        f"  B reference vs native-product emulation: bitwise={bit_nat} "
        f"max|diff|={d_nat:.3e}"
    )
    print(
        f"  B reference vs fp32-product  emulation: bitwise={bit_f32} "
        f"max|diff|={d_f32:.3e}"
    )
    print(f"  B native vs fp32 products mutual max|diff|={d_nat_f32:.3e}")
    # Verdict criteria: (A) our kernel is bitwise-identical to the reference,
    # (B) the reference sits closer to the native-product emulation than to
    # the fp32-product one (torch emulation cannot reproduce triton's fp32
    # accumulation bitwise, so B is a distance comparison, not equality).
    return eq_out and eq_state and d_nat <= d_f32


if __name__ == "__main__":
    ok = True
    for dtype in (torch.float16, torch.bfloat16):
        for seed in (0, 1):
            ok &= run(dtype, seed=seed)
        ok &= run(dtype, num_tokens=3, dim=32, hidden=16, seed=2)  # mask paths
    print(
        "ADJUDICATION:",
        "PASS — ours is bitwise-identical to the FLA "
        "reference; the reference implements native-dtype products, so "
        "dodoid's fp32-cast products diverge from it"
        if ok
        else "FAIL — inspect above",
    )
