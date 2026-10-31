"""Kernel gate for multimodal-prefix (PrefixLM) spans in the gfx906 custom FA.

Compares forward_paged_direct against an eager torch reference whose mask is the
upstream vLLM rule:  (causal AND window) OR (query,key both inside an mm span
AND window when clamped).  Also asserts the no-span path is unchanged.
"""
import math

import torch

from vllm.gfx906_fa import gfx906_fa_paged as fpp
from vllm import _gfx906_fa_C as fa

BLOCK = 16
DEV = "cuda"


def ref_attn(q, K, V, scale, q_abs, window, spans, clamp):
    """q [Sq, Hq, D] fp32, K/V [L, Hkv, D], spans list of (s, e) inclusive."""
    Hq, Hkv = q.shape[1], K.shape[1]
    L = K.shape[0]
    gqa = Hq // Hkv
    Kf, Vf = K.float(), V.float()
    out = torch.zeros_like(q)
    for i in range(q.shape[0]):
        row = int(q_abs[0]) + i
        kk = Kf[: L].clone()
        vv = Vf[: L]
        ks = torch.arange(L, device=DEV)
        causal = ks <= row
        if window > 0:
            causal = causal & ((row - ks) < window)
        allowed = causal.clone()
        for s, e in spans:
            in_span = (ks >= s) & (ks <= e)
            allowed_q = s <= row <= e
            if clamp and window > 0:
                in_span = in_span & ((row - ks) < window)
            allowed = allowed | (allowed_q & in_span)
        qi = q[i].float().view(Hq, 1, -1)
        kf = kk.repeat_interleave(gqa, dim=1).transpose(0, 1).unsqueeze(0)
        vf = vv.repeat_interleave(gqa, dim=1).transpose(0, 1).unsqueeze(0)
        scores = (qi @ kf.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~allowed.view(1, 1, -1), float("-inf"))
        p = torch.softmax(scores, dim=-1)
        out[i] = (p @ vf).view(Hq, -1)
    return out


def build_cache(L, hkv, d):
    n_blocks = L // BLOCK
    kc = torch.zeros(n_blocks, BLOCK, hkv, (d // 32) * 34, dtype=torch.uint8, device=DEV)
    kv = torch.zeros(n_blocks, 2, BLOCK, hkv, d, dtype=torch.float16, device=DEV)
    K = torch.randn(L, hkv, d, device=DEV, dtype=torch.float16) * 0.5
    V = torch.randn(L, hkv, d, device=DEV, dtype=torch.float16) * 0.5
    slot = torch.arange(L, dtype=torch.int64, device=DEV)
    fa.reshape_and_cache_q8(K, slot, kc)
    staging = torch.zeros_like(kv[:, 1])
    staging.view(-1, hkv, d)[:L].copy_(V)
    kv[:, 1].copy_(staging)
    vc = kv.unbind(1)[1]
    bt = torch.arange(n_blocks, dtype=torch.int32, device=DEV).view(1, n_blocks)
    sl = torch.tensor([L], dtype=torch.int32, device=DEV)
    return kc, vc, bt, sl, K, V


def run_case(d, hq, hkv, L, Sq, spans, window, clamp, mm_tensor, label):
    torch.manual_seed(7)
    kc, vc, bt, sl, K, V = build_cache(L, hkv, d)
    scale = 1.0 / math.sqrt(d)
    q_abs_val = L - Sq
    q = torch.randn(1, hq, Sq, d, device=DEV, dtype=torch.float32) * 0.5
    q_abs = torch.tensor([q_abs_val], dtype=torch.int32, device=DEV)
    out = fa.forward_paged_direct(
        q, kc, vc, bt, sl, scale, None, q_abs, window, None, mm_tensor,
        1 if clamp else 0,
    )[0]                       # [Sq, Hq, D]
    ref = ref_attn(q[0].transpose(0, 1).contiguous(), K, V, scale, q_abs,
                   window, spans, clamp)
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    print(f"{label:52s} rel_err={rel:.2e}")
    assert rel < 5e-2, (label, rel)
    return rel


def main():
    d, hq, hkv, L, Sq = 128, 4, 2, 64, 16
    # span covering the second half of the prefill rows and their neighbours:
    # rows at absolute 52..63 see keys up to the span end (59) bidirectionally.
    spans = [(40, 59)]
    mm = torch.tensor([[[40, 59]]], dtype=torch.int32, device=DEV)

    # 1. causal-only control (no spans, no tensor): must stay exact
    run_case(d, hq, hkv, L, Sq, [], 0, False, None, "causal only (no mm tensor)")

    # 2. spans, no clamp: future keys inside the span become visible
    r_mm = run_case(d, hq, hkv, L, Sq, spans, 0, False, mm, "mm span, no clamp")

    # 3. causal-only must differ from (2): proves the span actually changed the mask
    torch.manual_seed(7)
    kc, vc, bt, sl, K, V = build_cache(L, hkv, d)
    scale = 1.0 / math.sqrt(d)
    q = torch.randn(1, hq, Sq, d, device=DEV, dtype=torch.float32) * 0.5
    q_abs = torch.tensor([L - Sq], dtype=torch.int32, device=DEV)
    base = fa.forward_paged_direct(q, kc, vc, bt, sl, scale, None, q_abs, 0, None)
    mm_out = fa.forward_paged_direct(q, kc, vc, bt, sl, scale, None, q_abs, 0, None,
                                     mm, 0)
    delta = ((mm_out - base).norm() / base.norm()).item()
    print(f"{'span vs causal-only output delta':52s} {delta:.2e}")
    assert delta > 1e-2, delta

    # 4. clamped span (gemma-4 sliding layers): window=16, clamp on
    run_case(d, hq, hkv, L, Sq, spans, 16, True, mm, "mm span, window=16, clamp=1")

    print("GATE PASS: multimodal-prefix spans match the torch reference")


if __name__ == "__main__":
    main()
