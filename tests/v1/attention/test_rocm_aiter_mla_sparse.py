# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm._aiter_ops import is_aiter_found_and_supported
from vllm.platforms import current_platform

requires_aiter = pytest.mark.skipif(
    not current_platform.is_rocm() or not is_aiter_found_and_supported(),
    reason="ROCm AITER sparse indexer test requires ROCm with AITER.",
)

from vllm._aiter_ops import rocm_aiter_ops
from vllm.v1.attention.ops import rocm_aiter_mla_sparse as sparse_mod


@requires_aiter
def test_rocm_fp8_mqa_logits_disables_clean_logits(monkeypatch):
    captured = {}
    expected = torch.empty((1, 1))

    def fake_fp8_mqa_logits(*args, clean_logits):
        captured["clean_logits"] = clean_logits
        return expected

    monkeypatch.setattr(sparse_mod, "_ON_GFX942", False)
    monkeypatch.setattr(sparse_mod, "get_cdna_version", lambda: 0)
    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: True)
    monkeypatch.setattr(
        sparse_mod,
        "mqa_logits_module",
        lambda: SimpleNamespace(fp8_mqa_logits=fake_fp8_mqa_logits),
    )

    q = torch.empty((1, 1, 1))
    k_fp8 = torch.empty((1, 1))
    scale = torch.empty((1,))
    weights = torch.empty((1, 1))
    cu_seqlen_ks = torch.zeros((1,), dtype=torch.int32)
    cu_seqlen_ke = torch.ones((1,), dtype=torch.int32)

    result = sparse_mod.rocm_fp8_mqa_logits(
        q,
        (k_fp8, scale),
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
    )

    assert result is expected
    assert captured["clean_logits"] is False


def _monolithic_mqa_logits(q, k, scale, weights, cu_seqlen_ks, cu_seqlen_ke):
    """The pre-slicing fp8_mqa_logits_torch computation, kept as reference."""
    seq_len_kv = k.shape[0]
    device = q.device
    mask = (
        torch.arange(seq_len_kv, device=device)[None, :] >= cu_seqlen_ks[:, None]
    ) & (torch.arange(seq_len_kv, device=device)[None, :] < cu_seqlen_ke[:, None])
    score = torch.einsum("mhd,nd->hmn", q, k).float() * scale.reshape(-1)
    logits = (score.relu() * weights.unsqueeze(-1).transpose(0, 1)).sum(dim=0)
    return logits.masked_fill(~mask, float("-inf"))


def _mqa_logits_inputs(M, H, D, N, device):
    g = torch.Generator(device=device).manual_seed(0)
    q = (torch.randn(M, H, D, generator=g, device=device) * 0.15).to(
        torch.float8_e4m3fn
    )
    k = (torch.randn(N, D, generator=g, device=device) * 0.15).to(
        torch.float8_e4m3fn
    )
    scale = torch.rand(N, generator=g, device=device) + 0.5
    weights = torch.randn(M, H, generator=g, device=device)
    cu_s = torch.zeros(M, dtype=torch.int32, device=device)
    cu_e = (
        torch.arange(M, device=device) * (N // M) + N // M
    ).to(torch.int32).clamp(max=N)
    return q, k, scale, weights, cu_s, cu_e


@pytest.mark.skipif(not current_platform.is_rocm(), reason="only test for rocm")
def test_fp8_mqa_logits_torch_small_shape_unchanged():
    """Shapes under the logits budget must stay bitwise on the monolithic path."""
    device = "cuda"
    M, H, D, N = 8, 4, 128, 4096
    q, k, scale, weights, cu_s, cu_e = _mqa_logits_inputs(M, H, D, N, device)
    out = sparse_mod.fp8_mqa_logits_torch(q, (k, scale), weights, cu_s, cu_e)
    ref = _monolithic_mqa_logits(
        q.to(torch.bfloat16), k.to(torch.bfloat16), scale, weights, cu_s, cu_e
    )
    assert torch.equal(out, ref)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="only test for rocm")
def test_fp8_mqa_logits_torch_large_shape_bounded_memory():
    """Above the logits budget the public op must match the monolithic math
    (bitwise at this shape) and keep peak allocations near the [M, N] output;
    the monolithic form allocates two [H, M, N] fp32 temporaries — H× the
    budgeted output — which OOMed at 256k context under concurrent prefills.
    """
    device = "cuda"
    M, H, D, N = 256, 4, 128, 1 << 17
    q, k, scale, weights, cu_s, cu_e = _mqa_logits_inputs(M, H, D, N, device)

    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = sparse_mod.fp8_mqa_logits_torch(q, (k, scale), weights, cu_s, cu_e)
    peak = torch.cuda.max_memory_allocated() - base

    ref = _monolithic_mqa_logits(
        q.to(torch.bfloat16), k.to(torch.bfloat16), scale, weights, cu_s, cu_e
    )
    assert torch.equal(out, ref)
    topk = min(2048, N)
    assert torch.equal(
        out.topk(topk, dim=1).indices.sort(dim=1).values,
        ref.topk(topk, dim=1).indices.sort(dim=1).values,
    )
    output_bytes = out.numel() * torch.float32.itemsize
    assert peak <= output_bytes + 256 * 1024 * 1024, (
        f"peak {peak / 2**20:.0f} MiB exceeds output "
        f"{output_bytes / 2**20:.0f} MiB + 256 MiB slack"
    )
