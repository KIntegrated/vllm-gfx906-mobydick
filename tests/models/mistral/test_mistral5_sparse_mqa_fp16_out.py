# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""The sparse-MQA launcher must write the caller's ``out`` in place.

On gfx906 the kernel runs bf16 (the fp8 dequant restype is bf16) while the model is
fp16, so ``_run_sparse_mqa`` converts its inputs. ``out``, however, belongs to the
caller: converting it to bf16 replaces the caller's buffer with a copy the caller
never sees, so the attention output is left unwritten and reads back as whatever the
allocator last held -- garbage tokens plus a few NaN. The split stores carry fp32
values and cast on store, so an fp16 ``out`` can be written directly.
"""

import pytest
import torch

from vllm.models.mistral.mistral5.amd.sparse_mqa_triton import (
    FP8_ROW_BYTES,
    HEAD_SIZE,
    triton_sparse_mqa_fp8_fwd,
)

SENTINEL = 12345.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fp16_out_is_written_in_place():
    torch.manual_seed(0)
    tokens, heads, topk, nrows = 2, 4, 256, 64

    q = torch.randn(tokens, heads, HEAD_SIZE, dtype=torch.float16, device="cuda") * 0.1
    kv = torch.zeros(nrows, 1, FP8_ROW_BYTES, dtype=torch.uint8, device="cuda")
    kv[:, 0, :HEAD_SIZE] = 0x38  # small positive e4m3 values
    kv[:, 0, 2 * HEAD_SIZE : 2 * HEAD_SIZE + 16] = (
        torch.ones(4, dtype=torch.float32, device="cuda")
        .view(torch.uint8)
        .repeat(nrows, 1)
    )
    idx = torch.randint(0, nrows, (tokens, 1, topk), dtype=torch.int32, device="cuda")
    lengths = torch.tensor([3, 5], dtype=torch.int32, device="cuda")

    out = torch.full(
        (tokens, heads, HEAD_SIZE), SENTINEL, dtype=torch.float16, device="cuda"
    )
    ret, _, _ = triton_sparse_mqa_fp8_fwd(q, kv, idx, 0.1, None, lengths, out=out)

    assert not torch.equal(out, torch.full_like(out, SENTINEL)), "out was never written"
    assert ret.data_ptr() == out.data_ptr(), (
        "returned a copy instead of the caller's buffer"
    )
    assert not torch.isnan(out).any()
