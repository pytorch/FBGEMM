# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import sys

import pytest
import torch
from simplicial.ops.pytorch import two_simplicial_attention as tsa
from simplicial.ops.triton.bwd import bwd_pre_triton, triton_bwd


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("seq_len", [16, 45])
@pytest.mark.parametrize("head_dim", [16, 24])
@pytest.mark.parametrize("strided_dO", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bwd_pre_triton_indexing_and_masking(bs, seq_len, head_dim, strided_dO, dtype):
    torch.manual_seed(7)
    num_heads = 4
    device = torch.accelerator.current_accelerator()
    assert device is not None
    o = torch.randn((bs, seq_len, num_heads, head_dim), dtype=dtype, device=device)
    if strided_dO:
        dO_buf = torch.randn(
            (bs, seq_len, num_heads, head_dim * 2), dtype=dtype, device=device
        )
        dO = dO_buf[..., ::2]
        assert dO.stride(-1) == 2 and o.stride(-1) == 1
    else:
        dO = torch.randn_like(o)

    actual = bwd_pre_triton(o, dO)
    expected = (o.float() * dO.float()).sum(dim=-1).transpose(1, 2).to(dtype)

    atol = 1e-4 if dtype == torch.float32 else 1e-1
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def test_simplicial_attention_function_backward_argument_order(monkeypatch):
    """Ensure SimplicialAttentionFunction.backward forwards args matching triton_bwd."""
    captured = {}

    def fake_fwd(q, k1, k2, v1, v2, w1, w2):
        out = q.clone()
        lse = torch.zeros((q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32)
        return out, lse

    def fake_bwd(*args, **kwargs):
        bound = inspect.signature(triton_bwd).bind(*args, **kwargs)
        captured.update(bound.arguments)
        return tuple(torch.zeros_like(t) for t in args[:5])

    monkeypatch.setattr(tsa, "triton_fwd", fake_fwd)
    monkeypatch.setattr(tsa, "triton_bwd", fake_bwd)

    q = torch.randn(2, 8, 4, 16, requires_grad=True)
    k1 = torch.randn_like(q, requires_grad=True)
    k2 = torch.randn_like(q, requires_grad=True)
    v1 = torch.randn_like(q, requires_grad=True)
    v2 = torch.randn_like(q, requires_grad=True)
    w1, w2 = 64, 32

    out = tsa.SimplicialAttentionFunction.apply(q, k1, k2, v1, v2, w1, w2)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    assert captured["w1"] == w1
    assert captured["w2"] == w2
    assert torch.equal(captured["o"], out.detach())
    assert torch.equal(captured["dO"], grad_out)
    assert captured["m"].shape == (2, 4, 8)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
