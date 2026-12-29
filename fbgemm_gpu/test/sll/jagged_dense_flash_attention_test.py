# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import unittest

import fbgemm_gpu.sll  # noqa F401
import hypothesis.strategies as st
import torch
from hypothesis import given, settings

from .common import clone_tensor, open_source

if open_source:
    # pyre-ignore[21]
    from test_utils import gpu_unavailable
else:
    from fbgemm_gpu.test.test_utils import gpu_unavailable


class JaggedDenseFlashAttentionTest(unittest.TestCase):
    # pyre-fixme[56]: Pyre was not able to infer the type of argument
    @given(
        B=st.integers(1, 10),
        D=st.sampled_from([16, 32, 64]),
        T=st.integers(1, 30),
        max_L=st.integers(1, 100),
        allow_tf32=st.booleans(),
        device_type=st.sampled_from(["cpu", "cuda"]),
    )
    # pyrefly: ignore [bad-argument-type]
    @unittest.skipIf(*gpu_unavailable)
    @settings(deadline=None)
    def test_jagged_dense_flash_attention(
        self,
        B: int,
        D: int,
        T: int,
        max_L: int,
        allow_tf32: bool,
        device_type: str,
    ) -> None:
        device = torch.device(device_type)

        lengths = torch.randint(1, max_L + 1, (B,), device=device)
        offsets = torch.cat(
            [torch.tensor([0], device=device, dtype=torch.int), lengths.cumsum(dim=0)],
            dim=0,
        )

        q = torch.rand(
            size=(int(lengths.sum().item()), D),
            requires_grad=True,
            device=device,
        )

        v = torch.rand(
            size=(int(lengths.sum().item()), D),
            requires_grad=True,
            device=device,
        )

        k = torch.rand(
            size=(B, D, T),
            requires_grad=True,
            device=device,
        )

        attn_bias = torch.rand(size=(B, max_L, T), requires_grad=True, device=device)

        def ref_attention(
            do: torch.Tensor,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            offsets: torch.Tensor,
            attn_bias: torch.Tensor,
            B: int,
            D: int,
            T: int,
            max_L: int,
            allow_tf32: bool,
        ) -> torch.Tensor:
            # [sum_B, D] * [B, D, T] = [sum_B, T]
            qk = torch.ops.fbgemm.sll_jagged_dense_bmm(
                q,
                k.to(q.dtype),
                offsets,
                max_L,
                allow_tf32=allow_tf32,
                use_fbgemm_kernel=False,
            )

            softmax_input = torch.ops.fbgemm.sll_jagged_dense_elementwise_add(
                qk,
                offsets,
                attn_bias,
                max_L,
                use_fbgemm_kernel=False,
            )

            P = torch.ops.fbgemm.sll_jagged_softmax(
                softmax_input,
                offsets,
                max_L,
                use_fbgemm_kernel=False,
            )  # [sum_B, T]

            # [sum_B, T] * [sum_B, D] = [B, T, D]
            attn_out = torch.ops.fbgemm.sll_jagged_jagged_bmm(
                P,
                v.to(P.dtype),
                offsets,
                max_L,
                allow_tf32=allow_tf32,
                use_fbgemm_kernel=False,
            )

            attn_out.backward(do)
            return attn_out

        # Backward pass
        dout = torch.rand((B, T, D), dtype=q.dtype, device=q.device) * 0.01

        ref = ref_attention(
            dout, q, k, v, offsets, attn_bias, B, D, T, max_L, allow_tf32
        )

        q_clone = clone_tensor(q)
        k_clone = clone_tensor(k)
        v_clone = clone_tensor(v)
        attn_bias_clone = clone_tensor(attn_bias)

        test = torch.ops.fbgemm.sll_jagged_dense_flash_attention(
            q_clone,
            k_clone,
            v_clone,
            attn_bias_clone,
            offsets,
            max_L,
            allow_tf32=allow_tf32,
        )

        if allow_tf32:
            assert torch.allclose(ref, test, atol=1e-3, rtol=1e-3)
        else:
            assert torch.allclose(ref, test, atol=1e-5, rtol=1e-3)

        test.backward(dout)

        assert v.grad is not None
        assert v_clone.grad is not None
        if allow_tf32:
            assert torch.allclose(v.grad, v_clone.grad, atol=1e-3, rtol=1e-3)
        else:
            assert torch.allclose(v.grad, v_clone.grad, atol=1e-5, rtol=1e-3)

        assert attn_bias.grad is not None
        assert attn_bias_clone.grad is not None
        if allow_tf32:
            assert torch.allclose(
                attn_bias.grad, attn_bias_clone.grad, atol=1e-3, rtol=1e-3
            )
        else:
            assert torch.allclose(
                attn_bias.grad, attn_bias_clone.grad, atol=1e-5, rtol=1e-3
            )

        assert q.grad is not None
        assert q_clone.grad is not None
        if allow_tf32:
            assert torch.allclose(q.grad, q_clone.grad, atol=1e-2, rtol=1e-2)
        else:
            assert torch.allclose(q.grad, q_clone.grad, atol=1e-5, rtol=1e-3)

        assert k.grad is not None
        assert k_clone.grad is not None
        if allow_tf32:
            assert torch.allclose(k.grad, k_clone.grad, atol=1e-2, rtol=1e-2)
        else:
            assert torch.allclose(k.grad, k_clone.grad, atol=1e-5, rtol=1e-3)

    # pyrefly: ignore [bad-argument-type]
    @unittest.skipIf(*gpu_unavailable)
    def test_jagged_dense_flash_attention_negative_scores_unaligned_length(
        self,
    ) -> None:
        device = torch.device("cuda")
        torch.manual_seed(0)

        cases = [
            ([17], 16, 16, 0.0),
            ([0, 17, 32, 49], 35, 16, 0.5),
        ]
        for lengths_list, T, D, bias_noise in cases:
            max_L = max(lengths_list)
            B = len(lengths_list)
            lengths = torch.tensor(lengths_list, device=device, dtype=torch.int32)
            offsets = torch.cat(
                [
                    torch.tensor([0], device=device, dtype=torch.int32),
                    lengths.cumsum(dim=0),
                ],
                dim=0,
            )
            total_L = int(lengths.sum().item())
            for allow_tf32 in (False, True):
                q_base = torch.full((total_L, D), 0.5, device=device, dtype=torch.float32)
                k_base = torch.full((B, D, T), 0.5, device=device, dtype=torch.float32)
                v_base = torch.full((total_L, D), 2.5, device=device, dtype=torch.float32)
                ab_base = torch.full(
                    (B, max_L, T), -120.0, device=device, dtype=torch.float32
                )
                if bias_noise > 0.0:
                    ab_base = ab_base + bias_noise * torch.randn_like(ab_base)
                dout = torch.randn((B, T, D), device=device, dtype=torch.float32) * 0.1

                q_ref = q_base.clone().requires_grad_(True)
                k_ref = k_base.clone().requires_grad_(True)
                v_ref = v_base.clone().requires_grad_(True)
                ab_ref = ab_base.clone().requires_grad_(True)
                out_chunks = []
                for b, length in enumerate(lengths_list):
                    if length == 0:
                        out_chunks.append(
                            torch.zeros((T, D), device=device, dtype=torch.float32)
                        )
                        continue
                    s, e = int(offsets[b].item()), int(offsets[b + 1].item())
                    scores = q_ref[s:e] @ k_ref[b] + ab_ref[b, :length, :]
                    probs = torch.softmax(scores, dim=0)
                    out_chunks.append(probs.T @ v_ref[s:e])
                ref_out = torch.stack(out_chunks, dim=0)
                ref_out.backward(dout)

                q_test = q_base.clone().requires_grad_(True)
                k_test = k_base.clone().requires_grad_(True)
                v_test = v_base.clone().requires_grad_(True)
                ab_test = ab_base.clone().requires_grad_(True)
                test_out = torch.ops.fbgemm.sll_jagged_dense_flash_attention(
                    q_test,
                    k_test,
                    v_test,
                    ab_test,
                    offsets,
                    max_L,
                    allow_tf32=allow_tf32,
                )
                test_out.backward(dout)

                atol, rtol = (1e-2, 1e-2) if allow_tf32 else (1e-5, 1e-3)
                assert torch.isfinite(test_out).all()
                assert torch.allclose(ref_out, test_out, atol=atol, rtol=rtol)
                for ref_t, test_t in (
                    (q_ref, q_test),
                    (k_ref, k_test),
                    (v_ref, v_test),
                    (ab_ref, ab_test),
                ):
                    assert ref_t.grad is not None and test_t.grad is not None
                    assert torch.isfinite(test_t.grad).all()
                    assert torch.allclose(ref_t.grad, test_t.grad, atol=atol, rtol=rtol)
