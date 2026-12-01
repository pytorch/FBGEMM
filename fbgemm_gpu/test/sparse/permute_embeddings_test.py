#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

# pyre-ignore-all-errors[56]

import random
import unittest
from collections.abc import Callable
from typing import Any

import hypothesis.strategies as st
import torch
from hypothesis import given, settings, Verbosity

from .common import extend_test_class, open_source, permute_indices_ref_

if open_source:
    # pyre-ignore[21]
    from test_utils import gpu_available, gpu_unavailable, on_oss_clang
else:
    import fbgemm_gpu.sparse_ops  # noqa: F401, E402
    from fbgemm_gpu.test.test_utils import gpu_available, gpu_unavailable, on_oss_clang


class PermuteEmbeddingsTest(unittest.TestCase):
    @staticmethod
    def permute_embeddings_(
        permute_fn: Callable[..., tuple[torch.Tensor, ...]],
        *args: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if permute_fn == torch.ops.fbgemm.permute_2D_sparse_data:
            permuted_lengths, permuted_embeddings, _ = permute_fn(*args, None)
            return permuted_lengths, permuted_embeddings
        else:
            return permute_fn(*args)

    def _run_permute_embeddings(
        self,
        B: int,
        T: int,
        L: int,
        long_index: bool,
        permute_fn: Callable[..., tuple[torch.Tensor, ...]],
    ) -> None:
        index_dtype = torch.int64 if long_index else torch.int32
        lengths = torch.randint(low=1, high=L, size=(T, B)).type(index_dtype)
        # pyre-fixme[6]: For 1st param expected `list[int] | Size |
        #  tuple[int, ...]` but got `bool | float | int`.
        embeddings = torch.rand(lengths.sum().item()).float()
        permute_list = list(range(T))
        random.shuffle(permute_list)
        permute = torch.IntTensor(permute_list)

        permuted_lengths_cpu, permuted_embeddings_cpu = self.permute_embeddings_(
            permute_fn, permute, lengths, embeddings
        )
        (
            permuted_lengths_ref,
            permuted_embeddings_ref,
            _,
            # pyre-fixme[6]: For 4th param expected `LongTensor` but got `Tensor`.
        ) = permute_indices_ref_(lengths, embeddings, None, permute.long())
        torch.testing.assert_close(permuted_embeddings_cpu, permuted_embeddings_ref)
        torch.testing.assert_close(permuted_lengths_cpu, permuted_lengths_ref)

        if gpu_available:
            permuted_lengths_gpu, permuted_embeddings_gpu = self.permute_embeddings_(
                permute_fn,
                permute.cuda(),
                lengths.cuda(),
                embeddings.cuda(),
            )
            torch.testing.assert_close(
                permuted_embeddings_gpu.cpu(), permuted_embeddings_cpu
            )
            torch.testing.assert_close(permuted_lengths_gpu.cpu(), permuted_lengths_cpu)

    # NOTE: test_permute_embeddings was previously a single test that drew
    # permute_fn via st.sampled_from(...). Because the generated opcheck variants
    # (e.g. test_faketensor__*) are keyed per-op in failures_dict.json, a draw
    # that never exercised the xfail'd op (permute_sequence_embeddings) made the
    # opcheck pass vacuously -> XPASS -> strict-xfail failure (draw-dependent
    # flakiness). Split per-op so each generated variant deterministically
    # exercises a single op. T191384137
    @unittest.skipIf(*on_oss_clang)
    @given(
        B=st.integers(min_value=0, max_value=20),
        T=st.integers(min_value=0, max_value=20),
        L=st.integers(min_value=2, max_value=20),
        long_index=st.booleans(),
        # st.just keeps a single, deterministic op (the point of the split) while
        # routing it through the Callable-typed param so pyre accepts the op.
        permute_fn=st.just(torch.ops.fbgemm.permute_2D_sparse_data),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=10, deadline=None)
    def test_permute_embeddings_2d(
        self,
        B: int,
        T: int,
        L: int,
        long_index: bool,
        permute_fn: Callable[..., tuple[torch.Tensor, ...]],
    ) -> None:
        self._run_permute_embeddings(B, T, L, long_index, permute_fn)

    @unittest.skipIf(*on_oss_clang)
    @given(
        B=st.integers(min_value=0, max_value=20),
        T=st.integers(min_value=0, max_value=20),
        L=st.integers(min_value=2, max_value=20),
        long_index=st.booleans(),
        # st.just keeps a single, deterministic op (the point of the split) while
        # routing it through the Callable-typed param so pyre accepts the op.
        permute_fn=st.just(torch.ops.fbgemm.permute_sequence_embeddings),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=10, deadline=None)
    def test_permute_embeddings_seq(
        self,
        B: int,
        T: int,
        L: int,
        long_index: bool,
        permute_fn: Callable[..., tuple[torch.Tensor, ...]],
    ) -> None:
        self._run_permute_embeddings(B, T, L, long_index, permute_fn)

    @unittest.skipIf(*on_oss_clang)
    @unittest.skipIf(*gpu_unavailable)
    @given(permute_fn=st.just(torch.ops.fbgemm.permute_sequence_embeddings))
    @settings(max_examples=1, deadline=None)
    def test_permute_embeddings_seq_gpu(
        self, permute_fn: Callable[..., tuple[torch.Tensor, ...]]
    ) -> None:
        for long_index in (False, True):
            self._run_permute_embeddings(2, 3, 4, long_index, permute_fn)

    @given(
        weights_dtype=st.sampled_from([torch.float, torch.double, torch.half]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=10, deadline=None)
    def test_permute_2D_sparse_data_weights_dtype(
        self, weights_dtype: torch.dtype
    ) -> None:
        """Test permute_2D_sparse_data with different weights dtypes (float, double, half)."""
        B, T, L = 10, 5, 8
        lengths = torch.randint(low=1, high=L, size=(T, B), dtype=torch.int32)
        embeddings = torch.rand(int(lengths.sum().item())).float()
        permute = torch.randperm(T, dtype=torch.int32)
        weights = torch.rand(int(lengths.sum().item()), dtype=weights_dtype)

        (
            permuted_lengths_ref,
            permuted_embeddings_ref,
            permuted_weights_ref,
            # pyre-fixme[6]: For 4th param expected `LongTensor` but got `Tensor`.
        ) = permute_indices_ref_(lengths, embeddings, weights, permute.long())

        # Test on CPU
        permuted_lengths_cpu, permuted_embeddings_cpu, permuted_weights_cpu = (
            torch.ops.fbgemm.permute_2D_sparse_data(
                permute, lengths, embeddings, weights
            )
        )
        torch.testing.assert_close(permuted_embeddings_cpu, permuted_embeddings_ref)
        torch.testing.assert_close(permuted_lengths_cpu, permuted_lengths_ref)
        torch.testing.assert_close(permuted_weights_cpu, permuted_weights_ref)

        # Test on GPU if available
        if gpu_available:
            permuted_lengths_gpu, permuted_embeddings_gpu, permuted_weights_gpu = (
                torch.ops.fbgemm.permute_2D_sparse_data(
                    permute.cuda(),
                    lengths.cuda(),
                    embeddings.cuda(),
                    weights.cuda(),
                )
            )

            torch.testing.assert_close(
                permuted_embeddings_gpu.cpu(), permuted_embeddings_cpu
            )
            torch.testing.assert_close(permuted_lengths_gpu.cpu(), permuted_lengths_cpu)
            torch.testing.assert_close(permuted_weights_gpu.cpu(), permuted_weights_cpu)


extend_test_class(PermuteEmbeddingsTest)

if __name__ == "__main__":
    unittest.main()
