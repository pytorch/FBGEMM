#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-ignore-all-errors[56]

import inspect
import io
import os
import random
import subprocess
import sys
import unittest
from itertools import accumulate
from unittest.mock import patch

import fbgemm_gpu.sparse_ops as sparse_ops
import hypothesis.strategies as st
import torch
from hypothesis import given, settings, Verbosity
from torch.package import PackageExporter, PackageImporter

from .common import (
    extend_test_class,
    open_source,
    permute_indices_ref_,
    permute_scripted,
)

if open_source:
    # pyre-ignore[21]
    from test_utils import (
        gpu_available,
        gpu_memory_lt_gb,
        gpu_unavailable,
        on_oss_clang,
        optests,
    )
else:
    from fbgemm_gpu.test.test_utils import (
        gpu_available,
        gpu_memory_lt_gb,
        gpu_unavailable,
        on_oss_clang,
        optests,
    )


def _check_permute_1D_beyond_int32() -> None:
    """
    Lengths [1, n, n] permuted to [n, n, 1] with int64 lengths: 2n + 1 =
    2**31 + 3 elements, and the last output row starts at 2n, past int32. Each
    segment still fits int32, as the kernels require. The total is inferred and
    then supplied, as torchrec's sequence all-to-all does. Run by
    test_permute_1D_sparse_data_int64_offsets_beyond_int32 in a fresh process.
    """
    n = (1 << 30) + 1
    device = torch.device(torch.accelerator.current_accelerator() or "cuda")
    permute = torch.tensor([1, 2, 0], dtype=torch.int32, device=device)
    lengths = torch.tensor([1, n, n], dtype=torch.int64, device=device)
    # All distinct, and all fit int32.
    indices = torch.arange(-n, n + 1, dtype=torch.int32, device=device)
    for permuted_lengths_sum in (None, indices.numel()):
        case = f"permuted_lengths_sum={permuted_lengths_sum}"
        (
            permuted_lengths,
            permuted_indices,
            permuted_weights,
        ) = torch.ops.fbgemm.permute_1D_sparse_data(
            permute, lengths, indices, None, permuted_lengths_sum
        )
        assert permuted_lengths.tolist() == [n, n, 1], case
        assert permuted_indices.numel() == 2 * n + 1, case
        assert torch.equal(permuted_indices[:n], indices[1 : n + 1]), case
        assert torch.equal(permuted_indices[n : 2 * n], indices[n + 1 :]), case
        assert torch.equal(permuted_indices[2 * n :], indices[:1]), case
        assert permuted_weights is None, case
        del permuted_indices
    print("permute_1D beyond int32: 2 cases passed", flush=True)


class PermuteIndicesTest(unittest.TestCase):
    @optests.dontGenerateOpCheckTests("Package import registration contract")
    def test_torch_package_preserves_functionalization_registration(self) -> None:
        self._check_packaged_registration(is_wheel=open_source)

    @optests.dontGenerateOpCheckTests("Package import registration contract")
    def test_torch_package_wheel_reuses_loaded_ops(self) -> None:
        with patch.object(
            torch.ops,
            "load_library",
            side_effect=AssertionError("Unexpected native load"),
        ):
            self._check_packaged_registration(is_wheel=True)

    def _check_packaged_registration(self, *, is_wheel: bool) -> None:
        op = torch.ops.fbgemm.permute_2D_sparse_preallocated_out.default
        functionalize = op.py_kernels[torch._C.DispatchKey.Functionalize]
        package = io.BytesIO()
        with PackageExporter(package) as exporter:
            exporter.extern("**")
            # sparse_ops checks for the presence of the wheel marker on import.
            init = "open_source = True" if is_wheel else ""
            exporter.save_source_string("fbgemm_gpu", init, is_package=True)
            exporter.save_source_string(
                "fbgemm_gpu.sparse_ops", inspect.getsource(sparse_ops)
            )
        for _ in range(2):
            package.seek(0)
            imported = PackageImporter(package).import_module("fbgemm_gpu.sparse_ops")
            self.assertIsNot(imported, sparse_ops)
            self.assertIs(
                op.py_kernels[torch._C.DispatchKey.Functionalize], functionalize
            )
            self.assertTrue(
                torch._C._dispatch_has_kernel_for_dispatch_key(
                    "fbgemm::permute_2D_sparse_preallocated_out", "Functionalize"
                )
            )

    @unittest.skipIf(*gpu_unavailable)
    @optests.dontGenerateOpCheckTests(
        "Direct functionalization API and buffer mutation contract"
    )
    def test_preallocated_direct_functionalization_partial_buffers(self) -> None:
        device = torch.accelerator.current_accelerator()
        permute = torch.tensor([1, 0], dtype=torch.int32, device=device)
        lengths = torch.tensor([[1], [2]], dtype=torch.int64, device=device)
        values = torch.tensor([101, 202, 203], dtype=torch.int64, device=device)
        weights = torch.tensor([1.0, 2.0, 3.0], device=device)
        lengths_out = torch.empty_like(lengths)
        weights_out = torch.empty_like(weights)

        def apply(
            lengths_buffer: torch.Tensor, weights_buffer: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            return torch.ops.fbgemm.permute_2D_sparse_preallocated_out(
                permute,
                lengths,
                values,
                weights,
                3,
                lengths_buffer,
                None,
                weights_buffer,
            )

        actual = torch.func.functionalize(apply)(lengths_out, weights_out)
        expected_lengths = torch.tensor([[2], [1]], dtype=lengths.dtype, device=device)
        expected_values = torch.tensor(
            [202, 203, 101], dtype=values.dtype, device=device
        )
        expected_weights = torch.tensor([2.0, 3.0, 1.0], device=device)
        torch.testing.assert_close(actual[0], expected_lengths, atol=0, rtol=0)
        torch.testing.assert_close(actual[1], expected_values, atol=0, rtol=0)
        torch.testing.assert_close(actual[2], expected_weights, atol=0, rtol=0)
        torch.testing.assert_close(lengths_out, expected_lengths, atol=0, rtol=0)
        torch.testing.assert_close(weights_out, expected_weights, atol=0, rtol=0)

    @unittest.skipIf(*gpu_unavailable)
    @optests.dontGenerateOpCheckTests(
        "Native preallocated capacity and direct functionalization contract"
    )
    def test_preallocated_functionalization_preserves_spare_capacity(self) -> None:
        device = torch.accelerator.current_accelerator()
        permute = torch.tensor([1, 0], dtype=torch.int32, device=device)
        lengths = torch.tensor([[1], [2]], dtype=torch.int64, device=device)
        values = torch.tensor([101, 202, 203], dtype=torch.int64, device=device)
        weights = torch.tensor([1.0, 2.0, 3.0], device=device)
        expected_values = torch.tensor(
            [202, 203, 101, -101, -101, -101], dtype=values.dtype, device=device
        )
        expected_weights = torch.tensor([2.0, 3.0, 1.0, -7.0, -7.0], device=device)

        def apply(
            indices_buffer: torch.Tensor, weights_buffer: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            return torch.ops.fbgemm.permute_2D_sparse_preallocated_out(
                permute,
                lengths,
                values,
                weights,
                None,
                None,
                indices_buffer,
                weights_buffer,
            )

        for functional in [False, True]:
            indices_out = torch.full((6,), -101, dtype=values.dtype, device=device)
            weights_out = torch.full((5,), -7.0, device=device)
            actual = (
                torch.func.functionalize(apply)(indices_out, weights_out)
                if functional
                else apply(indices_out, weights_out)
            )
            torch.testing.assert_close(actual[1], expected_values, atol=0, rtol=0)
            torch.testing.assert_close(actual[2], expected_weights, atol=0, rtol=0)
            torch.testing.assert_close(indices_out, expected_values, atol=0, rtol=0)
            torch.testing.assert_close(weights_out, expected_weights, atol=0, rtol=0)

    @given(
        B=st.integers(min_value=0, max_value=20),
        T=st.integers(min_value=0, max_value=20),
        L=st.integers(min_value=2, max_value=20),
        long_index=st.booleans(),
        has_weight=st.booleans(),
        is_1D=st.booleans(),
        W=st.integers(min_value=4, max_value=8),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=20, deadline=None)
    def test_permute_indices(
        self,
        B: int,
        T: int,
        L: int,
        long_index: bool,
        has_weight: bool,
        is_1D: bool,
        W: int,
    ) -> None:
        index_dtype = torch.int64 if long_index else torch.int32
        length_splits: list[torch.Tensor] | None = None
        if is_1D:
            if B == 0:
                batch_sizes = [0] * W
            else:
                batch_sizes = [random.randint(a=1, b=B) for i in range(W)]
            length_splits = [
                torch.randint(low=1, high=L, size=(T, batch_sizes[i])).type(index_dtype)
                for i in range(W)
            ]
            lengths = torch.cat(length_splits, dim=1)
        else:
            lengths = torch.randint(low=1, high=L, size=(T, B)).type(index_dtype)
        # pyre-fixme[6]: For 1st param expected `list[int] | Size |
        #  tuple[int, ...]` but got `bool | float | int`.
        weights = torch.rand(lengths.sum().item()).float() if has_weight else None
        indices = torch.randint(
            low=1,
            high=int(1e5),
            # pyre-fixme[6]: Expected `int | tuple[int, ...]` for 3rd
            #  param but got `tuple[float | int]`.
            size=(lengths.sum().item(),),
        ).type(index_dtype)
        if is_1D:
            permute_list = []
            offset_w = [0] + list(
                # pyre-fixme[16]
                accumulate([length_split.numel() for length_split in length_splits])
            )
            for t in range(T):
                for w in range(W):
                    # pyre-fixme[61]: `batch_sizes` is undefined, or not always defined.
                    for b in range(batch_sizes[w]):
                        # pyre-fixme[61]: `batch_sizes` is undefined, or not always
                        #  defined.
                        permute_list.append(offset_w[w] + t * batch_sizes[w] + b)
        else:
            permute_list = list(range(T))
            random.shuffle(permute_list)

        permute = torch.IntTensor(permute_list)

        if is_1D:
            (
                permuted_lengths_cpu,
                permuted_indices_cpu,
                permuted_weights_cpu,
            ) = torch.ops.fbgemm.permute_1D_sparse_data(
                permute, lengths, indices, weights, None
            )
        else:
            (
                permuted_lengths_cpu,
                permuted_indices_cpu,
                permuted_weights_cpu,
            ) = torch.ops.fbgemm.permute_2D_sparse_data(
                permute, lengths, indices, weights, None
            )
        (
            permuted_lengths_ref,
            permuted_indices_ref,
            permuted_weights_ref,
            # pyre-fixme[6]: For 4th param expected `LongTensor` but got `Tensor`.
        ) = permute_indices_ref_(lengths, indices, weights, permute.long(), is_1D)
        torch.testing.assert_close(permuted_indices_cpu, permuted_indices_ref)
        torch.testing.assert_close(permuted_lengths_cpu, permuted_lengths_ref)
        if has_weight:
            torch.testing.assert_close(permuted_weights_cpu, permuted_weights_ref)
        else:
            assert permuted_weights_cpu is None and permuted_weights_ref is None

        if gpu_available:
            weights_cuda = (
                weights.cuda() if (has_weight and weights is not None) else None
            )
            if is_1D:
                (
                    permuted_lengths_gpu,
                    permuted_indices_gpu,
                    permuted_weights_gpu,
                ) = torch.ops.fbgemm.permute_1D_sparse_data(
                    permute.cuda(),
                    lengths.cuda(),
                    indices.cuda(),
                    weights_cuda,
                    None,
                )
            else:
                (
                    permuted_lengths_gpu,
                    permuted_indices_gpu,
                    permuted_weights_gpu,
                ) = torch.ops.fbgemm.permute_2D_sparse_data(
                    permute.cuda(),
                    lengths.cuda(),
                    indices.cuda(),
                    weights_cuda,
                    None,
                )
            torch.testing.assert_close(permuted_indices_gpu.cpu(), permuted_indices_cpu)
            torch.testing.assert_close(permuted_lengths_gpu.cpu(), permuted_lengths_cpu)
            if has_weight:
                torch.testing.assert_close(
                    permuted_weights_gpu.cpu(), permuted_weights_cpu
                )
            else:
                self.assertIsNone(permuted_weights_gpu)

    @given(
        B=st.integers(min_value=2, max_value=20),
        T=st.integers(min_value=2, max_value=20),
        L=st.integers(min_value=2, max_value=20),
        long_index=st.booleans(),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=20, deadline=None)
    @unittest.skipIf(*gpu_unavailable)
    @optests.dontGenerateOpCheckTests(
        "GPU-only test; opcheck variants only skip on CPU samples and add no op coverage (T191384137)"
    )
    def test_permute_indices_non_contiguous(
        self,
        B: int,
        T: int,
        L: int,
        long_index: bool,
    ) -> None:
        index_dtype = torch.int64 if long_index else torch.int32
        lengths = torch.randint(low=1, high=L, size=(T, B)).type(index_dtype)

        indices = torch.randint(
            low=1,
            high=int(1e5),
            # pyre-fixme[6]: Expected `int | tuple[int, ...]` for 3rd
            #  param but got `tuple[float | int]`.
            size=(lengths.sum().item(),),
        ).type(index_dtype)

        permute_list = list(range(T))
        random.shuffle(permute_list)
        permute = torch.IntTensor(permute_list)

        def create_non_contiguous(x: torch.Tensor) -> torch.Tensor:
            # Create a diluted tensor with 2x elements, and then take every other element
            # with the value from the original tensor. For example, if x = [1, 2, 3, 4],
            # then the diluted tensor is [1, 0, 2, 0, 3, 0, 4, 0].
            diluted = x.new_zeros(x.numel() * 2).flatten()
            diluted[::2] = x.flatten()
            # Returns the sliced tensor, which is non-contiguous.
            return diluted[::2].view(x.shape)

        (
            permuted_lengths_ref,
            permuted_indices_ref,
            permuted_weights_ref,
            # pyre-fixme[6]: For 4th param expected `LongTensor` but got `Tensor`.
        ) = permute_indices_ref_(lengths, indices, None, permute.long())

        permute_gpu = create_non_contiguous(permute.cuda())
        lengths_gpu = create_non_contiguous(lengths.cuda())
        indices_gpu = create_non_contiguous(indices.cuda())
        self.assertFalse(permute_gpu.is_contiguous())
        self.assertFalse(lengths_gpu.is_contiguous())
        self.assertFalse(indices_gpu.is_contiguous())

        (
            permuted_lengths_gpu,
            permuted_indices_gpu,
            permuted_weights_gpu,
        ) = torch.ops.fbgemm.permute_2D_sparse_data(
            permute_gpu,
            lengths_gpu,
            indices_gpu,
            None,
            None,
        )
        torch.testing.assert_close(permuted_indices_gpu.cpu(), permuted_indices_ref)
        torch.testing.assert_close(permuted_lengths_gpu.cpu(), permuted_lengths_ref)
        self.assertIsNone(permuted_weights_gpu)

    # TorchScript has different behaviors than eager mode. We can see undefined
    # models returned. So we need to add a unittest to ensure the op return
    # real None, not an undefined tensor.
    @unittest.skipIf(not hasattr(torch.jit, "script"), "TorchScript is unavailable")
    @unittest.skipIf(*gpu_unavailable)
    @optests.dontGenerateOpCheckTests(
        "GPU-only test; opcheck variants only skip on CPU samples and add no op coverage (T191384137)"
    )
    def test_permute_indices_scripted_with_none_weights(
        self,
    ) -> None:
        index_dtype = torch.int32
        lengths = torch.randint(low=1, high=2, size=(1, 1)).type(index_dtype)
        weights = None
        indices = torch.randint(
            low=1,
            high=int(1e5),
            # pyre-fixme[6]: Expected `int | tuple[int, ...]` for 3rd
            #  param but got `tuple[float | int]`.
            size=(lengths.sum().item(),),
        ).type(index_dtype)
        permute_list = list(range(1))
        random.shuffle(permute_list)

        permute = torch.IntTensor(permute_list)

        (
            permuted_lengths_cpu,
            permuted_indices_cpu,
            permuted_weights_cpu,
        ) = torch.jit.script(permute_scripted)(permute, lengths, indices)
        (
            permuted_lengths_ref,
            permuted_indices_ref,
            permuted_weights_ref,
            # pyre-fixme[6]: For 4th param expected `LongTensor` but got `Tensor`.
        ) = permute_indices_ref_(lengths, indices, weights, permute.long(), False)
        self.assertTrue(torch.equal(permuted_indices_cpu, permuted_indices_ref))
        self.assertTrue(torch.equal(permuted_lengths_cpu, permuted_lengths_ref))
        self.assertEqual(permuted_weights_cpu, None)
        self.assertEqual(permuted_weights_ref, None)

    @unittest.skipIf(*on_oss_clang)
    @given(
        B=st.integers(min_value=1, max_value=20),
        T=st.integers(min_value=1, max_value=20),
        L=st.integers(min_value=2, max_value=20),
        long_index=st.booleans(),
        has_weight=st.booleans(),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=10, deadline=None)
    def test_permute_indices_with_repeats(
        self, B: int, T: int, L: int, long_index: bool, has_weight: bool
    ) -> None:
        index_dtype = torch.int64 if long_index else torch.int32
        lengths = torch.randint(low=1, high=L, size=(T, B)).type(index_dtype)
        # pyre-fixme[6]: For 1st param expected `list[int] | Size |
        #  tuple[int, ...]` but got `bool | float | int`.
        weights = torch.rand(lengths.sum().item()).float() if has_weight else None
        indices = torch.randint(
            low=1,
            high=int(1e5),
            # pyre-fixme[6]: Expected `int | tuple[int, ...]` for 3rd
            #  param but got `tuple[float | int]`.
            size=(lengths.sum().item(),),
        ).type(index_dtype)
        permute_list = list(range(T))

        num_repeats = random.randint(0, T)
        for _ in range(num_repeats):
            permute_list.append(random.randint(0, T - 1))

        random.shuffle(permute_list)
        permute = torch.IntTensor(permute_list)

        (
            permuted_lengths_cpu,
            permuted_indices_cpu,
            permuted_weights_cpu,
        ) = torch.ops.fbgemm.permute_2D_sparse_data(permute, lengths, indices, weights)
        (
            permuted_lengths_ref,
            permuted_indices_ref,
            permuted_weights_ref,
            # pyre-fixme[6]: For 4th param expected `LongTensor` but got `Tensor`.
        ) = permute_indices_ref_(lengths, indices, weights, permute.long())
        torch.testing.assert_close(permuted_indices_cpu, permuted_indices_ref)
        torch.testing.assert_close(permuted_lengths_cpu, permuted_lengths_ref)
        if has_weight:
            torch.testing.assert_close(permuted_weights_cpu, permuted_weights_ref)
        else:
            assert permuted_weights_cpu is None and permuted_weights_ref is None

        if gpu_available:
            weights_cuda = (
                weights.cuda() if (has_weight and weights is not None) else None
            )
            (
                permuted_lengths_gpu,
                permuted_indices_gpu,
                permuted_weights_gpu,
            ) = torch.ops.fbgemm.permute_2D_sparse_data(
                permute.cuda(),
                lengths.cuda(),
                indices.cuda(),
                weights_cuda,
            )
            torch.testing.assert_close(permuted_indices_gpu.cpu(), permuted_indices_cpu)
            torch.testing.assert_close(permuted_lengths_gpu.cpu(), permuted_lengths_cpu)
            if has_weight:
                torch.testing.assert_close(
                    permuted_weights_gpu.cpu(), permuted_weights_cpu
                )
            else:
                assert permuted_weights_cpu is None

    @given(
        num_segments=st.integers(min_value=20, max_value=100),
        max_segment_length=st.integers(min_value=100, max_value=1000),
        index_dtype=st.sampled_from([torch.int32, torch.int64, torch.float32]),
        has_weight=st.booleans(),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=100, deadline=None)
    @unittest.skipIf(*gpu_unavailable)
    @optests.dontGenerateOpCheckTests(
        "GPU-only test; opcheck variants only skip on CPU samples and add no op coverage (T191384137)"
    )
    def test_permute_1D_sparse_data_vec(
        self,
        num_segments: int,
        max_segment_length: int,
        index_dtype: torch.dtype,
        has_weight: bool,
    ) -> None:
        """
        Test vectorized permute_1D_sparse_data kernel with vec4 optimization.

        Validates:
        - Correctness for various segment lengths (tests vec4 path and remainder handling)
        - Alignment-based vectorization (vec4 when aligned, scalar fallback when misaligned)
        - With and without weights (tests weights_vec4_aligned short-circuit logic)
        - Different index types (float vs int64)
        - Edge cases: segment lengths at vec4 boundaries (1, 3, 4, 5, 8, 15, 16, etc.)
        """

        # Generate variable-length segments to test vectorization
        lengths = torch.randint(
            low=max_segment_length // 2,
            high=max_segment_length,
            size=(num_segments,),
            dtype=torch.int32,
        )
        total_indices = int(lengths.sum().item())
        # Generate indices
        if index_dtype == torch.float32:
            indices = torch.rand(total_indices, dtype=index_dtype)
        else:
            indices = torch.randint(
                low=0,
                high=2**31 - 1,
                size=(total_indices,),
                dtype=index_dtype,
            )

        # Generate optional weights
        weights = torch.rand(total_indices, dtype=torch.float32) if has_weight else None

        # Generate random permutation
        permute_list = list(range(num_segments))
        random.shuffle(permute_list)
        permute = torch.IntTensor(permute_list)

        # CPU reference (uses scalar kernel)
        (
            permuted_lengths_cpu,
            permuted_indices_cpu,
            permuted_weights_cpu,
        ) = torch.ops.fbgemm.permute_1D_sparse_data(
            permute, lengths, indices, weights, None
        )

        # GPU vectorized kernel (uses vec4 when aligned)
        (
            permuted_lengths_gpu,
            permuted_indices_gpu,
            permuted_weights_gpu,
        ) = torch.ops.fbgemm.permute_1D_sparse_data(
            permute.cuda(),
            lengths.cuda(),
            indices.cuda(),
            weights.cuda() if has_weight and weights is not None else None,
            None,
        )

        # Validate correctness
        torch.testing.assert_close(
            permuted_lengths_gpu.cpu(),
            permuted_lengths_cpu,
        )
        torch.testing.assert_close(
            permuted_indices_gpu.cpu(),
            permuted_indices_cpu,
        )

        if has_weight:
            torch.testing.assert_close(
                permuted_weights_gpu.cpu(),
                permuted_weights_cpu,
            )
        else:
            self.assertIsNone(permuted_weights_gpu)
            self.assertIsNone(permuted_weights_cpu)

        # Test edge cases with specific segment lengths at vec4 boundaries
        # This validates remainder handling (segment_length % 4 = 0, 1, 2, 3)
        edge_case_lengths = [1, 3, 4, 5, 15, 16, 17, 63, 64, 127, 128]
        for segment_length in edge_case_lengths:
            lengths_edge = torch.tensor([segment_length], dtype=torch.int32)
            if index_dtype == torch.float32:
                indices_edge = torch.rand(segment_length, dtype=index_dtype)
            else:
                indices_edge = torch.randint(
                    0, 2**31 - 1, size=(segment_length,), dtype=index_dtype
                )
            weights_edge = (
                torch.rand(segment_length, dtype=torch.float32) if has_weight else None
            )
            permute_edge = torch.IntTensor([0])

            (
                permuted_lengths_cpu_edge,
                permuted_indices_cpu_edge,
                permuted_weights_cpu_edge,
            ) = torch.ops.fbgemm.permute_1D_sparse_data(
                permute_edge, lengths_edge, indices_edge, weights_edge, None
            )

            weights_edge_cuda = (
                weights_edge.cuda()
                if (has_weight and weights_edge is not None)
                else None
            )
            (
                permuted_lengths_gpu_edge,
                permuted_indices_gpu_edge,
                permuted_weights_gpu_edge,
            ) = torch.ops.fbgemm.permute_1D_sparse_data(
                permute_edge.cuda(),
                lengths_edge.cuda(),
                indices_edge.cuda(),
                weights_edge_cuda,
                None,
            )
            torch.testing.assert_close(
                permuted_lengths_gpu_edge.cpu(),
                permuted_lengths_cpu_edge,
            )
            torch.testing.assert_close(
                permuted_indices_gpu_edge.cpu(),
                permuted_indices_cpu_edge,
            )

            if has_weight:
                torch.testing.assert_close(
                    permuted_weights_gpu_edge.cpu(),
                    permuted_weights_cpu_edge,
                )

    @given(
        num_segments=st.integers(min_value=20, max_value=100),
        max_segment_length=st.integers(min_value=10, max_value=200),
        index_dtype=st.sampled_from([torch.int32, torch.int64, torch.float32]),
        weights_columns=st.sampled_from([2, 3, 4, 7, 8]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=50, deadline=None)
    @unittest.skipIf(*gpu_unavailable)
    @optests.dontGenerateOpCheckTests(
        "GPU-only test; opcheck variants only skip on CPU samples and add no op coverage (T191384137)"
    )
    def test_permute_1D_sparse_data_vec_2d_weights(
        self,
        num_segments: int,
        max_segment_length: int,
        index_dtype: torch.dtype,
        weights_columns: int,
    ) -> None:
        """
        Test vectorized permute_1D_sparse_data kernel with 2D weights.

        Validates that the vec kernel correctly handles 2D weights tensors of shape
        [total_indices, W] for various W:
        - W=2, 3, 7: odd widths fall back to scalar path (weights_columns % 4 != 0)
        - W=4, 8:    divisible-by-4 widths use the vec4 path

        Uses a Python reference implementation to avoid dependence on the CPU kernel,
        which may flatten 2D weights differently.
        """

        def permute_1d_ref(
            permute: torch.Tensor,
            lengths: torch.Tensor,
            indices: torch.Tensor,
            weights: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Python reference: permute segments in 1D sparse data with 2D weights."""
            offsets = torch.cat(
                [torch.zeros(1, dtype=torch.int64), lengths.long().cumsum(0)]
            )
            permuted_lengths = lengths[permute.long()]
            out_offsets = torch.cat(
                [torch.zeros(1, dtype=torch.int64), permuted_lengths.long().cumsum(0)]
            )
            total = int(permuted_lengths.sum().item())
            permuted_indices = torch.empty(total, dtype=indices.dtype)
            permuted_weights = torch.empty(total, weights_columns, dtype=weights.dtype)
            for i, p in enumerate(permute.tolist()):
                src = int(offsets[p].item())
                length = int(lengths[p].item())
                dst = int(out_offsets[i].item())
                permuted_indices[dst : dst + length] = indices[src : src + length]
                permuted_weights[dst : dst + length] = weights[src : src + length]
            return permuted_lengths, permuted_indices, permuted_weights

        lengths = torch.randint(
            low=max_segment_length // 2,
            high=max_segment_length,
            size=(num_segments,),
            dtype=torch.int32,
        )
        total_indices = int(lengths.sum().item())

        if index_dtype == torch.float32:
            indices = torch.rand(total_indices, dtype=index_dtype)
        else:
            indices = torch.randint(
                low=0,
                high=2**31 - 1,
                size=(total_indices,),
                dtype=index_dtype,
            )

        # 2D weights: shape [total_indices, weights_columns]
        weights = torch.rand(total_indices, weights_columns, dtype=torch.float32)

        permute_list = list(range(num_segments))
        random.shuffle(permute_list)
        permute = torch.IntTensor(permute_list)

        # Python reference
        ref_lengths, ref_indices, ref_weights = permute_1d_ref(
            permute, lengths, indices, weights
        )

        # GPU vectorized kernel
        (
            permuted_lengths_gpu,
            permuted_indices_gpu,
            permuted_weights_gpu,
        ) = torch.ops.fbgemm.permute_1D_sparse_data(
            permute.cuda(),
            lengths.cuda(),
            indices.cuda(),
            weights.cuda(),
            None,
        )

        torch.testing.assert_close(permuted_lengths_gpu.cpu(), ref_lengths)
        torch.testing.assert_close(permuted_indices_gpu.cpu(), ref_indices)
        torch.testing.assert_close(permuted_weights_gpu.cpu(), ref_weights)

        # Verify output shape is [permuted_total, weights_columns]
        self.assertEqual(permuted_weights_gpu.dim(), 2)
        self.assertEqual(permuted_weights_gpu.size(1), weights_columns)

        # Edge cases: specific segment lengths at vec4 boundaries for 2D weights
        # The effective element count per segment is segment_length * weights_columns,
        # so boundary behavior differs from the 1D case.
        for seg_len in [1, 3, 4, 5, 8, 16]:
            lengths_edge = torch.tensor([seg_len], dtype=torch.int32)
            if index_dtype == torch.float32:
                indices_edge = torch.rand(seg_len, dtype=index_dtype)
            else:
                indices_edge = torch.randint(
                    0, 2**31 - 1, size=(seg_len,), dtype=index_dtype
                )
            weights_edge = torch.rand(seg_len, weights_columns, dtype=torch.float32)
            permute_edge = torch.IntTensor([0])

            ref_lengths_edge, ref_indices_edge, ref_weights_edge = permute_1d_ref(
                permute_edge, lengths_edge, indices_edge, weights_edge
            )
            (
                permuted_lengths_gpu_edge,
                permuted_indices_gpu_edge,
                permuted_weights_gpu_edge,
            ) = torch.ops.fbgemm.permute_1D_sparse_data(
                permute_edge.cuda(),
                lengths_edge.cuda(),
                indices_edge.cuda(),
                weights_edge.cuda(),
                None,
            )
            torch.testing.assert_close(
                permuted_lengths_gpu_edge.cpu(), ref_lengths_edge
            )
            torch.testing.assert_close(
                permuted_indices_gpu_edge.cpu(), ref_indices_edge
            )
            torch.testing.assert_close(
                permuted_weights_gpu_edge.cpu(), ref_weights_edge
            )

    @given(
        long_index=st.booleans(),
        has_weight=st.booleans(),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=10, deadline=None)
    @unittest.skipIf(*gpu_unavailable)
    @optests.dontGenerateOpCheckTests(
        "GPU-only test; opcheck variants only skip on CPU samples and add no op coverage (T191384137)"
    )
    def test_permute_2D_indices_vec_remainder(
        self,
        long_index: bool,
        has_weight: bool,
    ) -> None:
        """
        Test vectorized permute_2D_sparse_data kernel vec4 remainder handling.

        Uses hand-crafted segment lengths (0, 1, 2, 3, 4, 5, 7, 8) to explicitly
        exercise the vec4 vectorized path and scalar remainder path in
        permute_2D_data_kernel_vec. Lengths cover:
        - Pure remainder: 0, 1, 2, 3
        - Exact vec4: 4, 8
        - Mixed vec4 + remainder: 5, 7
        """
        index_dtype = torch.int64 if long_index else torch.int32
        T = 4  # number of tables
        # Hand-crafted lengths with specific remainder patterns
        # Shape [T, B=2] — each entry is a segment length
        lengths_list = [
            [0, 1],  # table 0: pure remainder (0 and 1)
            [2, 3],  # table 1: pure remainder (2 and 3)
            [4, 5],  # table 2: exact vec4 (4) and vec4+1 remainder (5)
            [7, 8],  # table 3: vec4+3 remainder (7) and exact 2xvec4 (8)
        ]
        lengths = torch.tensor(lengths_list, dtype=index_dtype)
        total = int(lengths.sum().item())

        indices = torch.randint(
            low=1,
            high=int(1e5),
            size=(total,),
            dtype=index_dtype,
        )
        weights = torch.rand(total, dtype=torch.float32) if has_weight else None

        permute_list = list(range(T))
        random.shuffle(permute_list)
        permute = torch.IntTensor(permute_list)

        # CPU reference
        (
            permuted_lengths_cpu,
            permuted_indices_cpu,
            permuted_weights_cpu,
        ) = torch.ops.fbgemm.permute_2D_sparse_data(
            permute, lengths, indices, weights, None
        )

        # GPU (uses vectorized kernel)
        weights_cuda = weights.cuda() if has_weight and weights is not None else None
        (
            permuted_lengths_gpu,
            permuted_indices_gpu,
            permuted_weights_gpu,
        ) = torch.ops.fbgemm.permute_2D_sparse_data(
            permute.cuda(),
            lengths.cuda(),
            indices.cuda(),
            weights_cuda,
            None,
        )

        torch.testing.assert_close(permuted_lengths_gpu.cpu(), permuted_lengths_cpu)
        torch.testing.assert_close(permuted_indices_gpu.cpu(), permuted_indices_cpu)
        if has_weight:
            torch.testing.assert_close(permuted_weights_gpu.cpu(), permuted_weights_cpu)
        else:
            self.assertIsNone(permuted_weights_gpu)

    @given(
        index_dtype=st.sampled_from([torch.int32, torch.int64, torch.float32]),
        has_weight=st.booleans(),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=10, deadline=None)
    @unittest.skipIf(*gpu_unavailable)
    @optests.dontGenerateOpCheckTests(
        "GPU-only test; opcheck variants only skip on CPU samples and add no op coverage (T191384137)"
    )
    def test_permute_2D_indices_large_segments(
        self,
        index_dtype: torch.dtype,
        has_weight: bool,
    ) -> None:
        """
        Test vectorized permute_2D_sparse_data kernel with large segments.

        Uses segment lengths in the hundreds to ensure the vec4 vectorized path
        in permute_2D_data_kernel_vec works correctly on realistic workloads.
        Tests all index dtypes (int32, int64, float32) and with/without weights.
        """
        T = 6  # number of tables
        # Large segment lengths to heavily exercise the vec4 loop
        # Shape [T, B=4]
        lengths_list = [
            [256, 512, 1000, 333],
            [128, 257, 513, 100],
            [1024, 750, 64, 999],
            [500, 501, 502, 503],
            [1000, 1, 0, 1000],
            [255, 256, 257, 1023],
        ]
        lengths = torch.tensor(lengths_list, dtype=torch.int32)
        total = int(lengths.sum().item())

        if index_dtype == torch.float32:
            indices = torch.rand(total, dtype=index_dtype)
        else:
            indices = torch.randint(
                low=0,
                high=2**31 - 1,
                size=(total,),
                dtype=index_dtype,
            )
        weights = torch.rand(total, dtype=torch.float32) if has_weight else None

        permute_list = list(range(T))
        random.shuffle(permute_list)
        permute = torch.IntTensor(permute_list)

        # CPU reference
        (
            permuted_lengths_cpu,
            permuted_indices_cpu,
            permuted_weights_cpu,
        ) = torch.ops.fbgemm.permute_2D_sparse_data(
            permute, lengths, indices, weights, None
        )

        # GPU (uses vectorized kernel)
        weights_cuda = weights.cuda() if has_weight and weights is not None else None
        (
            permuted_lengths_gpu,
            permuted_indices_gpu,
            permuted_weights_gpu,
        ) = torch.ops.fbgemm.permute_2D_sparse_data(
            permute.cuda(),
            lengths.cuda(),
            indices.cuda(),
            weights_cuda,
            None,
        )

        torch.testing.assert_close(permuted_lengths_gpu.cpu(), permuted_lengths_cpu)
        torch.testing.assert_close(permuted_indices_gpu.cpu(), permuted_indices_cpu)
        if has_weight:
            torch.testing.assert_close(permuted_weights_gpu.cpu(), permuted_weights_cpu)
        else:
            self.assertIsNone(permuted_weights_gpu)

    @unittest.skipIf(*gpu_unavailable)
    # Skip on GPUs with insufficient HBM (need a few hundred MB for the
    # int32 N-element tensors).
    @unittest.skipIf(*gpu_memory_lt_gb(4))
    # GPU-memory-gated ROCm grid-overflow stress repro: the generated opcheck
    # variants add no op-schema coverage and only produce SKIPPING test-health
    # records on CPU/small-GPU runs (T191384137).
    @optests.dontGenerateOpCheckTests(
        "large-grid ROCm overflow stress repro; opcheck variants add no coverage"
    )
    def test_permute_1D_sparse_data_large_grid(self) -> None:
        """
        Reproduces the HIP grid-overflow bug in permute_1D_sparse_data_cuda
        and verifies output correctness at the same scale.

        With BT_blocks=16 and dim3(64, 16) (block size 1024), the launch grid
        is cuda_calc_xblock_count(N, 16). For N > 2**26, total threads exceed
        the HIP 2**32 limit, causing FBGEMM_LAUNCH_KERNEL ->
        KernelLauncher::checkThreadCountNotExceeded to TORCH_CHECK-fail on
        ROCm pre-fix. With the production fix in place, this test additionally
        validates output correctness against the CPU dispatch of the same op
        — the GPU output must match the CPU reference element-for-element.

        ``lengths`` is sparse: all zero except for three known non-zero
        positions (start / middle / end of the logical range), so HBM usage
        stays bounded (~few hundred MB int32) while the permutation logic is
        still exercised. ``permute`` is a deterministic non-identity circular
        shift (``perm[i] != i`` everywhere), so any "kernel computed identity
        instead of permutation" bug surfaces in the assertion below.
        """

        # Choose N so that total threads strictly exceeds 2**32:
        # cuda_calc_xblock_count(N, 16) * 1024 ~= N * 64; need N > 2**26.
        N = (1 << 26) + 1

        device = torch.device(torch.accelerator.current_accelerator() or "cuda")

        # Deterministic non-identity permute: circular shift by +1.
        # perm_cpu[0] == N - 1 and perm_cpu[i] == i - 1 for i >= 1, so
        # perm_cpu[i] != i for every i.
        perm_cpu = torch.roll(torch.arange(N, dtype=torch.int32), 1)
        permute = perm_cpu.to(device)

        # Sparse non-zero lengths at start / middle / end. Total = 10.
        lengths_cpu = torch.zeros(N, dtype=torch.int32)
        lengths_cpu[0] = 3
        lengths_cpu[N // 2] = 5
        lengths_cpu[N - 1] = 2
        lengths = lengths_cpu.to(device)

        # Distinct indices per segment so the permutation is fully observable.
        indices_cpu = torch.arange(10, dtype=torch.int32)
        indices = indices_cpu.to(device)

        # CPU reference oracle — same op, different dispatch.
        (
            permuted_lengths_cpu,
            permuted_indices_cpu,
            _permuted_weights_cpu,
        ) = torch.ops.fbgemm.permute_1D_sparse_data(
            perm_cpu, lengths_cpu, indices_cpu, None, None
        )

        # GPU op under test. Pre-fix, this launch trips
        # KernelLauncher::checkThreadCountNotExceeded on ROCm.
        (
            permuted_lengths_gpu,
            permuted_indices_gpu,
            permuted_weights_gpu,
        ) = torch.ops.fbgemm.permute_1D_sparse_data(
            permute, lengths, indices, None, None
        )

        torch.testing.assert_close(permuted_lengths_gpu.cpu(), permuted_lengths_cpu)
        torch.testing.assert_close(permuted_indices_gpu.cpu(), permuted_indices_cpu)
        self.assertIsNone(permuted_weights_gpu)

    @unittest.skipIf(*gpu_unavailable)
    # ~8.6 GB of input and as much output, ~19 GB at peak with the comparison.
    @unittest.skipIf(*gpu_memory_lt_gb(24))
    @optests.dontGenerateOpCheckTests(
        "> 2**31-element stress test; opcheck variants add no coverage"
    )
    def test_permute_1D_sparse_data_int64_offsets_beyond_int32(self) -> None:
        """
        With int64 lengths (so int64 offsets) the permuted total may exceed
        int32. Runs _check_permute_1D_beyond_int32 on the vectorized and on the
        flat kernel (FBGEMM_FLAT_PERMUTE_1D=0 / 1), each in a fresh process
        because C++ reads the flag once per process.
        """
        # Hand the child the memory this process has cached.
        torch.cuda.empty_cache()
        script = (
            "import importlib, sys; "
            "importlib.import_module(sys.argv[1])._check_permute_1D_beyond_int32()"
        )
        for flat in (0, 1):
            with self.subTest(flat=flat):
                env = os.environ.copy()
                env["FBGEMM_FLAT_PERMUTE_1D"] = str(flat)
                # As in permute_optional_weights_test: keep the Buck link tree
                # importable from the host interpreter.
                env["PYTHONPATH"] = os.pathsep.join(sys.path)
                result = subprocess.run(
                    [sys.executable, "-c", script, __name__],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=900,
                )
                self.assertEqual(
                    result.returncode, 0, f"{result.stdout}\n{result.stderr}"
                )
                self.assertIn("2 cases passed", result.stdout)

    @unittest.skipIf(*gpu_unavailable)
    @unittest.skipIf(*gpu_memory_lt_gb(4))
    @optests.dontGenerateOpCheckTests("host-side checks only")
    def test_permute_1D_sparse_data_rejects_beyond_int32(self) -> None:
        """
        The limits that remain: int32 offsets cap the total at int32, and int64
        offsets still cap each segment at int32. Both checks run before the
        output is allocated and before any data kernel, so the 2 GiB uint8
        indices are never read.
        """
        n = 1 << 31
        device = torch.device(torch.accelerator.current_accelerator() or "cuda")
        indices = torch.empty(n, dtype=torch.uint8, device=device)
        int32_total = "within int32 when offsets are int32"
        int64_segment = "each segment must still have"
        # (lengths dtype, segment sizes, supplied total, expected error)
        cases = [
            (torch.int32, [n // 2, n // 2], None, int32_total),
            (torch.int32, [n // 2, n // 2], n, int32_total),
            (torch.int64, [n], None, int64_segment),
            (torch.int64, [n], n, int64_segment),
        ]
        for lengths_dtype, segments, permuted_lengths_sum, error in cases:
            with self.subTest(
                lengths_dtype=lengths_dtype,
                segments=segments,
                permuted_lengths_sum=permuted_lengths_sum,
            ):
                permute = torch.arange(
                    len(segments) - 1, -1, -1, dtype=torch.int32, device=device
                )
                lengths = torch.tensor(segments, dtype=lengths_dtype, device=device)
                with self.assertRaisesRegex(RuntimeError, error):
                    torch.ops.fbgemm.permute_1D_sparse_data(
                        permute, lengths, indices, None, permuted_lengths_sum
                    )

    @unittest.skipIf(*gpu_unavailable)
    # Skip on GPUs with insufficient HBM (need ~512 MB for the int32
    # lengths tensor at the chosen B).
    @unittest.skipIf(*gpu_memory_lt_gb(4))
    @optests.dontGenerateOpCheckTests(
        "large-grid ROCm overflow stress repro; opcheck variants add no coverage (T191384137)"
    )
    def test_permute_2D_sparse_data_large_grid(self) -> None:
        """
        Reproduces the HIP grid-overflow bug in permute_2D_sparse_data_cuda
        and verifies output correctness at the same scale.

        With BT_blocks=32 and dim3(32, 32) (block size 1024), the
        permute_2D_data_kernel_vec launch grid is
        cuda_calc_block_count(B*T, 32). For B*T > 2**27, total threads
        exceed the HIP 2**32 limit, causing FBGEMM_LAUNCH_KERNEL ->
        KernelLauncher::checkThreadCountNotExceeded to TORCH_CHECK-fail on
        ROCm pre-fix. With the production fix in place, this test
        additionally validates output correctness against the CPU dispatch
        of the same op — the GPU output must match the CPU reference
        element-for-element.

        Uses ``T=2, B=2**26+1`` so ``B*T = 2**27 + 2`` strictly trips the
        threshold. ``lengths`` is sparse: all zero except for four known
        non-zero positions (one per row, plus one mid-row), so HBM usage
        stays bounded (~537 MB int32) while the permutation logic is
        still exercised. ``permute = [1, 0]`` is a deterministic row swap
        on the T axis with ``perm[i] != i`` for every i, so any
        "kernel computed identity instead of permutation" or wrong-``b_t``
        decoding bug surfaces in the assertion below.
        """

        # Choose B*T so that total threads strictly exceeds 2**32:
        # cuda_calc_block_count(B*T, 32) * 1024 ~= B*T * 32; need B*T > 2**27.
        T = 2
        B = (1 << 26) + 1

        device = torch.device(torch.accelerator.current_accelerator() or "cuda")

        # Deterministic non-identity permute: row swap on the T axis.
        # perm[0] == 1 and perm[1] == 0, so perm[i] != i for every i.
        perm_cpu = torch.tensor([1, 0], dtype=torch.int32)
        permute = perm_cpu.to(device)

        # Sparse non-zero lengths at four known positions. Total = 11.
        lengths_cpu = torch.zeros((T, B), dtype=torch.int32)
        lengths_cpu[0, 0] = 3
        lengths_cpu[0, B // 2] = 5
        lengths_cpu[1, 0] = 2
        lengths_cpu[1, B - 1] = 1
        lengths = lengths_cpu.to(device)

        # Distinct indices per segment so the permutation is fully observable.
        indices_cpu = torch.arange(11, dtype=torch.int32)
        indices = indices_cpu.to(device)

        # CPU reference oracle — same op, different dispatch.
        (
            permuted_lengths_cpu,
            permuted_indices_cpu,
            _permuted_weights_cpu,
        ) = torch.ops.fbgemm.permute_2D_sparse_data(
            perm_cpu, lengths_cpu, indices_cpu, None, None
        )

        # GPU op under test. Pre-fix, this launch trips
        # KernelLauncher::checkThreadCountNotExceeded on ROCm.
        (
            permuted_lengths_gpu,
            permuted_indices_gpu,
            permuted_weights_gpu,
        ) = torch.ops.fbgemm.permute_2D_sparse_data(
            permute, lengths, indices, None, None
        )

        torch.testing.assert_close(permuted_lengths_gpu.cpu(), permuted_lengths_cpu)
        torch.testing.assert_close(permuted_indices_gpu.cpu(), permuted_indices_cpu)
        self.assertIsNone(permuted_weights_gpu)

    @unittest.skipIf(*gpu_unavailable)
    # Skip on GPUs with insufficient HBM (need ~512 MB for the int32
    # lengths tensor at the chosen B).
    @unittest.skipIf(*gpu_memory_lt_gb(4))
    @optests.dontGenerateOpCheckTests(
        "large-grid ROCm overflow stress repro; opcheck variants add no coverage (T191384137)"
    )
    def test_permute_sparse_features_large_grid(self) -> None:
        """
        Reproduces the HIP grid-overflow bug in permute_sparse_features_cuda
        and verifies output correctness at the same scale.

        With BT_blocks=32 and dim3(32, 32) (block size 1024), the
        permute_indices_weights_kernel launch grid is
        cuda_calc_block_count(B*T, 32). For B*T > 2**27, total threads
        exceed the HIP 2**32 limit, causing FBGEMM_LAUNCH_KERNEL ->
        KernelLauncher::checkThreadCountNotExceeded to TORCH_CHECK-fail on
        ROCm pre-fix. With the production fix in place, this test
        additionally validates output correctness against the CPU dispatch
        of the same op — the GPU output must match the CPU reference
        element-for-element.

        Uses ``T=2, B=2**26+1`` so ``B*T = 2**27 + 2`` strictly trips the
        threshold. ``lengths`` is sparse: all zero except for four known
        non-zero positions (one per row, plus one mid-row), so HBM usage
        stays bounded (~537 MB int32) while the permutation logic is
        still exercised. ``permute = [1, 0]`` is a deterministic row swap
        on the T axis with ``perm[i] != i`` for every i, so any
        "kernel computed identity instead of permutation" or wrong-``b_t``
        decoding bug surfaces in the assertion below.
        """

        # Choose B*T so that total threads strictly exceeds 2**32:
        # cuda_calc_block_count(B*T, 32) * 1024 ~= B*T * 32; need B*T > 2**27.
        T = 2
        B = (1 << 26) + 1

        device = torch.device(torch.accelerator.current_accelerator() or "cuda")

        # Deterministic non-identity permute: row swap on the T axis.
        # perm[0] == 1 and perm[1] == 0, so perm[i] != i for every i.
        perm_cpu = torch.tensor([1, 0], dtype=torch.int32)
        permute = perm_cpu.to(device)

        # Sparse non-zero lengths at four known positions. Total = 11.
        lengths_cpu = torch.zeros((T, B), dtype=torch.int32)
        lengths_cpu[0, 0] = 3
        lengths_cpu[0, B // 2] = 5
        lengths_cpu[1, 0] = 2
        lengths_cpu[1, B - 1] = 1
        lengths = lengths_cpu.to(device)

        # Distinct indices per segment so the permutation is fully observable.
        indices_cpu = torch.arange(11, dtype=torch.int32)
        indices = indices_cpu.to(device)

        # CPU reference oracle — same op, different dispatch.
        (
            permuted_lengths_cpu,
            permuted_indices_cpu,
            _permuted_weights_cpu,
        ) = torch.ops.fbgemm.permute_sparse_features(
            perm_cpu, lengths_cpu, indices_cpu, None
        )

        # GPU op under test. Pre-fix, this launch trips
        # KernelLauncher::checkThreadCountNotExceeded on ROCm.
        (
            permuted_lengths_gpu,
            permuted_indices_gpu,
            permuted_weights_gpu,
        ) = torch.ops.fbgemm.permute_sparse_features(permute, lengths, indices, None)

        torch.testing.assert_close(permuted_lengths_gpu.cpu(), permuted_lengths_cpu)
        torch.testing.assert_close(permuted_indices_gpu.cpu(), permuted_indices_cpu)
        self.assertIsNone(permuted_weights_gpu)

    @given(
        B=st.integers(min_value=1, max_value=20),
        T=st.integers(min_value=1, max_value=20),
        L=st.integers(min_value=2, max_value=20),
        long_index=st.booleans(),
        has_weight=st.booleans(),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=20, deadline=None)
    def test_permute_indices_with_preallocated_output(
        self,
        B: int,
        T: int,
        L: int,
        long_index: bool,
        has_weight: bool,
    ) -> None:
        """
        Test permute_2D_sparse_preallocated_out with pre-allocated output tensors.

        Verifies that passing pre-allocated output buffers via the optional
        permuted_lengths_out, permuted_indices_out, and permuted_weights_out
        parameters produces the same results as the default allocation path
        (permute_2D_sparse_data), and that the returned tensors share storage
        with the pre-allocated buffers.
        """
        index_dtype = torch.int64 if long_index else torch.int32
        lengths = torch.randint(low=1, high=L, size=(T, B)).type(index_dtype)
        total = int(lengths.sum().item())
        weights = torch.rand(total).float() if has_weight else None
        indices = torch.randint(
            low=1,
            high=int(1e5),
            size=(total,),
        ).type(index_dtype)

        permute_list = list(range(T))
        random.shuffle(permute_list)
        permute = torch.IntTensor(permute_list)

        # Reference: default allocation path (no pre-allocated outputs)
        (
            permuted_lengths_ref,
            permuted_indices_ref,
            permuted_weights_ref,
        ) = torch.ops.fbgemm.permute_2D_sparse_data(
            permute, lengths, indices, weights, None
        )

        # Pre-allocate output tensors on CPU
        permuted_lengths_out = torch.empty(T, B, dtype=index_dtype)
        permuted_indices_out = torch.empty(total, dtype=index_dtype)
        permuted_weights_out = (
            torch.empty(total, dtype=torch.float) if has_weight else None
        )

        (
            permuted_lengths_cpu,
            permuted_indices_cpu,
            permuted_weights_cpu,
        ) = torch.ops.fbgemm.permute_2D_sparse_preallocated_out(
            permute,
            lengths,
            indices,
            weights,
            None,
            permuted_lengths_out,
            permuted_indices_out,
            permuted_weights_out,
        )

        # Verify correctness
        torch.testing.assert_close(permuted_lengths_cpu, permuted_lengths_ref)
        torch.testing.assert_close(permuted_indices_cpu, permuted_indices_ref)
        if has_weight:
            torch.testing.assert_close(permuted_weights_cpu, permuted_weights_ref)
        else:
            self.assertIsNone(permuted_weights_cpu)

        # Verify returned tensors share storage with pre-allocated buffers
        self.assertTrue(
            permuted_lengths_cpu.data_ptr() == permuted_lengths_out.data_ptr()
        )
        self.assertTrue(
            permuted_indices_cpu.data_ptr() == permuted_indices_out.data_ptr()
        )
        if has_weight:
            self.assertIsNotNone(permuted_weights_cpu)
            # pyre-ignore[16]
            self.assertTrue(
                permuted_weights_cpu.data_ptr()
                # pyre-ignore[16]
                == permuted_weights_out.data_ptr()
            )

        # GPU test
        if gpu_available:
            weights_cuda = (
                weights.cuda() if (has_weight and weights is not None) else None
            )
            permuted_lengths_out_gpu = torch.empty(
                T, B, dtype=index_dtype, device=torch.accelerator.current_accelerator()
            )
            permuted_indices_out_gpu = torch.empty(
                total, dtype=index_dtype, device=torch.accelerator.current_accelerator()
            )
            permuted_weights_out_gpu = (
                torch.empty(
                    total,
                    dtype=torch.float,
                    device=torch.accelerator.current_accelerator(),
                )
                if has_weight
                else None
            )

            (
                permuted_lengths_gpu,
                permuted_indices_gpu,
                permuted_weights_gpu,
            ) = torch.ops.fbgemm.permute_2D_sparse_preallocated_out(
                permute.cuda(),
                lengths.cuda(),
                indices.cuda(),
                weights_cuda,
                None,
                permuted_lengths_out_gpu,
                permuted_indices_out_gpu,
                permuted_weights_out_gpu,
            )

            # Verify correctness
            torch.testing.assert_close(permuted_lengths_gpu.cpu(), permuted_lengths_ref)
            torch.testing.assert_close(permuted_indices_gpu.cpu(), permuted_indices_ref)
            if has_weight:
                torch.testing.assert_close(
                    permuted_weights_gpu.cpu(), permuted_weights_ref
                )
            else:
                self.assertIsNone(permuted_weights_gpu)

            # Verify returned tensors share storage with pre-allocated buffers
            self.assertTrue(
                permuted_lengths_gpu.data_ptr() == permuted_lengths_out_gpu.data_ptr()
            )
            self.assertTrue(
                permuted_indices_gpu.data_ptr() == permuted_indices_out_gpu.data_ptr()
            )
            if has_weight:
                self.assertIsNotNone(permuted_weights_gpu)
                # pyre-ignore[16]
                self.assertTrue(
                    permuted_weights_gpu.data_ptr()
                    # pyre-ignore[16]
                    == permuted_weights_out_gpu.data_ptr()
                )

    @given(
        B=st.integers(min_value=1, max_value=20),
        T=st.integers(min_value=1, max_value=20),
        L=st.integers(min_value=2, max_value=20),
        long_index=st.booleans(),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=20, deadline=None)
    def test_permute_indices_backward(
        self,
        B: int,
        T: int,
        L: int,
        long_index: bool,
    ) -> None:
        """
        Verify autograd flows through permute_2D_sparse_data to the float
        `weights` input on both CPU and GPU.

        The op is a per-feature segment permutation, i.e. linear in `weights`,
        so the gradient w.r.t. `weights` is the inverse permutation applied to
        the upstream gradient. The expected gradient is computed independently
        via permute_indices_ref_ with the inverse permute (not via the op's own
        registered backward), so this also guards the wrapper refactor that
        routes permute_2D_sparse_data through the shared implementation.
        """
        index_dtype = torch.int64 if long_index else torch.int32
        lengths: torch.Tensor = torch.randint(low=1, high=L, size=(T, B)).type(
            index_dtype
        )
        total: int = int(lengths.sum().item())
        indices: torch.Tensor = torch.randint(low=1, high=int(1e5), size=(total,)).type(
            index_dtype
        )

        permute_list = list(range(T))
        random.shuffle(permute_list)
        permute: torch.Tensor = torch.IntTensor(permute_list)

        # Independent inverse permutation (not torch.ops.fbgemm.invert_permute).
        inv_permute: torch.Tensor = torch.empty_like(permute)
        inv_permute[permute.long()] = torch.arange(T, dtype=permute.dtype)

        def check(device: str) -> None:
            weights = torch.rand(
                total, dtype=torch.float, device=device, requires_grad=True
            )
            (
                permuted_lengths,
                permuted_indices,
                permuted_weights,
            ) = torch.ops.fbgemm.permute_2D_sparse_data(
                permute.to(device),
                lengths.to(device),
                indices.to(device),
                weights,
                None,
            )
            upstream = torch.rand_like(permuted_weights)
            permuted_weights.backward(upstream)

            # Reference grad: inverse-permute the upstream gradient back to the
            # original `weights` layout.
            _, _, expected_grad = permute_indices_ref_(
                permuted_lengths.cpu(),
                permuted_indices.cpu(),
                upstream.cpu(),
                # pyre-ignore[6]
                inv_permute.long(),
            )
            self.assertIsNotNone(weights.grad)
            # pyre-ignore[16]
            torch.testing.assert_close(weights.grad.cpu(), expected_grad)

        check("cpu")
        if gpu_available:
            check("cuda")


extend_test_class(PermuteIndicesTest)

if __name__ == "__main__":
    unittest.main()
