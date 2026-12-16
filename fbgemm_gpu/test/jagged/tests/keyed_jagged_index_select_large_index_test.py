# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools
from typing import TYPE_CHECKING

import fbgemm_gpu
import torch

if TYPE_CHECKING or not getattr(fbgemm_gpu, "open_source", False):
    from fbgemm_gpu.test.large_regression_utils import GpuRegressionTest
else:
    from large_regression_utils import GpuRegressionTest

if TYPE_CHECKING or not getattr(fbgemm_gpu, "open_source", False):
    from fbgemm_gpu.test.test_utils import MI350_ARCH, skipIfRocmArch
else:
    from test_utils import MI350_ARCH, skipIfRocmArch


class KeyedJaggedIndexSelectLargeIndexTest(GpuRegressionTest):
    minimum_memory_gib = 40

    @skipIfRocmArch(
        MI350_ARCH,
        "The int32-overflow stress scale causes an HSA memory-access fault on MI350",
    )
    def test_keyed_jagged_index_select_dim1_int32_overflow(self) -> None:
        for index_dtype, value_dtype, has_weights in itertools.product(
            (torch.int, torch.long),
            (torch.float, torch.half, torch.int, torch.long),
            (False, True),
        ):
            with self.subTest(
                index_dtype=index_dtype,
                value_dtype=value_dtype,
                has_weights=has_weights,
            ):
                self._check_overflow(index_dtype, value_dtype, has_weights)

    def _check_overflow(
        self,
        index_dtype: torch.dtype,
        jagged_tensor_dtype: torch.dtype,
        has_weights: bool,
    ) -> None:
        num_batches = 16777216
        output_batch_size = 128
        input_batch_size = 1
        self.assertGreater(num_batches * output_batch_size, (1 << 31) - 1)
        torch.manual_seed(0)
        device = self.device
        is_float = jagged_tensor_dtype in [torch.float, torch.half, torch.bfloat16]
        lengths = torch.zeros(num_batches, dtype=index_dtype, device=device)
        lengths[0] = 1
        offsets = torch.cat(
            [torch.zeros(1, dtype=torch.long, device=device), lengths.cumsum(0)]
        )
        indices = torch.zeros(output_batch_size, dtype=index_dtype, device=device)
        if is_float:
            values = torch.rand(1, dtype=jagged_tensor_dtype, device=device)
        else:
            values = torch.randint(
                2**16, (1,), dtype=jagged_tensor_dtype, device=device
            )
        if has_weights:
            weights = torch.rand(1, dtype=torch.float, device=device)
        else:
            weights = None
        if is_float:
            values.requires_grad = True
        result = torch.ops.fbgemm.keyed_jagged_index_select_dim1(
            values, lengths, offsets, indices, input_batch_size, weights, None
        )
        output = result[0]
        output_lengths = result[1]
        self.assertEqual(output_lengths.numel(), num_batches * output_batch_size)
        self.assertEqual(output_lengths.sum().item(), output_batch_size)
        self.assertEqual(output.numel(), output_batch_size)
        self.assertTrue(torch.all(output == values.detach()[0]))
        if weights is not None:
            output_weights = result[2]
            self.assertTrue(torch.all(output_weights == weights[0]))
        del output_lengths, result
        torch.cuda.empty_cache()
        if not is_float:
            return
        grad = torch.rand(output_batch_size, dtype=output.dtype, device=device)
        output.backward(grad)
        expected_grad = grad.sum().unsqueeze(0)
        torch.testing.assert_close(
            values.grad,
            expected_grad,
            rtol=0.01 if jagged_tensor_dtype in [torch.half, torch.bfloat16] else None,
            atol=0.01 if jagged_tensor_dtype in [torch.half, torch.bfloat16] else None,
        )
