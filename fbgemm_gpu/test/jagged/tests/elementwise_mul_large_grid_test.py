# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import TYPE_CHECKING

import fbgemm_gpu
import torch

if TYPE_CHECKING or not getattr(fbgemm_gpu, "open_source", False):
    from fbgemm_gpu.test.large_regression_utils import GpuRegressionTest
else:
    from large_regression_utils import GpuRegressionTest


class ElementwiseMulLargeGridTest(GpuRegressionTest):
    minimum_memory_gib = 64

    def test_jagged_dense_elementwise_mul_backward_large_grid(self) -> None:
        rows, features = self.launch_boundary()
        device = self.device
        x = torch.full(
            (rows, features),
            2.0,
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        y = torch.full(
            (1, rows, features),
            3.0,
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        offsets = [torch.tensor([0, rows], dtype=torch.int64, device=device)]
        output = torch.ops.fbgemm.jagged_dense_elementwise_mul(x, offsets, y)
        values = output[0] if isinstance(output, (tuple, list)) else output
        values.sum().backward()
        x_grad, y_grad = x.grad, y.grad
        if x_grad is None or y_grad is None:
            self.fail("Both inputs must receive gradients")
        self.assertEqual(x_grad.shape, x.shape)
        self.assertEqual(y_grad.shape, y.shape)
        for row in (0, rows // 2, rows - 1):
            torch.testing.assert_close(
                values[row, [0, features - 1]],
                torch.full((2,), 6.0, device=device),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                x_grad[row, [0, features - 1]],
                torch.full((2,), 3.0, device=device),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                y_grad[0, row, [0, features - 1]],
                torch.full((2,), 2.0, device=device),
                rtol=0,
                atol=0,
            )
