# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import unittest
from typing import Any
from unittest.mock import patch

import fbgemm_gpu
import torch

open_source = getattr(fbgemm_gpu, "open_source", False)


@unittest.skipIf(
    not torch.cuda.is_available() or torch.cuda.device_count() == 0,
    "CUDA is not available or no GPUs detected",
)
class CacheBenchmarkInputTest(unittest.TestCase):
    def benchmark_module(self) -> Any:
        prefix = "bench" if open_source else "deeplearning.fbgemm.fbgemm_gpu.bench"
        return importlib.import_module(prefix + ".tbe.tbe_cache_benchmark")

    def test_all_cached_linearization(self) -> None:
        device = torch.accelerator.current_accelerator()
        benchmark = self.benchmark_module()
        cache_offsets = benchmark.create_table_offsets(2, 1.0, 16)
        indices = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
        offsets = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
        actual = torch.ops.fbgemm.linearize_cache_indices(
            cache_offsets, indices, offsets
        )
        expected = torch.tensor([0, 1, 18, 19], dtype=torch.int64, device=device)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_cached_and_uncached_layout(self) -> None:
        device = torch.accelerator.current_accelerator()
        benchmark = self.benchmark_module()
        for tables in (1, 2, 4):
            for ratio in (0.0, 0.5, 1.0):
                with self.subTest(tables=tables, ratio=ratio):
                    cache_offsets = benchmark.create_table_offsets(tables, ratio, 16)
                    layout = cache_offsets.cpu().tolist()
                    cached = round(tables * ratio)
                    self.assertEqual(len(layout), tables + 1)
                    self.assertEqual(cache_offsets.dtype, torch.int64)
                    self.assertEqual(layout[-1], 16 * cached)
                    self.assertEqual(layout[:-1].count(-1), tables - cached)
                    self.assertEqual(
                        [x for x in layout[:-1] if x >= 0],
                        list(range(0, 16 * cached, 16)),
                    )
                    indices = torch.arange(2 * tables, dtype=torch.int32, device=device)
                    offsets = torch.arange(
                        0, 2 * tables + 1, 2, dtype=torch.int32, device=device
                    )
                    expected = []
                    for table, base in enumerate(layout[:-1]):
                        expected.extend(
                            [layout[-1]] * 2
                            if base < 0
                            else [base + 2 * table, base + 2 * table + 1]
                        )
                    actual = torch.ops.fbgemm.linearize_cache_indices(
                        cache_offsets, indices, offsets
                    )
                    torch.testing.assert_close(
                        actual,
                        torch.tensor(expected, dtype=torch.int64, device=device),
                        rtol=0,
                        atol=0,
                    )

    def check_request(self, tables: int, batch: int, pooling: int) -> None:
        indices, offsets = self.benchmark_module().create_request(
            tables, 16, batch, pooling
        )
        self.assertTrue(indices.is_cuda)
        self.assertTrue(offsets.is_cuda)
        self.assertEqual(indices.numel(), tables * batch * pooling)
        self.assertEqual(offsets.numel(), tables * batch + 1)
        values = offsets.cpu().tolist()
        self.assertEqual(values[0], 0)
        self.assertEqual(values[-1], indices.numel())
        self.assertTrue(all(a < b for a, b in zip(values, values[1:])))
        self.assertEqual(indices.dtype, torch.int32)
        self.assertEqual(offsets.dtype, torch.int32)

    def test_unit_pooling_cumulative_offsets(self) -> None:
        self.check_request(4, 3, 1)

    def test_table_pooling_budget(self) -> None:
        benchmark = self.benchmark_module()
        with patch.object(benchmark.random, "choices", return_value=[16] * 3):
            self.check_request(3, 2, 2)

    def test_gaussian_bag_budget(self) -> None:
        benchmark = self.benchmark_module()
        with patch.object(
            benchmark.random, "choices", return_value=[2] * 2
        ), patch.object(benchmark.random, "gauss", return_value=100.0):
            self.check_request(2, 3, 2)
