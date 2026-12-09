# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import subprocess
import sys
import unittest

import fbgemm_gpu  # noqa: F401
import torch


class Permute2DChunkedTest(unittest.TestCase):
    def _check_permutation(
        self,
        sizes: list[list[int]],
        order: list[int],
        offsets_dtype: torch.dtype,
        indices_dtype: torch.dtype,
    ) -> None:
        feature_sizes = [sum(row) for row in sizes]
        values = torch.arange(sum(feature_sizes), dtype=indices_dtype)
        features = torch.split(values, feature_sizes)
        expected_values = torch.cat([features[t] for t in order])
        expected_lengths = torch.tensor([sizes[t] for t in order], dtype=offsets_dtype)
        device = torch.accelerator.current_accelerator()
        assert device is not None

        with torch.cuda.stream(torch.cuda.Stream()):
            lengths = torch.tensor(sizes, dtype=offsets_dtype, device=device)
            indices = values.to(device)
            output = torch.full_like(expected_values, -1, device=device)
            out_lengths, out_indices, out_weights = (
                torch.ops.fbgemm.permute_2D_sparse_preallocated_out(
                    torch.tensor(order, dtype=torch.int32, device=device),
                    lengths,
                    indices,
                    None,
                    expected_values.numel(),
                    torch.empty_like(expected_lengths, device=device),
                    output,
                    None,
                )
            )
            torch.testing.assert_close(out_lengths.cpu(), expected_lengths)
            torch.testing.assert_close(out_indices.cpu(), expected_values)
            torch.testing.assert_close(output.cpu(), expected_values)
            self.assertIsNone(out_weights)

    def _check_chunk_boundaries(self) -> None:
        self.assertTrue(torch.cuda.is_available())
        self.assertEqual(os.environ.get("FBGEMM_FLAT_PERMUTE_2D"), "1")
        self.assertEqual(os.environ.get("FBGEMM_TEST_FLAT_PERMUTE_2D_MAX_BLOCKS"), "2")
        # A flat block copies 256 * 4 elements; two blocks fit in each launch.
        cases = [
            (f"size_{total}", [[513, 0], [0, total - 513]], [1, 0])
            for total in (2048, 2049, 3072, 4096, 4097, 5120)
        ]
        # Empty rows make a block span more than the 1024 shared row slots.
        sparse_rows = [[length] for length in [1, 0] * 4097]
        cases.append(
            (
                "shared_memory_fallback",
                sparse_rows,
                list(reversed(range(len(sparse_rows)))),
            )
        )
        for name, sizes, order in cases:
            for offsets_dtype in (torch.int32, torch.int64):
                for indices_dtype in (torch.int32, torch.int64):
                    with self.subTest(
                        case=name,
                        offsets_dtype=offsets_dtype,
                        indices_dtype=indices_dtype,
                    ):
                        self._check_permutation(
                            sizes, order, offsets_dtype, indices_dtype
                        )

    @unittest.skipIf(torch.version.hip is None, "ROCm launch chunking only")
    def test_flat_permute_covers_chunk_boundaries(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("Requires a visible ROCm GPU")

        # C++ caches these flags; isolate the test from earlier kernel calls.
        env = os.environ.copy()
        env["FBGEMM_FLAT_PERMUTE_2D"] = "1"
        env["FBGEMM_TEST_FLAT_PERMUTE_2D_MAX_BLOCKS"] = "2"
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import runpy, sys; "
                "runpy.run_path(sys.argv[1])['Permute2DChunkedTest']()"
                "._check_chunk_boundaries()",
                os.path.abspath(__file__),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        self.assertEqual(result.returncode, 0, f"{result.stdout}\n{result.stderr}")
