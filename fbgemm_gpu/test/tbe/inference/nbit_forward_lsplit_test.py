# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import os
import subprocess
import tempfile
import unittest
from typing import Optional

import torch

# Set by BUCK; absent in the OSS build, where the test is skipped.
_WORKER: Optional[str] = os.environ.get("NBIT_LSPLIT_WORKER")

# None leaves the env var unset. 100000 exceeds the grid.y limit and is clamped.
L_SPLITS: tuple[Optional[int], ...] = (None, 1, 2, 16, 256, 1024, 100000)


@unittest.skipUnless(
    _WORKER is not None,
    "requires the fbcode worker binary via NBIT_LSPLIT_WORKER ($(location)); "
    "not available in the OSS build",
)
@unittest.skipUnless(torch.cuda.is_available(), "requires a GPU")
class NBitForwardLSplitTest(unittest.TestCase):
    def _run(self, out_path: str, l_split: Optional[int]) -> dict[str, torch.Tensor]:
        worker = _WORKER
        assert worker is not None
        env = dict(os.environ)
        env.pop("FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS", None)
        if l_split is not None:
            env["FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS"] = str(l_split)
        subprocess.run([worker, out_path], env=env, check=True)
        return torch.load(out_path)

    def test_l_split_does_not_change_nobag_output(self) -> None:
        """Nobag output is bitwise identical at every split: there is no
        reduction, so nothing can reorder. int16 views keep -0.0 != 0.0; INT4
        output is compared as raw bytes."""
        with tempfile.TemporaryDirectory() as d:
            outputs = {
                l_split: self._run(os.path.join(d, f"ls_{l_split}.pt"), l_split)
                for l_split in L_SPLITS
            }
        base = outputs[1]
        self.assertEqual(len(base), 6, "expected 2 dims x 3 output dtypes")
        for key, ref in base.items():
            with self.subTest(case=key):
                self.assertGreater(ref.numel(), 0, "reference output is empty")
                self.assertGreater(
                    int(ref.abs().max().item()), 0, "reference output is all zero"
                )
                for l_split, out in outputs.items():
                    self.assertEqual(
                        out[key].shape, ref.shape, f"ROW_SPLITS={l_split}: shape"
                    )
                    bits = torch.int16 if ref.element_size() == 2 else ref.dtype
                    self.assertTrue(
                        torch.equal(out[key].view(bits), ref.view(bits)),
                        f"ROW_SPLITS={l_split} output differs from ROW_SPLITS=1 for {key}",
                    )
