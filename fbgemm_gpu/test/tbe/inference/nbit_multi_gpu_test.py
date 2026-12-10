#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest

import torch
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    IntNBitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.tbe.config.embedding_config import EmbeddingLocation


def _move_tensor_attributes(
    module: torch.nn.Module, names: list[str], device: torch.device
) -> None:
    """Move the named tensors of `module` to `device` and leave everything
    else, including `current_device`, unchanged."""
    for name in names:
        setattr(module, name, getattr(module, name).to(device))


@unittest.skipIf(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    "Requires at least 2 GPUs",
)
class NBitMultiGpuTest(unittest.TestCase):
    def test_tbe_without_uvm_weights_copied_to_another_gpu(self) -> None:
        """A CPU-built TBE, which has no `weights_uvm`, placed on one GPU still
        runs after a copy whose tensors are all moved to another GPU while
        `current_device` still names the first GPU."""
        # Build a CPU TBE: it has no weights_uvm.
        cc = IntNBitTableBatchedEmbeddingBagsCodegen(
            [
                ("", 100, 16, SparseType.INT8, EmbeddingLocation.HOST),
                ("", 50, 32, SparseType.FP16, EmbeddingLocation.HOST),
            ],
            device=torch.device("cpu"),
            # The GPU kernel needs the GPU row alignment.
            row_alignment=16,
        )
        cc.fill_random_weights()
        self.assertIsNone(cc.weights_uvm)
        tensor_names = [name for name, _ in cc.named_buffers(recurse=False)] + [
            name for name, value in vars(cc).items() if isinstance(value, torch.Tensor)
        ]
        # Place its tables on cuda:0.
        source_device = torch.device("cuda:0")
        cc.weights_placements = torch.full_like(
            cc.weights_placements, EmbeddingLocation.DEVICE.value
        )
        _move_tensor_attributes(cc, tensor_names, source_device)
        cc.current_device = source_device

        # Reference output from the TBE on cuda:0.
        indices = torch.randint(0, 50, (24,), dtype=torch.int32, device=source_device)
        offsets = torch.tensor(
            [0, 2, 7, 11, 15, 20, 24], dtype=torch.int32, device=source_device
        )
        expected = cc(indices, offsets)

        # Replicate to cuda:1: move every tensor but leave current_device on cuda:0.
        target_device = torch.device("cuda:1")
        replica = copy.deepcopy(cc)
        _move_tensor_attributes(replica, tensor_names, target_device)
        self.assertEqual(replica.current_device, source_device)
        # The replica must run on cuda:1 and match the reference.
        output = replica(indices.to(target_device), offsets.to(target_device))
        self.assertEqual(output.device, target_device)
        torch.testing.assert_close(
            output.cpu(), expected.cpu(), rtol=0, atol=0, equal_nan=True
        )


if __name__ == "__main__":
    unittest.main()
