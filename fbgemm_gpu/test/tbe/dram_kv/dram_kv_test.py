# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
# pyre-ignore-all-errors[3,6,56]

import logging
import unittest
from typing import Any

import hypothesis.strategies as st
import numpy as np
import torch
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.tbe.ssd import SSDTableBatchedEmbeddingBags
from fbgemm_gpu.tbe.utils import round_up
from fbgemm_gpu.utils.loader import load_torch_module
from hypothesis import Verbosity

from ..common import gpu_unavailable, open_source, running_in_oss

if not open_source:
    load_torch_module(
        "//deeplearning/fbgemm/fbgemm_gpu:ssd_split_table_batched_embeddings",
    )

MAX_EXAMPLES = 20
default_st: dict[str, Any] = {
    "T": st.integers(min_value=1, max_value=10),
    "D": st.integers(min_value=2, max_value=128),
    "log_E": st.integers(min_value=2, max_value=3),
    "mixed": st.booleans(),
    "weights_precision": st.sampled_from([SparseType.FP32, SparseType.FP16]),
}

default_settings: dict[str, Any] = {
    "verbosity": Verbosity.verbose,
    "max_examples": MAX_EXAMPLES,
    "deadline": None,
}


@unittest.skipIf(*running_in_oss)
@unittest.skipIf(*gpu_unavailable)
class DRAMKVTest(unittest.TestCase):
    def generate_fbgemm_kv_tbe(
        self,
        T: int,
        D: int,
        log_E: int,
        weights_precision: SparseType,
        mixed: bool,
    ) -> tuple[SSDTableBatchedEmbeddingBags, list[int], list[int], int]:
        E = int(10**log_E)
        D = D * 4
        if not mixed:
            Ds = [D] * T
            Es = [E] * T
        else:
            Ds = [
                round_up(np.random.randint(low=int(0.25 * D), high=int(1.0 * D)), 4)
                for _ in range(T)
            ]
            Es = [
                np.random.randint(low=int(0.5 * E), high=int(2.0 * E)) for _ in range(T)
            ]
        max_D = max(Ds)
        dram_kv = torch.classes.fbgemm.DramKVEmbeddingCacheWrapper(
            max_D=max_D,
            uniform_init_lower=-0.1,
            uniform_init_upper=0.1,
            num_shards=8,
            num_threads=32,
            row_storage_bitwidth=weights_precision.bit_rate(),
        )
        return dram_kv, Es, Ds, max_D

    def test_basics(
        self,
    ) -> None:

        T = 3
        D = 1
        log_E = 1
        mixed = True
        weights_precision: SparseType = SparseType.FP32

        dram_kv, Es, Ds, max_D = self.generate_fbgemm_kv_tbe(
            T, D, log_E, weights_precision, mixed
        )
        E = int(10**log_E)
        N = E

        indices = torch.as_tensor(
            np.random.choice(E, replace=False, size=(N,)), dtype=torch.int64
        )
        weights = torch.randn(
            indices.numel(), max_D, dtype=weights_precision.as_dtype()
        )
        count = torch.as_tensor([indices.numel()])

        weights_out = torch.empty_like(weights)

        # pyre-ignore[29]
        dram_kv.set_cuda(indices, weights, count, 1)
        # clone is needed as indices will be updated on get
        # pyre-ignore[29]
        dram_kv.get_cuda(indices.clone(), weights_out, count)
        torch.cuda.synchronize()

        logging.info(f"weights expected {weights=}")
        logging.info(f"weights actual {weights_out=}")
        assert torch.equal(weights, weights_out)

    def test_get_cuda_with_found_mask(self) -> None:
        device = torch.accelerator.current_accelerator()
        embedding_dim = 8
        dram_kv = torch.classes.fbgemm.DramKVEmbeddingCacheWrapper(
            max_D=embedding_dim,
            uniform_init_lower=-0.1,
            uniform_init_upper=0.1,
            num_shards=1,
            num_threads=2,
            row_storage_bitwidth=32,
            disable_random_init=True,
        )
        stored_indices = torch.tensor([1, 2], dtype=torch.int64)
        stored_weights = torch.tensor(
            [[1.0] * embedding_dim, [2.0] * embedding_dim], dtype=torch.float32
        )
        stored_count = torch.tensor([2], dtype=torch.int64)
        dram_kv.set_cuda(stored_indices, stored_weights, stored_count, 1)

        requested_indices = torch.tensor([1, 99, -1, 2, 100], dtype=torch.int64)
        active_count = torch.tensor([4], dtype=torch.int64)
        weights_gpu = torch.ops.fbgemm.new_unified_tensor(
            torch.empty(1, device=device, dtype=torch.float32),
            (requested_indices.numel(), embedding_dim),
            is_host_mapped=True,
        )
        weights_cpu = torch.ops.fbgemm.uvm_to_cpu(weights_gpu)
        weights_cpu.fill_(-7.0)
        found_gpu = torch.ops.fbgemm.new_unified_tensor(
            torch.empty(1, device=device, dtype=torch.uint8),
            (requested_indices.numel(),),
            is_host_mapped=True,
        )
        found_cpu = torch.ops.fbgemm.uvm_to_cpu(found_gpu)
        found_cpu.fill_(7)

        dram_kv.get_cuda_with_found_mask(
            requested_indices, weights_gpu, active_count, found_cpu
        )
        torch.cuda.synchronize()

        expected_weights = torch.full_like(weights_cpu, -7.0)
        expected_weights[0].fill_(1.0)
        expected_weights[3].fill_(2.0)
        torch.testing.assert_close(weights_cpu, expected_weights, rtol=0, atol=0)
        torch.testing.assert_close(
            found_cpu,
            torch.tensor([1, 0, 7, 1, 7], dtype=torch.uint8),
            rtol=0,
            atol=0,
        )

    def test_get_with_found_mask(self) -> None:
        embedding_dim = 8
        dram_kv = torch.classes.fbgemm.DramKVEmbeddingCacheWrapper(
            max_D=embedding_dim,
            uniform_init_lower=-0.1,
            uniform_init_upper=0.1,
            num_shards=2,
            num_threads=2,
            row_storage_bitwidth=32,
            disable_random_init=True,
        )
        dram_kv.set(
            torch.tensor([3, 8], dtype=torch.int64),
            torch.tensor([[0.5] * embedding_dim, [-1.5] * embedding_dim]),
            torch.tensor([2], dtype=torch.int64),
        )
        indices = torch.tensor([8, 41, 3, 5], dtype=torch.int64)
        weights = torch.full((indices.numel(), embedding_dim), 9.0)
        found_mask = torch.full((indices.numel(),), 7, dtype=torch.uint8)

        dram_kv.get_with_found_mask(
            indices=indices,
            weights=weights,
            count=torch.tensor([3], dtype=torch.int64),
            found_mask=found_mask,
        )

        expected_weights = torch.full_like(weights, 9.0)
        expected_weights[0].fill_(-1.5)
        expected_weights[2].fill_(0.5)
        torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
        torch.testing.assert_close(
            found_mask, torch.tensor([1, 0, 1, 7], dtype=torch.uint8), rtol=0, atol=0
        )

    def test_get_cuda_with_found_mask_rejects_random_initialization(self) -> None:
        device = torch.accelerator.current_accelerator()
        embedding_dim = 8
        dram_kv = torch.classes.fbgemm.DramKVEmbeddingCacheWrapper(
            max_D=embedding_dim,
            uniform_init_lower=-0.1,
            uniform_init_upper=0.1,
            num_shards=1,
            num_threads=2,
            row_storage_bitwidth=32,
            disable_random_init=False,
        )
        indices = torch.tensor([1], dtype=torch.int64)
        weights = torch.ops.fbgemm.new_unified_tensor(
            torch.empty(1, device=device, dtype=torch.float32),
            (1, embedding_dim),
            is_host_mapped=True,
        )
        count = torch.tensor([1], dtype=torch.int64)
        found_mask = torch.zeros(1, dtype=torch.uint8)

        with self.assertRaisesRegex(RuntimeError, "random initialization disabled"):
            dram_kv.get_cuda_with_found_mask(indices, weights, count, found_mask)

    def test_initializer(
        self,
    ) -> None:
        weights_precision: SparseType = SparseType.FP32
        emb_dim = 128
        uniform_init_lower = -1
        uniform_init_upper = 1
        dram_kv = torch.classes.fbgemm.DramKVEmbeddingCacheWrapper(
            max_D=emb_dim,
            uniform_init_lower=uniform_init_lower,
            uniform_init_upper=uniform_init_upper,
            num_shards=8,
            num_threads=32,
            row_storage_bitwidth=weights_precision.bit_rate(),
        )

        E = int(10**2)
        N = E

        indices = torch.as_tensor(
            np.random.choice(E, replace=False, size=(N,)), dtype=torch.int64
        )
        weights_out = torch.full(
            (indices.numel(), emb_dim), -2, dtype=weights_precision.as_dtype()
        )
        logging.info(f"weights initial {weights_out=}")

        count = torch.as_tensor([indices.numel()])
        # weights_out = torch.empty_like(weights)
        dram_kv.get_cuda(indices.clone(), weights_out, count)
        torch.cuda.synchronize()

        assert weights_out.size(0) == indices.numel()
        assert weights_out.size(1) == emb_dim
        for i in range(weights_out.shape[0]):
            assert torch.all(
                (weights_out[i] >= uniform_init_lower)
                & (weights_out[i] <= uniform_init_upper)
            ).item()
        logging.info(f"weights initialized {weights_out=}")

    def test_get_ids(self) -> None:
        T = 3
        D = 1
        log_E = 1
        mixed = True
        weights_precision: SparseType = SparseType.FP32

        dram_kv, Es, Ds, max_D = self.generate_fbgemm_kv_tbe(
            T, D, log_E, weights_precision, mixed
        )
        E = int(10**log_E)
        N = E

        indices = torch.as_tensor(
            np.random.choice(E, replace=False, size=(N,)), dtype=torch.int64
        )
        weights = torch.randn(
            indices.numel(), max_D, dtype=weights_precision.as_dtype()
        )
        count = torch.as_tensor([indices.numel()])
        dram_kv.set_cuda(indices, weights, count, 1)
        torch.cuda.synchronize()

        median = torch.median(indices)
        max_val = torch.max(indices)
        filtered_indices_input = indices[(indices >= median) & (indices < max_val)]
        ids_in_range = dram_kv.get_keys_in_range(median, max_val)
        ids_in_range = torch.sort(ids_in_range.flatten()).values

        expected_indicies = torch.sort(filtered_indices_input).values
        logging.info(f"indicies expected: {expected_indicies=}")
        logging.info(f"indicies actual: {ids_in_range=}")
        assert torch.equal(ids_in_range, expected_indicies)
