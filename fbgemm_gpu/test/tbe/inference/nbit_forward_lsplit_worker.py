# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Worker for nbit_forward_lsplit_test.

FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS is read once per process, so the driver runs
this once per value. It always profiles one launch of each nobag kernel and
saves the grid.y each one used. With --outputs it also saves deterministic
nobag forward outputs (BF16 / FP16, and INT4 as raw bytes) for a bitwise
comparison across processes. With --nobag-tests it runs the nobag tests from
nbit_forward_test.py under the split and exits non-zero if any fails.
"""

import argparse
import json
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass

import torch
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    IntNBitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.tbe.config.embedding_config import EmbeddingLocation, PoolingMode

from . import nbit_forward_test

# Substrings of the kernel names in the profiler trace. Every launch of either
# must use the resolved split as grid.y.
GRID_KERNELS: dict[str, str] = {
    "dequant": "_split_embedding_nobag_codegen_forward_",
    "int4_gather": "int4_sequence_output_gather_kernel",
}

# Run as-is with the split in effect. Between them they cover both nobag
# kernels with several bags per table, int32 and int64 indices and offsets,
# pruning, and MANAGED_CACHING with both cache hits and misses.
NOBAG_TESTS: tuple[str, ...] = (
    "test_nbit_forward_gpu_no_cache",
    "test_nbit_forward_gpu_no_cache_nobag_aligned_D",
    "test_nbit_forward_gpu_nobag_cached",
    "test_nbit_forward_gpu_nobag_cache_matches_device_bytewise",
    "test_nbit_forward_gpu_seq_int4",
    "test_nbit_forward_gpu_seq_int4_matches_cpu_bytewise",
    "test_nbit_forward_gpu_seq_int4_pruned_rows_are_zero",
    "test_nbit_forward_gpu_seq_int4_cached",
    "test_nbit_forward_gpu_seq_int4_cache_matches_device_bytewise",
)

# Lengths straddle the slice arithmetic: empty, shorter than the split, either
# side of a power of two, indivisible, and the production per-bag length
# (3373).
BAG_LENGTHS: list[int] = [0, 1, 7, 255, 257, 1000, 3373]

E: int = 4096

# INT4 output skips dequantisation and runs a separate kernel, the INT4 gather.
OUTPUT_DTYPES: tuple[SparseType, ...] = (
    SparseType.BF16,
    SparseType.FP16,
    SparseType.INT4,
)


@dataclass(frozen=True)
class FixedCase:
    name: str
    D: int
    T: int
    bags_per_table: int
    location: EmbeddingLocation
    indices_dtype: torch.dtype
    pruned: bool


# The first two are the production shape (D=512) and a 69-byte INT4 row
# (D=130, not a multiple of 8), which takes the gather's byte-copy branch and a
# different dequant instantiation; one bag per table. The third has several
# bags per table, int64 indices and offsets, pruning, and a cache much smaller
# than the batch, run twice so the forwards see different hit/miss mixes.
FIXED_CASES: tuple[FixedCase, ...] = (
    FixedCase(
        "D512", 512, len(BAG_LENGTHS), 1, EmbeddingLocation.DEVICE, torch.int32, False
    ),
    FixedCase(
        "D130", 130, len(BAG_LENGTHS), 1, EmbeddingLocation.DEVICE, torch.int32, False
    ),
    FixedCase(
        "D160_multibag_int64_pruned_cached",
        160,
        3,
        len(BAG_LENGTHS),
        EmbeddingLocation.MANAGED_CACHING,
        torch.int64,
        True,
    ),
)

CACHED_FORWARDS: int = 2


def _make_op(
    case: FixedCase, output_dtype: SparseType
) -> IntNBitTableBatchedEmbeddingBagsCodegen:
    device = torch.accelerator.current_accelerator()
    rows = torch.arange(E, dtype=torch.int64, device=device)
    # Rows divisible by 5 are pruned; the rest map to a scattered live row.
    remapping = (
        [torch.where(rows % 5 == 0, -1, rows * 7 % E) for _ in range(case.T)]
        if case.pruned
        else None
    )
    op = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=[
            ("", E, case.D, SparseType.INT4, case.location) for _ in range(case.T)
        ],
        pooling_mode=PoolingMode.NONE,
        output_dtype=output_dtype,
        device="cuda",
        index_remapping=remapping,
        use_array_for_index_remapping=True,
        cache_load_factor=0.05,
        indices_dtype=case.indices_dtype,
    )
    op.fill_random_weights()

    # Fixed weights so the split is the only difference between processes.
    # Scale/bias are set explicitly: a byte pattern there can form NaN, and
    # NaN != NaN.
    for t in range(case.T):
        weights, scale, bias = op.split_embedding_weights_with_scale_bias(
            split_scale_bias_mode=2
        )[t]
        assert scale is not None and bias is not None
        # Citrine C3: build the patterns on the weights' device, not on CPU.
        pattern = torch.arange(
            weights.numel(), dtype=torch.int64, device=weights.device
        )
        weights.copy_((pattern % 251).to(torch.uint8).view_as(weights))
        row_f = torch.arange(E, dtype=torch.float32, device=scale.device).view(-1, 1)
        scale.copy_(((row_f % 7 + 1) / 64).to(torch.float16))
        bias.copy_(((row_f % 13 - 6) / 8).to(torch.float16))
    if case.location == EmbeddingLocation.MANAGED_CACHING:
        op.reset_cache_states()
    return op


def _inputs(case: FixedCase) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.accelerator.current_accelerator()
    num_bags = case.T * case.bags_per_table
    # Rotate the lengths so each table gets a different mix.
    lengths = torch.tensor(
        [BAG_LENGTHS[i % len(BAG_LENGTHS)] for i in range(num_bags)],
        dtype=case.indices_dtype,
        device=device,
    )
    offsets = torch.zeros(num_bags + 1, dtype=case.indices_dtype, device=device)
    offsets[1:] = torch.cumsum(lengths, dim=0)
    total_L = int(offsets[-1].item())
    # 7919 is coprime with E, so the indices scatter across every row.
    indices = (torch.arange(total_L, dtype=torch.int64, device=device) * 7919 % E).to(
        case.indices_dtype
    )
    return indices, offsets


def _output_bytes(out: torch.Tensor, D: int, output_dtype: SparseType) -> torch.Tensor:
    if output_dtype != SparseType.INT4:
        return out.cpu()
    # No tensor view can read packed INT4, so return the bytes behind it: one
    # row of fp16 scale, fp16 bias and D / 2 nibble bytes per index.
    num_bytes = out.shape[0] * (D // 2 + 4)
    raw = torch.empty(0, dtype=torch.uint8, device=out.device)
    raw.set_(out.untyped_storage(), 0, (num_bytes,), (1,))
    return raw.cpu()


def _fixed_outputs() -> dict[str, torch.Tensor]:
    outputs: dict[str, torch.Tensor] = {}
    for case in FIXED_CASES:
        indices, offsets = _inputs(case)
        cached = case.location == EmbeddingLocation.MANAGED_CACHING
        for output_dtype in OUTPUT_DTYPES:
            op = _make_op(case, output_dtype)
            for i in range(CACHED_FORWARDS if cached else 1):
                key = f"{case.name}_{output_dtype.name}"
                if cached:
                    key += f"_forward{i}"
                outputs[key] = _output_bytes(op(indices, offsets), case.D, output_dtype)
    return outputs


def _observed_grid_y() -> dict[str, list[int]]:
    """grid.y of every launch of each GRID_KERNELS kernel in one forward each.

    prof.events() does not carry launch geometry, so read `args.grid` from the
    exported chrome trace.
    """
    case = FIXED_CASES[1]
    indices, offsets = _inputs(case)
    ops = [_make_op(case, dtype) for dtype in (SparseType.BF16, SparseType.INT4)]
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for op in ops:
            op(indices, offsets)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "trace.json")
        prof.export_chrome_trace(path)
        with open(path) as f:
            events = json.load(f)["traceEvents"]
    grid_y: dict[str, list[int]] = {family: [] for family in GRID_KERNELS}
    for e in events:
        if e.get("cat") != "kernel":
            continue
        for family, substring in GRID_KERNELS.items():
            if substring in e.get("name", ""):
                grid_y[family].append(int(e["args"]["grid"][1]))
    return grid_y


def _run_nobag_tests() -> bool:
    suite = unittest.TestSuite(
        nbit_forward_test.NBitFowardTest(name) for name in NOBAG_TESTS
    )
    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2)
    return runner.run(suite).wasSuccessful()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_path")
    parser.add_argument("--outputs", action="store_true")
    parser.add_argument("--nobag-tests", action="store_true")
    args = parser.parse_args()

    result: dict[str, object] = {"grid_y": _observed_grid_y()}
    if args.outputs:
        result["outputs"] = _fixed_outputs()
    torch.save(result, args.out_path)
    if args.nobag_tests and not _run_nobag_tests():
        sys.exit(1)
