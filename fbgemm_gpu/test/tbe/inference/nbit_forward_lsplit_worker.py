# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

# Worker for nbit_forward_lsplit_test: saves deterministic int4-weight nobag
# forward outputs (BF16 / FP16, and INT4 as raw bytes) to argv[1].
import sys

import torch
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    IntNBitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.tbe.config.embedding_config import EmbeddingLocation, PoolingMode

# One bag per table. Lengths straddle the slice arithmetic: empty, shorter than
# the split, either side of a power of two, indivisible, and the production
# per-bag length (3373).
BAG_LENGTHS: list[int] = [0, 1, 7, 255, 257, 1000, 3373]

E: int = 4096

# 130 is not a multiple of 8, so it dispatches a different kernel instantiation.
DIMS: tuple[int, ...] = (512, 130)

# INT4 output skips dequantisation and runs a separate kernel, the INT4 gather.
OUTPUT_DTYPES: tuple[SparseType, ...] = (
    SparseType.BF16,
    SparseType.FP16,
    SparseType.INT4,
)


def _forward(D: int, output_dtype: SparseType) -> torch.Tensor:
    T = len(BAG_LENGTHS)
    op = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=[
            ("", E, D, SparseType.INT4, EmbeddingLocation.DEVICE) for _ in range(T)
        ],
        pooling_mode=PoolingMode.NONE,
        output_dtype=output_dtype,
        device="cuda",
    )
    op.fill_random_weights()

    # Fixed weights so the split is the only difference between processes.
    # Scale/bias are set explicitly: a byte pattern there can form NaN, and
    # NaN != NaN.
    for t in range(T):
        weights, scale, bias = op.split_embedding_weights_with_scale_bias(
            split_scale_bias_mode=2
        )[t]
        assert scale is not None and bias is not None
        # Citrine C3: build the patterns on the weights' device, not on CPU.
        pattern = torch.arange(
            weights.numel(), dtype=torch.int64, device=weights.device
        )
        weights.copy_((pattern % 251).to(torch.uint8).view_as(weights))
        rows = torch.arange(E, dtype=torch.float32, device=scale.device).view(-1, 1)
        scale.copy_(((rows % 7 + 1) / 64).to(torch.float16))
        bias.copy_(((rows % 13 - 6) / 8).to(torch.float16))

    device = torch.accelerator.current_accelerator()
    lengths = torch.tensor(BAG_LENGTHS, dtype=torch.int32, device=device)
    offsets = torch.zeros(T + 1, dtype=torch.int32, device=device)
    offsets[1:] = torch.cumsum(lengths, dim=0)
    total_L = sum(BAG_LENGTHS)

    # 7919 is coprime with E, so the indices scatter across every row.
    indices = ((torch.arange(total_L, dtype=torch.int64, device=device) * 7919) % E).to(
        torch.int32
    )

    out = op(indices, offsets)
    if output_dtype != SparseType.INT4:
        return out
    # No tensor view can read packed INT4, so return the bytes behind it: one
    # row of fp16 scale, fp16 bias and D / 2 nibble bytes per index.
    num_bytes = total_L * (D // 2 + 4)
    raw = torch.empty(0, dtype=torch.uint8, device=out.device)
    raw.set_(out.untyped_storage(), 0, (num_bytes,), (1,))
    return raw.clone()


def main() -> None:
    out_path = sys.argv[1]
    outputs = {
        f"D{D}_{dtype.name}": _forward(D, dtype).cpu()
        for D in DIMS
        for dtype in OUTPUT_DTYPES
    }
    torch.save(outputs, out_path)


if __name__ == "__main__":
    main()
