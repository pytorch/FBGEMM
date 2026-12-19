# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

# Worker for nbit_forward_threading_test: builds a deterministic CPU int-nbit TBE op
# and writes its forward output to the path given as argv[1]. The driver runs this
# under different FBGEMM_TBE_MAX_NUM_THREADS / FBGEMM_TBE_MIN_TABLES_PER_THREAD env values (read once,
# at the first kernel call, hence a separate process per setting) and checks the
# outputs are bitwise identical -- i.e. table-threading does not change the result.
import json
import os
import sys
from typing import Any, Callable

import torch
from fbgemm_gpu.config import FeatureGate, FeatureGateName
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    IntNBitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.tbe.config.embedding_config import EmbeddingLocation, PoolingMode
from torch.autograd.profiler_util import FunctionEvent


def _fill_random_weights(cc: IntNBitTableBatchedEmbeddingBagsCodegen) -> None:
    """fill_random_weights() only fills the quantized row bytes; the per-row
    fp16 scale/bias stay zero, which makes every forward output zero and every
    bitwise comparison vacuous. Give them small deterministic non-zero values."""
    cc.fill_random_weights()
    for _, scale_bias in cc.split_embedding_weights():
        if scale_bias is not None:
            scale_bias.view(torch.float16).copy_(
                (torch.rand(scale_bias.shape[0], 2) * 0.01 + 0.001).half()
            )


def _fill_float_weights(
    cc: IntNBitTableBatchedEmbeddingBagsCodegen,
    specs: list[tuple[str, int, int, SparseType, EmbeddingLocation]],
) -> None:
    """Random bytes in FP8/FP16/FP32 tables include NaN and Inf; replace them
    with small finite values."""
    for (_, rows, dim, weight_ty, _), (weights, _) in zip(
        specs, cc.split_embedding_weights()
    ):
        if weight_ty == SparseType.FP16:
            weights.view(torch.float16).copy_((torch.rand(rows, dim) * 0.01).half())
        elif weight_ty == SparseType.FP32:
            weights.view(torch.float32).copy_(torch.rand(rows, dim) * 0.01)
        elif weight_ty == SparseType.FP8:
            # Sign 0 and a small exponent field: finite for any exponent bias.
            weights.copy_(torch.randint(0, 0x30, (rows, dim), dtype=torch.uint8))


def _pooled() -> torch.Tensor:
    # T=40 > the default threading onset (2*G = 32 at G=16), so even the
    # default-granularity arm (FBGEMM_TBE_MAX_NUM_THREADS=2, no FBGEMM_TBE_MIN_TABLES_PER_THREAD)
    # genuinely spawns threads rather than falling back to the serial path.
    T, E, D, B, L = 40, 1000, 16, 8, 6

    # Deterministic weights: same seed + same torch build => identical across the
    # worker processes the driver spawns, so the only variable is the thread count.
    torch.manual_seed(0)
    cc = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=[("", E, D, SparseType.INT8, EmbeddingLocation.HOST)] * T,
        pooling_mode=PoolingMode.SUM,
        device="cpu",
        output_dtype=SparseType.FP16,
    )
    _fill_random_weights(cc)

    # Deterministic indices/offsets (no RNG): T*B bags, each pooling L indices.
    indices = (torch.arange(T * B * L) % E).to(torch.int32)
    offsets = (torch.arange(T * B + 1) * L).to(torch.int32)
    return cc(indices, offsets)


def _nobag_skewed(
    output_dtype: SparseType = SparseType.INT4,
    index_dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    """INT4-weight sequence (NOBAG) TBE where one table carries ~85% of the
    lookups.

    This is the shape row chunking exists for: parallelising over tables caps
    the speedup at sum(rows)/max(rows) ~= 1.17 here, so the scheduler must split
    table 0's row range. Counts are well above MIN_CHUNK_ROWS (1024) and
    MIN_ROWS_PER_THREAD (4096) so chunking actually engages rather than falling
    back to the serial path.

    `output_dtype` and `index_dtype` are parametrised because the row-chunk
    scheduler runs for every NOBAG output except INT8: the INT4 fast path
    ignores offsets, but a floating output (FP16) consumes the synthesised
    unit-stride chunk offsets, and int64 indices/offsets hit the other
    generated kernel instantiation. All must stay bitwise identical to serial.
    """
    T, E, D, B = 8, 4096, 64, 4
    counts = [20000] + [500] * (T - 1)

    torch.manual_seed(0)
    cc = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=[("", E, D, SparseType.INT4, EmbeddingLocation.HOST)] * T,
        pooling_mode=PoolingMode.NONE,
        output_dtype=output_dtype,
        device="cpu",
        # int4 NOBAG output is only well-defined at row_alignment=1
        row_alignment=1,
    )
    _fill_random_weights(cc)

    # Deterministic indices (no RNG); a stride coprime with E scatters them.
    idx_parts, all_lengths = [], []
    for c in counts:
        idx_parts.append(((torch.arange(c) * 7919) % E).to(index_dtype))
        base, rem = divmod(c, B)
        lengths = torch.full((B,), base, dtype=index_dtype)
        lengths[:rem] += 1
        all_lengths.append(lengths)
    indices = torch.cat(idx_parts)
    offsets = torch.cat(
        [
            torch.zeros(1, dtype=index_dtype),
            torch.cumsum(torch.cat(all_lengths), 0).to(index_dtype),
        ]
    )
    return cc(indices, offsets)


def _serializable(t: torch.Tensor) -> torch.Tensor:
    """INT4 output comes back as quint4x2, which cannot be pickled (its
    quantizer is UnknownQuantizer). Hand back a flat uint8 view of the same
    bytes -- which is exactly what a bitwise comparison wants anyway."""
    t = t.cpu()
    if t.dtype in (torch.quint4x2, torch.quint2x4):
        return torch.empty(0, dtype=torch.uint8).set_(t.untyped_storage()).clone()
    return t


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Same shape, dtype and bytes (torch.equal treats NaN as unequal to
    itself and -0.0 as equal to 0.0)."""
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.contiguous().view(-1).view(torch.uint8),
            b.contiguous().view(-1).view(torch.uint8),
        )
    )


def _pooled_bags(
    pooling_mode: PoolingMode = PoolingMode.SUM,
    weighted: bool = False,
    T: int = 4,
    B: int = 1023,
    pad_total_D: int = 0,
    output_dtype: SparseType = SparseType.FP16,
    index_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, dict[str, Any]]:
    # Few tables, many bags: table-level parallelism alone tops out at T=4
    # threads here, so anything beyond that comes from the bag-chunked
    # scheduler. _pooled() cannot cover this -- at B=8 the chunk grain exceeds
    # the batch, every table stays one work item and bag splitting never runs.
    #
    # B=1023: every table's last chunk is ragged (1/3/7 bags at 2/4/8 threads).
    #
    # Bag lengths are deliberately NON-UNIFORM and include empty bags. With a
    # constant L a wrong per-chunk index_size can still land on the right
    # answer, because offsets[n_bags] - offsets[0] and n_bags * L agree; varying
    # them makes the offset rebasing load bearing. Empty bags must still come
    # out as zeros: the kernel writes them, with no pre-zero.
    #
    # `weighted` passes per-sample weights, which each chunk reads from its own
    # rebased offset. B=1 with many tables is the read-only shape that must stay
    # serial when bag parallelism is on.
    #
    # `pad_total_D` widens total_D past D_offsets[T]; only the up-front fill
    # zeroes those columns. Also returns which paths ran (see _prefetch_case).
    E, D = 1000, 16

    torch.manual_seed(0)
    cc = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=[("", E, D, SparseType.INT8, EmbeddingLocation.HOST)] * T,
        pooling_mode=pooling_mode,
        device="cpu",
        output_dtype=output_dtype,
    )
    _fill_random_weights(cc)
    cc.total_D += pad_total_D

    lengths = (torch.arange(T * B) % 9).to(index_dtype)
    offsets = torch.cat(
        [torch.zeros(1, dtype=index_dtype), lengths.cumsum(0).to(index_dtype)]
    )
    indices = (torch.arange(int(offsets[-1].item())) * 7 % E).to(index_dtype)
    per_sample_weights = (
        torch.rand(indices.numel(), dtype=torch.float32) if weighted else None
    )
    return _prefetch_case(
        lambda: cc(indices, offsets, per_sample_weights), indices, offsets, B
    )


# (table count, dim, weight type) of the 467 request-only tables of an ads
# ranking model whose B=1 lookups are what cross-table prefetch is for. Five of
# them are shared by several features each, giving 511 features.
_RO_TABLE_MIX: list[tuple[int, int, SparseType]] = [
    (273, 128, SparseType.INT8),
    (117, 128, SparseType.INT4),
    (50, 12, SparseType.INT8),
    (7, 48, SparseType.INT8),
    (6, 12, SparseType.INT4),
    (5, 640, SparseType.INT4),
    (4, 512, SparseType.INT4),
    (2, 640, SparseType.INT8),
    (1, 768, SparseType.INT4),
    (1, 512, SparseType.INT8),
    (1, 4, SparseType.FP16),
]
_RO_EXTRA_FEATURES_PER_SHARED_TABLE: list[int] = [13, 13, 11, 4, 3]


def _pooled_request_only(
    B: int = 1,
    output_dtype: SparseType = SparseType.BF16,
    index_dtype: torch.dtype = torch.int32,
    weighted: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """The request-only lookup shape: hundreds of tables of mixed width and
    weight type, a few shared by several features, B=1, most bags empty and the
    rest a few dozen ids long. Rows are scaled down; ids are deterministic."""
    specs = []
    for count, dim, weight_ty in _RO_TABLE_MIX:
        for _ in range(count):
            rows = 500 + (len(specs) * 7919) % 1500
            specs.append(("", rows, dim, weight_ty, EmbeddingLocation.HOST))
    feature_table_map = list(range(len(specs)))
    first_int4_d128 = _RO_TABLE_MIX[0][0]
    for i, extra in enumerate(_RO_EXTRA_FEATURES_PER_SHARED_TABLE):
        for j in range(extra):
            feature_table_map.insert(37 * (i + 1) + 5 * j, first_int4_d128 + i)
    T = len(feature_table_map)

    torch.manual_seed(0)
    cc = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=specs,
        feature_table_map=feature_table_map,
        pooling_mode=PoolingMode.SUM,
        device="cpu",
        output_dtype=output_dtype,
        row_alignment=1,
    )
    _fill_random_weights(cc)
    _fill_float_weights(cc, specs)

    lengths, idx_parts = [], []
    for f in range(T):
        rows = specs[feature_table_map[f]][1]
        for b in range(B):
            if (f * 7 + b * 3) % 5 < 3:
                n = 0
            elif f % 97 == 0:
                n = 242
            else:
                n = (f * 13 + b * 5) % 40 + 1
            lengths.append(n)
            idx_parts.append((torch.arange(n) * 7919 + f * 104729 + b) % rows)
    offsets = torch.cat(
        [
            torch.zeros(1, dtype=index_dtype),
            torch.tensor(lengths).cumsum(0).to(index_dtype),
        ]
    )
    indices = torch.cat(idx_parts).to(index_dtype)
    per_sample_weights = torch.rand(indices.numel()) if weighted else None
    return _prefetch_case(
        lambda: cc(indices, offsets, per_sample_weights), indices, offsets, B
    )


# (weight type, dims) of the tables of _pooled_weight_types: every weight type
# the CPU lookup dispatches on.
_WEIGHT_TYPE_TABLES: list[tuple[SparseType, list[int]]] = [
    (SparseType.INT2, [16, 64]),
    (SparseType.INT4, [8, 40]),
    (SparseType.INT8, [4, 36]),
    (SparseType.FP8, [12, 20]),
    (SparseType.FP16, [8, 24]),
    (SparseType.FP32, [4, 16]),
]


def _ragged_lookup(
    feature_rows: list[int], B: int, index_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic indices and offsets for B bags per feature, of 0 to 6 valid
    ids each; feature_rows[f] is the row count of feature f's table."""
    lengths, idx_parts = [], []
    for f, rows in enumerate(feature_rows):
        for b in range(B):
            n = (f * 5 + b * 3) % 7
            lengths.append(n)
            idx_parts.append((torch.arange(n) * 7919 + f * 104729 + b) % rows)
    offsets = torch.cat(
        [
            torch.zeros(1, dtype=index_dtype),
            torch.tensor(lengths).cumsum(0).to(index_dtype),
        ]
    )
    return torch.cat(idx_parts).to(index_dtype), offsets


def _pooled_weight_types(weighted: bool) -> tuple[torch.Tensor, dict[str, Any]]:
    """Two tables of each weight type, B=2, one table shared by two features."""
    specs = []
    for weight_ty, dims in _WEIGHT_TYPE_TABLES:
        for dim in dims:
            specs.append(
                ("", 300 + 37 * len(specs), dim, weight_ty, EmbeddingLocation.HOST)
            )
    feature_table_map = list(range(len(specs)))
    feature_table_map.insert(3, 0)

    torch.manual_seed(0)
    cc = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=specs,
        feature_table_map=feature_table_map,
        pooling_mode=PoolingMode.SUM,
        device="cpu",
        output_dtype=SparseType.FP16,
    )
    _fill_random_weights(cc)
    _fill_float_weights(cc, specs)
    B = 2
    indices, offsets = _ragged_lookup(
        [specs[t][1] for t in feature_table_map],
        B,
        torch.int32 if weighted else torch.int64,
    )
    per_sample_weights = torch.rand(indices.numel()) if weighted else None
    return _prefetch_case(
        lambda: cc(indices, offsets, per_sample_weights), indices, offsets, B
    )


def _pooled_pruned() -> tuple[torch.Tensor, dict[str, Any]]:
    """INT4/INT8 tables with index remapping (pruning) and 16-byte row
    alignment. Every fourth raw id maps to -1, which the lookup skips and the
    prefetch must not hint."""
    E, B = 64, 2
    specs = [
        ("", E, 16, weight_ty, EmbeddingLocation.HOST)
        for weight_ty in [SparseType.INT4, SparseType.INT8] * 2
    ]
    remapping = torch.tensor(
        [-1 if i % 4 == 0 else i // 2 for i in range(E)], dtype=torch.int32
    )

    torch.manual_seed(0)
    cc = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=specs,
        index_remapping=[remapping] * len(specs),
        pooling_mode=PoolingMode.SUM,
        device="cpu",
        output_dtype=SparseType.FP32,
        row_alignment=16,
    )
    _fill_random_weights(cc)
    indices, offsets = _ragged_lookup([E] * len(specs), B, torch.int32)
    # Every table shares the remapping, so these are the ids the op receives.
    remapped = remapping[indices.long()]
    return _prefetch_case(lambda: cc(indices, offsets), remapped, offsets, B)


def _int8_rows(num_rows: int, dim: int) -> torch.Tensor:
    """num_rows INT8 rows of `dim` values, each led by its fp16 scale and bias
    (the layout of the module's CPU lookups: scale_bias_last=False)."""
    scale_bias = (torch.rand(num_rows, 2) * 0.01 + 0.001).half().view(torch.uint8)
    values = torch.randint(0, 256, (num_rows, dim), dtype=torch.uint8)
    return torch.cat([scale_bias, values], dim=1).flatten()


def _shorten(t: torch.Tensor) -> None:
    """Reallocate `t`'s storage one element short of its shape, as a smaller
    untyped_storage().resize_() leaves a tensor: its last element is no longer
    backed, and ASAN reports a read of it."""
    t.untyped_storage().resize_((t.numel() - 1) * t.element_size())


def _int8_lookup(
    host_weights: torch.Tensor,
    uvm_weights: torch.Tensor,
    placements: list[EmbeddingLocation],
    weights_offsets: list[int],
    indices: torch.Tensor,
    offsets: torch.Tensor,
    shorten: str | None = None,
) -> torch.Tensor:
    """The CPU lookup op on hand-built D=4 INT8 tables (8-byte rows), called as
    the module calls it, with FP32 output. `shorten` names a tensor argument
    to _shorten first."""
    T = len(placements)
    args: dict[str, Any] = {
        "dev_weights": host_weights,
        "uvm_weights": uvm_weights,
        "weights_placements": torch.tensor(
            [int(p) for p in placements], dtype=torch.int32
        ),
        "weights_offsets": torch.tensor(weights_offsets, dtype=torch.int64),
        "weights_tys": torch.full((T,), SparseType.INT8.as_int(), dtype=torch.uint8),
        "D_offsets": torch.arange(T + 1, dtype=torch.int32) * 4,
        "total_D": 4 * T,
        "max_int2_D": 0,
        "max_int4_D": 0,
        "max_int8_D": 4,
        "max_float16_D": 0,
        "max_float32_D": 0,
        "indices": indices,
        "offsets": offsets,
        "pooling_mode": int(PoolingMode.SUM),
        "indice_weights": None,
        "output_dtype": SparseType.FP32.as_int(),
        "lxu_cache_weights": None,
        "lxu_cache_locations": None,
        "row_alignment": 1,
    }
    if shorten is not None:
        _shorten(args[shorten])
    return torch.ops.fbgemm.int_nbit_split_embedding_codegen_lookup_function(**args)


def _pooled_placements() -> tuple[torch.Tensor, dict[str, Any]]:
    """Tables in both weights buffers at interleaved offsets: HOST at 0 and 32
    of a 48-byte dev buffer, MANAGED at 0 and 16 of a 24-byte uvm buffer. The
    lookup ends a table at the next offset of either buffer, so the MANAGED
    table at 16 ends at 32, past the end of its buffer: the prefetch hints its
    row 0, the only one inside the buffer. The HOST table at 0 ends at 16, so
    the lookup accepts ids 0 and 1 only."""
    torch.manual_seed(0)
    host_weights = torch.cat([_int8_rows(4, 4), _int8_rows(2, 4)])
    uvm_weights = torch.cat([_int8_rows(2, 4), _int8_rows(1, 4)])
    placements = [
        EmbeddingLocation.HOST,
        EmbeddingLocation.MANAGED,
        EmbeddingLocation.HOST,
        EmbeddingLocation.MANAGED,
    ]
    # B=2; the MANAGED table at 16 gets only id 0, its one real row (the
    # lookup would read id 1 past the end of the buffer).
    B = 2
    indices = torch.tensor([0, 1, 1, 1, 0, 1, 1, 0, 0, 0])
    offsets = torch.tensor([0, 2, 3, 4, 6, 6, 8, 9, 10])
    return _prefetch_case(
        lambda: _int8_lookup(
            host_weights, uvm_weights, placements, [0, 0, 32, 16], indices, offsets
        ),
        indices,
        offsets,
        B,
        table_rows=[2, 2, 2, 1],
    )


def _pooled_int4_gpu_rounding() -> tuple[torch.Tensor, dict[str, Any]]:
    """The GPU-compatible INT4 CPU op: INT4 tables go through its GPU-rounding
    kernel, the other tables through the regular ones."""
    specs = [
        ("", 200 + 31 * i, dim, weight_ty, EmbeddingLocation.HOST)
        for i, (weight_ty, dim) in enumerate(
            [
                (SparseType.INT4, 16),
                (SparseType.INT8, 8),
                (SparseType.INT4, 32),
                (SparseType.FP16, 8),
                (SparseType.INT4, 8),
            ]
        )
    ]
    torch.manual_seed(0)
    cc = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=specs,
        pooling_mode=PoolingMode.SUM,
        device="cpu",
        output_dtype=SparseType.FP32,
    )
    _fill_random_weights(cc)
    _fill_float_weights(cc, specs)
    B = 2
    indices, offsets = _ragged_lookup([spec[1] for spec in specs], B, torch.int64)
    return _prefetch_case(
        lambda: torch.ops.fbgemm.int_nbit_split_embedding_codegen_lookup_function_epo_gpu_compatible_cpu(
            dev_weights=cc.weights_host,
            uvm_weights=cc.weights_uvm,
            weights_placements=cc.weights_placements,
            weights_offsets=cc.weights_offsets,
            weights_tys=cc.weights_tys,
            D_offsets=cc.D_offsets,
            total_D=cc.total_D,
            max_int2_D=cc.max_int2_D,
            max_int4_D=cc.max_int4_D,
            max_int8_D=cc.max_int8_D,
            max_float16_D=cc.max_float16_D,
            max_float32_D=cc.max_float32_D,
            indices=indices,
            offsets=offsets,
            pooling_mode=int(PoolingMode.SUM),
            indice_weights=None,
            output_dtype=cc.output_dtype,
            lxu_cache_weights=None,
            lxu_cache_locations=None,
            row_alignment=cc.row_alignment,
        ),
        indices,
        offsets,
        B,
    )


def _pooled_int8_module(
    num_tables: int, indices: torch.Tensor, offsets: torch.Tensor
) -> tuple[torch.Tensor, dict[str, Any]]:
    """num_tables INT8 tables of 100 rows, one lookup with B=1."""
    torch.manual_seed(0)
    cc = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=[("", 100, 16, SparseType.INT8, EmbeddingLocation.HOST)]
        * num_tables,
        pooling_mode=PoolingMode.SUM,
        device="cpu",
        output_dtype=SparseType.FP32,
    )
    _fill_random_weights(cc)
    return _prefetch_case(lambda: cc(indices, offsets), indices, offsets, 1)


def _prefetch_layouts() -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Lookups whose cross-table prefetch passes the driver checks: every
    weight type, weighted and not, pruning, both weights buffers, the INT4
    GPU-rounding op, one table, and no indices at all."""
    cases: dict[str, Callable[[], tuple[torch.Tensor, dict[str, Any]]]] = {
        "weight_types": lambda: _pooled_weight_types(weighted=False),
        "weight_types_weighted": lambda: _pooled_weight_types(weighted=True),
        "pruned": _pooled_pruned,
        "placements": _pooled_placements,
        "int4_gpu_rounding": _pooled_int4_gpu_rounding,
        "single_table": lambda: _pooled_int8_module(
            1,
            torch.tensor([3, 1, 4], dtype=torch.int32),
            torch.tensor([0, 3], dtype=torch.int32),
        ),
        "no_indices": lambda: _pooled_int8_module(
            3,
            torch.tensor([], dtype=torch.int32),
            torch.zeros(4, dtype=torch.int32),
        ),
    }
    outputs, infos = {}, {}
    for name, case in cases.items():
        outputs[name], infos[name] = case()
    return outputs, infos


# Rows per table of the hand-built INT8 tables of _prefetch_bounds.
_BOUNDS_ROWS = 3


def _bounds_case(
    weights_offsets: list[int],
    offsets: list[int],
    indices: list[int],
    index_dtype: torch.dtype,
    table_rows: list[int] | None,
    placements: list[EmbeddingLocation] | None = None,
    shorten: str | None = None,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """One lookup on INT8 tables (8-byte rows) at weights_offsets of a host
    buffer of 2 * _BOUNDS_ROWS rows, all HOST unless placements says otherwise,
    with the tensor argument `shorten` names shortened (_shorten). table_rows
    is None when the op must raise; then the output is None and the info holds
    the first line of the error."""
    torch.manual_seed(0)
    host_weights = _int8_rows(2 * _BOUNDS_ROWS, 4)
    index_tensor = torch.tensor(indices, dtype=index_dtype)
    offset_tensor = torch.tensor(offsets, dtype=index_dtype)
    info: dict[str, Any] = {"expect_error": table_rows is None, "error": None}
    try:
        out, paths = _profile_paths(
            lambda: _int8_lookup(
                host_weights,
                torch.empty(0, dtype=torch.uint8),
                placements or [EmbeddingLocation.HOST] * len(weights_offsets),
                weights_offsets,
                index_tensor,
                offset_tensor,
                shorten,
            )
        )
    except RuntimeError as e:
        info["error"] = str(e).splitlines()[0]
        return None, info
    info["prefetch_hints"] = paths["prefetch_hints"]
    if table_rows is not None:
        B = (len(offsets) - 1) // len(weights_offsets)
        info["expected_hints"] = _expected_hints(
            index_tensor, offset_tensor, B, table_rows
        )
    return out, info


def _prefetch_bounds() -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Malformed or out-of-range input, including tensors whose storage is
    shorter than their shape, for int32 and int64 indices. Where the op
    raises, it must raise the same error with prefetch on; where it does not,
    the prefetch may hint only real rows."""
    outputs, infos = {}, {}
    for index_dtype in (torch.int32, torch.int64):
        largest = torch.iinfo(index_dtype).max
        first_missing_row = _BOUNDS_ROWS
        two_tables = [0, 8 * _BOUNDS_ROWS]
        rows = [_BOUNDS_ROWS, _BOUNDS_ROWS]
        cases = {
            # Table 0's only id is past its end, so the op raises at table 0.
            # The later offsets are malformed: B=1, T=2 offsets that claim two
            # ids for a one-id list, a negative boundary, the largest boundary.
            "offsets_past_indices": (two_tables, [0, 1, 2], [first_missing_row], None),
            "negative_boundary": (two_tables, [0, 1, -1], [first_missing_row], None),
            "largest_boundary": (
                two_tables,
                [0, 1, largest],
                [first_missing_row],
                None,
            ),
            # Table 1 holds its last row, its first missing row or the largest id.
            "last_row": (two_tables, [0, 1, 2], [0, _BOUNDS_ROWS - 1], rows),
            "first_missing_row": (two_tables, [0, 1, 2], [0, first_missing_row], None),
            "largest_id": (two_tables, [0, 1, 2], [0, largest], None),
            # Table 1 sits at the end of the buffer, so it has no rows (and an
            # empty bag).
            "zero_row_table": (
                [0, 16 * _BOUNDS_ROWS, 8 * _BOUNDS_ROWS],
                [0, 1, 1, 2],
                [0, 1],
                [_BOUNDS_ROWS, 0, _BOUNDS_ROWS],
            ),
            "no_indices": (two_tables, [0, 0, 0], [], rows),
        }
        dtype_name = str(index_dtype).removeprefix("torch.")
        for name, (weights_offsets, offsets, indices, table_rows) in cases.items():
            case = f"{name}_{dtype_name}"
            out, infos[case] = _bounds_case(
                weights_offsets, offsets, indices, index_dtype, table_rows
            )
            if out is not None:
                outputs[case] = out
        # Table 0 is on DEVICE, which the op rejects before it reads table 0's
        # weights; table 1 is valid. Nothing may run ahead of that error.
        _, infos[f"device_table_first_{dtype_name}"] = _bounds_case(
            two_tables,
            [0, 1, 2],
            [0, _BOUNDS_ROWS - 1],
            index_dtype,
            None,
            placements=[EmbeddingLocation.DEVICE, EmbeddingLocation.HOST],
        )
        # Table 0's only id is past its end, so the op raises at table 0, and
        # one tensor's storage is reallocated one element short of its shape:
        # the last placement (table 1's bag is empty), the terminal offset or
        # table 1's id. Only a prefetch pass would read that element.
        for shorten, short_offsets, short_indices in (
            ("weights_placements", [0, 1, 1], [first_missing_row]),
            ("offsets", [0, 1, 2], [first_missing_row, 0]),
            ("indices", [0, 1, 2], [first_missing_row, 0]),
        ):
            _, infos[f"short_{shorten}_{dtype_name}"] = _bounds_case(
                two_tables,
                short_offsets,
                short_indices,
                index_dtype,
                None,
                shorten=shorten,
            )
    return outputs, infos


# The event the op emits after each cross-table prefetch pass when it runs
# under the profiler; its kwinput "hints" is the pass's hint count.
_PREFETCH_MARKER = "fbgemm::tbe_cpu_cross_table_prefetch"


def _profile_paths(
    forward: Callable[[], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run `forward`, then again under the profiler, and require the same bits
    from both. Report whether the profiled call ran the up-front aten::fill_,
    whether it took the flattened path, and the hint count of each cross-table
    prefetch pass (the op counts hints only under the profiler)."""
    out = forward()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        # Records event kwinputs, where the prefetch hint counts are.
        record_shapes=True,
    ) as prof:
        profiled = forward()
    if not _same_bits(profiled, out):
        raise AssertionError("the profiled call changed the output")

    def inside_lookup(e: FunctionEvent) -> bool:
        p = e.cpu_parent
        while p is not None:
            if "int_nbit_split_embedding" in p.name:
                return True
            p = p.cpu_parent
        return False

    events = prof.events()
    return out, {
        "fill": any(e.name == "aten::fill_" and inside_lookup(e) for e in events),
        "flattened": any(e.name == "fbgemm::tbe_cpu_flattened_bags" for e in events),
        "prefetch_hints": [
            int(e.kwinputs["hints"]) for e in events if e.name == _PREFETCH_MARKER
        ],
    }


def _expected_hints(
    indices: torch.Tensor,
    offsets: torch.Tensor,
    B: int,
    table_rows: list[int] | None = None,
) -> list[int]:
    """The markers one serial lookup reports with K = the env value: none if K
    is 0 or there is one table, else one with the number of ids a pass hints.
    Before table t runs, the pass covers the index positions up to K past t's
    end (never past the last table's), each once, and hints an id if it is a
    row of its table: below table_rows[t], or any id >= 0 if table_rows is
    None."""
    K = int(os.environ.get("FBGEMM_TBE_CROSS_TABLE_PREFETCH") or 0)
    bounds = offsets[::B].tolist()
    T = len(bounds) - 1
    if K == 0 or T < 2:
        return []
    covered = set()
    for end in bounds[1:]:
        covered.update(range(end, min(end + K, bounds[-1])))
    ids = indices.tolist()
    hints = 0
    for t in range(T):
        rows = sys.maxsize if table_rows is None else table_rows[t]
        hints += sum(
            p in covered and 0 <= ids[p] < rows for p in range(bounds[t], bounds[t + 1])
        )
    return [hints]


def _prefetch_case(
    forward: Callable[[], torch.Tensor],
    indices: torch.Tensor,
    offsets: torch.Tensor,
    B: int,
    table_rows: list[int] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """_profile_paths, plus the markers a serial lookup should report."""
    out, info = _profile_paths(forward)
    info["expected_hints"] = _expected_hints(indices, offsets, B, table_rows)
    return out, info


def _reuse(
    fn: Callable[[], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, bool]]:
    """Run the op three times in one process, dropping each output, and keep the
    last one: after a warm-up call, the final call is served from a pooled block
    that still holds the previous call's bytes. The result must match a single
    fresh run, i.e. the kernel overwrites every output byte. Reports whether the
    last output reused the previous output's storage."""
    fn()  # warm-up: the first call's output can be released late
    prev = fn()
    prev_ptr = prev.untyped_storage().data_ptr()
    del prev
    last = fn()
    return last, {"reused": last.untyped_storage().data_ptr() == prev_ptr}


_MODES = {
    "pooled": _pooled,
    "pooled_bags": _pooled_bags,
    # MEAN divides each bag by its own length, so this is the arm that catches a
    # chunk being handed the wrong bag count rather than the wrong bag offset.
    "pooled_bags_mean": lambda: _pooled_bags(PoolingMode.MEAN),
    "pooled_bags_weighted": lambda: _pooled_bags(weighted=True),
    "pooled_b1": lambda: _pooled_bags(T=64, B=1),
    "pooled_bags_padded_total_d": lambda: _pooled_bags(pad_total_D=16),
    # int64 indices/offsets hit the other generated kernel instantiation.
    "pooled_bags_int64": lambda: _pooled_bags(index_dtype=torch.int64),
    # 4-byte output_t through the flattened path.
    "pooled_bags_fp32": lambda: _pooled_bags(output_dtype=SparseType.FP32),
    "nobag_skewed": lambda: _nobag_skewed(SparseType.INT4, torch.int32),
    # Floating output consumes the synthesised unit-stride chunk offsets, so it
    # exercises the offset/index/output rebasing that the INT4 fast path skips.
    "nobag_fp16": lambda: _nobag_skewed(SparseType.FP16, torch.int32),
    # int64 indices/offsets hit the other generated kernel instantiation.
    "nobag_fp16_int64": lambda: _nobag_skewed(SparseType.FP16, torch.int64),
    # Third call reuses the second call's dirty pooled block when
    # FBGEMM_TBE_CPU_OUTPUT_POOL is on.
    "nobag_skewed_reuse": lambda: _reuse(
        lambda: _nobag_skewed(SparseType.INT4, torch.int32)
    ),
    "nobag_fp16_reuse": lambda: _reuse(
        lambda: _nobag_skewed(SparseType.FP16, torch.int32)
    ),
    "pooled_request_only": _pooled_request_only,
    # Per-sample weights: the weighted kernels, as the request-only lookup runs.
    "pooled_request_only_weighted": lambda: _pooled_request_only(weighted=True),
    # Several bags per table, int64 indices and a 4-byte output_t.
    "pooled_request_only_b3_int64_fp32": lambda: _pooled_request_only(
        B=3, output_dtype=SparseType.FP32, index_dtype=torch.int64
    ),
    # One output and info per case.
    "prefetch_layouts": _prefetch_layouts,
    "prefetch_bounds": _prefetch_bounds,
}


def _check_row_parallelism_gate() -> None:
    """Fail loudly if the row-chunk gate did not resolve to what the driver asked
    for. Without this the NOBAG arms can silently fall through to the old
    whole-table scheduler and still pass, since the gate defaults to a JK lookup
    in fbcode and to an unset (false) env var in OSS. The driver pins it with
    FBGEMM_NO_JK=1, which is what makes the env var authoritative here."""
    if os.environ.get("FBGEMM_NO_JK") != "1":
        return
    expected = os.environ.get("FBGEMM_TBE_NOBAG_ROW_PARALLELISM") == "1"
    actual = FeatureGate.is_enabled(FeatureGateName.TBE_NOBAG_ROW_PARALLELISM)
    if actual != expected:
        raise RuntimeError(
            f"TBE_NOBAG_ROW_PARALLELISM resolved to {actual}, expected {expected}"
        )


def _compare(ref_path: str, other_paths: list[str]) -> None:
    """Compare saved outputs by VALUE. Needed because torch.save is not
    byte-reproducible -- two identical serial runs of this worker produce
    different file bytes and even different file sizes -- so diffing or hashing
    the .pt files says nothing about whether the tensors agree."""
    ref = torch.load(ref_path)
    f = ref.to(torch.float32)
    print(
        f"REF {ref_path}: shape={tuple(ref.shape)} dtype={ref.dtype} "
        f"nonzero={int((ref != 0).sum())}/{ref.numel()} "
        f"min={float(f.min()):.6g} max={float(f.max()):.6g} sum={float(f.sum()):.6g}"
    )
    mismatches = 0
    for path in other_paths:
        out = torch.load(path)
        if out.shape != ref.shape:
            print(f"MISMATCH {path}: shape {tuple(out.shape)} vs {tuple(ref.shape)}")
            mismatches += 1
        elif not torch.equal(out, ref):
            delta = (out.to(torch.float32) - ref.to(torch.float32)).abs()
            print(
                f"MISMATCH {path}: ndiff={int((out != ref).sum())} "
                f"of {out.numel()} maxabs={float(delta.max()):.6g}"
            )
            mismatches += 1
        else:
            print(f"OK {path}: bitwise identical")
    if mismatches:
        raise SystemExit(f"{mismatches} mismatch(es) against {ref_path}")


def main() -> None:
    out_path = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "pooled"
    if mode == "compare":
        _compare(out_path, sys.argv[3:])
        return
    _check_row_parallelism_gate()
    result = _MODES[mode]()
    out, paths = result if isinstance(result, tuple) else (result, None)
    torch.save(
        (
            {case: _serializable(t) for case, t in out.items()}
            if isinstance(out, dict)
            else _serializable(out)
        ),
        out_path,
    )
    if paths is not None:
        # Read by the driver's path assertions.
        with open(out_path + ".paths", "w") as f:
            json.dump(paths, f)


if __name__ == "__main__":
    main()
