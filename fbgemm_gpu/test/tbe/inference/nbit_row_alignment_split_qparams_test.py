#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import struct
import unittest

import torch
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import (
    EmbeddingLocation,
    PoolingMode,
)
from fbgemm_gpu.tbe.utils import round_up

from ..common import open_source

if open_source:
    # pyrefly: ignore[missing-import]
    from test_utils import TEST_WITH_ROCM
else:
    from fbgemm_gpu.test.test_utils import TEST_WITH_ROCM


SPLIT_QPARAMS_ALIGNMENT_FLAG: int = 0x10000
ROW_ALIGNMENT_SPLIT_QPARAMS_HYBRID: int = SPLIT_QPARAMS_ALIGNMENT_FLAG | 4
SPLIT_QPARAMS_HEADER_MAGIC: int = 0x5351503448445231
SPLIT_QPARAMS_HEADER_BYTES: int = 128

LONG_L_INT4_D64_KERNEL: str = (
    "INT4_split_embedding_nobag_codegen_forward_unweighted_kernel_long_L_d64"
)
LONG_L_INT8_D64_KERNEL: str = (
    "INT8_split_embedding_nobag_codegen_forward_unweighted_kernel_long_L_d64"
)
LONG_L_INT8_D128_KERNEL: str = (
    "INT8_split_embedding_nobag_codegen_forward_unweighted_kernel_long_L_d128"
)


def _quint4x2_to_bytes(t: torch.Tensor, row_bytes: int) -> torch.Tensor:
    flat = torch.empty((0,), dtype=torch.uint8, device=t.device)
    flat.set_(t.untyped_storage(), 0, (t.untyped_storage().nbytes(),), (1,))
    return flat.view(-1, row_bytes)


def _unpadded_row_bytes(dim: int, sparse_type: SparseType) -> int:
    if sparse_type == SparseType.INT4:
        return dim // 2 + 4
    if sparse_type == SparseType.INT8:
        return dim + 4
    raise ValueError(f"Unsupported sparse_type: {sparse_type}")


def _make_quantized_rows(
    num_rows: int, dim: int, sparse_type: SparseType, seed: int
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    payload_bytes = dim // 2 if sparse_type == SparseType.INT4 else dim
    scales = (torch.rand((num_rows, 1), generator=gen) * 0.5 + 0.05).to(torch.float16)
    biases = (torch.rand((num_rows, 1), generator=gen) * 2.0 - 1.0).to(torch.float16)
    qparams = torch.cat([scales, biases], dim=1).contiguous().view(torch.uint8)
    payload = torch.randint(
        0, 256, (num_rows, payload_bytes), dtype=torch.uint8, generator=gen
    )
    return torch.cat([qparams, payload], dim=1).contiguous()


def _pack_inline_tables(
    tables: list[tuple[torch.Tensor, int, SparseType]],
    row_alignment: int,
) -> tuple[torch.Tensor, list[int]]:
    chunks: list[torch.Tensor] = []
    offsets: list[int] = []
    cur = 0
    for raw_rows, dim, sparse_type in tables:
        offsets.append(cur)
        unpadded = _unpadded_row_bytes(dim, sparse_type)
        padded = round_up(unpadded, row_alignment)
        num_rows = raw_rows.shape[0]
        buf = torch.zeros((num_rows, padded), dtype=torch.uint8)
        buf[:, :unpadded].copy_(raw_rows)
        flat = buf.reshape(-1)
        chunks.append(flat)
        cur += flat.numel()
        rem = cur % 16
        if rem != 0:
            pad = 16 - rem
            chunks.append(torch.zeros((pad,), dtype=torch.uint8))
            cur += pad
    return torch.cat(chunks), offsets


def _pack_split_qparams_table(
    raw_rows: torch.Tensor,
    dim: int,
    *,
    magic: int = SPLIT_QPARAMS_HEADER_MAGIC,
    payload_rel_offset: int | None = None,
    qparams_rel_offset: int | None = None,
    num_rows_override: int | None = None,
    payload_bytes_override: int | None = None,
    dim_override: int | None = None,
) -> torch.Tensor:
    num_rows = raw_rows.shape[0]
    payload_bytes = dim // 2
    p_rel = (
        SPLIT_QPARAMS_HEADER_BYTES if payload_rel_offset is None else payload_rel_offset
    )
    qp_rel = (
        SPLIT_QPARAMS_HEADER_BYTES + round_up(num_rows * payload_bytes, 128)
        if qparams_rel_offset is None
        else qparams_rel_offset
    )
    total_size = (
        SPLIT_QPARAMS_HEADER_BYTES
        + round_up(num_rows * payload_bytes, 128)
        + round_up(num_rows * 4, 128)
    )
    buf = torch.zeros((total_size,), dtype=torch.uint8)
    header = struct.pack(
        "<Qqqqii88x",
        magic,
        p_rel,
        qp_rel,
        num_rows if num_rows_override is None else num_rows_override,
        payload_bytes if payload_bytes_override is None else payload_bytes_override,
        dim if dim_override is None else dim_override,
    )
    buf[:SPLIT_QPARAMS_HEADER_BYTES].copy_(
        torch.tensor(list(header), dtype=torch.uint8)
    )
    if num_rows > 0:
        valid_p_rel = SPLIT_QPARAMS_HEADER_BYTES
        valid_qp_rel = SPLIT_QPARAMS_HEADER_BYTES + round_up(
            num_rows * payload_bytes, 128
        )
        buf[valid_p_rel : valid_p_rel + num_rows * payload_bytes].copy_(
            raw_rows[:, 4:].reshape(-1)
        )
        buf[valid_qp_rel : valid_qp_rel + num_rows * 4].copy_(
            raw_rows[:, :4].reshape(-1)
        )
    return buf


def _run_lookup(
    *,
    dev_weights: torch.Tensor,
    weights_offsets: list[int],
    weights_tys: list[SparseType],
    dims: list[int],
    indices: torch.Tensor,
    offsets: torch.Tensor,
    pooling_mode: PoolingMode,
    row_alignment: int,
    output_dtype: SparseType,
    per_sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    device = dev_weights.device
    num_tables = len(dims)
    d_offsets_list = [0]
    for d in dims:
        d_offsets_list.append(d_offsets_list[-1] + d)
    max_int4_d = max(
        (d for d, ty in zip(dims, weights_tys) if ty == SparseType.INT4), default=0
    )
    max_int8_d = max(
        (d for d, ty in zip(dims, weights_tys) if ty == SparseType.INT8), default=0
    )
    if pooling_mode == PoolingMode.NONE:
        # In nobag mode all tables share one D; callers may still pass custom
        # weights_tys to test device-side type validation.
        if output_dtype == SparseType.INT4:
            max_int4_d = dims[0]
            max_int8_d = 0
    return torch.ops.fbgemm.int_nbit_split_embedding_codegen_lookup_function(
        dev_weights=dev_weights,
        uvm_weights=torch.empty((0,), dtype=torch.uint8, device=device),
        weights_placements=torch.full(
            (num_tables,),
            int(EmbeddingLocation.DEVICE),
            dtype=torch.int32,
            device=device,
        ),
        weights_offsets=torch.tensor(weights_offsets, dtype=torch.int64, device=device),
        weights_tys=torch.tensor(
            [ty.as_int() for ty in weights_tys], dtype=torch.uint8, device=device
        ),
        D_offsets=torch.tensor(d_offsets_list, dtype=torch.int32, device=device),
        total_D=d_offsets_list[-1],
        max_int2_D=0,
        max_int4_D=max_int4_d,
        max_int8_D=max_int8_d,
        max_float16_D=0,
        max_float32_D=0,
        indices=indices,
        offsets=offsets,
        pooling_mode=int(pooling_mode),
        indice_weights=per_sample_weights,
        output_dtype=output_dtype.as_int(),
        lxu_cache_weights=torch.empty((0, 0), dtype=torch.uint8, device=device),
        lxu_cache_locations=torch.empty((0,), dtype=torch.int32, device=device),
        row_alignment=row_alignment,
        max_float8_D=0,
        fp8_exponent_bits=-1,
        fp8_exponent_bias=-1,
    )


class NBitRowAlignmentSplitQParamsTest(unittest.TestCase):
    @unittest.skipIf(not torch.cuda.is_available(), "CUDA GPU unavailable")
    def test_negative_alignment_matches_inline_16(self) -> None:
        device = torch.cuda.current_device()
        dim = 256
        rows = _make_quantized_rows(4, dim, SparseType.INT4, seed=99)
        packed, table_offsets = _pack_inline_tables(
            [(rows, dim, SparseType.INT4)], row_alignment=16
        )
        weights = packed.to(device)
        indices = torch.tensor([0, 3, 1], dtype=torch.int32, device=device)
        offsets = torch.tensor([0, 2, 3], dtype=torch.int32, device=device)

        def lookup(
            alignment: int, mode: PoolingMode, dtype: SparseType
        ) -> torch.Tensor:
            output = _run_lookup(
                dev_weights=weights,
                weights_offsets=table_offsets,
                weights_tys=[SparseType.INT4],
                dims=[dim],
                indices=indices,
                offsets=offsets,
                pooling_mode=mode,
                row_alignment=alignment,
                output_dtype=dtype,
            )
            if dtype == SparseType.INT4:
                return _quint4x2_to_bytes(output, rows.size(1))
            return output

        for mode, dtype in (
            (PoolingMode.SUM, SparseType.FP16),
            (PoolingMode.NONE, SparseType.FP16),
            (PoolingMode.NONE, SparseType.INT4),
        ):
            with self.subTest(mode=mode, dtype=dtype):
                self.assertTrue(
                    torch.equal(lookup(-1, mode, dtype), lookup(16, mode, dtype))
                )

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA GPU unavailable")
    def test_bag_forward_row_alignment_4_matches_16(self) -> None:
        device = torch.cuda.current_device()
        specs: list[tuple[int, SparseType]] = [
            (64, SparseType.INT4),
            (256, SparseType.INT4),
            (320, SparseType.INT4),
            (64, SparseType.INT8),
            (128, SparseType.INT8),
        ]
        num_rows = 32
        tables = [
            (_make_quantized_rows(num_rows, d, ty, seed=100 + i), d, ty)
            for i, (d, ty) in enumerate(specs)
        ]
        w16_cpu, off16 = _pack_inline_tables(tables, row_alignment=16)
        w4_cpu, off4 = _pack_inline_tables(tables, row_alignment=4)
        # Citrine C7: use .to(device) instead of .cuda()
        w16 = w16_cpu.to(device)
        w4 = w4_cpu.to(device)

        num_tables = len(specs)
        batch_size = 8
        gen = torch.Generator().manual_seed(7)
        lengths = torch.randint(0, 7, (num_tables * batch_size,), generator=gen)
        offsets = torch.cat([torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)]).to(
            device=device, dtype=torch.int32
        )
        total_l = int(lengths.sum())
        indices_cpu = torch.randint(0, num_rows, (total_l,), generator=gen)
        indices_cpu[::11] = -1
        indices = indices_cpu.to(device=device, dtype=torch.int32)
        weights_cpu = torch.rand((total_l,), generator=gen, dtype=torch.float32)
        per_sample_weights = weights_cpu.to(device=device)

        dims = [d for d, _ in specs]
        tys = [ty for _, ty in specs]

        for pooling_mode in (PoolingMode.SUM, PoolingMode.MEAN):
            for output_dtype in (SparseType.FP16, SparseType.FP32):
                for weighted in (False, True):
                    if weighted and pooling_mode == PoolingMode.MEAN:
                        continue
                    pw = per_sample_weights if weighted else None
                    out16 = _run_lookup(
                        dev_weights=w16,
                        weights_offsets=off16,
                        weights_tys=tys,
                        dims=dims,
                        indices=indices,
                        offsets=offsets,
                        pooling_mode=pooling_mode,
                        row_alignment=16,
                        output_dtype=output_dtype,
                        per_sample_weights=pw,
                    )
                    out4 = _run_lookup(
                        dev_weights=w4,
                        weights_offsets=off4,
                        weights_tys=tys,
                        dims=dims,
                        indices=indices,
                        offsets=offsets,
                        pooling_mode=pooling_mode,
                        row_alignment=4,
                        output_dtype=output_dtype,
                        per_sample_weights=pw,
                    )
                    self.assertTrue(
                        torch.equal(out4, out16),
                        f"Mismatch for pooling={pooling_mode} out={output_dtype} weighted={weighted}",
                    )

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA GPU unavailable")
    def test_nobag_forward_row_alignment_4_and_long_l_gate(self) -> None:
        device = torch.cuda.current_device()
        long_l_gate_on = os.environ.get("FBGEMM_TBE_CUDA_INFERENCE_NOBAG_LONG_L") == "1"
        cases: list[tuple[int, SparseType, str | None]] = [
            (64, SparseType.INT4, LONG_L_INT4_D64_KERNEL),
            (64, SparseType.INT8, LONG_L_INT8_D64_KERNEL),
            (128, SparseType.INT8, LONG_L_INT8_D128_KERNEL),
            (256, SparseType.INT4, None),
        ]
        num_rows = 48
        num_tables = 2
        batch_size = 4
        mean_l = 16
        total_l = num_tables * batch_size * mean_l

        for case_idx, (dim, sparse_type, expected_long_l_kernel) in enumerate(cases):
            tables = [
                (
                    _make_quantized_rows(
                        num_rows, dim, sparse_type, seed=200 + case_idx * 10 + t
                    ),
                    dim,
                    sparse_type,
                )
                for t in range(num_tables)
            ]
            w16_cpu, off16 = _pack_inline_tables(tables, row_alignment=16)
            w4_cpu, off4 = _pack_inline_tables(tables, row_alignment=4)
            w16 = w16_cpu.to(device)
            w4 = w4_cpu.to(device)

            gen = torch.Generator().manual_seed(300 + case_idx)
            offsets = torch.arange(
                0,
                total_l + 1,
                mean_l,
                dtype=torch.int32,
                device=device,
            )
            indices_cpu = torch.randint(0, num_rows, (total_l,), generator=gen)
            indices_cpu[::17] = -1
            indices = indices_cpu.to(device=device, dtype=torch.int32)

            dims = [dim] * num_tables
            tys = [sparse_type] * num_tables

            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof16:
                out16 = _run_lookup(
                    dev_weights=w16,
                    weights_offsets=off16,
                    weights_tys=tys,
                    dims=dims,
                    indices=indices,
                    offsets=offsets,
                    pooling_mode=PoolingMode.NONE,
                    row_alignment=16,
                    output_dtype=SparseType.FP16,
                )
                torch.cuda.synchronize()

            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof4:
                out4 = _run_lookup(
                    dev_weights=w4,
                    weights_offsets=off4,
                    weights_tys=tys,
                    dims=dims,
                    indices=indices,
                    offsets=offsets,
                    pooling_mode=PoolingMode.NONE,
                    row_alignment=4,
                    output_dtype=SparseType.FP16,
                )
                torch.cuda.synchronize()

            self.assertTrue(
                torch.equal(out4, out16),
                f"Nobag mismatch for D={dim} ty={sparse_type}",
            )

            if not TEST_WITH_ROCM and expected_long_l_kernel is not None:
                ran16 = any(expected_long_l_kernel in e.name for e in prof16.events())
                ran4 = any(expected_long_l_kernel in e.name for e in prof4.events())
                # Both 16B and 4B must obey TBE_CUDA_INFERENCE_NOBAG_LONG_L.
                self.assertEqual(
                    ran16,
                    long_l_gate_on,
                    f"16B long_L dispatch mismatch for D={dim} ty={sparse_type}",
                )
                self.assertEqual(
                    ran4,
                    long_l_gate_on,
                    f"4B long_L dispatch mismatch for D={dim} ty={sparse_type}",
                )

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA GPU unavailable")
    @unittest.skipIf(TEST_WITH_ROCM, "Split-QParams dynamic smem path is CUDA-only")
    def test_split_qparams_int4_forward_bag_and_nobag_bit_exact(self) -> None:
        device = torch.cuda.current_device()
        num_rows = 40
        raw_d64 = _make_quantized_rows(num_rows, 64, SparseType.INT4, seed=401)
        raw_d256 = _make_quantized_rows(num_rows, 256, SparseType.INT4, seed=402)
        raw_d512 = _make_quantized_rows(num_rows, 512, SparseType.INT4, seed=403)

        # Reference: standard 16B-aligned inline tables.
        bag_tables_ref = [
            (raw_d64, 64, SparseType.INT4),
            (raw_d256, 256, SparseType.INT4),
            (raw_d512, 512, SparseType.INT4),
        ]
        w16_cpu, off16 = _pack_inline_tables(bag_tables_ref, row_alignment=16)
        w16 = w16_cpu.to(device)

        # Hybrid buffer: D=64 inline RowAlign4, D=256 and D=512 Split-QParams.
        t0_cpu, _ = _pack_inline_tables(
            [(raw_d64, 64, SparseType.INT4)], row_alignment=4
        )
        t0_pad = round_up(t0_cpu.numel(), 128) - t0_cpu.numel()
        t0_aligned = (
            torch.cat([t0_cpu, torch.zeros((t0_pad,), dtype=torch.uint8)])
            if t0_pad > 0
            else t0_cpu
        )
        t1_sqp = _pack_split_qparams_table(raw_d256, 256)
        t2_sqp = _pack_split_qparams_table(raw_d512, 512)
        w_sqp = torch.cat([t0_aligned, t1_sqp, t2_sqp]).to(device)
        off_sqp = [0, t0_aligned.numel(), t0_aligned.numel() + t1_sqp.numel()]

        dims = [64, 256, 512]
        tys = [SparseType.INT4] * 3
        batch_size = 6
        gen = torch.Generator().manual_seed(404)
        lengths = torch.randint(0, 6, (len(dims) * batch_size,), generator=gen)
        offsets = torch.cat([torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)]).to(
            device=device, dtype=torch.int32
        )
        total_l = int(lengths.sum())
        indices_cpu = torch.randint(0, num_rows, (total_l,), generator=gen)
        indices_cpu[::9] = -1
        indices = indices_cpu.to(device=device, dtype=torch.int32)
        # Citrine C3: create tensor directly on device with a matching generator
        gpu_gen = torch.Generator(device=device).manual_seed(404)
        per_sample_weights = torch.rand(
            (total_l,), generator=gpu_gen, dtype=torch.float32, device=device
        )

        for pooling_mode in (PoolingMode.SUM, PoolingMode.MEAN):
            for output_dtype in (SparseType.FP16, SparseType.FP32):
                for weighted in (False, True):
                    if weighted and pooling_mode == PoolingMode.MEAN:
                        continue
                    pw = per_sample_weights if weighted else None
                    out_ref = _run_lookup(
                        dev_weights=w16,
                        weights_offsets=off16,
                        weights_tys=tys,
                        dims=dims,
                        indices=indices,
                        offsets=offsets,
                        pooling_mode=pooling_mode,
                        row_alignment=16,
                        output_dtype=output_dtype,
                        per_sample_weights=pw,
                    )
                    out_sqp = _run_lookup(
                        dev_weights=w_sqp,
                        weights_offsets=off_sqp,
                        weights_tys=tys,
                        dims=dims,
                        indices=indices,
                        offsets=offsets,
                        pooling_mode=pooling_mode,
                        row_alignment=ROW_ALIGNMENT_SPLIT_QPARAMS_HYBRID,
                        output_dtype=output_dtype,
                        per_sample_weights=pw,
                    )
                    self.assertTrue(
                        torch.equal(out_sqp, out_ref),
                        f"Split-QParams bag mismatch for pooling={pooling_mode} out={output_dtype} weighted={weighted}",
                    )

        # Nobag D=256 Split-QParams vs row_alignment=16 bit-exact.
        nobag_w16_cpu, nobag_off16 = _pack_inline_tables(
            [(raw_d256, 256, SparseType.INT4)], row_alignment=16
        )
        nobag_w16 = nobag_w16_cpu.to(device)
        nobag_w_sqp = t1_sqp.to(device)
        nb_offsets = torch.tensor([0, 5, 11, 16], dtype=torch.int32, device=device)
        nb_indices = torch.tensor(
            [0, 3, -1, 15, 39, 1, 2, 3, 4, 5, 6, 7, 8, -1, 20, 31],
            dtype=torch.int32,
            device=device,
        )
        for output_dtype in (SparseType.FP16, SparseType.FP32):
            out_ref = _run_lookup(
                dev_weights=nobag_w16,
                weights_offsets=nobag_off16,
                weights_tys=[SparseType.INT4],
                dims=[256],
                indices=nb_indices,
                offsets=nb_offsets,
                pooling_mode=PoolingMode.NONE,
                row_alignment=16,
                output_dtype=output_dtype,
            )
            out_sqp = _run_lookup(
                dev_weights=nobag_w_sqp,
                weights_offsets=[0],
                weights_tys=[SparseType.INT4],
                dims=[256],
                indices=nb_indices,
                offsets=nb_offsets,
                pooling_mode=PoolingMode.NONE,
                row_alignment=ROW_ALIGNMENT_SPLIT_QPARAMS_HYBRID,
                output_dtype=output_dtype,
            )
            self.assertTrue(
                torch.equal(out_sqp, out_ref),
                f"Split-QParams nobag mismatch for out={output_dtype}",
            )

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA GPU unavailable")
    @unittest.skipIf(TEST_WITH_ROCM, "Split-QParams dynamic smem path is CUDA-only")
    def test_malformed_split_header_zeros_only_affected_table(self) -> None:
        device = torch.cuda.current_device()
        offsets = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
        indices = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device)
        # At D=256 the split and inline rows dispatch to different kernels.
        # At D=288 both use the same kernel, so an inline fallback reads garbage.
        for dim in (256, 288):
            rows = _make_quantized_rows(2, dim, SparseType.INT4, seed=405)
            table = _pack_split_qparams_table(rows, dim)
            bad = _pack_split_qparams_table(rows, dim, magic=0)
            weights = torch.cat([table, bad]).to(device)
            reference_cpu, ref_offsets = _pack_inline_tables(
                [(rows, dim, SparseType.INT4)], row_alignment=16
            )
            reference = reference_cpu.to(device)
            for mode in (PoolingMode.SUM, PoolingMode.NONE):
                with self.subTest(dim=dim, mode=mode):
                    ref = _run_lookup(
                        dev_weights=reference,
                        weights_offsets=ref_offsets,
                        weights_tys=[SparseType.INT4],
                        dims=[dim],
                        indices=indices[:2],
                        offsets=offsets[:2],
                        pooling_mode=mode,
                        row_alignment=16,
                        output_dtype=SparseType.FP16,
                    )
                    out = _run_lookup(
                        dev_weights=weights,
                        weights_offsets=[0, table.numel()],
                        weights_tys=[SparseType.INT4] * 2,
                        dims=[dim, dim],
                        indices=indices,
                        offsets=offsets,
                        pooling_mode=mode,
                        row_alignment=ROW_ALIGNMENT_SPLIT_QPARAMS_HYBRID,
                        output_dtype=SparseType.FP16,
                    )
                    axis = 0 if mode == PoolingMode.NONE else 1
                    valid, invalid = out.chunk(2, dim=axis)
                    self.assertTrue(torch.equal(valid, ref))
                    self.assertTrue(torch.all(invalid == 0))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA GPU unavailable")
    def test_split_lookup_int4_sequence_gather_and_header_validation(self) -> None:
        device = torch.cuda.current_device()
        dim = 256
        num_rows = 24
        raw_rows = _make_quantized_rows(num_rows, dim, SparseType.INT4, seed=501)

        w16_cpu, off16 = _pack_inline_tables(
            [(raw_rows, dim, SparseType.INT4)], row_alignment=16
        )
        w_sqp_cpu = _pack_split_qparams_table(raw_rows, dim)
        w16 = w16_cpu.to(device)
        w_sqp = w_sqp_cpu.to(device)

        offsets = torch.tensor([0, 6], dtype=torch.int32, device=device)
        indices = torch.tensor([0, 5, -1, 12, 23, 2], dtype=torch.int32, device=device)

        out16 = _run_lookup(
            dev_weights=w16,
            weights_offsets=off16,
            weights_tys=[SparseType.INT4],
            dims=[dim],
            indices=indices,
            offsets=offsets,
            pooling_mode=PoolingMode.NONE,
            row_alignment=16,
            output_dtype=SparseType.INT4,
        )
        out_sqp = _run_lookup(
            dev_weights=w_sqp,
            weights_offsets=[0],
            weights_tys=[SparseType.INT4],
            dims=[dim],
            indices=indices,
            offsets=offsets,
            pooling_mode=PoolingMode.NONE,
            row_alignment=ROW_ALIGNMENT_SPLIT_QPARAMS_HYBRID,
            output_dtype=SparseType.INT4,
        )
        row_bytes = _unpadded_row_bytes(dim, SparseType.INT4)
        out16_bytes = _quint4x2_to_bytes(out16, row_bytes)
        out_sqp_bytes = _quint4x2_to_bytes(out_sqp, row_bytes)
        self.assertTrue(torch.equal(out_sqp_bytes, out16_bytes))
        self.assertTrue(torch.all(out_sqp_bytes[2] == 0))

        # Out-of-bounds index on valid Split-QParams table yields zero row safely.
        oob_offsets = torch.tensor([0, 2], dtype=torch.int32, device=device)
        oob_indices = torch.tensor([1, num_rows + 5], dtype=torch.int32, device=device)
        out_oob = _quint4x2_to_bytes(
            _run_lookup(
                dev_weights=w_sqp,
                weights_offsets=[0],
                weights_tys=[SparseType.INT4],
                dims=[dim],
                indices=oob_indices,
                offsets=oob_offsets,
                pooling_mode=PoolingMode.NONE,
                row_alignment=ROW_ALIGNMENT_SPLIT_QPARAMS_HYBRID,
                output_dtype=SparseType.INT4,
            ),
            row_bytes,
        )
        self.assertTrue(torch.equal(out_oob[0], raw_rows[1].to(device)))
        self.assertTrue(torch.all(out_oob[1] == 0))

        # Non-INT4 weights_tys[t] must NOT parse Split-QParams header even if
        # magic matches; it falls back to inline row bytes starting at offset 0.
        non_int4_offsets = torch.tensor([0, 1], dtype=torch.int32, device=device)
        non_int4_indices = torch.tensor([0], dtype=torch.int32, device=device)
        out_non_int4 = _quint4x2_to_bytes(
            _run_lookup(
                dev_weights=w_sqp,
                weights_offsets=[0],
                weights_tys=[SparseType.INT8],
                dims=[dim],
                indices=non_int4_indices,
                offsets=non_int4_offsets,
                pooling_mode=PoolingMode.NONE,
                row_alignment=ROW_ALIGNMENT_SPLIT_QPARAMS_HYBRID,
                output_dtype=SparseType.INT4,
            ),
            row_bytes,
        )
        self.assertTrue(torch.equal(out_non_int4[0], w_sqp[:row_bytes]))

        # A missing or invalid header must never expose inline bytes.
        malformed_buffers = [
            _pack_split_qparams_table(
                raw_rows, dim, magic=SPLIT_QPARAMS_HEADER_MAGIC ^ 1
            ),
            _pack_split_qparams_table(raw_rows, dim, dim_override=512),
            _pack_split_qparams_table(raw_rows, dim, qparams_rel_offset=1 << 40),
            _pack_split_qparams_table(raw_rows, dim, num_rows_override=-5),
            w_sqp_cpu[: SPLIT_QPARAMS_HEADER_BYTES - 1],
        ]
        for bad_cpu in malformed_buffers:
            bad = bad_cpu.to(device)
            out_bad = _quint4x2_to_bytes(
                _run_lookup(
                    dev_weights=bad,
                    weights_offsets=[0],
                    weights_tys=[SparseType.INT4],
                    dims=[dim],
                    indices=indices,
                    offsets=offsets,
                    pooling_mode=PoolingMode.NONE,
                    row_alignment=ROW_ALIGNMENT_SPLIT_QPARAMS_HYBRID,
                    output_dtype=SparseType.INT4,
                ),
                row_bytes,
            )
            self.assertTrue(torch.all(out_bad == 0))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA GPU unavailable")
    def test_embedding_inplace_update_row_alignment_4_and_split_qparams(self) -> None:
        device = torch.cuda.current_device()
        # 1) RowAlign4 uint32 path: INT4 D=64 (36B) and INT8 D=64 (68B).
        num_rows = 16
        raw_int4 = _make_quantized_rows(num_rows, 64, SparseType.INT4, seed=601)
        raw_int8 = _make_quantized_rows(num_rows, 64, SparseType.INT8, seed=602)
        w4_cpu, off4 = _pack_inline_tables(
            [
                (raw_int4, 64, SparseType.INT4),
                (raw_int8, 64, SparseType.INT8),
            ],
            row_alignment=4,
        )
        w4 = w4_cpu.to(device)

        new_int4_row = _make_quantized_rows(1, 64, SparseType.INT4, seed=603)[0]
        new_int8_row = _make_quantized_rows(1, 64, SparseType.INT8, seed=604)[0]
        update_weights = torch.cat([new_int4_row, new_int8_row]).to(device)
        update_offsets = torch.tensor(
            [0, new_int4_row.numel()], dtype=torch.int64, device=device
        )

        torch.ops.fbgemm.emb_inplace_update(
            dev_weights=w4,
            uvm_weights=torch.empty((0,), dtype=torch.uint8, device=device),
            weights_placements=torch.full(
                (2,), int(EmbeddingLocation.DEVICE), dtype=torch.int32, device=device
            ),
            weights_offsets=torch.tensor(off4, dtype=torch.int64, device=device),
            weights_tys=torch.tensor(
                [SparseType.INT4.as_int(), SparseType.INT8.as_int()],
                dtype=torch.uint8,
                device=device,
            ),
            D_offsets=torch.tensor([0, 64, 128], dtype=torch.int32, device=device),
            update_weights=update_weights,
            update_table_indices=torch.tensor([0, 1], dtype=torch.int32, device=device),
            update_row_indices=torch.tensor([3, 7], dtype=torch.int32, device=device),
            update_offsets=update_offsets,
            row_alignment=4,
        )
        self.assertTrue(
            torch.equal(
                w4[off4[0] + 3 * 36 : off4[0] + 4 * 36], new_int4_row.to(device)
            )
        )
        self.assertTrue(
            torch.equal(
                w4[off4[1] + 7 * 68 : off4[1] + 8 * 68], new_int8_row.to(device)
            )
        )
        # Adjacent untouched rows stay intact.
        self.assertTrue(
            torch.equal(w4[off4[0] + 2 * 36 : off4[0] + 3 * 36], raw_int4[2].to(device))
        )

        # 2) Split-QParams INT4 D=256 in-place update + OOB row guard + forward check.
        dim = 256
        raw_d256 = _make_quantized_rows(num_rows, dim, SparseType.INT4, seed=605)
        w_sqp = _pack_split_qparams_table(raw_d256, dim).to(device)
        new_d256_rows = _make_quantized_rows(2, dim, SparseType.INT4, seed=606)
        upd_d256 = new_d256_rows.reshape(-1).to(device)
        row_stride = new_d256_rows.shape[1]

        torch.ops.fbgemm.emb_inplace_update(
            dev_weights=w_sqp,
            uvm_weights=torch.empty((0,), dtype=torch.uint8, device=device),
            weights_placements=torch.tensor(
                [int(EmbeddingLocation.DEVICE)], dtype=torch.int32, device=device
            ),
            weights_offsets=torch.tensor([0], dtype=torch.int64, device=device),
            weights_tys=torch.tensor(
                [SparseType.INT4.as_int()], dtype=torch.uint8, device=device
            ),
            D_offsets=torch.tensor([0, dim], dtype=torch.int32, device=device),
            update_weights=upd_d256,
            update_table_indices=torch.tensor(
                [0, 0, 0, 0], dtype=torch.int32, device=device
            ),
            update_row_indices=torch.tensor(
                [2, 9, num_rows + 3, -1], dtype=torch.int32, device=device
            ),
            update_offsets=torch.tensor(
                [0, row_stride, 0, 0], dtype=torch.int64, device=device
            ),
            row_alignment=ROW_ALIGNMENT_SPLIT_QPARAMS_HYBRID,
        )
        torch.cuda.synchronize()

        expected_rows = raw_d256.clone()
        expected_rows[2].copy_(new_d256_rows[0])
        expected_rows[9].copy_(new_d256_rows[1])
        expected_w16_cpu, expected_off16 = _pack_inline_tables(
            [(expected_rows, dim, SparseType.INT4)], row_alignment=16
        )
        expected_w16 = expected_w16_cpu.to(device)

        check_offsets = torch.tensor([0, 4], dtype=torch.int32, device=device)
        check_indices = torch.tensor([0, 2, 9, 15], dtype=torch.int32, device=device)
        if not TEST_WITH_ROCM:
            out_sqp = _run_lookup(
                dev_weights=w_sqp,
                weights_offsets=[0],
                weights_tys=[SparseType.INT4],
                dims=[dim],
                indices=check_indices,
                offsets=check_offsets,
                pooling_mode=PoolingMode.NONE,
                row_alignment=ROW_ALIGNMENT_SPLIT_QPARAMS_HYBRID,
                output_dtype=SparseType.FP16,
            )
            out_ref = _run_lookup(
                dev_weights=expected_w16,
                weights_offsets=expected_off16,
                weights_tys=[SparseType.INT4],
                dims=[dim],
                indices=check_indices,
                offsets=check_offsets,
                pooling_mode=PoolingMode.NONE,
                row_alignment=16,
                output_dtype=SparseType.FP16,
            )
            self.assertTrue(torch.equal(out_sqp, out_ref))

        # 3) Both a corrupt header and an incomplete one must leave all bytes intact.
        bad_sqp = _pack_split_qparams_table(
            raw_d256, dim, qparams_rel_offset=1 << 40
        ).to(device)
        before = bad_sqp.clone()
        torch.ops.fbgemm.emb_inplace_update(
            dev_weights=bad_sqp,
            uvm_weights=torch.empty((0,), dtype=torch.uint8, device=device),
            weights_placements=torch.full(
                (2,), int(EmbeddingLocation.DEVICE), dtype=torch.int32, device=device
            ),
            weights_offsets=torch.tensor(
                [0, bad_sqp.numel() - 16], dtype=torch.int64, device=device
            ),
            weights_tys=torch.tensor(
                [SparseType.INT4.as_int()] * 2, dtype=torch.uint8, device=device
            ),
            D_offsets=torch.tensor([0, dim, 2 * dim], dtype=torch.int32, device=device),
            update_weights=upd_d256,
            update_table_indices=torch.tensor([0, 1], dtype=torch.int32, device=device),
            update_row_indices=torch.tensor([1, 0], dtype=torch.int32, device=device),
            update_offsets=torch.tensor(
                [0, row_stride], dtype=torch.int64, device=device
            ),
            row_alignment=ROW_ALIGNMENT_SPLIT_QPARAMS_HYBRID,
        )
        self.assertTrue(torch.equal(bad_sqp, before))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA GPU unavailable")
    def test_lru_cache_populate_byte_row_alignment_4(self) -> None:
        device = torch.cuda.current_device()
        num_rows = 32
        raw_int4 = _make_quantized_rows(num_rows, 64, SparseType.INT4, seed=701)
        raw_int8 = _make_quantized_rows(num_rows, 64, SparseType.INT8, seed=702)
        w4_cpu, off4 = _pack_inline_tables(
            [
                (raw_int4, 64, SparseType.INT4),
                (raw_int8, 64, SparseType.INT8),
            ],
            row_alignment=4,
        )
        w4 = w4_cpu.to(device)

        hash_size_cumsum = torch.tensor(
            [0, num_rows, 2 * num_rows], dtype=torch.int64, device=device
        )
        total_cache_hash_size = 2 * num_rows
        cache_index_table_map = torch.cat(
            [
                torch.zeros((num_rows,), dtype=torch.int32, device=device),
                torch.ones((num_rows,), dtype=torch.int32, device=device),
            ]
        )
        weights_offsets = torch.tensor(off4, dtype=torch.int64, device=device)
        weights_tys = torch.tensor(
            [SparseType.INT4.as_int(), SparseType.INT8.as_int()],
            dtype=torch.uint8,
            device=device,
        )
        d_offsets = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)
        linear_cache_indices = torch.tensor(
            [0, 5, 19, num_rows + 2, num_rows + 11],
            dtype=torch.int64,
            device=device,
        )
        max_row_bytes = 68

        # 32-way (or 64-way on ROCm) associative lru_cache_populate_byte with row_alignment=4.
        assoc = 64 if TEST_WITH_ROCM else 32
        num_sets = 4
        lxu_cache_state = torch.full(
            (num_sets, assoc), -1, dtype=torch.int64, device=device
        )
        lxu_cache_weights = torch.zeros(
            (num_sets * assoc, max_row_bytes), dtype=torch.uint8, device=device
        )
        lru_state = torch.zeros((num_sets, assoc), dtype=torch.int64, device=device)

        torch.ops.fbgemm.lru_cache_populate_byte(
            w4,
            hash_size_cumsum,
            total_cache_hash_size,
            cache_index_table_map,
            weights_offsets,
            weights_tys,
            d_offsets,
            linear_cache_indices,
            lxu_cache_state,
            lxu_cache_weights,
            1,
            lru_state,
            4,
        )
        cache_locs = torch.ops.fbgemm.lxu_cache_lookup(
            linear_cache_indices,
            lxu_cache_state,
            total_cache_hash_size,
        )
        for idx_pos, lin_idx in enumerate(linear_cache_indices.tolist()):
            slot = int(cache_locs[idx_pos].item())
            self.assertGreaterEqual(slot, 0)
            if lin_idx < num_rows:
                self.assertTrue(
                    torch.equal(
                        lxu_cache_weights[slot, :36], raw_int4[lin_idx].to(device)
                    )
                )
            else:
                row_idx = lin_idx - num_rows
                self.assertTrue(
                    torch.equal(
                        lxu_cache_weights[slot, :68], raw_int8[row_idx].to(device)
                    )
                )

        # Direct-mapped lru_cache_populate_byte with row_alignment=4.
        dm_sets = 64
        dm_cache_state = torch.full((dm_sets, 1), -1, dtype=torch.int64, device=device)
        dm_cache_weights = torch.zeros(
            (dm_sets, max_row_bytes), dtype=torch.uint8, device=device
        )
        dm_lru_state = torch.zeros((dm_sets, 1), dtype=torch.int64, device=device)
        dm_miss_ts = torch.zeros((dm_sets, 1), dtype=torch.int64, device=device)

        torch.ops.fbgemm.direct_mapped_lru_cache_populate_byte(
            w4,
            hash_size_cumsum,
            total_cache_hash_size,
            cache_index_table_map,
            weights_offsets,
            weights_tys,
            d_offsets,
            linear_cache_indices,
            dm_cache_state,
            dm_cache_weights,
            1,
            dm_lru_state,
            dm_miss_ts,
            4,
        )
        dm_locs = torch.ops.fbgemm.direct_mapped_lxu_cache_lookup(
            linear_cache_indices,
            dm_cache_state,
            total_cache_hash_size,
        )
        for idx_pos, lin_idx in enumerate(linear_cache_indices.tolist()):
            slot = int(dm_locs[idx_pos].item())
            self.assertGreaterEqual(slot, 0)
            if lin_idx < num_rows:
                self.assertTrue(
                    torch.equal(
                        dm_cache_weights[slot, :36], raw_int4[lin_idx].to(device)
                    )
                )
            else:
                row_idx = lin_idx - num_rows
                self.assertTrue(
                    torch.equal(
                        dm_cache_weights[slot, :68], raw_int8[row_idx].to(device)
                    )
                )
