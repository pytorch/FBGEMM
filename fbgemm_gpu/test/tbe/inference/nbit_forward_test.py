#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
# pyre-ignore-all-errors[56]

import os
import random
import unittest
from collections.abc import Callable
from typing import Any

import hypothesis.strategies as st
import numpy as np
import torch
from fbgemm_gpu.split_embedding_configs import FP8QuantizationConfig, SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    IntNBitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    ComputeDevice,
    DEFAULT_ASSOC,
    SplitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.tbe.cache.cache_config import CacheAlgorithm
from fbgemm_gpu.tbe.config.embedding_config import (
    BoundsCheckMode,
    EmbeddingLocation,
    PoolingMode,
)
from fbgemm_gpu.tbe.utils import (
    b_indices,
    dequantize_embs,
    fake_quantize_embs,
    generate_requests,
    get_table_batched_offsets_from_dense,
    quantize_embs,
    round_up,
)
from hypothesis import assume, example, given, settings, Verbosity

from ..common import MAX_EXAMPLES, MAX_EXAMPLES_LONG_RUNNING, open_source
from .common import (
    FP8_EXPONENT_BIAS,
    FP8_EXPONENT_BITS,
    get_nbit_weights_ty,
    nbit_output_to_float,
    NBitFowardTestCommon,
    quantized_output_to_host,
)

if open_source:
    # pyre-ignore[21]
    from test_utils import gpu_unavailable, optests, skipIfNotRocm, TEST_WITH_ROCM
else:
    from fbgemm_gpu.test.test_utils import (
        gpu_unavailable,
        optests,
        skipIfNotRocm,
        TEST_WITH_ROCM,
    )


VERBOSITY: Verbosity = Verbosity.verbose


# Cases for ``test_nbit_forward_nan_zero_fill``. Each tuple is
# (name, weights_ty, D, output_dtype, weighted). The axes are chosen to
# exercise the async global->shared-memory zero-fill path added in D91496421
# (cp.async on CUDA sm80+; global_load_lds on ROCm gfx950/MI350):
#   - weighted=True also covers the indice-weights zero-fill branch
#   - weights_ty changes bytes-per-row => NumUint4LoadsPerRow
#   - large D forces >1 uint4 load per row (multi-iteration row-load loop)
NAN_ZERO_FILL_CASES: list[tuple[str, SparseType, int, SparseType, bool]] = [
    ("int4_small_weighted", SparseType.INT4, 160, SparseType.FP16, True),
    ("int4_small_unweighted", SparseType.INT4, 160, SparseType.FP16, False),
    ("int4_large_weighted", SparseType.INT4, 1024, SparseType.FP16, True),
    ("int8_large_unweighted", SparseType.INT8, 1024, SparseType.FP16, False),
    ("fp16_large_weighted", SparseType.FP16, 2048, SparseType.FP16, True),
]

_GPU_INT4_OPCHECK_SKIP_REASON: str = (
    "Operator outputs int4 tensors which do not support opcheck tests: "
    "copying the at::empty quantized output to another device asserts "
    "(qscheme on UnknownQuantizer), and the INT4 meta function returns "
    "[N, D] while the real output is [N, D+8]"
)


# pyre-ignore
additional_decorators: dict[str, list[Callable[..., Any]]] = {
    "test_faketensor__test_nbit_forward_cpu": [
        unittest.skip("Operator not implemented for Meta tensors"),
    ],
    "test_faketensor__test_nbit_forward_cpu_seq_int8": [
        unittest.skip("Operator not implemented for Meta tensors"),
    ],
    "test_faketensor__test_nbit_forward_cpu_seq_int4": {
        unittest.skip(
            "Operator outputs int4 tensors which do not support opcheck tests"
        ),
    },
    "test_schema__test_nbit_forward_cpu_seq_int4": {
        unittest.skip(
            "Operator outputs int4 tensors which do not support opcheck tests"
        ),
    },
    "test_autograd_registration__test_nbit_forward_cpu_seq_int4": {
        unittest.skip(
            "Operator outputs int4 tensors which do not support opcheck tests"
        ),
    },
    "test_aot_dispatch_static__test_nbit_forward_cpu_seq_int4": {
        unittest.skip(
            "Operator outputs int4 tensors which do not support opcheck tests"
        ),
    },
    "test_aot_dispatch_dynamic__test_nbit_forward_cpu_seq_int4": {
        unittest.skip(
            "Operator outputs int4 tensors which do not support opcheck tests"
        ),
    },
    "test_autograd_registration__test_nbit_forward_cpu_seq_int4_unaligned_row": [
        unittest.skip(
            "Operator outputs int4 tensors which do not support opcheck tests"
        ),
    ],
    "test_faketensor__test_nbit_forward_cpu_seq_int4_unaligned_row": [
        unittest.skip(
            "Operator outputs int4 tensors which do not support opcheck tests"
        ),
    ],
    "test_schema__test_nbit_forward_cpu_seq_int4_unaligned_row": [
        unittest.skip(
            "Operator outputs int4 tensors which do not support opcheck tests"
        ),
    ],
    "test_autograd_registration__test_nbit_forward_cpu_seq_ragged_matches_flat": [
        unittest.skip(
            "Operator outputs int4 tensors which do not support opcheck tests"
        ),
    ],
    "test_faketensor__test_nbit_forward_cpu_seq_ragged_matches_flat": [
        unittest.skip(
            "Operator outputs int4 tensors which do not support opcheck tests"
        ),
    ],
    "test_schema__test_nbit_forward_cpu_seq_ragged_matches_flat": [
        unittest.skip(
            "Operator outputs int4 tensors which do not support opcheck tests"
        ),
    ],
    "test_faketensor__test_nbit_forward_cpu_seq_no_indices": [
        unittest.skip("Operator outputs quantized tensors unsupported by FakeTensor"),
    ],
    "test_faketensor__test_nbit_forward_cpu_seq_rejects_index_at_row_count": [
        unittest.skip("Operator outputs quantized tensors unsupported by FakeTensor"),
    ],
    "test_faketensor__test_nbit_forward_gpu_seq_int4_pruned_rows_are_zero": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_faketensor__test_nbit_forward_gpu_seq_int4": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_faketensor__test_nbit_forward_gpu_seq_int4_matches_cpu_bytewise": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_schema__test_nbit_forward_gpu_seq_int4": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_schema__test_nbit_forward_gpu_seq_int4_matches_cpu_bytewise": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_autograd_registration__test_nbit_forward_gpu_seq_int4": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_autograd_registration__test_nbit_forward_gpu_seq_int4_matches_cpu_bytewise": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_faketensor__test_nbit_forward_gpu_seq_int4_cached": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_schema__test_nbit_forward_gpu_seq_int4_cached": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_autograd_registration__test_nbit_forward_gpu_seq_int4_cached": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_faketensor__test_nbit_forward_gpu_seq_int4_cache_matches_device_bytewise": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_schema__test_nbit_forward_gpu_seq_int4_cache_matches_device_bytewise": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_autograd_registration__test_nbit_forward_gpu_seq_int4_cache_matches_device_bytewise": [
        unittest.skip(_GPU_INT4_OPCHECK_SKIP_REASON),
    ],
    "test_pt2_compliant_tag_fbgemm_int_nbit_split_embedding_codegen_lookup_function": [
        unittest.skip(
            "Operator outputs int4 tensors which do not support opcheck tests"
        ),
    ],
}


@optests.generate_opcheck_tests(fast=True, additional_decorators=additional_decorators)
class NBitFowardTest(NBitFowardTestCommon):
    def _is_cpu_output_on_pinned_memory(self) -> bool:
        return (
            os.getenv("FBGEMM_TBE_CPU_OUTPUT_DISABLE_PINNED_MEMORY") != "1"
            and torch.cuda.is_available()
        )

    def execute_nbit_forward_fused_pooled_emb_quant_(
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weights_ty: SparseType,
        output_dtype: SparseType,
        weighted: bool,
        ref_module: (
            IntNBitTableBatchedEmbeddingBagsCodegen
            | SplitTableBatchedEmbeddingBagsCodegen
        ),
    ) -> None:
        D_alignment = max(weights_ty.align_size() for t in range(T))
        D_alignment = max(D_alignment, output_dtype.align_size())
        D = round_up(D, D_alignment)
        # ROCm kernels support BF16 output; CUDA kernels require sm80+.
        assume(
            output_dtype != SparseType.BF16
            or (
                torch.cuda.is_available()
                and (
                    torch.version.hip is not None
                    or torch.cuda.get_device_capability() >= (8, 0)
                )
            )
        )
        Ds = [
            round_up(
                np.random.randint(low=int(max(0.25 * D, 1)), high=int(1.0 * D)),
                D_alignment,
            )
            for _ in range(T)
        ]

        if ref_module == SplitTableBatchedEmbeddingBagsCodegen:
            # SplitTableBatchedEmbeddingBagsCodegen only supports D % 4 == 0
            # and D <= 2048
            D = min(round_up(D, 4), 2048)

        Ds = [D] * T
        E = int(10**log_E)
        Es = [np.random.randint(low=int(0.5 * E), high=int(2.0 * E)) for _ in range(T)]

        weights_ty_list = [weights_ty] * T
        managed = [EmbeddingLocation.DEVICE] * T
        op = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                (
                    "",
                    E,
                    D,
                    W_TY,
                    EmbeddingLocation(M),
                )
                for (E, D, M, W_TY) in zip(Es, Ds, managed, weights_ty_list)
            ],
            output_dtype=output_dtype,
            device=torch.cuda.current_device(),
        )
        # Initialize the random weights for int nbit table split embedding bag
        op.fill_random_weights()

        use_quant_ref = False
        if ref_module == SplitTableBatchedEmbeddingBagsCodegen:
            op_ref = SplitTableBatchedEmbeddingBagsCodegen(
                embedding_specs=[
                    (
                        E,
                        D,
                        EmbeddingLocation.DEVICE,
                        ComputeDevice.CUDA,
                    )
                    for (E, D) in zip(Es, Ds)
                ],
                weights_precision=SparseType.FP32,
                output_dtype=SparseType.FP32,
                device=torch.cuda.current_device(),
            )
        else:
            op_ref = IntNBitTableBatchedEmbeddingBagsCodegen(
                embedding_specs=[
                    (
                        "",
                        E,
                        D,
                        W_TY,
                        EmbeddingLocation(M),
                    )
                    for (E, D, M, W_TY) in zip(Es, Ds, managed, weights_ty_list)
                ],
                output_dtype=SparseType.FP32,
                device=torch.cuda.current_device(),
            )
            # Initialize the random weights for int nbit table split embedding bag
            op_ref.fill_random_weights()
            use_quant_ref = True

        # sync weights between two ops
        split_weights = op.split_embedding_weights()
        ref_split_weights = op_ref.split_embedding_weights()
        for t in range(T):
            weights, scale_shift = split_weights[t]
            if use_quant_ref:
                ref_weights, ref_scale_shift = ref_split_weights[t]
                self.assertEqual(weights.size(), ref_weights.size())
            else:
                ref_weights = ref_split_weights[t]
                ref_scale_shift = None
            element_size = weights_ty_list[t].bit_rate() / 8.0
            rand_tensor = torch.rand(
                weights.shape[0], int(weights.shape[1] / element_size)
            )
            rand_weights, rand_scale_shift = quantize_embs(
                rand_tensor, weights_ty_list[t]
            )
            weights.copy_(rand_weights)
            if use_quant_ref:
                ref_weights.copy_(rand_weights)
            else:
                deq_rand_weights = dequantize_embs(
                    rand_weights, rand_scale_shift, weights_ty_list[t], use_cpu=False
                )
                assert deq_rand_weights.dtype == torch.float32
                ref_weights.copy_(deq_rand_weights)

            if rand_scale_shift is not None:
                self.assertIsNotNone(scale_shift)
                scale_shift.copy_(rand_scale_shift)
                if use_quant_ref:
                    self.assertIsNotNone(ref_scale_shift)
                    ref_scale_shift.copy_(rand_scale_shift)

        requests = generate_requests(1, B, T, L, min(Es), reuse=0.1, weighted=weighted)
        for req in requests:
            if weighted:
                indices, offsets, per_sample_weights = req.unpack_3()
            else:
                indices, offsets = req.unpack_2()
                per_sample_weights = None
            lowp_pooled_output = op(
                indices=indices.int(),
                offsets=offsets.int(),
                per_sample_weights=per_sample_weights,
            )
            fp32_pooled_output = op_ref(
                indices=indices.int(),
                offsets=offsets.int(),
                per_sample_weights=per_sample_weights,
            )
            lowp_pooled_emb_split = [
                d + 8 if output_dtype == SparseType.INT8 else d for d in Ds
            ]
            lowp_pooled_output_per_table = torch.split(
                lowp_pooled_output, lowp_pooled_emb_split, dim=1
            )
            deq_lowp_pooled_output_per_table = [
                (
                    torch.ops.fbgemm.Fused8BitRowwiseQuantizedToFloat(t.contiguous())
                    if output_dtype == SparseType.INT8
                    else t.float()
                )
                for t in lowp_pooled_output_per_table
            ]
            fp32_pooled_output_per_table = torch.split(fp32_pooled_output, Ds, dim=1)
            dq_fp32_pooled_output_per_table = [
                (
                    torch.ops.fbgemm.Fused8BitRowwiseQuantizedToFloat(
                        torch.ops.fbgemm.FloatToFused8BitRowwiseQuantized(
                            t.contiguous()
                        ).contiguous()
                    ).contiguous()
                    if output_dtype == SparseType.INT8
                    else t.half().float()
                )
                for t in fp32_pooled_output_per_table
            ]
            cat_deq_lowp_pooled_output = torch.cat(
                deq_lowp_pooled_output_per_table, dim=1
            )
            cat_dq_fp32_pooled_output = torch.cat(
                dq_fp32_pooled_output_per_table, dim=1
            )
            torch.testing.assert_close(
                cat_deq_lowp_pooled_output,
                cat_dq_fp32_pooled_output,
                rtol=1e-2,
                atol=1e-2,
                equal_nan=True,
            )

    @unittest.skipIf(*gpu_unavailable)
    @example(
        T=2,
        D=32,
        B=4,
        log_E=3,
        L=3,
        weights_ty=SparseType.FP32,
        output_dtype=SparseType.BF16,
        weighted=False,
    )
    @example(
        T=2,
        D=32,
        B=4,
        log_E=3,
        L=3,
        weights_ty=SparseType.FP32,
        output_dtype=SparseType.BF16,
        weighted=True,
    )
    @given(
        T=st.integers(min_value=1, max_value=10),
        D=st.integers(min_value=2, max_value=128),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=0, max_value=20),
        weights_ty=st.sampled_from(
            [
                SparseType.FP32,
            ]
        ),
        output_dtype=st.sampled_from(
            [
                SparseType.FP32,
                SparseType.FP16,
                SparseType.BF16,
            ]
        ),
        weighted=st.booleans(),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_nbit_forward_fused_pooled_emb_quant_against_ref(
        self,
        **kwargs: Any,
    ) -> None:
        """
        Test IntNBitTableBatchedEmbeddingBagsCodegen against another
        implementation
        """
        self.execute_nbit_forward_fused_pooled_emb_quant_(
            ref_module=SplitTableBatchedEmbeddingBagsCodegen,
            **kwargs,
        )

    @unittest.skipIf(*gpu_unavailable)
    def test_nbit_forward_fused_pooled_emb_quant_nan_weighted(self) -> None:
        # Hash size
        E = 10
        # Embedding dimensoin
        D = 160
        # Pooling factor
        L = 64

        # Use TBE training op as a reference
        op_ref = SplitTableBatchedEmbeddingBagsCodegen(
            [
                (E, D, EmbeddingLocation.DEVICE, ComputeDevice.CUDA),
            ],
            weights_precision=SparseType.FP32,
            output_dtype=SparseType.FP32,
            device=torch.cuda.current_device(),
        )

        # Instantiate TBE inference
        op = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                (
                    "",
                    E,
                    D,
                    SparseType.INT4,
                    EmbeddingLocation.DEVICE,
                ),
            ],
            output_dtype=SparseType.FP16,
        )

        # Initialize weights_ref with 1.0
        weights_ref = op_ref.split_embedding_weights()
        weights_ref[0].fill_(1.0)

        # Copy weights_ref to weights
        op.initialize_weights()
        weights = op.split_embedding_weights()
        quant_weights, quant_scale_shift = quantize_embs(
            weights_ref[0], SparseType.INT4
        )
        weights[0][0].copy_(quant_weights)
        weights[0][1].copy_(quant_scale_shift)

        # Generate inputs
        indices = torch.as_tensor(
            [0] * L, device=torch.cuda.current_device(), dtype=torch.int
        )
        offsets = torch.as_tensor(
            [0, L], device=torch.cuda.current_device(), dtype=torch.int
        )
        per_sample_weights = torch.arange(
            L, device=torch.cuda.current_device(), dtype=torch.float
        )

        # Set a bunch of indices to -1 to simulate pruning.
        pruned_indices = indices.clone().detach()
        prune_select = torch.arange(pruned_indices.numel()) % 8 == 0
        pruned_indices[prune_select] = -1

        # Pre-prune per_sample_weights for reference
        pruned_per_sample_weights = per_sample_weights.clone().detach()
        pruned_per_sample_weights[prune_select] = 0.0

        # Run reference
        output_ref = op_ref(
            indices=indices,
            offsets=offsets,
            per_sample_weights=pruned_per_sample_weights,
        )

        # Initialize shared memory to NaNs.
        torch.ops.fbgemm.initialize_nan_shared_mem(torch.cuda.current_device())

        # Run test
        output = op(
            indices=pruned_indices,
            offsets=offsets,
            per_sample_weights=per_sample_weights,
        )

        # Expect the outputs to be bit-wise equivalent
        assert torch.equal(output_ref, output)

    def _execute_nan_zero_fill(
        self,
        weights_ty: SparseType,
        D: int,
        output_dtype: SparseType,
        weighted: bool,
    ) -> None:
        device = torch.cuda.current_device()
        E = 100
        D_alignment = (
            1 if weights_ty.bit_rate() % 8 == 0 else int(8 / weights_ty.bit_rate())
        )
        D = round_up(D, D_alignment)

        op = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[("", E, D, weights_ty, EmbeddingLocation.DEVICE)],
            output_dtype=output_dtype,
            pooling_mode=PoolingMode.SUM,
            device=device,
        )
        op.fill_random_weights()

        # Overwrite every row with 1.0 (dequant of 1.0 is exact for these types).
        quant_weights, quant_scale_shift = quantize_embs(torch.ones(E, D), weights_ty)
        weights, scale_shift = op.split_embedding_weights()[0]
        weights.copy_(quant_weights)
        if quant_scale_shift is not None:
            self.assertIsNotNone(scale_shift)
            scale_shift.copy_(quant_scale_shift)

        # Ragged bag lengths: include values not divisible by kRowUnroll (=4)
        # and a long tail, so padding rows (input_row_idx >= Ls[i]) drive the
        # predicate false in addition to pruning.
        Ls = [1, 3, 4, 7, 8, 11, 63, 64]
        B = len(Ls)
        total = sum(Ls)
        offsets = torch.tensor([0, *np.cumsum(Ls)], dtype=torch.int, device=device)
        indices = torch.randint(0, E, (total,), dtype=torch.int, device=device)
        per_sample_weights = (
            torch.arange(total, dtype=torch.float, device=device) if weighted else None
        )

        # Prune every 3rd position to -1 (idx == -1 => predicate false).
        prune_mask = torch.arange(total) % 3 == 0
        pruned_indices = indices.clone()
        pruned_indices[prune_mask.to(device)] = -1

        # Analytic expected output: per bag, every dim is identical.
        kept = (~prune_mask).float()
        if weighted:
            assert per_sample_weights is not None
            contrib = per_sample_weights.cpu() * kept
        else:
            contrib = kept
        expected = torch.zeros(B, D, dtype=torch.float)
        for b in range(B):
            start, end = int(offsets[b]), int(offsets[b + 1])
            expected[b, :] = contrib[start:end].sum()

        # Poison shared memory so a missed zero-fill surfaces as a NaN.
        torch.ops.fbgemm.initialize_nan_shared_mem(device)
        output = op(
            indices=pruned_indices,
            offsets=offsets,
            per_sample_weights=per_sample_weights,
        )

        torch.testing.assert_close(
            output.float().cpu(),
            expected,
            atol=1.0e-2,
            rtol=1.0e-2,
            equal_nan=False,  # NaN leak from a broken zero-fill must fail
        )

    @unittest.skipIf(*gpu_unavailable)
    def test_nbit_forward_nan_zero_fill(self) -> None:
        """Verify async global->shared-memory zero-fill (D91496421) for predicate-false rows.

        Every embedding row is set to 1.0, so a SUM bag has an analytic value
        that is independent of the kernel: the count of non-pruned indices
        (unweighted) or the sum of per-sample weights at non-pruned positions
        (weighted). Shared memory is pre-poisoned with NaNs, so if the zero-fill
        path (pred_guard=false for pruned idx==-1 and for padding rows where
        input_row_idx >= Ls[i]) fails to write zeros, the NaNs leak into the
        output and break the comparison (equal_nan=False).

        Cases are run in a deterministic loop (not ``parameterized``) because
        the test target uses static listing, which rejects runtime-generated
        tests.

        The test itself is hardware agnostic and passes on any GPU. The real
        async path is compiled on CUDA sm80+ (cp.async); on all other NVIDIA
        and AMD hardware it falls back to a behavior-identical synchronous
        copy. NOTE (MI350-specific): on ROCm the async path is compiled only on
        gfx950/MI350 (global_load_lds) -- other AMD GPUs (e.g. gfx942/MI300)
        take the synchronous fallback.
        """
        for name, weights_ty, D, output_dtype, weighted in NAN_ZERO_FILL_CASES:
            with self.subTest(case=name):
                self._execute_nan_zero_fill(weights_ty, D, output_dtype, weighted)

    @unittest.skipIf(*gpu_unavailable)
    @skipIfNotRocm("Bag packing is a ROCm-only kernel path")
    def test_nbit_forward_packed_bags_uneven_pooling(self) -> None:
        """Verify pooling when bags packed into one warp/wave have unequal Ls.

        Every embedding row is set to 1.0 and no index is pruned, so a SUM bag
        has an analytic value independent of the kernel: its own pooling factor
        L. The bag lengths alternate short/long so that bags sharing a
        warp/wave never agree, and the long ones span several iterations of the
        row-load loop.

        This pattern is the point of the test: with uniform lengths, a kernel
        that applies one bag's L to its neighbour still produces the right
        answer, so the bug class is invisible.

        NOTE (ROCm-specific): bag packing is gated on
        TBE_ROCM_INFERENCE_PACKED_BAGS, and INT4 with D=160 is a shape small
        enough for more than one bag to fit a wave. Nothing packs elsewhere, so
        the test is skipped there rather than silently checking something other
        than what its name describes.
        """
        device = torch.cuda.current_device()
        E = 100
        D = 160

        op = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[("", E, D, SparseType.INT4, EmbeddingLocation.DEVICE)],
            output_dtype=SparseType.FP16,
            pooling_mode=PoolingMode.SUM,
            device=device,
        )
        op.fill_random_weights()

        # Overwrite every row with 1.0 (dequant of 1.0 is exact for INT4).
        quant_weights, quant_scale_shift = quantize_embs(
            torch.ones(E, D), SparseType.INT4
        )
        weights, scale_shift = op.split_embedding_weights()[0]
        weights.copy_(quant_weights)
        if quant_scale_shift is not None:
            self.assertIsNotNone(scale_shift)
            scale_shift.copy_(quant_scale_shift)

        # Alternating lengths: adjacent bags, which are the ones packed
        # together, differ by a wide margin.
        Ls = [1, 64, 1, 64, 1, 64, 1, 64]
        B = len(Ls)
        total = sum(Ls)
        offsets = torch.tensor([0, *np.cumsum(Ls)], dtype=torch.int, device=device)
        indices = torch.randint(0, E, (total,), dtype=torch.int, device=device)

        # Every row is 1.0 and nothing is pruned, so each bag sums to its own L.
        expected = torch.zeros(B, D, dtype=torch.float)
        for b, L in enumerate(Ls):
            expected[b, :] = L

        output = op(indices=indices, offsets=offsets)

        torch.testing.assert_close(
            output.float().cpu(),
            expected,
            atol=1.0e-2,
            rtol=1.0e-2,
        )

    def test_nbit_forward_cpu_multi_table_pooled_no_prezero(self) -> None:
        """Multi-table CPU SUM-pooled nbit forward writes every output column itself.

        This pins the invariant the pooled-output ``output.fill_(0)`` pre-zero is
        redundant against: for FP32/FP16/BF16 the per-table ``D_offsets`` fully
        partition ``[0, total_D)``, so each table overwrites only its own column
        slice and, together, every column of every row is written -- including
        empty (L == 0) and fully-pruned bags, which the kernel zeroes itself. Any
        column a table failed to write would surface as leaked/uninitialized memory,
        caught here by the exact-value and finite checks.

        Uses distinct per-table D so the column partitioning is non-trivial, and
        every embedding row set to 1.0 so each output column equals the count of
        non-pruned indices in that (table, bag).
        """
        E = 100
        Ds = [16, 24, 40]  # distinct per-table widths -> non-trivial D_offsets
        T = len(Ds)
        # Ragged per-(table, bag) lengths; include empty bags (L == 0).
        Ls = [
            [0, 2, 5, 0, 3, 4],
            [1, 0, 4, 2, 0, 6],
            [3, 3, 0, 1, 5, 0],
        ]
        B = len(Ls[0])
        fully_pruned = [4, 2, 3]  # per table: a non-empty bag whose indices are all -1

        for output_dtype in (SparseType.FP32, SparseType.FP16, SparseType.BF16):
            with self.subTest(output_dtype=output_dtype):
                op = IntNBitTableBatchedEmbeddingBagsCodegen(
                    embedding_specs=[
                        ("", E, Ds[t], SparseType.FP16, EmbeddingLocation.HOST)
                        for t in range(T)
                    ],
                    output_dtype=output_dtype,
                    pooling_mode=PoolingMode.SUM,
                    device="cpu",
                )
                op.fill_random_weights()

                # Overwrite every row of every table with 1.0 (exact in fp16).
                for t in range(T):
                    quant_weights, quant_scale_shift = quantize_embs(
                        torch.ones(E, Ds[t]), SparseType.FP16
                    )
                    weights, scale_shift = op.split_embedding_weights()[t]
                    weights.copy_(quant_weights)
                    if quant_scale_shift is not None:
                        self.assertIsNotNone(scale_shift)
                        scale_shift.copy_(quant_scale_shift)

                # Build indices/offsets in (table, bag) order, pruning ~1/3 of
                # indices plus the designated fully-pruned bag per table.
                all_indices: list[int] = []
                offsets: list[int] = [0]
                expected = torch.zeros(B, sum(Ds), dtype=torch.float)
                d_prefix = np.cumsum([0, *Ds]).tolist()
                running = 0
                for t in range(T):
                    for b in range(B):
                        kept = 0
                        for _ in range(Ls[t][b]):
                            prune = (b == fully_pruned[t]) or (running % 3 == 0)
                            all_indices.append(-1 if prune else (running % E))
                            kept += 0 if prune else 1
                            running += 1
                        offsets.append(len(all_indices))
                        expected[b, d_prefix[t] : d_prefix[t + 1]] = float(kept)

                output = op(
                    indices=torch.tensor(all_indices, dtype=torch.int),
                    offsets=torch.tensor(offsets, dtype=torch.int),
                )

                self.assertEqual(tuple(output.shape), (B, sum(Ds)))
                self.assertTrue(torch.isfinite(output.float()).all().item())
                torch.testing.assert_close(
                    output.float().cpu(),
                    expected,
                    atol=1.0e-2,
                    rtol=1.0e-2,
                    equal_nan=False,  # leaked uninitialized data (NaN) must fail
                )

    def test_nbit_forward_cpu_multi_table_out_of_bounds_all_tables_defined(
        self,
    ) -> None:
        """An out-of-bounds index in ONE table of a multi-table pooled op is clamped
        by the CPU bounds check, and every table's output slice stays finite and
        fully written -- no path leaves the pooled output partially uninitialized,
        even across the per-table column partition."""
        E = 100
        Ds = [16, 32]
        op = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                ("", E, Ds[0], SparseType.INT8, EmbeddingLocation.HOST),
                ("", E, Ds[1], SparseType.INT8, EmbeddingLocation.HOST),
            ],
            output_dtype=SparseType.FP16,
            pooling_mode=PoolingMode.SUM,
            device="cpu",
        )
        op.fill_random_weights()

        # (table, bag) order: t0b0 in-range, t0b1 empty, t1b0 out-of-range
        # (clamped to row 0), t1b1 in-range.
        indices = torch.tensor([0, E + 5, 3], dtype=torch.int)
        offsets = torch.tensor([0, 1, 1, 2, 3], dtype=torch.int)
        output = op(indices=indices, offsets=offsets)

        self.assertEqual(tuple(output.shape), (2, sum(Ds)))
        self.assertTrue(torch.isfinite(output.float()).all().item())

    def _execute_cpu_pooled_zero_fill(
        self,
        weights_ty: SparseType,
        D: int,
        output_dtype: SparseType,
        Ls: list[int],
        prune_positions: set[int],
        weighted: bool,
    ) -> None:
        """Run a single-table CPU SUM-pooled nbit forward with every embedding row
        set to 1.0; empty and fully-pruned bags must come back exactly 0."""
        E = 100
        D_alignment = (
            1 if weights_ty.bit_rate() % 8 == 0 else int(8 / weights_ty.bit_rate())
        )
        D = round_up(D, D_alignment)

        op = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[("", E, D, weights_ty, EmbeddingLocation.HOST)],
            output_dtype=output_dtype,
            pooling_mode=PoolingMode.SUM,
            device="cpu",
        )
        op.fill_random_weights()

        quant_weights, quant_scale_shift = quantize_embs(torch.ones(E, D), weights_ty)
        weights, scale_shift = op.split_embedding_weights()[0]
        weights.copy_(quant_weights)
        if quant_scale_shift is not None:
            self.assertIsNotNone(scale_shift)
            scale_shift.copy_(quant_scale_shift)

        B = len(Ls)
        total = sum(Ls)
        offsets = torch.tensor([0, *np.cumsum(Ls)], dtype=torch.int)
        indices = torch.randint(0, E, (total,), dtype=torch.int)
        per_sample_weights = (
            torch.arange(total, dtype=torch.float) if weighted else None
        )

        prune_mask = torch.zeros(total, dtype=torch.bool)
        for p in prune_positions:
            prune_mask[p] = True
        pruned_indices = indices.clone()
        pruned_indices[prune_mask] = -1

        kept = (~prune_mask).float()
        if weighted:
            assert per_sample_weights is not None
            contrib = per_sample_weights * kept
        else:
            contrib = kept
        expected = torch.zeros(B, D, dtype=torch.float)
        for b in range(B):
            start, end = int(offsets[b]), int(offsets[b + 1])
            expected[b, :] = contrib[start:end].sum()

        output = op(
            indices=pruned_indices,
            offsets=offsets,
            per_sample_weights=per_sample_weights,
        )

        actual = output.float().cpu()
        zero_rows = (expected == 0).all(dim=1)
        torch.testing.assert_close(
            actual[zero_rows],
            expected[zero_rows],
            atol=0.0,
            rtol=0.0,
            equal_nan=False,
        )
        torch.testing.assert_close(
            actual[~zero_rows],
            expected[~zero_rows],
            atol=1.0e-2,
            rtol=1.0e-2,
            equal_nan=False,
        )

    # Only the quantized (int8/int4) SpMDM kernels honor the -1 prune
    # sentinel; the full-precision kernel aborts on any negative index.
    _PRUNE_SENTINEL_SUPPORTED: frozenset[SparseType] = frozenset(
        {SparseType.INT8, SparseType.INT4}
    )

    def test_nbit_forward_cpu_empty_and_pruned_bags_zero_fill(self) -> None:
        """Empty and fully-pruned bags must come back exactly 0.

        Empty bags (L == 0) at the start, middle, and end for every weight
        type; int8/int4 additionally get ~1/3 of indices pruned to -1.
        """
        Ls = [0, 1, 0, 3, 4, 0, 7, 8]
        total = sum(Ls)
        all_prune_positions = {i for i in range(total) if i % 3 == 0}
        cases = [
            (SparseType.INT8, 24, SparseType.FP32),
            (SparseType.INT4, 24, SparseType.FP16),
            (SparseType.FP16, 32, SparseType.BF16),
        ]
        for weights_ty, D, output_dtype in cases:
            prune_positions = (
                all_prune_positions
                if weights_ty in self._PRUNE_SENTINEL_SUPPORTED
                else set()
            )
            for weighted in (False, True):
                with self.subTest(
                    weights_ty=weights_ty,
                    output_dtype=output_dtype,
                    weighted=weighted,
                ):
                    self._execute_cpu_pooled_zero_fill(
                        weights_ty, D, output_dtype, Ls, prune_positions, weighted
                    )

    def test_nbit_forward_cpu_out_of_bounds_index_stays_defined(self) -> None:
        """An out-of-bounds index is clamped to row 0, so output stays finite."""
        E, D = 100, 16
        op = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[("", E, D, SparseType.INT8, EmbeddingLocation.HOST)],
            output_dtype=SparseType.FP16,
            pooling_mode=PoolingMode.SUM,
            device="cpu",
        )
        op.fill_random_weights()

        offsets = torch.tensor([0, 1, 2], dtype=torch.int)
        indices = torch.tensor([0, E + 5], dtype=torch.int)
        output = op(indices=indices, offsets=offsets)

        self.assertEqual(tuple(output.shape), (2, D))
        self.assertTrue(torch.isfinite(output.float()).all().item())

    @unittest.skipIf(*gpu_unavailable)
    @example(
        T=2,
        D=32,
        B=4,
        log_E=3,
        L=3,
        weights_ty=SparseType.INT8,
        output_dtype=SparseType.BF16,
    )
    @given(
        T=st.integers(min_value=1, max_value=10),
        D=st.integers(min_value=2, max_value=128),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=0, max_value=20),
        weights_ty=st.sampled_from(
            [
                SparseType.FP32,
                SparseType.FP16,
                SparseType.INT8,
                SparseType.INT4,
                # FIXME: INT2 caused big numerical error for this test
                # SparseType.INT2,
            ]
        ),
        output_dtype=st.sampled_from(
            [
                SparseType.FP16,
                SparseType.BF16,
                SparseType.INT8,
                # SparseType.INT4,
            ]
        ),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_nbit_forward_fused_pooled_emb_quant(
        self,
        **kwargs: Any,
    ) -> None:
        self.execute_nbit_forward_fused_pooled_emb_quant_(
            weighted=False,
            ref_module=IntNBitTableBatchedEmbeddingBagsCodegen,
            **kwargs,
        )

    @unittest.skipIf(
        TEST_WITH_ROCM,
        "This test is currently running into failing on rocm clang in OSS, and is being investigated.",
    )
    @given(
        nbit_weights_ty=get_nbit_weights_ty(),
        use_array_for_index_remapping=st.booleans(),
        do_pruning=st.booleans(),
        pooling_mode=st.sampled_from(
            [PoolingMode.SUM, PoolingMode.NONE, PoolingMode.MEAN]
        ),
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
        output_dtype=st.sampled_from(
            [SparseType.FP32, SparseType.FP16, SparseType.BF16]
        ),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_nbit_forward_cpu(
        self,
        nbit_weights_ty: SparseType | None,
        use_array_for_index_remapping: bool,
        do_pruning: bool,
        pooling_mode: PoolingMode,
        indices_dtype: torch.dtype,
        output_dtype: SparseType,
    ) -> None:
        use_cpu = True
        T = random.randint(1, 50)
        B = random.randint(0, 128)
        L = random.randint(0, 32)
        D = random.randint(2, 2048)
        log_E = random.randint(2, 4)

        use_cache = False
        # cache_algorithm is don't care as we don't use cache.
        cache_algorithm = CacheAlgorithm.LRU

        mixed = random.choice([True, False])
        if pooling_mode == PoolingMode.SUM:
            weighted = random.choice([True, False])
        else:
            weighted = False

        if nbit_weights_ty is None:
            # don't care when mixed type is used.
            weights_ty: SparseType = SparseType.INT8
            mixed_weights_ty = True
        else:
            weights_ty: SparseType = nbit_weights_ty
            mixed_weights_ty = False

        self.execute_nbit_forward_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            pooling_mode,
            weights_ty,
            use_cache,
            cache_algorithm,
            use_cpu,
            use_array_for_index_remapping,
            do_pruning,
            mixed_weights_ty,
            indices_dtype,
            output_dtype,
        )

    @given(
        weights_ty=st.sampled_from(
            [SparseType.INT8, SparseType.INT4, SparseType.FP16, SparseType.FP32]
        ),
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
    )
    @settings(deadline=None, max_examples=20)
    def test_nbit_forward_cpu_with_table_sharing(
        self,
        weights_ty: SparseType,
        indices_dtype: torch.dtype,
    ) -> None:
        """Test CPU forward with non-identity feature_table_map.

        When feature_table_map reorders features vs physical tables,
        weights_offsets become non-monotonic. This previously caused a
        false positive bounds check error in the FBGEMM kernel because
        num_rows was computed from the difference of non-monotonic offsets.

        Also tests table sharing (duplicate entries in feature_table_map)
        where multiple logical features map to the same physical table.
        """
        T_ = 3  # physical tables
        Es = [100, 200, 300]  # rows per physical table
        D = 32  # embedding dimension
        B = 4  # batch size
        L = 5  # bag length

        # Reversed feature_table_map with duplicates (table sharing):
        # 5 logical features -> 3 physical tables.
        # Physical table 0 is shared by logical features 3 and 4.
        feature_table_map = [2, 1, 0, 0, 2]
        T = len(feature_table_map)  # number of logical features

        D_alignment = max(
            1 if weights_ty.bit_rate() % 8 == 0 else int(8 / weights_ty.bit_rate()),
            1,
        )
        D = round_up(D, D_alignment)

        cc = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                ("", E, D, weights_ty, EmbeddingLocation.HOST) for E in Es
            ],
            feature_table_map=feature_table_map,
            pooling_mode=PoolingMode.SUM,
            device="cpu",
            output_dtype=SparseType.FP16,
            indices_dtype=indices_dtype,
        )
        cc.fill_random_weights()

        # Create one reference nn.EmbeddingBag per physical table, then
        # map logical features to the corresponding physical table's module.
        # Features sharing a physical table must share the same reference
        # weights, so we fill weights once per physical table.
        bs_physical = [torch.nn.EmbeddingBag(E, D, mode="sum", sparse=True) for E in Es]

        for physical_t in range(T_):
            weights, scale_shift = cc.split_embedding_weights()[physical_t]
            fake_quantize_embs(
                weights,
                scale_shift,
                bs_physical[physical_t].weight.detach(),
                weights_ty,
                use_cpu=True,
            )

        bs = [bs_physical[feature_table_map[t]] for t in range(T)]

        # Create valid indices: logical feature t maps to physical table
        # feature_table_map[t] with Es[feature_table_map[t]] rows.
        # Include the max valid index (Es[physical_t] - 1) in the first
        # position of each feature to verify that num_rows is computed
        # correctly. If num_rows were too small (e.g. negative due to
        # non-monotonic weights_offsets), these boundary indices would
        # trigger the FBGEMM kernel bounds check error.
        xs = [
            torch.randint(low=0, high=Es[feature_table_map[t]], size=(B, L))
            for t in range(T)
        ]
        for t in range(T):
            xs[t][0, 0] = Es[feature_table_map[t]] - 1  # max valid index
        x = torch.cat([x.view(1, B, L) for x in xs], dim=0)
        indices, offsets = get_table_batched_offsets_from_dense(x, use_cpu=True)
        indices = indices.to(dtype=indices_dtype)
        offsets = offsets.to(dtype=indices_dtype)

        # Run TBE forward — should NOT raise false positive bounds check.
        fc2 = cc(indices, offsets)

        # Compute reference output.
        fs = [b_indices(b, x, use_cpu=True, do_pooling=True) for (b, x) in zip(bs, xs)]
        f = torch.cat([f.view(B, -1) for f in fs], dim=1)

        torch.testing.assert_close(
            fc2.float().cpu(),
            f.float().cpu(),
            atol=1.0e-2,
            rtol=1.0e-2,
        )

    @given(
        weights_ty=st.sampled_from(
            [SparseType.INT8, SparseType.INT4, SparseType.FP16, SparseType.FP32]
        ),
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
    )
    @settings(deadline=None, max_examples=20)
    def test_nbit_forward_cpu_with_no_table_sharing(
        self,
        weights_ty: SparseType,
        indices_dtype: torch.dtype,
    ) -> None:
        """Test CPU forward with non-permuted feature_table_map (no table sharing).

        Uses an identity-ordered feature_table_map without duplicates,
        so weights_offsets remain monotonic. This is a baseline to verify
        the physical offsets reconstruction does not regress the common case.
        """
        T_ = 3  # physical tables
        Es = [100, 200, 300]  # rows per physical table
        D = 32  # embedding dimension
        B = 4  # batch size
        L = 5  # bag length

        # Non-permuted feature_table_map without duplicates:
        # 3 logical features -> 3 physical tables, identity order.
        feature_table_map = [0, 1, 2]
        T = len(feature_table_map)

        D_alignment = max(
            1 if weights_ty.bit_rate() % 8 == 0 else int(8 / weights_ty.bit_rate()),
            1,
        )
        D = round_up(D, D_alignment)

        cc = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                ("", E, D, weights_ty, EmbeddingLocation.HOST) for E in Es
            ],
            feature_table_map=feature_table_map,
            pooling_mode=PoolingMode.SUM,
            device="cpu",
            output_dtype=SparseType.FP16,
            indices_dtype=indices_dtype,
        )
        cc.fill_random_weights()

        bs_physical = [torch.nn.EmbeddingBag(E, D, mode="sum", sparse=True) for E in Es]

        for physical_t in range(T_):
            weights, scale_shift = cc.split_embedding_weights()[physical_t]
            fake_quantize_embs(
                weights,
                scale_shift,
                bs_physical[physical_t].weight.detach(),
                weights_ty,
                use_cpu=True,
            )

        bs = [bs_physical[feature_table_map[t]] for t in range(T)]

        xs = [
            torch.randint(low=0, high=Es[feature_table_map[t]], size=(B, L))
            for t in range(T)
        ]
        for t in range(T):
            xs[t][0, 0] = Es[feature_table_map[t]] - 1  # max valid index
        x = torch.cat([x.view(1, B, L) for x in xs], dim=0)
        indices, offsets = get_table_batched_offsets_from_dense(x, use_cpu=True)
        indices = indices.to(dtype=indices_dtype)
        offsets = offsets.to(dtype=indices_dtype)

        fc2 = cc(indices, offsets)

        fs = [b_indices(b, x, use_cpu=True, do_pooling=True) for (b, x) in zip(bs, xs)]
        f = torch.cat([f.view(B, -1) for f in fs], dim=1)

        torch.testing.assert_close(
            fc2.half().cpu(),
            f.half().cpu(),
            atol=1.0e-2,
            rtol=1.0e-2,
        )

    @given(
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
        weights_ty_and_D=st.sampled_from(
            [
                (SparseType.FP32, 1024),  # limited by SM
                (SparseType.FP16, 2048),  # limited by SM
                (SparseType.INT8, 4092),  # 4 bytes for scale&bias
                (SparseType.FP8, 4096),
                (SparseType.INT4, 4088),  # 4 bytes for scale&bias
                (SparseType.INT2, 4080),  # 4 bytes for scale&bias
            ]
        ),
    )
    @settings(deadline=None)
    @unittest.skipIf(*gpu_unavailable)
    def test_nbit_forward_gpu_no_cache_max_sizes(
        self, indices_dtype: torch.dtype, weights_ty_and_D: tuple[SparseType, int]
    ) -> None:
        weights_ty, D = weights_ty_and_D
        self.execute_nbit_forward_(
            T=1,
            D=D,  # 128B*8 < D <= 128B*16
            B=128,
            log_E=2,
            L=4,
            weighted=False,
            mixed=False,
            pooling_mode=PoolingMode.SUM,
            weights_ty=weights_ty,
            use_cache=False,
            cache_algorithm=CacheAlgorithm.LRU,
            use_cpu=False,
            use_array_for_index_remapping=True,
            do_pruning=False,
            mixed_weights_ty=False,
            indices_dtype=indices_dtype,
            output_dtype=SparseType.FP16,
        )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        weights_ty=st.sampled_from([SparseType.INT2, SparseType.INT4, SparseType.INT8]),
        D=st.sampled_from([256, 512, 1024]),
        output_dtype=st.sampled_from([SparseType.FP32, SparseType.FP16]),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES,
        deadline=None,
        # `optests.generate_opcheck_tests` wraps this method with multiple
    )
    def test_nbit_forward_gpu_no_cache_nobag_aligned_D(
        self,
        weights_ty: SparseType,
        D: int,
        output_dtype: SparseType,
    ) -> None:
        # Deterministic coverage for the D106106843 ROCm fast-path trigger:
        # ``D % (kWarpSize * kOutputsPerThread) == 0`` for INT-weight nobag.
        #
        # On wave-64 ROCm with kOutputsPerThread = 32 // bit_width, the
        # runtime gate fires when D is divisible by 256 (INT8), 512 (INT4),
        # or 1024 (INT2). The pinned matrix below covers all three INT
        # primitive types across ``D in {256, 512, 1024}`` for the
        # float-output store branch.
        #
        # On master and on CUDA the fast path is not rendered (the codegen
        # gate is false), so this test exercises the slow path. After
        # D106106843 lands, the same divisibility-aligned cases additionally
        # hit the fast path on ROCm — without changing the assertions.
        assume(weights_ty != SparseType.INT2 or output_dtype != SparseType.FP32)

        self.execute_nbit_forward_(
            T=1,
            D=D,
            B=4,
            log_E=2,
            L=4,
            weighted=False,
            mixed=False,
            pooling_mode=PoolingMode.NONE,
            weights_ty=weights_ty,
            use_cache=False,
            cache_algorithm=CacheAlgorithm.LRU,
            use_cpu=False,
            use_array_for_index_remapping=True,
            do_pruning=False,
            mixed_weights_ty=False,
            indices_dtype=torch.int32,
            output_dtype=output_dtype,
        )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        nbit_weights_ty=get_nbit_weights_ty(),
        use_array_for_index_remapping=st.booleans(),
        do_pruning=st.booleans(),
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
        output_dtype=st.sampled_from([SparseType.FP32, SparseType.FP16]),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_nbit_forward_gpu_no_cache(
        self,
        nbit_weights_ty: SparseType | None,
        use_array_for_index_remapping: bool,
        indices_dtype: torch.dtype,
        do_pruning: bool,
        output_dtype: SparseType,
    ) -> None:
        # NOTE: The combination of INT2 and FP32 as weight and output types, respectively, is
        # currently not supported.
        assume(nbit_weights_ty != SparseType.INT2 or output_dtype != SparseType.FP32)

        # NOTE: Hash-based index remapping in general is an experimental feature
        assume(indices_dtype == torch.int32 or use_array_for_index_remapping)

        use_cpu = False
        T = random.randint(1, 50)
        B = random.randint(0, 128)
        L = random.randint(0, 32)
        D = random.randint(2, 2048)
        log_E = random.randint(2, 4)

        use_cache = False
        # cache_algorithm is don't care as we don't use cache.
        cache_algorithm = CacheAlgorithm.LRU

        pooling_mode = random.choice(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        )
        if pooling_mode == PoolingMode.NONE:
            mixed = False
        else:
            mixed = random.choice([True, False])
        if pooling_mode == PoolingMode.SUM:
            weighted = random.choice([True, False])
        else:
            weighted = False

        if nbit_weights_ty is None:
            # don't care when mixed type is used.
            weights_ty: SparseType = SparseType.INT8
            mixed_weights_ty = True
        else:
            weights_ty: SparseType = nbit_weights_ty
            mixed_weights_ty = False

        self.execute_nbit_forward_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            pooling_mode,
            weights_ty,
            use_cache,
            cache_algorithm,
            use_cpu,
            use_array_for_index_remapping,
            do_pruning,
            mixed_weights_ty,
            indices_dtype,
            output_dtype,
        )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        weights_ty=st.sampled_from(
            [
                SparseType.FP32,
                SparseType.FP16,
                SparseType.INT8,
                SparseType.INT4,
                SparseType.INT2,
            ]
        ),
        cache_algorithm=st.sampled_from(CacheAlgorithm),
        associativity=st.sampled_from([1, DEFAULT_ASSOC]),
        do_pruning=st.booleans(),
        use_array_for_index_remapping=st.booleans(),
    )
    @settings(verbosity=VERBOSITY, max_examples=MAX_EXAMPLES, deadline=None)
    def test_nbit_forward_uvm_cache(
        self,
        weights_ty: SparseType,
        cache_algorithm: CacheAlgorithm,
        associativity: int,
        do_pruning: bool,
        use_array_for_index_remapping: bool,
    ) -> None:
        assume(cache_algorithm == CacheAlgorithm.LRU or associativity != 1)

        T = random.randint(1, 5)
        B = random.randint(1, 128)
        L = random.randint(1, 20)
        D = random.randint(2, 256)
        log_E = random.randint(3, 5)
        mixed = random.choice([True, False])

        iters = 3
        E = int(10**log_E)

        D_alignment = (
            1 if weights_ty.bit_rate() % 8 == 0 else int(8 / weights_ty.bit_rate())
        )
        D = round_up(D, D_alignment)

        if not mixed:
            Ds = [D] * T
            Es = [E] * T
        else:
            Ds = [
                round_up(
                    np.random.randint(low=int(max(0.25 * D, 1)), high=int(1.0 * D)),
                    D_alignment,
                )
                for _ in range(T)
            ]
            Es = [
                np.random.randint(low=int(0.5 * E), high=int(2.0 * E)) for _ in range(T)
            ]
        managed = [EmbeddingLocation.MANAGED_CACHING] * T
        if mixed:
            average_D = sum(Ds) // T
            for t, d in enumerate(Ds):
                managed[t] = EmbeddingLocation.DEVICE if d < average_D else managed[t]
        index_remapping = None
        pruning_hash_load_factor = 0.5
        if do_pruning:
            current_device = torch.cuda.current_device()
            index_remapping = []
            for E in Es:
                # For each table, keep the first half of rows as is, but
                # the rest is treated as pruned (-1).
                remapping = list(range(0, E // 2)) + [-1] * (E - E // 2)
                remapping_t = torch.tensor(
                    remapping,
                    dtype=torch.int32,
                    device=current_device,
                )
                index_remapping.append(remapping_t)
        cc_ref = IntNBitTableBatchedEmbeddingBagsCodegen(
            [
                (
                    "",
                    E,
                    D,
                    weights_ty,
                    EmbeddingLocation.DEVICE,
                )
                for (E, D) in zip(Es, Ds)
            ],
            index_remapping=index_remapping,
            use_array_for_index_remapping=use_array_for_index_remapping,
            pruning_hash_load_factor=pruning_hash_load_factor,
        )
        cc_ref.fill_random_weights()
        cc = IntNBitTableBatchedEmbeddingBagsCodegen(
            [("", E, D, weights_ty, M) for (E, D, M) in zip(Es, Ds, managed)],
            cache_algorithm=cache_algorithm,
            cache_assoc=associativity,
            index_remapping=index_remapping,
            use_array_for_index_remapping=use_array_for_index_remapping,
            pruning_hash_load_factor=pruning_hash_load_factor,
        )
        cc.fill_random_weights()

        split_weights = cc.split_embedding_weights()
        ref_split_weights = cc_ref.split_embedding_weights()
        for t in range(T):
            weights, scale_shift = split_weights[t]
            ref_weights, ref_scale_shift = ref_split_weights[t]
            self.assertEqual(weights.size(), ref_weights.size())
            weights.copy_(ref_weights)
            if ref_scale_shift is not None:
                scale_shift.copy_(ref_scale_shift)

        requests = generate_requests(iters, B, T, L, min(Es), reuse=0.1)

        for req in requests:
            indices, offsets = req.unpack_2()
            indices = indices.int()
            offsets = offsets.int()
            output = cc(indices, offsets)
            output_ref = cc_ref(indices, offsets)
            torch.testing.assert_close(output, output_ref, equal_nan=True)

    @given(
        D=st.sampled_from([32, 256, 384, 512, 1024]),
        B=st.integers(min_value=8, max_value=32),
        T=st.integers(min_value=10, max_value=20),
        L=st.integers(min_value=10, max_value=100),
        MAXH=st.integers(min_value=50, max_value=100),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_nbit_forward_cpu_seq_int8(
        self,
        D: int,
        B: int,
        T: int,
        L: int,
        MAXH: int,
    ) -> None:
        """
        we init a quant table split embedding bag with int8 weights and scale of 1 and 0 bias
        and compare brute force table lookup vs tbe based int8 output lookup.
        """
        pooling_mode = PoolingMode.NONE

        nbit_weights_ty = SparseType.INT8
        D_alignment = (
            1
            if nbit_weights_ty.bit_rate() % 8 == 0
            else int(8 / nbit_weights_ty.bit_rate())
        )
        D = round_up(D, D_alignment)
        T_H = [np.random.randint(low=1, high=MAXH + 1) for _ in range(T)]
        quant_cc = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                (
                    "",
                    H,
                    D,
                    nbit_weights_ty,
                    EmbeddingLocation.HOST,
                )
                for H in T_H
            ],
            pooling_mode=pooling_mode,
            device="cpu",
            output_dtype=nbit_weights_ty,
        )
        # Initialize the random weights for int nbit table split embedding bag
        quant_cc.fill_random_weights()
        raw_embedding_weights = quant_cc.split_embedding_weights()
        # we mimic 1.0 scale, 0.0 bias for better results comparison
        embedding_weights: list[tuple[torch.Tensor, torch.Tensor | None]] = [
            (table_weight, torch.tensor([1, 0], dtype=torch.float16).view(torch.uint8))
            for table_weight, _ in raw_embedding_weights
        ]
        # Initialize the random weights for int8 nbit table split embedding bag
        quant_cc.assign_embedding_weights(embedding_weights)
        lengths_list = [
            torch.randint(
                1,
                L + 1,
                (B,),
            )
            for _ in range(T)
        ]
        indices_list = [
            torch.randint(0, H, (int(length.sum().item()),))
            for length, H in zip(lengths_list, T_H)
        ]
        indices = torch.cat(indices_list, 0)
        lengths = torch.cat(lengths_list, 0)
        offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
        quant_cc_output = quant_cc(indices.int(), offsets.int())
        self.assertEqual(
            quant_cc_output.is_pinned(), self._is_cpu_output_on_pinned_memory()
        )
        tables_rows = [
            T for T, _, _ in quant_cc.split_embedding_weights_with_scale_bias(0)
        ]
        ref_output = torch.cat(
            [
                table_rows[indice_table]
                for indice_table, table_rows in zip(indices_list, tables_rows)
            ],
            dim=0,
        )
        torch.testing.assert_close(
            quant_cc_output.cpu(),
            ref_output.cpu(),
            equal_nan=False,
        )

    @unittest.skipIf(
        TEST_WITH_ROCM,
        "Test appears to be unreliable on ROCm",
    )
    @given(
        D=st.sampled_from([32, 256, 384, 512, 1024]),
        B=st.integers(min_value=8, max_value=32),
        T=st.integers(min_value=10, max_value=20),
        L=st.integers(min_value=10, max_value=100),
        MAXH=st.integers(min_value=50, max_value=100),
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_nbit_forward_cpu_seq_int4(
        self,
        D: int,
        B: int,
        T: int,
        L: int,
        MAXH: int,
        indices_dtype: torch.dtype,
    ) -> None:
        """
        we init a quant table split embedding bag with int4 weights and scale of 1 and 0 bias
        and compare brute force table lookup vs tbe based int4 output lookup.
        """
        self.execute_nbit_forward_(
            T,
            D,
            B,
            log_E=4,
            L=L,
            weighted=False,
            mixed=False,
            pooling_mode=PoolingMode.NONE,
            weights_ty=SparseType.INT4,
            use_cache=False,
            cache_algorithm=CacheAlgorithm.LRU,  # doesn't matter since we don't use cache
            use_cpu=True,
            use_array_for_index_remapping=True,
            do_pruning=False,
            mixed_weights_ty=False,
            indices_dtype=indices_dtype,
            output_dtype=SparseType.INT4,
        )

    def test_nbit_forward_cpu_seq_int4_unaligned_row(self) -> None:
        self.execute_nbit_forward_(
            T=2,
            D=100,
            B=2,
            log_E=2,
            L=2,
            weighted=False,
            mixed=False,
            pooling_mode=PoolingMode.NONE,
            weights_ty=SparseType.INT4,
            use_cache=False,
            cache_algorithm=CacheAlgorithm.LRU,
            use_cpu=True,
            use_array_for_index_remapping=True,
            do_pruning=False,
            mixed_weights_ty=False,
            indices_dtype=torch.int32,
            output_dtype=SparseType.INT4,
            row_alignment=8,
        )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        D=st.sampled_from([32, 256, 384, 512, 1024]),
        B=st.integers(min_value=8, max_value=32),
        T=st.integers(min_value=10, max_value=20),
        L=st.integers(min_value=10, max_value=100),
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_nbit_forward_gpu_seq_int4(
        self,
        D: int,
        B: int,
        T: int,
        L: int,
        indices_dtype: torch.dtype,
    ) -> None:
        """The GPU twin of test_nbit_forward_cpu_seq_int4.

        int4 weights out to int4 output, which the GPU kernel could not do at
        all until it grew the sequence gather: it is a copy of whole stored
        rows, not a lookup, so it bypasses the dequantise/accumulate kernels.
        """
        self.execute_nbit_forward_(
            T,
            D,
            B,
            log_E=4,
            L=L,
            weighted=False,
            mixed=False,
            pooling_mode=PoolingMode.NONE,
            weights_ty=SparseType.INT4,
            use_cache=False,
            cache_algorithm=CacheAlgorithm.LRU,  # doesn't matter since we don't use cache
            use_cpu=False,
            use_array_for_index_remapping=True,
            do_pruning=False,
            mixed_weights_ty=False,
            indices_dtype=indices_dtype,
            output_dtype=SparseType.INT4,
        )

    @unittest.skipIf(*gpu_unavailable)
    def test_nbit_forward_gpu_seq_int4_matches_cpu_bytewise(self) -> None:
        """The GPU output is the CPU output, byte for byte.

        assert_close on the dequantised values would pass on a kernel that
        requantised differently, and the point of an int4 output is that the
        bytes are handed on untouched -- for model 2112384180 they cross into
        the merge subnet as-is. So compare storage, not values.

        The two backends do not store rows the same way: row_alignment is 1 on
        CPU and 16 on the GPU, so the stored rows differ in trailing padding
        while the output rows must not.
        """
        T, E, L = 3, 100, 7

        def storage_bytes(t: torch.Tensor) -> torch.Tensor:
            flat = torch.empty(0, dtype=torch.uint8, device=t.device)
            flat.set_(t.untyped_storage(), 0, (t.untyped_storage().nbytes(),))
            return flat

        def make_op(
            location: EmbeddingLocation, device: str, D: int
        ) -> IntNBitTableBatchedEmbeddingBagsCodegen:
            op = IntNBitTableBatchedEmbeddingBagsCodegen(
                embedding_specs=[
                    ("", E, D, SparseType.INT4, location) for _ in range(T)
                ],
                pooling_mode=PoolingMode.NONE,
                output_dtype=SparseType.INT4,
                device=device,
            )
            op.fill_random_weights()
            return op

        # 130 is the case that matters most: its output row is 69 bytes, so the
        # gather cannot copy in words and falls back to bytes.
        for D in (32, 130, 512):
            with self.subTest(D=D):
                unpadded_row_bytes = D // 2 + 4
                cpu_op = make_op(EmbeddingLocation.HOST, "cpu", D)
                gpu_op = make_op(EmbeddingLocation.DEVICE, "cuda", D)
                for t in range(T):
                    src = cpu_op.split_embedding_weights(split_scale_shifts=False)[t][0]
                    dst = gpu_op.split_embedding_weights(split_scale_shifts=False)[t][0]
                    dst[:, :unpadded_row_bytes].copy_(src[:, :unpadded_row_bytes])

                indices = torch.randint(0, E, (T * L,), dtype=torch.int32)
                offsets = torch.tensor([i * L for i in range(T + 1)], dtype=torch.int32)

                cpu_out = cpu_op(indices, offsets)
                device = torch.accelerator.current_accelerator()
                gpu_out = gpu_op(indices.to(device), offsets.to(device))

                self.assertEqual(cpu_out.dtype, gpu_out.dtype)
                self.assertEqual(cpu_out.shape, gpu_out.shape)
                self.assertEqual(
                    cpu_out.untyped_storage().nbytes(), T * L * unpadded_row_bytes
                )
                self.assertTrue(
                    torch.equal(
                        storage_bytes(quantized_output_to_host(gpu_out)),
                        storage_bytes(cpu_out),
                    ),
                    f"GPU and CPU int4 outputs differ bytewise at D={D}",
                )
                torch.testing.assert_close(
                    nbit_output_to_float(gpu_out),
                    nbit_output_to_float(cpu_out),
                    equal_nan=False,
                )

    @unittest.skipIf(*gpu_unavailable)
    def test_nbit_forward_gpu_int4_output_rejects_pooling(self) -> None:
        """int4 output stays a sequence-only feature, as it is on CPU."""
        op = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[("", 64, 128, SparseType.INT4, EmbeddingLocation.DEVICE)],
            pooling_mode=PoolingMode.SUM,
            output_dtype=SparseType.INT4,
            device="cuda",
        )
        op.fill_random_weights()
        with self.assertRaisesRegex(RuntimeError, "sequence"):
            op(
                torch.tensor(
                    [1, 2],
                    dtype=torch.int32,
                    device=torch.accelerator.current_accelerator(),
                ),
                torch.tensor(
                    [0, 2],
                    dtype=torch.int32,
                    device=torch.accelerator.current_accelerator(),
                ),
            )

    @unittest.skipIf(*gpu_unavailable)
    def test_nbit_forward_gpu_int4_output_rejects_non_int4_weights(self) -> None:
        """int4 output is a row copy, so it only makes sense for int4 weights."""
        op = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[("", 64, 128, SparseType.INT8, EmbeddingLocation.DEVICE)],
            pooling_mode=PoolingMode.NONE,
            output_dtype=SparseType.INT4,
            device="cuda",
        )
        op.fill_random_weights()
        with self.assertRaisesRegex(RuntimeError, "INT4 output requires"):
            op(
                torch.tensor(
                    [1, 2],
                    dtype=torch.int32,
                    device=torch.accelerator.current_accelerator(),
                ),
                torch.tensor(
                    [0, 1, 2],
                    dtype=torch.int32,
                    device=torch.accelerator.current_accelerator(),
                ),
            )

    @unittest.skipIf(*gpu_unavailable)
    def test_nbit_forward_gpu_seq_int4_pruned_rows_are_zero(self) -> None:
        """A pruned (-1) index gets an all-zero output row.

        The output comes from at::empty, so a row the gather skips would carry
        whatever the caching allocator last stored in that memory -- on a
        shared inference GPU, possibly another request's data. Fill and free
        some same-sized blocks with 0xFF first, so the allocator hands one back
        and a skipped row shows up as 0xFF bytes instead of passing by luck.
        Zero scale, bias and nibbles dequantise to zeros, which is what the
        dequantising nobag kernels return for a pruned index.
        """
        T, E, L = 2, 64, 200

        def storage_bytes(t: torch.Tensor) -> torch.Tensor:
            flat = torch.empty(0, dtype=torch.uint8, device=t.device)
            flat.set_(t.untyped_storage(), 0, (t.untyped_storage().nbytes(),))
            return flat

        # 130 gives a 69-byte row, so the byte-copy branch is covered too.
        for D in (32, 130):
            with self.subTest(D=D):
                row_bytes = D // 2 + 4
                op = IntNBitTableBatchedEmbeddingBagsCodegen(
                    embedding_specs=[
                        ("", E, D, SparseType.INT4, EmbeddingLocation.DEVICE)
                        for _ in range(T)
                    ],
                    pooling_mode=PoolingMode.NONE,
                    output_dtype=SparseType.INT4,
                    device="cuda",
                )
                op.fill_random_weights()

                indices = torch.randint(0, E, (T * L,), dtype=torch.int32)
                pruned = torch.zeros(T * L, dtype=torch.bool)
                pruned[::3] = True
                indices[pruned] = -1
                offsets = torch.tensor([i * L for i in range(T + 1)], dtype=torch.int32)
                device = torch.accelerator.current_accelerator()
                indices_gpu = indices.to(device)
                offsets_gpu = offsets.to(device)

                garbage = [
                    torch.full(
                        (T * L * row_bytes,),
                        0xFF,
                        dtype=torch.uint8,
                        device=indices_gpu.device,
                    )
                    for _ in range(8)
                ]
                del garbage

                output = op(indices_gpu, offsets_gpu)
                self.assertEqual(output.untyped_storage().nbytes(), T * L * row_bytes)
                out_bytes = storage_bytes(quantized_output_to_host(output)).view(
                    T * L, row_bytes
                )

                self.assertTrue(
                    torch.all(out_bytes[pruned] == 0),
                    f"pruned rows are not zero at D={D}",
                )
                # The other rows are still the stored rows, byte for byte.
                weights = [
                    op.split_embedding_weights(split_scale_shifts=False)[t][0].cpu()
                    for t in range(T)
                ]
                for row in (~pruned).nonzero().flatten().tolist():
                    stored = weights[row // L][indices[row], :row_bytes]
                    self.assertTrue(
                        torch.equal(out_bytes[row], stored),
                        f"row {row} differs from its stored row at D={D}",
                    )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        D=st.sampled_from([32, 130, 512]),
        B=st.integers(min_value=8, max_value=32),
        T=st.integers(min_value=10, max_value=20),
        L=st.integers(min_value=10, max_value=100),
        cache_algorithm=st.sampled_from([CacheAlgorithm.LRU, CacheAlgorithm.LFU]),
        do_pruning=st.booleans(),
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_nbit_forward_gpu_seq_int4_cached(
        self,
        D: int,
        B: int,
        T: int,
        L: int,
        cache_algorithm: CacheAlgorithm,
        do_pruning: bool,
        indices_dtype: torch.dtype,
    ) -> None:
        """test_nbit_forward_gpu_seq_int4 with every table MANAGED_CACHING, so
        the gather reads rows from lxu_cache_weights."""
        self.execute_nbit_forward_(
            T,
            D,
            B,
            log_E=4,
            L=L,
            weighted=False,
            mixed=False,
            pooling_mode=PoolingMode.NONE,
            weights_ty=SparseType.INT4,
            use_cache=True,
            cache_algorithm=cache_algorithm,
            use_cpu=False,
            use_array_for_index_remapping=True,
            do_pruning=do_pruning,
            mixed_weights_ty=False,
            indices_dtype=indices_dtype,
            output_dtype=SparseType.INT4,
        )

    @unittest.skipIf(*gpu_unavailable)
    def test_nbit_forward_gpu_seq_int4_cache_matches_device_bytewise(self) -> None:
        """A MANAGED_CACHING table returns the same bytes as a DEVICE one.

        The cache holds far fewer rows than the batch touches, so one forward
        mixes hits (copied from lxu_cache_weights) with misses (read from UVM);
        both are asserted to occur. Pruned (-1) indices must still come back as
        zero rows on a cached table.
        """
        T, E, L = 3, 1000, 300
        device = torch.accelerator.current_accelerator()

        def storage_bytes(t: torch.Tensor) -> torch.Tensor:
            flat = torch.empty(0, dtype=torch.uint8, device=t.device)
            flat.set_(t.untyped_storage(), 0, (t.untyped_storage().nbytes(),))
            return flat

        def make_op(
            location: EmbeddingLocation, D: int
        ) -> IntNBitTableBatchedEmbeddingBagsCodegen:
            return IntNBitTableBatchedEmbeddingBagsCodegen(
                embedding_specs=[
                    ("", E, D, SparseType.INT4, location) for _ in range(T)
                ],
                pooling_mode=PoolingMode.NONE,
                output_dtype=SparseType.INT4,
                device="cuda",
                cache_load_factor=0.05,
            )

        # 130 gives a 69-byte row, so the byte-copy branch is covered too.
        for D in (32, 130):
            with self.subTest(D=D):
                row_bytes = D // 2 + 4
                ref_op = make_op(EmbeddingLocation.DEVICE, D)
                ref_op.fill_random_weights()
                cached_op = make_op(EmbeddingLocation.MANAGED_CACHING, D)
                cached_op.initialize_weights()
                for t in range(T):
                    cached_op.split_embedding_weights(split_scale_shifts=False)[t][
                        0
                    ].copy_(
                        ref_op.split_embedding_weights(split_scale_shifts=False)[t][0]
                    )
                cached_op.reset_cache_states()

                indices = torch.randint(0, E, (T * L,), dtype=torch.int32)
                pruned = torch.zeros(T * L, dtype=torch.bool)
                pruned[::5] = True
                indices[pruned] = -1
                offsets = torch.arange(T + 1, dtype=torch.int32) * L
                indices_gpu = indices.to(device)
                offsets_gpu = offsets.to(device)

                ref_out = ref_op(indices_gpu, offsets_gpu)
                cached_out = cached_op(indices_gpu, offsets_gpu)

                locations = torch.ops.fbgemm.lxu_cache_lookup(
                    torch.ops.fbgemm.linearize_cache_indices(
                        cached_op.cache_hash_size_cumsum, indices_gpu, offsets_gpu
                    ),
                    cached_op.lxu_cache_state,
                    cached_op.total_cache_hash_size,
                ).cpu()
                hit = locations[~pruned] != -1
                self.assertGreater(int(hit.sum().item()), 0, "no cache hits")
                self.assertGreater(int((~hit).sum().item()), 0, "no cache misses")

                cached_bytes = storage_bytes(quantized_output_to_host(cached_out))
                self.assertEqual(cached_bytes.numel(), T * L * row_bytes)
                self.assertTrue(
                    torch.equal(
                        cached_bytes, storage_bytes(quantized_output_to_host(ref_out))
                    ),
                    f"cached and device int4 outputs differ bytewise at D={D}",
                )
                self.assertTrue(
                    torch.all(cached_bytes.view(T * L, row_bytes)[pruned] == 0),
                    f"pruned rows are not zero on the cached table at D={D}",
                )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        weights_ty=st.sampled_from([SparseType.INT4, SparseType.INT8]),
        D=st.sampled_from([32, 130, 512]),
        B=st.integers(min_value=8, max_value=32),
        T=st.integers(min_value=10, max_value=20),
        L=st.integers(min_value=10, max_value=100),
        cache_algorithm=st.sampled_from([CacheAlgorithm.LRU, CacheAlgorithm.LFU]),
        do_pruning=st.booleans(),
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
        output_dtype=st.sampled_from([SparseType.FP32, SparseType.FP16]),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_nbit_forward_gpu_nobag_cached(
        self,
        weights_ty: SparseType,
        D: int,
        B: int,
        T: int,
        L: int,
        cache_algorithm: CacheAlgorithm,
        do_pruning: bool,
        indices_dtype: torch.dtype,
        output_dtype: SparseType,
    ) -> None:
        """test_nbit_forward_gpu_seq_int4_cached with dequantised output, so
        the dequantising nobag kernel reads rows from lxu_cache_weights."""
        self.execute_nbit_forward_(
            T,
            D,
            B,
            log_E=4,
            L=L,
            weighted=False,
            mixed=False,
            pooling_mode=PoolingMode.NONE,
            weights_ty=weights_ty,
            use_cache=True,
            cache_algorithm=cache_algorithm,
            use_cpu=False,
            use_array_for_index_remapping=True,
            do_pruning=do_pruning,
            mixed_weights_ty=False,
            indices_dtype=indices_dtype,
            output_dtype=output_dtype,
        )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        weights_ty=st.sampled_from([SparseType.INT4, SparseType.INT8]),
        output_dtype=st.sampled_from(
            [SparseType.FP32, SparseType.FP16, SparseType.BF16]
        ),
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
    )
    @settings(verbosity=VERBOSITY, max_examples=MAX_EXAMPLES, deadline=None)
    def test_nbit_forward_gpu_nobag_cache_matches_device_bytewise(
        self,
        weights_ty: SparseType,
        output_dtype: SparseType,
        indices_dtype: torch.dtype,
    ) -> None:
        """test_nbit_forward_gpu_seq_int4_cache_matches_device_bytewise for the
        dequantising nobag kernel, with several bags of uneven length per
        table.

        The cache holds far fewer rows than the batch touches, so one forward
        mixes hits with misses; both are asserted to occur. Pruned (-1) indices
        must still come back as zero rows on a cached table.
        """
        T, B, E, max_L = 3, 4, 1000, 600
        device = torch.accelerator.current_accelerator()

        def storage_bytes(t: torch.Tensor) -> torch.Tensor:
            flat = torch.empty(0, dtype=torch.uint8, device=t.device)
            flat.set_(t.untyped_storage(), 0, (t.untyped_storage().nbytes(),))
            return flat

        def make_op(
            location: EmbeddingLocation, D: int
        ) -> IntNBitTableBatchedEmbeddingBagsCodegen:
            return IntNBitTableBatchedEmbeddingBagsCodegen(
                embedding_specs=[("", E, D, weights_ty, location) for _ in range(T)],
                pooling_mode=PoolingMode.NONE,
                output_dtype=output_dtype,
                device="cuda",
                cache_load_factor=0.05,
            )

        # 130 is not a multiple of 8, so it dispatches a different kernel
        # instantiation.
        for D in (32, 130):
            with self.subTest(D=D):
                ref_op = make_op(EmbeddingLocation.DEVICE, D)
                ref_op.fill_random_weights()
                cached_op = make_op(EmbeddingLocation.MANAGED_CACHING, D)
                cached_op.initialize_weights()
                for t in range(T):
                    cached_op.split_embedding_weights(split_scale_shifts=False)[t][
                        0
                    ].copy_(
                        ref_op.split_embedding_weights(split_scale_shifts=False)[t][0]
                    )
                cached_op.reset_cache_states()

                lengths = torch.randint(0, max_L, (T * B,))
                num_indices = int(lengths.sum().item())
                indices = torch.randint(0, E, (num_indices,), dtype=indices_dtype)
                pruned = torch.zeros(num_indices, dtype=torch.bool)
                pruned[::5] = True
                indices[pruned] = -1
                offsets = torch.zeros(T * B + 1, dtype=indices_dtype)
                offsets[1:] = torch.cumsum(lengths, dim=0)
                indices_gpu = indices.to(device)
                offsets_gpu = offsets.to(device)

                ref_out = ref_op(indices_gpu, offsets_gpu)
                cached_out = cached_op(indices_gpu, offsets_gpu)

                locations = torch.ops.fbgemm.lxu_cache_lookup(
                    torch.ops.fbgemm.linearize_cache_indices(
                        cached_op.cache_hash_size_cumsum, indices_gpu, offsets_gpu
                    ),
                    cached_op.lxu_cache_state,
                    cached_op.total_cache_hash_size,
                ).cpu()
                hit = locations[~pruned] != -1
                self.assertGreater(int(hit.sum().item()), 0, "no cache hits")
                self.assertGreater(int((~hit).sum().item()), 0, "no cache misses")

                self.assertEqual(cached_out.shape, (num_indices, D))
                cached_bytes = storage_bytes(cached_out.cpu())
                self.assertTrue(
                    torch.equal(cached_bytes, storage_bytes(ref_out.cpu())),
                    f"cached and device {output_dtype.name} outputs differ "
                    f"bytewise at D={D}",
                )
                self.assertTrue(
                    torch.all(cached_bytes.view(num_indices, -1)[pruned] == 0),
                    f"pruned rows are not zero on the cached table at D={D}",
                )

    def test_nbit_forward_cpu_seq_rejects_index_at_row_count(self) -> None:
        """The sequence gather rejects an index equal to the table's row count.

        ``BoundsCheckMode.NONE`` is load bearing: the frontend bounds check
        clamps against the *logical* row count, which is never larger than the
        *padded* row count the kernel checks against, so with it enabled this
        boundary is unreachable and the op cannot be tested here at all.
        """
        E, D = 64, 128
        op = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[("", E, D, SparseType.INT4, EmbeddingLocation.HOST)],
            pooling_mode=PoolingMode.NONE,
            output_dtype=SparseType.INT4,
            bounds_check_mode=BoundsCheckMode.NONE,
            device="cpu",
        )
        op.fill_random_weights()

        # Derive what the kernel uses as data_size rather than assuming it is E:
        # it divides the whole cacheline-padded weight buffer by the fused row
        # size, and this table's slice runs to the end of that buffer.
        row_bytes = op.split_embedding_weights_with_scale_bias(0)[0][0].shape[1]
        num_rows = op.weights_host.numel() // row_bytes
        self.assertGreaterEqual(num_rows, E)

        offsets = torch.tensor([0, 1], dtype=torch.int)
        # Positive control: the last row the buffer actually holds.
        op(torch.tensor([num_rows - 1], dtype=torch.int), offsets)

        with self.assertRaisesRegex(RuntimeError, "out of bounds"):
            op(torch.tensor([num_rows], dtype=torch.int), offsets)

    def test_nbit_forward_cpu_seq_ragged_matches_flat(self) -> None:
        for weights_ty, output_dtype in [
            # One pair per kernel family the offsets predicate branches on:
            # nbit taking the no_bag fast path (offsets ignored), nbit bagged
            # and FP8 bagged (offsets dereferenced), and the base family, which
            # the other three do not reach.
            (SparseType.INT4, SparseType.INT4),
            (SparseType.INT4, SparseType.FP16),
            (SparseType.FP8, SparseType.FP16),
            (SparseType.INT8, SparseType.FP32),
        ]:
            with self.subTest(weights_ty=weights_ty, output_dtype=output_dtype):
                self._check_nbit_forward_cpu_seq_ragged_matches_flat(
                    weights_ty, output_dtype
                )

    def test_nbit_forward_cpu_seq_no_indices(self) -> None:
        for weights_ty, output_dtype in [
            (SparseType.INT4, SparseType.INT4),
            (SparseType.INT4, SparseType.FP16),
            (SparseType.FP8, SparseType.FP16),
        ]:
            with self.subTest(weights_ty=weights_ty, output_dtype=output_dtype):
                self._check_nbit_forward_cpu_seq_no_indices(weights_ty, output_dtype)

    @unittest.skipIf(*gpu_unavailable)
    @given(
        nbit_weights_ty=st.sampled_from(
            [
                SparseType.INT8,
                SparseType.INT4,
            ]
        ),
        pooling_mode=st.sampled_from([PoolingMode.NONE]),
        output_dtype=st.sampled_from([SparseType.FP16, SparseType.BF16]),
        D=st.sampled_from([32, 256, 384, 512, 1024]),
        B=st.integers(min_value=8, max_value=32),
        T=st.integers(min_value=10, max_value=20),
        L=st.integers(min_value=10, max_value=100),
        MAXH=st.integers(min_value=50, max_value=100),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_nbit_forward_cpu_gpu_dequantize_parity(
        self,
        nbit_weights_ty: SparseType,
        pooling_mode: PoolingMode,
        output_dtype: SparseType,
        D: int,
        B: int,
        T: int,
        L: int,
        MAXH: int,
    ) -> None:
        D_alignment = (
            1
            if nbit_weights_ty.bit_rate() % 8 == 0
            else int(8 / nbit_weights_ty.bit_rate())
        )
        D = round_up(D, D_alignment)
        T_H = [np.random.randint(low=1, high=MAXH + 1) for _ in range(T)]
        quant_cc = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                (
                    "",
                    H,
                    D,
                    nbit_weights_ty,
                    EmbeddingLocation.HOST,
                )
                for H in T_H
            ],
            pooling_mode=pooling_mode,
            device="cpu",
            output_dtype=nbit_weights_ty,
        )
        # Initialize the random weights for int nbit table split embedding bag
        quant_cc.fill_random_weights()
        dequant_cc = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                (
                    "",
                    H,
                    D,
                    nbit_weights_ty,
                    EmbeddingLocation.HOST,
                )
                for H in T_H
            ],
            pooling_mode=pooling_mode,
            device="cpu",
            output_dtype=output_dtype,
        )
        dequant_cc.fill_random_weights()
        split_weights = quant_cc.split_embedding_weights()
        ref_split_weights = dequant_cc.split_embedding_weights()
        for t in range(T):
            weights, scale_shift = split_weights[t]
            ref_weights, ref_scale_shift = ref_split_weights[t]
            self.assertEqual(weights.size(), ref_weights.size())
            element_size = (
                SparseType.INT8.bit_rate()
                if nbit_weights_ty == SparseType.INT8
                else SparseType.INT4.bit_rate()
            ) / 8.0
            rand_tensor = torch.rand(
                ref_weights.shape[0], int(ref_weights.shape[1] / element_size)
            )
            rand_weights, rand_scale_shift = quantize_embs(
                rand_tensor,
                (
                    SparseType.INT8
                    if nbit_weights_ty == SparseType.INT8
                    else SparseType.INT4
                ),
            )
            ref_weights.copy_(rand_weights)
            weights.copy_(ref_weights)
            if rand_scale_shift is not None:
                self.assertIsNotNone(scale_shift)
                self.assertIsNotNone(ref_scale_shift)
                ref_scale_shift.copy_(rand_scale_shift)
                scale_shift.copy_(ref_scale_shift)

        lengths_list = [
            torch.randint(
                1,
                L + 1,
                (B,),
            )
            for _ in range(T)
        ]
        indices_list = [
            torch.randint(0, H, (int(length.sum().item()),))
            for length, H in zip(lengths_list, T_H)
        ]
        indices = torch.cat(indices_list, 0)
        lengths = torch.cat(lengths_list, 0)
        offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
        quant_cc_output = quant_cc(indices.int(), offsets.int())
        dequant_cc_output = dequant_cc(indices.int(), offsets.int())
        cuda_device = torch.accelerator.current_accelerator()
        if nbit_weights_ty == SparseType.INT8:
            dequant_output_from_quant_cc = (
                torch.ops.fbgemm.Fused8BitRowwiseQuantizedToFloatOrHalf(
                    quant_cc_output.to(cuda_device),
                    output_dtype.as_int(),
                    quant_padding_float_type=False,
                    scale_bias_last=False,
                )
            )
        elif nbit_weights_ty == SparseType.INT4:
            tensor_gpu = torch.zeros(
                (quant_cc_output.shape[0], int((quant_cc_output.shape[1] + 1) / 2)),
                dtype=torch.uint8,
                device=cuda_device,
            )
            tensor_gpu.untyped_storage().copy_(quant_cc_output.untyped_storage())
            dequant_output_from_quant_cc = (
                torch.ops.fbgemm.FusedNBitRowwiseQuantizedSBHalfToFloatOrHalf(
                    tensor_gpu,
                    bit_rate=4,
                    output_dtype=output_dtype.as_int(),
                    scale_bias_last=False,
                )
            )
        else:
            raise ValueError(
                "Unsupported nbit_weights_ty in test_nbit_forward_cpu_gpu_dequantize_parity"
            )

        torch.testing.assert_close(
            dequant_cc_output.cpu(),
            dequant_output_from_quant_cc.cpu(),
            equal_nan=False,
        )


# The gfx942 long-L no-bag specialization takes only this configuration:
# unweighted, device-only INT4 tables with D == 64 and row_alignment == 16, FP16
# output, at most LONG_L_MAX_BAGS bags, and on average at least
# LONG_L_MIN_ROWS_PER_BAG indices per bag. Indices may be int32 or int64, since
# the op narrows no-bag indices to int32. The host dispatch is the frontend
# check: any other configuration runs the generic kernels, so none is rejected.
LONG_L_MAX_BAGS = 4096
LONG_L_MIN_ROWS_PER_BAG = 8
# Long-L dispatch also requires its backend-specific feature gate.
LONG_L_KERNEL_NAME = (
    "INT4_split_embedding_nobag_codegen_forward_unweighted_kernel_long_L_d64"
)
# The INT8 counterpart takes the same configuration with INT8 tables and
# D == 128, on gfx942 or gfx950, behind TBE_ROCM_INFERENCE_NOBAG_LONG_L_INT8.
LONG_L_INT8_KERNEL_NAME = "long_L_d128"
# On CUDA, INT8 tables with D == 64 also take a long-L kernel, behind
# TBE_CUDA_INFERENCE_NOBAG_LONG_L like the others.
LONG_L_INT8_D64_KERNEL_NAME = (
    "INT8_split_embedding_nobag_codegen_forward_unweighted_kernel_long_L_d64"
)


def is_gfx942(device: torch.device | int) -> bool:
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return arch.startswith("gfx942")


def is_long_l_int8_arch(device: torch.device | int) -> bool:
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return arch.startswith(("gfx942", "gfx950"))


@st.composite
def long_l_tables_and_bags(draw: st.DrawFn) -> tuple[int, int]:
    T = draw(st.integers(min_value=1, max_value=6))
    B = draw(st.integers(min_value=1, max_value=LONG_L_MAX_BAGS // T))
    return T, B


# Weight types that can share a call with a specialization's tables.
LONG_L_WEIGHTS_TYS: list[SparseType] = [
    SparseType.INT2,
    SparseType.INT4,
    SparseType.INT8,
    SparseType.FP8,
    SparseType.FP16,
    SparseType.FP32,
]


@st.composite
def long_l_mixed_weights_tys(
    draw: st.DrawFn, primary: SparseType = SparseType.INT4
) -> list[SparseType]:
    """At least one ``primary`` table and one other type, in any table order."""
    num_primary = draw(st.integers(min_value=1, max_value=3))
    others = draw(
        st.lists(
            st.sampled_from([ty for ty in LONG_L_WEIGHTS_TYS if ty != primary]),
            min_size=1,
            max_size=3,
        )
    )
    return draw(st.permutations([primary] * num_primary + others))


class NBitLongLNobagTest(unittest.TestCase):
    # Feature gates are cached: CUDA uses the target environment, while AMD
    # gate-on subclasses run in separate processes. Both check dispatch.
    assert_long_l_dispatch: bool = False
    # Set by nbit_forward_long_l_int8_gate_test.py, which turns on
    # TBE_ROCM_INFERENCE_NOBAG_LONG_L_INT8: on gfx942 and gfx950 each case then
    # also asserts whether the INT8 D128 long-L kernel ran.
    assert_long_l_int8_dispatch: bool = False

    def _check_long_l_nobag(
        self,
        weights_tys: list[SparseType],
        E: int,
        B: int,
        mean_L: int,
        empty_bag_prob: float,
        pruned_prob: float,
        num_trailing: int,
        seed: int,
        num_leading: int = 0,
        bounds_check_version: int | None = None,
        D: int = 64,
        output_dtype: SparseType = SparseType.FP16,
        indices_dtype: torch.dtype = torch.int32,
        location: EmbeddingLocation = EmbeddingLocation.DEVICE,
        row_alignment: int = 16,
        expect_long_l: bool = False,
        expect_long_l_int8: bool = False,
        expect_long_l_int8_d64: bool | None = None,
    ) -> None:
        """Compare a no-bag forward with directly gathered dequantized rows.

        Bag lengths are ragged and sum to exactly ``T * B * mean_L``, so
        ``mean_L`` alone decides the long-L threshold. A nonzero
        ``empty_bag_prob`` also empties the bags on both sides of every table
        boundary, ``pruned_prob`` replaces indices with -1 (pruned rows, which
        read as zeros), and ``num_trailing`` indices follow the final offset,
        which ``WARNING_ALLOW_TRAILING_INDICES`` permits and which belong to no
        bag. ``num_leading`` invalid indices precede ``offsets[0]``: they
        belong to no bag, so bounds checking (version ``bounds_check_version``,
        or the platform default if None) never validates them and the lookup
        must not read them.
        """
        device = torch.cuda.current_device()
        generator = torch.Generator().manual_seed(seed)
        T = len(weights_tys)
        num_bags = T * B
        fp8_config = (
            FP8QuantizationConfig(FP8_EXPONENT_BITS, FP8_EXPONENT_BIAS)
            if SparseType.FP8 in weights_tys
            else None
        )

        op = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[("", E, D, ty, location) for ty in weights_tys],
            pooling_mode=PoolingMode.NONE,
            output_dtype=output_dtype,
            bounds_check_mode=BoundsCheckMode.WARNING_ALLOW_TRAILING_INDICES,
            device=device,
            indices_dtype=indices_dtype,
            row_alignment=row_alignment,
            fp8_exponent_bits=FP8_EXPONENT_BITS if fp8_config is not None else None,
            fp8_exponent_bias=FP8_EXPONENT_BIAS if fp8_config is not None else None,
        )
        if bounds_check_version is not None:
            op.bounds_check_version = bounds_check_version
        # Allocates the weights without filling them: every table is
        # overwritten with quantized rows below.
        op.initialize_weights()
        split_weights = op.split_embedding_weights()

        # Quantize finite rows (random bytes can decode to NaN scales).
        tables = []
        for t, ty in enumerate(weights_tys):
            table = torch.rand(E, D, generator=generator) * 2 - 1
            quant_weights, quant_scale_shift = quantize_embs(table, ty, fp8_config)
            # Decodes integer types into `table`; float types are encoded from
            # it instead, so `table` holds the reference rows either way.
            fake_quantize_embs(
                quant_weights,
                quant_scale_shift,
                table,
                ty,
                use_cpu=True,
                fp8_config=fp8_config,
            )
            weights, scale_shift = split_weights[t]
            weights.copy_(quant_weights)
            if quant_scale_shift is not None:
                self.assertIsNotNone(scale_shift)
                scale_shift.copy_(quant_scale_shift)
            tables.append(table)

        empty = torch.rand(num_bags, generator=generator) < empty_bag_prob
        if empty_bag_prob > 0:
            table_starts = torch.arange(B, num_bags, B)
            empty[table_starts - 1] = True
            empty[table_starts] = True
        if bool(empty.all()):
            empty[0] = False
        non_empty = (~empty).nonzero().flatten()
        total_L = num_bags * mean_L
        cuts = torch.randint(
            0, total_L + 1, (non_empty.numel() - 1,), generator=generator
        ).sort()[0]
        lengths = torch.zeros(num_bags, dtype=torch.int64)
        lengths[non_empty] = torch.cat(
            [torch.tensor([0]), cuts, torch.tensor([total_L])]
        ).diff()
        offsets = num_leading + torch.cat([torch.tensor([0]), lengths.cumsum(0)])

        indices = torch.randint(0, E, (total_L + num_trailing,), generator=generator)
        indices[torch.rand(indices.numel(), generator=generator) < pruned_prob] = -1
        # The largest int32 row index: reading it faults the GPU.
        leading = torch.full((num_leading,), 2**31 - 1, dtype=torch.int64)

        bagged_indices = indices[:total_L].to(device)
        table_of_row = (torch.arange(num_bags) // B).repeat_interleave(lengths)
        expected = torch.stack(tables).to(device)[
            table_of_row.to(device), bagged_indices.clamp(min=0)
        ]
        expected[bagged_indices == -1] = 0

        # Reading past the last table is otherwise silent, so the per-table
        # tensors are backed by storage whose next entry is an INT4 table at a
        # far out-of-range offset: a kernel that reads it faults the GPU.
        int4_ty = torch.tensor(
            [SparseType.INT4.as_int()], dtype=torch.uint8, device=device
        )
        out_of_range_offset = torch.tensor([1 << 44], dtype=torch.int64, device=device)
        op.weights_tys = torch.cat([op.weights_tys, int4_ty])[:T]
        op.weights_offsets = torch.cat([op.weights_offsets, out_of_range_offset])[:T]

        lookup_indices = torch.cat([leading, indices]).to(
            device=device, dtype=indices_dtype
        )
        lookup_offsets = offsets.to(device=device, dtype=indices_dtype)
        check_cuda = (
            not TEST_WITH_ROCM
            and os.environ.get("FBGEMM_TBE_CUDA_INFERENCE_NOBAG_LONG_L") == "1"
        )
        check_int4 = check_cuda or (self.assert_long_l_dispatch and is_gfx942(device))
        check_int8 = check_cuda or (
            self.assert_long_l_int8_dispatch and is_long_l_int8_arch(device)
        )
        # Only CUDA has the INT8 D64 kernel; None leaves its dispatch unchecked.
        check_int8_d64 = check_cuda and expect_long_l_int8_d64 is not None
        if check_int4 or check_int8 or check_int8_d64:
            # With a gate on, ``expect_long_l`` (INT4) or ``expect_long_l_int8``
            # says whether this case is inside that specialization's guard.
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                output = op(indices=lookup_indices, offsets=lookup_offsets)
                torch.cuda.synchronize()
            names = [e.name for e in prof.events()]
            if check_int4:
                ran_long_l = any(LONG_L_KERNEL_NAME in n for n in names)
                self.assertEqual(ran_long_l, expect_long_l)
            if check_int8:
                ran_long_l_int8 = any(LONG_L_INT8_KERNEL_NAME in n for n in names)
                self.assertEqual(ran_long_l_int8, expect_long_l_int8)
            if check_int8_d64:
                ran_long_l_int8_d64 = any(
                    LONG_L_INT8_D64_KERNEL_NAME in n for n in names
                )
                self.assertEqual(ran_long_l_int8_d64, expect_long_l_int8_d64)
        else:
            output = op(indices=lookup_indices, offsets=lookup_offsets)

        self.assertEqual(output.shape, (num_leading + total_L + num_trailing, D))
        # Rows of leading and trailing indices belong to no bag and are left
        # unspecified.
        torch.testing.assert_close(
            output[num_leading : num_leading + total_L].float(),
            expected,
            atol=1.0e-2,
            rtol=1.0e-2,
        )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        tables_and_bags=long_l_tables_and_bags(),
        E=st.integers(min_value=1, max_value=2000),
        mean_L=st.sampled_from([LONG_L_MIN_ROWS_PER_BAG, 64, 512]),
        empty_bag_prob=st.sampled_from([0.0, 0.25]),
        pruned_prob=st.sampled_from([0.0, 0.1]),
        num_trailing=st.sampled_from([0, 1, 37]),
        num_leading=st.sampled_from([0, 1, 37]),
        bounds_check_version=st.sampled_from([1, 2]),
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @example(
        tables_and_bags=(1, 1),
        E=1000,
        mean_L=512,
        empty_bag_prob=0.0,
        pruned_prob=0.0,
        num_trailing=1,
        num_leading=0,
        bounds_check_version=1,
        indices_dtype=torch.int32,
        seed=0,
    )
    @example(
        tables_and_bags=(1, 1),
        E=1000,
        mean_L=512,
        empty_bag_prob=0.0,
        pruned_prob=0.0,
        num_trailing=0,
        num_leading=1,
        bounds_check_version=1,
        indices_dtype=torch.int32,
        seed=0,
    )
    @example(
        tables_and_bags=(1, 1),
        E=1000,
        mean_L=512,
        empty_bag_prob=0.0,
        pruned_prob=0.0,
        num_trailing=0,
        num_leading=1,
        bounds_check_version=2,
        indices_dtype=torch.int32,
        seed=0,
    )
    @settings(verbosity=VERBOSITY, max_examples=MAX_EXAMPLES, deadline=None)
    def test_int4_d64_long_l_gfx942(
        self,
        tables_and_bags: tuple[int, int],
        E: int,
        mean_L: int,
        empty_bag_prob: float,
        pruned_prob: float,
        num_trailing: int,
        num_leading: int,
        bounds_check_version: int,
        indices_dtype: torch.dtype,
        seed: int,
    ) -> None:
        """Every case satisfies the specialization's guard.

        The weight type, D, placement, row alignment and output dtype are
        fixed because the specialization supports only those values; the
        number of tables, rows and bags, the ragged lengths, empty bags, pruned,
        leading and trailing indices, the bounds check version, and the index
        dtype are drawn.
        """
        T, B = tables_and_bags
        self._check_long_l_nobag(
            [SparseType.INT4] * T,
            E,
            B,
            mean_L,
            empty_bag_prob,
            pruned_prob,
            num_trailing,
            seed,
            num_leading=num_leading,
            bounds_check_version=bounds_check_version,
            indices_dtype=indices_dtype,
            expect_long_l=True,
        )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        T=st.integers(min_value=1, max_value=6),
        E=st.integers(min_value=1, max_value=2000),
        B=st.integers(min_value=1, max_value=48),
        empty_bag_prob=st.sampled_from([0.0, 0.25]),
        pruned_prob=st.sampled_from([0.0, 0.1]),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        verbosity=VERBOSITY, max_examples=MAX_EXAMPLES_LONG_RUNNING, deadline=None
    )
    def test_int4_d64_long_l_gfx942_dispatch_boundaries(
        self,
        T: int,
        E: int,
        B: int,
        empty_bag_prob: float,
        pruned_prob: float,
        seed: int,
    ) -> None:
        """Moving any one guard condition just outside falls back correctly.

        There are no trailing indices here, since they count toward the
        average bag length the dispatch sees and would blur the ``mean_L``
        boundary.
        """
        just_outside: dict[str, dict[str, Any]] = {
            "weights_ty": {"weights_tys": [SparseType.INT8] * T},
            "D": {"D": 128},
            "location": {"location": EmbeddingLocation.MANAGED},
            "row_alignment": {"row_alignment": 32},
            "output_dtype": {"output_dtype": SparseType.FP32},
            "num_bags": {"B": LONG_L_MAX_BAGS // T + 1},
            "mean_L": {"mean_L": LONG_L_MIN_ROWS_PER_BAG - 1},
        }
        for outside, override in just_outside.items():
            config: dict[str, Any] = {
                "weights_tys": [SparseType.INT4] * T,
                "B": B,
                "mean_L": LONG_L_MIN_ROWS_PER_BAG,
                **override,
            }
            with self.subTest(outside=outside):
                self._check_long_l_nobag(
                    E=E,
                    empty_bag_prob=empty_bag_prob,
                    pruned_prob=pruned_prob,
                    num_trailing=0,
                    seed=seed,
                    expect_long_l=False,
                    **config,
                )

    @unittest.skipIf(*gpu_unavailable)
    def test_int4_d64_long_l_gfx942_negative_final_offset(self) -> None:
        """A negative final offset gives an empty bagged range.

        Only ``bounds_check_mode=NONE`` lets a negative offset reach the
        kernels. The generic no-bag kernels see a negative bag length and read
        nothing; the long-L kernel must not turn the negative end into a huge
        unsigned row count and read ``indices`` or write ``output`` past
        ``total_L``. Apart from the offsets, the call is inside the
        specialization's guard.
        """
        device = torch.cuda.current_device()
        total_L = 512
        op = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[("", 1000, 64, SparseType.INT4, EmbeddingLocation.DEVICE)],
            pooling_mode=PoolingMode.NONE,
            output_dtype=SparseType.FP16,
            bounds_check_mode=BoundsCheckMode.NONE,
            device=device,
            indices_dtype=torch.int32,
            row_alignment=16,
        )
        op.initialize_weights()
        output = op(
            indices=torch.zeros(total_L, dtype=torch.int32, device=device),
            offsets=torch.tensor([0, -1], dtype=torch.int32, device=device),
        )
        torch.cuda.synchronize()
        self.assertEqual(output.shape, (total_L, 64))

    @unittest.skipIf(*gpu_unavailable)
    @given(
        weights_tys=long_l_mixed_weights_tys(),
        E=st.integers(min_value=1, max_value=2000),
        B=st.integers(min_value=1, max_value=LONG_L_MAX_BAGS // 6),
        mean_L=st.sampled_from([LONG_L_MIN_ROWS_PER_BAG, 64, 512]),
        empty_bag_prob=st.sampled_from([0.0, 0.25]),
        pruned_prob=st.sampled_from([0.0, 0.1]),
        num_trailing=st.sampled_from([0, 1, 37]),
        num_leading=st.sampled_from([0, 1, 37]),
        bounds_check_version=st.sampled_from([1, 2]),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @example(
        weights_tys=[SparseType.INT8, SparseType.INT4],
        E=1000,
        B=17,
        mean_L=512,
        empty_bag_prob=0.0,
        pruned_prob=0.0,
        num_trailing=0,
        num_leading=0,
        bounds_check_version=2,
        seed=0,
    )
    @example(
        weights_tys=[SparseType.INT4, SparseType.FP16, SparseType.INT4],
        E=1000,
        B=17,
        mean_L=64,
        empty_bag_prob=0.25,
        pruned_prob=0.1,
        num_trailing=37,
        num_leading=37,
        bounds_check_version=1,
        seed=0,
    )
    @settings(
        verbosity=VERBOSITY, max_examples=MAX_EXAMPLES_LONG_RUNNING, deadline=None
    )
    def test_int4_d64_long_l_gfx942_mixed_types(
        self,
        weights_tys: list[SparseType],
        E: int,
        B: int,
        mean_L: int,
        empty_bag_prob: float,
        pruned_prob: float,
        num_trailing: int,
        num_leading: int,
        bounds_check_version: int,
        seed: int,
    ) -> None:
        """INT4 tables mixed with other weight types keep every table correct.

        Every call has at least one INT4 table and at least one other type,
        in any table order, and otherwise satisfies the specialization's guard.
        On gfx942 the INT4 rows take the long-L kernel, which skips the rows of
        the other tables, while those tables run their own kernels. The helper
        checks every bagged row, of every table, against the reference.
        """
        self.assertIn(SparseType.INT4, weights_tys)
        self.assertTrue(any(ty != SparseType.INT4 for ty in weights_tys))
        self._check_long_l_nobag(
            weights_tys,
            E,
            B,
            mean_L,
            empty_bag_prob,
            pruned_prob,
            num_trailing,
            seed,
            num_leading=num_leading,
            bounds_check_version=bounds_check_version,
            expect_long_l=True,
        )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        tables_and_bags=long_l_tables_and_bags(),
        E=st.integers(min_value=1, max_value=2000),
        mean_L=st.sampled_from([LONG_L_MIN_ROWS_PER_BAG, 64, 512]),
        empty_bag_prob=st.sampled_from([0.0, 0.25]),
        pruned_prob=st.sampled_from([0.0, 0.1]),
        num_trailing=st.sampled_from([0, 1, 37]),
        num_leading=st.sampled_from([0, 1, 37]),
        bounds_check_version=st.sampled_from([1, 2]),
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @example(
        tables_and_bags=(2, 9),
        E=1000,
        mean_L=512,
        empty_bag_prob=0.0,
        pruned_prob=0.0,
        num_trailing=0,
        num_leading=0,
        bounds_check_version=1,
        indices_dtype=torch.int32,
        seed=0,
    )
    @settings(verbosity=VERBOSITY, max_examples=MAX_EXAMPLES, deadline=None)
    def test_int8_d128_long_l(
        self,
        tables_and_bags: tuple[int, int],
        E: int,
        mean_L: int,
        empty_bag_prob: float,
        pruned_prob: float,
        num_trailing: int,
        num_leading: int,
        bounds_check_version: int,
        indices_dtype: torch.dtype,
        seed: int,
    ) -> None:
        """Every case satisfies the INT8 D128 specialization's guard."""
        T, B = tables_and_bags
        self._check_long_l_nobag(
            [SparseType.INT8] * T,
            E,
            B,
            mean_L,
            empty_bag_prob,
            pruned_prob,
            num_trailing,
            seed,
            num_leading=num_leading,
            bounds_check_version=bounds_check_version,
            D=128,
            indices_dtype=indices_dtype,
            expect_long_l_int8=True,
        )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        T=st.integers(min_value=1, max_value=6),
        E=st.integers(min_value=1, max_value=2000),
        B=st.integers(min_value=1, max_value=48),
        empty_bag_prob=st.sampled_from([0.0, 0.25]),
        pruned_prob=st.sampled_from([0.0, 0.1]),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        verbosity=VERBOSITY, max_examples=MAX_EXAMPLES_LONG_RUNNING, deadline=None
    )
    def test_int8_d128_long_l_dispatch_boundaries(
        self,
        T: int,
        E: int,
        B: int,
        empty_bag_prob: float,
        pruned_prob: float,
        seed: int,
    ) -> None:
        """Moving any one INT8 guard condition just outside falls back correctly.
        D moves to 32, as D == 64 takes the INT8 D64 kernel on CUDA."""
        just_outside: dict[str, dict[str, Any]] = {
            "weights_ty": {"weights_tys": [SparseType.INT4] * T},
            "D": {"D": 32},
            "location": {"location": EmbeddingLocation.MANAGED},
            "row_alignment": {"row_alignment": 32},
            "output_dtype": {"output_dtype": SparseType.FP32},
            "num_bags": {"B": LONG_L_MAX_BAGS // T + 1},
            "mean_L": {"mean_L": LONG_L_MIN_ROWS_PER_BAG - 1},
        }
        for outside, override in just_outside.items():
            config: dict[str, Any] = {
                "weights_tys": [SparseType.INT8] * T,
                "B": B,
                "mean_L": LONG_L_MIN_ROWS_PER_BAG,
                "D": 128,
                **override,
            }
            with self.subTest(outside=outside):
                self._check_long_l_nobag(
                    E=E,
                    empty_bag_prob=empty_bag_prob,
                    pruned_prob=pruned_prob,
                    num_trailing=0,
                    seed=seed,
                    expect_long_l_int8=False,
                    expect_long_l_int8_d64=False,
                    **config,
                )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        weights_tys=long_l_mixed_weights_tys(primary=SparseType.INT8),
        E=st.integers(min_value=1, max_value=2000),
        B=st.integers(min_value=1, max_value=LONG_L_MAX_BAGS // 6),
        mean_L=st.sampled_from([LONG_L_MIN_ROWS_PER_BAG, 64, 512]),
        empty_bag_prob=st.sampled_from([0.0, 0.25]),
        pruned_prob=st.sampled_from([0.0, 0.1]),
        num_trailing=st.sampled_from([0, 1, 37]),
        num_leading=st.sampled_from([0, 1, 37]),
        bounds_check_version=st.sampled_from([1, 2]),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        verbosity=VERBOSITY, max_examples=MAX_EXAMPLES_LONG_RUNNING, deadline=None
    )
    def test_int8_d128_long_l_mixed_types(
        self,
        weights_tys: list[SparseType],
        E: int,
        B: int,
        mean_L: int,
        empty_bag_prob: float,
        pruned_prob: float,
        num_trailing: int,
        num_leading: int,
        bounds_check_version: int,
        seed: int,
    ) -> None:
        """INT8 tables mixed with other weight types keep every table correct.

        The INT8 rows take the INT8 long-L kernel, which skips the other
        tables' rows. INT4 tables here have D == 128, outside the INT4
        specialization, so they run the generic kernels.
        """
        self._check_long_l_nobag(
            weights_tys,
            E,
            B,
            mean_L,
            empty_bag_prob,
            pruned_prob,
            num_trailing,
            seed,
            num_leading=num_leading,
            bounds_check_version=bounds_check_version,
            D=128,
            expect_long_l_int8=True,
        )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        tables_and_bags=long_l_tables_and_bags(),
        E=st.integers(min_value=1, max_value=2000),
        mean_L=st.sampled_from([LONG_L_MIN_ROWS_PER_BAG, 64, 512]),
        empty_bag_prob=st.sampled_from([0.0, 0.25]),
        pruned_prob=st.sampled_from([0.0, 0.1]),
        num_trailing=st.sampled_from([0, 1, 37]),
        num_leading=st.sampled_from([0, 1, 37]),
        bounds_check_version=st.sampled_from([1, 2]),
        indices_dtype=st.sampled_from([torch.int32, torch.int64]),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @example(
        tables_and_bags=(1, 12),
        E=1000,
        mean_L=512,
        empty_bag_prob=0.0,
        pruned_prob=0.0,
        num_trailing=0,
        num_leading=0,
        bounds_check_version=1,
        indices_dtype=torch.int32,
        seed=0,
    )
    @settings(verbosity=VERBOSITY, max_examples=MAX_EXAMPLES, deadline=None)
    def test_int8_d64_long_l(
        self,
        tables_and_bags: tuple[int, int],
        E: int,
        mean_L: int,
        empty_bag_prob: float,
        pruned_prob: float,
        num_trailing: int,
        num_leading: int,
        bounds_check_version: int,
        indices_dtype: torch.dtype,
        seed: int,
    ) -> None:
        """Every case satisfies the CUDA INT8 D64 specialization's guard."""
        T, B = tables_and_bags
        self._check_long_l_nobag(
            [SparseType.INT8] * T,
            E,
            B,
            mean_L,
            empty_bag_prob,
            pruned_prob,
            num_trailing,
            seed,
            num_leading=num_leading,
            bounds_check_version=bounds_check_version,
            D=64,
            indices_dtype=indices_dtype,
            expect_long_l_int8_d64=True,
        )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        T=st.integers(min_value=1, max_value=6),
        E=st.integers(min_value=1, max_value=2000),
        B=st.integers(min_value=1, max_value=48),
        empty_bag_prob=st.sampled_from([0.0, 0.25]),
        pruned_prob=st.sampled_from([0.0, 0.1]),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        verbosity=VERBOSITY, max_examples=MAX_EXAMPLES_LONG_RUNNING, deadline=None
    )
    def test_int8_d64_long_l_dispatch_boundaries(
        self,
        T: int,
        E: int,
        B: int,
        empty_bag_prob: float,
        pruned_prob: float,
        seed: int,
    ) -> None:
        """Moving any one INT8 D64 guard condition just outside falls back
        correctly. INT4 tables keep D == 128 so no specialization takes them."""
        just_outside: dict[str, dict[str, Any]] = {
            "weights_ty": {"weights_tys": [SparseType.INT4] * T, "D": 128},
            "D": {"D": 32},
            "location": {"location": EmbeddingLocation.MANAGED},
            "row_alignment": {"row_alignment": 32},
            "output_dtype": {"output_dtype": SparseType.FP32},
            "num_bags": {"B": LONG_L_MAX_BAGS // T + 1},
            "mean_L": {"mean_L": LONG_L_MIN_ROWS_PER_BAG - 1},
        }
        for outside, override in just_outside.items():
            config: dict[str, Any] = {
                "weights_tys": [SparseType.INT8] * T,
                "B": B,
                "mean_L": LONG_L_MIN_ROWS_PER_BAG,
                "D": 64,
                **override,
            }
            with self.subTest(outside=outside):
                self._check_long_l_nobag(
                    E=E,
                    empty_bag_prob=empty_bag_prob,
                    pruned_prob=pruned_prob,
                    num_trailing=0,
                    seed=seed,
                    expect_long_l_int8_d64=False,
                    **config,
                )

    @unittest.skipIf(*gpu_unavailable)
    @given(
        weights_tys=long_l_mixed_weights_tys(primary=SparseType.INT8),
        E=st.integers(min_value=1, max_value=2000),
        B=st.integers(min_value=1, max_value=LONG_L_MAX_BAGS // 6),
        mean_L=st.sampled_from([LONG_L_MIN_ROWS_PER_BAG, 64, 512]),
        empty_bag_prob=st.sampled_from([0.0, 0.25]),
        pruned_prob=st.sampled_from([0.0, 0.1]),
        num_trailing=st.sampled_from([0, 1, 37]),
        num_leading=st.sampled_from([0, 1, 37]),
        bounds_check_version=st.sampled_from([1, 2]),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        verbosity=VERBOSITY, max_examples=MAX_EXAMPLES_LONG_RUNNING, deadline=None
    )
    def test_int8_d64_long_l_mixed_types(
        self,
        weights_tys: list[SparseType],
        E: int,
        B: int,
        mean_L: int,
        empty_bag_prob: float,
        pruned_prob: float,
        num_trailing: int,
        num_leading: int,
        bounds_check_version: int,
        seed: int,
    ) -> None:
        """INT8 D64 tables mixed with other weight types keep every table
        correct. INT4 tables here are inside the INT4 D64 specialization."""
        self._check_long_l_nobag(
            weights_tys,
            E,
            B,
            mean_L,
            empty_bag_prob,
            pruned_prob,
            num_trailing,
            seed,
            num_leading=num_leading,
            bounds_check_version=bounds_check_version,
            D=64,
            expect_long_l=SparseType.INT4 in weights_tys,
            expect_long_l_int8_d64=True,
        )


if __name__ == "__main__":
    unittest.main()
