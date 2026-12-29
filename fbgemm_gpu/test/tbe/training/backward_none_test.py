#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

# pyre-ignore-all-errors[56]

import random
import unittest
from typing import Any

import hypothesis.strategies as st
import numpy as np
import torch
from fbgemm_gpu.split_embedding_configs import EmbOptimType as OptimType, SparseType
from fbgemm_gpu.split_embedding_optimizer_ops import (
    SplitEmbeddingArgs,
    SplitEmbeddingOptimizerParams,
    SplitEmbeddingRowwiseAdagrad,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    ComputeDevice,
    DenseTableBatchedEmbeddingBagsCodegen,
    SplitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.tbe.config.embedding_config import EmbeddingLocation, PoolingMode
from fbgemm_gpu.tbe.utils import (
    b_indices,
    get_table_batched_offsets_from_dense,
    round_up,
    to_device,
)
from hypothesis import assume, given, settings, Verbosity
from torch import Tensor

from .. import common  # noqa E402
from ..common import MAX_EXAMPLES, MAX_EXAMPLES_LONG_RUNNING, open_source, v1_lookup

if open_source:
    # pyre-ignore[21]
    from test_utils import (
        additional_decorators,
        gpu_unavailable,
        optests,
        TEST_WITH_ROCM,
    )
else:
    from fbgemm_gpu.test.test_utils import (
        additional_decorators,
        gpu_unavailable,
        optests,
        TEST_WITH_ROCM,
    )
VERBOSITY: Verbosity = Verbosity.verbose


@optests.generate_opcheck_tests(fast=True, additional_decorators=additional_decorators)
class BackwardNoneTest(unittest.TestCase):
    @unittest.skipIf(*gpu_unavailable)
    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=0, max_value=20),
        weights_precision=st.sampled_from([SparseType.FP16, SparseType.FP32]),
        weighted=st.booleans(),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        output_dtype=st.sampled_from(
            [SparseType.FP16, SparseType.FP32, SparseType.BF16]
        ),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES,
        deadline=None,
    )
    def test_backward_none(self, **kwargs: Any) -> None:
        self.execute_backward_none_(**kwargs)

    @unittest.skipIf(*gpu_unavailable)
    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=0, max_value=20),
        weights_precision=st.sampled_from([SparseType.FP16, SparseType.FP32]),
        weighted=st.booleans(),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        output_dtype=st.sampled_from(
            [SparseType.FP16, SparseType.FP32, SparseType.BF16]
        ),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES,
        deadline=None,
    )
    def test_backward_none_with_rowwise_adagrad(self, **kwargs: Any) -> None:
        self.execute_backward_none_(optimizer=OptimType.EXACT_ROWWISE_ADAGRAD, **kwargs)

    @unittest.skipIf(*gpu_unavailable)
    @given(
        T=st.integers(min_value=1, max_value=3),
        D=st.sampled_from([2, 4, 128, 256]),
        B=st.integers(min_value=1, max_value=10),
        L=st.sampled_from([1, 20, 50]),
        weights_precision=st.sampled_from([SparseType.FP16, SparseType.FP32]),
        weighted=st.booleans(),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        output_dtype=st.sampled_from(
            [SparseType.FP16, SparseType.FP32, SparseType.BF16]
        ),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_backward_none_v1(  # noqa C901
        self,
        **kwargs: Any,
    ) -> None:
        """
        This test verifies that VBE pipeline in TBE API V1 for optimizers other than rowwise adagrad.
        """
        self.execute_backward_none_(
            log_E=3,
            use_api_v1=True,
            **kwargs,
        )

    def execute_backward_none_(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weights_precision: SparseType,
        weighted: bool,
        long_segments: bool,
        pooling_mode: PoolingMode,
        output_dtype: SparseType,
        optimizer: OptimType | None = None,
        use_api_v1: bool = False,
    ) -> None:
        use_cpu = False
        mixed = False
        use_cache = False

        # NOTE: cache is not applicable to CPU version.
        assume(not use_cpu or not use_cache)
        # NOTE: limit (T * B * L * D) to avoid timeout for CPU version!
        assume(not use_cpu or T * B * L * D <= 2048)
        assume(not (use_cpu and weights_precision == SparseType.FP16))
        # No bag ops only work on GPUs, no mixed, no weighted
        assume(not use_cpu or pooling_mode != PoolingMode.NONE)
        assume(not mixed or pooling_mode != PoolingMode.NONE)
        assume(not weighted or pooling_mode != PoolingMode.NONE)

        assume(pooling_mode == PoolingMode.SUM or not weighted)
        # TODO: Check why long_segments=True fails when output_dtype ==
        # SparseType.BF16
        assume(not long_segments or output_dtype != SparseType.BF16)

        if pooling_mode == PoolingMode.SUM:
            mode = "sum"
            do_pooling = True
        elif pooling_mode == PoolingMode.MEAN:
            mode = "mean"
            do_pooling = True
        elif pooling_mode == PoolingMode.NONE:
            mode = "sum"
            do_pooling = False
        else:
            # This proves that we have exhaustively checked all PoolingModes
            raise RuntimeError("Unknown PoolingMode!")

        E = int(10**log_E)
        if use_cpu:
            D = (D + 15) // 16 * 4
        else:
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
        compute_device = ComputeDevice.CUDA
        if use_cpu:
            managed = [EmbeddingLocation.HOST] * T
            compute_device = ComputeDevice.CPU
        elif TEST_WITH_ROCM:
            # ROCm managed memory allocation is under development
            managed = [EmbeddingLocation.DEVICE] * T
        elif use_cache:
            managed = [EmbeddingLocation.MANAGED_CACHING] * T
            if mixed:
                average_D = sum(Ds) // T
                for t, d in enumerate(Ds):
                    managed[t] = (
                        EmbeddingLocation.DEVICE if d < average_D else managed[t]
                    )
        else:
            managed = [
                np.random.choice(
                    [
                        EmbeddingLocation.DEVICE,
                    ]
                )
                for _ in range(T)
            ]
        if do_pooling:
            bs = [
                to_device(torch.nn.EmbeddingBag(E, D, mode=mode, sparse=True), use_cpu)
                for (E, D) in zip(Es, Ds)
            ]
        else:
            bs = [
                to_device(torch.nn.Embedding(E, D, sparse=True), use_cpu)
                for (E, D) in zip(Es, Ds)
            ]

        if weights_precision == SparseType.FP16:
            bs = [b.half() for b in bs]
            if optimizer is None:
                # Preserve FP16 input values while accumulating reference gradients in FP32.
                bs = [b.float() for b in bs]

        feature_table_map = list(range(T))
        xs = [
            to_device(
                torch.from_numpy(
                    np.random.choice(range(Es[t]), size=(B, L)).astype(np.int64)
                ),
                use_cpu,
            )
            for t in feature_table_map
        ]

        if long_segments and L > 0:
            for x in xs:
                x[:, 0] = 0

        xws = [to_device(torch.randn(size=(B, L)), use_cpu) for _ in range(len(xs))]

        if weights_precision == SparseType.FP16:
            xws = [xw.half() for xw in xws]

        x = torch.cat([x.view(1, B, L) for x in xs], dim=0)
        xw = torch.cat([xw.view(1, B, L) for xw in xws], dim=0)

        indices, offsets = get_table_batched_offsets_from_dense(x, use_cpu=use_cpu)
        embedding_specs = [
            (E, D, M, compute_device) for (E, D, M) in zip(Es, Ds, managed)
        ]

        # Hyperparameters in case optimizer is not None
        lr = 0.5
        eps = 0.2
        stochastic_rounding = random.choice([True, False])

        if optimizer is None:
            fs = (
                [
                    b_indices(b, x, use_cpu=use_cpu, do_pooling=do_pooling)
                    for (b, x) in zip(bs, xs)
                ]
                if not weighted
                else [
                    b_indices(
                        b,
                        x,
                        per_sample_weights=xw.view(-1).to(b.weight.dtype),
                        use_cpu=use_cpu,
                        do_pooling=do_pooling,
                    )
                    for (b, x, xw) in zip(bs, xs, xws)
                ]
            )
            # Match the requested output dtype after FP32 reference accumulation.
            fs = [f.to(output_dtype.as_dtype()) for f in fs]
            gos: list[Tensor] | Tensor = [torch.randn_like(f) for f in fs]
            [f.backward(go) for (f, go) in zip(fs, gos)]
        else:
            bs_ = SplitTableBatchedEmbeddingBagsCodegen(
                embedding_specs=embedding_specs,
                optimizer=optimizer,
                feature_table_map=feature_table_map,
                weights_precision=weights_precision,
                pooling_mode=pooling_mode,
                output_dtype=output_dtype,
                learning_rate=lr,
                eps=eps,
                stochastic_rounding=stochastic_rounding,
            )

            for t in range(T):
                bs_.split_embedding_weights()[t].data.copy_(bs[t].weight)

            fs = (
                bs_(indices, offsets)
                if not weighted
                else bs_(
                    indices,
                    offsets,
                    to_device(xw.contiguous().view(-1), use_cpu),
                )
            )
            gos: list[Tensor] | Tensor = torch.rand_like(fs)
            fs.backward(gos)

        cc = SplitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=embedding_specs,
            optimizer=OptimType.NONE,
            feature_table_map=feature_table_map,
            weights_precision=weights_precision,
            pooling_mode=pooling_mode,
            output_dtype=output_dtype,
        )

        for t in range(T):
            cc.split_embedding_weights()[t].data.copy_(bs[t].weight)

        total_unique_indices = 0
        # Compute number of unique indices
        for t in range(len(feature_table_map)):
            start = offsets[t * B]
            end = offsets[(t + 1) * B]
            uniq_indices = indices[start:end].unique()
            total_unique_indices += uniq_indices.numel()

        per_sample_weights = (
            to_device(xw.contiguous().view(-1), use_cpu) if weighted else None
        )
        if use_api_v1:
            fc2 = v1_lookup(
                cc,
                indices,
                offsets,
                use_cpu=False,
                per_sample_weights=per_sample_weights,
                total_unique_indices=total_unique_indices,
            )
        else:
            fc2 = cc(
                indices,
                offsets,
                per_sample_weights=per_sample_weights,
                total_unique_indices=total_unique_indices,
            )
        if optimizer is None:
            assert type(gos) is list
            if do_pooling:
                goc = torch.cat([go.view(B, -1) for go in gos], dim=1)
            else:
                goc = torch.cat(gos, dim=0)
        else:
            assert type(gos) is Tensor
            goc = gos.clone()
        fc2.backward(goc)

        if optimizer is not None:
            # pyre-fixme[6]: For 1st argument expected `Parameter` but got
            #  `Tensor | Module`.
            params = SplitEmbeddingOptimizerParams(weights_dev=cc.weights_dev)
            embedding_args = SplitEmbeddingArgs(
                # pyre-fixme[6]: For 1st argument expected `Tensor` but got
                #  `Tensor | Module`.
                weights_placements=cc.weights_placements,
                # pyre-fixme[6]: For 2nd argument expected `Tensor` but got
                #  `Tensor | Module`.
                weights_offsets=cc.weights_offsets,
                max_D=cc.max_D,
            )
            optim = SplitEmbeddingRowwiseAdagrad(
                params,
                embedding_args,
                embedding_specs,
                feature_table_map,
                learning_rate=lr,
                eps=eps,
                stochastic_rounding=stochastic_rounding,
            )
            optim.step()

        if use_cache:
            cc.flush()

        if optimizer is None:
            test_tensor = cc.weights_dev.grad
            weight_grads = []
            for t in range(T):
                grad = bs[t].weight.grad
                # Check grad to suppress pyre error
                assert grad is not None
                weight_grads.append(grad)
            ref_grad = torch.concat(weight_grads, dim=0).to_sparse().coalesce()
            ref_tensor = (
                ref_grad.half() if weights_precision == SparseType.FP16 else ref_grad
            )
        else:
            # pyre-fixme[16]: Item `None` of `None | Tensor | Module` has no
            #  attribute `_indices`.
            indices = cc.weights_dev.grad._indices().flatten()
            # Select only the part in the table that is updated
            test_tensor = torch.index_select(cc.weights_dev.view(-1, D), 0, indices)
            ref_tensor = torch.index_select(bs_.weights_dev.view(-1, D), 0, indices)

        tolerance = (
            1.0e-2
            if long_segments
            else (
                1.0e-4
                if weights_precision == SparseType.FP32
                and output_dtype == SparseType.FP32
                else 1.0e-2
            )
        )
        torch.testing.assert_close(
            test_tensor,
            ref_tensor,
            atol=tolerance,
            rtol=tolerance,
        )

    @unittest.skipIf(*gpu_unavailable)
    def test_backward_none_half_weight_float_output_reference(self) -> None:
        random_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                random.seed(19)
                np.random.seed(19)
                torch.manual_seed(19)
                self.execute_backward_none_(
                    T=5,
                    D=199,
                    B=100,
                    log_E=4,
                    L=3,
                    weights_precision=SparseType.FP16,
                    weighted=True,
                    long_segments=True,
                    pooling_mode=PoolingMode.SUM,
                    output_dtype=SparseType.FP32,
                )
        finally:
            random.setstate(random_state)
            np.random.set_state(numpy_state)


_ROWS: list[int] = [1000, 500, 2000]
_DIM: int = 16
_VBE_BATCH_SIZES: list[list[int]] = [[3, 5], [4, 2], [6, 1]]
_FIXED_BATCH_SIZES: list[list[int]] = [[4, 4], [4, 4], [4, 4]]


def _make_none_tbe(
    weights_precision: SparseType,
    fp32_gradients: bool = True,
) -> SplitTableBatchedEmbeddingBagsCodegen:
    torch.manual_seed(0)
    tbe = SplitTableBatchedEmbeddingBagsCodegen(
        [(rows, _DIM, EmbeddingLocation.DEVICE, ComputeDevice.CUDA) for rows in _ROWS],
        optimizer=OptimType.NONE,
        pooling_mode=PoolingMode.SUM,
        weights_precision=weights_precision,
    )
    if fp32_gradients:
        tbe.enable_none_fp32_gradients()
    return tbe


def _make_inputs(vbe: bool, seed: int) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Bags of 0-3 ids, laid out feature-major and then rank-major."""
    batch_sizes = _VBE_BATCH_SIZES if vbe else _FIXED_BATCH_SIZES
    generator = torch.Generator().manual_seed(seed)
    lengths, values = [], []
    for rows, per_rank in zip(_ROWS, batch_sizes):
        bag_lengths = torch.randint(0, 4, (sum(per_rank),), generator=generator)
        lengths.append(bag_lengths)
        values.append(
            torch.randint(0, rows, (int(bag_lengths.sum()),), generator=generator)
        )
    offsets = torch.cat(
        [torch.zeros(1, dtype=torch.long), torch.cat(lengths).cumsum(0)]
    )
    kwargs: dict[str, Any] = (
        {"batch_size_per_feature_per_rank": batch_sizes} if vbe else {}
    )
    return (
        to_device(torch.cat(values), use_cpu=False),
        to_device(offsets, use_cpu=False),
        kwargs,
    )


def _backward(
    tbe: SplitTableBatchedEmbeddingBagsCodegen,
    inputs: tuple[Tensor, Tensor, dict[str, Any]],
    seed: int,
) -> None:
    indices, offsets, kwargs = inputs
    output = tbe(indices, offsets, **kwargs)
    generator = torch.Generator(device=output.device).manual_seed(seed)
    output.backward(
        torch.randn(output.shape, generator=generator, device=output.device)
    )


class BackwardNoneTrainingPathTest(unittest.TestCase):
    """`OptimType.NONE` used as a training TBE whose gradient feeds an external
    optimizer: no caller-provided unique count, VBE inputs, FP32 gradients."""

    @unittest.skipIf(*gpu_unavailable)
    def test_gradient_without_unique_count_matches_dense_tbe(self) -> None:
        for vbe in (False, True):
            for weights_precision in (SparseType.FP32, SparseType.FP16):
                with self.subTest(vbe=vbe, weights_precision=weights_precision):
                    none_tbe = _make_none_tbe(weights_precision)
                    dense_tbe = DenseTableBatchedEmbeddingBagsCodegen(
                        [(rows, _DIM) for rows in _ROWS],
                        pooling_mode=PoolingMode.SUM,
                        use_cpu=False,
                    )
                    with torch.no_grad():
                        dense_tbe.weights.copy_(
                            torch.cat(
                                [
                                    weight.float().reshape(-1)
                                    for weight in none_tbe.split_embedding_weights()
                                ]
                            )
                        )
                    inputs = _make_inputs(vbe, seed=0)
                    _backward(none_tbe, inputs, seed=1)
                    _backward(dense_tbe, inputs, seed=1)

                    grad = none_tbe.weights_dev.grad
                    dense_grad = dense_tbe.weights.grad
                    assert grad is not None and dense_grad is not None
                    self.assertEqual(grad.dtype, torch.float32)
                    torch.testing.assert_close(
                        grad.to_dense().reshape(-1), dense_grad.reshape(-1)
                    )

    @unittest.skipIf(*gpu_unavailable)
    def test_default_gradient_keeps_weight_dtype(self) -> None:
        for vbe in (False, True):
            with self.subTest(vbe=vbe):
                default_tbe = _make_none_tbe(SparseType.FP16, fp32_gradients=False)
                fp32_tbe = _make_none_tbe(SparseType.FP16)
                inputs = _make_inputs(vbe, seed=0)
                _backward(default_tbe, inputs, seed=1)
                _backward(fp32_tbe, inputs, seed=1)

                grad = default_tbe.weights_dev.grad
                fp32_grad = fp32_tbe.weights_dev.grad
                assert grad is not None and fp32_grad is not None
                self.assertEqual(grad.dtype, torch.float16)
                self.assertEqual(fp32_grad.dtype, torch.float32)
                # Without the opt-in, the gradient is the FP32 gradient rounded
                # to the weight dtype.
                self.assertTrue(
                    torch.equal(grad.to_dense(), fp32_grad.to_dense().half())
                )

    @unittest.skipIf(*gpu_unavailable)
    def test_fp32_gradients_require_none_optimizer(self) -> None:
        tbe = SplitTableBatchedEmbeddingBagsCodegen(
            [
                (rows, _DIM, EmbeddingLocation.DEVICE, ComputeDevice.CUDA)
                for rows in _ROWS
            ],
            optimizer=OptimType.EXACT_ROWWISE_ADAGRAD,
            pooling_mode=PoolingMode.SUM,
        )
        with self.assertRaisesRegex(ValueError, "OptimType.NONE"):
            tbe.enable_none_fp32_gradients()

    @unittest.skipIf(*gpu_unavailable)
    def test_deferred_unique_count_matches_exact_count(self) -> None:
        for vbe in (False, True):
            with self.subTest(vbe=vbe):
                exact = _make_none_tbe(SparseType.FP16)
                deferred = _make_none_tbe(SparseType.FP16)
                deferred.enable_none_deferred_unique_count()
                # Two optimizer steps of two accumulated backwards each; the
                # second step checks that resetting the gradient resets the trim.
                for step in range(2):
                    exact.weights_dev.grad = None
                    deferred.weights_dev.grad = None
                    deferred.discard_none_unique_counts()
                    for micro in range(2):
                        inputs = _make_inputs(vbe, seed=10 * step + micro)
                        _backward(exact, inputs, seed=100 + 10 * step + micro)
                        _backward(deferred, inputs, seed=100 + 10 * step + micro)
                        exact_grad = exact.weights_dev.grad
                        deferred_grad = deferred.weights_dev.grad
                        assert exact_grad is not None and deferred_grad is not None
                        self.assertEqual(deferred_grad._nnz(), exact_grad._nnz())
                        exact_grad = exact_grad.coalesce()
                        deferred_grad = deferred_grad.coalesce()
                        self.assertTrue(
                            torch.equal(deferred_grad.indices(), exact_grad.indices())
                        )
                        self.assertTrue(
                            torch.equal(deferred_grad.values(), exact_grad.values())
                        )

    @unittest.skipIf(*gpu_unavailable)
    def test_deferred_unique_count_with_many_lookups_in_flight(self) -> None:
        # More lookups than any small slot pool run before the first backward;
        # every trim must still read its own lookup's count.
        exact = _make_none_tbe(SparseType.FP16)
        deferred = _make_none_tbe(SparseType.FP16)
        deferred.enable_none_deferred_unique_count()
        for tbe in (exact, deferred):
            outputs = []
            for lookup in range(12):
                indices, offsets, kwargs = _make_inputs(False, seed=200 + lookup)
                outputs.append(tbe(indices, offsets, **kwargs))
            for lookup, output in enumerate(outputs):
                generator = torch.Generator(device=output.device).manual_seed(
                    300 + lookup
                )
                output.backward(
                    torch.randn(output.shape, generator=generator, device=output.device)
                )
        exact_grad = exact.weights_dev.grad
        deferred_grad = deferred.weights_dev.grad
        assert exact_grad is not None and deferred_grad is not None
        self.assertEqual(deferred_grad._nnz(), exact_grad._nnz())
        exact_grad = exact_grad.coalesce()
        deferred_grad = deferred_grad.coalesce()
        self.assertTrue(torch.equal(deferred_grad.indices(), exact_grad.indices()))
        self.assertTrue(torch.equal(deferred_grad.values(), exact_grad.values()))

    @unittest.skipIf(*gpu_unavailable)
    def test_deferred_unique_count_ignores_counts_never_accumulated(self) -> None:
        # torch.autograd.grad runs a lookup's backward without accumulating
        # into weights_dev.grad, so that lookup's count is never trimmed. A
        # later backward with the same allocation must use its own count.
        exact = _make_none_tbe(SparseType.FP16)
        deferred = _make_none_tbe(SparseType.FP16)
        deferred.enable_none_deferred_unique_count()
        inputs = _make_inputs(False, seed=400)
        indices, offsets, kwargs = inputs
        # The same number of ids, so the same allocation, but far fewer rows.
        output = deferred(torch.zeros_like(indices), offsets, **kwargs)
        torch.autograd.grad(output.sum(), deferred.weights_dev)
        _backward(exact, inputs, seed=401)
        _backward(deferred, inputs, seed=401)
        exact_grad = exact.weights_dev.grad
        deferred_grad = deferred.weights_dev.grad
        assert exact_grad is not None and deferred_grad is not None
        self.assertEqual(deferred_grad._nnz(), exact_grad._nnz())
        exact_grad = exact_grad.coalesce()
        deferred_grad = deferred_grad.coalesce()
        self.assertTrue(torch.equal(deferred_grad.indices(), exact_grad.indices()))
        self.assertTrue(torch.equal(deferred_grad.values(), exact_grad.values()))

    @unittest.skipIf(*gpu_unavailable)
    def test_deferred_unique_count_requires_none_optimizer(self) -> None:
        tbe = SplitTableBatchedEmbeddingBagsCodegen(
            [
                (rows, _DIM, EmbeddingLocation.DEVICE, ComputeDevice.CUDA)
                for rows in _ROWS
            ],
            optimizer=OptimType.EXACT_ROWWISE_ADAGRAD,
            pooling_mode=PoolingMode.SUM,
        )
        with self.assertRaisesRegex(ValueError, "OptimType.NONE"):
            tbe.enable_none_deferred_unique_count()

    @unittest.skipIf(*gpu_unavailable)
    def test_optimizer_state_apis_report_no_state(self) -> None:
        tbe = _make_none_tbe(SparseType.FP32)
        self.assertEqual(tbe.get_optimizer_state(), [{} for _ in _ROWS])
        self.assertEqual(tbe.split_optimizer_states(), [[] for _ in _ROWS])
        weights = [weight.clone() for weight in tbe.split_embedding_weights()]
        tbe.set_learning_rate(0.1)
        tbe.update_hyper_parameters({"lr": 0.1})
        tbe.set_optimizer_step(3)
        for before, after in zip(weights, tbe.split_embedding_weights()):
            self.assertTrue(torch.equal(before, after))


if __name__ == "__main__":
    unittest.main()
