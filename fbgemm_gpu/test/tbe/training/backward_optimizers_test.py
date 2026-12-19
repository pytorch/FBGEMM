#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

# pyre-ignore-all-errors[56]

import dataclasses
import math
import unittest
from typing import Any

import hypothesis.strategies as st
import numpy as np
import torch
from fbgemm_gpu.split_embedding_configs import EmbOptimType as OptimType, SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    ComputeDevice,
    CounterBasedRegularizationDefinition,
    CounterWeightDecayMode,
    CowClipDefinition,
    EmainplaceModeDefinition,
    EnsembleModeDefinition,
    GradSumDecay,
    LearningRateMode,
    SplitTableBatchedEmbeddingBagsCodegen,
    StepMode,
    TailIdThreshold,
    UserEnabledConfigDefinition,
    WeightDecayMode,
)
from fbgemm_gpu.tbe.config.embedding_config import EmbeddingLocation, PoolingMode
from fbgemm_gpu.tbe.utils import (
    b_indices,
    get_table_batched_offsets_from_dense,
    round_up,
    to_device,
)
from hypothesis import assume, given, settings, Verbosity

from .. import common  # noqa E402
from ..common import (
    format_ref_tensors_in_mixed_B_layout,
    gen_mixed_B_batch_sizes,
    MAX_EXAMPLES_LONG_RUNNING,
    open_source,
    v1_lookup,
)

if open_source:
    # pyre-ignore[21]
    from test_utils import (
        additional_decorators,
        gpu_unavailable,
        optests,
        running_in_oss,
        skipIfNotRocm,
        TEST_WITH_ROCM,
        use_cpu_strategy,
    )
else:
    from fbgemm_gpu.test.test_utils import (
        additional_decorators,
        gpu_unavailable,
        optests,
        running_in_oss,
        skipIfNotRocm,
        TEST_WITH_ROCM,
        use_cpu_strategy,
    )


VERBOSITY: Verbosity = Verbosity.verbose


@optests.generate_opcheck_tests(fast=True, additional_decorators=additional_decorators)
class BackwardOptimizersTest(unittest.TestCase):
    def assert_close_optim_state(self, test: torch.Tensor, ref: torch.Tensor) -> None:
        tolerance = 1.0e-4 if test.dtype == torch.float else 1.0e-2

        torch.testing.assert_close(
            test.float().cpu(),
            ref.float().cpu(),
            atol=tolerance,
            rtol=tolerance,
        )

    def execute_backward_optimizers_(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        mixed_B: bool,
        optimizer: OptimType,
        long_segments: bool,
        pooling_mode: PoolingMode,
        use_cpu: bool,
        weight_decay_mode: WeightDecayMode = WeightDecayMode.NONE,
        uvm_non_rowwise_momentum: bool = False,
        optimizer_state_dtypes: dict[str, SparseType] | None = None,
        use_rowwise_bias_correction: bool = False,
        counter_weight_decay_mode: CounterWeightDecayMode | None = None,
        counter_halflife: int = -1,
        use_api_v1: bool = False,
        use_falr: bool = False,
        falr_ref_gap: float = 0.0,
        falr_floor: float = 0.1,
        per_row_warmup: bool = False,
        warmup_steps: int = 0,
        warmup_start_value: float = 0.0,
    ) -> None:
        """Run one forward/backward step with `optimizer` and check weights and
        optimizer states against a reference.

        `use_falr`, `falr_ref_gap` and `falr_floor` enable and configure falr,
        which is only valid with ROWWISE_RMSPROP_AR. `per_row_warmup`,
        `warmup_steps` and `warmup_start_value` set PER_ROW_WARMUP on the counter
        config of EXACT_ROWWISE_ADAGRAD with WeightDecayMode.COUNTER.
        """
        # NOTE: limit (T * B * L * D) to avoid timeout for CPU version!

        if use_cpu and T * B * L * D > 2048:
            return
        if use_cpu and optimizer not in [
            OptimType.EXACT_ADAGRAD,
            OptimType.EXACT_SGD,
            OptimType.EXACT_ROWWISE_ADAGRAD,
            OptimType.ROWWISE_RMSPROP_AR,
        ]:
            return
        # weight decay mode is only supported in EXACT_ROWWISE_ADAGRAD
        if (
            weight_decay_mode != WeightDecayMode.NONE
            and (
                optimizer != OptimType.EXACT_ROWWISE_ADAGRAD
                or weight_decay_mode
                not in [
                    WeightDecayMode.L2,
                    WeightDecayMode.DECOUPLE,
                ]
            )
            and (
                optimizer != OptimType.EXACT_ROWWISE_ADAGRAD
                or weight_decay_mode
                not in [
                    WeightDecayMode.COUNTER,
                    WeightDecayMode.COWCLIP,
                ]
            )
        ):
            return

        if pooling_mode != PoolingMode.SUM and weighted:
            return
        # No bag ops only work on GPUs, no mixed, no weighted
        if use_cpu and pooling_mode == PoolingMode.NONE:
            return
        if mixed and pooling_mode == PoolingMode.NONE:
            return
        if weighted and pooling_mode == PoolingMode.NONE:
            return
        if mixed_B and (use_cpu or pooling_mode == PoolingMode.NONE):
            return

        emb_op = SplitTableBatchedEmbeddingBagsCodegen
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

        if not mixed_B:
            Bs = [B] * T
            Bs_rank_feature = [[0]]
        else:
            Bs_rank_feature, Bs = gen_mixed_B_batch_sizes(B, T)

        compute_device = ComputeDevice.CUDA
        if use_cpu:
            managed = [EmbeddingLocation.HOST] * T
            compute_device = ComputeDevice.CPU
        elif TEST_WITH_ROCM:
            # ROCm managed memory allocation is under development
            managed = [EmbeddingLocation.DEVICE] * T
        else:
            managed = [
                np.random.choice(
                    [
                        EmbeddingLocation.DEVICE,
                        EmbeddingLocation.MANAGED,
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

        xs = [
            to_device(
                torch.from_numpy(
                    np.random.choice(range(e), size=(b, L), replace=True).astype(
                        np.int64
                    )
                ),
                use_cpu,
            )
            for (e, b) in zip(Es, Bs)
        ]
        if long_segments and L > 0:
            for x, e in zip(xs, Es):
                x[:, 0] = np.random.randint(low=0, high=e)

        xws = [to_device(torch.randn(size=(b, L)), use_cpu) for b in Bs]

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
                    per_sample_weights=xw.view(-1),
                    use_cpu=use_cpu,
                    do_pooling=do_pooling,
                )
                for (b, x, xw) in zip(bs, xs, xws)
            ]
        )
        gos = [torch.randn_like(f) for f in fs]
        [f.backward(go) for (f, go) in zip(fs, gos)]
        # do SGD update

        optimizer_kwargs: dict[str, Any] = {"learning_rate": 0.5}
        lr, eps, beta1, beta2, weight_decay, momentum, eta = (
            0.5,
            1e-4,
            0.9,
            0.99,
            0.01,
            0.9,
            0.01,
        )
        counter_based_regularization: CounterBasedRegularizationDefinition
        cowclip_regularization: CowClipDefinition

        if optimizer == OptimType.EXACT_ADAGRAD:
            optimizer_kwargs["eps"] = eps

        if optimizer == OptimType.EXACT_ROWWISE_ADAGRAD:
            optimizer_kwargs["eps"] = eps
            optimizer_kwargs["weight_decay"] = weight_decay
            optimizer_kwargs["weight_decay_mode"] = weight_decay_mode

            if weight_decay_mode == WeightDecayMode.COUNTER:
                opt_arg_weight_decay_mode: CounterWeightDecayMode = (
                    counter_weight_decay_mode
                    if counter_weight_decay_mode is not None
                    else CounterWeightDecayMode.DECOUPLE
                )
                if opt_arg_weight_decay_mode != CounterWeightDecayMode.ADAGRADW:
                    counter_based_regularization = CounterBasedRegularizationDefinition(
                        counter_weight_decay_mode=opt_arg_weight_decay_mode,
                        counter_halflife=20000,
                        adjustment_iter=24000,
                        adjustment_ub=0.1,
                        learning_rate_mode=LearningRateMode.TAIL_ID_LR_DECREASE,
                        grad_sum_decay=GradSumDecay.NO_DECAY,
                        tail_id_threshold=TailIdThreshold(val=1000, is_ratio=False),
                    )
                else:
                    counter_based_regularization = CounterBasedRegularizationDefinition(
                        counter_weight_decay_mode=CounterWeightDecayMode.ADAGRADW,
                        counter_halflife=counter_halflife,
                        adjustment_iter=-1,
                        adjustment_ub=0.1,
                        learning_rate_mode=LearningRateMode.EQUAL,
                        grad_sum_decay=GradSumDecay.NO_DECAY,
                        tail_id_threshold=TailIdThreshold(val=1000, is_ratio=False),
                    )
                if per_row_warmup:
                    counter_based_regularization = dataclasses.replace(
                        counter_based_regularization,
                        counter_halflife=counter_halflife,
                        learning_rate_mode=LearningRateMode.PER_ROW_WARMUP,
                        warmup_steps=warmup_steps,
                        warmup_start_value=warmup_start_value,
                    )
                # fmt: off
                optimizer_kwargs["counter_based_regularization"] = (
                    counter_based_regularization
                )
                # fmt: on

            if weight_decay_mode == WeightDecayMode.COWCLIP:
                cowclip_regularization = CowClipDefinition(
                    counter_weight_decay_mode=CounterWeightDecayMode.DECOUPLE,
                    counter_halflife=10,
                    weight_norm_coefficient=0.5,
                    lower_bound=1e-6,
                )
                optimizer_kwargs["cowclip_regularization"] = cowclip_regularization

        if optimizer in (OptimType.PARTIAL_ROWWISE_ADAM, OptimType.ADAM):
            optimizer_kwargs["eps"] = eps
            optimizer_kwargs["beta1"] = beta1
            optimizer_kwargs["beta2"] = beta2
            optimizer_kwargs["weight_decay"] = weight_decay
            optimizer_kwargs["optimizer_state_dtypes"] = optimizer_state_dtypes

        extra_optimizer_config = UserEnabledConfigDefinition(
            use_rowwise_bias_correction=use_rowwise_bias_correction,
            use_falr=use_falr,
            falr_ref_gap=falr_ref_gap,
            falr_floor=falr_floor,
        )
        if optimizer in (OptimType.PARTIAL_ROWWISE_LAMB, OptimType.LAMB):
            optimizer_kwargs["eps"] = eps
            optimizer_kwargs["beta1"] = beta1
            optimizer_kwargs["beta2"] = beta2
            optimizer_kwargs["weight_decay"] = weight_decay

        if optimizer == OptimType.LARS_SGD:
            optimizer_kwargs["weight_decay"] = weight_decay
            optimizer_kwargs["momentum"] = momentum
            optimizer_kwargs["eta"] = eta

        if optimizer == OptimType.ENSEMBLE_ROWWISE_ADAGRAD:
            eps, step_ema, step_swap, step_start, step_mode = (
                1e-4,
                1.0,
                1.0,
                0.0,
                StepMode.USE_ITER,
            )
            optimizer_kwargs["eps"] = eps
            optimizer_kwargs["optimizer_state_dtypes"] = optimizer_state_dtypes
            optimizer_kwargs["ensemble_mode"] = EnsembleModeDefinition(
                step_ema=step_ema,
                step_swap=step_swap,
                step_start=step_start,
                step_ema_coef=momentum,
                step_mode=step_mode,
            )
        row_counter_ref = [torch.zeros(E, dtype=torch.float32) for E in Es]
        if optimizer == OptimType.ADAM and use_rowwise_bias_correction:
            for i, indices in enumerate(xs):
                row_counter_ref[i][indices.cpu()] += 1

        if optimizer == OptimType.EMAINPLACE_ROWWISE_ADAGRAD:
            eps, step_ema, step_start = (
                1e-4,
                1.0,
                0.0,
            )
            optimizer_kwargs["eps"] = eps
            optimizer_kwargs["emainplace_mode"] = EmainplaceModeDefinition(
                step_ema=step_ema,
                step_start=step_start,
                step_ema_coef=momentum,
            )

        ar_alpha, ema_beta, min_shrinkage = (1.0e-3, 0.99, 0.1)
        if optimizer == OptimType.ROWWISE_RMSPROP_AR:
            optimizer_kwargs["eps"] = eps
            optimizer_kwargs["ar_alpha"] = ar_alpha
            optimizer_kwargs["ema_beta"] = ema_beta
            optimizer_kwargs["min_shrinkage"] = min_shrinkage

        cc = emb_op(
            embedding_specs=[
                (E, D, M, compute_device) for (E, D, M) in zip(Es, Ds, managed)
            ],
            optimizer=optimizer,
            pooling_mode=pooling_mode,
            uvm_non_rowwise_momentum=uvm_non_rowwise_momentum,
            extra_optimizer_config=extra_optimizer_config,
            **optimizer_kwargs,
        )

        # Set distinct initial optimizer state values per table to detect incorrect offset indexing.
        exact_adagrad = optimizer in (
            OptimType.EXACT_ROWWISE_ADAGRAD,
            OptimType.EXACT_ADAGRAD,
        )
        # Capture the pre-update `prev_iter` per table. The counter kernel reads
        # `prev_iter` *before* overwriting it with the current iteration, so the
        # reference needs the initial value (not the post-update state) to
        # reconstruct the AdagradW `lazy_multiplier`.
        prev_iter_init: dict[int, torch.Tensor] = {}
        if exact_adagrad:
            split_optimizer_states = cc.split_optimizer_states()
            rowwise = optimizer == OptimType.EXACT_ROWWISE_ADAGRAD
            for t in range(T):
                if rowwise and weight_decay_mode in (
                    WeightDecayMode.COUNTER,
                    WeightDecayMode.COWCLIP,
                ):
                    m1, prev_iter, row_counter = split_optimizer_states[t]
                    prev_iter.fill_(100.0 * t)
                    row_counter.fill_(10.0 * t)
                    prev_iter_init[t] = prev_iter.detach().clone().cpu()
                else:
                    (m1,) = split_optimizer_states[t]
                m1.fill_(1.0 * t)

        for t in range(T):
            cc.split_embedding_weights()[t].data.copy_(bs[t].weight)

        x = torch.cat([x.contiguous().flatten() for x in xs], dim=0)
        xw = torch.cat([xw.contiguous().flatten() for xw in xws], dim=0)

        batch_size_per_feature_per_rank = Bs_rank_feature if mixed_B else None

        indices, offsets = get_table_batched_offsets_from_dense(
            x, L, sum(Bs), use_cpu=use_cpu
        )
        per_sample_weights = (
            to_device(xw.contiguous().view(-1), use_cpu) if weighted else None
        )
        if use_api_v1:
            fc2 = v1_lookup(
                cc,
                indices,
                offsets,
                use_cpu,
                per_sample_weights=per_sample_weights,
                batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
            )
        else:
            fc2 = cc(
                indices,
                offsets,
                per_sample_weights=per_sample_weights,
                batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
            )
        if do_pooling:
            if mixed_B:
                goc = format_ref_tensors_in_mixed_B_layout(gos, Bs_rank_feature)
            else:
                goc = torch.cat([go.view(B, -1) for go in gos], dim=1)
        else:
            goc = torch.cat(gos, dim=0)
        fc2.backward(goc)
        cc.flush()

        split_optimizer_states = cc.split_optimizer_states()

        self.assertEqual(len(split_optimizer_states), T)
        split_weights = cc.split_embedding_weights()

        get_optimizer_states = None

        if optimizer not in [OptimType.EXACT_SGD, OptimType.NONE]:
            try:
                get_optimizer_states = cc.get_optimizer_state()
                assert len(get_optimizer_states) == T
            except NotImplementedError:
                print("no optimizer state")
                assert optimizer not in (
                    OptimType.ADAM,
                    OptimType.PARTIAL_ROWWISE_ADAM,
                    OptimType.LAMB,
                    OptimType.PARTIAL_ROWWISE_LAMB,
                    OptimType.EXACT_ROWWISE_ADAGRAD,
                    OptimType.EXACT_ADAGRAD,
                    OptimType.ENSEMBLE_ROWWISE_ADAGRAD,
                    OptimType.EMAINPLACE_ROWWISE_ADAGRAD,
                    OptimType.ROWWISE_RMSPROP_AR,
                )

        if exact_adagrad:
            rowwise = optimizer == OptimType.EXACT_ROWWISE_ADAGRAD
            for t in range(T):
                row_counter: torch.Tensor | None = None
                freq: torch.Tensor | None = None
                iter_: int = -1

                if rowwise and weight_decay_mode in (
                    WeightDecayMode.COUNTER,
                    WeightDecayMode.COWCLIP,
                ):
                    m1, prev_iter, row_counter = split_optimizer_states[t]
                else:
                    (m1,) = split_optimizer_states[t]
                # to_dense in GPU is non-deterministic due to atmomics used in
                # coalescing and floating point non-associativity.
                # pyre-fixme[16]: `Optional` has no attribute `cpu`.
                dense_cpu_grad = bs[t].weight.grad.cpu().to_dense()
                # The kernel computes momentum (g_avg_square) from the
                # L2-modified gradient, but uses the raw gradient for the
                # weight update (applying weight decay via exp_reg_correction
                # instead). Keep a copy of the raw gradient for the weight
                # update in COUNTER/COWCLIP modes.
                raw_grad = dense_cpu_grad.clone()
                if rowwise:
                    if weight_decay_mode == WeightDecayMode.L2:
                        dense_cpu_grad += weight_decay * bs[t].weight.cpu()
                    elif weight_decay_mode in (
                        WeightDecayMode.COUNTER,
                        WeightDecayMode.COWCLIP,
                    ):
                        iter_ = int(cc.iter.item())
                        (
                            dense_cpu_grad,
                            row_counter,
                            freq,
                        ) = self._get_grad_from_counter_adagrad(
                            dense_cpu_grad,
                            bs[t].weight.cpu(),
                            (
                                counter_based_regularization
                                if weight_decay_mode == WeightDecayMode.COUNTER
                                else cowclip_regularization
                            ),
                            row_counter.cpu(),
                            prev_iter.cpu(),
                            iter_,
                            weight_decay,
                        )

                m1_ref = (
                    dense_cpu_grad.pow(2)
                    if not rowwise
                    else dense_cpu_grad.pow(2).mean(dim=1)
                ) + 1.0 * t
                torch.testing.assert_close(
                    m1.float().index_select(dim=0, index=xs[t].view(-1)).cpu(),
                    m1_ref.float().index_select(dim=0, index=xs[t].view(-1).cpu()),
                    atol=1.0e-4,
                    rtol=1.0e-4,
                )
                weights_new = split_weights[t]
                denom = (
                    torch.sqrt(
                        m1_ref if not rowwise else m1_ref.view(m1_ref.numel(), 1)
                    )
                    + eps
                )
                if rowwise:
                    if weight_decay_mode == WeightDecayMode.DECOUPLE:
                        weights_ref = bs[t].weight.cpu() - lr * (
                            dense_cpu_grad / denom + weight_decay * bs[t].weight.cpu()
                        )
                    elif weight_decay_mode == WeightDecayMode.COUNTER:
                        max_counter = cc.max_counter.item()
                        weights_ref = self._get_wts_from_counter_adagrad_using_counter(
                            raw_grad,
                            bs[t].weight.cpu(),
                            denom,
                            counter_based_regularization,
                            row_counter,
                            # pyre-fixme[6]: Expected `Tensor` for 6th param but got `Tensor | None`
                            freq,
                            max_counter,
                            iter_,
                            eps,
                            lr,
                            weight_decay,
                            prev_iter_init[t],
                        )
                    elif weight_decay_mode == WeightDecayMode.COWCLIP:
                        weights_ref = self._get_wts_from_counter_adagrad_using_cowclip(
                            raw_grad,
                            bs[t].weight.cpu(),
                            denom,
                            cowclip_regularization,
                            row_counter,
                            lr,
                            weight_decay,
                        )
                    else:  # WeightDecayMode.L2 or WeightDecayMode.NONE
                        weights_ref = bs[t].weight.cpu() - lr * dense_cpu_grad / denom
                else:
                    weights_ref = bs[t].weight.cpu() - lr * dense_cpu_grad / denom
                torch.testing.assert_close(
                    weights_new.index_select(dim=0, index=xs[t].view(-1)).cpu(),
                    weights_ref.index_select(dim=0, index=xs[t].view(-1).cpu()),
                    atol=1.0e-4,
                    rtol=1.0e-4,
                )

                # pyre-ignore: ['Undefined attribute : `Optional` has no attribute `__getitem__`.']
                optimizer_states_dict = get_optimizer_states[t]
                expected_keys = {"sum"}
                if rowwise and weight_decay_mode in (
                    WeightDecayMode.COUNTER,
                    WeightDecayMode.COWCLIP,
                ):
                    expected_keys.update(["prev_iter", "row_counter"])
                    if (
                        weight_decay_mode == WeightDecayMode.COUNTER
                        and counter_based_regularization.counter_weight_decay_mode
                        == CounterWeightDecayMode.ADAGRADW
                    ):
                        expected_keys.update(["iter"])
                assert set(optimizer_states_dict.keys()) == expected_keys

        if optimizer in (OptimType.PARTIAL_ROWWISE_ADAM, OptimType.ADAM):
            rowwise = optimizer == OptimType.PARTIAL_ROWWISE_ADAM
            row_counter: torch.Tensor | None = None
            for t in range(T):
                if rowwise or not use_rowwise_bias_correction:
                    m1, m2 = split_optimizer_states[t]
                else:  # Full adam with rowwise bias correction
                    m1, m2, row_counter = split_optimizer_states[t]
                    # check row counter
                    row_counter = row_counter.cpu()
                    torch.testing.assert_close(
                        row_counter,
                        row_counter_ref[t],
                        atol=0,
                        rtol=0,
                    )
                    row_counter = row_counter.reshape(row_counter.size(0), 1)
                # Some optimizers have non-float momentums
                dense_cpu_grad = bs[t].weight.grad.cpu().to_dense()
                m2_ref = (
                    dense_cpu_grad.pow(2)
                    if not rowwise
                    else dense_cpu_grad.pow(2).mean(dim=1)
                ) * (1.0 - beta2)
                self.assert_close_optim_state(m2, m2_ref)
                m1_ref = dense_cpu_grad * (1.0 - beta1)
                self.assert_close_optim_state(m1, m1_ref)
                iter_ = cc.iter.item()
                power = row_counter if use_rowwise_bias_correction else iter_
                v_hat_t = m2_ref / (1 - beta2**power)
                v_hat_t = v_hat_t if not rowwise else v_hat_t.view(v_hat_t.numel(), 1)
                m_hat_t = m1_ref / (1 - beta1**power)
                weights_new = split_weights[t]
                weights_ref = (
                    torch.addcdiv(
                        bs[t].weight.cpu(),
                        value=-lr,
                        tensor1=m_hat_t,
                        tensor2=v_hat_t.sqrt_().add_(eps),
                    )
                    - lr * weight_decay * bs[t].weight.cpu()
                )
                torch.testing.assert_close(
                    weights_new.index_select(dim=0, index=xs[t].view(-1)).cpu(),
                    weights_ref.index_select(dim=0, index=xs[t].view(-1).cpu()),
                    atol=1.0e-3,
                    rtol=1.0e-3,
                )

                if get_optimizer_states is not None:
                    optimizer_states_dict = get_optimizer_states[t]
                    state_keys = (
                        {
                            "exp_avg",
                            "exp_avg_sq",
                            "row_counter",
                        }
                        if use_rowwise_bias_correction
                        else {"exp_avg", "exp_avg_sq"}
                    )
                    assert set(optimizer_states_dict.keys()) == state_keys

        if optimizer == OptimType.ENSEMBLE_ROWWISE_ADAGRAD:
            for t in range(T):
                iter_ = cc.iter.item()
                m1, m2 = split_optimizer_states[t]
                if (m1.dtype == torch.float) and (m2.dtype == torch.float):
                    tol = 1.0e-4
                else:
                    tol = 1.0e-2
                # Some optimizers have non-float momentums
                m2_ref = torch.mul(bs[t].weight.cpu(), 1.0 - momentum)
                weights_ref = m2_ref.mul(1.0)
                torch.testing.assert_close(
                    m2.float().cpu().index_select(dim=0, index=xs[t].view(-1).cpu()),
                    m2_ref.float()
                    .cpu()
                    .index_select(dim=0, index=xs[t].view(-1).cpu()),
                    atol=tol,
                    rtol=tol,
                )
                dense_cpu_grad = bs[t].weight.grad.cpu().to_dense()
                m1_ref = dense_cpu_grad.pow(2).mean(dim=1)
                torch.testing.assert_close(
                    m1.float().cpu().index_select(dim=0, index=xs[t].view(-1).cpu()),
                    m1_ref.float()
                    .cpu()
                    .index_select(dim=0, index=xs[t].view(-1).cpu()),
                    atol=tol,
                    rtol=tol,
                )
                v_hat_t = m1_ref.view(m1_ref.numel(), 1)
                weights_new = split_weights[t]
                weights_ref = torch.addcdiv(
                    weights_ref,
                    value=-lr,
                    tensor1=dense_cpu_grad,
                    tensor2=v_hat_t.sqrt_().add_(eps),
                )
                torch.testing.assert_close(
                    weights_new.index_select(dim=0, index=xs[t].view(-1)).cpu(),
                    weights_ref.index_select(dim=0, index=xs[t].view(-1).cpu()),
                    atol=tol,
                    rtol=tol,
                )
                if get_optimizer_states is not None:
                    optimizer_states_dict = get_optimizer_states[t]
                    assert set(optimizer_states_dict.keys()) == {
                        "sum",
                        "sparse_ema",
                    }

        if optimizer == OptimType.EMAINPLACE_ROWWISE_ADAGRAD:
            for t in range(T):
                iter_ = cc.iter.item()
                weights_new = split_weights[t]

                # forward update
                weights_ref = bs[t].weight.cpu()
                dim = weights_ref.shape[1]
                weights_ref[:, dim // 2 :] = (1 - momentum) * weights_ref[
                    :, dim // 2 :
                ] + momentum * weights_ref[:, : dim // 2]
                dense_cpu_grad = bs[t].weight.grad.cpu().to_dense()
                v_hat_t = dense_cpu_grad.pow(2).mean(dim=1)
                v_hat_t = v_hat_t.view(v_hat_t.numel(), 1)
                weights_ref = torch.addcdiv(
                    weights_ref,
                    value=-lr,
                    tensor1=dense_cpu_grad,
                    tensor2=v_hat_t.sqrt_().add_(eps),
                )

                torch.testing.assert_close(
                    weights_new.index_select(dim=0, index=xs[t].view(-1)).cpu(),
                    weights_ref.index_select(dim=0, index=xs[t].view(-1).cpu()),
                    atol=1.0e-3,
                    rtol=1.0e-3,
                )

        if optimizer == OptimType.ROWWISE_RMSPROP_AR:
            # A first touch has no measured gap, so falr remains unseeded and
            # does not scale the gradient step.
            for t in range(T):
                if use_falr:
                    m1, _prev_iter, row_counter = split_optimizer_states[t]
                    torch.testing.assert_close(
                        row_counter.float()
                        .index_select(dim=0, index=xs[t].view(-1))
                        .cpu(),
                        torch.zeros(xs[t].numel()),
                    )
                else:
                    m1, _prev_iter = split_optimizer_states[t]
                dense_cpu_grad = bs[t].weight.grad.cpu().to_dense()
                # momentum1 is a bounded EMA of mean(g^2) over the embedding
                # dim. It starts at 0, so after one step it is
                # (1 - ema_beta) * mean(g^2).
                m1_ref = dense_cpu_grad.pow(2).mean(dim=1) * (1.0 - ema_beta)
                torch.testing.assert_close(
                    m1.float().cpu().index_select(dim=0, index=xs[t].view(-1).cpu()),
                    m1_ref.float().index_select(dim=0, index=xs[t].view(-1).cpu()),
                    atol=1.0e-4,
                    rtol=1.0e-4,
                )
                # First touch: prev_iter == 0 -> step_gap == 1, so the lazy AR
                # decay is lambda = clip(lr * ar_alpha * 1, 0, 1) and the shrink
                # multiplier is max(min_shrinkage, 1 - lambda). The gradient
                # step uses lr / (sqrt(v) + eps) per row.
                lambda_ = max(0.0, min(1.0, lr * ar_alpha))
                exp_reg_correction = max(min_shrinkage, 1.0 - lambda_)
                multiplier = (m1_ref.sqrt() + eps).reciprocal() * lr
                weights_new = split_weights[t]
                weights_ref = (
                    exp_reg_correction * bs[t].weight.cpu()
                    - multiplier.view(multiplier.numel(), 1) * dense_cpu_grad
                )
                torch.testing.assert_close(
                    weights_new.index_select(dim=0, index=xs[t].view(-1)).cpu(),
                    weights_ref.index_select(dim=0, index=xs[t].view(-1).cpu()),
                    atol=1.0e-3,
                    rtol=1.0e-3,
                )
                if get_optimizer_states is not None:
                    optimizer_states_dict = get_optimizer_states[t]
                    expected_keys = {"sum", "prev_iter", "iter"}
                    if use_falr:
                        expected_keys.add("row_counter")
                    assert set(optimizer_states_dict.keys()) == expected_keys

        if optimizer in (OptimType.PARTIAL_ROWWISE_LAMB, OptimType.LAMB):
            rowwise = optimizer == OptimType.PARTIAL_ROWWISE_LAMB
            for t in range(T):
                m1, m2 = split_optimizer_states[t]
                dense_cpu_grad = bs[t].weight.grad.cpu().to_dense()
                m2_ref = (
                    dense_cpu_grad.pow(2)
                    if not rowwise
                    else dense_cpu_grad.pow(2).mean(dim=1)
                ) * (1.0 - beta2)
                torch.testing.assert_close(m2.cpu(), m2_ref, atol=1.0e-4, rtol=1.0e-4)
                m1_ref = dense_cpu_grad * (1.0 - beta1)
                torch.testing.assert_close(m1.cpu(), m1_ref, atol=1.0e-4, rtol=1.0e-4)
                iter_ = cc.iter.item()
                v_hat_t = m2_ref / (1 - beta2**iter_)
                v_hat_t = v_hat_t if not rowwise else v_hat_t.view(v_hat_t.numel(), 1)
                m_hat_t = m1_ref / (1 - beta1**iter_)
                rtw = (m_hat_t / (torch.sqrt(v_hat_t) + eps)) + weight_decay * bs[
                    t
                ].weight.cpu()
                true_ratio = torch.linalg.norm(bs[t].weight, dim=1, ord=2).view(
                    m1.shape[0], 1
                ).cpu() / torch.linalg.norm(rtw, dim=1, ord=2).view(m1.shape[0], 1)
                weights_new = split_weights[t]
                weights_ref = bs[t].weight.cpu() - lr * true_ratio * rtw
                torch.testing.assert_close(
                    weights_new.index_select(dim=0, index=xs[t].view(-1)).cpu(),
                    weights_ref.index_select(dim=0, index=xs[t].view(-1).cpu()),
                    atol=1.0e-3,
                    rtol=1.0e-3,
                )
                if get_optimizer_states is not None:
                    optimizer_states_dict = get_optimizer_states[t]
                    assert set(optimizer_states_dict.keys()) == {
                        "exp_avg",
                        "exp_avg_sq",
                    }

        if optimizer == OptimType.LARS_SGD:
            for t in range(T):
                (m1,) = split_optimizer_states[t]
                weight_norm = (
                    torch.linalg.norm(bs[t].weight, dim=1, ord=2)
                    .view(m1.shape[0], 1)
                    .cpu()
                )
                dense_cpu_grad = bs[t].weight.grad.cpu().to_dense()
                grad_norm = torch.linalg.norm(dense_cpu_grad, dim=1, ord=2).view(
                    m1.shape[0], 1
                )
                adjusted_lr = (
                    lr * eta * weight_norm / (grad_norm + weight_decay * weight_norm)
                )
                m1_ref = adjusted_lr * (
                    dense_cpu_grad + weight_decay * bs[t].weight.cpu()
                )

                torch.testing.assert_close(
                    m1.index_select(dim=0, index=xs[t].view(-1)).cpu(),
                    m1_ref.index_select(dim=0, index=xs[t].view(-1).cpu()),
                    atol=1.0e-4,
                    rtol=1.0e-4,
                )
                weights_new = split_weights[t]
                weights_ref = bs[t].weight.cpu() - m1_ref
                torch.testing.assert_close(
                    weights_new.index_select(dim=0, index=xs[t].view(-1)).cpu(),
                    weights_ref.index_select(dim=0, index=xs[t].view(-1).cpu()),
                    atol=1.0e-4,
                    rtol=1.0e-4,
                )

    def _get_grad_from_counter_adagrad(
        self,
        dense_cpu_grad: torch.Tensor,
        weights: torch.Tensor,
        regularization: CounterBasedRegularizationDefinition | CowClipDefinition,
        row_counter: torch.Tensor,
        prev_iter: torch.Tensor,
        iter_: int,
        weight_decay: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row_counter = row_counter.view(row_counter.numel(), 1)
        prev_iter = prev_iter.view(prev_iter.numel(), 1)
        freq = torch.ones_like(row_counter)
        counter_weight_decay_mode = regularization.counter_weight_decay_mode
        counter_halflife = regularization.counter_halflife
        l2_wd = 1.0 if counter_weight_decay_mode == CounterWeightDecayMode.L2 else 0.0

        if counter_halflife > 0:
            freq = torch.where(
                row_counter > 0,
                torch.tensor([counter_halflife]) / row_counter,
                torch.tensor([1.0]),
            )

        dense_cpu_grad += l2_wd * weight_decay * weights
        return dense_cpu_grad, row_counter, freq

    def _get_wts_from_counter_adagrad_using_counter(  # noqa C901
        self,
        dense_cpu_grad: torch.Tensor,
        weights: torch.Tensor,
        denom: torch.Tensor,
        counter_based_regularization: CounterBasedRegularizationDefinition,
        row_counter: torch.Tensor,
        freq: torch.Tensor,
        max_counter: float,
        iter_: int,
        eps: float,
        learning_rate: float,
        weight_decay: float,
        prev_iter: torch.Tensor,
    ) -> torch.Tensor:
        counter_weight_decay_mode = (
            counter_based_regularization.counter_weight_decay_mode
        )
        counter_halflife = counter_based_regularization.counter_halflife
        tail_id_threshold_val = counter_based_regularization.tail_id_threshold.val
        if counter_based_regularization.tail_id_threshold.is_ratio:
            tail_id_threshold_val = math.floor(tail_id_threshold_val * max_counter)
        learning_rate_mode = counter_based_regularization.learning_rate_mode
        adjustment_iter = counter_based_regularization.adjustment_iter
        adjustment_ub = counter_based_regularization.adjustment_ub

        multiplier = torch.tensor([learning_rate]) / denom
        adjusted_multiplier = multiplier
        exp_reg_correction = torch.ones_like(row_counter)

        if counter_halflife > 0:
            if adjustment_iter <= 0 or (
                adjustment_iter > 0 and iter_ > adjustment_iter
            ):
                if learning_rate_mode == LearningRateMode.TAIL_ID_LR_INCREASE:
                    adjusted_multiplier = torch.where(
                        row_counter > tail_id_threshold_val,
                        multiplier
                        * torch.maximum(
                            torch.minimum(
                                torch.pow(
                                    torch.tensor([max_counter]) / (row_counter + 1.0),
                                    adjustment_ub,
                                ),
                                torch.Tensor([10.0]),
                            ),
                            torch.Tensor([1.0]),
                        ),
                        multiplier,
                    )
                elif learning_rate_mode == LearningRateMode.TAIL_ID_LR_DECREASE:
                    adjusted_multiplier = torch.where(
                        row_counter > tail_id_threshold_val,
                        multiplier
                        * torch.minimum(
                            torch.maximum(
                                torch.pow(
                                    (row_counter + 1.0) / max_counter,
                                    adjustment_ub,
                                ),
                                torch.Tensor([0.1]),
                            ),
                            torch.Tensor([1.0]),
                        ),
                        multiplier,
                    )
                elif learning_rate_mode == LearningRateMode.COUNTER_SGD:
                    adjusted_multiplier = torch.where(
                        row_counter > tail_id_threshold_val,
                        torch.Tensor([learning_rate])
                        / (torch.sqrt(adjustment_ub * row_counter) + eps),
                        multiplier,
                    )

                if counter_weight_decay_mode == CounterWeightDecayMode.DECOUPLE:
                    exp_reg_correction = 1.0 - freq * weight_decay * learning_rate
                elif counter_weight_decay_mode == CounterWeightDecayMode.L2:
                    exp_reg_correction = 1.0 - freq * weight_decay * multiplier
        else:
            if adjustment_iter <= 0 or (
                adjustment_iter > 0 and iter_ > adjustment_iter
            ):
                if counter_weight_decay_mode == CounterWeightDecayMode.ADAGRADW:
                    if counter_halflife == -1:
                        adjusted_multiplier = torch.where(
                            row_counter > 0,
                            multiplier * torch.sqrt(row_counter),
                            torch.Tensor([0.0]),
                        )
                    elif counter_halflife == -2:
                        adjusted_multiplier = torch.where(
                            row_counter > 0,
                            torch.minimum(
                                torch.tensor([learning_rate]) * row_counter,
                                torch.tensor([adjustment_ub]),
                            )
                            / denom,
                            torch.tensor([0.0]),
                        )
                    exp_reg_correction = torch.where(
                        row_counter > 0,
                        1.0 - weight_decay * learning_rate,
                        torch.Tensor([1.0]),
                    )
                    # The kernel applies a `lazy_multiplier` that compensates for
                    # the weight-decay steps skipped since the row was last seen
                    # (`prev_iter`), scaling both the adjusted multiplier and the
                    # weight-decay correction by `(1 - wd * lr) ** (delta - 1)`.
                    prev_iter = prev_iter.view(prev_iter.numel(), 1)
                    base = 1.0 - weight_decay * learning_rate
                    lazy_delta = torch.where(
                        prev_iter == 0,
                        torch.tensor([1.0]),
                        iter_ - prev_iter,
                    )
                    lazy_multiplier = torch.pow(
                        torch.tensor([base]),
                        torch.minimum(
                            lazy_delta,
                            torch.tensor([float(iter_ - adjustment_iter)]),
                        )
                        - 1.0,
                    )
                    adjusted_multiplier = adjusted_multiplier * lazy_multiplier
                    exp_reg_correction = exp_reg_correction * lazy_multiplier

        if (
            learning_rate_mode == LearningRateMode.PER_ROW_WARMUP
            and counter_based_regularization.warmup_steps > 0
        ):
            warmup_scale = counter_based_regularization.warmup_start_value + (
                1.0 - counter_based_regularization.warmup_start_value
            ) * torch.minimum(
                torch.ones_like(row_counter),
                row_counter / counter_based_regularization.warmup_steps,
            )
            adjusted_multiplier = adjusted_multiplier * warmup_scale

        weights = exp_reg_correction * weights - adjusted_multiplier * dense_cpu_grad
        return weights

    def _get_wts_from_counter_adagrad_using_cowclip(
        self,
        dense_cpu_grad: torch.Tensor,
        weights: torch.Tensor,
        denom: torch.Tensor,
        regularization: CowClipDefinition,
        row_counter: torch.Tensor,
        learning_rate: float,
        weight_decay: float,
    ) -> torch.Tensor:
        counter_weight_decay_mode = regularization.counter_weight_decay_mode
        weight_norm_coefficient = regularization.weight_norm_coefficient
        lower_bound = regularization.lower_bound

        multiplier = torch.tensor([learning_rate]) / denom
        exp_reg_correction = 1.0

        weight_norm = weights.norm(dim=-1, keepdim=True) * weight_norm_coefficient
        clip_ratio = (
            row_counter
            * torch.maximum(weight_norm, torch.Tensor([lower_bound]))
            / dense_cpu_grad.norm(dim=-1, keepdim=True)
        )
        adjusted_multiplier = (
            torch.minimum(clip_ratio, torch.Tensor([1.0])) * multiplier
        )

        if counter_weight_decay_mode == CounterWeightDecayMode.DECOUPLE:
            exp_reg_correction = 1.0 - weight_decay * learning_rate

        weights = exp_reg_correction * weights - adjusted_multiplier * dense_cpu_grad
        return weights

    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=0, max_value=20),
        weighted=st.booleans(),
        mixed=st.booleans(),
        mixed_B=st.booleans(),
        optimizer=st.sampled_from(
            [
                OptimType.ADAM,
                OptimType.PARTIAL_ROWWISE_ADAM,
            ]
        ),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        use_cpu=use_cpu_strategy(),
        uvm_non_rowwise_momentum=st.booleans(),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    @unittest.skipIf(*gpu_unavailable)
    def test_backward_optimizers_adam(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        mixed_B: bool,
        optimizer: OptimType,
        long_segments: bool,
        pooling_mode: PoolingMode,
        use_cpu: bool,
        uvm_non_rowwise_momentum: bool,
    ) -> None:
        # VBE is not supported for PoolingMode.NONE
        if pooling_mode == PoolingMode.NONE or optimizer != OptimType.ADAM:
            mixed_B = False
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            mixed_B,  # mixed_B
            optimizer,
            long_segments,
            pooling_mode,
            use_cpu,
            uvm_non_rowwise_momentum=uvm_non_rowwise_momentum,
        )

    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=0, max_value=20),
        weighted=st.booleans(),
        mixed=st.booleans(),
        mixed_B=st.booleans(),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        uvm_non_rowwise_momentum=st.booleans(),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    @unittest.skipIf(*gpu_unavailable)
    def test_backward_optimizers_adam_rowwise_bias_correction(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        mixed_B: bool,
        long_segments: bool,
        pooling_mode: PoolingMode,
        uvm_non_rowwise_momentum: bool,
    ) -> None:
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            mixed_B,
            OptimType.ADAM,
            long_segments,
            pooling_mode,
            False,  # use_cpu
            uvm_non_rowwise_momentum=uvm_non_rowwise_momentum,
            use_rowwise_bias_correction=True,
        )

    @unittest.skipIf(*gpu_unavailable)
    def test_set_optimizer_step_after_training(self) -> None:
        indices = to_device(torch.tensor([0, 1, 2]), use_cpu=False)
        offsets = to_device(torch.tensor([0, 3]), use_cpu=False)

        def train_step(tbe: SplitTableBatchedEmbeddingBagsCodegen) -> None:
            output = tbe(indices, offsets)
            output.backward(torch.ones_like(output))

        tbes: list[SplitTableBatchedEmbeddingBagsCodegen] = []
        for _ in range(2):
            tbe = SplitTableBatchedEmbeddingBagsCodegen(
                embedding_specs=[(4, 8, EmbeddingLocation.DEVICE, ComputeDevice.CUDA)],
                optimizer=OptimType.ADAM,
                learning_rate=0.1,
            )
            tbe.split_embedding_weights()[0].fill_(1.0)
            train_step(tbe)
            tbes.append(tbe)
        actual, expected = tbes

        # A constant gradient makes Adam's update depend only on the bias
        # correction, which a stale step changes.
        actual.set_optimizer_step(10)
        expected.iter.fill_(10)
        expected.iter_cpu.fill_(10)
        train_step(actual)
        train_step(expected)

        torch.testing.assert_close(
            actual.split_embedding_weights()[0], expected.split_embedding_weights()[0]
        )

    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=0, max_value=20),
        weighted=st.booleans(),
        mixed=st.booleans(),
        optimizer=st.sampled_from(
            [
                OptimType.PARTIAL_ROWWISE_ADAM,
            ]
        ),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        use_cpu=use_cpu_strategy(),
        uvm_non_rowwise_momentum=st.booleans(),
        optimizer_state_dtypes=st.sampled_from(
            [
                {"momentum1": SparseType.BF16},
                {"momentum2": SparseType.BF16},
                {"momentum1": SparseType.BF16, "momentum2": SparseType.BF16},
            ]
        ),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    @unittest.skipIf(*gpu_unavailable)
    def test_backward_optimizers_partial_rowwise_adam_bf16_momentum(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        optimizer: OptimType,
        long_segments: bool,
        pooling_mode: PoolingMode,
        use_cpu: bool,
        uvm_non_rowwise_momentum: bool,
        optimizer_state_dtypes: dict[str, SparseType],
    ) -> None:
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            False,  # mixed_B
            optimizer,
            long_segments,
            pooling_mode,
            use_cpu,
            uvm_non_rowwise_momentum=uvm_non_rowwise_momentum,
            optimizer_state_dtypes=optimizer_state_dtypes,
        )

    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=2, max_value=20),
        weighted=st.booleans(),
        mixed=st.booleans(),
        mixed_B=st.booleans(),
        optimizer=st.sampled_from(
            [
                OptimType.EXACT_ADAGRAD,
                OptimType.EXACT_ROWWISE_ADAGRAD,
            ]
        ),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        use_cpu=use_cpu_strategy(),
        weight_decay_mode=st.sampled_from(
            [
                WeightDecayMode.NONE,
                WeightDecayMode.L2,
                WeightDecayMode.DECOUPLE,
                WeightDecayMode.COUNTER,
                WeightDecayMode.COWCLIP,
            ]
        ),
        counter_weight_decay_mode=st.sampled_from(
            [
                CounterWeightDecayMode.NONE,
                CounterWeightDecayMode.L2,
                CounterWeightDecayMode.DECOUPLE,
                CounterWeightDecayMode.ADAGRADW,
            ]
        ),
        counter_halflife=st.sampled_from([-1, -2]),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_backward_optimizers_adagrad(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        mixed_B: bool,
        optimizer: OptimType,
        long_segments: bool,
        pooling_mode: PoolingMode,
        use_cpu: bool,
        weight_decay_mode: WeightDecayMode,
        counter_weight_decay_mode: CounterWeightDecayMode,
        counter_halflife: int,
    ) -> None:
        if (
            pooling_mode == PoolingMode.NONE
            or optimizer != OptimType.EXACT_ROWWISE_ADAGRAD
        ):
            mixed_B = False
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            mixed_B,
            optimizer,
            long_segments,
            pooling_mode,
            use_cpu,
            weight_decay_mode,
            counter_weight_decay_mode=counter_weight_decay_mode,
            counter_halflife=counter_halflife,
        )

    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=2, max_value=20),
        weighted=st.booleans(),
        mixed=st.booleans(),
        mixed_B=st.booleans(),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        weight_decay_mode=st.sampled_from(
            [
                WeightDecayMode.COUNTER,
                WeightDecayMode.COWCLIP,
            ]
        ),
        counter_weight_decay_mode=st.sampled_from(
            [
                CounterWeightDecayMode.NONE,
                CounterWeightDecayMode.L2,
                CounterWeightDecayMode.DECOUPLE,
                CounterWeightDecayMode.ADAGRADW,
            ]
        ),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_backward_optimizers_adagrad_with_counter_cpu(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        mixed_B: bool,
        long_segments: bool,
        pooling_mode: PoolingMode,
        weight_decay_mode: WeightDecayMode,
        counter_weight_decay_mode: CounterWeightDecayMode,
    ) -> None:
        if pooling_mode == PoolingMode.NONE:
            mixed_B = False
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            mixed_B,
            OptimType.EXACT_ROWWISE_ADAGRAD,
            long_segments,
            pooling_mode,
            True,  # use_cpu
            weight_decay_mode,
            counter_weight_decay_mode=counter_weight_decay_mode,
        )

    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=2, max_value=20),
        weighted=st.booleans(),
        mixed=st.booleans(),
        mixed_B=st.booleans(),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        use_cpu=use_cpu_strategy(),
        counter_weight_decay_mode=st.sampled_from(
            [
                CounterWeightDecayMode.NONE,
                CounterWeightDecayMode.ADAGRADW,
            ]
        ),
        counter_halflife=st.sampled_from([-1, -2]),
        warmup_steps=st.integers(min_value=0, max_value=100),
        warmup_start_value=st.floats(min_value=0.0, max_value=1.0),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_backward_optimizers_adagrad_with_counter_per_row_warmup(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        mixed_B: bool,
        long_segments: bool,
        pooling_mode: PoolingMode,
        use_cpu: bool,
        counter_weight_decay_mode: CounterWeightDecayMode,
        counter_halflife: int,
        warmup_steps: int,
        warmup_start_value: float,
    ) -> None:
        # Skip the combinations that execute_backward_optimizers_ returns early
        # on, so that every example checks the warmup.
        assume(
            not use_cpu or (T * B * L * D <= 2048 and pooling_mode != PoolingMode.NONE)
        )
        if pooling_mode != PoolingMode.SUM:
            weighted = False
        if pooling_mode == PoolingMode.NONE:
            mixed = False
        if use_cpu or pooling_mode == PoolingMode.NONE:
            mixed_B = False
        # PER_ROW_WARMUP rejects ADAGRADW at counter_halflife=-2.
        if counter_weight_decay_mode == CounterWeightDecayMode.ADAGRADW:
            counter_halflife = -1
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            mixed_B,
            OptimType.EXACT_ROWWISE_ADAGRAD,
            long_segments,
            pooling_mode,
            use_cpu,
            WeightDecayMode.COUNTER,
            counter_weight_decay_mode=counter_weight_decay_mode,
            counter_halflife=counter_halflife,
            per_row_warmup=True,
            warmup_steps=warmup_steps,
            warmup_start_value=warmup_start_value,
        )

    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.sampled_from([16, 32, 40, 48, 64]),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=2, max_value=20),
        weighted=st.booleans(),
        mixed=st.just(False),
        mixed_B=st.just(False),
        optimizer=st.sampled_from(
            [
                OptimType.EXACT_ROWWISE_ADAGRAD,
            ]
        ),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
            ]
        ),
        use_cpu=st.just(False),
        weight_decay_mode=st.sampled_from(
            [
                WeightDecayMode.NONE,
                WeightDecayMode.L2,
                WeightDecayMode.DECOUPLE,
            ]
        ),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    @unittest.skipIf(*gpu_unavailable)
    @skipIfNotRocm("Test only evaluates ROCm optimized kernels")
    def test_new_bwd_kernel(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        mixed_B: bool,
        optimizer: OptimType,
        long_segments: bool,
        pooling_mode: PoolingMode,
        use_cpu: bool,
        weight_decay_mode: WeightDecayMode,
    ) -> None:
        if (
            pooling_mode == PoolingMode.NONE
            or optimizer != OptimType.EXACT_ROWWISE_ADAGRAD
        ):
            mixed_B = False
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            mixed_B,
            optimizer,
            long_segments,
            pooling_mode,
            use_cpu,
            weight_decay_mode,
        )

    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=2, max_value=20),
        weighted=st.booleans(),
        mixed=st.booleans(),
        mixed_B=st.booleans(),
        optimizer=st.just(OptimType.ENSEMBLE_ROWWISE_ADAGRAD),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        use_cpu=use_cpu_strategy(),
        uvm_non_rowwise_momentum=st.booleans(),
        optimizer_state_dtypes=st.sampled_from(
            [
                None,
                {"momentum1": SparseType.BF16},
                {"momentum2": SparseType.BF16},
                {"momentum1": SparseType.BF16, "momentum2": SparseType.BF16},
            ]
        ),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    @unittest.skipIf(*gpu_unavailable)
    def test_backward_optimizers_ensemble_rowwise_adagrad(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        mixed_B: bool,
        optimizer: OptimType,
        long_segments: bool,
        pooling_mode: PoolingMode,
        use_cpu: bool,
        uvm_non_rowwise_momentum: bool,
        optimizer_state_dtypes: dict[str, SparseType],
    ) -> None:
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            mixed_B,
            optimizer,
            long_segments,
            pooling_mode,
            use_cpu,
            uvm_non_rowwise_momentum=uvm_non_rowwise_momentum,
            optimizer_state_dtypes=optimizer_state_dtypes,
        )

    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=2, max_value=20),
        weighted=st.booleans(),
        mixed=st.booleans(),
        mixed_B=st.booleans(),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        use_cpu=use_cpu_strategy(),
        uvm_non_rowwise_momentum=st.booleans(),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    @unittest.skipIf(*gpu_unavailable)
    def test_backward_optimizers_emainplace_rowwise_adagrad(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        mixed_B: bool,
        long_segments: bool,
        pooling_mode: PoolingMode,
        use_cpu: bool,
        uvm_non_rowwise_momentum: bool,
    ) -> None:
        self.execute_backward_optimizers_(
            T,
            D * 2,  # dimension is required to be even
            B,
            log_E,
            L,
            weighted,
            mixed,
            mixed_B,
            optimizer=OptimType.EMAINPLACE_ROWWISE_ADAGRAD,
            long_segments=long_segments,
            pooling_mode=pooling_mode,
            use_cpu=use_cpu,
            uvm_non_rowwise_momentum=uvm_non_rowwise_momentum,
        )

    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=2, max_value=20),
        weighted=st.booleans(),
        mixed=st.booleans(),
        mixed_B=st.booleans(),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        use_cpu=use_cpu_strategy(),
        use_falr=st.booleans(),
        falr_ref_gap=st.floats(min_value=0.05, max_value=2.0),
        falr_floor=st.floats(min_value=0.0, max_value=1.0),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_backward_optimizers_rowwise_rmsprop_ar(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        mixed_B: bool,
        long_segments: bool,
        pooling_mode: PoolingMode,
        use_cpu: bool,
        use_falr: bool,
        falr_ref_gap: float,
        falr_floor: float,
    ) -> None:
        # Exercises ROWWISE_RMSPROP_AR (Adaptive Regularization) across
        # variable T/D/B/E/L, mixed dims, weighted/unweighted, VBE (mixed_B,
        # GPU-only) and all pooling modes, reusing the shared reference harness.
        # With `use_falr`, a ref_gap below 1 exercises the falr scale and one
        # above 1 the clamp to full lr.
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            mixed_B,
            OptimType.ROWWISE_RMSPROP_AR,
            long_segments,
            pooling_mode,
            use_cpu,
            use_falr=use_falr,
            falr_ref_gap=falr_ref_gap,
            falr_floor=falr_floor,
        )

    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=0, max_value=20),
        weighted=st.booleans(),
        mixed=st.booleans(),
        optimizer=st.sampled_from(
            [
                OptimType.LAMB,
                OptimType.PARTIAL_ROWWISE_LAMB,
            ]
        ),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        use_cpu=use_cpu_strategy(),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    @unittest.skipIf(*gpu_unavailable)
    def test_backward_optimizers_lamb(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        optimizer: OptimType,
        long_segments: bool,
        pooling_mode: PoolingMode,
        use_cpu: bool,
    ) -> None:
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            False,  # mixed_B
            optimizer,
            long_segments,
            pooling_mode,
            use_cpu,
        )

    @given(
        T=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=2, max_value=256),
        B=st.integers(min_value=1, max_value=128),
        log_E=st.integers(min_value=3, max_value=5),
        L=st.integers(min_value=0, max_value=20),
        weighted=st.booleans(),
        mixed=st.booleans(),
        optimizer=st.just(OptimType.LARS_SGD),
        long_segments=st.booleans(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        use_cpu=use_cpu_strategy(),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    @unittest.skipIf(*gpu_unavailable)
    def test_backward_optimizers_lars(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        mixed: bool,
        optimizer: OptimType,
        long_segments: bool,
        pooling_mode: PoolingMode,
        use_cpu: bool,
    ) -> None:
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            mixed,
            False,  # mixed_B
            optimizer,
            long_segments,
            pooling_mode,
            use_cpu,
        )

    @given(
        T=st.integers(min_value=1, max_value=3),
        D=st.sampled_from([2, 4, 128, 256]),
        B=st.integers(min_value=1, max_value=10),
        L=st.sampled_from([1, 20, 50]),
        optimizer=st.sampled_from(
            [
                OptimType.LAMB,
                OptimType.ADAM,
                OptimType.EXACT_ADAGRAD,
                OptimType.LARS_SGD,
                OptimType.PARTIAL_ROWWISE_ADAM,
                OptimType.PARTIAL_ROWWISE_LAMB,
            ]
        ),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        weighted=st.booleans(),
        mixed=st.booleans(),
        long_segments=st.booleans(),
        use_cpu=use_cpu_strategy(),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_backward_optimizers_v1(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        L: int,
        optimizer: OptimType,
        pooling_mode: PoolingMode,
        weighted: bool,
        mixed: bool,
        long_segments: bool,
        use_cpu: bool,
    ) -> None:
        """
        This test verifies non-VBE pipeline in TBE API V1 for
            OptimType.LAMB,
            OptimType.ADAM,
            OptimType.EXACT_ADAGRAD,
            OptimType.LARS_SGD,
            OptimType.PARTIAL_ROWWISE_ADAM,
            OptimType.PARTIAL_ROWWISE_LAMB.
        """
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            3,  # log_E
            L,
            weighted,
            mixed,
            False,  # mixed_B
            optimizer,
            long_segments,
            pooling_mode,
            use_cpu,
            use_api_v1=True,
        )

    @given(
        T=st.integers(min_value=1, max_value=3),
        D=st.sampled_from([2, 4, 128, 256]),
        B=st.integers(min_value=1, max_value=10),
        L=st.sampled_from([1, 20, 50]),
        optimizer=st.sampled_from(
            [
                OptimType.ADAM,
            ]
        ),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        weighted=st.booleans(),
        mixed=st.booleans(),
        long_segments=st.booleans(),
        use_cpu=use_cpu_strategy(),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_backward_optimizers_v1_vbe(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        L: int,
        weighted: bool,
        mixed: bool,
        optimizer: OptimType,
        pooling_mode: PoolingMode,
        long_segments: bool,
        use_cpu: bool,
    ) -> None:
        """
        This test verifies that VBE pipeline in TBE API V1 for optimizers
            OptimType.ADAM.
        Note that optimziers below do not have VBE support.
            OptimType.LAMB,
            OptimType.EXACT_ADAGRAD,
            OptimType.LARS_SGD,
            OptimType.PARTIAL_ROWWISE_ADAM,
            OptimType.PARTIAL_ROWWISE_LAMB.
        """
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            3,  # log_E
            L,
            weighted,
            mixed,
            True,  # mixed_B
            optimizer,
            long_segments,
            pooling_mode,
            use_cpu,
            use_api_v1=True,
        )

    @given(
        T=st.integers(min_value=1, max_value=3),
        D=st.sampled_from([2, 4, 128, 256]),
        B=st.integers(min_value=1, max_value=10),
        L=st.sampled_from([1, 20, 50]),
        weighted=st.booleans(),
        mixed=st.booleans(),
        mixed_B=st.booleans(),
        long_segments=st.booleans(),
        use_cpu=use_cpu_strategy(),
        pooling_mode=st.sampled_from(
            [
                PoolingMode.SUM,
                PoolingMode.MEAN,
                PoolingMode.NONE,
            ]
        ),
        weight_decay_mode=st.sampled_from(
            [
                WeightDecayMode.NONE,
                WeightDecayMode.L2,
                WeightDecayMode.DECOUPLE,
                WeightDecayMode.COUNTER,
                WeightDecayMode.COWCLIP,
            ]
        ),
        counter_weight_decay_mode=st.sampled_from(
            [
                CounterWeightDecayMode.NONE,
                CounterWeightDecayMode.L2,
                CounterWeightDecayMode.DECOUPLE,
                CounterWeightDecayMode.ADAGRADW,
            ]
        ),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    @unittest.skipIf(*gpu_unavailable)
    @unittest.skipIf(*running_in_oss)
    def test_backward_optimizers_v1_rowwise_adagrad(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        L: int,
        weighted: bool,
        mixed: bool,
        mixed_B: bool,
        long_segments: bool,
        use_cpu: bool,
        pooling_mode: PoolingMode,
        weight_decay_mode: WeightDecayMode,
        counter_weight_decay_mode: CounterWeightDecayMode,
    ) -> None:
        """
        This test verifies that VBE pipeline in TBE API V1 for optimizers other than rowwise adagrad and rowwise adagrad with counter.
        """
        self.execute_backward_optimizers_(
            T,
            D,
            B,
            3,  # log_E
            L,
            weighted,
            mixed,
            mixed_B,
            OptimType.EXACT_ROWWISE_ADAGRAD,
            long_segments,
            pooling_mode,
            use_cpu,
            weight_decay_mode,
            counter_weight_decay_mode=counter_weight_decay_mode,
            use_api_v1=True,
        )

    @unittest.skipIf(*running_in_oss)
    def test_v1_cpu_rowwise_adagrad_weight_decay(self) -> None:
        lr, eps, decay = 0.1, 0.1, 0.25
        cases = (
            (WeightDecayMode.L2, 1 + decay, 0.0),
            (WeightDecayMode.DECOUPLE, 1.0, decay),
        )
        indices = torch.tensor([0], device="cpu")
        offsets = torch.tensor([0, 1], device="cpu")
        for mode, grad, decoupled_decay in cases:
            with self.subTest(weight_decay_mode=mode):
                tbe = SplitTableBatchedEmbeddingBagsCodegen(
                    embedding_specs=[(2, 4, EmbeddingLocation.HOST, ComputeDevice.CPU)],
                    optimizer=OptimType.EXACT_ROWWISE_ADAGRAD,
                    learning_rate=lr,
                    eps=eps,
                    weight_decay_mode=mode,
                    weight_decay=decay,
                )
                weights = tbe.split_embedding_weights()[0]
                with torch.no_grad():
                    weights.fill_(1.0)
                v1_lookup(tbe, indices, offsets, use_cpu=True).sum().backward()

                expected_weight = 1 - lr * (grad / (grad + eps) + decoupled_decay)
                torch.testing.assert_close(
                    weights[0], torch.full_like(weights[0], expected_weight)
                )
                torch.testing.assert_close(weights[1], torch.ones_like(weights[1]))
                momentum = tbe.split_optimizer_states()[0][0]
                torch.testing.assert_close(momentum, momentum.new_tensor([grad**2, 0]))


class RowwiseRMSpropARTest(unittest.TestCase):
    """
    Numerical tests for ROWWISE_RMSPROP_AR — verify the decay multiplier
    max(min_shrinkage, 1 − lr·ar_alpha·I), soft-reset semantics, and the
    bounded EMA accumulator.

    Tests pair lr=1.0 with a zero-grad backward so the post-step weight
    reflects only the decay multiplier (mult·grad = 0).
    """

    def _build_tbe(
        self,
        E: int,
        D: int,
        ar_alpha: float,
        use_cpu: bool = True,
        ema_beta: float = 0.99,
        min_shrinkage: float = 0.0,
        extra_optimizer_config: UserEnabledConfigDefinition | None = None,
        optimizer: OptimType = OptimType.ROWWISE_RMSPROP_AR,
        weights_precision: SparseType = SparseType.FP32,
    ) -> SplitTableBatchedEmbeddingBagsCodegen:
        """Build a single-table TBE with every weight set to 1.0.

        Args:
            E, D: Table rows and embedding dim.
            ar_alpha, ema_beta, min_shrinkage: ROWWISE_RMSPROP_AR knobs.
            use_cpu: CPU (HOST) or GPU. On GPU the location is DEVICE or
                MANAGED at random, as in `execute_backward_optimizers_`.
            extra_optimizer_config: Passed through, e.g. to enable falr.
            optimizer: Defaults to ROWWISE_RMSPROP_AR.
            weights_precision: Defaults to FP32.

        Uses lr=1 and SUM pooling, so after `_touch` the weight equals the
        decay multiplier and after `_step` it has moved by the step size.
        """
        compute_device = ComputeDevice.CPU if use_cpu else ComputeDevice.CUDA
        if use_cpu:
            location = EmbeddingLocation.HOST
        elif TEST_WITH_ROCM:
            location = EmbeddingLocation.DEVICE
        else:
            location = np.random.choice(
                [EmbeddingLocation.DEVICE, EmbeddingLocation.MANAGED]
            )
        tbe = SplitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[(E, D, location, compute_device)],
            optimizer=optimizer,
            learning_rate=1.0,  # non-zero so decay (= lr*ar_alpha*I) is active
            eps=1.0e-8,
            ar_alpha=ar_alpha,  # paper's adaptive coefficient (lr-scaled in kernel)
            ema_beta=ema_beta,
            min_shrinkage=min_shrinkage,
            extra_optimizer_config=extra_optimizer_config,
            weights_precision=weights_precision,
            pooling_mode=PoolingMode.SUM,
            output_dtype=SparseType.FP32,
        )
        # Initialize weights to 1.0 so we can read the decay multiplier
        # directly from the post-step weight value.
        with torch.no_grad():
            for w in tbe.split_embedding_weights():
                w.fill_(1.0)
        return tbe

    def _touch(
        self,
        tbe: SplitTableBatchedEmbeddingBagsCodegen,
        rows: list[int],
    ) -> None:
        """Run one step on `rows` with a zero gradient.

        The kernel still updates `prev_iter` and applies the decay, so with
        mult * grad = 0 each touched weight is scaled by exactly the decay
        multiplier.
        """
        device = tbe.split_embedding_weights()[0].device
        indices = torch.tensor(rows, dtype=torch.long, device=device)
        offsets = torch.arange(len(rows) + 1, dtype=torch.long, device=device)
        out = tbe(indices, offsets)
        (out * 0).sum().backward()

    def _step(
        self, tbe: SplitTableBatchedEmbeddingBagsCodegen, rows: list[int]
    ) -> None:
        """Run one step on `rows` with a unit gradient.

        With lr=1 and ar_alpha=0, each touched weight moves by its falr scale
        divided by sqrt(momentum1).
        """
        device = tbe.split_embedding_weights()[0].device
        indices = torch.tensor(rows, dtype=torch.long, device=device)
        offsets = torch.arange(len(rows) + 1, dtype=torch.long, device=device)
        tbe(indices, offsets).sum().backward()

    @given(
        log_E=st.integers(min_value=1, max_value=5),
        D=st.integers(min_value=1, max_value=32).map(lambda d: 4 * d),
        row=st.integers(min_value=0, max_value=31),
        gap1=st.integers(min_value=1, max_value=32),
        gap2=st.integers(min_value=1, max_value=32),
        falr_ref_gap=st.floats(min_value=0.5, max_value=32.0),
        falr_floor=st.floats(min_value=0.0, max_value=1.0),
        ema_beta=st.floats(min_value=0.0, max_value=0.99),
        rewind=st.booleans(),
        use_cpu=use_cpu_strategy(),
    )
    @settings(
        verbosity=VERBOSITY,
        max_examples=MAX_EXAMPLES_LONG_RUNNING,
        deadline=None,
    )
    def test_falr_scales_by_access_gap(
        self,
        log_E: int,
        D: int,
        row: int,
        gap1: int,
        gap2: int,
        falr_ref_gap: float,
        falr_floor: float,
        ema_beta: float,
        rewind: bool,
        use_cpu: bool,
    ) -> None:
        """FALR seeds from the first measured gap, then updates its gap EMA."""
        E = 2**log_E
        row, other = row % E, (row + 1) % E
        tbe = self._build_tbe(
            E=E,
            D=D,
            ar_alpha=0.0,
            use_cpu=use_cpu,
            ema_beta=ema_beta,
            extra_optimizer_config=UserEnabledConfigDefinition(
                use_falr=True, falr_ref_gap=falr_ref_gap, falr_floor=falr_floor
            ),
        )
        self._step(tbe, rows=[row])
        for _ in range(gap1 - 1):
            self._step(tbe, rows=[other])
        self._step(tbe, rows=[row])
        for _ in range(gap2 - 1):
            self._step(tbe, rows=[other])
        if rewind:
            with torch.no_grad():
                # Push prev_iter past iter, as a state transplant would.
                tbe.split_optimizer_states()[0][1][row] = 1.0e6

        before = tbe.split_embedding_weights()[0][row].clone()
        self._step(tbe, rows=[row])

        gap2_seen = 1.0 if rewind else float(gap2)
        expected_row_counter = ema_beta * gap1 + (1.0 - ema_beta) * gap2_seen
        scale = max(falr_floor, min(1.0, falr_ref_gap / expected_row_counter))
        # After three unit-grad touches the row's momentum1 is 1 - ema_beta**3;
        # the steps on `other` don't touch it.
        expected_step = scale / math.sqrt(1.0 - ema_beta**3)
        row_counter = float(tbe.split_optimizer_states()[0][2][row])
        delta = (tbe.split_embedding_weights()[0][row] - before).abs().mean().item()
        self.assertAlmostEqual(row_counter, expected_row_counter, delta=1e-3)
        self.assertAlmostEqual(delta, expected_step, delta=1e-3 * expected_step)

    @given(
        optimizer=st.sampled_from([OptimType.ROWWISE_RMSPROP_AR, OptimType.ADAM]),
        weights_precision=st.sampled_from([SparseType.FP16, SparseType.FP32]),
        use_cpu=use_cpu_strategy(),
    )
    @settings(
        verbosity=VERBOSITY, max_examples=MAX_EXAMPLES_LONG_RUNNING, deadline=None
    )
    def test_optional_row_counter_omitted_with_low_precision_weights(
        self, optimizer: OptimType, weights_precision: SparseType, use_cpu: bool
    ) -> None:
        """With the optional `row_counter` omitted (falr off for AR, no bias
        correction for Adam), the backward must not fail its dtype check when
        the weights are not FP32."""
        assume(not (use_cpu and optimizer == OptimType.ADAM))  # no CPU Adam
        tbe = self._build_tbe(
            E=16,
            D=8,
            ar_alpha=1e-3,
            use_cpu=use_cpu,
            optimizer=optimizer,
            weights_precision=weights_precision,
        )
        self._step(tbe, rows=[0, 1, 2])

        weights = tbe.split_embedding_weights()[0].float()
        self.assertTrue(torch.isfinite(weights).all())
        self.assertFalse(torch.equal(weights[:3], torch.ones_like(weights[:3])))

    def test_falr_rejects_invalid_config(self) -> None:
        """Invalid falr setups fail instead of training silently: bad values or
        a non-AR optimizer at construction, and falr on without `row_counter`
        in the invoker."""
        nan, inf = float("nan"), float("inf")
        for ref_gap, floor, ema_beta in [
            (0.0, 0.1, 0.0),
            (-1.0, 0.1, 0.0),
            (inf, 0.1, 0.0),
            (nan, 0.1, 0.0),
            (10.0, 1.5, 0.0),
            (10.0, -0.1, 0.0),
            (10.0, nan, 0.0),
            (10.0, 0.1, 1.0),
            (10.0, 0.1, 1.5),
            (10.0, 0.1, -0.1),
            (10.0, 0.1, nan),
        ]:
            with self.subTest(ref_gap=ref_gap, floor=floor, ema_beta=ema_beta):
                with self.assertRaises(ValueError):
                    self._build_tbe(
                        E=4,
                        D=4,
                        ar_alpha=0.0,
                        ema_beta=ema_beta,
                        extra_optimizer_config=UserEnabledConfigDefinition(
                            use_falr=True, falr_ref_gap=ref_gap, falr_floor=floor
                        ),
                    )

        with self.subTest("non-AR optimizer"):
            with self.assertRaises(ValueError):
                self._build_tbe(
                    E=4,
                    D=4,
                    ar_alpha=0.0,
                    optimizer=OptimType.EXACT_ROWWISE_ADAGRAD,
                    extra_optimizer_config=UserEnabledConfigDefinition(
                        use_falr=True, falr_ref_gap=100.0
                    ),
                )

        with self.subTest("falr_ref_gap > 0 without row_counter"):
            tbe = self._build_tbe(E=4, D=4, ar_alpha=0.0, ema_beta=0.0)
            tbe.optimizer_args = tbe.optimizer_args._replace(falr_ref_gap=10.0)
            with self.assertRaises(AssertionError):
                self._step(tbe, rows=[0])

    def test_decay_is_linear_clipped(self) -> None:
        """Verify the paper's linear-in-I dependence (not exponential)
        and the lr-scaling on lambda."""
        E, D = 8, 4
        ar_alpha = 0.1
        tbe = self._build_tbe(E=E, D=D, ar_alpha=ar_alpha, use_cpu=True)

        # Step 1: touch row 0. prev_iter[0] was 0 (first-touch sentinel) →
        # step_gap = 1 → lambda = lr*ar_alpha*1 = 0.1 → w = 0.9.
        self._touch(tbe, rows=[0])
        w0 = tbe.split_embedding_weights()[0][0].clone()
        torch.testing.assert_close(
            w0,
            torch.full((D,), 0.9),
            atol=1e-5,
            rtol=0,
            msg="First touch should apply one step of decay (step_gap=1)",
        )

        # Steps 2..6: touch row 7 only. Row 0's prev_iter stays at 1.
        for _ in range(5):
            self._touch(tbe, rows=[7])

        # Step 7: touch row 0 again. step=7, prev_iter[0]=1, so I = 6.
        # lambda = min(1, lr*ar_alpha*I) = min(1, 1.0*0.1*6) = 0.6 → w = 0.4 * 0.9 = 0.36
        self._touch(tbe, rows=[0])
        w0 = tbe.split_embedding_weights()[0][0].clone()
        torch.testing.assert_close(
            w0,
            torch.full((D,), 0.36),
            atol=1e-5,
            rtol=0,
            msg="After I=6 with lr=1, ar_alpha=0.1 expect (1-0.6)*0.9 = 0.36",
        )

    def test_decay_clips_to_zero_for_long_gap(self) -> None:
        """Soft-reset: at lr·ar_alpha·I >= 1 the row zeros out
        (paper §3.2, eq. 14 — MEDA limit). Requires min_shrinkage=0.0;
        the production default 0.1 floors the multiplier."""
        E, D = 4, 4  # D must be a multiple of 4 (FBGEMM vec4 alignment)
        ar_alpha = 0.05
        tbe = self._build_tbe(
            E=E, D=D, ar_alpha=ar_alpha, use_cpu=True, min_shrinkage=0.0
        )

        # Touch row 0 once to seed prev_iter (first touch: step_gap=1,
        # lambda=lr*ar_alpha*1=0.05, w=0.95).
        self._touch(tbe, rows=[0])

        # Touch row 1 for 25 steps. Now step=26, prev_iter[0]=1, I=25.
        # lr*ar_alpha*I = 1.0 * 0.05 * 25 = 1.25 → clipped to 1.0 → ema_beta = 0.
        for _ in range(25):
            self._touch(tbe, rows=[1])
        self._touch(tbe, rows=[0])

        w0 = tbe.split_embedding_weights()[0][0].clone()
        torch.testing.assert_close(
            w0,
            torch.zeros(D),
            atol=1e-6,
            rtol=0,
            msg="lr*ar_alpha*I > 1 must zero the row (linear-clipped, not exponential)",
        )

    def test_split_optimizer_states_shape(self) -> None:
        """Regression: split_optimizer_states must return rowwise-shaped (E,)
        tensors for momentum1 + prev_iter. A wrong rowwise=False classification
        breaks TorchRec EmbeddingFusedOptimizer init with shape mismatch."""
        E, D = 4, 4
        tbe = self._build_tbe(E=E, D=D, ar_alpha=1.0e-3, use_cpu=True)
        states = tbe.split_optimizer_states()
        # One table → one entry; each entry is [momentum1, prev_iter].
        self.assertEqual(len(states), 1)
        self.assertEqual(
            len(states[0]),
            2,
            msg="expected momentum1 + prev_iter",
        )
        for name, s in zip(("momentum1", "prev_iter"), states[0]):
            self.assertEqual(
                s.shape,
                torch.Size([E]),
                msg=f"{name} must be rowwise-shaped (E,), got {tuple(s.shape)}",
            )

    def test_no_decay_when_ar_alpha_zero(self) -> None:
        """ar_alpha=0 disables AR; weight stays unchanged across any gap."""
        E, D = 4, 4  # D must be a multiple of 4 (FBGEMM vec4 alignment)
        tbe = self._build_tbe(E=E, D=D, ar_alpha=0.0, use_cpu=True)

        # Touch row 0, then a long gap, then touch again.
        self._touch(tbe, rows=[0])
        for _ in range(100):
            self._touch(tbe, rows=[1])
        self._touch(tbe, rows=[0])

        w0 = tbe.split_embedding_weights()[0][0].clone()
        torch.testing.assert_close(
            w0,
            torch.ones(D),
            atol=1e-6,
            rtol=0,
            msg="ar_alpha=0 must leave weight unchanged regardless of gap",
        )

    def test_ema_accumulator_is_bounded(self) -> None:
        """momentum1 is an EMA of g², not a cumulative sum. Under constant
        unit grad it converges to ~1.0 instead of growing as N, so
        lr/(sqrt(v)+eps) stays bounded for hot rows."""
        E, D = 4, 4
        ema_beta = 0.5  # aggressive forgetting → fast convergence for the test
        tbe = self._build_tbe(
            E=E,
            D=D,
            ar_alpha=0.0,
            use_cpu=True,
            ema_beta=ema_beta,
        )

        indices = torch.tensor([0], dtype=torch.long)
        offsets = torch.tensor([0, 1], dtype=torch.long)

        # Touch row 0 with unit grad many times to let EMA converge.
        # With ema_beta=0.5 and g²=1: v converges to 1 within a few steps.
        for _ in range(20):
            with torch.no_grad():
                tbe.split_embedding_weights()[0][0].fill_(1.0)
            out = tbe(indices, offsets)
            out.sum().backward()

        # Inspect momentum1: should be ≈ 1.0 (bounded EMA), NOT 20 (sum).
        states = tbe.split_optimizer_states()
        momentum1 = states[0][0]
        self.assertLess(
            momentum1[0].item(),
            1.5,
            msg=(
                f"EMA momentum1 should converge near 1.0 (g²=1), got {momentum1[0].item()}. "
                "If accumulator were cumulative, it would be ≈ 20 after 20 touches."
            ),
        )
        self.assertGreater(
            momentum1[0].item(),
            0.5,
            msg=(
                f"EMA momentum1 should converge near 1.0 (g²=1), got {momentum1[0].item()}."
            ),
        )

        # The weight should be near 0 each iteration since multiplier ≈ 1
        # (lr * g / (sqrt(v) + eps) ≈ 1 * 1 / 1 = 1, so w = 1 − 1 = 0).
        # Plain Adagrad after 20 touches would have v=20, multiplier=1/sqrt(20)≈0.22,
        # so w would be 0.78. EMA keeps multiplier near 1.
        w0 = tbe.split_embedding_weights()[0][0].clone()
        torch.testing.assert_close(
            w0,
            torch.zeros(D),
            atol=0.1,
            rtol=0,
            msg=(
                "EMA accumulator should keep multiplier ≈ lr so weight reaches ≈ 0. "
                "Cumulative-sum accumulator would shrink multiplier by 1/sqrt(N)."
            ),
        )

    def test_min_shrinkage_floors_decay_multiplier(self) -> None:
        """min_shrinkage>0 floors the multiplier: at long gaps the row
        retains min_shrinkage * prior_weight instead of zeroing."""
        E, D = 4, 4  # D must be a multiple of 4 (FBGEMM vec4 alignment)
        ar_alpha = 0.05
        min_shrinkage = 0.05
        tbe = self._build_tbe(
            E=E, D=D, ar_alpha=ar_alpha, use_cpu=True, min_shrinkage=min_shrinkage
        )

        # Touch row 0 once. First touch: step_gap=1, lambda=0.05,
        # max(0.05, 0.95)=0.95 → w = 0.95.
        self._touch(tbe, rows=[0])

        # Touch row 1 for 25 steps so row 0's gap grows.
        for _ in range(25):
            self._touch(tbe, rows=[1])
        # Touch row 0 again. step=27, prev_iter[0]=1, I=26.
        # lambda = min(1, 1.0*0.05*26) = 1.0 → 1 − lambda = 0 →
        # clip to min_shrinkage=0.05 → w = 0.05 * 0.95 = 0.0475.
        self._touch(tbe, rows=[0])

        w0 = tbe.split_embedding_weights()[0][0].clone()
        torch.testing.assert_close(
            w0,
            torch.full((D,), 0.05 * 0.95),
            atol=1e-6,
            rtol=0,
            msg=(
                "min_shrinkage must floor the decay multiplier: at lr·α·I >= 1 "
                "the row should retain min_shrinkage * prior_weight, not zero out."
            ),
        )


if __name__ == "__main__":
    unittest.main()
