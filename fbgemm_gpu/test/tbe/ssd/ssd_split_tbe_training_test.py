# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
# pyre-ignore-all-errors[3,6,56]

import io
import itertools
import math
import os
import tempfile
import unittest
from datetime import timedelta
from typing import Any
from unittest.mock import patch

import hypothesis.strategies as st
import numpy as np
import torch
from fbgemm_gpu.split_embedding_configs import EmbOptimType as OptimType, SparseType
from fbgemm_gpu.tbe.config.embedding_config import BoundsCheckMode, PoolingMode
from fbgemm_gpu.tbe.ssd import SSDTableBatchedEmbeddingBags
from fbgemm_gpu.tbe.ssd.ssd_config import BackendType
from fbgemm_gpu.tbe.ssd.training import (
    _DEFAULT_INSERTED_ROWS_POOL_RESIZE_FACTOR,
    _INSERTED_ROWS_POOL_DEPTH_ENV_VAR,
    _inserted_rows_pool_depth_from_env,
    _INSERTED_ROWS_POOL_RESIZE_FACTOR_ENV_VAR,
    _inserted_rows_pool_resize_factor_from_env,
    _MAX_INSERTED_ROWS_POOL_RESIZE_FACTOR,
)
from fbgemm_gpu.tbe.ssd.utils.partially_materialized_tensor import (
    PartiallyMaterializedTensor,
)
from hypothesis import assume, example, given, note, settings, Verbosity

from .. import common  # noqa E402
from ..common import gpu_unavailable, running_in_oss
from .training_common import (
    default_strategies,
    FlushLocation,
    MAX_EXAMPLES,
    MAX_PIPELINE_EXAMPLES,
    PrefetchLocation,
    SSDSplitTableBatchedEmbeddingsTestCommon,
)

KV_WORLD_SIZE = 4
VIRTUAL_TABLE_ROWS = int(
    2**18
)  # relatively large for now given optimizer is still pre-allocated

# Settings of the pooled pass that every prefetch workflow test example runs
# after its default pass (rowwise Adagrad, managed pads, pool off). m1_dtype
# and m2_dtype only apply to the Adam family.
_POOL_STRATEGIES: dict[str, Any] = {
    "pool_depth": st.sampled_from([3, 4]),
    "resize_factor": st.sampled_from([1.0, 1.5]),
    "uvm_host_mapped": st.booleans(),
    "optimizer": st.sampled_from(
        [
            OptimType.EXACT_ROWWISE_ADAGRAD,
            OptimType.ADAM,
            OptimType.PARTIAL_ROWWISE_ADAM,
        ]
    ),
    "m1_dtype": st.sampled_from([SparseType.BF16, SparseType.FP32]),
    "m2_dtype": st.sampled_from([SparseType.BF16, SparseType.FP32]),
}

# The pooled-pad matrix tests enumerate cache_set_scale and mixed_B, so they
# draw the other default strategies. Every example builds a TBE for each of
# its 48 to 64 combinations, hence the small example count and tables of at
# most 10^4 rows.
_MATRIX_STRATEGIES: dict[str, Any] = {
    **{
        k: v
        for k, v in default_strategies.items()
        if k not in ("cache_set_scale", "mixed_B")
    },
    "log_E": st.integers(min_value=3, max_value=4),
}
_MAX_POOL_MATRIX_EXAMPLES = 2


@unittest.skipIf(*running_in_oss)
@unittest.skipIf(*gpu_unavailable)
class SSDSplitTableBatchedEmbeddingsTest(SSDSplitTableBatchedEmbeddingsTestCommon):
    def _runtime_pending_rows(
        self, tbe: SSDTableBatchedEmbeddingBags
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.assertEqual(len(tbe.ssd_prefetch_data), 1)
        self.assertEqual(len(tbe.ssd_scratch_pad_eviction_data), 1)
        self.assertFalse(tbe.ssd_location_update_data)
        current = tbe.current_iter_data
        assert current is not None
        pad, pending_ids, count, _ = tbe.ssd_scratch_pad_eviction_data[0]
        self.assertTrue(pad.is_contiguous())
        linear_ids = torch.ops.fbgemm.linearize_cache_indices(
            tbe.hash_size_cumsum,
            current.indices,
            current.offsets,
            current.B_offsets,
            current.max_B,
        )
        pointers = current.lxu_cache_ptrs
        self.assertEqual(pointers.numel(), linear_ids.numel())
        row_bytes = pad.stride(0) * pad.element_size()
        delta = pointers - pad.data_ptr()
        in_pad = (delta >= 0) & (delta < pad.size(0) * row_bytes)
        relative_addresses = delta[in_pad]
        self.assertFalse((relative_addresses.remainder(row_bytes) != 0).any())
        slots = relative_addresses.div(row_bytes, rounding_mode="floor").cpu()
        row_ids = linear_ids[in_pad].cpu().long()
        self.assertFalse((slots >= int(count[0])).any())
        self.assertFalse((row_ids < 0).any())
        # The kernel's final backward address and the queued row ID must agree.
        torch.testing.assert_close(pending_ids[slots].long(), row_ids)
        unique_slots = slots.unique()
        unique_ids = pending_ids[unique_slots].long()
        self.assertFalse(torch.isin(unique_ids, tbe.lxu_cache_state.cpu()).any())
        return unique_ids, pad.cpu()[unique_slots].contiguous()

    def _live_snapshot_boundary_probe(
        self,
        overlap: bool,
        cache_sets: int,
        *,
        copy_pending_updates: bool = False,
        l2_cache_size: int = 1,
        tables: int = 1,
        optimizer: OptimType = OptimType.EXACT_ROWWISE_ADAGRAD,
        prototype: bool = False,
    ) -> None:
        self.assertTrue(overlap or not copy_pending_updates)
        rows, batch_size, dim = 112, 96, 32
        rows_per_table, batch_per_table = rows // tables, batch_size // tables
        device = torch.accelerator.current_accelerator()
        self.assertIsNotNone(device)
        # Create indices and offsets directly on the device.
        current = torch.arange(batch_per_table, dtype=torch.long, device=device).repeat(
            tables
        )
        following = torch.arange(
            rows_per_table - 1,
            rows_per_table - batch_per_table - 1,
            -1,
            dtype=torch.long,
            device=device,
        ).repeat(tables)
        if tables > 1:
            # Shared local IDs across physical tables and duplicates in a batch.
            current[::batch_per_table] = 1
            following[::batch_per_table] = rows_per_table - 2
        table_offsets = (
            torch.arange(tables).repeat_interleave(batch_per_table) * rows_per_table
        )
        current_global = current.cpu() + table_offsets
        following_global = following.cpu() + table_offsets
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device=device)
        old = (2 + torch.arange(rows, dtype=torch.float32) / 16).view(-1, 1)
        old = old.expand(rows, dim).contiguous()
        updated = old.clone()
        updated[current_global.unique()] -= 0.25
        with tempfile.TemporaryDirectory() as storage:
            tbe = SSDTableBatchedEmbeddingBags(
                embedding_specs=[(rows_per_table, dim)] * tables,
                feature_table_map=list(range(tables)),
                ssd_storage_directory=storage,
                cache_sets=cache_sets,
                prefetch_pipeline=True,
                optimizer=optimizer,
                learning_rate=0.25,
                eps=1.0e-8,
                pooling_mode=PoolingMode.NONE,
                weights_precision=SparseType.FP32,
                stochastic_rounding=False,
                l2_cache_size=l2_cache_size,
            )
            if prototype:
                self.assertTrue(tbe._enable_experimental_live_snapshot())
            seed = torch.classes.fbgemm.KVTensorWrapper(
                [rows, dim], old.dtype, 0, is_plain_kv=True
            )
            seed.set_embedding_rocks_dp_wrapper(tbe.ssd_db)
            seed.set_range(0, 0, rows, old)
            tbe.ssd_db.flush()
            forward = torch.cuda.current_stream()
            prefetch = torch.cuda.Stream()

            def enqueue_prefetch(indices: torch.Tensor) -> None:
                with torch.cuda.stream(prefetch):
                    tbe.prefetch(indices, offsets, forward_stream=forward)

            enqueue_prefetch(current)
            if overlap:
                enqueue_prefetch(following)
            forward.wait_stream(prefetch)
            first_output = tbe(current, offsets)
            torch.testing.assert_close(first_output.cpu(), old[current_global])
            if prototype:
                with self.assertRaisesRegex(RuntimeError, "completed backward"):
                    tbe._experimental_flush_for_live_snapshot()
            first_output.sum().backward()
            forward.wait_stream(prefetch)
            forward.wait_stream(tbe.ssd_eviction_stream)
            forward.synchronize()
            self.assertEqual(len(tbe.ssd_prefetch_data), int(overlap))
            self.assertEqual(len(tbe.ssd_scratch_pad_eviction_data), int(overlap))
            self.assertFalse(tbe.ssd_location_update_data)

            expected = updated.clone()
            copied_rows = None
            if overlap:
                _, pending_ids, count, _ = tbe.ssd_scratch_pad_eviction_data[0]
                valid = pending_ids[: int(count[0])].long()
                # Test oracle only: the fixture knows exactly which rows got a gradient.
                oracle = valid[torch.isin(valid, current_global)].unique()
                if cache_sets == 1:
                    self.assertGreater(oracle.numel(), 0)
                    self.assertLess(oracle.numel(), current_global.unique().numel())
                else:
                    self.assertEqual(oracle.numel(), 0)
                if copy_pending_updates:
                    redirected, copied_rows = self._runtime_pending_rows(tbe)
                    torch.testing.assert_close(
                        redirected.sort().values, oracle.sort().values
                    )
                    torch.testing.assert_close(copied_rows, updated[redirected])
                    original_prefetch = tbe.ssd_prefetch_data[0]
                    original_evict = tbe.ssd_scratch_pad_eviction_data[0]
                    original_locks = tbe.lxu_cache_locking_counter.clone()
                else:
                    expected[oracle] = old[oracle]

            def capture_anchor_splits() -> Any:
                splits, _, _, _ = tbe.split_embedding_weights(no_snapshot=False)
                return splits

            def read_anchor_splits(splits: Any) -> torch.Tensor:
                return torch.cat(
                    [tensor.narrow(0, 0, rows_per_table) for tensor in splits]
                )

            if prototype:
                self.assertIsNone(tbe.ssd_db.get_active_checkpoint_uuid(tbe.step))
                if overlap:
                    old_anchor = capture_anchor_splits()
                    stale_expected = updated.clone()
                    stale_expected[oracle] = old[oracle]
                    torch.testing.assert_close(
                        read_anchor_splits(old_anchor), stale_expected
                    )
                    self.assertIsNotNone(copied_rows)
                    entry = tbe.ssd_scratch_pad_eviction_data[0]
                    tbe.ssd_scratch_pad_eviction_data[0] = (*entry[:3], not entry[3])
                    try:
                        with self.assertRaisesRegex(RuntimeError, "stale.*scratch pad"):
                            tbe._experimental_flush_for_live_snapshot()
                    finally:
                        tbe.ssd_scratch_pad_eviction_data[0] = entry
                    tbe.ssd_prefetch_data.append(tbe.ssd_prefetch_data[0])
                    try:
                        with self.assertRaisesRegex(
                            RuntimeError, "unverified.*lookahead"
                        ):
                            tbe._experimental_flush_for_live_snapshot()
                    finally:
                        tbe.ssd_prefetch_data.pop()
                    tbe.step += 1
                    try:
                        with self.assertRaisesRegex(RuntimeError, "stale.*generation"):
                            tbe._experimental_flush_for_live_snapshot()
                    finally:
                        tbe.step -= 1
                tbe._experimental_flush_for_live_snapshot()
                new_anchor = capture_anchor_splits()
                torch.testing.assert_close(read_anchor_splits(new_anchor), updated)
                self.assertIsNone(tbe.ssd_db.get_active_checkpoint_uuid(tbe.step))
                if overlap:
                    torch.testing.assert_close(
                        read_anchor_splits(old_anchor), stale_expected
                    )
            else:
                tbe.flush(force=True)
                if copied_rows is not None:
                    tbe.ssd_db.set(
                        redirected, copied_rows, torch.tensor([len(redirected)])
                    )
                    tbe.ssd_db.flush()
            if copied_rows is not None:
                self.assertIs(tbe.ssd_prefetch_data[0], original_prefetch)
                self.assertIs(tbe.ssd_scratch_pad_eviction_data[0], original_evict)
                torch.testing.assert_close(
                    tbe.lxu_cache_locking_counter, original_locks
                )

            def open_checkpoint() -> tuple[Any, tuple[str, ...]]:
                tbe.create_rocksdb_hard_link_snapshot()
                checkpoint = tbe.ssd_db.get_active_checkpoint_uuid(tbe.step)
                self.assertIsNotNone(checkpoint)
                view = torch.classes.fbgemm.KVTensorWrapper(
                    [rows, dim],
                    old.dtype,
                    0,
                    checkpoint_handle=checkpoint,
                    read_only=True,
                    is_plain_kv=True,
                )
                view.set_embedding_rocks_dp_wrapper(tbe.ssd_db)
                metadata = tuple(view.get_kvtensor_serializable_metadata())
                self.assertTrue(metadata)
                buffer = io.BytesIO()
                torch.save(view, buffer)
                buffer.seek(0)
                return torch.load(buffer, weights_only=False), metadata

            readonly, meta = open_checkpoint()
            torch.testing.assert_close(readonly.narrow(0, 0, rows), expected)
            if prototype:
                tbe._experimental_flush_for_live_snapshot()
                retry, retry_meta = open_checkpoint()
                self.assertNotEqual(retry_meta, meta)
                torch.testing.assert_close(retry.narrow(0, 0, rows), expected)
                torch.testing.assert_close(readonly.narrow(0, 0, rows), expected)
            if not overlap:
                enqueue_prefetch(following)
            forward.wait_stream(prefetch)
            next_output = tbe(following, offsets)
            torch.testing.assert_close(next_output.cpu(), updated[following_global])
            next_output.sum().backward()
            forward.wait_stream(tbe.ssd_eviction_stream)
            forward.synchronize()
            self.assertFalse(tbe.ssd_prefetch_data)
            if prototype:
                torch.testing.assert_close(readonly.narrow(0, 0, rows), expected)
                torch.testing.assert_close(retry.narrow(0, 0, rows), expected)
                if optimizer is OptimType.EXACT_ROWWISE_ADAGRAD:
                    first_counts = current_global.bincount(minlength=rows).float()
                    next_counts = following_global.bincount(minlength=rows).float()
                    norm = (first_counts.square() + next_counts.square()).sqrt()
                    after_next = updated - (
                        0.25 * next_counts / norm.clamp_min(1)
                    ).view(-1, 1)
                    tbe._experimental_flush_for_live_snapshot()
                    newer, _ = open_checkpoint()
                    torch.testing.assert_close(newer.narrow(0, 0, rows), after_next)
                    torch.testing.assert_close(readonly.narrow(0, 0, rows), expected)

    def test_live_snapshot_rejects_non_prefetch_table_before_enabling(self) -> None:
        with tempfile.TemporaryDirectory() as storage:
            tbe = SSDTableBatchedEmbeddingBags(
                embedding_specs=[(16, 16)],
                feature_table_map=[0],
                ssd_storage_directory=storage,
                cache_sets=1,
                prefetch_pipeline=False,
            )
            with self.assertRaisesRegex(RuntimeError, "requires prefetch_pipeline"):
                tbe._validate_experimental_live_snapshot_eligibility()
            self.assertFalse(tbe._enable_experimental_live_snapshot())
            self.assertFalse(tbe._experimental_live_snapshot)
            with self.assertRaisesRegex(RuntimeError, "requires prefetch_pipeline"):
                tbe._experimental_flush_for_live_snapshot()

    def test_live_publish_scope_does_not_use_legacy_step_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as storage:
            tbe = SSDTableBatchedEmbeddingBags(
                embedding_specs=[(16, 16)],
                feature_table_map=[0],
                ssd_storage_directory=storage,
                cache_sets=1,
                prefetch_pipeline=True,
            )
            self.assertTrue(tbe._enable_experimental_live_snapshot())
            weights = torch.arange(16 * 16, dtype=torch.float32).view(16, 16)
            seed = torch.classes.fbgemm.KVTensorWrapper(
                [16, 16], weights.dtype, 0, is_plain_kv=True
            )
            seed.set_embedding_rocks_dp_wrapper(tbe.ssd_db)
            seed.set_range(0, 0, 16, weights)
            tbe.ssd_db.flush()

            def legacy_checkpoint_metadata() -> tuple[str, ...]:
                checkpoint = tbe.ssd_db.get_active_checkpoint_uuid(tbe.step)
                self.assertIsNotNone(checkpoint)
                view = torch.classes.fbgemm.KVTensorWrapper(
                    [16, 16],
                    weights.dtype,
                    0,
                    checkpoint_handle=checkpoint,
                    read_only=True,
                    is_plain_kv=True,
                )
                view.set_embedding_rocks_dp_wrapper(tbe.ssd_db)
                metadata = tuple(view.get_kvtensor_serializable_metadata())
                self.assertGreaterEqual(len(metadata), 2)
                self.assertEqual(metadata[-1], "plain_kv")
                self.assertTrue(metadata[-2])
                return metadata

            tbe.create_rocksdb_hard_link_snapshot()
            legacy_metadata = legacy_checkpoint_metadata()
            publish_uuid = tbe._experimental_create_live_publish_checkpoint()
            self.assertNotEqual(publish_uuid, legacy_metadata[-2])
            self.assertEqual(legacy_checkpoint_metadata(), legacy_metadata)
            tbe._experimental_use_live_publish_checkpoint(publish_uuid)
            try:
                live, _, _, _ = tbe.split_embedding_weights(no_snapshot=True)
                weight = live[0]
                if not isinstance(weight, PartiallyMaterializedTensor):
                    self.fail("Expected a partially materialized publish weight")
                serialized = weight.get_kvtensor_serializable_metadata()
                self.assertEqual(serialized[-2:], [publish_uuid, "plain_kv"])
                torch.testing.assert_close(weight.narrow(0, 0, 16), weights)
                del weight, live
            finally:
                tbe._experimental_use_live_publish_checkpoint(None)
                tbe._experimental_delete_live_publish_checkpoint(publish_uuid)
            regular, _, _, _ = tbe.split_embedding_weights(no_snapshot=True)
            weight = regular[0]
            if not isinstance(weight, PartiallyMaterializedTensor):
                self.fail("Expected a partially materialized training weight")
            self.assertFalse(weight.get_kvtensor_serializable_metadata())
            self.assertEqual(legacy_checkpoint_metadata(), legacy_metadata)

    def test_live_snapshot_publish_cut_preserves_prefetched_rows(self) -> None:
        for overlap, cache_sets in ((True, 1), (False, 1), (True, 128)):
            with self.subTest(overlap=overlap, cache_sets=cache_sets):
                self._live_snapshot_boundary_probe(overlap, cache_sets)

    def test_live_snapshot_late_snapshot_writes_back_pending_scratch_rows(self) -> None:
        optimizers = (OptimType.EXACT_ROWWISE_ADAGRAD, OptimType.PARTIAL_ROWWISE_ADAM)
        for l2_cache_size, tables, optimizer in itertools.product(
            (0, 1), (1, 2), optimizers
        ):
            with self.subTest(
                l2_cache_size=l2_cache_size, tables=tables, optimizer=optimizer
            ):
                self._live_snapshot_boundary_probe(
                    overlap=True,
                    cache_sets=1,
                    copy_pending_updates=True,
                    l2_cache_size=l2_cache_size,
                    tables=tables,
                    optimizer=optimizer,
                )

    def test_live_snapshot_native_generation_tagged_snapshot_writeback(self) -> None:
        for overlap, optimizer in (
            (False, OptimType.EXACT_ROWWISE_ADAGRAD),
            (True, OptimType.EXACT_ROWWISE_ADAGRAD),
            (True, OptimType.PARTIAL_ROWWISE_ADAM),
        ):
            with self.subTest(overlap=overlap, optimizer=optimizer):
                self._live_snapshot_boundary_probe(
                    overlap=overlap,
                    cache_sets=1,
                    copy_pending_updates=overlap,
                    tables=2,
                    optimizer=optimizer,
                    prototype=True,
                )

    def test_physical_l1_budget_opt_in(self) -> None:
        for optimizer in (OptimType.EXACT_ROWWISE_ADAGRAD, OptimType.ADAM):
            with self.subTest(
                optimizer=optimizer
            ), tempfile.TemporaryDirectory() as storage:
                common_args = {
                    "embedding_specs": [(1024, 132)],
                    "feature_table_map": [0],
                    "ssd_storage_directory": storage,
                    "cache_sets": 256,
                    "optimizer": optimizer,
                    "weights_precision": SparseType.FP32,
                    "l2_cache_size": 0,
                }
                uncapped = SSDTableBatchedEmbeddingBags(**common_args)
                self.assertEqual(uncapped.lxu_cache_state.shape[0], 256)
                self.assertGreater(uncapped.lxu_cache_weights.nbytes, 1024 * 1024)
                capped = SSDTableBatchedEmbeddingBags(
                    **common_args, max_physical_l1_cache_size_mb=1
                )
                self.assertLessEqual(capped.lxu_cache_weights.nbytes, 1024 * 1024)
                self.assertEqual(
                    capped.lxu_cache_state.shape[0],
                    (1024 * 1024) // (capped.cache_assoc * 4 * capped.cache_row_dim),
                )
                with self.assertRaisesRegex(ValueError, "one physical cache set"):
                    SSDTableBatchedEmbeddingBags(
                        **common_args, max_physical_l1_cache_size_mb=0
                    )

    def test_rejects_post_construction_device_migration(self) -> None:
        emb = SSDTableBatchedEmbeddingBags.__new__(SSDTableBatchedEmbeddingBags)
        torch.nn.Module.__init__(emb)
        emb.current_device = torch.device("cpu")

        with self.assertRaisesRegex(RuntimeError, "cannot be moved after construction"):
            emb.to("meta")

    def get_physical_table_arg_indices_(self, feature_table_map: list[int]):
        """
        Get the physical table arg indices for the reference and TBE.  The
        first element in each tuple is for accessing the reference embedding
        list.  The second element is for accessing TBE data.

        Example:
            feature_table_map = [0, 1, 2, 2, 3, 4]
            This function returns [(0, 0), (1, 1), (2, 2), (4, 3), (5, 4)]
        """
        ref_arg_indices = []
        test_arg_indices = []
        prev_t = -1
        for f, t in enumerate(feature_table_map):
            # Only get the physical tables
            if prev_t != t:
                prev_t = t
                ref_arg_indices.append(f)
                test_arg_indices.append(t)
        return zip(ref_arg_indices, test_arg_indices)

    @given(
        weights_precision=st.sampled_from([SparseType.FP32, SparseType.FP16]),
        indice_int64_t=st.sampled_from([True, False]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=MAX_EXAMPLES, deadline=None)
    def test_ssd(self, indice_int64_t: bool, weights_precision: SparseType) -> None:
        import tempfile

        E = int(1e4)
        D = 128
        N = 100
        if indice_int64_t:
            indices = torch.as_tensor(
                np.random.choice(E, replace=False, size=(N,)), dtype=torch.int64
            )
        else:
            indices = torch.as_tensor(
                np.random.choice(E, replace=False, size=(N,)), dtype=torch.int32
            )
        count = torch.tensor([N])

        feature_table_map = list(range(1))
        emb = SSDTableBatchedEmbeddingBags(
            embedding_specs=[(E, D)],
            feature_table_map=feature_table_map,
            ssd_storage_directory=tempfile.mkdtemp(),
            cache_sets=1,
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            weights_precision=weights_precision,
            l2_cache_size=8,
        )

        weights = torch.randn(N, emb.cache_row_dim, dtype=weights_precision.as_dtype())
        output_weights = torch.empty_like(weights)

        emb.ssd_db.get_cuda(indices, output_weights, count)
        torch.cuda.synchronize()
        assert (output_weights <= 0.1).all().item()
        assert (output_weights >= -0.1).all().item()

        emb.ssd_db.set_cuda(indices, weights, count, 1)
        emb.ssd_db.get_cuda(indices, output_weights, count)
        torch.cuda.synchronize()
        torch.testing.assert_close(weights, output_weights)

    @given(
        **default_strategies,
        backend_type=st.sampled_from([BackendType.SSD, BackendType.DRAM]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=MAX_EXAMPLES, deadline=None)
    def test_ssd_forward(
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        cache_set_scale: float,
        pooling_mode: PoolingMode,
        weights_precision: SparseType,
        output_dtype: SparseType,
        share_table: bool,
        trigger_bounds_check: bool,
        mixed_B: bool,
        backend_type: BackendType,
    ) -> None:

        assume(not weighted or pooling_mode == PoolingMode.SUM)
        assume(not mixed_B or pooling_mode != PoolingMode.NONE)

        # Generate embedding modules
        (
            emb,
            emb_ref,
        ) = self.generate_ssd_tbes(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            cache_set_scale=cache_set_scale,
            pooling_mode=pooling_mode,
            weights_precision=weights_precision,
            output_dtype=output_dtype,
            share_table=share_table,
            backend_type=backend_type,
        )

        # Generate inputs
        Es = [emb.embedding_specs[t][0] for t in range(T)]
        (
            indices_list,
            per_sample_weights_list,
            indices,
            offsets,
            per_sample_weights,
            batch_size_per_feature_per_rank,
        ) = self.generate_inputs_(
            B,
            L,
            Es,
            emb.feature_table_map,
            weights_precision=weights_precision,
            trigger_bounds_check=trigger_bounds_check,
            mixed_B=mixed_B,
        )

        # Execute forward
        self.execute_ssd_forward_(
            emb,
            emb_ref,
            indices_list,
            per_sample_weights_list,
            indices,
            offsets,
            per_sample_weights,
            B,
            L,
            weighted,
            batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
        )

    def _step_adam_family_ref_(
        self,
        optimizer: OptimType,
        weight: torch.Tensor,
        grad: torch.Tensor,
        states_ref: list[torch.Tensor],
        states_test: list[torch.Tensor],
        lr: float,
        eps: float,
        beta1: float,
        beta2: float,
        weight_decay: float,
        iter_: int,
        tolerance: float,
    ) -> torch.Tensor:
        """
        Step the reference Adam / partial rowwise Adam on the rows in the
        batch, check the TBE's momentum against it and return the reference's
        new weight. TBE only updates the rows in the batch: the others keep
        their weight and momentum. As in the TBE kernel, the weight update
        uses the unrounded momentum, and the momentum carried to the next
        step is rounded to its storage dtype (BF16 or FP32).
        """
        m1_r, m2_r = states_ref
        m1_t, m2_t = states_test
        device = m1_r.device
        g_all = grad.to(device)
        rows = g_all.abs().sum(dim=1) > 0
        g = g_all[rows]
        g2 = g.pow(2)
        if optimizer == OptimType.PARTIAL_ROWWISE_ADAM:
            g2 = g2.mean(dim=1)
        m1 = beta1 * m1_r[rows] + (1.0 - beta1) * g
        m2 = beta2 * m2_r[rows] + (1.0 - beta2) * g2
        m_hat = m1 / (1.0 - beta1**iter_)
        v_hat = m2 / (1.0 - beta2**iter_)
        if optimizer == OptimType.PARTIAL_ROWWISE_ADAM:
            v_hat = v_hat.view(-1, 1)
        for state_t, state_r, state_new in ((m1_t, m1_r, m1), (m2_t, m2_r, m2)):
            state_r[rows] = state_new.to(state_t.dtype).float()
            stored = state_t.float().to(device)
            torch.testing.assert_close(stored, state_r, atol=tolerance, rtol=tolerance)
            # The reference and the kernel sum gradients in different orders,
            # so their FP32 values can round to neighboring storage values.
            # Continue from the kernel's value there so that such a rounding
            # flip does not compound; larger differences stay in the
            # reference and accumulate.
            flip = (stored - state_r).abs() <= (
                torch.finfo(state_t.dtype).eps * state_r.abs()
            )
            state_r.copy_(torch.where(flip, stored, state_r))
        w_all = weight.to(device)
        w = w_all[rows]
        new_weight = w_all.clone()
        new_weight[rows] = w - lr * (m_hat / (v_hat.sqrt() + eps) + weight_decay * w)
        return new_weight.to(weight.device)

    def execute_ssd_cache_pipeline_(  # noqa C901
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        cache_set_scale: float,
        pooling_mode: PoolingMode,
        weights_precision: SparseType,
        output_dtype: SparseType,
        share_table: bool,
        prefetch_pipeline: bool,
        # If True, prefetch will be invoked by the user.
        explicit_prefetch: bool,
        prefetch_location: PrefetchLocation | None,
        use_prefetch_stream: bool,
        flush_location: FlushLocation | None,
        trigger_bounds_check: bool,
        mixed_B: bool = False,
        enable_raw_embedding_streaming: bool = False,
        num_iterations: int = 10,
        optimizer: OptimType = OptimType.EXACT_ROWWISE_ADAGRAD,
        optimizer_state_dtypes: dict[str, SparseType] | None = None,
        uvm_host_mapped: bool = False,
    ) -> None:
        # If using pipeline prefetching, explicit prefetching must be True
        assert not prefetch_pipeline or explicit_prefetch

        adam_family = optimizer in (OptimType.ADAM, OptimType.PARTIAL_ROWWISE_ADAM)
        lr = 0.5
        eps = 0.2
        beta1 = 0.9
        beta2 = 0.99
        weight_decay = 0.01 if adam_family else 0.0
        ssd_shards = 2
        torch.manual_seed(42)

        # Generate embedding modules
        (
            emb,
            emb_ref,
        ) = self.generate_ssd_tbes(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            lr=lr,
            eps=eps,
            ssd_shards=ssd_shards,
            cache_set_scale=cache_set_scale,
            pooling_mode=pooling_mode,
            weights_precision=weights_precision,
            output_dtype=output_dtype,
            # Disable stochastic rounding because error is too large when
            # running for many iterations. This should be OK for testing the
            # functionality of the cache
            stochastic_rounding=False,
            share_table=share_table,
            prefetch_pipeline=prefetch_pipeline,
            enable_raw_embedding_streaming=enable_raw_embedding_streaming,
            l2_cache_size=1,
            optimizer=optimizer,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            optimizer_state_dtypes=optimizer_state_dtypes or {},
            uvm_host_mapped=uvm_host_mapped,
        )

        optimizer_states_ref = [
            [s.clone().float() for s in states]
            for states in self.split_optimizer_states_(emb)
        ]

        Es = [emb.embedding_specs[t][0] for t in range(T)]

        fp32_states = all(
            dtype == SparseType.FP32
            for dtype in (optimizer_state_dtypes or {}).values()
        )
        tolerance = (
            1.0e-4
            if weights_precision == SparseType.FP32
            and output_dtype == SparseType.FP32
            and fp32_states
            else 1.0e-2
        )

        batches = []
        for _it in range(num_iterations):
            batches.append(
                self.generate_inputs_(
                    B,
                    L,
                    Es,
                    emb.feature_table_map,
                    weights_precision=weights_precision,
                    trigger_bounds_check=trigger_bounds_check,
                    mixed_B=mixed_B,
                )
            )

        prefetch_stream = (
            torch.cuda.Stream() if use_prefetch_stream else torch.cuda.current_stream()
        )
        forward_stream = torch.cuda.current_stream() if use_prefetch_stream else None

        force_flush = flush_location == FlushLocation.ALL

        if force_flush or flush_location == FlushLocation.BEFORE_TRAINING:
            emb.flush()

        def _prefetch(b_it: int) -> int:
            if not explicit_prefetch or b_it >= num_iterations:
                return b_it + 1

            (
                _,
                _,
                indices,
                offsets,
                _,
                batch_size_per_feature_per_rank,
            ) = batches[b_it]
            with torch.cuda.stream(prefetch_stream):
                emb.prefetch(
                    indices,
                    offsets,
                    forward_stream=forward_stream,
                    batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
                )
            return b_it + 1

        if prefetch_pipeline:
            # Prefetch the first iteration
            _prefetch(0)
            b_it = 1
        else:
            b_it = 0

        for it in range(num_iterations):
            (
                indices_list,
                per_sample_weights_list,
                indices,
                offsets,
                per_sample_weights,
                batch_size_per_feature_per_rank,
            ) = batches[it]

            # Ensure that prefetch i is done before forward i
            if use_prefetch_stream:
                assert forward_stream is not None
                forward_stream.wait_stream(prefetch_stream)

            # Prefetch before forward
            if (
                not prefetch_pipeline
                or prefetch_location == PrefetchLocation.BEFORE_FWD
            ):
                b_it = _prefetch(b_it)

            # Execute forward
            output_ref_list, output = self.execute_ssd_forward_(
                emb,
                emb_ref,
                indices_list,
                per_sample_weights_list,
                indices,
                offsets,
                per_sample_weights,
                B,
                L,
                weighted,
                tolerance=tolerance,
                it=it,
                batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
            )

            if force_flush or flush_location == FlushLocation.AFTER_FWD:
                emb.flush()

            # Prefetch between forward and backward
            if (
                prefetch_pipeline
                and prefetch_location == PrefetchLocation.BETWEEN_FWD_BWD
            ):
                b_it = _prefetch(b_it)

            # Zero out weight grad
            for f, _ in self.get_physical_table_arg_indices_(emb.feature_table_map):
                emb_ref[f].weight.grad = None

            # Execute backward
            self.execute_ssd_backward_(
                output_ref_list,
                output,
                B,
                D,
                pooling_mode,
                batch_size_per_feature_per_rank,
            )

            if force_flush or flush_location == FlushLocation.AFTER_BWD:
                emb.flush()

            # Compare optimizer states and step the reference
            split_optimizer_states = self.split_optimizer_states_(emb)
            iter_ = int(emb.iter.item())
            for f, t in self.get_physical_table_arg_indices_(emb.feature_table_map):
                emb_r = emb_ref[f]
                # pyre-fixme[16]: `Optional` has no attribute `float`.
                grad = emb_r.weight.grad.float().to_dense()

                if adam_family:
                    new_ref_weight = self._step_adam_family_ref_(
                        optimizer,
                        emb_r.weight.float(),
                        grad,
                        optimizer_states_ref[t],
                        split_optimizer_states[t],
                        lr=lr,
                        eps=eps,
                        beta1=beta1,
                        beta2=beta2,
                        weight_decay=weight_decay,
                        iter_=iter_,
                        tolerance=tolerance,
                    )
                else:
                    (optim_state_r,) = optimizer_states_ref[t]
                    (optim_state_t,) = split_optimizer_states[t]
                    optim_state_r.add_(grad.pow(2).mean(dim=1))
                    torch.testing.assert_close(
                        optim_state_t.float(),
                        optim_state_r,
                        atol=tolerance,
                        rtol=tolerance,
                    )
                    new_ref_weight = torch.addcdiv(
                        emb_r.weight.float(),
                        value=-lr,
                        tensor1=grad,
                        tensor2=optim_state_t.float().sqrt().add(eps).view(Es[t], 1),
                    )

                if weights_precision == SparseType.FP16:
                    # Round the reference weight the same way that
                    # TBE does
                    new_ref_weight = new_ref_weight.half().float()
                    assert new_ref_weight.dtype == emb_r.weight.dtype

                emb_r.weight.data.copy_(new_ref_weight)

        # Compare weights
        emb.flush()
        for f, t in self.get_physical_table_arg_indices_(emb.feature_table_map):
            weight_r = emb_ref[f].weight.float()
            weight_t = emb.debug_split_embedding_weights()[t].float().cuda()
            torch.testing.assert_close(
                weight_t,
                weight_r,
                atol=tolerance,
                rtol=tolerance,
            )

    @given(
        flush_location=st.sampled_from(FlushLocation),
        explicit_prefetch=st.booleans(),
        prefetch_location=st.sampled_from(PrefetchLocation),
        use_prefetch_stream=st.booleans(),
        **default_strategies,
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=MAX_PIPELINE_EXAMPLES,
        deadline=timedelta(minutes=1),
    )
    def test_ssd_cache_flush(self, **kwargs: Any):
        """
        Test the correctness of the SSD cache prefetch workflow with
        excessive flushing
        """
        kwargs["prefetch_pipeline"] = False
        if kwargs["explicit_prefetch"] or not kwargs["use_prefetch_stream"]:
            kwargs["prefetch_pipeline"] = True

        assume(not kwargs["weighted"] or kwargs["pooling_mode"] == PoolingMode.SUM)
        assume(kwargs["prefetch_pipeline"] and kwargs["explicit_prefetch"])
        assume(not kwargs["use_prefetch_stream"] or kwargs["prefetch_pipeline"])
        assume(not kwargs["mixed_B"] or kwargs["pooling_mode"] != PoolingMode.NONE)
        self.execute_ssd_cache_pipeline_(
            **kwargs,
        )

    @given(**_POOL_STRATEGIES, **default_strategies)
    @settings(
        verbosity=Verbosity.verbose, max_examples=MAX_PIPELINE_EXAMPLES, deadline=None
    )
    def test_ssd_cache_implicit_prefetch(self, **kwargs: Any):
        """
        Test the correctness of the SSD cache prefetch workflow
        without pipeline prefetching and with implicit prefetching.
        Implicit prefetching relies on TBE forward to invoke prefetch.
        """
        self._execute_ssd_cache_prefetch_workflow_(
            prefetch_pipeline=False,
            explicit_prefetch=False,
            prefetch_location=None,
            use_prefetch_stream=False,
            **kwargs,
        )

    @given(**_POOL_STRATEGIES, **default_strategies)
    @settings(
        verbosity=Verbosity.verbose, max_examples=MAX_PIPELINE_EXAMPLES, deadline=None
    )
    def test_ssd_cache_explicit_prefetch(self, **kwargs: Any):
        """
        Test the correctness of the SSD cache prefetch workflow
        without pipeline prefetching and with explicit prefetching
        (the user explicitly invokes prefetch).  Each prefetch invoked
        before a forward TBE fetches data for that specific iteration.

        For example:

        ------------------------- Timeline ------------------------>
        pf(i) -> fwd(i) -> ... -> pf(i+1) -> fwd(i+1) -> ...

        Note:
        - pf(i) = prefetch of iteration i
        - fwd(i) = forward TBE of iteration i
        """
        self._execute_ssd_cache_prefetch_workflow_(
            prefetch_pipeline=False,
            explicit_prefetch=True,
            prefetch_location=None,
            use_prefetch_stream=False,
            **kwargs,
        )

    @given(use_prefetch_stream=st.booleans(), **_POOL_STRATEGIES, **default_strategies)
    @settings(
        verbosity=Verbosity.verbose, max_examples=MAX_PIPELINE_EXAMPLES, deadline=None
    )
    def test_ssd_cache_pipeline_before_fwd(self, **kwargs: Any):
        """
        Test the correctness of the SSD cache prefetch workflow with
        pipeline prefetching when cache prefetching of the next
        iteration is invoked before the forward TBE of the current
        iteration.

        For example:

        ------------------------- Timeline ------------------------>
        pf(i+1) -> fwd(i) -> ... -> pf(i+2) -> fwd(i+1) -> ...

        Note:
        - pf(i) = prefetch of iteration i
        - fwd(i) = forward TBE of iteration i
        """
        self._execute_ssd_cache_prefetch_workflow_(
            prefetch_pipeline=True,
            explicit_prefetch=True,
            prefetch_location=PrefetchLocation.BEFORE_FWD,
            **kwargs,
        )

    @given(use_prefetch_stream=st.booleans(), **_POOL_STRATEGIES, **default_strategies)
    @settings(
        verbosity=Verbosity.verbose, max_examples=MAX_PIPELINE_EXAMPLES, deadline=None
    )
    def test_ssd_cache_pipeline_between_fwd_bwd(self, **kwargs: Any):
        """
        Test the correctness of the SSD cache prefetch workflow with
        pipeline prefetching when cache prefetching of the next
        iteration is invoked after the forward TBE and before the
        backward TBE of the current iteration.

        For example:

        ------------------------- Timeline ------------------------>
        fwd(i) -> pf(i+1) -> bwd(i) -> ... -> fwd(i+1) -> pf(i+2) -> bwd(i+1) -> ...

        Note:
        - pf(i) = prefetch of iteration i
        - fwd(i) = forward TBE of iteration i
        - bwd(i) = backward TBE of iteration i
        """
        self._execute_ssd_cache_prefetch_workflow_(
            prefetch_pipeline=True,
            explicit_prefetch=True,
            prefetch_location=PrefetchLocation.BETWEEN_FWD_BWD,
            **kwargs,
        )

    def _execute_ssd_cache_pipeline_with_pool_(
        self, pool_depth: int | None, resize_factor: float = 1.0, **kwargs: Any
    ) -> int:
        """
        `execute_ssd_cache_pipeline_` with the inserted_rows scratch pad pool
        enabled via `FBGEMM_SSD_TBE_INSERTED_ROWS_POOL_DEPTH` (`pool_depth=None`
        keeps it off as the control) and `resize_factor` as
        `FBGEMM_SSD_TBE_INSERTED_ROWS_POOL_RESIZE_FACTOR`. Off, no pad may be
        reused. On, when every prefetch acquires a pad (L > 0), the iterations
        must wrap the pool without a retained-slot fallback, and with a fixed
        batch shape every pad after the first pass must be reused. Returns how
        many times a pooled slot grew, which only VBE can cause.
        """
        tbes: list[SSDTableBatchedEmbeddingBags] = []
        reused: list[bool] = []
        get_scratch = SSDTableBatchedEmbeddingBags._get_inserted_rows_scratch

        def get_scratch_spy(
            tbe: SSDTableBatchedEmbeddingBags, num_rows: int
        ) -> tuple[torch.Tensor, bool]:
            pad, pad_reused = get_scratch(tbe, num_rows)
            tbes.append(tbe)
            reused.append(pad_reused)
            return pad, pad_reused

        with (
            patch.dict(os.environ),
            patch.object(
                SSDTableBatchedEmbeddingBags,
                "_get_inserted_rows_scratch",
                get_scratch_spy,
            ),
        ):
            if pool_depth is None:
                os.environ.pop(_INSERTED_ROWS_POOL_DEPTH_ENV_VAR, None)
            else:
                os.environ[_INSERTED_ROWS_POOL_DEPTH_ENV_VAR] = str(pool_depth)
            os.environ[_INSERTED_ROWS_POOL_RESIZE_FACTOR_ENV_VAR] = str(resize_factor)
            self.execute_ssd_cache_pipeline_(**kwargs)

        if pool_depth is None:
            self.assertFalse(any(reused))
            return 0
        if kwargs["L"] == 0:
            return 0
        self.assertGreater(len(reused), pool_depth)
        tbe = tbes[0]
        self.assertEqual(tbe._inserted_rows_pool_depth, pool_depth)
        self.assertEqual(tbe._inserted_rows_pool_resize_factor, resize_factor)
        self.assertEqual(len(tbe._inserted_rows_pool), pool_depth)
        self.assertEqual(tbe._inserted_rows_pool_fallback_count, 0)
        # Every slot exists after the first pass, so a later fresh pad is a
        # grown slot.
        growths = reused[pool_depth:].count(False)
        if not kwargs.get("mixed_B", False):
            self.assertEqual(growths, 0)
        return growths

    def _execute_ssd_cache_prefetch_workflow_(
        self,
        optimizer: OptimType,
        pool_depth: int,
        resize_factor: float,
        uvm_host_mapped: bool,
        m1_dtype: SparseType,
        m2_dtype: SparseType,
        **kwargs: Any,
    ) -> None:
        """
        Shared body of the prefetch workflow tests. Every example runs twice
        on the same inputs: first the shipped default (rowwise Adagrad,
        managed pads, pool off), then with the pool at the sampled depth,
        resize factor, pad type and optimizer. Inputs the Adam family cannot
        check (see `_adam_family_supports_`) run the pooled pass with rowwise
        Adagrad.
        """
        self._assume_supported_inputs_(**kwargs)
        note("default pass")
        self._execute_ssd_cache_pipeline_with_pool_(
            pool_depth=None, flush_location=None, **kwargs
        )
        if optimizer != OptimType.EXACT_ROWWISE_ADAGRAD and (
            not self._adam_family_supports_(**kwargs)
        ):
            optimizer = OptimType.EXACT_ROWWISE_ADAGRAD
        note(f"pooled pass: {optimizer=}")
        self._execute_ssd_cache_pipeline_with_pool_(
            pool_depth=pool_depth,
            resize_factor=resize_factor,
            uvm_host_mapped=uvm_host_mapped,
            optimizer=optimizer,
            optimizer_state_dtypes=(
                None
                if optimizer == OptimType.EXACT_ROWWISE_ADAGRAD
                else {"momentum1": m1_dtype, "momentum2": m2_dtype}
            ),
            flush_location=None,
            **kwargs,
        )

    def _assume_supported_inputs_(self, **kwargs: Any) -> None:
        """
        Skip the Hypothesis inputs that `execute_ssd_cache_pipeline_` does not
        support.
        """
        assume(not kwargs["weighted"] or kwargs["pooling_mode"] == PoolingMode.SUM)
        assume(not kwargs["mixed_B"] or kwargs["pooling_mode"] != PoolingMode.NONE)

    @staticmethod
    def _adam_family_supports_(**kwargs: Any) -> bool:
        """
        Whether Adam and partial rowwise Adam can run on these inputs and be
        checked against the reference. VBE is not supported for the Adam
        family. The bounds-check trigger sends about half of the indices to
        row 0, whose gradient then sums ~1000 terms; where that sum nearly
        cancels, Adam's elementwise update amplifies the FP32
        summation-order difference between the TBE and the reference beyond
        the tolerance. Rowwise Adagrad covers both.
        """
        return not kwargs["mixed_B"] and not kwargs["trigger_bounds_check"]

    def _execute_ssd_cache_pipeline_pooled_matrix_(
        self,
        optimizer: OptimType,
        state_dtypes: tuple[SparseType, ...],
        **kwargs: Any,
    ) -> None:
        """
        fwd(i) -> pf(i+1) -> bwd(i) with the inserted_rows pad pool, on a
        Hypothesis-drawn shape and dtypes, for every combination of the
        settings the pool depends on: pooling off, the minimum depth 3 and
        depth 4; managed and host-mapped pads; one stream and a separate
        prefetch stream (the early sp_evict fence); a 1-set cache (conflict
        misses) and an ample one (cold misses only); each momentum dtype in
        `state_dtypes`; and, for rowwise Adagrad, a fixed batch shape and
        variable batch sizes (VBE, run with SUM pooling where NONE was
        drawn). Fixed-shape runs use a resize factor of 1.5, so prefetch and
        lookup run on pads narrowed from larger slots; VBE runs use 1.5 and 1.
        With a fixed batch shape pooled pads must be reused; across the VBE
        runs at factor 1 some pooled slot must grow. L > 0 so that every
        prefetch acquires a pad.
        """
        assume(kwargs["L"] > 0)
        self._assume_supported_inputs_(mixed_B=False, **kwargs)
        # (mixed_B, resize_factor) of the runs.
        if optimizer == OptimType.EXACT_ROWWISE_ADAGRAD:
            batch_modes: tuple[tuple[bool, float], ...] = (
                (False, 1.5),
                (True, 1.5),
                (True, 1.0),
            )
        else:
            # The Adam family runs without VBE (see _adam_family_supports_).
            assume(self._adam_family_supports_(mixed_B=False, **kwargs))
            batch_modes = ((False, 1.5),)
        pooling_mode = kwargs.pop("pooling_mode")
        vbe_growths = 0
        for (
            pool_depth,
            uvm_host_mapped,
            use_prefetch_stream,
            cache_set_scale,
            state_dtype,
            (mixed_B, resize_factor),
        ) in itertools.product(
            (None, 3, 4),
            (False, True),
            (False, True),
            (0.0, 1.0),
            state_dtypes,
            batch_modes,
        ):
            if pool_depth is None and mixed_B and resize_factor != 1.0:
                # Without the pool the factor is not read.
                continue
            note(
                f"{pool_depth=} {uvm_host_mapped=} {use_prefetch_stream=} "
                f"{cache_set_scale=} {state_dtype=} {mixed_B=} {resize_factor=}"
            )
            growths = self._execute_ssd_cache_pipeline_with_pool_(
                pool_depth=pool_depth,
                resize_factor=resize_factor,
                optimizer=optimizer,
                optimizer_state_dtypes=(
                    None
                    if optimizer == OptimType.EXACT_ROWWISE_ADAGRAD
                    else {"momentum1": state_dtype, "momentum2": state_dtype}
                ),
                uvm_host_mapped=uvm_host_mapped,
                use_prefetch_stream=use_prefetch_stream,
                cache_set_scale=cache_set_scale,
                mixed_B=mixed_B,
                pooling_mode=(
                    PoolingMode.SUM
                    if mixed_B and pooling_mode == PoolingMode.NONE
                    else pooling_mode
                ),
                prefetch_pipeline=True,
                explicit_prefetch=True,
                prefetch_location=PrefetchLocation.BETWEEN_FWD_BWD,
                flush_location=None,
                **kwargs,
            )
            if mixed_B and resize_factor == 1.0:
                vbe_growths += growths
        if (True, 1.0) in batch_modes:
            self.assertGreater(
                vbe_growths,
                0,
                "No pooled slot grew in the VBE runs at resize factor 1. VBE "
                "draws new batch sizes and rank counts every iteration, so some "
                "slot should grow; update this check if the VBE inputs stop "
                "varying.",
            )

    @given(**_MATRIX_STRATEGIES)
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=_MAX_POOL_MATRIX_EXAMPLES,
        deadline=None,
    )
    def test_ssd_cache_pipeline_pooled_pads_matrix_rowwise_adagrad(
        self, **kwargs: Any
    ) -> None:
        # Rowwise Adagrad keeps its momentum in FP32.
        self._execute_ssd_cache_pipeline_pooled_matrix_(
            OptimType.EXACT_ROWWISE_ADAGRAD, (SparseType.FP32,), **kwargs
        )

    @given(**_MATRIX_STRATEGIES)
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=_MAX_POOL_MATRIX_EXAMPLES,
        deadline=None,
    )
    def test_ssd_cache_pipeline_pooled_pads_matrix_adam(self, **kwargs: Any) -> None:
        self._execute_ssd_cache_pipeline_pooled_matrix_(
            OptimType.ADAM, (SparseType.FP32, SparseType.BF16), **kwargs
        )

    @given(**_MATRIX_STRATEGIES)
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=_MAX_POOL_MATRIX_EXAMPLES,
        deadline=None,
    )
    def test_ssd_cache_pipeline_pooled_pads_matrix_partial_rowwise_adam(
        self, **kwargs: Any
    ) -> None:
        self._execute_ssd_cache_pipeline_pooled_matrix_(
            OptimType.PARTIAL_ROWWISE_ADAM,
            (SparseType.FP32, SparseType.BF16),
            **kwargs,
        )

    @given(
        **default_strategies,
        num_buckets=st.integers(min_value=10, max_value=15),
        backend_type=st.sampled_from([BackendType.SSD, BackendType.DRAM]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=MAX_EXAMPLES, deadline=None)
    def test_kv_db_forward(
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        cache_set_scale: float,
        pooling_mode: PoolingMode,
        weights_precision: SparseType,
        output_dtype: SparseType,
        share_table: bool,
        trigger_bounds_check: bool,
        mixed_B: bool,
        num_buckets: int,
        backend_type: BackendType,
    ) -> None:
        trigger_bounds_check = False  # don't stimulate boundary check cases
        assume(not weighted or pooling_mode == PoolingMode.SUM)
        assume(not mixed_B or pooling_mode != PoolingMode.NONE)
        # Generate embedding modules
        (
            emb,
            emb_ref,
            Es,
            _,
            bucket_offsets,
            bucket_sizes,
        ) = self.generate_kvzch_tbes(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            cache_set_scale=cache_set_scale,
            pooling_mode=pooling_mode,
            weights_precision=weights_precision,
            output_dtype=output_dtype,
            share_table=share_table,
            num_buckets=num_buckets,
            backend_type=backend_type,
        )

        # Generate inputs
        (
            indices_list,
            per_sample_weights_list,
            indices,
            offsets,
            per_sample_weights,
            batch_size_per_feature_per_rank,
        ) = self.generate_inputs_(
            B,
            L,
            Es,
            emb.feature_table_map,
            weights_precision=weights_precision,
            trigger_bounds_check=trigger_bounds_check,
            mixed_B=mixed_B,
            bucket_offsets=bucket_offsets,
            bucket_sizes=bucket_sizes,
            is_kv_tbes=True,
        )

        # Execute forward
        self.execute_ssd_forward_(
            emb,
            emb_ref,
            indices_list,
            per_sample_weights_list,
            indices,
            offsets,
            per_sample_weights,
            B,
            L,
            weighted,
            batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
        )

    @given(
        **default_strategies,
        num_buckets=st.integers(min_value=10, max_value=15),
        backend_type=st.sampled_from([BackendType.SSD, BackendType.DRAM]),
        enable_optimizer_offloading=st.booleans(),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=MAX_EXAMPLES, deadline=None)
    def test_apply_kv_state_dict(
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        cache_set_scale: float,
        pooling_mode: PoolingMode,
        weights_precision: SparseType,
        output_dtype: SparseType,
        share_table: bool,
        trigger_bounds_check: bool,
        mixed_B: bool,
        num_buckets: int,
        backend_type: BackendType,
        enable_optimizer_offloading: bool,
    ) -> None:
        # Constants
        lr = 0.5
        eps = 0.2
        ssd_shards = 2

        trigger_bounds_check = False  # don't stimulate boundary check cases
        assume(not weighted or pooling_mode == PoolingMode.SUM)
        assume(not mixed_B or pooling_mode != PoolingMode.NONE)

        # TODO: check split_optimizer_states when optimizer offloading is ready
        # Generate embedding modules and inputs
        (
            emb,
            emb_ref,
            Es,
            _,
            bucket_offsets,
            bucket_sizes,
        ) = self.generate_kvzch_tbes(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            lr=lr,
            eps=eps,
            ssd_shards=ssd_shards,
            cache_set_scale=cache_set_scale,
            pooling_mode=pooling_mode,
            weights_precision=weights_precision,
            output_dtype=output_dtype,
            share_table=share_table,
            num_buckets=num_buckets,
            enable_optimizer_offloading=enable_optimizer_offloading,
            backend_type=backend_type,
        )

        # Generate inputs
        (
            indices_list,
            per_sample_weights_list,
            indices,
            offsets,
            per_sample_weights,
            batch_size_per_feature_per_rank,
        ) = self.generate_inputs_(
            B,
            L,
            Es,
            emb.feature_table_map,
            weights_precision=weights_precision,
            trigger_bounds_check=trigger_bounds_check,
            mixed_B=mixed_B,
            bucket_offsets=bucket_offsets,
            bucket_sizes=bucket_sizes,
            is_kv_tbes=True,
        )

        # Execute forward
        output_ref_list, output = self.execute_ssd_forward_(
            emb,
            emb_ref,
            indices_list,
            per_sample_weights_list,
            indices,
            offsets,
            per_sample_weights,
            B,
            L,
            weighted,
            batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
        )

        # Execute backward
        self.execute_ssd_backward_(
            output_ref_list,
            output,
            B,
            D,
            pooling_mode,
            batch_size_per_feature_per_rank,
        )

        emb.flush()

        tolerance = (
            1.0e-4
            if weights_precision == SparseType.FP32 and output_dtype == SparseType.FP32
            else 1.0e-2
        )

        # Compare emb state dict with expected values from nn.EmbeddingBag
        emb_state_dict_list, bucket_asc_ids_list, num_active_id_per_bucket_list, _ = (
            emb.split_embedding_weights(no_snapshot=False, should_flush=True)
        )
        split_optimizer_states = emb.split_optimizer_states(
            bucket_asc_ids_list, no_snapshot=False, should_flush=True
        )

        # create an empty emb with same parameters
        # Construct feature_table_map

        cache_sets = max(int(max(T * B * L, 1) * cache_set_scale), 1)
        emb2 = SSDTableBatchedEmbeddingBags(
            embedding_specs=emb.embedding_specs,
            feature_table_map=emb.feature_table_map,
            ssd_storage_directory=tempfile.mkdtemp(),
            cache_sets=cache_sets,
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            learning_rate=lr,
            eps=eps,
            ssd_rocksdb_shards=ssd_shards,
            optimizer=OptimType.EXACT_ROWWISE_ADAGRAD,
            pooling_mode=pooling_mode,
            weights_precision=weights_precision,
            output_dtype=output_dtype,
            stochastic_rounding=True,
            prefetch_pipeline=False,
            bounds_check_mode=BoundsCheckMode.WARNING,
            l2_cache_size=8,
            backend_type=backend_type,
            kv_zch_params=emb.kv_zch_params,
        ).cuda()

        # pyre-fixme[16]: Undefined attribute: `Optional` has no attribute `__iter__`.
        emb2.local_weight_counts = [ids.numel() for ids in bucket_asc_ids_list]

        (
            _,
            _,
            _,
            metadata_list,
        ) = emb2.split_embedding_weights(no_snapshot=False, should_flush=True)

        self.assertTrue(metadata_list is None)

        emb2.enable_load_state_dict_mode()
        self.assertIsNotNone(emb2._cached_kvzch_data)
        for i, _ in enumerate(emb.embedding_specs):
            emb2._cached_kvzch_data.cached_weight_tensor_per_table[i].copy_(
                # pyre-fixme[16]: Undefined attribute: Item `torch._tensor.Tensor` of `typing.Uni...
                emb_state_dict_list[i].full_tensor()
            )
            # NOTE: The [0] index is a hack since the test is fixed to use
            # EXACT_ROWWISE_ADAGRAD optimizer.  The test in general should
            # be upgraded in the future to support multiple optimizers
            emb2._cached_kvzch_data.cached_optimizer_states_per_table[i][0].copy_(
                split_optimizer_states[i][0]
            )
            emb2._cached_kvzch_data.cached_id_tensor_per_table[i].copy_(
                # pyre-fixme[16]: Undefined attribute: `Optional` has no attribute `__getitem__`.
                bucket_asc_ids_list[i]
            )
            emb2._cached_kvzch_data.cached_bucket_splits[i].copy_(
                num_active_id_per_bucket_list[i]
            )

        emb2.apply_state_dict()

        emb2.flush(True)
        # Compare emb state dict with expected values from nn.EmbeddingBag
        (
            emb_state_dict_list2,
            bucket_asc_ids_list2,
            num_active_id_per_bucket_list2,
            metadata_list2,
        ) = emb2.split_embedding_weights(no_snapshot=False, should_flush=True)
        split_optimizer_states2 = emb2.split_optimizer_states(
            bucket_asc_ids_list2, no_snapshot=False, should_flush=True
        )

        self.assertTrue(metadata_list2 is not None)

        for t in range(len(emb.embedding_specs)):
            sorted_ids = torch.sort(bucket_asc_ids_list[t].flatten())
            sorted_ids2 = torch.sort(bucket_asc_ids_list2[t].flatten())
            torch.testing.assert_close(
                sorted_ids.values,
                sorted_ids2.values,
                atol=tolerance,
                rtol=tolerance,
            )

            torch.testing.assert_close(
                # pyre-ignore [16]
                emb_state_dict_list[t].full_tensor()[sorted_ids.indices],
                emb_state_dict_list2[t].full_tensor()[sorted_ids2.indices],
                atol=tolerance,
                rtol=tolerance,
            )
            torch.testing.assert_close(
                split_optimizer_states[t][0][sorted_ids.indices],
                split_optimizer_states2[t][0][sorted_ids2.indices],
                atol=tolerance,
                rtol=tolerance,
            )
            torch.testing.assert_close(
                num_active_id_per_bucket_list[t],
                num_active_id_per_bucket_list2[t],
                atol=tolerance,
                rtol=tolerance,
            )

            self.assertTrue(
                metadata_list2[t].size(0) == bucket_asc_ids_list2[t].size(0)
            )

    def _check_raw_embedding_stream_call_counts(
        self,
        mock_raw_embedding_stream: unittest.mock.Mock,
        mock_raw_embedding_stream_sync: unittest.mock.Mock,
        num_iterations: int,
        prefetch_pipeline: bool,
        L: int,
    ) -> None:
        offset = 2 if prefetch_pipeline else 1
        self.assertEqual(
            mock_raw_embedding_stream.call_count,
            num_iterations * 2 - offset if L > 0 else num_iterations - offset,
        )
        self.assertEqual(
            mock_raw_embedding_stream_sync.call_count, num_iterations - offset
        )

    @staticmethod
    def _record_event_mock(
        stream: torch.cuda.Stream,
        pre_event: torch.cuda.Event | None,
        post_event: torch.cuda.Event | None,
        **kwargs_: Any,
    ) -> None:
        with torch.cuda.stream(stream):
            if pre_event is not None:
                stream.wait_event(pre_event)

            if post_event is not None:
                stream.record_event(post_event)

    @given(
        use_prefetch_stream=st.booleans(),
        prefetch_location=st.sampled_from(PrefetchLocation),
        **default_strategies,
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=MAX_PIPELINE_EXAMPLES,
        deadline=None,
    )
    def test_raw_embedding_streaming(
        self,
        **kwargs: Any,
    ):
        assume(not kwargs["weighted"] or kwargs["pooling_mode"] == PoolingMode.SUM)
        assume(not kwargs["mixed_B"] or kwargs["pooling_mode"] != PoolingMode.NONE)
        num_iterations = 10
        prefetch_pipeline = False
        with unittest.mock.patch.object(
            SSDTableBatchedEmbeddingBags,
            "raw_embedding_stream",
            side_effect=self._record_event_mock,
        ) as mock_raw_embedding_stream, unittest.mock.patch.object(
            SSDTableBatchedEmbeddingBags,
            "raw_embedding_stream_sync",
            side_effect=self._record_event_mock,
        ) as mock_raw_embedding_stream_sync:
            self.execute_ssd_cache_pipeline_(
                prefetch_pipeline=prefetch_pipeline,
                explicit_prefetch=prefetch_pipeline,
                enable_raw_embedding_streaming=True,
                flush_location=None,
                num_iterations=num_iterations,
                **kwargs,
            )
            self._check_raw_embedding_stream_call_counts(
                mock_raw_embedding_stream=mock_raw_embedding_stream,
                mock_raw_embedding_stream_sync=mock_raw_embedding_stream_sync,
                num_iterations=num_iterations,
                prefetch_pipeline=prefetch_pipeline,
                L=kwargs["L"],
            )

    @given(
        use_prefetch_stream=st.booleans(),
        prefetch_location=st.sampled_from(PrefetchLocation),
        **default_strategies,
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=MAX_PIPELINE_EXAMPLES,
        deadline=None,
    )
    def test_raw_embedding_streaming_prefetch_pipeline(
        self,
        **kwargs: Any,
    ):
        assume(not kwargs["weighted"] or kwargs["pooling_mode"] == PoolingMode.SUM)
        assume(not kwargs["mixed_B"] or kwargs["pooling_mode"] != PoolingMode.NONE)
        num_iterations = 10
        prefetch_pipeline = True
        with unittest.mock.patch.object(
            SSDTableBatchedEmbeddingBags,
            "raw_embedding_stream",
            side_effect=self._record_event_mock,
        ) as mock_raw_embedding_stream, unittest.mock.patch.object(
            SSDTableBatchedEmbeddingBags,
            "raw_embedding_stream_sync",
            side_effect=self._record_event_mock,
        ) as mock_raw_embedding_stream_sync:
            self.execute_ssd_cache_pipeline_(
                prefetch_pipeline=prefetch_pipeline,
                explicit_prefetch=prefetch_pipeline,
                enable_raw_embedding_streaming=True,
                flush_location=None,
                num_iterations=num_iterations,
                **kwargs,
            )
            self._check_raw_embedding_stream_call_counts(
                mock_raw_embedding_stream=mock_raw_embedding_stream,
                mock_raw_embedding_stream_sync=mock_raw_embedding_stream_sync,
                num_iterations=num_iterations,
                prefetch_pipeline=prefetch_pipeline,
                L=kwargs["L"],
            )

    @given(
        **default_strategies,
        num_buckets=st.integers(min_value=10, max_value=15),
        backend_type=st.sampled_from([BackendType.DRAM]),
        enable_optimizer_offloading=st.booleans(),
        prefetch_pipeline=st.booleans(),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=MAX_EXAMPLES, deadline=None)
    def test_direct_write_embedding(
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        cache_set_scale: float,
        pooling_mode: PoolingMode,
        weights_precision: SparseType,
        output_dtype: SparseType,
        share_table: bool,
        trigger_bounds_check: bool,
        mixed_B: bool,
        num_buckets: int,
        backend_type: BackendType,
        enable_optimizer_offloading: bool,
        prefetch_pipeline: bool,
    ) -> None:
        """
        Test the direct_write_embedding function which writes weights directly to L1 cache,
        scratch pad, and backend without relying on auto-gradient.
        """

        # Constants
        lr = 0.5
        eps = 0.2
        ssd_shards = 2

        trigger_bounds_check = False  # don't stimulate boundary check cases
        assume(not weighted or pooling_mode == PoolingMode.SUM)
        assume(not mixed_B or pooling_mode != PoolingMode.NONE)

        (
            emb,
            emb_ref,
            Es,
            _,
            bucket_offsets,
            bucket_sizes,
        ) = self.generate_kvzch_tbes(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            lr=lr,
            eps=eps,
            ssd_shards=ssd_shards,
            cache_set_scale=cache_set_scale,
            pooling_mode=pooling_mode,
            weights_precision=weights_precision,
            output_dtype=output_dtype,
            share_table=share_table,
            prefetch_pipeline=prefetch_pipeline,
            backend_type=backend_type,
            num_buckets=num_buckets,
            enable_optimizer_offloading=enable_optimizer_offloading,
            embedding_cache_mode=True,
        )

        # Generate inputs
        (
            indices_list,
            per_sample_weights_list,
            indices,
            offsets,
            per_sample_weights,
            batch_size_per_feature_per_rank,
        ) = self.generate_inputs_(
            B,
            L,
            Es,
            emb.feature_table_map,
            weights_precision=weights_precision,
            trigger_bounds_check=trigger_bounds_check,
            mixed_B=mixed_B,
            bucket_offsets=bucket_offsets,
            bucket_sizes=bucket_sizes,
            is_kv_tbes=True,
        )

        # Call prefetch explicitly if prefetch_pipeline is enabled
        if prefetch_pipeline:
            # For prefetch, we need to ensure the offsets match the expected format
            # The format should be B * T + 1 where B is batch size and T is number of tables
            # For mixed batch sizes, use the batch_size_per_feature_per_rank
            emb.prefetch(
                indices,
                offsets,
                batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
            )
            torch.cuda.synchronize()

        # Execute forward
        self.execute_ssd_forward_(
            emb,
            emb_ref,
            indices_list,
            per_sample_weights_list,
            indices,
            offsets,
            per_sample_weights,
            B,
            L,
            weighted,
            batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
        )

        # Create custom weights to write
        # First, create a mapping from linearized indices to weights
        # This ensures that the same index gets the same weight
        linear_cache_indices = torch.ops.fbgemm.linearize_cache_indices(
            emb.hash_size_cumsum,
            indices,
            offsets,
            None,  # B_offsets
            -1,  # max_B
        )

        # Get unique indices
        unique_indices, inverse_indices = torch.unique(
            linear_cache_indices, return_inverse=True, sorted=True
        )

        # Create random weights for each unique index
        unique_weights = torch.randn(
            unique_indices.numel(),
            emb.cache_row_dim,
            device=emb.current_device,
            dtype=emb.weights_precision.as_dtype(),
        )

        # Map the unique weights back to the original indices
        custom_weights = unique_weights[inverse_indices]

        # Call direct_write_embedding
        emb.direct_write_embedding(
            indices=indices,
            offsets=offsets,
            weights=custom_weights,
        )
        torch.cuda.synchronize()

        # Verify weights were written correctly

        # 1. Check L1 cache
        # Get the cache locations for the indices
        linear_cache_indices = torch.ops.fbgemm.linearize_cache_indices(
            emb.hash_size_cumsum,
            indices,
            offsets,
            None,  # B_offsets
            -1,  # max_B
        )

        lxu_cache_locations = torch.ops.fbgemm.lxu_cache_lookup(
            linear_cache_indices,
            emb.lxu_cache_state,
            emb.total_hash_size,
        )
        cache_location_mask = lxu_cache_locations >= 0

        # Get the cache locations and corresponding weights
        cache_locations = lxu_cache_locations[cache_location_mask]
        cache_weights = custom_weights[cache_location_mask]

        # Check that weights in L1 cache match the custom weights
        if cache_locations.numel() > 0:
            actual_cache_weights = emb.lxu_cache_weights[cache_locations]
            torch.testing.assert_close(
                actual_cache_weights,
                cache_weights,
                rtol=1e-2 if weights_precision == SparseType.FP16 else 1e-4,
                atol=1e-2 if weights_precision == SparseType.FP16 else 1e-4,
            )

        # 2. Check backend (SSD/DRAM)
        # Flush to ensure all weights are written to backend
        # emb.flush()

        # For indices not in L1 cache, verify they were written to backend
        # Directly get indices not in the cache
        non_cache_indices = linear_cache_indices[~cache_location_mask]
        non_cache_weights = custom_weights[~cache_location_mask]

        # Only proceed if there are indices not in the cache
        if non_cache_indices.numel() > 0:

            # Create a tensor to hold weights fetched from backend
            output_weights = torch.empty_like(non_cache_weights).cpu()

            # Fetch weights from backend using the same ssd_eviction_stream
            count = torch.tensor(
                [non_cache_indices.numel()], dtype=torch.int64, device="cpu"
            )

            # Use the ssd_eviction_stream for get_cuda to ensure proper synchronization with set_cuda
            with torch.cuda.stream(emb.ssd_eviction_stream):
                emb.ssd_db.get_cuda(non_cache_indices.cpu(), output_weights, count)

            # Synchronize to ensure the get_cuda operation is complete before comparing
            torch.cuda.synchronize()

            fetched_weights = output_weights.cuda()

            # Check that weights in backend match the custom weights
            torch.testing.assert_close(
                fetched_weights,
                non_cache_weights,
                rtol=1e-2 if weights_precision == SparseType.FP16 else 1e-4,
                atol=1e-2 if weights_precision == SparseType.FP16 else 1e-4,
            )

        # 3. Check scratch pad updates when prefetch_pipeline is enabled
        if prefetch_pipeline:
            # If prefetch_pipeline is enabled, direct_write_embedding should have:
            # 1. Called _update_cache_counter_and_pointers to run backward hooks for prefetch
            # 2. Popped the current scratch pad
            # 3. If there's a next batch scratch pad, written to it

            # Check if the scratch pad data is available in the SSD TBE implementation
            if (
                hasattr(emb, "ssd_scratch_pad_eviction_data")
                and len(emb.ssd_scratch_pad_eviction_data) > 0
            ):
                # Get the scratch pad data structure
                # The structure is a list of tuples, where each tuple contains:
                # - [0]: The sparse tensor (sp)
                # - [1]: The indices tensor (sp_idx)
                # - [2]: The actions count tensor
                sp_data = emb.ssd_scratch_pad_eviction_data[0]

                # Check if we have indices in the scratch pad
                if len(sp_data) >= 2 and sp_data[1] is not None:
                    # Get the indices in the scratch pad
                    sp_indices = sp_data[1].to(emb.current_device)

                    if sp_indices.numel() > 0:
                        # Create a set of linearized indices for easier comparison
                        linear_indices_set = set(
                            linear_cache_indices.detach().cpu().numpy().tolist()
                        )
                        sp_indices_set = set(sp_indices.detach().cpu().numpy().tolist())

                        # Check that all indices in the scratch pad are from our custom weights
                        # Note: The scratch pad might not contain all indices, as some might be in L1 cache
                        self.assertTrue(
                            sp_indices_set.issubset(linear_indices_set),
                            "Scratch pad indices should be a subset of the linearized indices",
                        )

                        # Check that the weights in the scratch pad match the custom weights
                        # Get the sparse tensor from the scratch pad data
                        sp = sp_data[0]

                        # For each index in the scratch pad, find its position in the linearized indices
                        # and check that the weight matches
                        for i, idx in enumerate(sp_indices):
                            idx_val = idx.item()
                            if idx_val in linear_indices_set:
                                # Find the position of this index in the linearized indices
                                pos = (linear_cache_indices == idx_val).nonzero(
                                    as_tuple=True
                                )[0][0]

                                # Get the weight from the scratch pad
                                sp_weight = sp[i]

                                # Get the corresponding custom weight
                                custom_weight = custom_weights[pos]

                                # Check that the weights match
                                torch.testing.assert_close(
                                    sp_weight,
                                    custom_weight,
                                    rtol=(
                                        1e-2
                                        if weights_precision == SparseType.FP16
                                        else 1e-4
                                    ),
                                    atol=(
                                        1e-2
                                        if weights_precision == SparseType.FP16
                                        else 1e-4
                                    ),
                                )

    @given(
        T=st.integers(min_value=1, max_value=3),
        D=st.just(16),
        B=st.just(8),
        log_E=st.just(9),
        L=st.just(4),
        weighted=st.booleans(),
        cache_set_scale=st.just(0.1),
        pooling_mode=st.sampled_from([PoolingMode.SUM]),
        weights_precision=st.sampled_from([SparseType.FP32, SparseType.FP16]),
        output_dtype=st.sampled_from([SparseType.FP32, SparseType.FP16]),
        share_table=st.just(False),
        trigger_bounds_check=st.just(False),
        mixed_B=st.just(False),
        num_buckets=st.just(1),
        backend_type=st.sampled_from([BackendType.DRAM]),
        enable_optimizer_offloading=st.just(True),
        prefetch_pipeline=st.just(True),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=MAX_EXAMPLES, deadline=None)
    def test_direct_write_with_async_backend_fetch_synchronization(
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        cache_set_scale: float,
        pooling_mode: PoolingMode,
        weights_precision: SparseType,
        output_dtype: SparseType,
        share_table: bool,
        trigger_bounds_check: bool,
        mixed_B: bool,
        num_buckets: int,
        backend_type: BackendType,
        enable_optimizer_offloading: bool,
        prefetch_pipeline: bool,
    ) -> None:
        """
        Test Gap A fix: Verify that direct_write_embedding properly waits for
        async backend fetch to complete before writing to scratch pad.

        This test ensures no race condition occurs between:
        - Prefetch's async backend read to scratch pad (on ssd_eviction_stream)
        - direct_write_embedding's writes to the same scratch pad (on main stream)
        """

        # Constants
        lr = 0.5
        eps = 0.2
        ssd_shards = 2

        (
            emb,
            emb_ref,
            Es,
            _,
            bucket_offsets,
            bucket_sizes,
        ) = self.generate_kvzch_tbes(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            lr=lr,
            eps=eps,
            ssd_shards=ssd_shards,
            cache_set_scale=cache_set_scale,
            pooling_mode=pooling_mode,
            weights_precision=weights_precision,
            output_dtype=output_dtype,
            share_table=share_table,
            prefetch_pipeline=prefetch_pipeline,
            backend_type=backend_type,
            num_buckets=num_buckets,
            enable_optimizer_offloading=enable_optimizer_offloading,
            embedding_cache_mode=True,
        )

        # Generate inputs for iteration 1
        (
            indices_list_1,
            per_sample_weights_list_1,
            indices_1,
            offsets_1,
            per_sample_weights_1,
            batch_size_per_feature_per_rank_1,
        ) = self.generate_inputs_(
            B,
            L,
            Es,
            emb.feature_table_map,
            weights_precision=weights_precision,
            trigger_bounds_check=trigger_bounds_check,
            mixed_B=mixed_B,
            bucket_offsets=bucket_offsets,
            bucket_sizes=bucket_sizes,
            is_kv_tbes=True,
        )

        # Run iteration 1: prefetch + forward
        emb.prefetch(
            indices_1,
            offsets_1,
            batch_size_per_feature_per_rank=batch_size_per_feature_per_rank_1,
        )
        torch.cuda.synchronize()

        self.execute_ssd_forward_(
            emb,
            emb_ref,
            indices_list_1,
            per_sample_weights_list_1,
            indices_1,
            offsets_1,
            per_sample_weights_1,
            B,
            L,
            weighted,
            batch_size_per_feature_per_rank=batch_size_per_feature_per_rank_1,
        )
        torch.cuda.synchronize()

        # Generate inputs for iteration 2
        (
            _,
            _,
            indices_2,
            offsets_2,
            _,
            batch_size_per_feature_per_rank_2,
        ) = self.generate_inputs_(
            B,
            L,
            Es,
            emb.feature_table_map,
            weights_precision=weights_precision,
            trigger_bounds_check=trigger_bounds_check,
            mixed_B=mixed_B,
            bucket_offsets=bucket_offsets,
            bucket_sizes=bucket_sizes,
            is_kv_tbes=True,
        )

        # Run iteration 2: prefetch (creates scratch pad for iter 2)
        emb.prefetch(
            indices_2,
            offsets_2,
            batch_size_per_feature_per_rank=batch_size_per_feature_per_rank_2,
        )
        torch.cuda.synchronize()

        # Store scratch pad queue lengths before direct_write
        eviction_data_before = len(emb.ssd_scratch_pad_eviction_data)

        # Now call direct_write_embedding - this should wait for ssd_event_get
        # to ensure backend fetch to next scratch pad completes
        linear_cache_indices = torch.ops.fbgemm.linearize_cache_indices(
            emb.hash_size_cumsum,
            indices_1,
            offsets_1,
            None,
            -1,
        )
        unique_indices, inverse_indices = torch.unique(
            linear_cache_indices, return_inverse=True, sorted=True
        )
        unique_weights = torch.randn(
            unique_indices.numel(),
            emb.cache_row_dim,
            device=emb.current_device,
            dtype=emb.weights_precision.as_dtype(),
        )
        custom_weights = unique_weights[inverse_indices]

        emb.direct_write_embedding(
            indices=indices_1,
            offsets=offsets_1,
            weights=custom_weights,
        )
        torch.cuda.synchronize()

        # Assert: Verify that direct_write_embedding properly synchronizes
        # The main goal of this test is to ensure that direct_write waits for
        # the ssd_event_get (backend fetch completion) before writing to scratch pads.
        # This prevents race conditions between async backend reads and direct writes.

        scratch_pads_after = len(emb.ssd_scratch_pads)
        eviction_data_after = len(emb.ssd_scratch_pad_eviction_data)

        if prefetch_pipeline:
            # Note: Queues may not be in sync before direct_write because the forward pass
            # consumes eviction_data but scratch_pads are only popped by the backward hook.
            # This is expected behavior in embedding_cache_mode.

            # Verify direct_write processed the queues correctly
            # When prefetch_pipeline is enabled, direct_write calls _update_cache_counter_and_pointers
            # which pops from both queues if there's eviction data
            if eviction_data_before > 0:
                # Eviction data should have been popped by 1
                self.assertEqual(
                    eviction_data_after,
                    eviction_data_before - 1,
                    f"direct_write should pop from eviction_data queue "
                    f"(before={eviction_data_before}, after={eviction_data_after})",
                )

        # After direct_write processes the queues, they should be in sync IF there was
        # eviction data to process.
        self.assertEqual(
            scratch_pads_after,
            eviction_data_after,
            f"Scratch pads and eviction data queues should be in sync after direct_write "
            f"(scratch_pads={scratch_pads_after}, eviction_data={eviction_data_after})",
        )

        # Verify the written weights are correct (no corruption from race condition)
        lxu_cache_locations = torch.ops.fbgemm.lxu_cache_lookup(
            linear_cache_indices,
            emb.lxu_cache_state,
            emb.total_hash_size,
        )
        cache_location_mask = lxu_cache_locations >= 0
        cache_locations = lxu_cache_locations[cache_location_mask]
        cache_weights = custom_weights[cache_location_mask]

        if cache_locations.numel() > 0:
            actual_cache_weights = emb.lxu_cache_weights[cache_locations]
            torch.testing.assert_close(
                actual_cache_weights,
                cache_weights,
                rtol=1e-2 if weights_precision == SparseType.FP16 else 1e-4,
                atol=1e-2 if weights_precision == SparseType.FP16 else 1e-4,
            )

    @given(
        T=st.integers(min_value=1, max_value=3),
        D=st.just(16),
        B=st.just(8),
        log_E=st.just(9),
        L=st.just(4),
        weighted=st.booleans(),
        cache_set_scale=st.just(0.1),
        pooling_mode=st.sampled_from([PoolingMode.SUM]),
        weights_precision=st.sampled_from([SparseType.FP32, SparseType.FP16]),
        output_dtype=st.sampled_from([SparseType.FP32, SparseType.FP16]),
        share_table=st.just(False),
        trigger_bounds_check=st.just(False),
        mixed_B=st.just(False),
        num_buckets=st.just(1),
        backend_type=st.sampled_from([BackendType.DRAM]),
        enable_optimizer_offloading=st.just(True),
        prefetch_pipeline=st.just(True),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=MAX_EXAMPLES, deadline=None)
    def test_direct_write_clears_location_update_queue(
        self,
        T: int,
        D: int,
        B: int,
        log_E: int,
        L: int,
        weighted: bool,
        cache_set_scale: float,
        pooling_mode: PoolingMode,
        weights_precision: SparseType,
        output_dtype: SparseType,
        share_table: bool,
        trigger_bounds_check: bool,
        mixed_B: bool,
        num_buckets: int,
        backend_type: BackendType,
        enable_optimizer_offloading: bool,
        prefetch_pipeline: bool,
    ) -> None:
        """
        Test Gap B fix: Verify that direct_write_embedding properly clears
        the ssd_location_update_data queue to prevent stale mappings.

        This test ensures that when direct_write modifies a scratch pad,
        any pending location update data referencing that scratch pad is
        cleared to prevent cache pointer corruption.
        """

        # Constants
        lr = 0.5
        eps = 0.2
        ssd_shards = 2

        (
            emb,
            emb_ref,
            Es,
            _,
            bucket_offsets,
            bucket_sizes,
        ) = self.generate_kvzch_tbes(
            T,
            D,
            B,
            log_E,
            L,
            weighted,
            lr=lr,
            eps=eps,
            ssd_shards=ssd_shards,
            cache_set_scale=cache_set_scale,
            pooling_mode=pooling_mode,
            weights_precision=weights_precision,
            output_dtype=output_dtype,
            share_table=share_table,
            prefetch_pipeline=prefetch_pipeline,
            backend_type=backend_type,
            num_buckets=num_buckets,
            enable_optimizer_offloading=enable_optimizer_offloading,
            embedding_cache_mode=True,
        )

        # Generate inputs
        (
            indices_list,
            per_sample_weights_list,
            indices,
            offsets,
            per_sample_weights,
            batch_size_per_feature_per_rank,
        ) = self.generate_inputs_(
            B,
            L,
            Es,
            emb.feature_table_map,
            weights_precision=weights_precision,
            trigger_bounds_check=trigger_bounds_check,
            mixed_B=mixed_B,
            bucket_offsets=bucket_offsets,
            bucket_sizes=bucket_sizes,
            is_kv_tbes=True,
        )

        # Run prefetch + forward to populate queues
        emb.prefetch(
            indices,
            offsets,
            batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
        )
        torch.cuda.synchronize()

        self.execute_ssd_forward_(
            emb,
            emb_ref,
            indices_list,
            per_sample_weights_list,
            indices,
            offsets,
            per_sample_weights,
            B,
            L,
            weighted,
            batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
        )
        torch.cuda.synchronize()

        # Run another prefetch to create location update data
        (
            _,
            _,
            indices_2,
            offsets_2,
            _,
            batch_size_per_feature_per_rank_2,
        ) = self.generate_inputs_(
            B,
            L,
            Es,
            emb.feature_table_map,
            weights_precision=weights_precision,
            trigger_bounds_check=trigger_bounds_check,
            mixed_B=mixed_B,
            bucket_offsets=bucket_offsets,
            bucket_sizes=bucket_sizes,
            is_kv_tbes=True,
        )

        emb.prefetch(
            indices_2,
            offsets_2,
            batch_size_per_feature_per_rank=batch_size_per_feature_per_rank_2,
        )
        torch.cuda.synchronize()

        # Check location update queue length before direct_write
        location_update_queue_before = (
            len(emb.ssd_location_update_data) if prefetch_pipeline else 0
        )

        # Prepare weights for direct_write
        linear_cache_indices = torch.ops.fbgemm.linearize_cache_indices(
            emb.hash_size_cumsum,
            indices,
            offsets,
            None,
            -1,
        )
        unique_indices, inverse_indices = torch.unique(
            linear_cache_indices, return_inverse=True, sorted=True
        )
        unique_weights = torch.randn(
            unique_indices.numel(),
            emb.cache_row_dim,
            device=emb.current_device,
            dtype=emb.weights_precision.as_dtype(),
        )
        custom_weights = unique_weights[inverse_indices]

        # Call direct_write_embedding
        emb.direct_write_embedding(
            indices=indices,
            offsets=offsets,
            weights=custom_weights,
        )
        torch.cuda.synchronize()

        # Assert: Verify location update queue was properly cleared
        location_update_queue_after = (
            len(emb.ssd_location_update_data) if prefetch_pipeline else 0
        )

        if prefetch_pipeline and location_update_queue_before > 0:
            # After direct_write, one entry should be popped from location_update_data
            self.assertEqual(
                location_update_queue_after,
                location_update_queue_before - 1,
                "direct_write should clear stale location update data",
            )

        # Verify no data corruption occurred
        lxu_cache_locations = torch.ops.fbgemm.lxu_cache_lookup(
            linear_cache_indices,
            emb.lxu_cache_state,
            emb.total_hash_size,
        )
        cache_location_mask = lxu_cache_locations >= 0
        cache_locations = lxu_cache_locations[cache_location_mask]
        cache_weights = custom_weights[cache_location_mask]

        if cache_locations.numel() > 0:
            actual_cache_weights = emb.lxu_cache_weights[cache_locations]
            torch.testing.assert_close(
                actual_cache_weights,
                cache_weights,
                rtol=1e-2 if weights_precision == SparseType.FP16 else 1e-4,
                atol=1e-2 if weights_precision == SparseType.FP16 else 1e-4,
            )

    # ---- Tests for SSD TBE latency reduction diffs ----

    def test_l2_cache_hit_rate_api(self) -> None:
        """
        Test D96753686: Verify l2_cache_hit_rate property returns a valid
        percentage and is non-resetting (reading it twice returns consistent
        results without clearing counters).
        """
        import tempfile

        T = 2
        D = 64
        B = 16
        E = int(1e4)
        L = 10
        device = torch.device(torch.accelerator.current_accelerator() or "cuda")

        emb = SSDTableBatchedEmbeddingBags(
            embedding_specs=[(E, D)] * T,
            feature_table_map=list(range(T)),
            ssd_storage_directory=tempfile.mkdtemp(),
            cache_sets=max(T * B * L, 1),
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            l2_cache_size=8,
        ).cuda()

        # Before any lookups, hit rate should be a valid number (0-100)
        hit_rate_initial = emb.l2_cache_hit_rate
        self.assertGreaterEqual(hit_rate_initial, 0.0)
        self.assertLessEqual(hit_rate_initial, 100.0)

        # Run a few iterations to generate cache activity
        for _ in range(5):
            indices = torch.randint(0, E, (B * T * L,), device=device)
            offsets = torch.arange(0, B * T + 1, dtype=torch.long, device=device) * L
            emb.prefetch(indices, offsets)
            emb(indices, offsets)
        torch.cuda.synchronize()

        # After lookups, hit rate should still be valid
        hit_rate_after = emb.l2_cache_hit_rate
        self.assertGreaterEqual(hit_rate_after, 0.0)
        self.assertLessEqual(hit_rate_after, 100.0)

        # Non-resetting: reading again should return the same or higher value
        # (not reset to 0)
        hit_rate_again = emb.l2_cache_hit_rate
        self.assertEqual(hit_rate_after, hit_rate_again)

    @given(
        weights_precision=st.sampled_from([SparseType.FP32, SparseType.FP16]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=4, deadline=None)
    def test_auto_size_block_cache(
        self,
        weights_precision: SparseType,
    ) -> None:
        """
        Test D96753686: Verify auto-sizing of RocksDB block cache when
        ssd_block_cache_size_per_tbe=-1. The TBE should initialize successfully
        and be functionally correct (prefetch + forward produce valid outputs).
        """
        import tempfile

        T = 2
        D = 128
        B = 8
        E = int(1e4)
        L = 5
        device = torch.device(torch.accelerator.current_accelerator() or "cuda")

        # Create TBE with auto-sizing sentinel (-1)
        emb = SSDTableBatchedEmbeddingBags(
            embedding_specs=[(E, D)] * T,
            feature_table_map=list(range(T)),
            ssd_storage_directory=tempfile.mkdtemp(),
            cache_sets=max(T * B * L, 1),
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            ssd_block_cache_size_per_tbe=-1,
            weights_precision=weights_precision,
            l2_cache_size=0,
        ).cuda()

        # Verify the TBE is functional with auto-sized block cache
        indices = torch.randint(0, E, (B * T * L,), device=device)
        offsets = torch.arange(0, B * T + 1, dtype=torch.long, device=device) * L
        emb.prefetch(indices, offsets)
        output = emb(indices, offsets)
        self.assertFalse(torch.isnan(output).any().item())
        self.assertFalse(torch.isinf(output).any().item())

    def test_auto_size_block_cache_minimum(self) -> None:
        """
        Test D96753686: Verify auto-sizing works for very small tables
        (the 16MB minimum floor should apply).
        """
        import tempfile

        T = 1
        D = 16
        B = 4
        E = 100  # Very small table: 100 * 16 * 4 = 6400 bytes
        L = 5
        device = torch.device(torch.accelerator.current_accelerator() or "cuda")

        # This should auto-size to 16MB minimum, not 10% of 6400 bytes
        emb = SSDTableBatchedEmbeddingBags(
            embedding_specs=[(E, D)] * T,
            feature_table_map=list(range(T)),
            ssd_storage_directory=tempfile.mkdtemp(),
            cache_sets=max(T * B * L, 1),
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            ssd_block_cache_size_per_tbe=-1,
            weights_precision=SparseType.FP32,
            l2_cache_size=0,
        ).cuda()

        # Verify functional correctness with minimum block cache
        indices = torch.randint(0, E, (B * T * L,), device=device)
        offsets = torch.arange(0, B * T + 1, dtype=torch.long, device=device) * L
        emb.prefetch(indices, offsets)
        output = emb(indices, offsets)
        self.assertFalse(torch.isnan(output).any().item())

    @given(
        ssd_rocksdb_shards=st.sampled_from([1, 4, 8]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=3, deadline=None)
    def test_rocksdb_tuning_thread_pool_scaling(
        self,
        ssd_rocksdb_shards: int,
    ) -> None:
        """
        Test D96631135: Verify RocksDB initializes correctly with different
        shard/thread counts. The thread pool scaling (HIGH = max(N, 4),
        LOW = max(N/4, 1)) is configured at RocksDB level, so we verify
        the TBE initializes and functions correctly with varied shard counts.
        """
        import tempfile

        T = 2
        D = 64
        B = 8
        E = int(1e4)
        L = 5
        device = torch.device(torch.accelerator.current_accelerator() or "cuda")

        emb = SSDTableBatchedEmbeddingBags(
            embedding_specs=[(E, D)] * T,
            feature_table_map=list(range(T)),
            ssd_storage_directory=tempfile.mkdtemp(),
            cache_sets=max(T * B * L, 1),
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            ssd_rocksdb_shards=ssd_rocksdb_shards,
            l2_cache_size=0,
        ).cuda()

        # Verify functional correctness across shard counts
        for _ in range(5):
            indices = torch.randint(0, E, (B * T * L,), device=device)
            offsets = torch.arange(0, B * T + 1, dtype=torch.long, device=device) * L
            emb.prefetch(indices, offsets)
            output = emb(indices, offsets)
            self.assertFalse(torch.isnan(output).any().item())
            self.assertFalse(torch.isinf(output).any().item())

        torch.cuda.synchronize()

    def test_rocksdb_bloom_filter_functional(self) -> None:
        """
        Test D96631135: Verify RocksDB with optimized bloom filter (10 bits/key)
        functions correctly. The bloom filter optimization reduces memory usage
        while maintaining point-lookup correctness.
        """
        import tempfile

        T = 2
        D = 64
        B = 16
        E = int(1e4)
        L = 10
        device = torch.device(torch.accelerator.current_accelerator() or "cuda")

        emb = SSDTableBatchedEmbeddingBags(
            embedding_specs=[(E, D)] * T,
            feature_table_map=list(range(T)),
            ssd_storage_directory=tempfile.mkdtemp(),
            cache_sets=max(T * B * L, 1),
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            l2_cache_size=0,
        ).cuda()

        # Run enough iterations to flush memtable to SST (triggers bloom filter)
        for _ in range(20):
            indices = torch.randint(0, E, (B * T * L,), device=device)
            offsets = torch.arange(0, B * T + 1, dtype=torch.long, device=device) * L
            emb.prefetch(indices, offsets)
            output = emb(indices, offsets)
            self.assertFalse(torch.isnan(output).any().item())

        # Verify same indices produce same results (bloom filter not causing
        # false negatives — they only cause false positives)
        fixed_indices = torch.randint(0, E, (B * T * L,), device=device)
        fixed_offsets = torch.arange(0, B * T + 1, dtype=torch.long, device=device) * L
        emb.prefetch(fixed_indices, fixed_offsets)
        out1 = emb(fixed_indices, fixed_offsets).clone()
        emb.prefetch(fixed_indices, fixed_offsets)
        out2 = emb(fixed_indices, fixed_offsets)
        torch.testing.assert_close(out1, out2)

    def test_double_buffer_eviction_initialization(self) -> None:
        """
        Test D96631608: Verify double-buffer eviction buffers are initialized
        correctly — two buffers, two events, starting index 0.
        """
        import tempfile

        T = 2
        D = 64
        E = int(1e4)

        emb = SSDTableBatchedEmbeddingBags(
            embedding_specs=[(E, D)] * T,
            feature_table_map=list(range(T)),
            ssd_storage_directory=tempfile.mkdtemp(),
            cache_sets=max(T * 10, 1),
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            prefetch_pipeline=True,
            l2_cache_size=8,
        ).cuda()

        # Verify double buffers exist with 2 entries each
        self.assertEqual(
            len(emb.lxu_cache_evicted_weights_list),
            2,
            "Should have 2 eviction weight buffers",
        )
        self.assertEqual(
            len(emb.lxu_cache_evicted_indices_list),
            2,
            "Should have 2 eviction index buffers",
        )
        self.assertEqual(
            len(emb.lxu_cache_evicted_slots_list),
            2,
            "Should have 2 eviction slot buffers",
        )
        self.assertEqual(
            len(emb.lxu_cache_evicted_count_list),
            2,
            "Should have 2 eviction count buffers",
        )

        # Verify two CUDA events for eviction
        self.assertEqual(
            len(emb.ssd_event_cache_evict),
            2,
            "Should have 2 eviction events",
        )

        # Verify initial buffer index is 0
        self.assertEqual(
            emb._evict_buf_idx, 0, "Initial eviction buffer index should be 0"
        )

        # Verify the two buffers are distinct objects (not aliased)
        self.assertIsNot(
            emb.lxu_cache_evicted_weights_list[0],
            emb.lxu_cache_evicted_weights_list[1],
            "Double buffers should be distinct tensors",
        )

    @given(
        use_prefetch_stream=st.booleans(),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=2,
        deadline=None,
    )
    def test_double_buffer_eviction_pipeline_correctness(
        self,
        use_prefetch_stream: bool,
    ) -> None:
        """
        Test D96631608: Verify that double-buffer eviction maintains correctness
        during the prefetch pipeline. After multiple iterations, forward/backward
        results should match reference nn.EmbeddingBag.
        """
        self.execute_ssd_cache_pipeline_(
            T=2,
            D=4,
            B=2,
            log_E=2,
            L=4,
            weighted=False,
            cache_set_scale=0.5,
            pooling_mode=PoolingMode.SUM,
            weights_precision=SparseType.FP32,
            output_dtype=SparseType.FP32,
            share_table=False,
            prefetch_pipeline=True,
            explicit_prefetch=True,
            prefetch_location=PrefetchLocation.BEFORE_FWD,
            use_prefetch_stream=use_prefetch_stream,
            flush_location=None,
            trigger_bounds_check=False,
            num_iterations=15,  # More iterations to exercise buffer ping-pong
        )

    def test_atomicadd_cache_locking_counter(self) -> None:
        """
        Test D96676696: Verify lxu_cache_locking_counter correctness with
        atomicAdd. Run prefetch + forward pipeline and check counter state.
        """
        import tempfile

        T = 2
        D = 64
        B = 16
        E = int(1e4)
        L = 10
        device = torch.device(torch.accelerator.current_accelerator() or "cuda")

        emb = SSDTableBatchedEmbeddingBags(
            embedding_specs=[(E, D)] * T,
            feature_table_map=list(range(T)),
            ssd_storage_directory=tempfile.mkdtemp(),
            cache_sets=max(T * B * L, 1),
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            prefetch_pipeline=True,
            l2_cache_size=8,
        ).cuda()

        # Run several iterations of prefetch + forward
        for _ in range(5):
            indices = torch.randint(0, E, (B * T * L,), device=device)
            offsets = torch.arange(0, B * T + 1, dtype=torch.long, device=device) * L
            emb.prefetch(indices, offsets)
            emb(indices, offsets)
        torch.cuda.synchronize()

        # After all operations complete, locking counter should be non-negative
        # (atomicAdd ensures no underflow from race conditions)
        counter = emb.lxu_cache_locking_counter.cpu()
        self.assertTrue(
            (counter >= 0).all().item(),
            f"Cache locking counter has negative values: min={counter.min().item()}",
        )

    def test_cv_fill_queue_pipeline_correctness(self) -> None:
        """
        Test D96630505: Verify condition variable fill queue doesn't deadlock
        or lose notifications. Run pipeline with enough iterations to exercise
        CV wake/sleep cycles.
        """
        import tempfile

        T = 2
        D = 64
        B = 16
        E = int(1e4)
        L = 10
        device = torch.device(torch.accelerator.current_accelerator() or "cuda")

        emb = SSDTableBatchedEmbeddingBags(
            embedding_specs=[(E, D)] * T,
            feature_table_map=list(range(T)),
            ssd_storage_directory=tempfile.mkdtemp(),
            cache_sets=max(T * B * L, 1),
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            prefetch_pipeline=True,
            l2_cache_size=8,
        ).cuda()

        # Run many iterations to stress the CV-based fill queue
        for i in range(20):
            indices = torch.randint(0, E, (B * T * L,), device=device)
            offsets = torch.arange(0, B * T + 1, dtype=torch.long, device=device) * L
            emb.prefetch(indices, offsets)
            output = emb(indices, offsets)
            # Verify output is valid (not NaN/Inf)
            self.assertFalse(
                torch.isnan(output).any().item(),
                f"NaN detected in output at iteration {i}",
            )
            self.assertFalse(
                torch.isinf(output).any().item(),
                f"Inf detected in output at iteration {i}",
            )

        torch.cuda.synchronize()

        # Verify clean shutdown — emb destructor should not hang
        # (the CV-based fill queue must properly notify on stop)
        del emb
        torch.cuda.synchronize()

    def _generate_no_backward_ssd_tbe(
        self, T: int, B: int, L: int, prefetch_pipeline: bool = False
    ) -> tuple[SSDTableBatchedEmbeddingBags, torch.Tensor]:
        # One cache set (32 slots) for T * B * L unique rows per batch, so
        # most rows conflict-miss into the scratch pad and L1 churns.
        emb, emb_ref = self.generate_ssd_tbes(
            T,
            8,  # D
            B,
            3,  # log_E
            L,
            False,  # weighted
            cache_set_scale=1.0 / (T * B * L),
            pooling_mode=PoolingMode.NONE,
            stochastic_rounding=False,
            prefetch_pipeline=prefetch_pipeline,
        )
        self.assertTrue(emb.training)
        emb._no_backward_lookup = True
        ref = torch.cat([e.weight.detach().float() for e in emb_ref]).clone()
        return emb, ref

    def _run_no_backward_rmw_loop(
        self,
        emb: SSDTableBatchedEmbeddingBags,
        ref: torch.Tensor,
        T: int,
        B: int,
        L: int,
        num_iters: int,
        skip_iters: set[int],
        empty_iters: set[int] | None = None,
    ) -> None:
        """
        No-backward iterations: no_grad lookup, then read-modify-write of
        the looked-up rows via locate/read/write and finish. Skipped
        iterations leave the scratch pad for the next prefetch to drain.
        Some iterations write only a column prefix, and some also query
        rows absent from both L1 and the scratch pad.
        """
        empty_iters = empty_iters or set()
        device = torch.device(torch.accelerator.current_accelerator() or "cuda")
        E = ref.size(0) // T
        D = ref.size(1)
        partial_D = D - 4
        offsets = torch.arange(0, T * B + 1, dtype=torch.long, device=device) * L
        empty_offsets = torch.zeros(T * B + 1, dtype=torch.long, device=device)
        table_offsets = torch.arange(T, device=device).repeat_interleave(B * L) * E
        expected_drains = emb._no_backward_drain_count
        l1_hits = 0
        sp_hits = 0
        absent_checked = 0
        for it in range(num_iters):
            if it in empty_iters:
                indices = torch.empty(0, dtype=torch.long, device=device)
                linear_ids = indices
                it_offsets = empty_offsets
            else:
                # Unique ids per table keep the scratch pad size constant.
                indices = torch.cat(
                    [torch.randperm(E)[: B * L] for _ in range(T)]
                ).cuda()
                linear_ids = indices + table_offsets
                it_offsets = offsets
            with torch.no_grad():
                output = emb(indices, it_offsets)
            self.assertEqual(emb._no_backward_drain_count, expected_drains)
            self.assertEqual(len(emb.ssd_scratch_pad_eviction_data), 1)
            self.assertEqual(len(emb._sp_indices_gpu), 1)
            torch.testing.assert_close(output.view(-1, D).float(), ref[linear_ids])
            token = emb.current_no_backward_iter()

            row_ids = torch.unique(linear_ids)
            num_present = row_ids.numel()
            if it % 3 == 1 and it not in empty_iters:
                # Rows in neither L1 nor this batch's scratch pad.
                cached = emb.lxu_cache_state.view(-1)
                candidates = torch.arange(ref.size(0), device=device)
                candidates = candidates[
                    ~torch.isin(candidates, linear_ids)
                    & ~torch.isin(candidates, cached)
                ]
                row_ids = torch.cat([row_ids, candidates[:16]])
            l1_locs, sp_locs, hit_mask = emb.locate_current_iter_rows(row_ids, token)

            # Independent check of where each row is expected to be.
            sp_indices, sp_count, _ = emb._sp_indices_gpu[0]
            sp_ids = sp_indices[: int(sp_count.item())]
            sp_ids = sp_ids[(sp_ids >= 0) & (sp_ids < ref.size(0))]
            in_l1 = torch.isin(row_ids, emb.lxu_cache_state.view(-1))
            in_sp = torch.isin(row_ids, sp_ids)
            self.assertTrue(torch.equal(l1_locs != -1, in_l1))
            self.assertTrue(torch.equal(sp_locs != -1, in_sp & ~in_l1))
            self.assertTrue(hit_mask[:num_present].all().item())
            self.assertFalse(hit_mask[num_present:].any().item())
            absent_checked += row_ids.numel() - num_present
            l1_hits += int(in_l1.sum().item())
            sp_hits += int((sp_locs != -1).sum().item())

            rows = emb.read_current_iter_rows(l1_locs, sp_locs)
            self.assertEqual(rows.shape, (row_ids.numel(), emb.cache_row_dim))
            torch.testing.assert_close(
                rows[:num_present, :D].float(), ref[row_ids[:num_present]]
            )
            self.assertFalse(rows[num_present:].any().item())

            if it in skip_iters:
                expected_drains += 1
                continue
            write_D = partial_D if it % 5 == 2 else D
            new_rows = rows[:, :write_D] + 0.01 * torch.randn_like(rows[:, :write_D])
            # Absent rows must stay untouched whatever is written for them.
            new_rows[num_present:] = 1e4
            emb.write_current_iter_rows(l1_locs, sp_locs, new_rows)
            ref[row_ids[:num_present], :write_D] = new_rows[:num_present].float()
            emb.finish_no_backward_iter()
            self.assertEqual(len(emb.ssd_scratch_pad_eviction_data), 0)
            self.assertEqual(len(emb._sp_indices_gpu), 0)

        self.assertGreater(l1_hits, 0)
        self.assertGreater(sp_hits, 0)
        self.assertGreater(absent_checked, 0)
        if len(emb.ssd_scratch_pad_eviction_data) > 0:
            emb.finish_no_backward_iter()
        emb.flush()
        weights = emb.debug_split_embedding_weights()
        for t in range(T):
            torch.testing.assert_close(
                weights[t].float().cuda(), ref[t * E : (t + 1) * E]
            )

    def test_no_backward_lookup_rmw_matches_reference(self) -> None:
        T, B, L = 2, 8, 8
        with patch.dict(os.environ):
            os.environ.pop(_INSERTED_ROWS_POOL_DEPTH_ENV_VAR, None)
            emb, ref = self._generate_no_backward_ssd_tbe(T, B, L)
        self.assertIsNone(emb._inserted_rows_pool_depth)
        num_iters = 200
        skip_iters = {it for it in range(num_iters) if it % 7 == 3}
        # Empty batch (do_evict=False entry): once finished, once drained.
        empty_iters = {50, 52}
        skip_iters.add(52)
        self._run_no_backward_rmw_loop(
            emb, ref, T, B, L, num_iters, skip_iters, empty_iters
        )
        self.assertEqual(
            emb._no_backward_drain_count,
            len([it for it in skip_iters if it < num_iters - 1]),
        )

        device = torch.device(torch.accelerator.current_accelerator() or "cuda")
        # Locations are bound to the iteration they were computed in, also
        # when that iteration is drained by the next prefetch.
        indices = torch.randperm(ref.size(0) // T)[: B * L].repeat(T).cuda()
        offsets = torch.arange(0, T * B + 1, dtype=torch.long, device=device) * L
        row_ids = indices[: B * L]
        with torch.no_grad():
            emb(indices, offsets)
        l1_locs, sp_locs, _ = emb.locate_current_iter_rows(row_ids)
        emb.finish_no_backward_iter()
        with self.assertRaisesRegex(AssertionError, "exactly one"):
            emb.read_current_iter_rows(l1_locs, sp_locs)
        with self.assertRaisesRegex(AssertionError, "no un-finished iteration"):
            emb.finish_no_backward_iter()
        with torch.no_grad():
            emb(indices, offsets)
        token = emb.current_no_backward_iter()
        l1_locs, sp_locs, _ = emb.locate_current_iter_rows(row_ids, token)
        drains = emb._no_backward_drain_count
        with torch.no_grad():
            emb(indices, offsets)
        self.assertEqual(emb._no_backward_drain_count, drains + 1)
        with self.assertRaisesRegex(AssertionError, "requires locate"):
            emb.write_current_iter_rows(
                l1_locs,
                sp_locs,
                torch.zeros(row_ids.numel(), ref.size(1), device=device),
            )
        with self.assertRaisesRegex(AssertionError, "already finished or drained"):
            emb.locate_current_iter_rows(row_ids, token)
        emb.finish_no_backward_iter()

        # A grad-enabled lookup (e.g. issued by a train pipeline) runs without a
        # graph, so only finish_no_backward_iter drains its scratch pad.
        self.assertTrue(torch.is_grad_enabled())
        output = emb(indices, offsets)
        self.assertIsNone(output.grad_fn)
        self.assertFalse(output.requires_grad)
        self.assertEqual(len(emb.ssd_scratch_pad_eviction_data), 1)
        self.assertEqual(len(emb._sp_indices_gpu), 1)
        emb.finish_no_backward_iter()
        self.assertEqual(len(emb.ssd_scratch_pad_eviction_data), 0)
        self.assertEqual(len(emb._sp_indices_gpu), 0)

        emb._no_backward_lookup = False
        with torch.no_grad():
            emb(indices, offsets)
        with self.assertRaisesRegex(AssertionError, "requires _no_backward_lookup"):
            emb.locate_current_iter_rows(row_ids)
        self.assertEqual(len(emb._sp_indices_gpu), 0)

    @staticmethod
    def _half_overlapping_batches(
        E: int, T: int, rows_per_table: int, num_batches: int
    ) -> list[torch.Tensor]:
        """Batches of unique ids per table, each sharing half its ids with
        the previous batch."""
        batches: list[torch.Tensor] = []
        prev: list[torch.Tensor] | None = None
        for _ in range(num_batches):
            per_table = []
            for t in range(T):
                ids = torch.randperm(E)[:rows_per_table]
                if prev is not None:
                    keep = prev[t][
                        torch.randperm(rows_per_table)[: rows_per_table // 2]
                    ]
                    rest = ids[~torch.isin(ids, keep)][: rows_per_table - keep.numel()]
                    if rest.numel() < rows_per_table - keep.numel():
                        rest = torch.randperm(E)
                        rest = rest[~torch.isin(rest, keep)][
                            : rows_per_table - keep.numel()
                        ]
                    ids = torch.cat([keep, rest])[torch.randperm(rows_per_table)]
                per_table.append(ids)
            prev = per_table
            batches.append(torch.cat(per_table).cuda())
        return batches

    def _run_no_backward_pipelined_rmw_loop(
        self,
        emb: SSDTableBatchedEmbeddingBags,
        ref: torch.Tensor,
        T: int,
        B: int,
        L: int,
        num_iters: int,
        skip_iters: set[int],
    ) -> int:
        """
        No-backward iterations under a prefetch pipeline, in torchrec's
        order: the next batch is prefetched on its own stream after this
        batch's lookup and before its read-modify-write. Consecutive batches
        share half their rows, so that prefetch moves rows out of the
        pending scratch pad. Every lookup must see all earlier writes.
        Skipped iterations are drained by the prefetch after the next one.
        Returns how many rows were written through the next iteration's
        scratch pad.
        """
        E = ref.size(0) // T
        D = ref.size(1)
        offsets = torch.arange(0, T * B + 1, dtype=torch.long, device="cuda") * L
        table_offsets = torch.arange(T, device="cuda").repeat_interleave(B * L) * E
        batches = self._half_overlapping_batches(E, T, B * L, num_iters)
        prefetch_stream = torch.cuda.Stream()
        forward_stream = torch.cuda.current_stream()

        def prefetch(it: int) -> None:
            with torch.cuda.stream(prefetch_stream):
                emb.prefetch(batches[it], offsets, forward_stream=forward_stream)

        expected_drains = emb._no_backward_drain_count
        redirected = 0
        prefetch(0)
        for it in range(num_iters):
            forward_stream.wait_stream(prefetch_stream)
            linear_ids = batches[it] + table_offsets
            with torch.no_grad():
                output = emb(batches[it], offsets)
            torch.testing.assert_close(output.view(-1, D).float(), ref[linear_ids])
            token = emb.current_no_backward_iter()
            if it + 1 < num_iters:
                prefetch(it + 1)
                if it - 1 in skip_iters:
                    expected_drains += 1
            self.assertEqual(emb._no_backward_drain_count, expected_drains)
            if it in skip_iters:
                continue
            row_ids = torch.unique(linear_ids)
            l1_locs, sp_locs, hit_mask = emb.locate_current_iter_rows(row_ids, token)
            if it - 1 in skip_iters and it + 1 >= num_iters:
                # No later prefetch drained the skipped iteration: this
                # update's locate did.
                expected_drains += 1
            self.assertEqual(emb._no_backward_drain_count, expected_drains)
            self.assertTrue(hit_mask.all().item())
            if emb._located_next_pad is not None:
                redirected += int((sp_locs >= emb._located_split).sum().item())
            rows = emb.read_current_iter_rows(l1_locs, sp_locs)
            torch.testing.assert_close(rows[:, :D].float(), ref[row_ids])
            new_rows = rows[:, :D] + 0.01 * torch.randn_like(rows[:, :D])
            emb.write_current_iter_rows(l1_locs, sp_locs, new_rows)
            ref[row_ids] = new_rows.float()
            emb.finish_no_backward_iter(token)

        while len(emb.ssd_scratch_pad_eviction_data) > 0:
            emb.finish_no_backward_iter()
        # Every L1 line a prefetch locked was unlocked by its finish.
        self.assertEqual(int(emb.lxu_cache_locking_counter.sum().item()), 0)
        self.assertEqual(len(emb.ssd_location_update_data), 0)
        emb.flush()
        weights = emb.debug_split_embedding_weights()
        for t in range(T):
            torch.testing.assert_close(
                weights[t].float().cuda(), ref[t * E : (t + 1) * E]
            )
        return redirected

    def test_no_backward_lookup_prefetch_pipeline(self) -> None:
        T, B, L = 2, 4, 4
        with patch.dict(os.environ):
            os.environ.pop(_INSERTED_ROWS_POOL_DEPTH_ENV_VAR, None)
            emb, ref = self._generate_no_backward_ssd_tbe(
                T, B, L, prefetch_pipeline=True
            )
        self.assertTrue(emb.prefetch_pipeline)
        num_iters = 60
        skip_iters = {it for it in range(num_iters) if it % 9 == 4}
        redirected = self._run_no_backward_pipelined_rmw_loop(
            emb, ref, T, B, L, num_iters, skip_iters
        )
        self.assertGreater(redirected, 0)
        # No two skipped iterations in a row: each is drained by the prefetch
        # after the next one or, for the last batches, by the next update.
        self.assertEqual(
            emb._no_backward_drain_count,
            len([it for it in skip_iters if it + 1 < num_iters]),
        )

        # Locations taken before the next prefetch are refused after it,
        # since that prefetch may have moved the rows.
        E = ref.size(0) // T
        offsets = torch.arange(0, T * B + 1, dtype=torch.long, device="cuda") * L
        ids = torch.cat([torch.randperm(E)[: B * L] for _ in range(T)]).cuda()
        row_ids = torch.unique(
            ids + torch.arange(T, device="cuda").repeat_interleave(B * L) * E
        )
        with torch.no_grad():
            emb(ids, offsets)
        l1_locs, sp_locs, _ = emb.locate_current_iter_rows(row_ids)
        emb.prefetch(ids, offsets)
        with self.assertRaisesRegex(AssertionError, "locate again"):
            emb.read_current_iter_rows(l1_locs, sp_locs)
        l1_locs, sp_locs, _ = emb.locate_current_iter_rows(row_ids)
        rows = emb.read_current_iter_rows(l1_locs, sp_locs)
        torch.testing.assert_close(rows[:, : ref.size(1)].float(), ref[row_ids])
        emb.finish_no_backward_iter()
        with torch.no_grad():
            emb(ids, offsets)
        emb.finish_no_backward_iter()
        self.assertEqual(int(emb.lxu_cache_locking_counter.sum().item()), 0)

        # A later iteration's update finishes that iteration, draining an
        # older one whose update was skipped (here without a locate).
        drains = emb._no_backward_drain_count
        with torch.no_grad():
            emb(ids, offsets)
        emb.prefetch(ids, offsets)
        with torch.no_grad():
            emb(ids, offsets)
        token = emb.current_no_backward_iter()
        self.assertEqual(len(emb.ssd_scratch_pad_eviction_data), 2)
        emb.finish_no_backward_iter(token)
        self.assertEqual(emb._no_backward_drain_count, drains + 1)
        self.assertEqual(len(emb.ssd_scratch_pad_eviction_data), 0)
        self.assertEqual(int(emb.lxu_cache_locking_counter.sum().item()), 0)
        with self.assertRaisesRegex(AssertionError, "no un-finished iteration"):
            emb.finish_no_backward_iter()

    def test_no_backward_lookup_prefetch_pipeline_with_inserted_rows_pool(
        self,
    ) -> None:
        # Pooled pads rotate while two iterations are pending: a reused slot
        # must never alias the pending pad or the next one.
        T, B, L = 2, 4, 4
        with patch.dict(os.environ, {_INSERTED_ROWS_POOL_DEPTH_ENV_VAR: "4"}):
            emb, ref = self._generate_no_backward_ssd_tbe(
                T, B, L, prefetch_pipeline=True
            )
        self.assertEqual(emb._inserted_rows_pool_depth, 4)
        num_iters = 40
        skip_iters = {it for it in range(num_iters) if it % 7 == 3}
        redirected = self._run_no_backward_pipelined_rmw_loop(
            emb, ref, T, B, L, num_iters, skip_iters
        )
        self.assertGreater(redirected, 0)
        self.assertEqual(len(emb._inserted_rows_pool), 4)

    def test_start_no_backward_lookup_prefetch_pipeline(self) -> None:
        # A train pipeline fills before the no-backward user's first forward:
        # one plain prefetch and lookup run before no-backward lookups start.
        T, B, L = 2, 4, 4
        with patch.dict(os.environ):
            os.environ.pop(_INSERTED_ROWS_POOL_DEPTH_ENV_VAR, None)
            emb, ref = self._generate_no_backward_ssd_tbe(
                T, B, L, prefetch_pipeline=True
            )
        emb._no_backward_lookup = False
        E = ref.size(0) // T
        offsets = torch.arange(0, T * B + 1, dtype=torch.long, device="cuda") * L
        ids = torch.cat([torch.randperm(E)[: B * L] for _ in range(T)]).cuda()
        emb.prefetch(ids, offsets)
        with torch.no_grad():
            emb(ids, offsets)
        self.assertGreater(int(emb.lxu_cache_locking_counter.sum().item()), 0)
        self.assertEqual(emb.start_no_backward_lookup(), 1)
        self.assertEqual(emb.start_no_backward_lookup(), 0)
        self.assertTrue(emb._no_backward_lookup)
        self.assertEqual(int(emb.lxu_cache_locking_counter.sum().item()), 0)
        self.assertEqual(len(emb.ssd_scratch_pad_eviction_data), 0)
        self.assertEqual(len(emb.ssd_scratch_pads), 0)
        redirected = self._run_no_backward_pipelined_rmw_loop(
            emb, ref, T, B, L, 20, set()
        )
        self.assertGreater(redirected, 0)

    def test_no_backward_lookup_with_inserted_rows_pool(self) -> None:
        T, B, L = 2, 8, 8
        depth = 4
        with patch.dict(os.environ, {_INSERTED_ROWS_POOL_DEPTH_ENV_VAR: str(depth)}):
            emb, ref = self._generate_no_backward_ssd_tbe(T, B, L)
        self.assertEqual(emb._inserted_rows_pool_depth, depth)

        orig_get_scratch = emb._get_inserted_rows_scratch
        acquisitions: list[tuple[int, bool]] = []

        def _get_scratch(num_rows: int) -> tuple[torch.Tensor, bool]:
            pad, reused = orig_get_scratch(num_rows)
            acquisitions.append((pad.untyped_storage().data_ptr(), reused))
            return pad, reused

        num_iters = 3 * depth
        # With depth >= 3 a drained pad is never the slot being handed
        # out, so this does not pin the drain-before-acquire ordering.
        with patch.object(emb, "_get_inserted_rows_scratch", _get_scratch):
            self._run_no_backward_rmw_loop(
                emb, ref, T, B, L, num_iters, skip_iters={2, depth + 2}
            )

        self.assertEqual(emb._no_backward_drain_count, 2)
        self.assertEqual(len(acquisitions), num_iters)
        # Forwards run under no_grad: pads are still pooled and reused from
        # the (depth + 1)-th prefetch on, cycling through the same storage.
        self.assertEqual(
            [r for (_, r) in acquisitions],
            [False] * depth + [True] * (num_iters - depth),
        )
        for i in range(num_iters - depth):
            self.assertEqual(acquisitions[i][0], acquisitions[i + depth][0])
        self.assertEqual(len(emb._inserted_rows_pool), depth)

    def _no_backward_union_lookup(
        self,
        emb: SSDTableBatchedEmbeddingBags,
        local_ids: list[torch.Tensor],
        peer_ids: list[torch.Tensor],
        E: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Union lookup of local and peer ids: one no_grad forward over
        cat(local, peer) per table (one bag per table) whose peer outputs
        are discarded. Returns (local outputs, local linear ids, sorted
        unique union linear ids, iteration token).
        """
        segments = [torch.cat([lo, pe]) for lo, pe in zip(local_ids, peer_ids)]
        lengths = torch.tensor([s.numel() for s in segments], dtype=torch.long)
        offsets = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)])
        is_local = torch.cat(
            [
                torch.arange(lo.numel() + pe.numel()) < lo.numel()
                for lo, pe in zip(local_ids, peer_ids)
            ]
        ).cuda()
        indices = torch.cat(segments).long().cuda()
        linear_ids = (
            indices
            + (torch.arange(len(segments)).repeat_interleave(lengths) * E).cuda()
        )
        with torch.no_grad():
            output = emb(indices, offsets.cuda())
        self.assertEqual(len(emb.ssd_scratch_pad_eviction_data), 1)
        self.assertEqual(len(emb._sp_indices_gpu), 1)
        token = emb.current_no_backward_iter()
        return output[is_local], linear_ids[is_local], torch.unique(linear_ids), token

    def test_no_backward_union_lookup_writes_peer_rows(self) -> None:
        """
        Rows looked up only to be written (peer ids whose outputs are
        discarded) are located in L1 or this iteration's scratch pad, and
        their writes persist: read back by the next lookup and by
        debug_split_embedding_weights.
        """
        T, n_local, n_peer, n_overlap = 2, 24, 24, 6
        with patch.dict(os.environ):
            os.environ.pop(_INSERTED_ROWS_POOL_DEPTH_ENV_VAR, None)
            # One cache set (32 slots): the ~T * (n_local + n_peer -
            # n_overlap - 4) unique union rows per batch overflow L1, so
            # peer-only rows land in both L1 and the SP.
            emb, ref = self._generate_no_backward_ssd_tbe(T, 1, n_local + n_peer)
        E = ref.size(0) // T
        D = ref.size(1)
        empty = torch.empty(0, dtype=torch.long)
        num_iters = 24
        skip_iters = {7, 16}
        local_empty_iters = {5, 13}
        both_empty_iters = {9, 10}
        flush_check_iter = 11
        device = torch.device(torch.accelerator.current_accelerator() or "cuda")
        # Peer-only rows written in the previous iteration.
        written_peer_only = torch.empty(0, dtype=torch.long, device=device)
        peer_l1_hits = 0
        peer_sp_hits = 0
        carried_rows = 0
        for it in range(num_iters):
            local_ids: list[torch.Tensor] = []
            peer_ids: list[torch.Tensor] = []
            for t in range(T):
                if it in both_empty_iters:
                    local_ids.append(empty)
                    peer_ids.append(empty)
                    continue
                # Peer-only rows written last iteration are looked up locally
                # now; duplicates within and across the two halves.
                prev = written_peer_only[
                    (written_peer_only >= t * E) & (written_peer_only < (t + 1) * E)
                ]
                lo = torch.cat(
                    [prev[:8].cpu() - t * E, torch.randint(0, E, (n_local - 8,))]
                )
                lo[1] = lo[0]
                fresh = torch.randint(0, E, (n_peer - n_overlap - 4,))
                peer_ids.append(torch.cat([lo[:n_overlap], fresh, fresh[:4]]))
                local_ids.append(
                    empty if it in local_empty_iters or (it == 20 and t == 0) else lo
                )

            output, local_lin, union, token = self._no_backward_union_lookup(
                emb, local_ids, peer_ids, E
            )
            torch.testing.assert_close(output.view(-1, D).float(), ref[local_lin])
            carried_rows += int(torch.isin(local_lin, written_peer_only).sum().item())

            l1_locs, sp_locs, hit_mask = emb.locate_current_iter_rows(union, token)
            self.assertTrue(hit_mask.all().item())
            sp_indices, sp_count, _ = emb._sp_indices_gpu[0]
            sp_ids = sp_indices[: int(sp_count.item())]
            in_l1 = torch.isin(union, emb.lxu_cache_state.view(-1))
            in_sp = torch.isin(union, sp_ids)
            self.assertTrue(torch.equal(l1_locs != -1, in_l1))
            self.assertTrue(torch.equal(sp_locs != -1, in_sp & ~in_l1))
            peer_only = ~torch.isin(union, local_lin)
            peer_l1_hits += int((peer_only & in_l1).sum().item())
            peer_sp_hits += int((peer_only & (sp_locs != -1)).sum().item())

            rows = emb.read_current_iter_rows(l1_locs, sp_locs)
            torch.testing.assert_close(rows[:, :D].float(), ref[union])
            if it in skip_iters:
                written_peer_only = written_peer_only[:0]
                continue
            new_rows = rows[:, :D] + 0.01 * torch.randn_like(rows[:, :D])
            emb.write_current_iter_rows(l1_locs, sp_locs, new_rows)
            ref[union] = new_rows.float()
            emb.finish_no_backward_iter()
            self.assertEqual(len(emb.ssd_scratch_pad_eviction_data), 0)
            self.assertEqual(len(emb._sp_indices_gpu), 0)
            written_peer_only = union[peer_only]

            if it == flush_check_iter:
                emb.flush()
                weights = emb.debug_split_embedding_weights()
                for t in range(T):
                    torch.testing.assert_close(
                        weights[t].float().cuda(), ref[t * E : (t + 1) * E]
                    )

        # peer_l1_hits may include rows already resident in L1 before the
        # lookup; peer_sp_hits are inserted by this iteration's lookup.
        self.assertGreater(peer_l1_hits, 0)
        self.assertGreater(peer_sp_hits, 0)
        self.assertGreater(carried_rows, 0)
        self.assertEqual(emb._no_backward_drain_count, len(skip_iters))
        emb.flush()
        weights = emb.debug_split_embedding_weights()
        for t in range(T):
            torch.testing.assert_close(
                weights[t].float().cuda(), ref[t * E : (t + 1) * E]
            )

    def test_no_backward_union_lookup_replicas_match(self) -> None:
        """
        Two replicas with constant init look up the same union in swapped
        local/peer order and write the same function of the rows read: the
        rows read, and the final tables, are bitwise identical.
        """
        T, D, E, n, n_overlap = 2, 32, 1000, 24, 8
        init_value = 0.05
        empty = torch.empty(0, dtype=torch.long)
        device = torch.device(torch.accelerator.current_accelerator() or "cuda")
        for bulk_init_chunk_size in (0, 1 << 20):
            with self.subTest(bulk_init_chunk_size=bulk_init_chunk_size), patch.dict(
                os.environ
            ):
                os.environ.pop(_INSERTED_ROWS_POOL_DEPTH_ENV_VAR, None)
                replicas = [
                    SSDTableBatchedEmbeddingBags(
                        embedding_specs=[(E, D)] * T,
                        feature_table_map=list(range(T)),
                        ssd_storage_directory=tempfile.mkdtemp(),
                        cache_sets=1,
                        ssd_uniform_init_lower=init_value,
                        ssd_uniform_init_upper=init_value,
                        pooling_mode=PoolingMode.NONE,
                        stochastic_rounding=False,
                        bounds_check_mode=BoundsCheckMode.WARNING,
                        l2_cache_size=8,
                        bulk_init_chunk_size=bulk_init_chunk_size,
                    ).cuda()
                    for _ in range(2)
                ]
                for emb in replicas:
                    self.assertTrue(emb.training)
                    self.assertIsNone(emb._inserted_rows_pool_depth)
                    emb._no_backward_lookup = True
                ref = torch.full((T * E, D), init_value, device=device)
                for it in range(8):
                    ids_a: list[torch.Tensor] = []
                    ids_b: list[torch.Tensor] = []
                    for _ in range(T):
                        a = torch.randint(0, E, (n,))
                        b = torch.cat([a[:n_overlap], torch.randint(0, E, (n,))])
                        ids_a.append(empty if it in (2, 5) else a)
                        ids_b.append(empty if it == 5 else b)
                    reads: list[torch.Tensor] = []
                    unions: list[torch.Tensor] = []
                    writes: list[torch.Tensor] = []
                    for emb, (lo, pe) in zip(
                        replicas, [(ids_a, ids_b), (ids_b, ids_a)]
                    ):
                        output, local_lin, union, token = (
                            self._no_backward_union_lookup(emb, lo, pe, E)
                        )
                        torch.testing.assert_close(
                            output.view(-1, D).float(), ref[local_lin]
                        )
                        l1_locs, sp_locs, hit_mask = emb.locate_current_iter_rows(
                            union, token
                        )
                        self.assertTrue(hit_mask.all().item())
                        rows = emb.read_current_iter_rows(l1_locs, sp_locs)[:, :D]
                        new_rows = 0.5 * rows + 1e-4 * union.unsqueeze(1).float()
                        emb.write_current_iter_rows(l1_locs, sp_locs, new_rows)
                        emb.finish_no_backward_iter()
                        reads.append(rows)
                        unions.append(union)
                        writes.append(new_rows)
                    self.assertTrue(torch.equal(unions[0], unions[1]))
                    self.assertTrue(torch.equal(reads[0], reads[1]))
                    self.assertTrue(torch.equal(writes[0], writes[1]))
                    torch.testing.assert_close(reads[0].float(), ref[unions[0]])
                    ref[unions[0]] = writes[0].float()
                weights: list[list[torch.Tensor]] = []
                for emb in replicas:
                    emb.flush()
                    weights.append(emb.debug_split_embedding_weights())
                for t in range(T):
                    self.assertTrue(torch.equal(weights[0][t], weights[1][t]))
                    torch.testing.assert_close(
                        weights[0][t].float().cuda(), ref[t * E : (t + 1) * E]
                    )


@unittest.skipIf(*running_in_oss)
@unittest.skipIf(*gpu_unavailable)
class InsertedRowsScratchPoolTest(SSDSplitTableBatchedEmbeddingsTestCommon):
    def _generate_ssd_emb(self) -> SSDTableBatchedEmbeddingBags:
        emb, _ = self.generate_ssd_tbes(
            2,  # T
            8,  # D
            4,  # B
            4,  # log_E
            4,  # L
            False,  # weighted
            optimizer=OptimType.PARTIAL_ROWWISE_ADAM,
        )
        return emb

    def test_pool_env_parsing(self) -> None:
        cases = [
            ("4", 4),
            ("3", 3),
            ("100", 100),
            ("2", None),
            ("1", None),
            ("0", None),
            ("-3", None),
            ("abc", None),
            ("4.5", None),
            ("", None),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                with patch.dict(os.environ, {_INSERTED_ROWS_POOL_DEPTH_ENV_VAR: raw}):
                    self.assertEqual(_inserted_rows_pool_depth_from_env(), expected)
        with patch.dict(os.environ):
            os.environ.pop(_INSERTED_ROWS_POOL_DEPTH_ENV_VAR, None)
            self.assertIsNone(_inserted_rows_pool_depth_from_env())
        for raw, expected in [
            ("1", 1.0),
            ("1.25", 1.25),
            ("2", 2.0),
            ("4", 4.0),
            ("", _DEFAULT_INSERTED_ROWS_POOL_RESIZE_FACTOR),
        ]:
            with self.subTest(resize_factor=raw):
                with patch.dict(
                    os.environ, {_INSERTED_ROWS_POOL_RESIZE_FACTOR_ENV_VAR: raw}
                ):
                    self.assertEqual(
                        _inserted_rows_pool_resize_factor_from_env(), expected
                    )
        for raw in ("4.01", "5", "1e308", "0.99", "0", "-2", "abc", "inf", "nan"):
            with self.subTest(resize_factor=raw):
                with patch.dict(
                    os.environ, {_INSERTED_ROWS_POOL_RESIZE_FACTOR_ENV_VAR: raw}
                ), self.assertRaisesRegex(ValueError, r"in \[1, 4\]"):
                    _inserted_rows_pool_resize_factor_from_env()
        with patch.dict(os.environ):
            os.environ.pop(_INSERTED_ROWS_POOL_RESIZE_FACTOR_ENV_VAR, None)
            self.assertEqual(
                _inserted_rows_pool_resize_factor_from_env(),
                _DEFAULT_INSERTED_ROWS_POOL_RESIZE_FACTOR,
            )

    def test_pool_resize_factor_env_at_construction(self) -> None:
        # An invalid factor fails the construction of a pooled TBE; without
        # the pool the factor is not read.
        with patch.dict(
            os.environ,
            {
                _INSERTED_ROWS_POOL_DEPTH_ENV_VAR: "4",
                _INSERTED_ROWS_POOL_RESIZE_FACTOR_ENV_VAR: "0.5",
            },
        ), self.assertRaisesRegex(ValueError, r"in \[1, 4\]"):
            self._generate_ssd_emb()
        with patch.dict(os.environ, {_INSERTED_ROWS_POOL_RESIZE_FACTOR_ENV_VAR: "0.5"}):
            os.environ.pop(_INSERTED_ROWS_POOL_DEPTH_ENV_VAR, None)
            emb = self._generate_ssd_emb()
        self.assertIsNone(emb._inserted_rows_pool_depth)
        self.assertEqual(
            emb._inserted_rows_pool_resize_factor,
            _DEFAULT_INSERTED_ROWS_POOL_RESIZE_FACTOR,
        )
        with patch.dict(
            os.environ,
            {
                _INSERTED_ROWS_POOL_DEPTH_ENV_VAR: "4",
                _INSERTED_ROWS_POOL_RESIZE_FACTOR_ENV_VAR: "1.5",
            },
        ):
            emb = self._generate_ssd_emb()
        self.assertEqual(emb._inserted_rows_pool_resize_factor, 1.5)

    def test_pool_env_unset_uses_fresh_pads(self) -> None:
        with patch.dict(os.environ):
            os.environ.pop(_INSERTED_ROWS_POOL_DEPTH_ENV_VAR, None)
            emb = self._generate_ssd_emb()
        self.assertTrue(emb.training)
        self.assertIsNone(emb._inserted_rows_pool_depth)
        n = 16
        p1, r1 = emb._get_inserted_rows_scratch(n)
        p2, r2 = emb._get_inserted_rows_scratch(n)
        self.assertFalse(r1)
        self.assertFalse(r2)
        self.assertNotEqual(
            p1.untyped_storage().data_ptr(), p2.untyped_storage().data_ptr()
        )
        self.assertEqual(len(emb._inserted_rows_pool), 0)
        self.assertEqual(emb._inserted_rows_pool_fallback_count, 0)

    def test_pool_env_invalid_uses_fresh_pads(self) -> None:
        for raw in ("1", "2", "abc"):
            with self.subTest(raw=raw):
                with patch.dict(os.environ, {_INSERTED_ROWS_POOL_DEPTH_ENV_VAR: raw}):
                    emb = self._generate_ssd_emb()
                self.assertIsNone(emb._inserted_rows_pool_depth)
                n = 16
                p1, r1 = emb._get_inserted_rows_scratch(n)
                p2, r2 = emb._get_inserted_rows_scratch(n)
                self.assertFalse(r1)
                self.assertFalse(r2)
                self.assertNotEqual(
                    p1.untyped_storage().data_ptr(),
                    p2.untyped_storage().data_ptr(),
                )
                self.assertEqual(len(emb._inserted_rows_pool), 0)

    def test_pool_depth_three_rotor(self) -> None:
        with patch.dict(os.environ, {_INSERTED_ROWS_POOL_DEPTH_ENV_VAR: "3"}):
            emb = self._generate_ssd_emb()
        self.assertEqual(emb._inserted_rows_pool_depth, 3)
        n = 16
        got = [emb._get_inserted_rows_scratch(n) for _ in range(7)]
        pads = [p for (p, _) in got]
        # First pass fills the slots (fresh), then every slot is reused.
        self.assertEqual([r for (_, r) in got], [False] * 3 + [True] * 4)
        for i in range(4):
            self.assertEqual(
                pads[i].untyped_storage().data_ptr(),
                pads[i + 3].untyped_storage().data_ptr(),
            )
        self.assertEqual(len(emb._inserted_rows_pool), 3)

    @given(
        depth=st.integers(min_value=3, max_value=8),
        resize_factor=st.floats(
            min_value=1.0, max_value=_MAX_INSERTED_ROWS_POOL_RESIZE_FACTOR
        ),
        requests=st.lists(
            st.integers(min_value=1, max_value=512), min_size=8, max_size=32
        ),
    )
    # Factor 1 (the default): a grown slot is exactly its request.
    @example(depth=4, resize_factor=1.0, requests=[16, 8, 24, 8, 8, 8, 8, 9])
    # A fractional size rounds up: 1.5 x 17 = 25.5 -> 26.
    @example(depth=3, resize_factor=1.5, requests=[17] * 4)
    # Constant requests give every slot the factor times the request at any
    # depth (eight 5,120-row slots): no compounding across slots.
    @example(depth=8, resize_factor=1.25, requests=[4096] * 16)
    @settings(verbosity=Verbosity.verbose, max_examples=10, deadline=None)
    def test_pool_rotor_growth_empty_and_eval(
        self, depth: int, resize_factor: float, requests: list[int]
    ) -> None:
        # Rotor semantics of _get_inserted_rows_scratch: request i takes slot
        # i % depth and gets the request's rows of that slot; a slot grows only
        # when it is smaller than the request, to ceil(factor x request), and
        # a reuse leaves every slot as it was, so no slot exceeds the factor
        # times the largest request. Empty requests are safe, and eval always
        # takes a fresh pad (no fence).
        with patch.dict(
            os.environ,
            {
                _INSERTED_ROWS_POOL_DEPTH_ENV_VAR: str(depth),
                _INSERTED_ROWS_POOL_RESIZE_FACTOR_ENV_VAR: str(resize_factor),
            },
        ):
            emb = self._generate_ssd_emb()
        self.assertTrue(emb.training)
        self.assertEqual(emb._inserted_rows_pool_depth, depth)
        self.assertEqual(emb._inserted_rows_pool_resize_factor, resize_factor)

        def slots() -> list[tuple[int, int]]:
            return [
                (p.size(0), p.untyped_storage().data_ptr())
                for p in emb._inserted_rows_pool
            ]

        for i, n in enumerate(requests):
            idx = i % depth
            before = slots()
            pad, reused = emb._get_inserted_rows_scratch(n)
            after = slots()
            self.assertEqual(pad.shape, (n, emb.cache_row_dim))
            self.assertEqual(pad.untyped_storage().data_ptr(), after[idx][1])
            self.assertEqual(reused, idx < len(before) and before[idx][0] >= n)
            if reused:
                self.assertEqual(after, before)
            else:
                self.assertEqual(after[idx][0], math.ceil(n * resize_factor))
                self.assertEqual(
                    after[:idx] + after[idx + 1 :], before[:idx] + before[idx + 1 :]
                )
            largest = math.ceil(max(requests[: i + 1]) * resize_factor)
            for size, _ in after:
                self.assertLessEqual(size, largest)
        self.assertEqual(len(emb._inserted_rows_pool), depth)
        # Empty requests are safe.
        empty, empty_reused = emb._get_inserted_rows_scratch(0)
        self.assertEqual(empty.numel(), 0)
        # A zero-row narrow still aliases pooled storage.
        self.assertTrue(empty_reused)
        # Eval bypasses the pool: fresh storage every call.
        emb.eval()
        e1, re1 = emb._get_inserted_rows_scratch(16)
        e2, re2 = emb._get_inserted_rows_scratch(16)
        self.assertFalse(re1)
        self.assertFalse(re2)
        self.assertNotEqual(
            e1.untyped_storage().data_ptr(), e2.untyped_storage().data_ptr()
        )
        self.assertEqual(len(emb._inserted_rows_pool), depth)

    def _generate_pipeline_ssd_tbes(
        self, depth: str = "3"
    ) -> tuple[SSDTableBatchedEmbeddingBags, list[torch.nn.EmbeddingBag]]:
        with patch.dict(os.environ, {_INSERTED_ROWS_POOL_DEPTH_ENV_VAR: depth}):
            emb, emb_ref = self.generate_ssd_tbes(
                2,  # T
                8,  # D
                4,  # B
                4,  # log_E
                4,  # L
                False,  # weighted
                optimizer=OptimType.PARTIAL_ROWWISE_ADAM,
                stochastic_rounding=False,
                prefetch_pipeline=True,
            )
        return (emb, emb_ref)

    def test_pool_reuse_gated_fence_and_later_wait(self) -> None:
        # The early sp_evict fence fires only when the acquired pad is
        # actually reused: a reused pad's lookup write must have a
        # preceding wait in the same prefetch, while a fresh pad's lookup
        # must overlap the previous eviction (no preceding wait) and take
        # the later fence instead. The loop runs canonical pipeline order
        # (prefetch_0 primes the queue, then forward_i -> prefetch_{i+1}
        # -> backward_i), so retention FIFOs hold live entries and the
        # pre-backward pointer repair runs while the next prefetch
        # overlaps, as in production. Slots still fill fresh (prefetches
        # 0-2), then reuse (prefetches 3+). Distinct batches keep cold
        # misses flowing so every prefetch acquires a pad and prefetches
        # >= 1 enter the lookup block.
        emb, _ = self._generate_pipeline_ssd_tbes(depth="3")
        # The pool must actually be armed or every assertion below is vacuous.
        self.assertEqual(emb._inserted_rows_pool_depth, 3)
        Es = [emb.embedding_specs[t][0] for t in range(2)]
        batches = [
            self.generate_inputs_(4, 4, Es, emb.feature_table_map) for _ in range(7)
        ]
        prefetch_stream = torch.cuda.Stream()
        forward_stream = torch.cuda.current_stream()
        # Per-prefetch segments keyed by prefetch index: ordering is
        # checked WITHIN the same prefetch (a global timeline would let
        # prefetch 0's wait mask prefetch 1's misordering). acquisitions
        # records the reuse flag per pad.
        timeline: list[tuple[int, str, int]] = []
        acquisitions: list[tuple[int, bool, int]] = []
        it = 0
        orig_wait = torch.cuda.Stream.wait_event
        orig_mis = torch.ops.fbgemm.masked_index_select
        orig_get = SSDTableBatchedEmbeddingBags._get_inserted_rows_scratch

        def wait_spy(
            stream: torch.cuda.Stream,
            event: torch.cuda.Event,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            if event is emb.ssd_event_sp_evict:
                timeline.append((it, "wait_sp_evict", 0))
            return orig_wait(stream, event, *args, **kwargs)

        def mis_spy(*args: Any, **kwargs: Any) -> Any:
            timeline.append((it, "mis", args[0].untyped_storage().data_ptr()))
            return orig_mis(*args, **kwargs)

        def get_spy(self_: Any, num_rows: int) -> tuple[torch.Tensor, bool]:
            pad, reused = orig_get(self_, num_rows)
            acquisitions.append((it, reused, pad.untyped_storage().data_ptr()))
            return pad, reused

        # Unpacked once: the pipelined loop consumes batch i's inputs for
        # forward/backward and batch i+1's for the overlapped prefetch.
        unpacked = [
            (indices, offsets, batch_size_per_feature_per_rank)
            for (
                _,
                _,
                indices,
                offsets,
                _,
                batch_size_per_feature_per_rank,
            ) in batches
        ]

        def do_prefetch(j: int) -> None:
            nonlocal it
            it = j
            timeline.append((j, "prefetch_begin", 0))
            indices, offsets, batch_size_per_feature_per_rank = unpacked[j]
            with torch.cuda.stream(prefetch_stream):
                emb.prefetch(
                    indices,
                    offsets,
                    forward_stream=forward_stream,
                    batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
                )

        with (
            patch.object(torch.cuda.Stream, "wait_event", wait_spy),
            patch("torch.ops.fbgemm.masked_index_select", mis_spy),
            patch.object(
                SSDTableBatchedEmbeddingBags, "_get_inserted_rows_scratch", get_spy
            ),
        ):
            do_prefetch(0)
            for i in range(len(batches) - 1):
                it = i
                timeline.append((i, "iter_begin", 0))
                indices, offsets, batch_size_per_feature_per_rank = unpacked[i]
                # Order forward behind prefetch, as the canonical pipeline
                # harness does: forward itself never waits on the prefetch
                # stream (only the pre-backward hook does), so without this
                # edge forward can read lxu_cache_ptrs/pad contents before
                # this prefetch is done. Per-iter UVA frees used to mask the
                # gap via their implicit device sync; with pads pooled, the
                # edge is required.
                forward_stream.wait_stream(prefetch_stream)
                output = emb(
                    indices,
                    offsets,
                    batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
                )
                do_prefetch(i + 1)
                it = i
                output.backward(torch.randn_like(output))
            torch.cuda.synchronize()

        # Loud if fencing was never reached at all.
        self.assertTrue(len(acquisitions) > 0)
        self.assertTrue(any(kind == "wait_sp_evict" for (_, kind, _) in timeline))
        fresh_seen = 0
        reused_seen = 0
        for t, reused, ptr in acquisitions:
            writes = [
                i
                for (i, (t2, kind, p)) in enumerate(timeline)
                if t2 == t and kind == "mis" and p == ptr
            ]
            if not writes:
                continue  # prefetch 0: no lookup block yet, nothing to order.
            first_write = writes[0]
            waits = [
                i
                for (i, (t2, kind, _)) in enumerate(timeline)
                if t2 == t and kind == "wait_sp_evict"
            ]
            if reused:
                reused_seen += 1
                self.assertTrue(
                    any(w < first_write for w in waits),
                    f"prefetch {t}: reused-pad lookup write"
                    " has no preceding sp_evict wait in the same prefetch",
                )
            else:
                fresh_seen += 1
                self.assertFalse(
                    any(w < first_write for w in waits),
                    f"prefetch {t}: fresh-pad lookup write"
                    " has an early sp_evict wait: overlap lost",
                )
                self.assertTrue(
                    any(w > first_write for w in waits),
                    f"prefetch {t}: fresh-pad lookup write"
                    " has no later sp_evict wait in the same prefetch",
                )
        # Both directions must actually be exercised.
        self.assertGreater(fresh_seen, 0)
        self.assertGreater(reused_seen, 0)
        emb.flush()

    def test_pool_kvzch_uses_fresh_pads(self) -> None:
        # Pooling is limited to non-ZCH TBEs on the SSD backend: KVZCH
        # tables, with or without embedding cache mode (where sp_evict is
        # never recorded), always take a fresh pad even when opted in.
        # NB: no optimizer kwarg: embedding cache mode requires the
        # default EXACT_ROWWISE_ADAGRAD (constructor assert).
        for embedding_cache_mode in (False, True):
            with self.subTest(embedding_cache_mode=embedding_cache_mode):
                with patch.dict(os.environ, {_INSERTED_ROWS_POOL_DEPTH_ENV_VAR: "4"}):
                    emb, _, _, _, _, _ = self.generate_kvzch_tbes(
                        2,  # T
                        8,  # D
                        4,  # B
                        4,  # log_E
                        4,  # L
                        False,  # weighted
                        embedding_cache_mode=embedding_cache_mode,
                    )
                self.assertTrue(emb.training)
                self.assertEqual(emb._embedding_cache_mode, embedding_cache_mode)
                self.assertEqual(emb._inserted_rows_pool_depth, 4)
                n = 16
                got = [emb._get_inserted_rows_scratch(n) for _ in range(5)]
                pads = [p for (p, _) in got]
                self.assertEqual([r for (_, r) in got], [False] * 5)
                # The same slot after `depth` acquisitions must not alias:
                # every call is a fresh pad.
                self.assertNotEqual(
                    pads[0].untyped_storage().data_ptr(),
                    pads[4].untyped_storage().data_ptr(),
                )
                self.assertEqual(len(emb._inserted_rows_pool), 0)

    def test_pool_pipeline_cache_routes_to_ring(self) -> None:
        # Routing lock: pipeline + cache mode must keep using the ring,
        # never the new pool.
        with patch.dict(os.environ, {_INSERTED_ROWS_POOL_DEPTH_ENV_VAR: "3"}):
            (
                emb,
                _,
                Es,
                _,
                bucket_offsets,
                bucket_sizes,
            ) = self.generate_kvzch_tbes(
                2,  # T
                8,  # D
                4,  # B
                4,  # log_E
                4,  # L
                False,  # weighted
                # NB: default optimizer: cache mode rejects PARTIAL_ROWWISE_ADAM.
                prefetch_pipeline=True,
                embedding_cache_mode=True,
            )
        # Env opted in: the ring, not the pool, must still serve
        # pipeline + cache mode.
        self.assertEqual(emb._inserted_rows_pool_depth, 3)
        batches = [
            self.generate_inputs_(
                4,
                4,
                Es,
                emb.feature_table_map,
                bucket_offsets=bucket_offsets,
                bucket_sizes=bucket_sizes,
                is_kv_tbes=True,
            )
            for _ in range(3)
        ]
        ring_calls: list[int] = []
        orig_ring = SSDTableBatchedEmbeddingBags._get_scratch_pad

        def ring_spy(self_: Any, *args: Any, **kwargs: Any) -> Any:
            ring_calls.append(1)
            return orig_ring(self_, *args, **kwargs)

        with patch.object(SSDTableBatchedEmbeddingBags, "_get_scratch_pad", ring_spy):
            for batch in batches:
                (
                    _,
                    _,
                    indices,
                    offsets,
                    _,
                    batch_size_per_feature_per_rank,
                ) = batch
                emb.prefetch(
                    indices,
                    offsets,
                    batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
                )
            torch.cuda.synchronize()
        self.assertTrue(len(ring_calls) > 0)
        self.assertEqual(len(emb._inserted_rows_pool), 0)

    def test_pool_no_grad_uses_fresh_pads(self) -> None:
        # self.training does not imply grad mode; a no_grad
        # forward has no bwd-hook drain, so it must not pool.
        with patch.dict(os.environ, {_INSERTED_ROWS_POOL_DEPTH_ENV_VAR: "4"}):
            emb = self._generate_ssd_emb()
        self.assertTrue(emb.training)
        self.assertEqual(emb._inserted_rows_pool_depth, 4)
        n = 16
        with torch.no_grad():
            got = [emb._get_inserted_rows_scratch(n) for _ in range(5)]
        pads = [p for (p, _) in got]
        self.assertEqual([r for (_, r) in got], [False] * 5)
        # Same slot after `depth` acquisitions must NOT alias: pre-fix it
        # does (pooled reuse), post-fix every call is a fresh pad.
        self.assertNotEqual(
            pads[0].untyped_storage().data_ptr(),
            pads[4].untyped_storage().data_ptr(),
        )
        self.assertEqual(len(emb._inserted_rows_pool), 0)

    def test_pool_lag_retained_slots_use_fresh_pads(self) -> None:
        # No_grad forwards in train mode append retention
        # entries no backward ever drains; resumed training must not
        # reuse a slot still held by the eviction FIFO. Raw forwards are
        # used (no ref comparison): lagged FIFO drains desync outputs
        # from the ref by design, in base behavior as well.
        with patch.dict(os.environ, {_INSERTED_ROWS_POOL_DEPTH_ENV_VAR: "3"}):
            emb, _ = self.generate_ssd_tbes(
                2,  # T
                8,  # D
                4,  # B
                4,  # log_E
                4,  # L
                False,  # weighted
                optimizer=OptimType.PARTIAL_ROWWISE_ADAM,
                stochastic_rounding=False,
            )
        # Pool armed: without the opt-in, every acquisition is fresh and
        # `violations == 0` below would pass vacuously pre-fix.
        self.assertEqual(emb._inserted_rows_pool_depth, 3)
        Es = [emb.embedding_specs[t][0] for t in range(2)]
        batches = [
            self.generate_inputs_(4, 4, Es, emb.feature_table_map) for _ in range(8)
        ]
        for batch in batches[:3]:
            (
                _,
                _,
                indices,
                offsets,
                _,
                batch_size_per_feature_per_rank,
            ) = batch
            emb.prefetch(
                indices,
                offsets,
                batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
            )
            with torch.no_grad():
                emb(
                    indices,
                    offsets,
                    batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
                )
        # Lag is real: three undrained retention entries.
        self.assertEqual(len(emb.ssd_scratch_pad_eviction_data), 3)
        acquired: list[tuple[int, bool]] = []
        orig_get = SSDTableBatchedEmbeddingBags._get_inserted_rows_scratch

        def get_spy(self_: Any, num_rows: int) -> tuple[torch.Tensor, bool]:
            pad, reused = orig_get(self_, num_rows)
            acquired.append((pad.untyped_storage().data_ptr(), reused))
            return pad, reused

        violations = 0
        observed = 0
        fresh_fallbacks = 0
        with patch.object(
            SSDTableBatchedEmbeddingBags, "_get_inserted_rows_scratch", get_spy
        ), self.assertLogs(level="WARNING") as logs:
            for batch in batches[3:]:
                (
                    _,
                    _,
                    indices,
                    offsets,
                    _,
                    batch_size_per_feature_per_rank,
                ) = batch
                fifo_before = {
                    entry[0].untyped_storage().data_ptr()
                    for entry in emb.ssd_scratch_pad_eviction_data
                }
                before = len(acquired)
                emb.prefetch(
                    indices,
                    offsets,
                    batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
                )
                if len(acquired) > before:
                    observed += 1
                    ptr, reused = acquired[-1]
                    if ptr in fifo_before:
                        violations += 1
                    pooled_ptrs = {
                        buf.untyped_storage().data_ptr()
                        for buf in emb._inserted_rows_pool
                    }
                    if ptr not in pooled_ptrs:
                        # Fresh pad while the pool is armed: this setup only
                        # reaches it via the retained-slot fallback (fills
                        # are appended to the pool above), which must report
                        # reused=False so the pad skips the early fence and
                        # keeps the later one.
                        fresh_fallbacks += 1
                        self.assertFalse(reused)
                output = emb(
                    indices,
                    offsets,
                    batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
                )
                output.backward(torch.randn_like(output))
        self.assertGreaterEqual(observed, 3)
        self.assertEqual(violations, 0)
        self.assertGreater(fresh_fallbacks, 0)
        self.assertEqual(emb._inserted_rows_pool_fallback_count, fresh_fallbacks)
        fallback_warnings = [
            r for r in logs.records if "_inserted_rows_pool_fallback_count" in r.msg
        ]
        self.assertEqual(len(fallback_warnings), 1)
        emb.flush()

    def test_pool_growth_while_slot_retained(self) -> None:
        # A slot that must grow while a retention FIFO still holds its old
        # buffer (no_grad forwards in train mode leave the entries undrained,
        # then a larger batch arrives) gets a new, larger buffer: reused=False
        # so it keeps the later fence, it is not a retained-slot fallback, and
        # the old buffer stays with its FIFO entry for the pending evict.
        with patch.dict(os.environ, {_INSERTED_ROWS_POOL_DEPTH_ENV_VAR: "3"}):
            emb = self._generate_ssd_emb()
        self.assertEqual(emb._inserted_rows_pool_depth, 3)
        Es = [emb.embedding_specs[t][0] for t in range(2)]

        def fifo_ptrs() -> set[int]:
            return {
                entry[0].untyped_storage().data_ptr()
                for entry in emb.ssd_scratch_pad_eviction_data
            }

        for _ in range(3):
            _, _, indices, offsets, _, _ = self.generate_inputs_(
                4, 4, Es, emb.feature_table_map
            )
            emb.prefetch(indices, offsets)
            with torch.no_grad():
                emb(indices, offsets)
        old_pad = emb._inserted_rows_pool[0]
        old_ptr = old_pad.untyped_storage().data_ptr()
        self.assertIn(old_ptr, fifo_ptrs())

        acquired: list[tuple[int, int, bool]] = []
        orig_get = SSDTableBatchedEmbeddingBags._get_inserted_rows_scratch

        def get_spy(self_: Any, num_rows: int) -> tuple[torch.Tensor, bool]:
            pad, reused = orig_get(self_, num_rows)
            acquired.append((num_rows, pad.untyped_storage().data_ptr(), reused))
            return pad, reused

        _, _, indices, offsets, _, _ = self.generate_inputs_(
            8, 4, Es, emb.feature_table_map
        )
        with patch.object(
            SSDTableBatchedEmbeddingBags, "_get_inserted_rows_scratch", get_spy
        ):
            emb.prefetch(indices, offsets)
        self.assertEqual(len(acquired), 1)
        num_rows, ptr, reused = acquired[0]
        self.assertGreater(num_rows, old_pad.size(0))
        self.assertFalse(reused)
        self.assertNotEqual(ptr, old_ptr)
        new_pad = emb._inserted_rows_pool[0]
        self.assertEqual(new_pad.untyped_storage().data_ptr(), ptr)
        self.assertEqual(
            new_pad.size(0),
            math.ceil(num_rows * emb._inserted_rows_pool_resize_factor),
        )
        self.assertIn(old_ptr, fifo_ptrs())
        self.assertEqual(emb._inserted_rows_pool_fallback_count, 0)
        with torch.no_grad():
            emb(indices, offsets)
        emb.flush()
