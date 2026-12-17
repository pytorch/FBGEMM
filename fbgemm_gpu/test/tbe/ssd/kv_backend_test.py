# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
# pyre-ignore-all-errors[3,6,56]

import gc
import math
import pickle
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import hypothesis.strategies as st
import numpy as np
import torch
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.tbe.ssd import SSDTableBatchedEmbeddingBags
from fbgemm_gpu.tbe.ssd.common import get_cache_assoc, pad4
from fbgemm_gpu.tbe.ssd.ssd_config import (
    EnrichmentPolicy,
    EnrichmentType,
    EvictionPolicy,
    KVFound,
    RowStoragePolicy,
)
from fbgemm_gpu.tbe.ssd.training import BackendType, KVZCHParams, RocksDBInfoLogLevel
from fbgemm_gpu.tbe.utils import round_up
from hypothesis import given, note, settings, Verbosity
from torch.overrides import TorchFunctionMode

from .. import common  # noqa E402
from ..common import gpu_unavailable, open_source, running_in_oss

if not open_source:
    from aiplatform.modelstore.checkpointing.utils.kv_tensor_metadata import (  # noqa F401
        generate_kvtensor_metadata,
    )


MAX_EXAMPLES = 100
WORLD_SIZE = 4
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

# Long enough (about a second on current GPUs) that work on another stream
# reliably runs while the held stream is still busy.
_STREAM_HOLD_CYCLES = 2_000_000_000

# Trigger and keep counts no test table reaches, so the table never evicts.
_NEVER_EVICT_ROWS = 10**7


def _write_counts(
    inserted: int = 0,
    overwritten: int = 0,
    skipped_existing: int = 0,
    skipped_zero: int = 0,
    rescored: int = 0,
) -> dict[str, int]:
    """The counts set_rows_with_feature_score returns."""
    return {
        "inserted": inserted,
        "overwritten": overwritten,
        "skipped_existing": skipped_existing,
        "skipped_zero": skipped_zero,
        "rescored": rescored,
    }


def _rocksdb_info_log_levels(ssd_directory: str) -> dict[str, str]:
    """The `info_log_level` of each RocksDB shard under `ssd_directory`, keyed
    by shard directory, from the newest OPTIONS file RocksDB wrote there."""
    levels: dict[str, str] = {}
    for options_file in sorted(Path(ssd_directory).rglob("OPTIONS-*")):
        for line in options_file.read_text().splitlines():
            key, _, value = line.strip().partition("=")
            if key == "info_log_level":
                levels[str(options_file.parent)] = value
    return levels


def _recase(name: str, casing: str | list[bool]) -> str:
    """`name` in `casing`: "lower", "upper" or "title", or a flag per character
    that is True for upper case."""
    if isinstance(casing, str):
        return getattr(name, casing)()
    return "".join(c.upper() if upper else c.lower() for c, upper in zip(name, casing))


class _HoldStreamBeforeFill(TorchFunctionMode):
    """Keeps the current stream busy just before ``target.fill_`` runs, so the
    fill is still pending when the caller returns unless the caller waits."""

    def __init__(self, target: torch.Tensor) -> None:
        super().__init__()
        self.target = target

    # pyre-ignore[2, 3]
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.fill_ and args and args[0] is self.target:
            torch.cuda._sleep(_STREAM_HOLD_CYCLES)
        return func(*args, **(kwargs or {}))


@unittest.skipIf(*running_in_oss)
@unittest.skipIf(*gpu_unavailable)
class SSDCheckpointTest(unittest.TestCase):
    def coordinated_maybe_evict(
        self, backend, step: int = 0, free_mem_bytes: int = 0
    ) -> None:
        """
        Single-rank stand-in for `EvictionCoordinator.maybe_trigger()`.

        The backend no longer self-triggers from `get()`: training drives
        eviction from the frontend so every rank starts a round on the same
        step. These tests exercise the backend directly, so they have to play
        the coordinator's part -- consult the same predicate, then force the
        round the way a globally agreed decision does.
        """
        wants, gate_open, _reading = backend.should_trigger_evict(step, free_mem_bytes)
        if wants and gate_open:
            backend.trigger_feature_evict(force=True)

    def generate_fbgemm_kv_backend(
        self,
        max_D: int,
        weight_precision: SparseType,
        enable_l2: bool = True,
        feature_dims: torch.Tensor | None = None,
        hash_size_cumsum: torch.Tensor | None = None,
        backend_type: BackendType = BackendType.SSD,
        flushing_block_size: int = 1000,
        ssd_directory: str | None = None,
        eviction_policy: EvictionPolicy | None = None,
        disable_random_init: bool = False,
        enable_blob_db: bool = False,
        backend_return_whole_row: bool = False,
        row_storage_config: object | None = None,
    ) -> object:
        if backend_type == BackendType.SSD:
            assert ssd_directory
            return torch.classes.fbgemm.EmbeddingRocksDBWrapper(
                ssd_directory,
                8,  # num_shards
                8,  # num_threads
                0,  # ssd_memtable_flush_period,
                0,  # ssd_memtable_flush_offset,
                4,  # ssd_l0_files_per_compact,
                max_D,
                0,  # ssd_rate_limit_mbps,
                1,  # ssd_size_ratio,
                8,  # ssd_compaction_trigger,
                536870912,  # 512MB ssd_write_buffer_size,
                8,  # ssd_max_write_buffer_num,
                -0.01,  # ssd_uniform_init_lower
                0.01,  # ssd_uniform_init_upper
                weight_precision.bit_rate(),  # row_storage_bitwidth
                0,  # ssd_block_cache_size_per_tbe
                True,  # use_passed_in_path
                l2_cache_size_gb=1 if enable_l2 else 0,
                enable_async_update=False,
                table_dims=feature_dims,
                hash_size_cumsum=hash_size_cumsum,
                flushing_block_size=flushing_block_size,
                disable_random_init=disable_random_init,
                enable_blob_db=enable_blob_db,
            )
        elif backend_type == BackendType.DRAM:
            eviction_config = None
            if eviction_policy:
                enable_eviction_for_feature_score_eviction_policy = (  # pytorch api in c++ doesn't support vertor<bool> convert to int here, 0: no_eviction 1: eviction
                    [
                        int(x)
                        for x in eviction_policy.enable_eviction_for_feature_score_eviction_policy
                    ]
                    if eviction_policy.enable_eviction_for_feature_score_eviction_policy
                    is not None
                    else None
                )
                eviction_config = torch.classes.fbgemm.FeatureEvictConfig(
                    eviction_policy.eviction_trigger_mode,  # eviction is disabled, 0: disabled, 1: iteration, 2: mem_util, 3: manual, 4: id count
                    eviction_policy.eviction_strategy,  # evict_trigger_strategy: 0: timestamp, 1: counter, 2: counter + timestamp, 3: feature l2 norm, 4: timestamp threshold 5: feature score
                    eviction_policy.eviction_step_intervals,  # trigger_step_interval if trigger mode is iteration
                    None,  # mem_util_threshold_in_GB if trigger mode is mem_util
                    eviction_policy.ttls_in_mins,  # ttls_in_mins for each table if eviction strategy is timestamp
                    eviction_policy.counter_thresholds,  # counter_thresholds for each table if eviction strategy is counter
                    eviction_policy.counter_decay_rates,  # counter_decay_rates for each table if eviction strategy is counter
                    eviction_policy.feature_score_counter_decay_rates,  # feature_score_counter_decay_rates for each table if eviction strategy is feature score
                    eviction_policy.training_id_eviction_trigger_count,  # training_id_eviction_trigger_count for each table
                    eviction_policy.training_id_keep_count,  # training_id_keep_count for each table
                    enable_eviction_for_feature_score_eviction_policy,  # no eviction setting for feature score eviction policy
                    eviction_policy.l2_weight_thresholds,  # l2_weight_thresholds for each table if eviction strategy is feature l2 norm
                    feature_dims.tolist() if feature_dims is not None else None,
                    eviction_policy.threshold_calculation_bucket_stride,  # threshold_calculation_bucket_stride if eviction strategy is feature score
                    eviction_policy.threshold_calculation_bucket_num,  # threshold_calculation_bucket_num if eviction strategy is feature score
                    eviction_policy.interval_for_insufficient_eviction_s,
                    eviction_policy.interval_for_sufficient_eviction_s,
                    eviction_policy.interval_for_feature_statistics_decay_s,
                )
            return torch.classes.fbgemm.DramKVEmbeddingCacheWrapper(
                max_D,  # num elements in value field, including weight, opt, etc
                -0.01,  # ssd_uniform_init_lower
                0.01,  # ssd_uniform_init_upper
                eviction_config,
                8,  # num_shards
                8,  # num_threads
                weight_precision.bit_rate(),  # row_storage_bitwidth
                table_dims=feature_dims,
                hash_size_cumsum=hash_size_cumsum,
                backend_return_whole_row=backend_return_whole_row,
                disable_random_init=disable_random_init,
                row_storage_config=row_storage_config,
            )
        elif backend_type == BackendType.DRAM_SSD:
            eviction_config = None
            if eviction_policy:
                enable_eviction_for_feature_score_eviction_policy = (
                    [
                        int(x)
                        for x in eviction_policy.enable_eviction_for_feature_score_eviction_policy
                    ]
                    if eviction_policy.enable_eviction_for_feature_score_eviction_policy
                    is not None
                    else None
                )
                eviction_config = torch.classes.fbgemm.FeatureEvictConfig(
                    eviction_policy.eviction_trigger_mode,
                    eviction_policy.eviction_strategy,
                    eviction_policy.eviction_step_intervals,
                    None,  # mem_util_threshold_in_GB
                    eviction_policy.ttls_in_mins,
                    eviction_policy.counter_thresholds,
                    eviction_policy.counter_decay_rates,
                    eviction_policy.feature_score_counter_decay_rates,
                    eviction_policy.training_id_eviction_trigger_count,
                    eviction_policy.training_id_keep_count,
                    enable_eviction_for_feature_score_eviction_policy,
                    eviction_policy.l2_weight_thresholds,
                    feature_dims.tolist() if feature_dims is not None else None,
                    eviction_policy.threshold_calculation_bucket_stride,
                    eviction_policy.threshold_calculation_bucket_num,
                    eviction_policy.interval_for_insufficient_eviction_s,
                    eviction_policy.interval_for_sufficient_eviction_s,
                    eviction_policy.interval_for_feature_statistics_decay_s,
                )
            # Create the composite DRAM+SSD wrapper. Mirror the production setup
            # in training.py: the wrapper builds its own internal RocksDB (L3 SSD
            # tier) from the ssd_path + RocksDB construction params. There is no
            # separate backend to wire in.
            assert ssd_directory
            return torch.classes.fbgemm.DramSsdKVEmbeddingCacheWrapper(
                max_D,
                -0.01,  # uniform_init_lower
                0.01,  # uniform_init_upper
                eviction_config,
                8,  # num_shards
                8,  # num_threads
                weight_precision.bit_rate(),  # row_storage_bitwidth
                table_dims=feature_dims,
                hash_size_cumsum=hash_size_cumsum,
                backend_return_whole_row=backend_return_whole_row,
                disable_random_init=disable_random_init,
                # SSD (RocksDB L3 tier) construction params
                ssd_path=ssd_directory,
                memtable_flush_period=0,
                memtable_flush_offset=0,
                l0_files_per_compact=4,
                rate_limit_mbps=0,
                size_ratio=1,
                compaction_ratio=8,
                write_buffer_size=536870912,  # 512MB
                max_write_buffer_num=8,
                block_cache_size=0,
                use_passed_in_path=True,
                l2_cache_size_gb=0,
                flushing_block_size=flushing_block_size,
            )

    def test_dram_should_trigger_evict_without_policy_is_neutral(self) -> None:
        backend = self.generate_fbgemm_kv_backend(
            max_D=4,
            weight_precision=SparseType.FP32,
            enable_l2=False,
            backend_type=BackendType.DRAM,
        )

        self.assertEqual(backend.should_trigger_evict(7, 0), (False, True, 0))

    def generate_fbgemm_kv_tbe(
        self,
        T: int,
        D: int,
        log_E: int,
        weights_precision: SparseType,
        mixed: bool,
        enable_l2: bool = True,
        ssd_rocksdb_shards: int = 1,
        kv_zch_params: KVZCHParams | None = None,
        backend_type: BackendType = BackendType.SSD,
        flushing_block_size: int = 1000,
    ) -> tuple[SSDTableBatchedEmbeddingBags, list[int], list[int]]:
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

        feature_table_map = list(range(T))
        emb = SSDTableBatchedEmbeddingBags(
            embedding_specs=[(E, D) for (E, D) in zip(Es, Ds)],
            feature_table_map=feature_table_map,
            ssd_storage_directory=tempfile.mkdtemp(),
            cache_sets=1,
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            weights_precision=weights_precision,
            l2_cache_size=1 if enable_l2 else 0,
            ssd_rocksdb_shards=ssd_rocksdb_shards,
            kv_zch_params=kv_zch_params,
            backend_type=backend_type,
            flushing_block_size=flushing_block_size,
        )
        return emb, Es, Ds

    @given(**default_st, do_flush=st.sampled_from([True, False]))
    @settings(**default_settings)
    def test_l2_flush(
        self,
        T: int,
        D: int,
        log_E: int,
        mixed: bool,
        weights_precision: SparseType,
        do_flush: bool,
    ) -> None:
        emb, Es, _ = self.generate_fbgemm_kv_tbe(
            T, D, log_E, weights_precision, mixed, flushing_block_size=1
        )
        indices = torch.arange(start=0, end=sum(Es))
        weights = torch.randn(
            indices.numel(), emb.cache_row_dim, dtype=weights_precision.as_dtype()
        )
        weights_from_l2 = torch.empty_like(weights)
        count = torch.as_tensor([indices.numel()])
        emb.ssd_db.set_cuda(indices, weights, count, 1)
        emb.ssd_db.get_cuda(indices.clone(), weights_from_l2, count)

        torch.cuda.synchronize()
        assert torch.equal(weights, weights_from_l2)

        weights_from_ssd = torch.empty_like(weights)
        if do_flush:
            emb.ssd_db.flush()
        emb.ssd_db.reset_l2_cache()
        emb.ssd_db.get_cuda(indices, weights_from_ssd, count)
        torch.cuda.synchronize()
        if do_flush:
            assert torch.equal(weights, weights_from_ssd)
        else:
            assert not torch.equal(weights, weights_from_ssd)

    @given(**default_st, enable_l2=st.sampled_from([True, False]))
    @settings(**default_settings)
    def test_l2_io(
        self,
        T: int,
        D: int,
        log_E: int,
        mixed: bool,
        weights_precision: SparseType,
        enable_l2: bool,
    ) -> None:
        emb, _, _ = self.generate_fbgemm_kv_tbe(
            T, D, log_E, weights_precision, mixed, enable_l2
        )
        E = int(10**log_E)
        num_rounds = 10
        N = E
        total_indices = torch.tensor([])

        indices = torch.as_tensor(
            np.random.choice(E, replace=False, size=(N,)), dtype=torch.int64
        )
        weights = torch.randn(
            indices.numel(), emb.cache_row_dim, dtype=weights_precision.as_dtype()
        )
        sub_N = N // num_rounds

        for _ in range(num_rounds):
            sub_indices = torch.as_tensor(
                np.random.choice(E, replace=False, size=(sub_N,)), dtype=torch.int64
            )
            sub_weights = weights[sub_indices, :]
            sub_weights_out = torch.empty_like(sub_weights)
            count = torch.as_tensor([sub_indices.numel()])
            emb.ssd_db.set_cuda(sub_indices, sub_weights, count, 1)
            emb.ssd_db.get_cuda(sub_indices.clone(), sub_weights_out, count)
            torch.cuda.synchronize()
            assert torch.equal(sub_weights, sub_weights_out)
            total_indices = torch.cat((total_indices, sub_indices))
        # dedup
        used_unique_indices = torch.tensor(
            list(set(total_indices.tolist())), dtype=torch.int64
        )
        stored_weights = weights[used_unique_indices, :]
        weights_out = torch.empty_like(stored_weights)
        count = torch.as_tensor([used_unique_indices.numel()])
        emb.ssd_db.get_cuda(used_unique_indices.clone(), weights_out, count)
        torch.cuda.synchronize()
        assert torch.equal(stored_weights, weights_out)

        emb.ssd_db.flush()
        emb.ssd_db.reset_l2_cache()
        weights_out = torch.empty_like(stored_weights)
        count = torch.as_tensor([used_unique_indices.numel()])
        emb.ssd_db.get_cuda(used_unique_indices.clone(), weights_out, count)
        torch.cuda.synchronize()
        assert torch.equal(stored_weights, weights_out)

    @given(**default_st)
    @settings(**default_settings)
    def test_l2_prefetch_compatibility(
        self,
        T: int,
        D: int,
        log_E: int,
        mixed: bool,
        weights_precision: SparseType,
    ) -> None:
        emb, _, _ = self.generate_fbgemm_kv_tbe(T, D, log_E, weights_precision, mixed)
        E = int(10**log_E)
        N = E
        indices = torch.as_tensor(
            np.random.choice(E, replace=False, size=(N,)), dtype=torch.int64
        )
        weights = torch.randn(N, emb.cache_row_dim, dtype=weights_precision.as_dtype())
        new_weights = weights + 1
        weights_out = torch.empty_like(weights)
        count = torch.as_tensor([E])
        emb.ssd_db.set(indices, weights, count)
        emb.ssd_db.wait_util_filling_work_done()

        event = threading.Event()
        get_sleep_ms = 50

        def trigger_get() -> None:
            event.set()
            emb.ssd_db.get(indices.clone(), weights_out, count, get_sleep_ms)

        def trigger_set() -> None:
            event.wait()
            time.sleep(
                get_sleep_ms / 1000.0 / 2
            )  # sleep half of the sleep time in get, making sure set is trigger after get but before get is done
            emb.ssd_db.set(indices, new_weights, count)

        thread1 = threading.Thread(target=trigger_get)
        thread2 = threading.Thread(target=trigger_set)
        thread1.start()
        thread2.start()
        thread1.join()
        thread2.join()
        assert torch.equal(weights, weights_out)
        emb.ssd_db.get(indices.clone(), weights_out, count)
        assert torch.equal(new_weights, weights_out)

    @given(**default_st)
    @settings(**default_settings)
    def test_l2_multiple_flush_at_same_train_iter(
        self,
        T: int,
        D: int,
        log_E: int,
        mixed: bool,
        weights_precision: SparseType,
    ) -> None:
        emb, _, _ = self.generate_fbgemm_kv_tbe(T, D, log_E, weights_precision, mixed)

        with patch.object(torch.cuda, "synchronize") as mock_calls:
            mock_calls.side_effect = None
            emb.flush()
            emb.flush()
            mock_calls.assert_called_once()
            mock_calls.reset_mock()

            emb.step += 1
            emb.flush()
            emb.step += 1
            emb.flush()
            self.assertEqual(mock_calls.call_count, 2)

    def test_active_snapshot_isolates_lookup_reads(self) -> None:
        """
        Read isolation for async checkpoint load, end to end through the
        pybind layer, plus the reason emptying L2 is not optional.

        The writes here use set_kv_to_storage, which is what the checkpoint
        loader reaches through KVTensorWrapper.set_range -> set_range_to_storage:
        it calls set_kv_db_async directly and so lands in rocksdb without
        touching L2. That matters. EmbeddingKVDB.set(), the training eviction
        path, writes through L2 instead, and using it here would populate the
        cache with the new rows and defeat the snapshot before rocksdb is ever
        consulted.
        """
        max_D = 16
        with tempfile.TemporaryDirectory() as ssd_directory:
            backend = self.generate_fbgemm_kv_backend(
                max_D,
                SparseType.FP32,
                enable_l2=True,
                ssd_directory=ssd_directory,
            )
            indices = torch.arange(0, 32, dtype=torch.int64)
            count = torch.as_tensor([indices.numel()])
            pre_load = torch.full((32, max_D), 1.0, dtype=torch.float32)
            post_load = torch.full((32, max_D), 2.0, dtype=torch.float32)

            backend.set_kv_to_storage(indices, pre_load)  # pyre-ignore

            self.assertFalse(backend.has_active_snapshot())  # pyre-ignore
            snapshot = backend.create_snapshot()  # pyre-ignore
            backend.set_active_snapshot(snapshot)  # pyre-ignore
            self.assertTrue(backend.has_active_snapshot())

            # Checkpoint B streams into the live DB underneath the reader,
            # exactly as the loader does it.
            backend.set_kv_to_storage(indices, post_load)

            # Empty L2 first so this read has to reach rocksdb: that isolates
            # what is being tested here to the snapshot itself.
            backend.invalidate_l2_cache()  # pyre-ignore
            out = torch.empty_like(pre_load)
            backend.get(indices.clone(), out, count)  # pyre-ignore
            self.assertTrue(
                torch.equal(out, pre_load),
                "lookups must keep serving the pre-load view while the "
                "snapshot is installed",
            )

            # That read refilled L2 with pre-load rows. Switching the read
            # view alone is now not enough, which is the whole point of
            # item 8: L2 answers before the read reaches rocksdb.
            backend.clear_active_snapshot()  # pyre-ignore
            self.assertFalse(backend.has_active_snapshot())
            out = torch.empty_like(pre_load)
            backend.get(indices.clone(), out, count)
            self.assertTrue(
                torch.equal(out, pre_load),
                "stale L2 is expected to shadow the switch until invalidated",
            )

            backend.invalidate_l2_cache()
            out = torch.empty_like(pre_load)
            backend.get(indices.clone(), out, count)
            self.assertTrue(torch.equal(out, post_load))

            # L2 has to still be usable, not disabled, after the invalidate.
            out = torch.empty_like(pre_load)
            backend.get(indices.clone(), out, count)
            self.assertTrue(torch.equal(out, post_load))

            # Drop the handle rather than calling release_snapshot(): the
            # wrapper's destructor releases too, so an explicit call plus the
            # destructor is a double release and CHECK-fails.
            del snapshot
            gc.collect()
            self.assertEqual(backend.get_snapshot_count(), 0)  # pyre-ignore

    def test_release_active_snapshot_reverts_to_live_db(self) -> None:
        """
        Releasing the snapshot that is still installed must not leave the read
        path pointing at a handle that is no longer registered, and must not
        crash. It falls back to the live DB.
        """
        max_D = 16
        with tempfile.TemporaryDirectory() as ssd_directory:
            backend = self.generate_fbgemm_kv_backend(
                max_D,
                SparseType.FP32,
                enable_l2=False,
                ssd_directory=ssd_directory,
            )
            indices = torch.arange(0, 8, dtype=torch.int64)
            count = torch.as_tensor([indices.numel()])
            pre_load = torch.full((8, max_D), 3.0, dtype=torch.float32)
            post_load = torch.full((8, max_D), 4.0, dtype=torch.float32)

            backend.set(indices, pre_load, count)  # pyre-ignore
            snapshot = backend.create_snapshot()  # pyre-ignore
            backend.set_active_snapshot(snapshot)  # pyre-ignore
            backend.set(indices, post_load, count)

            out = torch.empty_like(pre_load)
            backend.get(indices.clone(), out, count)  # pyre-ignore
            self.assertTrue(torch.equal(out, pre_load))

            # Dropping the last Python reference releases the snapshot while
            # it is still installed as the active read view.
            del snapshot
            gc.collect()
            self.assertFalse(backend.has_active_snapshot())  # pyre-ignore
            self.assertEqual(backend.get_snapshot_count(), 0)  # pyre-ignore

            out = torch.empty_like(pre_load)
            backend.get(indices.clone(), out, count)
            self.assertTrue(torch.equal(out, post_load))

    def _build_tbe_for_read_snapshot_switch(
        self,
        ssd_directory: str,
        prefetch_pipeline: bool = False,
        cache_sets: int = 4,
        num_embeddings: int = 64,
    ) -> SSDTableBatchedEmbeddingBags:
        return SSDTableBatchedEmbeddingBags(
            embedding_specs=[(num_embeddings, 16)],
            feature_table_map=[0],
            ssd_storage_directory=ssd_directory,
            cache_sets=cache_sets,
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            weights_precision=SparseType.FP32,
            l2_cache_size=0,
            use_passed_in_path=True,
            prefetch_pipeline=prefetch_pipeline,
        ).cuda()

    def test_switch_returns_after_l1_invalidation_finishes(self) -> None:
        """
        The L1 resets are queued on the current stream, but the next lookup
        can run on another one (the prefetch stream). Once the switch returns,
        a read on another stream must see every slot empty, not old keys.
        """
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_tbe_for_read_snapshot_switch(ssd_directory)
            pre_load = emb.ssd_db.create_snapshot()
            emb.switch_read_snapshot(pre_load)
            # Stand in for rows cached from the pre-load view.
            emb.lxu_cache_state[:, 0] = torch.arange(
                emb.lxu_cache_state.size(0), device=emb.lxu_cache_state.device
            )
            torch.cuda.synchronize()
            post_load = emb.ssd_db.create_snapshot()

            with _HoldStreamBeforeFill(emb.lxu_cache_state):
                emb.switch_read_snapshot(post_load, backend_rewritten=True)

            other_stream = torch.cuda.Stream()
            with torch.cuda.stream(other_stream):
                keys = emb.lxu_cache_state.clone()
            other_stream.synchronize()
            self.assertTrue(
                torch.equal(keys, torch.full_like(keys, -1)),
                "a lookup on another stream right after the switch saw L1 "
                "keys that were not yet cleared",
            )

            del pre_load, post_load
            gc.collect()
            self.assertEqual(emb.ssd_db.get_snapshot_count(), 0)

    def test_lookup_queued_before_switch_reads_old_view(self) -> None:
        """
        A lookup's backend read is a host callback that runs when its stream
        reaches it. One queued before the switch belongs to the old view and
        must not read the new one just because the stream was slow.
        """
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_tbe_for_read_snapshot_switch(ssd_directory)
            ids = torch.arange(0, 8, dtype=torch.int64)
            pre_rows = torch.full((8, emb.cache_row_dim), 1.0)
            post_rows = torch.full((8, emb.cache_row_dim), 2.0)

            emb.ssd_db.set_kv_to_storage(ids, pre_rows)
            pre_load = emb.ssd_db.create_snapshot()
            emb.switch_read_snapshot(pre_load)
            emb.ssd_db.set_kv_to_storage(ids, post_rows)
            post_load = emb.ssd_db.create_snapshot()

            out = torch.zeros_like(pre_rows)
            torch.cuda._sleep(_STREAM_HOLD_CYCLES)
            emb.ssd_db.get_cuda(ids, out, torch.as_tensor([ids.numel()]))
            emb.switch_read_snapshot(post_load, backend_rewritten=True)
            torch.cuda.synchronize()

            self.assertTrue(
                torch.equal(out, pre_rows),
                "a lookup queued before the switch read the post-load view",
            )

            del pre_load, post_load
            gc.collect()
            self.assertEqual(emb.ssd_db.get_snapshot_count(), 0)

    def test_eval_switch_drops_scratch_pad_kept_for_next_prefetch(self) -> None:
        """
        With prefetch_pipeline, a finished forward leaves its scratch pad
        queued for the next prefetch, which copies conflict-missed rows out of
        it. In eval the switch drops that pad and its index map rather than
        refusing, so later lookups read the post-load view and never reuse a
        pre-load row from the pad.
        """
        with tempfile.TemporaryDirectory() as ssd_directory:
            # Keep eight conflict-missed rows for the next prefetch hand-off.
            num_ids = get_cache_assoc() + 8
            emb = self._build_tbe_for_read_snapshot_switch(
                ssd_directory,
                prefetch_pipeline=True,
                cache_sets=1,
                num_embeddings=max(64, num_ids),
            )
            emb.eval()
            ids = torch.arange(0, num_ids, dtype=torch.int64)
            offsets = torch.arange(0, num_ids + 1, dtype=torch.int64)
            emb.ssd_db.set_kv_to_storage(
                ids, torch.full((num_ids, emb.cache_row_dim), 1.0)
            )
            pre_load = emb.ssd_db.create_snapshot()
            emb.switch_read_snapshot(pre_load)
            with torch.no_grad():
                emb(ids.cuda(), offsets.cuda())
            torch.cuda.synchronize()
            self.assertEqual(len(emb.ssd_scratch_pads), 1)
            conflict_missed = emb.ssd_scratch_pads[0][1]
            self.assertGreater(int((conflict_missed >= 0).sum()), 0)

            emb.ssd_db.set_kv_to_storage(
                ids, torch.full((num_ids, emb.cache_row_dim), 2.0)
            )
            post_load = emb.ssd_db.create_snapshot()
            emb.switch_read_snapshot(post_load, backend_rewritten=True)
            self.assertEqual(len(emb.ssd_scratch_pads), 0)
            self.assertEqual(emb.scratch_pad_idx_queue.size(), 0)

            # A pad and its index map are popped together from the second
            # lookup on, so a queue left out of step would show up here too.
            for batch_ids in (ids, ids[:3], ids[2:37], ids):
                batch_offsets = torch.arange(
                    0, batch_ids.numel() + 1, dtype=torch.int64
                )
                with torch.no_grad():
                    out = emb(batch_ids.cuda(), batch_offsets.cuda())
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.equal(out.cpu(), torch.full((batch_ids.numel(), 16), 2.0)),
                    "a lookup after the switch did not read the post-load view",
                )
                self.assertEqual(
                    emb.scratch_pad_idx_queue.size(), len(emb.ssd_scratch_pads)
                )

            del pre_load, post_load
            gc.collect()
            self.assertEqual(emb.ssd_db.get_snapshot_count(), 0)

    def test_eval_switch_still_refuses_with_prefetch_in_flight(self) -> None:
        """
        Only pads retained after their forward are dropped. A prefetch whose
        forward has not run still holds L1 slot assignments for that forward,
        so the switch must keep refusing.
        """
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_tbe_for_read_snapshot_switch(
                ssd_directory, prefetch_pipeline=True
            )
            emb.eval()
            ids = torch.arange(
                0, 8, dtype=torch.int64, device=torch.accelerator.current_accelerator()
            )
            offsets = torch.arange(
                0, 9, dtype=torch.int64, device=torch.accelerator.current_accelerator()
            )
            pre_load = emb.ssd_db.create_snapshot()
            emb.switch_read_snapshot(pre_load)
            with torch.no_grad():
                emb.prefetch(ids, offsets)
            post_load = emb.ssd_db.create_snapshot()

            with self.assertRaisesRegex(RuntimeError, "drained lookup pipeline"):
                emb.switch_read_snapshot(post_load, backend_rewritten=True)
            self.assertEqual(len(emb.ssd_scratch_pads), 1)

            with torch.no_grad():
                emb(ids, offsets)
            del pre_load, post_load
            gc.collect()

    @given(**default_st)
    @settings(**default_settings)
    def test_rocksdb_get_discrete_ids(
        self,
        T: int,
        D: int,
        log_E: int,
        mixed: bool,
        weights_precision: SparseType,
    ) -> None:
        emb, Es, _ = self.generate_fbgemm_kv_tbe(
            T, D, log_E, weights_precision, mixed, False, 8
        )
        E = int(10**log_E)
        N = int(E / 10)

        offset = 1000
        indices = torch.as_tensor(
            np.random.choice(E, replace=False, size=(N,)), dtype=torch.int64
        )
        new_indices = torch.as_tensor(
            np.random.choice(E, replace=False, size=(N,)), dtype=torch.int64
        )
        weights = torch.arange(N * D, dtype=weights_precision.as_dtype()).view(N, D)
        new_weights_after_snapshot = torch.randn(
            N, D, dtype=weights_precision.as_dtype()
        )

        # use kvtensor to directly set KVs into rocksdb wrapper
        tensor_wrapper = torch.classes.fbgemm.KVTensorWrapper([E, D], weights.dtype, 0)
        tensor_wrapper.set_embedding_rocks_dp_wrapper(emb.ssd_db)
        tensor_wrapper.set_weights_and_ids(weights, indices + offset)

        snapshot = emb.ssd_db.create_snapshot()
        tensor_wrapper.set_weights_and_ids(
            new_weights_after_snapshot, new_indices + offset
        )
        start_id = 0
        end_id = int(E / 2)

        mask = (indices >= start_id) & (indices < end_id)
        ids_in_range = indices[mask]
        id_tensor = emb.ssd_db.get_keys_in_range_by_snapshot(
            start_id + offset, end_id + offset, offset, snapshot
        )
        ids_in_range_ordered, _ = torch.sort(ids_in_range)
        id_tensor_ordered, _ = torch.sort(id_tensor.view(-1))

        assert torch.equal(ids_in_range_ordered, id_tensor_ordered)

    @given(**default_st)
    @settings(**default_settings)
    def test_ssd_rocksdb_checkpoint_handle(
        self,
        T: int,
        D: int,
        log_E: int,
        mixed: bool,
        weights_precision: SparseType,
    ) -> None:
        emb, _, _ = self.generate_fbgemm_kv_tbe(
            T, D, log_E, weights_precision, mixed, False, 8
        )

        # expect no checkpoint handle
        checkpoint_handle = emb._ssd_db.get_active_checkpoint_uuid(0)
        assert checkpoint_handle is None, f"{checkpoint_handle=}"
        # create a checkpoint
        emb.create_rocksdb_hard_link_snapshot()
        checkpoint_handle = emb._ssd_db.get_active_checkpoint_uuid(0)
        assert checkpoint_handle is not None, f"{checkpoint_handle=}"
        # delete checkpoint_handle, handle should still exist because emb holds a reference
        del checkpoint_handle
        checkpoint_handle = emb._ssd_db.get_active_checkpoint_uuid(0)
        assert checkpoint_handle is not None, f"{checkpoint_handle=}"

    def _check_payload_write_preserves_metadata(
        self, precision: SparseType, row_offset: int
    ) -> None:
        dtype = precision.as_dtype()
        header_width = 16 // (precision.bit_rate() // 8)
        ids = torch.tensor([0 if row_offset == 0 else 1001, 1003], dtype=torch.int64)
        payload = torch.arange(16, dtype=dtype).view(8, 2).t()
        if row_offset == 0:
            payload[0].zero_()
        db = self.generate_fbgemm_kv_backend(
            max_D=8,
            weight_precision=precision,
            enable_l2=False,
            feature_dims=torch.tensor([8]),
            hash_size_cumsum=torch.tensor([0, 4096]),
            backend_type=BackendType.DRAM,
            backend_return_whole_row=True,
            disable_random_init=True,
        )
        writer = torch.classes.fbgemm.KVTensorWrapper(
            [2, 8], dtype, row_offset, None, ids
        )
        writer.set_dram_db_wrapper(db)
        writer.set_weights_and_ids(payload, ids)
        reader = torch.classes.fbgemm.KVTensorWrapper(
            [2, header_width + 8], dtype, row_offset, None, ids
        )
        reader.set_dram_db_wrapper(db)
        rows = reader.get_weights_by_ids(ids)
        torch.testing.assert_close(rows[:, header_width:], payload)
        torch.testing.assert_close(
            rows[:, : header_width // 2].contiguous().view(torch.int64).view(-1),
            ids + row_offset,
        )
        rows.view(torch.uint8)[:, 8:16] = torch.arange(8, dtype=torch.uint8)
        rows.view(torch.uint8)[:, 15] |= 0x80
        rows[:, : header_width // 2] = ids.view(dtype).reshape(ids.numel(), -1)
        reader.set_prefixed_weights_and_ids(rows, ids)
        before = reader.get_weights_by_ids(ids)
        replacement = torch.full((2, 4), 7, dtype=dtype)
        writer.set_weights_and_ids(replacement, ids)
        after = reader.get_weights_by_ids(ids)
        self.assertTrue(
            torch.equal(
                before.view(torch.uint8)[:, 8:16],
                after.view(torch.uint8)[:, 8:16],
            )
        )
        torch.testing.assert_close(
            after[:, header_width : header_width + 4], replacement
        )
        torch.testing.assert_close(
            after[:, header_width + 4 :], torch.zeros(2, 4, dtype=dtype)
        )

    def _check_complete_row_roundtrip(
        self, precision: SparseType, row_offset: int
    ) -> None:
        dtype = precision.as_dtype()
        header_width = 16 // (precision.bit_rate() // 8)
        ids = torch.tensor([1001, 1003], dtype=torch.int64)
        db = self.generate_fbgemm_kv_backend(
            max_D=8,
            weight_precision=precision,
            enable_l2=False,
            feature_dims=torch.tensor([8]),
            hash_size_cumsum=torch.tensor([0, 4096]),
            backend_type=BackendType.DRAM,
            backend_return_whole_row=True,
            disable_random_init=True,
        )
        reader = torch.classes.fbgemm.KVTensorWrapper(
            [2, header_width + 8], dtype, row_offset, None, ids
        )
        reader.set_dram_db_wrapper(db)
        payload_writer = torch.classes.fbgemm.KVTensorWrapper(
            [2, 8], dtype, row_offset, None, ids
        )
        payload_writer.set_dram_db_wrapper(db)
        payload_writer.set_weights_and_ids(
            torch.arange(1, 17, dtype=dtype).view(2, 8), ids
        )
        rows = reader.get_weights_by_ids(ids)
        rows.view(torch.uint8)[:, 8:16] = torch.arange(8, dtype=torch.uint8)
        rows.view(torch.uint8)[:, 15] |= 0x80
        rows[:, : header_width // 2] = ids.view(dtype).reshape(ids.numel(), -1)
        original = rows.clone()
        reader.set_prefixed_weights_and_ids(rows, ids)
        self.assertTrue(torch.equal(rows.view(torch.uint8), original.view(torch.uint8)))
        checkpoint_rows = reader.narrow(0, 0, 2)
        torch.testing.assert_close(
            checkpoint_rows[:, : header_width // 2]
            .contiguous()
            .view(torch.int64)
            .view(-1),
            ids,
        )
        smaller_rows = checkpoint_rows[:, : header_width + 4].contiguous()
        reader.set_prefixed_weights_and_ids(smaller_rows, ids)
        roundtrip = reader.narrow(0, 0, 2)
        torch.testing.assert_close(roundtrip[:, : header_width + 4], smaller_rows)
        torch.testing.assert_close(
            roundtrip[:, header_width + 4 :],
            torch.zeros((2, 4), dtype=dtype),
        )

    def test_whole_row_write_preserves_metadata_and_global_ids(self) -> None:
        for precision in (SparseType.FP32, SparseType.FP16):
            for row_offset in (-100, 0, 500):
                with self.subTest(precision=precision, row_offset=row_offset):
                    self._check_payload_write_preserves_metadata(precision, row_offset)
                    self._check_complete_row_roundtrip(precision, row_offset)

    def test_dram_ssd_complete_row_write_updates_dram(self) -> None:
        ids = torch.tensor([11, 13], dtype=torch.int32)
        payload = torch.arange(16, dtype=torch.float32).view(2, 8)
        with tempfile.TemporaryDirectory() as ssd_directory:
            db = self.generate_fbgemm_kv_backend(
                max_D=8,
                weight_precision=SparseType.FP32,
                enable_l2=False,
                feature_dims=torch.tensor([8]),
                hash_size_cumsum=torch.tensor([0, 32]),
                backend_type=BackendType.DRAM_SSD,
                ssd_directory=ssd_directory,
                backend_return_whole_row=True,
                disable_random_init=True,
            )
            payload_writer = torch.classes.fbgemm.KVTensorWrapper(
                [2, 8], torch.float32, 0, None, ids
            )
            payload_writer.set_dram_ssd_db_wrapper(db)
            payload_writer.set_weights_and_ids(payload, ids)
            db.set(ids.to(torch.int64), payload, torch.tensor([ids.numel()]))
            row_writer = torch.classes.fbgemm.KVTensorWrapper(
                [2, 12], torch.float32, 0, None, ids
            )
            row_writer.set_dram_ssd_db_wrapper(db)
            rows = torch.zeros((2, 12), dtype=torch.float32)
            rows.view(torch.uint8)[:, 8:16] = torch.tensor(
                [1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.uint8
            )
            rows.view(torch.uint8)[:, :8] = (
                ids.to(torch.int64).view(torch.uint8).view(2, 8)
            )
            rows.view(torch.uint8)[:, 15] |= 0x80
            rows[:, 4:] = 9
            row_writer.set_prefixed_weights_and_ids(rows, ids)
            stored_payload = torch.empty_like(payload)
            db.get(ids.to(torch.int64), stored_payload, torch.tensor([ids.numel()]))
            torch.testing.assert_close(
                stored_payload,
                torch.full((2, 8), 9, dtype=torch.float32),
            )
            db.flush()
            keys_in_ssd = db.get_keys_in_range_by_snapshot(0, 32, 0, None)
            self.assertEqual(sorted(keys_in_ssd.flatten().tolist()), ids.tolist())
            snapshot = db.create_snapshot()
            snapshot_reader = torch.classes.fbgemm.KVTensorWrapper(
                [2, 12], torch.float32, 0, snapshot, ids
            )
            snapshot_reader.set_dram_ssd_db_wrapper(db)
            persisted_rows = snapshot_reader.narrow(0, 0, ids.numel())
            expected_rows = rows.clone()
            expected_rows.view(torch.uint8)[:, :8] = (
                ids.to(torch.int64).view(torch.uint8).view(2, 8)
            )
            expected_rows.view(torch.uint8)[:, 15] |= 0x80
            self.assertTrue(
                torch.equal(
                    expected_rows.view(torch.uint8), persisted_rows.view(torch.uint8)
                )
            )

    def test_complete_row_write_requires_whole_row_backend(self) -> None:
        ids = torch.tensor([1], dtype=torch.int64)
        db = self.generate_fbgemm_kv_backend(
            max_D=8,
            weight_precision=SparseType.FP32,
            enable_l2=False,
            backend_type=BackendType.DRAM,
            backend_return_whole_row=False,
        )
        writer = torch.classes.fbgemm.KVTensorWrapper(
            [1, 8], torch.float32, 0, None, ids
        )
        writer.set_dram_db_wrapper(db)
        with self.assertRaisesRegex(
            RuntimeError, "metadata-prefixed weights require a whole-row backend"
        ):
            writer.set_prefixed_weights_and_ids(torch.zeros((1, 8)), ids)

    def test_checkpoint_write_rejects_non_integer_ids(self) -> None:
        ids = torch.tensor([1], dtype=torch.int64)
        db = self.generate_fbgemm_kv_backend(
            max_D=8,
            weight_precision=SparseType.FP32,
            enable_l2=False,
            backend_type=BackendType.DRAM,
            backend_return_whole_row=True,
        )
        writer = torch.classes.fbgemm.KVTensorWrapper(
            [1, 8], torch.float32, 0, None, ids
        )
        writer.set_dram_db_wrapper(db)
        for dtype in (torch.float32, torch.bool):
            with self.subTest(dtype=dtype):
                with self.assertRaisesRegex(
                    RuntimeError, "ids must have dtype int32 or int64"
                ):
                    writer.set_weights_and_ids(torch.zeros((1, 8)), ids.to(dtype))

    @given(
        E=st.integers(min_value=1000, max_value=10000),
        num_buckets=st.integers(min_value=10, max_value=15),
        my_rank=st.integers(min_value=0, max_value=WORLD_SIZE),
        hash_mode=st.sampled_from([0, 1, 2]),
    )
    @settings(**default_settings)
    def test_get_bucket_sorted_indices(
        self,
        E: int,
        num_buckets: int,
        my_rank: int,
        hash_mode: int,
    ) -> None:
        bucket_size = math.ceil(E / num_buckets)
        bucket_start = min(math.ceil(num_buckets / WORLD_SIZE) * my_rank, num_buckets)
        bucket_end = min(
            math.ceil(num_buckets / WORLD_SIZE) * (my_rank + 1), num_buckets
        )
        rank_range = (bucket_end - bucket_start) * bucket_size

        indices = torch.empty(0, dtype=torch.int64)

        # construct indices, the indices's bucket ids have to fall into the range of bucket start and end
        if hash_mode == 0:
            if rank_range == 0:
                indices = torch.empty(0, dtype=torch.int64)
            else:
                indices = torch.as_tensor(
                    np.random.choice(rank_range, replace=False, size=(rank_range,)),
                    dtype=torch.int64,
                )
                indices += bucket_start * bucket_size
        elif hash_mode == 1:
            for i in range(bucket_start, bucket_end):
                sub_indices = torch.arange(start=0, end=bucket_size, dtype=torch.int64)
                sub_indices *= num_buckets
                sub_indices += i
                indices = torch.cat((indices, sub_indices), dim=0)

        # test get_bucket_sorted_indices_and_bucket_tensor
        if hash_mode == 0:
            # meaning it is mod based hashing
            [bucket_sorted_ids, bucket_t] = (
                torch.ops.fbgemm.get_bucket_sorted_indices_and_bucket_tensor(
                    indices,
                    hash_mode,
                    bucket_start,
                    bucket_end,
                    bucket_size,
                )
            )
        elif hash_mode == 1:
            # meaning it is interleaved based hashing
            [bucket_sorted_ids, bucket_t] = (
                torch.ops.fbgemm.get_bucket_sorted_indices_and_bucket_tensor(
                    indices,
                    hash_mode,
                    bucket_start,
                    bucket_end,
                    None,
                    num_buckets,
                )
            )
        else:
            # test failure
            with self.assertRaisesRegex(
                RuntimeError,
                "only support hash by chunk-based or interleaved-based hashing for now",
            ):
                torch.ops.fbgemm.get_bucket_sorted_indices_and_bucket_tensor(
                    indices,
                    hash_mode,
                    bucket_start,
                    bucket_end,
                    bucket_size,
                )
            return
        last_bucket_id = 0
        for i in range(bucket_sorted_ids.numel()):
            self.assertTrue(hash_mode >= 0 and hash_mode <= 1)
            cur_bucket_id = -1
            if hash_mode == 0:
                cur_bucket_id = bucket_sorted_ids[i] // bucket_size
            elif hash_mode == 1:
                cur_bucket_id = bucket_sorted_ids[i] % num_buckets

            self.assertGreaterEqual(cur_bucket_id, last_bucket_id)
            last_bucket_id = cur_bucket_id
        # Calculate expected tensor output
        expected_bucket_tensor = torch.zeros(
            bucket_end - bucket_start, dtype=torch.int64
        )
        for index in indices:
            self.assertTrue(hash_mode >= 0 and hash_mode <= 1)
            bucket_id = -1
            if hash_mode == 0:
                bucket_id = index // bucket_size
            elif hash_mode == 1:
                bucket_id = index % num_buckets
            expected_bucket_tensor[bucket_id - bucket_start] += 1

        # Compare actual and expected tensor outputs
        self.assertTrue(torch.equal(bucket_t.view(-1), expected_bucket_tensor))

    def test_get_kv_zch_eviction_metadata_by_snapshot(self) -> None:
        max_D = 132  # 128 + 4
        E = 20
        weight_precision = SparseType.FP16
        T = 4
        feature_dims = torch.tensor([64, 32, 128, 64], dtype=torch.int64)
        hash_size_cumsum = torch.tensor(
            [0, E / T, 2 * E / T, 3 * E / T, 4 * E / T + 10], dtype=torch.int64
        )
        eviction_policy: EvictionPolicy = EvictionPolicy(
            eviction_trigger_mode=1,  # eviction is disabled, 0: disabled, 1: iteration, 2: mem_util, 3: manual
            eviction_strategy=1,  # evict_trigger_strategy: 0: timestamp, 1: counter (feature score), 2: counter (feature score) + timestamp, 3: feature l2 norm
            eviction_step_intervals=2,  # trigger_step_interval if trigger mode is iteration
            counter_thresholds=[
                1,
                1,
                1,
                1,
            ],  # count_thresholds for each table if eviction strategy is feature score
            counter_decay_rates=[
                1,
                1,
                1,
                1,
            ],  # count_decay_rates for each table if eviction strategy is feature score
            interval_for_insufficient_eviction_s=0,
            interval_for_sufficient_eviction_s=0,
            enable_eviction_for_feature_score_eviction_policy=[True, True, True, True],
        )
        dram_kv_backend = self.generate_fbgemm_kv_backend(
            max_D=max_D,
            weight_precision=weight_precision,
            enable_l2=False,
            feature_dims=feature_dims,
            hash_size_cumsum=hash_size_cumsum,
            backend_type=BackendType.DRAM,
            flushing_block_size=1000,
            eviction_policy=eviction_policy,
        )

        indices = torch.arange(E, dtype=torch.int64)
        weights = torch.randn(E, max_D, dtype=weight_precision.as_dtype())
        weights_out = torch.empty_like(weights)
        count = torch.as_tensor([E])

        # init
        dram_kv_backend.set(indices, weights, count)  # pyre-ignore
        for _ in range(10):
            dram_kv_backend.get(indices.clone(), weights_out, count)  # pyre-ignore
            dram_kv_backend.set(indices, weights, count)
            time.sleep(0.01)  # 20ms, stimulate training forward time
            dram_kv_backend.set_cuda(indices, weights, count, 1, True)  # pyre-ignore
            time.sleep(0.01)  # 20ms, stimulate training backward time

        time.sleep(1)
        metadata_tensor = (
            dram_kv_backend.get_kv_zch_eviction_metadata_by_snapshot(  # pyre-ignore
                indices, count, None
            )
        )

        def parse_metadata_tensor(metadata_tensor: torch.Tensor):
            assert metadata_tensor.dtype == torch.int64
            data = metadata_tensor.cpu().numpy()
            timestamps = (data & 0xFFFFFFFF).astype("uint32")
            count_used = (data >> 32).astype("uint32")
            counts = count_used & 0x7FFFFFFF
            used = (count_used >> 31).astype(bool)
            return timestamps, counts, used

        _, counts, used = parse_metadata_tensor(metadata_tensor)
        assert all(counts == 21)
        assert all(used)

    @given(
        T=st.integers(min_value=2, max_value=10),
        D=st.integers(min_value=2, max_value=128),
        log_E=st.integers(min_value=2, max_value=3),
        weights_precision=st.sampled_from([SparseType.FP32, SparseType.FP16]),
        enable_l2=st.sampled_from([True, False]),
    )
    @settings(**default_settings)
    def test_all_zero_opt_state_offloading(
        self,
        T: int,
        D: int,
        log_E: int,
        weights_precision: SparseType,
        enable_l2: bool,
    ) -> None:
        kv_zch_params = KVZCHParams(
            enable_optimizer_offloading=True,
        )
        emb, Es, Ds = self.generate_fbgemm_kv_tbe(
            T,
            D,
            log_E,
            weights_precision,
            mixed=True,
            enable_l2=enable_l2,
            kv_zch_params=kv_zch_params,
        )
        dtype = weights_precision.as_dtype()
        opt_dim = int(math.ceil(4 / dtype.itemsize))
        snapshot = emb.ssd_db.create_snapshot()
        offsets = 0
        max_D = max(Ds)
        for E, D in zip(Es, Ds):
            if D + opt_dim > max_D:
                # skip this case, we need enough space to simulate optimizer state query
                offsets += E
                continue

            tensor_wrapper = torch.classes.fbgemm.KVTensorWrapper(
                [E, max_D], dtype, offsets, snapshot
            )
            tensor_wrapper.set_embedding_rocks_dp_wrapper(emb.ssd_db)
            weight_opt = tensor_wrapper.narrow(0, 0, 1)
            pad4_d = (D + 3) & ~3
            torch.testing.assert_close(
                weight_opt[:, pad4_d:], torch.zeros(1, max_D - pad4_d, dtype=dtype)
            )
            offsets += E

    @given(
        T=st.integers(min_value=2, max_value=10),
        D=st.integers(min_value=2, max_value=128),
        log_E=st.integers(min_value=2, max_value=3),
        weights_precision=st.sampled_from([SparseType.FP32, SparseType.FP16]),
        enable_l2=st.sampled_from([True, False]),
    )
    @settings(**default_settings)
    def test_contiguous_narrow_w_offloading(
        self,
        T: int,
        D: int,
        log_E: int,
        weights_precision: SparseType,
        enable_l2: bool,
    ) -> None:
        kv_zch_params = KVZCHParams(
            enable_optimizer_offloading=True,
        )
        emb, Es, Ds = self.generate_fbgemm_kv_tbe(
            T,
            D,
            log_E,
            weights_precision,
            mixed=True,
            enable_l2=enable_l2,
            kv_zch_params=kv_zch_params,
        )
        dtype = weights_precision.as_dtype()
        opt_dim = int(math.ceil(4 / dtype.itemsize))
        snapshot = emb.ssd_db.create_snapshot()
        offsets = 0
        max_D = max(Ds)
        for E, D in zip(Es, Ds):
            if D + opt_dim > max_D:
                # skip this case, we need enough space to simulate optimizer state query
                offsets += E
                continue

            tensor_wrapper = torch.classes.fbgemm.KVTensorWrapper(
                [E, D], dtype, offsets, snapshot
            )
            tensor_wrapper.set_embedding_rocks_dp_wrapper(emb.ssd_db)
            weight_opt = tensor_wrapper.narrow(0, 0, 1)
            self.assertTrue(weight_opt.is_contiguous())
            offsets += E

    @given(
        T=st.integers(min_value=2, max_value=10),
        D=st.integers(min_value=2, max_value=128),
        log_E=st.integers(min_value=2, max_value=3),
        weights_precision=st.sampled_from([SparseType.FP32, SparseType.FP16]),
        enable_l2=st.sampled_from([True, False]),
    )
    @settings(**default_settings)
    def test_dram_all_zero_opt_state_offloading(
        self,
        T: int,
        D: int,
        log_E: int,
        weights_precision: SparseType,
        enable_l2: bool,
    ) -> None:
        # set enable_optimizer_offloading to true so that feature_dims
        # and hash_size_cumsum are populated
        kv_zch_params = KVZCHParams(
            enable_optimizer_offloading=True,
        )
        emb, Es, Ds = self.generate_fbgemm_kv_tbe(
            T,
            D,
            log_E,
            weights_precision,
            mixed=True,
            enable_l2=enable_l2,
            kv_zch_params=kv_zch_params,
            backend_type=BackendType.DRAM,
        )
        dtype = weights_precision.as_dtype()
        offsets = 0
        max_D = max(Ds)
        for E, D in zip(Es, Ds):
            tensor_wrapper = torch.classes.fbgemm.KVTensorWrapper(
                [E, max_D], dtype, offsets, None
            )
            tensor_wrapper.set_dram_db_wrapper(emb.ssd_db)
            weight_opt = tensor_wrapper.narrow(0, 0, 1)  # [1, 4]
            pad4_d = pad4(D)
            torch.testing.assert_close(
                weight_opt[:, pad4_d:], torch.zeros(1, max_D - pad4_d, dtype=dtype)
            )
            offsets += E

    @given(
        T=st.integers(min_value=3, max_value=3),
        D=st.integers(min_value=1, max_value=1),
        log_E=st.integers(min_value=1, max_value=1),
        mixed=st.booleans(),
        weights_precision=st.sampled_from([SparseType.FP32, SparseType.FP16]),
    )
    @settings(**default_settings)
    def test_rocksdb_se_de_testing(
        self,
        T: int,
        D: int,
        log_E: int,
        mixed: bool,
        weights_precision: SparseType,
    ) -> None:

        # Generating a TBE with 3 tables, each with 1 feature and 1 embedding
        emb, Es, Ds = self.generate_fbgemm_kv_tbe(T, D, log_E, weights_precision, mixed)

        total_E = sum(Es)
        indices = torch.as_tensor(
            np.random.choice(total_E, replace=False, size=(total_E,)), dtype=torch.int64
        )
        indices = torch.arange(total_E, dtype=torch.int64)

        weights = torch.randn(
            total_E, emb.cache_row_dim, dtype=weights_precision.as_dtype()
        )

        count = torch.as_tensor([total_E])

        # Set the weights and indices into the TBE
        emb.ssd_db.set(indices, weights, count)
        emb.ssd_db.wait_util_filling_work_done()

        # Flushing data from the TBE cache to the SSD
        emb.ssd_db.flush()

        # Creating a hard_link_snapshot (i.e., rocksdb checkpoint)
        emb.ssd_db.create_rocksdb_hard_link_snapshot(0)
        pmts = emb.split_embedding_weights(no_snapshot=False)

        # Iterate through the partially materialized tensors
        # Serialize them using pickle.dumps and then deserialize them using pickle.loads
        # Provides us a KVTensor backed by ReadOnlyEmbeddingKVDB that can be accessed by multiple processes
        # Read through the KVTensor and verify that the data is correct with the original weights
        for i, pmt in enumerate(pmts[0]):
            if type(pmt) is torch.Tensor:
                continue
            dmp = pickle.dumps(pmt)
            lo = pickle.loads(dmp)
            t1 = pmt.wrapped.narrow(0, 0, Es[i])
            t2 = lo.wrapped.narrow(0, 0, Es[i])
            assert torch.equal(t1, t2)

    def test_dram_kv_eviction(self) -> None:
        max_D = 132  # 128 + 4
        E = 10000
        weight_precision = SparseType.FP16
        T = 4
        feature_dims = torch.tensor([64, 32, 128, 64], dtype=torch.int64)
        hash_size_cumsum = torch.tensor(
            [0, E / T, 2 * E / T, 3 * E / T, 4 * E / T + 10], dtype=torch.int64
        )
        eviction_policy: EvictionPolicy = EvictionPolicy(
            eviction_trigger_mode=1,  # eviction is disabled, 0: disabled, 1: iteration, 2: mem_util, 3: manual
            eviction_strategy=1,  # evict_trigger_strategy: 0: timestamp, 1: counter , 2: counter + timestamp, 3: feature l2 norm, 5: feature score
            eviction_step_intervals=2,  # trigger_step_interval if trigger mode is iteration
            counter_thresholds=[
                1,
                1,
                1,
                1,
            ],  # count_thresholds for each table if eviction strategy is feature score
            counter_decay_rates=[
                0.5,
                0.5,
                0.5,
                0.5,
            ],  # count_decay_rates for each table if eviction strategy is feature score
            interval_for_insufficient_eviction_s=0,
            interval_for_sufficient_eviction_s=0,
            enable_eviction_for_feature_score_eviction_policy=[True, True, True, True],
        )
        dram_kv_backend = self.generate_fbgemm_kv_backend(
            max_D=max_D,
            weight_precision=weight_precision,
            enable_l2=False,
            feature_dims=feature_dims,
            hash_size_cumsum=hash_size_cumsum,
            backend_type=BackendType.DRAM,
            flushing_block_size=1000,
            eviction_policy=eviction_policy,
        )

        # The frontend's logical step, not backend reads, controls ITERATION.
        # ITERATION reports the frontend step it judged, as the third value.
        self.assertEqual(dram_kv_backend.should_trigger_evict(1, 0), (False, True, 1))
        self.assertEqual(dram_kv_backend.should_trigger_evict(2, 0), (True, True, 2))

        # stimulating training for 10 iterations

        indices = torch.as_tensor(
            np.random.choice(E, replace=False, size=(E,)), dtype=torch.int64
        )
        weights = torch.randn(E, max_D, dtype=weight_precision.as_dtype())
        weights_out = torch.empty_like(weights)
        count = torch.as_tensor([E])

        evicted_counts = torch.zeros(T, dtype=torch.int64)
        processed_counts = torch.zeros(T, dtype=torch.int64)
        eviction_threshold_with_dry_run = torch.zeros(T, dtype=torch.float)
        full_duration_ms = torch.ones(1, dtype=torch.int64) * -1
        exec_duration_ms = torch.empty(1, dtype=torch.int64)

        shard_load = E / 4
        # init
        dram_kv_backend.set(indices, weights, count)  # pyre-ignore
        dram_kv_backend.get_feature_evict_metric(  # pyre-ignore
            evicted_counts,
            processed_counts,
            eviction_threshold_with_dry_run,
            full_duration_ms,
            exec_duration_ms,
        )
        for _ in range(10):
            self.coordinated_maybe_evict(dram_kv_backend)
            dram_kv_backend.get(indices.clone(), weights_out, count)  # pyre-ignore
            dram_kv_backend.set(indices, weights, count)
            time.sleep(0.01)  # 20ms, stimulate training forward time
            dram_kv_backend.set_cuda(indices, weights, count, 1, True)  # pyre-ignore
            time.sleep(1)  # 20ms, stimulate training backward time
            dram_kv_backend.get_feature_evict_metric(  # pyre-ignore
                evicted_counts,
                processed_counts,
                eviction_threshold_with_dry_run,
                full_duration_ms,
                exec_duration_ms,
            )
            if all(processed_counts == shard_load):
                self.assertTrue(all(evicted_counts == 0))
                self.assertTrue(all(processed_counts == shard_load))
                self.assertTrue(full_duration_ms.item() > 0)
                self.assertTrue(exec_duration_ms.item() >= 0)

        # after another 10 rounds, the original ids should all be evicted
        for _ in range(10):
            # E+1 is a new indices, doesn't interference with the existing setup, just use it to decay count
            # and evict everything
            self.coordinated_maybe_evict(dram_kv_backend)
            dram_kv_backend.get(
                torch.tensor([E + 1]), weights_out[0].view(1, -1), torch.tensor([1])
            )
            time.sleep(0.01)  # 5s, stimulate training forward time
            dram_kv_backend.set_cuda(
                torch.tensor([E + 1]),
                weights[0].view(1, -1),
                torch.tensor([1]),
                1,
                True,
            )
            time.sleep(
                0.01
            )  # 5s, stimulate training backward time, give longer time to let first round evict finished, otherwise get_feature_evict_metric will throw error
            dram_kv_backend.get_feature_evict_metric(
                evicted_counts,
                processed_counts,
                eviction_threshold_with_dry_run,
                full_duration_ms,
                exec_duration_ms,
            )
            if evicted_counts.sum() > 1:  # ID E+1 might be evicted
                break
        self.assertTrue(all(evicted_counts >= shard_load))
        self.assertTrue(all(processed_counts >= shard_load))
        self.assertTrue(all(full_duration_ms > 0))
        self.assertTrue(all(exec_duration_ms >= 0))

    def test_dram_kv_set_range_to_storage_with_init_eviction_bucket(self) -> None:

        max_D = 132  # 128 + 4
        E = 100
        weight_precision = SparseType.FP16
        T = 4
        feature_dims = torch.tensor([64, 32, 128, 64], dtype=torch.int64)
        hash_size_cumsum = torch.tensor(
            [0, E / T, 2 * E / T, 3 * E / T, 4 * E / T + 10], dtype=torch.int64
        )
        metaheader_dim: int = 16 // (weight_precision.bit_rate() // 8)
        eviction_policy: EvictionPolicy = EvictionPolicy(
            eviction_trigger_mode=4,  # eviction is disabled, 0: disabled, 1: iteration, 2: mem_util, 3: manual, 4: id count
            eviction_strategy=5,  # evict_trigger_strategy: 0: timestamp, 1: counter , 2: counter + timestamp, 3: feature l2 norm, 5: feature score
            eviction_step_intervals=1,  # trigger_step_interval if trigger mode is iteration
            feature_score_counter_decay_rates=[
                0.9,
                0.9,
                0.9,
                0.9,
            ],  # feature_score_counter_decay_rates for each table if eviction strategy is feature score`
            training_id_eviction_trigger_count=[
                20,
                20,
                20,
                19,
            ],
            # Each table's 10 zero-score rows are exactly the 25 - 15 to evict.
            training_id_keep_count=[
                15,
                15,
                15,
                15,
            ],
            ttls_in_mins=[
                0,
                0,
                0,
                0,
            ],
            threshold_calculation_bucket_stride=0.2,
            threshold_calculation_bucket_num=1000000,
            interval_for_insufficient_eviction_s=0,
            interval_for_sufficient_eviction_s=0,
            interval_for_feature_statistics_decay_s=10000,
            enable_eviction_for_feature_score_eviction_policy=[True, True, True, True],
        )
        dram_kv_backend = self.generate_fbgemm_kv_backend(
            max_D=max_D,
            weight_precision=weight_precision,
            enable_l2=False,
            feature_dims=feature_dims,
            hash_size_cumsum=hash_size_cumsum,
            backend_type=BackendType.DRAM,
            flushing_block_size=1000,
            eviction_policy=eviction_policy,
        )

        dram_kv_backend.set_backend_return_whole_row(True)  # pyre-ignore
        indices = torch.arange(0, E, dtype=torch.int64)
        weights = torch.randn(E, max_D, dtype=weight_precision.as_dtype())
        weights_out = torch.empty_like(weights)
        count = torch.as_tensor([E])

        def pack_meta(timestamp: int, count_bits: int, used: int) -> int:
            upper = (count_bits & 0x7FFFFFFF) | ((used & 1) << 31)
            packed = (upper << 32) | (timestamp & 0xFFFFFFFF)
            if packed >= 2**63:
                packed -= 2**64
            return packed

        def create_metaheader_tensor() -> torch.Tensor:
            count_bits_list = []
            block = [0] * 10 + [1] * 5 + [2] * 5 + [3] * 5
            for _ in range(4):
                count_bits_list.extend(block)
            counts_bits = [
                int(
                    np.frombuffer(np.float32(f).tobytes(), dtype=np.uint32)[0]
                    & 0x7FFFFFFF
                )
                for f in count_bits_list
            ]
            current_timestamp = int(time.time()) & 0xFFFFFFFF
            used_flag = 1  # True
            packed_list = []
            for count_bit in counts_bits:
                packed_val = pack_meta(current_timestamp, count_bit, used_flag)
                packed_list.append(packed_val)
            metaheader_tensor = torch.tensor(packed_list, dtype=torch.int64)
            return metaheader_tensor

        metaheader_tensor = create_metaheader_tensor()
        indices_fp16 = indices.view(torch.float16).view(-1, 4)  # (N, 4)
        metaheader_fp16 = metaheader_tensor.view(torch.float16).view(-1, 4)  # (N, 4)
        combined_tensor = torch.cat(
            [indices_fp16, metaheader_fp16, weights], dim=1
        )  # (N, 4+4+D)
        dram_kv_backend.set_range_to_storage(combined_tensor, 0, E)  # pyre-ignore
        torch.cuda.synchronize()
        dram_kv_backend.flush()  # pyre-ignore
        tensor_wrapper = torch.classes.fbgemm.KVTensorWrapper(
            shape=[E, metaheader_dim + max_D],
            dtype=weight_precision.as_dtype(),
            row_offset=0,
            snapshot_handle=None,
        )
        tensor_wrapper.set_dram_db_wrapper(dram_kv_backend)

        # Call narrow which should fetch the whole row
        narrowed = tensor_wrapper.narrow(0, 0, E)

        # Check if the id matches
        torch.testing.assert_close(
            narrowed[:, : metaheader_dim // 2].view(torch.int64).view(-1),
            indices,
        )
        # Check if weight matches the one passed in with weights
        torch.testing.assert_close(
            narrowed[:, metaheader_dim:],
            weights,
        )
        # Check if metaheader matches the one passed in with weights
        torch.testing.assert_close(
            narrowed[:, metaheader_dim // 2 : metaheader_dim]
            .view(torch.int64)
            .view(-1),
            metaheader_tensor,
        )
        evicted_counts = torch.zeros(T, dtype=torch.int64)
        processed_counts = torch.zeros(T, dtype=torch.int64)
        full_duration_ms = torch.ones(1, dtype=torch.int64) * -1
        exec_duration_ms = torch.empty(1, dtype=torch.int64)
        eviction_threshold_with_dry_run = torch.zeros(T, dtype=torch.float)

        # trigger evict
        self.coordinated_maybe_evict(dram_kv_backend)
        dram_kv_backend.get(indices.clone(), weights_out, count)  # pyre-ignore

        dram_kv_backend.wait_until_eviction_done()  # pyre-ignore
        dram_kv_backend.get_feature_evict_metric(  # pyre-ignore
            evicted_counts,
            processed_counts,
            eviction_threshold_with_dry_run,
            full_duration_ms,
            exec_duration_ms,
        )

        self.assertTrue(all(evicted_counts == 10))
        self.assertTrue(all(processed_counts == 25))
        self.assertTrue(full_duration_ms.item() > 0)
        self.assertTrue(exec_duration_ms.item() >= 0)
        self.assertTrue(all(eviction_threshold_with_dry_run == 0))

    def test_dram_kv_feature_score_eviction(self) -> None:
        max_D = 132  # 128 + 4
        E = 10000
        weight_precision = SparseType.FP16
        T = 4
        feature_dims = torch.tensor([64, 32, 128, 64], dtype=torch.int64)
        hash_size_cumsum = torch.tensor(
            [0, E / T, 2 * E / T, 3 * E / T, 4 * E / T + 10], dtype=torch.int64
        )
        eviction_policy: EvictionPolicy = EvictionPolicy(
            eviction_trigger_mode=4,  # eviction is disabled, 0: disabled, 1: iteration, 2: mem_util, 3: manual 4: id count
            eviction_strategy=5,  # evict_trigger_strategy: 0: timestamp, 1: counter , 2: counter + timestamp, 3: feature l2 norm, 5: feature score
            eviction_step_intervals=1,  # trigger_step_interval if trigger mode is iteration
            feature_score_counter_decay_rates=[
                0.9,
                0.9,
                0.9,
                0.9,
            ],  # feature_score_counter_decay_rates for each table if eviction strategy is feature score`
            training_id_eviction_trigger_count=[
                2400,
                2400,
                2400,
                2400,
            ],
            training_id_keep_count=[
                1800,
                1800,
                1800,
                1800,
            ],
            ttls_in_mins=[
                0,
                0,
                0,
                0,
            ],
            threshold_calculation_bucket_stride=0.2,
            threshold_calculation_bucket_num=1000000,
            interval_for_insufficient_eviction_s=0,
            interval_for_sufficient_eviction_s=0,
            interval_for_feature_statistics_decay_s=10000,
            enable_eviction_for_feature_score_eviction_policy=[True, True, True, True],
        )
        dram_kv_backend = self.generate_fbgemm_kv_backend(
            max_D=max_D,
            weight_precision=weight_precision,
            enable_l2=False,
            feature_dims=feature_dims,
            hash_size_cumsum=hash_size_cumsum,
            backend_type=BackendType.DRAM,
            flushing_block_size=1000,
            eviction_policy=eviction_policy,
        )

        indices = torch.arange(0, E, dtype=torch.int64)
        weights = torch.randn(E, max_D, dtype=weight_precision.as_dtype())
        weights_out = torch.empty_like(weights)
        count = torch.as_tensor([E])

        evicted_counts = torch.zeros(T, dtype=torch.int64)
        processed_counts = torch.zeros(T, dtype=torch.int64)
        full_duration_ms = torch.ones(1, dtype=torch.int64) * -1
        exec_duration_ms = torch.empty(1, dtype=torch.int64)
        eviction_threshold_with_dry_run = torch.zeros(T, dtype=torch.float)

        shard_load = E / 4
        # init
        dram_kv_backend.set(indices, weights, count)  # pyre-ignore
        metadata = torch.arange(0, E, dtype=torch.float32).unsqueeze(1)
        metadata_2d = torch.cat([metadata, metadata], dim=1)
        dram_kv_backend.set_feature_score_metadata_cuda(  # pyre-ignore
            indices, count, metadata_2d
        )
        dram_kv_backend.set_cuda(indices, weights, count, 1, True)  # pyre-ignore
        time.sleep(5)
        # trigger evict
        self.coordinated_maybe_evict(dram_kv_backend)
        dram_kv_backend.get(indices.clone(), weights_out, count)  # pyre-ignore

        dram_kv_backend.wait_until_eviction_done()  # pyre-ignore
        dram_kv_backend.get_feature_evict_metric(  # pyre-ignore
            evicted_counts,
            processed_counts,
            eviction_threshold_with_dry_run,
            full_duration_ms,
            exec_duration_ms,
        )

        self.assertTrue(all(evicted_counts == 700))
        self.assertTrue(all(processed_counts == shard_load))
        self.assertTrue(full_duration_ms.item() > 0)
        self.assertTrue(exec_duration_ms.item() >= 0)
        self.assertTrue(all(eviction_threshold_with_dry_run > 0))

    def _feature_score_cache(
        self,
        max_D: int,
        E: int,
        trigger: int = _NEVER_EVICT_ROWS,
        keep: int = _NEVER_EVICT_ROWS,
        row_storage_config: object | None = None,
        incremental_histogram: bool = True,
    ) -> object:
        """A count-bound feature score table, with the incremental histogram
        that set_rows_with_feature_score needs unless incremental_histogram is
        False."""
        env = {"KVZCH_FS_INCREMENTAL_HISTOGRAM": "1" if incremental_histogram else ""}
        with patch.dict("os.environ", env):
            return self.generate_fbgemm_kv_backend(
                max_D=max_D,
                weight_precision=SparseType.FP16,
                enable_l2=False,
                feature_dims=torch.tensor([max_D], dtype=torch.int64),
                hash_size_cumsum=torch.tensor([0, E], dtype=torch.int64),
                backend_type=BackendType.DRAM,
                eviction_policy=EvictionPolicy(
                    eviction_trigger_mode=4,  # id count
                    eviction_strategy=5,  # feature score
                    feature_score_counter_decay_rates=[1.0],
                    training_id_eviction_trigger_count=[trigger],
                    training_id_keep_count=[keep],
                    ttls_in_mins=[0],
                    threshold_calculation_bucket_stride=0.01,
                    threshold_calculation_bucket_num=100000,
                    interval_for_insufficient_eviction_s=0,
                    interval_for_sufficient_eviction_s=0,
                    interval_for_feature_statistics_decay_s=10000,
                    enable_eviction_for_feature_score_eviction_policy=[True],
                ),
                disable_random_init=True,
                row_storage_config=row_storage_config,
            )

    @staticmethod
    def _feature_scores(dram_kv_backend: object, keys: torch.Tensor) -> torch.Tensor:
        metadata = dram_kv_backend.get_kv_zch_eviction_metadata_by_snapshot(
            keys, torch.tensor([keys.numel()]), None
        )
        return ((metadata >> 32) & 0x7FFFFFFF).to(torch.int32).view(torch.float32)

    def _check_round_keeps_top_scores(
        self,
        dram_kv_backend: object,
        keys: torch.Tensor,
        scores: torch.Tensor,
        max_D: int,
        E: int,
        keep: int,
    ) -> None:
        """Runs an eviction round as a cache-mode TBE does, and checks that it
        keeps about `keep` of `keys`, those with the top `scores`."""
        # A round evicts a hashed share of its boundary bucket, which at
        # _feature_score_cache's stride 0.01 holds a row or two of these tests'
        # 1200 scores over a range of 100. Only those rows sway the kept count,
        # and only that bucket holds both kept and evicted scores, less than a
        # stride apart: the slacks leave a wide margin over both.
        kept_count_slack, score_overlap_slack = 20, 0.02
        # Nothing writes back, so gets resume rounds.
        dram_kv_backend.set_resume_eviction_after_get(True)
        n = keys.numel()
        self.coordinated_maybe_evict(dram_kv_backend)
        dram_kv_backend.get(
            keys, torch.empty(n, max_D, dtype=torch.float16), torch.tensor([n])
        )
        dram_kv_backend.wait_until_eviction_done()
        kept = set(dram_kv_backend.get_keys_in_range(0, E).flatten().tolist())
        self.assertLessEqual(abs(len(kept) - keep), kept_count_slack)
        kept_mask = torch.tensor([k in kept for k in keys.tolist()])
        self.assertGreater(
            scores[kept_mask].min(), scores[~kept_mask].max() - score_overlap_slack
        )

    def test_dram_kv_set_rows_with_feature_score(self) -> None:
        torch.manual_seed(0)
        max_D, E = 8, 1000
        dram_kv_backend = self._feature_score_cache(max_D, E)
        keys = torch.tensor([3, 7, 11, 19], dtype=torch.int64)
        rows = torch.randn(4, max_D, dtype=torch.float16)
        rows[2] = 0
        stats = dram_kv_backend.set_rows_with_feature_score(
            keys,
            rows.clone(),
            torch.tensor([4]),
            torch.tensor([0.5, 1.5, 2.5, -1.0]),
            False,
        )
        self.assertEqual(stats, _write_counts(inserted=3, skipped_zero=1))
        out = torch.empty(4, max_D, dtype=torch.float16)
        dram_kv_backend.get(keys, out, torch.tensor([4]))
        torch.testing.assert_close(out, rows)
        torch.testing.assert_close(
            self._feature_scores(dram_kv_backend, keys[[0, 1, 3]]),
            torch.tensor([0.5, 1.5, 0.0]),
        )

    def test_dram_kv_set_rows_with_feature_score_overwrite(self) -> None:
        torch.manual_seed(0)
        max_D, E = 8, 1000
        dram_kv_backend = self._feature_score_cache(max_D, E)
        keys = torch.tensor([3, 7], dtype=torch.int64)
        dram_kv_backend.set_rows_with_feature_score(
            keys,
            torch.randn(2, max_D, dtype=torch.float16),
            torch.tensor([2]),
            torch.tensor([0.5, 1.5]),
            False,
        )
        # Existing rows are only replaced with overwrite, and keep their score.
        new_rows = torch.randn(2, max_D, dtype=torch.float16)
        stats = dram_kv_backend.set_rows_with_feature_score(
            keys, new_rows.clone(), torch.tensor([2]), torch.ones(2), False
        )
        self.assertEqual(stats, _write_counts(skipped_existing=2))
        # trainer_rows only decides whether the rows go to RES, which is off here.
        stats = dram_kv_backend.set_rows_with_feature_score(
            keys,
            new_rows.clone(),
            torch.tensor([2]),
            torch.ones(2),
            True,
            trainer_rows=True,
        )
        self.assertEqual(stats, _write_counts(overwritten=2))
        out = torch.empty(2, max_D, dtype=torch.float16)
        dram_kv_backend.get(keys, out, torch.tensor([2]))
        torch.testing.assert_close(out, new_rows)
        torch.testing.assert_close(
            self._feature_scores(dram_kv_backend, keys), torch.tensor([0.5, 1.5])
        )

    def test_dram_kv_set_rows_with_feature_score_zero_rows_replace_no_row(
        self,
    ) -> None:
        """A row of zeros, which reads as a miss anyway, adds no key and replaces
        no stored row, with overwrite too, while a stored key still takes its new
        score."""
        torch.manual_seed(0)
        max_D, E = 8, 1000
        dram_kv_backend = self._feature_score_cache(max_D, E)
        keys = torch.tensor([3, 7], dtype=torch.int64)
        rows = torch.randn(2, max_D, dtype=torch.float16)
        dram_kv_backend.set_rows_with_feature_score(
            keys, rows.clone(), torch.tensor([2]), torch.tensor([0.5, 1.5]), False
        )
        stats = dram_kv_backend.set_rows_with_feature_score(
            torch.tensor([3, 7, 11], dtype=torch.int64),
            torch.zeros(3, max_D, dtype=torch.float16),
            torch.tensor([3]),
            torch.tensor([4.0, 2.0, 1.0]),
            True,
            replace_scores=True,
        )
        self.assertEqual(
            stats, _write_counts(skipped_existing=2, skipped_zero=1, rescored=2)
        )
        out = torch.empty(2, max_D, dtype=torch.float16)
        dram_kv_backend.get(keys, out, torch.tensor([2]))
        torch.testing.assert_close(out, rows)
        torch.testing.assert_close(
            self._feature_scores(dram_kv_backend, keys), torch.tensor([4.0, 2.0])
        )
        self.assertEqual(
            sorted(dram_kv_backend.get_keys_in_range(0, E).flatten().tolist()),
            keys.tolist(),
        )

    def test_dram_kv_set_rows_with_feature_score_rejects_bad_args(self) -> None:
        torch.manual_seed(0)
        max_D, E = 8, 1000
        dram_kv_backend = self._feature_score_cache(max_D, E)
        keys = torch.tensor([3, 7], dtype=torch.int64)
        rows = torch.randn(2, max_D, dtype=torch.float16)
        dram_kv_backend.set_rows_with_feature_score(
            keys, rows.clone(), torch.tensor([2]), torch.tensor([0.5, 1.5]), False
        )
        for score in (float("nan"), float("inf")):
            with self.assertRaisesRegex(RuntimeError, "finite init_scores"):
                dram_kv_backend.set_rows_with_feature_score(
                    keys,
                    rows.clone(),
                    torch.tensor([2]),
                    torch.tensor([1.0, score]),
                    True,
                )
        # A count of one non-negative int64 or int32.
        for count in (
            torch.tensor([], dtype=torch.int64),
            torch.tensor([2], dtype=torch.uint8),
            torch.tensor([-1]),
        ):
            with self.assertRaises(RuntimeError):
                dram_kv_backend.set_rows_with_feature_score(
                    keys, rows.clone(), count, torch.ones(2), True
                )
        # A key past the table, which feature score eviction cannot place.
        with self.assertRaisesRegex(RuntimeError, "past the tables' hash size"):
            dram_kv_backend.set_rows_with_feature_score(
                torch.tensor([5, E], dtype=torch.int64),
                rows.clone(),
                torch.tensor([2]),
                torch.ones(2),
                True,
            )
        torch.testing.assert_close(
            self._feature_scores(dram_kv_backend, keys), torch.tensor([0.5, 1.5])
        )
        self.assertEqual(
            sorted(dram_kv_backend.get_keys_in_range(0, E).flatten().tolist()),
            sorted(keys.tolist()),
        )

    def test_dram_kv_set_rows_with_feature_score_needs_the_incremental_histogram(
        self,
    ) -> None:
        """A histogram rebuilt in each round's scan would count twice the rows
        inserted ahead of a paused round's cursor. check_feature_score_writes
        says so before the first write."""
        dram_kv_backend = self._feature_score_cache(
            8, 1000, incremental_histogram=False
        )
        with self.assertRaisesRegex(RuntimeError, "KVZCH_FS_INCREMENTAL_HISTOGRAM"):
            dram_kv_backend.check_feature_score_writes()
        with self.assertRaisesRegex(RuntimeError, "KVZCH_FS_INCREMENTAL_HISTOGRAM"):
            dram_kv_backend.set_rows_with_feature_score(
                torch.tensor([3], dtype=torch.int64),
                torch.ones(1, 8, dtype=torch.float16),
                torch.tensor([1]),
                torch.ones(1),
                False,
            )
        self._feature_score_cache(8, 1000).check_feature_score_writes()

    def test_dram_kv_set_rows_with_feature_score_replaces_scores(self) -> None:
        torch.manual_seed(0)
        max_D, E = 8, 1000
        dram_kv_backend = self._feature_score_cache(max_D, E)
        keys = torch.tensor([3, 7], dtype=torch.int64)
        rows = torch.randn(2, max_D, dtype=torch.float16)
        dram_kv_backend.set_rows_with_feature_score(
            keys, rows.clone(), torch.tensor([2]), torch.tensor([0.5, 1.5]), False
        )
        # The stored keys take the new scores and keep their rows; a new key is
        # inserted at its score.
        all_keys = torch.tensor([3, 7, 11], dtype=torch.int64)
        new_rows = torch.randn(3, max_D, dtype=torch.float16)
        stats = dram_kv_backend.set_rows_with_feature_score(
            all_keys,
            new_rows.clone(),
            torch.tensor([3]),
            torch.tensor([4.0, -1.0, 2.0]),
            False,
            replace_scores=True,
        )
        self.assertEqual(
            stats, _write_counts(inserted=1, skipped_existing=2, rescored=2)
        )
        out = torch.empty(3, max_D, dtype=torch.float16)
        dram_kv_backend.get(all_keys, out, torch.tensor([3]))
        torch.testing.assert_close(out, torch.cat([rows, new_rows[2:]]))
        torch.testing.assert_close(
            self._feature_scores(dram_kv_backend, all_keys),
            torch.tensor([4.0, 0.0, 2.0]),
        )
        # With overwrite, the rows too.
        stats = dram_kv_backend.set_rows_with_feature_score(
            keys,
            new_rows[:2].clone(),
            torch.tensor([2]),
            torch.tensor([6.0, 8.0]),
            True,
            replace_scores=True,
        )
        self.assertEqual(stats, _write_counts(overwritten=2, rescored=2))
        out = torch.empty(2, max_D, dtype=torch.float16)
        dram_kv_backend.get(keys, out, torch.tensor([2]))
        torch.testing.assert_close(out, new_rows[:2])
        torch.testing.assert_close(
            self._feature_scores(dram_kv_backend, keys), torch.tensor([6.0, 8.0])
        )

    def test_dram_kv_incremental_histogram_counts_changed_scores(self) -> None:
        """Rescoring writes, adds and scored reads move the histogram buckets of
        the rows they score."""
        torch.manual_seed(0)
        max_D, E, n, trigger, keep = 8, 100000, 1200, 1000, 800
        keys = torch.randperm(E)[:n].to(torch.int64)
        scores = torch.rand(n) * 100
        # Lifts the lower half above the upper half. Only a histogram that
        # moved their buckets puts the round's boundary among the new scores:
        # the insert scores' boundary is below them all, so nothing would go.
        added = (scores < 50).float() * 100

        def rescore(backend: object) -> None:
            backend.set_rows_with_feature_score(
                keys,
                torch.randn(n, max_D, dtype=torch.float16),
                torch.tensor([n]),
                scores + added,
                False,
                replace_scores=True,
            )

        def add_scores(backend: object) -> None:
            backend.add_feature_scores_existing_only(keys, torch.tensor([n]), added)

        def read_adding_scores(backend: object) -> None:
            backend.get_with_found_mask(
                indices=keys,
                weights=torch.empty(n, max_D, dtype=torch.float16),
                count=torch.tensor([n]),
                found_mask=torch.zeros(n, dtype=torch.uint8),
                scores=added,
            )

        for change in (rescore, add_scores, read_adding_scores):
            with self.subTest(change=change.__name__):
                dram_kv_backend = self._feature_score_cache(max_D, E, trigger, keep)
                dram_kv_backend.set_rows_with_feature_score(
                    keys,
                    torch.randn(n, max_D, dtype=torch.float16),
                    torch.tensor([n]),
                    scores,
                    False,
                )
                change(dram_kv_backend)
                self._check_round_keeps_top_scores(
                    dram_kv_backend, keys, scores + added, max_D, E, keep
                )

    def test_dram_kv_apply_queued_feature_score_decay(self) -> None:
        torch.manual_seed(0)
        max_D, E, n = 8, 1000, 100
        # A round would keep half of the rows.
        dram_kv_backend = self._feature_score_cache(max_D, E, n // 2, n // 2)
        keys = torch.randperm(E)[:n].to(torch.int64)
        scores = torch.rand(n) * 100
        dram_kv_backend.set_rows_with_feature_score(
            keys,
            torch.randn(n, max_D, dtype=torch.float16),
            torch.tensor([n]),
            scores,
            False,
        )
        dram_kv_backend.set_external_feature_score_decay(enabled=True)
        dram_kv_backend.decay_feature_scores(factor=0.5)
        self.assertEqual(dram_kv_backend.pending_feature_score_decay(), 0.5)
        dram_kv_backend.apply_queued_feature_score_decay()
        self.assertEqual(dram_kv_backend.pending_feature_score_decay(), 1.0)
        self.assertEqual(dram_kv_backend.get_keys_in_range(0, E).numel(), n)
        torch.testing.assert_close(
            self._feature_scores(dram_kv_backend, keys), scores * 0.5
        )
        # Spent: a second call decays nothing.
        dram_kv_backend.apply_queued_feature_score_decay()
        torch.testing.assert_close(
            self._feature_scores(dram_kv_backend, keys), scores * 0.5
        )

    def test_dram_kv_decay_feature_scores_takes_factors_in_0_1(self) -> None:
        dram_kv_backend = self._feature_score_cache(8, 1000)
        dram_kv_backend.set_external_feature_score_decay(True)
        dram_kv_backend.decay_feature_scores(1.0)
        for factor in (0.0, -0.5, 1.5, float("nan"), float("inf")):
            with self.subTest(factor=factor), self.assertRaises(RuntimeError):
                dram_kv_backend.decay_feature_scores(factor)

    def test_dram_kv_queued_decay_restores_from_its_floor(self) -> None:
        # Their product, 1e-400, would underflow to 0, which a restore could not
        # queue again.
        dram_kv_backend = self._feature_score_cache(8, 1000)
        dram_kv_backend.set_external_feature_score_decay(True)
        dram_kv_backend.decay_feature_scores(1e-200)
        dram_kv_backend.decay_feature_scores(1e-200)
        pending = dram_kv_backend.pending_feature_score_decay()
        self.assertEqual(pending, sys.float_info.min)
        restored = self._feature_score_cache(8, 1000)
        restored.set_external_feature_score_decay(True)
        restored.decay_feature_scores(pending)
        self.assertEqual(restored.pending_feature_score_decay(), pending)

    def test_dram_kv_decay_feature_scores_needs_external_decay(self) -> None:
        """Rounds apply no queued factor without it, so queueing one fails."""
        dram_kv_backend = self._feature_score_cache(8, 1000)
        for decay in (
            lambda: dram_kv_backend.decay_feature_scores(0.5),
            dram_kv_backend.apply_queued_feature_score_decay,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "set_external_feature_score_decay"
            ):
                decay()
        dram_kv_backend.set_external_feature_score_decay(True)
        dram_kv_backend.decay_feature_scores(0.5)
        self.assertEqual(dram_kv_backend.pending_feature_score_decay(), 0.5)
        # Off again, the factor stays queued for a round with it on.
        dram_kv_backend.set_external_feature_score_decay(False)
        with self.assertRaisesRegex(RuntimeError, "set_external_feature_score_decay"):
            dram_kv_backend.apply_queued_feature_score_decay()
        self.assertEqual(dram_kv_backend.pending_feature_score_decay(), 0.5)

    def test_dram_kv_decay_feature_scores_needs_feature_score_eviction(
        self,
    ) -> None:
        dram_kv_backend = self.generate_fbgemm_kv_backend(
            max_D=8,
            weight_precision=SparseType.FP16,
            enable_l2=False,
            feature_dims=torch.tensor([8], dtype=torch.int64),
            hash_size_cumsum=torch.tensor([0, 1000], dtype=torch.int64),
            backend_type=BackendType.DRAM,
            disable_random_init=True,
        )
        with self.assertRaisesRegex(RuntimeError, "feature score eviction"):
            dram_kv_backend.set_external_feature_score_decay(True)
        with self.assertRaisesRegex(RuntimeError, "feature score eviction"):
            dram_kv_backend.decay_feature_scores(0.5)
        with self.assertRaisesRegex(RuntimeError, "feature score eviction"):
            dram_kv_backend.pending_feature_score_decay()

    def test_dram_kv_feature_score_writes_need_feature_score_eviction(
        self,
    ) -> None:
        torch.manual_seed(0)
        max_D, E = 8, 1000
        keys = torch.randperm(E)[:4]
        rows = torch.randn(4, max_D, dtype=torch.float16)
        counter_backend = self.generate_fbgemm_kv_backend(
            max_D=max_D,
            weight_precision=SparseType.FP16,
            enable_l2=False,
            feature_dims=torch.tensor([max_D], dtype=torch.int64),
            hash_size_cumsum=torch.tensor([0, E], dtype=torch.int64),
            backend_type=BackendType.DRAM,
            eviction_policy=EvictionPolicy(
                eviction_trigger_mode=4,  # id count
                eviction_strategy=1,  # counter
                counter_thresholds=[1],
                counter_decay_rates=[0.5],
                training_id_eviction_trigger_count=[_NEVER_EVICT_ROWS],
                training_id_keep_count=[_NEVER_EVICT_ROWS],
                enable_eviction_for_feature_score_eviction_policy=[True],
            ),
            disable_random_init=True,
        )
        # The scores would land in the counts the counter policy evicts by.
        with self.assertRaisesRegex(RuntimeError, "feature score eviction"):
            counter_backend.set_rows_with_feature_score(
                keys, rows.clone(), torch.tensor([4]), torch.ones(4), False
            )
        self.assertEqual(counter_backend.get_keys_in_range(0, E).numel(), 0)
        self.assertEqual(
            counter_backend.add_feature_scores_existing_only(
                keys, torch.tensor([4]), torch.ones(4)
            ),
            -1,
        )
        # Without eviction, the rows are stored, with no scores to add to.
        plain_backend = self.generate_fbgemm_kv_backend(
            max_D=max_D,
            weight_precision=SparseType.FP16,
            enable_l2=False,
            feature_dims=torch.tensor([max_D], dtype=torch.int64),
            hash_size_cumsum=torch.tensor([0, E], dtype=torch.int64),
            backend_type=BackendType.DRAM,
            disable_random_init=True,
        )
        stats = plain_backend.set_rows_with_feature_score(
            keys, rows.clone(), torch.tensor([4]), torch.ones(4), False
        )
        self.assertEqual(stats, _write_counts(inserted=4))
        out = torch.empty(4, max_D, dtype=torch.float16)
        plain_backend.get(keys, out, torch.tensor([4]))
        torch.testing.assert_close(out, rows)
        self.assertEqual(
            plain_backend.add_feature_scores_existing_only(
                keys, torch.tensor([4]), torch.ones(4)
            ),
            -1,
        )

    def test_dram_kv_set_rows_with_serving_qdq(self) -> None:
        torch.manual_seed(0)
        max_D, dim, E = 12, 8, 1000
        # The first dim columns of a row are published at INT4.
        dram_kv_backend = self._feature_score_cache(
            max_D,
            E,
            row_storage_config=torch.classes.fbgemm.RowStorageConfig(
                dim, serving_qdq_bit_rate=4
            ),
        )
        keys = torch.randperm(E)[:16]
        rows = torch.zeros(16, max_D, dtype=torch.float16)
        rows[:, :dim] = torch.randn(16, dim, dtype=torch.float16)
        dram_kv_backend.set_rows_with_feature_score(
            keys, rows.clone(), torch.tensor([16]), torch.ones(16), overwrite=False
        )
        stored = torch.empty(16, dim, dtype=torch.float16)
        dram_kv_backend.get(keys, stored, torch.tensor([16]))

        def round_trip(x: torch.Tensor) -> torch.Tensor:
            return torch.ops.fbgemm.FusedNBitRowwiseQuantizedSBHalfToFloatOrHalf(
                torch.ops.fbgemm.FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf(x, 4),
                4,
                1,
            )

        # What serving decodes from the INT4 publish of the stored rows is the
        # stored rows themselves.
        torch.testing.assert_close(round_trip(stored), stored, atol=0, rtol=0)
        torch.testing.assert_close(
            stored, round_trip(rows[:, :dim].contiguous()), atol=0.5, rtol=0
        )
        self.assertFalse(torch.equal(stored, rows[:, :dim]))

    def test_dram_kv_add_feature_scores_existing_only(self) -> None:
        max_D, E = 8, 1000
        dram_kv_backend = self._feature_score_cache(max_D, E)
        keys = torch.tensor([5, 6], dtype=torch.int64)
        dram_kv_backend.set_rows_with_feature_score(
            keys,
            torch.ones(2, max_D, dtype=torch.float16),
            torch.tensor([2]),
            torch.tensor([1.0, 2.0]),
            False,
        )
        missing = torch.tensor([42], dtype=torch.int64)
        updated = dram_kv_backend.add_feature_scores_existing_only(
            indices=torch.cat([keys, missing]),
            count=torch.tensor([3]),
            scores=torch.tensor([0.5, 0.5, 9.0]),
        )
        self.assertEqual(updated, 2)
        torch.testing.assert_close(
            self._feature_scores(dram_kv_backend, keys), torch.tensor([1.5, 2.5])
        )
        # A count past the keys or the scores.
        with self.assertRaises(RuntimeError):
            dram_kv_backend.add_feature_scores_existing_only(
                keys, torch.tensor([3]), torch.tensor([0.5, 0.5, 0.5])
            )
        with self.assertRaises(RuntimeError):
            dram_kv_backend.add_feature_scores_existing_only(
                keys, torch.tensor([2]), torch.tensor([0.5])
            )
        for score in (float("nan"), float("inf")):
            with self.assertRaisesRegex(RuntimeError, "finite scores"):
                dram_kv_backend.add_feature_scores_existing_only(
                    keys, torch.tensor([2]), torch.tensor([0.5, score])
                )
        for count in (
            torch.tensor([], dtype=torch.int64),
            torch.tensor([2], dtype=torch.uint8),
            torch.tensor([-1]),
        ):
            with self.assertRaises(RuntimeError):
                dram_kv_backend.add_feature_scores_existing_only(
                    keys, count, torch.tensor([0.5, 0.5])
                )
        torch.testing.assert_close(
            self._feature_scores(dram_kv_backend, keys), torch.tensor([1.5, 2.5])
        )
        self.assertEqual(
            sorted(dram_kv_backend.get_keys_in_range(0, E).flatten().tolist()),
            [5, 6],
        )

    def test_dram_kv_add_feature_scores_existing_only_many_keys(self) -> None:
        torch.manual_seed(0)
        max_D, E, n, num_reads = 8, 10**6, 3000, 20000
        # With the CU cache's read knobs, the num_reads keys take the segmented
        # shard reads, their lookups prefetched 8 ahead.
        cu_cache_reads = {
            "KVZCH_DRAM_LOOKUP_PREFETCH_DISTANCE": "8",
            "KVZCH_DRAM_SEGMENTED_SHARD_READS": "1",
            "KVZCH_PARALLEL_DRAM_SHARD_INPUT": "1",
            "KVZCH_SKIP_DRAM_PERF_TIMING": "1",
        }
        for env in ({}, cu_cache_reads):
            with self.subTest(env=env), patch.dict("os.environ", env):
                dram_kv_backend = self._feature_score_cache(max_D, E)
                # The first n are stored, the rest are not.
                all_keys = torch.randperm(E)[: 2 * n].to(torch.int64)
                init_scores = torch.rand(n) * 10
                dram_kv_backend.set_rows_with_feature_score(
                    all_keys[:n],
                    torch.randn(n, max_D, dtype=torch.float16),
                    torch.tensor([n]),
                    init_scores,
                    False,
                )
                positions = torch.randint(0, 2 * n, (num_reads,))
                read_scores = torch.randn(num_reads)
                updated = dram_kv_backend.add_feature_scores_existing_only(
                    all_keys[positions], torch.tensor([num_reads]), read_scores
                )
                stored = positions < n
                self.assertEqual(updated, int(stored.sum()))
                expected = init_scores.index_add(
                    0, positions[stored], read_scores[stored].clamp(min=0)
                )
                torch.testing.assert_close(
                    self._feature_scores(dram_kv_backend, all_keys[:n]), expected
                )
                self.assertEqual(
                    sorted(dram_kv_backend.get_keys_in_range(0, E).flatten().tolist()),
                    sorted(all_keys[:n].tolist()),
                )

    def test_dram_kv_found_mask_reads_add_feature_scores(self) -> None:
        torch.manual_seed(0)
        max_D, E = 8, 1000
        dram_kv_backend = self._feature_score_cache(max_D, E)
        keys = torch.tensor([5, 6], dtype=torch.int64)
        rows = torch.randn(2, max_D, dtype=torch.float16)
        dram_kv_backend.set_rows_with_feature_score(
            keys, rows.clone(), torch.tensor([2]), torch.tensor([1.0, 2.0]), False
        )
        indices = torch.tensor([6, 42, 5], dtype=torch.int64)
        weights = torch.zeros(3, max_D, dtype=torch.float16)
        found_mask = torch.zeros(3, dtype=torch.uint8)
        dram_kv_backend.get_with_found_mask(
            indices=indices,
            weights=weights,
            count=torch.tensor([3]),
            found_mask=found_mask,
            scores=torch.tensor([0.5, 9.0, -1.0]),
        )
        torch.testing.assert_close(
            found_mask, torch.tensor([1, 0, 1], dtype=torch.uint8)
        )
        torch.testing.assert_close(weights[[0, 2]], rows[[1, 0]])
        # Key 6 takes 0.5 and key 5 nothing, its score being negative; key 42
        # stays absent.
        torch.testing.assert_close(
            self._feature_scores(dram_kv_backend, keys), torch.tensor([1.0, 2.5])
        )
        self.assertEqual(
            sorted(dram_kv_backend.get_keys_in_range(0, E).flatten().tolist()),
            [5, 6],
        )
        with self.assertRaisesRegex(RuntimeError, "finite scores"):
            dram_kv_backend.get_with_found_mask(
                indices=indices,
                weights=weights,
                count=torch.tensor([3]),
                found_mask=found_mask,
                scores=torch.tensor([0.5, float("nan"), 0.5]),
            )

    def test_dram_kv_payload_reads_add_feature_scores(self) -> None:
        torch.manual_seed(0)
        dim, E = 16, 1000
        dram_kv_backend = self._feature_score_cache(
            dim,
            E,
            row_storage_config=torch.classes.fbgemm.RowStorageConfig(
                dim,
                serving_qdq_bit_rate=4,
                serving_qdq_group_size=8,
                packed_storage=True,
            ),
        )
        keys = torch.tensor([5, 6, 7], dtype=torch.int64)
        rows = torch.randn(3, dim, dtype=torch.float16)
        # No serving fixed point, so kept as fp16 outside its packed block.
        rows[2, 3] = float("inf")
        dram_kv_backend.set_rows_with_feature_score(
            keys, rows, torch.tensor([3]), torch.tensor([1.0, 2.0, 3.0]), False
        )
        indices = torch.tensor([7, 42, 5, 6], dtype=torch.int64)
        payloads = torch.full(
            (4, dram_kv_backend.hbm_written_row_bytes()), 0xAB, dtype=torch.uint8
        )
        found_mask = torch.zeros(4, dtype=torch.uint8)
        dram_kv_backend.get_int8_payloads(
            indices=indices,
            rows=payloads,
            count=torch.tensor([4]),
            found_mask=found_mask,
            scores=torch.tensor([0.5, 9.0, 0.25, -1.0]),
        )
        # Key 7 is present, with no g8 bytes to read.
        torch.testing.assert_close(
            found_mask,
            torch.tensor(
                [KVFound.FP16_FALLBACK, KVFound.ABSENT, KVFound.FOUND, KVFound.FOUND],
                dtype=torch.uint8,
            ),
        )
        self.assertEqual(int(payloads[:2].count_nonzero()), 0)
        self.assertGreater(int(payloads[2:].count_nonzero()), 0)
        torch.testing.assert_close(
            self._feature_scores(dram_kv_backend, keys),
            torch.tensor([1.25, 2.0, 3.5]),
        )
        self.assertEqual(
            sorted(dram_kv_backend.get_keys_in_range(0, E).flatten().tolist()),
            [5, 6, 7],
        )

    def test_dram_kv_feature_score_eviction_keeps_top_scores(self) -> None:
        torch.manual_seed(0)
        max_D, E, n, trigger, keep = 8, 100000, 1200, 1000, 800
        dram_kv_backend = self._feature_score_cache(max_D, E, trigger, keep)
        keys = torch.randperm(E)[:n].to(torch.int64)
        scores = torch.rand(n) * 100
        dram_kv_backend.set_rows_with_feature_score(
            keys,
            torch.randn(n, max_D, dtype=torch.float16),
            torch.tensor([n]),
            scores,
            False,
        )
        self._check_round_keeps_top_scores(
            dram_kv_backend, keys, scores, max_D, E, keep
        )

    @given(
        T=st.integers(min_value=2, max_value=10),
        D=st.integers(min_value=2, max_value=128),
        log_E=st.integers(min_value=2, max_value=3),
        weights_precision=st.sampled_from([SparseType.FP32, SparseType.FP16]),
        enable_l2=st.sampled_from([True, False]),
    )
    @settings(**default_settings)
    def test_dram_enable_backend_return_whole_row(
        self,
        T: int,
        D: int,
        log_E: int,
        weights_precision: SparseType,
        enable_l2: bool,
    ) -> None:
        kv_zch_params = KVZCHParams(
            enable_optimizer_offloading=True,
            backend_return_whole_row=True,  # whole row will be returned to KVT
        )
        metaheader_dim: int = 16 // (weights_precision.bit_rate() // 8)
        opt_dim: int = 4 // (weights_precision.bit_rate() // 8)
        emb, Es, Ds = self.generate_fbgemm_kv_tbe(
            T,
            D,
            log_E,
            weights_precision,
            mixed=True,
            enable_l2=enable_l2,
            kv_zch_params=kv_zch_params,
            backend_type=BackendType.DRAM,
        )
        dtype = weights_precision.as_dtype()
        row_offset = 0
        max_D = max(Ds)
        N = 4

        for E, D in zip(Es, Ds):
            # create random index tensor with size N, valued from [0, N-1] unordered
            indices = torch.randperm(N)
            # insert the weights with the corresponding indices into the table
            # which will also populate the metaheader with weight_id at front
            weights = torch.arange(N * D, dtype=dtype).view(N, D)
            padded_weights = torch.nn.functional.pad(weights, (0, max_D - D))
            # emb.ssd_db.set_kv_to_storage(indices + row_offset, padded_weights)
            tensor_wrapper = torch.classes.fbgemm.KVTensorWrapper(
                shape=[E, D],  # only write D from weights
                dtype=dtype,
                row_offset=row_offset,
                snapshot_handle=None,
            )
            tensor_wrapper.set_dram_db_wrapper(emb.ssd_db)
            tensor_wrapper.set_weights_and_ids(padded_weights, indices)

            # reset KVT's shape to full dim to get whole row
            tensor_wrapper = torch.classes.fbgemm.KVTensorWrapper(
                shape=[E, metaheader_dim + pad4(D) + pad4(opt_dim)],
                dtype=dtype,
                row_offset=row_offset,
                snapshot_handle=None,
            )
            tensor_wrapper.set_dram_db_wrapper(emb.ssd_db)

            # Call narrow which should fetch the whole row
            narrowed = tensor_wrapper.narrow(0, 0, N)
            opt_offset = metaheader_dim + pad4(D)

            for i in range(N):
                # Check if the id matches
                torch.testing.assert_close(
                    narrowed[i, : metaheader_dim // 2].view(torch.int64),
                    torch.tensor([i + row_offset], dtype=torch.int64),
                )
                packed_metadata = int(
                    narrowed[i, metaheader_dim // 2 : metaheader_dim]
                    .view(torch.int64)
                    .item()
                )
                self.assertNotEqual(packed_metadata & 0xFFFFFFFF, 0)

                # Check if weight matches the one passed in with weights
                torch.testing.assert_close(
                    narrowed[i, metaheader_dim:opt_offset],
                    weights[indices.tolist().index(i)],
                )

            # The trailing opt part should all be init'ed with 0s
            torch.testing.assert_close(
                narrowed[:, opt_offset : opt_offset + opt_dim],
                torch.zeros(N, opt_dim, dtype=dtype),
            )
            original_narrowed = narrowed.clone()
            checkpoint_ids = (
                original_narrowed[:, : metaheader_dim // 2]
                .contiguous()
                .view(torch.int64)
                .reshape(-1)
            )
            checkpoint_view_ids = checkpoint_ids - row_offset
            checkpoint_rows = original_narrowed.clone()
            checkpoint_rows[:, : metaheader_dim // 2] = checkpoint_view_ids.view(
                dtype
            ).reshape(N, -1)
            checkpoint_rows[:, metaheader_dim:opt_offset] += 100
            tensor_wrapper.set_prefixed_weights_and_ids(
                checkpoint_rows, checkpoint_view_ids
            )
            restored = tensor_wrapper.narrow(0, 0, N)
            expected_restored = checkpoint_rows.clone()
            expected_restored[:, : metaheader_dim // 2] = checkpoint_ids.view(
                dtype
            ).reshape(N, -1)
            torch.testing.assert_close(restored, expected_restored, equal_nan=True)

            zero_timestamp_rows = checkpoint_rows.clone()
            zero_timestamp_metadata = zero_timestamp_rows[
                :, metaheader_dim // 2 : metaheader_dim
            ].view(torch.int64)
            checkpoint_count = 7
            zero_timestamp_metadata.fill_(-(1 << 63) | (checkpoint_count << 32))
            tensor_wrapper.set_prefixed_weights_and_ids(
                zero_timestamp_rows, checkpoint_view_ids
            )
            restored_metadata = tensor_wrapper.narrow(0, 0, N)[
                :, metaheader_dim // 2 : metaheader_dim
            ].view(torch.int64)
            self.assertTrue(torch.all(restored_metadata.bitwise_and(0xFFFFFFFF) != 0))
            torch.testing.assert_close(
                restored_metadata.bitwise_right_shift(32).bitwise_and(0x7FFFFFFF),
                torch.full_like(restored_metadata, checkpoint_count),
            )

            zero_payload_row = checkpoint_rows[:1].clone()
            zero_payload_row[:, metaheader_dim:] = 0
            # Integer timestamps can encode NaNs when viewed as FP16.
            zero_payload_metadata = zero_payload_row[
                :, metaheader_dim // 2 : metaheader_dim
            ].view(torch.int64)
            zero_payload_metadata.bitwise_and_(-1 << 16).bitwise_or_(0xFE01)
            tensor_wrapper.set_prefixed_weights_and_ids(
                zero_payload_row, checkpoint_view_ids[:1]
            )
            zero_payload_restored = tensor_wrapper.narrow(0, 0, 1)
            torch.testing.assert_close(
                zero_payload_restored[:, metaheader_dim:],
                torch.zeros_like(zero_payload_restored[:, metaheader_dim:]),
            )

            missing_row = torch.zeros_like(original_narrowed[:1])
            before_missing_restore = tensor_wrapper.narrow(0, 0, 1)
            if dtype == torch.float16:
                self.assertTrue(
                    torch.isnan(
                        before_missing_restore[:, metaheader_dim // 2 : metaheader_dim]
                    ).any()
                )
            tensor_wrapper.set_prefixed_weights_and_ids(
                missing_row, checkpoint_view_ids[:1]
            )
            # Whole rows contain integer metadata reinterpreted as floats.
            # A no-op restore must preserve every byte, including NaN bit patterns.
            torch.testing.assert_close(
                tensor_wrapper.narrow(0, 0, 1).contiguous().view(torch.uint8),
                before_missing_restore.contiguous().view(torch.uint8),
                rtol=0,
                atol=0,
            )

            mismatched_ids = checkpoint_view_ids.clone()
            mismatched_ids[0] += 1
            with self.assertRaisesRegex(
                RuntimeError,
                "caller-provided checkpoint view IDs must match embedded row IDs",
            ):
                tensor_wrapper.set_prefixed_weights_and_ids(
                    checkpoint_rows, mismatched_ids
                )

            tensor_wrapper.set_prefixed_weights_and_ids(
                checkpoint_rows, checkpoint_view_ids.to(torch.int32)
            )
            torch.testing.assert_close(
                tensor_wrapper.narrow(0, 0, N), expected_restored, equal_nan=True
            )
            with self.assertRaisesRegex(
                RuntimeError, "ids must have dtype int32 or int64"
            ):
                tensor_wrapper.set_prefixed_weights_and_ids(
                    checkpoint_rows, checkpoint_view_ids.to(torch.float32)
                )
            with self.assertRaisesRegex(
                RuntimeError,
                "ids and weights must have the same number of rows",
            ):
                tensor_wrapper.set_prefixed_weights_and_ids(
                    original_narrowed, checkpoint_ids[:-1]
                )
            strided_rows = torch.empty((N, 2 * checkpoint_rows.size(1)), dtype=dtype)[
                :, ::2
            ]
            strided_rows.copy_(checkpoint_rows)
            self.assertFalse(strided_rows.is_contiguous())
            tensor_wrapper.set_prefixed_weights_and_ids(
                strided_rows, checkpoint_view_ids
            )
            torch.testing.assert_close(
                tensor_wrapper.narrow(0, 0, N), expected_restored, equal_nan=True
            )

            sparse_ids = torch.tensor([11, 1_000_003, 42, 9_000_001], dtype=torch.int64)
            sparse_rows = original_narrowed.clone()
            sparse_rows[:, : metaheader_dim // 2] = sparse_ids.view(dtype).reshape(
                N, -1
            )
            sparse_rows[1, metaheader_dim // 2 : metaheader_dim] = 0
            range_wrapper = torch.classes.fbgemm.KVTensorWrapper(
                shape=[E, sparse_rows.size(1)],
                dtype=dtype,
                row_offset=row_offset,
                snapshot_handle=None,
                only_load_weight=True,
            )
            range_wrapper.set_dram_db_wrapper(emb.ssd_db)
            neighboring_ids = torch.arange(N, dtype=torch.int64)
            neighboring_before = range_wrapper.get_weights_by_ids(neighboring_ids)
            unoffset_before = None
            if row_offset != 0:
                unoffset_before = range_wrapper.get_weights_by_ids(
                    sparse_ids - row_offset
                )
            malformed_rows = sparse_rows[:, :1].contiguous()

            range_wrapper.set_range(0, 0, 0, sparse_rows[:0].contiguous())
            torch.testing.assert_close(
                range_wrapper.get_weights_by_ids(neighboring_ids)
                .contiguous()
                .view(torch.uint8),
                neighboring_before.contiguous().view(torch.uint8),
                rtol=0,
                atol=0,
            )

            with self.assertRaisesRegex(
                RuntimeError,
                "weights row count must equal the requested range length",
            ):
                range_wrapper.set_range(0, 0, N, sparse_rows[:-1].contiguous())

            with self.assertRaisesRegex(RuntimeError, "weights must be contiguous"):
                range_wrapper.set_range(0, 0, N, sparse_rows[:, ::2])

            with self.assertRaisesRegex(
                RuntimeError,
                "each checkpoint row must contain the 8-byte ID header",
            ):
                range_wrapper.set_range(0, 0, N, malformed_rows)

            absent_row = torch.zeros_like(sparse_rows[:1])
            range_wrapper.set_range(0, 0, 1, absent_row)
            torch.testing.assert_close(
                range_wrapper.get_weights_by_ids(neighboring_ids)
                .contiguous()
                .view(torch.uint8),
                neighboring_before.contiguous().view(torch.uint8),
                rtol=0,
                atol=0,
            )

            range_wrapper.set_range(0, 0, N, sparse_rows)

            present = torch.tensor([0, 2, 3], dtype=torch.int64)
            restored_sparse = range_wrapper.get_weights_by_ids(
                sparse_ids.index_select(0, present)
            )
            expected_sparse = sparse_rows.index_select(0, present)
            expected_sparse[:, : metaheader_dim // 2] = (
                (sparse_ids.index_select(0, present) + row_offset)
                .view(dtype)
                .reshape(present.numel(), -1)
            )
            torch.testing.assert_close(restored_sparse, expected_sparse, equal_nan=True)
            neighboring_after = range_wrapper.get_weights_by_ids(neighboring_ids)
            torch.testing.assert_close(
                neighboring_after, neighboring_before, equal_nan=True
            )
            if unoffset_before is not None:
                torch.testing.assert_close(
                    range_wrapper.get_weights_by_ids(sparse_ids - row_offset),
                    unoffset_before,
                    equal_nan=True,
                )

            overwide_rows = torch.cat(
                [sparse_rows, torch.ones(N, 3, dtype=dtype)], dim=1
            )
            range_wrapper.set_range(0, 0, N, overwide_rows)
            restored_overwide = range_wrapper.get_weights_by_ids(
                sparse_ids.index_select(0, present)
            )
            torch.testing.assert_close(
                restored_overwide, expected_sparse, equal_nan=True
            )

            for missing_index in (0, N - 1):
                with self.subTest(missing_index=missing_index):
                    variant_ids = sparse_ids + (missing_index + 1) * 10_000_000
                    variant_rows = original_narrowed.clone()
                    variant_rows[:, : metaheader_dim // 2] = variant_ids.view(
                        dtype
                    ).reshape(N, -1)
                    before_missing = range_wrapper.get_weights_by_ids(
                        variant_ids[missing_index : missing_index + 1]
                    )
                    variant_rows[
                        missing_index,
                        metaheader_dim // 2 : metaheader_dim,
                    ] = 0

                    range_wrapper.set_range(0, 0, N, variant_rows)

                    restored_variant = range_wrapper.get_weights_by_ids(variant_ids)
                    torch.testing.assert_close(
                        restored_variant[missing_index : missing_index + 1],
                        before_missing,
                        equal_nan=True,
                    )
                    present_variant = torch.tensor(
                        [i for i in range(N) if i != missing_index],
                        dtype=torch.int64,
                    )
                    expected_variant = variant_rows.index_select(
                        0, present_variant
                    ).clone()
                    expected_variant[:, : metaheader_dim // 2] = (
                        (variant_ids.index_select(0, present_variant) + row_offset)
                        .view(dtype)
                        .reshape(present_variant.numel(), -1)
                    )
                    torch.testing.assert_close(
                        restored_variant.index_select(0, present_variant),
                        expected_variant,
                        equal_nan=True,
                    )
            row_offset += E

    @given(
        **default_st,
        backend_type=st.sampled_from(
            [BackendType.SSD, BackendType.DRAM, BackendType.DRAM_SSD]
        ),
    )
    @settings(**default_settings)
    def test_disable_random_init_functionality(
        self,
        T: int,
        D: int,
        log_E: int,
        mixed: bool,
        weights_precision: SparseType,
        backend_type: BackendType,
    ) -> None:
        """
        Test that disable_random_init=True results in zero-initialized embeddings
        for missing indices, instead of random values.
        """
        E = int(10**log_E)
        max_D = D * 4

        with tempfile.TemporaryDirectory() as ssd_directory:
            # Create backend with disable_random_init=True using the helper method
            backend_disabled = self.generate_fbgemm_kv_backend(
                max_D=max_D,
                weight_precision=weights_precision,
                enable_l2=False,
                backend_type=backend_type,
                ssd_directory=(
                    ssd_directory
                    if (
                        backend_type == BackendType.SSD
                        or backend_type == BackendType.DRAM_SSD
                    )
                    else None
                ),
                disable_random_init=True,  # This is the key parameter we're testing
                backend_return_whole_row=True,
            )

            # Generate some random indices that don't exist in the backend
            missing_indices = torch.as_tensor(
                np.random.choice(E, replace=False, size=(5,)), dtype=torch.int64
            )

            # Create output tensor
            output_weights = torch.empty(5, max_D, dtype=weights_precision.as_dtype())
            count = torch.tensor([5], dtype=torch.int64)

            # Get weights for missing indices (should be zero-initialized)
            backend_disabled.get(missing_indices, output_weights, count)  # pyre-ignore
            torch.cuda.synchronize()

            # All values should be zero since disable_random_init=True
            # and these indices don't exist in the backend
            expected_zeros = torch.zeros_like(output_weights)
            torch.testing.assert_close(
                output_weights,
                expected_zeros,
                atol=1e-8,
                rtol=1e-8,
            )

    @given(
        **default_st,
        backend_type=st.sampled_from(
            [BackendType.SSD, BackendType.DRAM, BackendType.DRAM_SSD]
        ),
    )
    @settings(**default_settings)
    def test_disable_random_init_vs_enable_random_init(
        self,
        T: int,
        D: int,
        log_E: int,
        mixed: bool,
        weights_precision: SparseType,
        backend_type: BackendType,
    ) -> None:
        """
        Test that disable_random_init=False (default) produces different values
        than disable_random_init=True for missing indices.
        """
        E = int(10**log_E)
        max_D = D * 4

        with tempfile.TemporaryDirectory() as ssd_directory1, tempfile.TemporaryDirectory() as ssd_directory2:
            # Create backend with disable_random_init=False (default behavior) using the helper method
            backend_enabled = self.generate_fbgemm_kv_backend(
                max_D=max_D,
                weight_precision=weights_precision,
                enable_l2=False,
                backend_type=backend_type,
                ssd_directory=(
                    ssd_directory1
                    if (
                        backend_type == BackendType.SSD
                        or backend_type == BackendType.DRAM_SSD
                    )
                    else None
                ),
                disable_random_init=False,  # Default behavior (random init enabled)
                backend_return_whole_row=True,
            )

            # Create backend with disable_random_init=True using the helper method
            backend_disabled = self.generate_fbgemm_kv_backend(
                max_D=max_D,
                weight_precision=weights_precision,
                enable_l2=False,
                backend_type=backend_type,
                ssd_directory=(
                    ssd_directory2
                    if (
                        backend_type == BackendType.SSD
                        or backend_type == BackendType.DRAM_SSD
                    )
                    else None
                ),
                disable_random_init=True,  # Disable random init
                backend_return_whole_row=True,
            )

            # Generate some random indices that don't exist in either backend
            missing_indices = torch.as_tensor(
                np.random.choice(E, replace=False, size=(5,)), dtype=torch.int64
            )

            # Create output tensors
            output_enabled = torch.empty(5, max_D, dtype=weights_precision.as_dtype())
            output_disabled = torch.empty(5, max_D, dtype=weights_precision.as_dtype())
            count = torch.tensor([5], dtype=torch.int64)

            # Get weights for missing indices from both backends
            backend_enabled.get(missing_indices, output_enabled, count)  # pyre-ignore
            backend_disabled.get(missing_indices, output_disabled, count)  # pyre-ignore
            torch.cuda.synchronize()

            # The disabled backend should produce all zeros
            expected_zeros = torch.zeros_like(output_disabled)
            torch.testing.assert_close(
                output_disabled,
                expected_zeros,
                atol=1e-8,
                rtol=1e-8,
            )

            # The enabled backend should produce random values within the init range
            # Check that values are within the expected range [-0.01, 0.01]
            self.assertTrue(torch.all(output_enabled >= -0.01))
            self.assertTrue(torch.all(output_enabled <= 0.01))

            # The two outputs should be different (random vs zeros)
            # We check that they are NOT equal (with some tolerance for numerical precision)
            with self.assertRaises(AssertionError):
                torch.testing.assert_close(
                    output_enabled,
                    output_disabled,
                    atol=1e-6,
                    rtol=1e-6,
                )

    @given(**default_st)
    @settings(**default_settings)
    def test_ssd_blob_db_config(
        self,
        T: int,
        D: int,
        log_E: int,
        mixed: bool,
        weights_precision: SparseType,
    ) -> None:
        """
        Test ssd db backend could be set and get as expected when enable_blob_db config is turned on.
        """
        E = int(10**log_E)
        max_D = D * 4

        with tempfile.TemporaryDirectory() as ssd_directory:
            ssd_blob_db = self.generate_fbgemm_kv_backend(
                max_D=max_D,
                weight_precision=weights_precision,
                enable_l2=False,
                backend_type=BackendType.SSD,
                ssd_directory=ssd_directory,
                disable_random_init=True,
                enable_blob_db=True,
            )

            set_indices = torch.as_tensor(
                np.random.choice(E, replace=False, size=(5,)), dtype=torch.int64
            )
            get_indices = set_indices.clone()
            values = torch.randn(5, max_D, dtype=weights_precision.as_dtype())
            count = torch.tensor([5], dtype=torch.int64)
            # pyre-ignore
            ssd_blob_db.set(set_indices, values, count)

            # pyre-ignore
            ssd_blob_db.wait_util_filling_work_done()

            output = torch.empty_like(values)
            # pyre-ignore
            ssd_blob_db.get(get_indices, output, count)

            torch.testing.assert_close(
                output,
                values,
                atol=1e-8,
                rtol=1e-8,
            )

    def test_dram_ssd_backend_construction(self) -> None:
        """Test that BackendType.DRAM_SSD can construct a composite backend."""
        max_D = 132
        E = 20
        weight_precision = SparseType.FP32
        T = 4
        feature_dims = torch.tensor([64, 32, 128, 64], dtype=torch.int64)
        hash_size_cumsum = torch.tensor(
            [0, E // T, 2 * E // T, 3 * E // T, E + 10], dtype=torch.int64
        )
        with tempfile.TemporaryDirectory() as ssd_directory:
            dram_ssd_backend = self.generate_fbgemm_kv_backend(
                max_D=max_D,
                weight_precision=weight_precision,
                enable_l2=False,
                feature_dims=feature_dims,
                hash_size_cumsum=hash_size_cumsum,
                backend_type=BackendType.DRAM_SSD,
                flushing_block_size=1000,
                ssd_directory=ssd_directory,
                backend_return_whole_row=True,
            )
            self.assertIsNotNone(dram_ssd_backend)

            # Write data and read it back
            indices = torch.arange(E, dtype=torch.int64)
            weights = torch.randn(E, max_D, dtype=weight_precision.as_dtype())
            weights_out = torch.empty_like(weights)
            count = torch.as_tensor([E])

            dram_ssd_backend.set(indices, weights, count)  # pyre-ignore
            dram_ssd_backend.get(indices.clone(), weights_out, count)  # pyre-ignore

            torch.testing.assert_close(weights, weights_out, atol=1e-8, rtol=1e-8)

    def test_dram_ssd_flush_and_read(self) -> None:
        """Test that flush writes dirty DRAM blocks to SSD and data is recoverable."""
        max_D = 132
        E = 20
        weight_precision = SparseType.FP32
        T = 4
        feature_dims = torch.tensor([64, 32, 128, 64], dtype=torch.int64)
        hash_size_cumsum = torch.tensor(
            [0, E // T, 2 * E // T, 3 * E // T, E + 10], dtype=torch.int64
        )
        with tempfile.TemporaryDirectory() as ssd_directory:
            dram_ssd_backend = self.generate_fbgemm_kv_backend(
                max_D=max_D,
                weight_precision=weight_precision,
                enable_l2=False,
                feature_dims=feature_dims,
                hash_size_cumsum=hash_size_cumsum,
                backend_type=BackendType.DRAM_SSD,
                flushing_block_size=1000,
                ssd_directory=ssd_directory,
                backend_return_whole_row=True,
            )

            # Write data
            indices = torch.arange(E, dtype=torch.int64)
            weights = torch.randn(E, max_D, dtype=weight_precision.as_dtype())
            count = torch.as_tensor([E])
            dram_ssd_backend.set(indices, weights, count)  # pyre-ignore

            # Flush dirty DRAM blocks to SSD
            dram_ssd_backend.flush()  # pyre-ignore

            # Read back after flush
            weights_out = torch.empty_like(weights)
            dram_ssd_backend.get(indices.clone(), weights_out, count)  # pyre-ignore
            torch.testing.assert_close(weights, weights_out, atol=1e-8, rtol=1e-8)

    def test_dram_ssd_get_keys_in_range(self) -> None:
        """Test get_keys_in_range_by_snapshot for DRAM_SSD backend."""
        max_D = 132
        E = 20
        weight_precision = SparseType.FP32
        T = 4
        feature_dims = torch.tensor([64, 32, 128, 64], dtype=torch.int64)
        hash_size_cumsum = torch.tensor(
            [0, E // T, 2 * E // T, 3 * E // T, E + 10], dtype=torch.int64
        )
        with tempfile.TemporaryDirectory() as ssd_directory:
            dram_ssd_backend = self.generate_fbgemm_kv_backend(
                max_D=max_D,
                weight_precision=weight_precision,
                enable_l2=False,
                feature_dims=feature_dims,
                hash_size_cumsum=hash_size_cumsum,
                backend_type=BackendType.DRAM_SSD,
                flushing_block_size=1000,
                ssd_directory=ssd_directory,
                backend_return_whole_row=True,
            )

            # Build whole rows with the key embedded in the MetaHeader. The
            # MetaHeader occupies the first 16 bytes of each row: int64 key
            # (bytes 0-7), then timestamp/count/used. For FP32 that is the first
            # 4 floats; the key is the first 2 floats bit-cast from int64.
            keys = torch.arange(E, dtype=torch.int64)
            rows = torch.randn(E, max_D, dtype=weight_precision.as_dtype())
            rows[:, :2] = keys.view(torch.int64).view(E, 1).view(torch.float32)
            # Mark each block used (used = highest bit of the uint32 at byte 12).
            rows[:, 3] = (
                torch.full((E,), 0x80000000, dtype=torch.int64)
                .to(torch.int32)
                .view(torch.float32)
            )

            # Write whole rows directly to the SSD tier.
            dram_ssd_backend.set_range_to_storage(rows, 0, E)  # pyre-ignore

            keys_out = dram_ssd_backend.get_keys_in_range_by_snapshot(  # pyre-ignore
                0, E, 0, None
            )
            self.assertEqual(keys_out.numel(), E)
            self.assertEqual(sorted(keys_out.flatten().tolist()), list(range(E)))

    def _build_row_storage_tbe(
        self,
        ssd_directory: str,
        row_storage_policy: RowStoragePolicy | None = None,
        externally_written: bool = False,
        weights_precision: SparseType = SparseType.FP32,
        backend_type: BackendType = BackendType.DRAM,
        enrichment_policy: EnrichmentPolicy | None = None,
        prefetch_pipeline: bool = False,
        dims: tuple[int, ...] = (16,),
    ) -> SSDTableBatchedEmbeddingBags:
        """An embedding-cache TBE of a table of 100 rows per dim in `dims`."""
        T = len(dims)
        E = 100
        bucket_size = 50
        kv_zch_params = KVZCHParams(
            bucket_offsets=[(0, E // bucket_size)] * T,
            bucket_sizes=[bucket_size] * T,
            enable_optimizer_offloading=True,
            embedding_cache_mode=True,
            backend_return_whole_row=True,
            eviction_policy=EvictionPolicy(
                eviction_trigger_mode=0,
                meta_header_lens=[16 // (weights_precision.bit_rate() // 8)] * T,
            ),
            enrichment_policy=enrichment_policy,
            row_storage_policy=row_storage_policy,
            externally_written=externally_written,
        )
        return SSDTableBatchedEmbeddingBags(
            embedding_specs=[(E, D) for D in dims],
            feature_table_map=list(range(T)),
            ssd_storage_directory=ssd_directory,
            cache_sets=1,
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            weights_precision=weights_precision,
            kv_zch_params=kv_zch_params,
            backend_type=backend_type,
            prefetch_pipeline=prefetch_pipeline,
        )

    def test_embedding_cache_stores_rows_in_each_row_storage_format(self) -> None:
        """An FP16 table takes each row storage format without enrichment."""
        for policy, raw_rows in (
            (RowStoragePolicy(int8_storage=True), True),
            (
                RowStoragePolicy(
                    serving_qdq_bit_rate=4,
                    serving_qdq_group_size=8,
                    packed_storage=True,
                ),
                True,
            ),
            (RowStoragePolicy(serving_qdq_bit_rate=4), False),
        ):
            with self.subTest(policy=policy):
                with tempfile.TemporaryDirectory() as ssd_directory:
                    emb = self._build_row_storage_tbe(
                        ssd_directory, policy, weights_precision=SparseType.FP16
                    )
                    self.assertEqual(emb.row_storage_policy, policy)
                    self.assertFalse(emb.externally_written)
                    self.assertEqual(emb.ssd_db.get_raw_row_bytes() > 0, raw_rows)
                    if not raw_rows:
                        # A set stores fp16 rows as given; the restore rewrite of
                        # apply_state_dict turns them into their serving values,
                        # fixed points that a second rewrite leaves as they are.
                        rows = torch.randn(
                            8,
                            emb.cache_row_dim,
                            generator=torch.Generator().manual_seed(0),
                        ).half()
                        emb.ssd_db.set(torch.arange(8), rows, torch.tensor([8]))
                        emb.apply_state_dict()
                        stored = torch.empty_like(rows)
                        emb.ssd_db.get(torch.arange(8), stored, torch.tensor([8]))
                        self.assertFalse(torch.equal(stored, rows))
                        self.assertEqual(emb.ssd_db.serving_qdq_existing_rows(), 0)

    def test_a_row_storage_policy_leaves_the_table_written_through_the_tbe(
        self,
    ) -> None:
        """A row storage policy only sets the stored bytes: a flush still writes
        the L1 rows back, which direct_write_embedding writes into."""
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_row_storage_tbe(ssd_directory, RowStoragePolicy())
            self.assertFalse(emb.externally_written)
            # One occupied L1 slot.
            emb.lxu_cache_state.view(-1)[0] = 3
            emb.lxu_cache_weights[0] = 0.5
            emb.flush()
            stored = torch.zeros(1, emb.cache_row_dim)
            emb.ssd_db.get(torch.tensor([3]), stored, torch.tensor([1]))
            torch.testing.assert_close(stored, torch.full_like(stored, 0.5))

    def test_a_direct_write_cache_takes_no_ring_pad_still_queued(self) -> None:
        """A table written by direct_write_embedding keeps its scratch pads
        queued until the call pops them. Forwards that no call follows, as an
        in-train eval runs them, leave more pads queued than the ring has slots:
        their prefetches take fresh pads rather than ones still queued, and the
        TBE warns once."""
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_row_storage_tbe(ssd_directory, prefetch_pipeline=True)
            self.assertFalse(emb.externally_written)
            device = emb.current_device
            keys = torch.tensor([3, 7, 11, 19])
            offsets = torch.arange(keys.numel() + 1)
            rows = (
                torch.rand(
                    keys.numel(),
                    emb.cache_row_dim,
                    generator=torch.Generator().manual_seed(2),
                )
                + 0.5
            )
            emb.ssd_db.set(keys, rows, torch.tensor([keys.numel()]))
            # More forwards than the three pads of the ring.
            forwards = 5
            with self.assertLogs(level="WARNING") as logs:
                for _ in range(forwards):
                    with torch.no_grad():
                        emb(keys.to(device), offsets.to(device))
            torch.cuda.synchronize()
            queued = [
                entry[0].untyped_storage().data_ptr()
                for entry in emb.ssd_scratch_pad_eviction_data
            ]
            self.assertEqual(len(queued), forwards)
            self.assertEqual(len(set(queued)), forwards)
            self.assertEqual(
                len([r for r in logs.records if "fresh UVA pad" in r.getMessage()]),
                1,
            )

    def test_externally_written_embedding_cache_flush_writes_no_row_back(
        self,
    ) -> None:
        """Without enrichment, an externally_written table is written from outside
        the TBE: a flush drops its L1 rows read as all zeros instead of writing
        them back."""
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_row_storage_tbe(ssd_directory, externally_written=True)
            self.assertTrue(emb.externally_written)
            self.assertIsNone(emb.row_storage_policy)
            # Two occupied L1 slots, the first all zeros.
            slots = emb.lxu_cache_state.view(-1)
            slots[:2] = torch.tensor([3, 7], dtype=slots.dtype, device=slots.device)
            emb.lxu_cache_weights[0] = 0
            emb.lxu_cache_weights[1] = 0.5
            emb.flush()
            self.assertEqual(slots[:2].tolist(), [-1, 7])
            # Neither row was written back: both keys still read as zeros.
            stored = torch.ones(2, emb.cache_row_dim)
            emb.ssd_db.get(torch.tensor([3, 7]), stored, torch.tensor([2]))
            self.assertEqual(int(stored.count_nonzero()), 0)

    def test_direct_write_embedding_rejects_an_externally_written_cache(
        self,
    ) -> None:
        """Its flush would not write back the L1 rows the call writes."""
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_row_storage_tbe(ssd_directory, externally_written=True)
            device = emb.current_device
            with self.assertRaisesRegex(RuntimeError, "externally written"):
                emb.direct_write_embedding(
                    torch.tensor([3, 7], device=device),
                    torch.tensor([0, 2], device=device),
                    torch.ones(2, 16, device=device),
                )

    def test_row_storage_policy_requires_the_dram_backend(self) -> None:
        """Even without a format, which another backend would ignore."""
        with tempfile.TemporaryDirectory() as ssd_directory:
            with self.assertRaisesRegex(ValueError, "requires the DRAM backend"):
                self._build_row_storage_tbe(
                    ssd_directory,
                    RowStoragePolicy(),
                    backend_type=BackendType.DRAM_SSD,
                )

    def test_row_storage_with_enrichment_needs_the_table_dimension(self) -> None:
        """Even one without a format, whose dim is the table dimension."""
        with tempfile.TemporaryDirectory() as ssd_directory:
            with self.assertRaisesRegex(ValueError, "enrichment_dim"):
                self._build_row_storage_tbe(
                    ssd_directory,
                    RowStoragePolicy(),
                    enrichment_policy=EnrichmentPolicy(
                        enrichment_type=EnrichmentType.IN_MEMORY_TEST_ONLY,
                        enrichment_dim=8,
                    ),
                )

    def test_row_storage_formats_need_tables_they_fit(self) -> None:
        """Without enrichment too, a format needs FP16 weights, a group size
        that divides the table dimension, and every table at that dimension."""
        for policy, weights_precision, dims, message in (
            (
                RowStoragePolicy(int8_storage=True),
                SparseType.FP32,
                (16,),
                "needs FP16 weights",
            ),
            (
                RowStoragePolicy(serving_qdq_bit_rate=4, serving_qdq_group_size=6),
                SparseType.FP16,
                (16,),
                "needs to divide the table dimension",
            ),
            (
                RowStoragePolicy(serving_qdq_bit_rate=4),
                SparseType.FP16,
                (16, 8),
                "needs every table at the table dimension",
            ),
        ):
            with self.subTest(policy=policy, dims=dims):
                with tempfile.TemporaryDirectory() as ssd_directory:
                    with self.assertRaisesRegex(ValueError, message):
                        self._build_row_storage_tbe(
                            ssd_directory,
                            policy,
                            weights_precision=weights_precision,
                            dims=dims,
                        )

    def test_externally_written_requires_the_dram_backend(self) -> None:
        """As a row storage policy does."""
        with tempfile.TemporaryDirectory() as ssd_directory:
            with self.assertRaisesRegex(
                ValueError, "externally_written requires the DRAM backend"
            ):
                self._build_row_storage_tbe(
                    ssd_directory,
                    externally_written=True,
                    backend_type=BackendType.DRAM_SSD,
                )

    def test_externally_written_forward_fetches_zero_rows_again(self) -> None:
        """A no_grad forward of an externally written table under the prefetch
        pipeline, as torchrec's embedding_cache_mode forwards run: its forward
        hook releases the L1 locks its prefetch took, it keeps no scratch pad
        for eviction, and the rows it read as all zeros are fetched again once
        written."""
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_row_storage_tbe(
                ssd_directory, externally_written=True, prefetch_pipeline=True
            )
            device = emb.current_device
            keys = torch.tensor([3, 7, 11, 19])
            offsets = torch.arange(keys.numel() + 1)
            rows = (
                torch.rand(
                    keys.numel(),
                    emb.cache_row_dim,
                    generator=torch.Generator().manual_seed(0),
                )
                + 0.5
            )
            # The first two keys are written before the first forward, the
            # other two before the second.
            for written in (2, 4):
                emb.ssd_db.set(keys[:written], rows[:written], torch.tensor([written]))
                with torch.no_grad():
                    out = emb(keys.to(device), offsets.to(device))
                torch.cuda.synchronize()
                expected = torch.zeros(keys.numel(), 16)
                expected[:written] = rows[:written, :16]
                torch.testing.assert_close(out.cpu(), expected)
                self.assertEqual(int(emb.lxu_cache_locking_counter.count_nonzero()), 0)
                self.assertEqual(len(emb.ssd_scratch_pad_eviction_data), 0)
                self.assertEqual(len(emb.ssd_location_update_data), 0)
                # Only the rows read as non-zero stay in L1.
                self.assertEqual(
                    torch.isin(keys, emb.lxu_cache_state.view(-1).cpu()).tolist(),
                    [True] * written + [False] * (keys.numel() - written),
                )

    def test_externally_written_forward_needs_no_grad(self) -> None:
        """A backward would train L1 rows that nobody keeps, so the forward
        through L1 of an externally written or enriched table with grad raises,
        before its prefetch takes any L1 lock, and leaves the TBE usable: a
        no_grad forward then reads the rows and releases its locks."""
        keys = torch.tensor([3, 7])
        offsets = torch.arange(keys.numel() + 1)
        for externally_written, enrichment_policy in (
            (True, None),
            (
                False,
                EnrichmentPolicy(
                    enrichment_type=EnrichmentType.IN_MEMORY_TEST_ONLY,
                    enrichment_dim=16,
                ),
            ),
        ):
            with self.subTest(enriched=enrichment_policy is not None):
                with tempfile.TemporaryDirectory() as ssd_directory:
                    emb = self._build_row_storage_tbe(
                        ssd_directory,
                        externally_written=externally_written,
                        weights_precision=SparseType.FP16,
                        enrichment_policy=enrichment_policy,
                        prefetch_pipeline=True,
                    )
                    self.assertTrue(emb.externally_written)
                    device = emb.current_device
                    rows = (
                        torch.rand(
                            keys.numel(),
                            emb.cache_row_dim,
                            generator=torch.Generator().manual_seed(4),
                        )
                        + 0.5
                    ).half()
                    emb.ssd_db.set(keys, rows, torch.tensor([keys.numel()]))
                    with self.assertRaisesRegex(
                        RuntimeError, "must run under torch.no_grad"
                    ):
                        emb(keys.to(device), offsets.to(device))
                    self.assertEqual(
                        int(emb.lxu_cache_locking_counter.count_nonzero()), 0
                    )
                    with torch.no_grad():
                        out = emb(keys.to(device), offsets.to(device))
                    torch.cuda.synchronize()
                    torch.testing.assert_close(out.cpu(), rows[:, :16].float())
                    self.assertEqual(
                        int(emb.lxu_cache_locking_counter.count_nonzero()), 0
                    )

    def test_drop_last_split_ids_lets_the_next_split_see_new_rows(self) -> None:
        """The split after a raw-row checkpoint, which reuse_last_split_ids()
        makes reuse its ids, misses the rows written since. A forward drops the
        ids, but an externally written table's writer, whose writes no forward
        need follow, calls drop_last_split_ids()."""
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_row_storage_tbe(
                ssd_directory,
                RowStoragePolicy(int8_storage=True),
                externally_written=True,
                weights_precision=SparseType.FP16,
            )
            generator = torch.Generator().manual_seed(5)

            def write(keys: torch.Tensor) -> None:
                rows = (
                    torch.rand(keys.numel(), emb.cache_row_dim, generator=generator)
                    + 0.5
                )
                emb.ssd_db.set(keys, rows.half(), torch.tensor([keys.numel()]))

            def checkpoint_write_and_export(key: int, drop: bool) -> tuple[int, int]:
                """The numbers of ids that a raw-row checkpoint saves and that the
                split after it exports, once the writer has written `key`."""
                self.assertTrue(emb.set_int8_checkpoint_rows(True))
                _, saved, _, _ = emb.split_embedding_weights()
                self.assertTrue(emb.set_int8_checkpoint_rows(False))
                emb.reuse_last_split_ids()
                write(torch.tensor([key]))
                if drop:
                    emb.drop_last_split_ids()
                _, exported, _, _ = emb.split_embedding_weights()
                assert saved is not None and exported is not None
                return saved[0].numel(), exported[0].numel()

            write(torch.tensor([3, 7]))
            self.assertEqual(checkpoint_write_and_export(11, drop=False), (2, 2))
            self.assertEqual(checkpoint_write_and_export(19, drop=True), (3, 4))

    def test_invalidate_l1_cache_drops_the_rows_a_writer_replaced(self) -> None:
        """L1 keeps the rows a forward read after its writer overwrites them, until
        invalidate_l1_cache() drops them, which an externally written table
        allows in training too."""
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_row_storage_tbe(
                ssd_directory, externally_written=True, prefetch_pipeline=True
            )
            device = emb.current_device
            keys = torch.tensor([3, 7])
            offsets = torch.arange(keys.numel() + 1)
            generator = torch.Generator().manual_seed(1)
            old_rows, new_rows = (
                torch.rand(keys.numel(), emb.cache_row_dim, generator=generator) + 0.5
                for _ in range(2)
            )

            def lookup() -> torch.Tensor:
                with torch.no_grad():
                    out = emb(keys.to(device), offsets.to(device))
                torch.cuda.synchronize()
                return out.cpu()

            emb.ssd_db.set(keys, old_rows, torch.tensor([keys.numel()]))
            torch.testing.assert_close(lookup(), old_rows[:, :16])
            emb.ssd_db.set(keys, new_rows, torch.tensor([keys.numel()]))
            torch.testing.assert_close(lookup(), old_rows[:, :16])
            self.assertTrue(emb.training)
            # Drops the scratch pad the pipeline keeps for the next prefetch too.
            emb.invalidate_l1_cache()
            self.assertEqual(len(emb.ssd_scratch_pads), 0)
            torch.testing.assert_close(lookup(), new_rows[:, :16])
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_row_storage_tbe(ssd_directory, RowStoragePolicy())
            with self.assertRaisesRegex(RuntimeError, "loses data in training mode"):
                emb.invalidate_l1_cache()

    @given(
        num_shards=st.integers(min_value=1, max_value=4),
        casing=st.one_of(
            st.sampled_from(["lower", "upper", "title"]),
            # A flag per character of the longest name, HEADER.
            st.lists(st.booleans(), min_size=6, max_size=6),
        ),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=5, deadline=None)
    def test_rocksdb_backend_tbe_construction(
        self, num_shards: int, casing: str | list[bool]
    ) -> None:
        """Test that SSDTableBatchedEmbeddingBags can be constructed with the
        SSD and DRAM_SSD backends, that it opens every RocksDB shard at
        ssd_rocksdb_info_log_level (the RocksDB default, INFO, when unset) for
        any shard count and casing of the level name, and that the DRAM
        backend, which has no RocksDB, ignores the level with a warning."""
        T = 2
        D = 16
        E = 100
        bucket_size = 50
        kv_zch_params = KVZCHParams(
            bucket_offsets=[(0, E // bucket_size)] * T,
            bucket_sizes=[bucket_size] * T,
            enable_optimizer_offloading=True,
            backend_return_whole_row=True,
            eviction_policy=EvictionPolicy(
                eviction_trigger_mode=0,
                meta_header_lens=[16 // (SparseType.FP32.bit_rate() // 8)] * T,
            ),
        )

        def tbe_args(backend_type: BackendType, ssd_directory: str) -> dict[str, Any]:
            return {
                "embedding_specs": [(E, D)] * T,
                "feature_table_map": list(range(T)),
                "ssd_storage_directory": ssd_directory,
                "cache_sets": 1,
                "ssd_uniform_init_lower": -0.1,
                "ssd_uniform_init_upper": 0.1,
                "weights_precision": SparseType.FP32,
                # SSD rejects backend_return_whole_row, which DRAM_SSD needs.
                "kv_zch_params": (
                    None if backend_type == BackendType.SSD else kv_zch_params
                ),
                "backend_type": backend_type,
                "use_passed_in_path": True,
                "ssd_rocksdb_shards": num_shards,
            }

        # RocksDB records rocksdb::InfoLogLevel X as "X_LEVEL", so every name
        # must reach RocksDB as the level of the same name.
        info_log_levels = [
            (None, "INFO_LEVEL"),
            (RocksDBInfoLogLevel.ERROR, "ERROR_LEVEL"),
        ] + [
            (_recase(name, casing), f"{name}_LEVEL")
            for name in RocksDBInfoLogLevel.__members__
        ]
        for backend_type in (BackendType.SSD, BackendType.DRAM_SSD):
            for info_log_level, expected_level in info_log_levels:
                note(f"{backend_type=} {info_log_level=}")
                with tempfile.TemporaryDirectory() as ssd_directory:
                    # None leaves the argument at its default.
                    level_args = (
                        {}
                        if info_log_level is None
                        else {"ssd_rocksdb_info_log_level": info_log_level}
                    )
                    emb = SSDTableBatchedEmbeddingBags(
                        **tbe_args(backend_type, ssd_directory), **level_args
                    )
                    self.assertIsNotNone(emb.ssd_db)
                    self.assertEqual(
                        list(_rocksdb_info_log_levels(ssd_directory).values()),
                        [expected_level] * num_shards,
                    )
            note(f"{backend_type=} info_log_level='VERBOSE'")
            with tempfile.TemporaryDirectory() as ssd_directory:
                with self.assertRaisesRegex(ValueError, "ssd_rocksdb_info_log_level"):
                    SSDTableBatchedEmbeddingBags(
                        **tbe_args(backend_type, ssd_directory),
                        ssd_rocksdb_info_log_level="VERBOSE",
                    )
        note("backend_type=BackendType.DRAM info_log_level='WARN'")
        with tempfile.TemporaryDirectory() as ssd_directory:
            with self.assertLogs(level="WARNING") as logs:
                emb = SSDTableBatchedEmbeddingBags(
                    **tbe_args(BackendType.DRAM, ssd_directory),
                    ssd_rocksdb_info_log_level="WARN",
                )
            self.assertIsNotNone(emb.ssd_db)
            self.assertIn(
                "Ignoring ssd_rocksdb_info_log_level=WARN", "\n".join(logs.output)
            )
            self.assertEqual(_rocksdb_info_log_levels(ssd_directory), {})

    def _build_dram_ssd_tbe(
        self,
        ssd_directory: str,
        T: int = 2,
        D: int = 16,
        E: int = 100,
        bucket_size: int = 50,
        embedding_cache_mode: bool = False,
    ) -> SSDTableBatchedEmbeddingBags:
        kv_zch_params = KVZCHParams(
            bucket_offsets=[(0, E // bucket_size)] * T,
            bucket_sizes=[bucket_size] * T,
            enable_optimizer_offloading=True,
            embedding_cache_mode=embedding_cache_mode,
            backend_return_whole_row=True,
            eviction_policy=EvictionPolicy(
                eviction_trigger_mode=0,
                meta_header_lens=[16 // (SparseType.FP32.bit_rate() // 8)] * T,
            ),
        )
        return SSDTableBatchedEmbeddingBags(
            embedding_specs=[(E, D)] * T,
            feature_table_map=list(range(T)),
            ssd_storage_directory=ssd_directory,
            cache_sets=1,
            ssd_uniform_init_lower=-0.1,
            ssd_uniform_init_upper=0.1,
            weights_precision=SparseType.FP32,
            kv_zch_params=kv_zch_params,
            backend_type=BackendType.DRAM_SSD,
            use_passed_in_path=True,
        )

    def test_dram_ssd_split_embedding_weights_creates_snapshot(self) -> None:
        """DRAM_SSD: split_embedding_weights(no_snapshot=False) creates a RocksDB
        snapshot and returns one partially-materialized tensor per table."""
        T = 2
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb: SSDTableBatchedEmbeddingBags = self._build_dram_ssd_tbe(
                ssd_directory, T=T
            )

            pmt_splits, _, _, _ = emb.split_embedding_weights(
                no_snapshot=False, should_flush=True
            )

            self.assertEqual(len(pmt_splits), T)
            self.assertEqual(emb.ssd_db.get_snapshot_count(), 1)

    def test_dram_ssd_split_embedding_weights_no_snapshot(self) -> None:
        """DRAM_SSD: split_embedding_weights(no_snapshot=True) flushes but does
        not create a snapshot."""
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_dram_ssd_tbe(ssd_directory)

            emb.split_embedding_weights(no_snapshot=True, should_flush=True)

            self.assertEqual(emb.ssd_db.get_snapshot_count(), 0)

    def test_dram_ssd_snapshot_released_across_calls(self) -> None:
        """DRAM_SSD: each checkpoint releases the previous snapshot, so the live
        snapshot count stays at 1 across repeated split_embedding_weights calls."""
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_dram_ssd_tbe(ssd_directory)

            # Discard the returned tensors so the only live snapshot reference is
            # the one the module stores internally for release on the next call.
            emb.split_embedding_weights(no_snapshot=False, should_flush=True)
            self.assertEqual(emb.ssd_db.get_snapshot_count(), 1)

            emb.split_embedding_weights(no_snapshot=False, should_flush=True)
            self.assertEqual(emb.ssd_db.get_snapshot_count(), 1)

    def test_dram_ssd_embedding_cache_returns_zero_optimizer_states(self) -> None:
        """DRAM_SSD embedding-cache mode skips the (expensive) SSD optimizer-state
        read and returns all-zero states sized by the provided sorted ids."""
        T = 2
        num_ids = 3
        with tempfile.TemporaryDirectory() as ssd_directory:
            emb = self._build_dram_ssd_tbe(
                ssd_directory, T=T, embedding_cache_mode=True
            )
            self.assertTrue(emb._embedding_cache_mode)

            sorted_ids = [
                torch.arange(num_ids, dtype=torch.int64).view(-1, 1) for _ in range(T)
            ]
            opt_states = emb.split_optimizer_states(
                sorted_ids, no_snapshot=True, should_flush=False
            )

            self.assertEqual(len(opt_states), T)
            for per_table in opt_states:
                self.assertGreater(len(per_table), 0)
                for state in per_table:
                    self.assertEqual(state.size(0), num_ids)
                    self.assertTrue(torch.equal(state, torch.zeros_like(state)))
