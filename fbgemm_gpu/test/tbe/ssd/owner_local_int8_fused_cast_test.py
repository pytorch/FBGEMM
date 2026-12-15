# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import json
import os
import statistics
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol
from unittest import mock

import fbgemm_gpu
import torch
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.tbe.ssd import training
from fbgemm_gpu.tbe.ssd.ssd_config import (
    BackendType,
    EnrichmentPolicy,
    EnrichmentType,
    EvictionPolicy,
    KVZCHParams,
)
from fbgemm_gpu.tbe.ssd.utils.partially_materialized_tensor import (
    PartiallyMaterializedTensor,
)

ENV = "TORCHREC_KVZCH_OWNER_LOCAL_CACHE_INT8_FUSED_CAST"
_HAS_TRITON: bool = importlib.util.find_spec("triton") is not None
gpu_unavailable: bool = not torch.cuda.is_available()
# The OSS build has no KV ZCH owner-cache ops or DRAM KV classes.
_OPEN_SOURCE: bool = getattr(fbgemm_gpu, "open_source", False)


def _cuda_device() -> torch.device:
    device = torch.accelerator.current_accelerator(check_available=True)
    if device is None or device.type != "cuda":
        raise RuntimeError("requires a CUDA device")
    return device


def _cache(
    device: torch.device,
    cache_dtype: torch.dtype = torch.float16,
    output_dtype: torch.dtype = torch.bfloat16,
    dim: int = 128,
    read_populate: bool = False,
    fused_float_gather: bool = False,
    gather_reserved_sms: int = 0,
    set_associative: bool = False,
) -> training._DirectMappedEnrichmentCache:
    return training._DirectMappedEnrichmentCache(
        embedding_dim=dim,
        total_hash_size=1 << 20,
        cache_dtype=cache_dtype,
        device=device,
        cache_size_mb=1,
        read_populate=read_populate,
        read_populate_max_lookups=0,
        int8=True,
        output_dtype=output_dtype,
        fused_float_gather=fused_float_gather,
        gather_reserved_sms=gather_reserved_sms,
        set_associative=set_associative,
    )


def _four_sms() -> "mock._patch[mock.MagicMock]":
    return mock.patch.object(
        torch.cuda,
        "get_device_properties",
        return_value=mock.MagicMock(multi_processor_count=4),
    )


class OwnerLocalInt8FusedCastDispatchTest(unittest.TestCase):
    def test_default_off_keeps_storage_dtype_and_reference_gather(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            cache = _cache(torch.device("cpu"))
        self.assertIsNone(cache._fused_cast_dtype)
        addresses = torch.zeros(2, dtype=torch.int64)
        workspace = (
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(2, 128, dtype=torch.float16),
            addresses,
        )
        with (
            mock.patch.object(cache, "_get_workspaces", return_value=workspace),
            mock.patch.object(
                torch.ops.fbgemm, "kvzch_direct_cache_lookup_int8", create=True
            ),
            mock.patch.object(
                torch.ops.fbgemm, "kvzch_exclusive_cache_touch", create=True
            ) as touch,
            mock.patch.object(
                torch.ops.fbgemm, "kvzch_direct_cache_gather_int8", create=True
            ) as gather,
            mock.patch.object(
                training, "_kvzch_direct_cache_gather_int8_cast"
            ) as fused,
        ):
            result = cache.lookup(torch.arange(2), mock.Mock())
        self.assertEqual(result.dtype, torch.float16)
        gather.assert_called_once_with(result, addresses, torch.float16, 0)
        fused.assert_not_called()
        touch.assert_not_called()
        self.assertEqual(
            cache.lookup(torch.empty(0, dtype=torch.int64), mock.Mock()).dtype,
            torch.float16,
        )

    def test_explicit_opt_in_and_fp32_precedence(self) -> None:
        for mode in ("1", "triton"):
            with (
                self.subTest(mode=mode),
                mock.patch.dict(os.environ, {ENV: mode}),
                _four_sms(),
            ):
                enabled = _cache(torch.device("cpu"))
                same_dtype = _cache(torch.device("cpu"), output_dtype=torch.float16)
                fp32 = _cache(
                    torch.device("cpu"),
                    output_dtype=torch.float32,
                    fused_float_gather=True,
                )
                self.assertEqual(enabled._fused_cast_dtype, torch.bfloat16)
                self.assertIsNone(same_dtype._fused_cast_dtype)
                self.assertTrue(fp32._fused_float_gather)
                self.assertIsNone(fp32._fused_cast_dtype)
                self.assertEqual(
                    enabled.lookup(
                        torch.empty(0, dtype=torch.int64), mock.Mock()
                    ).dtype,
                    torch.bfloat16,
                )
        with mock.patch.dict(os.environ, {ENV: "0"}):
            self.assertIsNone(_cache(torch.device("cpu"))._fused_cast_dtype)

    def test_unknown_mode_fails_at_construction(self) -> None:
        for mode in ("true", "on", "Triton"):
            with (
                self.subTest(mode=mode),
                mock.patch.dict(os.environ, {ENV: mode}, clear=True),
            ):
                with self.assertRaisesRegex(ValueError, ENV):
                    _cache(torch.device("cpu"))

    def test_launch_config_is_resolved_once_at_construction(self) -> None:
        with (
            mock.patch.dict(
                os.environ,
                {ENV: "triton", ENV + "_BM": "64", ENV + "_SMEM_CARVEOUT": "50"},
                clear=True,
            ),
            _four_sms() as properties,
        ):
            cache = _cache(torch.device("cpu"))
        self.assertEqual(properties.call_count, 1)
        self.assertEqual(
            cache._fused_cast_launch,
            training._Int8FusedCastLaunch(
                row_dtype=torch.float16,
                use_cxx_op=False,
                bm=64,
                num_warps=4,
                block_d=128,
                max_programs=64,
                smem_carveout=50,
            ),
        )
        workspace = (
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(2, 128, dtype=torch.float16),
            torch.zeros(2, dtype=torch.int64),
        )
        # Lookups neither read the environment nor query the device again.
        with (
            mock.patch.dict(os.environ, {ENV: "bogus", ENV + "_BM": "3"}),
            mock.patch.object(cache, "_get_workspaces", return_value=workspace),
            mock.patch.object(
                torch.ops.fbgemm, "kvzch_direct_cache_lookup_int8", create=True
            ),
            mock.patch.object(
                torch.ops.fbgemm, "kvzch_exclusive_cache_touch", create=True
            ),
            mock.patch.object(torch.cuda, "get_device_properties") as properties,
            mock.patch.object(
                training, "_kvzch_direct_cache_gather_int8_cast"
            ) as fused,
        ):
            result = cache.lookup(torch.arange(2), mock.Mock())
        properties.assert_not_called()
        fused.assert_called_once_with(result, workspace[5], cache._fused_cast_launch)
        self.assertEqual(result.dtype, torch.bfloat16)

    def _launch(
        self, env: dict[str, str], launches: int = 1, max_ctas: int = 0
    ) -> tuple[mock.MagicMock, mock.MagicMock]:
        compiled = mock.MagicMock(function=1234)
        kernel = mock.MagicMock()
        kernel.__getitem__.return_value = mock.MagicMock(return_value=compiled)
        set_attr = mock.MagicMock(return_value=0)
        training._smem_carveout_set.clear()
        with mock.patch.dict(os.environ, env, clear=True), _four_sms():
            launch = training._kvzch_int8_fused_cast_launch_config(
                "triton", torch.float16, 132, torch.device("cpu"), max_ctas
            )
        with (
            mock.patch.dict(sys.modules, {"triton": None, "triton.language": None}),
            mock.patch.object(
                training,
                "_get_kvzch_gather_int8_cast_triton_kernel",
                return_value=(kernel, {torch.float16: "fp16"}),
            ),
            mock.patch.object(training, "_cu_func_set_attribute", set_attr),
            mock.patch.object(torch.cuda, "device") as device_guard,
        ):
            for _ in range(launches):
                training._kvzch_direct_cache_gather_int8_cast(
                    torch.empty(1000, 132, dtype=torch.bfloat16),
                    torch.zeros(1000, dtype=torch.int64),
                    launch,
                )
        self.assertEqual(device_guard.call_count, launches)
        device_guard.assert_called_with(torch.device("cpu"))
        return kernel, set_attr

    def test_launch_defaults_and_fractional_grid(self) -> None:
        kernel, set_attr = self._launch({})
        kernel.__getitem__.assert_called_once_with((63,))
        launch = kernel.__getitem__.return_value.call_args.kwargs
        self.assertEqual(
            (
                launch["BM"],
                launch["num_warps"],
                launch["D"],
                launch["BD"],
                launch["ROW_T"],
            ),
            (16, 4, 132, 256, "fp16"),
        )
        set_attr.assert_not_called()
        kernel, _ = self._launch(
            {
                ENV + "_PROGRAMS_PER_SM": "0.5",
                ENV + "_BM": "128",
                ENV + "_NUM_WARPS": "8",
            }
        )
        kernel.__getitem__.assert_called_once_with((2,))
        self.assertEqual(kernel.__getitem__.return_value.call_args.kwargs["BM"], 128)
        self.assertEqual(
            kernel.__getitem__.return_value.call_args.kwargs["num_warps"], 8
        )
        kernel, _ = self._launch({}, max_ctas=3)
        kernel.__getitem__.assert_called_once_with((3,))

    def _assert_invalid_launch_config(self, suffix: str, value: str) -> None:
        with (
            mock.patch.dict(
                os.environ, {ENV: "triton", ENV + suffix: value}, clear=True
            ),
            mock.patch.dict(sys.modules, {"triton": None, "triton.language": None}),
            mock.patch.object(torch.cuda, "get_device_properties") as properties,
            mock.patch.object(
                training, "_get_kvzch_gather_int8_cast_triton_kernel"
            ) as kernel,
        ):
            with self.assertRaisesRegex(ValueError, ENV + suffix):
                _cache(torch.device("cpu"))
        properties.assert_not_called()
        kernel.assert_not_called()

    def test_unsupported_row_dtype_rejected_before_cuda_or_triton(self) -> None:
        for row_dtype in (torch.float64, torch.int8, torch.bool):
            with (
                self.subTest(row_dtype=row_dtype),
                mock.patch.dict(os.environ, {ENV: "triton"}, clear=True),
                mock.patch.dict(sys.modules, {"triton": None, "triton.language": None}),
                mock.patch.object(torch.cuda, "get_device_properties") as properties,
                mock.patch.object(
                    training, "_get_kvzch_gather_int8_cast_triton_kernel"
                ) as kernel,
            ):
                with self.assertRaisesRegex(ValueError, ENV + ".*row_dtype"):
                    training._kvzch_int8_fused_cast_launch_config(
                        "triton", row_dtype, 128, torch.device("cpu"), 0
                    )
                properties.assert_not_called()
                kernel.assert_not_called()

    def test_bm_rejects_invalid_values_before_cuda_or_triton(self) -> None:
        for bm in ("0", "3", "-1", "-16", "abc", "", "16.0"):
            with self.subTest(bm=bm):
                self._assert_invalid_launch_config("_BM", bm)

    def test_num_warps_rejects_invalid_values_before_cuda_or_triton(self) -> None:
        for warps in ("0", "3", "64", "-4", "abc", "", "4.0"):
            with self.subTest(warps=warps):
                self._assert_invalid_launch_config("_NUM_WARPS", warps)

    def test_programs_per_sm_rejects_invalid_values_before_cuda_or_triton(self) -> None:
        for programs in ("0", "-1", "nan", "inf", "-inf", "abc", ""):
            with self.subTest(programs=programs):
                self._assert_invalid_launch_config("_PROGRAMS_PER_SM", programs)

    def test_smem_carveout_rejects_invalid_values_before_cuda_or_triton(
        self,
    ) -> None:
        for carveout in ("-1", "101", "abc", "50.0"):
            with self.subTest(carveout=carveout):
                self._assert_invalid_launch_config("_SMEM_CARVEOUT", carveout)

    def test_launch_config_accepts_defaults_v55_and_valid_boundaries(self) -> None:
        cases = (
            ({}, (16, 4, 16.0)),
            ({ENV + "_PROGRAMS_PER_SM": "4"}, (16, 4, 4.0)),
            (
                {
                    ENV + "_BM": "1",
                    ENV + "_NUM_WARPS": "1",
                    ENV + "_PROGRAMS_PER_SM": "0.5",
                },
                (1, 1, 0.5),
            ),
            ({ENV + "_BM": "128", ENV + "_NUM_WARPS": "32"}, (128, 32, 16.0)),
        )
        for env, expected in cases:
            with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(training._kvzch_int8_fused_cast_shape(), expected)

    def test_carveout_set_once_per_compiled_kernel(self) -> None:
        kernel, set_attr = self._launch({ENV + "_SMEM_CARVEOUT": "100"}, launches=3)
        self.assertEqual(kernel.__getitem__.call_count, 3)
        set_attr.assert_called_once_with(1234, 9, 100)

    def test_carveout_zero_is_applied(self) -> None:
        _, set_attr = self._launch({ENV + "_SMEM_CARVEOUT": "0"})
        set_attr.assert_called_once_with(1234, 9, 0)

    def test_carveout_driver_failure_is_not_cached(self) -> None:
        training._smem_carveout_set.clear()
        with mock.patch.object(training, "_cu_func_set_attribute", return_value=1):
            with self.assertRaises(RuntimeError):
                training._set_smem_carveout(1234, 100)
        self.assertNotIn(1234, training._smem_carveout_set)


@unittest.skipIf(_OPEN_SOURCE, "requires the internal KV ZCH ops")
@unittest.skipIf(not torch.cuda.is_available(), "requires a CUDA device")
@unittest.skipIf(not _HAS_TRITON, "requires triton")
class OwnerLocalInt8FusedCastNumericTest(unittest.TestCase):
    def _check(
        self,
        cache_dtype: torch.dtype,
        out_dtype: torch.dtype,
        dim: int = 128,
        device: torch.device | None = None,
    ) -> None:
        if device is None:
            device = torch.accelerator.current_accelerator(True)
        assert device is not None
        self.assertEqual(device.type, "cuda")
        with mock.patch.dict(os.environ, {ENV: "triton"}):
            cache = _cache(device, cache_dtype, out_dtype, dim)
        self.assertEqual(cache._fused_cast_dtype, out_dtype)
        self.assertEqual(cache.cache_weights.size(1), dim + 8)
        table = (torch.randn(4096, dim, device=device) * 3 + 1).to(cache_dtype)
        table[0].zero_()
        table[2].fill_(-1)
        resident = torch.arange(0, 4096, 2, device=device)
        # Exercise the real stable INT8 writer, including its D-byte qparam offset.
        cache.populate_from_write(resident, table[resident])
        indices = torch.cat(
            (
                torch.arange(4096, device=device),
                torch.randint(0, 4096, (45907,), device=device),
            )
        )

        def read_backend_into(
            keys_cpu: torch.Tensor, rows: torch.Tensor, count_cpu: torch.Tensor
        ) -> None:
            torch.cuda.synchronize(device)
            count = int(count_cpu[0])
            keys = keys_cpu[:count].to(device)
            rows[:count].copy_(table[keys])

        with mock.patch.dict(os.environ, {ENV: "triton"}):
            fused = cache.lookup(indices, read_backend_into)
        hits, queries = cache.last_hit_counts()
        self.assertGreater(hits, 0)
        self.assertLess(hits, queries)
        cache._fused_cast_dtype = None
        reference = cache.lookup(indices, read_backend_into)
        self.assertEqual(fused.dtype, out_dtype)
        self.assertEqual(reference.dtype, cache_dtype)
        self.assertTrue(
            torch.equal(
                fused.view(torch.uint8), reference.to(out_dtype).view(torch.uint8)
            )
        )

    def test_reserved_sms_keep_the_cuda_gather(self) -> None:
        device = torch.accelerator.current_accelerator(True)
        assert device is not None
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        with mock.patch.dict(os.environ, {ENV: "triton"}, clear=True):
            capped = _cache(device, gather_reserved_sms=sms - 2)
        self.assertEqual(capped._gather_max_ctas, 2)
        self.assertIsNone(capped._fused_cast_dtype)
        self.assertIsNone(capped._fused_cast_launch)

    def test_read_populate_matches_reference_bitwise(self) -> None:
        device = torch.accelerator.current_accelerator(True)
        assert device is not None
        caches = []
        for env in ({ENV: "triton"}, {}):
            with mock.patch.dict(os.environ, env, clear=True):
                caches.append(_cache(device, read_populate=True))
        fused_cache, reference_cache = caches
        self.assertEqual(fused_cache._fused_cast_dtype, torch.bfloat16)
        self.assertIsNone(reference_cache._fused_cast_dtype)
        table = (torch.randn(8192, 128, device=device) * 3 + 1).half()

        def read_backend_into(
            keys_cpu: torch.Tensor, rows: torch.Tensor, count_cpu: torch.Tensor
        ) -> None:
            torch.cuda.synchronize(device)
            count = int(count_cpu[0])
            rows[:count].copy_(table[keys_cpu[:count].to(device)])

        generator = torch.Generator(device=device).manual_seed(5)
        for _ in range(3):
            # Duplicates make a miss insert race a hit on the same slot, which
            # the gather-before-insert ordering must keep correct.
            indices = torch.randint(
                0, 8192, (20000,), device=device, generator=generator
            )
            # Racing inserts can pick different winners, so start each round
            # from the same state.
            reference_cache.cache_state.copy_(fused_cache.cache_state)
            reference_cache.cache_weights.copy_(fused_cache.cache_weights)
            fused = fused_cache.lookup(indices, read_backend_into)
            reference = reference_cache.lookup(indices, read_backend_into)
            self.assertEqual(
                fused_cache.last_hit_counts(), reference_cache.last_hit_counts()
            )
            self.assertEqual(fused.dtype, torch.bfloat16)
            self.assertTrue(
                torch.equal(
                    fused.view(torch.uint8),
                    reference.to(torch.bfloat16).view(torch.uint8),
                )
            )
        hits, queries = fused_cache.last_hit_counts()
        self.assertGreater(hits, 0)
        self.assertLess(hits, queries)

    def test_triton_matches_reference_bitwise(self) -> None:
        for dim in (128, 132):
            for cache_dtype, output_dtype in (
                (torch.float16, torch.bfloat16),
                (torch.float16, torch.float32),
                (torch.bfloat16, torch.float16),
                (torch.float32, torch.bfloat16),
            ):
                with self.subTest(
                    dim=dim, cache_dtype=cache_dtype, output_dtype=output_dtype
                ):
                    self._check(cache_dtype, output_dtype, dim=dim)

    @unittest.skipIf(torch.cuda.device_count() < 2, "requires two CUDA devices")
    def test_non_current_device_matches_reference_bitwise(self) -> None:
        current = torch.cuda.current_device()
        other = (current + 1) % torch.cuda.device_count()
        self._check(torch.float16, torch.bfloat16, device=torch.device(f"cuda:{other}"))
        self.assertEqual(torch.cuda.current_device(), current)

    def test_shape_knobs_match_reference_bitwise(self) -> None:
        for programs, bm, warps in (
            ("8", "64", "4"),
            ("4", "128", "8"),
            ("1", "16", "4"),
            ("0.5", "128", "8"),
        ):
            with (
                self.subTest(programs=programs, bm=bm, warps=warps),
                mock.patch.dict(
                    os.environ,
                    {
                        ENV + "_PROGRAMS_PER_SM": programs,
                        ENV + "_BM": bm,
                        ENV + "_NUM_WARPS": warps,
                    },
                ),
            ):
                self._check(torch.float16, torch.bfloat16)


def _slot(key: int, num_slots: int) -> int:
    """cache_slot() in split_embeddings_cache_cuda.cuh."""
    mask = (1 << 64) - 1
    h = key & mask
    h ^= h >> 33
    h = (h * 0xFF51AFD7ED558CCD) & mask
    h ^= h >> 33
    h = (h * 0xC4CEB9FE1A85EC53) & mask
    h ^= h >> 33
    return h % num_slots


def _set_base(key: int, num_slots: int) -> int:
    """First slot of `key`'s set in a set-associative owner cache."""
    ways = training._OWNER_CACHE_WAYS
    return _slot(key, num_slots // ways) * ways


def _held_slot(state: torch.Tensor, key: int) -> int:
    """The slot of `state` that holds `key`, or -1."""
    base = _set_base(key, state.size(0))
    tags = state[base : base + training._OWNER_CACHE_WAYS].view(-1).tolist()
    return base + tags.index(key) if key in tags else -1


def _fill_set(state: torch.Tensor, key: int) -> None:
    """Fills the empty slots of `key`'s set with other keys."""
    base = _set_base(key, state.size(0))
    for way in range(training._OWNER_CACHE_WAYS):
        if int(state[base + way].item()) == -1:
            state[base + way] = 10**9 + way


class _DramBackend(training._ExclusiveHbmBackend, Protocol):
    def set(
        self, indices: torch.Tensor, weights: torch.Tensor, count: torch.Tensor
    ) -> None:
        """Writes `count` rows."""

    def get(
        self,
        indices: torch.Tensor,
        weights: torch.Tensor,
        count: torch.Tensor,
        sleep_ms: int,
    ) -> None:
        """Reads `count` rows."""

    def get_cuda(
        self, indices: torch.Tensor, weights: torch.Tensor, count: torch.Tensor
    ) -> None:
        """Reads `count` rows, on the current stream."""

    def get_int8_payloads(
        self, indices: torch.Tensor, rows: torch.Tensor, count: torch.Tensor
    ) -> None:
        """Reads the INT8 payloads of `count` rows."""

    def wait_util_filling_work_done(self) -> None:
        """Waits for queued writes."""

    def get_dram_kv_perf(self, step: int, interval: int) -> list[float]:
        """DRAM KV perf counters."""

    def exclusive_hbm_wait(self) -> None:
        """Waits for queued HBM tier work."""

    def exclusive_hbm_sweep(self, now: int = -1) -> int:
        """Demotes rows idle past the TTL at now."""

    def exclusive_hbm_stats(self) -> list[int]:
        """HBM tier counters."""


class _CheckpointRows(Protocol):
    def set_dram_db_wrapper(self, backend: _DramBackend) -> None:
        """Binds the checkpoint view to the backend."""

    def narrow(self, dim: int, start: int, length: int) -> torch.Tensor:
        """Reads checkpoint rows, including exclusive HBM rows."""


def _dram_backend(
    dim: int, num_rows: int, int8_storage: bool = False, packed_storage: bool = False
) -> _DramBackend:
    enrichment_config = torch.classes.fbgemm.EnrichmentConfig(
        4,  # IN_MEMORY_TEST_ONLY
        "",
        "",
        dim,
        1,  # THRIFT_FLOAT
    )
    row_storage_config = torch.classes.fbgemm.RowStorageConfig(
        dim,
        serving_qdq_bit_rate=4 if packed_storage else 0,
        serving_qdq_group_size=8 if packed_storage else 0,
        packed_storage=packed_storage,
        int8_storage=int8_storage,
    )
    return torch.classes.fbgemm.DramKVEmbeddingCacheWrapper(
        max_D=dim,
        uniform_init_lower=-0.1,
        uniform_init_upper=0.1,
        num_shards=8,
        num_threads=8,
        row_storage_bitwidth=16,
        hash_size_cumsum=torch.tensor([0, num_rows]),
        disable_random_init=True,
        enrichment_config=enrichment_config,
        row_storage_config=row_storage_config,
    )


def _full_owner_cache_tags(num_slots: int, device: torch.device) -> torch.Tensor:
    """Distinct positive keys that occupy all ways of every set."""
    ways = training._OWNER_CACHE_WAYS
    sets = num_slots // ways
    slots = torch.arange(num_slots, dtype=torch.int64, device=device)
    hashes = slots // ways + (slots % ways) * sets

    def invert_hash(values: torch.Tensor) -> torch.Tensor:
        mask = (1 << 31) - 1
        values = values ^ ((values >> 33) & mask)
        values = values * (pow(0xC4CEB9FE1A85EC53, -1, 1 << 64) - (1 << 64))
        values = values ^ ((values >> 33) & mask)
        inverse = pow(0xFF51AFD7ED558CCD, -1, 1 << 64)
        values = values * (inverse if inverse < (1 << 63) else inverse - (1 << 64))
        return values ^ ((values >> 33) & mask)

    keys = invert_hash(hashes)
    while (negative := keys < 0).any():
        hashes[negative] += num_slots
        keys[negative] = invert_hash(hashes[negative])
    return keys.view(num_slots, 1)


class _CallRecorder:
    """Forwards attribute lookups to `target`, recording each name."""

    def __init__(self, target: object, calls: list[str]) -> None:
        self._target = target
        self._calls = calls

    def __getattr__(self, name: str) -> object:
        self._calls.append(name)
        return getattr(self._target, name)


class _ScoreWriteRecorder:
    """Forwards to `backend`, recording feature score writes instead of
    applying them."""

    def __init__(self, backend: object) -> None:
        self._backend = backend
        self._writes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def set_feature_score_metadata_cuda(
        self, ids: torch.Tensor, count: torch.Tensor, scores: torch.Tensor
    ) -> None:
        self._writes.append((ids, count, scores))

    def __getattr__(self, name: str) -> object:
        return getattr(self._backend, name)

    def writes(self) -> list[dict[int, float]]:
        # The pinned outputs are filled by copies queued on the score stream.
        torch.cuda.synchronize()
        return [
            dict(zip(ids[: int(count)].tolist(), scores[: int(count)].tolist()))
            for ids, count, scores in self._writes
        ]


class OwnerCacheSlotTest(unittest.TestCase):
    def test_default_slots_keep_the_trunk_budget_and_skip_access_tracking(self) -> None:
        cache = _cache(torch.device("cpu"))
        self.assertEqual(cache.cache_state.size(0), 1024 * 1024 // 144)
        self.assertEqual(cache.last_access.numel(), 0)
        self.assertEqual(cache._cache_ways, 1)
        self.assertFalse(cache._track_access)
        self.assertFalse(cache._raw_rows)

    def test_set_associative_slots_charge_access_times_and_whole_sets(self) -> None:
        cache = _cache(torch.device("cpu"), set_associative=True)
        self.assertEqual(cache.cache_state.size(0), 1024 * 1024 // 148 // 16 * 16)
        self.assertEqual(cache.last_access.numel(), cache.cache_state.size(0))
        self.assertEqual(cache._cache_ways, 16)
        self.assertTrue(cache._track_access)

    def test_owner_cache_slots_match_cache_slot(self) -> None:
        keys = [0, 1, 7, 31, -1, -2, 123456789, (1 << 62) + 5, -(1 << 63)]
        keys += torch.randint(
            -(1 << 62), 1 << 62, (200,), generator=torch.Generator().manual_seed(3)
        ).tolist()
        for num_slots in (1, 7, 4096, 85_019_675):
            slots = training._owner_cache_slots(torch.tensor(keys), num_slots)
            self.assertEqual(slots.tolist(), [_slot(k, num_slots) for k in keys])


@unittest.skipIf(_OPEN_SOURCE, "requires the internal KV ZCH ops")
@unittest.skipIf(not torch.cuda.is_available(), "requires a CUDA device")
class ExclusiveOwnerCacheTest(unittest.TestCase):
    def test_int8_payload_inputs_are_checked_before_the_host_callback(
        self,
    ) -> None:
        _cuda_device()
        backend = _dram_backend(128, 1000, int8_storage=True)
        ids = torch.arange(4)
        for rows in (
            torch.empty(4, 7, dtype=torch.uint8),
            torch.empty(4, 136, dtype=torch.float16),
            torch.empty(3, 136, dtype=torch.uint8),
        ):
            with self.assertRaises(RuntimeError):
                backend.get_int8_payloads_cuda(ids, rows, torch.tensor([4]))
        torch.cuda.synchronize()

    def test_raw_insert_preserves_bytes_and_rejects_missing_or_nonfinite_rows(
        self,
    ) -> None:
        device = _cuda_device()
        dim, slots, n = 128, 4096, 1000
        backend = _dram_backend(dim, n, int8_storage=True)
        ids = torch.arange(n)
        table = torch.randn(n, dim).half()
        table[3].zero_()
        backend.set(ids, table, torch.tensor([n]))
        backend.wait_util_filling_work_done()
        raw = torch.empty(n, dim + 8, dtype=torch.uint8)
        backend.get_int8_payloads(ids, raw, torch.tensor([n]))
        raw[4, -8:-4].view(torch.float32).fill_(float("nan"))
        state = torch.full((slots, 1), -1, dtype=torch.int64, device=device)
        weights = torch.zeros(slots, dim + 8, dtype=torch.uint8, device=device)
        access = torch.zeros(slots, dtype=torch.int32, device=device)
        # Without victim outputs a full set takes no key.
        _fill_set(state, 7)
        promoted = torch.empty(n, dtype=torch.int64, device=device)
        count = torch.zeros(1, dtype=torch.int32, device=device)
        torch.ops.fbgemm.kvzch_exclusive_cache_insert_int8(
            state,
            weights,
            access,
            ids.to(device),
            raw.to(device),
            None,
            promoted,
            count,
            1234,
            True,
            set_associative=True,
        )
        claimed = promoted[: int(count.item())].cpu().tolist()
        self.assertGreater(len(claimed), 700)
        for key in (3, 4, 7):
            self.assertNotIn(key, claimed)
        host_weights = weights.cpu()
        host_state = state.cpu()
        for key in claimed:
            torch.testing.assert_close(
                host_weights[_held_slot(host_state, key)], raw[key], rtol=0, atol=0
            )
        self.assertEqual(_held_slot(host_state, 7), -1)

    def _cu_tbe(
        self,
        int8_storage: bool = True,
        load_without_opt: bool = False,
        owner_cache: bool = False,
        output_dtype: SparseType = SparseType.FP32,
        backend_type: BackendType = BackendType.DRAM,
        packed_storage: bool = False,
        exclusive: bool = False,
        owner_cache_int8: bool = True,
        match_dram_format: bool | None = True,
        set_associative: bool = True,
        gather_reserved_sms: int = 32,
        masked_write_promote: bool = False,
        hit_metrics_every_n: int = 0,
        write_direct: bool = False,
    ) -> training.SSDTableBatchedEmbeddingBags:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        enrichment_policy = EnrichmentPolicy(
            enrichment_type=EnrichmentType.IN_MEMORY_TEST_ONLY,
            enrichment_dim=128,
            int8_storage=int8_storage and not packed_storage,
            direct_backend_gather=True,
            packed_storage=packed_storage,
        )
        if packed_storage:
            enrichment_policy = enrichment_policy._replace(
                serving_qdq_bit_rate=4,
                serving_qdq_group_size=8,
                packed_storage=True,
            )
        if owner_cache:
            enrichment_policy = enrichment_policy._replace(
                owner_cache_size_mb=2000,
                owner_cache_read_populate=True,
                owner_cache_read_populate_max_lookups=8,
                owner_cache_int8=owner_cache_int8,
                owner_cache_int8_fused_float=owner_cache_int8,
                owner_cache_gather_reserved_sms=gather_reserved_sms,
                owner_cache_exclusive=exclusive,
                owner_cache_hit_metrics=hit_metrics_every_n > 0,
                owner_cache_hit_metrics_every_n=max(1, hit_metrics_every_n),
                owner_cache_write_direct=write_direct,
                owner_cache_match_dram_format=match_dram_format,
                owner_cache_set_associative=set_associative,
            )
            if exclusive:
                enrichment_policy = enrichment_policy._replace(
                    owner_cache_read_populate=False,
                    owner_cache_read_populate_max_lookups=0,
                    owner_cache_exclusive_masked_write_promote=masked_write_promote,
                )
        params = KVZCHParams(
            bucket_offsets=[(0, 10)],
            bucket_sizes=[1000],
            enable_optimizer_offloading=True,
            backend_return_whole_row=True,
            embedding_cache_mode=True,
            load_ckpt_without_opt=load_without_opt,
            eviction_policy=EvictionPolicy(
                eviction_trigger_mode=0, meta_header_lens=[8]
            ),
            enrichment_policy=enrichment_policy,
        )
        return training.SSDTableBatchedEmbeddingBags(
            embedding_specs=[(10000, 128)],
            feature_table_map=[0],
            ssd_storage_directory=directory.name,
            weights_precision=SparseType.FP16,
            pooling_mode=training.PoolingMode.NONE,
            backend_type=backend_type,
            kv_zch_params=params,
            cache_sets=1,
            output_dtype=output_dtype,
        )

    def test_dram_only_row_formats_reject_other_backends(self) -> None:
        for name, packed in (("int8_storage", False), ("packed_storage", True)):
            with self.subTest(name=name):
                with self.assertRaisesRegex(
                    ValueError, f"{name}=True.*requires the DRAM backend"
                ):
                    self._cu_tbe(
                        backend_type=BackendType.DRAM_SSD,
                        int8_storage=not packed,
                        packed_storage=packed,
                    )

    def test_direct_gather_forward_runs_with_grad(self) -> None:
        """It reads no L1 row, so unlike the L1 forwards of an enriched table it
        needs no torch.no_grad()."""
        device = _cuda_device()
        tbe = self._cu_tbe(int8_storage=False)
        keys = torch.tensor([7, 31])
        rows = (
            torch.rand(2, 132, generator=torch.Generator().manual_seed(0)) + 0.5
        ).half()
        tbe.ssd_db.set(keys, rows, torch.tensor([2]))
        tbe.ssd_db.wait_util_filling_work_done()
        self.assertTrue(torch.is_grad_enabled())
        out = tbe(keys.to(device), torch.arange(3, device=device))
        torch.testing.assert_close(out.cpu(), rows[:, :128].float(), rtol=0, atol=0)

    def test_mb_config_fp16_weights_bf16_output_keeps_the_cuda_gather(self) -> None:
        """mb's CU TBE: FP16 weights, BF16 output, read-populate, reserved
        SMs. owner_cache_int8_fused_float does not apply (FP32 output only),
        and the fused-cast env is ignored under the reserved-SM cap, so the
        gather stays the C++ one."""
        device = _cuda_device()
        tbes = []
        for env in ({ENV: "triton"}, {}):
            with mock.patch.dict(os.environ, env, clear=True):
                tbes.append(
                    self._cu_tbe(
                        int8_storage=False,
                        owner_cache=True,
                        output_dtype=SparseType.BF16,
                    )
                )
        fused, reference = tbes
        fused_cache = fused._direct_enrichment_cache
        reference_cache = reference._direct_enrichment_cache
        assert fused_cache is not None and reference_cache is not None
        self.assertFalse(fused_cache._fused_float_gather)
        self.assertGreater(fused_cache._gather_max_ctas, 0)
        self.assertIsNone(fused_cache._fused_cast_dtype)
        self.assertIsNone(reference_cache._fused_cast_dtype)
        rows = (
            torch.randn(64, 128, generator=torch.Generator().manual_seed(3)) * 0.3
        ).half()
        keys = torch.arange(64, device=device) * 7
        for tbe in tbes:
            tbe.ssd_db.set(
                keys.cpu(), torch.nn.functional.pad(rows, (0, 4)), torch.tensor([64])
            )
        for _ in range(3):
            # Cold reads populate the cache; later reads gather INT8 hits.
            outputs = [tbe._direct_enrichment_lookup(keys) for tbe in tbes]
            self.assertEqual(outputs[0].dtype, torch.bfloat16)
            self.assertTrue(
                torch.equal(outputs[0].view(torch.int16), outputs[1].view(torch.int16))
            )
        self.assertEqual(fused_cache.last_hit_counts(), (64, 64))

    def test_default_off_policy_keeps_int8_dispatch_and_fused_cast(self) -> None:
        device = _cuda_device()
        with mock.patch.dict(os.environ, {ENV: "1"}, clear=True):
            tbe = self._cu_tbe(
                int8_storage=False,
                owner_cache=True,
                output_dtype=SparseType.BF16,
                match_dram_format=None,
                set_associative=False,
                gather_reserved_sms=0,
            )
        cache = tbe._direct_enrichment_cache
        assert cache is not None
        self.assertTrue(cache._int8)
        self.assertFalse(cache._raw_rows)
        self.assertEqual(cache._cache_ways, 1)
        self.assertEqual(cache.last_access.numel(), 0)
        self.assertEqual(cache.cache_state.size(0), tbe.total_hash_size)
        self.assertEqual(cache._fused_cast_dtype, torch.bfloat16)
        keys = torch.tensor([7, 31], device=device)
        rows = torch.linspace(-0.3, 0.7, 128).repeat(2, 1).half()
        tbe.ssd_db.set(
            keys.cpu(), torch.nn.functional.pad(rows, (0, 4)), torch.tensor([2])
        )
        tbe.ssd_db.wait_util_filling_work_done()
        lookup_op = torch.ops.fbgemm.kvzch_direct_cache_lookup_int8
        with mock.patch.object(
            torch.ops.fbgemm, "kvzch_direct_cache_lookup_int8", wraps=lookup_op
        ) as lookup:
            tbe._direct_enrichment_lookup(keys)
            fused = tbe._direct_enrichment_lookup(keys)
        self.assertIs(lookup.call_args.args[-1], False)
        self.assertEqual(cache.last_hit_counts(), (2, 2))
        cache._fused_cast_dtype = None
        reference = tbe._direct_enrichment_lookup(keys)
        self.assertTrue(
            torch.equal(fused.view(torch.uint8), reference.view(torch.uint8))
        )
        state = cache.cache_state.cpu()
        for key in keys.cpu().tolist():
            self.assertEqual(int(state[_slot(key, state.size(0)), 0]), key)

    def test_exclusive_implies_match_and_rejects_explicit_false(self) -> None:
        tbe = self._cu_tbe(
            int8_storage=False,
            owner_cache=True,
            exclusive=True,
            match_dram_format=None,
            set_associative=False,
        )
        cache = tbe._direct_enrichment_cache
        assert cache is not None
        self.assertTrue(cache._raw_rows)
        self.assertEqual(cache.cache_weights.size(1), 256)
        self.assertEqual(cache._cache_ways, 1)
        with self.assertRaisesRegex(ValueError, "owner_cache_match_dram_format"):
            self._cu_tbe(owner_cache=True, exclusive=True, match_dram_format=False)

    def test_cached_rewrites_refresh_the_existing_slot(self) -> None:
        device = _cuda_device()
        keys = torch.tensor([7], device=device)
        for fmt in ("fp16", "int8", "g8"):
            for match in (False, True):
                for associative in (False, True):
                    with self.subTest(fmt=fmt, match=match, associative=associative):
                        tbe = self._cu_tbe(
                            int8_storage=fmt == "int8",
                            packed_storage=fmt == "g8",
                            owner_cache=True,
                            match_dram_format=match,
                            set_associative=associative,
                        )
                        cache = tbe._direct_enrichment_cache
                        assert cache is not None
                        tbe.ssd_db.set(
                            keys.cpu(),
                            torch.full((1, 132), 1.0, dtype=torch.float16),
                            torch.tensor([1]),
                        )
                        tbe.ssd_db.wait_util_filling_work_done()
                        before = tbe._direct_enrichment_lookup(keys).cpu()
                        self.assertTrue(bool(cache._holds(keys).all()))
                        tbe.ssd_db.set(
                            keys.cpu(),
                            torch.full((1, 132), 2.0, dtype=torch.float16),
                            torch.tensor([1]),
                        )
                        tbe.ssd_db.wait_util_filling_work_done()
                        canonical = torch.empty(1, 132, dtype=torch.float16)
                        tbe.ssd_db.get(keys.cpu(), canonical, torch.tensor([1]), 0)
                        cache.populate_from_write(
                            keys, canonical[:, :128].contiguous().to(device)
                        )
                        after = tbe._direct_enrichment_lookup(keys).cpu()
                        self.assertEqual(cache.last_hit_counts(), (1, 1))
                        torch.testing.assert_close(
                            after, canonical[:, :128].float(), rtol=0, atol=1e-6
                        )
                        self.assertFalse(torch.equal(before, after))

    def test_direct_hbm_writes_with_the_legacy_cache_format(self) -> None:
        device = _cuda_device()
        for fmt in ("fp16", "int8", "g8"):
            for cache_int8 in (False, True):
                with self.subTest(fmt=fmt, cache_int8=cache_int8):
                    tbe = self._direct_write_tbe(
                        int8_storage=fmt == "int8",
                        packed_storage=fmt == "g8",
                        match_dram_format=False,
                        set_associative=False,
                        owner_cache_int8=cache_int8,
                    )
                    keys = torch.tensor([7], device=device)
                    rows = torch.full(
                        (1, 128), 1.75, dtype=torch.float16, device=device
                    )
                    tbe.enrichment_write_rows(
                        keys, torch.tensor([0, 1], device=device), rows
                    )
                    out = tbe._direct_enrichment_lookup(keys).cpu()
                    cache = tbe._direct_enrichment_cache
                    assert cache is not None
                    self.assertEqual(cache.last_hit_counts(), (1, 1))
                    self._wait_for_dram_rows(tbe, 1)
                    canonical = torch.empty(1, tbe.cache_row_dim, dtype=torch.float16)
                    tbe.ssd_db.get(keys.cpu(), canonical, torch.tensor([1]), 0)
                    torch.testing.assert_close(
                        out, canonical[:, :128].float(), rtol=0, atol=1e-6
                    )

    def test_batched_int8_reports_preserve_all_victim_rows(self) -> None:
        self._check_batched_int8_victim_rows(slots=1 << 18, n=150001)

    @unittest.skipIf(gpu_unavailable, "requires a GPU")
    def test_batched_int8_reports_preserve_upper_wave_lane_victim_rows(self) -> None:
        device = _cuda_device()
        # The launch caps its grid at four blocks per SM. A 64-entry batch
        # per warp exercises victim ballots above lane31 on wave64 GPUs.
        # Use the maximum supported block width to remain independent of
        # whether the kernel's launch bound is512 or1024 threads.
        properties = torch.cuda.get_device_properties(device)
        arch = properties.gcnArchName.split(":", 1)[0] if torch.version.hip else ""
        wave_size = 64 if arch in {"gfx942", "gfx950"} else 32
        n = 4 * properties.multi_processor_count * (1024 // wave_size) * 64 + 1
        slots = 1 << (2 * n - 1).bit_length()
        self._check_batched_int8_victim_rows(slots=slots, n=n)

    def _check_batched_int8_victim_rows(self, slots: int, n: int) -> None:
        device = _cuda_device()
        dim = 128
        state = _full_owner_cache_tags(slots, device)
        saved_tags = state.clone()
        weights = torch.full((slots, dim + 8), 17, dtype=torch.uint8, device=device)
        weights[:, -8:].view(torch.float32)[:, 0] = 1.0
        weights[:, -8:].view(torch.float32)[:, 1] = 2.0
        access = torch.ones(slots, dtype=torch.int32, device=device)
        indices = torch.arange(n, dtype=torch.int64, device=device) + slots
        rows = torch.full((n, dim), 3.0, dtype=torch.float16, device=device)

        def mapped(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.ops.fbgemm.new_unified_tensor(
                torch.empty(1, dtype=dtype, device=device), shape, is_host_mapped=True
            )

        promoted = mapped((n,), torch.int64)
        promoted_count = mapped((1,), torch.int32)
        victim_keys = mapped((n,), torch.int64)
        victim_access = mapped((n,), torch.int32)
        victim_rows = mapped((n, dim + 8), torch.uint8)
        victim_count = mapped((1,), torch.int32)
        torch.ops.fbgemm.kvzch_exclusive_cache_insert_int8(
            state,
            weights,
            access,
            indices,
            rows,
            None,
            promoted,
            promoted_count,
            2,
            False,
            victim_keys,
            victim_access,
            victim_rows,
            victim_count,
            True,
        )
        torch.cuda.synchronize()
        count = int(torch.ops.fbgemm.uvm_to_cpu(promoted_count)[0])
        self.assertEqual(count, int(torch.ops.fbgemm.uvm_to_cpu(victim_count)[0]))
        self.assertGreater(count, n * 0.9)
        moved = torch.ops.fbgemm.uvm_to_cpu(promoted)[:count].clone().to(device)
        evicted = torch.ops.fbgemm.uvm_to_cpu(victim_keys)[:count].clone().to(device)
        self.assertEqual(moved.unique().numel(), count)
        self.assertEqual(evicted.unique().numel(), count)
        self.assertTrue(bool(((moved >= slots) & (moved < slots + n)).all()))
        self.assertTrue(bool(torch.isin(evicted, saved_tags.view(-1)).all()))
        old = torch.ops.fbgemm.uvm_to_cpu(victim_rows)[:count]
        self.assertTrue(bool((old[:, :dim] == 17).all()))
        self.assertTrue(bool((old[:, -8:].view(torch.float32)[:, 0] == 1).all()))
        self.assertTrue(bool((old[:, -8:].view(torch.float32)[:, 1] == 2).all()))
        self.assertTrue(
            bool((torch.ops.fbgemm.uvm_to_cpu(victim_access)[:count] == 1).all())
        )
        actions = torch.empty_like(moved)
        action_count = torch.empty(1, dtype=torch.int32, device=device)
        inserted = torch.empty(count, dim, dtype=torch.float16, device=device)
        addresses = torch.empty_like(moved)
        torch.ops.fbgemm.kvzch_direct_cache_lookup_int8(
            moved, state, weights, actions, action_count, inserted, addresses, True
        )
        self.assertEqual(int(action_count[0]), 0)
        gathered = torch.empty_like(inserted)
        torch.ops.fbgemm.kvzch_direct_cache_gather_int8(
            gathered, addresses, torch.float16
        )
        self.assertTrue(bool((gathered == 3).all()))

    def test_hit_metrics_count_hits_conflicts_and_written_rows(self) -> None:
        for exclusive in (False, True):
            with self.subTest(exclusive=exclusive):
                self._check_hit_metrics(exclusive)

    def _check_hit_metrics(self, exclusive: bool) -> None:
        device = _cuda_device()
        # Both store INT8 DRAM rows (int8_storage).
        tbe = self._cu_tbe(
            load_without_opt=exclusive,
            owner_cache=True,
            exclusive=exclusive,
            hit_metrics_every_n=1,
        )
        cache = tbe._direct_enrichment_cache
        assert cache is not None
        num_slots = cache.cache_state.size(0)
        collider = next(
            k for k in range(1000, 10000) if _slot(k, num_slots) == _slot(7, num_slots)
        )
        rows = torch.randn(2, 128, generator=torch.Generator().manual_seed(5)) * 0.3
        tbe.enrichment_write_rows(
            torch.tensor([7, 31], device=device),
            torch.tensor([0, 2], device=device),
            rows.half().to(device),
        )
        torch.cuda.synchronize()
        tbe.ssd_db.wait_util_filling_work_done()
        tbe.ssd_db.wait_row_writes_done()
        keys = torch.tensor([7, 31], device=device)
        tbe._direct_enrichment_lookup(keys)  # empty slots, then filled
        if exclusive:
            tbe.ssd_db.exclusive_hbm_wait()
        tbe._direct_enrichment_lookup(keys)  # hits
        # A miss in a full set is a conflict miss.
        _fill_set(cache.cache_state, collider)
        tbe._direct_enrichment_lookup(torch.tensor([collider], device=device))
        # A padding index is not counted.
        cache._probe_lookup(torch.tensor([-1], device=device))
        metrics = cache.hit_metrics()
        self.assertEqual(metrics["queries"], 5)
        self.assertEqual(metrics["hits"], 2)
        self.assertEqual(metrics["empty_miss"], 2)
        self.assertEqual(metrics["conflict_miss"], 1)
        self.assertEqual(metrics["nro_written"], 2)
        self.assertEqual(metrics["nro_hbm_landed"], 0)
        self.assertEqual(metrics["nro_hbm_resident_rate"], 1.0)
        self.assertAlmostEqual(
            metrics["occupancy"], (training._OWNER_CACHE_WAYS + 1) / num_slots
        )

        reporter = mock.MagicMock()
        tbe.stats_reporter = reporter
        tbe._report_owner_cache_stats()
        reported = {
            call.kwargs["event_name"].rsplit(".", 1)[1]: call.kwargs["data_bytes"]
            for call in reporter.report_data_amount.call_args_list
        }
        self.assertEqual(reported["hit_rate_pct"], 100.0 * 2 / 5)
        self.assertEqual(reported["conflict_miss"], 1)
        self.assertEqual(reported["nro_written"], 2)
        reporter.reset_mock()
        tbe._report_owner_cache_stats()
        reported = {
            call.kwargs["event_name"].rsplit(".", 1)[1]: call.kwargs["data_bytes"]
            for call in reporter.report_data_amount.call_args_list
        }
        self.assertEqual(reported["queries"], 0)
        # No probed lookup since the last report: no hit rate.
        self.assertNotIn("hit_rate_pct", reported)

    def test_direct_gather_writes_each_batch_scores_once(self) -> None:
        device = _cuda_device()
        indices = torch.tensor([7, 31, 7], device=device)
        offsets = torch.tensor([0, 3], device=device)
        scores = torch.tensor([1.0, 2.0, 0.5], device=device)
        summed = {7: 1.5, 31: 2.0}
        for name, prefetch_weights, forward_kwargs, expected in (
            ("unscored_prefetch", [None], {"weights": scores}, [summed]),
            (
                "unscored_prefetch_per_sample_weights",
                [None],
                {"per_sample_weights": scores},
                [summed],
            ),
            ("scored_prefetch", [scores], {"weights": scores}, [summed]),
            ("rescored_prefetch", [None, scores], {"weights": scores}, [summed]),
            ("no_prefetch", [], {"weights": scores}, [summed]),
            ("no_scores", [None], {}, []),
        ):
            with self.subTest(name=name):
                tbe = self._cu_tbe(int8_storage=False)
                params = tbe.kv_zch_params
                assert params is not None and params.eviction_policy is not None
                tbe.kv_zch_params = params._replace(
                    eviction_policy=params.eviction_policy._replace(eviction_strategy=5)
                )
                recorder = _ScoreWriteRecorder(tbe.ssd_db)
                tbe.ssd_db = recorder
                for weights in prefetch_weights:
                    tbe.prefetch(indices, offsets, weights)
                tbe(indices, offsets, **forward_kwargs)
                self.assertEqual(recorder.writes(), expected)

    def _direct_write_tbe(
        self,
        int8_storage: bool = True,
        packed_storage: bool = False,
        exclusive: bool = False,
        match_dram_format: bool = True,
        set_associative: bool = True,
        owner_cache_int8: bool = True,
    ) -> training.SSDTableBatchedEmbeddingBags:
        return self._cu_tbe(
            int8_storage=int8_storage,
            load_without_opt=True,
            owner_cache=True,
            packed_storage=packed_storage,
            exclusive=exclusive,
            match_dram_format=match_dram_format,
            set_associative=set_associative,
            owner_cache_int8=owner_cache_int8,
            hit_metrics_every_n=1,
            write_direct=True,
        )

    def test_hit_metrics_probe_every_nth_lookup(self) -> None:
        device = _cuda_device()
        tbe = self._cu_tbe(owner_cache=True, hit_metrics_every_n=2)
        cache = tbe._direct_enrichment_cache
        assert cache is not None
        keys = torch.tensor([7, 31, 45], device=device)
        for _ in range(5):
            tbe._direct_enrichment_lookup(keys)
        # Lookups 0, 2 and 4 are probed.
        self.assertEqual(cache.hit_metrics()["queries"], 9)

    def test_hit_metrics_off_by_default(self) -> None:
        tbe = self._cu_tbe(owner_cache=True)
        cache = tbe._direct_enrichment_cache
        assert cache is not None
        self.assertEqual(cache.hit_metrics_every_n, 0)
        self.assertEqual(tbe.owner_cache_stats_names, {})
        tbe._direct_enrichment_lookup(torch.tensor([7], device=_cuda_device()))
        self.assertFalse(hasattr(cache, "_metric_counts"))
        self.assertEqual(cache._metric_lookup_count, 0)
        reporter = mock.MagicMock()
        tbe.stats_reporter = reporter
        tbe._report_owner_cache_stats()
        reporter.report_data_amount.assert_not_called()

    def test_row_writes_without_write_direct_only_reach_the_backend(self) -> None:
        device = _cuda_device()
        for exclusive in (False, True):
            with self.subTest(exclusive=exclusive):
                tbe = self._cu_tbe(
                    load_without_opt=True, owner_cache=True, exclusive=exclusive
                )
                cache = tbe._direct_enrichment_cache
                assert cache is not None
                backend = tbe.ssd_db
                calls: list[str] = []

                tbe.ssd_db = _CallRecorder(backend, calls)
                rows = (
                    torch.randn(4, 128, generator=torch.Generator().manual_seed(9))
                    * 0.3
                ).half()
                with (
                    mock.patch.object(
                        cache, "encode_written_rows", side_effect=AssertionError
                    ),
                    mock.patch.object(
                        cache, "insert_written_rows", side_effect=AssertionError
                    ),
                ):
                    tbe.enrichment_write_rows(
                        torch.tensor([3, 10, 17, 24], device=device),
                        torch.tensor([0, 4], device=device),
                        rows.to(device),
                    )
                torch.cuda.synchronize()
                tbe.ssd_db = backend
                self.assertEqual(calls, ["set_embedding_cache_rows_cuda"])
                self.assertIsNone(cache._encoded_rows)
                self._wait_for_dram_rows(tbe, 4)

    def _wait_for_dram_rows(
        self, tbe: training.SSDTableBatchedEmbeddingBags, expected: int
    ) -> None:
        """Waits until the backend holds `expected` DRAM rows: row writes run
        on the enrichment executor, which wait_util_filling_work_done does not
        track."""
        torch.cuda.synchronize()
        deadline = time.monotonic() + 60
        while int(tbe.ssd_db.get_dram_kv_perf(1, 1)[22]) != expected:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.1)

    def test_direct_hbm_row_writes_into_inclusive_cache(self) -> None:
        device = _cuda_device()
        tbe = self._direct_write_tbe(int8_storage=False)
        cache = tbe._direct_enrichment_cache
        assert cache is not None
        self.assertIs(type(cache), training._DirectMappedEnrichmentCache)
        self.assertFalse(cache._int8)

        def write(keys: list[int], rows: torch.Tensor) -> None:
            tbe.enrichment_write_rows(
                torch.tensor(keys, device=device),
                torch.tensor([0, len(keys)], device=device),
                rows.to(device),
            )

        generator = torch.Generator().manual_seed(81)
        old_31, new_7, new_31 = (
            (torch.randn(3, 128, generator=generator) * 0.3).half().unbind(0)
        )
        write([31], old_31.unsqueeze(0))
        self._wait_for_dram_rows(tbe, 1)
        cache.reset()
        # The lookup finds 31's row (and read-populates it), but not 7's.
        tbe._direct_enrichment_lookup(torch.tensor([7, 31], device=device))

        # The first lookup after the write hits both rows: 7 gets its written
        # row, 31 keeps the row the lookup found.
        write([7, 31], torch.stack((new_7, new_31)))
        out = tbe._direct_enrichment_lookup(torch.tensor([7, 31], device=device))
        self.assertEqual(cache.last_hit_counts(), (2, 2))
        self._wait_for_dram_rows(tbe, 2)
        # The copy holds fp16 rows, so the hits are the rows exactly.
        torch.testing.assert_close(
            out.cpu(), torch.stack((new_7, old_31)).float(), rtol=0, atol=0
        )
        # Both writes' rows: 31, then 7 and 31; 31 kept its row the second
        # time, so only 7 was inserted.
        metrics = cache.hit_metrics()
        self.assertEqual(metrics["nro_written"], 3)
        self.assertEqual(metrics["nro_hbm_landed"], 2)

    def test_direct_hbm_row_writes_into_raw_copies(self) -> None:
        """A copy of raw DRAM payloads (here INT8 rows) takes a written row's
        payload from DRAM right after the write stored it."""
        device = _cuda_device()
        tbe = self._direct_write_tbe()
        cache = tbe._direct_enrichment_cache
        assert cache is not None
        self.assertTrue(cache._dram_payload_rows)
        keys = torch.tensor([7])
        row = (
            torch.randn(1, 128, generator=torch.Generator().manual_seed(82)) * 0.3
        ).half()
        tbe.enrichment_write_rows(
            keys.to(device), torch.tensor([0, 1], device=device), row.to(device)
        )
        out = tbe._direct_enrichment_lookup(keys.to(device))
        self.assertEqual(cache.last_hit_counts(), (1, 1))
        torch.testing.assert_close(
            out.cpu(), self._stored_rows("int8", keys, row).float(), rtol=0, atol=0
        )
        metrics = cache.hit_metrics()
        self.assertEqual(metrics["nro_written"], 1)
        self.assertEqual(metrics["nro_hbm_landed"], 1)

    def _settle_dram_rows(
        self, tbe: training.SSDTableBatchedEmbeddingBags, expected: int
    ) -> None:
        """Waits until the backend holds `expected` DRAM rows."""

        def dram_rows() -> int:
            return int(tbe.ssd_db.get_dram_kv_perf(1, 1)[22])

        torch.cuda.synchronize()
        deadline = time.monotonic() + 60
        while True:
            tbe.ssd_db.exclusive_hbm_wait()
            if dram_rows() == expected:
                return
            self.assertLess(
                time.monotonic(),
                deadline,
                f"DRAM rows {dram_rows()}, HBM rows "
                f"{tbe.ssd_db.exclusive_hbm_stats()}",
            )
            time.sleep(0.1)

    def test_direct_hbm_row_writes_into_exclusive_cache(self) -> None:
        device = _cuda_device()
        tbe = self._direct_write_tbe(int8_storage=False, exclusive=True)
        cache = tbe._direct_enrichment_cache
        assert isinstance(cache, training._ExclusiveDirectMappedEnrichmentCache)
        # fp16 DRAM rows: the slots hold their 256 fp16 bytes.
        self.assertEqual(tuple(cache.cache_weights.shape[1:]), (256,))

        n = 64
        keys = torch.arange(n) * 7 + 3
        rows = (
            torch.randn(n, 128, generator=torch.Generator().manual_seed(83)) * 0.3
        ).half()
        tbe.enrichment_write_rows(
            keys.to(device), torch.tensor([0, n], device=device), rows.to(device)
        )
        # The HBM tier holds the only copy of every written row.
        self._settle_dram_rows(tbe, 0)
        self.assertEqual(int(tbe.ssd_db.exclusive_hbm_stats()[0]), n)
        self.assertEqual(cache.hit_metrics()["nro_hbm_landed"], n)
        out = tbe._direct_enrichment_lookup(keys.to(device))
        self.assertEqual(cache.last_hit_counts(), (n, n))
        torch.testing.assert_close(out.cpu(), rows.float(), rtol=0, atol=0)

        # A row back in DRAM with an empty slot: the write's HBM insert loses
        # to the nonzero DRAM row, which stays the only copy.
        cache.reset()
        self._settle_dram_rows(tbe, n)
        # Without write warming, which would move the demoted rows back first.
        tbe._pending_direct_cache_fill_indices = None
        tbe.enrichment_write_rows(
            keys[:1].to(device),
            torch.tensor([0, 1], device=device),
            torch.full((1, 128), 0.5, device=device).half(),
        )
        self._settle_dram_rows(tbe, n)
        self.assertEqual(int(tbe.ssd_db.exclusive_hbm_stats()[0]), 0)
        self.assertFalse(bool((cache.cache_state == int(keys[0])).any()))
        # The lookup misses and reads the demoted DRAM row, not the write.
        again = tbe._direct_enrichment_lookup(keys[:1].to(device))
        torch.testing.assert_close(again.cpu(), rows[:1].float(), rtol=0, atol=0)
        self.assertEqual(int(tbe.ssd_db.exclusive_hbm_stats()[6]), 0)

    def test_direct_hbm_row_writes_into_packed_exclusive_cache(self) -> None:
        device = _cuda_device()
        tbe = self._direct_write_tbe(packed_storage=True, exclusive=True)
        cache = tbe._direct_enrichment_cache
        assert isinstance(cache, training._ExclusiveDirectMappedEnrichmentCache)

        n = 64
        keys = torch.arange(n) * 7 + 3
        rows = (
            torch.randn(n, 128, generator=torch.Generator().manual_seed(84)) * 0.3
        ).half()
        tbe.enrichment_write_rows(
            keys.to(device), torch.tensor([0, n], device=device), rows.to(device)
        )
        # The g8 rows move into HBM byte for byte from DRAM, which then keeps
        # no copy; the first lookup hits them as DRAM stored them.
        out = tbe._direct_enrichment_lookup(keys.to(device))
        self.assertEqual(cache.last_hit_counts(), (n, n))
        torch.testing.assert_close(
            out.cpu(), self._stored_rows("g8", keys, rows).float(), rtol=0, atol=0
        )
        self._settle_dram_rows(tbe, 0)
        self.assertEqual(int(tbe.ssd_db.exclusive_hbm_stats()[0]), n)
        metrics = cache.hit_metrics()
        self.assertEqual(metrics["nro_written"], n)
        self.assertEqual(metrics["nro_hbm_landed"], n)

    def test_direct_hbm_row_writes_for_every_format(self) -> None:
        """EnrichmentPolicy.owner_cache_write_direct puts a written row into HBM in the same
        step for fp16, INT8 and g8 DRAM rows, exclusive or not, as exactly
        what DRAM stores for it; a later DRAM write of the key still wins."""
        device = _cuda_device()
        n = 64
        keys = torch.arange(n) * 7 + 3
        generator = torch.Generator().manual_seed(87)
        rows = (torch.randn(n, 128, generator=generator) * 0.3).half()
        fresh = (torch.randn(1, 128, generator=generator) * 0.3).half()
        for fmt in ("fp16", "int8", "g8"):
            want = self._stored_rows(fmt, keys, rows).float()
            for exclusive in (False, True):
                with self.subTest(fmt=fmt, exclusive=exclusive):
                    tbe = self._direct_write_tbe(
                        int8_storage=fmt == "int8",
                        packed_storage=fmt == "g8",
                        exclusive=exclusive,
                    )
                    cache = tbe._direct_enrichment_cache
                    assert cache is not None
                    tbe.enrichment_write_rows(
                        keys.to(device),
                        torch.tensor([0, n], device=device),
                        rows.to(device),
                    )
                    # The next lookup: every row hits HBM, as the row DRAM
                    # stores.
                    out = tbe._direct_enrichment_lookup(keys.to(device))
                    self.assertEqual(cache.last_hit_counts(), (n, n))
                    torch.testing.assert_close(out.cpu(), want, rtol=0, atol=0)
                    self.assertEqual(cache.hit_metrics()["nro_hbm_landed"], n)
                    torch.cuda.synchronize()
                    tbe.ssd_db.wait_row_writes_done()
                    if not exclusive:
                        continue
                    tbe.ssd_db.exclusive_hbm_wait()
                    self.assertEqual(int(tbe.ssd_db.exclusive_hbm_stats()[0]), n)
                    # A later write of a key replaces its HBM row.
                    tbe.ssd_db.set(keys[:1], fresh, torch.tensor([1]))
                    tbe.ssd_db.wait_util_filling_work_done()
                    tbe.ssd_db.exclusive_hbm_wait()
                    again = tbe._direct_enrichment_lookup(keys[:1].to(device))
                    torch.testing.assert_close(
                        again.cpu(),
                        self._stored_rows(fmt, keys[:1], fresh).float(),
                        rtol=0,
                        atol=0,
                    )

    def test_exclusive_g8_slots_fit_more_rows_in_the_same_budget(self) -> None:
        device = _cuda_device()

        def slots(int8_storage: bool = False, packed_group_size: int = 0) -> int:
            cache = training._ExclusiveDirectMappedEnrichmentCache(
                embedding_dim=128,
                total_hash_size=1 << 40,
                cache_dtype=torch.float16,
                device=device,
                cache_size_mb=100,
                backend=mock.MagicMock(),
                int8_storage=int8_storage,
                packed_group_size=packed_group_size,
                set_associative=True,
            )
            return cache.cache_state.size(0)

        # Each slot is the row in its DRAM format, an int64 tag and an int32
        # access time: 256 fp16 bytes, 128 INT8 codes with 8 qparam bytes, or
        # 64 g8 codes with 16 scales; whole sets of 16.
        per_set = 100 * 1024 * 1024
        self.assertEqual(slots(), per_set // 268 // 16 * 16)
        self.assertEqual(slots(int8_storage=True), per_set // 148 // 16 * 16)
        self.assertEqual(slots(packed_group_size=8), per_set // 92 // 16 * 16)
        with self.assertRaises(ValueError):
            training._ExclusiveDirectMappedEnrichmentCache(
                embedding_dim=128,
                total_hash_size=1 << 20,
                cache_dtype=torch.float32,
                device=device,
                cache_size_mb=1,
                backend=mock.MagicMock(),
                set_associative=True,
            )

    def test_raw_gather_decodes_hits_as_the_dram_rows_decode(self) -> None:
        device = _cuda_device()
        dim, n = 128, 4096
        generator = torch.Generator().manual_seed(85)
        values = (torch.randn(n, dim, generator=generator) * 0.3).half()
        g8_rows = torch.ops.fbgemm.FloatOrHalfToGroupedInt4E4M3(values, 8)
        dram_g8 = torch.ops.fbgemm.GroupedInt4E4M3ToHalf(g8_rows, 8, dim)
        misses = (torch.randn(n, dim, generator=generator) * 0.3).half()
        hit = torch.rand(n, generator=generator) < 0.7
        for group_size, slots, decoded in (
            (8, g8_rows, dram_g8),
            (0, values.view(torch.uint8), values),
        ):
            slots_gpu = slots.contiguous().to(device)
            misses_gpu = misses.to(device)
            row_bytes = slots_gpu.size(1)
            addresses = torch.where(
                hit,
                torch.arange(n) * row_bytes + slots_gpu.data_ptr() | 1,
                torch.arange(n) * dim * 2 + misses_gpu.data_ptr(),
            ).to(device)
            want = torch.where(hit.unsqueeze(1), decoded, misses)
            for out_dtype in (torch.float16, torch.float32, torch.bfloat16):
                out = torch.empty(n, dim, dtype=out_dtype, device=device)
                torch.ops.fbgemm.kvzch_direct_cache_gather_raw(
                    out, addresses, torch.float16, group_size
                )
                torch.testing.assert_close(
                    out.cpu(), want.float().to(out_dtype), rtol=0, atol=0
                )

    @staticmethod
    def _stored_rows(fmt: str, keys: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """What DRAM's own row-write path stores for `rows`, decoded: written
        through set_embedding_cache_rows into a backend of the same format."""
        g8 = fmt == "g8"
        backend = torch.classes.fbgemm.DramKVEmbeddingCacheWrapper(
            max_D=128,
            uniform_init_lower=-0.1,
            uniform_init_upper=0.1,
            num_shards=8,
            num_threads=8,
            row_storage_bitwidth=16,
            hash_size_cumsum=torch.tensor([0, 1 << 20]),
            disable_random_init=True,
            enrichment_config=torch.classes.fbgemm.EnrichmentConfig(4, "", "", 128, 1),
            row_storage_config=torch.classes.fbgemm.RowStorageConfig(
                128,
                serving_qdq_bit_rate=4 if g8 else 0,
                serving_qdq_group_size=8 if g8 else 0,
                packed_storage=g8,
                int8_storage=fmt == "int8",
            ),
        )
        n = keys.numel()
        backend.set_embedding_cache_rows_cuda(
            keys.cpu(), rows.cpu().contiguous(), torch.tensor([n])
        )
        torch.cuda.synchronize()
        backend.wait_row_writes_done()
        stored = torch.empty(n, 128, dtype=torch.float16)
        backend.get(keys.cpu(), stored, torch.tensor([n]), 0)
        return stored

    def test_direct_write_reaches_hbm_when_its_dram_write_is_dropped(self) -> None:
        """A row write inserts into HBM before (and regardless of) its DRAM
        write: when the backend drops that write, because another is still in
        flight, the row is in HBM only until the next write. The exclusive
        tier holds its rows as their only copy either way."""
        device = _cuda_device()
        n = 16
        keys = (torch.arange(n) * 7 + 3).to(device)
        offsets = torch.tensor([0, n], device=device)
        rows = (
            torch.randn(n, 128, generator=torch.Generator().manual_seed(89)) * 0.3
        ).half()
        for exclusive in (False, True):
            with self.subTest(exclusive=exclusive):
                tbe = self._direct_write_tbe(int8_storage=False, exclusive=exclusive)
                cache = tbe._direct_enrichment_cache
                assert cache is not None
                tbe.ssd_db.hold_row_writes_for_test(True)
                tbe.enrichment_write_rows(keys, offsets, rows.to(device))
                out = tbe._direct_enrichment_lookup(keys)
                torch.cuda.synchronize()
                tbe.ssd_db.hold_row_writes_for_test(False)
                self.assertEqual(cache.last_hit_counts(), (n, n))
                torch.testing.assert_close(out.cpu(), rows.float(), rtol=0, atol=0)
                self.assertEqual(cache.hit_metrics()["nro_hbm_landed"], n)
                self.assertEqual(int(tbe.ssd_db.get_dram_kv_perf(1, 1)[22]), 0)
                if exclusive:
                    tbe.ssd_db.exclusive_hbm_wait()
                    self.assertEqual(int(tbe.ssd_db.exclusive_hbm_stats()[0]), n)

    def test_direct_write_never_replaces_a_nonzero_row(self) -> None:
        device = _cuda_device()
        tbe = self._direct_write_tbe(int8_storage=False)
        cache = tbe._direct_enrichment_cache
        assert cache is not None
        a, b, c, d = (
            (torch.randn(4, 1, 128, generator=torch.Generator().manual_seed(91)) * 0.3)
            .half()
            .unbind(0)
        )

        def write(key: int, row: torch.Tensor) -> None:
            tbe.enrichment_write_rows(
                torch.tensor([key], device=device),
                torch.tensor([0, 1], device=device),
                row.to(device),
            )

        def lookup(key: int) -> torch.Tensor:
            return tbe._direct_enrichment_lookup(torch.tensor([key], device=device))

        # A row in HBM keeps its bytes.
        write(7, a)
        write(7, b)
        torch.testing.assert_close(lookup(7).cpu(), a.float(), rtol=0, atol=0)
        self.assertEqual(cache.last_hit_counts(), (1, 1))

        # A row the last lookup found in DRAM is not inserted either.
        tbe.ssd_db.set(torch.tensor([31]), c, torch.tensor([1]))
        tbe.ssd_db.wait_util_filling_work_done()
        lookup(31)
        cache.reset()
        write(31, d)
        torch.testing.assert_close(lookup(31).cpu(), c.float(), rtol=0, atol=0)
        self.assertEqual(cache.last_hit_counts(), (0, 1))

    def test_direct_fill_only_writes_keep_all_cache_formats(self) -> None:
        device = _cuda_device()
        keys = torch.tensor([7], device=device)
        offsets = torch.tensor([0, 1], device=device)
        for fmt in ("fp16", "int8", "g8"):
            for matching in (False, True):
                for associative in (False, True):
                    with self.subTest(
                        fmt=fmt, matching=matching, associative=associative
                    ):
                        tbe = self._direct_write_tbe(
                            int8_storage=fmt == "int8",
                            packed_storage=fmt == "g8",
                            match_dram_format=matching,
                            set_associative=associative,
                        )
                        for value in (1.75, 2.75):
                            tbe.enrichment_write_rows(
                                keys,
                                offsets,
                                torch.full(
                                    (1, 128), value, dtype=torch.float16, device=device
                                ),
                            )
                        out = tbe._direct_enrichment_lookup(keys)
                        cache = tbe._direct_enrichment_cache
                        assert cache is not None
                        self.assertEqual(cache.last_hit_counts(), (1, 1))
                        torch.testing.assert_close(
                            out.cpu(), torch.full((1, 128), 1.75), rtol=0, atol=0
                        )

    def test_exclusive_direct_write_into_a_full_set_goes_to_dram(self) -> None:
        """With every slot of its set taken by an insert in flight (nothing
        to evict), a written row is written to DRAM instead."""
        device = _cuda_device()
        tbe = self._direct_write_tbe(int8_storage=False, exclusive=True)
        cache = tbe._direct_enrichment_cache
        assert isinstance(cache, training._ExclusiveDirectMappedEnrichmentCache)
        key = 31
        base = _set_base(key, cache.cache_state.size(0))
        ways = training._OWNER_CACHE_WAYS
        cache.cache_state[base : base + ways, 0] = -(torch.arange(ways) + 10**9) - 2
        row = torch.randn(1, 128, generator=torch.Generator().manual_seed(93)) * 0.3
        tbe.enrichment_write_rows(
            torch.tensor([key], device=device),
            torch.tensor([0, 1], device=device),
            row.half().to(device),
        )
        self._settle_dram_rows(tbe, 1)
        self.assertEqual(cache.hit_metrics()["nro_hbm_landed"], 0)
        self.assertEqual(int(tbe.ssd_db.exclusive_hbm_stats()[0]), 0)
        out = tbe._direct_enrichment_lookup(torch.tensor([key], device=device))
        torch.testing.assert_close(out.cpu(), row.half().float(), rtol=0, atol=0)
        cache.cache_state.fill_(-1)

    def test_int8_dram_nonexclusive_read_populate_and_fill_only_writes(self) -> None:
        device = _cuda_device()
        tbe = self._cu_tbe(load_without_opt=True, owner_cache=True)
        cache = tbe._direct_enrichment_cache
        assert cache is not None
        self.assertIs(type(cache), training._DirectMappedEnrichmentCache)
        self.assertTrue(cache._int8)
        self.assertTrue(cache._fused_float_gather)
        self.assertTrue(cache._read_populate)
        self.assertEqual(cache._read_populate_max_lookups, 8)
        self.assertEqual(cache.cache_weights.dtype, torch.uint8)
        self.assertEqual(cache.cache_weights.size(1), 136)
        self.assertEqual(tbe.ssd_db.get_int8_row_bytes(), 152)
        # The copy holds the DRAM rows' raw INT8 bytes.
        self.assertTrue(cache._dram_payload_rows)

        def read_payloads(keys: torch.Tensor) -> torch.Tensor:
            ids = keys.cpu()
            raw = torch.empty(ids.numel(), 136, dtype=torch.uint8)
            tbe.ssd_db.get_int8_payloads(ids, raw, torch.tensor([ids.numel()]))
            return raw

        def decode_payloads(raw: torch.Tensor) -> torch.Tensor:
            qparams = raw[:, 128:].contiguous().view(torch.float32)
            return raw[:, :128].float() * qparams[:, :1] + qparams[:, 1:]

        generator = torch.Generator().manual_seed(71)
        original = (torch.randn(2, 128, generator=generator) * 0.3).half()
        keys = torch.tensor([7, 31], device=device)
        written = tbe.enrichment_write_rows(
            torch.tensor([7, 31, 7, 89], device=device),
            torch.tensor([0, 4], device=device),
            torch.cat((original[[0, 1, 0]], torch.zeros(1, 128).half())).to(device),
        )
        # The host callback only queues the write; wait for it to land.
        torch.cuda.synchronize()
        tbe.ssd_db.wait_row_writes_done()
        self.assertEqual(written.cpu().tolist(), [7, 31])
        saved = read_payloads(keys)
        expected = decode_payloads(saved).half().float()
        torch.testing.assert_close(expected, original.float(), rtol=5e-3, atol=5e-3)

        cold = tbe._direct_enrichment_lookup(keys)
        self.assertEqual(cache.last_hit_counts(), (0, 2))
        torch.testing.assert_close(cold.cpu(), expected, rtol=1e-3, atol=5e-4)
        warm = tbe._direct_enrichment_lookup(keys)
        self.assertEqual(cache.last_hit_counts(), (2, 2))
        # Hits decode exactly as the DRAM rows do (the cold misses).
        torch.testing.assert_close(warm.cpu(), cold.cpu(), rtol=0, atol=0)
        slots = (
            (cache.cache_state.view(1, -1) == keys.view(-1, 1))
            .to(torch.int64)
            .argmax(1)
        )
        torch.testing.assert_close(
            cache.cache_weights[slots].cpu(), saved, rtol=0, atol=0
        )
        torch.testing.assert_close(read_payloads(keys), saved, rtol=0, atol=0)

        fresh = (torch.randn(1, 128, generator=generator) * 0.3).half()
        written = tbe.enrichment_write_rows(
            torch.tensor([7, 53, 53, 89], device=device),
            torch.tensor([0, 4], device=device),
            torch.cat(
                (
                    torch.full((1, 128), -7).half(),
                    fresh,
                    fresh,
                    torch.zeros(1, 128).half(),
                )
            ).to(device),
        )
        # The host callback only queues the write; wait for it to land.
        torch.cuda.synchronize()
        tbe.ssd_db.wait_row_writes_done()
        self.assertEqual(written.cpu().tolist(), [7, 53])
        torch.testing.assert_close(read_payloads(keys), saved, rtol=0, atol=0)
        new_key = torch.tensor([53], device=device)
        new_expected = decode_payloads(read_payloads(new_key)).half().float()
        torch.testing.assert_close(new_expected, fresh.float(), rtol=5e-3, atol=5e-3)

        query = torch.tensor([7, 53, 89], device=device)
        expected = torch.cat((expected[:1], new_expected, torch.zeros(1, 128)))
        cold = tbe._direct_enrichment_lookup(query)
        self.assertEqual(cache.last_hit_counts(), (1, 3))
        torch.testing.assert_close(cold.cpu(), expected, rtol=5e-3, atol=5e-3)
        warm = tbe._direct_enrichment_lookup(query)
        self.assertEqual(cache.last_hit_counts(), (2, 3))
        self.assertFalse(bool((cache.cache_state == 89).any()))
        torch.testing.assert_close(warm.cpu(), cold.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(warm[-1].cpu(), torch.zeros(128), rtol=0, atol=0)

    def test_packed_dram_nonexclusive_read_populate_and_fill_only_writes(
        self,
    ) -> None:
        device = _cuda_device()
        tbe = self._cu_tbe(load_without_opt=True, owner_cache=True, packed_storage=True)
        cache = tbe._direct_enrichment_cache
        assert cache is not None
        self.assertIs(type(cache), training._DirectMappedEnrichmentCache)
        self.assertTrue(cache._int8)
        self.assertTrue(cache._read_populate)
        self.assertEqual(tbe.ssd_db.get_int8_row_bytes(), 0)
        self.assertEqual(tbe.ssd_db.get_raw_row_bytes(), 16 + 64 + 16)
        # The copy holds the DRAM rows' g8 bytes.
        self.assertTrue(cache._dram_payload_rows)
        self.assertEqual(tuple(cache.cache_weights.shape[1:]), (80,))

        def read_dram(keys: torch.Tensor) -> torch.Tensor:
            # Decodes the raw g8 checkpoint rows (MetaHeader, codes, scales).
            tbe.set_int8_checkpoint_rows(True)
            raw = tbe.split_embedding_weights()[0][0]
            tbe.set_int8_checkpoint_rows(False)
            assert isinstance(raw, PartiallyMaterializedTensor)
            rows = raw.wrapped.get_weights_by_ids(keys.cpu())
            return torch.ops.fbgemm.GroupedInt4E4M3ToHalf(
                rows[:, 16:].contiguous(), 8, 128
            )

        def g8_fixed_point(rows: torch.Tensor) -> torch.Tensor:
            return torch.ops.fbgemm.GroupedInt4E4M3ToHalf(
                torch.ops.fbgemm.FloatOrHalfToGroupedInt4E4M3(rows.contiguous(), 8),
                8,
                128,
            )

        generator = torch.Generator().manual_seed(72)
        original = (torch.randn(2, 128, generator=generator) * 0.3).half()
        keys = torch.tensor([7, 31], device=device)
        written = tbe.enrichment_write_rows(
            torch.tensor([7, 31, 7, 89], device=device),
            torch.tensor([0, 4], device=device),
            torch.cat((original[[0, 1, 0]], torch.zeros(1, 128).half())).to(device),
        )
        # The host callback only queues the write; wait for it to land.
        torch.cuda.synchronize()
        tbe.ssd_db.wait_row_writes_done()
        self.assertEqual(written.cpu().tolist(), [7, 31])
        saved = read_dram(keys)
        # Stored as g8 serving values: the g8 publish reproduces them.
        torch.testing.assert_close(g8_fixed_point(saved), saved, rtol=0, atol=0)
        torch.testing.assert_close(
            saved.float(), original.float(), rtol=0.15, atol=0.05
        )

        expected = saved.float()
        cold = tbe._direct_enrichment_lookup(keys)
        self.assertEqual(cache.last_hit_counts(), (0, 2))
        torch.testing.assert_close(cold.cpu(), expected, rtol=0, atol=0)
        warm = tbe._direct_enrichment_lookup(keys)
        self.assertEqual(cache.last_hit_counts(), (2, 2))
        torch.testing.assert_close(warm.cpu(), expected, rtol=0, atol=0)

        fresh = (torch.randn(1, 128, generator=generator) * 0.3).half()
        written = tbe.enrichment_write_rows(
            torch.tensor([7, 53], device=device),
            torch.tensor([0, 2], device=device),
            torch.cat((torch.full((1, 128), -7).half(), fresh)).to(device),
        )
        # The host callback only queues the write; wait for it to land.
        torch.cuda.synchronize()
        tbe.ssd_db.wait_row_writes_done()
        self.assertEqual(written.cpu().tolist(), [7, 53])
        torch.testing.assert_close(read_dram(keys), saved, rtol=0, atol=0)
        torch.testing.assert_close(
            read_dram(torch.tensor([53])), g8_fixed_point(fresh), rtol=0, atol=0
        )

    def test_fp16_dram_nonexclusive_copy_format(self) -> None:
        """An fp16 table's non-exclusive copy is its fp16 rows whatever
        owner_cache_int8 says, never INT8 rows; a packed table's copy is its g8
        bytes either way."""
        device = _cuda_device()
        generator = torch.Generator().manual_seed(86)
        rows = (torch.randn(2, 128, generator=generator) * 0.3).half()
        keys = torch.tensor([7, 31], device=device)
        for owner_cache_int8 in (True, False):
            with self.subTest(owner_cache_int8=owner_cache_int8):
                tbe = self._cu_tbe(
                    int8_storage=False,
                    load_without_opt=True,
                    owner_cache=True,
                    owner_cache_int8=owner_cache_int8,
                )
                cache = tbe._direct_enrichment_cache
                assert cache is not None
                self.assertFalse(cache._int8)
                self.assertFalse(cache._dram_payload_rows)
                self.assertEqual(cache.cache_weights.dtype, torch.float16)
                tbe.enrichment_write_rows(
                    keys, torch.tensor([0, 2], device=device), rows.to(device)
                )
                self._wait_for_dram_rows(tbe, 2)
                cold = tbe._direct_enrichment_lookup(keys)
                self.assertEqual(cache.last_hit_counts(), (0, 2))
                torch.testing.assert_close(cold.cpu(), rows.float(), rtol=0, atol=0)
                warm = tbe._direct_enrichment_lookup(keys)
                self.assertEqual(cache.last_hit_counts(), (2, 2))
                torch.testing.assert_close(warm.cpu(), rows.float(), rtol=0, atol=0)

        packed = self._cu_tbe(
            load_without_opt=True,
            owner_cache=True,
            packed_storage=True,
            owner_cache_int8=False,
        )
        packed_cache = packed._direct_enrichment_cache
        assert packed_cache is not None
        self.assertTrue(packed_cache._dram_payload_rows)
        self.assertEqual(tuple(packed_cache.cache_weights.shape[1:]), (80,))

    def test_packed_dram_exclusive_promote_demote_and_fill_only_writes(
        self,
    ) -> None:
        self._check_packed_dram_exclusive()

    def test_packed_dram_exclusive_with_fast_checkpoint_and_masked_promote(
        self,
    ) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "KVZCH_EXCLUSIVE_HBM_BATCHED_FILLS": "1",
                "KVZCH_EXCLUSIVE_HBM_SKIP_TAIL_FILL": "1",
            },
        ):
            self._check_packed_dram_exclusive(masked_write_promote=True)

    def _masked_promote_tbe(
        self, promote_max_rows: int, int8_storage: bool = False
    ) -> training.SSDTableBatchedEmbeddingBags:
        tbe = self._cu_tbe(
            int8_storage=int8_storage,
            load_without_opt=True,
            owner_cache=True,
            packed_storage=not int8_storage,
            exclusive=True,
            masked_write_promote=True,
        )
        cache = tbe._direct_enrichment_cache
        assert isinstance(cache, training._ExclusiveDirectMappedEnrichmentCache)
        cache._promote_max_rows = promote_max_rows
        return tbe

    def _promote_pending(
        self, tbe: training.SSDTableBatchedEmbeddingBags, pending: torch.Tensor
    ) -> torch.Tensor:
        tbe._pending_direct_cache_fill_indices = pending.to(_cuda_device())
        retry = tbe._populate_direct_enrichment_cache_from_pending()
        torch.cuda.synchronize()
        tbe.ssd_db.exclusive_hbm_wait()
        assert retry is not None
        return retry

    def _set_rows(
        self, tbe: training.SSDTableBatchedEmbeddingBags, keys: torch.Tensor
    ) -> None:
        rows = torch.randn(keys.numel(), tbe.cache_row_dim) * 0.3
        tbe.ssd_db.set(keys, rows.half(), torch.tensor([keys.numel()]))

    def test_masked_write_promote_claims_no_unread_rows(self) -> None:
        for int8_storage in (False, True):
            with self.subTest(int8_storage=int8_storage):
                tbe = self._masked_promote_tbe(0, int8_storage=int8_storage)
                in_dram = torch.arange(32) * 7 + 3
                missing = torch.arange(32) * 7 + 5
                self._set_rows(tbe, in_dram)
                pending = torch.cat((in_dram, missing))
                # Stale NaN bytes in the pinned pool that the found-mask read
                # reuses: the rows it does not read (missing keys) keep them.
                poison = torch.full(
                    (pending.numel(), tbe.cache_row_dim),
                    float("nan"),
                    dtype=torch.float16,
                    pin_memory=True,
                )
                del poison
                retry = self._promote_pending(tbe, pending)
                stats = [int(v) for v in tbe.ssd_db.exclusive_hbm_stats()]
                self.assertEqual(stats[0], in_dram.numel())
                # No missing key claimed a slot (its promotion would be skipped).
                self.assertEqual(stats[2], 0)
                self.assertEqual(retry.numel(), 0)

    def test_masked_write_promote_skips_rows_already_in_hbm(self) -> None:
        for int8_storage in (False, True):
            with self.subTest(int8_storage=int8_storage):
                tbe = self._masked_promote_tbe(0, int8_storage=int8_storage)
                in_hbm = torch.arange(16) * 7 + 3
                in_dram = torch.arange(16) * 7 + 5
                self._set_rows(tbe, in_hbm)
                self.assertEqual(self._promote_pending(tbe, in_hbm).numel(), 0)
                before = [int(v) for v in tbe.ssd_db.exclusive_hbm_stats()]
                self.assertEqual(before[0], in_hbm.numel())
                self._set_rows(tbe, in_dram)
                # found mask 2 for in_hbm: neither re-inserted nor retried.
                retry = self._promote_pending(tbe, torch.cat((in_hbm, in_dram)))
                after = [int(v) for v in tbe.ssd_db.exclusive_hbm_stats()]
                self.assertEqual(after[0], in_hbm.numel() + in_dram.numel())
                self.assertEqual(after[2], before[2])
                self.assertEqual(retry.numel(), 0)

    def test_masked_write_promote_retries_only_the_rows_past_the_cap(self) -> None:
        device = _cuda_device()
        tbe = self._masked_promote_tbe(4)
        keys = torch.arange(10) * 7 + 3
        self._set_rows(tbe, keys)
        pending: torch.Tensor | None = keys.to(device)
        in_hbm = []
        for left in (6, 2, 0):
            tbe._pending_direct_cache_fill_indices = pending
            pending = tbe._populate_direct_enrichment_cache_from_pending()
            torch.cuda.synchronize()
            tbe.ssd_db.exclusive_hbm_wait()
            assert pending is not None
            self.assertEqual(pending.numel(), left)
            in_hbm.append(int(tbe.ssd_db.exclusive_hbm_stats()[0]))
        # Each cadence promotes the next promote_max_rows rows.
        self.assertEqual(in_hbm, [4, 8, 10])

    def _check_packed_dram_exclusive(self, masked_write_promote: bool = False) -> None:
        device = _cuda_device()
        tbe = self._cu_tbe(
            load_without_opt=True,
            owner_cache=True,
            packed_storage=True,
            exclusive=True,
            masked_write_promote=masked_write_promote,
        )
        cache = tbe._direct_enrichment_cache
        assert cache is not None
        self.assertIs(type(cache), training._ExclusiveDirectMappedEnrichmentCache)
        self.assertEqual(tbe.ssd_db.get_int8_row_bytes(), 0)
        self.assertEqual(tbe.ssd_db.get_raw_row_bytes(), 16 + 64 + 16)
        # HBM slots hold the g8 bytes: 64 code bytes and 16 e4m3 scales.
        self.assertEqual(cache._packed_group_size, 8)
        self.assertEqual(tuple(cache.cache_weights.shape[1:]), (80,))

        def g8(rows: torch.Tensor) -> torch.Tensor:
            return torch.ops.fbgemm.GroupedInt4E4M3ToHalf(
                torch.ops.fbgemm.FloatOrHalfToGroupedInt4E4M3(rows.contiguous(), 8),
                8,
                128,
            )

        def read_raw(keys: torch.Tensor) -> torch.Tensor:
            """The g8 bytes of the raw checkpoint rows (after the MetaHeader)."""
            tbe.set_int8_checkpoint_rows(True)
            raw = tbe.split_embedding_weights()[0][0]
            tbe.set_int8_checkpoint_rows(False)
            assert isinstance(raw, PartiallyMaterializedTensor)
            return raw.wrapped.get_weights_by_ids(keys.cpu())[:, 16:].contiguous()

        def read_dram(keys: torch.Tensor) -> torch.Tensor:
            return torch.ops.fbgemm.GroupedInt4E4M3ToHalf(read_raw(keys), 8, 128)

        def write(
            keys: torch.Tensor, rows: torch.Tensor, landed: torch.Tensor
        ) -> torch.Tensor:
            written = tbe.enrichment_write_rows(
                keys.to(device),
                torch.tensor([0, keys.numel()], device=device),
                rows.to(device),
            )
            torch.cuda.synchronize()
            # The row write runs on the enrichment executor after the host
            # callback, which wait_util_filling_work_done does not track.
            deadline = time.monotonic() + 60
            while bool((read_dram(landed).abs().amax(1) == 0).any()):
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.1)
            tbe.ssd_db.exclusive_hbm_wait()
            return written

        n = 512
        keys = torch.arange(n) * 7 + 3
        generator = torch.Generator().manual_seed(73)
        original = (torch.randn(n, 128, generator=generator) * 0.3).half()
        self.assertEqual(write(keys, original, keys).numel(), n)
        stored = read_dram(keys)
        stored_raw = read_raw(keys)
        torch.testing.assert_close(stored, g8(original), rtol=0, atol=0)

        # Lookups promote rows into the HBM tier, which then holds the only
        # copy as the rows' g8 bytes: hits decode exactly as the DRAM rows did.
        for _ in range(3):
            out = tbe._direct_enrichment_lookup(keys.to(device))
            torch.testing.assert_close(out.cpu(), stored.float(), rtol=0, atol=0)
        torch.cuda.synchronize()
        tbe.ssd_db.exclusive_hbm_wait()
        in_hbm = int(tbe.ssd_db.exclusive_hbm_stats()[0])
        self.assertGreater(in_hbm, n // 2)
        self.assertGreater(cache.last_hit_counts()[0], n // 2)
        # A checkpoint saves the rows in HBM as their g8 bytes.
        torch.testing.assert_close(read_raw(keys), stored_raw, rtol=0, atol=0)
        hbm_rows = tbe._direct_enrichment_lookup(keys.to(device)).cpu().half()
        new_keys = torch.arange(64) * 7 + 5
        fresh = (torch.randn(64, 128, generator=generator) * 0.3).half()
        written = write(
            torch.cat((keys[:64], new_keys)),
            torch.cat((torch.full((64, 128), -7).half(), fresh)),
            new_keys,
        )
        self.assertEqual(written.numel(), 128)
        torch.testing.assert_close(
            tbe._direct_enrichment_lookup(keys.to(device)).cpu().half(),
            hbm_rows,
            rtol=0,
            atol=0,
        )
        self.assertEqual(int(tbe.ssd_db.exclusive_hbm_stats()[5]), 0)
        torch.testing.assert_close(read_dram(new_keys), g8(fresh), rtol=0, atol=0)

        # Demotion moves the g8 bytes back unchanged; nothing was re-quantized.
        cache.reset()
        self.assertEqual(int(tbe.ssd_db.exclusive_hbm_stats()[0]), 0)
        self.assertEqual(int(tbe.ssd_db.exclusive_hbm_stats()[6]), 0)
        torch.testing.assert_close(read_raw(keys), stored_raw, rtol=0, atol=0)

    def test_tbe_raw_checkpoint_of_packed_rows_and_int8_reload(self) -> None:
        n = 100
        ids = torch.arange(n)
        rows = torch.randn(n, 132).half()
        packed = self._cu_tbe(packed_storage=True)
        packed.ssd_db.set(ids, rows, torch.tensor([n]))
        self.assertTrue(packed.set_int8_checkpoint_rows(True))
        weights, saved_ids, _, _ = packed.split_embedding_weights()
        assert saved_ids is not None
        raw = weights[0]
        self.assertEqual(raw.dtype, torch.uint8)
        self.assertEqual(tuple(raw.shape), (n, 16 + 64 + 16 + 8))
        saved = raw.narrow(0, 0, n)
        packed.set_int8_checkpoint_rows(False)

        # A raw INT8 checkpoint of the same rows re-quantizes into g8 rows.
        int8 = self._cu_tbe()
        int8.ssd_db.set(ids, rows, torch.tensor([n]))
        int8.set_int8_checkpoint_rows(True)
        int8_weights, int8_ids, _, _ = int8.split_embedding_weights()
        assert int8_ids is not None
        int8_saved = int8_weights[0].narrow(0, 0, n)
        int8.set_int8_checkpoint_rows(False)
        int8_pmt = int8.split_embedding_weights()[0][0]
        assert isinstance(int8_pmt, PartiallyMaterializedTensor)
        int8_live = int8_pmt.wrapped.get_weights_by_ids(int8_ids[0])
        target = self._cu_tbe(packed_storage=True)
        target.local_weight_counts[0] = n
        target.global_id_per_rank[0] = int8_ids[0].view(-1, 1)
        target.set_int8_checkpoint_rows(
            True, checkpoint_row_bytes=int8_saved.size(1), source_format="int8"
        )
        pmt = target.split_embedding_weights()[0][0]
        assert isinstance(pmt, PartiallyMaterializedTensor)
        self.assertEqual(tuple(pmt.shape), (n, 160))
        pmt.wrapped.set_range(0, 0, n, int8_saved.clone())
        target.set_int8_checkpoint_rows(False)
        restored_pmt = target.split_embedding_weights()[0][0]
        assert isinstance(restored_pmt, PartiallyMaterializedTensor)
        restored = restored_pmt.wrapped.get_weights_by_ids(int8_ids[0])
        emb = restored[:, 8:136].contiguous()
        torch.testing.assert_close(
            torch.ops.fbgemm.GroupedInt4E4M3ToHalf(
                torch.ops.fbgemm.FloatOrHalfToGroupedInt4E4M3(emb, 8), 8, 128
            ),
            emb,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(restored[:, 136:], int8_live[:, 136:])
        torch.testing.assert_close(
            emb.float(), int8_live[:, 8:136].float(), rtol=0.2, atol=0.3
        )
        reloaded = self._cu_tbe(packed_storage=True)
        reloaded.local_weight_counts[0] = n
        reloaded.global_id_per_rank[0] = saved_ids[0].view(-1, 1)
        reloaded.set_int8_checkpoint_rows(True)
        reload_pmt = reloaded.split_embedding_weights()[0][0]
        assert isinstance(reload_pmt, PartiallyMaterializedTensor)
        reload_pmt.wrapped.set_range(0, 0, n, saved.clone())
        reloaded_pmt = reloaded.split_embedding_weights()[0][0]
        assert isinstance(reloaded_pmt, PartiallyMaterializedTensor)
        assert isinstance(raw, PartiallyMaterializedTensor)
        torch.testing.assert_close(
            reloaded_pmt.wrapped.get_weights_by_ids(saved_ids[0]),
            raw.wrapped.get_weights_by_ids(saved_ids[0]),
            rtol=0,
            atol=0,
        )

    def test_tbe_loads_int8_checkpoint_into_packed_table_without_optimizer_tail(
        self,
    ) -> None:
        n = 100
        ids = torch.arange(n)
        int8 = self._cu_tbe()
        int8.ssd_db.set(ids, torch.randn(n, 132).half(), torch.tensor([n]))
        int8.set_int8_checkpoint_rows(True)
        weights, int8_ids, _, _ = int8.split_embedding_weights()
        assert int8_ids is not None
        saved = weights[0].narrow(0, 0, n)
        self.assertEqual(saved.size(1), 160)
        int8.set_int8_checkpoint_rows(False)
        int8_pmt = int8.split_embedding_weights()[0][0]
        assert isinstance(int8_pmt, PartiallyMaterializedTensor)
        int8_live = int8_pmt.wrapped.get_weights_by_ids(int8_ids[0])

        target = self._cu_tbe(packed_storage=True, load_without_opt=True)
        self.assertEqual(target.ssd_db.get_raw_row_bytes(), 96)
        # 160 B is also a packed width (with a 32-column tail); only the INT8
        # reading has a tail shorter than the formats' 28-column gap.
        self.assertTrue(target.ssd_db.accepts_raw_row_bytes(160, True))
        self.assertFalse(target.ssd_db.accepts_raw_row_bytes(160, False))
        target.local_weight_counts[0] = n
        target.global_id_per_rank[0] = int8_ids[0].view(-1, 1)
        # The other raw format loads only when the caller names it.
        with self.assertRaisesRegex(ValueError, "source_format"):
            target.set_int8_checkpoint_rows(True, checkpoint_row_bytes=160)
        # A refused switch leaves the width rule in place.
        self.assertTrue(target.ssd_db.accepts_raw_row_bytes(160, True))
        self.assertTrue(
            target.set_int8_checkpoint_rows(
                True, checkpoint_row_bytes=160, source_format="int8"
            )
        )
        pmt = target.split_embedding_weights()[0][0]
        assert isinstance(pmt, PartiallyMaterializedTensor)
        pmt.wrapped.set_range(0, 0, n, saved.clone())
        target.set_int8_checkpoint_rows(False)
        restored_pmt = target.split_embedding_weights()[0][0]
        assert isinstance(restored_pmt, PartiallyMaterializedTensor)
        emb = restored_pmt.wrapped.get_weights_by_ids(int8_ids[0])[:, 8:136]
        emb = emb.contiguous()
        # Re-quantized from the INT8 decode, not misread as g8 codes.
        torch.testing.assert_close(
            torch.ops.fbgemm.GroupedInt4E4M3ToHalf(
                torch.ops.fbgemm.FloatOrHalfToGroupedInt4E4M3(emb, 8), 8, 128
            ),
            emb,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            emb.float(), int8_live[:, 8:136].float(), rtol=0.2, atol=0.3
        )

    def test_tbe_checkpoint_pmt_retains_raw_format_after_scope_exit(self) -> None:
        tbe = self._cu_tbe()
        n = 100
        ids = torch.arange(n)
        tbe.ssd_db.set(ids, torch.randn(n, 132).half(), torch.tensor([n]))
        live = tbe.split_embedding_weights()[0][0]
        self.assertIsInstance(live, PartiallyMaterializedTensor)
        self.assertEqual(live.dtype, torch.float16)
        self.assertEqual(tuple(live.shape), (n, 140))

        self.assertTrue(tbe.set_int8_checkpoint_rows(True))
        raw = tbe.split_embedding_weights()[0][0]
        self.assertEqual(raw.dtype, torch.uint8)
        self.assertEqual(tuple(raw.shape), (n, 160))
        saved = raw.narrow(0, 0, n)
        self.assertTrue(tbe.set_int8_checkpoint_rows(False))

        torch.testing.assert_close(raw.narrow(0, 0, n), saved, rtol=0, atol=0)
        published = tbe.split_embedding_weights()[0][0].narrow(0, 0, n)[:, 8:136]
        torch.testing.assert_close(
            torch.ops.quantized.embedding_bag_byte_prepack(published.contiguous()),
            saved[:, 16:152],
            rtol=0,
            atol=0,
        )

    def test_tbe_loads_int8_checkpoint_without_unused_optimizer_tail(self) -> None:
        source = self._cu_tbe()
        n = 100
        ids = torch.arange(n)
        source.ssd_db.set(ids, torch.randn(n, 132).half(), torch.tensor([n]))
        source.set_int8_checkpoint_rows(True)
        weights, saved_ids, _, _ = source.split_embedding_weights()
        assert saved_ids is not None
        saved = weights[0].narrow(0, 0, n)
        target = self._cu_tbe(load_without_opt=True)
        self.assertEqual(target.ssd_db.get_int8_row_bytes(), 152)
        target.local_weight_counts[0] = n
        target.global_id_per_rank[0] = saved_ids[0].view(-1, 1)
        target.set_int8_checkpoint_rows(True, checkpoint_row_bytes=saved.size(1))
        pmt = target.split_embedding_weights()[0][0]
        assert isinstance(pmt, PartiallyMaterializedTensor)
        self.assertEqual(tuple(pmt.shape), (n, 160))
        pmt.wrapped.set_range(0, 0, n, saved.clone())
        target.set_int8_checkpoint_rows(False)

        target.set_int8_checkpoint_rows(True)
        restored_pmt = target.split_embedding_weights()[0][0]
        assert isinstance(restored_pmt, PartiallyMaterializedTensor)
        restored = restored_pmt.wrapped.get_weights_by_ids(saved_ids[0])
        torch.testing.assert_close(restored, saved[:, :152], rtol=0, atol=0)
        target.set_int8_checkpoint_rows(False)

    def test_set_int8_checkpoint_rows_reports_whether_it_takes_effect(self) -> None:
        fp16 = self._cu_tbe(int8_storage=False)
        self.assertFalse(fp16.checkpoints_raw_rows())
        self.assertFalse(fp16.set_int8_checkpoint_rows(True))
        self.assertEqual(fp16.split_embedding_weights()[0][0].dtype, torch.float16)

        tbe = self._cu_tbe()
        tbe.ssd_db.set(
            torch.arange(10), torch.randn(10, 132).half(), torch.tensor([10])
        )
        tbe.backend_return_whole_row = False
        self.assertFalse(tbe.checkpoints_raw_rows())
        self.assertFalse(tbe.set_int8_checkpoint_rows(True))
        self.assertEqual(tbe.split_embedding_weights()[0][0].dtype, torch.float16)
        tbe.backend_return_whole_row = True
        self.assertTrue(tbe.checkpoints_raw_rows())
        # Wider rows drop an optimizer tail: only with load_ckpt_without_opt.
        with self.assertRaisesRegex(ValueError, "load_ckpt_without_opt"):
            tbe.set_int8_checkpoint_rows(True, checkpoint_row_bytes=168)
        self.assertTrue(tbe.set_int8_checkpoint_rows(True))
        raw = tbe.split_embedding_weights()[0][0]
        self.assertEqual((raw.dtype, tuple(raw.shape)), (torch.uint8, (10, 160)))
        self.assertTrue(tbe.set_int8_checkpoint_rows(False))
        self.assertEqual(tbe.split_embedding_weights()[0][0].dtype, torch.float16)

    def test_reuse_last_split_ids_skips_one_key_scan(self) -> None:
        tbe = self._cu_tbe()
        tbe.ssd_db.set(
            torch.arange(50), torch.randn(50, 132).half(), torch.tensor([50])
        )
        self.assertTrue(tbe.set_int8_checkpoint_rows(True))
        _, ids, _, _ = tbe.split_embedding_weights()
        assert ids is not None
        self.assertIsNotNone(tbe._last_split_ids)
        tbe.set_int8_checkpoint_rows(False)
        tbe.ssd_db.set(
            torch.tensor([60]), torch.randn(1, 132).half(), torch.tensor([1])
        )

        tbe.reuse_last_split_ids()
        weights, reused, _, _ = tbe.split_embedding_weights()
        assert reused is not None
        self.assertTrue(torch.equal(reused[0], ids[0]))
        self.assertEqual(weights[0].shape[0], 50)
        self.assertIsNone(tbe._last_split_ids)
        # One split only: the next one scans again and sees the new row.
        _, fresh, _, _ = tbe.split_embedding_weights()
        assert fresh is not None
        self.assertEqual(fresh[0].numel(), 51)
        self.assertIsNone(tbe._last_split_ids)

    def test_fp16_checkpoint_split_does_not_retain_ids(self) -> None:
        for int8_storage in (False, True):
            with self.subTest(int8_storage=int8_storage):
                tbe = self._cu_tbe(int8_storage=int8_storage)
                tbe.ssd_db.set(
                    torch.arange(10), torch.randn(10, 132).half(), torch.tensor([10])
                )
                _, ids, _, _ = tbe.split_embedding_weights()
                assert ids is not None
                self.assertEqual(ids[0].numel(), 10)
                self.assertIsNone(tbe._last_split_ids)

    def test_int8_dram_promotion_demotion_and_rewrites_have_zero_extra_loss(
        self,
    ) -> None:
        device = _cuda_device()
        dim, n = 128, 5000
        backend = _dram_backend(dim, n, int8_storage=True)
        ids = torch.arange(n)
        original = (torch.randn(n, dim) * 0.3).half()
        backend.set(ids, original, torch.tensor([n]))
        backend.wait_util_filling_work_done()
        expected = torch.empty_like(original)
        backend.get(ids, expected, torch.tensor([n]), 0)
        raw = torch.empty(n, dim + 8, dtype=torch.uint8)
        backend.get_int8_payloads(ids, raw, torch.tensor([n]))
        step = (original.float().amax(1) - original.float().amin(1)) / 255
        error = (expected.float() - original.float()).abs().amax(1)
        self.assertTrue(
            bool(
                (error <= step / 2 + original.float().abs().amax(1) / 2048 + 1e-7).all()
            )
        )
        cache = training._ExclusiveDirectMappedEnrichmentCache(
            embedding_dim=dim,
            total_hash_size=1 << 20,
            cache_dtype=torch.float16,
            device=device,
            cache_size_mb=1,
            backend=backend,
            int8_storage=True,
            promote_max_rows=2048,
            set_associative=True,
        )

        def read_backend_into(
            keys: torch.Tensor, rows: torch.Tensor, count: torch.Tensor
        ) -> None:
            backend.get_cuda(keys, rows, count)

        gen = torch.Generator().manual_seed(71)
        for _ in range(3):
            for _ in range(3):
                query = torch.randint(0, n, (8000,), generator=gen)
                out = cache.lookup(query.to(device), read_backend_into)
                torch.testing.assert_close(out.cpu(), expected[query], rtol=0, atol=0)
            torch.cuda.synchronize()
            backend.exclusive_hbm_wait()
            self.assertGreater(int(backend.exclusive_hbm_stats()[0]), 1000)
            held = cache.cache_state.flatten().cpu()
            occupied = held >= 0
            torch.testing.assert_close(
                cache.cache_weights.cpu()[occupied], raw[held[occupied]], rtol=0, atol=0
            )
            cache.reset()
            reread = torch.empty_like(raw)
            backend.get_int8_payloads(ids, reread, torch.tensor([n]))
            torch.testing.assert_close(reread, raw, rtol=0, atol=0)
        device_ids = ids.to(device)
        device_rows = expected.to(device)
        for start in range(0, n, 1250):
            cache.populate_from_write(
                device_ids[start : start + 1250], device_rows[start : start + 1250]
            )
        torch.cuda.synchronize()
        backend.exclusive_hbm_wait()
        torch.testing.assert_close(
            cache.lookup(ids.to(device), read_backend_into).cpu(),
            expected,
            rtol=0,
            atol=0,
        )

        rewritten = ids[::2].contiguous()
        fresh = torch.randn(rewritten.numel(), dim).half()
        backend.set(rewritten, fresh, torch.tensor([rewritten.numel()]))
        backend.wait_util_filling_work_done()
        backend.exclusive_hbm_wait()
        decoded = torch.empty_like(fresh)
        backend.get(rewritten, decoded, torch.tensor([rewritten.numel()]), 0)
        expected[rewritten] = decoded
        torch.testing.assert_close(
            cache.lookup(ids.to(device), read_backend_into).cpu(),
            expected,
            rtol=0,
            atol=0,
        )
        self.assertEqual(int(backend.exclusive_hbm_stats()[6]), 0)
        self.assertEqual(int(backend.exclusive_hbm_stats()[7]), 0)
        cache.reset()

    def test_insert_without_victims_claims_only_empty_slots(self) -> None:
        device = _cuda_device()
        dim, slots = 128, 4096
        cache_state = torch.full((slots, 1), -1, dtype=torch.int64, device=device)
        cache_weights = torch.zeros(slots, dim + 8, dtype=torch.uint8, device=device)
        last_access = torch.zeros(slots, dtype=torch.int32, device=device)
        occupied_key = 7
        _fill_set(cache_state, occupied_key)
        keys = torch.arange(1000, device=device)
        rows = torch.randn(1000, dim, device=device).half()
        rows[3].zero_()
        promoted = torch.full((1000,), -1, dtype=torch.int64, device=device)
        count = torch.zeros(1, dtype=torch.int32, device=device)

        torch.ops.fbgemm.kvzch_exclusive_cache_insert_int8(
            cache_state,
            cache_weights,
            last_access,
            keys,
            rows,
            None,
            promoted,
            count,
            1234,
            set_associative=True,
        )

        n = int(count.item())
        claimed = set(promoted[:n].tolist())
        self.assertNotIn(occupied_key, claimed)
        self.assertNotIn(3, claimed)
        self.assertEqual(_held_slot(cache_state.cpu(), occupied_key), -1)
        # Each claimed key sits in its set with its access time.
        host_state = cache_state.cpu()
        for key in claimed:
            slot = _held_slot(host_state, key)
            self.assertGreaterEqual(slot, 0)
            self.assertEqual(last_access[slot].item(), 1234)
        self.assertEqual(
            int((cache_state >= 0).sum().item()), n + training._OWNER_CACHE_WAYS
        )

        # Hits (addresses into the cache rows) stamp their slot; misses
        # (addresses into the inserted rows) do not.
        slot = _held_slot(host_state, next(iter(claimed)))
        hit = cache_weights.data_ptr() + slot * (dim + 8) | 1
        inserted = torch.zeros(4, dim + 8, dtype=torch.uint8, device=device)
        miss = inserted.data_ptr() + 2 * (dim + 8)
        torch.ops.fbgemm.kvzch_exclusive_cache_touch(
            torch.tensor([hit, miss], device=device),
            cache_weights,
            last_access,
            5678,
        )
        self.assertEqual(last_access[slot].item(), 5678)
        self.assertEqual(int((last_access == 5678).sum().item()), 1)

    def test_full_set_promotion_evicts_the_lru_row_back_to_dram(self) -> None:
        """A promotion into a full set evicts its least recently used row,
        which is a DRAM row again (with its bytes) before the next lookup; a
        row touched in the same second is not evicted."""
        device = _cuda_device()
        dim, ways = 128, training._OWNER_CACHE_WAYS
        for int8_storage in (False, True):
            with self.subTest(int8_storage=int8_storage):
                backend = _dram_backend(dim, 1 << 20, int8_storage=int8_storage)
                cache = training._ExclusiveDirectMappedEnrichmentCache(
                    embedding_dim=dim,
                    total_hash_size=1 << 20,
                    cache_dtype=torch.float16,
                    device=device,
                    cache_size_mb=1,
                    backend=backend,
                    int8_storage=int8_storage,
                    set_associative=True,
                )
                num_slots = cache.cache_state.size(0)
                base = _set_base(0, num_slots)
                keys = [k for k in range(100000) if _set_base(k, num_slots) == base][
                    : ways + 1
                ]
                ids = torch.tensor(keys)
                table = (torch.randn(ways + 1, dim) * 0.3).half()
                backend.set(ids, table, torch.tensor([ways + 1]))
                backend.wait_util_filling_work_done()
                stored = torch.empty(ways + 1, dim, dtype=torch.float16)
                backend.get(ids, stored, torch.tensor([ways + 1]), 0)

                read_backend_into = backend.get_cuda
                cache.lookup(ids[:ways].to(device), read_backend_into)
                torch.cuda.synchronize()
                backend.exclusive_hbm_wait()
                self.assertEqual(int(backend.exclusive_hbm_stats()[0]), ways)

                # Way 3 is the least recently used; way 5 was touched now.
                now = int(time.time())
                cache.last_access[base : base + ways] = now - 100
                cache.last_access[base + 3] = now - 200
                cache.last_access[base + 5] = now - 300
                victim = int(cache.cache_state[base + 3].item())
                touched = int(cache.cache_state[base + 5].item())
                cache.lookup(torch.tensor([touched], device=device), read_backend_into)
                cache.lookup(ids[ways:].to(device), read_backend_into)
                # The victim misses HBM right away and reads its own row.
                again = cache.lookup(
                    torch.tensor([victim], device=device), read_backend_into
                )
                self.assertEqual(cache.last_hit_counts(), (0, 1))
                torch.testing.assert_close(
                    again[0].cpu(), stored[keys.index(victim)], rtol=0, atol=0
                )
                torch.cuda.synchronize()
                backend.exclusive_hbm_wait()
                stats = backend.exclusive_hbm_stats()
                self.assertGreaterEqual(int(stats[9]), 1)
                self.assertEqual(int(cache.cache_state[base + 3].item()), keys[ways])
                self.assertEqual(int(cache.cache_state[base + 5].item()), touched)
                cache.reset()

    def test_lookup_moves_rows_to_hbm_and_reset_moves_them_back(self) -> None:
        device = _cuda_device()
        dim, num_rows = 128, 2048
        backend = _dram_backend(dim, num_rows)
        table = (torch.randn(num_rows, dim) * 0.3).half()
        ids = torch.arange(num_rows)
        backend.set(ids, table, torch.tensor([num_rows]))
        backend.wait_util_filling_work_done()
        cache = training._ExclusiveDirectMappedEnrichmentCache(
            embedding_dim=dim,
            total_hash_size=1 << 20,
            cache_dtype=torch.float16,
            device=device,
            cache_size_mb=4,
            backend=backend,
            set_associative=True,
        )

        def read_backend_into(
            keys_cpu: torch.Tensor, rows: torch.Tensor, count_cpu: torch.Tensor
        ) -> None:
            backend.get_cuda(keys_cpu, rows, count_cpu)

        indices = ids.to(device)
        first = cache.lookup(indices, read_backend_into)
        torch.cuda.synchronize()
        backend.exclusive_hbm_wait()
        in_hbm = int(backend.exclusive_hbm_stats()[0])
        self.assertGreater(in_hbm, num_rows * 0.8)
        # No write ran, so every claimed slot was promoted.
        self.assertEqual(int(backend.exclusive_hbm_stats()[2]), 0)
        self.assertEqual(int(backend.get_dram_kv_perf(1, 1)[22]), num_rows - in_hbm)
        torch.testing.assert_close(first.cpu(), table, rtol=0, atol=0)

        second = cache.lookup(indices, read_backend_into)
        hits, queries = cache.last_hit_counts()
        self.assertEqual(hits, in_hbm)
        self.assertEqual(queries, num_rows)
        # HBM rows are the DRAM rows' fp16 bytes.
        torch.testing.assert_close(second.cpu(), table, rtol=0, atol=0)
        self.assertEqual(int(backend.exclusive_hbm_stats()[6]), 0)

        # No lookup reached a row that lived only in HBM.
        self.assertEqual(int(backend.exclusive_hbm_stats()[7]), 0)

        # dper_lib create_ssd_rdb_checkpoint walks every module and treats one
        # with `_ssd_db`, `_lookups` or `_lookup` as a sharded container.
        for name in ("_ssd_db", "_lookups", "_lookup", "_emb_module", "_emb_modules"):
            self.assertFalse(hasattr(cache, name), name)

        cache.reset()
        self.assertEqual(int(backend.exclusive_hbm_stats()[0]), 0)
        self.assertEqual(int(backend.get_dram_kv_perf(1, 1)[22]), num_rows)
        third = cache.lookup(indices, read_backend_into)
        torch.testing.assert_close(third, second, rtol=0, atol=0)

    def test_lookups_return_each_ids_own_row_through_promotion_and_rewrites(
        self,
    ) -> None:
        """Every lookup returns the id's own row (exact from DRAM, within half
        an INT8 step from HBM), never zeros or another id's row: while
        promotions are in flight, after they land, with duplicate ids and slot
        collisions, after DRAM rewrites of HBM rows, and through the write-side
        fill."""
        device = _cuda_device()
        dim, num_rows = 128, 50000
        backend = _dram_backend(dim, num_rows)
        table = (torch.randn(num_rows, dim) * 0.3).half()
        ids = torch.arange(num_rows)
        backend.set(ids, table, torch.tensor([num_rows]))
        backend.wait_util_filling_work_done()
        # ~7k slots for 50k ids: most promotions collide.
        cache = training._ExclusiveDirectMappedEnrichmentCache(
            embedding_dim=dim,
            total_hash_size=1 << 20,
            cache_dtype=torch.float16,
            device=device,
            cache_size_mb=1,
            backend=backend,
            promote_max_rows=4096,
            set_associative=True,
        )

        def read_backend_into(
            keys_cpu: torch.Tensor, rows: torch.Tensor, count_cpu: torch.Tensor
        ) -> None:
            backend.get_cuda(keys_cpu, rows, count_cpu)

        def check(expected: torch.Tensor, indices: torch.Tensor) -> None:
            out = cache.lookup(indices.to(device), read_backend_into).cpu().float()
            want = expected[indices].float()
            step = (want.amax(1) - want.amin(1)) / 255
            err = (out - want).abs().amax(1)
            bad = (err > step / 2 + 1e-3).nonzero().flatten()
            self.assertEqual(
                bad.numel(),
                0,
                f"{bad.numel()} rows wrong, e.g. id {indices[bad[:5]].tolist()} "
                f"err {err[bad[:5]].tolist()}",
            )

        gen = torch.Generator().manual_seed(0)
        for _ in range(20):
            # Duplicates and random order; no wait between lookups, so rows are
            # read while their promotions are still queued.
            check(table, torch.randint(0, num_rows, (30000,), generator=gen))
        torch.cuda.synchronize()
        backend.exclusive_hbm_wait()
        # No promote_skipped check: a later lookup can evict a slot claimed by
        # an earlier one (LRU sets) before that claim's promotion runs.
        self.assertGreater(int(backend.exclusive_hbm_stats()[0]), 1000)
        check(table, ids)

        # Rewrite half of the rows, HBM rows included: lookups see the new rows.
        rewritten = ids[::2].contiguous()
        fresh = table.clone()
        fresh[rewritten] = (torch.randn(rewritten.numel(), dim) * 0.3).half()
        backend.set(rewritten, fresh[rewritten], torch.tensor([rewritten.numel()]))
        backend.wait_util_filling_work_done()
        backend.exclusive_hbm_wait()
        self.assertGreater(int(backend.exclusive_hbm_stats()[5]), 0)
        for _ in range(5):
            check(fresh, torch.randint(0, num_rows, (30000,), generator=gen))

        # The write-side fill promotes rows read back from DRAM.
        fill = torch.randint(0, num_rows, (20000,), generator=gen).unique()
        rows = fresh[fill].to(device)
        cache.populate_from_write(fill.to(device), rows)
        torch.cuda.synchronize()
        backend.exclusive_hbm_wait()
        check(fresh, ids)
        self.assertEqual(int(backend.exclusive_hbm_stats()[7]), 0)

    def test_full_set_inserts_race_checkpoint_fills_and_ttl_without_row_loss(
        self,
    ) -> None:
        device = _cuda_device()
        ids = torch.arange(256)
        dims = torch.arange(128)
        bits = ((ids.unsqueeze(1) >> (dims // 8)) & 1).bool()
        table = torch.where(bits, 1.75, 0.25).half()
        for fmt in ("fp16", "int8", "g8"):
            with (
                self.subTest(fmt=fmt),
                mock.patch.dict(
                    os.environ,
                    {
                        "KVZCH_EXCLUSIVE_HBM_BATCHED_FILLS": "1",
                        "KVZCH_EXCLUSIVE_HBM_CHUNK_ROWS": "16",
                        "KVZCH_EXCLUSIVE_HBM_TTL_MINS": "1",
                        "KVZCH_EXCLUSIVE_HBM_TTL_DEMOTE": "1",
                        "KVZCH_EXCLUSIVE_HBM_SWEEP_S": "0",
                    },
                ),
            ):
                backend = _dram_backend(
                    128,
                    10000,
                    int8_storage=fmt == "int8",
                    packed_storage=fmt == "g8",
                )
                backend.set(ids, table, torch.tensor([ids.numel()]))
                backend.wait_util_filling_work_done()
                expected = torch.empty_like(table)
                backend.get(ids, expected, torch.tensor([ids.numel()]), 0)
                cache = training._ExclusiveDirectMappedEnrichmentCache(
                    embedding_dim=128,
                    total_hash_size=16,
                    cache_dtype=torch.float16,
                    device=device,
                    cache_size_mb=1,
                    backend=backend,
                    int8_storage=fmt == "int8",
                    packed_group_size=8 if fmt == "g8" else 0,
                    set_associative=True,
                )
                cache.lookup(ids[:16].to(device), backend.get_cuda)
                torch.cuda.synchronize()
                backend.exclusive_hbm_wait()
                self.assertEqual(int(backend.exclusive_hbm_stats()[0]), 16)
                checkpoint_rows: _CheckpointRows = torch.classes.fbgemm.KVTensorWrapper(
                    [ids.numel(), 128], torch.float16, 0, None
                )
                checkpoint_rows.set_dram_db_wrapper(backend)
                started = threading.Event()

                def checkpoint_and_sweep(
                    target_view: _CheckpointRows,
                    target_backend: _DramBackend,
                    target_rows: torch.Tensor,
                    target_started: threading.Event,
                ) -> None:
                    target_started.set()
                    for _ in range(12):
                        out = target_view.narrow(0, 0, target_rows.size(0))
                        torch.testing.assert_close(out, target_rows, rtol=0, atol=0)
                        target_backend.exclusive_hbm_sweep(int(time.time()) + 600)

                with ThreadPoolExecutor(max_workers=1) as executor:
                    checkpoint = executor.submit(
                        checkpoint_and_sweep,
                        checkpoint_rows,
                        backend,
                        expected,
                        started,
                    )
                    self.assertTrue(started.wait(5))
                    for step in range(96):
                        begin = (step % 16) * 16
                        cache.last_access.fill_(1)
                        out = cache.lookup(
                            ids[begin : begin + 16].to(device), backend.get_cuda
                        )
                        torch.testing.assert_close(
                            out.cpu(), expected[begin : begin + 16], rtol=0, atol=0
                        )
                    checkpoint.result(timeout=60)
                torch.cuda.synchronize()
                backend.exclusive_hbm_wait()
                stats = backend.exclusive_hbm_stats()
                self.assertGreater(int(stats[9]), 0)
                self.assertEqual(
                    int(backend.get_dram_kv_perf(1, 1)[22]) + int(stats[0]),
                    ids.numel(),
                )
                cache.reset()
                after = torch.empty_like(expected)
                backend.get(ids, after, torch.tensor([ids.numel()]), 0)
                torch.testing.assert_close(after, expected, rtol=0, atol=0)

    @unittest.skipIf(
        os.environ.get("KVZCH_RAW_INSERT_BENCH") is None,
        "set KVZCH_RAW_INSERT_BENCH=1",
    )
    def test_benchmark_raw_insert_full_cache_host_mapped(self) -> None:
        device = _cuda_device()
        slots = 2000 * 1024 * 1024 // 144 // 16 * 16
        n = int(os.environ.get("KVZCH_RAW_INSERT_BENCH_ROWS", "5000000"))
        saved_tags = _full_owner_cache_tags(slots, device)
        expected_sets = torch.arange(slots, device=device) // 16
        self.assertTrue(
            torch.equal(
                training._owner_cache_slots(saved_tags.view(-1), slots // 16),
                expected_sets,
            )
        )
        indices = torch.arange(n, dtype=torch.int64, device=device) + slots + 37

        def mapped(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.ops.fbgemm.new_unified_tensor(
                torch.empty(1, dtype=dtype, device=device),
                shape,
                is_host_mapped=True,
            )

        for row_bytes in (256, 72):
            with self.subTest(row_bytes=row_bytes):
                state = saved_tags.clone()
                weights = torch.empty(
                    slots, row_bytes, dtype=torch.uint8, device=device
                )
                access = torch.empty(slots, dtype=torch.int32, device=device)
                rows = mapped((n, row_bytes), torch.uint8)
                torch.ops.fbgemm.uvm_to_cpu(rows).fill_(11)
                promoted = mapped((n,), torch.int64)
                promoted_count = mapped((1,), torch.int32)
                victim_keys = mapped((n,), torch.int64)
                victim_access = mapped((n,), torch.int32)
                victim_rows = mapped((n, row_bytes), torch.uint8)
                victim_count = mapped((1,), torch.int32)
                samples = []
                claims = victims = 0
                for rep in range(13):
                    state.copy_(saved_tags)
                    weights.fill_(3)
                    access.fill_(1)
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    torch.ops.fbgemm.kvzch_exclusive_cache_insert_raw(
                        state,
                        weights,
                        access,
                        indices,
                        rows,
                        None,
                        promoted,
                        promoted_count,
                        2,
                        victim_keys,
                        victim_access,
                        victim_rows,
                        victim_count,
                        set_associative=True,
                    )
                    end.record()
                    torch.cuda.synchronize()
                    claims = int(torch.ops.fbgemm.uvm_to_cpu(promoted_count)[0])
                    victims = int(torch.ops.fbgemm.uvm_to_cpu(victim_count)[0])
                    self.assertEqual(claims, victims)
                    self.assertGreater(claims, n * 0.9)
                    sample = min(victims, 4096)
                    self.assertTrue(
                        bool(
                            (
                                torch.ops.fbgemm.uvm_to_cpu(victim_rows)[:sample] == 3
                            ).all()
                        )
                    )
                    self.assertTrue(
                        bool(
                            (
                                torch.ops.fbgemm.uvm_to_cpu(victim_access)[:sample] == 1
                            ).all()
                        )
                    )
                    if rep >= 3:
                        samples.append(start.elapsed_time(end))
                print(
                    json.dumps(
                        {
                            "benchmark": "raw_insert_full_cache_host_mapped",
                            "gpu": torch.cuda.get_device_properties(device).name,
                            "row_bytes": row_bytes,
                            "slots": slots,
                            "rows": n,
                            "occupancy": 1.0,
                            "promoted": claims,
                            "victims": victims,
                            "median_ms": statistics.median(samples),
                            "samples_ms": samples,
                        }
                    )
                )
                del state, weights, access, rows, promoted, promoted_count
                del victim_keys, victim_access, victim_rows, victim_count

    @unittest.skipIf(
        os.environ.get("KVZCH_EXCLUSIVE_HBM_BENCH") is None,
        "set KVZCH_EXCLUSIVE_HBM_BENCH=1",
    )
    def test_benchmark_probe_touch_insert_at_ot_scale(self) -> None:
        """GPU cost per lookup of the exclusive cache at OT scale: 5M indices
        into a 12000 MB cache (~85M slots) that is ~70% full."""
        device = _cuda_device()
        dim = 128
        slot_bytes = dim + 8 + 8 + 4
        slots = 12000 * 1024 * 1024 // slot_bytes // 16 * 16
        cache_state = torch.full((slots, 1), -1, dtype=torch.int64, device=device)
        cache_weights = torch.zeros(slots, dim + 8, dtype=torch.uint8, device=device)
        last_access = torch.zeros(slots, dtype=torch.int32, device=device)
        filled = int(slots * 1.2)
        chunk = 1 << 22
        promoted = torch.empty(chunk, dtype=torch.int64, device=device)
        count = torch.zeros(1, dtype=torch.int32, device=device)
        rows = torch.randn(chunk, dim, device=device).half()
        for start in range(0, filled, chunk):
            keys = torch.arange(start, min(filled, start + chunk), device=device)
            torch.ops.fbgemm.kvzch_exclusive_cache_insert_int8(
                cache_state,
                cache_weights,
                last_access,
                keys,
                rows[: keys.numel()],
                None,
                promoted,
                count,
                1,
                set_associative=True,
            )
        occupancy = float((cache_state >= 0).float().mean().item())

        n = 5_000_000
        indices = torch.randint(0, 2 * filled, (n,), device=device)
        action_indices = torch.empty(n, dtype=torch.int64, device=device)
        actions_count = torch.zeros(1, dtype=torch.int32, device=device)
        inserted = torch.randn(n, dim, device=device).half()
        row_addresses = torch.empty(n, dtype=torch.int64, device=device)
        output = torch.empty(n, dim, dtype=torch.float16, device=device)
        promoted = torch.empty(n, dtype=torch.int64, device=device)
        cap = torch.full((1,), 262144, dtype=torch.int32, device=device)

        def timed(fn: Callable[[], None]) -> float:
            for _ in range(3):
                fn()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                fn()
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / 10

        probe_ms = timed(
            lambda: torch.ops.fbgemm.kvzch_direct_cache_lookup_int8(
                indices,
                cache_state,
                cache_weights,
                action_indices,
                actions_count,
                inserted,
                row_addresses,
                set_associative=True,
            )
        )
        hit_rate = 1 - int(actions_count.item()) / n
        gather_ms = timed(
            lambda: torch.ops.fbgemm.kvzch_direct_cache_gather_int8(
                output, row_addresses, torch.float16, 0
            )
        )
        touch_ms = timed(
            lambda: torch.ops.fbgemm.kvzch_exclusive_cache_touch(
                row_addresses, cache_weights, last_access, 2
            )
        )
        # Each insert starts from the same cache state, so every run claims
        # the same slots. In training the promoted keys and their count are
        # host-mapped; both placements are timed.
        saved_state = cache_state.clone()

        def timed_insert(
            promoted_keys: torch.Tensor, promoted_count: torch.Tensor
        ) -> tuple[float, int]:
            total = 0.0
            for i in range(13):
                cache_state.copy_(saved_state)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                torch.ops.fbgemm.kvzch_exclusive_cache_insert_int8(
                    cache_state,
                    cache_weights,
                    last_access,
                    action_indices,
                    inserted,
                    cap,
                    promoted_keys,
                    promoted_count,
                    3,
                    set_associative=True,
                )
                end.record()
                torch.cuda.synchronize()
                if i >= 3:
                    total += start.elapsed_time(end)
            return total / 10, int(promoted_count.item())

        insert_ms, claims = timed_insert(promoted, count)
        host_mapped_insert_ms, host_mapped_claims = timed_insert(
            torch.ops.fbgemm.new_unified_tensor(
                torch.zeros(1, dtype=torch.int64, device=device),
                (n,),
                is_host_mapped=True,
            ),
            torch.ops.fbgemm.new_unified_tensor(
                torch.zeros(1, dtype=torch.int32, device=device),
                (1,),
                is_host_mapped=True,
            ),
        )
        self.assertEqual(host_mapped_claims, claims)
        print(
            f"exclusive owner cache, {slots} slots ({occupancy:.0%} full), "
            f"{n} indices, hit rate {hit_rate:.0%}: probe {probe_ms:.3f} ms, "
            f"gather {gather_ms:.3f} ms, touch {touch_ms:.3f} ms, "
            f"insert (cap 262144, {claims} claims) {insert_ms:.3f} ms, "
            f"with host-mapped promoted keys and count {host_mapped_insert_ms:.3f} ms"
        )
