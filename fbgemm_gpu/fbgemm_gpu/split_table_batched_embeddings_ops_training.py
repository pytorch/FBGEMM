#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
# pyre-ignore-all-errors[56]

import contextlib
import enum
import functools
import logging
import math
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import accumulate
from math import log2
from typing import Any

import torch  # usort:skip
from torch import nn, Tensor  # usort:skip
from torch.autograd.profiler import record_function  # usort:skip

# @manual=//deeplearning/fbgemm/fbgemm_gpu/codegen:split_embedding_codegen_lookup_invokers
import fbgemm_gpu.split_embedding_codegen_lookup_invokers as invokers
import fbgemm_gpu.split_embedding_configs as split_embedding_configs
from fbgemm_gpu.config import FeatureGate, FeatureGateName
from fbgemm_gpu.split_embedding_configs import EmbOptimType as OptimType, SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import (
    BoundsCheckMode,
    CacheAlgorithm,
    CacheState,
    ComputeDevice,
    construct_cache_state,
    EmbeddingLocation,
    get_bounds_check_version_for_platform,
    MAX_PREFETCH_DEPTH,
    MultiPassPrefetchConfig,
    PoolingMode,
    RecordCacheMetrics,
    SplitState,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training_common import (
    check_allocated_vbe_output,
    generate_vbe_metadata,
    is_torchdynamo_compiling,
)
from fbgemm_gpu.tbe.config.optimizer_config import (  # @manual  # noqa: F401
    CounterBasedRegularizationDefinition,
    CounterWeightDecayMode,
    CowClipDefinition,
    DoesNotHavePrefix,
    EmainplaceModeDefinition,
    EnsembleModeDefinition,
    GlobalWeightDecayDefinition,
    GradSumDecay,
    LearningRateMode,
    StepMode,
    TailIdThreshold,
    UserEnabledConfigDefinition,
    WeightDecayMode,
)
from fbgemm_gpu.tbe.monitoring import (
    AsyncSeriesTimer,
    TBEInfo,
    TBEInputInfo,
    TBEInputMultiplexer,
    TBEInputMultiplexerConfig,
    TBEStatsReporter,
    TBEStatsReporterConfig,
)
from fbgemm_gpu.utils.loader import load_torch_module, load_torch_module_bc
from fbgemm_gpu.utils.writeback_util import (
    compute_writeback_indices_dispatch,
    writeback_gradient,
)


@torch.jit.ignore
def _legacy_package_nfp8_dtype(
    device: torch.device | int | None = None,
) -> torch.dtype:
    if torch.version.hip is not None:
        raise RuntimeError(
            "NFP8 on ROCm requires an fbgemm_gpu package with "
            "architecture-aware dtype support"
        )
    return torch.float8_e4m3fn


def _table_embedding_dtype(
    weights_precision: SparseType,
    device: torch.device | int,
) -> torch.dtype:
    return (
        getattr(
            split_embedding_configs,
            "nfp8_dtype",
            _legacy_package_nfp8_dtype,
        )(device)
        if weights_precision == SparseType.NFP8
        else weights_precision.as_dtype()
    )


try:
    load_torch_module(
        "//deeplearning/fbgemm/fbgemm_gpu/codegen:embedding_ops_training_gpu",
        "//deeplearning/fbgemm/fbgemm_gpu/codegen:embedding_ops_cuda_training",
        "//deeplearning/fbgemm/fbgemm_gpu/codegen:embedding_ops_hip_training",
    )
    load_torch_module_bc(
        "//deeplearning/fbgemm/fbgemm_gpu/codegen:embedding_ops_training_cpu",
        "//deeplearning/fbgemm/fbgemm_gpu/codegen:embedding_ops_cpu_training",
    )
except Exception:
    pass


# Default cache associativity. Overridden to 64 in each module's
# __init__ on AMD devices that have 64-lane waves.
DEFAULT_ASSOC = 32
INT8_EMB_ROW_DIM_OFFSET = 8


def _get_consumed_preallocated_keys(optimizer: OptimType) -> set[str]:
    """Return the preallocated_host_buffers keys the optimizer will consume.

    Buffers passed for any other key are rejected by
    SplitTableBatchedEmbeddingBagsCodegen.__init__. The mapping is derived
    from the buffer-allocation branches in __init__:
      - 'weights' is always consumed.
      - 'momentum1' is consumed by every optimizer except NONE and EXACT_SGD.
      - 'momentum2' is consumed only by ADAM, PARTIAL_ROWWISE_ADAM, LAMB,
        PARTIAL_ROWWISE_LAMB, and ENSEMBLE_ROWWISE_ADAGRAD.
    """
    names = {"weights"}
    if optimizer not in (OptimType.NONE, OptimType.EXACT_SGD):
        names.add("momentum1")
    if optimizer in (
        OptimType.ADAM,
        OptimType.PARTIAL_ROWWISE_ADAM,
        OptimType.LAMB,
        OptimType.PARTIAL_ROWWISE_LAMB,
        OptimType.ENSEMBLE_ROWWISE_ADAGRAD,
    ):
        names.add("momentum2")
    return names


# Keep in sync with fbgemm_gpu/include/fbgemm_gpu/split_embeddings_cache_cuda.cuh
class UVMCacheStatsIndex(enum.IntEnum):
    num_calls = 0
    num_requested_indices = 1
    num_unique_indices = 2
    num_unique_misses = 3
    num_conflict_unique_misses = 4
    num_conflict_misses = 5


@dataclass
class RESParams:
    res_server_port: int = 0  # the port of the res server
    res_store_shards: int = 1  # the number of shards to store the raw embeddings
    table_names: list[str] = field(default_factory=list)  # table names the TBE holds
    table_offsets: list[int] = field(
        default_factory=list
    )  # table offsets for the global rows the TBE holds
    table_sizes: list[int] = field(
        default_factory=list
    )  # table sizes for the global rows the TBE holds
    res_chunk_size: int = 500000  # max rows copied into one enqueued chunk
    res_num_consumers: int = 8  # threads draining the stream queue
    # parallel chunk-copy threads per stream() call on the UVM cache-hit lane
    res_num_uvm_hit_copy_threads: int = 4
    # parallel chunk-copy threads for the dedicated HBM drain path
    res_num_hbm_copy_threads: int = 4
    res_enabled_tables: list[str] = field(
        default_factory=list
    )  # table names that are enabled for RES (empty means all enabled)
    # Streams DEVICE-placed tables named in `res_enabled_tables`, which the
    # cache lane cannot reach. A TBE streaming at least one of them holds device
    # memory scaled to its whole row count, so it is opt-in.
    enable_hbm_streaming: bool = False
    # Drain period in iterations. Marks accumulate in between, and marking a
    # row again does nothing, so a row touched every iteration still ships once
    # per interval. That is what it is for: it stops a hot row flooding the
    # downstream, which has to absorb everything a drain sends.
    res_hbm_drain_interval: int = 1
    # Table name -> drain period overriding `res_hbm_drain_interval`. The map is
    # model-wide; names of tables not on this TBE's HBM lane are ignored.
    res_hbm_drain_interval_per_table: dict[str, int] = field(default_factory=dict)
    # Opt in to the per-drain token protocol.
    res_use_copy_done_token: bool = False


class PrefetchedInfo:
    """
    Container for prefetched cache information.

    This class is explicitly defined (not using @dataclass) to be compatible with
    TorchScript's inspect.getsource() requirements.
    """

    def __init__(
        self,
        linear_unique_indices: torch.Tensor,
        linear_unique_cache_indices: torch.Tensor,
        linear_unique_indices_length: torch.Tensor,
        hash_zch_identities: torch.Tensor | None,
        hash_zch_runtime_meta: torch.Tensor | None,
    ) -> None:
        self.linear_unique_indices = linear_unique_indices
        self.linear_unique_cache_indices = linear_unique_cache_indices
        self.linear_unique_indices_length = linear_unique_indices_length
        self.hash_zch_identities = hash_zch_identities
        self.hash_zch_runtime_meta = hash_zch_runtime_meta
        # Row ids from an HBM drain one or more iterations back, None when none
        # was pending. The drain assigns it after construction, so the
        # annotation is what keeps the attribute's type from narrowing to None.
        self.res_hbm_indices: torch.Tensor | None = None


def construct_split_state(
    embedding_specs: list[tuple[int, int, EmbeddingLocation, ComputeDevice]],
    rowwise: bool,
    cacheable: bool,
    precision: SparseType = SparseType.FP32,
    int8_emb_row_dim_offset: int = INT8_EMB_ROW_DIM_OFFSET,
    placement: EmbeddingLocation | None = None,
) -> SplitState:
    placements: list[EmbeddingLocation] = []
    offsets: list[int] = []
    dev_size: int = 0
    host_size: int = 0
    uvm_size: int = 0
    for num_embeddings, embedding_dim, location, _ in embedding_specs:
        assert (
            embedding_dim % 4 == 0
        ), f"embedding_dim must be a multiple of 4, but got {embedding_dim}"
        if precision == SparseType.INT8:
            embedding_dim += int8_emb_row_dim_offset
        state_size = num_embeddings * embedding_dim if not rowwise else num_embeddings
        location = placement if placement is not None else location
        if location == EmbeddingLocation.HOST:
            placements.append(EmbeddingLocation.HOST)
            offsets.append(host_size)
            host_size += state_size
        # If table is on device, then opimtizer is on device.
        # If table is managed, then if optimizer state is rowwise, optimizer is on device, otherwise optimizer is managed.
        elif location == EmbeddingLocation.DEVICE or rowwise:
            placements.append(EmbeddingLocation.DEVICE)
            offsets.append(dev_size)
            dev_size += state_size
        else:
            if cacheable and location == EmbeddingLocation.MANAGED_CACHING:
                placements.append(EmbeddingLocation.MANAGED_CACHING)
            else:
                placements.append(EmbeddingLocation.MANAGED)
            offsets.append(uvm_size)
            uvm_size += state_size
    assert len(placements) == len(offsets)
    return SplitState(
        dev_size=dev_size,
        host_size=host_size,
        uvm_size=uvm_size,
        placements=placements,
        offsets=offsets,
    )


def apply_split_helper(
    persistent_state_fn: Callable[[str, Tensor], None],
    set_attr_fn: Callable[[str, Tensor | list[int] | list[EmbeddingLocation]], None],
    current_device: torch.device,
    use_cpu: bool,
    feature_table_map: list[int],
    split: SplitState,
    prefix: str,
    dtype: type[torch.dtype],
    enforce_hbm: bool = False,
    make_dev_param: bool = False,
    dev_reshape: tuple[int, ...] | None = None,
    uvm_tensors_log: list[str] | None = None,
    uvm_host_mapped: bool = False,
    make_persistent: bool = False,
    preallocated_host_buffer: Tensor | None = None,
    dev_init_on_cpu: bool = False,
) -> None:
    # `dev_init_on_cpu` redirects only the `weights_dev` buffer; the offsets and
    # placements metadata below is dereferenced by the kernels and must stay on
    # `current_device`. See the `weight_init_on_cpu` docs on
    # SplitTableBatchedEmbeddingBagsCodegen for the caller's obligations.
    #
    # The `prefix` guard is belt-and-braces: this helper is shared with the
    # optimizer-state splits (momentum1, momentum2, prev_iter, row_counter), and
    # only the weights call site passes the flag today. Redirecting an optimizer
    # state would be silently wrong -- nothing moves it back.
    dev_device = (
        torch.device("cpu")
        if dev_init_on_cpu and prefix == "weights"
        else current_device
    )

    set_attr_fn(f"{prefix}_physical_placements", split.placements)
    set_attr_fn(f"{prefix}_physical_offsets", split.offsets)

    offsets = [split.offsets[t] for t in feature_table_map]
    placements = [split.placements[t] for t in feature_table_map]
    persistent_state_fn(
        f"{prefix}_offsets",
        torch.tensor(offsets, device=current_device, dtype=torch.int64),
    )
    persistent_state_fn(
        f"{prefix}_placements",
        torch.tensor(placements, device=current_device, dtype=torch.int32),
    )
    if split.dev_size > 0:
        dev_buffer = torch.zeros(
            split.dev_size,
            device=dev_device,
            # pyre-fixme[6]
            dtype=dtype,
        )
        dev_buffer = (
            dev_buffer.view(*dev_reshape) if dev_reshape is not None else dev_buffer
        )
    else:
        # Deliberately not `dev_device`: an empty buffer saves nothing, and leaving
        # it on the compute device keeps a UVM-only TBE usable without the caller
        # having to move anything.
        # pyre-fixme[6]
        dev_buffer = torch.empty(0, device=current_device, dtype=dtype)
    if make_dev_param:
        set_attr_fn(f"{prefix}_dev", nn.Parameter(dev_buffer))
    else:
        persistent_state_fn(f"{prefix}_dev", dev_buffer)
    if split.host_size > 0:
        if preallocated_host_buffer is not None:
            assert preallocated_host_buffer.numel() == split.host_size, (
                f"preallocated_host_buffer size mismatch for '{prefix}_host': "
                f"expected {split.host_size}, got {preallocated_host_buffer.numel()}"
            )
            assert (
                preallocated_host_buffer.is_contiguous()
            ), f"preallocated_host_buffer for '{prefix}_host' must be contiguous"
            assert preallocated_host_buffer.dim() == 1, (
                f"preallocated_host_buffer for '{prefix}_host' must be 1D, "
                f"got {preallocated_host_buffer.dim()}D with shape {preallocated_host_buffer.shape}"
            )
            assert preallocated_host_buffer.dtype == dtype, (
                f"preallocated_host_buffer dtype mismatch for '{prefix}_host': "
                f"expected {dtype}, got {preallocated_host_buffer.dtype}"
            )
            assert preallocated_host_buffer.device == current_device, (
                f"preallocated_host_buffer device mismatch for '{prefix}_host': "
                f"expected {current_device}, got {preallocated_host_buffer.device}"
            )
            host_buffer = preallocated_host_buffer
        else:
            host_buffer = torch.zeros(
                split.host_size,
                device=current_device,
                # pyre-fixme[6]: Expected `type[torch._dtype] | None` for
                #  3rd param but got `type[type[torch._dtype]]`.
                dtype=dtype,
            )
        if dtype == torch.uint8:
            persistent_state_fn(f"{prefix}_host", host_buffer)
        # For fused TBE on MTIA, always set tensor in persistent states and not nn.Parameter
        # This only applies to Split TBE and not QR TBE
        elif make_persistent:
            assert not make_dev_param, "MTIA does not support OptimizerType.NONE."
            persistent_state_fn(
                f"{prefix}_host",
                host_buffer,
            )
        else:
            set_attr_fn(
                f"{prefix}_host",
                nn.Parameter(host_buffer),
            )
        if uvm_tensors_log is not None:
            uvm_tensors_log.append(f"{prefix}_host")
    else:
        persistent_state_fn(
            f"{prefix}_host",
            # pyre-fixme[6]: For 3rd param expected `dtype` but got `type[dtype]`.
            torch.empty(0, device=current_device, dtype=dtype),
        )
    if split.uvm_size > 0:
        assert not use_cpu
        if enforce_hbm:
            logging.info("Enforce hbm for the cache location")
            persistent_state_fn(
                f"{prefix}_uvm",
                torch.zeros(
                    split.uvm_size,
                    device=current_device,
                    # pyre-fixme[6]: Expected `type[torch._dtype] | None` for
                    #  3rd param but got `type[type[torch._dtype]]`.
                    dtype=dtype,
                ),
            )
        else:
            persistent_state_fn(
                f"{prefix}_uvm",
                torch.zeros(
                    split.uvm_size,
                    device=current_device,
                    out=torch.ops.fbgemm.new_unified_tensor(
                        # pyre-fixme[6]: Expected `type[torch._dtype] | None`
                        #  for 3rd param but got `type[type[torch._dtype]]`.
                        torch.zeros(1, device=current_device, dtype=dtype),
                        [split.uvm_size],
                        is_host_mapped=uvm_host_mapped,
                    ),
                ),
            )
            if uvm_tensors_log is not None:
                uvm_tensors_log.append(f"{prefix}_uvm")
    else:
        persistent_state_fn(
            f"{prefix}_uvm",
            # pyre-fixme[6]: For 3rd param expected `dtype` but got `type[dtype]`.
            torch.empty(0, device=current_device, dtype=dtype),
        )


def get_available_compute_device() -> ComputeDevice:
    if torch.cuda.is_available():
        return ComputeDevice.CUDA
    elif torch.mtia.is_available():
        return ComputeDevice.MTIA
    elif torch.xpu.is_available():
        return ComputeDevice.XPU
    else:
        return ComputeDevice.CPU


def _next_copy_done_token(prev: int) -> int:
    """Next value to write into a copy_done flag, for the poller to wait on.

    Never 0: that is the resting value of an untouched flag, so a lane
    producing it would leave every poll already satisfied. Wraps well below the
    int32 the flag holds.
    """
    return (prev % 2_000_000_000) + 1


def res_bitmap_compact(selected: Tensor) -> tuple[Tensor, Tensor]:
    """Turn the boolean mask `selected` into the ascending positions where it
    is True.

    Returns `(rows, count)`. `count` is a 0-dim int64 device tensor; the
    entries of `rows` past it are uninitialised. Nothing here reads the device,
    which is the point -- `nonzero()` and friends must size their output before
    they can allocate.
    """
    n = selected.numel()
    device = selected.device
    # The + 1 is a junk slot, used below.
    rows = torch.empty(n + 1, dtype=torch.long, device=device)
    # Traced for selected = [F, T, F, T, T], so n = 5:
    #
    # produces each True's destination index; a False repeats the one before it
    pos = torch.cumsum(selected, 0, dtype=torch.long).sub_(1)  # [-1, 0, 0, 1, 2]
    # every False redirected to the junk slot at index n
    pos.masked_fill_(selected.logical_not(), n)  # [5, 0, 5, 1, 2]
    # scatter PUSHES a value into a slot: rows[pos[i]] = src[i]. `pos` is the
    # slot, and src is `arange` = [0, 1, 2, 3, 4], the positions themselves:
    # 1 -> rows[0], 3 -> rows[1], 4 -> rows[2], and both Falses onto rows[5].
    rows.scatter_(0, pos, torch.arange(n, device=device))  # rows = [1, 3, 4, _, _, _]
    return rows, selected.sum()  # 3


# pyre-fixme[13]: Attribute `uvm_cache_stats` is never initialized.
# pyre-fixme[13]: Attribute `local_uvm_cache_stats` is never initialized.
class _NoneDeferredCountState:
    """Deferred unique-row count state of an ``OptimType.NONE`` TBE."""

    def __init__(self) -> None:
        self.enabled: bool = False
        # Pinned host slots for deferred counts. A slot goes back to this list
        # only after its count has been read, so a lookup never reuses a slot
        # whose count is still pending.
        self.free_count_slots: list[Tensor] = []
        # (pinned count, its CUDA event, allocated rows); Any keeps TorchScript
        # from resolving torch.cuda.Event.
        self.ready_counts: list[tuple[Tensor, Any, int]] = []
        self.trimmed_rows: int = 0


class SplitTableBatchedEmbeddingBagsCodegen(nn.Module):
    """
    Table Batched Embedding (TBE) operator.  Looks up one or more embedding
    tables. The module is application for training. The backward operator is
    fused with optimizer. Thus, the embedding tables are updated during
    backward.

    Args:
        embedding_specs (list[tuple[int, int, EmbeddingLocation, ComputeDevice]]):
            A list of embedding specifications. Each spec describes a
            specification of a physical embedding table. Each one is a tuple of
            number of embedding rows, embedding dimension (must be a multiple of
            4), table placement (`EmbeddingLocation`), and compute device
            (`ComputeDevice`).

            Available `EmbeddingLocation` options are

            (1) `DEVICE` = placing an embedding table in the GPU global memory
                (HBM)

            (2) `MANAGED` = placing an embedding in the unified virtual memory
                (accessible from both GPU and CPU)

            (3) `MANAGED_CACHING` = placing an embedding table in the unified
                virtual memory and using the GPU global memory (HBM) as a cache

            (4) `HOST` = placing an embedding table in the CPU memory (DRAM)

            (5) `MTIA` = placing an embedding table in the MTIA memory

            Available `ComputeDevice` options are

            (1) `CPU` = performing table lookup on CPU

            (2) `CUDA` = performing table lookup on GPU

            (3) `MTIA` = performing table lookup on MTIA

            (4) `XPU` = performing table lookup on an Intel GPU,
                        using kernels supplied by an out-of-tree plugin
                        (fbgemm-xpu in intel/torchlib-xpu). Supported
                        configurations depend on the plugin and FBGEMM's
                        frontend restrictions.

        feature_table_map (list[int] | None):
            An optional list that
            specifies feature-table mapping. feature_table_map[i] indicates the
            physical embedding table that feature i maps to.

            Defaults to ``None``.

        cache_algorithm (CacheAlgorithm):
            The cache
            algorithm (used when `EmbeddingLocation` is set to
            `MANAGED_CACHING`).  Options are

            (1) `LRU` = least recently used

            (2) `LFU` = least frequently used

            Defaults to ``CacheAlgorithm.LRU``.

        cache_load_factor (float):
            A factor used for determining the
            cache capacity when `EmbeddingLocation.MANAGED_CACHING` is used.
            The cache capacity is `cache_load_factor` * the total number of
            rows in all embedding tables

            Defaults to ``0.2``.

        cache_sets (int):
            The number of cache sets (used when
            `EmbeddingLocation` is set to `MANAGED_CACHING`)

            Defaults to ``0``.

        cache_reserved_memory (float):
            The amount of memory reserved in
            HBM for non-cache purpose (used when `EmbeddingLocation` is set to
            `MANAGED_CACHING`).

            Defaults to ``0.0``.

        cache_precision (SparseType):
            The data type of the
            cache (used when `EmbeddingLocation` is set to `MANAGED_CACHING`).
            Options are `SparseType.FP32` and `SparseType.FP16`

            Defaults to ``SparseType.FP32``.

        weights_precision (SparseType):
            The data type of
            embedding tables (also known as weights). Options are
            `SparseType.FP32` and `SparseType.FP16`

            Defaults to ``SparseType.FP32``.

        output_dtype (SparseType):
            The data type of an output
            tensor. Options are `SparseType.FP32` and `SparseType.FP16`

            Defaults to ``SparseType.FP32``.

        enforce_hbm (bool):
            If True, place all weights/momentums in HBM
            when using `EmbeddingLocation.MANAGED_CACHING`

            Defaults to ``False``.

        optimizer (OptimType):
            An optimizer to use for
            embedding table update in the backward pass.  Available `OptimType`
            options are

            (1) `ADAM` = Adam

            (2) `EXACT_ADAGRAD` = Adagrad

            (3) `EXACT_ROWWISE_ADAGRAD` = Rowwise-Aadagrad

            (4) `EXACT_SGD` = SGD

            (5) `LAMB` = Lamb

            (6) `LARS_SGD` = LARS-SGD

            (7) `PARTIAL_ROWWISE_ADAM` = Partial rowwise-Adam

            (8) `PARTIAL_ROWWISE_LAMB` = Partial rowwise-Lamb

            (9) `ENSEMBLE_ROWWISE_ADAGRAD` = Ensemble rowwise-Adagrad

            (10) `EMAINPLACE_ROWWISE_ADAGRAD` = Ema inplace rowwise-Adagrad

            (11) `NONE` = Not applying an optimizer update in the backward pass
                and outputting a sparse weight gradient

            Defaults to ``OptimType.EXACT_SGD``.

        record_cache_metrics (RecordCacheMetrics | None):
            Record
            a number of hits, a number of requests, etc if
            `RecordCacheMetrics.record_cache_miss_counter` is True and record
            the similar metrics table-wise if
            `RecordCacheMetrics.record_tablewise_cache_miss is True`

            Defaults to ``None``.

        gather_uvm_cache_stats (bool | None):
            If True, collect the
            cache statistics when `EmbeddingLocation` is set to
            `MANAGED_CACHING`

            Defaults to ``False``.

        stochastic_rounding (bool):
            If True, apply stochastic rounding
            for weight type that is not `SparseType.FP32`

            Defaults to ``True``.

        gradient_clipping (bool):
            If True, apply gradient clipping

            Defaults to ``False``.

        max_gradient (float):
            The value for gradient clipping

            Defaults to ``1.0``.

        max_norm (float):
            The max norm value

            Defaults to ``0.0``.

        learning_rate (float):
            The learning rate

            Defaults to ``0.01``.

        eps (float):
            The epsilon value used by Adagrad, LAMB, and
            Adam. Note that default is different from torch.nn.optim.Adagrad
            default of 1e-10

            Defaults to ``1.0e-8``.

        momentum (float):
            Momentum used by LARS-SGD

            Defaults to ``0.9``.

        weight_decay (float):
            Weight decay used by LARS-SGD, LAMB, ADAM,
            and rowwise-Adagrad.

            (1) EXACT_ADAGRAD, SGD, EXACT_SGD do not support weight decay

            (2) LAMB, ADAM, PARTIAL_ROWWISE_ADAM, PARTIAL_ROWWISE_LAMB, LARS_SGD
                support decoupled weight decay

            (3) EXACT_ROWWISE_ADAGRAD support both L2 and decoupled weight decay
                (via weight_decay_mode)

            Defaults to ``0.0``.

        weight_decay_mode (WeightDecayMode):
            Weight decay
            mode. Options are `WeightDecayMode.NONE`, `WeightDecayMode.L2`,
            and `WeightDecayMode.DECOUPLE`

            Defaults to ``WeightDecayMode.NONE``.

        eta (float):
            The eta value used by LARS-SGD

            Defaults to ``0.001``.

        beta1 (float):
            The beta1 value used by LAMB and ADAM

            Defaults to ``0.9``.

        beta2 (float):
            The beta2 value used by LAMB and ADAM

            Defaults to ``0.999``.

        ensemble_mode (EnsembleModeDefinition | None):
            Used by Ensemble Rowwise Adagrad

            Defaults to ``None``.

        emainplace_mode (EmainplaceModeDefinition | None):
            Used by EMA in-place Rowwise Adagrad

            Defaults to ``None``.

        counter_based_regularization (CounterBasedRegularizationDefinition | None):
            Used by Rowwise Adagrad

            Defaults to ``None``.

        cowclip_regularization (CowClipDefinition | None):
            Used by
            Rowwise Adagrad

            Defaults to ``None``.

        pooling_mode (PoolingMode):
            Pooling mode. Available
            `PoolingMode` options are

            (1) `SUM` = Sum pooling

            (2) `MEAN` = Mean pooling

            (3) `NONE` = No pooling (sequence embedding)

            Defaults to ``PoolingMode.SUM``.

        device (str | int | torch.device | None):
            The current
            device to place tensors on

            Defaults to ``None``.

        bounds_check_mode (BoundsCheckMode):
            Input
            checking mode. Available `BoundsCheckMode` options are

            (1) `NONE` = skip bounds check

            (2) `FATAL` = throw an error when encountering an invalid
                index/offset

            (3) `WARNING` = print a warning message when encountering an
                invalid index/offset and fix it (setting an invalid index to
                zero and adjusting an invalid offset to be within the bound)

            (4) `IGNORE` = silently fix an invalid index/offset (setting an
                invalid index to zero and adjusting an invalid offset to be
                within the bound)

            `WARNING_ALLOW_TRAILING_INDICES` is inference-only and is not
            supported by this training module.

            Defaults to ``BoundsCheckMode.WARNING``.

        uvm_non_rowwise_momentum (bool):
            If True, place non-rowwise
            momentum on the unified virtual memory

            Defaults to ``False``.

        use_experimental_tbe (bool):
            If True, use an optimized TBE
            implementation (TBE v2). Note that this is supported only on NVIDIA
            GPUs.

            Defaults to ``False``.

        prefetch_pipeline (bool):
            If True, enable cache prefetch
            pipeline when using `EmbeddingLocation.MANAGED_CACHING`. Currently
            only supports the LRU cache policy. If a separate stream is used
            for prefetch, the optional `forward_stream` arg of prefetch
            function must be set.

            Defaults to ``False``.

        stats_reporter_config (TBEStatsReporterConfig | None):
            A config for TBE stats reporter

            Defaults to ``None``.

        table_names (list[str] | None):
            A list of embedding table
            names in this TBE

            Defaults to ``None``.

        optimizer_state_dtypes (dict[str, SparseType] | None):
            A
            optimizer state data types dict. Keys are the optimizer state names
            and values are their corresponding types

            Defaults to ``None``.

        multipass_prefetch_config (MultiPassPrefetchConfig | None):
            A config for multipass cache prefetching (when
            `EmbeddingLocation.MANAGED_CACHING` is used)

            Defaults to ``None``.

        global_weight_decay (GlobalWeightDecayDefinition | None):
            A config for global weight decay

            Defaults to ``None``.

        uvm_host_mapped (bool):
            If True, allocate every UVM tensor
            using `malloc` + `cudaHostRegister`. Otherwise use
            `cudaMallocManaged`

            Defaults to ``False``.

        extra_optimizer_config (UserEnabledConfigDefinition | None):
            An extra config to enable certain modes for optimizer. These modes
            are not enabled by default.

            - `use_rowwise_bias_correction` is used in Adam to enable rowwise
                bias correction computation

            Defaults to ``None``.

        embedding_table_index_type (torch.dtype):
            The data type of
            the embedding table index tensor. Options are `torch.int32` and
            `torch.int64`

            Defaults to ``torch.int64``.

        embedding_table_offset_type (torch.dtype):
            The data type of
            the embedding table offset tensor. Options are `torch.int32` and
            `torch.int64`

            Defaults to ``torch.int64``.

        embedding_shard_info (list[tuple[int, int, int, int]] | None):
            the
            information about shard position and pre-sharded table size. If not set,
            the table is not sharded.
            (preshard_table_height, preshard_table_dim, height_offset, dim_offset)

            Defaults to ``None``.

        enable_raw_embedding_streaming (bool):
            Whether to enable raw
            embedding streaming (RES) for streaming embedding table data.

            Defaults to ``False``.

        res_params (RESParams | None):
            Parameters for raw embedding
            streaming. If not provided and `enable_raw_embedding_streaming` is
            True, defaults to RESParams().

            Defaults to ``None``.

        is_qr_tbe (bool):
            Whether this is a QRSplitTableBatchedEmbeddingBagsCodegen.

            Defaults to ``False``.

        weight_init_on_cpu (bool):
            If True, allocate the `weights_dev`
            buffer on CPU instead of the compute device. Everything else --
            optimizer state, the `weights_uvm` / `weights_host` buffers, and all
            offsets/placements metadata -- is unaffected and stays on the compute
            device.

            This is an opt-in escape hatch for workflows that must avoid a
            transient HBM peak, e.g. checkpoint eval that loads FP32 weights and
            then quantizes them.

            The TBE never relocates the buffer on its own: whoever passes this
            flag owns moving `weights_dev` to the compute device, and must do so
            before the first forward or backward. Until then the module is not
            usable. A forward that skips the move fails fast rather than
            silently producing garbage::

                RuntimeError: weights[0] must be a GPU or MTIA tensor;
                it is currently on device CPU

            That comes from `TENSOR_ON_GPU_OR_MTIA(weights[0])` in
            `codegen/training/pt2/embedding_split_host_pt2_autograd_template.cpp`,
            which runs in the host wrapper before any kernel launch.
            `weights[0]` is `weights_dev` -- the one buffer this flag
            redirects.

            For the motivating checkpoint-eval flow, that means:

            1. construct with `weight_init_on_cpu=True`, so the full precision
               weights are allocated on the host;
            2. load the checkpoint into them while they are still there;
            3. move them to the compute device. `module.to(device)` suffices when
               the weights stay at the same precision. When they are also being
               quantized, fold the cast and the move into a single step so the
               full precision copy never lands in HBM -- which is the whole point
               of initializing on CPU. In the TorchRec stack that step is
               `EmbeddingQuantizationUtils.quantize_embedding_modules(...,
               target_device=<compute device>)`.

            Defaults to ``False``.
    """

    embedding_specs: list[tuple[int, int, EmbeddingLocation, ComputeDevice]]
    optimizer_args: invokers.lookup_args.OptimizerArgs
    lxu_cache_locations_list: list[Tensor]
    # (lxu_cache_locations, uvm_cache_stats snapshot) per prefetched batch
    prefetched_uvm_cache_stats_list: list[tuple[Tensor, Tensor]]
    lxu_cache_locations_empty: Tensor
    timesteps_prefetched: list[int]
    prefetched_info_list: list[PrefetchedInfo]
    record_cache_metrics: RecordCacheMetrics
    # pyre-fixme[13]: Attribute `uvm_cache_stats` is never initialized.
    uvm_cache_stats: torch.Tensor
    # pyre-fixme[13]: Attribute `local_uvm_cache_stats` is never initialized.
    local_uvm_cache_stats: torch.Tensor
    uuid: str
    # pyre-fixme[13]: Attribute `last_uvm_cache_print_state` is never initialized.
    last_uvm_cache_print_state: torch.Tensor
    _vbe_B_offsets: torch.Tensor | None
    _res_compacted_rows: torch.Tensor | None
    _res_hbm_indices_buf: torch.Tensor | None
    _res_hbm_weights_buf: torch.Tensor | None
    _res_hbm_identities_buf: torch.Tensor | None
    _res_hbm_row_identities: torch.Tensor | None
    _res_hbm_runtime_meta_buf: torch.Tensor | None
    _res_hbm_row_runtime_meta: torch.Tensor | None
    _vbe_max_B: int

    def __init__(  # noqa C901
        self,
        embedding_specs: list[
            tuple[int, int, EmbeddingLocation, ComputeDevice]
        ],  # tuple of (rows, dims, placements, compute_devices)
        feature_table_map: list[int] | None = None,  # [T]
        cache_algorithm: CacheAlgorithm = CacheAlgorithm.LRU,
        cache_load_factor: float = 0.2,
        cache_sets: int = 0,
        cache_reserved_memory: float = 0.0,
        cache_precision: SparseType | None = None,
        weights_precision: SparseType = SparseType.FP32,
        output_dtype: SparseType = SparseType.FP32,
        enforce_hbm: bool = False,
        optimizer: OptimType = OptimType.EXACT_SGD,
        record_cache_metrics: RecordCacheMetrics | None = None,
        gather_uvm_cache_stats: bool | None = False,
        # General Optimizer args
        stochastic_rounding: bool = True,
        gradient_clipping: bool = False,
        max_gradient: float = 1.0,
        max_norm: float = 0.0,
        learning_rate: float = 0.01,
        eps: float = 1.0e-8,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        weight_decay_mode: WeightDecayMode = WeightDecayMode.NONE,
        # ROWWISE_RMSPROP_AR knobs (ignored by other optimizers).
        # `ar_alpha` (not `alpha`) avoids colliding with dper3's alpha=lr convention.
        ar_alpha: float = 0.0,  # paper's adaptive coefficient
        ema_beta: float = 0.99,  # EMA decay for momentum1 (g²)
        min_shrinkage: float = 0.1,  # floor on decay multiplier; 0.0 = full soft-reset
        eta: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        ensemble_mode: EnsembleModeDefinition | None = None,
        emainplace_mode: EmainplaceModeDefinition | None = None,
        counter_based_regularization: None | (
            CounterBasedRegularizationDefinition
        ) = None,
        cowclip_regularization: CowClipDefinition | None = None,
        pooling_mode: PoolingMode = PoolingMode.SUM,
        device: str | int | torch.device | None = None,
        bounds_check_mode: BoundsCheckMode = BoundsCheckMode.WARNING,
        uvm_non_rowwise_momentum: bool = False,
        use_experimental_tbe: bool = False,
        prefetch_pipeline: bool = False,
        stats_reporter_config: TBEStatsReporterConfig | None = None,
        table_names: list[str] | None = None,
        optimizer_state_dtypes: dict[str, SparseType] | None = None,
        multipass_prefetch_config: MultiPassPrefetchConfig | None = None,
        global_weight_decay: GlobalWeightDecayDefinition | None = None,
        uvm_host_mapped: bool = False,
        extra_optimizer_config: UserEnabledConfigDefinition | None = None,
        tbe_input_multiplexer_config: TBEInputMultiplexerConfig | None = None,
        embedding_table_index_type: torch.dtype = torch.int64,
        embedding_table_offset_type: torch.dtype = torch.int64,
        embedding_shard_info: list[tuple[int, int, int, int]] | None = None,
        enable_raw_embedding_streaming: bool = False,
        res_params: RESParams | None = None,
        is_qr_tbe: bool = False,
        preallocated_host_buffers: dict[str, torch.Tensor] | None = None,
        weight_init_on_cpu: bool = False,
    ) -> None:
        super().__init__()
        self.uuid = str(uuid.uuid4())
        self.log("SplitTableBatchedEmbeddingBagsCodegen API: V2")
        self.log(f"SplitTableBatchedEmbeddingBagsCodegen Arguments: {locals()}")
        self._preallocated_host_buffers = preallocated_host_buffers
        if preallocated_host_buffers is not None:
            consumed = _get_consumed_preallocated_keys(optimizer)
            provided = set(preallocated_host_buffers.keys())
            unconsumed = provided - consumed
            assert not unconsumed, (
                f"preallocated_host_buffers contains keys not consumed by "
                f"optimizer={optimizer}: {unconsumed}. Consumed keys for this "
                f"optimizer are: {consumed}"
            )
        self.log(
            f"Feature Gates: {[(feature.name, feature.is_enabled()) for feature in FeatureGateName]}"
        )

        self.table_names: list[str] | None = table_names
        self.logging_table_name: str = self.get_table_name_for_logging(table_names)
        self.enable_raw_embedding_streaming: bool = enable_raw_embedding_streaming
        # Precomputed: `_prefetch` is not `@torch.jit.ignore`, and TorchScript
        # cannot resolve `res_params` there, so we read it here instead.
        # Every HBM streaming site reads this, so the gate below is one
        # killswitch for all of them. Last in the chain, so a RES model with
        # HBM streaming off never consults the knob.
        self._res_hbm_streaming: bool = bool(
            enable_raw_embedding_streaming
            and (res_params or RESParams()).enable_hbm_streaming
            and self._feature_is_enabled(FeatureGateName.RES_HBM_STREAMING)
        )
        self._res_hbm_ships_zch_identities: bool = (
            self._res_hbm_streaming
            and self._feature_is_enabled(FeatureGateName.RES_HBM_ZCH_IDENTITIES)
        )
        self.pooling_mode = pooling_mode
        self.is_nobag: bool = self.pooling_mode == PoolingMode.NONE

        # If environment variable is set, it overwrites the default bounds check mode.
        self.bounds_check_version: int = (
            2
            if self._feature_is_enabled(FeatureGateName.BOUNDS_CHECK_INDICES_V2)
            else get_bounds_check_version_for_platform()
        )
        self.bounds_check_mode_int: int = int(
            os.environ.get("FBGEMM_TBE_BOUNDS_CHECK_MODE", bounds_check_mode.value)
        )
        # Check if bounds_check_indices_v2 is enabled via the feature gate
        bounds_check_mode = BoundsCheckMode(self.bounds_check_mode_int)
        if bounds_check_mode.name.startswith("V2_"):
            self.bounds_check_version = 2
            if bounds_check_mode == BoundsCheckMode.V2_IGNORE:
                bounds_check_mode = BoundsCheckMode.IGNORE
            elif bounds_check_mode == BoundsCheckMode.V2_WARNING:
                bounds_check_mode = BoundsCheckMode.WARNING
            elif bounds_check_mode == BoundsCheckMode.V2_FATAL:
                bounds_check_mode = BoundsCheckMode.FATAL

        if bounds_check_mode not in (
            BoundsCheckMode.IGNORE,
            BoundsCheckMode.WARNING,
            BoundsCheckMode.FATAL,
            BoundsCheckMode.NONE,
        ):
            raise NotImplementedError(
                f"SplitTableBatchedEmbeddingBagsCodegen bounds_check_mode={bounds_check_mode} is not supported"
            )

        self.bounds_check_mode_int = bounds_check_mode.value

        self.log(
            f"SplitTableBatchedEmbeddingBagsCodegen bounds_check_mode={bounds_check_mode} bounds_check_version={self.bounds_check_version}"
        )

        self.weights_precision = weights_precision

        cache_precision = (
            weights_precision if cache_precision is None else cache_precision
        )
        self.log(f"[AMD FP16 TEST] {cache_precision=}")

        self.output_dtype: int = output_dtype.as_int()
        assert (
            not prefetch_pipeline or cache_algorithm == CacheAlgorithm.LRU
        ), "Only LRU cache policy supports prefetch_pipeline."
        self.prefetch_pipeline: bool = prefetch_pipeline
        self.lock_cache_line: bool = self.prefetch_pipeline
        self.use_uniq_cache_locations_bwd: bool = self.prefetch_pipeline
        self.multipass_prefetch_config: MultiPassPrefetchConfig | None = (
            multipass_prefetch_config
        )

        if record_cache_metrics is not None:
            self.record_cache_metrics = record_cache_metrics
        else:
            self.record_cache_metrics = RecordCacheMetrics(False, False)

        if multipass_prefetch_config:
            assert (
                prefetch_pipeline
            ), "Multipass prefetch makes no sense in non-prefetch mode."
            assert (
                cache_algorithm == CacheAlgorithm.LRU
            ), "Multipass prefetch is only supported in LRU cache."
            assert (
                multipass_prefetch_config.num_passes > 0
            ), f"num_passes must be positive, get {multipass_prefetch_config.num_passes}"
            assert (
                multipass_prefetch_config.min_splitable_pass_size > 0
            ), f"min_splitable_pass_size must be positive, get {multipass_prefetch_config.min_splitable_pass_size}"
            assert (
                not self.record_cache_metrics.record_cache_miss_counter
                and not self.record_cache_metrics.record_tablewise_cache_miss
            ), "Unique cache miss counters are not accurate in multipass prefetch and therefore not supported"

        self.embedding_specs = embedding_specs
        rows, dims, locations, compute_devices = zip(*embedding_specs)
        T_ = len(self.embedding_specs)
        self.dims: list[int] = dims
        assert T_ > 0
        # mixed D is not supported by no bag kernels
        mixed_D = False
        D = self.dims[0]
        for d in self.dims:
            if d != D:
                mixed_D = True
                break
        if mixed_D:
            assert (
                self.pooling_mode != PoolingMode.NONE
            ), "Mixed dimension tables only supported for pooling tables."
        self.mixed_D: bool = mixed_D
        assert all(
            cd == compute_devices[0] for cd in compute_devices
        ), "Heterogenous compute_devices are NOT supported!"
        self.use_mtia: bool = compute_devices[0] == ComputeDevice.MTIA
        # Split TBE has different function schemas for CUDA and CPU.
        # For MTIA device type, it uses the CPU one.
        # XPU uses the CUDA (GPU) one; its kernels come from an out-of-tree plugin such as fbgemm-xpu.
        self.use_cpu: bool = compute_devices[0] == ComputeDevice.CPU or self.use_mtia

        # Check if init is called from QRSplitTableBatchedEmbeddingBagsCodegen
        self.is_qr_tbe: bool = is_qr_tbe

        assert not self.use_cpu or all(
            loc == EmbeddingLocation.HOST for loc in locations
        ), "ComputeDevice.CPU is only for EmbeddingLocation.HOST!"
        assert self.use_cpu or all(
            loc != EmbeddingLocation.HOST for loc in locations
        ), "EmbeddingLocation.HOST doesn't work for CUDA device!"
        if self.use_cpu or self.pooling_mode == PoolingMode.NONE:
            assert output_dtype in [
                SparseType.FP32,
                SparseType.FP16,
                SparseType.BF16,
            ], "Fused pooled embedding quantization only supported for cuda."

        if optimizer == OptimType.NONE:
            assert all(
                loc == EmbeddingLocation.DEVICE for loc in locations
            ), "OptimType.NONE supports only EmbeddingLocation.DEVICE"
            assert all(
                cd == ComputeDevice.CUDA for cd in compute_devices
            ), "OptimType.NONE supports only ComputeDevice.CUDA"
            assert (
                not mixed_D
            ), "OptimType.NONE does not support mixed embedding dimension"

        if device is None:
            self.current_device: torch.device = (
                torch.device("cpu")
                if self.use_cpu
                else torch.device(torch.cuda.current_device())
            )
        elif isinstance(device, torch.device):
            self.current_device = device
        else:
            self.current_device = torch.device(device)

        # add placeholder require_grad param tensor to enable autograd with int8 weights
        self.placeholder_autograd_tensor = nn.Parameter(
            torch.zeros(0, device=self.current_device, dtype=torch.float)
        )

        self.gather_uvm_cache_stats = gather_uvm_cache_stats
        # Define the size of uvm cache stats as class variable
        # to make it work with torch jit script.
        self.uvm_cache_stats_size = 6
        # 0: N_calls, 1: N_requested_indices, 2: N_unique_indices, 3: N_unique_misses,
        # 4: N_conflict_unique_misses, 5: N_conflict_misses

        # Reporter to collect runtime performance stats bottom-up. Reporter may
        # do aggregation across TBEs and publish results per training batch.
        # Example of stats include UVM cache hit rate, table I/O size, etc.
        self.stats_reporter: TBEStatsReporter | None = (
            stats_reporter_config.create_reporter() if stats_reporter_config else None
        )
        self._uvm_tensors_log: list[str] = []

        self.bwd_wait_prefetch_timer: AsyncSeriesTimer | None = None
        self.prefetch_duration_timer: AsyncSeriesTimer | None = None
        if self.stats_reporter:
            # When stats_reporter is present, we set up async series timer to
            # measure the GPU time per tracked event accordingly. Each of them
            # is attached to custom callback report function to report collected
            # duration with the corresponding event name.
            self.bwd_wait_prefetch_timer = AsyncSeriesTimer(
                functools.partial(
                    SplitTableBatchedEmbeddingBagsCodegen._report_duration,
                    self,
                    event_name="bwd_wait_for_prefetch",
                )
            )

            self.prefetch_duration_timer = AsyncSeriesTimer(
                functools.partial(
                    SplitTableBatchedEmbeddingBagsCodegen._report_duration,
                    self,
                    event_name="total_prefetch_duration",
                )
            )

        self.int8_emb_row_dim_offset: int = INT8_EMB_ROW_DIM_OFFSET

        self.feature_table_map: list[int] = (
            feature_table_map if feature_table_map is not None else list(range(T_))
        )

        if embedding_shard_info:
            full_table_heights, full_table_dims, row_offset, col_offset = zip(
                *embedding_shard_info
            )
        else:
            # Just assume the table is unsharded
            full_table_heights = rows
            full_table_dims = dims
            row_offset = [0] * len(rows)
            col_offset = [0] * len(rows)
        self.tbe_input_multiplexer: TBEInputMultiplexer | None = (
            tbe_input_multiplexer_config.create_tbe_input_multiplexer(
                tbe_info=TBEInfo(
                    table_names=(
                        table_names
                        if table_names
                        else [f"table-{i}" for i in range(len(embedding_specs))]
                    ),
                    table_heights=rows,
                    tbe_uuid=self.uuid,
                    feature_table_map=self.feature_table_map,
                    table_dims=dims,
                    full_table_heights=full_table_heights,
                    full_table_dims=full_table_dims,
                    row_offset=row_offset,
                    col_offset=col_offset,
                )
            )
            if tbe_input_multiplexer_config is not None
            else None
        )
        T = len(self.feature_table_map)
        assert T_ <= T
        table_has_feature = [False] * T_
        for t in self.feature_table_map:
            table_has_feature[t] = True
        assert all(table_has_feature), (
            "Each table must have at least one feature!"
            + f"{[(i, x) for i, x in enumerate(table_has_feature)]}"
        )

        feature_dims = [dims[t] for t in self.feature_table_map]
        D_offsets = [0] + list(accumulate(feature_dims))
        self.total_D: int = D_offsets[-1]
        self.max_D: int = max(dims)
        cached_dims = [
            embedding_spec[1]
            for embedding_spec in embedding_specs
            if embedding_spec[2] == EmbeddingLocation.MANAGED_CACHING
        ]
        self.max_D_cache: int = max(cached_dims) if len(cached_dims) > 0 else 0

        self.register_buffer(
            "D_offsets",
            torch.tensor(D_offsets, device=self.current_device, dtype=torch.int32),
        )
        hash_size_cumsum = [0] + list(accumulate(rows))
        self.total_hash_size: int = int(hash_size_cumsum[-1])
        if self.total_hash_size == 0:
            self.total_hash_size_bits: int = 0
        else:
            self.total_hash_size_bits: int = int(log2(float(self.total_hash_size)) + 1)
        # The last element is to easily access # of rows of each table by
        # hash_size_cumsum[t + 1] - hash_size_cumsum[t]
        hash_size_cumsum = [hash_size_cumsum[t] for t in self.feature_table_map] + [
            self.total_hash_size
        ]
        self.register_buffer(
            "hash_size_cumsum",
            torch.tensor(
                hash_size_cumsum, device=self.current_device, dtype=torch.int64
            ),
        )

        self.register_buffer(
            "rows_per_table",
            torch.tensor(
                [rows[t] for t in self.feature_table_map],
                device=self.current_device,
                dtype=torch.int64,
            ),
        )
        self.register_buffer(
            "bounds_check_warning",
            torch.tensor([0], device=self.current_device, dtype=torch.int64),
        )
        # Required for VBE
        self.register_buffer(
            "feature_dims",
            torch.tensor(feature_dims, device="cpu", dtype=torch.int64),
        )
        _info_B_num_bits, _info_B_mask = torch.ops.fbgemm.get_infos_metadata(
            self.D_offsets,  # unused tensor
            1,  # max_B
            T,  # T
        )
        self.info_B_num_bits: int = _info_B_num_bits
        self.info_B_mask: int = _info_B_mask

        # A flag for indicating whether all embedding tables are placed in the
        # same locations
        self.use_homogeneous_placements: bool = all(
            loc == locations[0] for loc in locations
        )

        self.uvm_host_mapped = uvm_host_mapped

        weight_split = construct_split_state(
            embedding_specs,
            rowwise=False,
            cacheable=True,
            precision=weights_precision,
        )
        table_embedding_dtype = _table_embedding_dtype(
            weights_precision, self.current_device
        )

        self.weight_init_on_cpu: bool = weight_init_on_cpu
        if self.weight_init_on_cpu:
            self.log(
                "weight_init_on_cpu is set: weights_dev is allocated on cpu "
                f"instead of {self.current_device}. Move it to the compute device "
                "before running forward."
            )

        self._apply_split(
            weight_split,
            prefix="weights",
            # pyre-fixme[6]: For 3rd param expected `type[type[_dtype]]` but got
            #  `type[_dtype]`.
            dtype=table_embedding_dtype,
            enforce_hbm=enforce_hbm,
            make_dev_param=optimizer == OptimType.NONE,
            dev_reshape=(-1, self.max_D) if optimizer == OptimType.NONE else None,
            uvm_host_mapped=self.uvm_host_mapped,
            preallocated_host_buffer=(
                self._preallocated_host_buffers.get("weights")
                if self._preallocated_host_buffers is not None
                else None
            ),
            dev_init_on_cpu=self.weight_init_on_cpu,
        )
        self._none_state: _NoneDeferredCountState = _NoneDeferredCountState()

        assert optimizer not in (
            OptimType.SGD,
            OptimType.ROWWISE_ADAGRAD,
        ), f"Optimizer {optimizer} is deprecated in the CPU + GPU modes."

        if self.use_cpu:
            # Construct optimizer states
            assert optimizer in (
                OptimType.EXACT_ADAGRAD,
                OptimType.EXACT_ROWWISE_ADAGRAD,
                OptimType.EXACT_SGD,
                OptimType.EMAINPLACE_ROWWISE_ADAGRAD,
                OptimType.ROWWISE_RMSPROP_AR,
            ), f"Optimizer {optimizer} is not supported in CPU mode."
        else:
            assert optimizer in (
                OptimType.ADAM,
                OptimType.EXACT_ADAGRAD,
                OptimType.EXACT_ROWWISE_ADAGRAD,
                OptimType.EXACT_SGD,
                OptimType.LAMB,
                OptimType.LARS_SGD,
                OptimType.PARTIAL_ROWWISE_ADAM,
                OptimType.PARTIAL_ROWWISE_LAMB,
                OptimType.ENSEMBLE_ROWWISE_ADAGRAD,
                OptimType.EMAINPLACE_ROWWISE_ADAGRAD,
                OptimType.ROWWISE_RMSPROP_AR,
                OptimType.NONE,
            ), f"Optimizer {optimizer} is not supported."

        self.stochastic_rounding = stochastic_rounding
        self.optimizer = optimizer

        self.weight_decay_mode = weight_decay_mode
        if (weight_decay_mode == WeightDecayMode.COUNTER) != (
            counter_based_regularization is not None
        ):
            raise AssertionError(
                "Need to set weight_decay_mode=WeightDecayMode.COUNTER together with valid counter_based_regularization"
            )
        if (weight_decay_mode == WeightDecayMode.COWCLIP) != (
            cowclip_regularization is not None
        ):
            raise AssertionError(
                "Need to set weight_decay_mode=WeightDecayMode.COWCLIP together with valid cowclip_regularization"
            )
        if (
            counter_based_regularization is not None
            and counter_based_regularization.learning_rate_mode
            == LearningRateMode.PER_ROW_WARMUP
        ):
            if optimizer != OptimType.EXACT_ROWWISE_ADAGRAD:
                raise ValueError(
                    "PER_ROW_WARMUP requires optimizer=EXACT_ROWWISE_ADAGRAD, got "
                    f"{optimizer.name}: other optimizers ignore "
                    "counter_based_regularization, so the warmup would not run."
                )
            if self.use_mtia or self.current_device.type == "mtia":
                raise ValueError("PER_ROW_WARMUP is not supported on MTIA.")
            counter_weight_decay_mode = (
                counter_based_regularization.counter_weight_decay_mode
            )
            counter_halflife = counter_based_regularization.counter_halflife
            # The warmup clock, row_counter, counts row updates only for a negative
            # counter_halflife: 0 pins it to 1 and a positive halflife makes it a
            # bounded decayed count. L2/DECOUPLE scale the decay by
            # counter_halflife / row_counter.
            if counter_weight_decay_mode in (
                CounterWeightDecayMode.L2,
                CounterWeightDecayMode.DECOUPLE,
            ):
                raise ValueError(
                    "PER_ROW_WARMUP is incompatible with counter_weight_decay_mode="
                    f"{counter_weight_decay_mode.name}: the warmup needs "
                    "counter_halflife < 0, which turns that decay into weight "
                    "growth; use NONE or ADAGRADW."
                )
            if counter_halflife >= 0:
                raise ValueError(
                    "PER_ROW_WARMUP requires counter_halflife < 0, got "
                    f"{counter_halflife}: otherwise row_counter does not count row "
                    "updates, so the warmup may never finish."
                )
            # ADAGRADW at counter_halflife=-2 already ramps each row's step with
            # row_counter, so the warmup would compound it.
            if (
                counter_weight_decay_mode == CounterWeightDecayMode.ADAGRADW
                and counter_halflife == -2
            ):
                raise ValueError(
                    "PER_ROW_WARMUP is incompatible with counter_weight_decay_mode="
                    "ADAGRADW at counter_halflife=-2; use counter_halflife=-1."
                )
            warmup_steps = counter_based_regularization.warmup_steps
            warmup_start_value = counter_based_regularization.warmup_start_value
            if warmup_steps < 0:
                raise ValueError(
                    f"PER_ROW_WARMUP requires warmup_steps >= 0, got {warmup_steps}."
                )
            if not 0.0 <= warmup_start_value <= 1.0:
                raise ValueError(
                    "PER_ROW_WARMUP requires 0 <= warmup_start_value <= 1, got "
                    f"{warmup_start_value}."
                )

        self._used_rowwise_adagrad_with_counter: bool = (
            optimizer == OptimType.EXACT_ROWWISE_ADAGRAD
            and (
                weight_decay_mode in (WeightDecayMode.COUNTER, WeightDecayMode.COWCLIP)
            )
        )

        if weight_decay_mode == WeightDecayMode.DECOUPLE_GLOBAL and (
            not optimizer == OptimType.EXACT_ROWWISE_ADAGRAD
            or global_weight_decay is None
        ):
            raise AssertionError(
                """weight_decay_mode=WeightDecayMode.DECOUPLE_GLOBAL is supported for
                optimizer=OptimType.EXACT_ROWWISE_ADAGRAD and global_weight_decay cannot be None.
                """
            )

        self._used_rowwise_adagrad_with_global_weight_decay: bool = (
            optimizer == OptimType.EXACT_ROWWISE_ADAGRAD
            and (weight_decay_mode == WeightDecayMode.DECOUPLE_GLOBAL)
        )
        self.log(
            f"Using global weight decay = {self._used_rowwise_adagrad_with_global_weight_decay}"
        )
        # Declare GWD params here to avoid torch.jit.script error
        if global_weight_decay is None:
            global_weight_decay = GlobalWeightDecayDefinition()

        self.gwd_start_iter: int = global_weight_decay.start_iter
        self.gwd_lower_bound: float = global_weight_decay.lower_bound
        # `getattr` because a model packaged before this field existed can
        # unpickle a GlobalWeightDecayDefinition that lacks it.
        self.gwd_use_int64_prev_iter: bool = getattr(
            global_weight_decay, "use_int64_prev_iter", False
        ) or self._feature_is_enabled(FeatureGateName.TBE_GWD_PREV_ITER_INT64)
        if self._used_rowwise_adagrad_with_global_weight_decay:
            self.log(f"Using int64 prev_iter = {self.gwd_use_int64_prev_iter}")

        if ensemble_mode is None:
            ensemble_mode = EnsembleModeDefinition()
        self._ensemble_mode: dict[str, float] = {
            key: float(fval) for key, fval in ensemble_mode.__dict__.items()
        }

        if emainplace_mode is None:
            emainplace_mode = EmainplaceModeDefinition()
        self._emainplace_mode: dict[str, float] = {
            key: float(fval) for key, fval in emainplace_mode.__dict__.items()
        }

        if counter_based_regularization is None:
            counter_based_regularization = CounterBasedRegularizationDefinition()
        if cowclip_regularization is None:
            cowclip_regularization = CowClipDefinition()
        self._max_counter_update_freq: int = -1
        # Extract parameters from CounterBasedRegularizationDefinition or CowClipDefinition
        # which are passed as entries for OptimizerArgs
        if self._used_rowwise_adagrad_with_counter:
            if self.weight_decay_mode == WeightDecayMode.COUNTER:
                self._max_counter_update_freq = (
                    counter_based_regularization.max_counter_update_freq
                )
                opt_arg_weight_decay_mode = (
                    counter_based_regularization.counter_weight_decay_mode
                )
                counter_halflife = counter_based_regularization.counter_halflife
                # `getattr` because a model packaged before these fields existed can
                # unpickle a CounterBasedRegularizationDefinition that lacks them.
                warmup_steps = getattr(counter_based_regularization, "warmup_steps", 0)
                warmup_start_value = getattr(
                    counter_based_regularization, "warmup_start_value", 0.0
                )
            else:
                opt_arg_weight_decay_mode = (
                    cowclip_regularization.counter_weight_decay_mode
                )
                counter_halflife = cowclip_regularization.counter_halflife
                warmup_steps = 0
                warmup_start_value = 0.0
        else:
            opt_arg_weight_decay_mode = weight_decay_mode
            # Default: -1, no decay applied, as a placeholder for OptimizerArgs
            # which should not be effective when CounterBasedRegularizationDefinition
            # and CowClipDefinition are not used
            counter_halflife = -1
            warmup_steps = 0
            warmup_start_value = 0.0

        if extra_optimizer_config is None:
            extra_optimizer_config = UserEnabledConfigDefinition()

        if extra_optimizer_config.use_falr:
            if optimizer != OptimType.ROWWISE_RMSPROP_AR:
                raise ValueError(
                    "`use_falr` is only supported for OptimType.ROWWISE_RMSPROP_AR, "
                    f"got {optimizer}"
                )
            falr_ref_gap = extra_optimizer_config.falr_ref_gap
            if not (math.isfinite(falr_ref_gap) and falr_ref_gap > 0.0):
                raise ValueError(
                    f"`use_falr` requires a finite falr_ref_gap > 0, got {falr_ref_gap}"
                )
            # A floor above 1 would boost the lr instead of shrinking it. The
            # range checks also reject NaN and inf.
            if not 0.0 <= extra_optimizer_config.falr_floor <= 1.0:
                raise ValueError(
                    "falr_floor must be in [0, 1], got "
                    f"{extra_optimizer_config.falr_floor}"
                )
            # row_counter is an EMA weighted by ema_beta; at 1 it never moves
            # past its seed.
            if not 0.0 <= ema_beta < 1.0:
                raise ValueError(
                    f"`use_falr` requires ema_beta in [0, 1), got {ema_beta}"
                )
        self._use_falr: bool = extra_optimizer_config.use_falr
        self.use_rowwise_bias_correction: bool = (
            extra_optimizer_config.use_rowwise_bias_correction
        )
        self.use_writeback_bwd_prehook: bool = (
            extra_optimizer_config.use_writeback_bwd_prehook
        )

        self.log(f"self.extra_optimizer_config is {extra_optimizer_config}")
        if self.use_rowwise_bias_correction and not self.optimizer == OptimType.ADAM:
            raise AssertionError(
                "`use_rowwise_bias_correction` is only supported for OptimType.ADAM",
            )
        if self.use_writeback_bwd_prehook and not self.optimizer == OptimType.EXACT_SGD:
            raise AssertionError(
                "`use_writeback_bwd_prehook` is only supported for OptimType.EXACT_SGD",
            )

        self.learning_rate_tensor: torch.Tensor = torch.tensor(
            learning_rate, device=torch.device("cpu"), dtype=torch.float32
        )

        self.optimizer_args = invokers.lookup_args.OptimizerArgs(
            stochastic_rounding=stochastic_rounding,
            gradient_clipping=gradient_clipping,
            max_gradient=max_gradient,
            max_norm=max_norm,
            eps=eps,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            weight_decay_mode=opt_arg_weight_decay_mode.value,
            eta=eta,
            momentum=momentum,
            counter_halflife=counter_halflife,
            adjustment_iter=counter_based_regularization.adjustment_iter,
            adjustment_ub=counter_based_regularization.adjustment_ub,
            learning_rate_mode=counter_based_regularization.learning_rate_mode.value,
            grad_sum_decay=counter_based_regularization.grad_sum_decay.value,
            tail_id_threshold=counter_based_regularization.tail_id_threshold.val,
            is_tail_id_thresh_ratio=int(
                counter_based_regularization.tail_id_threshold.is_ratio
            ),
            total_hash_size=self.total_hash_size,
            weight_norm_coefficient=cowclip_regularization.weight_norm_coefficient,
            lower_bound=cowclip_regularization.lower_bound,
            regularization_mode=weight_decay_mode.value,
            use_rowwise_bias_correction=self.use_rowwise_bias_correction,
            # ROWWISE_RMSPROP_AR knobs (defaults are no-ops for other optimizers).
            ar_alpha=ar_alpha,
            ema_beta=ema_beta,
            min_shrinkage=min_shrinkage,
            falr_ref_gap=(
                extra_optimizer_config.falr_ref_gap if self._use_falr else 0.0
            ),
            falr_floor=extra_optimizer_config.falr_floor if self._use_falr else 0.1,
            warmup_steps=warmup_steps,
            warmup_start_value=warmup_start_value,
        )

        if optimizer != OptimType.NONE:
            assert (
                optimizer
                in (OptimType.PARTIAL_ROWWISE_ADAM, OptimType.ENSEMBLE_ROWWISE_ADAGRAD)
                or optimizer_state_dtypes is None
            ), "optimizer_state_dtypes option is only supported for OptimType.PARTIAL_ROWWISE_ADAM and OptimType.ENSEMBLE_ROWWISE_ADAGRAD"
            if optimizer in (OptimType.EXACT_SGD,):
                # NOTE: make TorchScript work!
                self._register_nonpersistent_buffers("momentum1")
            else:
                momentum1_dtype = (
                    torch.float32
                    if (
                        optimizer_state_dtypes is None
                        or "momentum1" not in optimizer_state_dtypes
                        or optimizer == OptimType.ENSEMBLE_ROWWISE_ADAGRAD
                    )
                    else optimizer_state_dtypes["momentum1"].as_dtype()
                )
                rowwise = optimizer in [
                    OptimType.EXACT_ROWWISE_ADAGRAD,
                    OptimType.ROWWISE_RMSPROP_AR,
                    OptimType.ENSEMBLE_ROWWISE_ADAGRAD,
                    OptimType.EMAINPLACE_ROWWISE_ADAGRAD,
                ]
                self._apply_split(
                    construct_split_state(
                        embedding_specs,
                        rowwise=rowwise,
                        cacheable=False,
                        placement=(
                            EmbeddingLocation.MANAGED
                            if ((not rowwise) and uvm_non_rowwise_momentum)
                            else None
                        ),
                    ),
                    prefix="momentum1",
                    # pyre-fixme[6]: Expected `type[type[torch._dtype]]` for 3rd param
                    #  but got `type[torch.float32]`.
                    dtype=momentum1_dtype,
                    enforce_hbm=enforce_hbm,
                    uvm_host_mapped=self.uvm_host_mapped,
                    preallocated_host_buffer=(
                        self._preallocated_host_buffers.get("momentum1")
                        if self._preallocated_host_buffers is not None
                        else None
                    ),
                )
            if optimizer in (
                OptimType.ADAM,
                OptimType.PARTIAL_ROWWISE_ADAM,
                OptimType.LAMB,
                OptimType.PARTIAL_ROWWISE_LAMB,
                OptimType.ENSEMBLE_ROWWISE_ADAGRAD,
            ):
                rowwise = optimizer in (
                    OptimType.PARTIAL_ROWWISE_ADAM,
                    OptimType.PARTIAL_ROWWISE_LAMB,
                )
                momentum2_dtype = (
                    torch.float32
                    if (
                        optimizer_state_dtypes is None
                        or "momentum2" not in optimizer_state_dtypes
                    )
                    else optimizer_state_dtypes["momentum2"].as_dtype()
                )
                self._apply_split(
                    construct_split_state(
                        embedding_specs,
                        rowwise=rowwise,
                        cacheable=False,
                        placement=(
                            EmbeddingLocation.MANAGED
                            if ((not rowwise) and uvm_non_rowwise_momentum)
                            else None
                        ),
                    ),
                    prefix="momentum2",
                    # pyre-fixme[6]: Expected `type[type[torch._dtype]]` for 3rd param
                    #  but got `type[torch.float32]`.
                    dtype=momentum2_dtype,
                    uvm_host_mapped=self.uvm_host_mapped,
                    preallocated_host_buffer=(
                        self._preallocated_host_buffers.get("momentum2")
                        if self._preallocated_host_buffers is not None
                        else None
                    ),
                )
            else:
                # NOTE: make TorchScript work!
                self._register_nonpersistent_buffers("momentum2")
            if self._used_rowwise_adagrad_with_counter:
                self._apply_split(
                    construct_split_state(
                        embedding_specs,
                        rowwise=True,
                        cacheable=False,
                    ),
                    prefix="prev_iter",
                    # TODO: ideally we should use int64 to track iter but it failed to compile.
                    # It may be related to low precision training code. Currently using float32
                    # as a workaround while investigating the issue.
                    # pyre-fixme[6]: Expected `type[type[torch._dtype]]` for 3rd param
                    #  but got `type[torch.float32]`.
                    dtype=torch.float32,
                    uvm_host_mapped=self.uvm_host_mapped,
                )
                self._apply_split(
                    construct_split_state(
                        embedding_specs,
                        rowwise=True,
                        cacheable=False,
                    ),
                    prefix="row_counter",
                    # pyre-fixme[6]: Expected `type[type[torch._dtype]]` for 3rd param
                    #  but got `type[torch.float32]`.
                    dtype=torch.float32,
                    uvm_host_mapped=self.uvm_host_mapped,
                )
                self.register_buffer(
                    "max_counter", torch.tensor([1], dtype=torch.float32)
                )
            elif self._used_rowwise_adagrad_with_global_weight_decay:
                self._apply_split(
                    construct_split_state(
                        embedding_specs,
                        rowwise=True,
                        cacheable=False,
                    ),
                    prefix="prev_iter",
                    # `prev_iter` records the iteration a row was last touched,
                    # so it is exact only as an integer: float32 loses 1-step
                    # resolution past 2^24 iterations. Opt-in until every
                    # backend package can read int64; see
                    # `GlobalWeightDecayDefinition.use_int64_prev_iter`.
                    # pyre-fixme[6]: Expected `type[type[torch._dtype]]` for 3rd param
                    #  but got `dtype`.
                    dtype=(
                        torch.int64 if self.gwd_use_int64_prev_iter else torch.float32
                    ),
                    uvm_host_mapped=self.uvm_host_mapped,
                )
                self._register_nonpersistent_buffers("row_counter")
                self.register_buffer(
                    "max_counter",
                    torch.ones(1, dtype=torch.float32, device=self.current_device),
                    persistent=False,
                )
            elif optimizer == OptimType.ROWWISE_RMSPROP_AR:
                # AR needs `prev_iter` per row for the lazy adaptive decay.
                self._apply_split(
                    construct_split_state(
                        embedding_specs,
                        rowwise=True,
                        cacheable=False,
                    ),
                    prefix="prev_iter",
                    # float32 to match the dtype of every other prev_iter
                    # buffer in this file; int64 is preferable conceptually
                    # but has known codegen issues here.
                    # pyre-fixme[6]: Expected `type[type[torch._dtype]]` for 3rd param
                    #  but got `type[torch.float32]`.
                    dtype=torch.float32,
                    uvm_host_mapped=self.uvm_host_mapped,
                )
                if self._use_falr:
                    self._apply_split(
                        construct_split_state(
                            embedding_specs,
                            rowwise=True,
                            cacheable=False,
                        ),
                        prefix="row_counter",
                        # pyrefly: ignore [bad-argument-type]
                        dtype=torch.float32,
                        uvm_host_mapped=self.uvm_host_mapped,
                    )
                else:
                    self._register_nonpersistent_buffers("row_counter")
                self.register_buffer(
                    "max_counter",
                    torch.ones(1, dtype=torch.float32, device=self.current_device),
                    persistent=False,
                )
            elif optimizer == OptimType.ADAM and self.use_rowwise_bias_correction:
                self._apply_split(
                    construct_split_state(
                        embedding_specs,
                        rowwise=True,
                        cacheable=False,
                    ),
                    prefix="row_counter",
                    # pyre-fixme[6]: Expected `type[type[torch._dtype]]` for 3rd param
                    #  but got `type[torch.float32]`.
                    dtype=torch.float32,
                    uvm_host_mapped=self.uvm_host_mapped,
                )
            else:
                self._register_nonpersistent_buffers("prev_iter")
                self._register_nonpersistent_buffers("row_counter")
                self.register_buffer(
                    "max_counter",
                    torch.ones(1, dtype=torch.float32, device=self.current_device),
                    persistent=False,
                )
            if (
                optimizer
                in (
                    OptimType.ADAM,
                    OptimType.LAMB,
                    OptimType.PARTIAL_ROWWISE_ADAM,
                    OptimType.PARTIAL_ROWWISE_LAMB,
                    OptimType.ENSEMBLE_ROWWISE_ADAGRAD,
                    OptimType.EMAINPLACE_ROWWISE_ADAGRAD,
                    OptimType.ROWWISE_RMSPROP_AR,
                )
                or self._used_rowwise_adagrad_with_global_weight_decay
            ):
                self.register_buffer(
                    "iter",
                    torch.zeros(1, dtype=torch.int64, device=self.current_device),
                )
            else:
                self.register_buffer(
                    "iter",
                    torch.zeros(1, dtype=torch.int64, device=self.current_device),
                    persistent=False,
                )

        self.iter_cpu: torch.Tensor = torch.zeros(1, dtype=torch.int64, device="cpu")

        cache_state = construct_cache_state(rows, locations, self.feature_table_map)

        # Add table-wise cache miss counter
        if self.record_cache_metrics.record_tablewise_cache_miss:
            num_tables = len(cache_state.cache_hash_size_cumsum) - 1
            self.register_buffer(
                "table_wise_cache_miss",
                torch.zeros(
                    num_tables,
                    device=self.current_device,
                    dtype=torch.int64,
                ),
            )
        # NOTE: make TorchScript work!
        else:
            self.register_buffer(
                "table_wise_cache_miss",
                torch.zeros(
                    0,
                    device=self.current_device,
                    dtype=torch.int64,
                ),
            )

        self._apply_cache_state(
            cache_state,
            cache_algorithm,
            cache_load_factor,
            cache_sets,
            cache_reserved_memory,
            cache_precision,
        )

        self.log(f"Contents: {table_names}")
        self.log(
            f"Using fused {optimizer} with optimizer_args={self.optimizer_args if optimizer != OptimType.NONE else None}"
        )
        self.log(
            f"Using rowwise_adagrad_with_counter={self._used_rowwise_adagrad_with_counter}"
        )

        self.step = 0
        self.last_reported_step = 0
        self.last_reported_uvm_stats: list[float] = []
        # Track number of times detailed memory breakdown has been reported
        self.detailed_mem_breakdown_report_count = 0
        # Set max number of reports for detailed memory breakdown
        self.max_detailed_mem_breakdown_reports = 10

        # Check whether to use TBE v2
        is_experimental = False
        if use_experimental_tbe:
            is_experimental = True
            self.log("use_experimental_tbe is set to True; Using experimental TBE")

        elif int(os.environ.get("FBGEMM_EXPERIMENTAL_TBE", "0")) == 1:
            # Keep the old feature enablement mechanism to ensure no negative impact on models that have already adopted TBE v2
            is_experimental = True
            self.log("FBGEMM_EXPERIMENTAL_TBE is set to True; Using experimental TBE")

        # NOTE: Keep this disabled for now until the backend lands into Pyper
        # elif FeatureGateName.TBE_V2.is_enabled():
        #     is_experimental = True
        #     self.log("TBE_V2 Knob is set to True; Using experimental TBE")

        self.is_experimental: bool = is_experimental
        self._writeback_first_feature_only: bool = (
            extra_optimizer_config.writeback_first_feature_only
        )
        self._writeback_precomputed_index: Tensor | None = None
        self._precompute_writeback: bool = extra_optimizer_config.precompute_writeback

        # Get a debug function pointer
        self._debug_print_input_stats: Callable[..., None] = (
            self._debug_print_input_stats_factory()
        )

        # Get a reporter function pointer
        self._report_input_params: Callable[..., None] = (
            self.__report_input_params_factory()
        )

        if optimizer == OptimType.EXACT_SGD and self.use_writeback_bwd_prehook:
            # Register writeback hook for Exact_SGD optimizer
            self.log(
                f"SplitTableBatchedEmbeddingBagsCodegen:  use_writeback_bwd_prehook is enabled with first feature only={self._writeback_first_feature_only}"
            )
            # pyre-fixme[6]: Expected `typing.Callable[[Module, Tensor | typing.tuple[Tensor, ...]], None | Tensor | typing.tuple[Tensor, ...]]`
            self.register_full_backward_pre_hook(self.writeback_hook)

        if embedding_table_index_type not in [torch.int32, torch.int64]:
            raise ValueError(
                f"embedding_table_index_type must be torch.int32 or torch.int64, but got {embedding_table_index_type}"
            )
        self.embedding_table_index_type: torch.dtype = embedding_table_index_type
        if embedding_table_offset_type not in [torch.int32, torch.int64]:
            raise ValueError(
                f"embedding_table_offset_type must be torch.int32 or torch.int64, but got {embedding_table_offset_type}"
            )
        self.embedding_table_offset_type: torch.dtype = embedding_table_offset_type

        self.prefetched_info_list: list[PrefetchedInfo] = torch.jit.annotate(
            list[PrefetchedInfo], []
        )
        if self.enable_raw_embedding_streaming:
            self.res_params: RESParams = res_params or RESParams()
            self.res_params.table_sizes = [0] + list(accumulate(rows))
            res_port_from_env = os.getenv("LOCAL_RES_PORT")
            self.res_params.res_server_port = (
                int(res_port_from_env) if res_port_from_env else 0
            )
            self._res_require_copy: bool = True
            self._res_sync_copy: bool = False
            # One token each, so neither poll can be satisfied by the other's
            # write.
            self._res_cache_copy_done_token: int = 0
            self._res_hbm_copy_done_token: int = 0
            self._register_res_buffers()

            # pyre-fixme[4]: Attribute must be annotated.
            self._raw_embedding_streamer = torch.classes.fbgemm.RawEmbeddingStreamer(
                self.uuid,
                self.enable_raw_embedding_streaming,
                self.res_params.res_store_shards,
                self.res_params.res_server_port,
                self.res_params.table_names,
                self.res_params.table_offsets,
                self.res_params.table_sizes,
                self.res_params.res_chunk_size,
                self.res_params.res_num_consumers,
                self.res_params.res_num_uvm_hit_copy_threads,
                self.res_params.res_num_hbm_copy_threads,
            )
            self._register_res_enabled_feature_mask()
            if self._res_hbm_streaming:
                self._precompute_res_gather_layout()
                self._register_res_hbm_buffers()
            logging.info(
                f"{self.uuid} raw embedding streaming enabled with {self.res_params=}, {self._res_require_copy=}, {self._res_sync_copy=}"
            )
        else:
            self._register_empty_res_buffers()

    def _register_res_buffers(self) -> None:
        assert (
            self.enable_raw_embedding_streaming
        ), "Should not register res buffers when raw embedding streaming is not enabled"
        cache_size = self.lxu_cache_weights.size(0)
        self.log(f"[RES] registering buffers: cache_size={cache_size}")
        if cache_size == 0:
            self._register_empty_res_buffers()
            return
        self.register_buffer(
            "res_indices",
            torch.ops.fbgemm.new_unified_tensor(
                torch.zeros(
                    1,
                    device=self.current_device,
                    dtype=torch.long,
                ),
                (cache_size,),
                is_host_mapped=self.uvm_host_mapped,
            ),
            persistent=False,  # RES buffer is not checkpointed since it is used as intermediate buffer for copying
        )
        self.register_buffer(
            "res_weights",
            torch.ops.fbgemm.new_unified_tensor(
                torch.zeros(
                    1,
                    device=self.current_device,
                    # pyre-ignore Incompatible parameter type [6]: In call `torch._C._VariableFunctions.empty`, for argument `dtype`, expected `dtype | None` but got `Module | dtype | Tensor`
                    dtype=self.lxu_cache_weights.dtype,
                ),
                self.lxu_cache_weights.shape,
                is_host_mapped=self.uvm_host_mapped,
            ),
            persistent=False,  # RES buffer is not checkpointed since it is used as intermediate buffer for copying
        )
        self.register_buffer(
            "res_identities",
            torch.ops.fbgemm.new_unified_tensor(
                torch.zeros(
                    1,
                    device=self.current_device,
                    dtype=torch.long,
                ),
                (cache_size, 1),
                is_host_mapped=self.uvm_host_mapped,
            ),
            persistent=False,  # RES buffer is not checkpointed since it is used as intermediate buffer for copying
        )
        self.register_buffer(
            "res_runtime_meta",
            torch.ops.fbgemm.new_unified_tensor(
                torch.zeros(
                    1,
                    device=self.current_device,
                    dtype=torch.long,
                ),
                (cache_size, 1),
                is_host_mapped=self.uvm_host_mapped,
            ),
            persistent=False,  # shape may change via lazy resize, exclude from checkpoints
        )
        self.register_buffer(
            "res_count",
            # new_unified_tensor mallocs and ignores the input tensor's
            # contents, so torch.zeros below does NOT zero the result -- it
            # only supplies dtype and device. C++ reads this as a row count.
            torch.ops.fbgemm.new_unified_tensor(
                torch.zeros(
                    1,
                    device=self.current_device,
                    dtype=torch.int,
                ),
                (1,),
                is_host_mapped=self.uvm_host_mapped,
            ).zero_(),
            persistent=False,  # RES buffer is not checkpointed since it is used as intermediate buffer for copying
        )
        self.register_buffer(
            "res_copy_done",
            # `.zero_()` for the same reason as res_count above.
            torch.ops.fbgemm.new_unified_tensor(
                torch.zeros(
                    1,
                    device=self.current_device,
                    dtype=torch.int32,
                ),
                (1,),
                is_host_mapped=self.uvm_host_mapped,
            ).zero_(),
            persistent=False,  # RES buffer is not checkpointed since it is used as intermediate buffer for copying
        )

    def _register_empty_res_buffers(self) -> None:
        """Register empty res buffers for TorchScript compatibility when streaming is disabled or cache is empty"""
        self.register_buffer(
            "res_indices",
            torch.zeros(0, device=self.current_device, dtype=torch.long),
            persistent=False,  # RES buffer is not checkpointed since it is used as intermediate buffer for copying
        )
        self.register_buffer(
            "res_weights",
            torch.zeros(
                0,
                0,
                device=self.current_device,
                # pyre-ignore Incompatible parameter type [6]: In call `torch._C._VariableFunctions.zeros`, for argument `dtype`, expected `dtype | None` but got `Module | dtype | Tensor`
                dtype=self.lxu_cache_weights.dtype,
            ),
            persistent=False,  # RES buffer is not checkpointed since it is used as intermediate buffer for copying
        )
        self.register_buffer(
            "res_identities",
            torch.zeros(0, 1, device=self.current_device, dtype=torch.long),
            persistent=False,  # RES buffer is not checkpointed since it is used as intermediate buffer for copying
        )
        self.register_buffer(
            "res_runtime_meta",
            torch.zeros(0, 1, device=self.current_device, dtype=torch.long),
            persistent=False,  # shape may change via lazy resize, exclude from checkpoints
        )
        self.register_buffer(
            "res_count",
            torch.zeros(1, device=self.current_device, dtype=torch.int),
            persistent=False,  # RES buffer is not checkpointed since it is used as intermediate buffer for copying
        )
        self.register_buffer(
            "res_copy_done",
            torch.zeros(1, device=self.current_device, dtype=torch.int32),
            persistent=False,  # RES buffer is not checkpointed since it is used as intermediate buffer for copying
        )

    @torch.jit.ignore
    def _register_res_enabled_feature_mask(self) -> None:
        """Build `res_enabled_feature_mask` (per feature) from the
        `res_enabled_tables` allowlist; an empty allowlist enables all tables."""
        assert (
            self.enable_raw_embedding_streaming
        ), "Should not register res enabled feature mask when raw embedding streaming is not enabled"

        num_features = len(self.feature_table_map)
        self._res_num_features: int = num_features

        if not self.res_params.res_enabled_tables:
            self.register_buffer(
                "res_enabled_feature_mask",
                torch.ones(
                    num_features,
                    device=self.current_device,
                    dtype=torch.bool,
                ),
                persistent=False,  # RES buffer is not checkpointed; derived from res_enabled_tables at init
            )
            self._res_all_features_enabled: bool = True
            return

        # A name not in this TBE's tables simply contributes nothing here; it may
        # belong to another TBE in a multi-TBE model, so it is not an error.
        enabled = set(self.res_params.res_enabled_tables)
        enabled_table_mask_list = [
            name in enabled for name in self.res_params.table_names
        ]

        enabled_feature_mask = torch.tensor(
            [
                enabled_table_mask_list[table_idx]
                for table_idx in self.feature_table_map
            ],
            device=self.current_device,
            dtype=torch.bool,
        )
        self.register_buffer(
            "res_enabled_feature_mask", enabled_feature_mask, persistent=False
        )
        self._res_all_features_enabled: bool = bool(enabled_feature_mask.all())

    @torch.jit.ignore
    def _precompute_res_gather_layout(self) -> None:
        """Decide the gather path once, at construction."""
        pool_dims = {
            spec[1]
            for spec in self.embedding_specs
            if spec[2] == EmbeddingLocation.DEVICE
        }
        # Empty and one-width both count as uniform.
        self._res_hbm_dims_equal: bool = len(pool_dims) <= 1
        self._res_hbm_dim: int = next(iter(pool_dims)) if len(pool_dims) == 1 else 0
        self._res_device_features: set[int] = {
            f
            for f, t in enumerate(self.feature_table_map)
            if self.embedding_specs[t][2] == EmbeddingLocation.DEVICE
        }
        n_features = len(self.feature_table_map)
        self._res_all_features_device_placed: bool = (
            len(self._res_device_features) == n_features
        )
        # Differing widths are handled a table at a time, and that loop needs
        # each feature's width, offset and row count as plain numbers. Reading
        # them off the device there would sync three times per feature per
        # drain, and they are table layout, so read them once. One entry per
        # FEATURE, not per table.
        self._res_weights_offsets_cpu: torch.Tensor = self.weights_offsets.cpu()
        self._res_rows_per_table_cpu: torch.Tensor = self.rows_per_table.cpu()
        self._res_D_offsets_cpu: torch.Tensor = self.D_offsets.cpu()

    @torch.jit.ignore
    def _gather_res_rows(
        self,
        res_indices: torch.Tensor,
        res_weights: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        """Gather the rows named by `res_indices` out of `weights` into `res_weights`.

        `res_indices` are in the TBE's linear index space and must exclude the
        pruning sentinel: clamped to the last feature it becomes a row one past
        that table's end, which device-asserts.

        Zero-padding covers COLUMNS, not rows. Rows past `len(res_indices)` keep
        the previous drain's values -- the staging buffers are grow-and-keep, so
        callers must slice to the count.
        """
        if weights.numel() == 0:
            return
        num_indices = res_indices.size(0)
        if num_indices == 0:
            return

        max_D = res_weights.shape[1]

        uniform_device = (
            self._res_hbm_dims_equal and self._res_all_features_device_placed
        )
        self.log(
            f"[RES] gather: path={'uniform_device' if uniform_device else 'per_feature'} "
            f"rows={num_indices}"
        )

        # Shortcut, and it needs both: one width across the pool, and every
        # feature DEVICE-placed. Together they make a linear row id already BE
        # the pool row, so the index goes in unmodified. Relaxing either half
        # silently breaks that.
        if uniform_device:
            dim = self._res_hbm_dim
            torch.index_select(
                weights.view(-1, dim),
                0,
                res_indices.long(),
                out=res_weights[:num_indices, :dim],
            )
            if dim < max_D:
                res_weights[:num_indices, dim:].zero_()
            return

        # Flat because the loop slices by ELEMENT offset; on a 2-D weights_dev
        # (dev_reshape, OptimType.NONE) a slice would take rows instead.
        weights_flat = weights.flatten() if weights.dim() == 2 else weights
        feature_indices = self._res_feature_of(res_indices)
        # One index_select per run rather than per row. `unique_consecutive`,
        # not `unique`: it collapses only ADJACENT equals and keeps input order,
        # which is what lets `pos` below walk input and output together.
        unique_features, counts = torch.unique_consecutive(
            feature_indices, return_counts=True
        )
        local_indices_all = (
            res_indices - self.hash_size_cumsum[feature_indices]
        ).long()
        # The syncs are here, not in the loop: the body reads host values only.
        features: list[int] = unique_features.tolist()
        # Free: `features` is already on the host.
        non_device_features: list[int] = [
            f for f in features if f not in self._res_device_features
        ]
        if non_device_features:
            logging.error(
                f"[TBE={self.uuid}] [RES] gather: SHOULD NOT HAPPEN -- features "
                f"{non_device_features} are not DEVICE-placed, so their rows read "
                f"from the wrong offset. _res_hbm_linear_mask marks only allowlisted "
                f"DEVICE rows, so a drain cannot select them."
            )
        pos = 0
        for feature_idx, cnt in zip(features, counts.tolist()):
            dim = int(
                self._res_D_offsets_cpu[feature_idx + 1]
                - self._res_D_offsets_cpu[feature_idx]
            )
            w_start = int(self._res_weights_offsets_cpu[feature_idx])
            nrows = int(self._res_rows_per_table_cpu[feature_idx])
            table_view = weights_flat[w_start : w_start + nrows * dim].view(-1, dim)
            torch.index_select(
                table_view,
                0,
                local_indices_all[pos : pos + cnt],
                out=res_weights[pos : pos + cnt, :dim],
            )
            if dim < max_D:
                res_weights[pos : pos + cnt, dim:].zero_()
            pos += cnt

    @torch.jit.ignore
    def _register_res_hbm_buffers(self) -> None:
        """Allocate the HBM lane's per-TBE state, or turn the lane off when this
        TBE has no allowlisted DEVICE table to drain.

        The touched-row map is written during prefetch from the unfiltered
        `linearize_cache_indices` output, so every looked-up row lands there
        whatever its placement or allowlist status. Narrowing that down is the
        drain's job.
        """
        assert (
            self.enable_raw_embedding_streaming
        ), "Should not register res hbm buffers when raw embedding streaming is not enabled"

        self._validate_res_hbm_params()
        # +1: the kernel dumps indices it cannot place -- pruned rows among
        # them -- on total_hash_size, so that slot gets written and has to exist.
        linear_size = self.total_hash_size + 1
        res_hbm_linear_mask, res_hbm_table_drain_intervals = (
            self._build_res_hbm_linear_mask(linear_size)
        )
        if not bool(res_hbm_linear_mask.any()):
            self._res_hbm_streaming = False
            self._res_hbm_ships_zch_identities = False
            return
        self.register_buffer(
            "_res_rows_seen",
            torch.zeros(linear_size, device=self.current_device, dtype=torch.bool),
            persistent=False,  # RES buffer is not checkpointed
        )
        self.register_buffer(
            "_res_hbm_linear_mask",
            res_hbm_linear_mask,
            persistent=False,
        )
        # (first_row, num_rows, drain_interval) of every table in the lane.
        self._res_hbm_table_drain_intervals: list[tuple[int, int, int]] = (
            res_hbm_table_drain_intervals
        )
        self._res_drain_counter: int = 0

        # A compact runs an iteration before its rows go out; these three carry
        # it across that gap.
        self._res_compacted_rows = None
        self._res_drain_event: torch.cuda.Event = torch.cuda.Event()
        self._res_drain_count_cpu: Tensor = torch.zeros(
            1, dtype=torch.int64, pin_memory=True
        )
        # .zero_() is not redundant: is_host_mapped backs onto malloc, so the
        # flag can be born already signalled.
        self.register_buffer(
            "_res_hbm_copy_done",
            torch.ops.fbgemm.new_unified_tensor(
                torch.zeros(1, device=self.current_device, dtype=torch.int32),
                (1,),
                is_host_mapped=True,
            ).zero_(),
            persistent=False,  # RES buffer is not checkpointed
        )
        self._res_hbm_indices_buf = None
        self._res_hbm_weights_buf = None
        self._res_hbm_identities_buf = None
        # Latest hash_zch_identities per linear row, -1 if none.
        self._res_hbm_row_identities = None
        self._res_hbm_runtime_meta_buf = None
        # Latest hash_zch_runtime_meta per linear row, zeros if none.
        self._res_hbm_row_runtime_meta = None
        # One element whatever the drain size, so it is allocated here rather
        # than grown like the staging buffers above.
        self.register_buffer(
            "_res_hbm_count_buf",
            torch.ops.fbgemm.new_unified_tensor(
                torch.zeros(1, device=self.current_device, dtype=torch.int32),
                (1,),
                is_host_mapped=True,
            ),
            persistent=False,  # RES buffer is not checkpointed
        )

    @torch.jit.ignore
    def _validate_res_hbm_params(self) -> None:
        """Reject HBM lane settings that would otherwise fail silently or late."""
        table_names = self.res_params.table_names
        if len(table_names) != len(self.embedding_specs):
            raise ValueError(
                f"RES table_names must name every table in this TBE, one per "
                f"embedding_spec: got {len(table_names)} names for "
                f"{len(self.embedding_specs)} tables"
            )
        if self.res_params.res_hbm_drain_interval < 1:
            raise ValueError(
                "res_hbm_drain_interval must be >= 1, got "
                f"{self.res_params.res_hbm_drain_interval}"
            )
        drain_interval_per_table = self.res_params.res_hbm_drain_interval_per_table
        if any(
            type(drain_interval) is not int or drain_interval < 1
            for drain_interval in drain_interval_per_table.values()
        ):
            raise ValueError(
                "res_hbm_drain_interval_per_table values must be ints >= 1, got "
                f"{drain_interval_per_table}"
            )

    @torch.jit.ignore
    def _build_res_hbm_linear_mask(
        self, linear_size: int
    ) -> tuple[Tensor, list[tuple[int, int, int]]]:
        """A mask over the rows of every table RES streams, and
        `(first_row, num_rows, drain_interval)` of each of those tables.

        Streamed means DEVICE-placed AND allowlisted.
        """
        table_offsets = self.res_params.table_sizes
        table_names = self.res_params.table_names
        configured = self.res_params.res_enabled_tables
        drain_interval_per_table = self.res_params.res_hbm_drain_interval_per_table
        # Empty means all tables, as it does for the UVM-cached lane.
        allowlist = set(configured) or set(table_names)
        linear_mask = torch.zeros(
            linear_size, device=self.current_device, dtype=torch.bool
        )
        streamed_tables, streamed_rows = 0, 0
        table_drain_intervals: list[tuple[int, int, int]] = []
        for table_idx, spec in enumerate(self.embedding_specs):
            name = table_names[table_idx]
            if spec[2] != EmbeddingLocation.DEVICE or name not in allowlist:
                continue
            first_row = table_offsets[table_idx]
            num_rows = table_offsets[table_idx + 1] - first_row
            linear_mask.narrow(0, first_row, num_rows).fill_(True)
            streamed_tables += 1
            streamed_rows += num_rows
            drain_interval = drain_interval_per_table.get(
                name, self.res_params.res_hbm_drain_interval
            )
            table_drain_intervals.append((first_row, num_rows, drain_interval))
        self.log(
            f"[RES] HBM lane streams {streamed_tables} of "
            f"{len(table_names)} tables, {streamed_rows} rows; "
            f"res_enabled_tables={sorted(configured) if configured else 'ALL (empty)'}; "
            f"res_hbm_drain_interval_per_table={drain_interval_per_table}; "
            f"tables={table_names}"
        )
        return linear_mask, table_drain_intervals

    @torch.jit.ignore
    def _mark_res_hbm_rows(
        self,
        indices: Tensor,
        offsets: Tensor,
        vbe_metadata: invokers.lookup_args.VBEMetadata | None,
        hash_zch_identities: Tensor | None,
        hash_zch_runtime_meta: Tensor | None,
    ) -> None:
        """Record every row this lookup touched, with its hash_zch_identities
        and hash_zch_runtime_meta if given."""
        if not self._res_hbm_streaming:
            return
        # hash_size_cumsum, not cache_hash_size_cumsum: the latter is a
        # 1-element stub on a cacheless TBE and holds -1 for every non-cached
        # feature, which the kernel routes to the sentinel -- a whole DEVICE
        # table collapsing onto one slot. It is also the index space
        # `_res_rows_seen` is sized against.
        linearize_indices = torch.ops.fbgemm.linearize_cache_indices(
            self.hash_size_cumsum,
            indices,
            offsets,
            vbe_metadata.B_offsets if vbe_metadata is not None else None,
            vbe_metadata.max_B if vbe_metadata is not None else -1,
        )
        # index_fill_ asserts on out-of-range indices in release builds, so an
        # unclamped index kills the rank instead of writing a wrong row.
        # Reachable only under bounds_check_mode=NONE. Upper bound only: the
        # kernel already routes negatives to the sentinel. In place -- the
        # tensor is local and feeds nothing but the fill.
        linearize_indices.clamp_(max=self.total_hash_size)
        # index_fill_ rather than setitem: assigning a Python scalar into a
        # CUDA tensor forces a host sync.
        self._res_rows_seen.index_fill_(0, linearize_indices, True)
        if hash_zch_identities is None or not self._res_hbm_ships_zch_identities:
            return
        if self._res_hbm_row_identities is None:
            self._res_hbm_row_identities = torch.full_like(
                self._res_rows_seen, -1, dtype=torch.long
            )
        self._res_hbm_row_identities.index_copy_(
            0, linearize_indices, hash_zch_identities.flatten().to(torch.long)
        )
        if hash_zch_runtime_meta is None:
            return
        if self._res_hbm_row_runtime_meta is None:
            self._res_hbm_row_runtime_meta = hash_zch_runtime_meta.new_zeros(
                (self._res_rows_seen.size(0), hash_zch_runtime_meta.size(1))
            )
        self._res_hbm_row_runtime_meta.index_copy_(
            0, linearize_indices, hash_zch_runtime_meta
        )

    @torch.jit.ignore
    def _get_enabled_feature_mask_and_indices(
        self,
        linearize_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a boolean mask for which indices belong to enabled features."""
        feature_indices = torch.searchsorted(
            self.hash_size_cumsum[1:],
            linearize_indices,
            right=True,
        )
        # searchsorted returns num_features for the >= total_hash_size sentinel
        # (pruned/masked rows); clamp keeps the gather below in-range (a CUDA OOB
        # gather can silently read garbage). Real cache-hit rows are always in
        # range, and any clamped sentinel is dropped later by cache_hit_mask.
        valid_feature_indices = feature_indices.clamp(0, self._res_num_features - 1)
        # pyre-ignore[29]: res_enabled_feature_mask is a registered buffer (typed
        # Tensor | Module); tensor indexing is valid at runtime.
        enabled_mask = self.res_enabled_feature_mask[valid_feature_indices]
        return enabled_mask, feature_indices

    @torch.jit.ignore
    def _res_feature_of(self, linear_indices: torch.Tensor) -> torch.Tensor:
        """Feature id owning each linear row id, clamped to a real feature.

        `right=True` so a table's first row resolves to that table, not the one
        before. The clamp catches the pruning sentinel, which owns no feature.
        Assumes `feature_table_map` is non-decreasing, as TorchRec emits.
        """
        last_feature = self._res_num_features - 1
        return torch.searchsorted(
            self.hash_size_cumsum[1:], linear_indices, right=True
        ).clamp(0, last_feature)

    @torch.jit.ignore
    def log(self, msg: str) -> None:
        """
        Log with TBE id prefix to distinguish between multiple TBE instances
        per process

        Args:
            msg (str): The message to print

        Returns:
            None
        """
        logging.info(f"[TBE={self.uuid}] {msg}")

    def _register_nonpersistent_buffers(self, prefix: str) -> None:
        # NOTE: make TorchScript work!
        self.register_buffer(
            f"{prefix}_dev",
            torch.zeros(1, dtype=torch.int64, device=self.current_device),
            persistent=False,
        )
        self.register_buffer(
            f"{prefix}_host",
            torch.zeros(1, dtype=torch.int64, device=self.current_device),
            persistent=False,
        )
        self.register_buffer(
            f"{prefix}_uvm",
            torch.zeros(1, dtype=torch.int64, device=self.current_device),
            persistent=False,
        )
        self.register_buffer(
            f"{prefix}_placements",
            torch.zeros(1, dtype=torch.int64, device=self.current_device),
            persistent=False,
        )
        self.register_buffer(
            f"{prefix}_offsets",
            torch.zeros(1, dtype=torch.int64, device=self.current_device),
            persistent=False,
        )

    @staticmethod
    def get_table_name_for_logging(table_names: list[str] | None) -> str:
        """
        Given a list of all table names in the TBE, generate a string to
        represent them in logging. If there is more than one table, this method
        will count them than list them.

        Args:
            table_names (list[str] | None): A list of table anmes in TBE

        Returns:
            A string that represents tables in logging
        """
        if table_names is None:
            return "<Unknown>"
        # Do this because sometimes multiple shards of the same table could appear
        # in one TBE.
        table_name_set = sorted(set(table_names))
        if len(table_name_set) == 1:
            return next(iter(table_name_set))
        return f"<{len(table_name_set)} tables>: {table_name_set}"

    @staticmethod
    def get_prefetch_passes(
        multipass_prefetch_config: MultiPassPrefetchConfig | None,
        input_tensor: Tensor,
        output_tensor: Tensor,
    ) -> list[tuple[Tensor, Tensor, int]]:
        """
        Given inputs (the indices to forward), partition the input and output
        into smaller chunks and return them as a list of tuples
        (input[start_idx:end_idx], output[start_idx:end_idx], start_idx).

        The caller must guarantee that input and output have non-zero dimension
        0. The returned segments are guaranteed to completely and
        non-overlappingly cover the input tensor.

        In non-multipass-prefetch mode, it returns the input/output tensor
        itself.

        Args:
            multipass_prefetch_config (MultiPassPrefetchConfig | None):
                A config for multi-pass cache prefetch. If None, multi-pass
                prefetch is not used.

            input_tensor (Tensor): The input tensor to be partitioned

            output_tensor (Tensor): The output tensor to be partitioned

        Returns:
            A list of partitioned inputs and outputs (list[tuple[Tensor,
                Tensor, int]])
        """
        if multipass_prefetch_config is None:
            return [(input_tensor, output_tensor, 0)]
        mpp_config: MultiPassPrefetchConfig = multipass_prefetch_config

        N = input_tensor.size(0)
        if N <= mpp_config.num_passes or mpp_config.num_passes == 1:
            # One row per pass, just don't split
            return [(input_tensor, output_tensor, 0)]

        pass_size: int = max(
            (N + mpp_config.num_passes - 1) // mpp_config.num_passes,
            mpp_config.min_splitable_pass_size,
        )

        return list(
            zip(
                torch.split(input_tensor, pass_size),
                torch.split(output_tensor, pass_size),
                range(0, N, pass_size),
            )
        )

    def get_states(self, prefix: str) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """
        Get a state of a given tensor (`prefix`)

        Args:
            prefix (str): A prefix of the state to obtain

        Returns:
            A tuple of tensors corresponding to the obtained state containing

            (1) A GPU state tensor

            (2) A CPU state tensor

            (3) A UVM state tensor

            (4) A placement tensor - containing placements of embedding tables
                (torch.int32_t tensor). (0 = DEVICE, 1 = MANAGED, 2 =
                MANAGED_CACHING, 3 = HOST, 4 = MTIA)

            (5) An offset tensor - containing the relative positions of
                embedding tables in the corresponding state tensor (GPU, CPU,
                or UVM state tensor)
        """
        if not hasattr(self, f"{prefix}_physical_placements"):
            raise DoesNotHavePrefix()
        dev_param = getattr(self, f"{prefix}_dev")
        host_param = getattr(self, f"{prefix}_host")
        uvm_param = getattr(self, f"{prefix}_uvm")
        placements = getattr(self, f"{prefix}_physical_placements")
        offsets = getattr(self, f"{prefix}_physical_offsets")
        return (
            dev_param,
            host_param,
            uvm_param,
            torch.tensor(placements, dtype=torch.int32),
            torch.tensor(offsets, dtype=torch.int64),
        )

    def get_all_states(self) -> list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
        """
        Get all states in the TBE (`weights`, `momentum1`, `momentum2`,
        `prev_iter`, and `row_counter`)

        Returns:
            A list of states. Each state is a tuple of tensors (GPU state
            tensor, CPU state tensor, UVM state tensor, placement tensor and
            offset tensor)
        """
        all_states = []
        for prefix in ["weights", "momentum1", "momentum2", "prev_iter", "row_counter"]:
            try:
                all_states.append(self.get_states(prefix))
            except DoesNotHavePrefix:
                pass
        return all_states

    @torch.jit.export
    def get_cache_miss_counter(self) -> Tensor:
        """
        Get the cache miss counter. `cache_miss_counter` contains two items:

        (1) `cache_miss_forward_count` which records the total number of
            forwards which has at least one cache miss

        (2) `unique_cache_miss_count` which records to total number of unique
            (dedup) cache misses

        Returns:
            The cache miss counter
        """
        # pyre-fixme[7]: Expected `Tensor` but got `Module | Tensor`.
        return self.cache_miss_counter

    @torch.jit.export
    def get_table_wise_cache_miss(self) -> Tensor:
        """
        Get the table-wise cache miss tensor. `table_wise_cache_miss` contains
        all the cache miss count for each table in this embedding table object:

        Returns:
            The table-wise cache miss tensor
        """
        return self.table_wise_cache_miss

    # The callback function for AsyncTimer to record duration to different event
    def _report_duration(
        self,
        it_step: int,
        dur_ms: float,
        event_name: str,
    ) -> None:
        assert (
            self.stats_reporter
        ), "We should not be here. AsyncTimer only happens with reporter present."
        self.stats_reporter.report_duration(
            iteration_step=it_step,
            event_name=event_name,
            duration_ms=dur_ms,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )

    def _get_tensor_memory(self, tensor_name: str) -> int:
        """Get memory usage of a tensor in bytes."""
        if not hasattr(self, tensor_name):
            self.log(f"Tensor '{tensor_name}' not found, using 0 bytes")
            return 0
        tensor = getattr(self, tensor_name)
        return tensor.numel() * tensor.element_size()

    def _categorize_memory_by_location(
        self, tensor_names: list[str]
    ) -> tuple[int, int]:
        """Categorize memory into HBM and UVM for given tensors.

        Returns:
            (hbm_bytes, uvm_bytes)
        """
        uvm_set = set(self._uvm_tensors_log)
        hbm_bytes = 0
        uvm_bytes = 0

        for name in tensor_names:
            size = self._get_tensor_memory(name)
            if name in uvm_set:
                uvm_bytes += size
            else:
                hbm_bytes += size

        return hbm_bytes, uvm_bytes

    def _report_hbm_breakdown(
        self,
        stats_reporter: TBEStatsReporter,
        embeddings: int,
        optimizer_states: int,
        cache: int,
        total_static_sparse: int,
        ephemeral: int,
        cache_weights: int = 0,
        cache_aux: int = 0,
    ) -> None:
        """Report HBM memory breakdown to stats reporter."""
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.hbm.embeddings",
            data_bytes=embeddings,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.hbm.optimizer_states",
            data_bytes=optimizer_states,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.hbm.cache",
            data_bytes=cache,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.hbm.cache_weights",
            data_bytes=cache_weights,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.hbm.cache_aux",
            data_bytes=cache_aux,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.hbm.total_static_sparse",
            data_bytes=total_static_sparse,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.hbm.ephemeral",
            data_bytes=ephemeral,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )

    def _report_uvm_breakdown(
        self,
        stats_reporter: TBEStatsReporter,
        embeddings: int,
        optimizer_states: int,
        cache: int,
        total_static_sparse: int,
        ephemeral: int,
        cache_weights: int = 0,
        cache_aux: int = 0,
    ) -> None:
        """Report UVM memory breakdown to stats reporter."""
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.uvm.embeddings",
            data_bytes=embeddings,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.uvm.optimizer_states",
            data_bytes=optimizer_states,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.uvm.cache",
            data_bytes=cache,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.uvm.cache_weights",
            data_bytes=cache_weights,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.uvm.cache_aux",
            data_bytes=cache_aux,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.uvm.total_static_sparse",
            data_bytes=total_static_sparse,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.uvm.ephemeral",
            data_bytes=ephemeral,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )

    @torch.jit.ignore
    def _report_tbe_mem_usage(self) -> None:
        if self.stats_reporter is None:
            return

        stats_reporter: TBEStatsReporter = self.stats_reporter
        if not stats_reporter.should_report(self.step):
            return

        # Calculate total memory from all parameters and buffers (always needed)
        total_mem_usage = sum(
            p.numel() * p.element_size() for p in self.parameters()
        ) + sum(b.numel() * b.element_size() for b in self.buffers())

        # Calculate total HBM and UVM usage (always needed)
        if self.use_cpu:
            total_hbm_usage = 0
            total_uvm_usage = total_mem_usage
        else:
            total_uvm_usage = sum(
                self._get_tensor_memory(name)
                for name in self._uvm_tensors_log
                if hasattr(self, name)
            )
            total_hbm_usage = total_mem_usage - total_uvm_usage

        # Report total memory usage metrics (always reported for backward compatibility)
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.total_hbm_usage",
            data_bytes=total_hbm_usage,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )
        stats_reporter.report_data_amount(
            iteration_step=self.step,
            event_name="tbe.total_uvm_usage",
            data_bytes=total_uvm_usage,
            embedding_id=self.logging_table_name,
            tbe_id=self.uuid,
        )

        # Only report detailed breakdown for the first max_detailed_mem_breakdown_reports reportable
        # steps since static sparse memory (weights, optimizer states, cache) is constant
        if (
            self.detailed_mem_breakdown_report_count
            >= self.max_detailed_mem_breakdown_reports
        ):
            return
        self.detailed_mem_breakdown_report_count += 1

        # Tensor groups for sparse memory categorization
        weight_tensors = ["weights_dev", "weights_host", "weights_uvm"]
        optimizer_tensors = [
            "momentum1_dev",
            "momentum1_host",
            "momentum1_uvm",
            "momentum2_dev",
            "momentum2_host",
            "momentum2_uvm",
        ]
        # Cache weights tensor (the actual cached embeddings in HBM)
        cache_weight_tensors = [
            "lxu_cache_weights",
        ]
        # Cache auxiliary state tensors (metadata for cache management, excluding weights)
        # Sizes scale with hash_size or cache_slots (hash_size × clf)
        # Excludes constant-size tensors: cache_hash_size_cumsum, cache_miss_counter, etc.
        cache_aux_tensors = [
            "cache_index_table_map",  # int32, 4B × hash_size
            "lxu_cache_state",  # int64, 8B × cache_slots
            "lxu_state",  # int64, 8B × cache_slots (LRU) or hash_size (LFU)
            "lxu_cache_locking_counter",  # int32, 4B × cache_slots (only if prefetch_pipeline)
        ]

        # Calculate total memory for each component
        weights_total = sum(self._get_tensor_memory(t) for t in weight_tensors)
        optimizer_total = sum(self._get_tensor_memory(t) for t in optimizer_tensors)
        cache_weights_total = sum(
            self._get_tensor_memory(t) for t in cache_weight_tensors
        )
        cache_aux_total = sum(self._get_tensor_memory(t) for t in cache_aux_tensors)

        # Categorize memory by location (HBM vs UVM)
        if self.use_cpu:
            weights_hbm, weights_uvm = 0, weights_total
            opt_hbm, opt_uvm = 0, optimizer_total
            cache_weights_hbm, cache_weights_uvm = 0, cache_weights_total
            cache_aux_hbm, cache_aux_uvm = 0, cache_aux_total
        else:
            weights_hbm, weights_uvm = self._categorize_memory_by_location(
                weight_tensors
            )
            opt_hbm, opt_uvm = self._categorize_memory_by_location(optimizer_tensors)
            cache_weights_hbm, cache_weights_uvm = self._categorize_memory_by_location(
                cache_weight_tensors
            )
            cache_aux_hbm, cache_aux_uvm = self._categorize_memory_by_location(
                cache_aux_tensors
            )

        # Calculate ephemeral memory split between HBM and UVM
        # Total cache = cache weights + cache auxiliary state
        cache_hbm = cache_weights_hbm + cache_aux_hbm
        cache_uvm = cache_weights_uvm + cache_aux_uvm
        static_sparse_hbm = weights_hbm + opt_hbm + cache_hbm
        static_sparse_uvm = weights_uvm + opt_uvm + cache_uvm
        ephemeral_hbm = total_hbm_usage - static_sparse_hbm
        ephemeral_uvm = total_uvm_usage - static_sparse_uvm

        # Report granular memory breakdowns
        self._report_hbm_breakdown(
            stats_reporter,
            weights_hbm,
            opt_hbm,
            cache_hbm,
            static_sparse_hbm,
            ephemeral_hbm,
            cache_weights_hbm,
            cache_aux_hbm,
        )
        self._report_uvm_breakdown(
            stats_reporter,
            weights_uvm,
            opt_uvm,
            cache_uvm,
            static_sparse_uvm,
            ephemeral_uvm,
            cache_weights_uvm,
            cache_aux_uvm,
        )

    @torch.jit.ignore
    def _report_io_size_count(self, event: str, data: Tensor) -> Tensor:
        # Each forward returns its lookup output through here. Without grad, no
        # backward runs _update_cache_counter_and_locations for this batch, so
        # release the cache lines its prefetch locked here, after the lookup.
        if (
            event == "fwd_output"
            and self.prefetch_pipeline
            and not (torch.is_grad_enabled() and data.requires_grad)
            and self.lxu_cache_locations.numel() > 0
        ):
            torch.ops.fbgemm.lxu_cache_locking_counter_decrement(
                self.lxu_cache_locking_counter, self.lxu_cache_locations
            )
        if self.stats_reporter is None:
            return data
        stats_reporter: TBEStatsReporter = self.stats_reporter
        if stats_reporter.should_report(self.step):
            stats_reporter.report_data_amount(
                iteration_step=self.step,
                event_name=f"tbe.{event}_size",
                data_bytes=data.element_size() * data.numel(),
                embedding_id=self.logging_table_name,
                tbe_id=self.uuid,
            )
            stats_reporter.report_data_amount(
                iteration_step=self.step,
                event_name=f"tbe.{event}_count",
                data_bytes=data.numel(),
                embedding_id=self.logging_table_name,
                tbe_id=self.uuid,
            )
        return data

    @torch.jit.ignore
    def _generate_vbe_metadata(
        self,
        offsets: Tensor,
        batch_size_per_feature_per_rank: list[list[int]] | None,
        vbe_output: Tensor | None = None,
        vbe_output_offsets: Tensor | None = None,
        compute_row_metadata: bool = False,
    ) -> invokers.lookup_args.VBEMetadata:
        # Blocking D2H copy, but only runs at first call
        self.feature_dims = self.feature_dims.cpu()
        if batch_size_per_feature_per_rank is not None:
            assert self.optimizer in (
                OptimType.EXACT_ROWWISE_ADAGRAD,
                OptimType.EXACT_SGD,
                OptimType.ENSEMBLE_ROWWISE_ADAGRAD,
                OptimType.EMAINPLACE_ROWWISE_ADAGRAD,
                OptimType.NONE,
                OptimType.ADAM,
                OptimType.ROWWISE_RMSPROP_AR,
            ), (
                "Variable batch size TBE support is enabled for "
                "OptimType.EXACT_ROWWISE_ADAGRAD,EXACT_SGD, "
                "ENSEMBLE_ROWWISE_ADAGRAD, ROWWISE_RMSPROP_AR, NONE, and ADAM only"
            )
        return generate_vbe_metadata(
            offsets,
            batch_size_per_feature_per_rank,
            self.pooling_mode,
            self.feature_dims,
            self.current_device,
            vbe_output,
            vbe_output_offsets,
            compute_row_metadata=compute_row_metadata,
            D_offsets=self.D_offsets,
            max_D=self.max_D,
            info_B_num_bits=self.info_B_num_bits,
        )

    @torch.jit.ignore
    def _feature_is_enabled(self, feature: FeatureGateName) -> bool:
        # Define proxy method so that it can be marked with @torch.jit.ignore
        # This allows models using this class to compile correctly
        return FeatureGate.is_enabled(feature)

    # pyre-fixme[2]: For 1st argument expected not ANY
    def writeback_hook(self, module: Any, grad: tuple[Tensor]) -> tuple[Tensor]:
        return writeback_gradient(
            grad,
            self._indices,
            self._offsets,
            self.feature_table_map,
            self._writeback_first_feature_only,
            self.is_nobag,
            self._writeback_precomputed_index,
        )

    @torch.jit.ignore
    def enable_none_fp32_gradients(self) -> None:
        """Keep the FP32 gradient of the ``OptimType.NONE`` backward.

        The backward accumulates row gradients in FP32. By default autograd
        casts that gradient to the weight dtype. After this call,
        half-precision weights receive the FP32 gradient instead, so an
        external optimizer does not lose small row gradients to FP16 rounding.
        """
        if self.optimizer != OptimType.NONE:
            raise ValueError("FP32 gradients require OptimType.NONE")
        self.weights_dev.grad_dtype = None

    @torch.jit.ignore
    def enable_none_deferred_unique_count(self) -> None:
        """Avoid the per-lookup host sync of the ``OptimType.NONE`` path.

        The lookup sizes the sparse gradient for an upper bound of unique rows
        and counts the exact number on the device. Once backward accumulates
        that gradient, a hook trims it to its valid rows (the first ``count``
        rows, sorted, exactly what the exact allocation would hold), so
        ``weights_dev.grad`` never exposes the unused tail.
        """
        if self.optimizer != OptimType.NONE:
            raise ValueError("deferred unique counts require OptimType.NONE")
        if not self._none_state.enabled:
            self._none_state.enabled = True
            self.weights_dev.register_post_accumulate_grad_hook(self._trim_none_grad)

    @torch.jit.ignore
    def _count_none_unique_indices(
        self,
        indices: Tensor,
        offsets: Tensor,
        vbe_metadata: invokers.lookup_args.VBEMetadata | None,
    ) -> tuple[int, Tensor | None]:
        linear_indices = torch.ops.fbgemm.linearize_cache_indices(
            self.hash_size_cumsum,
            indices,
            offsets,
            vbe_metadata.B_offsets if vbe_metadata is not None else None,
            vbe_metadata.max_B if vbe_metadata is not None else -1,
        )
        if self._none_state.enabled:
            # Allocate the sparse gradient for every row that can appear
            # and resolve the exact count on the device; the consumer of
            # the gradient reads it after backward instead of syncing here.
            return min(indices.numel(), self.total_hash_size), linear_indices
        return int(linear_indices.unique().numel()), None

    @torch.jit.ignore
    def _start_none_unique_count(
        self, linear_indices: Tensor
    ) -> tuple[Tensor, torch.cuda.Event]:
        presence = torch.zeros(
            self.total_hash_size + 1, dtype=torch.uint8, device=linear_indices.device
        )
        # linearize_cache_indices maps invalid indices to total_hash_size.
        presence.index_fill_(0, linear_indices, 1)
        count = presence.narrow(0, 0, self.total_hash_size).sum()
        if self._none_state.free_count_slots:
            slot = self._none_state.free_count_slots.pop()
        else:
            slot = torch.empty((), dtype=torch.int64, pin_memory=True)
        slot.copy_(count, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        return slot, event

    @torch.jit.ignore
    def _register_none_count_hook(
        self,
        output: Tensor,
        linear_indices: Tensor,
        allocated_rows: int,
    ) -> None:
        slot, event = self._start_none_unique_count(linear_indices)

        def _mark_ready(grad: Tensor) -> None:
            self._none_state.ready_counts.append((slot, event, allocated_rows))

        output.register_hook(_mark_ready)

    @torch.jit.ignore
    def _trim_none_grad(self, param: Tensor) -> None:
        grad = param.grad
        state = self._none_state
        if grad is None or not grad.is_sparse or not state.ready_counts:
            return

        def newest_count(rows: int) -> int | None:
            # The newest count belongs to the backward that just accumulated;
            # an older count with the same allocation never reached the
            # gradient (e.g. torch.autograd.grad) and must not be used.
            return next(
                (
                    i
                    for i in range(len(state.ready_counts) - 1, -1, -1)
                    if state.ready_counts[i][2] == rows
                ),
                None,
            )

        nnz = grad._nnz()
        kept = state.trimmed_rows
        added = nnz - kept
        match = newest_count(added)
        if match is None:
            # The gradient was reset without discard_none_unique_counts().
            kept, added = 0, nnz
            match = newest_count(nnz)
        if match is None:
            raise RuntimeError(
                f"no deferred unique count matches {added} accumulated gradient rows"
            )
        slot, event, _ = state.ready_counts[match]
        # Counts older than the match will never be trimmed; recycle their slots.
        state.free_count_slots.extend(s for s, _, _ in state.ready_counts[:match])
        del state.ready_counts[: match + 1]
        event.synchronize()
        unique_rows = int(slot.item())
        state.free_count_slots.append(slot)
        if unique_rows > added:
            raise RuntimeError(f"unique rows {unique_rows} exceed allocation {added}")
        indices = grad._indices()
        values = grad._values()
        new_indices = indices.narrow(1, kept, unique_rows)
        new_values = values.narrow(0, kept, unique_rows)
        if unique_rows > 1:
            rows = new_indices[0]
            torch._assert_async(
                (rows[1:] > rows[:-1]).all()
                & (rows[0] >= 0)
                & (rows[-1] < self.total_hash_size)
            )
        if kept > 0:
            new_indices = torch.cat([indices.narrow(1, 0, kept), new_indices], dim=1)
            new_values = torch.cat([values.narrow(0, 0, kept), new_values], dim=0)
        param.grad = torch.sparse_coo_tensor(
            new_indices, new_values, grad.shape, is_coalesced=kept == 0
        )
        state.trimmed_rows = kept + unique_rows

    @torch.jit.ignore
    def discard_none_unique_counts(self) -> None:
        """Forget deferred counts and trim state when the gradient is reset."""
        self._none_state.free_count_slots.extend(
            slot for slot, _, _ in self._none_state.ready_counts
        )
        self._none_state.ready_counts.clear()
        self._none_state.trimmed_rows = 0

    def forward(  # noqa: C901
        self,
        indices: Tensor,
        offsets: Tensor,
        per_sample_weights: Tensor | None = None,
        feature_requires_grad: Tensor | None = None,
        batch_size_per_feature_per_rank: list[list[int]] | None = None,
        total_unique_indices: int | None = None,
        hash_zch_identities: Tensor | None = None,
        hash_zch_runtime_meta: Tensor | None = None,
        vbe_output: Tensor | None = None,
        vbe_output_offsets: Tensor | None = None,
    ) -> Tensor:
        """
        The forward pass function that

        (1) Performs input bound checking

        (2) Generates necessary variable batch size embedding (VBE) metadata (if
            VBE is used)

        (3) Prefetches data from UVM to cache (if
            `EmbeddingLocation.MANAGED_CACHING` is used and the user has not
            explicitly prefetched data)

        (4) Performs the embedding table lookup by invoking a corresponding
            Autograd function (based on the chosen optimizer)

        Args:
            indices (Tensor): A 1D-tensor that contains indices to be looked up
                from all embedding table

            offsets (Tensor): A 1D-tensor that conatins offsets of indices.
                Shape `(B * T + 1)` where `B` = batch size and `T` = the number
                of features.  `offsets[t * B + b + 1] - offsets[t * B + b]` is
                the length of bag `b` of feature `t`

            per_sample_weights (Tensor | None): An optional 1D-float-tensor that
                contains per sample weights. If None, **unweighted** embedding
                lookup will be perform. Otherwise, **weighted** will be used. The
                length of this tensor must be the same as the length of the
                `indices` tensor.  The value of `per_sample_weights[i]` will be
                used to multiply with every element in the looked up row
                `indices[i]`, where `0 <= i < len(per_sample_weights)`.

            feature_requires_grad (Tensor | None): An optional 1D-tensor for
                indicating if `per_sample_weights` requires gradient. The
                length of the tensor must be equal to the number of features

            batch_size_per_feature_per_rank (list[list[int]] | None): An
                optional 2D-tensor that contains batch sizes for every rank and
                every feature. If None, TBE assumes that **every feature has the
                same batch size** and computes the batch size from the `offsets`
                shape. Otherwise, TBE assumes that different features can have
                different batch sizes and uses the **variable batch size
                embedding look up mode (VBE)**. Shape (number of features,
                number of ranks). `batch_size_per_feature_per_rank[f][r]`
                represents the batch size of feature `f` and rank `r`

            total_unique_indices (int | None): An optional integer that
                represents the total number of unique indices. This value must
                be set when using `OptimType.NONE`. This is because TBE
                requires this information for allocating the weight gradient
                tensor in the backward pass.
            hash_zch_identities (Tensor | None): The original raw IDs before
                remapping to ZCH (Zero-Collision Hash) table slots. This tensor is
                populated when using Multi-Probe Zero Collision Hash (MPZCH) modules
                and is required for Raw Embedding Streaming (RES) to maintain
                consistency between training and inference.
            vbe_output (Tensor | None): An optional 2-D tensor of size that
                contains output for TBE VBE. The shape of the tensor is
                [1, total_vbe_output_size] where total_vbe_output_size is the
                output size across all ranks and all embedding tables.
                If this tensor is not None, the TBE VBE forward output is written
                to this tensor at the locations specified by `vbe_output_offsets`.
            vbe_output_offsets (Tensor | None): An optional 2-D tensor that
                contains VBE output offsets to `vbe_output`. The shape of the
                tensor is [num_ranks, num_features].
                vbe_output_offsets[r][f] represents the starting offset for rank `r`
                and feature `f`.
        Returns:
            A 2D-tensor containing looked up data. Shape `(B, total_D)` where `B` =
            batch size and `total_D` = the sum of all embedding dimensions in the
            table

        Example:

            >>> import torch
            >>>
            >>> from fbgemm_gpu.split_table_batched_embeddings_ops_common import (
            >>>    EmbeddingLocation,
            >>> )
            >>> from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
            >>>    SplitTableBatchedEmbeddingBagsCodegen,
            >>>    ComputeDevice,
            >>> )
            >>>
            >>> # Two tables
            >>> embedding_specs = [
            >>>     (3, 8, EmbeddingLocation.DEVICE, ComputeDevice.CUDA),
            >>>     (5, 4, EmbeddingLocation.MANAGED, ComputeDevice.CUDA)
            >>> ]
            >>>
            >>> tbe = SplitTableBatchedEmbeddingBagsCodegen(embedding_specs)
            >>> tbe.init_embedding_weights_uniform(-1, 1)
            >>>
            >>> print(tbe.split_embedding_weights())
            [tensor([[-0.9426,  0.7046,  0.4214, -0.0419,  0.1331, -0.7856, -0.8124, -0.2021],
                    [-0.5771,  0.5911, -0.7792, -0.1068, -0.6203,  0.4813, -0.1677,  0.4790],
                    [-0.5587, -0.0941,  0.5754,  0.3475, -0.8952, -0.1964,  0.0810, -0.4174]],
                   device='cuda:0'), tensor([[-0.2513, -0.4039, -0.3775,  0.3273],
                    [-0.5399, -0.0229, -0.1455, -0.8770],
                    [-0.9520,  0.4593, -0.7169,  0.6307],
                    [-0.1765,  0.8757,  0.8614,  0.2051],
                    [-0.0603, -0.9980, -0.7958, -0.5826]], device='cuda:0')]


            >>> # Batch size = 3
            >>> indices = torch.tensor([0, 1, 2, 0, 1, 2, 0, 3, 1, 4, 2, 0, 0],
            >>>                        device="cuda",
            >>>                        dtype=torch.long)
            >>> offsets = torch.tensor([0, 2, 5, 7, 9, 12, 13],
            >>>                        device="cuda",
            >>>                        dtype=torch.long)
            >>>
            >>> output = tbe(indices, offsets)
            >>>
            >>> # Batch size = 3, total embedding dimension = 12
            >>> print(output.shape)
            torch.Size([3, 12])

            >>> print(output)
            tensor([[-1.5197,  1.2957, -0.3578, -0.1487, -0.4873, -0.3044, -0.9801,  0.2769,
                     -0.7164,  0.8528,  0.7159, -0.6719],
                    [-2.0784,  1.2016,  0.2176,  0.1988, -1.3825, -0.5008, -0.8991, -0.1405,
                     -1.2637, -0.9427, -1.8902,  0.3754],
                    [-1.5013,  0.6105,  0.9968,  0.3057, -0.7621, -0.9821, -0.7314, -0.6195,
                     -0.2513, -0.4039, -0.3775,  0.3273]], device='cuda:0',
                   grad_fn=<CppNode<SplitLookupFunction_sgd_Op>>)

        """
        (
            indices,
            offsets,
            per_sample_weights,
            vbe_metadata,
        ) = self.prepare_inputs(
            indices,
            offsets,
            per_sample_weights,
            batch_size_per_feature_per_rank,
            force_cast_input_types=True,
            prefetch_pipeline=False,
            vbe_output=vbe_output,
            vbe_output_offsets=vbe_output_offsets,
        )

        # Only enable VBE if batch_size_per_feature_per_rank is not None
        assert not (
            batch_size_per_feature_per_rank is not None
            and self.use_writeback_bwd_prehook
        ), "VBE is not supported with writeback_bwd_prehook"

        # Print input stats if enable (for debugging purpose only)
        self._debug_print_input_stats(indices, offsets, per_sample_weights)

        # Extract and Write input stats if enable
        if self._report_input_params is not None:
            self._report_input_params(
                feature_rows=self.rows_per_table,
                feature_dims=self.feature_dims,
                iteration=self.iter_cpu.item() if hasattr(self, "iter_cpu") else 0,
                indices=indices,
                offsets=offsets,
                op_id=self.uuid,
                per_sample_weights=per_sample_weights,
                batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
                embedding_specs=[(s[0], s[1]) for s in self.embedding_specs],
                feature_table_map=self.feature_table_map,
            )

        if not is_torchdynamo_compiling():
            # Mutations of nn.Module attr forces dynamo restart of Analysis which increases compilation time

            # Storing tensors for linear_cache_indices recomputation
            self._indices = indices
            self._offsets = offsets
            # Precompute writeback dedup indices (training-only, not TorchScript-compatible).
            if (
                not torch.jit.is_scripting()
                and self.use_writeback_bwd_prehook
                and self._precompute_writeback
            ):
                self._writeback_precomputed_index = compute_writeback_indices_dispatch(
                    indices,
                    offsets,
                    self.feature_table_map,
                    self._writeback_first_feature_only,
                    self.is_nobag,
                )
            self._vbe_B_offsets = vbe_metadata.B_offsets
            self._vbe_max_B = vbe_metadata.max_B

            self.step += 1
            self._report_io_size_count("fwd_input", indices)
            self._report_tbe_mem_usage()

            if self.tbe_input_multiplexer is not None:
                tbe_input_multiplexer: TBEInputMultiplexer = self.tbe_input_multiplexer
                if tbe_input_multiplexer.should_run(self.step):
                    tbe_input_multiplexer.run(
                        tbe_input_info=TBEInputInfo(
                            indices, offsets, batch_size_per_feature_per_rank
                        )
                    )

        if len(self.timesteps_prefetched) == 0:
            # In forward, we don't enable multi-pass prefetch as we want the process
            # to be as fast as possible and memory usage doesn't matter (will be recycled
            # by dense fwd/bwd)
            self._prefetch(
                indices,
                offsets,
                vbe_metadata,
                multipass_prefetch_config=None,
                hash_zch_identities=hash_zch_identities,
                hash_zch_runtime_meta=hash_zch_runtime_meta,
            )

        if len(self.timesteps_prefetched) > 0:
            self.timesteps_prefetched.pop(0)

        self.lxu_cache_locations = (
            self.lxu_cache_locations_empty
            if len(self.lxu_cache_locations_list) == 0
            else self.lxu_cache_locations_list.pop(0)
        )
        common_args = invokers.lookup_args.CommonArgs(
            placeholder_autograd_tensor=self.placeholder_autograd_tensor,
            # pyre-fixme[6]: For 2nd argument expected `Tensor` but got
            #  `Module | Tensor`.
            dev_weights=self.weights_dev,
            # pyre-fixme[6]: For 3rd argument expected `Tensor` but got
            #  `Module | Tensor`.
            host_weights=self.weights_host,
            # pyre-fixme[6]: For 4th argument expected `Tensor` but got
            #  `Module | Tensor`.
            uvm_weights=self.weights_uvm,
            # pyre-fixme[6]: For 5th argument expected `Tensor` but got
            #  `Module | Tensor`.
            lxu_cache_weights=self.lxu_cache_weights,
            # pyre-fixme[6]: For 6th argument expected `Tensor` but got
            #  `Module | Tensor`.
            weights_placements=self.weights_placements,
            # pyre-fixme[6]: For 7th argument expected `Tensor` but got
            #  `Module | Tensor`.
            weights_offsets=self.weights_offsets,
            D_offsets=self.D_offsets,
            total_D=self.total_D,
            max_D=self.max_D,
            hash_size_cumsum=self.hash_size_cumsum,
            total_hash_size_bits=self.total_hash_size_bits,
            indices=indices,
            offsets=offsets,
            pooling_mode=self.pooling_mode,
            indice_weights=per_sample_weights,
            feature_requires_grad=feature_requires_grad,
            lxu_cache_locations=self.lxu_cache_locations,
            # Pass the stats of the prefetch that produced lxu_cache_locations,
            # since only that information is relevant for the current iteration
            uvm_cache_stats=self._pop_prefetched_uvm_cache_stats(
                self.lxu_cache_locations
            ),
            output_dtype=self.output_dtype,
            vbe_metadata=vbe_metadata,
            is_experimental=self.is_experimental,
            use_uniq_cache_locations_bwd=self.use_uniq_cache_locations_bwd,
            use_homogeneous_placements=self.use_homogeneous_placements,
            learning_rate_tensor=self.learning_rate_tensor,
            info_B_num_bits=self.info_B_num_bits,
            info_B_mask=self.info_B_mask,
        )

        if self.optimizer == OptimType.NONE:
            deferred_indices: Tensor | None = None
            if total_unique_indices is None:
                total_unique_indices, deferred_indices = (
                    self._count_none_unique_indices(indices, offsets, vbe_metadata)
                )
            assert (
                total_unique_indices is not None
                and total_unique_indices <= indices.numel()
            ), f"OptimType.NONE requires total_unique_indices. Please pass it or check the value (total_unique_indices = {total_unique_indices})"
            output = invokers.lookup_none.invoke(
                common_args, self.optimizer_args, total_unique_indices
            )
            if deferred_indices is not None and output.requires_grad:
                self._register_none_count_hook(
                    output, deferred_indices, total_unique_indices
                )
            return self._report_io_size_count("fwd_output", output)
        elif self.optimizer == OptimType.EXACT_SGD:
            return self._report_io_size_count(
                "fwd_output",
                invokers.lookup_sgd.invoke(common_args, self.optimizer_args),
            )

        momentum1 = invokers.lookup_args.Momentum(
            # pyre-fixme[6]: For 1st argument expected `Tensor` but got
            #  `Module | Tensor`.
            dev=self.momentum1_dev,
            # pyre-fixme[6]: For 2nd argument expected `Tensor` but got
            #  `Module | Tensor`.
            host=self.momentum1_host,
            # pyre-fixme[6]: For 3rd argument expected `Tensor` but got
            #  `Module | Tensor`.
            uvm=self.momentum1_uvm,
            # pyre-fixme[6]: For 4th argument expected `Tensor` but got
            #  `Module | Tensor`.
            offsets=self.momentum1_offsets,
            # pyre-fixme[6]: For 5th argument expected `Tensor` but got
            #  `Module | Tensor`.
            placements=self.momentum1_placements,
        )

        if self.optimizer == OptimType.LARS_SGD:
            return self._report_io_size_count(
                "fwd_output",
                invokers.lookup_lars_sgd.invoke(
                    common_args, self.optimizer_args, momentum1
                ),
            )
        if self.optimizer == OptimType.EXACT_ADAGRAD:
            return self._report_io_size_count(
                "fwd_output",
                invokers.lookup_adagrad.invoke(
                    common_args, self.optimizer_args, momentum1
                ),
            )

        momentum2 = invokers.lookup_args.Momentum(
            # pyre-fixme[6]: For 1st argument expected `Tensor` but got
            #  `Module | Tensor`.
            dev=self.momentum2_dev,
            # pyre-fixme[6]: For 2nd argument expected `Tensor` but got
            #  `Module | Tensor`.
            host=self.momentum2_host,
            # pyre-fixme[6]: For 3rd argument expected `Tensor` but got
            #  `Module | Tensor`.
            uvm=self.momentum2_uvm,
            # pyre-fixme[6]: For 4th argument expected `Tensor` but got
            #  `Module | Tensor`.
            offsets=self.momentum2_offsets,
            # pyre-fixme[6]: For 5th argument expected `Tensor` but got
            #  `Module | Tensor`.
            placements=self.momentum2_placements,
        )

        # Although self.iter_cpu is created on CPU. It might be transferred to
        # GPU by the user. So, we need to transfer it to CPU explicitly. This
        # should be done only once.
        self.iter_cpu = self.iter_cpu.cpu()

        # Sync with loaded state
        if (
            not is_torchdynamo_compiling()
        ):  # wrap to make it compatible with PT2 compile
            if self.iter_cpu.item() == 0:
                self.iter_cpu.fill_(self.iter.cpu().item())
        # Increment the iteration counter
        iter_int = int(self.iter_cpu.add_(1).item())  # used for local computation
        self.iter.add_(1)  # used for checkpointing

        row_counter = invokers.lookup_args.Momentum(
            # pyre-fixme[6]: For 1st argument expected `Tensor` but got
            #  `Module | Tensor`.
            dev=self.row_counter_dev,
            # pyre-fixme[6]: For 2nd argument expected `Tensor` but got
            #  `Module | Tensor`.
            host=self.row_counter_host,
            # pyre-fixme[6]: For 3rd argument expected `Tensor` but got
            #  `Module | Tensor`.
            uvm=self.row_counter_uvm,
            # pyre-fixme[6]: For 4th argument expected `Tensor` but got
            #  `Module | Tensor`.
            offsets=self.row_counter_offsets,
            # pyre-fixme[6]: For 5th argument expected `Tensor` but got
            #  `Module | Tensor`.
            placements=self.row_counter_placements,
        )

        if self.optimizer == OptimType.ADAM:
            return self._report_io_size_count(
                "fwd_output",
                invokers.lookup_adam.invoke(
                    common_args,
                    self.optimizer_args,
                    momentum1,
                    momentum2,
                    iter_int,
                    row_counter=(
                        row_counter if self.use_rowwise_bias_correction else None
                    ),
                ),
            )
        if self.optimizer == OptimType.PARTIAL_ROWWISE_ADAM:
            return self._report_io_size_count(
                "fwd_output",
                invokers.lookup_partial_rowwise_adam.invoke(
                    common_args,
                    self.optimizer_args,
                    momentum1,
                    momentum2,
                    iter_int,
                ),
            )
        if self.optimizer == OptimType.LAMB:
            return self._report_io_size_count(
                "fwd_output",
                invokers.lookup_lamb.invoke(
                    common_args,
                    self.optimizer_args,
                    momentum1,
                    momentum2,
                    iter_int,
                ),
            )
        if self.optimizer == OptimType.PARTIAL_ROWWISE_LAMB:
            return self._report_io_size_count(
                "fwd_output",
                invokers.lookup_partial_rowwise_lamb.invoke(
                    common_args,
                    self.optimizer_args,
                    momentum1,
                    momentum2,
                    iter_int,
                ),
            )

        prev_iter = invokers.lookup_args.Momentum(
            # pyre-fixme[6]: For 1st argument expected `Tensor` but got
            #  `Module | Tensor`.
            dev=self.prev_iter_dev,
            # pyre-fixme[6]: For 2nd argument expected `Tensor` but got
            #  `Module | Tensor`.
            host=self.prev_iter_host,
            # pyre-fixme[6]: For 3rd argument expected `Tensor` but got
            #  `Module | Tensor`.
            uvm=self.prev_iter_uvm,
            # pyre-fixme[6]: For 4th argument expected `Tensor` but got
            #  `Module | Tensor`.
            offsets=self.prev_iter_offsets,
            # pyre-fixme[6]: For 5th argument expected `Tensor` but got
            #  `Module | Tensor`.
            placements=self.prev_iter_placements,
        )

        if self.optimizer == OptimType.ROWWISE_RMSPROP_AR:
            return self._report_io_size_count(
                "fwd_output",
                invokers.lookup_rowwise_rmsprop_ar.invoke(
                    common_args,
                    self.optimizer_args,
                    momentum1,
                    prev_iter,
                    iter_int,
                    row_counter=row_counter if self._use_falr else None,
                    mixed_D=self.mixed_D,
                ),
            )

        if self.optimizer == OptimType.EMAINPLACE_ROWWISE_ADAGRAD:
            with torch.no_grad():
                if self.training:
                    self.ema_inplace(self._emainplace_mode)
            return self._report_io_size_count(
                "fwd_output",
                invokers.lookup_rowwise_adagrad.invoke(
                    common_args,
                    self.optimizer_args,
                    momentum1,
                ),
            )

        if self.optimizer == OptimType.ENSEMBLE_ROWWISE_ADAGRAD:
            assert self._feature_is_enabled(
                FeatureGateName.TBE_ENSEMBLE_ROWWISE_ADAGRAD
            ), "ENSEMBLE_ROWWISE_ADAGRAD is an inactive or deprecated feature!"
            with torch.no_grad():
                if self.training:
                    self.ensemble_and_swap(self._ensemble_mode)
            return self._report_io_size_count(
                "fwd_output",
                invokers.lookup_rowwise_adagrad.invoke(
                    common_args,
                    self.optimizer_args,
                    momentum1,
                ),
            )

        if self._used_rowwise_adagrad_with_counter:
            if (
                self._max_counter_update_freq > 0
                and iter_int % self._max_counter_update_freq == 0
            ):
                row_counter_dev = self.row_counter_dev.detach()
                if row_counter_dev.numel() > 0:
                    self.max_counter[0] = torch.max(row_counter_dev).cpu().item() + 1
                else:
                    self.max_counter[0] = 1

        if self.optimizer == OptimType.EXACT_ROWWISE_ADAGRAD:
            if self._used_rowwise_adagrad_with_counter:
                return self._report_io_size_count(
                    "fwd_output",
                    invokers.lookup_rowwise_adagrad_with_counter.invoke(
                        common_args,
                        self.optimizer_args,
                        momentum1,
                        prev_iter,
                        row_counter,
                        iter_int,
                        self.max_counter.item(),
                        mixed_D=self.mixed_D,
                    ),
                )
            elif self._used_rowwise_adagrad_with_global_weight_decay:
                apply_global_weight_decay = (
                    iter_int >= self.gwd_start_iter and self.training
                )
                return self._report_io_size_count(
                    "fwd_output",
                    invokers.lookup_rowwise_adagrad.invoke(
                        common_args,
                        self.optimizer_args,
                        momentum1,
                        iter=iter_int,
                        apply_global_weight_decay=apply_global_weight_decay,
                        # pyre-fixme[6]: For 6th argument expected
                        #  `Tensor | None` but got `Module | Tensor`.
                        prev_iter_dev=self.prev_iter_dev,
                        gwd_lower_bound=self.gwd_lower_bound,
                        mixed_D=self.mixed_D,
                    ),
                )
            else:
                return self._report_io_size_count(
                    "fwd_output",
                    invokers.lookup_rowwise_adagrad.invoke(
                        common_args,
                        self.optimizer_args,
                        momentum1,
                        mixed_D=self.mixed_D,
                    ),
                )

        raise ValueError(f"Invalid OptimType: {self.optimizer}")

    def ema_inplace(self, emainplace_mode: dict[str, float]) -> None:
        """
        Perform ema operations on the full sparse embedding tables.
        We organize the sparse table, in the following way.

        Emb_table:
         -------------------------------------------------
         -                        --                     -
         -        Fast part       --      Slow part      -
         -    (RL) main part      --      target part    -
         -                        --                     -
         -------------------------------------------------

         In every "step_ema" step, we perform
            slow_part += coef_ema * (fast_part - slow_part)
        """
        iter_int = int(self.iter_cpu.item())
        if iter_int % int(emainplace_mode["step_ema"]) == 0 and iter_int >= int(
            emainplace_mode["step_start"]
        ):
            weights = self.split_embedding_weights()
            for table_i, (_, dim, _, _) in enumerate(self.embedding_specs):
                assert (
                    dim & 1 == 0
                ), f"table dimension {dim} is odd, not supported for ema_inplace_rowwise_adagrad"  # make sure that the dimension is even
                weights[table_i][:, dim // 2 :].data.lerp_(
                    weights[table_i][:, : dim // 2].data,
                    emainplace_mode["step_ema_coef"],
                )

    def ensemble_and_swap(self, ensemble_mode: dict[str, float]) -> None:
        """
        Perform ensemble and swap operations on the full sparse embedding tables.

        Returns:
            Sparse embedding weights and optimizer states will be updated in-place.
        """
        iter_int = int(self.iter_cpu.item())
        should_ema = iter_int % int(ensemble_mode["step_ema"]) == 0
        should_swap = iter_int % int(ensemble_mode["step_swap"]) == 0
        if should_ema or should_swap:
            weights = self.split_embedding_weights()
            states = self.split_optimizer_states()
            coef_ema = (
                0.0
                if iter_int <= int(ensemble_mode["step_start"])
                else ensemble_mode["step_ema_coef"]
            )
            for i in range(len(self.embedding_specs)):
                # 0) copying weights from gpu to cpu
                weights_cpu = weights[i].to(
                    dtype=states[i][1].dtype, device=states[i][1].device
                )
                # 1) ema step
                if should_ema:
                    states[i][1].lerp_(weights_cpu, 1.0 - coef_ema)
                # 2) swap step
                if should_swap:
                    weights[i].copy_(states[i][1], non_blocking=True)
                # 3) post-processing step
                if should_ema:
                    if int(ensemble_mode["step_mode"]) == 0:  # embedding scaling
                        states[i][1].mul_(0.0)
                #  elif int(ensemble_mode["step_mode"]) == 2:  pure ema

    def reset_uvm_cache_stats(self) -> None:
        assert (
            self.gather_uvm_cache_stats
        ), "gather_uvm_cache_stats should be set to true to access uvm cache stats."
        self.uvm_cache_stats.zero_()
        self.local_uvm_cache_stats.zero_()

    def get_uvm_cache_stats(self, use_local_cache: bool = False) -> Tensor:
        assert (
            self.gather_uvm_cache_stats
        ), "gather_uvm_cache_stats should be set to true to access uvm cache stats."
        return self.local_uvm_cache_stats if use_local_cache else self.uvm_cache_stats

    def _get_uvm_cache_print_state(self, use_local_cache: bool = False) -> list[float]:
        snapshot = self.get_uvm_cache_stats(use_local_cache)
        if use_local_cache:
            return snapshot.tolist()

        # Stats are accumulated over multiple steps.  Compute delta, and update state.
        delta = snapshot - self.last_uvm_cache_print_state
        self.last_uvm_cache_print_state = snapshot.clone()
        return delta.tolist()

    @torch.jit.ignore
    def print_uvm_cache_stats(self, use_local_cache: bool = False) -> None:
        # TODO: Create a separate reporter class to unify the stdlog reporting
        uvm_cache_stats: list[float] = self._get_uvm_cache_print_state(use_local_cache)
        N = max(1, uvm_cache_stats[0])
        m = {
            "N_called": uvm_cache_stats[UVMCacheStatsIndex.num_calls],
            "requested_indices": uvm_cache_stats[
                UVMCacheStatsIndex.num_requested_indices
            ]
            / N,
            "unique_indices": uvm_cache_stats[UVMCacheStatsIndex.num_unique_indices]
            / N,
            "unique_misses": uvm_cache_stats[UVMCacheStatsIndex.num_unique_misses] / N,
            "conflict_unique_misses": uvm_cache_stats[
                UVMCacheStatsIndex.num_conflict_unique_misses
            ]
            / N,
            "conflict_misses": uvm_cache_stats[UVMCacheStatsIndex.num_conflict_misses]
            / N,
        }
        if uvm_cache_stats[1]:
            m.update(
                {
                    "unique indices / requested indices": uvm_cache_stats[
                        UVMCacheStatsIndex.num_unique_indices
                    ]
                    / uvm_cache_stats[UVMCacheStatsIndex.num_requested_indices],
                    "unique misses / requested indices": uvm_cache_stats[
                        UVMCacheStatsIndex.num_unique_misses
                    ]
                    / uvm_cache_stats[UVMCacheStatsIndex.num_requested_indices],
                }
            )
        self.log(f"uvm_cache_stats={m}")

    @torch.jit.ignore
    def _report_uvm_cache_stats(self) -> None:
        if self.stats_reporter is None:
            return
        stats_reporter: TBEStatsReporter = self.stats_reporter
        passed_steps = self.step - self.last_reported_step
        if passed_steps == 0:
            return
        if not stats_reporter.should_report(self.step):
            return

        uvm_cache_stats: list[float] = self.get_uvm_cache_stats(
            use_local_cache=False
        ).tolist()
        self.last_reported_step = self.step

        if len(self.last_reported_uvm_stats) == 0:
            self.last_reported_uvm_stats = [0.0] * len(uvm_cache_stats)
        uvm_cache_stats_delta: list[float] = [0.0] * len(uvm_cache_stats)
        for i in range(len(uvm_cache_stats)):
            uvm_cache_stats_delta[i] = (
                uvm_cache_stats[i] - self.last_reported_uvm_stats[i]
            )
        self.last_reported_uvm_stats = uvm_cache_stats

        # pyre-fixme[29]: `(self: TensorBase) -> int | Module | Tensor` is not
        #  a function.
        element_size = self.lxu_cache_weights.element_size()
        for stat_index in UVMCacheStatsIndex:
            stats_reporter.report_data_amount(
                iteration_step=self.step,
                event_name=f"tbe.prefetch.cache_stats_by_data_size.{stat_index.name.lower()}",
                data_bytes=int(
                    uvm_cache_stats_delta[stat_index.value]
                    * element_size
                    * self.max_D_cache
                    / passed_steps
                ),
                embedding_id=self.logging_table_name,
                tbe_id=self.uuid,
            )

    def prefetch(
        self,
        indices: Tensor,
        offsets: Tensor,
        forward_stream: torch.cuda.Stream | None = None,
        batch_size_per_feature_per_rank: list[list[int]] | None = None,
    ) -> None:
        if self.prefetch_stream is None and forward_stream is not None:
            self.prefetch_stream = torch.cuda.current_stream()
            assert (
                self.prefetch_stream != forward_stream
            ), "prefetch_stream and forward_stream should not be the same stream"

        with self._recording_to_timer(
            self.prefetch_duration_timer,
            context=self.step,
            stream=torch.cuda.current_stream(),
        ):

            indices, offsets, _, vbe_metadata = self.prepare_inputs(
                indices,
                offsets,
                per_sample_weights=None,
                batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
                force_cast_input_types=False,
                prefetch_pipeline=self.prefetch_pipeline,
            )

            self._prefetch(
                indices,
                offsets,
                vbe_metadata,
                multipass_prefetch_config=self.multipass_prefetch_config,
            )

        if forward_stream is not None:
            self._prefetch_tensors_record_stream(forward_stream)

    def _prefetch(
        self,
        indices: Tensor,
        offsets: Tensor,
        vbe_metadata: invokers.lookup_args.VBEMetadata | None = None,
        multipass_prefetch_config: MultiPassPrefetchConfig | None = None,
        hash_zch_identities: Tensor | None = None,
        hash_zch_runtime_meta: Tensor | None = None,
    ) -> None:
        if not is_torchdynamo_compiling():
            # Mutations of nn.Module attr forces dynamo restart of Analysis which increases compilation time
            self.timestep += 1
            self.timesteps_prefetched.append(self.timestep)

        self._mark_res_hbm_rows(
            indices, offsets, vbe_metadata, hash_zch_identities, hash_zch_runtime_meta
        )

        # pyre-fixme[29]: `(self: TensorBase) -> int | Module | Tensor` is not
        #  a function.
        if not self.lxu_cache_weights.numel():
            if self._res_hbm_streaming:
                self.raw_embedding_stream()
                self._store_prefetched_tensors(
                    indices,
                    offsets,
                    vbe_metadata,
                    torch.zeros(0, dtype=indices.dtype, device=indices.device),
                    self.lxu_cache_locations_empty,
                    hash_zch_identities,
                    hash_zch_runtime_meta,
                )
            return

        # Clear the local_uvm_cache_stats before the prefetch instead of after
        # the prefetch step, since it will be used in the CommonArgs in the
        # forward step
        if self.gather_uvm_cache_stats:
            self.local_uvm_cache_stats.zero_()
        self._report_io_size_count("prefetch_input", indices)

        # streaming before updating the cache
        self.raw_embedding_stream()

        final_lxu_cache_locations = torch.empty_like(indices, dtype=torch.int32)
        linear_cache_indices_merged = torch.zeros(
            0, dtype=indices.dtype, device=indices.device
        )
        for (
            partial_indices,
            partial_lxu_cache_locations,
            base_offset,
        ) in self.get_prefetch_passes(
            multipass_prefetch_config, indices, final_lxu_cache_locations
        ):
            linear_cache_indices = torch.ops.fbgemm.linearize_cache_indices(
                self.cache_hash_size_cumsum,
                partial_indices,
                offsets,
                vbe_metadata.B_offsets if vbe_metadata is not None else None,
                vbe_metadata.max_B if vbe_metadata is not None else -1,
                base_offset,
            )
            linear_cache_indices_merged = torch.cat(
                [linear_cache_indices_merged, linear_cache_indices]
            )

            if (
                self.record_cache_metrics.record_cache_miss_counter
                or self.record_cache_metrics.record_tablewise_cache_miss
            ):
                lxu_cache_locations = torch.ops.fbgemm.lxu_cache_lookup(
                    linear_cache_indices,
                    self.lxu_cache_state,
                    self.total_cache_hash_size,
                    self.gather_uvm_cache_stats,
                    self.local_uvm_cache_stats,
                )
                if self.record_cache_metrics.record_cache_miss_counter:
                    self._update_cache_miss_counter(
                        lxu_cache_locations, linear_cache_indices
                    )
                if self.record_cache_metrics.record_tablewise_cache_miss:
                    self._update_tablewise_cache_miss(
                        lxu_cache_locations, linear_cache_indices, offsets
                    )

            if self.cache_algorithm == CacheAlgorithm.LRU:
                torch.ops.fbgemm.lru_cache_populate(
                    self.weights_uvm,
                    self.cache_hash_size_cumsum,
                    self.total_cache_hash_size,
                    self.cache_index_table_map,
                    self.weights_offsets,
                    self.D_offsets,
                    linear_cache_indices,
                    self.lxu_cache_state,
                    self.lxu_cache_weights,
                    self.timestep,
                    self.lxu_state,
                    self.stochastic_rounding,
                    self.gather_uvm_cache_stats,
                    self.local_uvm_cache_stats,
                    self.lock_cache_line,
                    self.lxu_cache_locking_counter,
                )
            elif self.cache_algorithm == CacheAlgorithm.LFU:
                torch.ops.fbgemm.lfu_cache_populate(
                    self.weights_uvm,
                    self.cache_hash_size_cumsum,
                    self.total_cache_hash_size,
                    self.cache_index_table_map,
                    self.weights_offsets,
                    self.D_offsets,
                    linear_cache_indices,
                    self.lxu_cache_state,
                    self.lxu_cache_weights,
                    self.lxu_state,
                    self.stochastic_rounding,
                )

            torch.ops.fbgemm.lxu_cache_lookup(
                linear_cache_indices,
                self.lxu_cache_state,
                self.total_cache_hash_size,
                self.gather_uvm_cache_stats,
                self.local_uvm_cache_stats,
                lxu_cache_locations_output=partial_lxu_cache_locations,
            )

        assert (
            len(self.lxu_cache_locations_list) < self.max_prefetch_depth
        ), f"self.lxu_cache_locations_list has grown to size: {len(self.lxu_cache_locations_list)}, this exceeds the maximum: {self.max_prefetch_depth}. This probably indicates an error in logic where prefetch() is being called more frequently than forward()"
        self.lxu_cache_locations_list.append(final_lxu_cache_locations)

        # Unique conflict misses are only collected when using CacheAlgorithm.LRU
        if self.gather_uvm_cache_stats and self.cache_algorithm == CacheAlgorithm.LRU:
            # Snapshot the stats of this batch: with prefetch_pipeline, the next
            # prefetch resets local_uvm_cache_stats (possibly on another stream)
            # before or while forward() consumes final_lxu_cache_locations.
            self.prefetched_uvm_cache_stats_list.append(
                (final_lxu_cache_locations, self.local_uvm_cache_stats.clone())
            )
            # Entries are consumed in the same FIFO order as
            # lxu_cache_locations_list, so any excess at the front belongs to
            # locations that were popped without going through forward()
            num_stale = len(self.prefetched_uvm_cache_stats_list) - len(
                self.lxu_cache_locations_list
            )
            if num_stale > 0:
                self.prefetched_uvm_cache_stats_list = (
                    self.prefetched_uvm_cache_stats_list[num_stale:]
                )

        if self.gather_uvm_cache_stats:
            # Accumulate local_uvm_cache_stats (int32) into uvm_cache_stats (int64).
            # We may want to do this accumulation atomically, but as it's only
            # for monitoring, slightly inaccurate result may be acceptable.
            self.uvm_cache_stats = torch.add(
                self.uvm_cache_stats, self.local_uvm_cache_stats
            )
            self._report_uvm_cache_stats()
            if self.should_log():
                self.print_uvm_cache_stats(use_local_cache=False)

        self._store_prefetched_tensors(
            indices,
            offsets,
            vbe_metadata,
            linear_cache_indices_merged,
            final_lxu_cache_locations,
            hash_zch_identities,
            hash_zch_runtime_meta,
        )

    def should_log(self) -> bool:
        """Determines if we should log for this step, using exponentially decreasing frequency.

        Logs for steps: 100 200 ... 1,000 2,000 ... 10,000 20,000 ... 100,000 200,000 ...
        """
        s = self.step + 1  # step starts at 0
        return s >= 100 and s % (10 ** int(math.log10(s))) == 0

    def _prefetch_tensors_record_stream(
        self, forward_stream: torch.cuda.Stream
    ) -> None:
        # Record the tensors created by prefetch stream and consumed by forward/backward
        # to the forward stream. In PyTorch, each backward CUDA op runs on the same
        # stream that was used for its corresponding forward op.

        for t in self.lxu_cache_locations_list:
            t.record_stream(forward_stream)

        for _, stats in self.prefetched_uvm_cache_stats_list:
            stats.record_stream(forward_stream)

    def _pop_prefetched_uvm_cache_stats(
        self, lxu_cache_locations: Tensor
    ) -> Tensor | None:
        """
        Return the uvm_cache_stats to pass to the forward lookup for
        `lxu_cache_locations`: the snapshot taken by the prefetch that produced
        them. Return None for locations that were not produced by `_prefetch`
        (e.g. injected directly into lxu_cache_locations_list), so the forward
        kernel always checks for missing cache locations.

        The forward kernel skips the kCacheLocationMissing check when the stats
        report zero conflict misses, so the stats must describe exactly these
        locations.
        """
        # Unique conflict misses are only collected when using CacheAlgorithm.LRU
        if not (
            self.gather_uvm_cache_stats and self.cache_algorithm == CacheAlgorithm.LRU
        ):
            return None
        for i in range(len(self.prefetched_uvm_cache_stats_list)):
            locations, stats = self.prefetched_uvm_cache_stats_list[i]
            if locations is lxu_cache_locations:
                # Earlier entries belong to locations that were popped without
                # going through forward()
                self.prefetched_uvm_cache_stats_list = (
                    self.prefetched_uvm_cache_stats_list[i + 1 :]
                )
                return stats
        return None

    def _update_cache_miss_counter(
        self,
        lxu_cache_locations: Tensor,
        linear_cache_indices: Tensor,
    ) -> None:
        CACHE_MISS = -1
        CACHE_HIT = -2

        cache_missed_locations = torch.where(
            lxu_cache_locations == CACHE_MISS, linear_cache_indices, CACHE_HIT
        )
        unique_ids_list = torch.unique(cache_missed_locations)
        unique_ids_count_list = torch.where(unique_ids_list == CACHE_HIT, 0, 1)

        miss_count = torch.sum(unique_ids_count_list)

        # pyre-fixme[29]: `Union[(self: TensorBase, indices: Union[None, slice[Any, A...
        # pyre-fixme[29]: `Union[(self: TensorBase, indices: Union[None, slice[Any, A...
        self.cache_miss_counter[0] += (miss_count > 0).to(torch.int64)

        # pyre-fixme[29]: `Union[(self: TensorBase, indices: Union[None, slice[Any, A...
        # pyre-fixme[29]: `Union[(self: TensorBase, indices: Union[None, slice[Any, A...
        self.cache_miss_counter[1] += miss_count

    def _update_tablewise_cache_miss(
        self,
        lxu_cache_locations: Tensor,
        linear_cache_indices: Tensor,
        offsets: Tensor,
    ) -> None:
        CACHE_MISS = -1
        CACHE_HIT = -2

        cache_hash_size_cumsum: Tensor = self.cache_hash_size_cumsum  # pyre-fixme[9]
        num_tables = len(cache_hash_size_cumsum) - 1
        num_offsets_per_table = (len(offsets) - 1) // num_tables
        cache_missed_locations = torch.where(
            lxu_cache_locations == CACHE_MISS, linear_cache_indices, CACHE_HIT
        )

        for i in range(num_tables):
            start = offsets[i * num_offsets_per_table]
            end = offsets[(i + 1) * num_offsets_per_table]

            current_cache_missed_locations = cache_missed_locations[start:end]
            unique_ids_list = torch.unique(current_cache_missed_locations)
            unique_ids_count_list = torch.where(unique_ids_list == CACHE_HIT, 0, 1)

            miss_count = torch.sum(unique_ids_count_list)

            self.table_wise_cache_miss[i] += miss_count

    def init_embedding_weights_uniform(self, min_val: float, max_val: float) -> None:
        splits = self.split_embedding_weights()
        if self.weights_precision == SparseType.INT8:
            # TODO: add in-place FloatToFused8BitRowwiseQuantized conversion
            for emb in splits:
                assert (
                    len(emb.shape) == 2
                ), "Int8 embedding only supported for 2D weight tensors."
                shape = [emb.shape[0], emb.shape[1] - self.int8_emb_row_dim_offset]
                tmp_emb = torch.zeros(shape, device=self.current_device)
                tmp_emb.uniform_(min_val, max_val)
                tmp_emb_i8 = torch.ops.fbgemm.FloatToFused8BitRowwiseQuantized(tmp_emb)
                emb.data.copy_(tmp_emb_i8)
        # Torch doesnt implement direct fp8 distribution functions, so we need to start in higher precision.
        elif self.weights_precision == SparseType.NFP8:
            assert (
                self.current_device.type == "cuda"
            ), "NFP8 is currently only supportd on GPU."
            assert self.optimizer in [
                OptimType.EXACT_ADAGRAD,
                OptimType.ROWWISE_ADAGRAD,
                OptimType.EXACT_ROWWISE_ADAGRAD,
                OptimType.ENSEMBLE_ROWWISE_ADAGRAD,
                OptimType.EMAINPLACE_ROWWISE_ADAGRAD,
            ], "NFP8 is currently only supportd with adagrad optimizers."
            for param in splits:
                tmp_param = torch.zeros(param.shape, device=self.current_device)
                tmp_param.uniform_(min_val, max_val)
                param.data.copy_(tmp_param)
        else:
            for param in splits:
                param.uniform_(min_val, max_val)

    @torch.jit.ignore
    def split_embedding_weights(self) -> list[Tensor]:
        """
        Returns a list of embedding weights (view), split by table

        Returns:
            A list of weights. Length = the number of tables
        """
        splits = []
        for t, (rows, dim, _, _) in enumerate(self.embedding_specs):
            if self.weights_precision == SparseType.INT8:
                dim += self.int8_emb_row_dim_offset
            # pyre-fixme[29]: `Union[(self: TensorBase, indices: Union[None, slice[An...
            placement = self.weights_physical_placements[t]
            # pyre-fixme[29]: `Union[(self: TensorBase, indices: Union[None, slice[An...
            offset = self.weights_physical_offsets[t]
            if placement == EmbeddingLocation.DEVICE.value:
                weights = self.weights_dev
            elif placement == EmbeddingLocation.HOST.value:
                weights = self.weights_host
            else:
                weights = self.weights_uvm
            # pyre-fixme[29]: `(self: TensorBase) -> int | Module | Tensor` is
            #  not a function.
            if weights.dim() == 2:
                # pyre-fixme[29]: `(self: TensorBase) -> int | Module | Tensor` is
                #  not a function.
                weights = weights.flatten()
            splits.append(
                weights.detach()[offset : offset + rows * dim].view(rows, dim)
            )
        return splits

    @torch.jit.ignore
    def get_optimizer_buffer(self, state: str) -> torch.Tensor:
        if self.optimizer == OptimType.NONE:
            raise NotImplementedError(
                f"Getting optimizer buffer is not supported for {self.optimizer}"
            )
        for name, buffer in self.named_buffers():
            if name == state:
                return buffer
        raise ValueError(f"Optimizer buffer {state} not found")

    @torch.jit.export
    def get_optimizer_state(self) -> list[dict[str, torch.Tensor]]:
        r"""
        Get the optimizer state dict that matches the OSS Pytorch optims
        TODO: populate the supported list of optimizers
        """
        if self.optimizer == OptimType.NONE:
            return [{} for _ in self.embedding_specs]
        split_optimizer_states = self.split_optimizer_states()
        if (
            self.optimizer == OptimType.EXACT_ROWWISE_ADAGRAD
            or self.optimizer == OptimType.EXACT_ADAGRAD
            or self.optimizer == OptimType.EMAINPLACE_ROWWISE_ADAGRAD
        ):
            list_of_state_dict = [
                (
                    (
                        {
                            "sum": states[0],
                            "prev_iter": states[1],
                            "row_counter": states[2],
                            "iter": self.iter,
                        }
                        if self.optimizer_args.regularization_mode
                        == WeightDecayMode.COUNTER.value
                        and self.optimizer_args.weight_decay_mode
                        == CounterWeightDecayMode.ADAGRADW.value
                        else {
                            "sum": states[0],
                            "prev_iter": states[1],
                            "row_counter": states[2],
                        }
                    )
                    if self._used_rowwise_adagrad_with_counter
                    else (
                        {
                            "sum": states[0],
                            "prev_iter": states[1],
                            "iter": self.iter,
                        }
                        if self._used_rowwise_adagrad_with_global_weight_decay
                        else {"sum": states[0]}
                    )
                )
                for states in split_optimizer_states
            ]
        elif self.optimizer == OptimType.SGD or self.optimizer == OptimType.EXACT_SGD:
            list_of_state_dict = [
                {"momentum_buffer": states[0]} for states in split_optimizer_states
            ]
        elif self.optimizer == OptimType.ADAM and self.use_rowwise_bias_correction:
            list_of_state_dict = [
                {
                    "exp_avg": states[0],
                    "exp_avg_sq": states[1],
                    "row_counter": states[2],
                }
                for states in split_optimizer_states
            ]
        elif (
            self.optimizer == OptimType.ADAM
            or self.optimizer == OptimType.PARTIAL_ROWWISE_ADAM
            or self.optimizer == OptimType.LAMB
            or self.optimizer == OptimType.PARTIAL_ROWWISE_LAMB
        ):
            list_of_state_dict = [
                {"exp_avg": states[0], "exp_avg_sq": states[1]}
                for states in split_optimizer_states
            ]
        elif self.optimizer == OptimType.ENSEMBLE_ROWWISE_ADAGRAD:
            list_of_state_dict = [
                {
                    "sum": states[0],
                    "sparse_ema": states[1],
                }
                for states in split_optimizer_states
            ]
        elif self.optimizer == OptimType.ROWWISE_RMSPROP_AR:
            # TorchScript can't compile dict unpacking, so both branches are
            # written out.
            list_of_state_dict = [
                (
                    {
                        "sum": states[0],
                        "prev_iter": states[1],
                        "iter": self.iter,
                        "row_counter": states[2],
                    }
                    if self._use_falr
                    else {
                        "sum": states[0],
                        "prev_iter": states[1],
                        "iter": self.iter,
                    }
                )
                for states in split_optimizer_states
            ]
        else:
            raise NotImplementedError(
                f"Getting optimizer state {self.optimizer} is not implmeneted"
            )

        return list_of_state_dict

    @torch.jit.ignore
    def split_optimizer_states(
        self,
    ) -> list[list[torch.Tensor]]:
        """
        Returns a list of optimizer states (view), split by table

        Returns:
            A list of list of states. Shape = (the number of tables, the number
            of states).

            The following shows the list of states (in the returned order) for
            each optimizer:

            (1) `ADAM`: `momentum1`, `momentum2`

            (2) `EXACT_ADAGRAD`: `momentum1`

            (3) `EXACT_ROWWISE_ADAGRAD`: `momentum1` (rowwise), `prev_iter`
                (rowwise; only when using `WeightDecayMode` = `COUNTER` or
                `COWCLIP` or `global_weight_decay` is not None), `row_counter`
                (rowwise; only when using `WeightDecayMode` = `COUNTER` or
                `COWCLIP`)

            (4) `EXACT_SGD`: no states

            (5) `LAMB`: `momentum1`, `momentum2`

            (6) `LARS_SGD`: `momentum1`

            (7) `PARTIAL_ROWWISE_ADAM`: `momentum1`, `momentum2` (rowwise)

            (8) `PARTIAL_ROWWISE_LAMB`: `momentum1`, `momentum2` (rowwise)

            (9) `ENSEMBLE_ROWWISE_ADAGRAD`: `momentum1` (rowwise), `momentum2`

            (10) `NONE`: no states (throwing an error)

        """
        if self.optimizer == OptimType.NONE:
            return [[] for _ in self.embedding_specs]

        def get_optimizer_states(
            state_dev: Tensor,
            state_host: Tensor,
            state_uvm: Tensor,
            state_offsets: Tensor,
            state_placements: Tensor,
            rowwise: bool,
        ) -> list[torch.Tensor]:
            splits = []
            for t, (rows, dim, _, _) in enumerate(self.embedding_specs):
                offset = state_offsets[t]
                placement = state_placements[t]
                if placement == EmbeddingLocation.DEVICE:
                    state = state_dev
                elif placement == EmbeddingLocation.HOST:
                    state = state_host
                else:
                    state = state_uvm
                if not rowwise:
                    splits.append(
                        state.detach()[offset : offset + rows * dim].view(rows, dim)
                    )
                else:
                    splits.append(state.detach()[offset : offset + rows].view(rows))
            return splits

        states: list[list[torch.Tensor]] = []
        if self.optimizer not in (OptimType.EXACT_SGD,):
            states.append(
                get_optimizer_states(
                    # pyre-fixme[6]: For 1st argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.momentum1_dev,
                    # pyre-fixme[6]: For 2nd argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.momentum1_host,
                    # pyre-fixme[6]: For 3rd argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.momentum1_uvm,
                    # pyre-fixme[6]: For 4th argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.momentum1_physical_offsets,
                    # pyre-fixme[6]: For 5th argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.momentum1_physical_placements,
                    rowwise=self.optimizer
                    in [
                        OptimType.EXACT_ROWWISE_ADAGRAD,
                        OptimType.ENSEMBLE_ROWWISE_ADAGRAD,
                        OptimType.EMAINPLACE_ROWWISE_ADAGRAD,
                        OptimType.ROWWISE_RMSPROP_AR,
                    ],
                )
            )
        if self.optimizer in (
            OptimType.ADAM,
            OptimType.PARTIAL_ROWWISE_ADAM,
            OptimType.LAMB,
            OptimType.PARTIAL_ROWWISE_LAMB,
            OptimType.ENSEMBLE_ROWWISE_ADAGRAD,
        ):
            states.append(
                get_optimizer_states(
                    # pyre-fixme[6]: For 1st argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.momentum2_dev,
                    # pyre-fixme[6]: For 2nd argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.momentum2_host,
                    # pyre-fixme[6]: For 3rd argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.momentum2_uvm,
                    # pyre-fixme[6]: For 4th argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.momentum2_physical_offsets,
                    # pyre-fixme[6]: For 5th argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.momentum2_physical_placements,
                    rowwise=self.optimizer
                    in (OptimType.PARTIAL_ROWWISE_ADAM, OptimType.PARTIAL_ROWWISE_LAMB),
                )
            )
        if (
            self._used_rowwise_adagrad_with_counter
            or self._used_rowwise_adagrad_with_global_weight_decay
            or self.optimizer == OptimType.ROWWISE_RMSPROP_AR
        ):
            states.append(
                get_optimizer_states(
                    # pyre-fixme[6]: For 1st argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.prev_iter_dev,
                    # pyre-fixme[6]: For 2nd argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.prev_iter_host,
                    # pyre-fixme[6]: For 3rd argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.prev_iter_uvm,
                    # pyre-fixme[6]: For 4th argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.prev_iter_physical_offsets,
                    # pyre-fixme[6]: For 5th argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.prev_iter_physical_placements,
                    rowwise=True,
                )
            )
        if (
            self._used_rowwise_adagrad_with_counter
            or self._use_falr
            or (self.optimizer == OptimType.ADAM and self.use_rowwise_bias_correction)
        ):
            states.append(
                get_optimizer_states(
                    # pyre-fixme[6]: For 1st argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.row_counter_dev,
                    # pyre-fixme[6]: For 2nd argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.row_counter_host,
                    # pyre-fixme[6]: For 3rd argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.row_counter_uvm,
                    # pyre-fixme[6]: For 4th argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.row_counter_physical_offsets,
                    # pyre-fixme[6]: For 5th argument expected `Tensor` but got
                    #  `Module | Tensor`.
                    self.row_counter_physical_placements,
                    rowwise=True,
                )
            )
        return_states = [list(s) for s in zip(*states)]
        return return_states

    @torch.jit.export
    def set_learning_rate(self, lr: float) -> None:
        """
        Sets the learning rate.

        Args:
            lr (float): The learning rate value to set to
        """
        if self.optimizer == OptimType.NONE:
            return
        self._set_learning_rate(lr)

    def get_learning_rate(self) -> float:
        """
        Get and return the learning rate.
        """
        return self.learning_rate_tensor.item()

    @torch.jit.ignore
    def update_hyper_parameters(self, params_dict: dict[str, float]) -> None:
        """
        Sets hyper-parameters from external control flow.

        Args:
            params_dict (dict[str, float]): The dict that contains the
                hyper-parameter names and their values
        """
        if self.optimizer == OptimType.NONE:
            return
        for parameter_name, value in params_dict.items():
            if parameter_name == "lr":
                self._set_learning_rate(value)
            elif parameter_name == "eps":
                self.optimizer_args = self.optimizer_args._replace(eps=value)
            elif parameter_name == "beta1":
                self.optimizer_args = self.optimizer_args._replace(beta1=value)
            elif parameter_name == "beta2":
                self.optimizer_args = self.optimizer_args._replace(beta2=value)
            elif parameter_name == "weight_decay":
                self.optimizer_args = self.optimizer_args._replace(weight_decay=value)
            elif parameter_name == "lower_bound":
                self.gwd_lower_bound = value
            else:
                raise NotImplementedError(
                    f"Setting hyper-parameter {parameter_name} is not supported"
                )

    @torch.jit.ignore
    def _set_learning_rate(self, lr: float) -> float:
        """
        Helper function to script `set_learning_rate`.
        Note that returning None does not work.
        """
        self.learning_rate_tensor.fill_(lr)
        return 0.0

    @torch.jit.ignore
    def set_optimizer_step(self, step: int) -> None:
        """
        Sets the optimizer step.

        Args:
            step (int): The step value to set to
        """
        if self.optimizer == OptimType.NONE:
            return
        self.log(f"set_optimizer_step from {self.iter[0]=} to {step=}")
        self.iter[0] = step
        self.iter_cpu.fill_(step)

    @torch.jit.export
    def flush(self) -> None:
        # pyre-fixme[29]: `(self: TensorBase) -> int | Module | Tensor` is not
        #  a function.
        if not self.lxu_cache_weights.numel():
            return
        torch.ops.fbgemm.lxu_cache_flush(
            self.weights_uvm,
            self.cache_hash_size_cumsum,
            self.cache_index_table_map,
            self.weights_offsets,
            self.D_offsets,
            self.total_D,
            self.lxu_cache_state,
            self.lxu_cache_weights,
            self.stochastic_rounding,
        )

    def _apply_split(
        self,
        split: SplitState,
        prefix: str,
        dtype: type[torch.dtype],
        enforce_hbm: bool = False,
        make_dev_param: bool = False,
        dev_reshape: tuple[int, ...] | None = None,
        uvm_host_mapped: bool = False,
        preallocated_host_buffer: torch.Tensor | None = None,
        dev_init_on_cpu: bool = False,
    ) -> None:
        apply_split_helper(
            self.register_buffer,
            functools.partial(setattr, self),
            self.current_device,
            self.use_cpu,
            self.feature_table_map,
            split,
            prefix,
            dtype,
            enforce_hbm,
            make_dev_param,
            dev_reshape,
            self._uvm_tensors_log,
            uvm_host_mapped=uvm_host_mapped,
            # Only force persistent for Split TBE on MTIA, see D97971757 for details.
            make_persistent=(self.use_mtia and not self.is_qr_tbe),
            preallocated_host_buffer=preallocated_host_buffer,
            dev_init_on_cpu=dev_init_on_cpu,
        )

    def _apply_cache_state(
        self,
        cache_state: CacheState,
        cache_algorithm: CacheAlgorithm,
        cache_load_factor: float,
        cache_sets: int,
        cache_reserved_memory: float,
        cache_precision: SparseType,
    ) -> None:
        self.cache_algorithm = cache_algorithm
        self.timestep = 1
        self.timesteps_prefetched = []

        # Cache associativity (ways per set) must equal the device warp size:
        # the cache kernels use one warp to cooperatively scan the ways of a
        # single set. CDNA (gfx9xx) is warp 64, RDNA (gfx11xx) is warp 32, and
        # NVIDIA is warp 32. Query the actual device when a live CUDA device is
        # present, so a single multi-arch ROCm build is correct on both wave
        # sizes. On CPU, a meta device (tracing/sharding/publish), or a
        # CUDA-typed device on a host with no driver, get_device_properties
        # raises, so fall back to the module-level DEFAULT_ASSOC in those cases.
        self.cache_assoc: int = DEFAULT_ASSOC
        if self.current_device.type == "cuda" and torch.cuda.is_available():
            self.cache_assoc = torch.cuda.get_device_properties(
                self.current_device
            ).warp_size

        self.max_prefetch_depth = MAX_PREFETCH_DEPTH
        self.lxu_cache_locations_list = []
        self.prefetched_uvm_cache_stats_list = []
        self.lxu_cache_locations_empty = torch.empty(
            0, device=self.current_device, dtype=torch.int32
        ).fill_(-1)
        self.lxu_cache_locations = self.lxu_cache_locations_empty
        self._indices = self.lxu_cache_locations_empty
        self._offsets = self.lxu_cache_locations_empty
        self._vbe_B_offsets = self.lxu_cache_locations_empty
        self._vbe_max_B = -1
        self.prefetch_stream: torch.cuda.Stream | None = None

        self._init_uvm_cache_stats()

        if cache_precision == SparseType.FP32:
            dtype = torch.float32
        elif cache_precision == SparseType.FP16:
            dtype = torch.float16
        elif cache_precision == SparseType.NFP8:
            # NFP8 weights use floating point cache.
            dtype = torch.float16
        else:
            dtype = torch.float32  # not relevant, but setting it to keep linter happy
            if not self.use_cpu > 0:
                raise AssertionError(
                    f"cache_precision {cache_precision} not supported!"
                )

        # NOTE: no cache for CPU mode!
        if cache_state.total_cache_hash_size == 0 or self.use_cpu:
            self.register_buffer(
                "lxu_cache_weights",
                torch.zeros(0, 0, device=self.current_device, dtype=dtype),
            )
            # NOTE: make TorchScript work!
            self.register_buffer(
                "cache_hash_size_cumsum",
                torch.zeros(1, dtype=torch.int64, device=self.current_device),
                persistent=False,
            )
            self.register_buffer(
                "total_cache_hash_size",
                torch.zeros(1, dtype=torch.int64, device=self.current_device),
                persistent=False,
            )
            self.register_buffer(
                "cache_index_table_map",
                torch.zeros(1, dtype=torch.int64, device=self.current_device),
                persistent=False,
            )
            self.register_buffer(
                "lxu_cache_state",
                torch.zeros(1, dtype=torch.int64, device=self.current_device),
                persistent=False,
            )
            self.register_buffer(
                "lxu_state",
                torch.zeros(1, dtype=torch.int64, device=self.current_device),
                persistent=False,
            )
            self.register_buffer(
                "cache_miss_counter",
                torch.tensor([0, 0], dtype=torch.int64),
                persistent=False,
            )
            self._init_uvm_cache_counter(cache_sets, persistent=False)
            return

        assert cache_load_factor > 0
        element_size = 2 if dtype == torch.float16 else 4
        if cache_sets <= 0:
            total_memory = torch.cuda.get_device_properties(
                self.current_device
            ).total_memory
            free_memory = (
                total_memory
                - torch.cuda.memory_reserved(self.current_device)
                - int(cache_reserved_memory)
            )
            assert free_memory > 0
            cache_sets = (
                int(cache_state.total_cache_hash_size * cache_load_factor)
                + self.cache_assoc
                - 1
            ) // self.cache_assoc
            cache_sets = 1 if cache_sets == 0 else cache_sets
            cache_size = cache_sets * self.cache_assoc * element_size * self.max_D_cache
            if cache_size > free_memory:
                cache_sets = (
                    int(1.0 * free_memory / self.max_D_cache / element_size)
                    + self.cache_assoc
                    - 1
                ) // self.cache_assoc
        cache_load_factor = (
            1.0 * cache_sets * self.cache_assoc / int(cache_state.total_cache_hash_size)
        )
        assert cache_sets > 0
        if cache_algorithm == CacheAlgorithm.LFU:
            assert cache_sets < 2**24 - 1
        cache_size = cache_sets * self.cache_assoc * element_size * self.max_D_cache
        self.log(
            f"Using on-device cache with admission algorithm "
            f"{cache_algorithm}, {cache_sets} sets, "
            f"load_factor: {cache_load_factor : .3f}, "
            f"cache_size: {cache_size / 1024.0 / 1024.0 / 1024.0 : .2f}GB, "
            f"cache_precision: {dtype}, "
            f"weights_precision: {self.weights_precision}"
        )

        self.total_cache_hash_size = cache_state.total_cache_hash_size
        # 8x of # tables, trivial size
        self.register_buffer(
            "cache_hash_size_cumsum",
            torch.tensor(
                cache_state.cache_hash_size_cumsum,
                device=self.current_device,
                dtype=torch.int64,
            ),
        )
        # 4x total embedding hash size with uvm cache
        self.register_buffer(
            "cache_index_table_map",
            torch.tensor(
                cache_state.cache_index_table_map,
                device=self.current_device,
                dtype=torch.int32,
            ),
        )
        # 8x of total cache slots (embedding hash size * clf)
        self.register_buffer(
            "lxu_cache_state",
            torch.zeros(
                cache_sets,
                self.cache_assoc,
                device=self.current_device,
                dtype=torch.int64,
            ).fill_(-1),
        )
        # Cache itself, not auxiliary size
        self.register_buffer(
            "lxu_cache_weights",
            torch.zeros(
                cache_sets * self.cache_assoc,
                self.max_D_cache,
                device=self.current_device,
                dtype=dtype,
            ),
        )
        # LRU: 8x of total cache slots (embedding hash size * clf)
        # LFU: 8x of total embedding hash size with uvm cache
        self.register_buffer(
            "lxu_state",
            torch.zeros(
                size=(
                    (self.total_cache_hash_size + 1,)
                    if cache_algorithm == CacheAlgorithm.LFU
                    else (cache_sets, self.cache_assoc)
                ),
                device=self.current_device,
                dtype=torch.int64,
            ),
        )
        self.register_buffer(
            "cache_miss_counter",
            torch.tensor([0, 0], device=self.current_device, dtype=torch.int64),
        )
        self._init_uvm_cache_counter(cache_sets, persistent=True)
        if self.prefetch_pipeline:
            # using the placeholder_autograd_tensor to make sure
            # the hook is executed after the backward pass
            # not using register_module_full_backward_hook
            # due to https://github.com/pytorch/pytorch/issues/100528
            self.placeholder_autograd_tensor.register_hook(
                self._sync_stream_post_backward
            )
            self.register_full_backward_pre_hook(
                self._update_cache_counter_and_locations
            )

        if cache_algorithm not in (CacheAlgorithm.LFU, CacheAlgorithm.LRU):
            raise ValueError(
                f"cache_algorithm must be {CacheAlgorithm.LRU} "
                f"or {CacheAlgorithm.LFU}"
            )

    @torch.jit.ignore
    def register_post_fused_update_hook(
        self,
        callback: Callable[[], None],
    ) -> torch.utils.hooks.RemovableHandle:
        """Register work after this TBE's fused backward update is enqueued.

        The callback runs from the autograd hook on the TBE's placeholder
        tensor. At that point the generated backward operator has enqueued its
        embedding-weight and fused-optimizer-state updates on the current
        stream. Work launched by the callback can therefore depend on those
        updates without globally synchronizing the device.
        """

        def post_fused_update(_grad: Tensor) -> None:
            callback()

        return self.placeholder_autograd_tensor.register_hook(post_fused_update)

    # pyre-ignore
    def _recording_to_timer(self, timer: AsyncSeriesTimer | None, **kwargs: Any) -> Any:
        if self.stats_reporter is not None and self.stats_reporter.should_report(
            self.step
        ):
            assert (
                timer
            ), "We shouldn't be here, async timer must have been initiated if reporter is present."
            return timer.recording(**kwargs)
        # No-Op context manager
        return contextlib.nullcontext()

    def _sync_stream_post_backward(
        self,
        grad: Tensor,
    ) -> None:
        """
        backward hook function when prefetch_pipeline is enabled.

        With the pipeline, prefetch(batch_{i+2}) may overlap with backward(batch_{i}).
        There is race condition that backward(batch_i) writes to UVM memory and
        at the same time prefetch(batch_{i+2}) loads UVM memory to cache. This stream sync forces
        backward(batch_i) to finish before prefetch(batch_{i+2}).
        """
        if self.prefetch_stream is not None:
            self.prefetch_stream.wait_stream(torch.cuda.current_stream())

    def _update_cache_counter_and_locations(
        self,
        module: nn.Module,
        grad_input: tuple[Tensor, ...] | Tensor,
    ) -> None:
        """
        Backward prehook function when prefetch_pipeline is enabled.

        This function does 3 things:
        1. backward stream waits for prefetch stream to finish.
        Otherwise the prefetch(batch_{i+1}) might overlap with backward(batch_i).
        If an idx is not in cache in batch_i, but it is being inserted in batch_{i+1},
        there is race condition that backward(batch_i) writes to UVM memory and
        at the same time prefetch(batch_{i+1}) loads UVM memory to cache.

        2. decrement the lxu_cache_locking_counter to indicate the current batch is finished.
        The lxu_cache_locking_counter is updated in both prefetch and TBE backward.
        As there is no overlap between prefetch and backward, we can decrement either before or
        after backward. It's better to decrement before lxu_cache_locations gets updated.

        3. update lxu_cache_locations to address the cache inconsistency issue.
        In the case that the same index is not inserted into cache in batch_i,
        but it is inserted in batch_{i+1}, the cache can be invalid in
        the sense that the cached weight for this index does not have the
        backward update of batch_i.

        Example of the issue is as follows:
        idx is in batch_i, batch_{i+1}
        prefetch(batch_i)
          - failed to insert idx into cache, cache_locations_batch_i of idx is -1 (cache miss)
        forward(batch_i)
        prefetch(batch_{i+1})
          - insert idx into cache, cache is loaded from host memory
        backward(batch_i)
          - cache_locations_batch_i of idx is -1, the host memory is updated
        forward(batch_{i+1})
          - OUTPUT IS WRONG. the weight for idx is fetched from cache, but the cache is outdated.

        The fix to this cache inconsistency is to update the cache_locations_batch_i before backward of batch_i,
        so that the cache gets updated correctly by the backward pass of TBE.
        """

        if self.prefetch_stream is not None:
            # need to wait for the prefetch of next batch,
            # so that cache states are valid
            prefetch_stream = self.prefetch_stream
            with self._recording_to_timer(
                self.bwd_wait_prefetch_timer,
                context=self.step,
                stream=torch.cuda.current_stream(),
            ):
                torch.cuda.current_stream().wait_stream(prefetch_stream)

        torch.ops.fbgemm.lxu_cache_locking_counter_decrement(
            self.lxu_cache_locking_counter,
            self.lxu_cache_locations,
        )
        # Recompute linear_cache_indices
        linear_cache_indices = torch.ops.fbgemm.linearize_cache_indices(
            self.cache_hash_size_cumsum,
            self._indices,
            self._offsets,
            self._vbe_B_offsets,
            self._vbe_max_B,
        )
        (
            linear_unique_indices,
            linear_unique_indices_length,
            _,
        ) = torch.ops.fbgemm.get_unique_indices(
            linear_cache_indices,
            self.total_cache_hash_size,
            compute_count=False,
        )
        torch.ops.fbgemm.lxu_cache_lookup(
            linear_unique_indices,
            self.lxu_cache_state,
            self.total_cache_hash_size,
            gather_cache_stats=False,  # not collecting cache stats
            num_uniq_cache_indices=linear_unique_indices_length,
            lxu_cache_locations_output=self.lxu_cache_locations,
        )

    def _init_uvm_cache_counter(self, cache_sets: int, persistent: bool) -> None:
        if self.prefetch_pipeline and persistent:
            self.register_buffer(
                "lxu_cache_locking_counter",
                torch.zeros(
                    cache_sets,
                    self.cache_assoc,
                    device=self.current_device,
                    dtype=torch.int32,
                ),
            )
        else:
            self.register_buffer(
                "lxu_cache_locking_counter",
                torch.zeros([0, 0], dtype=torch.int32, device=self.current_device),
                persistent=persistent,
            )

    def _init_uvm_cache_stats(self) -> None:
        if not self.gather_uvm_cache_stats:
            # If uvm_cache_stats is not enabled, register stub entries via buffer to state_dict for TorchScript to JIT properly.
            # Since we're not using these variables, we can choose minimize tensor size to keep state_dict size small.
            self.register_buffer(
                "uvm_cache_stats",
                torch.zeros(
                    1,
                    device=self.current_device,
                    dtype=torch.int64,
                ),
                persistent=False,
            )
            self.register_buffer(
                "local_uvm_cache_stats",
                torch.zeros(
                    1,
                    device=self.current_device,
                    dtype=torch.int32,
                ),
                persistent=False,
            )
        else:
            self.register_buffer(
                "uvm_cache_stats",
                torch.zeros(
                    size=(self.uvm_cache_stats_size,),
                    device=self.current_device,
                    dtype=torch.int64,
                ),
            )
            self.register_buffer(
                "local_uvm_cache_stats",
                torch.zeros(
                    size=(self.uvm_cache_stats_size,),
                    device=self.current_device,
                    dtype=torch.int32,
                ),
            )
            self.reset_uvm_cache_stats()
        self.last_uvm_cache_print_state = torch.zeros_like(self.uvm_cache_stats)

    def reset_cache_states(self) -> None:
        # pyre-fixme[29]: `(self: TensorBase) -> int | Module | Tensor` is not
        #  a function.
        if not self.lxu_cache_weights.numel():
            return
        self.lxu_cache_state.fill_(-1)
        self.lxu_state.fill_(0)
        self.timestep = 1

    def reset_embedding_weight_momentum(
        self,
        pruned_indices: Tensor,
        pruned_indices_offsets: Tensor,
        logical_table_ids: Tensor,
        buffer_ids: Tensor,
    ) -> None:
        if self.optimizer == OptimType.NONE:
            raise NotImplementedError(
                f"Resetting embedding weight momentum is not supported for {self.optimizer}"
            )
        total_cache_hash_size = 0
        if isinstance(self.total_cache_hash_size, Tensor):
            total_cache_hash_size = self.total_cache_hash_size.item()
        else:
            total_cache_hash_size = self.total_cache_hash_size

        rowwise = self.optimizer in [
            OptimType.EXACT_ROWWISE_ADAGRAD,
        ]
        if rowwise:
            torch.ops.fbgemm.reset_weight_momentum(
                dev_weights=self.weights_dev,
                uvm_weights=self.weights_uvm,
                lxu_cache_weights=self.lxu_cache_weights,
                weights_placements=self.weights_placements,
                weights_offsets=self.weights_offsets,
                momentum1_dev=self.momentum1_dev,
                momentum1_uvm=self.momentum1_uvm,
                momentum1_placements=self.momentum1_placements,
                momentum1_offsets=self.momentum1_offsets,
                D_offsets=self.D_offsets,
                pruned_indices=pruned_indices.to(device=self.current_device),
                pruned_indices_offsets=pruned_indices_offsets.to(
                    device=self.current_device
                ),
                logical_table_ids=logical_table_ids.to(device=self.current_device),
                buffer_ids=buffer_ids.to(device=self.current_device),
                cache_hash_size_cumsum=self.cache_hash_size_cumsum,
                lxu_cache_state=self.lxu_cache_state,
                total_cache_hash_size=total_cache_hash_size,
            )

    def prepare_inputs(
        self,
        indices: Tensor,
        offsets: Tensor,
        per_sample_weights: Tensor | None = None,
        batch_size_per_feature_per_rank: list[list[int]] | None = None,
        force_cast_input_types: bool = True,
        prefetch_pipeline: bool = False,
        vbe_output: Tensor | None = None,
        vbe_output_offsets: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None, invokers.lookup_args.VBEMetadata]:
        """
        Prepare TBE inputs as follows:

        (1) Create VBE metadata
        (2) Convert input types if `force_cast_input_types=True`
        (3) Run `bounds_check_indices` if `bounds_check_mode` is not
            BoundsCheckMode.NONE

        Args:
            indices (Tensor): Input indices
            offsets (Tensor): Input offsets
            per_sample_weights (Tensor | None): Input per sample
                weights
            batch_size_per_feature_per_rank
                (list[list[int]] | None): A 2D tensor of batch size
                for each rank and feature. Shape = (number of
                features, number of ranks)
            force_cast_input_types (bool): A flag to force convert
                input types if set to True

        Returns:
            A tuple of indices, offsets, per_sample_weights, and VBE
            metadata
        """

        if batch_size_per_feature_per_rank is not None:
            total_bs: int = sum([sum(b) for b in batch_size_per_feature_per_rank])
            # Cannot use f-string here as dynamic shapes break PT2 compile
            assert (
                total_bs == offsets.numel() - 1
            ), "Batch size mismatch: total batch size from batch_size_per_feature_per_rank does not match offsets"

        if vbe_output is not None or vbe_output_offsets is not None:
            assert (
                not self.use_cpu
            ), "[TBE API v2] Using pre-allocated vbe_output is not supported on CPU"
            check_allocated_vbe_output(
                self.output_dtype,
                batch_size_per_feature_per_rank,
                vbe_output,
                vbe_output_offsets,
            )

        # Generate VBE metadata
        # TorchScript doesn't fill in defaults when calling an ignored method,
        # so pass compute_row_metadata explicitly.
        vbe_metadata = self._generate_vbe_metadata(
            offsets,
            batch_size_per_feature_per_rank,
            vbe_output,
            vbe_output_offsets,
            False,  # compute_row_metadata
        )

        vbe = vbe_metadata.B_offsets is not None
        # Note this check has already been done in C++ side
        # TODO:  max_B <= self.info_B_mask in python
        # We cannot use assert as it breaks pt2 compile for dynamic shape
        # and need to use torch._check for dynamic shape and cannot construct fstring, use constant string.
        # torch._check(
        #     max_B <= self.info_B_mask,
        #     "Not enough infos bits to accommodate T and B.",
        # )
        # We cannot use lambda as it fails jit script.
        # torch._check is also not supported in jitscript

        # TODO: remove this and add an assert after updating
        # bounds_check_indices to support different indices type and offset
        # type
        force_cast_input_types = (
            indices.dtype != offsets.dtype or force_cast_input_types
        )

        if force_cast_input_types:
            # NOTE: Force offsets to have the same dtype as indices since the
            # kernels assume same dtype.  We might need to revisit the assumption
            # of same dtypes in the future.
            if self.embedding_table_index_type == torch.int32:
                self.log(
                    "Casting indices to int32 based on embedding_table_index_type input."
                )
                indices = indices.to(torch.int32)
            if self.embedding_table_index_type != self.embedding_table_offset_type:
                self.log(
                    f"Force casting offsets to {self.embedding_table_index_type} so that it is the same as the indices type."
                )
            offsets = offsets.to(dtype=indices.dtype)

            # Force casting per_sample_weights to float
            if per_sample_weights is not None:
                per_sample_weights = per_sample_weights.float()

        if self.bounds_check_mode_int != BoundsCheckMode.NONE.value:
            # Override the bounds check version based on prefetch_pipeline
            use_bounds_check_v2 = self.bounds_check_version == 2 or prefetch_pipeline
            bounds_check_version = (
                2 if use_bounds_check_v2 else self.bounds_check_version
            )

            vbe = vbe_metadata.B_offsets is not None

            # Compute B info and VBE metadata for bounds_check_indices only if
            # VBE and bounds check indices v2 are used
            if vbe and use_bounds_check_v2:
                B_offsets = vbe_metadata.B_offsets
                B_offsets_rank_per_feature = vbe_metadata.B_offsets_rank_per_feature
                output_offsets_feature_rank = vbe_metadata.output_offsets_feature_rank
                assert isinstance(B_offsets, Tensor), "B_offsets must be tensor"
                assert isinstance(
                    B_offsets_rank_per_feature, Tensor
                ), "B_offsets_rank_per_feature must be tensor"
                assert isinstance(
                    output_offsets_feature_rank, Tensor
                ), "output_offsets_feature_rank must be tensor"

                row_output_offsets, b_t_map = torch.ops.fbgemm.generate_vbe_metadata(
                    B_offsets,
                    B_offsets_rank_per_feature,
                    output_offsets_feature_rank,
                    self.D_offsets,
                    self.max_D,
                    self.is_nobag,
                    vbe_metadata.max_B_feature_rank,
                    self.info_B_num_bits,
                    offsets.numel() - 1,  # total_B,
                    vbe_output_offsets,
                )
            else:
                b_t_map = None

            torch.ops.fbgemm.bounds_check_indices(
                self.rows_per_table,
                indices,
                offsets,
                self.bounds_check_mode_int,
                self.bounds_check_warning,
                per_sample_weights,
                B_offsets=vbe_metadata.B_offsets,
                max_B=vbe_metadata.max_B,
                b_t_map=b_t_map,
                info_B_num_bits=self.info_B_num_bits,
                info_B_mask=self.info_B_mask,
                bounds_check_version=bounds_check_version,
                prefetch_pipeline=prefetch_pipeline,
            )

        return indices, offsets, per_sample_weights, vbe_metadata

    def _debug_print_input_stats_factory(self) -> Callable[..., None]:
        """
        If the environment variable FBGEMM_DEBUG_PRINT_INPUT_STATS=1,
        return a function pointer of a function that prints input
        stats including weighted/unweighted, number of features,
        batch size, average pooling factor, total number of indices,
        number of unique indices, and number of indices that goes
        through the different backward functions. Otherwise, return
        a dummy function pointer.
        """

        @torch.jit.ignore
        def _debug_print_input_stats_factory_impl(
            indices: Tensor,
            offsets: Tensor,
            per_sample_weights: Tensor | None = None,
        ) -> None:
            """
            Print input stats (for debugging purpose only)

            Args:
                indices (Tensor): Input indices
                offsets (Tensor): Input offsets
                per_sample_weights (Tensor | None): Input per
                    sample weights
            """
            # pyre-fixme[29]: `Union[(self: TensorBase, other: Union[bool, complex,
            #  float, int, Tensor]) -> Tensor, Module, Tensor]` is not a function.
            if self.debug_step % 100 == 0:
                # Get number of features (T) and batch size (B)
                T = len(self.feature_table_map)
                B = (offsets.numel() - 1) // T

                # Transfer hash_size_cumsum, indices and offsets to CPU
                hash_size_cumsum_cpu = self.hash_size_cumsum.cpu()
                indices_cpu = indices.cpu()
                offsets_cpu = offsets.cpu()

                # Compute linear indices
                for t in range(T):
                    start = offsets_cpu[B * t].item()
                    end = offsets_cpu[B * (t + 1)].item()
                    indices_cpu[start:end] += hash_size_cumsum_cpu[t]

                # Compute unique indices
                uniq_indices_cpu, counts = indices_cpu.unique(return_counts=True)

                # Compute num unique indices
                num_uniq_indices = uniq_indices_cpu.numel()

                # The warp_per_row kernel handles indices that their
                # segment lengths <= 32
                #
                # The cta_per_row kernel handles indices that their
                # segment lengths > 32. A single thread block is used
                # if segment lengths <= 1024. Otherwise, multiple
                # thread blocks are used.
                #
                # Counts of indices that segment lengths <= 32
                counts_warp_per_row = counts[counts <= 32]
                counts_cta_per_row = counts[counts > 32]
                # Counts of indices that segment lengths > 32 and <= 1024
                counts_cta_per_row_sth = counts_cta_per_row[counts_cta_per_row <= 1024]
                # Counts of indices that segment lengths > 1024
                counts_cta_per_row_mth = counts_cta_per_row[counts_cta_per_row > 1024]

                def compute_numel_and_avg(counts: Tensor) -> tuple[int, float]:
                    numel = counts.numel()
                    avg = (counts.sum().item() / numel) if numel != 0 else -1.0
                    return numel, avg

                # warp_per_row stats
                num_warp_per_row, avg_seglen_warp_per_row = compute_numel_and_avg(
                    counts_warp_per_row
                )
                # cta_per_row using a single thread block stats
                num_cta_per_row_sth, avg_seglen_cta_per_row_sth = compute_numel_and_avg(
                    counts_cta_per_row_sth
                )
                # cta_per_row using multiple thread block stats
                num_cta_per_row_mth, avg_seglen_cta_per_row_mth = compute_numel_and_avg(
                    counts_cta_per_row_mth
                )

                assert num_uniq_indices == (
                    num_warp_per_row + num_cta_per_row_sth + num_cta_per_row_mth
                )

                self.log(
                    "TBE_DEBUG: "
                    "weighted {} "
                    "num features {} "
                    "batch size {} "
                    "avg pooling factor {:.2f} "
                    "total num indices {} "
                    "num unique indices {} "
                    "num warp_per_row {} (avg segment length {:.2f}) "
                    "num cta_per_row single thread block (avg segment length) {} ({:.2f}) "
                    "num cta_per_row multiple thread blocks (avg segment length) {} ({:.2f})".format(
                        per_sample_weights is not None,
                        T,
                        B,
                        indices.numel() / (B * T),
                        indices.numel(),
                        num_uniq_indices,
                        num_warp_per_row,
                        avg_seglen_warp_per_row,
                        num_cta_per_row_sth,
                        avg_seglen_cta_per_row_sth,
                        num_cta_per_row_mth,
                        avg_seglen_cta_per_row_mth,
                    )
                )
            # pyre-fixme[16]: `SplitTableBatchedEmbeddingBagsCodegen` has no
            #  attribute `debug_step`.
            # pyre-fixme[29]: `Union[(self: TensorBase, other: Union[bool, complex,
            #  float, int, Tensor]) -> Tensor, Module, Tensor]` is not a function.
            self.debug_step += 1

        @torch.jit.ignore
        def _debug_print_input_stats_factory_null(
            indices: Tensor,
            offsets: Tensor,
            per_sample_weights: Tensor | None = None,
        ) -> None:
            pass

        if int(os.environ.get("FBGEMM_DEBUG_PRINT_INPUT_STATS", "0")) == 1:
            # pyre-fixme[16]: `SplitTableBatchedEmbeddingBagsCodegen` has no
            #  attribute `debug_step`.
            self.debug_step = 0
            return _debug_print_input_stats_factory_impl
        return _debug_print_input_stats_factory_null

    @torch.jit.ignore
    def raw_embedding_stream(self) -> None:
        if not self.enable_raw_embedding_streaming:
            return None
        # when pipelining is enabled
        # prefetch in iter i happens before the backward sparse in iter i - 1
        # so embeddings for iter i - 1's changed ids are not updated.
        # so we can only fetch the indices from the iter i - 2
        # when pipelining is disabled
        # prefetch in iter i happens before forward iter i
        # so we can get the iter i - 1's changed ids safely.
        target_prev_iter = 1
        if self.prefetch_pipeline:
            target_prev_iter = 2
        if not len(self.prefetched_info_list) > (target_prev_iter - 1):
            return None
        with record_function(
            f"## uvm_lookup_prefetched_rows {self.timestep} {self.uuid} ##"
        ):
            prefetched_info = self.prefetched_info_list.pop(0)
            # An HBM-only TBE has no UVM path to run: the join below binds to
            # the non-HBM `join_dispatch_and_workers`, and everything under it
            # reads UVM cache state. Ship the drained rows and leave.
            if not self.lxu_cache_weights.numel():
                self._ship_hbm_rows(prefetched_info)
                return None
            if not self._res_sync_copy and self._res_require_copy:
                self._raw_embedding_streamer.join_stream_tensor_copy_thread()
            updated_locations = torch.ops.fbgemm.lxu_cache_lookup(
                prefetched_info.linear_unique_cache_indices,
                self.lxu_cache_state,
                self.total_cache_hash_size,
                gather_cache_stats=False,  # not collecting cache stats
                num_uniq_cache_indices=prefetched_info.linear_unique_indices_length,
            )
            # only found items in cache will be filled
            torch.ops.fbgemm.masked_index_select(
                self.res_weights,
                updated_locations,
                self.lxu_cache_weights,
                prefetched_info.linear_unique_indices_length,
            )

            # fill cache miss rows with -1
            linear_unique_hit_indices = torch.where(
                updated_locations != -1,
                prefetched_info.linear_unique_indices,
                -1,
            )
            # pyre-ignore[29]: `...` is not a function.
            self.res_indices[: prefetched_info.linear_unique_indices.size(0)].copy_(
                linear_unique_hit_indices
            )
            # pyre-ignore[29]: `...` is not a function.
            self.res_count[:1].copy_(prefetched_info.linear_unique_indices_length)
            if prefetched_info.hash_zch_identities is not None:
                # pyre-ignore[29]: `...` is not a function.
                self.res_identities[
                    : prefetched_info.hash_zch_identities.size(0)
                ].copy_(prefetched_info.hash_zch_identities)
            if prefetched_info.hash_zch_runtime_meta is not None:
                runtime_meta = prefetched_info.hash_zch_runtime_meta
                if runtime_meta.dim() != 2:
                    self.log(
                        f"[RES] unexpected runtime_meta rank: {runtime_meta.dim()}, expected 2, skipping"
                    )
                else:
                    if (
                        runtime_meta.shape[1] != self.res_runtime_meta.shape[1]
                        or runtime_meta.dtype != self.res_runtime_meta.dtype
                    ):
                        self.log(
                            f"[RES] lazy resize runtime_meta: {self.res_runtime_meta.shape} -> ({self.res_runtime_meta.shape[0]}, {runtime_meta.shape[1]}), dtype {self.res_runtime_meta.dtype} -> {runtime_meta.dtype}"
                        )
                        # Lazy resize: runtime_meta shape/dtype is not known until
                        # the first data arrives from the MC module. Must use UVM
                        # (new_unified_tensor) because the C++ RawEmbeddingStreamer
                        # reads this buffer via raw CPU pointers in tensor_copy_chunk().
                        self.register_buffer(
                            "res_runtime_meta",
                            torch.ops.fbgemm.new_unified_tensor(
                                torch.zeros(
                                    1,
                                    device=self.current_device,
                                    dtype=runtime_meta.dtype,
                                ),
                                (self.res_runtime_meta.shape[0], runtime_meta.shape[1]),
                                is_host_mapped=self.uvm_host_mapped,
                            ),
                            persistent=False,  # shape may change via lazy resize, exclude from checkpoints
                        )
                    # pyre-ignore[29]: `...` is not a function.
                    self.res_runtime_meta[: runtime_meta.size(0)].copy_(runtime_meta)

            # A fresh token per drain, not a constant: the poller waits for
            # this exact value and no longer clears the flag, so a constant
            # would leave every later poll already satisfied and read the
            # buffers mid-write.
            if self.res_params.res_use_copy_done_token:
                self._res_cache_copy_done_token = _next_copy_done_token(
                    self._res_cache_copy_done_token
                )
                expected_flag = self._res_cache_copy_done_token
                self.res_copy_done.fill_(expected_flag)
            else:
                # Pre-token protocol: any nonzero means done, and the poller
                # clears the flag itself.
                expected_flag = None
                self.res_copy_done.fill_(1)

            # stream weights
            self._raw_embedding_streamer.stream(
                self.res_indices,
                self.res_weights,
                (
                    self.res_identities
                    if prefetched_info.hash_zch_identities is not None
                    else None
                ),
                (
                    self.res_runtime_meta
                    if prefetched_info.hash_zch_runtime_meta is not None
                    else None
                ),
                self.res_count,
                self._res_require_copy,  # require_tensor_copy
                self._res_sync_copy,  # blocking_tensor_copy
                self.res_copy_done,  # copy_done_flag - UVA flag tensor for GPU-CPU sync
                expected_flag_value=expected_flag,
            )

            self._ship_hbm_rows(prefetched_info)

    @torch.jit.ignore
    def _grown_res_host_buf_if_needed(
        self,
        buf: torch.Tensor | None,
        num_rows: int,
        row_shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return `buf` if it already holds `num_rows` rows, else a larger one.

        Never shrunk, and reused across drains. Host-mapped regardless of
        `self.uvm_host_mapped`: the C++ streamer reads these through raw CPU
        pointers.
        """
        if buf is not None and buf.shape[0] >= num_rows:
            return buf

        return torch.ops.fbgemm.new_unified_tensor(
            torch.zeros(1, device=self.current_device, dtype=dtype),
            (max(num_rows, 1), *row_shape),
            is_host_mapped=True,
        )

    @torch.jit.ignore
    def _ship_hbm_rows(self, prefetched_info: PrefetchedInfo) -> None:
        """Gather and ship the rows this iteration's drain selected."""
        drained_rows = prefetched_info.res_hbm_indices
        if drained_rows is None:
            return
        num_drained_rows = drained_rows.size(0)

        with record_function(f"## res_hbm_ship {self.timestep} {self.uuid} ##"):
            # The staging buffers below are grow-and-keep, so this drain must
            # not overwrite them while the previous drain's copy pool is still
            # reading. stream()'s own join cannot cover it: that one runs at the
            # start of the ship, after the caller has already written.
            self._raw_embedding_streamer.join_hbm_dispatch_and_workers()

            self._res_hbm_indices_buf = self._grown_res_host_buf_if_needed(
                self._res_hbm_indices_buf, num_drained_rows, (), torch.long
            )
            self._res_hbm_weights_buf = self._grown_res_host_buf_if_needed(
                self._res_hbm_weights_buf,
                num_drained_rows,
                (self.max_D,),
                self.weights_dev.dtype,
            )
            self._res_hbm_indices_buf[:num_drained_rows].copy_(drained_rows)
            self._res_hbm_count_buf[:1].fill_(num_drained_rows)
            self._gather_res_rows(
                drained_rows,
                self._res_hbm_weights_buf[:num_drained_rows],
                self.weights_dev,
            )
            if self._res_hbm_row_identities is not None:
                self._res_hbm_identities_buf = self._grown_res_host_buf_if_needed(
                    self._res_hbm_identities_buf, num_drained_rows, (1,), torch.long
                )
                torch.index_select(
                    self._res_hbm_row_identities,
                    0,
                    drained_rows,
                    out=self._res_hbm_identities_buf[:num_drained_rows].view(-1),
                )
            if self._res_hbm_row_runtime_meta is not None:
                self._res_hbm_runtime_meta_buf = self._grown_res_host_buf_if_needed(
                    self._res_hbm_runtime_meta_buf,
                    num_drained_rows,
                    (self._res_hbm_row_runtime_meta.size(1),),
                    self._res_hbm_row_runtime_meta.dtype,
                )
                torch.index_select(
                    self._res_hbm_row_runtime_meta,
                    0,
                    drained_rows,
                    out=self._res_hbm_runtime_meta_buf[:num_drained_rows],
                )

            if self.res_params.res_use_copy_done_token:
                self._res_hbm_copy_done_token = _next_copy_done_token(
                    self._res_hbm_copy_done_token
                )
                expected_flag = self._res_hbm_copy_done_token
                self._res_hbm_copy_done.fill_(expected_flag)
            else:
                # Pre-token protocol: any nonzero means done, and the poller
                # clears the flag itself.
                expected_flag = None
                self._res_hbm_copy_done.fill_(1)
            self._raw_embedding_streamer.stream(
                indices=self._res_hbm_indices_buf[:num_drained_rows],
                weights=self._res_hbm_weights_buf[:num_drained_rows],
                identities=(
                    self._res_hbm_identities_buf[:num_drained_rows]
                    if self._res_hbm_row_identities is not None
                    else None
                ),
                runtime_meta=(
                    self._res_hbm_runtime_meta_buf[:num_drained_rows]
                    if self._res_hbm_row_runtime_meta is not None
                    else None
                ),
                count=self._res_hbm_count_buf[:1],
                require_tensor_copy=self._res_require_copy,
                blocking_tensor_copy=False,
                copy_done_flag=self._res_hbm_copy_done,
                use_hbm=True,
                expected_flag_value=expected_flag,
            )

    @staticmethod
    @torch.jit.ignore
    def _get_prefetched_info(
        linear_indices: torch.Tensor,
        linear_cache_indices_merged: torch.Tensor,
        total_cache_hash_size: int,
        hash_zch_identities: torch.Tensor | None,
        hash_zch_runtime_meta: torch.Tensor | None,
        max_indices_length: int,
    ) -> PrefetchedInfo:
        (
            linear_unique_cache_indices,
            linear_unique_cache_indices_length,
            linear_unique_cache_indices_cnt,
            linear_unique_cache_inverse_indices,
        ) = torch.ops.fbgemm.get_unique_indices_with_inverse(
            linear_cache_indices_merged,
            total_cache_hash_size,
            compute_count=True,
            compute_inverse_indices=True,
        )
        # pure cpu op, no need to sync, to avoid the indices out size the weights buffer
        max_len = min(
            max_indices_length,
            linear_unique_cache_indices.size(0),
        )
        if max_len < linear_unique_cache_indices.size(0):
            linear_unique_cache_indices_length.clamp_(max=max_len)
            # linear_unique_indices is the result after deduplication and sorting
            linear_unique_cache_indices = linear_unique_cache_indices.narrow(
                0, 0, max_len
            )
        # Compute cumulative sum as indices for selecting unique elements to
        # map hash_zch_identities and hash_zch_runtime_meta to linear_unique_indices
        count_cum_sum = torch.ops.fbgemm.asynchronous_complete_cumsum(
            linear_unique_cache_indices_cnt
        )
        # count_cum_sum will be one more element than linear_unique_cache_indices_cnt
        count_cum_sum = count_cum_sum.narrow(0, 0, max_len)
        # clamp the uninitialized elements to avoid out of bound access
        # the uninitialized elements will be sliced out by linear_unique_cache_indices_length
        # directly using linear_unique_cache_indices_length requires a sync
        count_cum_sum.clamp_(min=0, max=linear_unique_cache_inverse_indices.size(0) - 1)

        # Select indices corresponding to first occurrence of each unique element
        linear_unique_inverse_indices = (
            linear_unique_cache_inverse_indices.index_select(dim=0, index=count_cum_sum)
        )
        # same as above clamp
        linear_unique_inverse_indices.clamp_(min=0, max=linear_indices.size(0) - 1)
        linear_unique_indices = linear_indices.index_select(
            dim=0, index=linear_unique_inverse_indices
        )
        if hash_zch_identities is not None:
            # Map hash_zch_identities to unique indices
            hash_zch_identities = hash_zch_identities.index_select(
                dim=0, index=linear_unique_inverse_indices
            )

        if hash_zch_runtime_meta is not None:
            # Map hash_zch_runtime_meta to unique indices
            hash_zch_runtime_meta = hash_zch_runtime_meta.index_select(
                dim=0, index=linear_unique_inverse_indices
            )

        return PrefetchedInfo(
            linear_unique_indices,
            linear_unique_cache_indices,
            linear_unique_cache_indices_length,
            hash_zch_identities,
            hash_zch_runtime_meta,
        )

    @torch.jit.ignore
    def _res_compact_due(self) -> bool:
        """Whether to compact now, so that the next iteration is the one that
        streams.

        The caller has already ticked the counter for this iteration, so
        `counter + 1` is the NEXT call: compact when that next call is the one
        landing on the interval of any table in the lane.

        The counter is its own rather than `self.timestep`: what is controlled
        is the interval between drains of THIS TBE, not alignment to any global
        step.
        """
        return any(
            (self._res_drain_counter + 1) % drain_interval == 0
            for _, _, drain_interval in self._res_hbm_table_drain_intervals
        )

    @torch.jit.ignore
    def _drain_hbm_rows(self, prefetched_info: PrefetchedInfo) -> None:
        """Advance the drain, which spans two iterations: it compacts and clears
        the accumulated marks one call before the interval, and hands those rows
        to `prefetched_info` on the next call, which is where the interval lands.

        Runs once per prefetch. The pickup comes first so the count it reads was
        queued at least an iteration ago and costs nothing to read.
        """
        prefetched_info.res_hbm_indices = self._pickup_drained_rows()
        self._res_drain_counter += 1
        if self._res_compact_due():
            self._compact_marked_rows()

    @torch.jit.ignore
    def _compact_marked_rows(self) -> None:
        """Compact the marked rows into row ids and clear them, without waiting.

        Leaves the result pending for `_pickup_drained_rows` to slice next
        iteration; nothing here blocks the host.
        """
        with record_function(f"## res_drain {self.timestep} {self.uuid} ##"):
            # Which rows this drain may ship: marked, and streamed by RES.
            drain_mask = self._res_rows_seen & self._res_hbm_linear_mask
            next_call = self._res_drain_counter + 1
            table_drain_intervals = self._res_hbm_table_drain_intervals
            # A table off its period keeps its marks for its own drain.
            for first_row, num_rows, drain_interval in table_drain_intervals:
                if next_call % drain_interval != 0:
                    drain_mask.narrow(0, first_row, num_rows).zero_()
            rows, count = res_bitmap_compact(drain_mask)
            self._res_rows_seen.masked_fill_(drain_mask, False)
            # Hand the count to the host without waiting on it. `rows` stays
            # unsliced until the pickup, which is what the deferral costs: the
            # compaction buffer is held for one iteration per drain.
            self._res_drain_count_cpu.copy_(count, non_blocking=True)
            self._res_drain_event.record()
            self._res_compacted_rows = rows

    @torch.jit.ignore
    def _pickup_drained_rows(self) -> Tensor | None:
        """Slice the pending drain with a count queued an iteration ago.

        None when no drain is pending or it selected nothing. A drain still
        pending at shutdown is lost: the compact cleared its bits eagerly, so
        nothing will select those rows again.
        """
        rows = self._res_compacted_rows
        if rows is None:
            return None
        self._res_compacted_rows = None
        # Queued an iteration ago, so it has almost certainly landed and this
        # costs nothing -- that is what deferring buys. If it has not, we block
        # here: the block moved by an iteration, it did not disappear.
        if not self._res_drain_event.query():
            self._res_drain_event.synchronize()
        drain_count = int(self._res_drain_count_cpu.item())
        if drain_count == 0:
            return None
        # `rows[:n]` is a view into the compaction buffer, which is one int64
        # per row of EVERY table in this TBE plus the sentinel -- sized by the
        # bitmap, not by how few rows drained. `clone()` frees it here instead
        # of holding it for the iteration or two the slice spends in
        # prefetched_info_list.
        return rows[:drain_count].clone()

    @torch.jit.ignore
    def _store_prefetched_tensors(
        self,
        indices: torch.Tensor,
        offsets: torch.Tensor,
        vbe_metadata: invokers.lookup_args.VBEMetadata | None,
        linear_cache_indices_merged: torch.Tensor,
        final_lxu_cache_locations: torch.Tensor,
        hash_zch_identities: torch.Tensor | None,
        hash_zch_runtime_meta: torch.Tensor | None,
    ) -> None:
        """
        NOTE: this needs to be a method with jit.ignore as the identities tensor is conditional.
        This function stores the prefetched tensors for the raw embedding streaming.
        """
        if not self.enable_raw_embedding_streaming:
            return

        with record_function(
            f"## uvm_save_prefetched_rows {self.timestep} {self.uuid} ##"
        ):
            if not self.lxu_cache_weights.numel():
                # No UVM cache, so nothing to dedup or mask against. Every
                # constructor field is read only by `raw_embedding_stream`'s
                # cache block, which this TBE skips, so empties are enough to
                # carry `res_hbm_indices` from the drain to the ship.
                # `empty`, not `indices[:0]`: a view would pin the full-width
                # parent for the one or two iterations this rides the queue.
                # int64 to match what a linearized index would have been.
                empty = torch.empty(0, dtype=torch.long, device=indices.device)
                prefetched_info = PrefetchedInfo(
                    empty,
                    empty,
                    torch.zeros(1, dtype=torch.int32, device=indices.device),
                    None,
                    None,
                )
                self._drain_hbm_rows(prefetched_info)
                self.prefetched_info_list.append(prefetched_info)
                return

            linearize_indices = torch.ops.fbgemm.linearize_cache_indices(
                self.hash_size_cumsum,
                indices,
                offsets,
                vbe_metadata.B_offsets if vbe_metadata is not None else None,
                vbe_metadata.max_B if vbe_metadata is not None else -1,
            )

            cache_hit_mask = final_lxu_cache_locations != -1
            # Scope streaming to res_enabled_table (empty list => all tables);
            # also filters out indices from tables without UVM_CACHE enabled.
            if not self._res_all_features_enabled:
                enabled_feature_mask, _ = self._get_enabled_feature_mask_and_indices(
                    linearize_indices
                )
                valid_mask = cache_hit_mask & enabled_feature_mask
            else:
                valid_mask = cache_hit_mask

            linear_cache_indices_merged_masked = torch.where(
                valid_mask,
                linear_cache_indices_merged,
                self.total_cache_hash_size,
            )
            # -1 indices are ignored in raw_embedding_streamer.
            linearize_indices_masked = torch.where(
                valid_mask,
                linearize_indices,
                -1,
            )
            # Process hash_zch_identities using helper function
            prefetched_info = self._get_prefetched_info(
                linearize_indices_masked,
                linear_cache_indices_merged_masked,
                self.total_cache_hash_size,
                hash_zch_identities,
                hash_zch_runtime_meta,
                self.lxu_cache_weights.size(0),
            )
            if self._res_hbm_streaming:
                self._drain_hbm_rows(prefetched_info)

            self.prefetched_info_list.append(prefetched_info)

    @torch.jit.ignore
    def __report_input_params_factory(
        self,
    ) -> Callable[..., None] | None:
        """
        This function returns a function pointer based on the environment variable `FBGEMM_REPORT_INPUT_PARAMS_INTERVAL`.

        If `FBGEMM_REPORT_INPUT_PARAMS_INTERVAL` is set to a value greater than 0, it returns a function pointer that:
        - Reports input parameters (TBEDataConfig).
        - Writes the output as a JSON file.

        If `FBGEMM_REPORT_INPUT_PARAMS_INTERVAL` is not set or is set to 0, it returns a dummy function pointer that performs no action.
        """
        try:
            if self._feature_is_enabled(FeatureGateName.TBE_REPORT_INPUT_PARAMS):
                from fbgemm_gpu.tbe.monitoring.bench_params_reporter import (
                    TBEBenchmarkParamsReporter,
                )

                reporter = TBEBenchmarkParamsReporter.create()
                return reporter.report_stats
        except Exception:
            return None

        return None


class DenseTableBatchedEmbeddingBagsCodegen(nn.Module):
    """
    Table-batched version of nn.EmbeddingBag(sparse=False)
    """

    weights: Tensor
    weights_offsets: Tensor
    D_offsets: Tensor
    total_D: int
    max_D: int
    hash_size_cumsum: Tensor
    total_hash_size_bits: int
    embedding_specs: list[tuple[int, int]]

    def __init__(
        self,
        embedding_specs: list[tuple[int, int]],  # tuple of (rows, dims)
        feature_table_map: list[int] | None = None,  # [T]
        weights_precision: SparseType = SparseType.FP32,
        pooling_mode: PoolingMode = PoolingMode.SUM,
        use_cpu: bool = False,
        output_dtype: SparseType = SparseType.FP32,
        use_mtia: bool = False,
    ) -> None:  # noqa C901  # tuple of (rows, dims,)
        super().__init__()
        self.uuid = str(uuid.uuid4())

        self.log(
            f"Feature Gates: {[(feature.name, feature.is_enabled()) for feature in FeatureGateName]}"
        )

        self.pooling_mode = pooling_mode
        self.weights_precision = weights_precision
        self.output_dtype: int = output_dtype.as_int()

        self.use_cpu: bool = use_cpu
        self.use_mtia: bool = use_mtia

        assert not (use_cpu and use_mtia), "Cannot use CPU and MTIA at the same time"

        if self.use_cpu or self.pooling_mode == PoolingMode.NONE:
            assert output_dtype in [
                SparseType.FP32,
                SparseType.FP16,
                SparseType.BF16,
            ], "Fused pooled embedding quantization only supported for cuda."

        # pyre-fixme[8]: Attribute has type `device`; used as `int | device`.
        self.current_device: torch.device = (
            torch.device("cpu")
            if self.use_cpu
            else (
                torch.device(f"mtia:{torch.mtia.current_device()}")
                if self.use_mtia
                else torch.cuda.current_device()
            )
        )
        table_embedding_dtype = _table_embedding_dtype(
            weights_precision, self.current_device
        )

        self.embedding_specs = embedding_specs
        rows, dims = zip(*embedding_specs)
        T_ = len(self.embedding_specs)
        assert T_ > 0

        feature_table_map = (
            feature_table_map if feature_table_map is not None else list(range(T_))
        )
        T = len(feature_table_map)
        assert T_ <= T

        feature_dims = [dims[t] for t in feature_table_map]
        D_offsets = [0] + list(accumulate(feature_dims))
        self.total_D = D_offsets[-1]
        self.max_D = max(dims)
        self.register_buffer(
            "D_offsets",
            torch.tensor(D_offsets, device=self.current_device, dtype=torch.int32),
        )
        assert self.D_offsets.numel() == T + 1

        # Required for VBE
        self.register_buffer(
            "feature_dims",
            torch.tensor(feature_dims, device="cpu", dtype=torch.int64),
        )

        hash_size_cumsum = [0] + list(accumulate(rows))
        if hash_size_cumsum[-1] == 0:
            self.total_hash_size_bits: int = 0
        else:
            self.total_hash_size_bits: int = int(log2(float(hash_size_cumsum[-1])) + 1)
        # The last element is to easily access # of rows of each table by
        # hash_size_cumsum[t + 1] - hash_size_cumsum[t]
        hash_size_cumsum = [hash_size_cumsum[t] for t in feature_table_map] + [
            hash_size_cumsum[-1]
        ]
        self.register_buffer(
            "hash_size_cumsum",
            torch.tensor(
                hash_size_cumsum, device=self.current_device, dtype=torch.int64
            ),
        )
        weights_offsets = [0] + list(
            accumulate([row * dim for (row, dim) in embedding_specs])
        )
        self.weights = nn.Parameter(
            torch.randn(
                weights_offsets[-1],
                device=self.current_device,
                dtype=table_embedding_dtype,
            )
        )
        for feature in range(T):
            t = feature_table_map[feature]
            row, dim = embedding_specs[t]
            if (
                self.weights[weights_offsets[t] : weights_offsets[t + 1]].numel()
                != row * dim
            ):
                self.log(
                    f"row {row} dim {dim} feature {feature} t {t} {self.weights[weights_offsets[t] : weights_offsets[t + 1]].numel()}"
                )
            assert (
                self.weights[weights_offsets[t] : weights_offsets[t + 1]].numel()
                == row * dim
            )
            assert self.hash_size_cumsum[feature] == sum(
                row for (row, _) in embedding_specs[:t]
            )

        self.weights_physical_offsets: list[int] = weights_offsets
        weights_offsets = [weights_offsets[t] for t in feature_table_map]
        self.register_buffer(
            "weights_offsets",
            torch.tensor(
                weights_offsets, device=self.current_device, dtype=torch.int64
            ),
        )

    @torch.jit.ignore
    def log(self, msg: str) -> None:
        """
        Log with TBE id prefix to distinguish between multiple TBE instances
        per process

        Args:
            msg (str): The message to print

        Returns:
            None
        """
        logging.info(f"[TBE={self.uuid}] {msg}")

    @torch.jit.ignore
    def _generate_vbe_metadata(
        self,
        offsets: Tensor,
        batch_size_per_feature_per_rank: list[list[int]] | None,
    ) -> invokers.lookup_args.VBEMetadata:
        # Blocking D2H copy, but only runs at first call
        self.feature_dims = self.feature_dims.cpu()
        return generate_vbe_metadata(
            offsets,
            batch_size_per_feature_per_rank,
            self.pooling_mode,
            self.feature_dims,
            self.current_device,
        )

    def forward(
        self,
        indices: Tensor,
        offsets: Tensor,
        per_sample_weights: Tensor | None = None,
        feature_requires_grad: Tensor | None = None,
        batch_size_per_feature_per_rank: list[list[int]] | None = None,
    ) -> Tensor:
        # Generate VBE metadata
        vbe_metadata = self._generate_vbe_metadata(
            offsets, batch_size_per_feature_per_rank
        )

        # NOTE: Force offsets to have the same dtype as indices since the
        # kernels assume same dtype.  We might need to revisit the assumption
        # of same dtypes in the future.
        offsets = offsets.to(dtype=indices.dtype)

        # Force casting per_sample_weights to float
        if per_sample_weights is not None:
            per_sample_weights = per_sample_weights.float()

        return torch.ops.fbgemm.dense_embedding_codegen_lookup_function(
            dev_weights=self.weights,
            weights_offsets=self.weights_offsets,
            D_offsets=self.D_offsets,
            total_D=self.total_D,
            max_D=self.max_D,
            hash_size_cumsum=self.hash_size_cumsum,
            total_hash_size_bits=self.total_hash_size_bits,
            indices=indices,
            offsets=offsets,
            pooling_mode=self.pooling_mode,
            indice_weights=per_sample_weights,
            feature_requires_grad=feature_requires_grad,
            output_dtype=self.output_dtype,
            B_offsets=vbe_metadata.B_offsets,
            vbe_output_offsets_feature_rank=vbe_metadata.output_offsets_feature_rank,
            vbe_B_offsets_rank_per_feature=vbe_metadata.B_offsets_rank_per_feature,
            max_B=vbe_metadata.max_B,
            max_B_feature_rank=vbe_metadata.max_B_feature_rank,
            vbe_output_size=vbe_metadata.output_size,
        )

    @torch.jit.export
    def split_embedding_weights(self) -> list[Tensor]:
        """
        Returns a list of weights, split by table
        """
        splits = []
        for t, (rows, dim) in enumerate(self.embedding_specs):
            offset = self.weights_physical_offsets[t]
            splits.append(
                self.weights.detach()[offset : offset + rows * dim].view(rows, dim)
            )
        return splits

    def init_embedding_weights_uniform(self, min_val: float, max_val: float) -> None:
        splits = self.split_embedding_weights()
        for param in splits:
            param.uniform_(min_val, max_val)
