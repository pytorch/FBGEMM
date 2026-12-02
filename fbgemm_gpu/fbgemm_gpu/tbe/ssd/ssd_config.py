#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

# pyre-ignore-all-errors[56]

"""
SSD/KVZCH-specific type definitions for TBE.

Contains EvictionPolicy, EnrichmentType, RowStoragePolicy, EnrichmentPolicy,
KVZCHParams, KVZCHTBEConfig, KVFound, and BackendType.
"""

import enum
from typing import NamedTuple


class EvictionPolicy(NamedTuple):
    eviction_trigger_mode: int = (
        0  # disabled, 0: disabled, 1: iteration, 2: mem_util, 3: manual, 4: id count, 5: free_mem
    )
    eviction_strategy: int = (
        0  # 0: timestamp, 1: counter , 2: counter + timestamp, 3: feature l2 norm 4: timestamp threshold 5: feature score
    )
    eviction_step_intervals: int | None = (
        None  # trigger_step_interval if trigger mode is iteration
    )
    eviction_mem_threshold_gb: int | None = (
        None  # eviction trigger condition if trigger mode is mem_util
    )
    counter_thresholds: list[int] | None = (
        None  # count_thresholds for each table if eviction strategy is counter
    )
    ttls_in_mins: list[int] | None = (
        None  # ttls_in_mins for each table if eviction strategy is timestamp
    )
    counter_decay_rates: list[float] | None = (
        None  # count_decay_rates for each table if eviction strategy is counter
    )
    feature_score_counter_decay_rates: list[float] | None = (
        None  # feature_score_counter_decay_rates for each table if eviction strategy is feature score
    )
    training_id_eviction_trigger_count: list[int] | None = (
        None  # Number of training IDs that, when exceeded, will trigger eviction for each table.
    )
    training_id_keep_count: list[int] | None = (
        None  # Target number of training IDs to retain in each table after eviction.
    )
    l2_weight_thresholds: list[float] | None = (
        None  # l2_weight_thresholds for each table if eviction strategy is feature l2 norm
    )
    threshold_calculation_bucket_stride: float | None = (
        0.2  # The width of each feature score bucket used for threshold calculation in feature score-based eviction.
    )
    threshold_calculation_bucket_num: int | None = (
        1000000  # 1M, Total number of feature score buckets used for threshold calculation in feature score-based eviction.
    )
    interval_for_insufficient_eviction_s: int = (
        # wait at least # seconds before trigger next round of eviction, if last finished eviction is insufficient
        # insufficient means we didn't evict enough rows, so we want to wait longer time to
        # avoid another insufficient eviction.
        # Uncoordinated (inference) eviction only; training spaces rounds in
        # batches, see eviction_insufficient_backoff_batch.
        600
    )
    interval_for_sufficient_eviction_s: int = (
        # wait at least # seconds before trigger next round of eviction, if last finished eviction is sufficient.
        # Uncoordinated (inference) eviction only; training spaces rounds in
        # batches, see eviction_check_interval_batch.
        60
    )
    interval_for_feature_statistics_decay_s: int = (
        24 * 3600  # 1 day, interval for feature statistics decay
    )
    meta_header_lens: list[int] | None = None  # metaheader length for each table
    eviction_free_mem_threshold_gb: int | None = (
        None  # Minimum free memory (in GB) required before triggering eviction when using free_mem trigger mode.
    )
    eviction_free_mem_check_interval_batch: int | None = (
        None  # Deprecated alias of eviction_check_interval_batch, honoured only for free_mem (5) when that is unset.
    )
    enable_eviction_for_feature_score_eviction_policy: list[bool] | None = (
        None  # enable eviction if eviction policy is feature score, false means no eviction
    )
    enable_ssd_writeback: bool = (
        False  # when True, evicted dirty blocks are written back to SSD via callback; when False, eviction deletes blocks directly
    )
    # Add new fields at the end only: positional construction and pickles of
    # earlier versions map values to fields by position.
    eviction_check_interval_batch: int | None = (
        None  # Batches between rank-synchronized checks, in every automatic mode. None picks the per-mode default in training.py.
    )
    eviction_insufficient_backoff_batch: int | None = (
        None  # Batches to wait after a round in which no rank evicted more than 100 rows. None picks the per-mode default.
    )
    eviction_free_mem_floor_gb: int | None = (
        None  # Host free memory (GiB) below which a rank votes for an urgent round. None picks the default; 0 disables it.
    )

    def validate(self) -> None:
        assert self.eviction_trigger_mode in [0, 1, 2, 3, 4, 5], (
            "eviction_trigger_mode must be 0, 1, 2, 3, 4, 5, "
            f"actual {self.eviction_trigger_mode}"
        )
        if self.eviction_trigger_mode == 0:
            return

        assert self.eviction_strategy in [0, 1, 2, 3, 4, 5], (
            "eviction_strategy must be 0, 1, 2, 3, 4 or 5, "
            f"actual {self.eviction_strategy}"
        )
        if self.eviction_trigger_mode == 1:
            assert (
                self.eviction_step_intervals is not None
                and self.eviction_step_intervals > 0
            ), (
                "eviction_step_intervals must be positive if eviction_trigger_mode is 1, "
                f"actual {self.eviction_step_intervals}"
            )
        elif self.eviction_trigger_mode == 2:
            assert (
                self.eviction_mem_threshold_gb is not None
            ), "eviction_mem_threshold_gb must be set if eviction_trigger_mode is 2"
        elif self.eviction_trigger_mode == 4:
            assert (
                self.training_id_eviction_trigger_count is not None
            ), "training_id_eviction_trigger_count must be set if eviction_trigger_mode is 4"
        elif self.eviction_trigger_mode == 5:
            assert (
                self.eviction_free_mem_threshold_gb is not None
            ), "eviction_free_mem_threshold_gb must be set if eviction_trigger_mode is 5"

        self._validate_coordination_fields()

        if self.eviction_strategy == 0:
            assert self.ttls_in_mins is not None, (
                "ttls_in_mins must be set if eviction_strategy is 0, "
                f"actual {self.ttls_in_mins}"
            )
        elif self.eviction_strategy == 1:
            assert self.counter_thresholds is not None, (
                "counter_thresholds must be set if eviction_strategy is 1, "
                f"actual {self.counter_thresholds}"
            )
            assert self.counter_decay_rates is not None, (
                "counter_decay_rates must be set if eviction_strategy is 1, "
                f"actual {self.counter_decay_rates}"
            )
            assert len(self.counter_thresholds) == len(self.counter_decay_rates), (
                "counter_thresholds and counter_decay_rates must have the same length, "
                f"actual {self.counter_thresholds} vs {self.counter_decay_rates}"
            )
        elif self.eviction_strategy == 2:
            assert self.counter_thresholds is not None, (
                "counter_thresholds must be set if eviction_strategy is 2, "
                f"actual {self.counter_thresholds}"
            )
            assert self.counter_decay_rates is not None, (
                "counter_decay_rates must be set if eviction_strategy is 2, "
                f"actual {self.counter_decay_rates}"
            )
            assert self.ttls_in_mins is not None, (
                "ttls_in_mins must be set if eviction_strategy is 2, "
                f"actual {self.ttls_in_mins}"
            )
            assert len(self.counter_thresholds) == len(self.counter_decay_rates), (
                "counter_thresholds and counter_decay_rates must have the same length, "
                f"actual {self.counter_thresholds} vs {self.counter_decay_rates}"
            )
            assert len(self.counter_thresholds) == len(self.ttls_in_mins), (
                "counter_thresholds and ttls_in_mins must have the same length, "
                f"actual {self.counter_thresholds} vs {self.ttls_in_mins}"
            )
        elif self.eviction_strategy == 3:
            assert self.l2_weight_thresholds is not None, (
                "l2_weight_thresholds must be set if eviction_strategy is 3, "
                f"actual {self.l2_weight_thresholds}"
            )
        elif self.eviction_strategy == 4:
            assert self.ttls_in_mins is not None, (
                "ttls_in_mins must be set if eviction_strategy is 4, "
                f"actual {self.ttls_in_mins}"
            )
        elif self.eviction_strategy == 5:
            assert self.feature_score_counter_decay_rates is not None, (
                "feature_score_counter_decay_rates must be set if eviction_strategy is 5, "
                f"actual {self.feature_score_counter_decay_rates}"
            )
            assert self.training_id_eviction_trigger_count is not None, (
                "training_id_eviction_trigger_count must be set if eviction_strategy is 5, "
                f"actual {self.training_id_eviction_trigger_count}"
            )
            assert self.training_id_keep_count is not None, (
                "training_id_keep_count must be set if eviction_strategy is 5, "
                f"actual {self.training_id_keep_count}"
            )
            assert self.threshold_calculation_bucket_stride is not None, (
                "threshold_calculation_bucket_stride must be set if eviction_strategy is 5, "
                f"actual {self.threshold_calculation_bucket_stride}"
            )
            assert self.threshold_calculation_bucket_num is not None, (
                "threshold_calculation_bucket_num must be set if eviction_strategy is 5, "
                f"actual {self.threshold_calculation_bucket_num}"
            )
            assert self.enable_eviction_for_feature_score_eviction_policy is not None, (
                "enable_eviction_for_feature_score_eviction_policy must be set if eviction_strategy is 5, "
                f"actual {self.enable_eviction_for_feature_score_eviction_policy}"
            )
            assert (
                len(self.enable_eviction_for_feature_score_eviction_policy)
                == len(self.training_id_keep_count)
                == len(self.feature_score_counter_decay_rates)
                == len(self.training_id_eviction_trigger_count)
            ), (
                "feature_score_counter_decay_rates, enable_eviction_for_feature_score_eviction_policy, training_id_keep_count, and training_id_eviction_trigger_count must have the same length, "
                f"actual {self.training_id_keep_count} vs {self.feature_score_counter_decay_rates} vs {self.enable_eviction_for_feature_score_eviction_policy} vs {self.training_id_eviction_trigger_count}"
            )

    def _validate_coordination_fields(self) -> None:
        # Optional: None picks a per-mode default in training.py.
        assert (
            self.eviction_check_interval_batch is None
            or self.eviction_check_interval_batch > 0
        ), (
            "eviction_check_interval_batch must be positive, "
            f"actual {self.eviction_check_interval_batch}"
        )

        assert (
            self.eviction_insufficient_backoff_batch is None
            or self.eviction_insufficient_backoff_batch > 0
        ), (
            "eviction_insufficient_backoff_batch must be positive, "
            f"actual {self.eviction_insufficient_backoff_batch}"
        )

        assert (
            self.eviction_free_mem_floor_gb is None
            or self.eviction_free_mem_floor_gb >= 0
        ), (
            "eviction_free_mem_floor_gb must be non-negative, "
            f"actual {self.eviction_free_mem_floor_gb}"
        )

        if (
            self.eviction_trigger_mode == 1
            and self.eviction_check_interval_batch is not None
            and self.eviction_step_intervals is not None
        ):
            # ITERATION passes through two independent gates: the frontend
            # cadence and the backend's iter % eviction_step_intervals. If the
            # cadence does not divide the interval, rounds land on the lcm of
            # the two and the mode silently under-fires.
            assert (
                self.eviction_step_intervals % self.eviction_check_interval_batch == 0
            ), (
                "for eviction_trigger_mode 1, eviction_check_interval_batch "
                f"({self.eviction_check_interval_batch}) must divide "
                f"eviction_step_intervals ({self.eviction_step_intervals}); "
                "leave it unset to derive it from eviction_step_intervals"
            )


class EnrichmentType(enum.IntEnum):
    IGR_LASER_EMBEDDING = 0
    IGR_LASER_SID = 1
    ONEFLOW_OPENTAB_SID = 2
    ONEFLOW_FEATURE_STORE_SID = 3
    # Test-only: in-process fake that returns deterministic embeddings derived
    # from the requested ID. Used by hermetic tests to exercise the
    # enrichment + EC.write() round trip without a real Laser tier.
    IN_MEMORY_TEST_ONLY = 4
    # 5 is reserved for ONEFLOW_FEATURE_STORE_EMBEDDING.
    ONEFLOW_OPENTAB_ID_LIST = 6


class EnrichmentResponseFormat(enum.IntEnum):
    JSON = 0
    THRIFT_FLOAT = 1
    THRIFT_INT64 = 2


class RowStoragePolicy(NamedTuple):
    """How an embedding_cache_mode table of the DRAM backend stores its rows,
    with or without enrichment. packed_storage and int8_storage encode every row
    written into the table, whoever writes it; serving_qdq_bit_rate alone applies
    to the writes its comment lists. The formats encode the first dim columns of
    a row, dim being the table dimension, and need FP16 weights."""

    # Rowwise bit rate the table is published at (0 = off). When set, the rows
    # of enrichment writes, of the trainer's row writes
    # (set_embedding_cache_rows_async, enriched tables only) and of
    # set_rows_with_feature_score are stored as the values serving decodes from
    # that publish, and rows restored from a checkpoint are rewritten as them
    # (serving_qdq_existing_rows). set and set_cuda writes (e.g. ssd_db.set,
    # direct_write_embedding, a flush's write-back) store their rows as given,
    # unless packed_storage.
    serving_qdq_bit_rate: int = 0
    # 0: the publish is rowwise (fp16 scale and bias per row). Otherwise the
    # publish is group-wise INT4 with one float8_e4m3fn scale per this many dims
    # (fbgemm.FloatOrHalfToGroupedInt4E4M3); requires serving_qdq_bit_rate 4.
    serving_qdq_group_size: int = 0
    # Store DRAM rows in that group-wise INT4 encoding (dim / 2 code bytes plus
    # dim / group_size scale bytes) instead of fp16. Reads and writes take and
    # return fp16 rows, except get_int8_payloads, which returns the stored
    # bytes. With SSDTableBatchedEmbeddingBags.set_int8_checkpoint_rows,
    # checkpoints carry these raw rows. Requires serving_qdq_bit_rate 4 and
    # serving_qdq_group_size 8.
    packed_storage: bool = False
    # Store DRAM rows as row-wise INT8 (dim codes, then fp32 scale and bias: the
    # INT8 publish row and the owner-local HBM row) instead of fp16. Reads and
    # writes take and return fp16 rows, except get_int8_payloads, which returns
    # the stored bytes. With SSDTableBatchedEmbeddingBags.set_int8_checkpoint_rows,
    # checkpoints carry these bytes instead of fp16 rows. Excludes
    # packed_storage and serving_qdq_bit_rate; needs a dim divisible by 4.
    int8_storage: bool = False

    def validate(self) -> None:
        """Raises ValueError unless the rules on these fields alone hold; the TBE
        checks the ones on the table (its dimension, weights precision and
        enrichment payload), raising ValueError too."""
        bit_rate = self.serving_qdq_bit_rate
        group_size = self.serving_qdq_group_size
        if bit_rate not in (0, 2, 4):
            raise ValueError(f"serving_qdq_bit_rate {bit_rate} not in 0, 2, 4")
        if group_size != 0 and not (
            bit_rate == 4 and group_size > 0 and group_size % 2 == 0
        ):
            raise ValueError(
                f"serving_qdq_group_size {group_size} needs serving_qdq_bit_rate 4 "
                "and a positive even group size"
            )
        if self.packed_storage and (bit_rate != 4 or group_size != 8):
            raise ValueError(
                "packed_storage needs serving_qdq_bit_rate 4 and "
                f"serving_qdq_group_size 8, got {bit_rate} and {group_size}"
            )
        if self.int8_storage and (self.packed_storage or bit_rate != 0):
            raise ValueError(
                "int8_storage excludes packed_storage and serving_qdq_bit_rate"
            )


def _repr_without_defaults_from(config: NamedTuple, first: str) -> str:
    """repr of a config without the fields from `first` on that are at their
    defaults."""
    later = config._fields[config._fields.index(first) :]
    fields = ", ".join(
        f"{name}={value!r}"
        for name, value in config._asdict().items()
        if not (name in later and value == config._field_defaults[name])
    )
    return f"{type(config).__name__}({fields})"


class EnrichmentPolicy(NamedTuple):
    # Model and method identifier
    enrichment_type: EnrichmentType = EnrichmentType.IGR_LASER_EMBEDDING
    # External provider name (e.g. Laser provider name)
    provider_name: str = ""
    # Client identifier for the external service
    client_id: str = ""
    # Dimension of data returned by the source
    enrichment_dim: int = 0
    # Deserialization format
    response_format: EnrichmentResponseFormat = EnrichmentResponseFormat.JSON
    # OpenTab/Maple configuration (used for ONEFLOW_OPENTAB_SID)
    opentab_tier_name: str = ""
    opentab_payload_ids: str = ""  # comma-separated, e.g. "31739"
    opentab_payload_types: str = ""  # comma-separated, e.g. "2"
    opentab_column_group_ids: str = ""  # comma-separated, e.g. "12"
    opentab_vec_payload_indexes: str = ""  # comma-separated, e.g. "0"
    opentab_timeout_ms: int = 5000
    opentab_batch_size: int = 100
    # Feature Store configuration (used for ONEFLOW_FEATURE_STORE_SID)
    fs_tier: str = ""
    fs_caller_id: str = ""
    fs_timeout_ms: int = 5000
    fs_batch_size: int = 500
    fs_feature_group_id: int = 0
    fs_feature_group_name: str = ""
    fs_feature_name: str = ""
    # Laser IGR batch size (0 = no batching, send all IDs in one RPC)
    laser_batch_size: int = 0
    # Appended to every Laser key, for tiers keyed on more than the raw ID
    # (e.g. ",v2" for a tier keyed "<id>,<version>")
    laser_key_suffix: str = ""
    # Several keys per ID: each ID is fetched as "<id><suffix>" for every
    # suffix in the same multiget (e.g. (",v1", ",v2")). The values are
    # concatenated in suffix order, so enrichment_dim is the total width, and an
    # ID is cached only when every key hits. Set this or laser_key_suffix, not
    # both.
    laser_key_suffixes: tuple[str, ...] = ()
    # Read enrichment rows directly from the DRAM backend in prefetch/forward.
    direct_backend_gather: bool = False
    # HBM budget for the direct-mapped owner-local cache. Zero disables it.
    owner_cache_size_mb: int = 0
    # Populate the owner-local cache with rows fetched on the read path.
    owner_cache_read_populate: bool = False
    # Limit read-path population to this many lookups. Zero means unlimited.
    owner_cache_read_populate_max_lookups: int = 0
    # Store owner-cache rows as rowwise INT8 unless matching the DRAM format.
    owner_cache_int8: bool = False
    # With quantized owner-cache rows (int8_storage or packed_storage) and an
    # FP32 output_dtype, decode straight into FP32 in one kernel.
    owner_cache_int8_fused_float: bool = False
    # Whole SMs the owner-cache gather leaves free for concurrent kernels such as
    # NCCL collectives: its grid is capped at (SM count - this) CTAs. 0 = uncapped.
    owner_cache_gather_reserved_sms: int = 0
    # serving_qdq_bit_rate, serving_qdq_group_size, packed_storage and
    # int8_storage store the table's rows as RowStoragePolicy does
    # (to_row_storage_policy()). Set them or KVZCHParams.row_storage_policy,
    # not both.
    serving_qdq_bit_rate: int = 0
    serving_qdq_group_size: int = 0
    packed_storage: bool = False
    # Exclusive owner-local cache: a row moved into the HBM cache is dropped
    # from DRAM (only its timestamp stays there), so the HBM budget adds
    # capacity instead of copying rows. Every lookup moves its missed rows into
    # empty slots; rows go back to DRAM when idle past the table TTL, rewritten,
    # or reset. Requires the DRAM backend, and replaces
    # owner_cache_read_populate.
    owner_cache_exclusive: bool = False
    # Most missed rows a lookup moves into HBM. Zero means every miss.
    owner_cache_exclusive_promote_max_rows: int = 0
    # Move missed rows into HBM on every this-many lookups.
    owner_cache_exclusive_promote_every_n: int = 1
    # The write-side promotion of trainer-written rows is also capped at
    # owner_cache_exclusive_promote_max_rows, and runs without a host sync: rows
    # not found in DRAM or already in HBM are skipped instead of picked out, and
    # only the rows past the cap are returned for retry (the others are promoted
    # on their first lookup). Requires owner_cache_exclusive.
    owner_cache_exclusive_masked_write_promote: bool = False
    # Probe every owner_cache_hit_metrics_every_n-th owner-cache lookup for its
    # hits, conflict misses (the slot holds another key) and empty-slot misses,
    # and count the trainer rows written; reported with the KV backend stats
    # (gather_ssd_cache_stats). Requires owner_cache_size_mb.
    owner_cache_hit_metrics: bool = False
    owner_cache_hit_metrics_every_n: int = 100
    # Trainer row writes (enrichment_write_rows of fp16 rows) also go straight
    # into the owner-local cache, encoded as the bytes DRAM stores for them,
    # instead of waiting for the next write to warm them; the exclusive cache
    # holds them as their only copy. Requires owner_cache_size_mb.
    owner_cache_write_direct: bool = False
    # See serving_qdq_bit_rate.
    int8_storage: bool = False

    # Match the DRAM row format instead of selecting it with owner_cache_int8.
    # Unset is off for a nonexclusive cache and implied by an exclusive cache.
    owner_cache_match_dram_format: bool | None = None
    # Use 16-way LRU sets instead of direct-mapped slots. Hits update access time.
    owner_cache_set_associative: bool = False

    def validate(self) -> None:
        if self.owner_cache_exclusive and self.owner_cache_match_dram_format is False:
            raise ValueError(
                "owner_cache_exclusive requires owner_cache_match_dram_format"
            )
        assert not (self.laser_key_suffix and self.laser_key_suffixes), (
            "set laser_key_suffix or laser_key_suffixes, not both, actual "
            f"{self.laser_key_suffix!r} and {self.laser_key_suffixes!r}"
        )
        num_suffixes = len(self.laser_key_suffixes)
        if num_suffixes > 1:
            assert self.enrichment_type == EnrichmentType.IGR_LASER_EMBEDDING, (
                "multiple laser_key_suffixes are only supported for "
                f"IGR_LASER_EMBEDDING, actual {self.enrichment_type}"
            )
            assert self.enrichment_dim % num_suffixes == 0, (
                "enrichment_dim must split evenly across laser_key_suffixes, "
                f"actual {self.enrichment_dim} for {num_suffixes} suffixes"
            )
        assert self.owner_cache_size_mb >= 0, "owner_cache_size_mb must be nonnegative"
        assert (
            self.owner_cache_read_populate_max_lookups >= 0
        ), "owner_cache_read_populate_max_lookups must be nonnegative"
        assert (
            not self.owner_cache_size_mb or self.direct_backend_gather
        ), "owner_cache_size_mb requires direct_backend_gather"
        assert (
            not self.owner_cache_read_populate or self.owner_cache_size_mb > 0
        ), "owner_cache_read_populate requires owner_cache_size_mb"
        assert (
            self.owner_cache_read_populate_max_lookups == 0
            or self.owner_cache_read_populate
        ), "bounded owner-cache population requires owner_cache_read_populate"
        assert (
            not self.owner_cache_int8 or self.owner_cache_size_mb > 0
        ), "owner_cache_int8 requires owner_cache_size_mb"
        assert (
            not self.owner_cache_int8_fused_float or self.owner_cache_int8
        ), "owner_cache_int8_fused_float requires owner_cache_int8"
        assert (
            self.owner_cache_gather_reserved_sms >= 0
        ), "owner_cache_gather_reserved_sms must be nonnegative"
        assert (
            self.owner_cache_gather_reserved_sms == 0 or self.owner_cache_size_mb > 0
        ), "owner_cache_gather_reserved_sms requires owner_cache_size_mb"
        assert not (
            self.owner_cache_exclusive and self.owner_cache_read_populate
        ), "owner_cache_exclusive replaces owner_cache_read_populate"
        assert (
            self.owner_cache_exclusive_promote_max_rows >= 0
        ), "owner_cache_exclusive_promote_max_rows must be nonnegative"
        assert (
            self.owner_cache_exclusive_promote_every_n >= 1
        ), "owner_cache_exclusive_promote_every_n must be positive"
        assert (
            not self.owner_cache_exclusive_masked_write_promote
            or self.owner_cache_exclusive
        ), "owner_cache_exclusive_masked_write_promote requires owner_cache_exclusive"
        assert (
            not self.owner_cache_hit_metrics or self.owner_cache_size_mb > 0
        ), "owner_cache_hit_metrics requires owner_cache_size_mb"
        assert (
            self.owner_cache_hit_metrics_every_n >= 1
        ), "owner_cache_hit_metrics_every_n must be positive"
        assert (
            not self.owner_cache_write_direct or self.owner_cache_size_mb > 0
        ), "owner_cache_write_direct requires owner_cache_size_mb"
        row_storage_policy = self.to_row_storage_policy()
        if row_storage_policy is not None:
            row_storage_policy.validate()
        assert (
            not self.int8_storage or self.enrichment_dim % 4 == 0
        ), f"int8_storage needs an enrichment_dim divisible by 4, actual {self.enrichment_dim}"

    def to_row_storage_policy(self) -> RowStoragePolicy | None:
        """The row storage its storage fields set, None with all of them off."""
        if not (
            self.serving_qdq_bit_rate
            or self.serving_qdq_group_size
            or self.packed_storage
            or self.int8_storage
        ):
            return None
        return RowStoragePolicy(
            serving_qdq_bit_rate=self.serving_qdq_bit_rate,
            serving_qdq_group_size=self.serving_qdq_group_size,
            packed_storage=self.packed_storage,
            int8_storage=self.int8_storage,
        )

    def __repr__(self) -> str:
        # The torchrec planner hashes str() of the policy into its context hash
        # and plan cache key. Leaving serving_qdq_* fields at 0, and the fields
        # declared after them at their defaults, out keeps both unchanged for
        # policies that do not use them.
        return _repr_without_defaults_from(self, "serving_qdq_bit_rate")


class KVZCHParams(NamedTuple):
    # global bucket id start and global bucket id end offsets for each logical table,
    # where start offset is inclusive and end offset is exclusive
    bucket_offsets: list[tuple[int, int]] | None = None
    # bucket size for each logical table
    # the value indicates corresponding input space for each bucket id, e.g. 2^50 / total_num_buckets
    bucket_sizes: list[int] | None = None
    # enable optimizer offloading or not
    enable_optimizer_offloading: bool = False
    # when enabled, backend will return whole row(metaheader + weight + optimizer) instead of weight only
    # can only be enabled when enable_optimizer_offloading is enabled
    backend_return_whole_row: bool = False
    eviction_policy: EvictionPolicy = EvictionPolicy()
    embedding_cache_mode: bool = False
    load_ckpt_without_opt: bool = False
    optimizer_type_for_st: str | None = None
    optimizer_state_dtypes_for_st: frozenset[tuple[str, int]] | None = None
    # Enrichment config for embedding cache enrichment from external sources
    enrichment_policy: EnrichmentPolicy | None = None
    feature_score_collection_enabled: bool = False
    # How an embedding_cache_mode table stores the rows written into it, with
    # or without enrichment_policy (whose storage fields it replaces).
    row_storage_policy: RowStoragePolicy | None = None
    # The rows of an embedding_cache_mode table of the DRAM backend are written
    # from outside the TBE (e.g. through its ssd_db), as enrichment writes an
    # enriched table's, rather than by direct_write_embedding. Its forwards
    # through L1 (not direct_backend_gather ones, which read no L1 row) must
    # run under torch.no_grad(). The L1 copies of the rows its forwards read
    # stay as they were when a writer overwrites the rows or the table evicts
    # them, until their slots are reused or
    # SSDTableBatchedEmbeddingBags.invalidate_l1_cache() drops them.
    externally_written: bool = False

    def effective_row_storage_policy(self) -> RowStoragePolicy | None:
        """row_storage_policy, else the one enrichment_policy's storage fields set."""
        if self.row_storage_policy is not None:
            return self.row_storage_policy
        if self.enrichment_policy is not None:
            return self.enrichment_policy.to_row_storage_policy()
        return None

    def validate(self) -> None:
        offsets = self.bucket_offsets if self.bucket_offsets is not None else []
        sizes = self.bucket_sizes if self.bucket_sizes is not None else []
        assert len(offsets) == len(sizes), (
            "bucket_offsets and bucket_sizes must have the same length, "
            f"actual {offsets} vs {sizes}"
        )
        self.eviction_policy.validate()
        assert (
            not self.backend_return_whole_row or self.enable_optimizer_offloading
        ), "backend_return_whole_row can only be enabled when enable_optimizer_offloading is enabled"
        if self.enrichment_policy is not None:
            self.enrichment_policy.validate()
        if self.externally_written and not self.embedding_cache_mode:
            raise ValueError("externally_written needs embedding_cache_mode")
        if self.row_storage_policy is not None:
            if not self.embedding_cache_mode:
                raise ValueError("row_storage_policy needs embedding_cache_mode")
            if (
                self.enrichment_policy is not None
                and self.enrichment_policy.to_row_storage_policy() is not None
            ):
                raise ValueError(
                    "set the row storage in row_storage_policy or "
                    "enrichment_policy, not both"
                )
            self.row_storage_policy.validate()


class KVZCHTBEConfig(NamedTuple):
    # Eviction trigger model for kvzch table: 0: disabled, 1: iteration, 2: mem_util, 3: manual, 4: id count, 5: free_mem
    kvzch_eviction_trigger_mode: int = 2  # mem_util
    # Minimum free memory (in GB) required before triggering eviction when using free_mem trigger mode.
    eviction_free_mem_threshold_gb: int = 200  # 200GB
    # Deprecated alias of eviction_check_interval_batch, honoured only for
    # free_mem (5). None rather than 1000, so that a config setting it is
    # distinguishable from one that does not; free_mem still defaults to 1000.
    eviction_free_mem_check_interval_batch: int | None = None
    # The width of each feature score bucket used for threshold calculation in feature score-based eviction.
    threshold_calculation_bucket_stride: float = 0.2
    # Total number of feature score buckets used for threshold calculation in feature score-based eviction.
    threshold_calculation_bucket_num: int | None = 1000000  # 1M
    # When true, we only save weight to kvzch backend and not optimizer state.
    load_ckpt_without_opt: bool = False
    # [DO NOT USE] This is for st publish only, do not set it in your config
    optimizer_type_for_st: str | None = None
    # [DO NOT USE] This is for st publish only, do not set it in your config
    optimizer_state_dtypes_for_st: frozenset[tuple[str, int]] | None = None
    # Enrichment policy for embedding cache enrichment from external sources (e.g. Laser)
    enrichment_policy: EnrichmentPolicy | None = None
    # Add new fields at the end only: positional construction and pickles of
    # earlier versions map values to fields by position.
    # Eviction timing in batches, passed to EvictionPolicy. None picks the
    # defaults in training.py.
    eviction_check_interval_batch: int | None = None
    eviction_insufficient_backoff_batch: int | None = None
    eviction_free_mem_floor_gb: int | None = None
    # Steps between rounds in iteration mode (1); EvictionPolicy.validate()
    # requires it there.
    eviction_step_intervals: int | None = None
    # DRAM usage (GB) above which mem_util (2) triggers. None reuses
    # l2_cache_size, as before.
    eviction_mem_threshold_gb: int | None = None
    # How the table stores the rows written into it (KVZCHParams). Like
    # externally_written, it applies to every embedding_cache_mode TBE of the
    # DRAM backend that takes this config: one shared by several cache tables
    # sets it for each.
    row_storage_policy: RowStoragePolicy | None = None
    # Its rows are written from outside the TBE, and its forwards through L1
    # must run under torch.no_grad() (KVZCHParams).
    externally_written: bool = False

    def __repr__(self) -> str:
        # The torchrec planner hashes str() of KeyValueParams, which holds this
        # config, into its context hash and plan cache key. Leaving the fields
        # from row_storage_policy on out while at their defaults keeps both
        # unchanged for configs that do not set them.
        return _repr_without_defaults_from(self, "row_storage_policy")


class KVFound(enum.IntEnum):
    """The values of the found mask of a DRAM KV read (get_with_found_mask,
    get_int8_payloads)."""

    ABSENT = 0
    FOUND = 1
    # Present, but only in the exclusive HBM tier (C++ kFoundOnlyInHbm). Only
    # get_with_found_mask reports it: get_int8_payloads reports ABSENT.
    ONLY_IN_HBM = 2
    # A packed row kept as fp16 for want of a serving fixed point, whose
    # stored bytes get_int8_payloads reads as zeros (C++ kFoundFp16Fallback).
    # Only get_int8_payloads reports it: get_with_found_mask reports FOUND.
    FP16_FALLBACK = 3


class BackendType(enum.IntEnum):
    SSD = 0
    DRAM = 1
    PS = 2
    DRAM_SSD = 3

    @classmethod
    def from_str(cls, key: str) -> "BackendType":
        lookup = {
            "ssd": BackendType.SSD,
            "dram": BackendType.DRAM,
            "ps": BackendType.PS,
            "dram_ssd": BackendType.DRAM_SSD,
        }
        if key in lookup:
            return lookup[key]
        else:
            raise ValueError(f"Cannot parse value into BackendType: {key}")
