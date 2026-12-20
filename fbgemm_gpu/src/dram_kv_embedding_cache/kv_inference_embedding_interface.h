/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once
#include <ATen/core/ivalue.h>
#include <folly/coro/Task.h>
#include <folly/futures/Future.h>
#include <torch/script.h>

#include "feature_evict.h"

namespace kv_mem {

inline void validate_cache_hits_buffer(
    const at::Tensor& hits,
    int64_t num_lookups) {
  TORCH_CHECK(
      hits.defined() && hits.device().is_cpu() &&
          hits.scalar_type() == at::kBool && hits.dim() == 1 &&
          hits.is_contiguous() && hits.numel() >= num_lookups,
      "Cache hits must be a contiguous 1D CPU bool tensor with capacity for ",
      num_lookups,
      " lookups");
}

/// @ingroup KVMemEmbedding
///
/// @brief Interface for KV Inference Embedding implementations
///
/// This interface defines the core API that all KV embedding implementations
/// must provide, enabling different backend implementations (DRAM, SSD, etc.)
/// to be used interchangeably.
///
template <typename weight_type>
class KVInferenceEmbeddingInterface {
 public:
  virtual ~KVInferenceEmbeddingInterface() = default;

  /// Return the physical row capacity in bytes when it is known.
  virtual std::optional<int64_t> get_storage_row_bytes() const {
    return std::nullopt;
  }

  /// Initialize the initializers for weight initialization
  ///
  /// @param num_shards number of shards for the kvstore
  /// @param max_D the maximum dimension of embedding tensor
  /// @param uniform_init_lower the lower bound of the uniform distribution
  /// @param uniform_init_upper the upper bound of the uniform distribution
  /// @param row_storage_bitwidth storage bitwidth for each row
  /// @param disable_random_init whether to disable random initialization
  virtual void initialize_initializers(
      int64_t num_shards,
      int64_t max_D,
      double uniform_init_lower,
      double uniform_init_upper,
      int64_t row_storage_bitwidth,
      bool disable_random_init) = 0;

  /// Set whether a lookup miss returns an all-zero row. Called when the
  /// backend is installed into a wrapper; backends that take this at
  /// construction time keep the default no-op.
  ///
  /// @param disable_random_init whether to disable random initialization
  virtual void set_disable_random_init(bool /* disable_random_init */) {}

  /// Whether a lookup miss returns an all-zero row. nullopt defers to the
  /// wrapper's initializer settings.
  virtual std::optional<bool> missing_rows_are_zero() const {
    return std::nullopt;
  }

  /// Set embeddings in the KV store (sync version)
  ///
  /// @param indices The 1D embedding index tensor
  /// @param weights The 2D tensor containing embeddings
  /// @param count A single element tensor with number of indices to process
  /// @param inplace_update_ts Optional timestamp for inplace update
  virtual void set_kv_db_sync(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      std::optional<uint32_t> inplace_update_ts) = 0;

  virtual void set_kv_db_sync_with_value_versions(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      std::optional<uint32_t> inplace_update_ts,
      const at::Tensor& /* value_versions */,
      uint64_t /* watermark */,
      uint64_t /* epoch */) {
    set_kv_db_sync(indices, weights, count, inplace_update_ts);
  }

  /// Get embeddings from KV store (sync version)
  ///
  /// @param indices The 1D embedding index tensor
  /// @param weights The 2D tensor to be filled with embeddings
  /// @param count A single element tensor with number of indices to process
  virtual void get_kv_db_sync(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count) = 0;

  /// Set embeddings in the KV store (async inference version)
  ///
  /// @param indices The 1D embedding index tensor
  /// @param weights The 2D tensor containing embeddings
  /// @param count A single element tensor with number of indices to process
  /// @param inplace_update_ts Optional timestamp for inplace update
  /// @return SemiFuture for async completion
  virtual folly::SemiFuture<std::vector<folly::Unit>> inference_set_kv_db_async(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      std::optional<uint32_t> inplace_update_ts) = 0;

  /// Get embeddings from KV store (async)
  ///
  /// @param indices The 1D embedding index tensor
  /// @param weights The 2D tensor to be filled with embeddings
  /// @param count A single element tensor with number of indices to process
  /// @return SemiFuture for async completion
  virtual folly::SemiFuture<std::vector<folly::Unit>> get_kv_db_async(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count) = 0;

  // Read through normally and fill the CPU bool tensor with per-index hits.
  virtual void get_kv_db_with_hits(
      const at::Tensor& /* indices */,
      const at::Tensor& /* weights */,
      const at::Tensor& /* count */,
      const at::Tensor& /* hits */) {
    TORCH_CHECK(
        false, "This KV backend does not support lookup with cache hits");
  }

  /// Whether each key of the 1D CPU index tensor has a row, as a bool tensor,
  /// answered without reading rows. nullopt when the backend cannot do that.
  virtual std::optional<at::Tensor> contains_keys(
      const at::Tensor& /* indices */) {
    return std::nullopt;
  }

  /// Asks the backend to record which keys the next snapshot to start drops
  /// from the rows the store has, and returns the token
  /// take_published_snapshot_dropped_keys hands them over for. nullopt when
  /// the backend cannot, for example while another snapshot stages. A
  /// snapshot that drops more than `max_keys` keys hands over none.
  virtual std::optional<int64_t> request_dropped_keys(int64_t /* max_keys */) {
    return std::nullopt;
  }

  /// The keys the requested snapshot dropped, as a 1D int64 CPU tensor,
  /// handed over once. nullopt when the backend cannot tell, for example when
  /// that snapshot failed, has not published, was already taken, or a later
  /// snapshot published since. May also name keys that writes made while the
  /// snapshot staged added back.
  virtual std::optional<at::Tensor> take_published_snapshot_dropped_keys(
      int64_t /* token */) {
    return std::nullopt;
  }

  /// Compact the KV store (placeholder for future implementations)
  virtual void compact() = 0;

  /// Refresh the eviction timestamp of rows that already exist in the store,
  /// without reading or writing any embedding data.
  ///
  /// Lets a full-snapshot in-place update mark the rows the incoming snapshot
  /// will keep before any of its weights are streamed in, so the rows it drops
  /// can be evicted up front instead of after the store has already grown to
  /// the union of both snapshots.
  ///
  /// Callers must ensure no eviction is in flight, otherwise a block can be
  /// freed between the lookup and the timestamp write.
  ///
  /// @param indices The 1D embedding index tensor
  /// @param count A single element tensor with number of indices to process
  /// @param inplace_update_ts Timestamp to stamp onto matched rows
  /// @return Number of rows that were found and refreshed
  virtual int64_t mark_existing_keys(
      const at::Tensor& indices,
      const at::Tensor& count,
      uint32_t inplace_update_ts) = 0;

  /// Keep the rows the store already has for `indices` through the full
  /// snapshot update in progress, without reading or writing any embedding
  /// data: a store that evicts by timestamp stamps them with
  /// `inplace_update_ts` (mark_existing_keys), and one staging the snapshot
  /// carries them into it unchanged unless the snapshot wrote them. No
  /// eviction may run until it returns.
  ///
  /// @return How many of `indices` the store has, or nullopt when the backend
  /// cannot keep rows this way, e.g. a store without timestamp eviction
  virtual std::optional<int64_t> keep_live_keys(
      const at::Tensor& /* indices */,
      const at::Tensor& /* count */,
      uint32_t /* inplace_update_ts */) {
    return std::nullopt;
  }

  /// Trigger feature eviction
  ///
  /// @param inplace_update_ts Optional timestamp for eviction threshold
  virtual void trigger_feature_evict(
      std::optional<uint32_t> inplace_update_ts = std::nullopt) = 0;

  /// Maybe trigger eviction based on configured trigger mode
  virtual void maybe_evict() = 0;

  /// Wait until ongoing eviction completes
  virtual void wait_until_eviction_done() = 0;

  /// Get the total memory used by the KV store
  ///
  /// @return Memory size in bytes
  virtual size_t get_map_used_memsize_in_bytes() const = 0;

  /// Get the actual memory used by allocated chunks
  ///
  /// @return Memory size in bytes
  virtual size_t get_map_actual_used_chunk_in_bytes() const = 0;

  /// Get the number of rows in the KV store
  ///
  /// @return Number of rows
  virtual size_t get_num_rows() const = 0;

  /// Resume ongoing eviction
  ///
  /// @param force_resume Force resume even if not paused
  virtual void resume_ongoing_eviction(bool force_resume = false) = 0;

  /// Pause ongoing eviction
  ///
  /// @param force_pause Force pause even if not running
  virtual void pause_ongoing_eviction(bool force_pause = false) = 0;

  /// Log statistics for inplace update (inference only)
  virtual void log_inplace_update_stats() = 0;

  /// Get read-time (forward pass) hit rate stats and reset counters.
  /// Returns {hit_count, miss_count, total_count}.
  virtual std::vector<int64_t> get_read_hit_rate_stats() = 0;

  /// Get feature eviction metrics
  ///
  /// @return Optional metrics tensors
  virtual std::optional<FeatureEvictMetricTensors> get_feature_evict_metric()
      const = 0;

  /// Get performance metrics
  ///
  /// @param step Current step/iteration
  /// @param interval Reporting interval
  /// @return Vector of performance metrics
  virtual std::vector<double> get_dram_kv_perf(
      const int64_t step,
      const int64_t interval) = 0;

  /// Flush or compact at a specific timestep
  ///
  /// @param timestep The timestep for flush/compact
  virtual void flush_or_compact(const int64_t timestep) = 0;
};

} // namespace kv_mem
