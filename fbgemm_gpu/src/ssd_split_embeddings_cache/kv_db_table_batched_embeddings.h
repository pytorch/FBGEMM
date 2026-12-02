/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#if defined(__x86_64__) || defined(__i386__) || \
    (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))
#include <mkl.h>
#endif
#include <condition_variable>
#include <mutex>
#include <optional>
#include <ostream>
#include <random>
#include <string>

#include <ATen/ATen.h>
#include <ATen/core/Dict.h>
#include <ATen/record_function.h>

#include <folly/container/F14Map.h>
#include <glog/logging.h>

#include <folly/Random.h>
#include <folly/concurrency/UnboundedQueue.h>
#include <folly/coro/BlockingWait.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/futures/Future.h>
#include <folly/hash/Hash.h>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <rocksdb/cache.h>
#include <rocksdb/db.h>
#include <rocksdb/filter_policy.h>
#include <rocksdb/rate_limiter.h>
#include <rocksdb/slice_transform.h>
#include <rocksdb/table.h>
#include <rocksdb/table_properties.h>

#include <folly/coro/Task.h>
#include "../dram_kv_embedding_cache/feature_evict.h"
#include "fbgemm_gpu/split_embeddings_cache/cachelib_cache.h"
#include "fbgemm_gpu/split_embeddings_cache/raw_embedding_streamer.h"
#include "fbgemm_gpu/utils/dispatch_macros.h"

namespace ssd {
class SnapshotHandle;
}

namespace kv_db {

/// @ingroup embedding-ssd
///
/// @brief Registration that pins the version of storage one logical read is
/// served from.
///
/// A backend whose read view can change underneath a running read returns one
/// of these from acquire_read_guard(); EmbeddingKVDB::get() holds it for the
/// whole lookup, so the L2 hit/miss split and the fetch filling those misses
/// cannot land on opposite sides of a view switch. Backends with a single,
/// unswitchable view return null.
class ReadGuard {
 public:
  virtual ~ReadGuard() = default;
};

/// @ingroup embedding-ssd
///
/// @brief It holds l2cache lookup results
///
/// num_misses is the number of misses in the l2 cache lookup
/// cached_addr_list is preallocated with number of lookups for better
/// parallelism
///   and invalid spot(cache misses) will stay as sentinel value
class CacheContext {
 public:
  explicit CacheContext(size_t num_keys) {
    cached_addr_list = std::vector<void*>(num_keys, nullptr);
  }
  // invalid spot will stay as sentinel value, this is trading space for better
  // parallelism
  std::atomic<int> num_misses{0};
  std::vector<void*> cached_addr_list;
};

/// @ingroup embedding-ssd
///
/// @brief rocksdb write mode
///
/// In SSD offloading there are 3 writes in each train iteration
/// FWD_ROCKSDB_READ: cache lookup will move uncached data from rocksdb into L2
/// cache on fwd path
///
/// FWD_L1_EVICTION: L1 cache eviciton will evict data into L2 cache on fwd path
///
/// BWD_L1_CNFLCT_MISS_WRITE_BACK: L1 conflict miss will insert into L2 for
/// embedding update on bwd path
///
/// All the L2 cache filling above will
/// potentially trigger rocksdb write once L2 cache is full
///
/// STREAM: placeholder for raw embedding streaming requests, it doesn't
/// directly interact with L2 and rocksDB
///
/// Additionally we will do ssd io on L2 flush
enum RocksdbWriteMode {
  FWD_ROCKSDB_READ = 0,
  FWD_L1_EVICTION = 1,
  BWD_L1_CNFLCT_MISS_WRITE_BACK = 2,
  FLUSH = 3,
  STREAM = 4,
};

/// @ingroup embedding-ssd
///
/// @brief queue item for background L2/rocksdb update
///
/// indices/weights/count are the corresponding set() params
///
/// read_handles is cachelib abstracted indices/embedding pair metadata, will be
/// later used on updating cachelib LRU queue as we separate it from
/// EmbeddingKVDB::get_cache()
///
/// mode is used for monitoring rocksdb write, checkout RocksdbWriteMode for
/// detailed explanation
struct QueueItem {
  at::Tensor indices;
  at::Tensor weights;
  at::Tensor count;
  RocksdbWriteMode mode;
  QueueItem(
      at::Tensor src_indices,
      at::Tensor src_weights,
      at::Tensor src_count,
      RocksdbWriteMode src_mode) {
    indices = src_indices;
    weights = src_weights;
    count = src_count;
    mode = src_mode;
  }
};

/// What a set_rows_with_feature_score call did with its rows.
struct FeatureScoreWriteCounts {
  int64_t inserted{0};
  int64_t overwritten{0};
  // Existing rows kept: without overwrite, or for a row of zeros.
  int64_t skipped_existing{0};
  // New keys not added, for a row of zeros.
  int64_t skipped_zero{0};
  // Existing rows that took their new score (replace_scores), kept or
  // overwritten.
  int64_t rescored{0};

  FeatureScoreWriteCounts& operator+=(const FeatureScoreWriteCounts& other) {
    inserted += other.inserted;
    overwritten += other.overwritten;
    skipped_existing += other.skipped_existing;
    skipped_zero += other.skipped_zero;
    rescored += other.rescored;
    return *this;
  }

  bool operator==(const FeatureScoreWriteCounts&) const = default;

  /// The counts keyed by their field names, as TorchScript returns them.
  c10::Dict<std::string, int64_t> to_dict() const {
    c10::Dict<std::string, int64_t> counts;
    counts.insert("inserted", inserted);
    counts.insert("overwritten", overwritten);
    counts.insert("skipped_existing", skipped_existing);
    counts.insert("skipped_zero", skipped_zero);
    counts.insert("rescored", rescored);
    return counts;
  }

  friend std::ostream& operator<<(
      std::ostream& os,
      const FeatureScoreWriteCounts& counts) {
    return os << "{inserted=" << counts.inserted
              << ", overwritten=" << counts.overwritten
              << ", skipped_existing=" << counts.skipped_existing
              << ", skipped_zero=" << counts.skipped_zero
              << ", rescored=" << counts.rescored << "}";
  }
};

/// @ingroup embedding-ssd
///
/// @brief A class for interacting with different cache layers and storage
/// layers, public calls are executed on cuda stream
///
/// Currently it is used by TBE to offload Key(Embedding Index)
/// Value(Embeddings) to DRAM, SSD or remote storage, to provide better
/// scalability without blowing up HBM resources
class EmbeddingKVDB : public std::enable_shared_from_this<EmbeddingKVDB> {
 public:
  explicit EmbeddingKVDB(
      int64_t num_shards,
      int64_t max_D,
      int64_t cache_size_gb = 0,
      int64_t unique_id = 0,
      int64_t ele_size_bytes = 2 /*assume by default fp16*/,
      bool enable_async_update = false,
      bool enable_raw_embedding_streamnig = false,
      int64_t res_store_shards = 0,
      int64_t res_server_port = 0,
      std::vector<std::string> table_names = {},
      std::vector<int64_t> table_offsets = {},
      const std::vector<int64_t>& table_sizes = {},
      int64_t flushing_block_size = 2000000000 /*2GB*/);

  virtual ~EmbeddingKVDB();

  /// Insert non-negative elements in <indices> and its paired embeddings
  /// from <weights> for the first <count> elements in the tensor.
  /// It will simply copy all 3 tensors and inject them into the background
  /// working item queue to be picked up for eviction/promotion handling between
  /// L2 cache and storage tier
  ///
  /// @param indices The 1D embedding index tensor, should skip on negative
  /// value
  /// @param weights The 2D tensor that each row(embeddings) is paired up with
  /// relative element in <indices>
  /// @param count A single element tensor that contains the number of indices
  /// to be processed
  ///
  /// @return None
  void set(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      const bool is_bwd = false);

  /// Find non-negative embedding indices in <indices> and fill up the
  /// related embeddings into <weights> for the first <count> elements in the
  /// tensor.
  /// It contains 3 steps:
  /// - L2 cache lookup
  /// - filling weights concurrently from L2 cache(cache hit) and
  /// storage tier(Rocksdb/PS) on cache miss
  /// - for cache misses, copy 3 tensors and inject them into the background
  /// working item queue to be picked up for eviction/promotion handling between
  /// L2 cache and storage tier
  ///
  /// @param indices The 1D embedding index tensor, should skip on negative
  /// value
  /// @param weights The 2D tensor that each row(embeddings) is paired up with
  /// relative element in <indices>
  /// @param count A single element tensor that contains the number of indices
  /// to be processed
  /// @param sleep_ms this is used to specifically sleep in get function, this
  /// is needed to reproduce synchronization situation deterministicly, in prod
  /// case this will be 0 for sure
  ///
  /// @return None
  /// @note weights will be updated from either L2 cache or storage tier
  void get(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      int64_t sleep_ms = 0);

  /// Pin the version of storage this lookup is served from.
  ///
  /// Called by get() as its first action and held until get() returns, so the
  /// L2 lookup and the fetch filling its misses are one read of one version.
  /// Without it, a view switch between the two returns a batch whose rows
  /// come from both.
  ///
  /// Only EmbeddingRocksDB can switch its read view mid-run, so only it
  /// overrides this.
  virtual std::shared_ptr<ReadGuard> acquire_read_guard() {
    return nullptr;
  }

  /// storage tier counterpart of function get()
  virtual folly::SemiFuture<std::vector<folly::Unit>> get_kv_db_async(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count) = 0;

  /// Same as get_kv_db_async(), for a read that is already registered.
  ///
  /// get() calls this so the fetch joins the registration
  /// acquire_read_guard() already took, rather than taking a second one and
  /// counting one logical read twice in flight. A null guard falls through to
  /// the unguarded call.
  virtual folly::SemiFuture<std::vector<folly::Unit>>
  get_kv_db_async_with_guard(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      const std::shared_ptr<ReadGuard>& /*read_guard*/) {
    return get_kv_db_async(indices, weights, count);
  }

  /// Read only the weight portion from storage, skipping the first
  /// width_offset elements of each stored row. Output weights has shape
  /// {N, stride} where stride = weights.size(1).
  virtual folly::SemiFuture<std::vector<folly::Unit>>
  get_kv_db_weights_only_async(
      const at::Tensor& /*indices*/,
      const at::Tensor& /*weights*/,
      const at::Tensor& /*count*/) {
    return folly::makeSemiFuture(std::vector<folly::Unit>());
  }

  /// Read only the metadata portion from storage (first metaheader_dim
  /// elements of each stored row). Output metadata has shape
  /// {N, metaheader_dim}.
  virtual folly::SemiFuture<std::vector<folly::Unit>>
  get_kv_db_metadata_only_async(
      const at::Tensor& /*indices*/,
      const at::Tensor& /*metadata*/,
      const at::Tensor& /*count*/) {
    return folly::makeSemiFuture(std::vector<folly::Unit>());
  }

  /// storage tier counterpart of function set()
  virtual folly::SemiFuture<std::vector<folly::Unit>> set_kv_db_async(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      const RocksdbWriteMode w_mode = RocksdbWriteMode::FWD_ROCKSDB_READ) = 0;

  virtual folly::SemiFuture<std::vector<folly::Unit>> set_kv_metadata_async(
      const at::Tensor& /*indices*/,
      const at::Tensor& /*metadata*/,
      const at::Tensor& /*count*/) {
    return folly::makeSemiFuture(std::vector<folly::Unit>());
  }

  virtual folly::SemiFuture<std::vector<folly::Unit>>
  set_kv_zch_eviction_metadata_async(
      at::Tensor indices,
      at::Tensor count,
      at::Tensor engage_show_count) = 0;

  virtual void set_embedding_cache_enrich_query_id_async(
      at::Tensor hashed_indices,
      at::Tensor unhashed_indices,
      at::Tensor count) = 0;

  /// Rewrites every stored embedding row as the values serving decodes from
  /// its rowwise publish (see RowStorage::serving_qdq_bit_rate), for
  /// rows that bypassed the enrichment write path, e.g. checkpoint restores.
  /// @return rows changed, or -1 where unsupported
  virtual int64_t serving_qdq_existing_rows() {
    return -1;
  }

  /// Raises unless set_rows_with_feature_score can write into this table (see
  /// there), for a writer that checks before its first write.
  virtual void check_feature_score_writes() const {
    FBEXCEPTION("Not implemented");
  }

  /// Synchronously stores rows of a cache-mode table written from outside the
  /// TBE, each with an initial feature score. A new key gets feature score
  /// init_scores[i] (a negative one is stored as 0) and the current timestamp.
  /// An existing key, including one promoted to the exclusive HBM tier, takes
  /// init_scores[i] as its score if replace_scores is set, whatever its row,
  /// and is overwritten, keeping its score, only if overwrite is set; else its
  /// row stays. A row all zeros, as given or as the serving QDQ below rounds
  /// it, adds no key and replaces no row (a miss reads zeros anyway): it counts
  /// as skipped_zero for a new key and skipped_existing for an existing one.
  /// Negative keys are skipped; a key past the tables' hash size fails the
  /// call.
  /// The rows written are first round-tripped in place in `weights` through
  /// the serving QDQ of the table's row storage: the caller hands over a
  /// staging tensor. They go to RES when raw embedding streaming is on; with
  /// trainer_rows, they are rows the trainer already has, which go only with
  /// KVZCH_ROW_WRITE_RES too, as the rows of set_embedding_cache_rows_async
  /// do. On a failed shard task, the rows stored, the failed task's included,
  /// are streamed before the error is rethrown. A key that repeats within the
  /// call takes its rows in order, the later ones as an existing key's,
  /// counted so: without overwrite the first row stored stays; with overwrite
  /// the last one does, and every row stored streams.
  /// Needs feature score eviction, or none, and
  /// KVZCH_FS_INCREMENTAL_HISTOGRAM=1 for the feature score eviction of a
  /// count-bound table in training (check_feature_score_writes). Pauses an
  /// ongoing eviction round, and in training does not interleave with a stream
  /// write (a checkpoint restore). The round pause counts no pausers: a TBE get
  /// or backward on the table that overlaps the call lifts the call's round
  /// pause, and the call lifts theirs, a cost in latency, not correctness.
  /// The copies a TBE keeps of the rows it overwrites, in L1 or a non-exclusive
  /// owner-local HBM cache, stay as they were.
  virtual FeatureScoreWriteCounts set_rows_with_feature_score(
      const at::Tensor& /*indices*/,
      const at::Tensor& /*weights*/,
      const at::Tensor& /*count*/,
      const at::Tensor& /*init_scores*/,
      bool /*overwrite*/,
      bool /*replace_scores*/,
      bool /*trainer_rows*/) {
    FBEXCEPTION("Not implemented");
  }

  /// Synchronously adds scores to the feature scores of the keys present,
  /// refreshing their timestamps; absent keys are left absent, and negative
  /// scores add nothing. A caller that reads the keys too can pass the scores
  /// to the read instead (get_with_found_mask), which adds them in its pass.
  /// Pauses an ongoing eviction round as set_rows_with_feature_score does: a
  /// TBE get or backward on the table that overlaps the call lifts the call's
  /// round pause, and the call lifts theirs, a cost in latency, not
  /// correctness.
  /// @return keys updated, or -1 without feature score eviction
  virtual int64_t add_feature_scores_existing_only(
      const at::Tensor& /*indices*/,
      const at::Tensor& /*count*/,
      const at::Tensor& /*scores*/) {
    FBEXCEPTION("Not implemented");
  }

  /// Writes rows into an embedding cache through its enrichment write path.
  /// Only the DRAM KV cache implements it; elsewhere it logs and returns.
  virtual void set_embedding_cache_rows_async(
      at::Tensor indices,
      at::Tensor weights,
      at::Tensor count);

  /// Sync fetch SIDs for publish. Cache-first: reads SIDs from kv_store if
  /// available, only calls remote (FeatureStore/OpenTab) for cache misses.
  /// Default no-op for non-DRAM backends.
  /// @return (vids_tensor, sids_tensor) both int64
  virtual std::tuple<at::Tensor, at::Tensor> fetch_sids_sync(
      at::Tensor /*hashed_indices*/,
      at::Tensor /*unhashed_indices*/,
      at::Tensor /*count*/) {
    return {at::empty({0}, at::kLong), at::empty({0}, at::kLong)};
  }

  virtual void compact() = 0;

  /// Flush L2 cache into backend storage
  /// @return None
  /// @note caller side should mananger the timing to make sure flush doens't
  /// happen at the same time as get/set
  /// @note flush only flushes L2 cache, if there is cache on the backend
  /// storage, that flush should be called as well
  void flush();

  // The function attaches the CUDA callback logic to the compute
  // stream to ensure that the data retrieval is carried out properly.
  // It internally invokes get to fetch values from the KV database.
  void get_cuda(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count);

  /// Read rows and publish per-row validity in found_mask. A zero mask entry
  /// means the corresponding weights row is unspecified and must not be read;
  /// implementations may deliberately leave it untouched to reuse scratch
  /// buffers without clearing every miss.
  void get_cuda_with_found_mask(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      const at::Tensor& found_mask);

  /// Synchronous get_cuda_with_found_mask() on CPU tensors, for callers that
  /// read on their own thread instead of a CUDA host callback. With scores
  /// (contiguous CPU float, finite, at least count entries), each row found
  /// also takes its score as add_feature_scores_existing_only adds it, in the
  /// same pass under the shard write lock, which serializes the read splits
  /// of a shard; without feature score eviction, the scores are checked and
  /// not applied, as there.
  void get_with_found_mask(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      const at::Tensor& found_mask,
      const std::optional<at::Tensor>& scores = std::nullopt);

  void set_cuda(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      const int64_t timestep,
      const bool is_bwd = false);

  void set_feature_score_metadata_cuda(
      const at::Tensor& indices,
      const at::Tensor& count,
      const at::Tensor& engage_show_count);

  void set_embedding_cache_enrich_query_id_cuda(
      const at::Tensor& hashed_indices,
      const at::Tensor& unhashed_indices,
      const at::Tensor& count);

  void set_embedding_cache_rows_cuda(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count);

  void stream_cuda(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      bool blocking_tensor_copy = true);

  void stream_sync_cuda();

  /**
   * @brief Get the memory usage of the map.
   *
   * @return Size of memory used by the map in bytes.
   */
  virtual size_t get_map_used_memsize_in_bytes() const {
    FBEXCEPTION("Not implemented");
  };

  /**
   * @brief pause any ongoing eviction, usually called before backend IO
   */
  virtual void pause_ongoing_eviction(bool /*force_resume*/ = false) {
    FBEXCEPTION("Not implemented");
  }

  /**
   * @brief resume ongoing eviction, if any, usually called when there won't be
   * backend IO for a while
   */
  virtual void resume_ongoing_eviction(bool /*force_pause*/ = false) {
    FBEXCEPTION("Not implemented");
  }

  /**
   * @brief resume ongoing eviction after every get() completes, for frontends
   * that never issue backward write-backs (e.g. embedding cache mode), which
   * are otherwise the only point where training resumes eviction
   */
  void set_resume_eviction_after_get(bool enable) {
    resume_eviction_after_get_.store(enable);
  }

  virtual std::optional<kv_mem::FeatureEvictMetricTensors>
  get_feature_evict_metric() const {
    FBEXCEPTION("Not implemented");
  }

  virtual void wait_until_eviction_done() {
    FBEXCEPTION("Not implemented");
  }

  /**
   * @brief Start a new eviction round.
   *
   * @param force skip the backend's local min-interval gate, for a caller
   * that has already decided across ranks to start the round; re-checking the
   * local wall clock would let some ranks drop it. A round in flight still
   * makes the call a no-op.
   */
  virtual void trigger_feature_evict(bool force = false);

  /**
   * @brief Whether this backend wants a new eviction round, whether no round
   * is in flight, and the reading the decision was made on (step, used bytes,
   * row count of the fullest count-bound table, or free bytes; diagnostic
   * only). `step` is the caller's logical step, not the backend's lookup count.
   *
   * Backends that do not self-evict return {false, true, 0}: no demand, and
   * neutral in the caller's cross-rank AND of `idle`.
   */
  virtual std::tuple<bool, bool, int64_t> should_trigger_evict(
      int64_t /*step*/,
      int64_t /*free_mem_bytes*/) {
    return {false, true, 0};
  }

  /**
   * @brief Whether the last finished round evicted more than 100 rows. The
   * training frontend backs off after a round that did not. Backends that do
   * not self-evict return true, so they never cause a backoff.
   */
  virtual bool last_eviction_sufficient() {
    return true;
  }

  /**
   * @brief Whether a checkpoint restore keeps the row timestamps saved in the
   * checkpoint. If false, every row in memory after a restore is stamped no
   * earlier than the restore, so no row can be past its TTL until a full TTL
   * has elapsed.
   */
  virtual bool restores_row_timestamps() const {
    return false;
  }

  /// With enabled, the rounds of a feature score policy decay the scores by
  /// the factors decay_feature_scores queues only, no longer on the policy's
  /// decay interval, so that a caller decays them on its own clock. A round
  /// takes the setting as it starts. Checkpoints do not keep it: the caller
  /// sets it again as it starts. Off by default.
  virtual void set_external_feature_score_decay(bool /*enabled*/) {
    FBEXCEPTION("Not implemented");
  }

  /// Queues a decay of the feature scores by factor, in (0, 1], for the next
  /// eviction round; needs set_external_feature_score_decay(true). The queued
  /// product stops at the smallest normal double.
  virtual void decay_feature_scores(double /*factor*/) {
    FBEXCEPTION("Not implemented");
  }

  /// Applies the factor queued by decay_feature_scores now, in a round that
  /// evicts nothing, and waits for it; needs
  /// set_external_feature_score_decay(true). It drives an ongoing round to its
  /// end first, resuming the rounds others pause, and returns early once
  /// triggers are suspended (a stream write). The round leaves the last
  /// eviction round's metrics and sufficiency, which eviction triggers read.
  /// A wait_until_eviction_done on another thread may return before it ends.
  virtual void apply_queued_feature_score_decay() {
    FBEXCEPTION("Not implemented");
  }

  /// The factor queued by decay_feature_scores that no round has taken yet,
  /// 1.0 if none: at least the smallest normal double, so that a restore can
  /// queue it again.
  virtual double pending_feature_score_decay() {
    FBEXCEPTION("Not implemented");
  }

  virtual bool is_evicting();

  /**
   * @brief need to support set backend_return_whole_row from frontend
   * if one model changed from SSD to DRAM, or vice versa we need to
   * support this API to change backend_return_whole_row
   */
  virtual void set_backend_return_whole_row(bool backend_return_whole_row);

  /// export internally collected L2 performance metrics out
  ///
  /// @param step the training step that caller side wants to report the stats
  /// @param interval report interval in terms of training step
  ///
  /// @return a list of doubles with predefined order for each metrics
  std::vector<double> get_l2cache_perf(
      const int64_t step,
      const int64_t interval);

  // reset L2 cache, this is used for unittesting to bypass l2 cache
  //
  // NOTE: this permanently disables L2 for the lifetime of this object; there
  // is no way to rebuild the cache afterwards. Use invalidate_l2_cache() if
  // you want an empty but still functioning L2.
  void reset_l2_cache();

  /// Whether rows evicted out of L2 have to be written down to the backend.
  ///
  /// Normally yes: L2 is write-back and an evicted row may be the only copy
  /// of the newest value. Must be false while the read path is served from a
  /// snapshot, when L2 holds pre-load values that would clobber rows a
  /// concurrent load has already written. Defaults to the legacy behaviour.
  virtual bool l2_eviction_write_back_enabled() const {
    return true;
  }

  /// Empty the L2 (host) cache while keeping it enabled.
  ///
  /// Cachelib has no bulk erase, so the cache is emptied by destroying the
  /// allocator and rebuilding from the original config. Unlike
  /// reset_l2_cache(), L2 is left empty and immediately usable.
  ///
  /// Needed after a read-snapshot switch: L2 sits in front of the backend, so
  /// a cached row is returned without the read reaching rocksdb and the
  /// switch would not affect it.
  ///
  /// Contents are dropped, not written down. That is safe only when the cache
  /// holds nothing newer than what the backend already has, which is the case
  /// in eval because every write-down path is gated on training mode. Do not
  /// call this on a training TBE with a dirty cache.
  ///
  /// Waits for the background fill queue to drain and takes the same
  /// l2_cache_mtx_ that get()/set() hold, so it is safe against concurrent
  /// lookups. No-op when L2 is disabled.
  void invalidate_l2_cache();

  /// TEST ONLY. Rebuild L2 empty with a capacity of <cache_size_bytes>.
  ///
  /// The constructor sizes L2 in whole GB, so forcing an eviction in a unit
  /// test would otherwise mean writing gigabytes of rows. No-op when L2 is
  /// disabled.
  void resize_l2_cache_for_testing(size_t cache_size_bytes);

  // block waiting for working items in queue to be finished, this is called by
  // get_cache() as embedding read should wait until previous write to be
  // finished, it could also be called in unitest to sync
  void wait_util_filling_work_done();

  // Returns the L2 cache hit rate as a percentage (0-100).
  // Reads counters without resetting them, unlike get_l2cache_perf().
  double get_l2_cache_hit_rate() const;

  /// The TBE's numeric id, the same value Python knows as `tbe_unique_id`.
  ///
  /// Exposed so subclasses can key log lines on the one identifier shared
  /// with Python; `unique_id_` itself is private.
  int64_t get_unique_id() const {
    return unique_id_;
  }

  virtual at::Tensor get_keys_in_range_impl(
      int64_t /* start */,
      int64_t /* end */,
      std::optional<int64_t> /* offset */) {
    FBEXCEPTION("Not implemented");
  }

  virtual at::Tensor get_kv_zch_eviction_metadata_impl(
      const at::Tensor& /* indices */,
      const at::Tensor& /* count */) {
    FBEXCEPTION("Not implemented");
  }

  virtual at::Tensor get_kv_zch_eviction_metadata_by_snapshot(
      const at::Tensor& indices,
      const at::Tensor& /* count */,
      const ssd::SnapshotHandle* /* snapshot_handle */) {
    return at::zeros_like(indices, at::kLong);
  }

  virtual std::pair<at::Tensor, at::Tensor>
  get_kv_zch_eviction_metadata_and_found_mask_by_snapshot(
      const at::Tensor& /* indices */,
      const at::Tensor& /* count */,
      const ssd::SnapshotHandle* /* snapshot_handle */) {
    FBEXCEPTION("Not implemented");
  }

  virtual std::vector<double> get_dram_kv_perf(
      const int64_t /* step */,
      const int64_t /* interval */) {
    FBEXCEPTION("Not implemented");
  }

  virtual void set_range_to_storage(
      const at::Tensor& weights,
      const int64_t start,
      const int64_t length) {
    const auto seq_indices =
        at::arange(start, start + length, at::TensorOptions().dtype(at::kLong));
    const auto count = at::tensor({length}, at::ScalarType::Long);
    folly::coro::blockingWait(set_kv_db_async(seq_indices, weights, count));
  }

  virtual void get_range_from_snapshot(
      const at::Tensor& /* weights */,
      const int64_t /* start */,
      const int64_t /* length */,
      const ssd::SnapshotHandle* /* snapshot_handle */,
      int64_t /* width_offset */ = 0,
      std::optional<int64_t> /* width_length */ = std::nullopt) {
    FBEXCEPTION("Not implemented");
  }

  virtual void set_kv_to_storage(
      const at::Tensor& /* ids */,
      const at::Tensor& /* weights */) {
    FBEXCEPTION("Not implemented");
  }

  virtual void get_kv_from_storage_by_snapshot(
      const at::Tensor& /* ids */,
      const at::Tensor& /* weights */,
      const ssd::SnapshotHandle* /* snapshot_handle */,
      int64_t /* width_offset */ = 0,
      std::optional<int64_t> /* width_length */ = std::nullopt) {
    FBEXCEPTION("Not implemented");
  }

  virtual int64_t get_max_D() {
    return max_D_;
  }

  virtual bool get_backend_return_whole_row() {
    // only DRAM backend can enable this for now
    return false;
  }

  /// Bytes per row of the raw INT8 row format read and written through uint8
  /// tensors (MetaHeader included), or 0 when the backend has no INT8 rows.
  virtual int64_t get_int8_row_bytes() {
    return 0;
  }

  /// Bytes per row of the backend's raw row format (INT8 or packed group-wise
  /// INT4, MetaHeader included), or 0 when the backend stores fp16 rows.
  virtual int64_t get_raw_row_bytes() {
    return get_int8_row_bytes();
  }

  /// Widest raw row the backend accepts on a load: rows of another raw format
  /// are re-quantized into its own.
  virtual int64_t get_max_raw_row_bytes() {
    return get_raw_row_bytes();
  }

  /// Decodes raw rows read from this backend (uint8, get_raw_row_bytes wide)
  /// to the fp16 whole rows a half-precision whole-row read returns.
  virtual at::Tensor decode_raw_rows(const at::Tensor& /*raw_rows*/) {
    TORCH_CHECK(false, "This backend does not decode raw rows");
  }

  /// Rows whose raw rows decode_raw_rows does not decode back to their fp16
  /// whole-row reads, or nullopt if this backend cannot decode its raw rows.
  virtual std::optional<int64_t> raw_rows_inexact_rows() {
    return std::nullopt;
  }

  /// Grows with every write that leaves such a row, including rows cleared
  /// again since.
  virtual int64_t raw_rows_inexact_writes() const {
    return 0;
  }

  virtual int64_t get_metaheader_width_in_front() {
    // will return non-zero if DRAM enables backend_return_whole_row
    return 0;
  }

  /// Get estimated number of keys stored in the backend.
  /// Override in subclasses that support this (e.g. RocksDB).
  virtual int64_t get_estimated_num_keys() {
    return 0;
  }

  /// Get cumulative total rows actually written to the backend.
  /// Override in subclasses that track this (e.g. RocksDB).
  virtual int64_t get_total_rows_written() const {
    return 0;
  }

 protected:
  /// The data of found_mask, checked as a contiguous CPU uint8 1D tensor with
  /// an entry for each of n rows.
  static uint8_t* checked_found_mask(const at::Tensor& found_mask, int64_t n);

 private:
  void maybe_resume_eviction_after_get();

  /// Find non-negative embedding indices in <indices> and shard them into
  /// #cachelib_pools pieces to be lookedup in parallel
  ///
  /// @param indices The 1D embedding index tensor, should skip on negative
  /// value
  /// @param count A single element tensor that contains the number of
  /// indices to be processed
  ///
  /// @return preallocated list of memory pointer with <count> size, cache
  /// miss or invalid embedding indices will have sentinel pointer(nullptr)
  /// @note element in <indices> will be updated to sentinel value on cache
  /// hit
  std::shared_ptr<CacheContext> get_cache(
      const at::Tensor& indices,
      const at::Tensor& count);

  /// Find non-negative embedding indices in <indices> and shard them into
  /// #cachelib_pools pieces, insert into Cachelib in parallel with their
  /// paired embeddings from <weights>
  ///
  /// @param indices The 1D embedding index tensor, should skip on negative
  /// value
  /// @param weights The 2D tensor that each row(embeddings) is paired up with
  /// relative element in <indices>
  /// @param count A single element tensor that contains the number of indices
  /// to be processed
  ///
  /// @return None if L2 is missing or no eviction, other wise return tuple of
  /// tensors with length of <count> containing L2 evicted embedding indices
  /// and embeddings, invalid pairs will have sentinel value(-1) on <indices>
  folly::Optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> set_cache(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count);

  /// Find valid cache pointer from <cached_addr_list> and memcopy the
  /// embeddings from L2 cache to the same slot(row id) in <weights>
  ///
  /// @param cached_addr_list The 1D vector containing L2 cache addr pointer,
  /// sentinel pointer on cache miss in the related slot value
  /// @param weights The 2D tensor that each row(embeddings) is paired up with
  /// relative slot in <cached_addr_list>
  ///
  /// @return None
  /// @note weigths will be updated on the slot that paired up with valid
  /// cache addr pointer
  folly::SemiFuture<std::vector<folly::Unit>> cache_memcpy(
      const at::Tensor& weights,
      const std::vector<void*>& cached_addr_list);

  /// update the L2 cache and backend storage with the given
  /// indices/weights/count
  ///
  /// @param indices The 1D embedding index tensor, should skip on negative
  /// value
  /// @param weights The 2D tensor that each row(embeddings) is paired up with
  /// relative element in <indices>
  /// @param count A single element tensor that contains the number of indices
  /// to be processed
  /// @param mode is used for monitoring rocksdb write, checkout
  /// RocksdbWriteMode for detailed explanation
  /// @param require_locking whether function will require locking, this is
  /// avoiding deadlock on get() since there will be a lock held on get()
  /// stack before calling update_cache_and_storage
  ///
  /// @return None
  void update_cache_and_storage(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      kv_db::RocksdbWriteMode mode,
      bool require_locking = true);

  virtual void flush_or_compact(const int64_t timestep) = 0;

  /// The same validity contract as get_cuda_with_found_mask(): weights rows
  /// with a zero mask entry are unspecified and may remain untouched. With
  /// scores, as get_with_found_mask().
  virtual folly::SemiFuture<std::vector<folly::Unit>>
  get_kv_db_async_with_found_mask(
      const at::Tensor& /*indices*/,
      const at::Tensor& /*weights*/,
      const at::Tensor& /*count*/,
      const at::Tensor& /*found_mask*/,
      const std::optional<at::Tensor>& /*scores*/) {
    FBEXCEPTION("Backend does not support found-mask reads");
  }

  virtual bool supports_found_mask_reads() const {
    return false;
  }

  void check_tensor_type_consistency(
      const at::Tensor& indices,
      const at::Tensor& weights);

  void check_found_mask_read(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& found_mask);

  void get_impl(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      const std::optional<at::Tensor>& found_mask,
      int64_t sleep_ms,
      const std::optional<at::Tensor>& scores = std::nullopt);

  std::unique_ptr<l2_cache::CacheLibCache> l2_cache_;
  // Config that l2_cache_ was built from, kept so invalidate_l2_cache() can
  // rebuild an empty cache with identical geometry. Empty when L2 is disabled.
  std::optional<l2_cache::CacheLibCache::CacheConfig> l2_cache_config_;
  // when flushing l2, the block size in bytes that we flush l2 progressively
  int64_t flushing_block_size_;
  const int64_t unique_id_;
  const int64_t num_shards_;
  const int64_t max_D_;
  std::vector<int64_t> sub_table_dims_;
  std::vector<int64_t> sub_table_hash_cumsum_;
  folly::Optional<at::ScalarType> index_dtype_{folly::none};
  folly::Optional<at::ScalarType> weights_dtype_{folly::none};
  std::unique_ptr<folly::CPUThreadPoolExecutor> executor_tp_;
  bool enable_async_update_;
  std::unique_ptr<std::thread> cache_filling_thread_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> resume_eviction_after_get_{false};
  // Condition variable for signaling between fill queue
  // producer/consumer/waiter. Replaces the previous spin-wait polling pattern
  // with proper CV notification.
  std::mutex fill_queue_mtx_;
  std::condition_variable fill_queue_cv_;
  // buffer queue that stores all the needed indices/weights/action_count to
  // fill up cache
  folly::USPSCQueue<QueueItem, true> weights_to_fill_queue_;
  // In non pipelining mode, the sequence is
  //   - get_cuda(): L2 read and insert L2 cache misses into queue for
  //                 bg L2 write
  //   - L1 cache eviction: insert into bg queue for L2 write
  //   - ScratchPad update: insert into bg queue for L2 write
  // in non-prefetch pipeline, cuda synchronization guarantee get_cuda()
  // happen after SP update in prefetch pipeline, cuda sync only guarantee
  // get_cuda() happen after L1 cache eviction pipeline case, SP bwd update
  // could happen in parallel with L2 read mutex is used for l2 cache to do
  // read / write exclusively
  std::mutex l2_cache_mtx_;

  // perf stats
  // --  perf of get() function
  // cache miss rate(cmr) is avged on cmr per iteration
  // instead of SUM(cache miss per interval) / SUM(lookups per interval)
  std::atomic<int64_t> num_cache_misses_{0};
  std::atomic<int64_t> num_lookups_{0};
  std::atomic<int64_t> num_evictions_{0};
  std::atomic<int64_t> get_total_duration_{0};
  std::atomic<int64_t> get_cache_lookup_total_duration_{0};
  std::atomic<int64_t> get_cache_lookup_wait_filling_thread_duration_{0};
  std::atomic<int64_t> get_weights_fillup_total_duration_{0};
  std::atomic<int64_t> get_cache_memcpy_duration_{0};
  std::atomic<int64_t> get_tensor_copy_for_cache_update_{0};
  std::atomic<int64_t> get_cache_lock_wait_duration_{0};

  // -- perf of set() function
  std::atomic<int64_t> set_tensor_copy_for_cache_update_{0};
  std::atomic<int64_t> set_cache_lock_wait_duration_{0};

  // -- commone path
  std::atomic<int64_t> total_cache_update_duration_{0};

 protected:
  std::unique_ptr<fbgemm_gpu::RawEmbeddingStreamer> raw_embedding_streamer_;
}; // class EmbeddingKVDB

} // namespace kv_db
