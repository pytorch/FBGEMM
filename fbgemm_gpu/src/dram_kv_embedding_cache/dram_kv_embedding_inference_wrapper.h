/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <gflags/gflags_declare.h>
#include <torch/custom_class.h>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>
#include "deeplearning/fbgemm/fbgemm_gpu/src/dram_kv_embedding_cache/kv_inference_embedding_interface.h"

DECLARE_int64(dram_kv_embedding_num_shards);
DECLARE_bool(kv_embedding_async_get_set);
DECLARE_bool(kv_hbm_cache_lookup_phase_timing);
DECLARE_bool(kv_hbm_cache_invalidate_dropped_keys_only);
DECLARE_bool(kv_hbm_cache_direct_output);
DECLARE_bool(kv_hbm_cache_rocm_fast_paths);
DECLARE_int32(kv_hbm_cache_min_fused_admission_keys);
DECLARE_int64(kv_hbm_cache_direct_max_keys);
DECLARE_bool(kv_hbm_cache_skip_redundant_syncs);
DECLARE_bool(kv_hbm_cache_admit_zero_rows);
DECLARE_bool(kv_hbm_cache_sweep_absent_off_lock);
DECLARE_int32(kv_hbm_cache_async_fetch_threads);
DECLARE_int32(kv_hbm_cache_async_fetch_timeout_ms);
DECLARE_bool(kv_hbm_cache_hostfn_timing);
DECLARE_bool(kv_hbm_cache_async_zero_copy_rows);
DECLARE_int64(kv_hbm_cache_async_zero_copy_max_rows);
DECLARE_bool(kv_hbm_cache_direct_mapped_status);
DECLARE_int64(kv_hbm_cache_direct_mapped_status_max_misses);
DECLARE_bool(kv_hbm_cache_async_fetch_wait_value);

namespace fbgemm_gpu {

class KVHbmRowCache;
class KVBackendMutationState;

// Coverage of one get_embeddings call. Unique and HBM counts are zero when the
// call bypassed the HBM cache; backend keys are those served by the backend.
struct KVLookupCoverage {
  int64_t keys = 0;
  int64_t zero_rows = 0;
  int64_t backend_keys = 0;
  int64_t hbm_unique_keys = 0;
  int64_t hbm_unique_hits = 0;
};

// Tables with planned HBM cache rows export their lookup coverage as fb303
// sums fbgemm.kv_lookup.<device>.<count>: host-known counts after each lookup,
// and device-computed counts once their asynchronous device-to-host copy
// lands, at most about once a second per device. CUDA lookups compute the
// device counts on a sample of calls, scaled to estimate the totals. The fb303
// counter fbgemm.kv_hbm_cache.disabled_backends counts KV backends with HBM
// caches whose caches are disabled. With --kv_hbm_cache_async_fetch_threads
// the fb303 sums fbgemm.kv_hbm_cache.<device>.async_fetch_errors and
// .async_fetch_timeouts count the asynchronous miss reads that failed and the
// streams that stopped waiting for one, both of which served zero rows for
// the misses, and .direct_capacity_fallbacks the direct lookups that read
// their misses synchronously because their cache already ran 4. With
// --kv_hbm_cache_hostfn_timing the fb303 sums
// fbgemm.kv_hbm_cache.<device>.async_hostfn_waits, .async_hostfn_queue_us and
// .async_hostfn_spin_us count the host functions in which the streams wait for
// those reads, the microseconds each started after it was queued, and the
// microseconds each then held its stream, as each read finishes.
// Blocks until every device count so far has been exported.
void flush_kv_lookup_coverage();

// Tests only: how often lookups retry HBM caches disabled after a failed cache
// update (60 s by default); zero keeps them disabled.
void set_kv_hbm_cache_recover_interval_ms_for_testing(int64_t interval_ms);

// Defaults to true; false bypasses the HBM caches while a served snapshot
// publishes.
void set_kv_hbm_cache_serve_during_publish(bool enabled);

// Tests only: runs in each post-snapshot sweep of an HBM cache after the sweep
// copied the cache tags and released the cache lock, and between the chunks of
// a dropped-key invalidation; empty clears it.
void set_kv_hbm_cache_sweep_hook_for_testing(std::function<void()> hook);

// Tests only: runs on a lookup's thread right after it queued the stream wait
// for an asynchronous miss read (--kv_hbm_cache_async_fetch_threads); empty
// clears it.
void set_kv_hbm_cache_async_fetch_hook_for_testing(std::function<void()> hook);

// Tests only: the read and the admission pools of asynchronous miss reads
// reject that many of their next tasks, as when allocating a task fails.
void set_kv_hbm_cache_async_pool_rejections_for_testing(
    int read,
    int admission);

// Tests only: whether asynchronous miss reads whose admission the admission
// pool rejected on a read thread wait for a lookup to admit them.
bool kv_hbm_cache_async_orphans_pending_for_testing();

// Tests only: deadlines of wait-value flags
// (--kv_hbm_cache_async_fetch_wait_value) that are neither cancelled nor
// past; 0 if the deadline thread cannot start.
int64_t kv_hbm_cache_wait_value_deadlines_for_testing();

// Tests only: keys a dropped-key invalidation probes per cache lock (64Ki by
// default).
void set_kv_hbm_cache_dropped_chunk_keys_for_testing(int64_t keys);

// Tests only: CUDA lookups compute the device counts (zero rows, backend keys)
// on one call in this many per thread and report them scaled by it (16 by
// default); 1 counts every call exactly.
void set_kv_lookup_coverage_sample_every_for_testing(int64_t every);

class KVBackendSnapshotGuard {
 public:
  ~KVBackendSnapshotGuard();
  KVBackendSnapshotGuard(const KVBackendSnapshotGuard&) = delete;
  KVBackendSnapshotGuard& operator=(const KVBackendSnapshotGuard&) = delete;

  void complete();
  // Call before the backend cancels the snapshot: cancelling exposes the delta
  // rows it staged, so lookups bypass the caches until this guard refreshes.
  void begin_rollback();
  // The backend dropped the snapshot and still serves its previous view, so
  // the HBM caches need not keep bypassing it.
  void rolled_back();

 private:
  friend class DramKVEmbeddingInferenceWrapper;
  KVBackendSnapshotGuard(
      std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>> backend,
      std::shared_ptr<KVBackendMutationState> mutation,
      bool served);

  void end_served();

  const std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>>
      backend_;
  const std::shared_ptr<KVBackendMutationState> mutation_;
  // Whether the caches keep serving while the snapshot stages: the table's
  // values were immutable per id when the snapshot began.
  const bool served_;
  const int64_t begin_generation_;
  // The backend's token for the keys this guard's snapshot drops, under
  // --kv_hbm_cache_invalidate_dropped_keys_only.
  std::optional<int64_t> dropped_keys_token_;
  bool completed_ = false;
  bool rolled_back_ = false;
};

class DramKVEmbeddingInferenceWrapper : public torch::jit::CustomClassHolder {
 public:
  DramKVEmbeddingInferenceWrapper(
      int64_t num_shards = FLAGS_dram_kv_embedding_num_shards,
      double uniform_init_lower = 0.0,
      double uniform_init_upper = 0.0,
      bool disable_random_init = false);

  using SerializedSepcType =
      std::tuple<int64_t, int64_t, int64_t>; // (rows, dime, sparse_type)

  void init(
      const std::vector<SerializedSepcType>& specs,
      const int64_t row_alignment,
      const int64_t scale_bias_size_in_bytes,
      const std::optional<at::Tensor>& hash_size_cumsum);

  void init_with_row_alignments(
      const std::vector<SerializedSepcType>& specs,
      const int64_t logical_row_alignment,
      const int64_t storage_row_alignment,
      const int64_t scale_bias_size_in_bytes,
      const std::optional<at::Tensor>& hash_size_cumsum);

  void set_embeddings(
      const at::Tensor& indices,
      const at::Tensor& weights,
      std::optional<int64_t> inplace_update_ts_opt = std::nullopt);

  void set_embeddings_with_value_versions(
      const at::Tensor& indices,
      const at::Tensor& weights,
      std::optional<int64_t> inplace_update_ts_opt,
      const at::Tensor& value_versions,
      int64_t watermark,
      int64_t epoch);

  void set_value_version_metadata(int64_t watermark, int64_t epoch);
  int64_t get_value_version_watermark() const;
  int64_t get_value_version_epoch() const;

  // CPU indices return [N, lookup_row_bytes] CPU rows. CUDA indices return
  // [N, round_up(lookup_row_bytes, 16)] rows on the same device, served from an
  // HBM row cache in front of the backend when set_hbm_cache_rows set rows.
  // Writes the rows of the CPU indices the backend has no row, or an all-zero
  // row, for, one per id, never touching an HBM cache, and returns how many it
  // wrote. For fill-only deltas, which never change an existing row and carry
  // the same row for an id: concurrent calls may both write an id. Exports
  // the written and dropped rows as fb303 sums fbgemm.kv_fill.written_rows and
  // fbgemm.kv_fill.existing_rows; log_inplace_update_stats logs their totals.
  int64_t fill_new_embeddings(
      const at::Tensor& indices,
      const at::Tensor& weights);

  // [rows written, rows dropped] by fill_new_embeddings so far.
  std::vector<int64_t> get_fill_stats() const;

  // Writes the rows of every CPU index, present or not, never touching an HBM
  // cache, and stamps them with `inplace_update_ts_opt` when set. For fill-only
  // deltas, which carry the same row an id already has, while a snapshot
  // transition makes the backend's answer to which ids are absent unusable.
  // Exports the rows as the fb303 sum fbgemm.kv_fill.spooled_rows.
  int64_t spool_fill_embeddings(
      const at::Tensor& indices,
      const at::Tensor& weights,
      std::optional<int64_t> inplace_update_ts_opt);

  at::Tensor get_embeddings(const at::Tensor& indices);
  std::tuple<at::Tensor, at::Tensor> get_embeddings_with_hits(
      const at::Tensor& indices);

  int64_t get_cuda_row_bytes() const;

  // [hits, misses, admitted, rejected, invalidated] of the HBM row cache.
  std::vector<int64_t> get_hbm_cache_stats();

  // Rows of this wrapper's HBM row cache, as planned at publish for a KV-ZCH
  // GPU serving table, possibly scaled at serving (the predictor's
  // --kv_hbm_cache_planned_bytes_scale). Without rows (the default) there is
  // no HBM cache, and writes and lookups skip the GPU serving bookkeeping.
  void set_hbm_cache_rows(int64_t rows);
  // The rows set_hbm_cache_rows last set; zero when none.
  int64_t get_hbm_cache_rows() const;
  // Device bytes of the HBM row cache; zero when off.
  int64_t hbm_cache_footprint_bytes() const;
  // hbm_cache_footprint_bytes of a cache of `rows` (> 0) cuda_row_bytes-byte
  // rows.
  static int64_t hbm_cache_bytes_for_rows(int64_t rows, int64_t cuda_row_bytes);
  // The most rows, in whole sets, of an HBM row cache of cuda_row_bytes-byte
  // rows whose hbm_cache_footprint_bytes fits in `bytes`; zero when not one
  // set fits.
  static int64_t hbm_cache_rows_for_bytes(
      int64_t bytes,
      int64_t cuda_row_bytes);
  // Rows of an HBM row cache set; caches hold whole sets.
  static constexpr int64_t kHbmCacheSetRows = 32;
  // Allocates the HBM row cache on device at load. It is then the only cache
  // of this KV table: lookups on any other device fail.
  void allocate_hbm_cache(const c10::Device& device);
  // Why the HBM caches of the bound backend, which an in-place snapshot
  // shares, do not match this wrapper's plan on device (cache count, device,
  // slots or row width); nullopt when they match or there are none.
  std::optional<std::string> hbm_cache_reuse_mismatch(
      const c10::Device& device);
  // Whether the HBM caches of the bound backend are disabled, as after a cache
  // update failed; lookups then bypass them.
  bool hbm_cache_disabled();
  // Clears and re-enables disabled HBM caches of the bound backend when no
  // writer or snapshot is in flight; returns whether they are enabled. After a
  // failed snapshot they stay bypassed until a later snapshot completes.
  bool recover_hbm_caches();

  // Fused lookup and admission are on by default; direct output starts at
  // --kv_hbm_cache_direct_output.
  void set_hbm_cache_fused_lookup(bool enabled);

  void set_hbm_cache_fused_admission(bool enabled);

  void set_hbm_cache_direct_output(bool enabled);

  // [direct calls, sorted miss keys, unsupported fallbacks, capacity
  // fallbacks].
  std::vector<int64_t> get_hbm_cache_direct_output_stats();

  // [direct lookups that handed their status to the host through the mapped
  // status buffer of this wrapper's HBM cache, those of them that copied their
  // miss keys from the device because they did not fit or the buffer held no
  // valid status, direct lookups that copied their status because the cache
  // had no buffer] with --kv_hbm_cache_direct_mapped_status.
  std::vector<int64_t> get_hbm_cache_direct_mapped_status_stats();

  // [miss reads, failed reads, timed-out reads, admissions, failed
  // admissions, finished reads] of the asynchronous miss reads
  // (--kv_hbm_cache_async_fetch_threads) of this wrapper's HBM cache. A read
  // times out when its stream stops waiting for it, and finishes after its
  // admission, if any.
  std::vector<int64_t> get_hbm_cache_async_fetch_stats();

  // [waits, queue us, spin us] of the host functions in which the streams of
  // this wrapper's HBM cache waited for its asynchronous miss reads with
  // --kv_hbm_cache_hostfn_timing, as collected when the reads finished.
  std::vector<int64_t> get_hbm_cache_async_hostfn_stats();

  // [reads into a zero-copy slot, reads that copied their rows instead,
  // retired slots, slots in use, reads among those that copied because they
  // had more rows than a slot holds] of this wrapper's HBM cache's ring of
  // device-mapped pinned host buffers (--kv_hbm_cache_async_zero_copy_rows).
  std::vector<int64_t> get_hbm_cache_async_zero_copy_stats();

  // [asynchronous miss reads whose stream waited on a flag of this wrapper's
  // HBM cache, reads whose stream waited in a host function because there was
  // no flag for it, retired flags, flags in use] with
  // --kv_hbm_cache_async_fetch_wait_value.
  std::vector<int64_t> get_hbm_cache_async_wait_value_stats();

  // [attempts, fused calls, fused rows, small-batch fallbacks, set-overflow
  // fallbacks, generation-overflow fallbacks, unsupported fallbacks].
  std::vector<int64_t> get_hbm_cache_fused_admission_stats();

  // [lookups that bypassed the HBM cache because absent ids may get random
  // rows, all-zero rows not admitted].
  std::vector<int64_t> get_hbm_cache_admission_policy_stats();

  // [zero rows admitted, estimated from sampled admissions, zero-row sweeps,
  // sweeps skipped because nothing was admitted since the last one, longest
  // cache lock hold of the last sweep in us] of this wrapper's HBM cache, which
  // admits zero rows only if it was created with
  // --kv_hbm_cache_admit_zero_rows.
  std::vector<int64_t> get_hbm_cache_zero_row_stats();

  // [post-snapshot sweeps, keys checked, keys invalidated as absent, last
  // refresh ms, refreshes that invalidated only the keys the snapshot dropped,
  // longest cache lock hold of the last off-lock sweep in us] of this
  // wrapper's HBM cache.
  std::vector<int64_t> get_hbm_cache_snapshot_sweep_stats();

  // [backend generation, in-flight writers, bypassed lookups, rejected
  // admissions, keys of delta writes kept to invalidate when a served snapshot
  // publishes]. Generation counters are shared across methods and devices.
  std::vector<int64_t> get_hbm_cache_generation_stats();

  // Device of this wrapper's HBM row cache, or "" before its first CUDA lookup.
  std::string get_hbm_cache_device();

  // Address of this wrapper's HBM cache rows, or 0 before its first CUDA
  // lookup.
  int64_t get_hbm_cache_data_ptr();

  // True once init() ran and a backend is set.
  bool is_initialized() const;

  // Serves rows from `other`'s backend. HBM caches stay per device.
  void share_kv_backend(
      const c10::intrusive_ptr<DramKVEmbeddingInferenceWrapper>& other);

  // Stamps inplace_update_ts onto rows already present in the store, so a
  // subsequent trigger_evict() drops only the rows the incoming snapshot does
  // not contain. Returns how many rows were matched.
  int64_t mark_existing_keys(
      const at::Tensor& indices,
      int64_t inplace_update_ts_64b);
  // The backend's keep_live_keys for CPU `indices`: keeps the rows it has
  // through the full snapshot update in progress without reading or writing
  // them. nullopt when the backend cannot.
  std::optional<int64_t> keep_live_keys(
      const at::Tensor& indices,
      int64_t inplace_update_ts_64b);

  void log_inplace_update_stats();

  std::vector<int64_t> get_read_hit_rate_stats();

  void trigger_evict(int64_t inplace_update_ts_64b);

  void wait_evict_completion();

  std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>>
  get_kv_backend();

  void set_kv_backend(
      std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>>
          kv_backend);

  std::unique_ptr<KVBackendSnapshotGuard> begin_snapshot_update();
  // Marks the table's values as never changing per id, which publish writes
  // for KV-ZCH enrichment tables (CU embeddings come from Laser and are
  // immutable per id). Only such tables keep their HBM caches serving while
  // an in-place snapshot stages, for backends whose staged rows stay
  // invisible until publication.
  void set_values_immutable(bool immutable);
  bool values_immutable() const;

  c10::List<at::Tensor> serialize() const;

  void deserialize(const c10::List<at::Tensor>& states);

  int64_t get_max_row_bytes() const;

  int64_t get_lookup_row_bytes() const;

 private:
  enum class InitMode {
    Legacy,
    SeparateAlignments,
  };

  void init_impl(
      const std::vector<SerializedSepcType>& specs,
      int64_t logical_row_alignment,
      int64_t storage_row_alignment,
      int64_t scale_bias_size_in_bytes,
      const std::optional<at::Tensor>& hash_size_cumsum,
      InitMode mode);

  void check_initialized() const;
  // A wrapper without a planned HBM cache reads its members without copying
  // shared_ptrs, as on trunk; the owners are set only for a planned wrapper,
  // whose backend can be rebound while a request is in flight.
  struct BackendBinding {
    kv_mem::KVInferenceEmbeddingInterface<uint8_t>* backend;
    KVBackendMutationState* mutation;
    std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>>
        backend_owner;
    std::shared_ptr<KVBackendMutationState> mutation_owner;
    std::optional<int64_t> storage_row_bytes;
    bool uses_dram;
  };
  BackendBinding backend_binding(bool owned = false) const;
  bool recover_hbm_caches(const BackendBinding& binding);
  at::Tensor get_embeddings_impl(
      const at::Tensor& indices,
      at::Tensor* hits = nullptr);
  // for_cuda: pinned rows, zeroed first because the backend skips negative
  // keys and the rows are copied to the GPU and may be cached there.
  at::Tensor get_embeddings_cpu(
      const at::Tensor& indices,
      bool for_cuda,
      const BackendBinding& binding,
      at::Tensor* hits = nullptr);
  struct CudaLookupCoverage {
    KVLookupCoverage host;
    bool device_counts = false; // Whether to compute device_backend_keys.
    at::Tensor device_backend_keys; // Set when only the device knows it.
  };
  at::Tensor get_embeddings_cuda(
      const at::Tensor& indices,
      const BackendBinding& binding,
      CudaLookupCoverage* coverage,
      at::Tensor* hits);
  at::Tensor get_embeddings_cuda_uncached(
      const at::Tensor& keys,
      const BackendBinding& binding,
      at::Tensor* hits);
  // Requires hbm_cache_mutex_.
  void own_hbm_cache_locked(const std::shared_ptr<KVHbmRowCache>& cache);
  std::shared_ptr<KVHbmRowCache> hbm_cache_for(
      const at::Tensor& indices,
      const BackendBinding& binding);
  // Rows as stored: drops the all-zero padding of rows padded to 16 bytes for
  // a KV-ZCH GPU serving shard, and checks they fit the storage.
  at::Tensor stored_rows(const at::Tensor& weights, int64_t backend_row_bytes)
      const;
  void set_embeddings_impl(
      const at::Tensor& indices,
      const at::Tensor& weights,
      std::optional<int64_t> inplace_update_ts_opt,
      const at::Tensor* value_versions,
      int64_t watermark,
      int64_t epoch);

  int64_t num_shards_ = 32;
  double uniform_init_lower_ = 0.0;
  double uniform_init_upper_ = 0.0;
  bool disable_random_init_ = false;

  std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>> kv_backend_;
  std::shared_ptr<KVBackendMutationState> backend_mutation_;
  bool uses_dram_backend_ = false;
  bool initialized_ = false;
  std::optional<int64_t> backend_storage_row_bytes_;
  int64_t storage_max_row_bytes_ = 0;
  int64_t lookup_max_row_bytes_ = 0;
  int64_t value_version_watermark_ = 0;
  std::optional<int64_t> value_version_epoch_;
  mutable std::mutex hbm_cache_mutex_;
  // Holds hbm_cache_mutex_ for a wrapper with planned HBM cache rows. Other
  // wrappers keep the unlocked backend access of wrappers without caches.
  std::unique_lock<std::mutex> lock_if_planned() const;
  std::shared_ptr<KVHbmRowCache> hbm_cache_;
  // The caches this wrapper looked up on its backend, one per device. The
  // registry only refers to caches, so a cache is freed with the last wrapper
  // that uses it.
  std::vector<std::shared_ptr<KVHbmRowCache>> owned_hbm_caches_;
  std::optional<int64_t> hbm_cache_rows_;
  // hbm_cache_rows_ > 0, read without the lock on the lookup and write paths.
  std::atomic<bool> planned_hbm_cache_{false};
  // Set by set_hbm_cache_rows, 0 rows included: only a KV-ZCH GPU serving
  // shard is planned, so only it takes CUDA-padded rows.
  std::atomic<bool> kv_gpu_serving_{false};
  // CUDA lookups that reported coverage, for sampling the device counts.
  std::atomic<int64_t> coverage_calls_{0};
  bool values_immutable_ = false;
  std::atomic<bool> hbm_cache_fused_lookup_{true};
  std::atomic<bool> hbm_cache_fused_admission_{true};
  std::atomic<bool> hbm_cache_direct_output_{FLAGS_kv_hbm_cache_direct_output};
  std::atomic<int64_t> random_init_bypasses_{0};
  std::atomic<int64_t> fill_written_rows_{0};
  std::atomic<int64_t> fill_existing_rows_{0};
};

} // namespace fbgemm_gpu
