/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "kv_db_table_batched_embeddings.h"
#include <folly/coro/BlockingWait.h>
#include <folly/coro/Collect.h>
#include <algorithm>
#include <chrono>
#include "common/time/Time.h"
#include "kv_db_cuda_utils.h"
#include "torch/csrc/autograd/record_function_ops.h"

namespace kv_db {

namespace {

/// Read a scalar value from a tensor that is maybe a UVM tensor
/// Note that `tensor.item<type>()` is not allowed on a UVM tensor in
/// PyTorch
inline int64_t get_maybe_uvm_scalar(const at::Tensor& tensor) {
  return tensor.scalar_type() == at::ScalarType::Long
      ? *(tensor.const_data_ptr<int64_t>())
      : *(tensor.const_data_ptr<int32_t>());
}
}; // namespace

QueueItem tensor_copy(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& count,
    kv_db::RocksdbWriteMode mode) {
  auto num_sets = get_maybe_uvm_scalar(count);
  auto new_indices = at::empty(
      num_sets, at::TensorOptions().device(at::kCPU).dtype(indices.dtype()));
  auto new_weights = at::empty(
      {num_sets, weights.size(1)},
      at::TensorOptions().device(at::kCPU).dtype(weights.dtype()));
  auto new_count =
      at::empty({1}, at::TensorOptions().device(at::kCPU).dtype(at::kLong));
  FBGEMM_DISPATCH_FLOAT_HALF_AND_BYTE(
      weights.scalar_type(), "tensor_copy", [&] {
        using value_t = scalar_t;
        FBGEMM_DISPATCH_INTEGRAL_TYPES(
            indices.scalar_type(), "tensor_copy", [&] {
              using index_t = scalar_t;
              auto indices_addr = indices.const_data_ptr<index_t>();
              auto new_indices_addr = new_indices.mutable_data_ptr<index_t>();
              std::copy(
                  indices_addr,
                  indices_addr + num_sets,
                  new_indices_addr); // dst_start

              auto weights_addr = weights.const_data_ptr<value_t>();
              auto new_weightss_addr = new_weights.mutable_data_ptr<value_t>();
              std::copy(
                  weights_addr,
                  weights_addr + num_sets * weights.size(1),
                  new_weightss_addr); // dst_start
            });
      });
  *new_count.mutable_data_ptr<int64_t>() = num_sets;
  return QueueItem{new_indices, new_weights, new_count, mode};
}

EmbeddingKVDB::EmbeddingKVDB(
    int64_t num_shards,
    int64_t max_D,
    int64_t cache_size_gb,
    int64_t unique_id,
    int64_t ele_size_bytes,
    bool enable_async_update,
    bool enable_raw_embedding_streaming,
    int64_t res_store_shards,
    int64_t res_server_port,
    std::vector<std::string> table_names,
    std::vector<int64_t> table_offsets,
    const std::vector<int64_t>& table_sizes,
    int64_t flushing_block_size)
    : flushing_block_size_(flushing_block_size),
      unique_id_(unique_id),
      num_shards_(num_shards),
      max_D_(max_D),
      executor_tp_(std::make_unique<folly::CPUThreadPoolExecutor>(num_shards)),
      enable_async_update_(enable_async_update),
      raw_embedding_streamer_(
          std::make_unique<fbgemm_gpu::RawEmbeddingStreamer>(
              std::to_string(unique_id),
              enable_raw_embedding_streaming,
              res_store_shards,
              res_server_port,
              std::move(table_names),
              std::move(table_offsets),
              table_sizes,
              // SSD/kv_db TBEs are intentionally left on the default RES ship/
              // copy knobs: the config layer that makes these tunable is not
              // threaded through the kv_db ctor. Plumb res_chunk_size/
              // res_num_consumers/res_num_uvm_hit_copy_threads/
              // res_num_hbm_copy_threads here if SSD-backed tables ever need to
              // tune them.
              /*res_chunk_size=*/500000,
              /*res_num_consumers=*/8,
              /*res_num_uvm_hit_copy_threads=*/4,
              /*res_num_hbm_copy_threads=*/4)) {
  CHECK(num_shards > 0);
  if (cache_size_gb > 0) {
    l2_cache::CacheLibCache::CacheConfig cache_config;
    cache_config.cache_size_bytes = cache_size_gb * 1024 * 1024 * 1024;
    cache_config.num_shards = num_shards_;
    cache_config.item_size_bytes = max_D_ * ele_size_bytes;
    cache_config.max_D_ = max_D_;
    l2_cache_config_ = cache_config;
    l2_cache_ =
        std::make_unique<l2_cache::CacheLibCache>(cache_config, unique_id);
  } else {
    l2_cache_config_ = std::nullopt;
    l2_cache_ = nullptr;
  }
  XLOG(INFO) << "[TBE_ID" << unique_id_ << "] L2 created with " << num_shards_
             << " shards, dimension:" << max_D_
             << ", enable_async_update_:" << enable_async_update_
             << ", cache_size_gb:" << cache_size_gb;

  if (enable_async_update_) {
    cache_filling_thread_ = std::make_unique<std::thread>([=, this] {
      while (!stop_) {
        // Wait for work to arrive using condition variable instead of polling
        {
          std::unique_lock<std::mutex> lk(fill_queue_mtx_);
          fill_queue_cv_.wait(
              lk, [this] { return !weights_to_fill_queue_.empty() || stop_; });
        }

        // Drain all available items
        while (auto* filling_item_ptr = weights_to_fill_queue_.try_peek()) {
          if (stop_) {
            return;
          }
          auto& indices = filling_item_ptr->indices;
          auto& weights = filling_item_ptr->weights;
          auto& count = filling_item_ptr->count;
          auto& rocksdb_wmode = filling_item_ptr->mode;

          update_cache_and_storage(indices, weights, count, rocksdb_wmode);

          weights_to_fill_queue_.dequeue();
        }
        // Queue drained — notify waiters (e.g. wait_util_filling_work_done).
        // Lock barrier prevents lost wakeups if a waiter is between its
        // predicate check and entering the CV wait.
        {
          std::lock_guard<std::mutex> lk(fill_queue_mtx_);
        }
        fill_queue_cv_.notify_all();
      }
    });
  }
}

EmbeddingKVDB::~EmbeddingKVDB() {
  stop_ = true;
  if (enable_async_update_) {
    // Lock barrier + notify to wake the background thread so it sees stop_.
    // Without the lock barrier, the notify could arrive while the thread is
    // between its predicate check and entering CV wait, causing a lost wakeup.
    {
      std::lock_guard<std::mutex> lk(fill_queue_mtx_);
    }
    fill_queue_cv_.notify_all();
    cache_filling_thread_->join();
  }
}

void EmbeddingKVDB::update_cache_and_storage(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& count,
    kv_db::RocksdbWriteMode mode,
    bool require_locking) {
  std::unique_lock<std::mutex> lock(l2_cache_mtx_, std::defer_lock);
  if (require_locking) {
    auto cache_update_start_ts = facebook::WallClockUtil::NowInUsecFast();
    lock.lock();
    set_cache_lock_wait_duration_ +=
        facebook::WallClockUtil::NowInUsecFast() - cache_update_start_ts;
  }
  if (l2_cache_) {
    auto evicted_tuples_opt = set_cache(indices, weights, count);
    if (evicted_tuples_opt.has_value()) {
      const auto& [evicted_indices, evicted_weights, evicted_count] =
          evicted_tuples_opt.value();

      if (l2_eviction_write_back_enabled()) {
        set_kv_db_async(evicted_indices, evicted_weights, evicted_count, mode)
            .wait();
      } else {
        // Snapshot-isolated reads: the rows in L2 came from the snapshot, so
        // they are older than what the backend now holds. Writing them down
        // would overwrite rows a concurrent checkpoint load has already
        // landed, so drop them instead. Nothing is lost because the read path
        // never produces a value the backend does not already have.
        XLOG_EVERY_MS(INFO, 60000)
            << "[TBE_ID" << unique_id_
            << "]dropping L2-evicted rows instead of writing them down, "
               "the read path is snapshot isolated";
      }
      // no need to resume eviction given it is only applicable to dram kv
      // solution
    }
  } else {
    set_kv_db_async(indices, weights, count, mode).wait();
    // only resume eviction on the set instead of get
    // because here is the calling order in training, there isn't too much room
    // between get and set to conduct eviction, so just don't result on get
    // forward:
    //  prefetch: get() -> set()
    //  forward:
    // backward: set()
    if (mode == kv_db::RocksdbWriteMode::BWD_L1_CNFLCT_MISS_WRITE_BACK) {
      // only resume eviction on the backward set cuda call
      resume_ongoing_eviction();
    }
  }
}

void EmbeddingKVDB::flush() {
  wait_util_filling_work_done();
  if (l2_cache_) {
    int block_size = std::max(
        static_cast<int>(
            flushing_block_size_ / l2_cache_->get_cache_item_size()),
        1);
    folly::Optional<l2_cache::CacheLibCache::Cache::AccessIterator> start_itr =
        folly::none;
    folly::Optional<at::Tensor> count = folly::none;
    auto itr = l2_cache_->begin();
    while (count == folly::none || count->item<int64_t>() > 0) {
      auto res_tuple_opt = l2_cache_->get_n_items(block_size, itr);
      if (!res_tuple_opt.has_value()) {
        XLOG(INFO) << "[TBE_ID" << unique_id_
                   << "]no items exist in L2 cache, flush nothing";
        return;
      }
      const auto& [indices, weights, new_count] = res_tuple_opt.value();
      count = new_count;

      if (count->item<int64_t>() > 0) {
        set_kv_db_async(
            indices, weights, count.value(), kv_db::RocksdbWriteMode::FLUSH)
            .wait();
        // no need to resume eviction given it is only applicable to dram kv
        // solution
      }
    }
  }
}

void EmbeddingKVDB::get_cuda(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& count) {
  auto rec = torch::autograd::profiler::record_function_enter_new(
      "## EmbeddingKVDB::get_cuda ##");
  check_tensor_type_consistency(indices, weights);
  // take reference to self to avoid lifetime issues.
  auto self = shared_from_this();
  std::function<void()>* functor =
      new std::function<void()>([=]() { self->get(indices, weights, count); });
  AT_CUDA_CHECK(cudaLaunchHostFunc(
      at::cuda::getCurrentCUDAStream(), kv_db_utils::cuda_host_func, functor));
  rec->record.end();
}

void EmbeddingKVDB::check_found_mask_read(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& found_mask) {
  check_tensor_type_consistency(indices, weights);
  TORCH_CHECK(
      supports_found_mask_reads(),
      "Found-mask reads require a supported backend with random "
      "initialization disabled");
  TORCH_CHECK(
      l2_cache_ == nullptr,
      "Found-mask reads do not support the generic L2 cache");
  checked_found_mask(found_mask, indices.numel());
}

uint8_t* EmbeddingKVDB::checked_found_mask(
    const at::Tensor& found_mask,
    int64_t n) {
  TORCH_CHECK(
      found_mask.device().is_cpu() && found_mask.is_contiguous() &&
          found_mask.scalar_type() == at::ScalarType::Byte &&
          found_mask.dim() == 1 && found_mask.numel() >= n,
      "Found mask must be a contiguous CPU uint8 1D tensor of at least ",
      n,
      " entries");
  return found_mask.mutable_data_ptr<uint8_t>();
}

void EmbeddingKVDB::get_with_found_mask(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& count,
    const at::Tensor& found_mask,
    const std::optional<at::Tensor>& scores) {
  auto rec = torch::autograd::profiler::record_function_enter_new(
      "## EmbeddingKVDB::get_with_found_mask ##");
  check_found_mask_read(indices, weights, found_mask);
  get_impl(indices, weights, count, found_mask, 0, scores);
  rec->record.end();
}

void EmbeddingKVDB::get_cuda_with_found_mask(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& count,
    const at::Tensor& found_mask) {
  auto rec = torch::autograd::profiler::record_function_enter_new(
      "## EmbeddingKVDB::get_cuda_with_found_mask ##");
  check_found_mask_read(indices, weights, found_mask);
  auto self = shared_from_this();
  std::function<void()>* functor = new std::function<void()>(
      [=]() { self->get_impl(indices, weights, count, found_mask, 0); });
  AT_CUDA_CHECK(cudaLaunchHostFunc(
      at::cuda::getCurrentCUDAStream(), kv_db_utils::cuda_host_func, functor));
  rec->record.end();
}

void EmbeddingKVDB::set_cuda(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& count,
    const int64_t timestep,
    const bool is_bwd) {
  auto rec = torch::autograd::profiler::record_function_enter_new(
      "## EmbeddingKVDB::set_cuda ##");
  check_tensor_type_consistency(indices, weights);
  // take reference to self to avoid lifetime issues.
  auto self = shared_from_this();
  std::function<void()>* functor = new std::function<void()>([=]() {
    self->set(indices, weights, count, is_bwd);
    self->flush_or_compact(timestep);
  });
  AT_CUDA_CHECK(cudaLaunchHostFunc(
      at::cuda::getCurrentCUDAStream(), kv_db_utils::cuda_host_func, functor));
  rec->record.end();
}

void EmbeddingKVDB::set_feature_score_metadata_cuda(
    const at::Tensor& indices,
    const at::Tensor& count,
    const at::Tensor& engage_show_count) {
  auto rec = torch::autograd::profiler::record_function_enter_new(
      "## EmbeddingKVDB::set_feature_score_metadata_cuda ##");
  // take reference to self to avoid lifetime issues.
  std::function<void()>* functor = new std::function<void()>([=, this]() {
    set_kv_zch_eviction_metadata_async(
        std::move(indices), std::move(count), std::move(engage_show_count));
  });
  AT_CUDA_CHECK(cudaLaunchHostFunc(
      at::cuda::getCurrentCUDAStream(), kv_db_utils::cuda_host_func, functor));
  rec->record.end();
}

void EmbeddingKVDB::set_embedding_cache_enrich_query_id_cuda(
    const at::Tensor& hashed_indices,
    const at::Tensor& unhashed_indices,
    const at::Tensor& count) {
  auto rec = torch::autograd::profiler::record_function_enter_new(
      "## EmbeddingKVDB::set_embedding_cache_enrich_query_id_cuda ##");
  // take reference to self to avoid lifetime issues.
  std::function<void()>* functor = new std::function<void()>([=, this]() {
    set_embedding_cache_enrich_query_id_async(
        hashed_indices, unhashed_indices, count);
  });
  AT_CUDA_CHECK(cudaLaunchHostFunc(
      at::cuda::getCurrentCUDAStream(), kv_db_utils::cuda_host_func, functor));
  rec->record.end();
}

void EmbeddingKVDB::set_embedding_cache_rows_cuda(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& count) {
  auto rec = torch::autograd::profiler::record_function_enter_new(
      "## EmbeddingKVDB::set_embedding_cache_rows_cuda ##");
  check_tensor_type_consistency(indices, weights);
  std::function<void()>* functor = new std::function<void()>(
      [=, this]() { set_embedding_cache_rows_async(indices, weights, count); });
  AT_CUDA_CHECK(cudaLaunchHostFunc(
      at::cuda::getCurrentCUDAStream(), kv_db_utils::cuda_host_func, functor));
  rec->record.end();
}

void EmbeddingKVDB::set_embedding_cache_rows_async(
    at::Tensor /*indices*/,
    at::Tensor /*weights*/,
    at::Tensor /*count*/) {
  XLOG_EVERY_MS(WARN, 60000)
      << "[TBE_ID" << unique_id_
      << "] set_embedding_cache_rows_async is not supported by this backend";
}

void EmbeddingKVDB::stream_cuda(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& count,
    bool blocking_tensor_copy) {
  auto rec = torch::autograd::profiler::record_function_enter_new(
      "## EmbeddingKVDB::stream_cuda ##");
  check_tensor_type_consistency(indices, weights);
  // take reference to self to avoid lifetime issues.
  auto self = shared_from_this();
  std::function<void()>* functor = new std::function<void()>([=]() {
    self->raw_embedding_streamer_->stream(
        indices,
        weights,
        std::nullopt, /*identities*/
        std::nullopt, /*runtime_meta*/
        count,
        true, /*require_tensor_copy*/
        blocking_tensor_copy);
  });
  AT_CUDA_CHECK(cudaLaunchHostFunc(
      at::cuda::getCurrentCUDAStream(), kv_db_utils::cuda_host_func, functor));
  rec->record.end();
}

void EmbeddingKVDB::stream_sync_cuda() {
  auto rec = torch::autograd::profiler::record_function_enter_new(
      "## EmbeddingKVDB::stream_sync_cuda ##");
  // take reference to self to avoid lifetime issues.
  auto self = shared_from_this();
  std::function<void()>* functor = new std::function<void()>(
      [=]() { self->raw_embedding_streamer_->join_dispatch_and_workers(); });
  AT_CUDA_CHECK(cudaLaunchHostFunc(
      at::cuda::getCurrentCUDAStream(), kv_db_utils::cuda_host_func, functor));
  rec->record.end();
}

std::vector<double> EmbeddingKVDB::get_l2cache_perf(
    const int64_t step,
    const int64_t interval) {
  std::vector<double> ret(15, 0); // num metrics
  if (step > 0 && step % interval == 0) {
    int reset_val = 0;
    auto num_cache_misses = num_cache_misses_.exchange(reset_val);
    auto num_lookups = num_lookups_.exchange(reset_val);
    auto num_evictions = num_evictions_.exchange(reset_val);
    auto get_total_duration = get_total_duration_.exchange(reset_val);
    auto get_cache_lookup_total_duration =
        get_cache_lookup_total_duration_.exchange(reset_val);
    auto get_cache_lookup_wait_filling_thread_duration =
        get_cache_lookup_wait_filling_thread_duration_.exchange(reset_val);
    auto get_weights_fillup_total_duration =
        get_weights_fillup_total_duration_.exchange(reset_val);
    auto get_cache_memcpy_duration =
        get_cache_memcpy_duration_.exchange(reset_val);

    auto total_cache_update_duration =
        total_cache_update_duration_.exchange(reset_val);
    auto get_tensor_copy_for_cache_update_dur =
        get_tensor_copy_for_cache_update_.exchange(reset_val);
    auto set_tensor_copy_for_cache_update_dur =
        set_tensor_copy_for_cache_update_.exchange(reset_val);

    auto set_cache_lock_wait_duration =
        set_cache_lock_wait_duration_.exchange(reset_val);
    auto get_cache_lock_wait_duration =
        get_cache_lock_wait_duration_.exchange(reset_val);

    ret[0] = (double(num_cache_misses) / interval);
    ret[1] = (double(num_lookups) / interval);
    ret[2] = (double(get_total_duration) / interval);
    ret[3] = (double(get_cache_lookup_total_duration) / interval);
    ret[4] = (double(get_cache_lookup_wait_filling_thread_duration) / interval);
    ret[5] = (double(get_weights_fillup_total_duration) / interval);
    ret[6] = (double(get_cache_memcpy_duration) / interval);
    ret[7] = (double(total_cache_update_duration) / interval);
    ret[8] = (double(get_tensor_copy_for_cache_update_dur) / interval);
    ret[9] = (double(set_tensor_copy_for_cache_update_dur) / interval);
    ret[10] = (double(num_evictions) / interval);
    if (l2_cache_) {
      auto cache_mem_stats = l2_cache_->get_cache_usage();
      ret[11] = (cache_mem_stats[0]); // free cache in bytes
      ret[12] = (cache_mem_stats[1]); // total cache capacity in bytes
    }
    ret[13] = (double(set_cache_lock_wait_duration) / interval);
    ret[14] = (double(get_cache_lock_wait_duration) / interval);
  }
  return ret;
}

double EmbeddingKVDB::get_l2_cache_hit_rate() const {
  const auto total = num_lookups_.load(std::memory_order_relaxed);
  if (total == 0) {
    return 100.0;
  }
  const auto misses = num_cache_misses_.load(std::memory_order_relaxed);
  return 100.0 * static_cast<double>(total - misses) /
      static_cast<double>(total);
}

void EmbeddingKVDB::reset_l2_cache() {
  l2_cache_ = nullptr;
  l2_cache_config_ = std::nullopt;
}

void EmbeddingKVDB::invalidate_l2_cache() {
  if (!l2_cache_config_.has_value()) {
    // DBG3: the caller reports this case positively as `l2=disabled` on its
    // one-line switch record, read from the Python-side l2_cache_size, so at
    // INFO this said nothing the reader did not already have. Kept because
    // when the suspicion is that L2 is shadowing a switched read view, this
    // is the line that proves the rebuild was asked for and declined.
    XLOG(DBG3) << "[SSD_COMMIT] l2_invalidate_noop tbe=" << unique_id_
               << " reason=l2_disabled";
    return;
  }
  const auto invalidateStart = std::chrono::steady_clock::now();
  // Drain the background filling thread first. Anything still queued would be
  // inserted into the cache we are about to throw away, and those inserts also
  // write down L2 evictions to the backend, which must not race the rebuild.
  wait_util_filling_work_done();
  std::unique_lock<std::mutex> lock(l2_cache_mtx_);
  // Cachelib exposes no bulk erase, so drop the allocator and build a fresh
  // one with the same geometry. Cached rows are discarded, not written down.
  // Freed before the rebuild so the host never holds two caches at once.
  l2_cache_ = nullptr;
  l2_cache_ =
      std::make_unique<l2_cache::CacheLibCache>(*l2_cache_config_, unique_id_);
  // DBG3, not INFO: the caller times this same call at the Python boundary
  // and reports it as `l2=<n>s` on its one-line switch record, so at INFO
  // this was the same fact twice in two different units. What survives here
  // is what that line cannot carry -- the cache geometry and microsecond
  // resolution -- for when the rebuild itself is the suspect. The timing
  // covers the fill-queue drain above, which is the part that can block.
  XLOG(DBG3) << "[SSD_COMMIT] l2_invalidated tbe=" << unique_id_
             << " shards=" << num_shards_ << " max_D=" << max_D_
             << " elapsed_us="
             << std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - invalidateStart)
                    .count();
}

void EmbeddingKVDB::resize_l2_cache_for_testing(size_t cache_size_bytes) {
  if (!l2_cache_config_.has_value()) {
    return;
  }
  l2_cache_config_->cache_size_bytes = cache_size_bytes;
  invalidate_l2_cache();
}

void EmbeddingKVDB::set_backend_return_whole_row(
    const bool /*backend_return_whole_row*/) {
  return;
}

void EmbeddingKVDB::trigger_feature_evict(bool /*force*/) {
  return;
}

bool EmbeddingKVDB::is_evicting() {
  return false;
}

void EmbeddingKVDB::set(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& count,
    const bool is_bwd) {
  if (auto num_evictions = get_maybe_uvm_scalar(count); num_evictions <= 0) {
    XLOG_EVERY_MS(INFO, 60000)
        << "[TBE_ID" << unique_id_
        << "]skip set_cuda since number evictions is " << num_evictions;
    return;
  }
  CHECK_EQ(max_D_, weights.size(1));
  auto rec = torch::autograd::profiler::record_function_enter_new(
      "## EmbeddingKVDB::set_callback ##");
  // defer the L2 cache/rocksdb update to the background thread as it could
  // be parallelized with other cuda kernels, as long as all updates are
  // finished before the next L2 cache lookup
  kv_db::RocksdbWriteMode write_mode = is_bwd
      ? kv_db::RocksdbWriteMode::BWD_L1_CNFLCT_MISS_WRITE_BACK
      : kv_db::RocksdbWriteMode::FWD_L1_EVICTION;
  if (enable_async_update_) {
    auto tensor_copy_start_ts = facebook::WallClockUtil::NowInUsecFast();
    auto new_item = tensor_copy(indices, weights, count, write_mode);
    weights_to_fill_queue_.enqueue(new_item);
    // Lock barrier ensures the background thread's CV wait has completed
    // its atomic unlock-and-block before we notify, preventing lost wakeups.
    {
      std::lock_guard<std::mutex> lk(fill_queue_mtx_);
    }
    fill_queue_cv_.notify_one();
    set_tensor_copy_for_cache_update_ +=
        facebook::WallClockUtil::NowInUsecFast() - tensor_copy_start_ts;
  } else {
    update_cache_and_storage(indices, weights, count, write_mode);
  }
  rec->record.end();
}

void EmbeddingKVDB::get(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& count,
    int64_t sleep_ms) {
  get_impl(indices, weights, count, std::nullopt, sleep_ms);
}

void EmbeddingKVDB::get_impl(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& count,
    const std::optional<at::Tensor>& found_mask,
    int64_t sleep_ms,
    const std::optional<at::Tensor>& scores) {
  if (auto num_lookups = get_maybe_uvm_scalar(count); num_lookups <= 0) {
    XLOG_EVERY_MS(INFO, 60000)
        << "[TBE_ID" << unique_id_ << "]skip get_cuda since number lookups is "
        << num_lookups;
    maybe_resume_eviction_after_get();
    return;
  }
  auto rec = torch::autograd::profiler::record_function_enter_new(
      "## EmbeddingKVDB::get_callback ##");
  CHECK_GE(max_D_, weights.size(1));
  auto start_ts = facebook::WallClockUtil::NowInUsecFast();
  wait_util_filling_work_done();
  // Pins the version of storage this lookup is served from, for the whole
  // lookup: the L2 hit/miss split below and the fetch that fills the misses
  // have to resolve against the same one, or the batch comes back part
  // pre-switch and part post-switch.
  //
  // Declared before the L2 lock and so released after it, which keeps this
  // thread from ever holding l2_cache_mtx_ while the guard touches the
  // backend's read-view state. The other half of that ordering is that
  // nothing may hold l2_cache_mtx_ while waiting for reads to drain.
  auto read_guard = acquire_read_guard();
  std::unique_lock<std::mutex> lock(l2_cache_mtx_);
  get_cache_lock_wait_duration_ +=
      facebook::WallClockUtil::NowInUsecFast() - start_ts;

  // this is for unittest to repro synchronization situation
  // deterministically
  if (sleep_ms > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
    XLOG(INFO) << "get sleep end";
  }
  TORCH_CHECK(
      !found_mask.has_value() || l2_cache_ == nullptr,
      "Found-mask reads do not support the generic L2 cache");
  auto cache_context = get_cache(indices, count);
  if (cache_context != nullptr) {
    if (cache_context->num_misses > 0) {
      auto weight_fillup_start_ts = facebook::WallClockUtil::NowInUsecFast();
      auto rocksdb_fut_vec =
          get_kv_db_async_with_guard(indices, weights, count, read_guard);
      // no need to resume eviction as it is only applicable to dram kv solution
      auto l2_fut_vec = cache_memcpy(weights, cache_context->cached_addr_list);
      rocksdb_fut_vec.wait();
      l2_fut_vec.wait();
      get_weights_fillup_total_duration_ +=
          facebook::WallClockUtil::NowInUsecFast() - weight_fillup_start_ts;

      // defer the L2 cache/rocksdb update to the background thread as it
      // could be parallelized with other cuda kernels, as long as all
      // updates are finished before the next L2 cache lookup
      if (enable_async_update_) {
        auto tensor_copy_start_ts = facebook::WallClockUtil::NowInUsecFast();
        auto new_item = tensor_copy(
            indices, weights, count, kv_db::RocksdbWriteMode::FWD_ROCKSDB_READ);
        weights_to_fill_queue_.enqueue(new_item);
        // Lock barrier ensures the background thread's CV wait has completed
        // its atomic unlock-and-block before we notify, preventing lost
        // wakeups.
        {
          std::lock_guard<std::mutex> lk(fill_queue_mtx_);
        }
        fill_queue_cv_.notify_one();
        get_tensor_copy_for_cache_update_ +=
            facebook::WallClockUtil::NowInUsecFast() - tensor_copy_start_ts;
      } else {
        update_cache_and_storage(
            indices,
            weights,
            count,
            kv_db::RocksdbWriteMode::FWD_ROCKSDB_READ,
            false /*require_locking=false*/);
      }
    } else {
      auto weight_fillup_start_ts = facebook::WallClockUtil::NowInUsecFast();
      cache_memcpy(weights, cache_context->cached_addr_list).wait();
      get_weights_fillup_total_duration_ +=
          facebook::WallClockUtil::NowInUsecFast() - weight_fillup_start_ts;
    }
  } else { // no l2 cache
    if (found_mask.has_value()) {
      get_kv_db_async_with_found_mask(
          indices, weights, count, found_mask.value(), scores)
          .wait();
    } else {
      get_kv_db_async_with_guard(indices, weights, count, read_guard).wait();
    }
    // only resume eviction on the set instead of get
    // because here is the calling order in training, there isn't too much room
    // between get and set to conduct eviction, so just don't result on get
    // forward:
    //  prefetch: get() -> set()
    //  forward:
    // backward: set()
    maybe_resume_eviction_after_get();
  }
  get_total_duration_ += facebook::WallClockUtil::NowInUsecFast() - start_ts;
  rec->record.end();
}

void EmbeddingKVDB::maybe_resume_eviction_after_get() {
  if (resume_eviction_after_get_.load()) {
    resume_ongoing_eviction();
  }
}

std::shared_ptr<CacheContext> EmbeddingKVDB::get_cache(
    const at::Tensor& indices,
    const at::Tensor& count) {
  if (l2_cache_ == nullptr) {
    return nullptr;
  }
  auto start_ts = facebook::WallClockUtil::NowInUsecFast();

  auto num_lookups = get_maybe_uvm_scalar(count);
  auto cache_context = std::make_shared<CacheContext>(num_lookups);
  FBGEMM_DISPATCH_INTEGRAL_TYPES(indices.scalar_type(), "get_cache", [&] {
    using index_t = scalar_t;
    auto indices_addr = indices.const_data_ptr<index_t>();
    auto num_shards = executor_tp_->numThreads();

    std::vector<folly::Future<folly::Unit>> futures;
    std::vector<std::vector<int>> row_ids_per_shard(num_shards);
    for (size_t i = 0; i < num_shards; i++) {
      row_ids_per_shard[i].reserve(num_lookups / num_shards * 2);
    }
    for (uint32_t row_id = 0; row_id < num_lookups; ++row_id) {
      row_ids_per_shard[l2_cache_->get_shard_id(indices_addr[row_id])]
          .emplace_back(row_id);
    }
    for (uint32_t shard_id = 0; shard_id < num_shards; ++shard_id) {
      auto f =
          folly::via(executor_tp_.get())
              .thenValue([shard_id,
                          indices,
                          row_ids_per_shard,
                          cache_context,
                          this](folly::Unit) {
                FBGEMM_DISPATCH_INTEGRAL_TYPES(
                    indices.scalar_type(), "get_cache_inner", [&] {
                      using inner_index_t = scalar_t;
                      auto inner_indices_addr =
                          indices.mutable_data_ptr<inner_index_t>();
                      for (const auto& row_id : row_ids_per_shard[shard_id]) {
                        auto emb_idx = inner_indices_addr[row_id];
                        if (emb_idx < 0) {
                          continue;
                        }
                        auto cached_addr_opt = l2_cache_->get(indices[row_id]);
                        if (cached_addr_opt.has_value()) { // cache hit
                          cache_context->cached_addr_list[row_id] =
                              cached_addr_opt.value();
                          inner_indices_addr[row_id] =
                              -1; // mark to sentinel value
                        } else { // cache miss
                          cache_context->num_misses += 1;
                        }
                      }
                    });
              });
      futures.emplace_back(std::move(f));
    }
    folly::collect(futures).wait();

    // the following metrics added here as the current assumption is
    // get_cache will only be called in get_cuda path, if assumption no
    // longer true, we should wrap this up on the caller side
    auto dur = facebook::WallClockUtil::NowInUsecFast() - start_ts;
    get_cache_lookup_total_duration_ += dur;
    auto cache_misses = cache_context->num_misses.load();
    if (num_lookups > 0) {
      num_cache_misses_ += cache_misses;
      num_lookups_ += num_lookups;
    } else {
      XLOG_EVERY_MS(INFO, 60000)
          << "[TBE_ID" << unique_id_
          << "]num_lookups is 0, skip collecting the L2 cache miss stats";
    }
  });
  return cache_context;
}

void EmbeddingKVDB::wait_util_filling_work_done() {
  auto start_ts = facebook::WallClockUtil::NowInUsecFast();
  if (enable_async_update_) {
    std::unique_lock<std::mutex> lk(fill_queue_mtx_);
    // Wait on CV instead of polling — wakes when background thread drains queue
    fill_queue_cv_.wait(lk, [this] { return weights_to_fill_queue_.empty(); });
  }
  auto wait_dur = facebook::WallClockUtil::NowInUsecFast() - start_ts;
  get_cache_lookup_wait_filling_thread_duration_ += wait_dur;
  XLOG_EVERY_MS(INFO, 60000)
      << "[TBE_ID" << unique_id_ << "]L2 cache fill wait time: " << wait_dur
      << " us";
}

folly::Optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>>
EmbeddingKVDB::set_cache(
    const at::Tensor& indices,
    const at::Tensor& weights,
    const at::Tensor& count) {
  if (l2_cache_ == nullptr) {
    return folly::none;
  }
  // TODO: consider whether need to reconstruct indices/weights/count and
  // free
  //       the original tensor since most of the tensor elem will be
  //       invalid, this will trade some perf for peak DRAM util saving

  auto cache_update_start_ts = facebook::WallClockUtil::NowInUsecFast();

  l2_cache_->init_tensor_for_l2_eviction(indices, weights, count);
  std::vector<folly::Future<folly::Unit>> futures;

  FBGEMM_DISPATCH_INTEGRAL_TYPES(indices.scalar_type(), "set_cache", [&] {
    using index_t = scalar_t;
    auto indices_addr = indices.const_data_ptr<index_t>();
    const int64_t num_lookups = get_maybe_uvm_scalar(count);
    auto num_shards = executor_tp_->numThreads();

    // std::vector<folly::coro::movable_task_with_executor<void>> tasks;
    std::vector<std::vector<int>> row_ids_per_shard(num_shards);

    for (size_t i = 0; i < num_shards; i++) {
      row_ids_per_shard[i].reserve(num_lookups / num_shards * 2);
    }
    for (uint32_t row_id = 0; row_id < num_lookups; ++row_id) {
      row_ids_per_shard[l2_cache_->get_shard_id(indices_addr[row_id])]
          .emplace_back(row_id);
    }

    for (uint32_t shard_id = 0; shard_id < num_shards; ++shard_id) {
      auto f =
          folly::via(executor_tp_.get())
              .thenValue([shard_id, indices, weights, row_ids_per_shard, this](
                             folly::Unit) {
                FBGEMM_DISPATCH_INTEGRAL_TYPES(
                    indices.scalar_type(), "set_cache_inner", [&] {
                      using inner_index_t = scalar_t;
                      auto inner_indices_addr =
                          indices.const_data_ptr<inner_index_t>();
                      for (const auto& row_id : row_ids_per_shard[shard_id]) {
                        auto emb_idx = inner_indices_addr[row_id];
                        if (emb_idx < 0) {
                          continue;
                        }
                        if (!l2_cache_->put(indices[row_id], weights[row_id])) {
                          XLOG_EVERY_MS(ERR, 1000)
                              << "[TBE_ID" << unique_id_
                              << "]Failed to insert into cache, this shouldn't "
                                 "happen";
                        }
                      }
                    });
              });
      futures.emplace_back(std::move(f));
    }
    // folly::coro::blockingWait(folly::coro::collectAllRange(std::move(tasks)));
    folly::collect(futures).wait();
  });
  total_cache_update_duration_ +=
      facebook::WallClockUtil::NowInUsecFast() - cache_update_start_ts;
  auto tensor_tuple_opt = l2_cache_->get_tensors_and_reset();
  if (tensor_tuple_opt.has_value()) {
    auto& num_evictions_tensor = std::get<2>(tensor_tuple_opt.value());
    auto num_evictions = get_maybe_uvm_scalar(num_evictions_tensor);
    num_evictions_ += num_evictions;
  }
  return tensor_tuple_opt;
}

folly::SemiFuture<std::vector<folly::Unit>> EmbeddingKVDB::cache_memcpy(
    const at::Tensor& weights,
    const std::vector<void*>& cached_addr_list) {
  auto cache_memcpy_start_ts = facebook::WallClockUtil::NowInUsecFast();
  std::vector<folly::Future<folly::Unit>> futures;
  FBGEMM_DISPATCH_FLOAT_HALF_AND_BYTE(
      weights.scalar_type(), "cache_memcpy", [&] {
        // std::vector<folly::coro::movable_task_with_executor<void>> tasks;
        auto weights_data_ptr = weights.mutable_data_ptr<scalar_t>();
        auto num_shards = executor_tp_->numThreads();
        for (uint32_t shard_id = 0; shard_id < num_shards; ++shard_id) {
          auto f =
              folly::via(executor_tp_.get()).thenValue([=, this](folly::Unit) {
                for (size_t row_id = 0; row_id < cached_addr_list.size();
                     row_id++) {
                  if (row_id % num_shards != shard_id) {
                    continue;
                  }
                  if (cached_addr_list[row_id] == nullptr) {
                    continue;
                  }
                  std::copy(
                      reinterpret_cast<const scalar_t*>(
                          cached_addr_list[row_id]),
                      reinterpret_cast<const scalar_t*>(
                          cached_addr_list[row_id]) +
                          max_D_,
                      &weights_data_ptr[row_id * max_D_]); // dst_start
                }
              });
          futures.emplace_back(std::move(f));
        }
      });
  get_cache_memcpy_duration_ +=
      facebook::WallClockUtil::NowInUsecFast() - cache_memcpy_start_ts;
  return folly::collect(futures);
}

void EmbeddingKVDB::check_tensor_type_consistency(
    const at::Tensor& indices,
    const at::Tensor& weights) {
  if (index_dtype_.has_value()) {
    CHECK(index_dtype_.value() == indices.scalar_type());
  } else {
    index_dtype_ = indices.scalar_type();
    XLOG(INFO) << "[TBE_ID" << unique_id_ << "]L2 cache index dtype is "
               << index_dtype_.value();
  }

  if (weights_dtype_.has_value()) {
    CHECK(weights_dtype_.value() == weights.scalar_type());
  } else {
    weights_dtype_ = weights.scalar_type();
    XLOG(INFO) << "[TBE_ID" << unique_id_ << "]L2 cache weights dtype is "
               << weights_dtype_.value();
  }
}

} // namespace kv_db
