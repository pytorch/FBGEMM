/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <utility>

#include <c10/util/irange.h>
#include <folly/Synchronized.h>
#include <folly/container/F14Map.h>
#include <folly/coro/BlockingWait.h>
#include <folly/coro/Collect.h>
#include <folly/coro/Task.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <torch/nn/init.h>
#ifdef FBGEMM_FBCODE
#include "common/strings/UUID.h"
#include "common/time/Time.h"
#include "fb_rocksdb/DBMonitor/DBMonitor.h"
#include "fb_rocksdb/FbRocksDb.h"
#include "rocks/utils/FB303Stats.h"
#endif
#include "fbgemm_gpu/split_embeddings_cache/kv_db_cpp_utils.h"
#include "initializer.h"
#include "kv_db_table_batched_embeddings.h"
#include "kv_tensor_wrapper.h"
#include "torch/csrc/autograd/record_function_ops.h"

namespace ssd {

using namespace at;

const std::string ssd_mount_point = "/data00_nvidia";

// mem usage propertiese
// -- block cache usage
// -- Indexes and filter blocks usage
// -- Memtable usage
// -- Blocks pinned by iterators usage
// for details, checkout https://fburl.com/by9kyk12
const std::vector<std::string> rocks_db_mem_properties = {
    "rocksdb.block-cache-usage",
    "rocksdb.estimate-table-readers-mem",
    "rocksdb.cur-size-all-mem-tables",
    "rocksdb.block-cache-pinned-usage",
};

class EmbeddingRocksDB;
struct PublishCheckpointReaderGate;
using snapshot_ptr_t = const rocksdb::Snapshot*;
// @lint-ignore CLANGTIDY cppcoreguidelines-special-member-functions
class SnapshotHandle {
 public:
  explicit SnapshotHandle(EmbeddingRocksDB* db);
  ~SnapshotHandle();
  void release();
  snapshot_ptr_t get_snapshot_for_shard(size_t shard) const;
  int64_t id() const {
    return id_;
  }

 private:
  friend class EmbeddingRocksDB;

  [[maybe_unused]] EmbeddingRocksDB* db_;
  std::vector<snapshot_ptr_t> shard_snapshots_;
  // Assigned once per store from a counter, never reused. The handle's
  // address cannot serve as an identity: after a release the allocator may
  // hand it to the next snapshot, and a stale id would then report alive.
  int64_t id_{0};
}; // class SnapshotHandle

/// @ingroup embedding-ssd
///
/// @brief RAII registration of one in-flight read issued against a snapshot.
///
/// Readers copy the raw `rocksdb::Snapshot*` into their per-shard closures.
/// What makes that safe is that a snapshot is never released while a read
/// registered against it is still running.
///
/// One guard per logical read, taken at the top of `EmbeddingKVDB::get()`
/// before the read decides which rows L2 can answer, so that decision and the
/// fetch filling its misses are pinned to the same snapshot. A `shared_ptr`
/// is held by the `get()` frame and captured by each per-shard task, so the
/// count drops only when the last is destroyed -- no error path can skip the
/// decrement and strand a switch.
class SnapshotReadGuard : public kv_db::ReadGuard {
 public:
  SnapshotReadGuard(EmbeddingRocksDB* db, const SnapshotHandle* handle)
      : db_(db), handle_(handle) {}
  ~SnapshotReadGuard() override;

  SnapshotReadGuard(const SnapshotReadGuard&) = delete;
  SnapshotReadGuard& operator=(const SnapshotReadGuard&) = delete;
  SnapshotReadGuard(SnapshotReadGuard&&) = delete;
  SnapshotReadGuard& operator=(SnapshotReadGuard&&) = delete;

  const SnapshotHandle* handle() const {
    return handle_;
  }

 private:
  [[maybe_unused]] EmbeddingRocksDB* db_;
  const SnapshotHandle* handle_;
}; // class SnapshotReadGuard

// @lint-ignore CLANGTIDY cppcoreguidelines-special-member-functions
class CheckpointHandle {
 public:
  explicit CheckpointHandle(
      EmbeddingRocksDB* db,
      const std::string& tbe_uuid,
      const std::string& ckpt_uuid,
      const std::string& base_path,
      bool use_default_ssd_path);

  std::vector<std::string> get_shard_checkpoints() const;

 private:
  friend class EmbeddingRocksDB;

  [[maybe_unused]] EmbeddingRocksDB* db_;
  std::string ckpt_uuid_;
  std::vector<std::string> shard_checkpoints_;
}; // class CheckpointHandle

/// @ingroup embedding-ssd
///
/// @brief An implementation of EmbeddingKVDB for RocksDB
///
class EmbeddingRocksDB : public kv_db::EmbeddingKVDB {
 public:
  explicit EmbeddingRocksDB(
      std::string path,
      int64_t num_shards,
      int64_t num_threads,
      int64_t memtable_flush_period,
      int64_t memtable_flush_offset,
      int64_t l0_files_per_compact,
      int64_t max_D,
      int64_t rate_limit_mbps,
      int64_t size_ratio,
      int64_t compaction_trigger,
      int64_t write_buffer_size,
      int64_t max_write_buffer_num,
      float uniform_init_lower,
      float uniform_init_upper,
      int64_t row_storage_bitwidth = 32,
      int64_t cache_size = 0,
      bool use_passed_in_path = false,
      int64_t tbe_unqiue_id = 0,
      int64_t l2_cache_size_gb = 0,
      bool enable_async_update = false,
      bool enable_raw_embedding_streaming = false,
      int64_t res_store_shards = 0,
      int64_t res_server_port = 0,
      std::vector<std::string> table_names = {},
      std::vector<int64_t> table_offsets = {},
      const std::vector<int64_t>& table_sizes = {},
      std::optional<at::Tensor> table_dims = std::nullopt,
      std::optional<at::Tensor> hash_size_cumsum = std::nullopt,
      int64_t flushing_block_size = 2000000000 /*2GB*/,
      bool disable_random_init = false,
      bool enable_blob_db = false,
      bool enable_metadata_cf = false,
      int64_t metadata_dim = 0,
      int64_t stats_dump_period_sec = 600,
      int64_t info_log_level = -1)
      : kv_db::EmbeddingKVDB(
            num_shards,
            max_D,
            l2_cache_size_gb,
            tbe_unqiue_id,
            row_storage_bitwidth / 8,
            enable_async_update,
            enable_raw_embedding_streaming,
            res_store_shards,
            res_server_port,
            std::move(table_names),
            std::move(table_offsets),
            table_sizes,
            flushing_block_size),
        enable_metadata_cf_(enable_metadata_cf),
        max_D_(max_D),
        metadata_dim_(metadata_dim),
        elem_size_(row_storage_bitwidth / 8) {
    TORCH_CHECK(
        stats_dump_period_sec >= 0 &&
            std::cmp_less_equal(stats_dump_period_sec, UINT32_MAX),
        "stats_dump_period_sec must fit an unsigned 32-bit integer");
    TORCH_CHECK(
        info_log_level >= -1 &&
            info_log_level < rocksdb::InfoLogLevel::NUM_INFO_LOG_LEVELS,
        "info_log_level must be -1 (RocksDB default) or a rocksdb::InfoLogLevel value, got ",
        info_log_level);
    class Int64Comparator : public rocksdb::Comparator {
     public:
      const char* Name() const override {
        return "Int64Comparator";
      }

      int Compare(const rocksdb::Slice& a, const rocksdb::Slice& b)
          const override {
        int64_t key_a = *reinterpret_cast<const int64_t*>(a.data());
        int64_t key_b = *reinterpret_cast<const int64_t*>(b.data());
        if (key_a < key_b) {
          return -1;
        }
        if (key_a > key_b) {
          return 1;
        }
        return 0;
      }

      void FindShortestSeparator(std::string*, const rocksdb::Slice&)
          const override {}
      void FindShortSuccessor(std::string*) const override {}
    };

    num_threads_ = num_threads;

    // TODO: lots of tunables. NNI or something for this?
    rocksdb::Options options;
    // Enable blobDB if the value size is larger than 1KB
    // TODO more tuning needed for large values
    if (enable_blob_db) {
      LOG(INFO) << "enabled blob db";
      options.enable_blob_files = true;
    }
    options.comparator = new Int64Comparator();
    options.create_if_missing = true;

    // TODO: probably not very compressible.
    options.compression = rocksdb::kNoCompression;

    // Lots of free memory on the TC, use large write buffers.
    // max_write_buffer_num is per rocksdb shard level, write_buffer_size is tbe
    // level to calc individual buffer size we need to have total buffer size
    // per tbe / # db shards / # buffer per shards
    int64_t write_buffer_size_per_buffer =
        int64_t(write_buffer_size / num_shards / max_write_buffer_num);
    options.write_buffer_size = write_buffer_size_per_buffer;
    options.max_write_buffer_number = max_write_buffer_num;
    options.min_write_buffer_number_to_merge = 2;
    options.target_file_size_base = int64_t(2) * 1024 * 1024 * 1024;

    options.compaction_style = rocksdb::kCompactionStyleUniversal;
    options.compaction_options_universal.size_ratio = size_ratio;
    options.compaction_options_universal.min_merge_width = 2;
    // size amplification ratio = (size(R1) + size(R2) + ... size(Rn-1)) /
    // size(Rn)
    options.compaction_options_universal.max_size_amplification_percent = 400;
    options.level0_file_num_compaction_trigger = compaction_trigger;
    options.level0_slowdown_writes_trigger = 32;
    options.level0_stop_writes_trigger = 64;
    options.prefix_extractor.reset(
        rocksdb::NewFixedPrefixTransform(sizeof(int64_t)));
    // Partial Pipeline Options
    // options.allow_concurrent_memtable_write = false;
    // options.inplace_update_support = true;
    // Full Pipeline Options
    options.allow_concurrent_memtable_write = false;
    options.enable_write_thread_adaptive_yield = true;
    // inplace_update_support = false means we will apend kv pair in write
    // buffer even we saw duplications, this quickly fills up the buffer and
    // causing flush set this to true to make update on the existing key
    // allow_concurrent_memtable_write is toggled in pair with
    // inplace_update_support
    options.inplace_update_support = false;
    options.avoid_unnecessary_blocking_io = true;

    options.use_direct_reads = true;
    options.use_direct_io_for_flush_and_compaction = true;

    if (rate_limit_mbps > 0) {
      rate_limiter_.reset(
          rocksdb::NewGenericRateLimiter(rate_limit_mbps * 1024 * 1024));
    }
    options.rate_limiter = rate_limiter_;

    // TODO: use fb303?
#ifdef FBGEMM_FBCODE
    options.statistics =
        std::make_shared<facebook::rocks::FB303Stats>("tbe_metrics");
#else
    options.statistics = rocksdb::CreateDBStatistics();
#endif
    options.stats_dump_period_sec =
        static_cast<uint32_t>(stats_dump_period_sec);
    if (info_log_level >= 0) {
      options.info_log_level =
          static_cast<rocksdb::InfoLogLevel>(info_log_level);
    }

    // no bloom filter on the last level, checkout https://fburl.com/ne99girf
    options.optimize_filters_for_hits = true;

    rocksdb::BlockBasedTableOptions table_options;

    if (cache_size > 0) {
      table_options.block_cache = rocksdb::NewLRUCache(cache_size);
      table_options.cache_index_and_filter_blocks = true;
    } else {
      table_options.no_block_cache = true;
    }

    table_options.index_type = rocksdb::BlockBasedTableOptions::kHashSearch;
    table_options.data_block_index_type =
        rocksdb::BlockBasedTableOptions::kDataBlockBinaryAndHash;
    table_options.data_block_hash_table_util_ratio = 0.75;
    table_options.checksum = rocksdb::ChecksumType::kNoChecksum;
    table_options.format_version = 5;
    table_options.read_amp_bytes_per_bit = 1;

    // 10 bits/key gives ~1% false positive rate, sufficient for point lookups.
    // 16 bits/key wastes ~37% more memory for marginal gain (0.01% FPR).
    table_options.filter_policy.reset(rocksdb::NewBloomFilterPolicy(10));
    options.table_factory.reset(
        rocksdb::NewBlockBasedTableFactory(table_options));
    options.memtable_prefix_bloom_size_ratio = 0.05;
    options.memtable_whole_key_filtering = true;
    options.max_background_jobs = num_threads;
    // maximum number of concurrent flush operations
    options.max_background_flushes = num_threads;
    // Scale background thread pools with num_threads (set from
    // ssd_rocksdb_shards in Python). HIGH-priority handles flushes,
    // LOW-priority handles compactions.
    options.env->SetBackgroundThreads(
        std::max<int64_t>(num_threads, 4), rocksdb::Env::HIGH);
    options.env->SetBackgroundThreads(
        std::max<int64_t>(num_threads / 4, 1), rocksdb::Env::LOW);
    options.max_open_files = -1;

    cf_options_ = rocksdb::ColumnFamilyOptions(options);
    initialize_dbs(num_shards, path, options, use_passed_in_path);
    initialize_initializers(
        num_shards,
        max_D,
        uniform_init_lower,
        uniform_init_upper,
        row_storage_bitwidth,
        disable_random_init);
    executor_ = std::make_unique<folly::CPUThreadPoolExecutor>(num_shards);
    ro_.verify_checksums = false;
    ro_.async_io = true;
    wo_.disableWAL = true;
    wo_.sync = false;

    // Setup staggered manual compaction data members
    memtable_flush_period_ = memtable_flush_period;
    if (memtable_flush_period_ > 0) {
      done_staggered_flushes_ = false;
      memtable_flush_offset_ = memtable_flush_offset;
      l0_files_per_compact_ = l0_files_per_compact;
      compaction_period_ = memtable_flush_period_ * l0_files_per_compact *
          options.min_write_buffer_number_to_merge;
      int64_t period_per_shard = memtable_flush_period_ / num_shards;
      CHECK_GT(period_per_shard, 0);
      // We want to stagger memory flushes (and then later
      // stagger all compactions)

      for (int64_t i = 0; i < num_shards; i++) {
        shard_flush_compaction_deadlines_.push_back(
            memtable_flush_offset_ + (i * period_per_shard));
      }
    }
    if (table_dims.has_value()) {
      TORCH_CHECK(table_dims->dim() == 1);
      TORCH_CHECK(table_dims->dtype() == at::ScalarType::Long);
      TORCH_CHECK(table_dims->is_contiguous());
      TORCH_CHECK(table_dims->device().is_cpu());
      TORCH_CHECK(hash_size_cumsum.has_value());
      TORCH_CHECK(hash_size_cumsum->dim() == 1);
      TORCH_CHECK(hash_size_cumsum->dtype() == at::ScalarType::Long);
      TORCH_CHECK(hash_size_cumsum->is_contiguous());
      TORCH_CHECK(hash_size_cumsum->device().is_cpu());
      TORCH_CHECK(
          table_dims->numel() + 1 == hash_size_cumsum->numel(),
          "hash_size_cumsum length must be one more than table_dims length, but got ",
          hash_size_cumsum->numel(),
          " and ",
          table_dims->numel());
      sub_table_dims_.assign(
          table_dims->const_data_ptr<int64_t>(),
          table_dims->const_data_ptr<int64_t>() + table_dims->numel());
      sub_table_hash_cumsum_.assign(
          hash_size_cumsum->const_data_ptr<int64_t>() + 1, // skip the first 0
          hash_size_cumsum->const_data_ptr<int64_t>() +
              hash_size_cumsum->numel());
    }
  }

  ~EmbeddingRocksDB() override {
    // Stop handing the active snapshot out to new reads.
    has_active_snapshot_.store(false, std::memory_order_release);
    // Reads registered through acquire_read_snapshot() run on executor_ and
    // their guards call back into this object, so they must finish before it
    // goes away -- whether or not any snapshot is still registered: the last
    // one can be released while such a read is still unwinding. Gated on a
    // read view having ever been installed, since only those reads can
    // outlive their caller; a job that never installs one reaches this
    // destructor exactly as before, with no join.
    if (read_snapshot_ever_installed_.load(std::memory_order_acquire)) {
      executor_->join();
    }
    // clear all the snapshots if not released
    if (!snapshots_.empty()) {
      LOG(WARNING)
          << snapshots_.size()
          << " snapshots have not been released when db is closing. Releasing them now.";
    }
    snapshots_.clear();
    for (int shard = 0; std::cmp_less(shard, dbs_.size()); ++shard) {
      if (std::cmp_less(shard, metadata_cf_handles_.size()) &&
          metadata_cf_handles_[shard]) {
        dbs_[shard]->DestroyColumnFamilyHandle(metadata_cf_handles_[shard]);
        LOG(INFO) << "deleting metadata column family handle";
      }
      dbs_[shard]->Close();
      kv_db_utils::remove_dir(db_paths_[shard]);
      LOG(INFO) << "deleting rocksdb shard path:" << db_paths_[shard];
    }
  }

  std::vector<std::string> split_paths(const std::string& input) {
    std::vector<std::string> result;
    std::stringstream ss(input);
    std::string item;

    while (std::getline(ss, item, ',')) {
      if (!item.empty()) {
        result.push_back(item);
      }
    }

    return result;
  }

  void delete_rocksdb_checkpoint_dir() {
    std::lock_guard<std::mutex> lock(checkpoint_delete_mutex_);
    if (checkpoints_.empty()) {
      LOG(INFO) << checkpoints_.size();
      LOG(WARNING) << "No checkpoints found, skipping deletion";
      return;
    }
    // Get the latest checkpoint (most recently added)
    auto latest_it = checkpoints_.begin();
    const auto& ckpt_uuid = latest_it->first;
    auto checkpoint_paths = latest_it->second->get_shard_checkpoints();
    LOG(INFO) << "Deleting checkpoint " << ckpt_uuid << " with "
              << checkpoint_paths.size() << " shards";
    for (const auto& path : checkpoint_paths) {
      LOG(INFO) << "removing checkpoint directory: " << path;
      kv_db_utils::remove_dir(path);
    }
    // Remove the checkpoint handle after deletion
    checkpoints_.erase(latest_it);
    // Also remove from global_step_to_ckpt_uuid_ mapping
    for (auto it = global_step_to_ckpt_uuid_.begin();
         it != global_step_to_ckpt_uuid_.end();
         ++it) {
      if (it->second == ckpt_uuid) {
        global_step_to_ckpt_uuid_.erase(it);
        break;
      }
    }
  }

  void initialize_dbs(
      int64_t num_shards,
      std::string path,
      rocksdb::Options& options,
      bool use_passed_in_path) {
#ifdef FBGEMM_FBCODE
    auto serviceInfo = std::make_shared<facebook::fb_rocksdb::ServiceInfo>();
    serviceInfo->oncall = "pyper_training";
    serviceInfo->service_name = "ssd_offloading_rocksb";
    auto db_monitor_options = facebook::fb_rocksdb::DBMonitorOptions();
    db_monitor_options.fb303Prefix = "tbe_metrics";

    tbe_uuid_ = facebook::strings::generateUUID();
    use_default_ssd_path_ = !use_passed_in_path;
    if (use_passed_in_path) {
      paths_ = split_paths(path);
    } else {
      paths_.push_back(ssd_mount_point);
    }
    CHECK(!paths_.empty());
    db_paths_.reserve(num_shards);
    std::string all_shards_path;
#endif
    metadata_cf_handles_.resize(num_shards, nullptr);
    for (auto i = 0; i < num_shards; ++i) {
      path_ = paths_[i % paths_.size()];
#ifdef FBGEMM_FBCODE
      auto rocksdb_path = kv_db_utils::get_rocksdb_path(
          path_, i, tbe_uuid_, !use_passed_in_path);
      auto shard_path = kv_db_utils::get_rocksdb_shard_path(i, rocksdb_path);
      db_paths_.push_back(shard_path);
      kv_db_utils::create_dir(shard_path);
      all_shards_path += shard_path + ", ";
#else
      auto shard_path = path + std::string("/shard_") + std::to_string(i);
#endif
      rocksdb::DB* db;
      rocksdb::Status s;

      // The metadata column family is controlled solely by
      // enable_metadata_cf_. When enabled, open the metadata CF (creating it if
      // missing) alongside the default CF; otherwise open the default CF only.
      if (enable_metadata_cf_) {
        CHECK_GT(metadata_dim_, 0)
            << "enable_metadata_cf_ is true but metadata_dim_ is not positive: " +
                std::to_string(metadata_dim_);

        std::vector<rocksdb::ColumnFamilyDescriptor> cf_descs;
        cf_descs.emplace_back(
            rocksdb::kDefaultColumnFamilyName,
            rocksdb::ColumnFamilyOptions(options));
        cf_descs.emplace_back(
            "metadata", rocksdb::ColumnFamilyOptions(options));
        std::vector<rocksdb::ColumnFamilyHandle*> cf_handles;
        std::unique_ptr<rocksdb::DB> db_ptr;
        rocksdb::DBOptions db_options(options);
        db_options.create_missing_column_families = true;
        s = rocksdb::DB::Open(
            db_options, shard_path, cf_descs, &cf_handles, &db_ptr);
        if (!s.ok() && s.code() == rocksdb::Status::kInvalidArgument &&
            (options.use_direct_reads ||
             options.use_direct_io_for_flush_and_compaction)) {
          options.use_direct_reads = false;
          options.use_direct_io_for_flush_and_compaction = false;
          rocksdb::DBOptions retry_db_options(options);
          retry_db_options.create_missing_column_families = true;
          s = rocksdb::DB::Open(
              retry_db_options, shard_path, cf_descs, &cf_handles, &db_ptr);
        }
        CHECK(s.ok()) << s.ToString();
        db = db_ptr.release();
        LOG(INFO) << "Opened RocksDB shard " << i << " at " << shard_path
                  << " with metadata CF via unique_ptr, db=" << db;
        db->DestroyColumnFamilyHandle(cf_handles[0]);
        metadata_cf_handles_[i] = cf_handles[1];
      } else {
#ifdef FBGEMM_FBCODE
        s = facebook::fb_rocksdb::openRocksDB(
            options,
            shard_path,
            &db,
            serviceInfo,
            facebook::fb_rocksdb::getDefaultProfileOptions(),
            db_monitor_options);
#else
        std::unique_ptr<rocksdb::DB> db_ptr;
        s = rocksdb::DB::Open(options, shard_path, &db_ptr);
        db = db_ptr.release();
#endif
        if (!s.ok() && s.code() == rocksdb::Status::kInvalidArgument &&
            (options.use_direct_reads ||
             options.use_direct_io_for_flush_and_compaction)) {
          LOG(WARNING)
              << "Warning, Requested DirectIO, but not supported on destination: "
              << shard_path;
          options.use_direct_reads = false;
          options.use_direct_io_for_flush_and_compaction = false;
          LOG(WARNING)
              << "Trying again, any subsequent failures will be fatal...";
#ifdef FBGEMM_FBCODE
          s = facebook::fb_rocksdb::openRocksDB(
              options,
              shard_path,
              &db,
              serviceInfo,
              facebook::fb_rocksdb::getDefaultProfileOptions(),
              db_monitor_options);
#else
          s = rocksdb::DB::Open(options, shard_path, &db_ptr);
          db = db_ptr.release();
#endif
        }
        CHECK(s.ok()) << s.ToString();
      }
      dbs_.emplace_back(db);
    }
#ifdef FBGEMM_FBCODE
    LOG(INFO) << "TBE uuid: " << tbe_uuid_
              << ", rocksdb shards paths: " << all_shards_path;
#endif
  }

  int64_t get_metadata_dim() const {
    return metadata_dim_;
  }

  bool is_metadata_cf_initialized(int64_t shard) const {
    return shard >= 0 && shard < std::ssize(metadata_cf_handles_) &&
        metadata_cf_handles_[shard] != nullptr;
  }

  void initialize_initializers(
      int64_t num_shards,
      int64_t max_D,
      float uniform_init_lower,
      float uniform_init_upper,
      int64_t row_storage_bitwidth,
      bool disable_random_init) {
    // if disable random init, disable random init for all shards for saving cpu
    // memory
    disable_random_init_ = disable_random_init;
    if (disable_random_init_) {
      LOG(INFO) << "disable random init for all shards";
      return;
    }
    LOG(INFO) << "enable random init for all shards";
    for (auto i = 0; i < num_shards; ++i) {
      auto* gen = at::check_generator<at::CPUGeneratorImpl>(
          at::detail::getDefaultCPUGenerator());
      {
        std::lock_guard<std::mutex> lock(gen->mutex_);
        initializers_.push_back(
            std::make_unique<Initializer>(
                gen->random64(),
                max_D,
                uniform_init_lower,
                uniform_init_upper,
                row_storage_bitwidth));
      }
    }
  }

  void resume_ongoing_eviction(bool /*force_pause*/ = false) override {
    // no op for now
    return;
  }

  folly::SemiFuture<std::vector<folly::Unit>>
  set_kv_zch_eviction_metadata_async(
      at::Tensor /*indices*/,
      at::Tensor /*count*/,
      at::Tensor /*engage_rates*/) override {
    // no op for now
    return folly::makeSemiFuture<std::vector<folly::Unit>>(
        std::vector<folly::Unit>{});
  }

  folly::SemiFuture<std::vector<folly::Unit>> set_kv_metadata_async(
      const at::Tensor& indices,
      const at::Tensor& metadata,
      const at::Tensor& count) override {
    auto count_ = count.scalar_type() == at::ScalarType::Long
        ? *(count.data_ptr<int64_t>())
        : *(count.data_ptr<int32_t>());
    if (!enable_metadata_cf_ || count_ <= 0 || metadata_dim_ <= 0) {
      return folly::makeSemiFuture(std::vector<folly::Unit>());
    }

    CHECK(indices.is_contiguous());
    CHECK(metadata.is_contiguous());
    CHECK_EQ(indices.size(0), metadata.size(0));
    CHECK_EQ(metadata.size(1), metadata_dim_);

    std::vector<folly::Future<folly::Unit>> futures;
    futures.reserve(dbs_.size());
    for (int shard = 0; std::cmp_less(shard, dbs_.size()); ++shard) {
      auto f =
          folly::via(executor_.get())
              .thenValue([=, this, &indices, &metadata](folly::Unit) {
                FBGEMM_DISPATCH_FLOAT_HALF_AND_BYTE(
                    metadata.scalar_type(), "ssd_set_metadata", [&] {
                      using value_t = scalar_t;
                      FBGEMM_DISPATCH_INTEGRAL_TYPES(
                          indices.scalar_type(), "ssd_set_metadata", [&] {
                            using index_t = scalar_t;
                            CHECK(indices.is_contiguous());
                            CHECK(metadata.is_contiguous());
                            auto indices_acc = indices.accessor<index_t, 1>();
                            auto D = metadata.size(1);
                            rocksdb::WriteBatch batch(
                                ((count_ + dbs_.size() - 1) / dbs_.size()) *
                                (sizeof(index_t) + sizeof(value_t) * D));
                            int64_t metadata_write_count = 0;
                            for (auto i = 0; i < count_; ++i) {
                              if (indices_acc[i] < 0) {
                                continue;
                              }
                              if (kv_db_utils::hash_shard(
                                      indices_acc[i], dbs_.size()) !=
                                  static_cast<size_t>(shard)) {
                                continue;
                              }
                              batch.Put(
                                  metadata_cf_handles_[shard],
                                  rocksdb::Slice(
                                      reinterpret_cast<const char*>(
                                          &(indices.data_ptr<index_t>()[i])),
                                      sizeof(index_t)),
                                  rocksdb::Slice(
                                      reinterpret_cast<const char*>(&(
                                          metadata.data_ptr<value_t>()[i * D])),
                                      D * sizeof(value_t)));
                              ++metadata_write_count;
                            }
                            if (metadata_write_count > 0) {
                              auto s = dbs_[shard]->Write(wo_, &batch);
                              CHECK(s.ok()) << "Metadata CF write failed: "
                                            << s.ToString();
                            }
                          });
                    });
              });
      futures.emplace_back(std::move(f));
    }
    return folly::collect(std::move(futures));
  }

  void set_embedding_cache_enrich_query_id_async(
      at::Tensor /*hashed_indices*/,
      at::Tensor /*unhashed_indices*/,
      at::Tensor /*count*/) override {
    return;
  }

  /// Register a read against the currently installed snapshot, if any.
  ///
  /// EmbeddingKVDB::get() calls this before it decides which rows L2 already
  /// has, so the decision and the fetch that follows it both belong to the
  /// snapshot pinned here. A null guard means "read the live DB", which is
  /// the default and what training uses.
  std::shared_ptr<kv_db::ReadGuard> acquire_read_guard() override {
    return acquire_read_snapshot();
  }

  /// Storage-tier fetch for a read that get() has already registered.
  ///
  /// Reads through <read_guard>'s snapshot, not whichever is installed now:
  /// by the time this runs the view may have switched, and the L2 hits
  /// already resolved in this batch belong to the old one. Takes no
  /// registration of its own -- the caller's guard holds one, and a second
  /// would count one logical read twice in the in-flight total.
  folly::SemiFuture<std::vector<folly::Unit>> get_kv_db_async_with_guard(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      const std::shared_ptr<kv_db::ReadGuard>& read_guard) override {
    // The only thing that ever produces a guard for this object is
    // acquire_read_guard() above, so the type is known.
    auto snapshot_guard =
        std::static_pointer_cast<SnapshotReadGuard>(read_guard);
    const auto* snapshot_handle =
        snapshot_guard == nullptr ? nullptr : snapshot_guard->handle();
    return get_kv_db_async_impl</*use_iterator=*/false>(
        indices,
        weights,
        count,
        snapshot_handle,
        /*width_offset=*/0,
        /*width_length=*/std::nullopt,
        /*read_guard=*/std::move(snapshot_guard));
  }

  /// Storage-tier fetch for a caller that has not registered a read.
  ///
  /// Registers one itself and drops it when the last per-shard task is
  /// destroyed. get() does not come through here; the remaining callers are
  /// the composite DRAM+SSD backend and the unit tests.
  folly::SemiFuture<std::vector<folly::Unit>> get_kv_db_async(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count) override {
    return get_kv_db_async_with_guard(
        indices, weights, count, acquire_read_snapshot());
  }

  folly::SemiFuture<std::vector<folly::Unit>> get_kv_db_weights_only_async(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count) override {
    return get_kv_db_single_cf_async(
        indices, weights, count, /*use_metadata_cf=*/false);
  }

  folly::SemiFuture<std::vector<folly::Unit>> get_kv_db_metadata_only_async(
      const at::Tensor& indices,
      const at::Tensor& metadata,
      const at::Tensor& count) override {
    if (!enable_metadata_cf_ || metadata_dim_ <= 0) {
      return folly::makeSemiFuture(std::vector<folly::Unit>());
    }
    return get_kv_db_single_cf_async(
        indices, metadata, count, /*use_metadata_cf=*/true);
  }

  folly::SemiFuture<std::vector<folly::Unit>> get_kv_db_single_cf_async(
      const at::Tensor& indices,
      const at::Tensor& output,
      const at::Tensor& count,
      bool use_metadata_cf) {
    auto count_ = count.scalar_type() == at::ScalarType::Long
        ? *(count.data_ptr<int64_t>())
        : *(count.data_ptr<int32_t>());
    auto D = output.size(1);
    if (count_ <= 0) {
      return folly::makeSemiFuture(std::vector<folly::Unit>());
    }

    std::vector<folly::Future<folly::Unit>> futures;
    for (int shard = 0; std::cmp_less(shard, dbs_.size()); ++shard) {
      auto f =
          folly::via(executor_.get())
              .thenValue([=, this, &indices, &output](folly::Unit) {
                FBGEMM_DISPATCH_FLOAT_HALF_AND_BYTE(
                    output.scalar_type(), "get_single_cf", [&] {
                      using value_t = scalar_t;
                      CHECK(indices.is_contiguous());
                      CHECK(output.is_contiguous());
                      CHECK_EQ(indices.size(0), output.size(0));
                      auto* indices_ptr = indices.data_ptr<int64_t>();
                      auto* out_ptr = output.data_ptr<value_t>();
                      FOLLY_DECLARE_REUSED(keys, std::vector<rocksdb::Slice>);
                      FOLLY_DECLARE_REUSED(key_indices, std::vector<int32_t>);
                      for (int64_t i = 0; i < count_; ++i) {
                        if (indices_ptr[i] < 0) {
                          continue;
                        }
                        if (kv_db_utils::hash_shard(
                                indices_ptr[i], dbs_.size()) !=
                            static_cast<size_t>(shard)) {
                          continue;
                        }
                        key_indices.push_back(i);
                      }
                      if (key_indices.empty()) {
                        return;
                      }
                      std::ranges::sort(
                          key_indices, [&](int32_t lhs, int32_t rhs) {
                            return indices_ptr[lhs] < indices_ptr[rhs];
                          });
                      keys.reserve(key_indices.size());
                      for (const auto& i : key_indices) {
                        keys.emplace_back(
                            reinterpret_cast<const char*>(&indices_ptr[i]),
                            sizeof(int64_t));
                      }
                      CHECK_EQ(key_indices.size(), keys.size());
                      auto* cf_handle = use_metadata_cf
                          ? metadata_cf_handles_[shard]
                          : dbs_[shard]->DefaultColumnFamily();
                      FOLLY_DECLARE_REUSED(
                          cfs, std::vector<rocksdb::ColumnFamilyHandle*>);
                      cfs.assign(keys.size(), cf_handle);
                      FOLLY_DECLARE_REUSED(
                          values, std::vector<rocksdb::PinnableSlice>);
                      FOLLY_DECLARE_REUSED(
                          statuses, std::vector<rocksdb::Status>);
                      values.resize(keys.size());
                      statuses.resize(keys.size());
                      dbs_[shard]->MultiGet(
                          ro_,
                          keys.size(),
                          cfs.data(),
                          keys.data(),
                          values.data(),
                          statuses.data(),
                          /*sorted_input=*/true);
                      value_t* row_storage_data_ptr = nullptr;
                      if (!disable_random_init_) {
                        row_storage_data_ptr =
                            initializers_[shard]
                                ->row_storage_.data_ptr<value_t>();
                      }
                      for (size_t j = 0; j < keys.size(); ++j) {
                        const auto& s = statuses[j];
                        int64_t i = key_indices[j];
                        const auto& value = values[j];
                        if (s.ok()) {
                          CHECK_GE(value.size(), D * sizeof(value_t));
                          std::copy(
                              reinterpret_cast<const value_t*>(value.data()),
                              reinterpret_cast<const value_t*>(value.data()) +
                                  D,
                              &(out_ptr[i * D]));
                        } else {
                          CHECK(s.IsNotFound());
                          auto weight_width =
                              get_width_for_weights(keys[j], 0, D);
                          fill_from_row_storage(
                              shard,
                              reinterpret_cast<unsigned char*>(out_ptr),
                              i,
                              reinterpret_cast<unsigned char*>(
                                  row_storage_data_ptr),
                              0,
                              D,
                              weight_width);
                        }
                      }
                    });
              });
      futures.emplace_back(std::move(f));
    }
    return folly::collect(futures);
  }

  folly::SemiFuture<std::vector<folly::Unit>> set_kv_db_async(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      const kv_db::RocksdbWriteMode w_mode =
          kv_db::RocksdbWriteMode::FWD_ROCKSDB_READ) override {
    RECORD_USER_SCOPE("EmbeddingRocksDB::set");
#ifdef FBGEMM_FBCODE
    auto start_ts = facebook::WallClockUtil::NowInUsecFast();
#endif
    std::vector<folly::Future<folly::Unit>> futures;
    auto count_ = count.scalar_type() == at::ScalarType::Long
        ? *(count.data_ptr<int64_t>())
        : *(count.data_ptr<int32_t>());

    for (int shard = 0; std::cmp_less(shard, dbs_.size()); ++shard) {
      auto f =
          folly::via(executor_.get())
              .thenValue([=, this, &indices, &weights](folly::Unit) {
                FBGEMM_DISPATCH_FLOAT_HALF_AND_BYTE(
                    weights.scalar_type(), "ssd_set", [&] {
                      using value_t = scalar_t;
                      FBGEMM_DISPATCH_INTEGRAL_TYPES(
                          indices.scalar_type(), "ssd_set", [&] {
                            using index_t = scalar_t;
                            CHECK(indices.is_contiguous());
                            CHECK(weights.is_contiguous());
                            auto indices_acc = indices.accessor<index_t, 1>();
                            auto D = weights.size(1);
                            auto payload_D = D;
                            auto payload_offset = 0;
                            if (enable_metadata_cf_) {
                              CHECK_GE(D, metadata_dim_);
                              payload_offset = metadata_dim_;
                              payload_D = D - metadata_dim_;
                            }
                            CHECK_EQ(payload_D + payload_offset, D);
                            CHECK_EQ(indices.size(0), weights.size(0));
                            {
                              rocksdb::WriteBatch batch(
                                  (2 * (count_ + dbs_.size() - 1) /
                                   dbs_.size()) *
                                  (sizeof(index_t) + sizeof(value_t) * D));
                              int64_t shard_rows_written = 0;
                              for (auto i = 0; i < count_; ++i) {
                                if (indices_acc[i] < 0) {
                                  continue;
                                }
                                if (kv_db_utils::hash_shard(
                                        indices_acc[i], dbs_.size()) !=
                                    static_cast<size_t>(shard)) {
                                  continue;
                                }
                                ++shard_rows_written;
                                if (!enable_metadata_cf_) {
                                  batch.Put(
                                      rocksdb::Slice(
                                          reinterpret_cast<const char*>(&(
                                              indices.data_ptr<index_t>()[i])),
                                          sizeof(index_t)),
                                      rocksdb::Slice(
                                          reinterpret_cast<const char*>(&(
                                              weights
                                                  .data_ptr<value_t>()[i * D])),
                                          D * sizeof(value_t)));
                                } else {
                                  batch.Put(
                                      rocksdb::Slice(
                                          reinterpret_cast<const char*>(&(
                                              indices.data_ptr<index_t>()[i])),
                                          sizeof(index_t)),
                                      rocksdb::Slice(
                                          reinterpret_cast<const char*>(
                                              &(weights.data_ptr<value_t>()
                                                    [i * D + payload_offset])),
                                          payload_D * sizeof(value_t)));
                                  batch.Put(
                                      metadata_cf_handles_[shard],
                                      rocksdb::Slice(
                                          reinterpret_cast<const char*>(&(
                                              indices.data_ptr<index_t>()[i])),
                                          sizeof(index_t)),
                                      rocksdb::Slice(
                                          reinterpret_cast<const char*>(&(
                                              weights
                                                  .data_ptr<value_t>()[i * D])),
                                          payload_offset * sizeof(value_t)));
                                }
                              }
                              auto s = dbs_[shard]->Write(wo_, &batch);
                              TORCH_CHECK(
                                  s.ok(),
                                  "Failed to write batch to db, error: ",
                                  s.ToString());
                              total_rows_written_.fetch_add(
                                  shard_rows_written,
                                  std::memory_order_relaxed);
                            }
                          });
                    });
              });
      futures.emplace_back(std::move(f));
    }
    // co_await folly::coro::collectAllRange(std::move(tasks));
#ifdef FBGEMM_FBCODE
    auto duration = facebook::WallClockUtil::NowInUsecFast() - start_ts;
    switch (w_mode) {
      case kv_db::RocksdbWriteMode::BWD_L1_CNFLCT_MISS_WRITE_BACK:
        bwd_l1_cnflct_miss_write_back_dur_ += duration;
        break;
      case kv_db::RocksdbWriteMode::FWD_L1_EVICTION:
        fwd_l1_eviction_dur_ += duration;
        break;
      case kv_db::RocksdbWriteMode::FWD_ROCKSDB_READ:
        fwd_rocksdb_read_dur_ += duration;
        break;
      case kv_db::RocksdbWriteMode::FLUSH:
        flush_write_dur_ += duration;
        break;
      case kv_db::RocksdbWriteMode::STREAM:
        break;
    }
#endif
    return folly::collect(futures);
  }

  bool is_valid_snapshot(const SnapshotHandle* snapshot_handle) const {
    std::scoped_lock lock(snapshot_registry_mutex_);
    return snapshots_.contains(snapshot_handle);
  }

  /// Whether a snapshot with this SnapshotHandle::id() is still registered.
  bool is_valid_snapshot_id(int64_t snapshot_id) const {
    std::scoped_lock lock(snapshot_registry_mutex_);
    return std::any_of(
        snapshots_.begin(), snapshots_.end(), [&](const auto& kv) {
          return kv.second->id() == snapshot_id;
        });
  }

  bool is_valid_checkpoint(const std::string& ckpt_uuid) const {
    return checkpoints_.contains(ckpt_uuid);
  }

  bool has_deterministic_cold_rows() const {
    return disable_random_init_;
  }

  int64_t get_snapshot_count() const {
    std::scoped_lock lock(snapshot_registry_mutex_);
    return snapshots_.size();
  }

  const SnapshotHandle* create_snapshot() {
    std::scoped_lock lock(snapshot_registry_mutex_);
    const auto num_snapshots = snapshots_.size();
    if (num_snapshots > 0) {
      std::cerr << "WARNING: create_snapshot found " << num_snapshots
                << " other snapshots" << std::endl;
    }

    auto handle = std::make_unique<SnapshotHandle>(this);
    handle->id_ = next_snapshot_id_++;
    auto handlePtr = handle.get();
    snapshots_[handlePtr] = std::move(handle);
    // The line naming who created a snapshot is emitted from Python, since
    // C++ cannot name its caller; both carry the same id (Python's `snap=`,
    // `id=` here), so grepping it finds the creator. Kept here behind VLOG(2)
    // to catch a creator Python does not know about.
    VLOG(2) << "[SSD_SNAPSHOT] tbe=" << get_unique_id()
            << " created snap=" << handlePtr << " id=" << handlePtr->id()
            << " uuid=" << tbe_uuid_ << " snaps=" << snapshots_.size();
    return handlePtr;
  }

  /// @name Active read snapshot
  ///
  /// The read view `EmbeddingKVDB::get` serves from. Null by default, meaning
  /// "read the live DB". Async checkpoint load for eval installs a snapshot
  /// before streaming rows into the live DB, so a concurrent evaluator keeps
  /// a consistent pre-load view, then switches once the load lands.
  ///
  /// It belongs on the store and not on `KVTensorWrapper`, which the serving
  /// read path never touches: `_prefetch` calls `ssd_db.get_cuda()` directly,
  /// and every `KVTensorWrapper` use in the TBE is state-dict extraction. A
  /// snapshot on the KVTensor would isolate the save path and leave forwards
  /// reading live data, silently.
  ///
  /// Lifetime is handled by draining, not by refcounting the handle: a read
  /// registers against the generation it was issued against, and a switch
  /// installs the new handle then blocks until the retiring generation's
  /// count reaches zero. Reads issued during a drain register against the NEW
  /// generation, so the retiring count only decreases -- which is what makes
  /// this terminate under the continuous load of an online evaluator.
  ///
  /// Lock ordering: a read registers before taking `l2_cache_mtx_` and
  /// deregisters after releasing it, so a lookup never holds the L2 lock
  /// while touching `active_snapshot_mutex_`. The other half of the
  /// invariant is that no code may hold `l2_cache_mtx_` while waiting for a
  /// drain -- `set_active_snapshot` does not take it, and
  /// `invalidate_l2_cache`, which does, never waits on a generation.
  ///@{

  /// Register one read against the currently installed snapshot and return
  /// the guard that holds that registration, or nullptr if reads go to the
  /// live DB.
  ///
  /// The trainer calls this on every lookup and never installs a snapshot.
  /// That path is two loads of bools that are each written at most once on
  /// it, then a null return: no lock, no allocation, no counter.
  ///
  /// Also records that a lookup has run, which is what lets
  /// set_active_snapshot() refuse to move off the live DB once lookups that
  /// it cannot track may be in flight.
  std::shared_ptr<SnapshotReadGuard> acquire_read_snapshot() {
    // Store, then load, both seq_cst: paired with set_active_snapshot(),
    // which stores has_active_snapshot_ and then loads lookup_has_run_. At
    // least one side sees the other's store, so a lookup racing the first
    // install either registers against the snapshot or makes the install
    // fail -- it can never slip through untracked.
    if (!lookup_has_run_.load(std::memory_order_relaxed)) {
      lookup_has_run_.store(true, std::memory_order_seq_cst);
    }
    if (!has_active_snapshot_.load(std::memory_order_seq_cst)) {
      return nullptr;
    }
    std::scoped_lock lock(active_snapshot_mutex_);
    if (active_snapshot_.handle == nullptr) {
      return nullptr;
    }
    ++active_snapshot_.in_flight;
    return std::make_shared<SnapshotReadGuard>(this, active_snapshot_.handle);
  }

  /// Drop one read registration. Called from ~SnapshotReadGuard only.
  void end_read_snapshot(const SnapshotHandle* snapshot_handle) {
    std::scoped_lock lock(active_snapshot_mutex_);
    if (active_snapshot_.handle == snapshot_handle) {
      --active_snapshot_.in_flight;
      return;
    }
    CHECK(retiring_snapshot_.handle == snapshot_handle)
        << "read registered against snapshot " << snapshot_handle
        << " which is neither the active nor the retiring generation";
    if (--retiring_snapshot_.in_flight == 0) {
      snapshot_drained_cv_.notify_all();
    }
  }

  /// Install <snapshot_handle> as the read snapshot for subsequent lookups
  /// and wait until no read issued against the previous one is still
  /// running. Passing nullptr reverts the read path to the live DB.
  ///
  /// On return the previous handle has no readers and is safe to release.
  /// Releasing it is the caller's job, because the caller is the one that
  /// owns it (Python holds an EmbeddingSnapshotHandleWrapper).
  ///
  /// Replacing the live DB with a snapshot throws once any lookup has run on
  /// this store: install the first snapshot before serving starts.
  ///
  /// BLOCKS. Must not be called from a thread in executor_, since the reads
  /// it waits for complete on that pool; it is called from the Python thread
  /// driving the checkpoint switch, which is never an executor_ thread.
  /// Switches must be serialised; a second concurrent switch throws rather
  /// than silently losing a generation. `release_snapshot` drives a switch
  /// when it releases the active handle, so it is bound by the same rule.
  void set_active_snapshot(const SnapshotHandle* snapshot_handle) {
    // TORCH_CHECK, not CHECK: both conditions are caller errors reachable
    // through the pybind binding, so they throw into Python and leave the
    // active read view unchanged rather than aborting the process.
    if (snapshot_handle != nullptr) {
      TORCH_CHECK(
          is_valid_snapshot(snapshot_handle),
          "set_active_snapshot called with a handle that is not registered "
          "with this db; it was either never created here or already "
          "released");
    }
    std::unique_lock<std::mutex> lock(active_snapshot_mutex_);
    TORCH_CHECK(
        retiring_snapshot_.handle == nullptr,
        "another snapshot switch is still draining; switches must be "
        "serialised");

    const auto* previous = active_snapshot_.handle;
    if (previous == snapshot_handle) {
      // Re-installing the handle already active is a no-op, and must not fall
      // through: it would retire the same handle it installs, and
      // end_read_snapshot() resolves against the active generation first, so
      // every in-flight read would decrement the new generation's count while
      // the retiring one stayed at its original value. The drain below would
      // then never complete.
      return;
    }
    if (previous != nullptr) {
      retiring_snapshot_ = active_snapshot_;
    }
    active_snapshot_ = SnapshotReadGeneration{snapshot_handle, 0};
    // Published before the wait, so reads that arrive during the drain join
    // the new generation and cannot keep the retiring one alive. seq_cst for
    // the pairing with acquire_read_snapshot() described there.
    has_active_snapshot_.store(
        snapshot_handle != nullptr, std::memory_order_seq_cst);
    if (previous == nullptr && snapshot_handle != nullptr &&
        lookup_has_run_.load(std::memory_order_seq_cst)) {
      // Leaving the live DB cannot drain the reads already running against
      // it: they took no registration, so nothing counts them. A load
      // started after this returns would then race them, and a lookup that
      // fetches its misses after the first rows land returns a batch mixing
      // pre-load L2 hits with rewritten rows. So the move off the live DB is
      // only allowed before any lookup has run; afterwards, switch between
      // snapshots, which do drain.
      active_snapshot_ = SnapshotReadGeneration{nullptr, 0};
      has_active_snapshot_.store(false, std::memory_order_seq_cst);
      TORCH_CHECK(
          false,
          "set_active_snapshot: a read snapshot can only replace the live DB "
          "before the first lookup on this store, because lookups already "
          "running against the live DB are not tracked and cannot be "
          "drained. Install the first snapshot before serving starts, and "
          "switch between snapshots after that.");
    }
    if (snapshot_handle != nullptr) {
      // Latched, never cleared: once a read view has been installed, reads
      // registered against it may be in flight on executor_ for the rest of
      // this object's life, so the destructor has to drain. See
      // ~EmbeddingRocksDB.
      read_snapshot_ever_installed_.store(true, std::memory_order_release);
    }

    // Callers drain too, but only best-effort: an online evaluator's commit
    // path logs a drain timeout and commits anyway. That is harmless there,
    // where a straggler just reads a tensor being overwritten, but here it
    // would free a snapshot under a live reader. So this wait is the actual
    // guarantee rather than a second belt.
    if (retiring_snapshot_.handle != nullptr) {
      // Captured before the wait and reported after it, whether or not the
      // drain was instant. Only the timeout path used to say anything, so a
      // switch that quietly blocked for four seconds looked exactly like one
      // that returned at once. The two are worth telling apart: a non-zero
      // initial_in_flight on an offline evaluator means readers were running
      // during a load that is not supposed to have any.
      const auto initialInFlight = retiring_snapshot_.in_flight;
      const auto drainStart = std::chrono::steady_clock::now();
      while (retiring_snapshot_.in_flight > 0) {
        if (!snapshot_drained_cv_.wait_for(
                lock, std::chrono::seconds(5), [this] {
                  return retiring_snapshot_.in_flight == 0;
                })) {
          // Never give up: proceeding would release a snapshot out from
          // under a live reader. A hang is loud in the log and debuggable;
          // an early release is memory corruption.
          LOG(WARNING) << "[SSD_COMMIT] tbe=" << get_unique_id()
                       << " still draining " << retiring_snapshot_.in_flight
                       << " in-flight reads against snap="
                       << retiring_snapshot_.handle
                       << " before it can be released";
        }
      }
      const auto drainUs =
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - drainStart)
              .count();
      // INFO only for the case this line exists to catch: readers were in
      // flight against the retiring view. On an offline evaluator that is not
      // supposed to happen, and initial_in_flight is not derivable from
      // anything else. The quiet case -- the overwhelming majority -- is
      // already reported by the caller as `drain=<n>s` on its one-line switch
      // record, so at INFO it was one more line saying zero.
      if (initialInFlight > 0) {
        LOG(INFO) << "[SSD_COMMIT] tbe=" << get_unique_id()
                  << " drain_complete snap=" << retiring_snapshot_.handle
                  << " initial_in_flight=" << initialInFlight
                  << " waited_us=" << drainUs;
      } else {
        VLOG(2) << "[SSD_COMMIT] tbe=" << get_unique_id()
                << " drain_complete snap=" << retiring_snapshot_.handle
                << " initial_in_flight=0 waited_us=" << drainUs;
      }
      retiring_snapshot_ = SnapshotReadGeneration{};
    }
    // VLOG(2): the caller reports the installed view as `to=` on its one-line
    // switch record, sourced from has_active_snapshot(), so this was the same
    // fact one layer down. `from=` survives here and is also on the caller's
    // `pinned` line, which is where the snapshot being retired was named.
    VLOG(2) << "[SSD_COMMIT] tbe=" << get_unique_id()
            << " active_snapshot_switched from=" << previous
            << " to=" << snapshot_handle;
  }

  void clear_active_snapshot() {
    set_active_snapshot(nullptr);
  }

  bool has_active_snapshot() const {
    return has_active_snapshot_.load(std::memory_order_acquire);
  }

  /// While reads are served from a snapshot, everything L2 holds is at most
  /// as new as that snapshot, and the live DB may already be ahead of it
  /// because a checkpoint load is streaming into it. Writing an L2 eviction
  /// down in that state would overwrite a newly loaded row with a stale one,
  /// so suppress the write-back until the read path goes back to the live DB.
  ///
  /// The background fill thread reads this when it processes a queued fill,
  /// not when the fill was queued. Going back to the live DB right after a
  /// load therefore lets a fill queued against the old snapshot write a stale
  /// row down; after a load, install a post-load snapshot instead.
  bool l2_eviction_write_back_enabled() const override {
    return !has_active_snapshot();
  }

  /// Reads currently registered against the active snapshot. 0 when no
  /// snapshot is installed. For tests and diagnostics; inherently racy under
  /// concurrent lookups.
  int64_t get_active_snapshot_read_count() const {
    std::scoped_lock lock(active_snapshot_mutex_);
    return active_snapshot_.in_flight;
  }
  ///@}

  std::string create_publish_checkpoint();
  void delete_publish_checkpoint(const std::string& uuid);

  std::string create_checkpoint(int64_t global_step) {
    const auto num_ckpts = checkpoints_.size();
    if (num_ckpts > 0) {
      std::cerr << "WARNING: rocksdb create_checkpoint found " << num_ckpts
                << " other checkpoints_" << std::endl;
    }

    // If the global step already has a checkpoint handler registered, at the
    // time create_checkpoint is call, we assume the prev ckpt hanlder has
    // fullfilled its job already, thus it is ok to replace it with the new rdb
    // checkpoint for next use cases within the same global step
    if (global_step_to_ckpt_uuid_.contains(global_step)) {
      LOG(WARNING)
          << "multiple rdb checkpoint in one global step are being created, "
             "removing the prev rdb ckpt, please make sure it has fullfilled "
             "its use case, e.g. checkpoint and publish";
    }

    // remove old checkoint handler as they are likely not needed anymore
    // this can not be done the same way as rdb snapshot, because we only
    // create 1 rdb checkpoint per use cases(ckpt/publish), however publish
    // calls state_dict multiple times, most of them to just get the fqn, they
    // throw away pmt immediately if such state_dict is called at the beginning,
    // it will destroy the checkpoint handler and when the real use case needs
    // rdb ckpt, it is removed already
    if (global_step - 10000 > 0) {
      std::vector<std::string> ckpt_uuids_to_purge;
      for (const auto& [glb_step, ckpt_uuid] : global_step_to_ckpt_uuid_) {
        if (glb_step < global_step - 10000) {
          ckpt_uuids_to_purge.push_back(ckpt_uuid);
        }
      }
      for (auto& ckpt_uuid : ckpt_uuids_to_purge) {
        release_checkpoint(ckpt_uuid);
      }
    }

    auto ckpt_uuid = facebook::strings::generateUUID();

    LOG(INFO) << "creating new rocksdb checkpoint, uuid:" << ckpt_uuid;
    auto handle = std::make_unique<CheckpointHandle>(
        this, tbe_uuid_, ckpt_uuid, path_, use_default_ssd_path_);
    checkpoints_[ckpt_uuid] = std::move(handle);
    global_step_to_ckpt_uuid_[global_step] = ckpt_uuid;
    return ckpt_uuid;
  }

  std::optional<std::string> get_active_checkpoint_uuid(int64_t global_step) {
    if (global_step_to_ckpt_uuid_.contains(global_step)) {
      return global_step_to_ckpt_uuid_[global_step];
    }
    return std::nullopt;
  }

  std::vector<std::string> get_checkpoints(const std::string& ckpt_uuid) const {
    std::vector<std::string> ret;
    CHECK(checkpoints_.contains(ckpt_uuid))
        << "Checkpoint missing, it should exist when it is queried for";
    return checkpoints_.at(ckpt_uuid)->get_shard_checkpoints();
  }

  std::string get_tbe_uuid() const {
    return tbe_uuid_;
  }

  void release_checkpoint(const std::string& ckpt_uuid) {
    CHECK_EQ(is_valid_checkpoint(ckpt_uuid), true);
    LOG(INFO) << "Rdb checkpoint " << ckpt_uuid
              << " is released in memory, dir should still exist, "
                 "dir deletion is controlled on the ReadOnlyEmbeddingKVDB";
    checkpoints_.erase(ckpt_uuid);
    // sweep through global_step_to_ckpt_uuid_, it should be small
    int64_t glb_step_to_purge = -1;
    for (const auto& [global_step, uuid] : global_step_to_ckpt_uuid_) {
      if (ckpt_uuid == uuid) {
        glb_step_to_purge = global_step;
        break;
      }
    }
    CHECK_NE(glb_step_to_purge, -1) << "There must be a rdb ckpt uuid to purge";
    global_step_to_ckpt_uuid_.erase(glb_step_to_purge);
  }

  void release_snapshot(const SnapshotHandle* snapshot_handle) {
    TORCH_CHECK(
        is_valid_snapshot(snapshot_handle),
        "release_snapshot called with a handle that is not registered with "
        "this db");
    bool was_active = false;
    if (has_active_snapshot_.load(std::memory_order_acquire)) {
      std::scoped_lock lock(active_snapshot_mutex_);
      was_active = active_snapshot_.handle == snapshot_handle;
    }
    if (was_active) {
      // Erasing the handle here would destroy it, and readers registered
      // against it are still holding its raw rocksdb snapshots. Revert the
      // read path to the live DB and drain them first. This also stops the
      // read path serving from a view the caller believes is gone.
      LOG(WARNING)
          << "[SSD_SNAPSHOT] tbe=" << get_unique_id()
          << " snap=" << snapshot_handle
          << " is being released while still installed as the active read "
             "snapshot; reverting the read path to the live DB and draining";
      // Releasing the active snapshot drives a switch, so this call is
      // subject to the same serialisation rule as set_active_snapshot: it
      // must run on the thread driving switches. Interleaving with a switch
      // from another thread throws from the check there rather than
      // corrupting a generation.
      set_active_snapshot(nullptr);
    }
    // Pre-existing line, restored unchanged, for the same reason as the
    // warning in create_snapshot: every job that takes a checkpoint prints
    // this today, and dropping it is a fleet-wide behaviour change that has
    // nothing to do with the read-view switch.
    LOG(INFO) << "Snapshot " << snapshot_handle << " released";
    decltype(snapshots_)::node_type released;
    size_t remaining = 0;
    {
      std::scoped_lock lock(snapshot_registry_mutex_);
      released = snapshots_.extract(snapshot_handle);
      TORCH_CHECK(!released.empty(), "Snapshot was already released");
      remaining = snapshots_.size();
    }
    // Destroy the RocksDB handles outside the registry lock.
    // VLOG(2), additive. Carries the tbe id and the resulting count, which
    // the line above does not, so one table's snapshot ledger can be followed
    // when someone turns this on.
    VLOG(2) << "[SSD_SNAPSHOT] tbe=" << get_unique_id()
            << " released snap=" << snapshot_handle << " snaps=" << remaining;
  }

  /// get existing ids from rocksdb in a given range at a given rocksdb
  /// snapshot
  /// @param start_id the inclusive start stored_id of the range
  /// @param end_id the exclusive end stored_id of the range
  /// @param id_offset to translate the rocksdb stored id(linearized id) to
  /// original id(unlinearized id)
  /// @return unlinearized ids in random order
  at::Tensor get_keys_in_range_by_snapshot(
      int64_t start_id,
      int64_t end_id,
      int64_t id_offset,
      const SnapshotHandle* snapshot_handle) {
    std::vector<folly::Future<folly::Unit>> futures;

    const auto start_key = rocksdb::Slice(
        reinterpret_cast<const char*>(&start_id), sizeof(int64_t));
    // [db shard -> [original_ids]]
    std::vector<std::vector<int64_t>> keys_in_db_shards(dbs_.size());
    for (auto& keys : keys_in_db_shards) {
      keys.reserve(1 * 1024 * 1024); // reserve 1M items space
    }

    // parallel loop through all db shards by iterating from start id to end id
    for (int shard = 0; std::cmp_less(shard, dbs_.size()); ++shard) {
      // Get a snapshot for the shard
      snapshot_ptr_t snapshot = snapshot_handle == nullptr
          ? nullptr
          : snapshot_handle->get_snapshot_for_shard(shard);
      auto local_ro = ro_;
      local_ro.snapshot = snapshot;
      auto f =
          folly::via(executor_.get())
              .thenValue([&, local_ro, shard](folly::Unit) {
                auto* dcf = dbs_[shard]->DefaultColumnFamily();

                auto iterator_ro = local_ro;
                iterator_ro.total_order_seek = true; // disable prefix filter
                auto it = dbs_[shard]->NewIterator(iterator_ro, dcf);
                it->Seek(start_key);
                while (true) {
                  CHECK(it->status().ok());
                  if (!it->Valid()) {
                    CHECK(it->status().ok());
                    // the iterator reaches the end of the data
                    break;
                  }
                  int64_t stored_value =
                      *reinterpret_cast<const int64_t*>(it->key().data());
                  if (stored_value >= end_id) {
                    // go beyond the end of the range
                    break;
                  }
                  keys_in_db_shards[shard].push_back(stored_value - id_offset);
                  it->Next();
                }

                delete it;
              });
      futures.emplace_back(std::move(f));
    }
    folly::collect(futures).wait();
    int64_t total_num = 0;

    // calc total num for tensor allocation and count_in_ranges
    for (const auto& keys : keys_in_db_shards) {
      total_num += keys.size();
    }

    at::Tensor returned_keys = at::empty(
        {total_num, 1}, at::TensorOptions().device(at::kCPU).dtype(at::kLong));
    auto key_ptr = returned_keys.data_ptr<int64_t>();
    int64_t offset = 0;
    for (const auto& keys : keys_in_db_shards) {
      std::ranges::copy(keys, &key_ptr[offset]);
      offset += keys.size();
    }
    return returned_keys;
  }

  at::Tensor get_kv_zch_eviction_metadata_by_snapshot(
      const at::Tensor& indices,
      const at::Tensor& count,
      const SnapshotHandle* snapshot_handle) override {
    return get_kv_zch_eviction_metadata_and_found_mask_by_snapshot(
               indices, count, snapshot_handle)
        .first;
  }

  std::pair<at::Tensor, at::Tensor>
  get_kv_zch_eviction_metadata_and_found_mask_by_snapshot(
      const at::Tensor& indices,
      const at::Tensor& count,
      const SnapshotHandle* snapshot_handle) override {
    if (!enable_metadata_cf_) {
      // no op for the case when metadata cf is not enable, i.e. non DRAM_SSD
      // ZCH
      return {
          at::zeros_like(indices, at::kLong),
          at::zeros_like(indices, at::kBool)};
    }
    auto count_ = count.scalar_type() == at::ScalarType::Long
        ? *(count.data_ptr<int64_t>())
        : *(count.data_ptr<int32_t>());
    auto normalized_indices = indices.to(at::kLong).contiguous();
    auto numel = normalized_indices.size(0);
    auto metadata = at::zeros({numel}, at::kLong);
    auto found = at::zeros({numel}, at::kBool);
    if (count_ <= 0 || metadata_dim_ <= 0) {
      LOG(INFO) << "get_kv_zch_eviction_metadata_by_snapshot: early return,"
                << " count=" << count_ << ", metadata_dim_=" << metadata_dim_
                << ", max_D_=" << max_D_;
      return {metadata, found};
    }
    auto* idx_ptr = normalized_indices.data_ptr<int64_t>();
    auto* md_ptr = metadata.mutable_data_ptr<int64_t>();
    auto* found_ptr = found.mutable_data_ptr<bool>();

    std::vector<folly::Future<folly::Unit>> futures;
    for (int shard = 0; std::cmp_less(shard, dbs_.size()); ++shard) {
      snapshot_ptr_t snapshot = snapshot_handle == nullptr
          ? nullptr
          : snapshot_handle->get_snapshot_for_shard(shard);
      auto local_ro = ro_;
      local_ro.snapshot = snapshot;
      auto f = folly::via(executor_.get()).thenValue([=, this](folly::Unit) {
        std::vector<rocksdb::Slice> keys;
        std::vector<int32_t> key_pos;
        for (int64_t i = 0; i < count_; ++i) {
          if (idx_ptr[i] < 0) {
            continue;
          }
          if (kv_db_utils::hash_shard(idx_ptr[i], dbs_.size()) !=
              static_cast<size_t>(shard)) {
            continue;
          }
          key_pos.push_back(i);
        }
        if (key_pos.empty()) {
          return;
        }
        std::ranges::sort(key_pos, [&](int32_t lhs, int32_t rhs) {
          return idx_ptr[lhs] < idx_ptr[rhs];
        });
        keys.reserve(key_pos.size());
        for (const auto& i : key_pos) {
          keys.emplace_back(
              reinterpret_cast<const char*>(&idx_ptr[i]), sizeof(int64_t));
        }
        std::vector<rocksdb::ColumnFamilyHandle*> cfs(
            keys.size(), metadata_cf_handles_[shard]);
        std::vector<rocksdb::PinnableSlice> values(keys.size());
        std::vector<rocksdb::Status> statuses(keys.size());
        dbs_[shard]->MultiGet(
            local_ro,
            keys.size(),
            cfs.data(),
            keys.data(),
            values.data(),
            statuses.data(),
            /*sorted_input=*/true);
        int64_t metadata_read_found = 0;
        int64_t metadata_read_missing = 0;
        for (size_t j = 0; j < keys.size(); ++j) {
          if (statuses[j].IsNotFound()) {
            ++metadata_read_missing;
            continue;
          }
          TORCH_CHECK(
              statuses[j].ok(),
              "Failed to read eviction metadata for key ",
              idx_ptr[key_pos[j]],
              ": ",
              statuses[j].ToString());
          if (values[j].size() < 2 * sizeof(int64_t)) {
            ++metadata_read_missing;
            continue;
          }
          memcpy(
              &md_ptr[key_pos[j]],
              values[j].data() + sizeof(int64_t),
              sizeof(int64_t));
          found_ptr[key_pos[j]] = true;
          ++metadata_read_found;
        }
        LOG(INFO) << "Metadata CF read: shard=" << shard
                  << ", keys_queried=" << keys.size()
                  << ", found=" << metadata_read_found
                  << ", missing=" << metadata_read_missing;
      });
      futures.emplace_back(std::move(f));
    }
    auto results = folly::collectAll(futures).get();
    for (auto& result : results) {
      result.throwIfFailed();
    }
    return {metadata, found};
  }

  void get_range_from_snapshot(
      const at::Tensor& weights,
      const int64_t start,
      const int64_t length,
      const SnapshotHandle* snapshot_handle,
      int64_t width_offset = 0,
      std::optional<int64_t> width_length = std::nullopt) override {
    const auto seq_indices =
        at::arange(start, start + length, at::TensorOptions().dtype(at::kLong));
    const auto count = at::tensor({length}, at::ScalarType::Long);

    get_kv_db_async_impl</*use_iterator=*/true>(
        seq_indices,
        weights,
        count,
        snapshot_handle,
        width_offset,
        width_length)
        .wait();
  }

  void set_kv_to_storage(const at::Tensor& ids, const at::Tensor& weights) {
    const auto count = at::tensor({ids.size(0)}, at::ScalarType::Long);
    set_kv_db_async(ids, weights, count).wait();
  }

  int64_t get_metaheader_width_in_front() override {
    return metadata_dim_;
  }

  void get_kv_from_storage_by_snapshot(
      const at::Tensor& ids,
      const at::Tensor& weights,
      const SnapshotHandle* snapshot_handle,
      int64_t width_offset = 0,
      std::optional<int64_t> width_length = std::nullopt) override {
    const auto count = at::tensor({ids.size(0)}, at::ScalarType::Long);
    get_kv_db_async_impl</*use_iterator=*/false>(
        ids, weights, count, snapshot_handle, width_offset, width_length)
        .wait();
  }

  virtual rocksdb::Status set_rocksdb_option(
      int shard,
      const std::string& key,
      const std::string& value) {
    return dbs_[shard]->SetOptions({{key, value}});
  }

  bool is_auto_compaction_enabled() {
    return auto_compaction_enabled_;
  }

  void toggle_compaction(bool enable) {
    int max_retries = 10;
    std::vector<folly::Future<bool>> futures;
    for (int shard = 0; std::cmp_less(shard, dbs_.size()); ++shard) {
      auto f =
          folly::via(executor_.get()).thenValue([=, this](folly::Unit) -> bool {
            for (int attempt = 0; attempt < max_retries; ++attempt) {
              auto val = enable ? "false" : "true";
              auto s =
                  set_rocksdb_option(shard, "disable_auto_compactions", val);
              if (s.ok()) {
                return true;
              }
              LOG(WARNING) << "Failed to toggle compaction to " << enable
                           << " for shard " << shard << ", attempt=" << attempt
                           << ", max_retries=" << max_retries << std::endl;
              std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            return false;
          });
      futures.emplace_back(std::move(f));
    }
    auto results = folly::coro::blockingWait(folly::collectAll(futures));
    for (auto& result : results) {
      if (result.hasValue()) {
        CHECK(result.value())
            << "Failed to toggle compaction to " << enable << std::endl;
      } else {
        CHECK(false) << "Failed to toggle compaction to " << enable
                     << " with exception " << result.exception().what()
                     << std::endl;
      }
    }
    auto_compaction_enabled_ = enable;
  }

  int64_t get_max_D() override {
    return max_D_;
  }

  // collect mem usage on all db shards, checkout rocks_db_mem_properties
  std::vector<int64_t> get_mem_usage() {
    int num_mem_component = rocks_db_mem_properties.size();
    std::vector<int64_t> mem_usages(num_mem_component);
    for (auto& db : dbs_) {
      for (int i = 0; i < num_mem_component; i++) {
        std::string property = rocks_db_mem_properties[i];
        std::string val;
        db->GetProperty(property, &val);
        if (val != "") {
          if (i != 0) {
            mem_usages[i] += folly::to<int64_t>(val);
          } else {
            mem_usages[i] = folly::to<int64_t>(val);
          }
        }
      }
    }
    return mem_usages;
  }

  int64_t get_estimated_num_keys() override {
    int64_t total = 0;
    for (auto& db : dbs_) {
      std::string val;
      db->GetProperty("rocksdb.estimate-num-keys", &val);
      if (!val.empty()) {
        total += folly::to<int64_t>(val);
      }
    }
    return total;
  }

  int64_t get_total_rows_written() const override {
    return total_rows_written_.load(std::memory_order_relaxed);
  }

  std::vector<double> get_rocksdb_io_duration(
      const int64_t step,
      const int64_t interval) {
    std::vector<double> ret;
    ret.reserve(5);
    if (step > 0 && step % interval == 0) {
      int64_t reset_val = 0;
      auto read_dur = read_total_duration_.exchange(reset_val);

      auto fwd_rocksdb_read_dur = fwd_rocksdb_read_dur_.exchange(reset_val);
      auto fwd_l1_eviction_dur = fwd_l1_eviction_dur_.exchange(reset_val);
      auto bwd_l1_cnflct_miss_write_back_dur =
          bwd_l1_cnflct_miss_write_back_dur_.exchange(reset_val);
      auto flush_write_dur = flush_write_dur_.exchange(reset_val);

      ret.push_back(double(read_dur) / interval);
      ret.push_back(double(fwd_rocksdb_read_dur) / interval);
      ret.push_back(double(fwd_l1_eviction_dur) / interval);
      ret.push_back(double(bwd_l1_cnflct_miss_write_back_dur) / interval);
      ret.push_back(double(flush_write_dur) / interval);
    }
    return ret;
  }

  void compact() override {
    for (auto& db : dbs_) {
      db->CompactRange(rocksdb::CompactRangeOptions(), nullptr, nullptr);
    }
  }

  void flush() {
    kv_db::EmbeddingKVDB::flush();
    for (auto& db : dbs_) {
      db->Flush(rocksdb::FlushOptions());
    }
  }

  int64_t num_shards() const {
    return dbs_.size();
  }

  int64_t num_threads() const {
    return num_threads_;
  }

 private:
  void flush_or_compact(const int64_t timestep) override {
    // Only do manual Flush/Compactions if enabled
    if (memtable_flush_period_ > 0) {
      {
        RECORD_USER_SCOPE("FlushCompactIfNecessary");
        if (!done_staggered_flushes_) {
          flush_if_necessary(timestep);
        } else {
          compact_if_necessary(timestep);
        }
      }
    }
  }

  void flush_if_necessary(const int64_t timestep) {
    for (size_t i = 0; i < dbs_.size(); i++) {
      if (shard_flush_compaction_deadlines_[i] == timestep) {
        rocksdb::FlushOptions fo;
        fo.wait = false;
        fo.allow_write_stall = false;
        dbs_[i]->Flush(fo);
        if (i == dbs_.size() - 1) {
          done_staggered_flushes_ = true;
          int64_t period_per_shard = compaction_period_ / dbs_.size();
          int64_t offset = memtable_flush_offset_ + compaction_period_;
          for (size_t j = 0; j < dbs_.size(); j++) {
            shard_flush_compaction_deadlines_[j] =
                offset + (j * period_per_shard);
          }
        }
      }
    }
  }

  void compact_if_necessary(const int64_t timestep) {
    for (size_t i = 0; i < dbs_.size(); i++) {
      if (shard_flush_compaction_deadlines_[i] == timestep) {
        rocksdb::ColumnFamilyMetaData meta;
        dbs_[i]->GetColumnFamilyMetaData(&meta);
        int32_t num_level0 = meta.levels[0].files.size();
        if (num_level0 >= l0_files_per_compact_) {
          dbs_[i]->CompactRange(
              rocksdb::CompactRangeOptions(), nullptr, nullptr);
        }
        shard_flush_compaction_deadlines_[i] += compaction_period_;
      }
    }
  }

  int64_t get_dim_from_index_slice(const rocksdb::Slice& index_slice) const {
    if (sub_table_dims_.empty()) {
      return max_D_;
    }
    auto index = *reinterpret_cast<const int64_t*>(index_slice.data());
    for (size_t i = 0; i < sub_table_hash_cumsum_.size(); i++) {
      if (index < sub_table_hash_cumsum_[i]) {
        return sub_table_dims_[i];
      }
    }
    CHECK(false) << "index " << index << " doesn't belong to any feature";
    return max_D_;
  }

  int64_t get_width_for_weights(
      const rocksdb::Slice& index_slice,
      int64_t width_offset,
      int64_t row_width) const {
    // when init an untouch embedding, we only want to init the weights part
    // and set the optimizer part to 0. This function helps us to get the dim
    // for each sub table, calculate the max bytes we should copy to the passed
    // in weights_data_ptr before optimizer section
    auto feature_dim = get_dim_from_index_slice(index_slice);
    CHECK_GT(feature_dim, width_offset);
    auto feature_width = feature_dim - width_offset;
    return std::min(feature_width, row_width);
  }

  int64_t get_payload_start_offset() const {
    return metadata_dim_ > 0 ? metadata_dim_ : 0;
  }

  template <typename VALUE_T>
  void copy_logical_row_slice(
      const rocksdb::PinnableSlice& value,
      int64_t logical_start,
      VALUE_T* row_data_ptr,
      int64_t width_offset,
      int64_t row_width) {
    auto value_width = static_cast<int64_t>(value.size() / sizeof(VALUE_T));
    auto logical_end = logical_start + value_width;
    auto request_end = width_offset + row_width;
    auto overlap_start = std::max(width_offset, logical_start);
    auto overlap_end = std::min(request_end, logical_end);
    if (overlap_start >= overlap_end) {
      return;
    }
    auto overlap_width = overlap_end - overlap_start;
    auto value_offset = overlap_start - logical_start;
    auto row_offset = overlap_start - width_offset;
    std::memcpy(
        row_data_ptr + row_offset,
        reinterpret_cast<const VALUE_T*>(value.data()) + value_offset,
        overlap_width * sizeof(VALUE_T));
  }

  template <typename VALUE_T>
  void ssd_get_weights_with_metadata_multi_get(
      const std::vector<rocksdb::Slice>& keys,
      const std::vector<int32_t>& key_indices,
      VALUE_T* weights_data_ptr,
      int shard_id,
      rocksdb::ReadOptions local_ro,
      VALUE_T* row_storage_data_ptr,
      int64_t width_offset,
      int64_t row_width) {
    CHECK(metadata_cf_handles_[shard_id] != nullptr)
        << "Metadata CF handle is null for shard: " + std::to_string(shard_id);

    if (metadata_dim_ <= 0) {
      return;
    }

    FOLLY_DECLARE_REUSED(payload_values, std::vector<rocksdb::PinnableSlice>);
    FOLLY_DECLARE_REUSED(payload_statuses, std::vector<rocksdb::Status>);
    payload_values.resize(keys.size());
    payload_statuses.resize(keys.size());
    auto* dcf = dbs_[shard_id]->DefaultColumnFamily();
    std::vector<rocksdb::ColumnFamilyHandle*> payload_cfs(keys.size(), dcf);
    dbs_[shard_id]->MultiGet(
        local_ro,
        keys.size(),
        payload_cfs.data(),
        keys.data(),
        payload_values.data(),
        payload_statuses.data(),
        /*sorted_input=*/true);

    FOLLY_DECLARE_REUSED(metadata_values, std::vector<rocksdb::PinnableSlice>);
    FOLLY_DECLARE_REUSED(metadata_statuses, std::vector<rocksdb::Status>);

    metadata_values.resize(keys.size());
    metadata_statuses.resize(keys.size());
    std::vector<rocksdb::ColumnFamilyHandle*> metadata_cfs(
        keys.size(), metadata_cf_handles_[shard_id]);
    dbs_[shard_id]->MultiGet(
        local_ro,
        keys.size(),
        metadata_cfs.data(),
        keys.data(),
        metadata_values.data(),
        metadata_statuses.data(),
        /*sorted_input=*/true);

    for (size_t j = 0; j < keys.size(); ++j) {
      auto row_index = key_indices[j];
      auto* row_ptr = &(weights_data_ptr[row_index * row_width]);
      std::memset(row_ptr, 0, row_width * sizeof(VALUE_T));

      const auto& payload_status = payload_statuses[j];
      if (payload_status.ok()) {
        copy_logical_row_slice<VALUE_T>(
            payload_values[j],
            get_payload_start_offset(),
            row_ptr,
            width_offset,
            row_width);
      } else {
        CHECK(payload_status.IsNotFound());
        fill_from_row_storage(
            shard_id,
            reinterpret_cast<unsigned char*>(weights_data_ptr),
            row_index,
            reinterpret_cast<unsigned char*>(row_storage_data_ptr),
            width_offset,
            row_width,
            row_width);
        continue;
      }

      if (metadata_statuses[j].ok()) {
        copy_logical_row_slice<VALUE_T>(
            metadata_values[j], 0, row_ptr, width_offset, row_width);
      } else if (payload_status.ok()) {
        LOG_IF(
            WARNING,
            !metadata_statuses[j].ok() && !metadata_statuses[j].IsNotFound())
            << "metadata status: " << metadata_statuses[j].ToString()
            << " ; payload status: " << payload_status.ToString();
      }
    }
  }

  void fill_from_row_storage(
      int shard_id,
      unsigned char* weights_data_ptr,
      int64_t weights_row_index,
      unsigned char* row_storage_data_ptr,
      int64_t width_offset,
      int64_t row_width,
      int64_t copied_width) {
    CHECK_GE(row_width, copied_width);
    CHECK_GE(max_D_, row_width);
    int64_t row_bytes = row_width * elem_size_;

    if (disable_random_init_) {
      // Skip data copy and leave values empty (zero-initialized)
      std::memset(
          &(weights_data_ptr[weights_row_index * row_bytes]), 0, row_bytes);
      return;
    }

    int64_t storage_row_bytes = elem_size_ * max_D_;
    auto copied_bytes = elem_size_ * copied_width;
    int64_t start_offset_bytes = elem_size_ * width_offset;
    int64_t row_index;
    initializers_[shard_id]->producer_queue_.dequeue(row_index);
    // TODO: fill the opt state as zeros for init value?
    std::copy(
        &(row_storage_data_ptr
              [row_index * storage_row_bytes + start_offset_bytes]),
        &(row_storage_data_ptr
              [row_index * storage_row_bytes + start_offset_bytes +
               copied_bytes]),
        &(weights_data_ptr[weights_row_index * row_bytes]));
    if (row_bytes > copied_bytes) {
      std::memset(
          &(weights_data_ptr[weights_row_index * row_bytes + copied_bytes]),
          0,
          row_bytes - copied_bytes);
    }
    initializers_[shard_id]->consumer_queue_.enqueue(row_index);
  }

  // use this iterator approach only when the keys in indices are contiguous
  // and matches the key order as defined by the comparator. i.e. the values
  // returned by the itertor are not thrown away. in other cases using an
  // iterator doesn't provide performance benefits.
  template <typename VALUE_T>
  void ssd_get_weights_iterator(
      const std::vector<rocksdb::Slice>& keys,
      const std::vector<int32_t>& key_indices,
      VALUE_T* weights_data_ptr,
      std::vector<rocksdb::ColumnFamilyHandle*>& cfs,
      int shard_id,
      rocksdb::ReadOptions local_ro,
      VALUE_T* row_storage_data_ptr,
      int64_t width_offset,
      int64_t row_width) {
    auto iterator_ro = local_ro;
    iterator_ro.total_order_seek = true; // disable prefix filter
    auto it = dbs_[shard_id]->NewIterator(iterator_ro, cfs[0]);

    it->Seek(keys[0]);
    for (size_t j = 0; j < keys.size(); ++j) {
      int64_t i = key_indices[j];
      if (!it->Valid()) {
        CHECK(it->status().ok());

        auto weight_width =
            get_width_for_weights(keys[j], width_offset, row_width);
        // the iterator reaches the end of the data,
        // generate a new row on the fly
        fill_from_row_storage(
            shard_id,
            reinterpret_cast<unsigned char*>(weights_data_ptr),
            i,
            reinterpret_cast<unsigned char*>(row_storage_data_ptr),
            width_offset,
            row_width,
            weight_width);
        continue;
      }

      const rocksdb::Slice& expected_key = keys[j];
      if (it->key().compare(expected_key) != 0) {
        auto weight_width =
            get_width_for_weights(keys[j], width_offset, row_width);
        // the row being looked up doesn't exist in
        // RocksDB, generate a new row on the fly
        fill_from_row_storage(
            shard_id,
            reinterpret_cast<unsigned char*>(weights_data_ptr),
            i,
            reinterpret_cast<unsigned char*>(row_storage_data_ptr),
            width_offset,
            row_width,
            weight_width);
      } else {
        const auto value = it->value();
        if constexpr (!std::is_same_v<VALUE_T, uint8_t>) {
          CHECK_EQ(value.size(), max_D_ * sizeof(VALUE_T));
        }
        std::copy(
            reinterpret_cast<const VALUE_T*>(value.data()) + width_offset,
            reinterpret_cast<const VALUE_T*>(value.data()) + width_offset +
                row_width,
            &(weights_data_ptr[i * row_width]));

        it->Next();
      }
    }

    delete it;
  }

  template <typename VALUE_T>
  void ssd_get_weights_multi_get(
      const std::vector<rocksdb::Slice>& keys,
      const std::vector<int32_t>& key_indices,
      VALUE_T* weights_data_ptr,
      std::vector<rocksdb::ColumnFamilyHandle*>& cfs,
      int shard_id,
      rocksdb::ReadOptions local_ro,
      VALUE_T* row_storage_data_ptr,
      int64_t width_offset,
      int64_t row_width) {
    FOLLY_DECLARE_REUSED(values, std::vector<rocksdb::PinnableSlice>);
    FOLLY_DECLARE_REUSED(statuses, std::vector<rocksdb::Status>);
    values.resize(keys.size());
    statuses.resize(keys.size());
    dbs_[shard_id]->MultiGet(
        local_ro,
        keys.size(),
        cfs.data(),
        keys.data(),
        values.data(),
        statuses.data(),
        /*sorted_input=*/true);
    for (size_t j = 0; j < keys.size(); ++j) {
      const auto& s = statuses[j];
      int64_t i = key_indices[j];
      const auto& value = values[j];
      if (s.ok()) {
        if constexpr (!std::is_same_v<VALUE_T, uint8_t>) {
          CHECK_EQ(value.size(), max_D_ * sizeof(VALUE_T));
        }
        std::copy(
            reinterpret_cast<const VALUE_T*>(value.data()) + width_offset,
            reinterpret_cast<const VALUE_T*>(value.data()) + width_offset +
                row_width,
            &(weights_data_ptr[i * row_width]));
      } else {
        CHECK(s.IsNotFound());
        auto weight_width =
            get_width_for_weights(keys[j], width_offset, row_width);
        fill_from_row_storage(
            shard_id,
            reinterpret_cast<unsigned char*>(weights_data_ptr),
            i,
            reinterpret_cast<unsigned char*>(row_storage_data_ptr),
            width_offset,
            row_width,
            weight_width);
      }
    }
  }

  // use_iterator=true is only efficient when the key sequence being looked up
  // matches the key sequence matches the key sequence obtained through the
  // iterator. see the comment for ssd_get_weights_iterator.
  /// @param snapshot_handle the snapshot to read through, or null to read
  /// the live DB. The per-shard `rocksdb::Snapshot*` is resolved here and
  /// copied into the closure, as it always has been. That is safe because a
  /// snapshot is never released while a read against it is registered: the
  /// switch drains the retiring generation before the handle is freed.
  ///
  /// @param read_guard the registration that makes the above true, for reads
  /// on the embedding lookup path. Captured by every per-shard task, so the
  /// registration is dropped only once the last of those closures is
  /// destroyed. Null for reads that go to the live DB, and null for the
  /// checkpointing reads below, which block on .wait() and so cannot
  /// outlive the handle their caller owns.
  template <bool use_iterator>
  folly::SemiFuture<std::vector<folly::Unit>> get_kv_db_async_impl(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      const SnapshotHandle* snapshot_handle,
      int64_t width_offset = 0,
      std::optional<int64_t> width_length = std::nullopt,
      std::shared_ptr<SnapshotReadGuard> read_guard = nullptr) {
    RECORD_USER_SCOPE("EmbeddingRocksDB::get");
#ifdef FBGEMM_FBCODE
    auto start_ts = facebook::WallClockUtil::NowInUsecFast();
#endif
    std::vector<folly::Future<folly::Unit>> futures;
    auto count_ = count.scalar_type() == at::ScalarType::Long
        ? *(count.data_ptr<int64_t>())
        : *(count.data_ptr<int32_t>());

    auto D = weights.size(1);
    auto copy_width = width_length.value_or(D);
    if (!enable_metadata_cf_) {
      CHECK_LE(D, max_D_);
    } else {
      CHECK_LE(D, max_D_ + metadata_dim_);
    }
    CHECK_EQ(copy_width, D);

    for (int shard = 0; std::cmp_less(shard, dbs_.size()); ++shard) {
      // Get a snapshot for the shard
      snapshot_ptr_t snapshot = snapshot_handle == nullptr
          ? nullptr
          : snapshot_handle->get_snapshot_for_shard(shard);
      auto local_ro = ro_;
      local_ro.snapshot = snapshot;
      auto f =
          folly::via(executor_.get())
              .thenValue([=, this, &indices, &weights, guard = read_guard](
                             folly::Unit) {
                // `guard` holds this read's registration against the
                // snapshot that local_ro.snapshot points into. It is not
                // used, only held: a switch cannot release that snapshot
                // until every shard's copy of the guard is destroyed. Null,
                // and therefore free, when reading the live DB.
                (void)guard;
                FBGEMM_DISPATCH_FLOAT_HALF_AND_BYTE(
                    weights.scalar_type(), "ssd_get", [&] {
                      using value_t = scalar_t;
                      FBGEMM_DISPATCH_INTEGRAL_TYPES(
                          indices.scalar_type(), "ssd_get", [&] {
                            using index_t = scalar_t;
                            CHECK(indices.is_contiguous());
                            CHECK(weights.is_contiguous());
                            auto indices_data_ptr = indices.data_ptr<index_t>();
                            CHECK_EQ(indices.size(0), weights.size(0));
                            auto weights_data_ptr = weights.data_ptr<value_t>();
                            FOLLY_DECLARE_REUSED(
                                keys, std::vector<rocksdb::Slice>);
                            FOLLY_DECLARE_REUSED(
                                key_indices, std::vector<int32_t>);
                            FOLLY_DECLARE_REUSED(
                                cfs, std::vector<rocksdb::ColumnFamilyHandle*>);
                            FOLLY_DECLARE_REUSED(
                                values, std::vector<rocksdb::PinnableSlice>);
                            FOLLY_DECLARE_REUSED(
                                statuses, std::vector<rocksdb::Status>);
                            auto* dcf = dbs_[shard]->DefaultColumnFamily();
                            for (auto i = 0; i < count_; ++i) {
                              // "no-op"/empty evicted tensor
                              if (indices_data_ptr[i] == -1) {
                                continue;
                              }
                              if (kv_db_utils::hash_shard(
                                      indices_data_ptr[i], dbs_.size()) !=
                                  static_cast<size_t>(shard)) {
                                continue;
                              }
                              key_indices.push_back(i);
                            }

                            // bail if nothing to do
                            if (key_indices.empty()) {
                              return;
                            }

                            std::ranges::sort(
                                key_indices, [&](int32_t lhs, int32_t rhs) {
                                  auto lhs_key = indices_data_ptr[lhs];
                                  auto rhs_key = indices_data_ptr[rhs];
                                  return lhs_key < rhs_key;
                                });
                            for (const auto& i : key_indices) {
                              const auto key = rocksdb::Slice(
                                  reinterpret_cast<const char*>(
                                      &(indices_data_ptr[i])),
                                  sizeof(index_t));
                              keys.push_back(key);
                              cfs.push_back(dcf);
                            }
                            CHECK_EQ(key_indices.size(), keys.size());
                            CHECK_EQ(key_indices.size(), cfs.size());

                            value_t* row_storage_data_ptr = nullptr;
                            if (!disable_random_init_) {
                              const auto& init_storage =
                                  initializers_[shard]->row_storage_;
                              // Sanity check
                              TORCH_CHECK(
                                  init_storage.scalar_type() ==
                                      weights.scalar_type(),
                                  "init_storage (",
                                  toString(init_storage.scalar_type()),
                                  ") and weights scalar (",
                                  toString(weights.scalar_type()),
                                  ") types mismatch");
                              row_storage_data_ptr =
                                  init_storage.data_ptr<value_t>();
                            }
                            if (enable_metadata_cf_) {
                              ssd_get_weights_with_metadata_multi_get(
                                  keys,
                                  key_indices,
                                  weights_data_ptr,
                                  shard,
                                  local_ro,
                                  row_storage_data_ptr,
                                  width_offset,
                                  D);
                            } else if (use_iterator) {
                              ssd_get_weights_iterator(
                                  keys,
                                  key_indices,
                                  weights_data_ptr,
                                  cfs,
                                  shard,
                                  local_ro,
                                  row_storage_data_ptr,
                                  width_offset,
                                  D);
                            } else {
                              ssd_get_weights_multi_get(
                                  keys,
                                  key_indices,
                                  weights_data_ptr,
                                  cfs,
                                  shard,
                                  local_ro,
                                  row_storage_data_ptr,
                                  width_offset,
                                  D);
                            }
                          });
                    });
              });
      futures.emplace_back(std::move(f));
    }
#ifdef FBGEMM_FBCODE
    auto duration = facebook::WallClockUtil::NowInUsecFast() - start_ts;
    read_total_duration_ += duration;
#endif
    return folly::collect(futures);
  }

  friend class SnapshotHandle;
  friend class CheckpointHandle;

  std::vector<std::unique_ptr<rocksdb::DB>> dbs_;
  std::vector<rocksdb::ColumnFamilyHandle*> metadata_cf_handles_;
  std::vector<std::unique_ptr<Initializer>> initializers_;
  std::unique_ptr<folly::CPUThreadPoolExecutor> executor_;
  rocksdb::ReadOptions ro_{};
  rocksdb::WriteOptions wo_{};
  std::shared_ptr<rocksdb::RateLimiter> rate_limiter_;
  rocksdb::ColumnFamilyOptions cf_options_;
  std::vector<int64_t> shard_flush_compaction_deadlines_;
  bool done_staggered_flushes_;
  int64_t memtable_flush_offset_;
  int64_t memtable_flush_period_;
  int64_t compaction_period_;
  int64_t l0_files_per_compact_;
  bool auto_compaction_enabled_{true};
  bool enable_metadata_cf_{false};

  // break down on rocksdb write duration for details checkout
  // RocksdbWriteMode
  std::atomic<int64_t> read_total_duration_{0};
  std::atomic<int64_t> fwd_rocksdb_read_dur_{0};
  std::atomic<int64_t> fwd_l1_eviction_dur_{0};
  std::atomic<int64_t> bwd_l1_cnflct_miss_write_back_dur_{0};
  std::atomic<int64_t> flush_write_dur_{0};
  std::atomic<int64_t> total_rows_written_{0}; // cumulative actual rows written

  // Owns registered handles. The active read view drains its registered
  // readers before a handle is removed.
  // Checkpoint uploads can release a snapshot while the trainer creates the
  // next one. This lock does not participate in active-view drain waits.
  mutable std::mutex snapshot_registry_mutex_;
  std::unordered_map<const SnapshotHandle*, std::unique_ptr<SnapshotHandle>>
      snapshots_;
  int64_t next_snapshot_id_{1};

  // A read snapshot plus the number of reads currently registered against
  // it. Reads only ever register against the active generation, so the
  // retiring one drains monotonically even under continuous lookup load.
  struct SnapshotReadGeneration {
    const SnapshotHandle* handle{nullptr};
    int64_t in_flight{0};
  };
  // Guards both generations. Only taken when a snapshot is actually
  // installed; the no-snapshot path short circuits on has_active_snapshot_.
  mutable std::mutex active_snapshot_mutex_;
  std::condition_variable snapshot_drained_cv_;
  // Read view used by get_kv_db_async(). Null handle means read the live DB.
  SnapshotReadGeneration active_snapshot_;
  // Generation a switch is waiting to drain. Null handle outside a switch.
  SnapshotReadGeneration retiring_snapshot_;
  // Mirrors "active_snapshot_.handle != nullptr" so the read path can rule
  // out a snapshot without taking active_snapshot_mutex_. Never written on
  // the training path, so the line stays shared in every core's cache.
  std::atomic<bool> has_active_snapshot_{false};
  // Whether any lookup has gone through acquire_read_snapshot(). Latched.
  // set_active_snapshot() refuses to leave the live DB once it is set, since
  // reads against the live DB are not registered and so cannot be drained.
  std::atomic<bool> lookup_has_run_{false};
  // Whether a read view was EVER installed on this store. Unlike
  // has_active_snapshot_ this is latched, because the question the destructor
  // asks is not "is one installed now" but "could a read registered against
  // one still be running". False for the entire life of any job that does not
  // use the read-view switch, which is what keeps the destructor's drain off
  // those jobs entirely.
  std::atomic<bool> read_snapshot_ever_installed_{false};
  int64_t max_D_;
  int64_t metadata_dim_{0};
  [[maybe_unused]] int64_t elem_size_;
  std::vector<int64_t> sub_table_dims_;
  std::vector<int64_t> sub_table_hash_cumsum_;
  std::string tbe_uuid_;
  std::string path_;
  std::vector<std::string> paths_;
  bool use_default_ssd_path_;

  // Only the publish owner may remove these directories. An unreadable entry
  // is retained if rollback or deletion could not remove all its roots.
  struct PublishCheckpoint {
    std::vector<std::filesystem::path> owned_roots;
    std::vector<std::string> shard_paths;
    std::shared_ptr<PublishCheckpointReaderGate> reader_gate;
    bool readable{false};
  };

  friend class KVTensorWrapper;
  std::vector<std::string> get_publish_checkpoint_paths(
      const std::string& uuid) const;
  static std::error_code remove_publish_checkpoint_roots(
      PublishCheckpoint& checkpoint);

  folly::Synchronized<folly::F14FastMap<std::string, PublishCheckpoint>>
      publish_checkpoints_;

  // rocksdb checkpoint is used to create an on disk database to support
  // cross process read-only access
  std::unordered_map<std::string, std::unique_ptr<CheckpointHandle>>
      checkpoints_;
  // this is used for KVTensor rdb checkpoint linking by global
  // step, reasons are shown below
  // 1. rdb checkpoint is created at most twice, for publish and checkpoint
  // separately, if they happen on the same train iteration. We can not create
  // rdb checkpoint freely because the lifecycle of rdb checkpoint is controlled
  // on the component side
  //
  // 2. publish tends to call state_dict() multiple times to get model FQNs, and
  // it is not recommended to modify state_dict signature, thus there is no way
  // for the TBE backend to tell which state_dict calls is for weight accessing.
  // state_dict() returns KVTensorWrapper to the trainer side, which will be
  // consumed by the downstream componenet, e.g. checkpoint and publish, we want
  // to link the rdb checkpoint with KVTensorWrapper
  //
  // 3. therefore we need to way to linked the created rdb checkpoint with
  // KVTensorWrapper, and potentially we could have multiple rdb
  // checkpoint from different iteration(this is less likely, especially if we
  // don't copy KVTensorWrapper to a separate python thread which extends the
  // rdb checkpoint handler lifetime). But just in case, we created a global
  // step -> rdb checkpoint mapping
  std::unordered_map<int64_t, std::string> global_step_to_ckpt_uuid_;
  int64_t num_threads_;
  std::vector<std::string> db_paths_;

  bool disable_random_init_;

  mutable std::mutex checkpoint_delete_mutex_;
  [[maybe_unused]] bool checkpoint_deleted_ = false;
}; // class EmbeddingRocksDB

/// @ingroup embedding-ssd
///
/// @brief An implementation of ReadOnlyEmbeddingKVDB for RocksDB
///
class ReadOnlyEmbeddingKVDB : public torch::jit::CustomClassHolder {
 public:
  explicit ReadOnlyEmbeddingKVDB(
      const std::vector<std::string>& rdb_shard_checkpoint_paths,
      const std::string& tbe_uuid,
      int64_t num_shards,
      int64_t num_threads,
      int64_t max_D,
      int64_t cache_size = 0,
      bool is_plain_kv = false)
      : publish_reader_leases_(
            acquire_publish_reader_leases(rdb_shard_checkpoint_paths)),
        max_D_(max_D),
        is_plain_kv_(is_plain_kv) {
    class Int64Comparator : public rocksdb::Comparator {
     public:
      const char* Name() const override {
        return "Int64Comparator";
      }

      int Compare(const rocksdb::Slice& a, const rocksdb::Slice& b)
          const override {
        int64_t key_a = *reinterpret_cast<const int64_t*>(a.data());
        int64_t key_b = *reinterpret_cast<const int64_t*>(b.data());
        if (key_a < key_b) {
          return -1;
        }
        if (key_a > key_b) {
          return 1;
        }
        return 0;
      }

      void FindShortestSeparator(std::string*, const rocksdb::Slice&)
          const override {}
      void FindShortSuccessor(std::string*) const override {}
    };

    // TODO: lots of tunables. NNI or something for this?
    rocksdb::Options options;
    options.comparator = new Int64Comparator();
    options.create_if_missing = true;

    // TODO: probably not very compressible.
    options.compression = rocksdb::kNoCompression;

    options.target_file_size_base = int64_t(2) * 1024 * 1024 * 1024;

    options.prefix_extractor.reset(
        rocksdb::NewFixedPrefixTransform(sizeof(int64_t)));
    options.avoid_unnecessary_blocking_io = true;

    options.use_direct_reads = true;

    options.statistics =
        std::make_shared<facebook::rocks::FB303Stats>("tbe_metrics");
    options.stats_dump_period_sec = 600;

    // no bloom filter on the last level, checkout https://fburl.com/ne99girf
    options.optimize_filters_for_hits = true;

    rocksdb::BlockBasedTableOptions table_options;

    if (cache_size > 0) {
      table_options.block_cache = rocksdb::NewLRUCache(cache_size);
      table_options.cache_index_and_filter_blocks = true;
    } else {
      table_options.no_block_cache = true;
    }

    table_options.index_type = rocksdb::BlockBasedTableOptions::kHashSearch;
    table_options.data_block_index_type =
        rocksdb::BlockBasedTableOptions::kDataBlockBinaryAndHash;
    table_options.data_block_hash_table_util_ratio = 0.75;
    table_options.checksum = rocksdb::ChecksumType::kNoChecksum;
    table_options.format_version = 5;
    table_options.read_amp_bytes_per_bit = 1;

    // 10 bits/key gives ~1% false positive rate, sufficient for point lookups.
    // 16 bits/key wastes ~37% more memory for marginal gain (0.01% FPR).
    table_options.filter_policy.reset(rocksdb::NewBloomFilterPolicy(10));
    options.table_factory.reset(
        rocksdb::NewBlockBasedTableFactory(table_options));
    options.max_background_jobs = num_threads;
    options.env->SetBackgroundThreads(
        std::max<int64_t>(num_threads, 4), rocksdb::Env::HIGH);
    options.env->SetBackgroundThreads(
        std::max<int64_t>(num_threads / 4, 1), rocksdb::Env::LOW);

    options.max_open_files = -1;

    auto serviceInfo = std::make_shared<facebook::fb_rocksdb::ServiceInfo>();
    serviceInfo->oncall = "pyper_training";
    serviceInfo->service_name = "ssd_offloading_rocksb";
    auto db_monitor_options = facebook::fb_rocksdb::DBMonitorOptions();
    db_monitor_options.fb303Prefix = "tbe_metrics";

    tbe_uuid_ = tbe_uuid;
    num_threads_ = num_threads;

    rdb_shard_checkpoint_paths_ = rdb_shard_checkpoint_paths;
    std::string all_shards_path = "";
    for (auto i = 0; i < num_shards; ++i) {
      rocksdb::DB* db = nullptr;
      all_shards_path += rdb_shard_checkpoint_paths[i] + ", ";
      LOG(INFO) << "paths: " << all_shards_path;
      const auto status = facebook::fb_rocksdb::openReadOnlyRocksDB(
          options,
          rdb_shard_checkpoint_paths[i],
          &db,
          serviceInfo,
          false,
          facebook::fb_rocksdb::getDefaultProfileOptions(),
          db_monitor_options);
      std::unique_ptr<rocksdb::DB> opened(db);
      check_checkpoint_open_status(rdb_shard_checkpoint_paths[i], status);
      dbs_.push_back(std::move(opened));
    }
    LOG(INFO) << "TBE uuid: " << tbe_uuid_
              << ", rocksdb shards paths: " << all_shards_path;

    executor_ = std::make_unique<folly::CPUThreadPoolExecutor>(num_shards);
    ro_.verify_checksums = false;
    ro_.async_io = true;
  }

  std::vector<std::string> get_rdb_shard_checkpoint_paths() {
    return rdb_shard_checkpoint_paths_;
  }

  std::string get_tbe_uuid() const {
    return tbe_uuid_;
  }

  int64_t num_threads() const {
    return num_threads_;
  }

  void get_range_from_rdb_checkpoint(
      const at::Tensor& weights,
      const int64_t start,
      const int64_t length,
      const int64_t width_offset) {
    // The reader ignores width_offset (both the zero-fill and the copy
    // path); fail loud rather than zeroing/copying the wrong region.
    TORCH_CHECK(
        width_offset == 0,
        "ReadOnlyEmbeddingKVDB does not support width_offset");
    const auto seq_indices =
        at::arange(start, start + length, at::TensorOptions().dtype(at::kLong));
    const auto count = at::tensor({length}, at::ScalarType::Long);

    // .get(), not .wait(): shard I/O errors must propagate to the caller.
    get_kv_db_async_impl</*use_iterator=*/true>(
        seq_indices, weights, count, width_offset)
        .get();
  }

  void delete_rocksdb_checkpoint_dir();

  int64_t get_max_D() {
    return max_D_;
  }

  int64_t num_shards() const {
    return dbs_.size();
  }

 private:
  friend struct ReadOnlyEmbeddingKVDBTestAccess;

  using IteratorWrapper = std::function<std::unique_ptr<rocksdb::Iterator>(
      size_t,
      std::unique_ptr<rocksdb::Iterator>)>;
  IteratorWrapper wrap_iterator_for_test_;
  std::vector<folly::Executor*> shard_executors_for_test_;

  folly::Executor* executor_for_shard(size_t shard) const {
    return shard_executors_for_test_.empty() ? executor_.get()
                                             : shard_executors_for_test_[shard];
  }

  // use this iterator approach only when the keys in indices are contiguous and
  // matches the key order as defined by the comparator. i.e. the values
  // returned by the itertor are not thrown away. in other cases using an
  // iterator doesn't provide performance benefits.

  inline int64_t get_key(const rocksdb::Slice& key_slice) {
    return *reinterpret_cast<const int64_t*>(key_slice.data());
  }

  // NOTE: this cold-fill loop is duplicated in
  // aiplatform/modelstore/transformation/ssd_table_batch_embeddings.h
  // (ReadOnlyEmbeddingKVDB); keep the two in sync — every fix here must
  // land there too.
  template <typename VALUE_T>
  void ssd_get_weights_iterator(
      const std::vector<rocksdb::Slice>& keys,
      const std::vector<int32_t>& key_indices,
      VALUE_T* weights_data_ptr,
      std::vector<rocksdb::ColumnFamilyHandle*>& cfs,
      int shard_id,
      rocksdb::ReadOptions local_ro,
      int /*weight_offset*/) {
    auto iterator_ro = local_ro;
    iterator_ro.total_order_seek = true; // disable prefix filter
    std::unique_ptr<rocksdb::Iterator> it(
        dbs_[shard_id]->NewIterator(iterator_ro, cfs[0]));
    if (wrap_iterator_for_test_) {
      it = wrap_iterator_for_test_(shard_id, std::move(it));
    }

    it->Seek(keys[0]);
    int64_t missing_keys = 0;
    int64_t first_missing_key = 0;
    bool has_missing_key = false;
    for (size_t j = 0; j < keys.size(); ++j) {
      int64_t i = key_indices[j];
      const rocksdb::Slice& expected_key = keys[j];
      if (!it->Valid() || it->key().compare(expected_key) != 0) {
        // The row was never written to RocksDB (cold row in a sparse
        // table). The live-DB iterator fills such rows from the random
        // initializer; the read-only checkpoint reader has no initializer
        // state, so emit zeros (same as disable_random_init_). Do not
        // advance the iterator: it already points at-or-past the next key.
        if (!it->Valid()) {
          // A non-ok status here is a real read error (e.g. a transient
          // checkpoint I/O failure), not a cold row: throw a typed error
          // through the enclosing folly future instead of aborting, so the
          // caller fails this read and can retry.
          TORCH_CHECK(
              it->status().ok(),
              "ReadOnlyEmbeddingKVDB iterator error: ",
              it->status().ToString());
        } else {
          // The DB holds a key the query never asked for: the checkpoint
          // was written with a different shard/hash layout than the reader
          // uses. Fail loud — zero-filling here would silently zero every
          // later row in this shard.
          TORCH_CHECK(
              get_key(it->key()) > get_key(expected_key),
              "ReadOnlyEmbeddingKVDB[",
              tbe_uuid_,
              "] shard ",
              shard_id,
              ": iterator key ",
              get_key(it->key()),
              " behind expected ",
              get_key(expected_key),
              " (shard/hash mismatch?)");
        }
        TORCH_CHECK(
            is_plain_kv_,
            "ReadOnlyEmbeddingKVDB[",
            tbe_uuid_,
            "] shard ",
            shard_id,
            ": missing key ",
            get_key(expected_key),
            "; zero-fill requires a plain-KV checkpoint view");
        if (!has_missing_key) {
          first_missing_key = get_key(expected_key);
          has_missing_key = true;
        }
        std::memset(
            &(weights_data_ptr[i * max_D_]), 0, max_D_ * sizeof(VALUE_T));
        ++missing_keys;
        continue;
      }

      const auto value = it->value();
      if constexpr (!std::is_same_v<VALUE_T, uint8_t>) {
        CHECK_EQ(value.size(), max_D_ * sizeof(VALUE_T));
      }
      std::copy(
          reinterpret_cast<const VALUE_T*>(value.data()),
          reinterpret_cast<const VALUE_T*>(value.data() + value.size()),
          &(weights_data_ptr[i * max_D_]));

      it->Next();
    }
    // A failed final Next() surfaces only here: no later iteration would
    // observe the invalid iterator.
    TORCH_CHECK(
        it->status().ok(),
        "ReadOnlyEmbeddingKVDB iterator error: ",
        it->status().ToString());
    if (missing_keys > 0) {
      // Sampled process-wide: LOG_EVERY_N keys off this call site (one
      // counter per VALUE_T instantiation), so heavy tables can starve
      // others' diagnostics.
      LOG_EVERY_N(WARNING, 100)
          << "ReadOnlyEmbeddingKVDB[" << tbe_uuid_ << "] filled "
          << missing_keys << " missing keys with zeros (cold rows), shard "
          << shard_id << ", first missing key " << first_missing_key;
    }
  }

  // use_iterator=true is only efficient when the key sequence being looked up
  // matches the key sequence matches the key sequence obtained through the
  // iterator. see the comment for ssd_get_weights_iterator.
  template <bool use_iterator>
  folly::SemiFuture<std::vector<folly::Unit>> get_kv_db_async_impl(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      const int64_t width_offset = 0) {
    RECORD_USER_SCOPE("ReadOnlyEmbeddingKVDB::get");
    std::vector<folly::Future<folly::Unit>> futures;
    auto count_ = count.scalar_type() == at::ScalarType::Long
        ? *(count.data_ptr<int64_t>())
        : *(count.data_ptr<int32_t>());

    for (int shard = 0; std::cmp_less(shard, dbs_.size()); ++shard) {
      // Get a snapshot for the shard
      auto local_ro = ro_;
      auto f =
          folly::via(executor_for_shard(shard))
              .thenValue([=, this, &indices, &weights](folly::Unit) {
                FBGEMM_DISPATCH_FLOAT_HALF_AND_BYTE(
                    weights.scalar_type(), "ssd_get", [&] {
                      using value_t = scalar_t;
                      FBGEMM_DISPATCH_INTEGRAL_TYPES(
                          indices.scalar_type(), "ssd_get", [&] {
                            using index_t = scalar_t;
                            CHECK(indices.is_contiguous());
                            CHECK(weights.is_contiguous());
                            auto indices_data_ptr = indices.data_ptr<index_t>();
                            auto D = weights.size(1);
                            CHECK_EQ(indices.size(0), weights.size(0));
                            CHECK_EQ(D, max_D_);
                            auto weights_data_ptr = weights.data_ptr<value_t>();
                            FOLLY_DECLARE_REUSED(
                                keys, std::vector<rocksdb::Slice>);
                            FOLLY_DECLARE_REUSED(
                                key_indices, std::vector<int32_t>);
                            FOLLY_DECLARE_REUSED(
                                cfs, std::vector<rocksdb::ColumnFamilyHandle*>);
                            FOLLY_DECLARE_REUSED(
                                values, std::vector<rocksdb::PinnableSlice>);
                            FOLLY_DECLARE_REUSED(
                                statuses, std::vector<rocksdb::Status>);
                            auto* dcf = dbs_[shard]->DefaultColumnFamily();
                            for (auto i = 0; i < count_; ++i) {
                              // "no-op"/empty evicted tensor
                              if (indices_data_ptr[i] == -1) {
                                continue;
                              }
                              if (kv_db_utils::hash_shard(
                                      indices_data_ptr[i], dbs_.size()) !=
                                  static_cast<size_t>(shard)) {
                                continue;
                              }
                              key_indices.push_back(i);
                            }

                            // bail if nothing to do
                            if (key_indices.empty()) {
                              return;
                            }

                            std::ranges::sort(
                                key_indices, [&](int32_t lhs, int32_t rhs) {
                                  auto lhs_key = indices_data_ptr[lhs];
                                  auto rhs_key = indices_data_ptr[rhs];
                                  return lhs_key < rhs_key;
                                });
                            for (const auto& i : key_indices) {
                              const auto key = rocksdb::Slice(
                                  reinterpret_cast<const char*>(
                                      &(indices_data_ptr[i])),
                                  sizeof(index_t));
                              keys.push_back(key);
                              cfs.push_back(dcf);
                            }
                            CHECK_EQ(key_indices.size(), keys.size());
                            CHECK_EQ(key_indices.size(), cfs.size());

                            CHECK(use_iterator) << "only support iterator";
                            ssd_get_weights_iterator(
                                keys,
                                key_indices,
                                weights_data_ptr,
                                cfs,
                                shard,
                                local_ro,
                                width_offset);
                          });
                    });
              });
      futures.emplace_back(std::move(f));
    }
    // collectAll, not collect: every shard must join before any exception
    // propagates, otherwise stragglers outlive the caller's indices/weights
    // storage (use-after-free). Rethrow-first once all are done.
    return folly::collectAll(futures).deferValue(
        [](const std::vector<folly::Try<folly::Unit>>& tries) {
          for (auto& t : tries) {
            t.throwUnlessValue();
          }
          return std::vector<folly::Unit>(tries.size());
        });
  }

  using PublishReaderLeases =
      std::vector<std::shared_ptr<const PublishCheckpointReaderGate>>;
  static PublishReaderLeases acquire_publish_reader_leases(
      const std::vector<std::string>& paths);
  static void check_checkpoint_open_status(
      const std::string& path,
      const rocksdb::Status& status);
  // Release leases only after the executor and all RocksDB readers close.
  PublishReaderLeases publish_reader_leases_;
  std::vector<std::unique_ptr<rocksdb::DB>> dbs_;
  std::unique_ptr<folly::CPUThreadPoolExecutor> executor_;
  rocksdb::ReadOptions ro_{};
  int64_t max_D_;
  const bool is_plain_kv_;
  int64_t num_threads_;
  [[maybe_unused]] int64_t elem_size_;
  std::string tbe_uuid_;
  std::vector<std::string> rdb_shard_checkpoint_paths_;

  mutable std::mutex checkpoint_delete_mutex_;
  [[maybe_unused]] bool checkpoint_deleted_ = false;
}; // class ReadOnlyEmbeddingKVDB

} // namespace ssd
