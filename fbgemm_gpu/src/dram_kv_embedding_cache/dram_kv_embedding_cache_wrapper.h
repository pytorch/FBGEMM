/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <ATen/ATen.h>
#include "../ssd_split_embeddings_cache/kv_tensor_wrapper.h"
#include "dram_kv_embedding_cache.h"

namespace ssd {
struct EmbeddingSnapshotHandleWrapper;
}

namespace kv_mem {

class DramKVEmbeddingCacheWrapper : public torch::jit::CustomClassHolder {
 public:
  DramKVEmbeddingCacheWrapper(
      int64_t max_D,
      double uniform_init_lower,
      double uniform_init_upper,
      std::optional<c10::intrusive_ptr<kv_mem::FeatureEvictConfig>>
          feature_evict_config,
      int64_t num_shards = 8,
      int64_t num_threads = 32,
      int64_t row_storage_bitwidth = 32,
      const std::optional<at::Tensor>& table_dims = std::nullopt,
      const std::optional<at::Tensor>& hash_size_cumsum = std::nullopt,
      bool backend_return_whole_row = false,
      bool enable_async_update = false,
      bool disable_random_init = false,
      bool enable_raw_embedding_streaming = false,
      int64_t res_store_shards = 0,
      int64_t res_server_port = 0,
      std::vector<std::string> table_names = {},
      std::vector<int64_t> table_offsets = {},
      std::vector<int64_t> table_sizes = {},
      std::optional<c10::intrusive_ptr<kv_mem::EnrichmentConfig>>
          enrichment_config = std::nullopt,
      std::optional<c10::intrusive_ptr<kv_mem::RowStorageConfig>>
          row_storage_config = std::nullopt) {
    if (row_storage_bitwidth == 16) {
      impl_ = std::make_shared<kv_mem::DramKVEmbeddingCache<at::Half>>(
          max_D,
          uniform_init_lower,
          uniform_init_upper,
          feature_evict_config,
          num_shards,
          num_threads,
          row_storage_bitwidth,
          backend_return_whole_row,
          enable_async_update,
          table_dims,
          hash_size_cumsum,
          true, // is_training
          disable_random_init,
          enable_raw_embedding_streaming,
          res_store_shards,
          res_server_port,
          std::move(table_names),
          std::move(table_offsets),
          std::move(table_sizes),
          enrichment_config,
          /*enable_ssd_backend=*/false,
          row_storage_config);
    } else if (row_storage_bitwidth == 32) {
      fp32_impl_ = std::make_shared<kv_mem::DramKVEmbeddingCache<float>>(
          max_D,
          uniform_init_lower,
          uniform_init_upper,
          feature_evict_config,
          num_shards,
          num_threads,
          row_storage_bitwidth,
          backend_return_whole_row,
          enable_async_update,
          table_dims,
          hash_size_cumsum,
          true, // is_training
          disable_random_init,
          enable_raw_embedding_streaming,
          res_store_shards,
          res_server_port,
          std::move(table_names),
          std::move(table_offsets),
          std::move(table_sizes),
          enrichment_config,
          /*enable_ssd_backend=*/false,
          row_storage_config);
      impl_ = fp32_impl_;
    } else {
      throw std::runtime_error("Failed to create recording device");
    }
  }

  void set_cuda(
      at::Tensor indices,
      at::Tensor weights,
      at::Tensor count,
      int64_t timestep,
      bool is_bwd) {
    return impl_->set_cuda(indices, weights, count, timestep, is_bwd);
  }

  void get_cuda(at::Tensor indices, at::Tensor weights, at::Tensor count) {
    impl_->get_cuda(indices, weights, count);
  }

  /// Rows whose found_mask entry is zero are invalid and intentionally left
  /// untouched. Consumers must gate access to weights with found_mask.
  void get_cuda_with_found_mask(
      at::Tensor indices,
      at::Tensor weights,
      at::Tensor count,
      at::Tensor found_mask) {
    impl_->get_cuda_with_found_mask(indices, weights, count, found_mask);
  }

  /// get_cuda_with_found_mask on CPU tensors, on the caller's thread. With
  /// scores, adds them to the rows found, as add_feature_scores_existing_only
  /// does, in the same pass.
  void get_with_found_mask(
      at::Tensor indices,
      at::Tensor weights,
      at::Tensor count,
      at::Tensor found_mask,
      std::optional<at::Tensor> scores = std::nullopt) {
    impl_->get_with_found_mask(indices, weights, count, found_mask, scores);
  }

  void set(at::Tensor indices, at::Tensor weights, at::Tensor count) {
    impl_->set(indices, weights, count);
  }

  /// Cold FP32 payload population. Caller must ensure no concurrent reader and
  /// no resident TBE/L1 state; this API owns only backing storage. Payload
  /// width includes the native optimizer tail, but excludes backend metadata
  /// headers. get() propagates failures and keeps input tensors alive until
  /// completion.
  void set_cpu_rows_checked(at::Tensor indices, at::Tensor weights) {
    check_cpu_payload_keys(indices);
    TORCH_CHECK(
        weights.device().is_cpu() && weights.scalar_type() == at::kFloat &&
            weights.dim() == 2 && weights.is_contiguous() &&
            weights.size(0) == indices.numel() &&
            weights.size(1) == impl_->get_max_D(),
        "checked DRAM CPU writes require complete contiguous FP32 payload rows");
    if (indices.numel() == 0) {
      return;
    }
    auto count = at::tensor(indices.numel(), at::kLong);
    impl_
        ->set_kv_db_async(
            indices, weights, count, kv_db::RocksdbWriteMode::STREAM)
        .get();
  }

  /// Checked authoritative payload readback; absent rows are finite zeros with
  /// mask=0. Requires a cold backend and an exclusive caller, with no resident
  /// TBE/L1 state. The normal backend read path pauses in-flight eviction and
  /// updates KVZCH read hit/miss counters; this is not a side-effect-free
  /// probe. Does not read or populate the TBE's resident L1 cache.
  std::tuple<at::Tensor, at::Tensor> get_cpu_rows_checked(at::Tensor indices) {
    check_cpu_payload_keys(indices);
    auto weights = at::zeros({indices.numel(), impl_->get_max_D()}, at::kFloat);
    auto found = at::zeros({indices.numel()}, at::kByte);
    if (indices.numel() > 0) {
      auto count = at::tensor(indices.numel(), at::kLong);
      fp32_impl_
          ->get_kv_db_async_with_found_mask(indices, weights, count, found)
          .get();
    }
    return {std::move(weights), std::move(found)};
  }

  void flush() {
    return impl_->flush();
  }

  void set_range_to_storage(
      const at::Tensor& weights,
      const int64_t start,
      const int64_t length) {
    return impl_->set_range_to_storage(weights, start, length);
  }

  at::Tensor get_keys_in_range_by_snapshot(
      int64_t start_id,
      int64_t end_id,
      int64_t id_offset,
      const std::optional<
          c10::intrusive_ptr<ssd::EmbeddingSnapshotHandleWrapper>>&
      /*snapshot_handle*/) {
    return impl_->get_keys_in_range_impl(start_id, end_id, id_offset);
  }

  at::Tensor get_kv_zch_eviction_metadata_by_snapshot(
      const at::Tensor& indices,
      const at::Tensor& count,
      const std::optional<
          c10::intrusive_ptr<ssd::EmbeddingSnapshotHandleWrapper>>&
      /*snapshot_handle*/) {
    return impl_->get_kv_zch_eviction_metadata_impl(indices, count);
  }

  void get(
      at::Tensor indices,
      at::Tensor weights,
      at::Tensor count,
      int64_t sleep_ms) {
    impl_->get(indices, weights, count, sleep_ms);
  }

  void wait_util_filling_work_done() {
    return impl_->wait_util_filling_work_done();
  }

  double get_l2_cache_hit_rate() {
    return impl_->get_l2_cache_hit_rate();
  }

  at::Tensor get_keys_in_range(int64_t start, int64_t end) {
    return impl_->get_keys_in_range_impl(start, end, std::nullopt);
  }

  size_t get_map_used_memsize_in_bytes() const {
    return impl_->get_map_used_memsize_in_bytes();
  }

  std::vector<double> get_dram_kv_perf(
      const int64_t step,
      const int64_t interval) {
    return impl_->get_dram_kv_perf(step, interval);
  }

  void get_feature_evict_metric(
      at::Tensor evicted_counts,
      at::Tensor processed_counts,
      at::Tensor eviction_threshold_with_dry_run,
      at::Tensor full_duration_ms,
      at::Tensor exec_duration_ms) {
    auto metrics = impl_->get_feature_evict_metric();
    if (metrics.has_value()) {
      evicted_counts.copy_(
          metrics.value().evicted_counts); // evicted_counts (Long)
      processed_counts.copy_(
          metrics.value().processed_counts); // processed_counts (Long)
      eviction_threshold_with_dry_run.copy_(
          metrics.value()
              .eviction_threshold_with_dry_run); // eviction threshold with dry
                                                 // run (float)
      full_duration_ms.copy_(
          metrics.value().full_duration_ms); // full duration (Long)
      exec_duration_ms.copy_(
          metrics.value().exec_duration_ms); // exec duration (Long)
    }
  }

  void wait_until_eviction_done() {
    impl_->wait_until_eviction_done();
  }

  void set_backend_return_whole_row(bool backend_return_whole_row) {
    impl_->set_backend_return_whole_row(backend_return_whole_row);
  }

  void trigger_feature_evict(bool force = false) {
    impl_->trigger_feature_evict(force);
  }

  std::tuple<bool, bool, int64_t> should_trigger_evict(
      int64_t step,
      int64_t free_mem_bytes) {
    return impl_->should_trigger_evict(step, free_mem_bytes);
  }

  bool last_eviction_sufficient() {
    return impl_->last_eviction_sufficient();
  }

  bool restores_row_timestamps() {
    return impl_->restores_row_timestamps();
  }

  bool is_evicting() {
    return impl_->is_evicting();
  }

  void set_resume_eviction_after_get(bool enable) {
    impl_->set_resume_eviction_after_get(enable);
  }

  void set_feature_score_metadata_cuda(
      at::Tensor indices,
      at::Tensor count,
      at::Tensor engage_show_count) {
    impl_->set_feature_score_metadata_cuda(indices, count, engage_show_count);
  }

  void set_embedding_cache_enrich_query_id_cuda(
      at::Tensor hashed_indices,
      at::Tensor unhashed_indices,
      at::Tensor count) {
    impl_->set_embedding_cache_enrich_query_id_cuda(
        hashed_indices, unhashed_indices, count);
  }

  void set_embedding_cache_rows_cuda(
      at::Tensor indices,
      at::Tensor weights,
      at::Tensor count) {
    impl_->set_embedding_cache_rows_cuda(indices, weights, count);
  }

  std::tuple<at::Tensor, at::Tensor> fetch_sids_sync(
      at::Tensor hashed_indices,
      at::Tensor unhashed_indices,
      at::Tensor count) {
    return impl_->fetch_sids_sync(
        std::move(hashed_indices),
        std::move(unhashed_indices),
        std::move(count));
  }

  int64_t serving_qdq_existing_rows() {
    return impl_->serving_qdq_existing_rows();
  }

  void exclusive_hbm_register(
      at::Tensor cache_state,
      at::Tensor cache_weights,
      at::Tensor last_access,
      bool set_associative) {
    half_impl().exclusive_hbm_register(
        std::move(cache_state),
        std::move(cache_weights),
        std::move(last_access),
        set_associative);
  }

  void exclusive_hbm_promote_cuda(
      at::Tensor promoted_keys_cpu,
      at::Tensor promoted_count_cpu,
      std::optional<at::Tensor> victim_keys_cpu,
      std::optional<at::Tensor> victim_access_cpu,
      std::optional<at::Tensor> victim_rows_cpu,
      std::optional<at::Tensor> victim_count_cpu,
      bool from_write) {
    half_impl().exclusive_hbm_promote_cuda(
        std::move(promoted_keys_cpu),
        std::move(promoted_count_cpu),
        std::move(victim_keys_cpu),
        std::move(victim_access_cpu),
        std::move(victim_rows_cpu),
        std::move(victim_count_cpu),
        from_write);
  }

  int64_t exclusive_hbm_demote_all() {
    return half_impl().exclusive_hbm_demote_all();
  }

  int64_t exclusive_hbm_sweep(int64_t now) {
    return half_impl().exclusive_hbm_sweep(now);
  }

  void exclusive_hbm_wait() {
    half_impl().exclusive_hbm_wait();
  }

  void wait_row_writes_done() {
    half_impl().wait_row_writes_done();
  }

  std::vector<int64_t> exclusive_hbm_stats() {
    return half_impl().exclusive_hbm_stats();
  }

  /// Bytes per raw INT8 checkpoint row, or 0 without int8_storage.
  int64_t get_int8_row_bytes() {
    return impl_->get_int8_row_bytes();
  }

  /// Bytes per raw checkpoint row (INT8 or packed INT4), or 0 for fp16 rows.
  int64_t get_raw_row_bytes() {
    return impl_->get_raw_row_bytes();
  }

  void set_raw_source_format(const std::string& format) {
    half_impl().set_raw_source_format(format);
  }

  bool accepts_raw_row_bytes(int64_t row_bytes, bool drop_tail) {
    return half_impl().accepts_raw_row_bytes(row_bytes, drop_tail);
  }

  void encode_written_rows_cuda(
      at::Tensor rows_cpu,
      at::Tensor out_cpu,
      at::Tensor count_cpu) {
    half_impl().encode_written_rows_cuda(
        std::move(rows_cpu), std::move(out_cpu), std::move(count_cpu));
  }

  void encode_written_rows(
      const at::Tensor& rows,
      const at::Tensor& out,
      const at::Tensor& count) {
    half_impl().encode_written_rows(rows, out, count);
  }

  int64_t hbm_written_row_bytes() {
    return half_impl().hbm_written_row_bytes();
  }

  void hold_row_writes_for_test(bool hold) {
    half_impl().hold_row_writes_for_test(hold);
  }

  void get_int8_payloads_cuda(
      at::Tensor indices_cpu,
      at::Tensor rows_cpu,
      at::Tensor count_cpu) {
    half_impl().get_int8_payloads_cuda(
        std::move(indices_cpu), std::move(rows_cpu), std::move(count_cpu));
  }

  /// found_mask gets DramKVEmbeddingCache::kFoundFp16Fallback (3,
  /// KVFound.FP16_FALLBACK in Python) for the packed rows kept as fp16, which
  /// read as zeros. With scores, adds them to the rows present, the fp16 ones
  /// included, as add_feature_scores_existing_only does, in the same pass.
  void get_int8_payloads(
      const at::Tensor& indices,
      const at::Tensor& rows,
      const at::Tensor& count,
      const std::optional<at::Tensor>& found_mask = std::nullopt,
      const std::optional<at::Tensor>& scores = std::nullopt) {
    half_impl().get_int8_payloads(indices, rows, count, found_mask, scores);
  }

  std::vector<int64_t> get_int8_write_counts() {
    return half_impl().get_int8_write_counts();
  }

  void check_feature_score_writes() {
    impl_->check_feature_score_writes();
  }

  /// EmbeddingKVDB::set_rows_with_feature_score, which round-trips the rows it
  /// writes in place in `weights` through the table's serving QDQ. Returns the
  /// counts keyed inserted, overwritten, skipped_existing, skipped_zero and
  /// rescored.
  c10::Dict<std::string, int64_t> set_rows_with_feature_score(
      at::Tensor indices,
      at::Tensor weights,
      at::Tensor count,
      at::Tensor init_scores,
      bool overwrite,
      bool replace_scores,
      bool trainer_rows) {
    return impl_
        ->set_rows_with_feature_score(
            indices,
            weights,
            count,
            init_scores,
            overwrite,
            replace_scores,
            trainer_rows)
        .to_dict();
  }

  int64_t add_feature_scores_existing_only(
      at::Tensor indices,
      at::Tensor count,
      at::Tensor scores) {
    return impl_->add_feature_scores_existing_only(indices, count, scores);
  }

  void set_external_feature_score_decay(bool enabled) {
    impl_->set_external_feature_score_decay(enabled);
  }

  void decay_feature_scores(double factor) {
    impl_->decay_feature_scores(factor);
  }

  void apply_queued_feature_score_decay() {
    impl_->apply_queued_feature_score_decay();
  }

  double pending_feature_score_decay() {
    return impl_->pending_feature_score_decay();
  }

 private:
  void check_cpu_payload_keys(const at::Tensor& indices) {
    TORCH_CHECK(
        fp32_impl_ != nullptr && fp32_impl_->supports_found_mask_reads(),
        "checked DRAM CPU payload APIs require FP32 with random initialization disabled");
    TORCH_CHECK(
        indices.device().is_cpu() && indices.scalar_type() == at::kLong &&
            indices.dim() == 1 && indices.is_contiguous(),
        "checked DRAM CPU payload APIs require contiguous CPU int64 keys");
    TORCH_CHECK(
        indices.ge(0).all().item<bool>(),
        "checked DRAM CPU payload APIs reject negative/sentinel keys");
  }

  // friend class EmbeddingRocksDBWrapper;
  friend class ssd::KVTensorWrapper;

  // The exclusive HBM tier exists only on FP16 caches.
  kv_mem::DramKVEmbeddingCache<at::Half>& half_impl() {
    auto* impl =
        dynamic_cast<kv_mem::DramKVEmbeddingCache<at::Half>*>(impl_.get());
    TORCH_CHECK(impl != nullptr, "exclusive HBM tier needs FP16 weights");
    return *impl;
  }

  std::shared_ptr<kv_db::EmbeddingKVDB> impl_;
  std::shared_ptr<kv_mem::DramKVEmbeddingCache<float>> fp32_impl_;
};

} // namespace kv_mem
