/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <ATen/Tensor.h> // @manual=//caffe2:ATen-core
#include <nlohmann/json.hpp>
#include <torch/custom_class.h>

namespace kv_mem {
class DramKVEmbeddingCacheWrapper;
class DramSsdKVEmbeddingCacheWrapper;
} // namespace kv_mem

namespace kv_db {
class EmbeddingKVDB;
}

namespace ssd {

using json = nlohmann::json;

class EmbeddingRocksDB;
class ReadOnlyEmbeddingKVDB;
class EmbeddingRocksDBWrapper;
class SnapshotHandle;

// @lint-ignore CLANGTIDY cppcoreguidelines-special-member-functions
struct EmbeddingSnapshotHandleWrapper : public torch::jit::CustomClassHolder {
  explicit EmbeddingSnapshotHandleWrapper(
      const SnapshotHandle* handle,
      std::shared_ptr<EmbeddingRocksDB> db);

  ~EmbeddingSnapshotHandleWrapper();

  const SnapshotHandle* handle;
  std::shared_ptr<EmbeddingRocksDB> db;
};

// @lint-ignore CLANGTIDY cppcoreguidelines-special-member-functions
struct RocksdbCheckpointHandleWrapper : public torch::jit::CustomClassHolder {
  explicit RocksdbCheckpointHandleWrapper(
      const std::string& checkpoint_uuid,
      std::shared_ptr<EmbeddingRocksDB> db);

  //   ~RocksdbCheckpointHandleWrapper();

  std::string uuid;
  std::shared_ptr<EmbeddingRocksDB> db;
};

class KVTensorWrapper : public torch::jit::CustomClassHolder {
 public:
  explicit KVTensorWrapper(
      std::vector<int64_t> shape,
      int64_t dtype,
      int64_t row_offset,
      std::optional<c10::intrusive_ptr<EmbeddingSnapshotHandleWrapper>>
          snapshot_handle = std::nullopt,
      std::optional<at::Tensor> sorted_indices = std::nullopt,
      int64_t width_offset = 0,
      const std::optional<c10::intrusive_ptr<RocksdbCheckpointHandleWrapper>>
          checkpoint_handle = std::nullopt,
      bool read_only = false,
      bool only_load_weight = false,
      bool is_plain_kv = false);

  explicit KVTensorWrapper(const std::string& serialized);

  at::Tensor narrow(int64_t dim, int64_t start, int64_t length);

  // Read-only logical rows with the same IDs and snapshot as raw INT8 rows.
  // Returns nullptr for wrappers that do not expose raw INT8 whole rows.
  c10::intrusive_ptr<KVTensorWrapper> fp16_publish_view() const;

  // The fp16_publish_view() rows of `raw_rows`, which narrow() returned for
  // this wrapper's raw rows.
  at::Tensor decode_raw_rows_to_publish(const at::Tensor& raw_rows) const;

  // Whether decode_raw_rows_to_publish of the rows narrow() returns now
  // reproduces fp16_publish_view() reads.
  bool publish_view_decodes_from_raw_rows() const;

  // Rows whose decode_raw_rows_to_publish now differs from their
  // fp16_publish_view() read, or nullopt if this wrapper's raw rows do not
  // decode to the publish view.
  std::optional<int64_t> publish_view_inexact_rows() const;

  // Grows with every backend write that leaves such a row, including rows
  // cleared again since.
  int64_t publish_view_inexact_writes() const;

  // Whether the backend stores raw rows (DRAM int8_storage), whatever the
  // wrapper's dtype.
  bool stores_raw_rows() const;

  void logss();

  /// @brief if the backend storage is SSD, use this function
  /// to set db_ inside KVTensorWrapper
  /// this function should be called right after KVTensorWrapper
  /// initialization
  /// @param db: the DB wrapper
  void set_embedding_rocks_dp_wrapper(
      c10::intrusive_ptr<EmbeddingRocksDBWrapper> db);

  // Bind a publish-only checkpoint on the already attached RocksDB.
  void set_publish_checkpoint_uuid(std::string uuid);

  /// @brief if the backend storage is DramKV, use this function
  /// to set db_ inside KVTensorWrapper
  /// this function should be called right after KVTensorWrapper
  /// initialization
  /// @param db: the DB wrapper
  void set_dram_db_wrapper(
      c10::intrusive_ptr<kv_mem::DramKVEmbeddingCacheWrapper> db);

  /// @brief if the backend storage is DramSsdKV (composite DRAM+SSD), use this
  /// function to set db_ inside KVTensorWrapper
  /// this function should be called right after KVTensorWrapper
  /// initialization
  /// @param db: the DB wrapper
  void set_dram_ssd_db_wrapper(
      c10::intrusive_ptr<kv_mem::DramSsdKVEmbeddingCacheWrapper> db);

  void set_range(
      int64_t dim,
      const int64_t start,
      const int64_t length,
      at::Tensor& weights);

  void set_weights_and_ids(const at::Tensor& weights, const at::Tensor& ids);

  void set_prefixed_weights_and_ids(
      const at::Tensor& weights,
      const at::Tensor& ids);

  at::Tensor get_weights_by_ids(const at::Tensor& ids);

  c10::IntArrayRef sizes();

  c10::IntArrayRef strides();

  c10::ScalarType dtype();

  std::string_view dtype_str();

  c10::Device device();

  std::string device_str();

  std::string layout_str();

  std::string serialize() const;

  // ONLY FOR DEBUGGING PURPOSES, Please don't use this function in
  // production
  std::string logs() const;

  void deserialize(const std::string& serialized);

  std::vector<std::string> get_kvtensor_serializable_metadata() const;
  // A retained DB snapshot is usable without a local copy only when its
  // row mapping is fixed and missing rows are deterministic.
  bool has_stable_checkpoint_snapshot() const;

  void delete_rocksdb_checkpoint_dir() const;
  friend void to_json(json& j, const KVTensorWrapper& kvt);
  friend void from_json(const json& j, KVTensorWrapper& kvt);

  // Test-only: allow setting db_ directly for unit tests
  friend void setKVTensorWrapperDb(
      const c10::intrusive_ptr<KVTensorWrapper>& kvt,
      std::shared_ptr<kv_db::EmbeddingKVDB> db);

 private:
  struct CheckpointMetadata {
    std::string uuid;
    std::vector<std::string> paths;
  };

  std::optional<CheckpointMetadata> resolve_checkpoint(
      const EmbeddingRocksDB& db) const;

  // fp16_publish_view()'s preconditions: complete raw whole rows.
  bool has_raw_publish_rows() const;

  void set_weights_and_ids_impl(
      const at::Tensor& weights,
      const at::Tensor& ids,
      bool weights_include_metadata);

  // Writes the backend's raw INT8 rows as is: rows not marked used are
  // skipped and view ids are rewritten to storage ids.
  void set_raw_rows(const at::Tensor& rows, const at::Tensor& view_ids);

  std::shared_ptr<kv_db::EmbeddingKVDB> db_;
  // For DRAM_SSD backend: stores the underlying EmbeddingRocksDB separately
  // because db_ holds the composite DramSsdKVEmbeddingCache (inherits
  // EmbeddingKVDB, not EmbeddingRocksDB). to_json() and
  // delete_rocksdb_checkpoint_dir() need EmbeddingRocksDB for serialization
  // and checkpoint cleanup.
  std::shared_ptr<EmbeddingRocksDB> rocksdb_for_serialization_;
  c10::intrusive_ptr<EmbeddingSnapshotHandleWrapper> snapshot_handle_;
  at::TensorOptions options_;
  std::vector<int64_t> shape_;
  std::vector<int64_t> strides_;
  int64_t row_offset_;
  std::optional<at::Tensor> sorted_indices_ = std::nullopt;
  int64_t width_offset_;
  mutable std::mutex mtx;
  c10::intrusive_ptr<RocksdbCheckpointHandleWrapper> checkpoint_handle_;
  std::optional<std::string> publish_checkpoint_uuid_;
  //   Used for initializting a readonly rocksdb instance, that we will used for
  //   cross process async read
  std::shared_ptr<ReadOnlyEmbeddingKVDB> readonly_db_;
  // below are variables that is used to hold ReadOnlyEmbeddingKVDB constructor
  // arguments, they will be filled up when serialize happens and will be used
  // to construct ReadOnlyEmbeddingKVDB instance later after deserialization
  //
  // we don't do ReadOnlyEmbeddingKVDB construction upon KVTensorWrapper
  // construction, because one ReadOnlyEmbeddingKVDB(rdb checkpoint) could store
  // table shards for multiple tables, they should share the same underlying
  // ReadOnlyEmbeddingKVDB instance to easily manage rdb checkpoint lifetime.
  std::vector<std::string> rdb_shard_checkpoint_paths;
  std::string tbe_uuid;
  int64_t num_shards{};
  int64_t num_threads{};
  int64_t max_D{};
  std::string checkpoint_uuid;
  bool read_only_{};
  bool only_load_weight_{};
  bool is_plain_kv_ = false;
};

void to_json(json& j, const KVTensorWrapper& kvt);
void from_json(const json& j, KVTensorWrapper& kvt);

} // namespace ssd
