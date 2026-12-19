/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <ATen/ATen.h>
#include <ATen/core/op_registration/op_registration.h>
#include <c10/core/ScalarTypeToTypeMeta.h>
#include <nlohmann/json.hpp>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <mutex>
#include <utility>
#include "../dram_kv_embedding_cache/dram_kv_embedding_cache_wrapper.h"
#include "../dram_kv_embedding_cache/dram_ssd_kv_embedding_cache_wrapper.h"
#include "./ssd_table_batched_embeddings.h"
#include "embedding_rocksdb_wrapper.h"
#include "fbgemm_gpu/split_embeddings_cache/kv_db_cpp_utils.h"
#include "fbgemm_gpu/utils/ops_utils.h"
#include "rocksdb/utilities/checkpoint.h"
using namespace at;
using namespace ssd;
using namespace kv_mem;

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>
ssd_cache_populate_actions_cuda(
    Tensor linear_indices,
    int64_t total_hash_size,
    Tensor lxu_cache_state,
    int64_t time_stamp,
    int64_t prefetch_dist,
    Tensor lru_state,
    bool gather_cache_stats,
    std::optional<Tensor> ssd_cache_stats,
    const bool lock_cache_line,
    const std::optional<Tensor>& lxu_cache_locking_counter);

Tensor ssd_gather_from_row_addresses_cuda(
    Tensor output,
    Tensor row_addresses,
    const int64_t max_ctas);

Tensor kvzch_direct_cache_lookup_cuda(
    Tensor indices,
    Tensor cache_state,
    Tensor cache_weights,
    Tensor action_indices,
    Tensor actions_count,
    Tensor inserted_rows,
    Tensor row_addresses,
    const bool set_associative);

Tensor kvzch_direct_cache_insert_cuda(
    Tensor cache_state,
    Tensor cache_weights,
    Tensor indices,
    Tensor rows,
    const std::optional<Tensor>& count,
    const std::optional<Tensor>& last_access,
    const int64_t now,
    const bool set_associative,
    const bool update_existing);

Tensor kvzch_direct_cache_lookup_int8_cuda(
    Tensor indices,
    Tensor cache_state,
    Tensor cache_weights,
    Tensor action_indices,
    Tensor actions_count,
    Tensor inserted_rows,
    Tensor row_addresses,
    const bool set_associative);

Tensor kvzch_direct_cache_insert_int8_cuda(
    Tensor cache_state,
    Tensor cache_weights,
    Tensor indices,
    Tensor rows,
    const std::optional<Tensor>& count,
    const std::optional<Tensor>& last_access,
    const int64_t now,
    const bool set_associative,
    const bool update_existing);

Tensor kvzch_direct_cache_gather_int8_cuda(
    Tensor output,
    Tensor row_addresses,
    at::ScalarType row_dtype,
    const int64_t max_ctas);

Tensor kvzch_exclusive_cache_insert_int8_cuda(
    Tensor cache_state,
    Tensor cache_weights,
    Tensor last_access,
    Tensor indices,
    Tensor rows,
    const std::optional<Tensor>& count,
    Tensor promoted_keys,
    Tensor promoted_count,
    const int64_t now,
    const bool input_is_packed,
    const std::optional<Tensor>& victim_keys,
    const std::optional<Tensor>& victim_access,
    const std::optional<Tensor>& victim_rows,
    const std::optional<Tensor>& victim_count,
    const bool set_associative);

Tensor kvzch_exclusive_cache_touch_cuda(
    Tensor row_addresses,
    Tensor cache_weights,
    Tensor last_access,
    const int64_t now);

Tensor kvzch_direct_cache_gather_int8_float_cuda(
    Tensor output,
    Tensor row_addresses,
    at::ScalarType row_dtype,
    const int64_t max_ctas);

Tensor kvzch_direct_cache_lookup_raw_cuda(
    Tensor indices,
    Tensor cache_state,
    Tensor cache_weights,
    Tensor action_indices,
    Tensor actions_count,
    Tensor inserted_rows,
    Tensor row_addresses,
    const bool set_associative);

Tensor kvzch_direct_cache_gather_raw_cuda(
    Tensor output,
    Tensor row_addresses,
    at::ScalarType row_dtype,
    const int64_t group_size,
    const int64_t max_ctas);

Tensor kvzch_exclusive_cache_insert_raw_cuda(
    Tensor cache_state,
    Tensor cache_weights,
    Tensor last_access,
    Tensor indices,
    Tensor rows,
    const std::optional<Tensor>& count,
    Tensor promoted_keys,
    Tensor promoted_count,
    const int64_t now,
    const std::optional<Tensor>& victim_keys,
    const std::optional<Tensor>& victim_access,
    const std::optional<Tensor>& victim_rows,
    const std::optional<Tensor>& victim_count,
    const bool set_associative);

Tensor kvzch_owner_cache_clear_tags_cuda(
    Tensor cache_state,
    Tensor slots,
    Tensor keys);

/// @ingroup embedding-ssd
///
/// @brief Similar to `torch.Tensor.index_put` but ignore `indices < 0`
///
/// `masked_index_put_cuda` only supports 2D input `values`. It puts
/// `count` rows in `values` into `self` using the row indices that
/// are >= 0 in `indices`.
///
/// ```python
/// # Equivalent PyTorch Python code
/// indices = indices[:count]
/// filter_ = indices >= 0
/// indices_ = indices[filter_]
/// self[indices_] = values[filter_.nonzero().flatten()]
/// ```
///
/// @param self The 2D output tensor (the tensor that is indexed)
/// @param indices The 1D index tensor
/// @param values The 2D input tensor
/// @param count The tensor that contains the length of `indices` to
///            process
/// @param use_pipeline A flag that indicates that this kernel will
///            overlap with other kernels. If it is true, then use a
///            fraction of SMs to reduce resource competition
/// @param preferred_sms The number of preferred SMs for the kernel to
///            use when use_pipeline=true. This value is ignored when
///            use_pipeline=false.
///
/// @return The `self` tensor
Tensor masked_index_put_cuda(
    Tensor self,
    Tensor indices,
    Tensor values,
    Tensor count,
    const bool use_pipeline,
    const int64_t preferred_sms);

/// @ingroup embedding-ssd
///
/// @brief Similar to `torch.index_select` but ignore `indices < 0`
///
/// `masked_index_select_cuda` only supports 2D input `values`. It
/// puts `count` rows that are specified in `indices` (where `indices`
/// >= 0) from `values` into `self`
///
/// ```python
/// # Equivalent PyTorch Python code
/// indices = indices[:count]
/// filter_ = indices >= 0
/// indices_ = indices[filter_]
/// self[filter_.nonzero().flatten()] = values[indices_]
/// ```
///
/// @param self The 2D output tensor
/// @param indices The 1D index tensor
/// @param values The 2D input tensor (the tensor that is indexed)
/// @param count The tensor that contains the length of `indices` to
///            process
/// @param use_pipeline A flag that indicates that this kernel will
///            overlap with other kernels. If it is true, then use a
///            fraction of SMs to reduce resource competition
///// @param preferred_sms The number of preferred SMs for the kernel to
///            use when use_pipeline=true. This value is ignored when
///            use_pipeline=false.
///
/// @return The `self` tensor
Tensor masked_index_select_cuda(
    Tensor self,
    Tensor indices,
    Tensor values,
    Tensor count,
    const bool use_pipeline,
    const int64_t preferred_sms);

Tensor masked_index_put_byte_cuda(
    Tensor self,
    Tensor indices,
    Tensor values,
    Tensor count);

/// @ingroup embedding-ssd
///
/// @brief Generate memory addresses for SSD TBE data
///
/// The data retrieved from SSD can be stored in either a scratch pad
/// (HBM) or LXU cache (also HBM). `lxu_cache_locations` is used to
/// specify the location of the data. If the location is -1, the data
/// for the associated index is in the scratch pad; otherwise, it is
/// in the cache. To enable TBE kernels to access the data
/// conveniently, this operator generates memory addresses of the
/// first byte for each index. When accessing data, a TBE kernel only
/// needs to convert addresses into pointers.
///
/// Moreover, this operator also generate the list of post backward
/// evicted indices which are basically the indices that their data
/// is in the scratch pad.
///
/// @param lxu_cache_locations The tensor that contains cache slots
///                            where data is stored for the *full* list
///                            of indices. -1 is a sentinel value that
///                            indicates that data is not in cache.
/// @param assigned_cache_slots The tensor that contains cache slots
///                             for the *unique* list of indices. -1
///                             indicates that data is not in cache
/// @param linear_index_inverse_indices The tensor that contains
///                                     the original position of
///                                     linear indices before being
///                                     sorted
/// @param unique_indices_count_cumsum The tensor that contains the
///                                    the exclusive prefix sum
///                                    results of the counts of unique
///                                    indices
/// @param cache_set_inverse_indices The tensor that contains the
///                                  original positions of cache sets
///                                  before being sorted
/// @param lxu_cache_weights The LXU cache tensor
/// @param inserted_ssd_weights The scratch pad tensor
/// @param unique_indices_length The tensor that contains the number
///                              of unique indices (GPU tensor)
/// @param cache_set_sorted_unique_indices The tensor that contains
///                                        associated unique indices
///                                        for the sorted unique cache
///                                        sets
///
/// @return A tuple of tensors (the SSD row address tensor and the
///         post backward evicted index tensor)
std::tuple<Tensor, Tensor> ssd_generate_row_addrs_cuda(
    const Tensor& lxu_cache_locations,
    const Tensor& assigned_cache_slots,
    const Tensor& linear_index_inverse_indices,
    const Tensor& unique_indices_count_cumsum,
    const Tensor& cache_set_inverse_indices,
    const Tensor& lxu_cache_weights,
    const Tensor& inserted_ssd_weights,
    const Tensor& unique_indices_length,
    const Tensor& cache_set_sorted_unique_indices);

/// @ingroup embedding-ssd
///
/// @brief Update memory addresses for SSD TBE data
///
/// When pipeline prefetching is enabled, data in a scratch pad of the
/// current iteration can be moved to L1 or a scratch pad of the next
/// iteration during the prefetch step. This operator updates the
/// memory addresses of data that is relocated to the correct
/// location.
///
/// @param ssd_row_addrs_curr The tensor that contains the row address
///            of the current iteration
/// @param inserted_ssd_weights_curr_next_map The tensor that contains
///            mapping between the location of each index in the
///            current iteration in the scratch pad of the next
///            iteration. (-1 = the data has not been moved).
///            inserted_ssd_weights_curr_next_map[i] is the location
//             of index i in the next iteration's scratch pad.
/// @param lxu_cache_locations_curr The tensor that contains cache
///            slots where data is stored for the *full* list of
///            indices for the current iteration. -1 is a sentinel
///            value that indicates that data is not in cache.
/// @param linear_index_inverse_indices_curr The tensor that contains
///            the original position of linear indices before being
///            sorted for the current iteration
/// @param unique_indices_count_cumsum_curr The tensor that contains
///            the the exclusive prefix sum results of the counts of
///            unique indices for the current iteration
/// @param cache_set_inverse_indices_curr The tensor that contains the
///            original positions of cache sets before being sorted
///            for the current iteration
/// @param lxu_cache_weights The LXU cache tensor
/// @param inserted_ssd_weights_next The scratch pad tensor for the
///            next iteration
/// @param unique_indices_length_curr The tensor that contains the
///            number of unique indices (GPU tensor) for the current
///            iteration
///
/// @return None
void ssd_update_row_addrs_cuda(
    const Tensor& ssd_row_addrs_curr,
    const Tensor& inserted_ssd_weights_curr_next_map,
    const Tensor& lxu_cache_locations_curr,
    const Tensor& linear_index_inverse_indices_curr,
    const Tensor& unique_indices_count_cumsum_curr,
    const Tensor& cache_set_inverse_indices_curr,
    const Tensor& lxu_cache_weights,
    const Tensor& inserted_ssd_weights_next,
    const Tensor& unique_indices_length_curr);

/// @ingroup embedding-ssd
///
/// @brief Compact the given list of indices
///
/// This operator compact the given list of indices based on the given
/// masks (a tensor that contains either 0 or 1). The operater removes
/// the indices that their corresponding mask is 0.  It only operates
/// on `count` number of elements (not the full tensor).
///
/// Example:
///
/// ```
/// indices = [[0, 3, -1, 3, -1, -1, 7], [0, 2, 2, 3, -1, 9, 7]]
/// masks = [1, 1, 0, 1, 0, 0, 1]
/// count = 5
///
/// # x represents an arbitrary value
/// compact_indices = [[0, 3, 3, x, x, x, x], [0, 2, 3, x, x, x, x]]
/// compact_count = 3
/// ```
///
/// @param compact_indices A list of compact indices (output indices).
/// @param compact_count A tensor that contains the number of elements
///            after being compacted
/// @param indices An input list of indices to be compacted
/// @param masks A tensor that contains 0 or 1 to indicate whether to
///            remove/keep the element. 0 = remove the corresponding
///            index. 1 = keep the corresponding index.
/// @count count A tensor that contains the number of elements to be
///            compacted
void compact_indices_cuda(
    std::vector<Tensor> compact_indices,
    Tensor compact_count,
    std::vector<Tensor> indices,
    Tensor masks,
    Tensor count);

namespace ssd {

// Inline method to replace first 8 bytes of weights with linearized_ids
// when backend returns whole row
inline void replace_weights_id(
    at::Tensor& weights,
    const at::Tensor& linearized_ids) {
  TORCH_CHECK(weights.device().is_cpu(), "weights must be a CPU tensor");
  TORCH_CHECK(
      linearized_ids.device().is_cpu(), "linearized_ids must be a CPU tensor");
  TORCH_CHECK(weights.dim() == 2, "weights must be a 2D tensor");
  TORCH_CHECK(
      linearized_ids.dim() == 1 ||
          (linearized_ids.dim() == 2 && linearized_ids.size(1) == 1),
      "linearized_ids must have shape [N] or [N, 1]");
  TORCH_CHECK(
      weights.size(0) == linearized_ids.numel(),
      "weights and linearized_ids must have the same number of rows");
  TORCH_CHECK(
      std::cmp_greater_equal(
          weights.size(1) * weights.element_size(), sizeof(int64_t)),
      "each weights row must have at least 8 bytes for the ID header");
  TORCH_CHECK(
      sizeof(int64_t) % weights.element_size() == 0,
      "weights element size must divide the 8-byte ID header");
  TORCH_CHECK(
      linearized_ids.scalar_type() == at::kInt ||
          linearized_ids.scalar_type() == at::kLong,
      "linearized_ids must have dtype int32 or int64");
  const auto int64_ids = linearized_ids.to(at::ScalarType::Long).contiguous();
  auto weights_dtype_id_2d =
      int64_ids.reshape({-1, 1}).view(weights.dtype().toScalarType());
  auto weights_first_cols = weights.slice(1, 0, weights_dtype_id_2d.size(1));
  weights_first_cols.copy_(weights_dtype_id_2d);
}

inline void initialize_weights_metadata(at::Tensor& weights) {
  TORCH_CHECK(weights.is_contiguous(), "weights must be contiguous");
  auto* base = static_cast<char*>(weights.data_ptr());
  const auto row_stride = weights.stride(0) * weights.element_size();
  for (int64_t row = 0; row < weights.size(0); ++row) {
    auto* row_data = base + row * row_stride;
    FixedBlockPool::set_count(row_data, 0);
    FixedBlockPool::update_timestamp(row_data);
    FixedBlockPool::set_used(row_data, true);
  }
}

inline at::Tensor rows_present_in_checkpoint(
    const at::Tensor& weights,
    const int64_t metadata_width) {
  const int64_t id_width = sizeof(int64_t) / weights.element_size();
  TORCH_CHECK(
      weights.size(1) >= metadata_width && metadata_width >= id_width,
      "checkpoint row must contain the complete metadata header");
  TORCH_CHECK(weights.is_contiguous(), "checkpoint rows must be contiguous");
  auto present = at::empty(
      {weights.size(0)}, at::TensorOptions().dtype(at::ScalarType::Bool));
  const auto* base = static_cast<const char*>(weights.const_data_ptr());
  const auto row_stride = weights.stride(0) * weights.element_size();
  auto* present_data = present.mutable_data_ptr<bool>();
  for (int64_t row = 0; row < weights.size(0); ++row) {
    present_data[row] = FixedBlockPool::get_used(base + row * row_stride);
  }
  return at::nonzero(present).reshape({-1});
}

inline at::Tensor ids_in_checkpoint(const at::Tensor& weights) {
  TORCH_CHECK(weights.is_contiguous(), "checkpoint rows must be contiguous");
  TORCH_CHECK(
      std::cmp_greater_equal(
          weights.size(1) * weights.element_size(), sizeof(int64_t)),
      "each checkpoint row must contain the 8-byte ID header");
  TORCH_CHECK(
      sizeof(int64_t) % weights.element_size() == 0,
      "checkpoint element size must divide the 8-byte ID header");
  auto ids = at::empty(
      {weights.size(0)}, at::TensorOptions().dtype(at::ScalarType::Long));
  const auto* base = static_cast<const char*>(weights.const_data_ptr());
  const auto row_stride = weights.stride(0) * weights.element_size();
  auto* ids_data = ids.mutable_data_ptr<int64_t>();
  for (int64_t row = 0; row < weights.size(0); ++row) {
    ids_data[row] = FixedBlockPool::get_key(base + row * row_stride);
  }
  return ids;
}

inline at::Tensor storage_ids_from_view_ids(
    const at::Tensor& view_ids,
    const int64_t row_offset) {
  TORCH_CHECK(
      view_ids.device().is_cpu() && view_ids.scalar_type() == at::kLong,
      "checkpoint view IDs must be CPU int64 values");
  auto storage_ids = view_ids.reshape({-1}).contiguous().clone();
  auto* storage_ids_data = storage_ids.mutable_data_ptr<int64_t>();
  for (int64_t row = 0; row < storage_ids.numel(); ++row) {
    int64_t storage_id;
    TORCH_CHECK(
        !__builtin_add_overflow(storage_ids_data[row], row_offset, &storage_id),
        "checkpoint view ID plus row offset overflows int64");
    storage_ids_data[row] = storage_id;
  }
  return storage_ids;
}

inline at::Tensor prepare_whole_row_weights(
    const at::Tensor& weights,
    const at::Tensor& linearized_ids,
    const int64_t metadata_width,
    const int64_t max_D,
    const bool weights_include_metadata) {
  const int64_t whole_row_width = metadata_width + max_D;
  TORCH_CHECK(
      !weights_include_metadata || weights.size(1) >= metadata_width,
      "metadata-prefixed rows must contain the complete metadata header");
  TORCH_CHECK(
      weights.size(1) <= (weights_include_metadata ? whole_row_width : max_D),
      "checkpoint row width ",
      weights.size(1),
      " exceeds the supported width ",
      weights_include_metadata ? whole_row_width : max_D);
  auto whole_rows = weights_include_metadata
      ? torch::constant_pad_nd(
            weights, {0, whole_row_width - weights.size(1), 0, 0}, 0)
      : torch::constant_pad_nd(
            weights, {metadata_width, max_D - weights.size(1), 0, 0}, 0);
  TORCH_CHECK(whole_rows.is_contiguous(), "whole rows must be contiguous");
  if (!weights_include_metadata) {
    initialize_weights_metadata(whole_rows);
  } else {
    auto* base = static_cast<char*>(whole_rows.data_ptr());
    const auto row_stride = whole_rows.stride(0) * whole_rows.element_size();
    for (int64_t row = 0; row < whole_rows.size(0); ++row) {
      auto* row_data = base + row * row_stride;
      if (FixedBlockPool::get_timestamp(row_data) == 0) {
        FixedBlockPool::update_timestamp(row_data);
      }
      FixedBlockPool::set_used(row_data, true);
    }
  }
  replace_weights_id(whole_rows, linearized_ids);
  return whole_rows;
}

// Whether a KVTensorWrapper reads and writes the backend's raw rows: uint8
// rows on a backend that stores rows as INT8 or packed INT4 (DRAM int8_storage
// or packed_storage). Their width is in bytes, bounded by the widest raw row
// the backend accepts.
inline bool is_int8_rows(
    kv_db::EmbeddingKVDB& db,
    const at::TensorOptions& options) {
  return options.dtype() == at::kByte && db.get_raw_row_bytes() > 0;
}

// Upper bound of a row's width (MetaHeader included) in the wrapper's dtype.
inline int64_t max_row_width(
    kv_db::EmbeddingKVDB& db,
    const at::TensorOptions& options) {
  return is_int8_rows(db, options)
      ? db.get_max_raw_row_bytes()
      : db.get_max_D() + db.get_metaheader_width_in_front();
}

SnapshotHandle::SnapshotHandle(EmbeddingRocksDB* db) : db_(db) {
  auto num_shards = db->num_shards();
  CHECK_GT(num_shards, 0);
  shard_snapshots_.reserve(num_shards);
  for (auto shard = 0; shard < num_shards; ++shard) {
    const auto* snapshot = db->dbs_[shard]->GetSnapshot();
    CHECK(snapshot != nullptr)
        << "ERROR: create_snapshot fails to create a snapshot "
        << "for db shard " << shard << ". Please make sure that "
        << "inplace_update_support is set to false" << '\n';
    shard_snapshots_.push_back(snapshot);
  }
}

SnapshotHandle::~SnapshotHandle() {
  for (size_t shard = 0; shard < db_->dbs_.size(); ++shard) {
    snapshot_ptr_t snapshot = shard_snapshots_[shard];
    CHECK(snapshot != nullptr) << "Unexpected nullptr for snapshot " << shard;
    db_->dbs_[shard]->ReleaseSnapshot(snapshot);
  }
}

void SnapshotHandle::release() {
  db_->release_snapshot(this);
}

snapshot_ptr_t SnapshotHandle::get_snapshot_for_shard(size_t shard) const {
  CHECK_LE(shard, shard_snapshots_.size());
  return shard_snapshots_[shard];
}

SnapshotReadGuard::~SnapshotReadGuard() {
  db_->end_read_snapshot(handle_);
}

CheckpointHandle::CheckpointHandle(
    EmbeddingRocksDB* db,
    const std::string& tbe_uuid,
    const std::string& ckpt_uuid,
    const std::string& /*base_path*/,
    bool use_default_ssd_path)
    : db_(db), ckpt_uuid_(ckpt_uuid) {
  auto num_shards = db->num_shards();
  CHECK_GT(num_shards, 0);
  shard_checkpoints_.reserve(num_shards);
  for (auto shard = 0; shard < num_shards; ++shard) {
    std::string curr_base_path = db->paths_[shard % db->paths_.size()];
    auto rocksdb_path = kv_db_utils::get_rocksdb_path(
        curr_base_path, shard, tbe_uuid, use_default_ssd_path);
    auto checkpoint_shard_dir =
        kv_db_utils::get_rocksdb_checkpoint_dir(shard, rocksdb_path);
    kv_db_utils::create_dir(checkpoint_shard_dir);
    rocksdb::Checkpoint* checkpoint = nullptr;
    rocksdb::Status s =
        rocksdb::Checkpoint::Create(db->dbs_[shard].get(), &checkpoint);
    CHECK(s.ok()) << "ERROR: Checkpoint init for tbe_uuid " << tbe_uuid
                  << ", db shard " << shard << " failed, "
                  << static_cast<unsigned int>(s.code()) << ", "
                  << s.ToString();
    std::string checkpoint_shard_path = checkpoint_shard_dir + "/" + ckpt_uuid_;
    s = checkpoint->CreateCheckpoint(checkpoint_shard_path);
    CHECK(s.ok()) << "ERROR: Checkpoint creation for tbe_uuid " << tbe_uuid
                  << ", db shard " << shard << " failed, "
                  << static_cast<unsigned int>(s.code()) << ", "
                  << s.ToString();
    shard_checkpoints_.push_back(checkpoint_shard_path);
  }

  XLOG(INFO) << "rocksdb checkpoint shards paths: " << shard_checkpoints_;
}

std::vector<std::string> CheckpointHandle::get_shard_checkpoints() const {
  return shard_checkpoints_;
}

struct PublishCheckpointReaderGate {
  // Guarded by the registry lock, independent of any cross-process protocol.
  bool accepts_readers{false};
};

namespace {

using PublishReaderGates = folly::Synchronized<
    folly::F14FastMap<std::string, std::weak_ptr<PublishCheckpointReaderGate>>>;

PublishReaderGates& publish_reader_gates() {
  static PublishReaderGates gates;
  return gates;
}

std::shared_ptr<PublishCheckpointReaderGate> register_publish_reader_gate(
    const std::string& uuid) {
  auto gate = std::make_shared<PublishCheckpointReaderGate>();
  auto gates = publish_reader_gates().wlock();
  auto& record = (*gates)[uuid];
  TORCH_CHECK(record.expired(), "Duplicate publish checkpoint UUID: ", uuid);
  record = gate;
  return gate;
}

void unregister_publish_reader_gate(
    const std::string& uuid,
    const std::shared_ptr<PublishCheckpointReaderGate>& gate) {
  if (gate != nullptr) {
    publish_reader_gates().wlock()->erase(uuid);
  }
}

constexpr char kPublishCheckpointRoot[] = "publish_checkpoints";
constexpr std::string_view kShardPrefix = "shard_";

std::string publish_checkpoint_uuid_from_path(const std::string& path) {
  if (path.find(kPublishCheckpointRoot) == std::string::npos) {
    return {};
  }
  auto shard_path = std::filesystem::path(path).lexically_normal();
  if (!shard_path.has_filename()) {
    shard_path = shard_path.parent_path();
  }
  const auto uuid_path = shard_path.parent_path();
  if (uuid_path.parent_path().filename() != kPublishCheckpointRoot) {
    return {};
  }
  const auto shard = shard_path.filename().string();
  if (!shard.starts_with(kShardPrefix)) {
    return {};
  }
  const auto shard_number = std::string_view(shard).substr(kShardPrefix.size());
  const auto uuid = uuid_path.filename().string();
  if (shard_number.empty() ||
      (shard_number.size() > 1 && shard_number.front() == '0') ||
      !std::ranges::all_of(
          shard_number, [](char c) { return c >= '0' && c <= '9'; }) ||
      uuid.size() != 32 || !std::ranges::all_of(uuid, [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F');
      })) {
    return {};
  }
  return uuid;
}

void create_publish_shard(
    rocksdb::DB* db,
    const std::string& path,
    const std::string& uuid,
    size_t shard) {
  rocksdb::Checkpoint* raw_checkpoint = nullptr;
  auto status = rocksdb::Checkpoint::Create(db, &raw_checkpoint);
  const std::unique_ptr<rocksdb::Checkpoint> checkpoint(raw_checkpoint);
  TORCH_CHECK(
      status.ok(),
      "Could not initialize publish checkpoint ",
      uuid,
      " shard ",
      shard,
      ": ",
      status.ToString());
  status = checkpoint->CreateCheckpoint(path);
  TORCH_CHECK(
      status.ok(),
      "Could not create publish checkpoint ",
      uuid,
      " shard ",
      shard,
      ": ",
      status.ToString());
}

} // namespace

std::string EmbeddingRocksDB::create_publish_checkpoint() {
  namespace fs = std::filesystem;
  TORCH_CHECK(
      !dbs_.empty() && db_paths_.size() == dbs_.size() && !tbe_uuid_.empty(),
      "Publish checkpoints require the recorded live RocksDB shard paths");
  auto checkpoints = publish_checkpoints_.wlock();
  for (const auto& [uuid, checkpoint] : *checkpoints) {
    TORCH_CHECK(
        checkpoint.readable,
        "Cannot create a publish checkpoint while cleanup is pending for ",
        uuid);
  }

  auto uuid = facebook::strings::generateUUID();
  const auto [it, inserted] = checkpoints->try_emplace(uuid);
  TORCH_CHECK(inserted, "Duplicate publish checkpoint UUID: ", uuid);
  auto& entry = it->second;
  try {
    entry.reader_gate = register_publish_reader_gate(uuid);
    entry.owned_roots.reserve(dbs_.size());
    entry.shard_paths.reserve(dbs_.size());
    for (const auto shard : c10::irange(dbs_.size())) {
      const auto live_path = fs::path(db_paths_[shard]);
      const auto tbe_dir = fs::canonical(live_path.parent_path());
      TORCH_CHECK(
          tbe_dir.filename() == tbe_uuid_ &&
              fs::is_directory(fs::symlink_status(live_path)),
          "Cannot prove the live RocksDB path for publish shard ",
          shard,
          ": ",
          live_path.string());
      if (use_default_ssd_path_) {
        const auto drive = fs::path(
            ssd_mount_point +
            std::to_string(shard % kv_db_utils::num_ssd_drives));
        TORCH_CHECK(
            live_path.parent_path().parent_path() == drive &&
                tbe_dir.parent_path() == drive,
            "Publish checkpoint shard ",
            shard,
            " requires its default SSD path, not ",
            live_path.string());
      }
      const auto publish_root = tbe_dir / kPublishCheckpointRoot;
      auto uuid_root = publish_root / uuid;
      auto shard_path =
          kv_db_utils::get_rocksdb_shard_path(shard, uuid_root.string());
      if (std::ranges::find(entry.owned_roots, uuid_root) ==
          entry.owned_roots.end()) {
        fs::create_directory(publish_root);
        TORCH_CHECK(
            fs::is_directory(fs::symlink_status(publish_root)),
            "Not a publish checkpoint directory: ",
            publish_root.string());
        TORCH_CHECK(
            fs::create_directory(uuid_root),
            "Publish checkpoint directory already exists: ",
            uuid_root.string());
        entry.owned_roots.push_back(std::move(uuid_root));
      }
      create_publish_shard(dbs_[shard].get(), shard_path, uuid, shard);
      entry.shard_paths.push_back(std::move(shard_path));
    }
    // Serialize metadata only once all shards exist and new readers can open.
    const auto gates = publish_reader_gates().wlock();
    entry.reader_gate->accepts_readers = true;
    entry.readable = true;
  } catch (const std::exception& e) {
    const auto error = remove_publish_checkpoint_roots(entry);
    if (!error) {
      unregister_publish_reader_gate(uuid, entry.reader_gate);
      checkpoints->erase(it);
      throw;
    }
    TORCH_CHECK(
        false,
        "Create failed for publish checkpoint ",
        uuid,
        ": ",
        e.what(),
        "; rollback failed: ",
        error.message());
  }
  return uuid;
}

std::vector<std::string> EmbeddingRocksDB::get_publish_checkpoint_paths(
    const std::string& uuid) const {
  const auto checkpoints = publish_checkpoints_.rlock();
  const auto it = checkpoints->find(uuid);
  TORCH_CHECK(
      it != checkpoints->end() && it->second.readable,
      "Publish checkpoint is not available on this RocksDB: ",
      uuid);
  return it->second.shard_paths;
}

std::error_code EmbeddingRocksDB::remove_publish_checkpoint_roots(
    PublishCheckpoint& checkpoint) {
  namespace fs = std::filesystem;
  std::error_code first_error;
  for (auto& root : checkpoint.owned_roots) {
    if (root.empty()) {
      continue;
    }
    std::error_code error;
    const auto parent_status = fs::symlink_status(root.parent_path(), error);
    if (error == std::errc::no_such_file_or_directory) {
      error.clear();
    } else if (!error && fs::is_directory(parent_status)) {
      fs::remove_all(root, error);
    } else if (!error) {
      error = std::make_error_code(std::errc::not_a_directory);
    }
    if (error) {
      if (!first_error) {
        first_error = error;
      }
      LOG(ERROR) << "Could not remove publish checkpoint directory " << root
                 << ": " << error.message();
    } else {
      root.clear();
    }
  }
  return first_error;
}

void EmbeddingRocksDB::delete_publish_checkpoint(const std::string& uuid) {
  auto checkpoints = publish_checkpoints_.wlock();
  const auto it = checkpoints->find(uuid);
  if (it == checkpoints->end()) {
    return;
  }
  auto& entry = it->second;
  if (entry.reader_gate != nullptr) {
    const auto gates = publish_reader_gates().wlock();
    TORCH_CHECK(
        entry.reader_gate.use_count() == 1,
        "Cannot delete publish checkpoint ",
        uuid,
        " while a local read-only RocksDB handle is open");
    entry.reader_gate->accepts_readers = false;
  }
  entry.readable = false;
  const auto error = remove_publish_checkpoint_roots(entry);
  TORCH_CHECK(
      !error,
      "Could not delete publish checkpoint ",
      uuid,
      ": ",
      error.message());
  unregister_publish_reader_gate(uuid, entry.reader_gate);
  checkpoints->erase(it);
}

ReadOnlyEmbeddingKVDB::PublishReaderLeases
ReadOnlyEmbeddingKVDB::acquire_publish_reader_leases(
    const std::vector<std::string>& paths) {
  PublishReaderLeases leases;
  for (const auto& path : paths) {
    const auto uuid = publish_checkpoint_uuid_from_path(path);
    if (uuid.empty()) {
      continue;
    }
    const auto gates = publish_reader_gates().rlock();
    const auto it = gates->find(uuid);
    if (it == gates->end()) {
      continue;
    }
    if (const std::shared_ptr<const PublishCheckpointReaderGate> gate =
            it->second.lock()) {
      TORCH_CHECK(
          gate->accepts_readers,
          "Publish checkpoint is not available to open: ",
          uuid);
      if (std::ranges::find(leases, gate) == leases.end()) {
        leases.push_back(gate);
      }
    }
  }
  return leases;
}

void ReadOnlyEmbeddingKVDB::check_checkpoint_open_status(
    const std::string& path,
    const rocksdb::Status& status) {
  if (!status.ok() && !publish_checkpoint_uuid_from_path(path).empty()) {
    TORCH_CHECK(
        false,
        "Could not open read-only publish shard ",
        path,
        ": ",
        status.ToString());
  }
  CHECK(status.ok()) << "Failed to open checkpoint db for read only, error: "
                     << status.ToString();
}

void ReadOnlyEmbeddingKVDB::delete_rocksdb_checkpoint_dir() {
  std::lock_guard<std::mutex> lock(checkpoint_delete_mutex_);
  for (const auto shard : c10::irange(dbs_.size())) {
    const auto& path = rdb_shard_checkpoint_paths_[shard];
    if (!publish_checkpoint_uuid_from_path(path).empty()) {
      continue;
    }
    LOG(INFO) << "removing checkpoint directories: " << path;
    kv_db_utils::remove_dir(path);
  }
}

EmbeddingSnapshotHandleWrapper::EmbeddingSnapshotHandleWrapper(
    const SnapshotHandle* handle,
    std::shared_ptr<EmbeddingRocksDB> db)
    : handle(handle), db(std::move(db)) {}

EmbeddingSnapshotHandleWrapper::~EmbeddingSnapshotHandleWrapper() {
  db->release_snapshot(handle);
}

RocksdbCheckpointHandleWrapper::RocksdbCheckpointHandleWrapper(
    const std::string& checkpoint_uuid,
    std::shared_ptr<EmbeddingRocksDB> db)
    : uuid(checkpoint_uuid), db(std::move(db)) {}

// do not release uuid when RocksdbCheckpointHandleWrapper is destroyed
// subsequent get_active_checkpoint_uuid() calls need to retrieve
// the checkpoint uuid
// RocksdbCheckpointHandleWrapper::~RocksdbCheckpointHandleWrapper() {
//   db->release_checkpoint(uuid);
// }

KVTensorWrapper::KVTensorWrapper(
    std::vector<int64_t> shape,
    int64_t dtype,
    int64_t row_offset,
    const std::optional<c10::intrusive_ptr<EmbeddingSnapshotHandleWrapper>>
        snapshot_handle,
    std::optional<at::Tensor> sorted_indices,
    int64_t width_offset_,
    const std::optional<c10::intrusive_ptr<RocksdbCheckpointHandleWrapper>>
        checkpoint_handle,
    bool read_only,
    bool only_load_weight,
    bool is_plain_kv)
    : db_(nullptr),
      shape_(std::move(shape)),
      row_offset_(row_offset),
      width_offset_(width_offset_),
      read_only_(read_only),
      only_load_weight_(only_load_weight),
      is_plain_kv_(is_plain_kv) {
  TORCH_CHECK(
      !is_plain_kv_ || !sorted_indices.has_value(),
      "A plain-KV checkpoint view cannot have a sparse ID mapping");
  CHECK_GE(width_offset_, 0);
  CHECK_EQ(shape_.size(), 2) << "Only 2D emb tensors are supported";
  options_ = at::TensorOptions()
                 .dtype(static_cast<c10::ScalarType>(dtype))
                 .device(at::kCPU)
                 .layout(at::kStrided);
  if (snapshot_handle.has_value()) {
    snapshot_handle_ = snapshot_handle.value();
  }

  // derive strides details assuming contiguous tensor
  strides_ = std::vector<int64_t>(shape_.size(), 1);
  for (auto dim = shape_.size() - 1; dim > 0; --dim) {
    strides_[dim - 1] = strides_[dim] * shape_[dim];
  }

  if (sorted_indices.has_value()) {
    sorted_indices_ = sorted_indices;
  }
  if (checkpoint_handle.has_value()) {
    checkpoint_handle_ = checkpoint_handle.value();
  }
}

std::string KVTensorWrapper::serialize() const {
  // auto call to_json()
  ssd::json json_serialized = *this;
  return json_serialized.dump();
}

bool KVTensorWrapper::has_stable_checkpoint_snapshot() const {
  // Hard-link views retain the copy path: staging owns their directory
  // cleanup, which can be later than the uploader's lifetime.
  if (readonly_db_ || !snapshot_handle_ || !snapshot_handle_->handle ||
      checkpoint_handle_ || sorted_indices_.has_value() || row_offset_ < 0) {
    return false;
  }
  const auto* db = rocksdb_for_serialization_
      ? rocksdb_for_serialization_.get()
      : dynamic_cast<const EmbeddingRocksDB*>(db_.get());
  return db != nullptr && db == snapshot_handle_->db.get() &&
      db->has_deterministic_cold_rows();
}

void KVTensorWrapper::delete_rocksdb_checkpoint_dir() const {
  std::scoped_lock lock(mtx);
  if (publish_checkpoint_uuid_.has_value()) {
    return;
  }
  if (readonly_db_ != nullptr) {
    LOG(INFO) << "deleting checkpoint dir for " << checkpoint_uuid;
    readonly_db_->delete_rocksdb_checkpoint_dir();
  } else if (db_ != nullptr) {
    auto* db = dynamic_cast<EmbeddingRocksDB*>(db_.get());
    if (db != nullptr) {
      LOG(INFO) << "embedding delete";
      db->delete_rocksdb_checkpoint_dir();
    } else if (rocksdb_for_serialization_ != nullptr) {
      LOG(INFO) << "DRAM_SSD embedding delete via rocksdb_for_serialization_";
      rocksdb_for_serialization_->delete_rocksdb_checkpoint_dir();
    } else {
      LOG(INFO) << "Skipping delete_rocksdb_checkpoint_dir: "
                << "db_ is not EmbeddingRocksDB (likely DRAM backend)";
    }
  }
}

std::optional<KVTensorWrapper::CheckpointMetadata>
KVTensorWrapper::resolve_checkpoint(const EmbeddingRocksDB& db) const {
  if (publish_checkpoint_uuid_.has_value()) {
    return CheckpointMetadata{
        *publish_checkpoint_uuid_,
        db.get_publish_checkpoint_paths(*publish_checkpoint_uuid_)};
  }
  if (checkpoint_handle_ != nullptr) {
    return CheckpointMetadata{
        checkpoint_handle_->uuid, db.get_checkpoints(checkpoint_handle_->uuid)};
  }
  return std::nullopt;
}

std::vector<std::string> KVTensorWrapper::get_kvtensor_serializable_metadata()
    const {
  std::vector<std::string> metadata;
  std::vector<std::string> checkpoint_paths;
  std::string checkpoint_tbe_uuid;
  int64_t checkpoint_num_shards;
  int64_t checkpoint_num_threads;
  int64_t checkpoint_max_D;
  std::string checkpoint_uuid_str;

  auto* db = dynamic_cast<EmbeddingRocksDB*>(db_.get());
  if (db != nullptr) {
    auto checkpoint = resolve_checkpoint(*db);
    if (!checkpoint.has_value()) {
      return metadata;
    }
    checkpoint_paths = std::move(checkpoint->paths);
    checkpoint_tbe_uuid = db->get_tbe_uuid();
    checkpoint_num_shards = db->num_shards();
    checkpoint_num_threads = db->num_threads();
    checkpoint_max_D = db->get_max_D();
    checkpoint_uuid_str = std::move(checkpoint->uuid);
  } else if (readonly_db_ != nullptr) {
    checkpoint_paths = readonly_db_->get_rdb_shard_checkpoint_paths();
    checkpoint_tbe_uuid = readonly_db_->get_tbe_uuid();
    checkpoint_num_shards = readonly_db_->num_shards();
    checkpoint_num_threads = readonly_db_->num_threads();
    checkpoint_max_D = readonly_db_->get_max_D();
    checkpoint_uuid_str = checkpoint_uuid;
  } else {
    // No valid db, return empty metadata
    return metadata;
  }
  metadata.push_back(std::to_string(checkpoint_paths.size()));
  for (const auto& path : checkpoint_paths) {
    metadata.push_back(path);
  }
  metadata.push_back(checkpoint_tbe_uuid);
  metadata.push_back(std::to_string(checkpoint_num_shards));
  metadata.push_back(std::to_string(checkpoint_num_threads));
  metadata.push_back(std::to_string(checkpoint_max_D));
  metadata.push_back(std::to_string(row_offset_));
  CHECK_EQ(shape_.size(), 2);
  metadata.push_back(std::to_string(shape_[0]));
  metadata.push_back(std::to_string(shape_[1]));
  metadata.push_back(
      std::to_string(static_cast<int64_t>(options_.dtype().toScalarType())));
  metadata.push_back(checkpoint_uuid_str);
  if (is_plain_kv_) {
    metadata.emplace_back("plain_kv");
  }
  return metadata;
}

std::string KVTensorWrapper::logs() const {
  std::stringstream ss;
  if (db_) {
    CHECK(readonly_db_ == nullptr) << "rdb logs, ro_rdb must be nullptr";
    ss << "from ckpt paths: " << '\n';
    // Required to cast as the KVTensorWrapper.db_ is a pointer for the
    // EmbeddingKVDB class which is inherited by the EmbeddingRocksDB class
    auto* db = dynamic_cast<EmbeddingRocksDB*>(db_.get());
    TORCH_CHECK(db != nullptr, "RocksDB is required for checkpoint logs");
    const auto checkpoint = resolve_checkpoint(*db);
    TORCH_CHECK(checkpoint.has_value(), "No RocksDB checkpoint is attached");
    const auto& ckpts = checkpoint->paths;
    for (size_t i = 0; i < ckpts.size(); i++) {
      ss << "  shard:" << i << ", ckpt_path:" << ckpts[i] << '\n';
    }
    ss << "  tbe_uuid: " << db->get_tbe_uuid() << '\n';
    ss << "  num_shards: " << db->num_shards() << '\n';
    ss << "  num_threads: " << db->num_threads() << '\n';
    ss << "  max_D: " << db->get_max_D() << '\n';
    ss << "  row_offset: " << row_offset_ << '\n';
    ss << "  shape: " << shape_ << '\n';
    ss << "  dtype: " << static_cast<int64_t>(options_.dtype().toScalarType())
       << '\n';
    ss << "  checkpoint_uuid: " << checkpoint->uuid << '\n';
  } else {
    CHECK(readonly_db_) << "ro_rdb logs, ro_rdb must be valid";
    ss << "from ckpt paths: " << '\n';
    auto* db = dynamic_cast<ReadOnlyEmbeddingKVDB*>(readonly_db_.get());
    auto readonly_checkpoint_paths = db->get_rdb_shard_checkpoint_paths();
    for (size_t i = 0; i < readonly_checkpoint_paths.size(); i++) {
      ss << "  shard:" << i << ", ckpt_path:" << readonly_checkpoint_paths[i]
         << '\n';
    }
    ss << "  tbe_uuid: " << db->get_tbe_uuid() << '\n';
    ss << "  num_shards: " << db->num_shards() << '\n';
    ss << "  num_threads: " << db->num_threads() << '\n';
    ss << "  max_D: " << db->get_max_D() << '\n';
    ss << "  row_offset: " << row_offset_ << '\n';
    ss << "  shape: " << shape_ << '\n';
    ss << "  dtype: " << static_cast<int64_t>(options_.dtype().toScalarType())
       << '\n';
    ss << "  checkpoint_uuid: " << checkpoint_uuid << '\n';
  }
  return ss.str();
}

void KVTensorWrapper::deserialize(const std::string& serialized) {
  ssd::json json_serialized = ssd::json::parse(serialized);
  from_json(json_serialized, *this);
}

KVTensorWrapper::KVTensorWrapper(const std::string& serialized) {
  deserialize(serialized);
}

void KVTensorWrapper::set_embedding_rocks_dp_wrapper(
    c10::intrusive_ptr<EmbeddingRocksDBWrapper> db) {
  TORCH_CHECK(
      !publish_checkpoint_uuid_.has_value(),
      "Cannot change the backend of a publish checkpoint view");
  db_ = db->impl_;
}

void KVTensorWrapper::set_publish_checkpoint_uuid(std::string uuid) {
  const auto* db = dynamic_cast<EmbeddingRocksDB*>(db_.get());
  TORCH_CHECK(
      db != nullptr && readonly_db_ == nullptr,
      "Attach the live EmbeddingRocksDBWrapper before binding a publish checkpoint");
  TORCH_CHECK(
      checkpoint_handle_ == nullptr,
      "Cannot mix a publish checkpoint UUID with a legacy checkpoint handle");
  // Validate now, and resolve again at serialization to reject a deleted UUID.
  db->get_publish_checkpoint_paths(uuid);
  publish_checkpoint_uuid_ = std::move(uuid);
}

void KVTensorWrapper::set_dram_db_wrapper(
    c10::intrusive_ptr<kv_mem::DramKVEmbeddingCacheWrapper> db) {
  TORCH_CHECK(
      !publish_checkpoint_uuid_.has_value(),
      "Cannot change the backend of a publish checkpoint view");
  db_ = db->impl_;
}

void KVTensorWrapper::set_dram_ssd_db_wrapper(
    c10::intrusive_ptr<kv_mem::DramSsdKVEmbeddingCacheWrapper> db) {
  TORCH_CHECK(
      !publish_checkpoint_uuid_.has_value(),
      "Cannot change the backend of a publish checkpoint view");
  db_ = db->impl_;
  rocksdb_for_serialization_ = db->rocksdb_impl_;
  LOG(INFO) << "[DRAM_SSD] set_dram_ssd_db_wrapper: db_=" << db_.get()
            << ", rocksdb_for_serialization_="
            << rocksdb_for_serialization_.get();
}

void KVTensorWrapper::logss() {
  if (snapshot_handle_) {
    XLOG(INFO) << "snapshot_handle_ is valid";
  } else {
    XLOG(INFO) << "snapshot_handle_ is nullptr";
  }
  if (checkpoint_handle_) {
    XLOG(INFO) << "checkpoint_handle_ is valid";
  } else {
    XLOG(INFO) << "checkpoint_handle_ is nullptr";
  }
  XLOG(INFO) << "db_ is valid: " << (db_ != nullptr);
  XLOG(INFO) << "readonly_db_ is valid: " << (readonly_db_ != nullptr);
  XLOG(INFO) << "read_only_: " << read_only_;
}
c10::intrusive_ptr<KVTensorWrapper> KVTensorWrapper::fp16_publish_view() const {
  if (!db_ || !is_int8_rows(*db_, options_) ||
      !db_->get_backend_return_whole_row() || width_offset_ != 0) {
    return nullptr;
  }
  TORCH_CHECK(
      shape_[1] == db_->get_raw_row_bytes(),
      "Publishing requires complete raw rows, including metadata and tail");
  auto view = c10::make_intrusive<KVTensorWrapper>(
      std::vector<int64_t>{
          shape_[0], db_->get_max_D() + db_->get_metaheader_width_in_front()},
      static_cast<int64_t>(at::kHalf),
      row_offset_,
      snapshot_handle_,
      sorted_indices_,
      0,
      checkpoint_handle_,
      /*read_only=*/true);
  view->db_ = db_;
  view->rocksdb_for_serialization_ = rocksdb_for_serialization_;
  view->publish_checkpoint_uuid_ = publish_checkpoint_uuid_;
  return view;
}

bool KVTensorWrapper::stores_raw_rows() const {
  return db_ && db_->get_raw_row_bytes() > 0;
}

bool KVTensorWrapper::has_raw_publish_rows() const {
  return db_ && is_int8_rows(*db_, options_) &&
      db_->get_backend_return_whole_row() && width_offset_ == 0 &&
      shape_[1] == db_->get_raw_row_bytes();
}

at::Tensor KVTensorWrapper::decode_raw_rows_to_publish(
    const at::Tensor& raw_rows) const {
  TORCH_CHECK(
      has_raw_publish_rows(),
      "This wrapper does not read complete raw rows with a publish view");
  return db_->decode_raw_rows(raw_rows);
}

bool KVTensorWrapper::publish_view_decodes_from_raw_rows() const {
  return publish_view_inexact_rows() == 0;
}

std::optional<int64_t> KVTensorWrapper::publish_view_inexact_rows() const {
  if (!has_raw_publish_rows()) {
    return std::nullopt;
  }
  return db_->raw_rows_inexact_rows();
}

int64_t KVTensorWrapper::publish_view_inexact_writes() const {
  return db_ ? db_->raw_rows_inexact_writes() : 0;
}

at::Tensor KVTensorWrapper::narrow(int64_t dim, int64_t start, int64_t length) {
  CHECK_EQ(dim, 0) << "Only narrow on dim 0 is supported";
  if (db_) {
    CHECK_TRUE(db_ != nullptr);
    CHECK_GE(max_row_width(*db_, options_), shape_[1]);
    TORCH_CHECK(
        (snapshot_handle_ != nullptr) ==
            (std::dynamic_pointer_cast<EmbeddingRocksDB>(db_) != nullptr ||
             rocksdb_for_serialization_ != nullptr),
        "snapshot handler must be valid for rocksdb (incl. DRAM_SSD) and nullptr for emb kvdb");
    if (!sorted_indices_.has_value()) {
      auto t = at::empty(c10::IntArrayRef({length, shape_[1]}), options_);
      db_->get_range_from_snapshot(
          t,
          start + row_offset_,
          length,
          snapshot_handle_ != nullptr ? snapshot_handle_->handle : nullptr,
          width_offset_,
          shape_[1]);
      CHECK(t.is_contiguous());
      return t;
    } else {
      at::Tensor sliced_ids = sorted_indices_.value()
                                  .slice(0, start, start + length)
                                  .to(at::ScalarType::Long)
                                  .reshape({-1});
      auto weights = get_weights_by_ids(sliced_ids);

      if (db_->get_backend_return_whole_row() && width_offset_ == 0) {
        // backend returns whole row, so we need to replace the first 8 bytes
        // with the sliced_ids
        replace_weights_id(weights, sliced_ids);
      }
      return weights;
    }
  } else {
    CHECK(readonly_db_)
        << "ReadOnlyEmbeddingKVDB pointer must be valid to read tensor";
    CHECK_GE(readonly_db_->get_max_D(), shape_[1]);
    CHECK_EQ(width_offset_, 0)
        << "Width offset must be 0 for ro_rdb because the functionality is not supported yet";
    auto t = at::empty(c10::IntArrayRef({length, shape_[1]}), options_);
    readonly_db_->get_range_from_rdb_checkpoint(
        t, start + row_offset_, length, width_offset_);
    // TBE may have multiple embeddings in one table padded to max D
    // narrow to the actual shape here before returning
    return t.narrow(1, 0, shape_[1]);
  }
}

void KVTensorWrapper::set_range(
    int64_t dim,
    const int64_t start,
    const int64_t length,
    at::Tensor& weights) {
  if (read_only_) {
    XLOG(INFO) << "KVTensorWrapper is read only, set_range() is no-op";
    return;
  }
  // Mutex lock for disabling concurrent writes to the same KVTensor
  std::scoped_lock lock(mtx);
  CHECK_EQ(weights.device(), at::kCPU);
  TORCH_CHECK(weights.dim() == 2, "weights must be a 2D tensor");
  TORCH_CHECK(weights.is_contiguous(), "weights must be contiguous");
  TORCH_CHECK(start >= 0, "start must be non-negative");
  TORCH_CHECK(length >= 0, "length must be non-negative");
  TORCH_CHECK(
      start <= shape_[0] && length <= shape_[0] - start,
      "requested range must fit within the tensor");
  TORCH_CHECK(
      weights.size(0) == length,
      "weights row count must equal the requested range length");
  CHECK(db_) << "EmbeddingRocksDB must be a valid pointer to call set_range";
  CHECK_EQ(dim, 0) << "Only set_range on dim 0 is supported";
  CHECK_TRUE(db_ != nullptr);
  if (!only_load_weight_) {
    CHECK_GE(max_row_width(*db_, options_), shape_[1]);
  }
  if (length == 0) {
    return;
  }

  if (is_int8_rows(*db_, options_)) {
    set_raw_rows(weights, ids_in_checkpoint(weights));
    return;
  }
  TORCH_CHECK(
      weights.scalar_type() != at::kByte || options_.dtype() == at::kByte,
      "uint8 checkpoint rows require a uint8 KV tensor");

  if (db_->get_backend_return_whole_row()) {
    const int64_t whole_row_width =
        db_->get_metaheader_width_in_front() + db_->get_max_D();
    auto rows_to_restore = weights;
    if (only_load_weight_ && weights.size(1) > whole_row_width) {
      rows_to_restore = weights.narrow(1, 0, whole_row_width).contiguous();
    }
    TORCH_CHECK(
        rows_to_restore.size(1) <= whole_row_width,
        "checkpoint row width exceeds whole-row KV storage width");
    auto checkpoint_view_ids = ids_in_checkpoint(rows_to_restore);
    const auto present_rows = rows_present_in_checkpoint(
        rows_to_restore, db_->get_metaheader_width_in_front());
    rows_to_restore = rows_to_restore.index_select(0, present_rows);
    checkpoint_view_ids = checkpoint_view_ids.index_select(0, present_rows);
    if (checkpoint_view_ids.numel() == 0) {
      return;
    }
    auto storage_ids =
        storage_ids_from_view_ids(checkpoint_view_ids, row_offset_);
    auto whole_rows = prepare_whole_row_weights(
        rows_to_restore,
        storage_ids,
        db_->get_metaheader_width_in_front(),
        db_->get_max_D(),
        true);
    db_->set_kv_to_storage(storage_ids, whole_rows);
    return;
  }

  int pad_right =
      db_->get_max_D() + db_->get_metaheader_width_in_front() - weights.size(1);
  if (pad_right == 0) {
    db_->set_range_to_storage(weights, start + row_offset_, length);
  } else if (pad_right < 0 && only_load_weight_) {
    int64_t cut_dim = db_->get_max_D() + db_->get_metaheader_width_in_front();
    at::Tensor new_weights = weights.narrow(1, 0, cut_dim).contiguous();
    db_->set_range_to_storage(new_weights, start + row_offset_, length);
  } else {
    std::vector<int64_t> padding = {0, pad_right, 0, 0};
    auto padded_weights = torch::constant_pad_nd(weights, padding, 0);
    CHECK_EQ(
        db_->get_max_D() + db_->get_metaheader_width_in_front(),
        padded_weights.size(1));
    db_->set_range_to_storage(padded_weights, start + row_offset_, length);
  }
}

void KVTensorWrapper::set_weights_and_ids(
    const at::Tensor& weights,
    const at::Tensor& ids) {
  set_weights_and_ids_impl(weights, ids, false);
}

void KVTensorWrapper::set_prefixed_weights_and_ids(
    const at::Tensor& weights,
    const at::Tensor& ids) {
  set_weights_and_ids_impl(weights, ids, true);
}

void KVTensorWrapper::set_weights_and_ids_impl(
    const at::Tensor& input_weights,
    const at::Tensor& ids,
    const bool weights_include_metadata) {
  if (read_only_) {
    XLOG(INFO)
        << "KVTensorWrapper is read only, set_weights_and_ids() is no-op";
    return;
  }
  CHECK_EQ(input_weights.device(), at::kCPU);
  const auto weights = input_weights.contiguous();
  TORCH_CHECK(ids.device().is_cpu(), "ids must be a CPU tensor");
  TORCH_CHECK(weights.dim() == 2, "weights must be a 2D tensor");
  TORCH_CHECK(weights.is_contiguous(), "weights must be contiguous");
  TORCH_CHECK(
      ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong,
      "ids must have dtype int32 or int64");
  TORCH_CHECK(
      ids.dim() == 1 || (ids.dim() == 2 && ids.size(1) == 1),
      "ids must have shape [N] or [N, 1]");
  CHECK_TRUE(db_ != nullptr);
  std::scoped_lock lock(mtx);
  TORCH_CHECK(
      ids.numel() == weights.size(0),
      "ids and weights must have the same number of rows");
  if (!is_int8_rows(*db_, options_) || !only_load_weight_) {
    CHECK_GE(max_row_width(*db_, options_), shape_[1]);
  }
  auto checkpoint_view_ids =
      ids.to(at::ScalarType::Long).reshape({-1}).contiguous();
  if (is_int8_rows(*db_, options_)) {
    set_raw_rows(weights, checkpoint_view_ids);
    return;
  }
  TORCH_CHECK(
      weights.scalar_type() != at::kByte || options_.dtype() == at::kByte,
      "uint8 checkpoint rows require a uint8 KV tensor");
  if (db_->get_backend_return_whole_row()) {
    const int64_t metadata_width = db_->get_metaheader_width_in_front();
    if (!weights_include_metadata) {
      TORCH_CHECK(
          weights.size(1) <= db_->get_max_D(),
          "payload row width exceeds the supported embedding width");
      auto payload = torch::constant_pad_nd(
          weights, {0, db_->get_max_D() - weights.size(1), 0, 0}, 0);
      auto storage_ids =
          storage_ids_from_view_ids(checkpoint_view_ids, row_offset_);
      auto count = at::tensor({storage_ids.numel()}, at::ScalarType::Long);
      db_->set_kv_db_async(
             storage_ids, payload, count, kv_db::RocksdbWriteMode::STREAM)
          .get();
      return;
    }
    auto rows_to_restore = weights;
    if (weights_include_metadata) {
      auto embedded_view_ids = ids_in_checkpoint(weights);
      const auto present_rows =
          rows_present_in_checkpoint(weights, metadata_width);
      rows_to_restore = weights.index_select(0, present_rows);
      checkpoint_view_ids = checkpoint_view_ids.index_select(0, present_rows);
      embedded_view_ids = embedded_view_ids.index_select(0, present_rows);
      if (checkpoint_view_ids.numel() == 0) {
        return;
      }
      TORCH_CHECK(
          at::equal(checkpoint_view_ids, embedded_view_ids),
          "caller-provided checkpoint view IDs must match embedded row IDs");
    }
    auto storage_ids =
        storage_ids_from_view_ids(checkpoint_view_ids, row_offset_);
    auto whole_rows = prepare_whole_row_weights(
        rows_to_restore,
        storage_ids,
        metadata_width,
        db_->get_max_D(),
        weights_include_metadata);
    db_->set_kv_to_storage(storage_ids, whole_rows);
    return;
  }
  TORCH_CHECK(
      !weights_include_metadata,
      "metadata-prefixed weights require a whole-row backend");
  int pad_right =
      db_->get_max_D() + db_->get_metaheader_width_in_front() - weights.size(1);
  auto storage_ids =
      storage_ids_from_view_ids(checkpoint_view_ids, row_offset_);
  if (pad_right == 0) {
    db_->set_kv_to_storage(storage_ids, weights);
  } else {
    std::vector<int64_t> padding = {0, pad_right, 0, 0};
    auto padded_weights = torch::constant_pad_nd(weights, padding, 0);
    CHECK_EQ(
        db_->get_max_D() + db_->get_metaheader_width_in_front(),
        padded_weights.size(1));
    db_->set_kv_to_storage(storage_ids, padded_weights);
  }
}

void KVTensorWrapper::set_raw_rows(
    const at::Tensor& rows,
    const at::Tensor& view_ids) {
  TORCH_CHECK(
      rows.scalar_type() == at::kByte && rows.size(1) == shape_[1],
      "INT8 rows must be uint8 with ",
      shape_[1],
      " bytes per row");
  const auto present_rows =
      rows_present_in_checkpoint(rows, sizeof(FixedBlockPool::MetaHeader));
  if (present_rows.numel() == 0) {
    return;
  }
  auto raw_rows = rows.index_select(0, present_rows);
  const auto checkpoint_view_ids = view_ids.index_select(0, present_rows);
  TORCH_CHECK(
      at::equal(checkpoint_view_ids, ids_in_checkpoint(raw_rows)),
      "caller-provided checkpoint view IDs must match embedded row IDs");
  const auto storage_ids =
      storage_ids_from_view_ids(checkpoint_view_ids, row_offset_);
  replace_weights_id(raw_rows, storage_ids);
  db_->set_kv_to_storage(storage_ids, raw_rows);
}

void to_json(ssd::json& j, const KVTensorWrapper& kvt) {
  // Required to cast as the KVTensorWrapper.db_ is a pointer for the
  // EmbeddingKVDB class which is inherited by the EmbeddingRocksDB class
  std::shared_ptr<EmbeddingRocksDB> db =
      std::dynamic_pointer_cast<EmbeddingRocksDB>(kvt.db_);

  std::vector<std::string> rdb_shard_checkpoint_paths;
  std::string tbe_uuid;
  int64_t num_shards;
  int64_t num_threads;
  int64_t max_D;
  std::string checkpoint_uuid_str;

  if (db != nullptr) {
    // Use EmbeddingRocksDB for serialization
    if (auto checkpoint = kvt.resolve_checkpoint(*db)) {
      rdb_shard_checkpoint_paths = std::move(checkpoint->paths);
      checkpoint_uuid_str = std::move(checkpoint->uuid);
    }
    tbe_uuid = db->get_tbe_uuid();
    num_shards = db->num_shards();
    num_threads = db->num_threads();
    max_D = db->get_max_D();
  } else if (kvt.readonly_db_ != nullptr) {
    // Fallback to ReadOnlyEmbeddingKVDB for serialization
    rdb_shard_checkpoint_paths =
        kvt.readonly_db_->get_rdb_shard_checkpoint_paths();
    tbe_uuid = kvt.readonly_db_->get_tbe_uuid();
    num_shards = kvt.readonly_db_->num_shards();
    num_threads = kvt.readonly_db_->num_threads();
    max_D = kvt.readonly_db_->get_max_D();
    checkpoint_uuid_str = kvt.checkpoint_uuid;
  } else {
    TORCH_CHECK(
        false,
        "KVTensorWrapper has no valid db_ or readonly_db_ for serialization");
  }

  j = ssd::json{
      {"rdb_shard_checkpoint_paths", rdb_shard_checkpoint_paths},
      {"tbe_uuid", tbe_uuid},
      {"num_shards", num_shards},
      {"num_threads", num_threads},
      {"max_D", max_D},
      {"row_offset", kvt.row_offset_},
      {"shape", kvt.shape_},
      {"dtype", static_cast<int64_t>(kvt.options_.dtype().toScalarType())},
      {"checkpoint_uuid", checkpoint_uuid_str},
      {"width_offset", kvt.width_offset_}};
  if (kvt.is_plain_kv_) {
    j["is_plain_kv"] = true;
  }
}

void from_json(const ssd::json& j, KVTensorWrapper& kvt) {
  std::vector<std::string> rdb_shard_checkpoint_paths;
  std::string tbe_uuid;
  int64_t num_shards;
  int64_t num_threads;
  int64_t max_D;
  int64_t dtype;
  int64_t width_offset;
  j.at("rdb_shard_checkpoint_paths").get_to(rdb_shard_checkpoint_paths);
  j.at("tbe_uuid").get_to(tbe_uuid);
  j.at("num_shards").get_to(num_shards);
  j.at("num_threads").get_to(num_threads);
  j.at("max_D").get_to(max_D);
  j.at("dtype").get_to(dtype);
  j.at("width_offset").get_to(width_offset);
  // Legacy payloads do not distinguish dense rows from sparse ID views.
  kvt.is_plain_kv_ = j.value("is_plain_kv", false);

  // initialize ro rdb during KV tensor deserialization
  // one rdb checkpoint is related to # tables of KVT, this way each KVT will
  // hold their own rdb instance link to the same checkpoint during
  // destruction, they will delete the same checkpoint, but since ckpt path
  // has been opened during ro rdb init, OS will not delete the file until all
  // file handles are closed
  kvt.readonly_db_ = std::make_shared<ReadOnlyEmbeddingKVDB>(
      rdb_shard_checkpoint_paths,
      tbe_uuid,
      num_shards,
      num_threads,
      max_D,
      /*cache_size=*/0,
      kvt.is_plain_kv_);
  j.at("checkpoint_uuid").get_to(kvt.checkpoint_uuid);
  j.at("row_offset").get_to(kvt.row_offset_);
  j.at("shape").get_to(kvt.shape_);
  j.at("width_offset").get_to(kvt.width_offset_);
  kvt.options_ = at::TensorOptions()
                     .dtype(static_cast<at::ScalarType>(dtype))
                     .device(at::kCPU)
                     .layout(at::kStrided);
}

at::Tensor KVTensorWrapper::get_weights_by_ids(const at::Tensor& ids) {
  CHECK_TRUE(db_ != nullptr);
  CHECK_GE(max_row_width(*db_, options_), shape_[1]);
  CHECK_GE(max_row_width(*db_, options_), shape_[1] + width_offset_);
  TORCH_CHECK(
      (snapshot_handle_ != nullptr) ==
          (std::dynamic_pointer_cast<EmbeddingRocksDB>(db_) != nullptr ||
           rocksdb_for_serialization_ != nullptr),
      "snapshot handler must be valid for rocksdb (incl. DRAM_SSD) and nullptr for emb kvdb");
  auto weights =
      at::empty(c10::IntArrayRef({ids.size(0), shape_[1]}), options_);
  auto linearized_ids =
      ids.to(at::ScalarType::Long).reshape({-1}) + row_offset_;
  db_->get_kv_from_storage_by_snapshot(
      linearized_ids,
      weights,
      snapshot_handle_ != nullptr ? snapshot_handle_->handle : nullptr,
      width_offset_,
      shape_[1]);
  CHECK(weights.is_contiguous());
  return weights;
}

c10::IntArrayRef KVTensorWrapper::sizes() {
  return shape_;
}

c10::IntArrayRef KVTensorWrapper::strides() {
  return strides_;
}

c10::ScalarType KVTensorWrapper::dtype() {
  return options_.dtype().toScalarType();
}

std::string_view KVTensorWrapper::dtype_str() {
  return scalarTypeToTypeMeta(dtype()).name();
}

c10::Device KVTensorWrapper::device() {
  return options_.device();
}

std::string KVTensorWrapper::device_str() {
  return device().str();
}

std::string KVTensorWrapper::layout_str() {
  std::ostringstream oss;
  oss << options_.layout();
  return oss.str();
}
} // namespace ssd

// Factory function to create KVTensorWrapper from serialized JSON string
c10::intrusive_ptr<ssd::KVTensorWrapper>
create_kv_tensor_wrapper_from_serialized(const std::string& serialized) {
  return c10::make_intrusive<ssd::KVTensorWrapper>(serialized);
}

namespace {

auto feature_evict_config =
    torch::class_<kv_mem::FeatureEvictConfig>("fbgemm", "FeatureEvictConfig")
        .def(
            torch::init<
                int64_t,
                int64_t,
                std::optional<int64_t>,
                std::optional<int64_t>,
                std::optional<std::vector<int64_t>>,
                std::optional<std::vector<int64_t>>,
                std::optional<std::vector<double>>,
                std::optional<std::vector<double>>,
                std::optional<std::vector<int64_t>>,
                std::optional<std::vector<int64_t>>,
                std::optional<std::vector<int8_t>>,
                std::optional<std::vector<double>>,
                std::optional<std::vector<int64_t>>,
                std::optional<double>,
                std::optional<int64_t>,
                int64_t,
                int64_t,
                int64_t,
                bool,
                std::optional<int64_t>>(),
            "",
            {
                torch::arg("trigger_mode"),
                torch::arg("trigger_strategy"),
                torch::arg("trigger_step_interval") = std::nullopt,
                torch::arg("mem_util_threshold_in_GB") = std::nullopt,
                torch::arg("ttls_in_mins") = std::nullopt,
                torch::arg("counter_thresholds") = std::nullopt,
                torch::arg("counter_decay_rates") = std::nullopt,
                torch::arg("feature_score_counter_decay_rates") = std::nullopt,
                torch::arg("training_id_eviction_trigger_count") = std::nullopt,
                torch::arg("training_id_keep_count") = std::nullopt,
                torch::arg(
                    "enable_eviction_for_feature_score_eviction_policy") =
                    std::nullopt,
                torch::arg("l2_weight_thresholds") = std::nullopt,
                torch::arg("embedding_dims") = std::nullopt,
                torch::arg("threshold_calculation_bucket_stride") = 0.2,
                torch::arg("threshold_calculation_bucket_num") = 1000000,
                torch::arg("interval_for_insufficient_eviction_s") = 600,
                torch::arg("interval_for_sufficient_eviction_s") = 60,
                torch::arg("interval_for_feature_statistics_decay_s") =
                    24 * 3600,
                torch::arg("enable_ssd_writeback") = false,
                torch::arg("free_mem_threshold_gb") = std::nullopt,
            });

auto embedding_snapshot_handle_wrapper =
    torch::class_<EmbeddingSnapshotHandleWrapper>(
        "fbgemm",
        "EmbeddingSnapshotHandleWrapper");

auto rocksdb_checkpoint_handle_wrapper =
    torch::class_<RocksdbCheckpointHandleWrapper>(
        "fbgemm",
        "RocksdbCheckpointHandleWrapper");

auto embedding_rocks_db_wrapper =
    torch::class_<EmbeddingRocksDBWrapper>("fbgemm", "EmbeddingRocksDBWrapper")
        .def(
            torch::init<
                std::string,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                double,
                double,
                int64_t,
                int64_t,
                bool,
                int64_t,
                int64_t,
                bool,
                bool,
                int64_t,
                int64_t,
                std::vector<std::string>,
                std::vector<int64_t>,
                std::vector<int64_t>,
                std::optional<at::Tensor>,
                std::optional<at::Tensor>,
                int64_t,
                bool,
                bool,
                int64_t,
                int64_t>(),
            "",
            {
                torch::arg("path"),
                torch::arg("num_shards"),
                torch::arg("num_threads"),
                torch::arg("memtable_flush_period"),
                torch::arg("memtable_flush_offset"),
                torch::arg("l0_files_per_compact"),
                torch::arg("max_D"),
                torch::arg("rate_limit_mbps"),
                torch::arg("size_ratio"),
                torch::arg("compaction_ratio"),
                torch::arg("write_buffer_size"),
                torch::arg("max_write_buffer_num"),
                torch::arg("uniform_init_lower"),
                torch::arg("uniform_init_upper"),
                torch::arg("row_storage_bitwidth"),
                torch::arg("cache_size"),
                torch::arg("use_passed_in_path") = true,
                torch::arg("tbe_unique_id") = 0,
                torch::arg("l2_cache_size_gb") = 0,
                torch::arg("enable_async_update") = true,
                torch::arg("enable_raw_embedding_streaming") = false,
                torch::arg("res_store_shards") = 0,
                torch::arg("res_server_port") = 0,
                torch::arg("table_names") = torch::List<std::string>(),
                torch::arg("table_offsets") = torch::List<int64_t>(),
                torch::arg("table_sizes") = torch::List<int64_t>(),
                torch::arg("table_dims") = std::nullopt,
                torch::arg("hash_size_cumsum") = std::nullopt,
                torch::arg("flushing_block_size") = 2000000000 /* 2GB */,
                torch::arg("disable_random_init") = false,
                torch::arg("enable_blob_db") = false,
                torch::arg("stats_dump_period_sec") = 600,
                torch::arg("info_log_level") = -1,
            })
        .def(
            "set_cuda",
            &EmbeddingRocksDBWrapper::set_cuda,
            "",
            {
                torch::arg("indices"),
                torch::arg("weights"),
                torch::arg("count"),
                torch::arg("timestep"),
                torch::arg("is_bwd") = false,
            })
        .def(
            "set_feature_score_metadata_cuda",
            &EmbeddingRocksDBWrapper::set_feature_score_metadata_cuda,
            "",
            {
                torch::arg("indices"),
                torch::arg("count"),
                torch::arg("engage_rates"),
            })
        .def(
            "set_embedding_cache_enrich_query_id_cuda",
            &EmbeddingRocksDBWrapper::set_embedding_cache_enrich_query_id_cuda,
            "",
            {
                torch::arg("hashed_indices"),
                torch::arg("unhashed_indices"),
                torch::arg("count"),
            })
        .def(
            "stream_cuda",
            &EmbeddingRocksDBWrapper::stream_cuda,
            "",
            {
                torch::arg("indices"),
                torch::arg("weights"),
                torch::arg("count"),
                torch::arg("blocking_tensor_copy"),
            })
        .def(
            "set_backend_return_whole_row",
            &EmbeddingRocksDBWrapper::set_backend_return_whole_row,
            "",
            {
                torch::arg("backend_return_whole_row"),
            })
        .def(
            "trigger_feature_evict",
            &EmbeddingRocksDBWrapper::trigger_feature_evict)
        .def("is_evicting", &EmbeddingRocksDBWrapper::is_evicting)
        .def("stream_sync_cuda", &EmbeddingRocksDBWrapper::stream_sync_cuda)
        .def("get_cuda", &EmbeddingRocksDBWrapper::get_cuda)
        .def("compact", &EmbeddingRocksDBWrapper::compact)
        .def("flush", &EmbeddingRocksDBWrapper::flush)
        .def("get_mem_usage", &EmbeddingRocksDBWrapper::get_mem_usage)
        .def(
            "get_rocksdb_io_duration",
            &EmbeddingRocksDBWrapper::get_rocksdb_io_duration)
        .def("get_l2cache_perf", &EmbeddingRocksDBWrapper::get_l2cache_perf)
        .def(
            "get_l2_cache_hit_rate",
            &EmbeddingRocksDBWrapper::get_l2_cache_hit_rate)
        .def("set", &EmbeddingRocksDBWrapper::set)
        .def("set_kv_to_storage", &EmbeddingRocksDBWrapper::set_kv_to_storage)
        .def(
            "set_range_to_storage",
            &EmbeddingRocksDBWrapper::set_range_to_storage)
        .def("toggle_compaction", &EmbeddingRocksDBWrapper::toggle_compaction)
        .def(
            "is_auto_compaction_enabled",
            &EmbeddingRocksDBWrapper::is_auto_compaction_enabled)
        .def(
            "get",
            &EmbeddingRocksDBWrapper::get,
            "",
            {
                torch::arg("indices"),
                torch::arg("weights"),
                torch::arg("count"),
                torch::arg("sleep_ms") = 0,
            })
        .def("reset_l2_cache", &EmbeddingRocksDBWrapper::reset_l2_cache)
        .def(
            "wait_util_filling_work_done",
            &EmbeddingRocksDBWrapper::wait_util_filling_work_done)
        .def("create_snapshot", &EmbeddingRocksDBWrapper::create_snapshot)
        .def("release_snapshot", &EmbeddingRocksDBWrapper::release_snapshot)
        .def("get_snapshot_id", &EmbeddingRocksDBWrapper::get_snapshot_id)
        .def(
            "is_valid_snapshot_id",
            &EmbeddingRocksDBWrapper::is_valid_snapshot_id)
        .def(
            "set_active_snapshot",
            &EmbeddingRocksDBWrapper::set_active_snapshot)
        .def(
            "clear_active_snapshot",
            &EmbeddingRocksDBWrapper::clear_active_snapshot)
        .def(
            "has_active_snapshot",
            &EmbeddingRocksDBWrapper::has_active_snapshot)
        .def(
            "get_active_snapshot_read_count",
            &EmbeddingRocksDBWrapper::get_active_snapshot_read_count)
        .def(
            "invalidate_l2_cache",
            &EmbeddingRocksDBWrapper::invalidate_l2_cache)
        .def(
            "delete_rocksdb_checkpoint_dir",
            &EmbeddingRocksDBWrapper::delete_rocksdb_checkpoint_dir)
        .def("get_snapshot_count", &EmbeddingRocksDBWrapper::get_snapshot_count)
        .def(
            "get_keys_in_range_by_snapshot",
            &EmbeddingRocksDBWrapper::get_keys_in_range_by_snapshot)
        .def(
            "get_kv_zch_eviction_metadata_by_snapshot",
            &EmbeddingRocksDBWrapper::get_kv_zch_eviction_metadata_by_snapshot)
        .def(
            "create_rocksdb_hard_link_snapshot",
            &EmbeddingRocksDBWrapper::create_rocksdb_hard_link_snapshot)
        .def(
            "create_publish_checkpoint",
            &EmbeddingRocksDBWrapper::create_publish_checkpoint)
        .def(
            "delete_publish_checkpoint",
            &EmbeddingRocksDBWrapper::delete_publish_checkpoint,
            "",
            {torch::arg("uuid")})
        .def(
            "get_active_checkpoint_uuid",
            &EmbeddingRocksDBWrapper::get_active_checkpoint_uuid);

auto enrichment_config =
    torch::class_<kv_mem::EnrichmentConfig>("fbgemm", "EnrichmentConfig")
        .def(
            torch::init<
                int64_t,
                std::string,
                std::string,
                int64_t,
                int64_t,
                std::string,
                std::string,
                std::string,
                std::string,
                std::string,
                int64_t,
                int64_t,
                std::string,
                std::string,
                int64_t,
                int64_t,
                int64_t,
                std::string,
                std::string,
                int64_t,
                std::string,
                std::vector<std::string>>(),
            "",
            {
                torch::arg("enrichment_type"),
                torch::arg("provider_name"),
                torch::arg("client_id"),
                torch::arg("enrichment_dim"),
                torch::arg("response_format"),
                torch::arg("opentab_tier_name") = "",
                torch::arg("opentab_payload_ids") = "",
                torch::arg("opentab_payload_types") = "",
                torch::arg("opentab_column_group_ids") = "",
                torch::arg("opentab_vec_payload_indexes") = "",
                torch::arg("opentab_timeout_ms") = 5000,
                torch::arg("opentab_batch_size") = 100,
                torch::arg("fs_tier") = "",
                torch::arg("fs_caller_id") = "",
                torch::arg("fs_timeout_ms") = 5000,
                torch::arg("fs_batch_size") = 500,
                torch::arg("fs_feature_group_id") = 0,
                torch::arg("fs_feature_group_name") = "",
                torch::arg("fs_feature_name") = "",
                torch::arg("laser_batch_size") = 0,
                torch::arg("laser_key_suffix") = "",
                torch::arg("laser_key_suffixes") = std::vector<std::string>{},
            });

auto row_storage_config =
    torch::class_<kv_mem::RowStorageConfig>("fbgemm", "RowStorageConfig")
        .def(
            torch::init<int64_t, int64_t, int64_t, bool, bool>(),
            "",
            {
                torch::arg("dim"),
                torch::arg("serving_qdq_bit_rate") = 0,
                torch::arg("serving_qdq_group_size") = 0,
                torch::arg("packed_storage") = false,
                torch::arg("int8_storage") = false,
            });

auto dram_kv_embedding_cache_wrapper =
    torch::class_<DramKVEmbeddingCacheWrapper>(
        "fbgemm",
        "DramKVEmbeddingCacheWrapper")
        .def(
            torch::init<
                int64_t,
                double,
                double,
                std::optional<c10::intrusive_ptr<kv_mem::FeatureEvictConfig>>,
                int64_t,
                int64_t,
                int64_t,
                std::optional<at::Tensor>,
                std::optional<at::Tensor>,
                bool,
                bool,
                bool,
                bool,
                int64_t,
                int64_t,
                std::vector<std::string>,
                std::vector<int64_t>,
                std::vector<int64_t>,
                std::optional<c10::intrusive_ptr<kv_mem::EnrichmentConfig>>,
                std::optional<c10::intrusive_ptr<kv_mem::RowStorageConfig>>>(),
            "",
            {
                torch::arg("max_D"),
                torch::arg("uniform_init_lower"),
                torch::arg("uniform_init_upper"),
                torch::arg("feature_evict_config") = std::nullopt,
                torch::arg("num_shards") = 8,
                torch::arg("num_threads") = 32,
                torch::arg("row_storage_bitwidth") = 32,
                torch::arg("table_dims") = std::nullopt,
                torch::arg("hash_size_cumsum") = std::nullopt,
                torch::arg("backend_return_whole_row") = false,
                torch::arg("enable_async_update") = false,
                torch::arg("disable_random_init") = false,
                torch::arg("enable_raw_embedding_streaming") = false,
                torch::arg("res_store_shards") = 0,
                torch::arg("res_server_port") = 0,
                torch::arg("table_names") = std::vector<std::string>{},
                torch::arg("table_offsets") = std::vector<int64_t>{},
                torch::arg("table_sizes") = std::vector<int64_t>{},
                torch::arg("enrichment_config") = std::nullopt,
                torch::arg("row_storage_config") = std::nullopt,
            })
        .def(
            "set_cuda",
            &DramKVEmbeddingCacheWrapper::set_cuda,
            "",
            {
                torch::arg("indices"),
                torch::arg("weights"),
                torch::arg("count"),
                torch::arg("timestep"),
                torch::arg("is_bwd") = false,
            })
        .def("get_cuda", &DramKVEmbeddingCacheWrapper::get_cuda)
        .def(
            "get_cuda_with_found_mask",
            &DramKVEmbeddingCacheWrapper::get_cuda_with_found_mask)
        .def(
            "get_with_found_mask",
            &DramKVEmbeddingCacheWrapper::get_with_found_mask,
            "",
            {
                torch::arg("indices"),
                torch::arg("weights"),
                torch::arg("count"),
                torch::arg("found_mask"),
                torch::arg("scores") = std::nullopt,
            })
        .def(
            "set_backend_return_whole_row",
            &DramKVEmbeddingCacheWrapper::set_backend_return_whole_row,
            "",
            {
                torch::arg("backend_return_whole_row"),
            })
        .def(
            "trigger_feature_evict",
            &DramKVEmbeddingCacheWrapper::trigger_feature_evict,
            "",
            {
                torch::arg("force") = false,
            })
        .def(
            "should_trigger_evict",
            &DramKVEmbeddingCacheWrapper::should_trigger_evict,
            "",
            {
                torch::arg("step"),
                torch::arg("free_mem_bytes"),
            })
        .def(
            "last_eviction_sufficient",
            &DramKVEmbeddingCacheWrapper::last_eviction_sufficient)
        .def(
            "restores_row_timestamps",
            &DramKVEmbeddingCacheWrapper::restores_row_timestamps)
        .def("is_evicting", &DramKVEmbeddingCacheWrapper::is_evicting)
        .def(
            "set_resume_eviction_after_get",
            &DramKVEmbeddingCacheWrapper::set_resume_eviction_after_get,
            "",
            {
                torch::arg("enable"),
            })
        .def("set", &DramKVEmbeddingCacheWrapper::set)
        .def(
            "set_cpu_rows_checked",
            &DramKVEmbeddingCacheWrapper::set_cpu_rows_checked)
        .def(
            "get_cpu_rows_checked",
            &DramKVEmbeddingCacheWrapper::get_cpu_rows_checked)
        .def(
            "set_range_to_storage",
            &DramKVEmbeddingCacheWrapper::set_range_to_storage)
        .def(
            "get",
            &DramKVEmbeddingCacheWrapper::get,
            "",
            {
                torch::arg("indices"),
                torch::arg("weights"),
                torch::arg("count"),
                torch::arg("sleep_ms") = 0,
            })
        .def(
            "wait_util_filling_work_done",
            &DramKVEmbeddingCacheWrapper::wait_util_filling_work_done)
        .def(
            "get_l2_cache_hit_rate",
            &DramKVEmbeddingCacheWrapper::get_l2_cache_hit_rate)
        .def(
            "wait_until_eviction_done",
            &DramKVEmbeddingCacheWrapper::wait_until_eviction_done)
        .def(
            "get_keys_in_range",
            &DramKVEmbeddingCacheWrapper::get_keys_in_range,
            "",
            {
                torch::arg("start"),
                torch::arg("end"),
            })
        .def(
            "set_feature_score_metadata_cuda",
            &DramKVEmbeddingCacheWrapper::set_feature_score_metadata_cuda,
            "",
            {
                torch::arg("indices"),
                torch::arg("count"),
                torch::arg("engage_rates"),
            })
        .def(
            "set_embedding_cache_enrich_query_id_cuda",
            &DramKVEmbeddingCacheWrapper::
                set_embedding_cache_enrich_query_id_cuda,
            "",
            {
                torch::arg("hashed_indices"),
                torch::arg("unhashed_indices"),
                torch::arg("count"),
            })
        .def(
            "set_embedding_cache_rows_cuda",
            &DramKVEmbeddingCacheWrapper::set_embedding_cache_rows_cuda,
            "",
            {
                torch::arg("indices"),
                torch::arg("weights"),
                torch::arg("count"),
            })
        .def(
            "fetch_sids_sync",
            &DramKVEmbeddingCacheWrapper::fetch_sids_sync,
            "",
            {
                torch::arg("hashed_indices"),
                torch::arg("unhashed_indices"),
                torch::arg("count"),
            })
        .def(
            "serving_qdq_existing_rows",
            &DramKVEmbeddingCacheWrapper::serving_qdq_existing_rows)
        .def(
            "exclusive_hbm_register",
            &DramKVEmbeddingCacheWrapper::exclusive_hbm_register,
            "",
            {
                torch::arg("cache_state"),
                torch::arg("cache_weights"),
                torch::arg("last_access"),
                torch::arg("set_associative") = false,
            })
        .def(
            "exclusive_hbm_promote_cuda",
            &DramKVEmbeddingCacheWrapper::exclusive_hbm_promote_cuda,
            "",
            {
                torch::arg("promoted_keys_cpu"),
                torch::arg("promoted_count_cpu"),
                torch::arg("victim_keys_cpu") = std::nullopt,
                torch::arg("victim_access_cpu") = std::nullopt,
                torch::arg("victim_rows_cpu") = std::nullopt,
                torch::arg("victim_count_cpu") = std::nullopt,
                torch::arg("from_write") = false,
            })
        .def(
            "exclusive_hbm_demote_all",
            &DramKVEmbeddingCacheWrapper::exclusive_hbm_demote_all)
        .def(
            "exclusive_hbm_sweep",
            &DramKVEmbeddingCacheWrapper::exclusive_hbm_sweep,
            "",
            {torch::arg("now") = -1})
        .def(
            "exclusive_hbm_wait",
            &DramKVEmbeddingCacheWrapper::exclusive_hbm_wait)
        .def(
            "wait_row_writes_done",
            &DramKVEmbeddingCacheWrapper::wait_row_writes_done)
        .def(
            "exclusive_hbm_stats",
            &DramKVEmbeddingCacheWrapper::exclusive_hbm_stats)
        .def(
            "get_int8_row_bytes",
            &DramKVEmbeddingCacheWrapper::get_int8_row_bytes)
        .def(
            "get_raw_row_bytes",
            &DramKVEmbeddingCacheWrapper::get_raw_row_bytes)
        .def(
            "accepts_raw_row_bytes",
            &DramKVEmbeddingCacheWrapper::accepts_raw_row_bytes)
        .def(
            "set_raw_source_format",
            &DramKVEmbeddingCacheWrapper::set_raw_source_format)
        .def(
            "get_int8_payloads_cuda",
            &DramKVEmbeddingCacheWrapper::get_int8_payloads_cuda)
        .def(
            "encode_written_rows_cuda",
            &DramKVEmbeddingCacheWrapper::encode_written_rows_cuda)
        .def(
            "encode_written_rows",
            &DramKVEmbeddingCacheWrapper::encode_written_rows)
        .def(
            "hbm_written_row_bytes",
            &DramKVEmbeddingCacheWrapper::hbm_written_row_bytes)
        .def(
            "hold_row_writes_for_test",
            &DramKVEmbeddingCacheWrapper::hold_row_writes_for_test)
        .def(
            "get_int8_payloads",
            &DramKVEmbeddingCacheWrapper::get_int8_payloads,
            "",
            {
                torch::arg("indices"),
                torch::arg("rows"),
                torch::arg("count"),
                torch::arg("found_mask") = std::nullopt,
                torch::arg("scores") = std::nullopt,
            })
        .def(
            "get_int8_write_counts",
            &DramKVEmbeddingCacheWrapper::get_int8_write_counts)
        .def(
            "check_feature_score_writes",
            &DramKVEmbeddingCacheWrapper::check_feature_score_writes)
        .def(
            "set_rows_with_feature_score",
            &DramKVEmbeddingCacheWrapper::set_rows_with_feature_score,
            "",
            {
                torch::arg("indices"),
                torch::arg("weights"),
                torch::arg("count"),
                torch::arg("init_scores"),
                torch::arg("overwrite"),
                torch::arg("replace_scores") = false,
                torch::arg("trainer_rows") = false,
            })
        .def(
            "add_feature_scores_existing_only",
            &DramKVEmbeddingCacheWrapper::add_feature_scores_existing_only,
            "",
            {
                torch::arg("indices"),
                torch::arg("count"),
                torch::arg("scores"),
            })
        .def(
            "set_external_feature_score_decay",
            &DramKVEmbeddingCacheWrapper::set_external_feature_score_decay,
            "",
            {torch::arg("enabled")})
        .def(
            "decay_feature_scores",
            &DramKVEmbeddingCacheWrapper::decay_feature_scores,
            "",
            {torch::arg("factor")})
        .def(
            "apply_queued_feature_score_decay",
            &DramKVEmbeddingCacheWrapper::apply_queued_feature_score_decay)
        .def(
            "pending_feature_score_decay",
            &DramKVEmbeddingCacheWrapper::pending_feature_score_decay)
        .def("flush", &DramKVEmbeddingCacheWrapper::flush)
        .def(
            "get_keys_in_range_by_snapshot",
            &DramKVEmbeddingCacheWrapper::get_keys_in_range_by_snapshot)
        .def(
            "get_kv_zch_eviction_metadata_by_snapshot",
            &DramKVEmbeddingCacheWrapper::
                get_kv_zch_eviction_metadata_by_snapshot)
        .def(
            "get_feature_evict_metric",
            &DramKVEmbeddingCacheWrapper::get_feature_evict_metric)
        .def(
            "get_dram_kv_perf",
            &DramKVEmbeddingCacheWrapper::get_dram_kv_perf);
auto dram_ssd_kv_embedding_cache_wrapper =
    torch::class_<DramSsdKVEmbeddingCacheWrapper>(
        "fbgemm",
        "DramSsdKVEmbeddingCacheWrapper")
        .def(
            torch::init<
                int64_t,
                double,
                double,
                std::optional<c10::intrusive_ptr<kv_mem::FeatureEvictConfig>>,
                int64_t,
                int64_t,
                int64_t,
                std::optional<at::Tensor>,
                std::optional<at::Tensor>,
                bool,
                bool,
                bool,
                bool,
                int64_t,
                int64_t,
                std::vector<std::string>,
                std::vector<int64_t>,
                std::vector<int64_t>,
                int64_t,
                int64_t,
                std::optional<c10::intrusive_ptr<kv_mem::EnrichmentConfig>>,
                std::string,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                int64_t,
                bool,
                int64_t,
                int64_t,
                bool,
                int64_t,
                bool,
                int64_t,
                int64_t>(),
            "",
            {
                torch::arg("max_D"),
                torch::arg("uniform_init_lower"),
                torch::arg("uniform_init_upper"),
                torch::arg("feature_evict_config") = std::nullopt,
                torch::arg("num_shards") = 8,
                torch::arg("num_threads") = 32,
                torch::arg("row_storage_bitwidth") = 32,
                torch::arg("table_dims") = std::nullopt,
                torch::arg("hash_size_cumsum") = std::nullopt,
                torch::arg("backend_return_whole_row") = false,
                torch::arg("enable_async_update") = false,
                torch::arg("disable_random_init") = false,
                torch::arg("enable_raw_embedding_streaming") = false,
                torch::arg("res_store_shards") = 0,
                torch::arg("res_server_port") = 0,
                torch::arg("table_names") = std::vector<std::string>{},
                torch::arg("table_offsets") = std::vector<int64_t>{},
                torch::arg("table_sizes") = std::vector<int64_t>{},
                torch::arg("writeback_queue_size") = 1024,
                torch::arg("writeback_batch_size") = 1024,
                torch::arg("enrichment_config") = std::nullopt,
                torch::arg("ssd_path") = std::string(""),
                torch::arg("memtable_flush_period") = 0,
                torch::arg("memtable_flush_offset") = 0,
                torch::arg("l0_files_per_compact") = 0,
                torch::arg("rate_limit_mbps") = 0,
                torch::arg("size_ratio") = 10,
                torch::arg("compaction_ratio") = 0,
                torch::arg("write_buffer_size") = 0,
                torch::arg("max_write_buffer_num") = 0,
                torch::arg("block_cache_size") = 0,
                torch::arg("use_passed_in_path") = true,
                torch::arg("tbe_unique_id") = 0,
                torch::arg("l2_cache_size_gb") = 0,
                torch::arg("ssd_enable_async_update") = false,
                torch::arg("flushing_block_size") = 2000000000,
                torch::arg("enable_blob_db") = false,
                torch::arg("stats_dump_period_sec") = 600,
                torch::arg("info_log_level") = -1,
            })
        .def(
            "set_cuda",
            &DramSsdKVEmbeddingCacheWrapper::set_cuda,
            "",
            {
                torch::arg("indices"),
                torch::arg("weights"),
                torch::arg("count"),
                torch::arg("timestep"),
                torch::arg("is_bwd") = false,
            })
        .def("get_cuda", &DramSsdKVEmbeddingCacheWrapper::get_cuda)
        .def(
            "set_backend_return_whole_row",
            &DramSsdKVEmbeddingCacheWrapper::set_backend_return_whole_row,
            "",
            {
                torch::arg("backend_return_whole_row"),
            })
        .def(
            "trigger_feature_evict",
            &DramSsdKVEmbeddingCacheWrapper::trigger_feature_evict,
            "",
            {
                torch::arg("force") = false,
            })
        .def(
            "should_trigger_evict",
            &DramSsdKVEmbeddingCacheWrapper::should_trigger_evict,
            "",
            {
                torch::arg("step"),
                torch::arg("free_mem_bytes"),
            })
        .def(
            "last_eviction_sufficient",
            &DramSsdKVEmbeddingCacheWrapper::last_eviction_sufficient)
        .def(
            "restores_row_timestamps",
            &DramSsdKVEmbeddingCacheWrapper::restores_row_timestamps)
        .def("is_evicting", &DramSsdKVEmbeddingCacheWrapper::is_evicting)
        .def(
            "set_resume_eviction_after_get",
            &DramSsdKVEmbeddingCacheWrapper::set_resume_eviction_after_get,
            "",
            {
                torch::arg("enable"),
            })
        .def("set", &DramSsdKVEmbeddingCacheWrapper::set)
        .def(
            "set_range_to_storage",
            &DramSsdKVEmbeddingCacheWrapper::set_range_to_storage)
        .def(
            "get",
            &DramSsdKVEmbeddingCacheWrapper::get,
            "",
            {
                torch::arg("indices"),
                torch::arg("weights"),
                torch::arg("count"),
                torch::arg("sleep_ms") = 0,
            })
        .def(
            "wait_util_filling_work_done",
            &DramSsdKVEmbeddingCacheWrapper::wait_util_filling_work_done)
        .def(
            "wait_until_eviction_done",
            &DramSsdKVEmbeddingCacheWrapper::wait_until_eviction_done)
        .def(
            "get_keys_in_range",
            &DramSsdKVEmbeddingCacheWrapper::get_keys_in_range,
            "",
            {
                torch::arg("start"),
                torch::arg("end"),
            })
        .def(
            "set_feature_score_metadata_cuda",
            &DramSsdKVEmbeddingCacheWrapper::set_feature_score_metadata_cuda,
            "",
            {
                torch::arg("indices"),
                torch::arg("count"),
                torch::arg("engage_rates"),
            })
        .def("flush", &DramSsdKVEmbeddingCacheWrapper::flush)
        .def(
            "get_keys_in_range_by_snapshot",
            &DramSsdKVEmbeddingCacheWrapper::get_keys_in_range_by_snapshot)
        .def(
            "get_kv_zch_eviction_metadata_by_snapshot",
            &DramSsdKVEmbeddingCacheWrapper::
                get_kv_zch_eviction_metadata_by_snapshot)
        .def(
            "get_feature_evict_metric",
            &DramSsdKVEmbeddingCacheWrapper::get_feature_evict_metric)
        .def(
            "get_dram_kv_perf",
            &DramSsdKVEmbeddingCacheWrapper::get_dram_kv_perf)
        .def(
            "set_embedding_cache_enrich_query_id_cuda",
            &DramSsdKVEmbeddingCacheWrapper::
                set_embedding_cache_enrich_query_id_cuda,
            "",
            {
                torch::arg("hashed_indices"),
                torch::arg("unhashed_indices"),
                torch::arg("count"),
            })
        .def(
            "create_snapshot",
            &DramSsdKVEmbeddingCacheWrapper::create_snapshot)
        .def(
            "get_snapshot_count",
            &DramSsdKVEmbeddingCacheWrapper::get_snapshot_count)
        .def(
            "create_rocksdb_hard_link_snapshot",
            &DramSsdKVEmbeddingCacheWrapper::create_rocksdb_hard_link_snapshot,
            "",
            {
                torch::arg("global_step"),
            })
        .def(
            "get_active_checkpoint_uuid",
            &DramSsdKVEmbeddingCacheWrapper::get_active_checkpoint_uuid)
        .def(
            "delete_rocksdb_checkpoint_dir",
            &DramSsdKVEmbeddingCacheWrapper::delete_rocksdb_checkpoint_dir);
auto embedding_rocks_db_read_only_wrapper =
    torch::class_<ReadOnlyEmbeddingKVDB>("fbgemm", "ReadOnlyEmbeddingKVDB")
        .def(
            torch::init<
                std::vector<std::string>,
                std::string,
                int64_t,
                int64_t,
                int64_t,
                int64_t>(),
            "",
            {torch::arg("rdb_shard_checkpoint_paths"),
             torch::arg("tbe_uuid"),
             torch::arg("num_shards"),
             torch::arg("num_threads"),
             torch::arg("max_D"),
             torch::arg("cache_size") = 0})
        .def(
            "get_range_from_rdb_checkpoint",
            &ReadOnlyEmbeddingKVDB::get_range_from_rdb_checkpoint)
        .def(
            "delete_rocksdb_checkpoint_dir",
            &ReadOnlyEmbeddingKVDB::delete_rocksdb_checkpoint_dir);

auto kv_tensor_wrapper =
    torch::class_<KVTensorWrapper>("fbgemm", "KVTensorWrapper")
        .def(
            torch::init<
                std::vector<int64_t>,
                int64_t,
                int64_t,
                std::optional<
                    c10::intrusive_ptr<EmbeddingSnapshotHandleWrapper>>,
                std::optional<at::Tensor>,
                int64_t,
                std::optional<
                    c10::intrusive_ptr<RocksdbCheckpointHandleWrapper>>,
                bool,
                bool,
                bool>(),
            "",
            {torch::arg("shape"),
             torch::arg("dtype"),
             torch::arg("row_offset"),
             // snapshot must be provided for reading
             // not needed for writing
             torch::arg("snapshot_handle") = std::nullopt,
             torch::arg("sorted_indices") = std::nullopt,
             torch::arg("width_offset") = 0,
             torch::arg("checkpoint_handle") = std::nullopt,
             torch::arg("read_only") = false,
             torch::arg("only_load_weight") = false,
             torch::arg("is_plain_kv") = false})
        .def(
            "set_embedding_rocks_dp_wrapper",
            &KVTensorWrapper::set_embedding_rocks_dp_wrapper,
            "",
            {torch::arg("db")})
        .def(
            "set_publish_checkpoint_uuid",
            &KVTensorWrapper::set_publish_checkpoint_uuid,
            "",
            {torch::arg("uuid")})
        .def(
            "set_dram_db_wrapper",
            &KVTensorWrapper::set_dram_db_wrapper,
            "",
            {torch::arg("db")})
        .def(
            "set_dram_ssd_db_wrapper",
            &KVTensorWrapper::set_dram_ssd_db_wrapper,
            "",
            {torch::arg("db")})
        .def(
            "narrow",
            &KVTensorWrapper::narrow,
            "",
            {torch::arg("dim"), torch::arg("start"), torch::arg("length")})
        .def("logss", &KVTensorWrapper::logss)
        .def("set_range", &KVTensorWrapper::set_range)
        .def("set_weights_and_ids", &KVTensorWrapper::set_weights_and_ids)
        .def(
            "set_prefixed_weights_and_ids",
            &KVTensorWrapper::set_prefixed_weights_and_ids)
        .def("get_weights_by_ids", &KVTensorWrapper::get_weights_by_ids)
        .def("stores_raw_rows", &KVTensorWrapper::stores_raw_rows)
        .def(
            "decode_raw_rows_to_publish",
            &KVTensorWrapper::decode_raw_rows_to_publish)
        .def(
            "publish_view_decodes_from_raw_rows",
            &KVTensorWrapper::publish_view_decodes_from_raw_rows)
        .def_property("dtype_str", &KVTensorWrapper::dtype_str)
        .def_property("device_str", &KVTensorWrapper::device_str)
        .def_property("layout_str", &KVTensorWrapper::layout_str)
        .def_property(
            "shape",
            &KVTensorWrapper::sizes,
            std::string(
                "Returns the shape of the original tensor. Only the narrowed part is materialized."))
        .def_property("strides", &KVTensorWrapper::strides)
        .def_pickle(
            // __getstate__
            [](const c10::intrusive_ptr<KVTensorWrapper>& self) -> std::string {
              return self->serialize();
            },
            // __setstate__
            [](std::string data) -> c10::intrusive_ptr<KVTensorWrapper> {
              return c10::make_intrusive<KVTensorWrapper>(data);
            })
        .def("logs", &KVTensorWrapper::logs, "")
        .def("serialize", &KVTensorWrapper::serialize)
        .def(
            "get_kvtensor_serializable_metadata",
            &KVTensorWrapper::get_kvtensor_serializable_metadata)
        .def(
            "delete_rocksdb_checkpoint_dir",
            &KVTensorWrapper::delete_rocksdb_checkpoint_dir);

// `masked_index_select` writes into `self` and returns it, so the Meta kernel
// only has to propagate the alias -- there is nothing shape-dependent to model.
Tensor masked_index_select_meta(
    Tensor self,
    Tensor /*indices*/,
    Tensor /*values*/,
    Tensor /*count*/,
    const bool /*use_pipeline*/,
    const int64_t /*preferred_sms*/) {
  return self;
}

Tensor ssd_gather_from_row_addresses_meta(
    Tensor output,
    Tensor /*row_addresses*/,
    const int64_t /*max_ctas*/) {
  return output;
}

Tensor kvzch_direct_cache_lookup_meta(
    Tensor /*indices*/,
    Tensor /*cache_state*/,
    Tensor /*cache_weights*/,
    Tensor /*action_indices*/,
    Tensor /*actions_count*/,
    Tensor /*inserted_rows*/,
    Tensor row_addresses,
    const bool /*set_associative*/) {
  return row_addresses;
}

Tensor kvzch_direct_cache_insert_meta(
    Tensor /*cache_state*/,
    Tensor cache_weights,
    Tensor /*indices*/,
    Tensor /*rows*/,
    const std::optional<Tensor>& /*count*/,
    const std::optional<Tensor>& /*last_access*/,
    const int64_t /*now*/,
    const bool /*set_associative*/,
    const bool /*update_existing*/) {
  return cache_weights;
}

Tensor kvzch_exclusive_cache_insert_int8_meta(
    Tensor /*cache_state*/,
    Tensor /*cache_weights*/,
    Tensor /*last_access*/,
    Tensor /*indices*/,
    Tensor /*rows*/,
    const std::optional<Tensor>& /*count*/,
    Tensor /*promoted_keys*/,
    Tensor promoted_count,
    const int64_t /*now*/,
    const bool /*input_is_packed*/,
    const std::optional<Tensor>& /*victim_keys*/,
    const std::optional<Tensor>& /*victim_access*/,
    const std::optional<Tensor>& /*victim_rows*/,
    const std::optional<Tensor>& /*victim_count*/,
    const bool /*set_associative*/) {
  return promoted_count;
}

Tensor kvzch_exclusive_cache_touch_meta(
    Tensor /*row_addresses*/,
    Tensor /*cache_weights*/,
    Tensor last_access,
    const int64_t /*now*/) {
  return last_access;
}

Tensor kvzch_direct_cache_gather_int8_meta(
    Tensor output,
    Tensor /*row_addresses*/,
    at::ScalarType row_dtype,
    const int64_t /*max_ctas*/) {
  TORCH_CHECK(
      output.scalar_type() == row_dtype,
      "kvzch_direct_cache_gather_int8 requires output.dtype == row_dtype; "
      "use kvzch_direct_cache_gather_int8_float to widen rows to float32");
  return output;
}

Tensor kvzch_direct_cache_gather_int8_float_meta(
    Tensor output,
    Tensor /*row_addresses*/,
    at::ScalarType /*row_dtype*/,
    const int64_t /*max_ctas*/) {
  return output;
}

Tensor kvzch_direct_cache_gather_raw_meta(
    Tensor output,
    Tensor /*row_addresses*/,
    at::ScalarType /*row_dtype*/,
    const int64_t /*group_size*/,
    const int64_t /*max_ctas*/) {
  return output;
}

Tensor kvzch_exclusive_cache_insert_raw_meta(
    Tensor /*cache_state*/,
    Tensor /*cache_weights*/,
    Tensor /*last_access*/,
    Tensor /*indices*/,
    Tensor /*rows*/,
    const std::optional<Tensor>& /*count*/,
    Tensor /*promoted_keys*/,
    Tensor promoted_count,
    const int64_t /*now*/,
    const std::optional<Tensor>& /*victim_keys*/,
    const std::optional<Tensor>& /*victim_access*/,
    const std::optional<Tensor>& /*victim_rows*/,
    const std::optional<Tensor>& /*victim_count*/,
    const bool /*set_associative*/) {
  return promoted_count;
}

Tensor kvzch_owner_cache_clear_tags_meta(
    Tensor cache_state,
    Tensor /*slots*/,
    Tensor /*keys*/) {
  return cache_state;
}

TORCH_LIBRARY_FRAGMENT(fbgemm, m) {
  m.def(
      "ssd_gather_from_row_addresses("
      "    Tensor(a!) output, "
      "    Tensor row_addresses, "
      "    int max_ctas=0"
      ") -> Tensor(a!)");
  DISPATCH_TO_CUDA(
      "ssd_gather_from_row_addresses", ssd_gather_from_row_addresses_cuda);
  DISPATCH_TO_META(
      "ssd_gather_from_row_addresses", ssd_gather_from_row_addresses_meta);
  m.def(
      "kvzch_direct_cache_lookup("
      "    Tensor indices, "
      "    Tensor cache_state, "
      "    Tensor cache_weights, "
      "    Tensor(b!) action_indices, "
      "    Tensor(c!) actions_count, "
      "    Tensor inserted_rows, "
      "    Tensor(d!) row_addresses, "
      "    bool set_associative=False"
      ") -> Tensor(d!)");
  DISPATCH_TO_CUDA("kvzch_direct_cache_lookup", kvzch_direct_cache_lookup_cuda);
  DISPATCH_TO_META("kvzch_direct_cache_lookup", kvzch_direct_cache_lookup_meta);
  m.def(
      "kvzch_direct_cache_insert("
      "    Tensor(a!) cache_state, "
      "    Tensor(b!) cache_weights, "
      "    Tensor indices, "
      "    Tensor rows, "
      "    Tensor? count=None, "
      "    Tensor(c!)? last_access=None, "
      "    int now=0, "
      "    bool set_associative=False, "
      "    bool update_existing=True"
      ") -> Tensor(b!)");
  DISPATCH_TO_CUDA("kvzch_direct_cache_insert", kvzch_direct_cache_insert_cuda);
  DISPATCH_TO_META("kvzch_direct_cache_insert", kvzch_direct_cache_insert_meta);
  m.def(
      "kvzch_direct_cache_lookup_int8("
      "    Tensor indices, "
      "    Tensor cache_state, "
      "    Tensor cache_weights, "
      "    Tensor(b!) action_indices, "
      "    Tensor(c!) actions_count, "
      "    Tensor inserted_rows, "
      "    Tensor(d!) row_addresses, "
      "    bool set_associative=False"
      ") -> Tensor(d!)");
  DISPATCH_TO_CUDA(
      "kvzch_direct_cache_lookup_int8", kvzch_direct_cache_lookup_int8_cuda);
  DISPATCH_TO_META(
      "kvzch_direct_cache_lookup_int8", kvzch_direct_cache_lookup_meta);
  m.def(
      "kvzch_direct_cache_insert_int8("
      "    Tensor(a!) cache_state, "
      "    Tensor(b!) cache_weights, "
      "    Tensor indices, "
      "    Tensor rows, "
      "    Tensor? count=None, "
      "    Tensor(c!)? last_access=None, "
      "    int now=0, "
      "    bool set_associative=False, "
      "    bool update_existing=True"
      ") -> Tensor(b!)");
  DISPATCH_TO_CUDA(
      "kvzch_direct_cache_insert_int8", kvzch_direct_cache_insert_int8_cuda);
  DISPATCH_TO_META(
      "kvzch_direct_cache_insert_int8", kvzch_direct_cache_insert_meta);
  m.def(
      "kvzch_direct_cache_gather_int8("
      "    Tensor(a!) output, "
      "    Tensor row_addresses, "
      "    ScalarType row_dtype, "
      "    int max_ctas=0"
      ") -> Tensor(a!)");
  DISPATCH_TO_CUDA(
      "kvzch_direct_cache_gather_int8", kvzch_direct_cache_gather_int8_cuda);
  DISPATCH_TO_META(
      "kvzch_direct_cache_gather_int8", kvzch_direct_cache_gather_int8_meta);
  m.def(
      "kvzch_direct_cache_gather_int8_float("
      "    Tensor(a!) output, "
      "    Tensor row_addresses, "
      "    ScalarType row_dtype, "
      "    int max_ctas=0"
      ") -> Tensor(a!)");
  DISPATCH_TO_CUDA(
      "kvzch_direct_cache_gather_int8_float",
      kvzch_direct_cache_gather_int8_float_cuda);
  DISPATCH_TO_META(
      "kvzch_direct_cache_gather_int8_float",
      kvzch_direct_cache_gather_int8_float_meta);
  m.def(
      "kvzch_exclusive_cache_insert_int8("
      "    Tensor(a!) cache_state, "
      "    Tensor(b!) cache_weights, "
      "    Tensor(c!) last_access, "
      "    Tensor indices, "
      "    Tensor rows, "
      "    Tensor? count, "
      "    Tensor(d!) promoted_keys, "
      "    Tensor(e!) promoted_count, "
      "    int now, "
      "    bool input_is_packed=False, "
      "    Tensor(f!)? victim_keys=None, "
      "    Tensor(g!)? victim_access=None, "
      "    Tensor(h!)? victim_rows=None, "
      "    Tensor(i!)? victim_count=None, "
      "    bool set_associative=False"
      ") -> Tensor(e!)");
  DISPATCH_TO_CUDA(
      "kvzch_exclusive_cache_insert_int8",
      kvzch_exclusive_cache_insert_int8_cuda);
  DISPATCH_TO_META(
      "kvzch_exclusive_cache_insert_int8",
      kvzch_exclusive_cache_insert_int8_meta);
  m.def(
      "kvzch_exclusive_cache_touch("
      "    Tensor row_addresses, "
      "    Tensor cache_weights, "
      "    Tensor(a!) last_access, "
      "    int now"
      ") -> Tensor(a!)");
  DISPATCH_TO_CUDA(
      "kvzch_exclusive_cache_touch", kvzch_exclusive_cache_touch_cuda);
  DISPATCH_TO_META(
      "kvzch_exclusive_cache_touch", kvzch_exclusive_cache_touch_meta);
  m.def(
      "kvzch_direct_cache_lookup_raw("
      "    Tensor indices, "
      "    Tensor cache_state, "
      "    Tensor cache_weights, "
      "    Tensor(b!) action_indices, "
      "    Tensor(c!) actions_count, "
      "    Tensor inserted_rows, "
      "    Tensor(d!) row_addresses, "
      "    bool set_associative=False"
      ") -> Tensor(d!)");
  DISPATCH_TO_CUDA(
      "kvzch_direct_cache_lookup_raw", kvzch_direct_cache_lookup_raw_cuda);
  DISPATCH_TO_META(
      "kvzch_direct_cache_lookup_raw", kvzch_direct_cache_lookup_meta);
  m.def(
      "kvzch_direct_cache_gather_raw("
      "    Tensor(a!) output, "
      "    Tensor row_addresses, "
      "    ScalarType row_dtype, "
      "    int group_size, "
      "    int max_ctas=0"
      ") -> Tensor(a!)");
  DISPATCH_TO_CUDA(
      "kvzch_direct_cache_gather_raw", kvzch_direct_cache_gather_raw_cuda);
  DISPATCH_TO_META(
      "kvzch_direct_cache_gather_raw", kvzch_direct_cache_gather_raw_meta);
  m.def(
      "kvzch_exclusive_cache_insert_raw("
      "    Tensor(a!) cache_state, "
      "    Tensor(b!) cache_weights, "
      "    Tensor(c!) last_access, "
      "    Tensor indices, "
      "    Tensor rows, "
      "    Tensor? count, "
      "    Tensor(d!) promoted_keys, "
      "    Tensor(e!) promoted_count, "
      "    int now, "
      "    Tensor(f!)? victim_keys=None, "
      "    Tensor(g!)? victim_access=None, "
      "    Tensor(h!)? victim_rows=None, "
      "    Tensor(i!)? victim_count=None, "
      "    bool set_associative=False"
      ") -> Tensor(e!)");
  DISPATCH_TO_CUDA(
      "kvzch_exclusive_cache_insert_raw",
      kvzch_exclusive_cache_insert_raw_cuda);
  DISPATCH_TO_META(
      "kvzch_exclusive_cache_insert_raw",
      kvzch_exclusive_cache_insert_raw_meta);
  m.def(
      "kvzch_owner_cache_clear_tags("
      "    Tensor(a!) cache_state, "
      "    Tensor slots, "
      "    Tensor keys"
      ") -> Tensor(a!)");
  DISPATCH_TO_CUDA(
      "kvzch_owner_cache_clear_tags", kvzch_owner_cache_clear_tags_cuda);
  DISPATCH_TO_META(
      "kvzch_owner_cache_clear_tags", kvzch_owner_cache_clear_tags_meta);

  m.def(
      "create_kv_tensor_wrapper_from_serialized("
      "    str serialized"
      ") -> __torch__.torch.classes.fbgemm.KVTensorWrapper");
  m.impl(
      "create_kv_tensor_wrapper_from_serialized",
      ::create_kv_tensor_wrapper_from_serialized);
  m.def(
      "get_bucket_sorted_indices_and_bucket_tensor("
      "    Tensor unordered_indices,"
      "    int hash_mode,"
      "    int bucket_start,"
      "    int bucket_end,"
      "    int? bucket_size=None,"
      "    int? total_num_buckets=None"
      ") -> (Tensor, Tensor)");
  DISPATCH_TO_CPU(
      "get_bucket_sorted_indices_and_bucket_tensor",
      kv_db_utils::get_bucket_sorted_indices_and_bucket_tensor);
  m.def(
      "masked_index_put("
      "    Tensor self, "
      "    Tensor indices, "
      "    Tensor values, "
      "    Tensor count, "
      "    bool use_pipeline=False, "
      "    int preferred_sms=-1"
      ") -> Tensor");
  DISPATCH_TO_CUDA("masked_index_put", masked_index_put_cuda);
  m.def(
      "masked_index_select("
      "    Tensor(a!) self, "
      "    Tensor indices, "
      "    Tensor values, "
      "    Tensor count, "
      "    bool use_pipeline=False, "
      "    int preferred_sms=-1"
      ") -> Tensor(a!)");
  DISPATCH_TO_CUDA("masked_index_select", masked_index_select_cuda);
  DISPATCH_TO_META("masked_index_select", masked_index_select_meta);
  m.def(
      "ssd_cache_populate_actions("
      "    Tensor linear_indices, "
      "    int total_hash_size, "
      "    Tensor lxu_cache_state, "
      "    int time_stamp, "
      "    int prefetch_dist, "
      "    Tensor lru_state, "
      "    bool gather_cache_stats=False, "
      "    Tensor? ssd_cache_stats=None, "
      "    bool lock_cache_line=False, "
      "    Tensor? lxu_cache_locking_counter=None"
      ") -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  DISPATCH_TO_CUDA(
      "ssd_cache_populate_actions", ssd_cache_populate_actions_cuda);
  m.def(
      "ssd_generate_row_addrs("
      "    Tensor lxu_cache_locations, "
      "    Tensor assigned_cache_slots, "
      "    Tensor linear_index_inverse_indices, "
      "    Tensor unique_indices_count_cumsum, "
      "    Tensor cache_set_inverse_indices, "
      "    Tensor lxu_cache_weights, "
      "    Tensor inserted_ssd_weights, "
      "    Tensor unique_indices_length, "
      "    Tensor cache_set_sorted_unique_indices"
      ") -> (Tensor, Tensor)");
  DISPATCH_TO_CUDA("ssd_generate_row_addrs", ssd_generate_row_addrs_cuda);
  m.def(
      "ssd_update_row_addrs("
      "    Tensor ssd_row_addrs_curr, "
      "    Tensor inserted_ssd_weights_curr_next_map, "
      "    Tensor lxu_cache_locations_curr, "
      "    Tensor linear_index_inverse_indices_curr, "
      "    Tensor unique_indices_count_cumsum_curr, "
      "    Tensor cache_set_inverse_indices_curr, "
      "    Tensor lxu_cache_weights, "
      "    Tensor inserted_ssd_weights_next, "
      "    Tensor unique_indices_length_curr"
      ") -> ()");
  DISPATCH_TO_CUDA("ssd_update_row_addrs", ssd_update_row_addrs_cuda);
  m.def(
      "compact_indices("
      "    Tensor[] compact_indices, "
      "    Tensor compact_count, "
      "    Tensor[] indices, "
      "    Tensor masks, "
      "    Tensor count) -> ()");
  DISPATCH_TO_CUDA("compact_indices", compact_indices_cuda);
}
} // namespace
