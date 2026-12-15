/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "deeplearning/fbgemm/fbgemm_gpu/fb/src/dram_kv_embedding_cache/oneflow_enrichment.h"
#include "deeplearning/fbgemm/fbgemm_gpu/src/dram_kv_embedding_cache/dram_kv_embedding_cache.h"

#include <fmt/format.h>
#include <folly/Synchronized.h>
#include <folly/system/EnvUtil.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include "aiplatform/gmpp/experimental/training_ps/gen-cpp2/TrainingParameterServerService.h"
#include "caffe2/torch/fb/distributed/wireSerializer/WireSerializer.h"
#include "servicerouter/client/cpp2/mocks/MockSRClientFactory.h"
#include "thrift/lib/cpp2/util/ScopedServerInterfaceThread.h"

namespace kv_mem {

namespace {

int64_t decodeInt64(const float* encoded) {
  uint64_t value = 0;
  for (int64_t index = 0; index < oneflow_enrichment::kDibitsPerInt64;
       ++index) {
    const auto dibit =
        static_cast<uint64_t>(std::lround(encoded[index] * 2.0f - 1.0f)) & 0x3;
    value |= dibit << (index * 2);
  }
  return static_cast<int64_t>(value);
}

} // namespace

TEST(OneFlowEnrichmentTest, EncodesVariableLengthIdListsWithPadding) {
  const std::vector<int64_t> hashedIds{101, 202};
  const std::vector<int64_t> unhashedIds{1001, 2002};
  const oneflow_enrichment::OpenTabBackend::IdListPayloadMap payloads{
      {1001, {11, 22}},
      {2002, {31, 32, 33, 34, 35, 36, 37, 38, 39}},
  };
  constexpr int64_t kMaxTags = 8;
  constexpr int64_t kCacheDim = kMaxTags * oneflow_enrichment::kDibitsPerInt64;

  const auto result = oneflow_enrichment::prepareInt64ListPayloadTensors<float>(
      hashedIds, unhashedIds, payloads, kCacheDim);

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->indices.sizes(), at::IntArrayRef({2}));
  EXPECT_EQ(result->weights.sizes(), at::IntArrayRef({2, kCacheDim}));
  EXPECT_EQ(result->count.item<int64_t>(), 2);
  const auto weights = result->weights.contiguous();
  const float* values = weights.const_data_ptr<float>();
  EXPECT_EQ(decodeInt64(values), 11);
  EXPECT_EQ(decodeInt64(values + 32), 22);
  EXPECT_EQ(decodeInt64(values + 64), 0);
  EXPECT_EQ(decodeInt64(values + kCacheDim), 31);
  EXPECT_EQ(decodeInt64(values + kCacheDim + 7 * 32), 38);
}

TEST(OneFlowEnrichmentTest, EncodesIdListsIntoRowWithOptimizerStatePadding) {
  // Physical cache row = 256-dim embedding + pad4(rowwise optimizer state).
  const std::vector<int64_t> hashedIds{101};
  const std::vector<int64_t> unhashedIds{1001};
  const oneflow_enrichment::OpenTabBackend::IdListPayloadMap payloads{
      {1001, {11, 22, 33, 44, 55, 66, 77, 88, 99}},
  };
  constexpr int64_t kIdWidth = 8 * oneflow_enrichment::kDibitsPerInt64;
  constexpr int64_t kPhysicalRowDim = kIdWidth + 4;

  const auto result = oneflow_enrichment::prepareInt64ListPayloadTensors<float>(
      hashedIds, unhashedIds, payloads, kPhysicalRowDim);

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->weights.sizes(), at::IntArrayRef({1, kIdWidth}));
  const auto weights = result->weights.contiguous();
  const float* values = weights.const_data_ptr<float>();
  EXPECT_EQ(decodeInt64(values), 11);
  EXPECT_EQ(decodeInt64(values + 7 * 32), 88);
}

TEST(OneFlowEnrichmentTest, RejectsRowNarrowerThanOneId) {
  const std::vector<int64_t> hashedIds{101};
  const std::vector<int64_t> unhashedIds{1001};
  const oneflow_enrichment::OpenTabBackend::IdListPayloadMap payloads{
      {1001, {11}},
  };
  EXPECT_FALSE(
      oneflow_enrichment::prepareInt64ListPayloadTensors<float>(
          hashedIds, unhashedIds, payloads, 16)
          .has_value());
}

TEST(OneFlowEnrichmentTest, WritesNegativeRowForEmptyListAndSkipsAbsentId) {
  // 1001 answered with no IDs (negative cache entry), 2002 never answered.
  const std::vector<int64_t> hashedIds{101, 202};
  const std::vector<int64_t> unhashedIds{1001, 2002};
  const oneflow_enrichment::OpenTabBackend::IdListPayloadMap payloads{
      {1001, {}},
  };
  constexpr int64_t kCacheDim = 8 * oneflow_enrichment::kDibitsPerInt64;

  const auto result = oneflow_enrichment::prepareInt64ListPayloadTensors<float>(
      hashedIds, unhashedIds, payloads, kCacheDim);

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->indices.item<int64_t>(), 101);
  const auto weights = result->weights.contiguous();
  const float* values = weights.const_data_ptr<float>();
  // Every slot holds the no-payload marker, which encodes to non-zero weights
  // so the cache does not re-fetch the row (is_weights_all_zero is false).
  for (int64_t slot = 0; slot < 8; ++slot) {
    EXPECT_EQ(
        decodeInt64(values + slot * 32),
        oneflow_enrichment::kIdListNoPayloadId);
  }
  EXPECT_TRUE(std::all_of(values, values + kCacheDim, [](float value) {
    return value == 2.0f;
  }));
}

TEST(OneFlowEnrichmentTest, DropsReservedIdsFromPayloadAndPadsWithZero) {
  const std::vector<int64_t> hashedIds{101};
  const std::vector<int64_t> unhashedIds{1001};
  const oneflow_enrichment::OpenTabBackend::IdListPayloadMap payloads{
      {1001,
       {oneflow_enrichment::kIdListNoPayloadId,
        11,
        oneflow_enrichment::kIdListPaddingId,
        22}},
  };
  constexpr int64_t kCacheDim = 3 * oneflow_enrichment::kDibitsPerInt64;

  const auto result = oneflow_enrichment::prepareInt64ListPayloadTensors<float>(
      hashedIds, unhashedIds, payloads, kCacheDim);

  ASSERT_TRUE(result.has_value());
  const auto weights = result->weights.contiguous();
  const float* values = weights.const_data_ptr<float>();
  const std::vector<int64_t> expected{
      11, 22, oneflow_enrichment::kIdListPaddingId};
  std::vector<int64_t> decoded;
  decoded.reserve(expected.size());
  for (int64_t slot = 0; slot < 3; ++slot) {
    decoded.push_back(decodeInt64(values + slot * 32));
  }
  EXPECT_EQ(decoded, expected);
}

TEST(OneFlowEnrichmentTest, WritesNegativeRowForAllReservedPayload) {
  // A payload holding only reserved values carries no real IDs: it must become
  // a negative-cache row, not an all-zero row that is re-fetched every step.
  const std::vector<int64_t> hashedIds{101};
  const std::vector<int64_t> unhashedIds{1001};
  const oneflow_enrichment::OpenTabBackend::IdListPayloadMap payloads{
      {1001,
       {oneflow_enrichment::kIdListPaddingId,
        oneflow_enrichment::kIdListNoPayloadId}},
  };
  constexpr int64_t kCacheDim = 3 * oneflow_enrichment::kDibitsPerInt64;

  const auto result = oneflow_enrichment::prepareInt64ListPayloadTensors<float>(
      hashedIds, unhashedIds, payloads, kCacheDim);

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->indices.item<int64_t>(), 101);
  const auto weights = result->weights.contiguous();
  const float* values = weights.const_data_ptr<float>();
  const std::vector<int64_t> expected(
      3, oneflow_enrichment::kIdListNoPayloadId);
  std::vector<int64_t> decoded;
  decoded.reserve(expected.size());
  for (int64_t slot = 0; slot < 3; ++slot) {
    decoded.push_back(decodeInt64(values + slot * 32));
  }
  EXPECT_EQ(decoded, expected);
}

TEST(OneFlowEnrichmentTest, CountsOnlyNonEmptyIdListPayloads) {
  const oneflow_enrichment::OpenTabBackend::IdListPayloadMap payloads{
      {1001, {11, 22}},
      {2002, {}},
      {3003, {33}},
  };
  EXPECT_EQ(oneflow_enrichment::countNonEmptyPayloads(payloads), 2);
}

struct MetaHeader {
  int64_t key;
  uint32_t timestamp;
  uint32_t count : 31;
  bool used : 1;
};

template <typename WeightType>
void expectMissingWholeRowZeroed(at::ScalarType scalarType) {
  constexpr int64_t kEmbeddingDim = 16;
  const auto hashSizeCumsum = at::tensor({0, 100000}, at::kLong);
  DramKVEmbeddingCache<WeightType> cache(
      kEmbeddingDim,
      /*uniform_init_lower=*/-0.1,
      /*uniform_init_upper=*/0.1,
      /*feature_evict_config=*/std::nullopt,
      /*num_shards=*/4,
      /*num_threads=*/4,
      /*row_storage_bitwidth=*/sizeof(WeightType) * 8,
      /*backend_return_whole_row=*/true,
      /*enable_async_update=*/false,
      /*table_dims=*/std::nullopt,
      hashSizeCumsum,
      /*is_training=*/false,
      /*disable_random_init=*/true);
  auto output = at::ones({1, kEmbeddingDim}, scalarType);

  cache.get_range_from_snapshot(
      output, /*start=*/0, /*length=*/1, /*snapshot_handle=*/nullptr);

  EXPECT_TRUE(at::equal(output, at::zeros_like(output))) << output;
}

TEST(DramKVEmbeddingCacheMissingRowTest, ZeroesCompleteFloatRow) {
  expectMissingWholeRowZeroed<float>(at::kFloat);
}

TEST(DramKVEmbeddingCacheMissingRowTest, ZeroesCompleteHalfRow) {
  expectMissingWholeRowZeroed<at::Half>(at::kHalf);
}

class DramKVEmbeddingCacheTest : public ::testing::Test {
 protected:
  static constexpr int EMBEDDING_DIM = 16;
  static constexpr int NUM_SHARDS = 4;

  void SetUp() override {
    FLAGS_logtostderr = true;
    FLAGS_minloglevel = 0;

    auto hash_size_cumsum = at::tensor({0, 100000}, at::kLong);

    dram_cache_ = std::make_shared<DramKVEmbeddingCache<float>>(
        EMBEDDING_DIM,
        /*uniform_init_lower=*/-0.1,
        /*uniform_init_upper=*/0.1,
        /*feature_evict_config=*/std::nullopt,
        NUM_SHARDS,
        /*num_threads=*/4,
        /*row_storage_bitwidth=*/32,
        /*backend_return_whole_row=*/false,
        /*enable_async_update=*/false,
        /*table_dims=*/std::nullopt,
        hash_size_cumsum,
        /*is_training=*/false,
        /*disable_random_init=*/true);
  }

  void TearDown() override {
    dram_cache_.reset();
  }

  // Thin wrappers named after the core cache APIs they exercise, so test bodies
  // read like direct calls into the cache under test.
  void set_kv_db_async(
      DramKVEmbeddingCache<float>& cache,
      int64_t id,
      float value = 1.0f) {
    auto indices = at::tensor({id}, at::kLong);
    auto weights = at::full(
        {1, EMBEDDING_DIM}, value, at::TensorOptions().dtype(at::kFloat));
    auto count = at::tensor({1}, at::kLong);
    folly::coro::blockingWait(cache.set_kv_db_async(indices, weights, count));
  }

  void set_kv_db_async(
      DramKVEmbeddingCache<float>& cache,
      const std::vector<int64_t>& ids,
      float value = 1.0f) {
    auto num = static_cast<int64_t>(ids.size());
    auto indices = at::tensor(ids, at::kLong);
    auto weights = at::full(
        {num, EMBEDDING_DIM}, value, at::TensorOptions().dtype(at::kFloat));
    auto count = at::tensor({num}, at::kLong);
    folly::coro::blockingWait(cache.set_kv_db_async(indices, weights, count));
  }

  // Build a standalone float cache with focused overrides for each test.
  std::shared_ptr<DramKVEmbeddingCache<float>> makeCache(
      bool enable_ssd_backend,
      int num_shards = NUM_SHARDS,
      bool is_training = false,
      bool disable_random_init = true,
      double uniform_init_lower = -0.1,
      double uniform_init_upper = 0.1) {
    auto hash_size_cumsum = at::tensor({0, 100000}, at::kLong);
    return std::make_shared<DramKVEmbeddingCache<float>>(
        EMBEDDING_DIM,
        uniform_init_lower,
        uniform_init_upper,
        /*feature_evict_config=*/std::nullopt,
        num_shards,
        /*num_threads=*/4,
        /*row_storage_bitwidth=*/32,
        /*backend_return_whole_row=*/false,
        /*enable_async_update=*/false,
        /*table_dims=*/std::nullopt,
        hash_size_cumsum,
        is_training,
        disable_random_init,
        /*enable_raw_embedding_streaming=*/false,
        /*res_store_shards=*/0,
        /*res_server_port=*/0,
        /*table_names=*/std::vector<std::string>{},
        /*table_offsets=*/std::vector<int64_t>{},
        /*table_sizes=*/std::vector<int64_t>{},
        /*enrichment_config=*/std::nullopt,
        /*enable_ssd_backend=*/enable_ssd_backend);
  }

  // Look up the block for `id` and report its dirty bit. The dirty state lives
  // in the owning shard's pool, so query get_dirty() on that same pool.
  bool isKeyDirty(DramKVEmbeddingCache<float>& cache, int64_t id) {
    auto& kv_store = cache.get_kv_store();
    for (int shard = 0; shard < cache.get_num_shards(); ++shard) {
      auto rlmap = kv_store.by(shard).rlock();
      auto it = rlmap->find(id);
      if (it != rlmap->end()) {
        return kv_store.pool_by(shard)->get_dirty(it->second);
      }
    }
    ADD_FAILURE() << "key " << id << " not found in any shard";
    return false;
  }

  float featureScoreRate(DramKVEmbeddingCache<float>& cache, int64_t id) {
    auto& kv_store = cache.get_kv_store();
    for (int shard = 0; shard < cache.get_num_shards(); ++shard) {
      auto rlmap = kv_store.by(shard).rlock();
      auto it = rlmap->find(id);
      if (it != rlmap->end()) {
        return FixedBlockPool::get_feature_score_rate(it->second);
      }
    }
    ADD_FAILURE() << "key " << id << " not found in any shard";
    return 0.0f;
  }

  // Clear the dirty bit for `id` so a subsequent write must re-set it.
  void clearDirty(DramKVEmbeddingCache<float>& cache, int64_t id) {
    auto& kv_store = cache.get_kv_store();
    for (int shard = 0; shard < cache.get_num_shards(); ++shard) {
      auto rlmap = kv_store.by(shard).rlock();
      auto it = rlmap->find(id);
      if (it != rlmap->end()) {
        kv_store.pool_by(shard)->clear_dirty(it->second);
        return;
      }
    }
    ADD_FAILURE() << "key " << id << " not found to clear dirty";
  }

  // Write a single row through the metaheader storage path. The key is encoded
  // into the first 8 bytes of the row, mirroring how checkpoint restore feeds
  // weights-with-metaheader into the cache.
  void set_kv_with_metaheader_to_storage(
      DramKVEmbeddingCache<float>& cache,
      int64_t id) {
    const int64_t metaheader_dim =
        static_cast<int64_t>(FixedBlockPool::get_metaheader_dim<float>());
    const int64_t total_width = metaheader_dim + EMBEDDING_DIM;
    auto weights =
        at::zeros({1, total_width}, at::TensorOptions().dtype(at::kFloat));
    FixedBlockPool::set_key(weights[0].data_ptr(), id);
    cache.set_kv_with_metaheader_to_storage(weights);
  }

  // Same restore path, with a non-zero row carrying a saved `timestamp`.
  void restoreRowWithTimestamp(
      DramKVEmbeddingCache<float>& cache,
      int64_t id,
      uint32_t timestamp) {
    const auto metaheader_dim =
        static_cast<int64_t>(FixedBlockPool::get_metaheader_dim<float>());
    auto row = at::ones(
        {1, metaheader_dim + EMBEDDING_DIM},
        at::TensorOptions().dtype(at::kFloat));
    FixedBlockPool::set_key(row[0].data_ptr(), id);
    FixedBlockPool::set_timestamp(row[0].data_ptr(), timestamp);
    cache.set_kv_with_metaheader_to_storage(row);
  }

  // inference_set_kv_db_async requires feature_evict_ to be a
  // TimeThresholdBasedEvict (CHECK in the method), so build the cache with a
  // BY_TIMESTAMP_THRESHOLD feature-evict config (MANUAL trigger needs no extra
  // fields).
  std::shared_ptr<DramKVEmbeddingCache<float>> makeCacheWithTimeThresholdEvict(
      bool enable_ssd_backend) {
    auto feature_evict_config = c10::make_intrusive<FeatureEvictConfig>(
        /*trigger_mode=*/static_cast<int64_t>(EvictTriggerMode::MANUAL),
        /*trigger_strategy=*/
        static_cast<int64_t>(EvictTriggerStrategy::BY_TIMESTAMP_THRESHOLD),
        /*trigger_step_interval=*/std::nullopt,
        /*mem_util_threshold_in_GB=*/std::nullopt,
        /*ttls_in_mins=*/std::nullopt,
        /*counter_thresholds=*/std::nullopt,
        /*counter_decay_rates=*/std::nullopt,
        /*feature_score_counter_decay_rates=*/std::nullopt,
        /*training_id_eviction_trigger_count=*/std::nullopt,
        /*training_id_keep_count=*/std::nullopt,
        /*enable_eviction_for_feature_score_eviction_policy=*/std::nullopt,
        /*l2_weight_thresholds=*/std::nullopt,
        /*embedding_dims=*/std::nullopt);
    auto hash_size_cumsum = at::tensor({0, 100000}, at::kLong);
    return std::make_shared<DramKVEmbeddingCache<float>>(
        EMBEDDING_DIM,
        /*uniform_init_lower=*/-0.1,
        /*uniform_init_upper=*/0.1,
        feature_evict_config,
        NUM_SHARDS,
        /*num_threads=*/4,
        /*row_storage_bitwidth=*/32,
        /*backend_return_whole_row=*/false,
        /*enable_async_update=*/false,
        /*table_dims=*/std::nullopt,
        hash_size_cumsum,
        /*is_training=*/false,
        /*disable_random_init=*/true,
        /*enable_raw_embedding_streaming=*/false,
        /*res_store_shards=*/0,
        /*res_server_port=*/0,
        /*table_names=*/std::vector<std::string>{},
        /*table_offsets=*/std::vector<int64_t>{},
        /*table_sizes=*/std::vector<int64_t>{},
        /*enrichment_config=*/std::nullopt,
        /*enable_ssd_backend=*/enable_ssd_backend);
  }

  // Thin wrapper named after the core API, mirroring set_kv_db_async.
  void inference_set_kv_db_async(
      DramKVEmbeddingCache<float>& cache,
      int64_t id,
      float value = 1.0f,
      std::optional<uint32_t> inplace_update_ts = std::nullopt) {
    auto indices = at::tensor({id}, at::kLong);
    auto weights = at::full(
        {1, EMBEDDING_DIM}, value, at::TensorOptions().dtype(at::kFloat));
    auto count = at::tensor({1}, at::kLong);
    folly::coro::blockingWait(cache.inference_set_kv_db_async(
        indices, weights, count, inplace_update_ts));
  }

  // set_kv_zch_eviction_metadata_async is a no-op unless feature_evict_ is a
  // FeatureScoreBasedEvict, so build the cache with a BY_FEATURE_SCORE config.
  // hash_size_cumsum = {0, 100000} -> a single sub-table, so the per-sub-table
  // vectors are size 1.
  std::shared_ptr<DramKVEmbeddingCache<float>> makeCacheWithFeatureScoreEvict(
      bool enable_ssd_backend,
      int64_t ttl_in_mins = 1,
      std::optional<c10::intrusive_ptr<EnrichmentConfig>> enrichment_config =
          std::nullopt) {
    auto feature_evict_config = c10::make_intrusive<FeatureEvictConfig>(
        /*trigger_mode=*/static_cast<int64_t>(EvictTriggerMode::MANUAL),
        /*trigger_strategy=*/
        static_cast<int64_t>(EvictTriggerStrategy::BY_FEATURE_SCORE),
        /*trigger_step_interval=*/std::nullopt,
        /*mem_util_threshold_in_GB=*/std::nullopt,
        /*ttls_in_mins=*/std::vector<int64_t>{ttl_in_mins},
        /*counter_thresholds=*/std::nullopt,
        /*counter_decay_rates=*/std::nullopt,
        /*feature_score_counter_decay_rates=*/std::vector<double>{0.5},
        /*training_id_eviction_trigger_count=*/std::vector<int64_t>{1000},
        /*training_id_keep_count=*/std::vector<int64_t>{100},
        /*enable_eviction_for_feature_score_eviction_policy=*/
        std::vector<int8_t>{1},
        /*l2_weight_thresholds=*/std::nullopt,
        /*embedding_dims=*/std::nullopt);
    auto hash_size_cumsum = at::tensor({0, 100000}, at::kLong);
    return std::make_shared<DramKVEmbeddingCache<float>>(
        EMBEDDING_DIM,
        /*uniform_init_lower=*/-0.1,
        /*uniform_init_upper=*/0.1,
        feature_evict_config,
        NUM_SHARDS,
        /*num_threads=*/4,
        /*row_storage_bitwidth=*/32,
        /*backend_return_whole_row=*/false,
        /*enable_async_update=*/false,
        /*table_dims=*/std::nullopt,
        hash_size_cumsum,
        /*is_training=*/false,
        /*disable_random_init=*/true,
        /*enable_raw_embedding_streaming=*/false,
        /*res_store_shards=*/0,
        /*res_server_port=*/0,
        /*table_names=*/std::vector<std::string>{},
        /*table_offsets=*/std::vector<int64_t>{},
        /*table_sizes=*/std::vector<int64_t>{},
        std::move(enrichment_config),
        /*enable_ssd_backend=*/enable_ssd_backend);
  }

  // Thin wrapper named after the core API, mirroring set_kv_db_async.
  void set_kv_zch_eviction_metadata_async(
      DramKVEmbeddingCache<float>& cache,
      int64_t id,
      float engage_rate = 1.0f) {
    auto indices = at::tensor({id}, at::kLong);
    auto count = at::tensor({1}, at::kLong);
    auto engage_rates =
        at::full({1}, engage_rate, at::TensorOptions().dtype(at::kFloat));
    folly::coro::blockingWait(
        cache.set_kv_zch_eviction_metadata_async(indices, count, engage_rates));
  }

  // pause/resume are no-ops unless is_training, and a MANUAL trigger lets the
  // test decide when a round starts. A triggered round starts paused.
  std::shared_ptr<DramKVEmbeddingCache<float>> makeTrainingCacheWithManualEvict(
      bool backend_return_whole_row = false,
      std::optional<c10::intrusive_ptr<EnrichmentConfig>> enrichment_config =
          std::nullopt,
      bool is_training = true) {
    auto feature_evict_config = c10::make_intrusive<FeatureEvictConfig>(
        /*trigger_mode=*/static_cast<int64_t>(EvictTriggerMode::MANUAL),
        /*trigger_strategy=*/
        static_cast<int64_t>(EvictTriggerStrategy::BY_TIMESTAMP),
        /*trigger_step_interval=*/std::nullopt,
        /*mem_util_threshold_in_GB=*/std::nullopt,
        /*ttls_in_mins=*/std::vector<int64_t>{60},
        /*counter_thresholds=*/std::nullopt,
        /*counter_decay_rates=*/std::nullopt,
        /*feature_score_counter_decay_rates=*/std::nullopt,
        /*training_id_eviction_trigger_count=*/std::nullopt,
        /*training_id_keep_count=*/std::nullopt,
        /*enable_eviction_for_feature_score_eviction_policy=*/std::nullopt,
        /*l2_weight_thresholds=*/std::nullopt,
        /*embedding_dims=*/std::nullopt);
    auto hash_size_cumsum = at::tensor({0, 100000}, at::kLong);
    return std::make_shared<DramKVEmbeddingCache<float>>(
        EMBEDDING_DIM,
        /*uniform_init_lower=*/-0.1,
        /*uniform_init_upper=*/0.1,
        feature_evict_config,
        NUM_SHARDS,
        /*num_threads=*/4,
        /*row_storage_bitwidth=*/32,
        backend_return_whole_row,
        /*enable_async_update=*/false,
        /*table_dims=*/std::nullopt,
        hash_size_cumsum,
        is_training,
        /*disable_random_init=*/true,
        /*enable_raw_embedding_streaming=*/false,
        /*res_store_shards=*/0,
        /*res_server_port=*/0,
        /*table_names=*/std::vector<std::string>{},
        /*table_offsets=*/std::vector<int64_t>{},
        /*table_sizes=*/std::vector<int64_t>{},
        std::move(enrichment_config));
  }

  // The in-memory test backend serves a deterministic non-zero row for any id,
  // so enrichment queries need no external service.
  static c10::intrusive_ptr<EnrichmentConfig> makeTestEnrichmentConfig() {
    return c10::make_intrusive<EnrichmentConfig>(
        static_cast<int64_t>(EnrichmentType::IN_MEMORY_TEST_ONLY),
        /*provider_name=*/"",
        /*client_id=*/"",
        /*enrichment_dim=*/EMBEDDING_DIM,
        static_cast<int64_t>(EnrichmentResponseFormat::THRIFT_FLOAT));
  }

  // Thin wrapper over the enrichment query, with the hashed id doubling as the
  // unhashed one.
  void set_embedding_cache_enrich_query_id_async(
      DramKVEmbeddingCache<float>& cache,
      const std::vector<int64_t>& ids) {
    auto indices = at::tensor(ids, at::kLong);
    cache.set_embedding_cache_enrich_query_id_async(
        indices,
        indices.clone(),
        at::tensor({static_cast<int64_t>(ids.size())}, at::kLong));
  }

  // Copies the row's timestamp while holding the shard read lock, so the value
  // never races a write made under the write lock. nullopt if `id` is absent.
  std::optional<uint32_t> readTimestamp(
      DramKVEmbeddingCache<float>& cache,
      int64_t id) {
    auto& kv_store = cache.get_kv_store();
    for (int shard = 0; shard < cache.get_num_shards(); ++shard) {
      auto rlmap = kv_store.by(shard).rlock();
      auto it = rlmap->find(id);
      if (it != rlmap->end()) {
        return FixedBlockPool::get_timestamp(it->second);
      }
    }
    return std::nullopt;
  }

  bool hasRow(DramKVEmbeddingCache<float>& cache, int64_t id) {
    return readTimestamp(cache, id).has_value();
  }

  // Like readTimestamp, for the row's feature score.
  std::optional<float> readFeatureScore(
      DramKVEmbeddingCache<float>& cache,
      int64_t id) {
    auto& kv_store = cache.get_kv_store();
    for (int shard = 0; shard < cache.get_num_shards(); ++shard) {
      auto rlmap = kv_store.by(shard).rlock();
      auto it = rlmap->find(id);
      if (it != rlmap->end()) {
        return FixedBlockPool::get_feature_score_rate(it->second);
      }
    }
    return std::nullopt;
  }

  uint32_t getTimestamp(DramKVEmbeddingCache<float>& cache, int64_t id) {
    const auto timestamp = readTimestamp(cache, id);
    EXPECT_TRUE(timestamp.has_value()) << "key " << id << " not found";
    return timestamp.value_or(0);
  }

  void setTimestamp(
      DramKVEmbeddingCache<float>& cache,
      int64_t id,
      uint32_t timestamp) {
    auto& kv_store = cache.get_kv_store();
    for (int shard = 0; shard < cache.get_num_shards(); ++shard) {
      auto wlmap = kv_store.by(shard).wlock();
      auto it = wlmap->find(id);
      if (it != wlmap->end()) {
        FixedBlockPool::set_timestamp(it->second, timestamp);
        return;
      }
    }
    ADD_FAILURE() << "key " << id << " not found";
  }

  // Waits until the row's timestamp, read under the shard lock, reaches
  // `at_least`: the refresh this asserts on has then landed.
  bool waitForTimestampAtLeast(
      DramKVEmbeddingCache<float>& cache,
      int64_t id,
      uint32_t at_least,
      std::chrono::milliseconds timeout) {
    cache.resume_ongoing_eviction();
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (readTimestamp(cache, id).value_or(0) < at_least) {
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
  }

  // Completion signal for the two negative tests (refresh switch off, and a
  // non-training cache) whose earlier query hits only existing rows. Such an
  // all-hit query fetches nothing and clears laser_write_in_progress_ at the
  // end of its chain, and the probe row is written by a later admitted query,
  // so the probe row appearing happens-after that query finished; a dropped
  // query schedules nothing in these two modes. This is not a general drain
  // signal: a query that fetches can clear the flag before its asynchronous
  // write lands.
  bool waitForEnrichedRow(
      DramKVEmbeddingCache<float>& cache,
      int64_t missing_id,
      std::chrono::milliseconds timeout) {
    // A training-mode set_kv_db_async pauses enrichment writes until the step
    // finishes; release them as the end of a training step would.
    cache.resume_ongoing_eviction();
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!hasRow(cache, missing_id)) {
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      set_embedding_cache_enrich_query_id_async(cache, {missing_id});
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
  }

  // Runs one triggered eviction round to completion.
  void runEvictionRound(DramKVEmbeddingCache<float>& cache) {
    cache.trigger_feature_evict();
    cache.resume_ongoing_eviction(/*force_resume=*/true);
    EXPECT_TRUE(waitForEvictionIdle(cache, std::chrono::seconds(10)));
    cache.wait_until_eviction_done();
  }

  // Thin wrapper over EmbeddingKVDB::get, the host callback behind get_cuda.
  void get(
      DramKVEmbeddingCache<float>& cache,
      const std::vector<int64_t>& ids) {
    auto num = static_cast<int64_t>(ids.size());
    auto weights =
        at::zeros({num, EMBEDDING_DIM}, at::TensorOptions().dtype(at::kFloat));
    cache.get(
        at::tensor(ids, at::kLong), weights, at::tensor({num}, at::kLong));
  }

  // Returns false if the eviction round is still ongoing after `timeout`.
  bool waitForEvictionIdle(
      DramKVEmbeddingCache<float>& cache,
      std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (cache.is_evicting()) {
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
  }

  std::shared_ptr<DramKVEmbeddingCache<float>> dram_cache_;
};

// Test: get_kv_metadata_rows returns correct shape and key for single inserted
// id
TEST_F(DramKVEmbeddingCacheTest, SingleKeyMetadata) {
  const int64_t test_id = 42;
  set_kv_db_async(*dram_cache_, test_id, 2.5f);

  auto indices = at::tensor({test_id}, at::kLong);
  auto count = at::tensor({1}, at::kLong);
  auto metadata = dram_cache_->get_kv_metadata_rows(indices, count);

  const int64_t expected_dim =
      static_cast<int64_t>(FixedBlockPool::get_metaheader_dim<float>());
  EXPECT_EQ(metadata.dim(), 2);
  EXPECT_EQ(metadata.size(0), 1);
  EXPECT_EQ(metadata.size(1), expected_dim);
  EXPECT_EQ(metadata.dtype(), at::kFloat);
  static_assert(sizeof(MetaHeader) == 16, "MetaHeader must be 16 bytes");

  MetaHeader header{};
  std::memcpy(&header, metadata.data_ptr<float>(), sizeof(MetaHeader));

  EXPECT_EQ(header.key, test_id);
  EXPECT_TRUE(header.used);
  EXPECT_GT(header.timestamp, 0u);
  // count may be 0 initially or updated depending on implementation
  EXPECT_GE(header.count, 0u);
}

// A key can be evicted after input sharding but before its shard lock is
// acquired. Missing rows retain the zero-initialized metadata instead of
// aborting the process.
TEST_F(DramKVEmbeddingCacheTest, MissingKeyMetadataReturnsZeroRow) {
  constexpr int64_t present_id = 42;
  constexpr int64_t missing_id = 99;
  set_kv_db_async(*dram_cache_, present_id, 2.5f);

  auto indices = at::tensor({present_id, missing_id}, at::kLong);
  auto count = at::tensor({2}, at::kLong);
  auto metadata = dram_cache_->get_kv_metadata_rows(indices, count);

  const int64_t metadata_dim =
      static_cast<int64_t>(FixedBlockPool::get_metaheader_dim<float>());
  MetaHeader present_header{};
  std::memcpy(
      &present_header, metadata[0].data_ptr<float>(), sizeof(MetaHeader));
  EXPECT_EQ(present_header.key, present_id);
  EXPECT_TRUE(present_header.used);
  EXPECT_TRUE(at::equal(metadata[1], at::zeros({metadata_dim}, at::kFloat)));
}

// Test: get_kv_metadata_rows returns correct metadata for multiple keys across
// shards
TEST_F(DramKVEmbeddingCacheTest, MultipleKeysMetadata) {
  std::vector<int64_t> keys = {1, 2, 3, 10, 100, 1000};
  set_kv_db_async(*dram_cache_, keys, 1.0f);

  auto indices = at::tensor(keys, at::kLong);
  auto count = at::tensor({static_cast<int64_t>(keys.size())}, at::kLong);
  auto metadata = dram_cache_->get_kv_metadata_rows(indices, count);

  const int64_t expected_dim =
      static_cast<int64_t>(FixedBlockPool::get_metaheader_dim<float>());
  EXPECT_EQ(
      metadata.sizes(),
      at::IntArrayRef({static_cast<int64_t>(keys.size()), expected_dim}));

  auto* md_ptr = metadata.data_ptr<float>();
  const int64_t stride = expected_dim;
  for (size_t i = 0; i < keys.size(); ++i) {
    MetaHeader header{};
    std::memcpy(&header, md_ptr + i * stride, sizeof(MetaHeader));
    EXPECT_EQ(header.key, keys[i]) << "Mismatch at index " << i;
    EXPECT_TRUE(header.used) << "Used flag false for key " << keys[i];
    EXPECT_GT(header.timestamp, 0u) << "Timestamp not set for key " << keys[i];
  }
}

// Test: get_kv_metadata_rows with empty input returns empty tensor with correct
// dim
TEST_F(DramKVEmbeddingCacheTest, EmptyInputReturnsEmpty) {
  auto indices = at::empty({0}, at::kLong);
  auto count = at::tensor({0}, at::kLong);
  auto metadata = dram_cache_->get_kv_metadata_rows(indices, count);

  const int64_t expected_dim =
      static_cast<int64_t>(FixedBlockPool::get_metaheader_dim<float>());
  EXPECT_EQ(metadata.dim(), 2);
  EXPECT_EQ(metadata.size(0), 0);
  EXPECT_EQ(metadata.size(1), expected_dim);
}

// Test: get_kv_metadata_rows reflects updated timestamp after re-insert
TEST_F(DramKVEmbeddingCacheTest, TimestampUpdatesOnReinsert) {
  const int64_t test_id = 7;
  set_kv_db_async(*dram_cache_, test_id, 1.0f);

  auto indices = at::tensor({test_id}, at::kLong);
  auto count = at::tensor({1}, at::kLong);
  auto metadata1 = dram_cache_->get_kv_metadata_rows(indices, count);
  MetaHeader h1{};
  std::memcpy(&h1, metadata1.data_ptr<float>(), sizeof(MetaHeader));

  // Sleep to ensure timestamp advances (timestamp is in seconds)
  std::this_thread::sleep_for(std::chrono::seconds(2));

  // Re-insert same key to update timestamp
  set_kv_db_async(*dram_cache_, test_id, 3.0f);
  auto metadata2 = dram_cache_->get_kv_metadata_rows(indices, count);
  MetaHeader h2{};
  std::memcpy(&h2, metadata2.data_ptr<float>(), sizeof(MetaHeader));

  EXPECT_EQ(h2.key, test_id);
  EXPECT_TRUE(h2.used);
  EXPECT_GE(h2.timestamp, h1.timestamp);
}

// Test: get_kv_metadata_rows works with float16 weight type via separate cache
// instance
TEST_F(DramKVEmbeddingCacheTest, HalfPrecisionMetadataDim) {
  auto hash_size_cumsum = at::tensor({0, 100000}, at::kLong);
  auto dram_cache_half = std::make_shared<DramKVEmbeddingCache<at::Half>>(
      EMBEDDING_DIM,
      -0.1,
      0.1,
      std::nullopt,
      NUM_SHARDS,
      4,
      16,
      false,
      false,
      std::nullopt,
      hash_size_cumsum,
      false,
      true);

  // Insert one key
  auto indices = at::tensor({5}, at::kLong);
  auto weights =
      at::full({1, EMBEDDING_DIM}, 1.0, at::TensorOptions().dtype(at::kHalf));
  auto count = at::tensor({1}, at::kLong);
  folly::coro::blockingWait(
      dram_cache_half->set_kv_db_async(indices, weights, count));

  auto metadata = dram_cache_half->get_kv_metadata_rows(indices, count);
  const int64_t expected_dim =
      static_cast<int64_t>(FixedBlockPool::get_metaheader_dim<at::Half>());
  // 16 bytes / 2 bytes per half = 8
  EXPECT_EQ(expected_dim, 8);
  EXPECT_EQ(metadata.sizes(), at::IntArrayRef({1, expected_dim}));
  EXPECT_EQ(metadata.dtype(), at::kHalf);

  // Decode first 8 bytes as int64 key from half tensor raw bytes
  int64_t decoded_key = 0;
  std::memcpy(&decoded_key, metadata.data_ptr<at::Half>(), sizeof(int64_t));
  EXPECT_EQ(decoded_key, 5);
}

// Test: by default get() leaves a triggered eviction round paused; only the
// backward write-back resumes it.
TEST_F(DramKVEmbeddingCacheTest, GetLeavesTriggeredEvictionPausedByDefault) {
  auto cache = makeTrainingCacheWithManualEvict();
  const std::vector<int64_t> ids{1, 2, 3, 4, 5, 6, 7, 8};
  set_kv_db_async(*cache, ids);
  cache->trigger_feature_evict();
  ASSERT_TRUE(cache->is_evicting());

  get(*cache, ids);

  EXPECT_FALSE(waitForEvictionIdle(*cache, std::chrono::milliseconds(500)));
  // FeatureEvict destruction blocks on a round that is still paused.
  cache->wait_until_eviction_done();
}

// Test: with resume-after-get enabled, get() resumes a triggered eviction
// round, which then runs to completion.
TEST_F(DramKVEmbeddingCacheTest, GetResumesTriggeredEvictionWhenEnabled) {
  auto cache = makeTrainingCacheWithManualEvict();
  cache->set_resume_eviction_after_get(true);
  const std::vector<int64_t> ids{1, 2, 3, 4, 5, 6, 7, 8};
  set_kv_db_async(*cache, ids);
  cache->trigger_feature_evict();
  ASSERT_TRUE(cache->is_evicting());

  get(*cache, ids);

  EXPECT_TRUE(waitForEvictionIdle(*cache, std::chrono::seconds(10)));
  cache->wait_until_eviction_done();
}

// Test: a get() with zero lookups returns early but still resumes eviction when
// resume-after-get is enabled.
TEST_F(DramKVEmbeddingCacheTest, EmptyGetResumesTriggeredEvictionWhenEnabled) {
  auto cache = makeTrainingCacheWithManualEvict();
  cache->set_resume_eviction_after_get(true);
  set_kv_db_async(*cache, std::vector<int64_t>{1, 2, 3, 4, 5, 6, 7, 8});
  cache->trigger_feature_evict();
  ASSERT_TRUE(cache->is_evicting());

  get(*cache, std::vector<int64_t>{});

  EXPECT_TRUE(waitForEvictionIdle(*cache, std::chrono::seconds(10)));
  cache->wait_until_eviction_done();
}

// Two hours old: past the 60-minute TTL of makeTrainingCacheWithManualEvict.
// Test: mid-round, MEM_UTIL reports no demand without reading the memory
// size, whose shard locks the round holds.
TEST_F(DramKVEmbeddingCacheTest, MemUtilSkipsReadingMidRound) {
  auto feature_evict_config = c10::make_intrusive<FeatureEvictConfig>(
      /*trigger_mode=*/static_cast<int64_t>(EvictTriggerMode::MEM_UTIL),
      /*trigger_strategy=*/
      static_cast<int64_t>(EvictTriggerStrategy::BY_TIMESTAMP),
      /*trigger_step_interval=*/std::nullopt,
      /*mem_util_threshold_in_GB=*/1,
      /*ttls_in_mins=*/std::vector<int64_t>{60},
      /*counter_thresholds=*/std::nullopt,
      /*counter_decay_rates=*/std::nullopt,
      /*feature_score_counter_decay_rates=*/std::nullopt,
      /*training_id_eviction_trigger_count=*/std::nullopt,
      /*training_id_keep_count=*/std::nullopt,
      /*enable_eviction_for_feature_score_eviction_policy=*/std::nullopt,
      /*l2_weight_thresholds=*/std::nullopt,
      /*embedding_dims=*/std::nullopt);
  auto cache = std::make_shared<DramKVEmbeddingCache<float>>(
      EMBEDDING_DIM,
      /*uniform_init_lower=*/-0.1,
      /*uniform_init_upper=*/0.1,
      feature_evict_config,
      NUM_SHARDS,
      /*num_threads=*/4,
      /*row_storage_bitwidth=*/32,
      /*backend_return_whole_row=*/false,
      /*enable_async_update=*/false,
      /*table_dims=*/std::nullopt,
      at::tensor({0, 100000}, at::kLong),
      /*is_training=*/true,
      /*disable_random_init=*/true);
  set_kv_db_async(*cache, 1);
  cache->resume_ongoing_eviction();
  const auto idle =
      cache->should_trigger_evict(/*step=*/1, /*free_mem_bytes=*/0);
  ASSERT_TRUE(std::get<1>(idle));
  ASSERT_GT(std::get<2>(idle), 0);

  // A triggered round starts paused, so it stays in progress.
  cache->trigger_feature_evict();
  ASSERT_TRUE(cache->is_evicting());

  EXPECT_EQ(
      cache->should_trigger_evict(/*step=*/2, /*free_mem_bytes=*/0),
      std::make_tuple(false, false, int64_t{0}));
  cache->resume_ongoing_eviction(/*force_resume=*/true);
  EXPECT_TRUE(waitForEvictionIdle(*cache, std::chrono::seconds(10)));
}

constexpr uint32_t kStaleAgeSeconds = 2 * 3600;
constexpr int64_t kProbeId = 999;

// Test: with the opt-in, an enrichment query that hits an existing row moves
// its timestamp to now.
TEST_F(DramKVEmbeddingCacheTest, EnrichQueryHitRefreshesTimestampWhenEnabled) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_REFRESH_TIMESTAMP_ON_ENRICH_HIT", "1", /*overwrite=*/1);
  auto cache = makeTrainingCacheWithManualEvict(
      /*backend_return_whole_row=*/false, makeTestEnrichmentConfig());
  constexpr int64_t hot_id = 11;
  set_kv_db_async(*cache, hot_id);
  const uint32_t before_query = FixedBlockPool::current_timestamp();
  setTimestamp(*cache, hot_id, before_query - kStaleAgeSeconds);

  set_embedding_cache_enrich_query_id_async(*cache, {hot_id});

  EXPECT_TRUE(waitForTimestampAtLeast(
      *cache, hot_id, before_query, std::chrono::seconds(10)));
}

TEST_F(DramKVEmbeddingCacheTest, DestructionWaitsForPendingTimestampRefresh) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_REFRESH_TIMESTAMP_ON_ENRICH_HIT", "1", /*overwrite=*/1);
  auto cache = makeTrainingCacheWithManualEvict(
      /*backend_return_whole_row=*/false, makeTestEnrichmentConfig());
  constexpr int64_t id = 11;
  set_kv_db_async(*cache, id);
  cache->resume_ongoing_eviction();
  auto indices = at::tensor({id}, at::kLong);
  auto count = at::tensor({1}, at::kLong);

  auto& kv_store = cache->get_kv_store();
  int shard_id = -1;
  for (int shard = 0; shard < cache->get_num_shards(); ++shard) {
    auto rlmap = kv_store.by(shard).rlock();
    if (rlmap->contains(id)) {
      shard_id = shard;
      break;
    }
  }
  ASSERT_GE(shard_id, 0);

  std::promise<void> destroy_started;
  auto started = destroy_started.get_future();
  std::future<void> destroyed;
  {
    // The refresh cannot finish its write-locked pass until this read lock is
    // released. Destroying the cache must wait for that pass and its cleanup.
    auto rlmap = kv_store.by(shard_id).rlock();
    cache->refresh_hit_timestamps_async(indices, count);
    destroyed = std::async(std::launch::async, [&cache, &destroy_started] {
      destroy_started.set_value();
      cache.reset();
    });
    EXPECT_EQ(
        started.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    EXPECT_EQ(
        destroyed.wait_for(std::chrono::milliseconds(100)),
        std::future_status::timeout);
  }
  EXPECT_EQ(
      destroyed.wait_for(std::chrono::seconds(10)), std::future_status::ready);
  destroyed.get();
}

TEST_F(DramKVEmbeddingCacheTest, TimestampRefreshRecoversAfterAsyncFailure) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_REFRESH_TIMESTAMP_ON_ENRICH_HIT", "1", /*overwrite=*/1);
  auto cache = makeTrainingCacheWithManualEvict(
      /*backend_return_whole_row=*/false, makeTestEnrichmentConfig());
  constexpr int64_t id = 11;
  set_kv_db_async(*cache, id);
  const auto before_refresh = FixedBlockPool::current_timestamp();
  setTimestamp(*cache, id, before_refresh - kStaleAgeSeconds);
  cache->resume_ongoing_eviction();
  auto indices = at::tensor({id}, at::kLong);
  auto count = at::tensor({1}, at::kLong);

  // An undefined count tensor throws inside the asynchronous shard-input pass.
  cache->refresh_hit_timestamps_async(indices, at::Tensor{});
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (readTimestamp(*cache, id).value_or(0) < before_refresh &&
         std::chrono::steady_clock::now() < deadline) {
    cache->refresh_hit_timestamps_async(indices, count);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_GE(getTimestamp(*cache, id), before_refresh);
}

// Test: without the opt-in, an enrichment query leaves a hit row's timestamp
// as it was.
TEST_F(DramKVEmbeddingCacheTest, EnrichQueryHitKeepsTimestampByDefault) {
  folly::test::EnvVarSaver env_saver;
  unsetenv("KVZCH_REFRESH_TIMESTAMP_ON_ENRICH_HIT");
  auto cache = makeTrainingCacheWithManualEvict(
      /*backend_return_whole_row=*/false, makeTestEnrichmentConfig());
  constexpr int64_t hot_id = 11;
  set_kv_db_async(*cache, hot_id);
  const uint32_t stale = FixedBlockPool::current_timestamp() - kStaleAgeSeconds;
  setTimestamp(*cache, hot_id, stale);

  set_embedding_cache_enrich_query_id_async(*cache, {hot_id});
  ASSERT_TRUE(waitForEnrichedRow(*cache, kProbeId, std::chrono::seconds(10)));

  EXPECT_EQ(getTimestamp(*cache, hot_id), stale);
}

// Test: TTL eviction keeps a row the enrichment query keeps hitting and evicts
// an equally old row nobody queried.
TEST_F(DramKVEmbeddingCacheTest, TtlEvictionKeepsRowsHitByEnrichQuery) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_REFRESH_TIMESTAMP_ON_ENRICH_HIT", "1", /*overwrite=*/1);
  auto cache = makeTrainingCacheWithManualEvict(
      /*backend_return_whole_row=*/false, makeTestEnrichmentConfig());
  constexpr int64_t hot_id = 21;
  constexpr int64_t cold_id = 22;
  set_kv_db_async(*cache, std::vector<int64_t>{hot_id, cold_id});
  const uint32_t stale = FixedBlockPool::current_timestamp() - kStaleAgeSeconds;
  setTimestamp(*cache, hot_id, stale);
  setTimestamp(*cache, cold_id, stale);

  const uint32_t before_query = FixedBlockPool::current_timestamp();
  set_embedding_cache_enrich_query_id_async(*cache, {hot_id});
  ASSERT_TRUE(waitForTimestampAtLeast(
      *cache, hot_id, before_query, std::chrono::seconds(10)));
  runEvictionRound(*cache);

  EXPECT_TRUE(hasRow(*cache, hot_id));
  EXPECT_FALSE(hasRow(*cache, cold_id));
}

// Test: with the opt-in, a restored row is stamped with the restore time
// instead of the timestamp saved in the checkpoint.
TEST_F(DramKVEmbeddingCacheTest, RestoreRestampsTimestampWhenEnabled) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_RESTAMP_ON_RESTORE", "1", /*overwrite=*/1);
  auto cache =
      makeTrainingCacheWithManualEvict(/*backend_return_whole_row=*/true);
  constexpr int64_t id = 31;
  const uint32_t before_restore = FixedBlockPool::current_timestamp();

  restoreRowWithTimestamp(*cache, id, before_restore - kStaleAgeSeconds);

  EXPECT_GE(getTimestamp(*cache, id), before_restore);
  EXPECT_FALSE(cache->restores_row_timestamps());
}

// Test: without the opt-in, a restored row keeps the checkpointed timestamp.
TEST_F(DramKVEmbeddingCacheTest, RestoreKeepsCheckpointTimestampByDefault) {
  folly::test::EnvVarSaver env_saver;
  unsetenv("KVZCH_RESTAMP_ON_RESTORE");
  auto cache =
      makeTrainingCacheWithManualEvict(/*backend_return_whole_row=*/true);
  constexpr int64_t id = 31;
  const uint32_t stale = FixedBlockPool::current_timestamp() - kStaleAgeSeconds;

  restoreRowWithTimestamp(*cache, id, stale);

  EXPECT_EQ(getTimestamp(*cache, id), stale);
  EXPECT_TRUE(cache->restores_row_timestamps());
}

// Test: a restore without the whole row has no saved timestamp to copy, so
// restored rows carry the restore time.
TEST_F(DramKVEmbeddingCacheTest, WeightsOnlyRestoreStampsRestoreTime) {
  folly::test::EnvVarSaver env_saver;
  unsetenv("KVZCH_RESTAMP_ON_RESTORE");
  auto cache =
      makeTrainingCacheWithManualEvict(/*backend_return_whole_row=*/false);
  constexpr int64_t id = 31;
  const uint32_t before_restore = FixedBlockPool::current_timestamp();

  cache->set_range_to_storage(
      at::ones({1, EMBEDDING_DIM}, at::kFloat), id, /*length=*/1);

  EXPECT_GE(getTimestamp(*cache, id), before_restore);
  EXPECT_FALSE(cache->restores_row_timestamps());
}

// Test: rows written by enrichment count toward the per-table row count that
// the ID_COUNT trigger reads.
TEST_F(DramKVEmbeddingCacheTest, EnrichmentWritesCountTowardBoundRows) {
  auto cache = makeCacheWithFeatureScoreEvict(
      /*enable_ssd_backend=*/false,
      /*ttl_in_mins=*/0,
      makeTestEnrichmentConfig());
  const std::vector<int64_t> ids{11, 12, 13};

  for (const auto id : ids) {
    ASSERT_TRUE(waitForEnrichedRow(*cache, id, std::chrono::seconds(10)));
  }

  const std::vector<int64_t> expected{static_cast<int64_t>(ids.size())};
  EXPECT_EQ(cache->get_feature_evict()->count_bound_rows_per_table(), expected);
}

// Test: with KVZCH_FS_INCREMENTAL_HISTOGRAM, which no round rebuilds, the
// writes that replace a stored row's score recount it: replace_scores rescores
// keys 0-2 and a restore keys 3-4, above keys 5-9. The row count stays, and the
// next round evicts by the new scores; counted at their old scores, keys 0-4
// would fill the buckets the round evicts, and keys 5-9 would all stay.
TEST_F(DramKVEmbeddingCacheTest, IncrementalHistogramRecountsReplacedScores) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  constexpr int64_t kRows = 10;
  // One-wide score buckets; a round keeps half of the rows.
  auto feature_evict_config = c10::make_intrusive<FeatureEvictConfig>(
      /*trigger_mode=*/static_cast<int64_t>(EvictTriggerMode::MANUAL),
      /*trigger_strategy=*/
      static_cast<int64_t>(EvictTriggerStrategy::BY_FEATURE_SCORE),
      /*trigger_step_interval=*/std::nullopt,
      /*mem_util_threshold_in_GB=*/std::nullopt,
      /*ttls_in_mins=*/std::vector<int64_t>{0},
      /*counter_thresholds=*/std::nullopt,
      /*counter_decay_rates=*/std::nullopt,
      /*feature_score_counter_decay_rates=*/std::vector<double>{1.0},
      /*training_id_eviction_trigger_count=*/std::vector<int64_t>{kRows / 2},
      /*training_id_keep_count=*/std::vector<int64_t>{kRows / 2},
      /*enable_eviction_for_feature_score_eviction_policy=*/
      std::vector<int8_t>{1},
      /*l2_weight_thresholds=*/std::nullopt,
      /*embedding_dims=*/std::nullopt,
      /*threshold_calculation_bucket_stride=*/1.0,
      /*threshold_calculation_bucket_num=*/1000);
  auto cache = std::make_shared<DramKVEmbeddingCache<float>>(
      EMBEDDING_DIM,
      /*uniform_init_lower=*/-0.1,
      /*uniform_init_upper=*/0.1,
      feature_evict_config,
      NUM_SHARDS,
      /*num_threads=*/4,
      /*row_storage_bitwidth=*/32,
      /*backend_return_whole_row=*/false,
      /*enable_async_update=*/false,
      /*table_dims=*/std::nullopt,
      /*hash_size_cumsum=*/at::tensor({0, 100000}, at::kLong),
      /*is_training=*/true,
      /*disable_random_init=*/true);
  const auto write = [&](const at::Tensor& ids,
                         const at::Tensor& scores,
                         bool replace_scores) {
    return cache->set_rows_with_feature_score(
        ids,
        at::ones({ids.size(0), EMBEDDING_DIM}, at::kFloat),
        at::tensor({ids.size(0)}, at::kLong),
        scores,
        /*overwrite=*/false,
        replace_scores,
        /*trainer_rows=*/false);
  };
  // Keys 0-9 at scores 0.5-9.5.
  write(
      at::arange(kRows, at::kLong),
      at::arange(kRows, at::kFloat) + 0.5,
      /*replace_scores=*/false);
  EXPECT_EQ(
      write(
          at::arange(3, at::kLong),
          at::arange(3, at::kFloat) + 100.5,
          /*replace_scores=*/true),
      (kv_db::FeatureScoreWriteCounts{.skipped_existing = 3, .rescored = 3}));
  const auto metaheader_dim =
      static_cast<int64_t>(FixedBlockPool::get_metaheader_dim<float>());
  auto saved = at::ones({2, metaheader_dim + EMBEDDING_DIM}, at::kFloat);
  for (int64_t r = 0; r < 2; ++r) {
    FixedBlockPool::set_key(saved[r].data_ptr(), 3 + r);
    FixedBlockPool::set_feature_score_rate(saved[r].data_ptr(), 103.5f + r);
  }
  cache->set_kv_with_metaheader_to_storage(saved);

  EXPECT_EQ(
      cache->get_feature_evict()->count_bound_rows_per_table(),
      std::vector<int64_t>{kRows});
  runEvictionRound(*cache);
  for (int64_t key = 0; key < kRows; ++key) {
    EXPECT_EQ(hasRow(*cache, key), key < kRows / 2) << key;
  }
}

// Test: a key past the tables' hash size fails the write before any row is
// stored, rather than aborting in feature score eviction.
TEST_F(DramKVEmbeddingCacheTest, FeatureScoreWritesRejectKeysPastTheTables) {
  auto cache = makeCacheWithFeatureScoreEvict(
      /*enable_ssd_backend=*/false, /*ttl_in_mins=*/0);
  EXPECT_THROW(
      cache->set_rows_with_feature_score(
          at::tensor({5, 100000}, at::kLong),
          at::ones({2, EMBEDDING_DIM}, at::kFloat),
          at::tensor({2}, at::kLong),
          at::ones({2}, at::kFloat),
          /*overwrite=*/false,
          /*replace_scores=*/false,
          /*trainer_rows=*/false),
      c10::Error);
  EXPECT_EQ(static_cast<int64_t>(cache->get_num_rows()), 0);
}

// Test: in training, a feature score write waits out a stream write (a
// checkpoint restore), though not a forward's laser pause, and a stream write
// waits for a feature score write that started first, so that neither
// interleaves its rows with the other's. Each wait is checked over a window,
// which can miss a missing wait but fails falsely only on a stall longer than
// kTimeout.
TEST_F(DramKVEmbeddingCacheTest, FeatureScoreWritesAndStreamWritesWaitInTurn) {
  auto cache = makeCache(
      /*enable_ssd_backend=*/false, NUM_SHARDS, /*is_training=*/true);
  const auto write = [&](int64_t id) {
    return cache->set_rows_with_feature_score(
        at::tensor({id}, at::kLong),
        at::ones({1, EMBEDDING_DIM}, at::kFloat),
        at::tensor({1}, at::kLong),
        at::ones({1}, at::kFloat),
        /*overwrite=*/false,
        /*replace_scores=*/false,
        /*trainer_rows=*/false);
  };
  constexpr auto kWindow = std::chrono::milliseconds(100);
  // Bounds the waits that must end, so that a regression reports the wait that
  // did not.
  constexpr auto kTimeout = std::chrono::seconds(10);

  // A forward's laser pause, which outlasts the stream write.
  cache->pause_laser_write();
  const auto stream_state = cache->pause_for_stream_write();
  auto write_during_stream =
      std::async(std::launch::async, [&] { return write(1); });
  EXPECT_EQ(write_during_stream.wait_for(kWindow), std::future_status::timeout);
  cache->resume_after_stream_write(stream_state);
  const auto woken = write_during_stream.wait_for(kTimeout);
  // Ends the forward's pause, which also wakes a write left asleep, so that
  // the test ends.
  cache->resume_laser_write();
  EXPECT_EQ(woken, std::future_status::ready);
  EXPECT_EQ(
      write_during_stream.get(),
      (kv_db::FeatureScoreWriteCounts{.inserted = 1}));

  // One key, so one shard task, which holds the write until released.
  std::promise<void> entered;
  std::promise<void> release;
  auto released = release.get_future().share();
  cache->set_feature_score_write_hook_for_test([&](int /*shard_id*/) {
    entered.set_value();
    EXPECT_EQ(released.wait_for(kTimeout), std::future_status::ready);
  });
  auto write_before_stream =
      std::async(std::launch::async, [&] { return write(2); });
  ASSERT_EQ(entered.get_future().wait_for(kTimeout), std::future_status::ready);
  auto stream = std::async(
      std::launch::async, [&] { return cache->pause_for_stream_write(); });
  EXPECT_EQ(stream.wait_for(kWindow), std::future_status::timeout);
  release.set_value();
  EXPECT_EQ(write_before_stream.wait_for(kTimeout), std::future_status::ready);
  EXPECT_EQ(
      write_before_stream.get(),
      (kv_db::FeatureScoreWriteCounts{.inserted = 1}));
  EXPECT_EQ(stream.wait_for(kTimeout), std::future_status::ready);
  cache->resume_after_stream_write(stream.get());
  cache->set_feature_score_write_hook_for_test(nullptr);
}

// Test: the write-locked refresh re-finds every row: a row evicted after the
// caller's lookup is skipped, and a row stamped in the future is pulled back to
// now.
TEST_F(DramKVEmbeddingCacheTest, WlockRefreshSkipsEvictedAndClampsFutureRows) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_REFRESH_TIMESTAMP_ON_ENRICH_HIT", "1", /*overwrite=*/1);
  auto cache = makeTrainingCacheWithManualEvict(
      /*backend_return_whole_row=*/false, makeTestEnrichmentConfig());
  constexpr int64_t hot_id = 41;
  constexpr int64_t evicted_id = 42;
  constexpr int64_t future_id = 43;
  set_kv_db_async(*cache, std::vector<int64_t>{hot_id, evicted_id, future_id});
  const uint32_t now = FixedBlockPool::current_timestamp();
  setTimestamp(*cache, hot_id, now - 10);
  setTimestamp(*cache, evicted_id, now - kStaleAgeSeconds);
  setTimestamp(*cache, future_id, now - 10);
  runEvictionRound(*cache);
  ASSERT_FALSE(hasRow(*cache, evicted_id));
  // Set after eviction: a timestamp ahead of the evictor's clock underflows
  // its unsigned age check and would be evicted.
  setTimestamp(*cache, future_id, now + 3600);

  const std::vector<int64_t> ids{hot_id, evicted_id, future_id};
  for (int shard = 0; shard < cache->get_num_shards(); ++shard) {
    cache->refresh_hit_timestamps_under_wlock(shard, ids);
  }
  const uint32_t after_refresh = FixedBlockPool::current_timestamp();

  EXPECT_GE(getTimestamp(*cache, hot_id), now);
  EXPECT_FALSE(hasRow(*cache, evicted_id));
  EXPECT_GE(getTimestamp(*cache, future_id), now);
  EXPECT_LE(getTimestamp(*cache, future_id), after_refresh);
}

// Test: enrichment-query refreshes racing metadata reads, training reads and
// eviction rounds (of other rows) never move a row's timestamp backwards.
TEST_F(
    DramKVEmbeddingCacheTest,
    ConcurrentRefreshReadsAndEvictionKeepTimestampsMonotonic) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_REFRESH_TIMESTAMP_ON_ENRICH_HIT", "1", /*overwrite=*/1);
  auto cache = makeTrainingCacheWithManualEvict(
      /*backend_return_whole_row=*/false, makeTestEnrichmentConfig());
  std::vector<int64_t> hot_ids;
  std::vector<int64_t> cold_ids;
  for (int64_t id = 100; id < 164; ++id) {
    (id % 2 == 0 ? hot_ids : cold_ids).push_back(id);
  }
  set_kv_db_async(*cache, hot_ids);
  set_kv_db_async(*cache, cold_ids);
  const uint32_t start = FixedBlockPool::current_timestamp();
  // Hot rows start inside the TTL so eviction never removes them; only the
  // stale cold rows are evicted while the hot rows are refreshed and read.
  for (const auto id : hot_ids) {
    setTimestamp(*cache, id, start - 10);
  }
  for (const auto id : cold_ids) {
    setTimestamp(*cache, id, start - kStaleAgeSeconds);
  }
  cache->resume_ongoing_eviction();

  std::atomic<bool> stop{false};
  std::atomic<int64_t> regressions{0};
  std::thread refresher([&] {
    while (!stop.load()) {
      set_embedding_cache_enrich_query_id_async(*cache, hot_ids);
      cache->resume_ongoing_eviction();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  });
  std::thread metadata_reader([&] {
    const auto indices = at::tensor(hot_ids, at::kLong);
    const auto count =
        at::tensor({static_cast<int64_t>(hot_ids.size())}, at::kLong);
    std::vector<uint32_t> last(hot_ids.size(), 0);
    const auto stride =
        static_cast<int64_t>(FixedBlockPool::get_metaheader_dim<float>());
    while (!stop.load()) {
      const auto metadata = cache->get_kv_metadata_rows(indices, count);
      for (size_t i = 0; i < hot_ids.size(); ++i) {
        MetaHeader header{};
        std::memcpy(
            &header,
            metadata.data_ptr<float>() + i * stride,
            sizeof(MetaHeader));
        if (header.key != hot_ids[i]) {
          continue;
        }
        if (header.timestamp < last[i]) {
          regressions++;
        }
        last[i] = header.timestamp;
      }
    }
  });
  std::thread training_reader([&] {
    while (!stop.load()) {
      get(*cache, hot_ids);
    }
  });
  std::thread evictor([&] {
    while (!stop.load()) {
      cache->trigger_feature_evict();
      cache->resume_ongoing_eviction(/*force_resume=*/true);
      waitForEvictionIdle(*cache, std::chrono::seconds(5));
    }
  });
  std::this_thread::sleep_for(std::chrono::seconds(3));
  stop.store(true);
  refresher.join();
  metadata_reader.join();
  training_reader.join();
  evictor.join();
  cache->wait_until_eviction_done();

  EXPECT_EQ(regressions.load(), 0);
  int64_t refreshed = 0;
  for (const auto id : hot_ids) {
    if (readTimestamp(*cache, id).value_or(0) >= start) {
      refreshed++;
    }
  }
  EXPECT_GT(refreshed, 0);
  int64_t evicted = 0;
  for (const auto id : cold_ids) {
    evicted += hasRow(*cache, id) ? 0 : 1;
  }
  EXPECT_GT(evicted, 0);
}

// Test: a directly constructed is_training=false cache neither refreshes nor
// restamps. The production wrapper always passes true, even when reused by a
// publish/eval job, so this test does not establish production job isolation.
TEST_F(DramKVEmbeddingCacheTest, NonTrainingCacheKeepsTimestamps) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_REFRESH_TIMESTAMP_ON_ENRICH_HIT", "1", /*overwrite=*/1);
  setenv("KVZCH_RESTAMP_ON_RESTORE", "1", /*overwrite=*/1);
  auto cache = makeTrainingCacheWithManualEvict(
      /*backend_return_whole_row=*/false,
      makeTestEnrichmentConfig(),
      /*is_training=*/false);
  constexpr int64_t hot_id = 51;
  set_kv_db_async(*cache, hot_id);
  const uint32_t stale = FixedBlockPool::current_timestamp() - kStaleAgeSeconds;
  setTimestamp(*cache, hot_id, stale);
  set_embedding_cache_enrich_query_id_async(*cache, {hot_id});
  ASSERT_TRUE(waitForEnrichedRow(*cache, kProbeId, std::chrono::seconds(10)));
  EXPECT_EQ(getTimestamp(*cache, hot_id), stale);

  auto restore_cache = makeTrainingCacheWithManualEvict(
      /*backend_return_whole_row=*/true,
      /*enrichment_config=*/std::nullopt,
      /*is_training=*/false);
  constexpr int64_t restored_id = 52;
  restoreRowWithTimestamp(*restore_cache, restored_id, stale);
  EXPECT_EQ(getTimestamp(*restore_cache, restored_id), stale);
  EXPECT_TRUE(restore_cache->restores_row_timestamps());
}

TEST_F(DramKVEmbeddingCacheTest, PipelinedReadMatchesLegacy) {
  folly::test::EnvVarSaver env_saver;
  unsetenv("KVZCH_DRAM_LOOKUP_PREFETCH_DISTANCE");
  unsetenv("KVZCH_SKIP_DRAM_PERF_TIMING");
  auto legacy_cache = makeCache(/*enable_ssd_backend=*/false, /*num_shards=*/1);

  setenv("KVZCH_DRAM_LOOKUP_PREFETCH_DISTANCE", "8", /*overwrite=*/1);
  setenv("KVZCH_SKIP_DRAM_PERF_TIMING", "1", /*overwrite=*/1);
  auto pipelined_cache =
      makeCache(/*enable_ssd_backend=*/false, /*num_shards=*/1);

  std::vector<int64_t> stored_ids;
  for (int64_t id = 1; id <= 20; ++id) {
    stored_ids.push_back(id);
  }
  set_kv_db_async(*legacy_cache, stored_ids, /*value=*/2.5f);
  set_kv_db_async(*pipelined_cache, stored_ids, /*value=*/2.5f);

  std::vector<int64_t> requested_ids = stored_ids;
  requested_ids.push_back(3);
  requested_ids.push_back(100001);
  requested_ids.push_back(-1);
  requested_ids.push_back(25);
  auto indices = at::tensor(requested_ids, at::kLong);
  auto count = at::tensor({23}, at::kLong);
  auto legacy_weights = at::full(
      {24, EMBEDDING_DIM}, -7.0f, at::TensorOptions().dtype(at::kFloat));
  auto pipelined_weights = legacy_weights.clone();

  folly::coro::blockingWait(
      legacy_cache->get_kv_db_async(indices, legacy_weights, count));
  folly::coro::blockingWait(
      pipelined_cache->get_kv_db_async(indices, pipelined_weights, count));

  EXPECT_TRUE(at::equal(legacy_weights, pipelined_weights));
  auto expected = at::full(
      {24, EMBEDDING_DIM}, -7.0f, at::TensorOptions().dtype(at::kFloat));
  expected.slice(/*dim=*/0, /*start=*/0, /*end=*/21).fill_(2.5f);
  expected[21].zero_();
  EXPECT_TRUE(at::equal(expected, pipelined_weights));
}

TEST_F(DramKVEmbeddingCacheTest, FoundMaskLeavesAbsentRowsUnwritten) {
  auto cache = makeCache(/*enable_ssd_backend=*/false, /*num_shards=*/1);
  set_kv_db_async(*cache, std::vector<int64_t>{1, 2}, /*value=*/2.5f);

  auto indices = at::tensor({1, 100001, -1, 2, 25}, at::kLong);
  auto count = at::tensor({4}, at::kLong);
  auto weights = at::full(
      {indices.numel(), EMBEDDING_DIM},
      -7.0f,
      at::TensorOptions().dtype(at::kFloat));
  auto found_mask =
      at::full({indices.numel()}, 7, at::TensorOptions().dtype(at::kByte));

  folly::coro::blockingWait(cache->get_kv_db_async_with_found_mask(
      indices, weights, count, found_mask));

  auto expected_weights = at::full_like(weights, -7.0f);
  expected_weights[0].fill_(2.5f);
  expected_weights[3].fill_(2.5f);
  EXPECT_TRUE(at::equal(expected_weights, weights));
  EXPECT_TRUE(
      at::equal(
          at::tensor({1, 0, 7, 1, 7}, at::TensorOptions().dtype(at::kByte)),
          found_mask));
}

TEST_F(
    DramKVEmbeddingCacheTest,
    FoundMaskWorksWithParallelShardInputAndReadSplits) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_PARALLEL_DRAM_SHARD_INPUT", "1", /*overwrite=*/1);
  setenv("KVZCH_DRAM_READ_SPLITS_PER_SHARD", "2", /*overwrite=*/1);
  setenv("KVZCH_DRAM_READ_SPLIT_ZERO_COPY", "1", /*overwrite=*/1);
  setenv("KVZCH_SKIP_DRAM_PERF_TIMING", "1", /*overwrite=*/1);
  auto cache = makeCache(/*enable_ssd_backend=*/false, NUM_SHARDS);

  constexpr int64_t kNumRows = 16384;
  std::vector<int64_t> stored_ids;
  stored_ids.reserve(kNumRows / 2);
  for (int64_t id = 0; id < kNumRows; id += 2) {
    stored_ids.push_back(id);
  }
  set_kv_db_async(*cache, stored_ids, /*value=*/2.5f);

  auto indices = at::arange(kNumRows, at::TensorOptions().dtype(at::kLong));
  auto count = at::tensor({kNumRows}, at::kLong);
  auto weights = at::full(
      {kNumRows, EMBEDDING_DIM}, -7.0f, at::TensorOptions().dtype(at::kFloat));
  auto found_mask =
      at::full({kNumRows}, 7, at::TensorOptions().dtype(at::kByte));

  folly::coro::blockingWait(cache->get_kv_db_async_with_found_mask(
      indices, weights, count, found_mask));

  const auto hit_indices =
      at::arange(0, kNumRows, 2, at::TensorOptions().dtype(at::kLong));
  auto expected_weights = at::full_like(weights, -7.0f);
  expected_weights.index_fill_(0, hit_indices, 2.5f);
  auto expected_found_mask = at::zeros_like(found_mask);
  expected_found_mask.index_fill_(0, hit_indices, 1);
  EXPECT_TRUE(at::equal(expected_weights, weights));
  EXPECT_TRUE(at::equal(expected_found_mask, found_mask));
}

// Test: a found-mask read with scores adds each found key's score, clamped at
// 0, once, and leaves the keys it misses absent, with and without the lookup
// prefetch and segmented shard reads.
TEST_F(DramKVEmbeddingCacheTest, FoundMaskReadAddsScoresToTheRowsFound) {
  // Enough keys for a segmented read; the even ones are stored, at score 1.
  constexpr int64_t kKeys = 20000;
  constexpr int64_t kStored = kKeys / 2;
  const auto stored = at::arange(0, kKeys, 2, at::kLong);
  for (const auto& [distance, segmented] :
       std::vector<std::pair<const char*, const char*>>{
           {"0", "0"}, {"8", "0"}, {"8", "1"}}) {
    std::shared_ptr<DramKVEmbeddingCache<float>> cache;
    {
      folly::test::EnvVarSaver env_saver;
      // Prefetch and segmented reads need the perf timing off, and segmented
      // reads parallel sharding.
      setenv("KVZCH_SKIP_DRAM_PERF_TIMING", "1", /*overwrite=*/1);
      setenv("KVZCH_PARALLEL_DRAM_SHARD_INPUT", "1", /*overwrite=*/1);
      setenv("KVZCH_DRAM_LOOKUP_PREFETCH_DISTANCE", distance, /*overwrite=*/1);
      setenv("KVZCH_DRAM_SEGMENTED_SHARD_READS", segmented, /*overwrite=*/1);
      cache = makeCacheWithFeatureScoreEvict(
          /*enable_ssd_backend=*/false, /*ttl_in_mins=*/0);
    }
    const auto config =
        std::string("distance ") + distance + ", segmented " + segmented;
    ASSERT_EQ(cache->get_dram_lookup_prefetch_distance(), std::stoi(distance))
        << config;
    ASSERT_EQ(
        cache->get_segmented_shard_reads_enabled(),
        std::string_view(segmented) == "1")
        << config;
    cache->set_rows_with_feature_score(
        stored,
        at::full({kStored, EMBEDDING_DIM}, 2.5f),
        at::tensor({kStored}, at::kLong),
        at::ones({kStored}),
        /*overwrite=*/false,
        /*replace_scores=*/false,
        /*trainer_rows=*/false);
    // Every key once, in random order, with scores in [-1, 3).
    auto gen = at::make_generator<at::CPUGeneratorImpl>(/*seed_in=*/23);
    const auto ids = at::randperm(kKeys, gen, at::kLong);
    const auto scores = at::rand({kKeys}, gen) * 4 - 1;
    auto weights = at::full({kKeys, EMBEDDING_DIM}, -7.0f);
    auto found = at::full({kKeys}, 7, at::kByte);
    folly::coro::blockingWait(cache->get_kv_db_async_with_found_mask(
        ids, weights, at::tensor({kKeys}, at::kLong), found, scores));

    const auto hit = ids.remainder(2).eq(0);
    EXPECT_TRUE(at::equal(found, hit.to(at::kByte))) << config;
    EXPECT_TRUE(
        at::equal(
            weights,
            at::where(
                hit.unsqueeze(1),
                at::full_like(weights, 2.5f),
                at::full_like(weights, -7.0f))))
        << config;
    std::vector<float> expected(kStored, 1.0f);
    const auto* ids_ptr = ids.const_data_ptr<int64_t>();
    const auto* scores_ptr = scores.const_data_ptr<float>();
    for (int64_t i = 0; i < kKeys; ++i) {
      if (ids_ptr[i] % 2 == 0) {
        expected[ids_ptr[i] / 2] += std::max(scores_ptr[i], 0.0f);
      }
    }
    std::vector<float> actual(kStored);
    for (int64_t i = 0; i < kStored; ++i) {
      actual[i] = readFeatureScore(*cache, 2 * i).value_or(-1.0f);
    }
    EXPECT_EQ(actual, expected) << config;
    EXPECT_EQ(static_cast<int64_t>(cache->get_num_rows()), kStored) << config;
  }
}

// Test: without feature score eviction, a found-mask read checks its scores as
// add_feature_scores_existing_only does, and adds none.
TEST_F(
    DramKVEmbeddingCacheTest,
    FoundMaskReadChecksScoresWithoutFeatureScores) {
  auto cache = makeCache(/*enable_ssd_backend=*/false);
  set_kv_db_async(*cache, std::vector<int64_t>{1, 2}, /*value=*/2.5f);
  const auto score_before = readFeatureScore(*cache, 1);
  const auto indices = at::tensor({1, 7, 2}, at::kLong);
  const auto count = at::tensor({3}, at::kLong);
  auto weights = at::full({3, EMBEDDING_DIM}, -7.0f);
  auto found = at::full({3}, 7, at::kByte);
  const auto read = [&](const at::Tensor& scores) {
    folly::coro::blockingWait(cache->get_kv_db_async_with_found_mask(
        indices, weights, count, found, scores));
  };

  read(at::tensor({0.5f, 1.0f, 2.0f}));
  EXPECT_TRUE(at::equal(found, at::tensor({1, 0, 1}, at::kByte)));
  EXPECT_TRUE(at::equal(weights[1], at::full({EMBEDDING_DIM}, -7.0f)));
  EXPECT_EQ(readFeatureScore(*cache, 1), score_before);
  EXPECT_FALSE(hasRow(*cache, 7));
  // Non-finite, too few, and not float.
  for (const auto& scores :
       {at::tensor({0.5f, std::numeric_limits<float>::quiet_NaN(), 2.0f}),
        at::tensor({0.5f, 1.0f}),
        at::tensor({1, 2, 3}, at::kLong)}) {
    EXPECT_THROW(read(scores), c10::Error);
  }
}

TEST_F(DramKVEmbeddingCacheTest, ParallelReadSplitsMatchLegacy) {
  folly::test::EnvVarSaver env_saver;
  unsetenv("KVZCH_DRAM_READ_SPLITS_PER_SHARD");
  unsetenv("KVZCH_DRAM_LOOKUP_PREFETCH_DISTANCE");
  unsetenv("KVZCH_SKIP_DRAM_PERF_TIMING");
  unsetenv("KVZCH_SKIP_DISABLED_INITIALIZERS");
  unsetenv("KVZCH_DRAM_READ_SPLIT_ZERO_COPY");
  auto legacy_cache = makeCache(/*enable_ssd_backend=*/false, /*num_shards=*/1);

  setenv("KVZCH_DRAM_READ_SPLITS_PER_SHARD", "4", /*overwrite=*/1);
  setenv("KVZCH_SKIP_DRAM_PERF_TIMING", "1", /*overwrite=*/1);
  setenv("KVZCH_SKIP_DISABLED_INITIALIZERS", "1", /*overwrite=*/1);
  auto copied_split_cache =
      makeCache(/*enable_ssd_backend=*/false, /*num_shards=*/1);
  setenv("KVZCH_DRAM_READ_SPLIT_ZERO_COPY", "1", /*overwrite=*/1);
  setenv("KVZCH_DRAM_LOOKUP_PREFETCH_DISTANCE", "8", /*overwrite=*/1);
  auto zero_copy_split_cache =
      makeCache(/*enable_ssd_backend=*/false, /*num_shards=*/1);

  constexpr int64_t stored_count = 8192;
  std::vector<int64_t> stored_ids;
  stored_ids.reserve(stored_count);
  for (int64_t id = 1; id <= stored_count; ++id) {
    stored_ids.push_back(id);
  }
  set_kv_db_async(*legacy_cache, stored_ids, /*value=*/2.5f);
  set_kv_db_async(*copied_split_cache, stored_ids, /*value=*/2.5f);
  set_kv_db_async(*zero_copy_split_cache, stored_ids, /*value=*/2.5f);

  std::vector<int64_t> requested_ids = stored_ids;
  requested_ids.push_back(7);
  requested_ids.push_back(100001);
  requested_ids.push_back(-1);
  requested_ids.push_back(9);
  const auto active_count = static_cast<int64_t>(requested_ids.size()) - 1;

  for (const auto index_type : {at::kInt, at::kLong}) {
    auto indices =
        at::tensor(requested_ids, at::TensorOptions().dtype(index_type));
    auto count =
        at::tensor({active_count}, at::TensorOptions().dtype(index_type));
    auto legacy_weights = at::full(
        {static_cast<int64_t>(requested_ids.size()), EMBEDDING_DIM},
        -7.0f,
        at::TensorOptions().dtype(at::kFloat));
    auto copied_split_weights = legacy_weights.clone();
    auto zero_copy_split_weights = legacy_weights.clone();

    folly::coro::blockingWait(
        legacy_cache->get_kv_db_async(indices, legacy_weights, count));
    folly::coro::blockingWait(copied_split_cache->get_kv_db_async(
        indices, copied_split_weights, count));
    folly::coro::blockingWait(zero_copy_split_cache->get_kv_db_async(
        indices, zero_copy_split_weights, count));

    EXPECT_TRUE(at::equal(legacy_weights, copied_split_weights));
    EXPECT_TRUE(at::equal(legacy_weights, zero_copy_split_weights));
    auto expected = at::full_like(zero_copy_split_weights, -7.0f);
    expected.slice(/*dim=*/0, /*start=*/0, /*end=*/stored_count + 1)
        .fill_(2.5f);
    expected[stored_count + 1].zero_();
    EXPECT_TRUE(at::equal(expected, zero_copy_split_weights));
  }
}

TEST_F(
    DramKVEmbeddingCacheTest,
    SkipDisabledInitializersKeepsEnabledRandomInitialization) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_SKIP_DISABLED_INITIALIZERS", "1", /*overwrite=*/1);
  auto cache = makeCache(
      /*enable_ssd_backend=*/false,
      /*num_shards=*/1,
      /*is_training=*/true,
      /*disable_random_init=*/false,
      /*uniform_init_lower=*/2.0,
      /*uniform_init_upper=*/3.0);

  auto indices = at::tensor({42}, at::kLong);
  auto weights = at::full(
      {1, EMBEDDING_DIM}, -7.0f, at::TensorOptions().dtype(at::kFloat));
  auto count = at::tensor({1}, at::kLong);
  folly::coro::blockingWait(cache->get_kv_db_async(indices, weights, count));

  EXPECT_TRUE(at::all(weights >= 2.0).item<bool>());
  EXPECT_TRUE(at::all(weights < 3.0).item<bool>());
}

TEST_F(DramKVEmbeddingCacheTest, ParallelShardInputMatchesLegacy) {
  folly::test::EnvVarSaver env_saver;
  constexpr int64_t active_count = 16384;
  constexpr int64_t tail_size = 8;
  constexpr int64_t num_keys = 1021;

  std::vector<int64_t> ids(active_count + tail_size);
  std::vector<float> last_value(num_keys + 1, -1.0f);
  for (int64_t i = 0; i < active_count; ++i) {
    ids[i] = i % 113 == 0 ? -1 : (i * 37) % num_keys + 1;
    if (ids[i] >= 0) {
      last_value[ids[i]] = static_cast<float>(i);
    }
  }
  for (int64_t i = active_count; std::cmp_less(i, ids.size()); ++i) {
    ids[i] = 50000 + i;
  }

  std::vector<int64_t> query_ids;
  query_ids.reserve(num_keys + tail_size + 3);
  for (int64_t id = 1; id <= num_keys; ++id) {
    query_ids.push_back(id);
  }
  for (int64_t i = 0; i < tail_size; ++i) {
    query_ids.push_back(50000 + active_count + i);
  }
  query_ids.push_back(-1);
  query_ids.push_back(99999);
  query_ids.push_back(7);

  for (const auto index_type : {at::kInt, at::kLong}) {
    unsetenv("KVZCH_PARALLEL_DRAM_SHARD_INPUT");
    auto legacy_cache = makeCache(/*enable_ssd_backend=*/false);
    setenv("KVZCH_PARALLEL_DRAM_SHARD_INPUT", "1", /*overwrite=*/1);
    auto parallel_cache = makeCache(/*enable_ssd_backend=*/false);

    auto indices = at::tensor(ids, at::TensorOptions().dtype(index_type));
    auto weights =
        at::arange(
            static_cast<double>(ids.size()),
            at::TensorOptions().dtype(at::kFloat))
            .view({static_cast<int64_t>(ids.size()), 1})
            .expand({static_cast<int64_t>(ids.size()), EMBEDDING_DIM})
            .contiguous();
    auto count =
        at::tensor({active_count}, at::TensorOptions().dtype(index_type));
    folly::coro::blockingWait(
        legacy_cache->set_kv_db_async(indices, weights, count));
    folly::coro::blockingWait(
        parallel_cache->set_kv_db_async(indices, weights, count));

    auto query = at::tensor(query_ids, at::TensorOptions().dtype(index_type));
    auto query_count = at::tensor(
        {static_cast<int64_t>(query_ids.size() - 1)},
        at::TensorOptions().dtype(index_type));
    auto legacy_weights = at::full(
        {static_cast<int64_t>(query_ids.size()), EMBEDDING_DIM},
        -7.0f,
        at::TensorOptions().dtype(at::kFloat));
    auto parallel_weights = legacy_weights.clone();
    folly::coro::blockingWait(
        legacy_cache->get_kv_db_async(query, legacy_weights, query_count));
    folly::coro::blockingWait(
        parallel_cache->get_kv_db_async(query, parallel_weights, query_count));

    EXPECT_TRUE(at::equal(legacy_weights, parallel_weights));
    auto expected = at::full_like(legacy_weights, -7.0f);
    for (int64_t row = 0; std::cmp_less(row, query_ids.size() - 1); ++row) {
      const auto id = query_ids[row];
      if (id < 0) {
        continue;
      }
      if (id <= num_keys) {
        expected[row].fill_(last_value[id]);
      } else {
        expected[row].zero_();
      }
    }
    EXPECT_TRUE(at::equal(expected, parallel_weights));
  }
}

TEST_F(DramKVEmbeddingCacheTest, ExecutorThreadCapRequiresTargetFastPath) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_DRAM_EXECUTOR_THREAD_CAP", "1", /*overwrite=*/1);
  setenv("KVZCH_PARALLEL_DRAM_SHARD_INPUT", "1", /*overwrite=*/1);
  setenv("KVZCH_SKIP_DRAM_PERF_TIMING", "1", /*overwrite=*/1);
  auto single_thread_cache = makeCache(/*enable_ssd_backend=*/false);
  EXPECT_EQ(single_thread_cache->get_executor_num_threads(), 1);

  constexpr int64_t kNumRows = 8192;
  auto indices = at::arange(kNumRows, at::TensorOptions().dtype(at::kLong));
  auto weights = at::full(
      {kNumRows, EMBEDDING_DIM}, 2.5f, at::TensorOptions().dtype(at::kFloat));
  auto count = at::tensor({kNumRows}, at::kLong);
  folly::coro::blockingWait(
      single_thread_cache->set_kv_db_async(indices, weights, count));
  auto output = at::zeros_like(weights);
  folly::coro::blockingWait(
      single_thread_cache->get_kv_db_async(indices, output, count));
  EXPECT_TRUE(at::equal(weights, output));

  setenv("KVZCH_DRAM_EXECUTOR_THREAD_CAP", "2", /*overwrite=*/1);
  auto capped_cache = makeCache(/*enable_ssd_backend=*/false);
  EXPECT_EQ(capped_cache->get_executor_num_threads(), 2);

  folly::coro::blockingWait(
      capped_cache->set_kv_db_async(indices, weights, count));
  output.zero_();
  folly::coro::blockingWait(
      capped_cache->get_kv_db_async(indices, output, count));
  EXPECT_TRUE(at::equal(weights, output));

  unsetenv("KVZCH_SKIP_DRAM_PERF_TIMING");
  auto refused_cache = makeCache(/*enable_ssd_backend=*/false);
  EXPECT_GE(refused_cache->get_executor_num_threads(), 4);

  setenv("KVZCH_SKIP_DRAM_PERF_TIMING", "1", /*overwrite=*/1);
  unsetenv("KVZCH_PARALLEL_DRAM_SHARD_INPUT");
  refused_cache = makeCache(/*enable_ssd_backend=*/false);
  EXPECT_GE(refused_cache->get_executor_num_threads(), 4);

  setenv("KVZCH_PARALLEL_DRAM_SHARD_INPUT", "1", /*overwrite=*/1);
  refused_cache = makeCache(
      /*enable_ssd_backend=*/false,
      NUM_SHARDS,
      /*is_training=*/false,
      /*disable_random_init=*/false);
  EXPECT_GE(refused_cache->get_executor_num_threads(), 4);
}

TEST_F(DramKVEmbeddingCacheTest, SegmentedShardReadsMatchMergedInput) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_PARALLEL_DRAM_SHARD_INPUT", "1", /*overwrite=*/1);
  setenv("KVZCH_SKIP_DRAM_PERF_TIMING", "1", /*overwrite=*/1);
  setenv("KVZCH_DRAM_LOOKUP_PREFETCH_DISTANCE", "8", /*overwrite=*/1);
  unsetenv("KVZCH_DRAM_READ_SPLITS_PER_SHARD");
  unsetenv("KVZCH_DRAM_EXECUTOR_THREAD_CAP");

  constexpr int64_t kStoredRows = 8192;
  constexpr int64_t kActiveRows = 16384;
  constexpr int64_t kTailRows = 8;
  std::vector<int64_t> stored_ids;
  stored_ids.reserve(kStoredRows);
  for (int64_t id = 1; id <= kStoredRows; ++id) {
    stored_ids.push_back(id);
  }

  for (const auto index_type : {at::kInt, at::kLong}) {
    unsetenv("KVZCH_DRAM_SEGMENTED_SHARD_READS");
    auto merged_cache = makeCache(/*enable_ssd_backend=*/false);
    setenv("KVZCH_DRAM_SEGMENTED_SHARD_READS", "1", /*overwrite=*/1);
    auto segmented_cache = makeCache(/*enable_ssd_backend=*/false);
    EXPECT_TRUE(segmented_cache->get_segmented_shard_reads_enabled());
    set_kv_db_async(*merged_cache, stored_ids, /*value=*/2.5f);
    set_kv_db_async(*segmented_cache, stored_ids, /*value=*/2.5f);

    std::vector<int64_t> query_ids(kActiveRows + kTailRows);
    for (int64_t i = 0; i < kActiveRows; ++i) {
      query_ids[i] = i % 113 == 0 ? -1 : i % 12000 + 1;
    }
    for (size_t i = kActiveRows; i < query_ids.size(); ++i) {
      query_ids[i] = 50000 + static_cast<int64_t>(i);
    }
    auto query = at::tensor(query_ids, at::TensorOptions().dtype(index_type));
    auto count =
        at::tensor({kActiveRows}, at::TensorOptions().dtype(index_type));
    auto merged_weights = at::full(
        {static_cast<int64_t>(query_ids.size()), EMBEDDING_DIM},
        -7.0f,
        at::TensorOptions().dtype(at::kFloat));
    auto segmented_weights = merged_weights.clone();
    auto merged_found_mask =
        at::full({query.numel()}, 7, at::TensorOptions().dtype(at::kByte));
    auto segmented_found_mask = merged_found_mask.clone();

    folly::coro::blockingWait(merged_cache->get_kv_db_async_with_found_mask(
        query, merged_weights, count, merged_found_mask));
    folly::coro::blockingWait(segmented_cache->get_kv_db_async_with_found_mask(
        query, segmented_weights, count, segmented_found_mask));

    auto expected = at::full_like(merged_weights, -7.0f);
    auto expected_found_mask = at::full_like(merged_found_mask, 7);
    for (int64_t row = 0; row < kActiveRows; ++row) {
      const auto id = query_ids[row];
      if (id < 0) {
        continue;
      }
      if (id <= kStoredRows) {
        expected[row].fill_(2.5f);
        expected_found_mask[row] = 1;
      } else {
        expected_found_mask[row] = 0;
      }
    }
    EXPECT_TRUE(at::equal(merged_weights, segmented_weights));
    EXPECT_TRUE(at::equal(expected, segmented_weights));
    EXPECT_TRUE(at::equal(merged_found_mask, segmented_found_mask));
    EXPECT_TRUE(at::equal(expected_found_mask, segmented_found_mask));

    auto negative_query =
        at::full({kActiveRows}, -1, at::TensorOptions().dtype(index_type));
    auto negative_count =
        at::tensor({kActiveRows}, at::TensorOptions().dtype(index_type));
    auto negative_weights = at::full(
        {kActiveRows, EMBEDDING_DIM},
        -7.0f,
        at::TensorOptions().dtype(at::kFloat));
    auto negative_found_mask =
        at::full({kActiveRows}, 7, at::TensorOptions().dtype(at::kByte));
    folly::coro::blockingWait(segmented_cache->get_kv_db_async_with_found_mask(
        negative_query, negative_weights, negative_count, negative_found_mask));
    EXPECT_TRUE(at::all(negative_weights == -7.0f).item<bool>());
    EXPECT_TRUE(at::all(negative_found_mask == 7).item<bool>());
  }
}

TEST_F(DramKVEmbeddingCacheTest, SegmentedShardReadsFallBackForSingleShard) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_PARALLEL_DRAM_SHARD_INPUT", "1", /*overwrite=*/1);
  setenv("KVZCH_SKIP_DRAM_PERF_TIMING", "1", /*overwrite=*/1);
  unsetenv("KVZCH_DRAM_READ_SPLITS_PER_SHARD");

  constexpr int64_t kNumRows = 8192;
  auto indices = at::arange(kNumRows, at::TensorOptions().dtype(at::kLong));
  auto count = at::tensor({kNumRows}, at::kLong);

  unsetenv("KVZCH_DRAM_SEGMENTED_SHARD_READS");
  auto legacy_cache = makeCache(/*enable_ssd_backend=*/false, /*num_shards=*/1);
  setenv("KVZCH_DRAM_SEGMENTED_SHARD_READS", "1", /*overwrite=*/1);
  auto fallback_cache =
      makeCache(/*enable_ssd_backend=*/false, /*num_shards=*/1);
  EXPECT_FALSE(fallback_cache->get_segmented_shard_reads_enabled());
  set_kv_db_async(*legacy_cache, std::vector<int64_t>{1, 2}, /*value=*/2.5f);
  set_kv_db_async(*fallback_cache, std::vector<int64_t>{1, 2}, /*value=*/2.5f);

  auto legacy_weights = at::full(
      {kNumRows, EMBEDDING_DIM}, -7.0f, at::TensorOptions().dtype(at::kFloat));
  auto fallback_weights = legacy_weights.clone();
  auto legacy_found_mask =
      at::full({kNumRows}, 7, at::TensorOptions().dtype(at::kByte));
  auto fallback_found_mask = legacy_found_mask.clone();

  folly::coro::blockingWait(legacy_cache->get_kv_db_async_with_found_mask(
      indices, legacy_weights, count, legacy_found_mask));
  folly::coro::blockingWait(fallback_cache->get_kv_db_async_with_found_mask(
      indices, fallback_weights, count, fallback_found_mask));

  EXPECT_TRUE(at::equal(legacy_weights, fallback_weights));
  EXPECT_TRUE(at::equal(legacy_found_mask, fallback_found_mask));
}

// Shared fixture for all enable_ssd_backend-parameterized dirty-bit tests, so a
// single on/off instantiation covers every TEST_P below.
class DirtyBitParamTest : public DramKVEmbeddingCacheTest,
                          public ::testing::WithParamInterface<bool> {};

// Test: the set_kv_db_async path always leaves the block clean because there is
// no explicit set_dirty call (and allocation no longer marks blocks dirty),
// regardless of enable_ssd_backend.
TEST_P(DirtyBitParamTest, SetKvDbAsyncLeavesBlockClean) {
  const bool enable_ssd_backend = GetParam();
  auto cache = makeCache(enable_ssd_backend);
  const int64_t test_id = 123;
  set_kv_db_async(*cache, test_id);

  EXPECT_FALSE(isKeyDirty(*cache, test_id));
}

// Test: like set_kv_db_async, inference_set_kv_db_async leaves the block clean
// because it has no explicit set_dirty call (and allocation no longer marks
// blocks dirty), regardless of enable_ssd_backend.
TEST_P(DirtyBitParamTest, InferenceSetKvDbAsyncLeavesBlockClean) {
  const bool enable_ssd_backend = GetParam();
  auto cache = makeCacheWithTimeThresholdEvict(enable_ssd_backend);
  const int64_t test_id = 123;
  inference_set_kv_db_async(*cache, test_id);

  EXPECT_FALSE(isKeyDirty(*cache, test_id));
}

// Test: the metaheader write path marks a block dirty iff enable_ssd_backend is
// set. The block is allocated and its dirty bit cleared first, so the assertion
// isolates the `if (enable_ssd_backend_) set_dirty(...)` branch from
// allocation-time state.
TEST_P(DirtyBitParamTest, MetaheaderWriteDirtiesIffBackendEnabled) {
  const bool enable_ssd_backend = GetParam();
  auto cache = makeCache(enable_ssd_backend);
  const int64_t test_id = 77;

  set_kv_with_metaheader_to_storage(*cache, test_id);
  clearDirty(*cache, test_id);
  ASSERT_FALSE(isKeyDirty(*cache, test_id));

  set_kv_with_metaheader_to_storage(*cache, test_id);

  EXPECT_EQ(isKeyDirty(*cache, test_id), enable_ssd_backend);
}

// Test: the feature-score metadata path (set_kv_zch_eviction_metadata_async)
// always leaves the block clean because there is no explicit set_dirty call
// (and allocation no longer marks blocks dirty), regardless of
// enable_ssd_backend.
TEST_P(DirtyBitParamTest, FeatureScoreMetadataDirtiesIffBackendEnabled) {
  const bool enable_ssd_backend = GetParam();
  auto cache = makeCacheWithFeatureScoreEvict(enable_ssd_backend);
  const int64_t test_id = 55;
  set_kv_db_async(*cache, test_id);
  clearDirty(*cache, test_id);

  set_kv_zch_eviction_metadata_async(*cache, test_id, /*engage_rate=*/0.5f);

  EXPECT_FALSE(isKeyDirty(*cache, test_id));
}

// In embedding cache mode rows are created only by enrichment writes, so a
// feature-score write for an absent id must not allocate a row.
TEST_F(DramKVEmbeddingCacheTest, CacheModeFeatureScoreSkipsMissingKey) {
  auto cache = makeCacheWithFeatureScoreEvict(
      /*enable_ssd_backend=*/false, /*ttl_in_mins=*/0);

  set_kv_zch_eviction_metadata_async(*cache, /*id=*/55, /*engage_rate=*/1.0f);

  EXPECT_EQ(cache->get_num_rows(), 0);
}

TEST_F(DramKVEmbeddingCacheTest, CacheModeFeatureScoreUpdatesExistingKey) {
  // A positive TTL bypasses the score histogram, so disable it.
  auto cache = makeCacheWithFeatureScoreEvict(
      /*enable_ssd_backend=*/false, /*ttl_in_mins=*/0);
  const int64_t test_id = 55;
  set_kv_db_async(*cache, test_id);

  set_kv_zch_eviction_metadata_async(*cache, test_id, /*engage_rate=*/0.5f);

  EXPECT_FLOAT_EQ(featureScoreRate(*cache, test_id), 0.5f);
}

INSTANTIATE_TEST_SUITE_P(
    EnableSsdBackend,
    DirtyBitParamTest,
    ::testing::Bool(),
    [](const ::testing::TestParamInfo<bool>& info) {
      return info.param ? "On" : "Off";
    });

namespace training_ps = aiplatform::gmpp::experimental::training_ps;

// Stands in for the TrainingPs: keeps the ids and rows of every RES request.
class RecordingTrainingPs : public apache::thrift::ServiceHandler<
                                training_ps::TrainingParameterServerService> {
 public:
  folly::coro::Task<std::unique_ptr<training_ps::SetEmbeddingsResponse>>
  co_setEmbeddings(
      std::unique_ptr<training_ps::SetEmbeddingsRequest> request) override {
    auto received = received_requests_.wlock();
    received->ids.push_back(
        torch::distributed::wireLoadTensor(*request->rowIndices()).value());
    received->rows.push_back(
        torch::distributed::wireLoadTensor(*request->weights()).value());
    co_return std::make_unique<training_ps::SetEmbeddingsResponse>();
  }

  // Returns how many rows arrived once `num_rows` did, or after `timeout`.
  int64_t wait_for_received_rows(
      int64_t num_rows,
      std::chrono::milliseconds timeout = std::chrono::seconds(10)) const {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (num_received_rows() < num_rows &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return num_received_rows();
  }

  at::Tensor received_ids() const {
    return at::cat(received_requests_.rlock()->ids);
  }

  at::Tensor received_rows() const {
    return at::cat(received_requests_.rlock()->rows);
  }

 private:
  int64_t num_received_rows() const {
    int64_t num_rows = 0;
    for (const auto& ids : received_requests_.rlock()->ids) {
      num_rows += ids.numel();
    }
    return num_rows;
  }

  struct ReceivedRequests {
    std::vector<at::Tensor> ids;
    std::vector<at::Tensor> rows;
  };
  folly::Synchronized<ReceivedRequests> received_requests_;
};

class RowWriteResTest : public DramKVEmbeddingCacheTest {
 protected:
  void SetUp() override {
    DramKVEmbeddingCacheTest::SetUp();
    training_ps_server_ =
        std::make_shared<apache::thrift::ScopedServerInterfaceThread>(
            training_ps_,
            "::1",
            0,
            facebook::services::TLSConfig::applyDefaultsToThriftServer);
    facebook::servicerouter::getMockSRClientFactory(false /* strict */)
        .registerMockService("realtime.delta.publish.esr", training_ps_server_);
  }

  // RES on for one table over ids [0, 100000), so streamed ids equal cache
  // ids. KVZCH_ROW_WRITE_RES is read at construction.
  std::shared_ptr<DramKVEmbeddingCache<float>> makeResCache() {
    return std::make_shared<DramKVEmbeddingCache<float>>(
        EMBEDDING_DIM,
        /*uniform_init_lower=*/-0.1,
        /*uniform_init_upper=*/0.1,
        /*feature_evict_config=*/std::nullopt,
        NUM_SHARDS,
        /*num_threads=*/4,
        /*row_storage_bitwidth=*/32,
        /*backend_return_whole_row=*/false,
        /*enable_async_update=*/false,
        /*table_dims=*/std::nullopt,
        /*hash_size_cumsum=*/at::tensor({0, 100000}, at::kLong),
        /*is_training=*/true,
        /*disable_random_init=*/true,
        /*enable_raw_embedding_streaming=*/true,
        /*res_store_shards=*/1,
        /*res_server_port=*/0,
        /*table_names=*/std::vector<std::string>{"t"},
        /*table_offsets=*/std::vector<int64_t>{0},
        /*table_sizes=*/std::vector<int64_t>{0, 100000},
        makeTestEnrichmentConfig());
  }

  // A Laser fill always streams with RES on, so its arrival means earlier
  // row-write streams were queued before it. With several ship threads a late
  // ship can still land after it, so this can miss a stray stream but never
  // fails falsely.
  void waitForLaserSentinel(
      DramKVEmbeddingCache<float>& cache,
      int64_t sentinel_id) {
    set_embedding_cache_enrich_query_id_async(cache, {sentinel_id});
    ASSERT_GE(training_ps_->wait_for_received_rows(1), 1);
  }

  void writeRowsAndWait(DramKVEmbeddingCache<float>& cache) {
    cache.set_embedding_cache_rows_async(
        row_write_ids_,
        row_write_rows_,
        at::tensor({row_write_ids_.size(0)}, at::kLong));
    cache.wait_row_writes_done();
  }

  template <typename weight_type>
  kv_db::FeatureScoreWriteCounts setRowsWithFeatureScore(
      DramKVEmbeddingCache<weight_type>& cache,
      const at::Tensor& ids,
      const at::Tensor& rows,
      bool trainer_rows) {
    return cache.set_rows_with_feature_score(
        ids,
        rows,
        at::tensor({ids.size(0)}, at::kLong),
        at::ones({ids.size(0)}, at::kFloat),
        /*overwrite=*/false,
        /*replace_scores=*/false,
        trainer_rows);
  }

  const std::shared_ptr<RecordingTrainingPs> training_ps_ =
      std::make_shared<RecordingTrainingPs>();
  std::shared_ptr<apache::thrift::ScopedServerInterfaceThread>
      training_ps_server_;
  // 14's row is all zeros; StreamsOnlyStoredNonZeroRows prefills 20.
  const at::Tensor row_write_ids_ =
      at::tensor({10, 11, 12, 13, 14, 20}, at::kLong);
  const at::Tensor row_write_rows_ = at::cat(
      {at::arange(1, 4 * EMBEDDING_DIM + 1, at::kFloat)
           .reshape({4, EMBEDDING_DIM}),
       at::zeros({1, EMBEDDING_DIM}, at::kFloat),
       at::full({1, EMBEDDING_DIM}, 2.0, at::kFloat)});
};

// Test: 20 already holds a row, and 14's row is all zeros, so 14 is stored but
// reads as absent. 14 is an exact-zero input standing in for a row that serving
// QDQ rounds to all zeros (QDQ only runs on half-precision caches). Only 10-13
// are streamed.
TEST_F(RowWriteResTest, StreamsOnlyStoredNonZeroRows) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_ROW_WRITE_RES", "1", /*overwrite=*/1);
  auto cache = makeResCache();
  cache
      ->set_kv_db_async_on_enrichment_executor(
          at::tensor({20}, at::kLong),
          at::ones({1, EMBEDDING_DIM}, at::kFloat),
          at::tensor({1}, at::kLong),
          cache->laser_write_epoch())
      .get();

  writeRowsAndWait(*cache);

  ASSERT_EQ(training_ps_->wait_for_received_rows(4), 4);
  EXPECT_TRUE(
      at::equal(training_ps_->received_ids(), row_write_ids_.slice(0, 0, 4)));
  EXPECT_TRUE(
      at::equal(training_ps_->received_rows(), row_write_rows_.slice(0, 0, 4)));
  EXPECT_TRUE(hasRow(*cache, 14));
}

// Test: without KVZCH_ROW_WRITE_RES the row write stores its rows but streams
// none of them.
TEST_F(RowWriteResTest, StreamsNoRowWriteByDefault) {
  folly::test::EnvVarSaver env_saver;
  unsetenv("KVZCH_ROW_WRITE_RES");
  auto cache = makeResCache();

  writeRowsAndWait(*cache);
  waitForLaserSentinel(*cache, /*sentinel_id=*/500);

  EXPECT_TRUE(hasRow(*cache, 10));
  EXPECT_TRUE(
      at::equal(training_ps_->received_ids(), at::tensor({500}, at::kLong)));
}

// Test: the write-side epoch check. A checkpoint load that starts before the
// write moves the epoch again when it ends, so the write stores nothing and
// streams nothing.
TEST_F(RowWriteResTest, StoresAndStreamsNothingWhenACheckpointLoadStartsFirst) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_ROW_WRITE_RES", "1", /*overwrite=*/1);
  auto cache = makeResCache();

  const auto pause_state = cache->pause_for_stream_write();
  cache->set_embedding_cache_rows_async(
      row_write_ids_,
      row_write_rows_,
      at::tensor({row_write_ids_.size(0)}, at::kLong));
  cache->resume_after_stream_write(pause_state);
  cache->wait_row_writes_done();
  waitForLaserSentinel(*cache, /*sentinel_id=*/500);

  EXPECT_FALSE(hasRow(*cache, 10));
  EXPECT_TRUE(
      at::equal(training_ps_->received_ids(), at::tensor({500}, at::kLong)));
}

// Test: set_rows_with_feature_score streams the rows it stores, so not 20,
// which it keeps without overwrite, nor 14's zero row. Without
// KVZCH_ROW_WRITE_RES it stores the trainer's rows (30, 31) but streams none of
// them; their write comes first, so it can miss a late stream of them but never
// fails falsely.
TEST_F(RowWriteResTest, FeatureScoreWritesStreamTheRowsTheyStore) {
  folly::test::EnvVarSaver env_saver;
  unsetenv("KVZCH_ROW_WRITE_RES");
  auto cache = makeResCache();
  cache
      ->set_kv_db_async_on_enrichment_executor(
          at::tensor({20}, at::kLong),
          at::ones({1, EMBEDDING_DIM}, at::kFloat),
          at::tensor({1}, at::kLong),
          cache->laser_write_epoch())
      .get();

  setRowsWithFeatureScore(
      *cache,
      at::tensor({30, 31}, at::kLong),
      at::ones({2, EMBEDDING_DIM}, at::kFloat),
      /*trainer_rows=*/true);
  EXPECT_EQ(
      setRowsWithFeatureScore(
          *cache, row_write_ids_, row_write_rows_, /*trainer_rows=*/false),
      (kv_db::FeatureScoreWriteCounts{
          .inserted = 4, .skipped_existing = 1, .skipped_zero = 1}));

  ASSERT_EQ(training_ps_->wait_for_received_rows(4), 4);
  EXPECT_TRUE(
      at::equal(training_ps_->received_ids(), row_write_ids_.slice(0, 0, 4)));
  EXPECT_TRUE(
      at::equal(training_ps_->received_rows(), row_write_rows_.slice(0, 0, 4)));
  EXPECT_TRUE(hasRow(*cache, 30));
}

// Test: with KVZCH_ROW_WRITE_RES the trainer's rows stream as the others do.
TEST_F(RowWriteResTest, FeatureScoreWritesStreamTrainerRowsWithRowWriteRes) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_ROW_WRITE_RES", "1", /*overwrite=*/1);
  auto cache = makeResCache();

  setRowsWithFeatureScore(
      *cache,
      row_write_ids_.slice(0, 0, 4),
      row_write_rows_.slice(0, 0, 4),
      /*trainer_rows=*/true);

  ASSERT_EQ(training_ps_->wait_for_received_rows(4), 4);
  EXPECT_TRUE(
      at::equal(training_ps_->received_ids(), row_write_ids_.slice(0, 0, 4)));
  EXPECT_TRUE(
      at::equal(training_ps_->received_rows(), row_write_rows_.slice(0, 0, 4)));
}

// Test: a shard task that fails after its writes fails the call, which still
// streams every row stored, the failed task's included.
TEST_F(RowWriteResTest, FeatureScoreWritesStreamTheRowsStoredBeforeAFailure) {
  folly::test::EnvVarSaver env_saver;
  unsetenv("KVZCH_ROW_WRITE_RES");
  auto cache = makeResCache();
  const auto ids = row_write_ids_.slice(0, 0, 4);
  const auto rows = row_write_rows_.slice(0, 0, 4);
  const int failed_shard =
      kv_db_utils::hash_shard(ids[0].item<int64_t>(), NUM_SHARDS);
  cache->set_feature_score_write_hook_for_test([failed_shard](int shard_id) {
    if (shard_id == failed_shard) {
      throw std::runtime_error("shard task failed");
    }
  });

  EXPECT_THROW(
      setRowsWithFeatureScore(*cache, ids, rows, /*trainer_rows=*/false),
      std::runtime_error);

  ASSERT_EQ(training_ps_->wait_for_received_rows(4), 4);
  EXPECT_TRUE(at::equal(training_ps_->received_ids(), ids));
  EXPECT_TRUE(at::equal(training_ps_->received_rows(), rows));
}

// Test: an int8_storage table streams the rows it stores as reads decode them
// from their INT8 encoding, which differ from the rows written.
TEST_F(RowWriteResTest, Int8FeatureScoreWritesStreamTheDecodedRows) {
  auto cache = std::make_shared<DramKVEmbeddingCache<at::Half>>(
      EMBEDDING_DIM,
      /*uniform_init_lower=*/-0.1,
      /*uniform_init_upper=*/0.1,
      /*feature_evict_config=*/std::nullopt,
      NUM_SHARDS,
      /*num_threads=*/4,
      /*row_storage_bitwidth=*/16,
      /*backend_return_whole_row=*/false,
      /*enable_async_update=*/false,
      /*table_dims=*/std::nullopt,
      /*hash_size_cumsum=*/at::tensor({0, 100000}, at::kLong),
      /*is_training=*/true,
      /*disable_random_init=*/true,
      /*enable_raw_embedding_streaming=*/true,
      /*res_store_shards=*/1,
      /*res_server_port=*/0,
      /*table_names=*/std::vector<std::string>{"t"},
      /*table_offsets=*/std::vector<int64_t>{0},
      /*table_sizes=*/std::vector<int64_t>{0, 100000},
      /*enrichment_config=*/std::nullopt,
      /*enable_ssd_backend=*/false,
      c10::make_intrusive<RowStorageConfig>(
          EMBEDDING_DIM,
          /*serving_qdq_bit_rate=*/0,
          /*serving_qdq_group_size=*/0,
          /*packed_storage=*/false,
          /*int8_storage=*/true));
  const auto ids = row_write_ids_.slice(0, 0, 4);
  auto gen = at::make_generator<at::CPUGeneratorImpl>(/*seed_in=*/31);
  const auto rows = at::randn({4, EMBEDDING_DIM}, gen).to(at::kHalf);

  setRowsWithFeatureScore(*cache, ids, rows.clone(), /*trainer_rows=*/false);

  auto stored = at::empty_like(rows);
  folly::coro::blockingWait(
      cache->get_kv_db_async(ids, stored, at::tensor({4}, at::kLong)));
  ASSERT_EQ(training_ps_->wait_for_received_rows(4), 4);
  EXPECT_TRUE(at::equal(training_ps_->received_ids(), ids));
  EXPECT_TRUE(at::equal(training_ps_->received_rows().to(at::kHalf), stored));
  EXPECT_FALSE(at::equal(stored, rows));
}

} // namespace kv_mem
