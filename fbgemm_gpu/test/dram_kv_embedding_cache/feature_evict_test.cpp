/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "deeplearning/fbgemm/fbgemm_gpu/src/dram_kv_embedding_cache/feature_evict.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <set>

#include <fmt/format.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/system/EnvUtil.h>
#include <gtest/gtest.h>
#include <array>
#include <cstdint>
#include <utility>

// #include
// "deeplearning/fbgemm/fbgemm_gpu/src/dram_kv_embedding_cache/SynchronizedShardedMap.h"

namespace kv_mem {
static constexpr int DIMENSION = 128;
size_t BLOCK_SIZE = FixedBlockPool::calculate_block_size<float>(DIMENSION);
size_t BLOCK_ALIGNMENT = FixedBlockPool::calculate_block_alignment<float>();

TEST(FeatureEvictTest, CounterBasedEviction) {
  static constexpr int NUM_SHARDS = 8;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);

  std::vector<int64_t> sub_table_hash_cumsum = {1000, 2000};
  // Insert test data table 1
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, i < 400 ? 1 : 2); // Initial score
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }
  // Insert test data table 2
  for (int i = 1000; i < 2000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, i < 1500 ? 10 : 15); // Initial score
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          1, // evict_trigger_mode, not needed since no scheduler in this UT
          1, // evict_trigger_strategy, not needed since no scheduler in this UT
          2, // trigger_step_interval, not needed since no scheduler in this UT
          std::nullopt, // mem_util_threshold_in_GB, not needed since no
                        // scheduler in this UT
          std::nullopt, // ttls_in_mins
          std::vector<int64_t>({1, 0}), // counter_thresholds
          std::vector<double>({0.5, 0.6}), // counter_decay_rates
          std::nullopt, // feature_score_counter_decay_rates
          std::nullopt, // training_id_eviction_trigger_count
          std::nullopt, // training_id_keep_count
          std::nullopt, // enable_eviction_for_feature_score_eviction_policy
          std::nullopt, // l2_weight_thresholds
          std::nullopt, // embedding_dims
          std::nullopt, // threshold_calculation_bucket_stride
          std::nullopt, // threshold_calculation_bucket_num
          0, // interval_for_insufficient_eviction_s
          0); // interval_for_sufficient_eviction_s

  auto feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      true, // is training
      TestMode::NORMAL);

  // Initial validation
  size_t total_blocks = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    total_blocks += rlock->size();
  }
  ASSERT_EQ(total_blocks, 2000);

  // Perform eviction
  feature_evict->trigger_evict();

  // Validate eviction process
  while (feature_evict->is_evicting()) {
    feature_evict->resume();
    std::this_thread::sleep_for(std::chrono::microseconds(5));
    feature_evict->pause();
  }

  // Validate results
  size_t remaining = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    remaining += rlock->size();
  }
  LOG(INFO) << "remaining: " << remaining;
  ASSERT_EQ(remaining, 1600);
}

TEST(FeatureEvictTest, FeatureScoreBasedEvict) {
  static constexpr int NUM_SHARDS = 8;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);
  std::vector<int64_t> sub_table_hash_cumsum = {1000, 2000};
  // Insert test data table 1
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_used(block, true);
    FixedBlockPool::set_feature_score_rate(block, i < 400 ? 0.5 : 0.8);
    wlock->insert({i, block});
  }
  // Insert test data table 2
  for (int i = 1000; i < 2000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_used(block, true);
    FixedBlockPool::set_feature_score_rate(block, i < 1500 ? 0.6 : 0.9);
    wlock->insert({i, block});
  }
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          4, // evict_trigger_mode, not needed since no scheduler in this UT
          5, // evict_trigger_strategy, not needed since no scheduler in this UT
          2, // trigger_step_interval, not needed since no scheduler in this UT
          std::nullopt, // mem_util_threshold_in_GB, not needed since no
                        // scheduler in this UT
          std::vector<int64_t>({0, 0}), // ttls_in_mins
          std::nullopt, // counter_thresholds
          std::nullopt, // counter_decay_rates
          std::vector<double>({0.9, 0.6}), // feature_score_counter_decay_rates
          std::vector<int64_t>(
              {1000, 900}), // training_id_eviction_trigger_count
          std::vector<int64_t>({900, 800}), // training_id_keep_count
          std::vector<int8_t>(
              {1, 1}), // enable_eviction_for_feature_score_eviction_policy
          std::nullopt, // l2_weigh100t_thresholds
          std::nullopt, // embedding_dims
          0.2, // threshold_calculation_bucket_stride
          10, // threshold_calculation_bucket_num
          0, // interval_for_insufficient_eviction_s
          0, // interval_for_sufficient_eviction_s
          100000); // interval_for_feature_statistics_decay_s

  auto feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      true, // is training
      TestMode::NORMAL);

  auto* feature_score_evict =
      dynamic_cast<FeatureScoreBasedEvict<float>*>(feature_evict.get());

  std::vector<std::size_t> block_cursors_;
  std::vector<std::size_t> block_nums_snapshot_;
  block_cursors_.resize(NUM_SHARDS);
  block_nums_snapshot_.resize(NUM_SHARDS);
  for (int i = 0; i < NUM_SHARDS; ++i) {
    block_cursors_[i] = 0;
    block_nums_snapshot_[i] = 0;
  }

  // Initial validation
  size_t total_blocks = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    auto* pool = kv_store_->pool_by(shard_id);
    block_nums_snapshot_[shard_id] =
        pool->get_chunks().size() * pool->get_blocks_per_chunk();
    while (block_cursors_[shard_id] < block_nums_snapshot_[shard_id]) {
      auto* block = pool->template get_block<float>(block_cursors_[shard_id]++);
      if (block != nullptr && FixedBlockPool::get_used(block)) {
        total_blocks++;
        feature_score_evict->update_feature_score_statistics(
            block, 0, shard_id, true);
      }
    }
  }
  ASSERT_EQ(total_blocks, 2000);
  // Perform eviction
  feature_evict->trigger_evict();

  // Validate eviction process
  while (feature_evict->is_evicting()) {
    feature_evict->resume();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
    feature_evict->pause();
  }

  // Validate results
  size_t remaining = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    remaining += rlock->size();
  }
  LOG(INFO) << feature_score_evict->get_thresholds();
  LOG(INFO) << "remaining: " << remaining;
  // Keep counts 900 + 800; the boundary buckets are split by key hash.
  EXPECT_NEAR(static_cast<double>(remaining), 1700.0, 70.0);

  // Test feature score based eviction for ttl
  auto kv_store_with_ttl_ =
      std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
          NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);
  std::vector<int64_t> sub_table_hash_cumsum_ttl = {1000, 2000};
  uint32_t current_time = FixedBlockPool::current_timestamp();
  // Insert test data table 1
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_with_ttl_->by(shard_id).wlock();
    auto* pool = kv_store_with_ttl_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_timestamp(
        block, i < 400 ? current_time - 7200 : current_time); // Initial score
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }
  // Insert test data table 2
  for (int i = 1000; i < 2000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_with_ttl_->by(shard_id).wlock();
    auto* pool = kv_store_with_ttl_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_timestamp(block, current_time); // Initial score
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  std::vector<int64_t> ttls = {1, std::numeric_limits<int64_t>::max() / 1000};
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config_with_ttl =
      c10::make_intrusive<FeatureEvictConfig>(
          4, // evict_trigger_mode, not needed since no scheduler in this UT
          5, // evict_trigger_strategy, not needed since no scheduler in this UT
          2, // trigger_step_interval, not needed since no scheduler in this UT
          std::nullopt, // mem_util_threshold_in_GB, not needed since no
                        // scheduler in this UT
          ttls, // ttls_in_mins
          std::nullopt, // counter_thresholds
          std::nullopt, // counter_decay_rates
          std::vector<double>({0.9, 0.6}), // feature_score_counter_decay_rates
          std::vector<int64_t>({1000, 900}), // max_training_id_num_per_table
          std::vector<int64_t>({900, 800}), // training_id_keep_count
          std::vector<int8_t>(
              {1, 1}), // enable_eviction_for_feature_score_eviction_policy
          std::nullopt, // l2_weigh100t_thresholds
          std::nullopt, // embedding_dims
          0.2, // threshold_calculation_bucket_stride
          10, // threshold_calculation_bucket_num
          0, // interval_for_insufficient_eviction_s
          0, // interval_for_sufficient_eviction_s
          100000); // interval_for_feature_statistics_decay_s

  auto feature_evict_with_ttl = create_feature_evict(
      feature_evict_config_with_ttl,
      *kv_store_with_ttl_.get(),
      sub_table_hash_cumsum_ttl,
      true // is training
  );

  // Initial validation
  size_t total_blocks_with_ttl = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_with_ttl_->by(shard_id).rlock();
    total_blocks_with_ttl += rlock->size();
  }
  ASSERT_EQ(total_blocks_with_ttl, 2000);

  // Perform eviction
  feature_evict_with_ttl->trigger_evict();

  // Validate eviction process
  while (feature_evict_with_ttl->is_evicting()) {
    feature_evict_with_ttl->resume();
    std::this_thread::sleep_for(std::chrono::microseconds(5));
    feature_evict_with_ttl->pause();
  }

  // Validate results
  size_t remaining_with_ttl = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_with_ttl_->by(shard_id).rlock();
    remaining_with_ttl += rlock->size();
  }
  LOG(INFO) << "remaining with ttl: " << remaining_with_ttl;
  ASSERT_EQ(remaining_with_ttl, 1600);
}

TEST(FeatureEvictTest, FeatureScoreBasedWithNoEviction) {
  static constexpr int NUM_SHARDS = 8;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);
  std::vector<int64_t> sub_table_hash_cumsum = {1000, 2000, 3000};
  // Insert test data table 1
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_used(block, true);
    FixedBlockPool::set_feature_score_rate(block, i < 400 ? 0.5 : 0.8);
    wlock->insert({i, block});
  }
  // Insert test data table 2
  for (int i = 1000; i < 2000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_used(block, true);
    FixedBlockPool::set_feature_score_rate(block, i < 1500 ? 0.6 : 0.9);
    wlock->insert({i, block});
  }
  // Insert test data table 3
  for (int i = 2000; i < 3000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_used(block, true);
    FixedBlockPool::set_feature_score_rate(block, i < 2500 ? 0.6 : 0.9);
    wlock->insert({i, block});
  }
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          4, // evict_trigger_mode, not needed since no scheduler in this UT
          5, // evict_trigger_strategy, not needed since no scheduler in this UT
          2, // trigger_step_interval, not needed since no scheduler in this UT
          std::nullopt, // mem_util_threshold_in_GB, not needed since no
                        // scheduler in this UT
          std::vector<int64_t>({0, 0, 0}), // ttls_in_mins
          std::nullopt, // counter_thresholds
          std::nullopt, // counter_decay_rates
          std::vector<double>(
              {0.9, 0.6, 0.6}), // feature_score_counter_decay_rates
          std::vector<int64_t>(
              {1000, 900}), // training_id_eviction_trigger_count
          std::vector<int64_t>({900, 800, 0}), // training_id_keep_count
          std::vector<int8_t>(
              {1, 1, 0}), // enable_eviction_for_feature_score_eviction_policy
          std::nullopt, // l2_weigh100t_thresholds
          std::nullopt, // embedding_dims
          0.2, // threshold_calculation_bucket_stride
          10, // threshold_calculation_bucket_num
          0, // interval_for_insufficient_eviction_s
          0, // interval_for_sufficient_eviction_s
          100000); // interval_for_feature_statistics_decay_s

  auto feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      true, // is training
      TestMode::NORMAL);

  auto* feature_score_evict =
      dynamic_cast<FeatureScoreBasedEvict<float>*>(feature_evict.get());

  std::vector<std::size_t> block_cursors_;
  std::vector<std::size_t> block_nums_snapshot_;
  block_cursors_.resize(NUM_SHARDS);
  block_nums_snapshot_.resize(NUM_SHARDS);
  for (int i = 0; i < NUM_SHARDS; ++i) {
    block_cursors_[i] = 0;
    block_nums_snapshot_[i] = 0;
  }

  // Initial validation
  size_t total_blocks = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    auto* pool = kv_store_->pool_by(shard_id);
    block_nums_snapshot_[shard_id] =
        pool->get_chunks().size() * pool->get_blocks_per_chunk();
    while (block_cursors_[shard_id] < block_nums_snapshot_[shard_id]) {
      auto* block = pool->template get_block<float>(block_cursors_[shard_id]++);
      if (block != nullptr && FixedBlockPool::get_used(block)) {
        total_blocks++;
        feature_score_evict->update_feature_score_statistics(
            block, 0, shard_id, true);
      }
    }
  }
  ASSERT_EQ(total_blocks, 3000);
  // Perform eviction
  feature_evict->trigger_evict();

  // Validate eviction process
  while (feature_evict->is_evicting()) {
    feature_evict->resume();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
    feature_evict->pause();
  }

  // Validate results
  size_t remaining = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    remaining += rlock->size();
  }
  LOG(INFO) << feature_score_evict->get_thresholds();
  LOG(INFO) << "remaining: " << remaining;
  // Keep counts 900 + 800, plus table 3's 1000 rows.
  EXPECT_NEAR(static_cast<double>(remaining), 2700.0, 70.0);
}

TEST(FeatureEvictTest, TimeBasedEviction) {
  static constexpr int NUM_SHARDS = 8;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);
  uint32_t current_time = FixedBlockPool::current_timestamp();
  std::vector<int64_t> sub_table_hash_cumsum = {1000, 2000};
  // Insert test data
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_timestamp(
        block, i < 400 ? current_time - 7200 : current_time); // Initial score
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  for (int i = 1000; i < 2000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_timestamp(block, current_time); // Initial score
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  std::vector<int64_t> ttls = {1, std::numeric_limits<int64_t>::max() / 1000};
  // feature evict config
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          1, // evict_trigger_mode, not needed since no scheduler in this UT
          0, // evict_trigger_strategy, not needed since no scheduler in this UT
          2, // trigger_step_interval, not needed since no scheduler
             // in this UT
          std::nullopt, // mem_util_threshold_in_GB, not needed since no
                        // scheduler in this UT
          ttls, // ttls_in_mins
          std::nullopt, // counter_thresholds
          std::nullopt, // counter_decay_rates
          std::nullopt, // feature_score_counter_decay_rates
          std::nullopt, // training_id_eviction_trigger_count
          std::nullopt, // training_id_keep_count
          std::nullopt, // enable_eviction_for_feature_score_eviction_policy
          std::nullopt, // l2_weight_thresholds
          std::nullopt, // embedding_dims
          std::nullopt, // threshold_calculation_bucket_stride
          std::nullopt, // threshold_calculation_bucket_num
          0,
          0,
          0);

  auto feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      true // is training
  );

  // Initial validation
  size_t total_blocks = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    total_blocks += rlock->size();
  }
  ASSERT_EQ(total_blocks, 2000);

  // Perform eviction
  feature_evict->trigger_evict();

  // Validate eviction process
  while (feature_evict->is_evicting()) {
    feature_evict->resume();
    std::this_thread::sleep_for(std::chrono::microseconds(5));
    feature_evict->pause();
  }

  // Validate results
  size_t remaining = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    remaining += rlock->size();
  }
  LOG(INFO) << "remaining: " << remaining;
  ASSERT_EQ(remaining, 1600);
}

TEST(FeatureEvictTest, TimeBasedEvictionRespectsAggregateTrainingIdKeepCount) {
  static constexpr int NUM_SHARDS = 8;
  auto kv_store = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);
  uint32_t current_time = FixedBlockPool::current_timestamp();
  std::vector<int64_t> sub_table_hash_cumsum = {1000, 2000};

  for (int i = 0; i < 2000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store->by(shard_id).wlock();
    auto* pool = kv_store->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_timestamp(block, current_time - 7200);
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  auto feature_evict_config = c10::make_intrusive<FeatureEvictConfig>(
      1, // evict_trigger_mode, not needed since no scheduler in this UT
      0, // evict_trigger_strategy, not needed since no scheduler in this UT
      2, // trigger_step_interval, not needed since no scheduler in this UT
      std::nullopt, // mem_util_threshold_in_GB
      std::vector<int64_t>{1, 1}, // ttls_in_mins
      std::nullopt, // counter_thresholds
      std::nullopt, // counter_decay_rates
      std::nullopt, // feature_score_counter_decay_rates
      std::nullopt, // training_id_eviction_trigger_count
      std::vector<int64_t>{800, 800}, // training_id_keep_count
      std::nullopt, // enable_eviction_for_feature_score_eviction_policy
      std::nullopt, // l2_weight_thresholds
      std::nullopt, // embedding_dims
      std::nullopt, // threshold_calculation_bucket_stride
      std::nullopt, // threshold_calculation_bucket_num
      0,
      0,
      0);

  auto feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store,
      sub_table_hash_cumsum,
      true // is training
  );
  feature_evict->trigger_evict();
  feature_evict->wait_until_eviction_done();

  EXPECT_EQ(kv_store->getNumRows(), 1600);

  feature_evict->trigger_evict();
  feature_evict->wait_until_eviction_done();

  EXPECT_EQ(kv_store->getNumRows(), 1600);
}

TEST(FeatureEvictTest, TimeBasedEvictionKeepCountHandlesEmptyShards) {
  static constexpr int NUM_SHARDS = 8;
  auto kv_store = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);
  const uint32_t current_time = FixedBlockPool::current_timestamp();
  const std::vector<int64_t> sub_table_hash_cumsum = {100};

  for (int i = 0; i < 100; ++i) {
    auto wlock = kv_store->by(0).wlock();
    auto* pool = kv_store->pool_by(0);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_timestamp(block, current_time - 7200);
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  auto feature_evict_config = c10::make_intrusive<FeatureEvictConfig>(
      1,
      0,
      2,
      std::nullopt,
      std::vector<int64_t>{1},
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::vector<int64_t>{80},
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      0,
      0,
      0);

  auto feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store,
      sub_table_hash_cumsum,
      true // is training
  );
  feature_evict->trigger_evict();
  feature_evict->wait_until_eviction_done();

  size_t remaining = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store->by(shard_id).rlock();
    remaining += rlock->size();
  }
  EXPECT_EQ(remaining, 80);
}

TEST(FeatureEvictTest, TimeCounterBasedEviction) {
  static constexpr int NUM_SHARDS = 8;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);

  uint32_t current_time = FixedBlockPool::current_timestamp();
  std::vector<int64_t> sub_table_hash_cumsum = {2000};
  // Insert test data
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_timestamp(
        block, i < 500 ? current_time - 7200 : current_time); // Initial score
    FixedBlockPool::set_count(block, 1);
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  for (int i = 1000; i < 2000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_timestamp(block, current_time); // Initial score
    FixedBlockPool::set_count(block, 2);
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  std::vector<int64_t> ttls = {1};
  std::vector<int64_t> counter_thresholds = {1};
  std::vector<double> counter_decay_rates = {0.5};

  // feature evict config
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          2, // evict_trigger_mode, not needed since no scheduler in this UT
          2, // evict_trigger_strategy, not needed since no scheduler in this UT
          std::nullopt, // trigger_step_interval, not needed since no scheduler
                        // in this UT
          2, // mem_util_threshold_in_GB, not needed since no
             // scheduler in this UT
          ttls, // ttls_in_mins
          counter_thresholds, // counter_thresholds
          counter_decay_rates, // counter_decay_rates
          std::nullopt, // feature_score_counter_decay_rates
          std::nullopt, // training_id_eviction_trigger_count
          std::nullopt, // training_id_keep_count
          std::nullopt, // enable_eviction_for_feature_score_eviction_policy
          std::nullopt, // l2_weight_thresholds
          std::nullopt, // embedding_dims
          std::nullopt, // threshold_calculation_bucket_stride
          std::nullopt, // threshold_calculation_bucket_num
          0,
          0,
          0);

  auto feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      true // is training
  );

  // Initial validation
  size_t total_blocks = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    total_blocks += rlock->size();
  }
  ASSERT_EQ(total_blocks, 2000);

  // Perform eviction
  feature_evict->trigger_evict();

  // Validate eviction process
  while (feature_evict->is_evicting()) {
    feature_evict->resume();
    std::this_thread::sleep_for(std::chrono::microseconds(5));
    feature_evict->pause();
  }

  // Validate results
  size_t remaining = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    remaining += rlock->size();
  }
  LOG(INFO) << "remaining: " << remaining;
  ASSERT_EQ(remaining, 1500);
}

TEST(FeatureEvictTest, L2WeightBasedEviction) {
  static constexpr int NUM_SHARDS = 8;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);
  int dim = 4;
  std::vector<int64_t> sub_table_hash_cumsum = {2000};
  std::vector<float> weight1(dim, 1.0);
  // Insert test data
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    auto* data_ptr = FixedBlockPool::data_ptr<float>(block);
    FixedBlockPool::set_key(block, i);
    std::ranges::copy(weight1, data_ptr);
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }
  std::vector<float> weight2(dim, 2.0);
  for (int i = 1000; i < 2000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    auto* data_ptr = FixedBlockPool::data_ptr<float>(block);
    FixedBlockPool::set_key(block, i);
    std::ranges::copy(weight2, data_ptr);
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  std::vector<double> l2_weight_thresholds = {3.0};
  // feature evict config
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          2, // evict_trigger_mode, not needed since no scheduler in this UT
          3, // evict_trigger_strategy, not needed since no scheduler in this UT
          std::nullopt, // trigger_step_interval, not needed since no scheduler
                        // in this UT
          2, // mem_util_threshold_in_GB, not needed since no
             // scheduler in this UT
          std::nullopt, // ttls_in_mins
          std::nullopt, // counter_thresholds
          std::nullopt, // counter_decay_rates
          std::nullopt, // feature_score_counter_decay_rates
          std::nullopt, // training_id_eviction_trigger_count
          std::nullopt, // training_id_keep_count
          std::nullopt, // enable_eviction_for_feature_score_eviction_policy
          l2_weight_thresholds, // l2_weight_thresholds
          std::vector<int64_t>({dim}), // embedding_dims
          std::nullopt, // threshold_calculation_bucket_stride
          std::nullopt, // threshold_calculation_bucket_num
          0,
          0,
          0);

  auto feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      true // is training
  );

  // Initial validation
  size_t total_blocks = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    total_blocks += rlock->size();
  }
  ASSERT_EQ(total_blocks, 2000);

  // Perform eviction
  feature_evict->trigger_evict();

  // Validate eviction process
  while (feature_evict->is_evicting()) {
    feature_evict->resume();
    std::this_thread::sleep_for(std::chrono::microseconds(5));
    feature_evict->pause();
  }

  // Validate results
  size_t remaining = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    remaining += rlock->size();
  }
  LOG(INFO) << "remaining: " << remaining;
  ASSERT_EQ(remaining, 1000);
}

TEST(FeatureEvictTest, PerformanceTest) {
  static constexpr int NUM_SHARDS = 1;
  // Test configurations
  const std::vector<int> test_sizes = {
      100'000, 500'000, 1'000'000, 5'000'000, 10'000'000};

  fmt::print("\nPerformance Test Results:\n");
  fmt::print("{:<15} {:<15} {:<15}\n", "Size", "Time(ms)", "Items/ms");
  fmt::print("{:-<45}\n", ""); // 分隔线

  for (const auto& size : test_sizes) {
    auto kv_store = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
        NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT, 1000);

    // Insert test data with different initial scores
    for (int i = 0; i < size; ++i) {
      int shard_id = i % NUM_SHARDS;
      auto wlock = kv_store->by(shard_id).wlock();
      auto* pool = kv_store->pool_by(shard_id);
      auto* block = pool->allocate_t<float>();
      FixedBlockPool::set_key(block, i);
      FixedBlockPool::set_count(
          block,
          (i % 2) ? 1 : 2); // Alternate between scores
      FixedBlockPool::set_used(block, true);
      wlock->insert({i, block});
    }

    // Measure eviction time
    std::vector<double> execution_times;
    std::vector<int64_t> counter_thresholds = {1};
    std::vector<double> counter_decay_rates = {0.5};
    std::vector<int64_t> sub_table_hash_cumsum = {size};
    CounterBasedEvict evictor(
        *kv_store.get(),
        sub_table_hash_cumsum,
        counter_decay_rates,
        counter_thresholds,
        0,
        0,
        0,
        true, // is training
        false, // enable_ssd_writeback
        TestMode::NORMAL);

    auto start_time = std::chrono::high_resolution_clock::now();

    // Perform eviction
    evictor.trigger_evict();
    evictor.resume();
    while (evictor.is_evicting()) {
      std::this_thread::sleep_for(std::chrono::microseconds(1));
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                        end_time - start_time)
                        .count();

    std::size_t current_size = 0;
    for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
      auto wlock = kv_store->by(shard_id).wlock();
      current_size += wlock->size();
    }
    double eviction_rate =
        static_cast<double>(size - current_size) / static_cast<double>(size);

    // Print results
    fmt::print("{:<15d} {:<15d} {:<15.2f}\n", size, duration, eviction_rate);
  }
}

TEST(FeatureEvictTest, DupAPINoOpCheck) {
  static constexpr int NUM_SHARDS = 8;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);

  std::vector<int64_t> sub_table_hash_cumsum = {1000, 2000};
  // Insert test data table 1
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, i < 400 ? 1 : 2); // Initial score
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }
  // Insert test data table 2
  for (int i = 1000; i < 2000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, i < 1500 ? 10 : 15); // Initial score
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  std::unique_ptr<FeatureEvict<float>> feature_evict;
  std::vector<int64_t> counter_thresholds = {1, 0};
  std::vector<double> counter_decay_rates = {0.5, 0.6};
  // feature evict config
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          2, // evict_trigger_mode, not needed since no scheduler in this UT
          1, // evict_trigger_strategy, not needed since no scheduler in this UT
          std::nullopt, // trigger_step_interval, not needed since no scheduler
                        // in this UT
          2, // mem_util_threshold_in_GB, not needed since no
             // scheduler in this UT
          std::nullopt, // ttls_in_mins
          counter_thresholds, // counter_thresholds
          counter_decay_rates, // counter_decay_rates
          std::nullopt, // feature_score_counter_decay_rates
          std::nullopt, // training_id_eviction_trigger_count
          std::nullopt, // training_id_keep_count
          std::nullopt, // enable_eviction_for_feature_score_eviction_policy
          std::nullopt, // l2_weight_thresholds
          std::nullopt, // embedding_dims
          std::nullopt, // threshold_calculation_bucket_stride
          std::nullopt, // threshold_calculation_bucket_num
          0,
          0,
          0);

  feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      true, // is training
      TestMode::NORMAL);

  // Initial validation
  size_t total_blocks = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    total_blocks += rlock->size();
  }
  ASSERT_EQ(total_blocks, 2000);
  // Perform eviction 2 rounds
  for (int i = 0; i < 2; ++i) {
    feature_evict->trigger_evict();
    EXPECT_EQ(feature_evict->metrics_.full_duration_ms, 0);
    EXPECT_EQ(feature_evict->evict_interrupt_.load(), true);
    EXPECT_EQ(feature_evict->futures_.size(), NUM_SHARDS);
    for (int j = 0; j < NUM_SHARDS; ++j) {
      // one chunk has 8192 blocks, it is enough to holde the allocations in
      // this UT
      EXPECT_EQ(feature_evict->block_nums_snapshot_[j], 8192);
    }

    // verify trigger evict is no op
    auto marked_ts = feature_evict->metrics_.start_time_ms;
    feature_evict->trigger_evict();
    EXPECT_EQ(feature_evict->metrics_.start_time_ms, marked_ts);

    auto get_num_paused_evicts = [&]() -> int {
      std::unique_lock<std::mutex> lock(feature_evict->mutex_);
      return feature_evict->num_waiting_evicts_.load();
    };

    // Validate eviction process
    while (feature_evict->is_evicting()) {
      feature_evict->resume();

      // verify resume is no op
      auto num_paused_evicts_mark = get_num_paused_evicts();
      feature_evict->resume();
      EXPECT_LE(get_num_paused_evicts(), num_paused_evicts_mark);

      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      feature_evict->pause();
      feature_evict->pause();
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      EXPECT_EQ(feature_evict->has_running_evict(), false);
    }
    EXPECT_GT(feature_evict->metrics_.full_duration_ms, 0);
    EXPECT_EQ(feature_evict->has_running_evict(), false);
    EXPECT_EQ(feature_evict->evict_state_.load(), EvictState::Idle);
    for (int j = 0; j < NUM_SHARDS; ++j) {
      // one chunk has 8192 blocks, it is enough to holde the allocations in
      // this UT
      EXPECT_EQ(feature_evict->block_nums_snapshot_[j], 8192);
    }
    EXPECT_EQ(feature_evict->finished_evictions_.load(), NUM_SHARDS);

    // Validate results
    size_t remaining = 0;
    for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
      auto rlock = kv_store_->by(shard_id).rlock();
      remaining += rlock->size();
    }
    LOG(INFO) << "remaining: " << remaining;
    if (i == 0) {
      ASSERT_EQ(remaining, 1600);
    } else {
      ASSERT_EQ(remaining, 1000);
    }
  }
  // for executors to finish
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
}

TEST(FeatureEvictTest, EdgeCase_NoPause) {
  // test 2 eviction rounds
  static constexpr int NUM_SHARDS = 8;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);

  std::vector<int64_t> sub_table_hash_cumsum = {1000, 2000};
  // Insert test data table 1
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, i < 400 ? 1 : 2); // Initial score
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }
  // Insert test data table 2
  for (int i = 1000; i < 2000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, i < 1500 ? 10 : 15); // Initial score
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  std::unique_ptr<FeatureEvict<float>> feature_evict;
  std::vector<int64_t> counter_thresholds = {1, 0};
  std::vector<double> counter_decay_rates = {0.5, 0.6};
  // feature evict config
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          2, // evict_trigger_mode, not needed since no scheduler in this UT
          1, // evict_trigger_strategy, not needed since no scheduler in this UT
          std::nullopt, // trigger_step_interval, not needed since no scheduler
                        // in this UT
          2, // mem_util_threshold_in_GB, not needed since no
             // scheduler in this UT
          std::nullopt, // ttls_in_mins
          counter_thresholds, // counter_thresholds
          counter_decay_rates, // counter_decay_rates
          std::nullopt, // feature_score_counter_decay_rates
          std::nullopt, // training_id_eviction_trigger_count
          std::nullopt, // training_id_keep_count
          std::nullopt, // enable_eviction_for_feature_score_eviction_policy
          std::nullopt, // l2_weight_thresholds
          std::nullopt, // embedding_dims
          std::nullopt, // threshold_calculation_bucket_stride
          std::nullopt, // threshold_calculation_bucket_num
          0,
          0,
          0);

  feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      true, // is training
      TestMode::NORMAL);

  // Initial validation
  size_t total_blocks = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    total_blocks += rlock->size();
  }
  ASSERT_EQ(total_blocks, 2000);

  // Perform eviction 2 rounds
  for (int i = 0; i < 2; ++i) {
    feature_evict->trigger_evict();
    EXPECT_EQ(feature_evict->metrics_.full_duration_ms, 0);
    EXPECT_EQ(feature_evict->evict_interrupt_.load(), true);
    EXPECT_EQ(feature_evict->futures_.size(), NUM_SHARDS);
    for (int j = 0; j < NUM_SHARDS; ++j) {
      // one chunk has 8192 blocks, it is enough to holde the allocations in
      // this UT
      EXPECT_EQ(feature_evict->block_nums_snapshot_[j], 8192);
    }
    EXPECT_EQ(feature_evict->finished_evictions_.load(), 0);
    feature_evict->resume();
    // Validate eviction process
    if (i == 0) {
      feature_evict->wait_until_eviction_done();
    } else {
      while (feature_evict->is_evicting()) {
        std::this_thread::sleep_for(std::chrono::microseconds(5));
      }
    }

    EXPECT_GT(feature_evict->metrics_.full_duration_ms, 0);
    EXPECT_EQ(feature_evict->has_running_evict(), false);
    EXPECT_EQ(feature_evict->evict_state_.load(), EvictState::Idle);
    for (int j = 0; j < NUM_SHARDS; ++j) {
      // one chunk has 8192 blocks, it is enough to holde the allocations in
      // this UT
      EXPECT_EQ(feature_evict->block_nums_snapshot_[j], 8192);
    }
    EXPECT_EQ(feature_evict->finished_evictions_.load(), NUM_SHARDS);

    // Validate results
    size_t remaining = 0;
    for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
      auto rlock = kv_store_->by(shard_id).rlock();
      remaining += rlock->size();
    }
    LOG(INFO) << "remaining: " << remaining;

    if (i == 0) {
      ASSERT_EQ(remaining, 1600);
    } else {
      ASSERT_EQ(remaining, 1000);
    }
  }
  // for executors to finish
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
}

TEST(FeatureEvictTest, EdgeCase_PauseOnLastIter) {
  // test 2 eviction rounds
  static constexpr int NUM_SHARDS = 8;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);

  std::vector<int64_t> sub_table_hash_cumsum = {1000, 2000};
  // Insert test data table 1
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, i < 400 ? 1 : 2); // Initial score
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }
  // Insert test data table 2
  for (int i = 1000; i < 2000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, i < 1500 ? 10 : 15); // Initial score
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  std::unique_ptr<FeatureEvict<float>> feature_evict;
  std::vector<int64_t> counter_thresholds = {1, 0};
  std::vector<double> counter_decay_rates = {0.5, 0.6};
  // feature evict config
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          2, // evict_trigger_mode, not needed since no scheduler in this UT
          1, // evict_trigger_strategy, not needed since no scheduler in this UT
          std::nullopt, // trigger_step_interval, not needed since no scheduler
                        // in this UT
          2, // mem_util_threshold_in_GB, not needed since no
             // scheduler in this UT
          std::nullopt, // ttls_in_mins
          counter_thresholds, // counter_thresholds
          counter_decay_rates, // counter_decay_rates
          std::nullopt, // feature_score_counter_decay_rates
          std::nullopt, // training_id_eviction_trigger_count
          std::nullopt, // training_id_keep_count
          std::nullopt, // enable_eviction_for_feature_score_eviction_policy
          std::nullopt, // l2_weight_thresholds
          std::nullopt, // embedding_dims
          std::nullopt, // threshold_calculation_bucket_stride
          std::nullopt, // threshold_calculation_bucket_num
          0,
          0,
          0);

  feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      true, // is training
      TestMode::PAUSE_ON_LAST_ITERATION);

  // Initial validation
  size_t total_blocks = 0;
  for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
    auto rlock = kv_store_->by(shard_id).rlock();
    total_blocks += rlock->size();
  }
  ASSERT_EQ(total_blocks, 2000);

  // Perform eviction 2 rounds
  for (int i = 0; i < 2; ++i) {
    feature_evict->trigger_evict();
    EXPECT_EQ(feature_evict->metrics_.full_duration_ms, 0);
    EXPECT_EQ(feature_evict->evict_interrupt_.load(), true);
    EXPECT_EQ(feature_evict->futures_.size(), NUM_SHARDS);
    for (int j = 0; j < NUM_SHARDS; ++j) {
      // one chunk has 8192 blocks, it is enough to holde the allocations in
      // this UT
      EXPECT_EQ(feature_evict->block_nums_snapshot_[j], 8192);
    }
    EXPECT_EQ(feature_evict->finished_evictions_.load(), 0);
    feature_evict->resume();
    // Validate eviction process
    while (!feature_evict->should_call_) {
      std::this_thread::sleep_for(std::chrono::microseconds(5));
    }
    std::vector<int> shard_ids;
    for (size_t j = 0; j < feature_evict->last_iter_shards_.size(); ++j) {
      if (!feature_evict->last_iter_shards_[j]->load()) {
        continue;
      }
      auto shard_id = static_cast<int>(j);
      shard_ids.push_back(shard_id);
      EXPECT_EQ(
          feature_evict->block_cursors_[shard_id],
          feature_evict->block_nums_snapshot_[shard_id]);
    }
    EXPECT_EQ(feature_evict->finished_evictions_.load(), 0);
    feature_evict->pause();

    feature_evict->resume();
    feature_evict->wait_until_eviction_done();
    EXPECT_GT(feature_evict->metrics_.full_duration_ms, 0);
    EXPECT_EQ(feature_evict->has_running_evict(), false);
    EXPECT_EQ(feature_evict->evict_state_.load(), EvictState::Idle);
    for (int j = 0; j < NUM_SHARDS; ++j) {
      // one chunk has 8192 blocks, it is enough to holde the allocations in
      // this UT
      EXPECT_EQ(feature_evict->block_nums_snapshot_[j], 8192);
    }
    EXPECT_EQ(feature_evict->finished_evictions_.load(), NUM_SHARDS);

    // Validate results
    size_t remaining = 0;
    for (int shard_id = 0; shard_id < NUM_SHARDS; ++shard_id) {
      auto rlock = kv_store_->by(shard_id).rlock();
      remaining += rlock->size();
    }
    LOG(INFO) << "remaining: " << remaining;

    if (i == 0) {
      ASSERT_EQ(remaining, 1600);
    } else {
      ASSERT_EQ(remaining, 1000);
    }
    feature_evict->reset_ut_specific();
  }
  // for executors to finish
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
}
// Test that dirty blocks trigger the writeback callback during training
// eviction
TEST(FeatureEvictTest, WritebackCallbackDirtyBlocks) {
  static constexpr int NUM_SHARDS = 8;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS,
      BLOCK_SIZE,
      BLOCK_ALIGNMENT,
      /*blocks_per_chunk=*/8192,
      /*enable_dirty_tracking=*/true);

  std::vector<int64_t> sub_table_hash_cumsum = {1000};

  // Insert blocks: keys 0-399 with count=1 (will be evicted, threshold=1),
  // keys 400-999 with count=2 (will NOT be evicted).
  // Mark keys 0-199 as dirty, keys 200-399 as not dirty.
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, i < 400 ? 1 : 2);
    FixedBlockPool::set_used(block, true);
    if (i < 200) {
      pool->set_dirty(block, true);
    } else {
      pool->set_dirty(block, false);
    }
    wlock->insert({i, block});
  }

  // Track writeback callback invocations
  std::mutex cb_mutex;
  std::vector<std::pair<int64_t, std::string>> all_writeback_pairs;

  std::vector<int64_t> counter_thresholds = {1};
  std::vector<double> counter_decay_rates = {0.5};
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          2,
          1,
          std::nullopt,
          2,
          std::nullopt,
          counter_thresholds,
          counter_decay_rates,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          0,
          0,
          0,
          true);

  auto feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      true,
      TestMode::NORMAL);

  // Set writeback callback
  feature_evict->set_writeback_callback(
      [&](std::vector<std::pair<int64_t, std::string>> batch) {
        std::lock_guard<std::mutex> lock(cb_mutex);
        for (auto& pair : batch) {
          all_writeback_pairs.push_back(std::move(pair));
        }
      });

  // Trigger and run eviction
  feature_evict->trigger_evict();
  feature_evict->resume();
  feature_evict->wait_until_eviction_done();

  // Verify: only dirty evicted blocks (keys 0-199) should be in writeback
  std::set<int64_t> writeback_keys;
  {
    std::lock_guard<std::mutex> lock(cb_mutex);
    for (const auto& [key, data] : all_writeback_pairs) {
      writeback_keys.insert(key);
      // Verify block data size matches expected block size
      EXPECT_EQ(data.size(), BLOCK_SIZE);
    }
  }

  // Only dirty evicted keys (0-199) should be written back; non-dirty
  // evicted keys (200-399) and non-evicted keys (400-999) should not.
  std::set<int64_t> expected_writeback_keys;
  for (int i = 0; i < 200; ++i) {
    expected_writeback_keys.insert(i);
  }
  EXPECT_EQ(writeback_keys, expected_writeback_keys);
}

TEST(FeatureEvictTest, SuspendTriggersWaitsForWritebackCallbacks) {
  static constexpr int NUM_SHARDS = 1;
  auto kv_store = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS,
      BLOCK_SIZE,
      BLOCK_ALIGNMENT,
      /*blocks_per_chunk=*/8192,
      /*enable_dirty_tracking=*/true);
  for (int i = 0; i < 100; ++i) {
    auto wlock = kv_store->by(0).wlock();
    auto* pool = kv_store->pool_by(0);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, 1);
    FixedBlockPool::set_used(block, true);
    pool->set_dirty(block, true);
    wlock->insert({i, block});
  }

  auto config = c10::make_intrusive<FeatureEvictConfig>(
      2,
      1,
      std::nullopt,
      2,
      std::nullopt,
      std::vector<int64_t>{1},
      std::vector<double>{0.5},
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      0,
      0,
      0,
      true);
  std::vector<int64_t> sub_table_hash_cumsum = {100};
  auto feature_evict = create_feature_evict(
      config, *kv_store, sub_table_hash_cumsum, true, TestMode::NORMAL);

  std::mutex callback_mutex;
  std::condition_variable callback_cv;
  bool callback_started = false;
  bool release_callback = false;
  feature_evict->set_writeback_callback(
      [&](std::vector<std::pair<int64_t, std::string>>) {
        std::unique_lock lock(callback_mutex);
        callback_started = true;
        callback_cv.notify_all();
        callback_cv.wait(lock, [&] { return release_callback; });
      });

  feature_evict->trigger_evict();
  feature_evict->resume();
  {
    std::unique_lock lock(callback_mutex);
    ASSERT_TRUE(callback_cv.wait_for(
        lock, std::chrono::seconds(5), [&] { return callback_started; }));
  }

  auto suspension = std::async(
      std::launch::async, [&] { feature_evict->suspend_triggers(); });
  EXPECT_EQ(
      suspension.wait_for(std::chrono::milliseconds(100)),
      std::future_status::timeout);
  {
    std::scoped_lock lock(callback_mutex);
    release_callback = true;
  }
  callback_cv.notify_all();
  EXPECT_EQ(
      suspension.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  feature_evict->resume_triggers();
  feature_evict->wait_until_eviction_done();
}

// Test that non-dirty blocks do NOT trigger writeback callback
TEST(FeatureEvictTest, WritebackCallbackNonDirtyBlocks) {
  static constexpr int NUM_SHARDS = 8;
  // Dirty tracking must be enabled so that set_dirty/get_dirty are honored;
  // otherwise get_dirty always returns false and the test would pass even if
  // the dirty-gating logic were broken.
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS,
      BLOCK_SIZE,
      BLOCK_ALIGNMENT,
      /*blocks_per_chunk=*/8192,
      /*enable_dirty_tracking=*/true);

  std::vector<int64_t> sub_table_hash_cumsum = {1000};

  // Insert blocks: all with count=1 (will be evicted), none dirty
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, 1);
    FixedBlockPool::set_used(block, true);
    pool->set_dirty(block, false);
    wlock->insert({i, block});
  }

  bool callback_invoked = false;

  std::vector<int64_t> counter_thresholds = {1};
  std::vector<double> counter_decay_rates = {0.5};
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          2,
          1,
          std::nullopt,
          2,
          std::nullopt,
          counter_thresholds,
          counter_decay_rates,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          0,
          0,
          0,
          true);

  auto feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      true,
      TestMode::NORMAL);

  // Set writeback callback — should never be called
  feature_evict->set_writeback_callback(
      [&](std::vector<std::pair<int64_t, std::string>>) {
        callback_invoked = true;
      });

  feature_evict->trigger_evict();
  feature_evict->resume();
  feature_evict->wait_until_eviction_done();

  // No dirty blocks means callback should never be invoked
  EXPECT_FALSE(callback_invoked);
}

// Test writeback callback for inference eviction path
TEST(FeatureEvictTest, WritebackCallbackInferenceEviction) {
  static constexpr int NUM_SHARDS = 8;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS,
      BLOCK_SIZE,
      BLOCK_ALIGNMENT,
      /*blocks_per_chunk=*/8192,
      /*enable_dirty_tracking=*/true);

  std::vector<int64_t> sub_table_hash_cumsum = {1000};

  // Insert blocks: keys 0-399 with count=1 (will be evicted),
  // keys 400-999 with count=2 (will NOT be evicted).
  // Mark keys 0-99 as dirty.
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, i < 400 ? 1 : 2);
    FixedBlockPool::set_used(block, true);
    if (i < 100) {
      pool->set_dirty(block, true);
    } else {
      pool->set_dirty(block, false);
    }
    wlock->insert({i, block});
  }

  std::mutex cb_mutex;
  std::vector<std::pair<int64_t, std::string>> all_writeback_pairs;

  std::vector<int64_t> counter_thresholds = {1};
  std::vector<double> counter_decay_rates = {0.5};
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          2,
          1,
          std::nullopt,
          2,
          std::nullopt,
          counter_thresholds,
          counter_decay_rates,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          0,
          0,
          0,
          true);

  // Create with is_training=false to use inference eviction path
  auto feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      false,
      TestMode::NORMAL);

  feature_evict->set_writeback_callback(
      [&](std::vector<std::pair<int64_t, std::string>> batch) {
        std::lock_guard<std::mutex> lock(cb_mutex);
        for (auto& pair : batch) {
          all_writeback_pairs.push_back(std::move(pair));
        }
      });

  feature_evict->trigger_evict();
  feature_evict->resume();
  feature_evict->wait_until_eviction_done();

  // Verify: only dirty evicted blocks (keys 0-99) should be in writeback
  std::set<int64_t> writeback_keys;
  {
    std::lock_guard<std::mutex> lock(cb_mutex);
    for (const auto& [key, data] : all_writeback_pairs) {
      writeback_keys.insert(key);
      EXPECT_EQ(data.size(), BLOCK_SIZE);
    }
  }

  // Only dirty evicted keys (0-99) should be written back.
  std::set<int64_t> expected_writeback_keys;
  for (int i = 0; i < 100; ++i) {
    expected_writeback_keys.insert(i);
  }
  EXPECT_EQ(writeback_keys, expected_writeback_keys);
}

// Test that when enable_ssd_writeback flag is false, callback is not invoked
// even if dirty blocks are evicted and callback is set.
TEST(FeatureEvictTest, WritebackDisabledByFlag) {
  static constexpr int NUM_SHARDS = 8;
  // Dirty tracking must be enabled so the inserted blocks are actually marked
  // dirty. Without it, get_dirty always returns false and the eviction
  // predicate short-circuits before the enable_ssd_writeback flag is checked,
  // so the test would pass even if the flag were ignored.
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS,
      BLOCK_SIZE,
      BLOCK_ALIGNMENT,
      /*blocks_per_chunk=*/8192,
      /*enable_dirty_tracking=*/true);

  std::vector<int64_t> sub_table_hash_cumsum = {1000};

  // Insert dirty blocks that will be evicted
  for (int i = 0; i < 1000; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, 1);
    FixedBlockPool::set_used(block, true);
    pool->set_dirty(block, true);
    wlock->insert({i, block});
  }

  bool callback_invoked = false;

  std::vector<int64_t> counter_thresholds = {1};
  std::vector<double> counter_decay_rates = {0.5};
  c10::intrusive_ptr<FeatureEvictConfig> feature_evict_config =
      c10::make_intrusive<FeatureEvictConfig>(
          2,
          1,
          std::nullopt,
          2,
          std::nullopt,
          counter_thresholds,
          counter_decay_rates,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          0,
          0,
          0,
          false); // SSD writeback disabled

  auto feature_evict = create_feature_evict(
      feature_evict_config,
      *kv_store_.get(),
      sub_table_hash_cumsum,
      true,
      TestMode::NORMAL);

  // Set writeback callback — should never be called because flag is false
  feature_evict->set_writeback_callback(
      [&](std::vector<std::pair<int64_t, std::string>>) {
        callback_invoked = true;
      });

  feature_evict->trigger_evict();
  feature_evict->resume();
  feature_evict->wait_until_eviction_done();

  EXPECT_FALSE(callback_invoked);
}

namespace {

constexpr int64_t kGB = 1024 * 1024 * 1024;

// Minimal config carrying just the fields a given trigger mode reads. The
// BY_TIMESTAMP strategy keeps strategy validation satisfied without affecting
// the trigger decision.
c10::intrusive_ptr<FeatureEvictConfig> make_trigger_config(
    int64_t trigger_mode,
    std::optional<int64_t> trigger_step_interval = std::nullopt,
    std::optional<int64_t> mem_util_threshold_in_GB = std::nullopt,
    std::optional<std::vector<int64_t>> training_id_eviction_trigger_count =
        std::nullopt,
    std::optional<int64_t> free_mem_threshold_gb = std::nullopt) {
  std::optional<std::vector<int8_t>> enable_eviction = std::nullopt;
  if (training_id_eviction_trigger_count.has_value()) {
    enable_eviction = std::vector<int8_t>(
        training_id_eviction_trigger_count.value().size(), 1);
  }
  return c10::make_intrusive<FeatureEvictConfig>(
      trigger_mode,
      static_cast<int64_t>(EvictTriggerStrategy::BY_TIMESTAMP),
      trigger_step_interval,
      mem_util_threshold_in_GB,
      std::vector<int64_t>{60}, // ttls_in_mins
      std::nullopt, // counter_thresholds
      std::nullopt, // counter_decay_rates
      std::nullopt, // feature_score_counter_decay_rates
      std::move(training_id_eviction_trigger_count),
      std::nullopt, // training_id_keep_count
      std::move(enable_eviction),
      std::nullopt, // l2_weight_thresholds
      std::nullopt, // embedding_dims
      0.2,
      1000000,
      600,
      60,
      24 * 3600,
      false,
      free_mem_threshold_gb);
}

c10::intrusive_ptr<FeatureEvictConfig> make_feature_score_id_count_config(
    std::vector<int64_t> ttls_in_mins,
    std::vector<int64_t> training_id_eviction_trigger_count,
    std::vector<int8_t> enable_eviction) {
  const size_t num_tables = ttls_in_mins.size();
  return c10::make_intrusive<FeatureEvictConfig>(
      static_cast<int64_t>(EvictTriggerMode::ID_COUNT),
      static_cast<int64_t>(EvictTriggerStrategy::BY_FEATURE_SCORE),
      std::nullopt, // trigger_step_interval
      std::nullopt, // mem_util_threshold_in_GB
      std::move(ttls_in_mins),
      std::nullopt, // counter_thresholds
      std::nullopt, // counter_decay_rates
      std::vector<double>(num_tables, 0.9),
      std::move(training_id_eviction_trigger_count),
      std::vector<int64_t>(num_tables, 1), // training_id_keep_count
      std::move(enable_eviction),
      std::nullopt, // l2_weight_thresholds
      std::nullopt, // embedding_dims
      0.2,
      10);
}

} // namespace

TEST(ShouldTriggerTest, IterationFiresOnMultiplesOfInterval) {
  auto config = make_trigger_config(
      static_cast<int64_t>(EvictTriggerMode::ITERATION),
      /*trigger_step_interval=*/100);

  EXPECT_TRUE(should_trigger(*config, EvictTriggerInputs{.iter = 200}));
  EXPECT_FALSE(should_trigger(*config, EvictTriggerInputs{.iter = 199}));
}

TEST(ShouldTriggerTest, MemUtilFiresStrictlyAboveThreshold) {
  auto config = make_trigger_config(
      static_cast<int64_t>(EvictTriggerMode::MEM_UTIL),
      /*trigger_step_interval=*/std::nullopt,
      /*mem_util_threshold_in_GB=*/64);

  EXPECT_TRUE(should_trigger(
      *config, EvictTriggerInputs{.used_mem_bytes = 64 * kGB + 1}));
  EXPECT_FALSE(
      should_trigger(*config, EvictTriggerInputs{.used_mem_bytes = 64 * kGB}));
}

TEST(ShouldTriggerTest, IdCountFiresOnSummedPerTableTriggerCount) {
  auto config = make_trigger_config(
      static_cast<int64_t>(EvictTriggerMode::ID_COUNT),
      /*trigger_step_interval=*/std::nullopt,
      /*mem_util_threshold_in_GB=*/std::nullopt,
      /*training_id_eviction_trigger_count=*/std::vector<int64_t>{30, 20});

  EXPECT_TRUE(should_trigger(*config, EvictTriggerInputs{.num_rows = 51}));
  EXPECT_FALSE(should_trigger(*config, EvictTriggerInputs{.num_rows = 50}));
}

TEST(ShouldTriggerTest, IdCountChecksEachCountBoundTableAgainstItsOwnBudget) {
  // Table 2 has a TTL, so neither its rows nor its trigger count matter.
  auto config = make_feature_score_id_count_config(
      /*ttls_in_mins=*/{0, 0, 14 * 24 * 60},
      /*training_id_eviction_trigger_count=*/{30, 20, 0},
      /*enable_eviction=*/{1, 1, 0});

  EXPECT_TRUE(should_trigger(
      *config, EvictTriggerInputs{.rows_per_table = {10, 21, 0}}));
  EXPECT_FALSE(should_trigger(
      *config, EvictTriggerInputs{.rows_per_table = {30, 20, 1'000'000'000}}));
  // Without per-table rows, the TBE total is compared against the summed
  // budget of the count-bound tables.
  EXPECT_TRUE(should_trigger(*config, EvictTriggerInputs{.num_rows = 51}));
  EXPECT_FALSE(should_trigger(*config, EvictTriggerInputs{.num_rows = 50}));
}

TEST(ShouldTriggerTest, IdCountOnTtlOnlyTbeKeepsSummedRule) {
  auto config = make_feature_score_id_count_config(
      /*ttls_in_mins=*/{60, 60},
      /*training_id_eviction_trigger_count=*/{30, 20},
      /*enable_eviction=*/{1, 1});

  EXPECT_TRUE(should_trigger(
      *config, EvictTriggerInputs{.num_rows = 51, .rows_per_table = {0, 0}}));
  EXPECT_FALSE(should_trigger(
      *config,
      EvictTriggerInputs{.num_rows = 50, .rows_per_table = {100, 100}}));
}

TEST(ShouldTriggerTest, IdCountRequiresBudgetOnCountBoundTables) {
  EXPECT_THROW(
      make_feature_score_id_count_config(
          /*ttls_in_mins=*/{0, 60},
          /*training_id_eviction_trigger_count=*/{0, 20},
          /*enable_eviction=*/{1, 1}),
      std::runtime_error);
  EXPECT_THROW(
      make_feature_score_id_count_config(
          /*ttls_in_mins=*/{0, 60},
          /*training_id_eviction_trigger_count=*/{30, 20},
          /*enable_eviction=*/{0, 1}),
      std::runtime_error);
}

TEST(ShouldTriggerTest, FreeMemFiresStrictlyBelowThreshold) {
  auto config = make_trigger_config(
      static_cast<int64_t>(EvictTriggerMode::FREE_MEM),
      /*trigger_step_interval=*/std::nullopt,
      /*mem_util_threshold_in_GB=*/std::nullopt,
      /*training_id_eviction_trigger_count=*/std::nullopt,
      /*free_mem_threshold_gb=*/100);

  EXPECT_TRUE(should_trigger(
      *config, EvictTriggerInputs{.free_mem_bytes = 100 * kGB - 1}));
  EXPECT_FALSE(
      should_trigger(*config, EvictTriggerInputs{.free_mem_bytes = 100 * kGB}));
}

TEST(ShouldTriggerTest, FreeMemWithoutThresholdNeverFires) {
  auto config =
      make_trigger_config(static_cast<int64_t>(EvictTriggerMode::FREE_MEM));

  EXPECT_FALSE(
      should_trigger(*config, EvictTriggerInputs{.free_mem_bytes = 0}));
}

TEST(ShouldTriggerTest, ManualAndDisabledNeverSelfTrigger) {
  const EvictTriggerInputs saturated{
      .iter = 1000,
      .used_mem_bytes = 1024 * kGB,
      .num_rows = 1'000'000'000,
      .free_mem_bytes = 0};

  auto manual =
      make_trigger_config(static_cast<int64_t>(EvictTriggerMode::MANUAL));
  EXPECT_FALSE(should_trigger(*manual, saturated));

  auto disabled =
      make_trigger_config(static_cast<int64_t>(EvictTriggerMode::DISABLED));
  EXPECT_FALSE(should_trigger(*disabled, saturated));
}

TEST(FeatureEvictTest, ForcedTriggerBypassesIntervalGate) {
  static constexpr int NUM_SHARDS = 2;
  static constexpr int NUM_ROWS = 200;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);
  std::vector<int64_t> sub_table_hash_cumsum = {NUM_ROWS};
  const uint32_t two_hours_ago = FixedBlockPool::current_timestamp() - 7200;
  for (int i = 0; i < NUM_ROWS; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* pool = kv_store_->pool_by(shard_id);
    auto* block = pool->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_count(block, 1);
    FixedBlockPool::set_timestamp(block, two_hours_ago);
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
  }

  // TTL 60 min.
  auto config =
      make_trigger_config(static_cast<int64_t>(EvictTriggerMode::MANUAL));
  auto feature_evict = create_feature_evict(
      config, *kv_store_.get(), sub_table_hash_cumsum, true, TestMode::NORMAL);

  EXPECT_FALSE(feature_evict->last_eviction_sufficient());

  // Every row is past its TTL, so the first round evicts all of them.
  feature_evict->trigger_evict();
  EXPECT_TRUE(feature_evict->is_evicting());
  feature_evict->wait_until_eviction_done();
  EXPECT_TRUE(feature_evict->last_eviction_sufficient());

  // Within interval_for_sufficient_eviction_s, only a forced round starts.
  feature_evict->trigger_evict();
  EXPECT_FALSE(feature_evict->is_evicting());

  feature_evict->trigger_evict(/*force=*/true);
  EXPECT_TRUE(feature_evict->is_evicting());
  feature_evict->wait_until_eviction_done();
  EXPECT_FALSE(feature_evict->last_eviction_sufficient());
}

TEST(FeatureEvictTest, CountBoundRowsExcludeTtlTables) {
  static constexpr int NUM_SHARDS = 4;
  auto kv_store_ = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      NUM_SHARDS, BLOCK_SIZE, BLOCK_ALIGNMENT);
  std::vector<int64_t> sub_table_hash_cumsum = {100, 300};
  auto config = make_feature_score_id_count_config(
      /*ttls_in_mins=*/{0, 60},
      /*training_id_eviction_trigger_count=*/{50, 0},
      /*enable_eviction=*/{1, 1});
  auto feature_evict = create_feature_evict(
      config, *kv_store_.get(), sub_table_hash_cumsum, true, TestMode::NORMAL);
  auto* feature_score_evict =
      dynamic_cast<FeatureScoreBasedEvict<float>*>(feature_evict.get());
  ASSERT_NE(feature_score_evict, nullptr);

  for (int i = 0; i < 300; ++i) {
    int shard_id = i % NUM_SHARDS;
    auto wlock = kv_store_->by(shard_id).wlock();
    auto* block = kv_store_->pool_by(shard_id)->allocate_t<float>();
    FixedBlockPool::set_key(block, i);
    FixedBlockPool::set_used(block, true);
    wlock->insert({i, block});
    feature_score_evict->update_feature_score_statistics(
        block, 0, shard_id, /*add_new_block=*/true);
  }

  EXPECT_EQ(
      feature_evict->count_bound_rows_per_table(),
      (std::vector<int64_t>{100, 0}));
}

namespace {

constexpr int SCORE_TABLE_SHARDS = 4;

// A single feature-score table of keys [0, num_keys), count-bound unless it has
// a TTL.
struct ScoreTableOptions {
  int64_t keep_count;
  int num_shards = SCORE_TABLE_SHARDS;
  int64_t num_keys = 1000;
  double decay_rate = 1.0;
  int64_t decay_interval_s = 100000;
  double bucket_stride = 0.2;
  int64_t bucket_num = 20;
  int64_t ttl_in_mins = 0;
  bool is_training = true;
};

// Key k is in shard k % num_shards.
struct ScoreTable {
  std::unique_ptr<SynchronizedShardedMap<int64_t, float*>> kv_store;
  // FeatureEvict holds references into these two.
  c10::intrusive_ptr<FeatureEvictConfig> config;
  std::unique_ptr<std::vector<int64_t>> sub_table_hash_cumsum;
  std::unique_ptr<FeatureEvict<float>> feature_evict;
  FeatureScoreBasedEvict<float>* score_evict{nullptr};

  int shard_of(int64_t key) const {
    return static_cast<int>(
        key % static_cast<int64_t>(kv_store->getNumShards()));
  }

  // Inserts a block counted as the DRAM insert paths count it into `map`, the
  // locked map of the key's shard.
  float* insert_locked(
      folly::F14FastMap<int64_t, float*>& map,
      int64_t key,
      float score) const {
    const int shard_id = shard_of(key);
    auto* block = kv_store->pool_by(shard_id)->allocate_t<float>();
    FixedBlockPool::set_key(block, key);
    FixedBlockPool::set_feature_score_rate(block, score);
    map.insert({key, block});
    score_evict->update_feature_score_statistics(
        block, 0, shard_id, /*add_new_block=*/true);
    return block;
  }

  float* insert(int64_t key, float score) const {
    auto wlock = kv_store->by(shard_of(key)).wlock();
    return insert_locked(*wlock, key, score);
  }

  // The score of each key the table holds.
  std::map<int64_t, float> rows() const {
    std::map<int64_t, float> scores;
    for (int shard_id = 0; std::cmp_less(shard_id, kv_store->getNumShards());
         ++shard_id) {
      auto rlock = kv_store->by(shard_id).rlock();
      for (const auto& [key, block] : *rlock) {
        scores[key] = FixedBlockPool::get_feature_score_rate(block);
      }
    }
    return scores;
  }
};

ScoreTable make_empty_score_table(const ScoreTableOptions& options) {
  ScoreTable t;
  t.kv_store = std::make_unique<SynchronizedShardedMap<int64_t, float*>>(
      options.num_shards, BLOCK_SIZE, BLOCK_ALIGNMENT);
  t.config = c10::make_intrusive<FeatureEvictConfig>(
      static_cast<int64_t>(EvictTriggerMode::ID_COUNT),
      static_cast<int64_t>(EvictTriggerStrategy::BY_FEATURE_SCORE),
      std::nullopt, // trigger_step_interval
      std::nullopt, // mem_util_threshold_in_GB
      std::vector<int64_t>{options.ttl_in_mins},
      std::nullopt, // counter_thresholds
      std::nullopt, // counter_decay_rates
      std::vector<double>{options.decay_rate},
      // training_id_eviction_trigger_count, which trigger_evict does not read
      std::vector<int64_t>{options.keep_count},
      std::vector<int64_t>{options.keep_count},
      std::vector<int8_t>{1},
      std::nullopt, // l2_weight_thresholds
      std::nullopt, // embedding_dims
      options.bucket_stride,
      options.bucket_num,
      0, // interval_for_insufficient_eviction_s
      0, // interval_for_sufficient_eviction_s
      options.decay_interval_s);
  t.sub_table_hash_cumsum =
      std::make_unique<std::vector<int64_t>>(1, options.num_keys);
  t.feature_evict = create_feature_evict(
      t.config,
      *t.kv_store,
      *t.sub_table_hash_cumsum,
      options.is_training,
      TestMode::NORMAL);
  t.score_evict =
      dynamic_cast<FeatureScoreBasedEvict<float>*>(t.feature_evict.get());
  CHECK(t.score_evict != nullptr);
  return t;
}

// A table whose key i has score scores[i].
ScoreTable make_score_table(
    const std::vector<float>& scores,
    int64_t keep_count,
    double decay_rate = 1.0,
    int64_t decay_interval_s = 100000) {
  const auto num_rows = static_cast<int64_t>(scores.size());
  auto t = make_empty_score_table(
      {.keep_count = keep_count,
       .num_keys = num_rows,
       .decay_rate = decay_rate,
       .decay_interval_s = decay_interval_s});
  for (int64_t i = 0; i < num_rows; ++i) {
    t.insert(i, scores[i]);
  }
  return t;
}

// Runs one eviction round and returns the score of each surviving key.
std::map<int64_t, float> evict_one_round(ScoreTable& t) {
  t.feature_evict->trigger_evict();
  t.feature_evict->wait_until_eviction_done();
  return t.rows();
}

std::vector<float> concat_scores(
    std::initializer_list<std::pair<int, float>> runs) {
  std::vector<float> scores;
  for (const auto& [count, score] : runs) {
    scores.insert(scores.end(), count, score);
  }
  return scores;
}

} // namespace

TEST(FeatureEvictTest, FeatureScoreEvictSplitsTiedBoundaryBucket) {
  // 0.0 takes the ONLY_ZERO path; 0.5 takes THRESHOLD.
  for (const float low_score : {0.0f, 0.5f}) {
    SCOPED_TRACE(low_score);
    auto t = make_score_table(
        concat_scores({{1000, low_score}, {1000, 1.0f}}),
        /*keep_count=*/1500);
    const auto survivors = evict_one_round(t);
    // Half of the 1000 tied rows go; the binomial sd is about 16.
    EXPECT_NEAR(static_cast<double>(survivors.size()), 1500.0, 80.0);
    for (int64_t key = 1000; key < 2000; ++key) {
      EXPECT_TRUE(survivors.contains(key)) << key;
    }
  }
}

TEST(FeatureEvictTest, FeatureScoreEvictKeepsRowsOnBucketEdge) {
  // 1.9 falls in bucket 10 and 2.0 in bucket 11, but 2.0 equals bucket 10's
  // upper edge (10 * stride).
  auto t = make_score_table(
      concat_scores({{400, 1.9f}, {600, 2.0f}}), /*keep_count=*/600);
  const auto survivors = evict_one_round(t);
  EXPECT_EQ(survivors.size(), 600);
  for (const auto& [key, score] : survivors) {
    EXPECT_EQ(score, 2.0f) << key;
  }
}

TEST(FeatureEvictTest, FeatureScoreEvictDecidesOnPreDecayScore) {
  // Halving 1.1 gives 0.55, which is in the boundary bucket of the pre-decay
  // histogram (bucket 3, holding the 0.5 rows).
  auto t = make_score_table(
      concat_scores({{500, 0.5f}, {500, 1.1f}}),
      /*keep_count=*/500,
      /*decay_rate=*/0.5,
      /*decay_interval_s=*/0);
  const auto survivors = evict_one_round(t);
  EXPECT_EQ(survivors.size(), 500);
  for (const auto& [key, score] : survivors) {
    EXPECT_GE(key, 500);
    EXPECT_FLOAT_EQ(score, 1.1f * 0.5f) << key;
  }
}

namespace {

// One shard, so that the tests' histogram reset hooks, which run on each shard
// task of a round, run once a round; scores bucket by their integer part
// (stride 1).
ScoreTable make_integer_bucket_table(
    int64_t keep_count,
    double decay_rate = 1.0,
    int64_t decay_interval_s = 100000) {
  return make_empty_score_table(
      {.keep_count = keep_count,
       .num_shards = 1,
       .decay_rate = decay_rate,
       .decay_interval_s = decay_interval_s,
       .bucket_stride = 1.0,
       .bucket_num = 1000});
}

// One row, which no round evicts, for the rounds to scan: an empty table's
// round ends at once, without waiting for a resume.
ScoreTable make_one_row_table() {
  auto t = make_integer_bucket_table(/*keep_count=*/1000);
  t.insert(0, 1.5);
  return t;
}

// Bounds the tests' waits for a round's histogram reset hook or end, so that a
// round that never gets there fails the test instead of hanging it.
constexpr auto kHookTimeout = std::chrono::seconds(60);

// Calls trigger_evict on another thread, whenever `armed` is set if given,
// until `stop` is: it starts a round as soon as the last one ends.
std::future<void> keep_triggering(
    FeatureEvict<float>& evict,
    const std::atomic<bool>& stop,
    const std::atomic<bool>* armed = nullptr) {
  return std::async(std::launch::async, [&evict, &stop, armed] {
    while (!stop) {
      if (armed == nullptr || *armed) {
        evict.trigger_evict();
      }
      std::this_thread::yield();
    }
  });
}

} // namespace

TEST(FeatureEvictTest, IncrementalHistogramCountsWritesDuringARoundOnce) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  auto t = make_integer_bucket_table(/*keep_count=*/90);
  std::vector<float*> blocks;
  blocks.reserve(100);
  for (int64_t key = 0; key < 100; ++key) {
    blocks.push_back(t.insert(key, key + 0.5));
  }

  // The first round's thresholds evict keys 0-9. Once its shard task resumes,
  // with no histogram reset in incremental mode, and before its scan, the hook
  // takes the shard lock to insert blocks and rescore others ahead of the
  // cursor.
  t.score_evict->set_histogram_reset_hook_for_test([&] {
    auto wlock = t.kv_store->by(0).wlock();
    for (int64_t key = 100; key < 120; ++key) {
      t.insert_locked(*wlock, key, key + 100.5);
    }
    for (int64_t key = 50; key < 60; ++key) {
      t.score_evict->update_feature_score_statistics(blocks[key], 500, 0);
    }
  });
  t.score_evict->trigger_evict();
  t.score_evict->wait_until_eviction_done();
  t.score_evict->set_histogram_reset_hook_for_test(nullptr);
  ASSERT_EQ(t.rows().size(), 110);

  // 110 blocks, keep 90: the 20 lowest scores, keys 10-29, go.
  const auto rows = evict_one_round(t);
  ASSERT_EQ(rows.size(), 90);
  EXPECT_EQ(rows.begin()->first, 30);
  EXPECT_TRUE(rows.contains(55));
  EXPECT_TRUE(rows.contains(119));
}

TEST(FeatureEvictTest, ScoresAddedDuringARoundAreCountedByItsScan) {
  folly::test::EnvVarSaver env_saver;
  unsetenv("KVZCH_FS_INCREMENTAL_HISTOGRAM");
  auto t = make_integer_bucket_table(/*keep_count=*/90);
  std::vector<float*> blocks;
  blocks.reserve(100);
  for (int64_t key = 0; key < 100; ++key) {
    blocks.push_back(t.insert(key, key + 0.5));
  }

  // The first round's thresholds evict keys 0-9. Once it has reset the
  // histogram and before its scan, the hook takes the shard lock to add scores
  // to blocks ahead of the cursor, which the next round would evict first.
  t.score_evict->set_histogram_reset_hook_for_test([&] {
    auto wlock = t.kv_store->by(0).wlock();
    for (int64_t key = 10; key < 20; ++key) {
      t.score_evict->add_feature_score(blocks[key], 500, 0);
    }
  });
  t.score_evict->trigger_evict();
  t.score_evict->wait_until_eviction_done();
  t.score_evict->set_histogram_reset_hook_for_test(nullptr);
  ASSERT_EQ(t.rows().size(), 90);
  for (int64_t key = 100; key < 120; ++key) {
    t.insert(key, key + 900.5);
  }

  // 110 blocks, keep 90: the 20 lowest scores, keys 20-39, go.
  const auto rows = evict_one_round(t);
  ASSERT_EQ(rows.size(), 90);
  EXPECT_EQ(rows.begin()->first, 10);
  EXPECT_FALSE(rows.contains(39));
  EXPECT_TRUE(rows.contains(40));
  EXPECT_TRUE(rows.contains(119));
}

TEST(FeatureEvictTest, IncrementalHistogramFollowsDecay) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  // Every round decays the kept blocks' scores by half.
  auto t = make_integer_bucket_table(
      /*keep_count=*/90, /*decay_rate=*/0.5, /*decay_interval_s=*/0);
  for (int64_t key = 0; key < 100; ++key) {
    t.insert(key, 2 * key + 1);
  }

  // Evicts scores 1-19 (keys 0-9) and halves the rest to 10.5-99.5.
  evict_one_round(t);
  for (int64_t key = 100; key < 120; ++key) {
    t.insert(key, key + 400.5);
  }

  // Thresholds from the decayed scores: halved 10.5-29.5 (keys 10-29) go.
  const auto rows = evict_one_round(t);
  ASSERT_EQ(rows.size(), 90);
  EXPECT_EQ(rows.begin()->first, 30);
}

TEST(FeatureEvictTest, IncrementalHistogramBucketsTheStoredDecayedScore) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  // 4 decays to just under 2 as a double, which the stored float rounds to 2:
  // a bucket higher.
  auto t = make_integer_bucket_table(
      /*keep_count=*/90, /*decay_rate=*/0.49999999, /*decay_interval_s=*/0);
  for (int64_t key = 0; key < 100; ++key) {
    t.insert(key, key < 10 ? 0.5f : 4.0f);
  }

  // Evicts keys 0-9 and decays the rest to 2.
  evict_one_round(t);
  for (int64_t key = 100; key < 120; ++key) {
    t.insert(key, key + 400.5);
  }

  // 110 blocks, keep 90: the boundary is the decayed rows' bucket, each of
  // whose 90 rows a clock-seeded hash evicts with probability 20/90, so the
  // bounds fail only if none or all of them go. Counted in the bucket below,
  // none would.
  const auto rows = evict_one_round(t);
  EXPECT_LT(rows.size(), 110);
  EXPECT_GT(rows.size(), 20);
  for (int64_t key = 100; key < 120; ++key) {
    EXPECT_TRUE(rows.contains(key)) << key;
  }
}

TEST(FeatureEvictTest, ExternalDecayReplacesTheDecayInterval) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  // On its interval alone, every round would halve the scores.
  auto t = make_integer_bucket_table(
      /*keep_count=*/90, /*decay_rate=*/0.5, /*decay_interval_s=*/0);
  for (int64_t key = 0; key < 100; ++key) {
    t.insert(key, 2 * key + 1);
  }

  // Both factors apply in the next round: scores 1-19 (keys 0-9) go and the
  // rest become 5.25-49.75.
  t.score_evict->set_external_decay(true);
  t.score_evict->decay_feature_scores(0.5);
  t.score_evict->decay_feature_scores(0.5);
  evict_one_round(t);
  for (int64_t key = 100; key < 120; ++key) {
    t.insert(key, key + 400.5);
  }

  // No factor pending: this round does not decay, and keys 10-29 go.
  const auto rows = evict_one_round(t);
  ASSERT_EQ(rows.size(), 90);
  EXPECT_EQ(rows.begin()->first, 30);
  EXPECT_FLOAT_EQ(rows.at(30), 61 * 0.25);
}

TEST(FeatureEvictTest, ExternalDecayFromWithinARoundStartsWithTheNext) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  // Every round on its interval halves the scores, and no round evicts.
  auto t = make_integer_bucket_table(
      /*keep_count=*/1000, /*decay_rate=*/0.5, /*decay_interval_s=*/0);
  for (int64_t key = 0; key < 100; ++key) {
    t.insert(key, 2 * key + 1);
  }

  // A round takes its decay as it starts, before it scans once resumed:
  // external decay set during it leaves this round to halve every score.
  t.score_evict->trigger_evict();
  t.score_evict->set_external_decay(true);
  t.score_evict->decay_feature_scores(0.25);
  t.score_evict->wait_until_eviction_done();
  const auto halved = t.rows();
  EXPECT_FLOAT_EQ(halved.at(10), 10.5);
  EXPECT_FLOAT_EQ(halved.at(99), 99.5);

  // The next round applies its factor instead.
  const auto rows = evict_one_round(t);
  EXPECT_EQ(rows.size(), 100);
  EXPECT_FLOAT_EQ(rows.at(10), 10.5 * 0.25);
}

TEST(FeatureEvictTest, ApplyQueuedDecayDecaysEveryRowWithoutEvicting) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  // A round keeps 50 rows.
  auto t = make_integer_bucket_table(/*keep_count=*/50);
  for (int64_t key = 0; key < 100; ++key) {
    t.insert(key, 2 * key + 1);
  }
  t.score_evict->set_external_decay(true);

  // Nothing queued: nothing changes.
  t.score_evict->apply_queued_decay();
  EXPECT_FLOAT_EQ(t.rows().at(10), 21);

  // Scores 0.5-99.5, all 100 rows kept.
  t.score_evict->decay_feature_scores(0.5);
  t.score_evict->apply_queued_decay();
  const auto decayed = t.rows();
  EXPECT_EQ(decayed.size(), 100);
  EXPECT_FLOAT_EQ(decayed.at(10), 10.5);
  for (int64_t key = 100; key < 120; ++key) {
    t.insert(key, 75.5);
  }

  // The decay is spent: the next round evicts keys 0-69 on the decayed scores
  // and leaves the later rows at their scores.
  const auto rows = evict_one_round(t);
  ASSERT_EQ(rows.size(), 50);
  EXPECT_EQ(rows.begin()->first, 70);
  EXPECT_FLOAT_EQ(rows.at(70), 70.5);
  EXPECT_FLOAT_EQ(rows.at(100), 75.5);
}

TEST(FeatureEvictTest, ApplyQueuedDecayLeavesTheLastEvictionRoundsStats) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  // A round keeps 50 rows.
  auto t = make_integer_bucket_table(/*keep_count=*/50);
  for (int64_t key = 0; key < 200; ++key) {
    t.insert(key, 2 * key + 1);
  }
  // Evicts 150 rows, which makes it sufficient.
  evict_one_round(t);
  ASSERT_TRUE(t.score_evict->last_eviction_sufficient());
  const auto metrics = t.score_evict->get_feature_evict_metric();
  ASSERT_EQ(metrics.evicted_counts.item<int64_t>(), 150);

  // The decay-only round evicts none of the 50 rows it scans.
  t.score_evict->set_external_decay(true);
  t.score_evict->decay_feature_scores(0.5);
  t.score_evict->apply_queued_decay();
  EXPECT_TRUE(t.score_evict->last_eviction_sufficient());
  const auto after = t.score_evict->get_feature_evict_metric();
  EXPECT_TRUE(at::equal(after.evicted_counts, metrics.evicted_counts));
  EXPECT_TRUE(at::equal(after.processed_counts, metrics.processed_counts));
  const auto rows = t.rows();
  EXPECT_EQ(rows.size(), 50);
  EXPECT_FLOAT_EQ(rows.at(150), 301 * 0.5);
}

TEST(FeatureEvictTest, ApplyQueuedDecaySparesRowsPastTheirTtl) {
  // One shard, with a TTL of a minute that every row is past.
  auto t = make_empty_score_table(
      {.keep_count = 1000, .num_shards = 1, .ttl_in_mins = 1});
  {
    auto wlock = t.kv_store->by(0).wlock();
    for (int64_t key = 0; key < 10; ++key) {
      auto* block = t.insert_locked(*wlock, key, 1.0f);
      FixedBlockPool::set_timestamp(
          block, FixedBlockPool::current_timestamp() - 120);
    }
  }

  // The decay-only round evicts none of them, and the next round all.
  t.score_evict->set_external_decay(true);
  t.score_evict->decay_feature_scores(0.5);
  t.score_evict->apply_queued_decay();
  EXPECT_EQ(t.rows().size(), 10);
  EXPECT_TRUE(evict_one_round(t).empty());
}

TEST(FeatureEvictTest, PendingDecayIsWhatNoRoundHasTaken) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  // No round evicts.
  auto t = make_integer_bucket_table(/*keep_count=*/1000);
  for (int64_t key = 0; key < 10; ++key) {
    t.insert(key, 2 * key + 1);
  }
  t.score_evict->set_external_decay(true);
  EXPECT_EQ(t.score_evict->pending_feature_score_decay(), 1.0);
  t.score_evict->decay_feature_scores(0.5);
  t.score_evict->decay_feature_scores(0.5);
  EXPECT_DOUBLE_EQ(t.score_evict->pending_feature_score_decay(), 0.25);

  // A round takes it as it starts. A factor queued during the round is left for
  // the next one, after the round too.
  t.score_evict->trigger_evict();
  EXPECT_EQ(t.score_evict->pending_feature_score_decay(), 1.0);
  t.score_evict->decay_feature_scores(0.5);
  t.score_evict->wait_until_eviction_done();
  EXPECT_DOUBLE_EQ(t.score_evict->pending_feature_score_decay(), 0.5);

  // With triggers suspended, no round starts to take it.
  t.score_evict->suspend_triggers();
  t.score_evict->trigger_evict(/*force=*/true);
  t.score_evict->apply_queued_decay();
  EXPECT_DOUBLE_EQ(t.score_evict->pending_feature_score_decay(), 0.5);
  t.score_evict->resume_triggers();
  t.score_evict->apply_queued_decay();
  EXPECT_EQ(t.score_evict->pending_feature_score_decay(), 1.0);
  EXPECT_FLOAT_EQ(t.rows().at(3), 7 * 0.25 * 0.5);
}

TEST(FeatureEvictTest, QueuedDecayStopsAtTheSmallestNormalDouble) {
  // No round evicts.
  auto t = make_integer_bucket_table(/*keep_count=*/1000);
  for (int64_t key = 0; key < 10; ++key) {
    t.insert(key, 2 * key + 1);
  }
  t.score_evict->set_external_decay(true);

  // Their product, 1e-400, would underflow to 0, which is no factor to queue
  // again.
  t.score_evict->decay_feature_scores(1e-200);
  t.score_evict->decay_feature_scores(1e-200);
  EXPECT_EQ(
      t.score_evict->pending_feature_score_decay(),
      std::numeric_limits<double>::min());

  // The round zeroes the scores and keeps the rows.
  t.score_evict->apply_queued_decay();
  EXPECT_EQ(t.score_evict->pending_feature_score_decay(), 1.0);
  const auto rows = t.rows();
  EXPECT_EQ(rows.size(), 10);
  for (const auto& [key, score] : rows) {
    EXPECT_EQ(score, 0.0f) << key;
  }
}

TEST(FeatureEvictTest, IncrementalHistogramRecountsReplacedScores) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  auto t = make_integer_bucket_table(/*keep_count=*/5);
  {
    auto wlock = t.kv_store->by(0).wlock();
    for (int64_t key = 0; key < 10; ++key) {
      auto* block = t.insert_locked(*wlock, key, key + 0.5);
      if (key < 5) {
        // As a restore into an existing row overwrites its score.
        FixedBlockPool::set_feature_score_rate(block, key + 100.5);
        t.score_evict->update_feature_score_bucket(block, key + 0.5, 0);
      }
    }
  }

  EXPECT_EQ(
      evict_one_round(t),
      (std::map<int64_t, float>{
          {0, 100.5f}, {1, 101.5f}, {2, 102.5f}, {3, 103.5f}, {4, 104.5f}}));
}

TEST(FeatureEvictTest, QueuedDecayWaitsForExternalDecay) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  // Every round on its interval halves the scores, and no round evicts.
  auto t = make_integer_bucket_table(
      /*keep_count=*/1000, /*decay_rate=*/0.5, /*decay_interval_s=*/0);
  for (int64_t key = 0; key < 10; ++key) {
    t.insert(key, 2 * key + 1);
  }

  // Without external decay, a queued factor stays queued: apply_queued_decay
  // neither runs a decay-only round nor finishes an ongoing round, which
  // decays on its interval.
  t.score_evict->decay_feature_scores(0.25);
  t.score_evict->apply_queued_decay();
  EXPECT_FLOAT_EQ(t.rows().at(3), 7);
  t.score_evict->trigger_evict();
  t.score_evict->apply_queued_decay();
  EXPECT_TRUE(t.score_evict->is_evicting());
  t.score_evict->wait_until_eviction_done();
  EXPECT_FLOAT_EQ(t.rows().at(3), 3.5);
  EXPECT_DOUBLE_EQ(t.score_evict->pending_feature_score_decay(), 0.25);

  // With it, the next round decays by the factor instead.
  t.score_evict->set_external_decay(true);
  EXPECT_FLOAT_EQ(evict_one_round(t).at(3), 3.5 * 0.25);
  EXPECT_EQ(t.score_evict->pending_feature_score_decay(), 1.0);
}

TEST(FeatureEvictTest, ApplyQueuedDecayFinishesAnOngoingRoundFirst) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  // A round keeps 50 rows.
  auto t = make_integer_bucket_table(/*keep_count=*/50);
  for (int64_t key = 0; key < 100; ++key) {
    t.insert(key, 2 * key + 1);
  }
  t.score_evict->set_external_decay(true);

  // A round waiting for its resume, which started before the factor queued.
  t.score_evict->trigger_evict();
  t.score_evict->decay_feature_scores(0.5);
  t.score_evict->apply_queued_decay();

  // That round evicted keys 0-49 on their scores, then the decay-only round
  // halved the rest.
  const auto rows = t.rows();
  ASSERT_EQ(rows.size(), 50);
  EXPECT_EQ(rows.begin()->first, 50);
  EXPECT_FLOAT_EQ(rows.at(50), 101 * 0.5);
  EXPECT_EQ(t.score_evict->pending_feature_score_decay(), 1.0);
}

TEST(FeatureEvictTest, ApplyQueuedDecayResumesARoundPausedWithoutAResume) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  // No round evicts.
  auto t = make_integer_bucket_table(/*keep_count=*/1000);
  for (int64_t key = 0; key < 10; ++key) {
    t.insert(key, 2 * key + 1);
  }
  t.score_evict->set_external_decay(true);
  t.score_evict->decay_feature_scores(0.5);

  // As a pause by another thread that no resume follows, from the decay-only
  // round's shard task once it first resumes.
  std::atomic<int> pauses{0};
  t.score_evict->set_histogram_reset_hook_for_test([&] {
    pauses++;
    t.score_evict->pause();
  });
  auto applied = std::async(
      std::launch::async, [&] { t.score_evict->apply_queued_decay(); });
  const bool finished =
      applied.wait_for(kHookTimeout) == std::future_status::ready;
  if (!finished) {
    // Lets the round, and with it the test, end.
    t.score_evict->resume();
  }
  applied.get();
  t.score_evict->set_histogram_reset_hook_for_test(nullptr);
  EXPECT_TRUE(finished);
  EXPECT_EQ(pauses.load(), 1);
  EXPECT_FLOAT_EQ(t.rows().at(3), 7 * 0.5);
}

namespace {

// Runs a hook in compute_thresholds, which a round's first resume calls with
// mutex_ held (resume_locked), so that another thread can take mutex_ right
// after the resume, ahead of the shard task that the resume wakes.
class ResumeHookedScoreEvict : public FeatureScoreBasedEvict<float> {
 public:
  using FeatureScoreBasedEvict<float>::FeatureScoreBasedEvict;

  std::function<void()> on_compute_thresholds;

  int num_parked() const {
    return this->num_waiting_evicts_.load();
  }

  // Returns once mutex_ is free: a thread spinning on it takes it ahead of the
  // threads that sleep on it, unless it is off the CPU then.
  void spin_until_mutex_free() {
    const auto deadline = std::chrono::steady_clock::now() + kHookTimeout;
    while (!this->mutex_.try_lock()) {
      CHECK(std::chrono::steady_clock::now() < deadline);
    }
    this->mutex_.unlock();
  }

  bool triggers_suspended() {
    std::unique_lock<std::mutex> lock(this->mutex_);
    return this->trigger_suspensions_ > 0;
  }

 protected:
  void compute_thresholds() override {
    if (auto hook = std::exchange(on_compute_thresholds, nullptr)) {
      hook();
    }
    FeatureScoreBasedEvict<float>::compute_thresholds();
  }
};

// One shard with one row, scored 1.5, whose round parks at once, as nothing
// resumes it, and a decay of 0.5 queued after the round started, which
// apply_queued_decay applies in a round of its own once this one ends.
ScoreTable make_parked_round_table(ResumeHookedScoreEvict*& evict) {
  auto t = make_integer_bucket_table(/*keep_count=*/1000);
  const auto& c = *t.config;
  auto hooked = std::make_unique<ResumeHookedScoreEvict>(
      *t.kv_store,
      *t.sub_table_hash_cumsum,
      c.feature_score_counter_decay_rates_.value(),
      c.training_id_eviction_trigger_count_.value(),
      c.training_id_keep_count_.value(),
      c.ttls_in_mins_.value(),
      c.enable_eviction_for_feature_score_eviction_policy_.value(),
      c.threshold_calculation_bucket_stride_.value(),
      c.threshold_calculation_bucket_num_.value(),
      c.interval_for_insufficient_eviction_s_,
      c.interval_for_sufficient_eviction_s_,
      c.interval_for_feature_statistics_decay_s_,
      /*is_training=*/true,
      /*enable_ssd_writeback=*/false,
      TestMode::NORMAL);
  evict = hooked.get();
  t.score_evict = hooked.get();
  t.feature_evict = std::move(hooked);
  t.insert(0, 1.5);
  evict->set_external_decay(true);
  evict->trigger_evict();
  // Polled, as a wait would hang on a shard task that never parks.
  const auto deadline = std::chrono::steady_clock::now() + kHookTimeout;
  while (evict->num_parked() != 1) {
    CHECK(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  evict->decay_feature_scores(0.5);
  return t;
}

// Polled, as a wait would hang on a thread that never sets the flag.
void poll_until(const std::atomic<bool>& flag) {
  const auto deadline = std::chrono::steady_clock::now() + kHookTimeout;
  while (!flag) {
    CHECK(std::chrono::steady_clock::now() < deadline);
    std::this_thread::yield();
  }
}

struct DecayRace {
  bool returned;
  // The decay still queued once apply_queued_decay returned.
  double pending;
};

// Runs apply_queued_decay on the parked round while another thread runs act,
// a pause or a suspension, as soon as the decay's resume releases mutex_:
// mostly ahead of the shard task that the resume wakes, which then parks again
// without notifying, but on a busy host the shard task can win and end the
// round. Ends the round either way.
DecayRace race_apply_queued_decay(
    ResumeHookedScoreEvict& evict,
    const std::function<void()>& act) {
  std::atomic<bool> in_resume{false};
  std::atomic<bool> spinning{false};
  evict.on_compute_thresholds = [&] {
    in_resume = true;
    poll_until(spinning);
    // Lets the other thread reach mutex_ before the resume releases it.
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  };
  auto applied =
      std::async(std::launch::async, [&] { evict.apply_queued_decay(); });
  poll_until(in_resume);
  auto other = std::async(std::launch::async, [&] {
    spinning = true;
    evict.spin_until_mutex_free();
    act();
  });
  other.get();
  const bool returned =
      applied.wait_for(kHookTimeout) == std::future_status::ready;
  const double pending = evict.pending_feature_score_decay();
  // As the stream write's end, or a TBE's next resume, would.
  if (evict.triggers_suspended()) {
    evict.resume_triggers();
  }
  if (!returned) {
    evict.resume();
  }
  applied.get();
  evict.wait_until_eviction_done();
  return {returned, pending};
}

} // namespace

TEST(FeatureEvictTest, ApplyQueuedDecaySeesAPauseThatBeatsTheShardTask) {
  // As a TBE's get or write pauses the round: apply_queued_decay resumes it
  // again, then applies the decay.
  ResumeHookedScoreEvict* evict = nullptr;
  auto t = make_parked_round_table(evict);
  const auto race = race_apply_queued_decay(*evict, [&] { evict->pause(); });
  EXPECT_TRUE(race.returned);
  EXPECT_EQ(race.pending, 1.0);
  EXPECT_FLOAT_EQ(t.rows().at(0), 1.5 * 0.5);
}

TEST(FeatureEvictTest, ApplyQueuedDecaySeesASuspensionThatBeatsTheShardTask) {
  // As a checkpoint restore's stream write suspends the triggers:
  // apply_queued_decay returns early.
  ResumeHookedScoreEvict* evict = nullptr;
  auto t = make_parked_round_table(evict);
  const auto race =
      race_apply_queued_decay(*evict, [&] { evict->suspend_triggers(); });
  EXPECT_TRUE(race.returned);
  // Left queued, or taken by apply_queued_decay's own round, which the
  // suspension held, depending on which thread won and when: either way it
  // applies once.
  evict->apply_queued_decay();
  EXPECT_EQ(evict->pending_feature_score_decay(), 1.0);
  EXPECT_FLOAT_EQ(t.rows().at(0), 1.5 * 0.5);
}

TEST(FeatureEvictTest, ConcurrentWaitsEachWaitForTheRound) {
  // Outlives the table, whose shard task sets it.
  std::promise<void> paused;
  auto t = make_one_row_table();

  // The first wait resumes the round, whose shard task then pauses it, as
  // another thread would, so that the round ends only once the second wait
  // resumes it.
  t.score_evict->set_histogram_reset_hook_for_test([&] {
    t.score_evict->pause();
    paused.set_value();
  });
  t.score_evict->trigger_evict();
  const auto evicting_after_wait = [&] {
    t.score_evict->wait_until_eviction_done();
    return t.score_evict->is_evicting();
  };
  auto first = std::async(std::launch::async, evicting_after_wait);
  EXPECT_EQ(
      paused.get_future().wait_for(kHookTimeout), std::future_status::ready);
  auto second = std::async(std::launch::async, evicting_after_wait);
  const bool returned =
      first.wait_for(kHookTimeout) == std::future_status::ready &&
      second.wait_for(kHookTimeout) == std::future_status::ready;
  if (!returned) {
    // Lets the round, and with it the test, end.
    t.score_evict->resume();
  }
  EXPECT_TRUE(returned);
  EXPECT_FALSE(first.get());
  EXPECT_FALSE(second.get());
  t.score_evict->set_histogram_reset_hook_for_test(nullptr);
}

TEST(FeatureEvictTest, AWaitDoesNotWaitForTheNextRound) {
  auto t = make_one_row_table();

  // Another thread starts a round as soon as the last one ends, and nothing
  // resumes the new one: a wait that waited for it too would not return.
  t.score_evict->trigger_evict();
  std::atomic<bool> stop{false};
  auto trigger = keep_triggering(*t.score_evict, stop);
  auto waited = std::async(
      std::launch::async, [&] { t.score_evict->wait_until_eviction_done(); });
  const bool returned =
      waited.wait_for(kHookTimeout) == std::future_status::ready;
  stop = true;
  trigger.get();
  if (!returned) {
    // Lets the last round, and with it the wait, end.
    t.score_evict->resume();
  }
  waited.get();
  // Ends the round the other thread started last.
  t.score_evict->wait_until_eviction_done();
  EXPECT_TRUE(returned);
}

TEST(FeatureEvictTest, ApplyQueuedDecayDoesNotFinishTheNextRound) {
  // Once the decay-only round resumes, another thread starts a round as soon
  // as the last one ends, and nothing resumes the new one: an
  // apply_queued_decay that finished it too would evict rows. That thread
  // wins the race for the round's end only at times, hence the repeats.
  for (int run = 0; run < 100; ++run) {
    SCOPED_TRACE(run);
    // A round keeps 5 of the 10 rows.
    auto t = make_integer_bucket_table(/*keep_count=*/5);
    for (int64_t key = 0; key < 10; ++key) {
      t.insert(key, key + 0.5);
    }
    t.score_evict->set_external_decay(true);
    t.score_evict->decay_feature_scores(0.5);
    std::atomic<bool> resumed{false};
    t.score_evict->set_histogram_reset_hook_for_test([&] { resumed = true; });
    std::atomic<bool> stop{false};
    auto trigger = keep_triggering(*t.score_evict, stop, &resumed);
    auto applied = std::async(
        std::launch::async, [&] { t.score_evict->apply_queued_decay(); });
    const bool returned =
        applied.wait_for(kHookTimeout) == std::future_status::ready;
    const auto rows = t.rows();
    stop = true;
    trigger.get();
    if (!returned) {
      // Lets the last round, and with it apply_queued_decay, end.
      t.score_evict->resume();
    }
    applied.get();
    // Ends the round the other thread started last.
    t.score_evict->wait_until_eviction_done();
    t.score_evict->set_histogram_reset_hook_for_test(nullptr);
    ASSERT_TRUE(returned);
    // Every row stays, decayed by the decay-only round.
    ASSERT_EQ(rows.size(), 10);
    ASSERT_FLOAT_EQ(rows.at(3), 3.5 * 0.5);
  }
}

TEST(FeatureEvictTest, AShardTaskThatThrowsStillEndsItsRound) {
  const auto check = [](const auto& throw_from_the_task) {
    auto t = make_one_row_table();
    std::atomic<int> throws{0};
    t.score_evict->set_histogram_reset_hook_for_test([&] {
      throws++;
      throw_from_the_task();
    });
    t.score_evict->trigger_evict();
    t.score_evict->resume();
    // Polled, as a wait would hang on a round that never ends.
    const auto deadline = std::chrono::steady_clock::now() + kHookTimeout;
    while (t.score_evict->is_evicting() &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_FALSE(t.score_evict->is_evicting());
    EXPECT_EQ(throws.load(), 1);

    // The next round starts, resumes its shard task and ends.
    std::atomic<int> resumes{0};
    t.score_evict->set_histogram_reset_hook_for_test([&] { resumes++; });
    t.score_evict->trigger_evict();
    t.score_evict->wait_until_eviction_done();
    t.score_evict->set_histogram_reset_hook_for_test(nullptr);
    EXPECT_EQ(resumes.load(), 1);
  };
  {
    SCOPED_TRACE("a std::exception");
    check([] { throw std::runtime_error("shard task failure"); });
  }
  {
    SCOPED_TRACE("anything else");
    struct NotAStdException {};
    // A throw not derived from std::exception is the case under test.
    // NOLINTNEXTLINE(hicpp-exception-baseclass)
    check([] { throw NotAStdException{}; });
  }
}

TEST(FeatureEvictTest, InferenceEvictionOfAnOrphanedBlockKeepsItsKeysNewerRow) {
  // One shard, with a TTL of a minute.
  auto t = make_empty_score_table(
      {.keep_count = 1000,
       .num_shards = 1,
       .ttl_in_mins = 1,
       .is_training = false});
  float* orphan = nullptr;
  {
    auto wlock = t.kv_store->by(0).wlock();
    // Past its TTL and out of the map, as a throw in an inference round's 3rd
    // step leaves a victim; its key has a newer row since.
    orphan = t.insert_locked(*wlock, 7, 0.5f);
    FixedBlockPool::set_timestamp(
        orphan, FixedBlockPool::current_timestamp() - 120);
    wlock->erase(7);
    t.insert_locked(*wlock, 7, 2.5f);
  }

  // The next round frees the orphaned block and keeps the newer row.
  EXPECT_EQ(evict_one_round(t), (std::map<int64_t, float>{{7, 2.5f}}));
  EXPECT_FALSE(FixedBlockPool::get_used(orphan));
}

TEST(FeatureEvictTest, ScoreUpdatesDuringARoundLeaveNoBucketBelowZero) {
  folly::test::EnvVarSaver env_saver;
  unsetenv("KVZCH_FS_INCREMENTAL_HISTOGRAM");
  auto t = make_integer_bucket_table(/*keep_count=*/90);
  std::vector<float*> blocks;
  blocks.reserve(100);
  for (int64_t key = 0; key < 100; ++key) {
    blocks.push_back(t.insert(key, key + 0.5));
  }

  // The first round's thresholds evict keys 0-9. Once it has reset the
  // histogram and before its scan, the hook's metadata write moves blocks ahead
  // of the cursor out of buckets that count nothing yet.
  t.score_evict->set_histogram_reset_hook_for_test([&] {
    auto wlock = t.kv_store->by(0).wlock();
    for (int64_t key = 10; key < 20; ++key) {
      t.score_evict->update_feature_score_statistics(blocks[key], 500, 0);
    }
  });
  t.score_evict->trigger_evict();
  t.score_evict->wait_until_eviction_done();
  t.score_evict->set_histogram_reset_hook_for_test(nullptr);
  ASSERT_EQ(t.rows().size(), 90);
  for (int64_t key = 100; key < 120; ++key) {
    t.insert(key, key + 900.5);
  }

  // 110 blocks, keep 90: the 20 lowest scores, keys 20-39, go. Buckets 10-19
  // wrapped below zero would move the boundary past keys 40-49.
  const auto rows = evict_one_round(t);
  ASSERT_EQ(rows.size(), 90);
  EXPECT_EQ(rows.begin()->first, 10);
  EXPECT_FALSE(rows.contains(39));
  EXPECT_TRUE(rows.contains(40));
}

TEST(FeatureEvictTest, HistogramResetWaitsForTheShardLock) {
  folly::test::EnvVarSaver env_saver;
  unsetenv("KVZCH_FS_INCREMENTAL_HISTOGRAM");
  // Outlives the table, whose shard task sets it.
  std::promise<void> reset;
  auto reset_done = reset.get_future();
  auto t = make_one_row_table();
  t.score_evict->set_histogram_reset_hook_for_test([&] { reset.set_value(); });
  t.score_evict->trigger_evict();

  // The round's reset, and with it the hook, waits while the shard lock is
  // held, here on another thread: resume() takes mutex_, which trigger_evict
  // holds while it takes the shard locks.
  std::promise<void> locked;
  std::promise<void> release;
  auto holder = std::async(std::launch::async, [&] {
    auto wlock = t.kv_store->by(0).wlock();
    locked.set_value();
    release.get_future().wait();
  });
  locked.get_future().wait();
  t.score_evict->resume();
  EXPECT_EQ(
      reset_done.wait_for(std::chrono::milliseconds(200)),
      std::future_status::timeout);
  release.set_value();
  holder.get();
  EXPECT_EQ(reset_done.wait_for(kHookTimeout), std::future_status::ready);
  t.score_evict->wait_until_eviction_done();
  t.score_evict->set_histogram_reset_hook_for_test(nullptr);
}

TEST(FeatureEvictTest, IncrementalHistogramCountsItsDrift) {
  folly::test::EnvVarSaver env_saver;
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  auto t = make_integer_bucket_table(/*keep_count=*/1000);
  auto wlock = t.kv_store->by(0).wlock();
  auto* block = t.insert_locked(*wlock, 7, 0.5);
  EXPECT_EQ(t.score_evict->histogram_drift(), 0);

  // A score that changed from 3.5 without the histogram counting it there.
  FixedBlockPool::set_feature_score_rate(block, 5.5f);
  t.score_evict->update_feature_score_bucket(block, /*old_ratio=*/3.5, 0);
  EXPECT_EQ(t.score_evict->histogram_drift(), 1);
}

TEST(FeatureEvictTest, InsertsDuringRoundsCountOnceIncrementally) {
  folly::test::EnvVarSaver env_saver;
  unsetenv("KVZCH_FS_INCREMENTAL_HISTOGRAM");
  EXPECT_FALSE(make_integer_bucket_table(/*keep_count=*/90)
                   .score_evict->counts_inserts_during_rounds());
  // A table with a TTL, which uses no histogram.
  EXPECT_TRUE(make_empty_score_table(
                  {.keep_count = 90, .num_shards = 1, .ttl_in_mins = 1})
                  .score_evict->counts_inserts_during_rounds());
  // Outside training, where no scan rebuilds the histogram.
  EXPECT_TRUE(make_empty_score_table(
                  {.keep_count = 90, .num_shards = 1, .is_training = false})
                  .score_evict->counts_inserts_during_rounds());
  setenv("KVZCH_FS_INCREMENTAL_HISTOGRAM", "1", /*overwrite=*/1);
  EXPECT_TRUE(make_integer_bucket_table(/*keep_count=*/90)
                  .score_evict->counts_inserts_during_rounds());
}

} // namespace kv_mem
