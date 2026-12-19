/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <ATen/ATen.h>
#include <fmt/chrono.h>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <folly/ExceptionString.h>
#include <folly/ScopeGuard.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/futures/Future.h>
#include <gtest/gtest_prod.h>
#include <cassert>

#include "SynchronizedShardedMap.h"

namespace kv_mem {

// Callback for writing evicted dirty blocks to SSD.
// Parameters: vector of (key, serialized_block_data) pairs.
using EvictionWritebackCallback =
    std::function<void(std::vector<std::pair<int64_t, std::string>>)>;

enum class EvictTriggerMode {
  DISABLED, // Do not use feature evict
  ITERATION, // Trigger based on iteration steps
  MEM_UTIL, // Trigger based on memory usage
  MANUAL, // Manually triggered by upstream
  ID_COUNT, // Trigger based on id count
  FREE_MEM, // Trigger based on free memory
};
inline std::string to_string(EvictTriggerMode mode) {
  switch (mode) {
    case EvictTriggerMode::DISABLED:
      return "DISABLED";
    case EvictTriggerMode::ITERATION:
      return "ITERATION";
    case EvictTriggerMode::MEM_UTIL:
      return "MEM_UTIL";
    case EvictTriggerMode::MANUAL:
      return "MANUAL";
    case EvictTriggerMode::ID_COUNT:
      return "ID_COUNT";
    case EvictTriggerMode::FREE_MEM:
      return "FREE_MEM";
  }
  return "UNKNOWN";
}

enum class EvictTriggerStrategy {
  BY_TIMESTAMP,
  BY_COUNTER,
  BY_TIMESTAMP_AND_COUNTER,
  BY_L2WEIGHT,
  BY_TIMESTAMP_THRESHOLD,
  BY_FEATURE_SCORE
};

inline std::string to_string(EvictTriggerStrategy strategy) {
  switch (strategy) {
    case EvictTriggerStrategy::BY_TIMESTAMP:
      return "BY_TIMESTAMP";
    case EvictTriggerStrategy::BY_COUNTER:
      return "BY_COUNTER";
    case EvictTriggerStrategy::BY_TIMESTAMP_AND_COUNTER:
      return "BY_TIMESTAMP_AND_COUNTER";
    case EvictTriggerStrategy::BY_L2WEIGHT:
      return "BY_L2WEIGHT";
    case EvictTriggerStrategy::BY_TIMESTAMP_THRESHOLD:
      return "BY_TIMESTAMP_THRESHOLD";
    case EvictTriggerStrategy::BY_FEATURE_SCORE:
      return "BY_FEATURE_SCORE";
  }
  return "UNKNOWN";
}

// for UT different corner cases
enum class TestMode {
  DISABLED, // no test mode
  NORMAL, // normal test
  PAUSE_ON_LAST_ITERATION, // pause called on last iteration
};

inline std::string to_string(TestMode mode) {
  switch (mode) {
    case TestMode::DISABLED:
      return "DISABLED";
    case TestMode::NORMAL:
      return "NORMAL";
    case TestMode::PAUSE_ON_LAST_ITERATION:
      return "PAUSE_ON_LAST_ITERATION";
  }
  return "UNKNOWN";
}

struct FeatureEvictConfig : public torch::jit::CustomClassHolder {
  explicit FeatureEvictConfig(
      int64_t trigger_mode,
      int64_t trigger_strategy,
      std::optional<int64_t> trigger_step_interval,
      std::optional<int64_t> mem_util_threshold_in_GB,
      std::optional<std::vector<int64_t>> ttls_in_mins,
      std::optional<std::vector<int64_t>> counter_thresholds,
      std::optional<std::vector<double>> counter_decay_rates,
      std::optional<std::vector<double>> feature_score_counter_decay_rates,
      std::optional<std::vector<int64_t>> training_id_eviction_trigger_count,
      std::optional<std::vector<int64_t>> training_id_keep_count,
      std::optional<std::vector<int8_t>>
          enable_eviction_for_feature_score_eviction_policy, // 0: no eviction,
                                                             // 1: evict
      std::optional<std::vector<double>> l2_weight_thresholds,
      std::optional<std::vector<int64_t>> embedding_dims,
      std::optional<double> threshold_calculation_bucket_stride = 0.2,
      std::optional<int64_t> threshold_calculation_bucket_num = 1000000, // 1M
      int64_t interval_for_insufficient_eviction_s = 600, // 10 min
      int64_t interval_for_sufficient_eviction_s = 60, // 1 min
      int64_t interval_for_feature_statistics_decay_s = 24 * 3600, // 1 day
      bool enable_ssd_writeback = false,
      std::optional<int64_t> free_mem_threshold_gb = std::nullopt)
      : trigger_mode_(static_cast<EvictTriggerMode>(trigger_mode)),
        trigger_strategy_(static_cast<EvictTriggerStrategy>(trigger_strategy)),
        trigger_step_interval_(trigger_step_interval),
        mem_util_threshold_in_GB_(mem_util_threshold_in_GB),
        ttls_in_mins_(ttls_in_mins),
        counter_thresholds_(counter_thresholds),
        counter_decay_rates_(counter_decay_rates),
        feature_score_counter_decay_rates_(
            std::move(feature_score_counter_decay_rates)),
        training_id_eviction_trigger_count_(
            std::move(training_id_eviction_trigger_count)),
        training_id_keep_count_(std::move(training_id_keep_count)),
        enable_eviction_for_feature_score_eviction_policy_(
            std::move(enable_eviction_for_feature_score_eviction_policy)),
        l2_weight_thresholds_(l2_weight_thresholds),
        embedding_dims_(embedding_dims),
        threshold_calculation_bucket_stride_(
            threshold_calculation_bucket_stride),
        threshold_calculation_bucket_num_(threshold_calculation_bucket_num),
        interval_for_insufficient_eviction_s_(
            interval_for_insufficient_eviction_s),
        interval_for_sufficient_eviction_s_(interval_for_sufficient_eviction_s),
        interval_for_feature_statistics_decay_s_(
            interval_for_feature_statistics_decay_s),
        enable_ssd_writeback_(enable_ssd_writeback),
        free_mem_threshold_gb_(free_mem_threshold_gb) {
    // verification
    if (trigger_mode_ == EvictTriggerMode::DISABLED) {
      LOG(INFO) << "eviction config, trigger mode is disabled";
      return;
    }
    std::string eviction_trigger_stats_log = "";
    switch (trigger_mode_) {
      case EvictTriggerMode::ITERATION: {
        CHECK(
            trigger_step_interval_.has_value() &&
            trigger_step_interval_.value() > 0);
        eviction_trigger_stats_log = ", trigger_step_interval: " +
            std::to_string(trigger_step_interval_.value());
        break;
      }
      case EvictTriggerMode::MEM_UTIL: {
        CHECK(
            mem_util_threshold_in_GB_.has_value() &&
            mem_util_threshold_in_GB_.value() > 0);
        eviction_trigger_stats_log = ", mem_util_threshold_in_GB: " +
            std::to_string(mem_util_threshold_in_GB_.value());
        break;
      }
      case EvictTriggerMode::MANUAL: {
        break;
      }
      case EvictTriggerMode::ID_COUNT: {
        CHECK(
            training_id_eviction_trigger_count_.has_value() &&
            !training_id_eviction_trigger_count_.value().empty());
        CHECK(enable_eviction_for_feature_score_eviction_policy_.has_value());
        const auto& enable_eviction_vec =
            enable_eviction_for_feature_score_eviction_policy_.value();
        const auto& vec = training_id_eviction_trigger_count_.value();
        // Under BY_FEATURE_SCORE a TTL table sheds rows only once they pass
        // their TTL, so no trim can bring it back under a count; counting it
        // would hold the trigger on for the rest of the job. Other strategies
        // have no per-table row counts, so they -- and TBEs made only of TTL
        // tables -- keep the summed rule.
        if (trigger_strategy_ == EvictTriggerStrategy::BY_FEATURE_SCORE &&
            ttls_in_mins_.has_value() &&
            ttls_in_mins_.value().size() == vec.size()) {
          for (size_t i = 0; i < vec.size(); ++i) {
            if (ttls_in_mins_.value()[i] == 0) {
              id_count_bound_tables_.push_back(i);
            }
          }
          if (id_count_bound_tables_.empty()) {
            LOG(WARNING)
                << "ID_COUNT trigger mode on a TBE whose tables all have a "
                   "TTL: the summed trigger count is compared against every "
                   "row, and TTL tables can keep it exceeded. Consider the "
                   "FREE_MEM trigger mode.";
          }
        }
        const bool per_table = !id_count_bound_tables_.empty();
        eviction_trigger_stats_log = ", training_id_eviction_trigger_count: [";
        total_id_eviction_trigger_count_ = 0;
        for (size_t i = 0; i < vec.size(); ++i) {
          eviction_trigger_stats_log += std::to_string(vec[i]);
          if (i + 1 < vec.size()) {
            eviction_trigger_stats_log += ", ";
          }
          if (per_table && ttls_in_mins_.value()[i] > 0) {
            continue;
          }
          if (enable_eviction_vec[i] == 0) {
            throw std::runtime_error(
                "ID_COUNT trigger mode doesn't not support enable_eviction=False, please use FREE_MEM trigger mode instead");
          }
          if (vec[i] <= 0) {
            throw std::runtime_error(
                "Invalid training_id_eviction_trigger_count, must be positive if ID_COUNT trigger mode is used");
          }
          total_id_eviction_trigger_count_ =
              total_id_eviction_trigger_count_.value() + vec[i];
        }
        eviction_trigger_stats_log += "]";
        break;
      }
      case EvictTriggerMode::FREE_MEM: {
        eviction_trigger_stats_log = ", free_mem_threshold_gb: " +
            (free_mem_threshold_gb_.has_value()
                 ? std::to_string(free_mem_threshold_gb_.value())
                 : std::string("unset"));
        break;
      }
      default:
        throw std::runtime_error("Unknown evict trigger mode");
    }

    switch (trigger_strategy_) {
      case EvictTriggerStrategy::BY_COUNTER: {
        CHECK(counter_thresholds_.has_value());
        CHECK(counter_decay_rates_.has_value());
        LOG(INFO) << "eviction config, trigger mode:"
                  << to_string(trigger_mode_) << eviction_trigger_stats_log
                  << ", strategy: " << to_string(trigger_strategy_)
                  << ", counter_thresholds: " << counter_thresholds_.value()
                  << ", counter_decay_rates: " << counter_decay_rates_.value()
                  << ", enable_ssd_writeback: " << enable_ssd_writeback_;
        return;
      }

      case EvictTriggerStrategy::BY_FEATURE_SCORE: {
        CHECK(feature_score_counter_decay_rates_.has_value());
        CHECK(training_id_keep_count_.has_value());
        CHECK(threshold_calculation_bucket_stride_.has_value());
        CHECK(threshold_calculation_bucket_num_.has_value());
        CHECK(ttls_in_mins_.has_value());
        CHECK(enable_eviction_for_feature_score_eviction_policy_.has_value());
        LOG(INFO) << "eviction config, trigger mode:"
                  << to_string(trigger_mode_) << eviction_trigger_stats_log
                  << ", strategy: " << to_string(trigger_strategy_)
                  << ", training_id_keep_count:"
                  << training_id_keep_count_.value()
                  << ", ttls_in_mins: " << ttls_in_mins_.value()
                  << ", threshold_calculation_bucket_stride: "
                  << threshold_calculation_bucket_stride_.value()
                  << ", threshold_calculation_bucket_num: "
                  << threshold_calculation_bucket_num_.value()
                  << ", feature_score_counter_decay_rates: "
                  << feature_score_counter_decay_rates_.value()
                  << ", enable_eviction_for_feature_score_eviction_policy: "
                  << enable_eviction_for_feature_score_eviction_policy_.value()
                  << ", enable_ssd_writeback: " << enable_ssd_writeback_;
        return;
      }

      case EvictTriggerStrategy::BY_TIMESTAMP: {
        CHECK(ttls_in_mins_.has_value());
        LOG(INFO) << "eviction config, trigger mode:"
                  << to_string(trigger_mode_) << eviction_trigger_stats_log
                  << ", strategy: " << to_string(trigger_strategy_)
                  << ", ttls_in_mins: " << ttls_in_mins_.value()
                  << ", enable_ssd_writeback: " << enable_ssd_writeback_
                  << ", training_id_keep_count: "
                  << training_id_keep_count_.value_or(std::vector<int64_t>{});
        return;
      }

      case EvictTriggerStrategy::BY_TIMESTAMP_AND_COUNTER: {
        CHECK(counter_thresholds_.has_value());
        CHECK(counter_decay_rates_.has_value());
        CHECK(ttls_in_mins_.has_value());
        LOG(INFO) << "eviction config, trigger mode:"
                  << to_string(trigger_mode_) << eviction_trigger_stats_log
                  << ", strategy: " << to_string(trigger_strategy_)
                  << ", counter_thresholds: " << counter_thresholds_.value()
                  << ", counter_decay_rates: " << counter_decay_rates_.value()
                  << ", ttls_in_mins: " << ttls_in_mins_.value()
                  << ", enable_ssd_writeback: " << enable_ssd_writeback_;
        return;
      }

      case EvictTriggerStrategy::BY_L2WEIGHT: {
        CHECK(l2_weight_thresholds_.has_value());
        CHECK(embedding_dims_.has_value());
        LOG(INFO) << "eviction config, trigger mode:"
                  << to_string(trigger_mode_) << eviction_trigger_stats_log
                  << ", strategy: " << to_string(trigger_strategy_)
                  << ", l2_weight_thresholds: " << l2_weight_thresholds_.value()
                  << ", embedding_dims: " << embedding_dims_.value()
                  << ", enable_ssd_writeback: " << enable_ssd_writeback_;
        return;
      }

      case EvictTriggerStrategy::BY_TIMESTAMP_THRESHOLD: {
        LOG(INFO) << "eviction config, trigger mode:"
                  << to_string(trigger_mode_) << eviction_trigger_stats_log
                  << ", strategy: " << to_string(trigger_strategy_)
                  << ", enable_ssd_writeback: " << enable_ssd_writeback_;
        break;
      }

      default:
        throw std::runtime_error("Unknown evict trigger strategy");
    }
  }
  EvictTriggerMode trigger_mode_;
  EvictTriggerStrategy trigger_strategy_;
  std::optional<int64_t> trigger_step_interval_;
  std::optional<int64_t> mem_util_threshold_in_GB_;
  std::optional<std::vector<int64_t>> ttls_in_mins_;
  std::optional<std::vector<int64_t>> counter_thresholds_;
  std::optional<std::vector<double>> counter_decay_rates_;
  std::optional<std::vector<double>> feature_score_counter_decay_rates_;
  std::optional<std::vector<int64_t>> training_id_eviction_trigger_count_;
  std::optional<std::vector<int64_t>> training_id_keep_count_;
  std::optional<std::vector<int8_t>>
      enable_eviction_for_feature_score_eviction_policy_;
  // ID_COUNT only: the tables the trigger compares against their own
  // training_id_eviction_trigger_count_ (empty under the summed rule), and the
  // sum of the compared counts for backends that only report a total.
  std::vector<size_t> id_count_bound_tables_;
  std::optional<int64_t> total_id_eviction_trigger_count_;
  std::optional<std::vector<double>> l2_weight_thresholds_;
  std::optional<std::vector<int64_t>> embedding_dims_;
  std::optional<double> threshold_calculation_bucket_stride_;
  std::optional<int64_t> threshold_calculation_bucket_num_;
  int64_t interval_for_insufficient_eviction_s_;
  int64_t interval_for_sufficient_eviction_s_;
  int64_t interval_for_feature_statistics_decay_s_;
  bool enable_ssd_writeback_;
  std::optional<int64_t> free_mem_threshold_gb_;
};

struct EvictTriggerInputs {
  int64_t iter{0};
  int64_t used_mem_bytes{0};
  int64_t num_rows{0};
  // ID_COUNT: rows per table, indexed like training_id_eviction_trigger_count_.
  // Empty when the backend cannot attribute rows to tables, in which case
  // num_rows is compared against the summed trigger count.
  std::vector<int64_t> rows_per_table;
  int64_t free_mem_bytes{0};
};

// MANUAL and DISABLED never self-trigger. Their callers decide explicitly
// whether to start a round.
inline bool should_trigger(
    const FeatureEvictConfig& config,
    const EvictTriggerInputs& inputs) {
  constexpr int64_t kBytesPerGB = 1024 * 1024 * 1024;
  // The FeatureEvictConfig constructor CHECKs that ITERATION, MEM_UTIL and
  // ID_COUNT have the field they read here, so their .value() calls are safe.
  switch (config.trigger_mode_) {
    case EvictTriggerMode::ITERATION:
      return config.trigger_step_interval_.value() > 0 &&
          inputs.iter % config.trigger_step_interval_.value() == 0;
    case EvictTriggerMode::MEM_UTIL:
      return inputs.used_mem_bytes >
          config.mem_util_threshold_in_GB_.value() * kBytesPerGB;
    case EvictTriggerMode::ID_COUNT: {
      if (config.id_count_bound_tables_.empty() ||
          inputs.rows_per_table.empty()) {
        return inputs.num_rows >
            config.total_id_eviction_trigger_count_.value();
      }
      const auto& trigger = config.training_id_eviction_trigger_count_.value();
      CHECK_EQ(inputs.rows_per_table.size(), trigger.size());
      return std::ranges::any_of(config.id_count_bound_tables_, [&](size_t i) {
        return inputs.rows_per_table[i] > trigger[i];
      });
    }
    case EvictTriggerMode::FREE_MEM:
      // Constructors that predate free_mem_threshold_gb leave it unset; that
      // is no demand, not an error.
      return config.free_mem_threshold_gb_.has_value() &&
          inputs.free_mem_bytes <
          config.free_mem_threshold_gb_.value() * kBytesPerGB;
    case EvictTriggerMode::MANUAL:
    case EvictTriggerMode::DISABLED:
      return false;
  }
  return false;
}

struct FeatureEvictMetrics {
  explicit FeatureEvictMetrics(int table_num) {
    evicted_counts.resize(table_num, 0);
    processed_counts.resize(table_num, 0);
    eviction_threshold_with_dry_run.resize(table_num, 0.0);
    exec_duration_ms = 0;
    full_duration_ms = 0;
  }

  void reset() {
    std::ranges::fill(evicted_counts, 0);
    std::ranges::fill(processed_counts, 0);
    std::ranges::fill(eviction_threshold_with_dry_run, 0.0);
    exec_duration_ms = 0;
    full_duration_ms = 0;
    start_time_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch())
            .count();
  }

  void update_duration(int num_shards) {
    full_duration_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch())
            .count() -
        start_time_ms;
    // The exec_duration of all shards will be accumulated during the
    // statistics So finally, the number of shards needs to be divided
    exec_duration_ms /= num_shards;
  }

  std::vector<int64_t> evicted_counts;
  std::vector<int64_t> processed_counts;
  std::vector<float> eviction_threshold_with_dry_run;
  int64_t exec_duration_ms;
  int64_t full_duration_ms;
  int64_t start_time_ms;
};

struct FeatureEvictMetricTensors {
  // Constructor that initializes all members
  explicit FeatureEvictMetricTensors(int64_t table_num)
      : evicted_counts(at::zeros({table_num}, at::kLong)),
        processed_counts(at::zeros({table_num}, at::kLong)),
        eviction_threshold_with_dry_run(at::zeros({table_num}, at::kFloat)),
        exec_duration_ms(at::scalar_tensor(0, at::kLong)),
        full_duration_ms(at::scalar_tensor(0, at::kLong)) {}

  // Constructor to initialize from existing tensors
  FeatureEvictMetricTensors(
      at::Tensor evicted,
      at::Tensor processed,
      at::Tensor eviction_threshold_with_dry_run,
      at::Tensor exec_duration,
      at::Tensor full_duration)
      : evicted_counts(std::move(evicted)),
        processed_counts(std::move(processed)),
        eviction_threshold_with_dry_run(
            std::move(eviction_threshold_with_dry_run)),
        exec_duration_ms(std::move(exec_duration)),
        full_duration_ms(std::move(full_duration)) {}

  [[nodiscard]] FeatureEvictMetricTensors clone() const {
    return FeatureEvictMetricTensors{
        evicted_counts.clone(),
        processed_counts.clone(),
        eviction_threshold_with_dry_run.clone(),
        exec_duration_ms.clone(),
        full_duration_ms.clone()};
  }

  // evicted feature count
  at::Tensor evicted_counts;
  // feature count before evict
  at::Tensor processed_counts;
  // feature evict threshold with dry run
  at::Tensor eviction_threshold_with_dry_run;
  // feature evict exec duration
  at::Tensor exec_duration_ms;
  // feature evict full duration(from trigger to finish)
  at::Tensor full_duration_ms;
};

enum class EvictState { Idle, Evict_Ongoing };

inline std::string to_string(EvictState state) {
  switch (state) {
    case EvictState::Idle:
      return "Idle";
    case EvictState::Evict_Ongoing:
      return "Evict_Ongoing";
    default:
      return "Unknown";
  }
}

template <typename weight_type>
class FeatureEvict {
 public:
  FeatureEvict(
      SynchronizedShardedMap<int64_t, weight_type*>& kv_store,
      const std::vector<int64_t>& sub_table_hash_cumsum,
      int64_t interval_for_insufficient_eviction_s,
      int64_t interval_for_sufficient_eviction_s,
      int64_t interval_for_feature_statistics_decay_s,
      bool is_training = true,
      bool enable_ssd_writeback = false,
      TestMode test_mode = TestMode::DISABLED)
      : kv_store_(kv_store),
        evict_state_(EvictState::Idle),
        evict_interrupt_(false),
        shutdown_(false),
        num_shards_(kv_store.getNumShards()),
        sub_table_hash_cumsum_(sub_table_hash_cumsum),
        metrics_(sub_table_hash_cumsum_.size()),
        metric_tensors_(sub_table_hash_cumsum_.size()),
        interval_for_insufficient_eviction_s_(
            interval_for_insufficient_eviction_s),
        interval_for_sufficient_eviction_s_(interval_for_sufficient_eviction_s),
        interval_for_feature_statistics_decay_s_(
            interval_for_feature_statistics_decay_s),
        is_training_(is_training),
        test_mode_(test_mode),
        enable_ssd_writeback_(enable_ssd_writeback) {
    executor_ = std::make_unique<folly::CPUThreadPoolExecutor>(num_shards_);

    init_shard_status();

    // UT specific construction
    reset_ut_specific();
  }

  virtual ~FeatureEvict() {
    std::unique_lock<std::mutex> lock(mutex_);
    // set shutdown flag before setting evict_interrupt to guarantee when
    // evict_interrupt check happens shutdown flag is set already
    shutdown_.store(true);
    evict_interrupt_.store(true);
    evict_cv_.notify_all();
    // Joins the last round's shard tasks with mutex_ released, which they take
    // to finish.
    auto futures = std::exchange(futures_, {});
    lock.unlock();
    folly::collectAll(futures).wait();
  };

  void reset_ut_specific() {
    if (last_iter_shards_.empty()) {
      last_iter_shards_.reserve(num_shards_);
      for (int i = 0; i < num_shards_; ++i) {
        last_iter_shards_.emplace_back(
            std::make_unique<std::atomic<bool>>(false));
      }
    } else {
      for (int i = 0; i < num_shards_; ++i) {
        last_iter_shards_[i]->store(false);
      }
    }
    should_call_.store(false);
  }

  // Trigger asynchronous eviction.
  // If there is an ongoing task, return directly to prevent multiple
  // triggers. If there is no ongoing task, initialize the task state.
  // `force` skips only the local interval gate, for a caller that has already
  // decided across ranks to start a round; an ongoing task still returns.
  void trigger_evict(bool force = false) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!force && !reach_interval_to_trigger_new_round()) {
      return;
    }
    try_start_round(/*decay_only=*/false);
  }

  // Get feature eviction metric.
  FeatureEvictMetricTensors get_feature_evict_metric() {
    std::unique_lock<std::mutex> lock(metric_mtx_);
    return metric_tensors_.clone();
  }

  // resume task execution
  void resume() {
    std::unique_lock<std::mutex> lock(mutex_);
    resume_locked();
  }

  // Pause the eviction process. Returns true if there is an ongoing task,
  // false otherwise. During the pause phase, check whether the eviction is
  // complete.
  bool pause() {
    // std::unique_lock<std::mutex> lock(mutex_);
    std::unique_lock<std::mutex> lock(mutex_);
    auto evict_state = evict_state_.load();
    if (evict_state == EvictState::Idle)
      return false;
    if (trigger_suspensions_ > 0) {
      resume_after_suspensions_ = false;
    }
    // finish_round_locked waits for a pause to park every shard task; shard
    // tasks that a resume woke but the pause beat to mutex_ park again without
    // notifying. A pause of a paused round changes nothing a waiter checks.
    if (!evict_interrupt_.exchange(true)) {
      evict_cv_.notify_all();
    }
    return true;
  }

  void suspend_triggers() {
    std::unique_lock<std::mutex> lock(mutex_);
    ++trigger_suspensions_;
    // finish_round_locked returns once triggers are suspended.
    evict_cv_.notify_all();
    bool interrupted_eviction = false;
    try {
      if (evict_state_.load() == EvictState::Idle) {
        return;
      }
      if (!evict_interrupt_.exchange(true)) {
        resume_after_suspensions_ = true;
        interrupted_eviction = true;
      }
      evict_cv_.wait(lock, [this] {
        return num_waiting_evicts_.load() + finished_evictions_.load() ==
            num_shards_;
      });
    } catch (...) {
      --trigger_suspensions_;
      if (interrupted_eviction) {
        resume_after_suspensions_ = false;
        evict_interrupt_.store(false);
        evict_cv_.notify_all();
      }
      throw;
    }
  }

  void resume_triggers() {
    std::unique_lock<std::mutex> lock(mutex_);
    CHECK_GT(trigger_suspensions_, 0);
    --trigger_suspensions_;
    if (trigger_suspensions_ == 0 && resume_after_suspensions_) {
      resume_after_suspensions_ = false;
      if (thresholds_need_computation_.exchange(false)) {
        compute_thresholds();
      }
      evict_interrupt_.store(false);
      evict_cv_.notify_all();
    }
  }

  // Check whether a round of eviction is ongoing.
  // True, even if eviction is paused
  bool is_evicting() {
    std::unique_lock<std::mutex> lock(mutex_);
    return evict_state_.load() != EvictState::Idle;
  }

  // Whether the last finished round evicted more than 100 rows. False before
  // the first round.
  bool last_eviction_sufficient() {
    std::unique_lock<std::mutex> lock(mutex_);
    return is_last_eviction_sufficient_.load();
  }

  // Rows per table for strategies that track them, indexed like
  // sub_table_hash_cumsum_; empty otherwise. Callers must not be evicting: a
  // round resets and rebuilds the counts.
  virtual std::vector<int64_t> count_bound_rows_per_table() {
    return {};
  }

  // Resumes the ongoing round, if any (with triggers suspended, once they
  // resume), and waits until it ends. Every concurrent caller waits for it,
  // and none for a round started after its call.
  void wait_until_eviction_done() {
    std::unique_lock<std::mutex> lock(mutex_);
    resume_locked();
    const uint64_t round = rounds_started_;
    evict_cv_.wait(lock, [this, round] { return round_ended_since(round); });
  }

  virtual void update_feature_statistics(weight_type* block) = 0;

  // Set the writeback callback for eviction-to-SSD writeback.
  // Must be public so the composite backend (DramSsdKVEmbeddingCache)
  // can wire this callback.
  // Precondition: must be called once during setup, before any eviction
  // is triggered. `writeback_callback_` is read without synchronization
  // from worker threads in the eviction loops, so concurrent mutation
  // would be a data race (`std::function` is not safe for concurrent
  // read/write).
  void set_writeback_callback(kv_mem::EvictionWritebackCallback cb) {
    CHECK(!is_evicting())
        << "set_writeback_callback must be called before any eviction is triggered";
    writeback_callback_ = std::move(cb);
  }

  // Set whether SSD writeback is enabled for evicted dirty blocks.
  // When false, eviction simply deletes blocks without invoking callback,
  // even if callback is set. When true, dirty evicted blocks are serialized
  // and passed to writeback_callback_.
  // Must be called before any eviction is triggered.
  void set_enable_ssd_writeback(bool enable) {
    CHECK(!is_evicting())
        << "set_enable_ssd_writeback must be called before any eviction is triggered";
    enable_ssd_writeback_.store(enable);
  }

  bool get_enable_ssd_writeback() const {
    return enable_ssd_writeback_.load();
  }

  /// Rows the cache holds outside kv_store (the exclusive HBM tier): counted
  /// toward training_id_keep_count, so the keep floor bounds all of a rank's
  /// rows. They are not evicted here.
  void set_untracked_rows_counter(std::function<int64_t()> counter) {
    untracked_rows_counter_ = std::move(counter);
  }

  /// Tests: runs on each shard task of a round once it first resumes, after
  /// its reset_shard_histogram (a no-op with the incremental histogram) and
  /// before its scan takes the shard lock. Set with no round ongoing.
  void set_histogram_reset_hook_for_test(std::function<void()> hook) {
    histogram_reset_hook_ = std::move(hook);
  }

 protected:
  int64_t untracked_rows() const {
    return untracked_rows_counter_ ? untracked_rows_counter_() : 0;
  }

  std::function<int64_t()> untracked_rows_counter_;
  std::function<void()> histogram_reset_hook_;

  void sanity_check_before_new_round() {
    CHECK_EQ(num_waiting_evicts_.load(), 0)
        << "found " << num_waiting_evicts_.load()
        << " waiting evicts before triggering new round of evict, this should be 0";
    auto finished_evicts = finished_evictions_.load();
    CHECK(finished_evicts == 0 || finished_evicts == num_shards_)
        << "found " << finished_evicts
        << " finished evicts before triggering new round of evict, "
        << "this should be either 0 or num shards:" << num_shards_;
    CHECK(futures_.empty() || std::cmp_equal(futures_.size(), num_shards_))
        << "found " << futures_.size()
        << " futures before triggering new round of evict, "
        << "this should be either 0 or num shards:" << num_shards_;
  }
  void init_shard_status() {
    block_cursors_.resize(num_shards_);
    block_nums_snapshot_.resize(num_shards_);
    for (int i = 0; i < num_shards_; ++i) {
      block_cursors_[i] = 0;
      block_nums_snapshot_[i] = 0;
    }
  }

  // Initialize shard state.
  void prepare_evict() {
    for (int shard_id = 0; shard_id < num_shards_; ++shard_id) {
      auto rlmap = kv_store_.by(shard_id).rlock();
      auto* mempool = kv_store_.pool_by(shard_id);
      block_nums_snapshot_[shard_id] =
          mempool->get_chunks().size() * mempool->get_blocks_per_chunk();
      block_cursors_[shard_id] = 0;
    }
    metrics_.reset();
    futures_.clear();
    finished_evictions_.store(0);
    thresholds_need_computation_.store(true);
    // make sure we don't start right away, wait until resume() is called
    evict_interrupt_.store(true);
  }

  // submitting eviction job to the executor
  void submit_shard_task(int shard_id) {
    futures_.emplace_back(
        folly::via(executor_.get()).thenValue([this, shard_id](auto&&) {
          // A shard that throws still finishes, so that its round ends rather
          // than hang every wait for it. Without the incremental histogram,
          // the shard's histogram then misses the blocks its scan did not
          // reach, so the next round evicts too few rows, and rebuilds it. In
          // every mode, those blocks also miss the round's decay, which no
          // later round makes up, and with SSD writeback, the dirty rows the
          // shard freed but had not written back yet are lost. A scope guard,
          // as the log below allocates and may throw too, e.g. when the heap
          // is exhausted.
          SCOPE_EXIT {
            update_evict_finish_flags(shard_id);
          };
          try {
            process_shard(shard_id);
          } catch (...) {
            LOG(ERROR) << "Feature evict shard " << shard_id << " failed: "
                       << folly::exceptionStr(std::current_exception());
          }
        }));
  }

  // With mutex_ held: whether the round ongoing when rounds_started_ was
  // `round`, if any, has ended. Its last shard task ends it with mutex_ held
  // and notifies evict_cv_.
  bool round_ended_since(uint64_t round) const {
    return evict_state_.load() == EvictState::Idle || rounds_started_ != round;
  }

  // Starts a round, with mutex_ held, unless triggers are suspended or a round
  // is ongoing; returns whether it started one. A decay_only round applies the
  // decay and evicts nothing (FeatureScoreBasedEvict::apply_queued_decay).
  bool try_start_round(bool decay_only) {
    if (trigger_suspensions_ > 0 ||
        evict_state_.load() == EvictState::Evict_Ongoing) {
      return false;
    }
    evict_state_.store(EvictState::Evict_Ongoing);
    ++rounds_started_;
    sanity_check_before_new_round();
    prepare_evict();
    should_decay_.store(on_round_start(decay_only));
    LOG(INFO) << "trigger new round of eviction with decay="
              << should_decay_.load() << " decay_only=" << decay_only;
    for (int shard_id = 0; shard_id < num_shards_; ++shard_id) {
      submit_shard_task(shard_id);
    }
    return true;
  }

  // Called as a round starts, with mutex_ held and before its shard tasks are
  // submitted: returns whether the round decays. By default it does once
  // interval_for_feature_statistics_decay_s has passed since the last decay.
  virtual bool on_round_start(bool /*decay_only*/) {
    return reach_interval_to_decay_feature_statistics();
  }

  // Whether the ongoing round was started decay_only; only
  // FeatureScoreBasedEvict starts such rounds.
  virtual bool is_decay_only_round() const {
    return false;
  }

  // resume(), with mutex_ held.
  void resume_locked() {
    if (trigger_suspensions_ > 0) {
      if (evict_state_.load() != EvictState::Idle) {
        resume_after_suspensions_ = true;
      }
      return;
    }
    if (evict_state_.load() == EvictState::Idle) {
      return;
    }
    if (thresholds_need_computation_.exchange(false)) {
      compute_thresholds();
    }
    evict_interrupt_.store(false);
    evict_cv_.notify_all();
  }

  bool reach_interval_to_trigger_new_round() {
    auto now_ts =
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch())
            .count();
    auto time_elapsed = now_ts - last_eviction_ts_.load();
    if (is_last_eviction_sufficient_.load()) {
      return time_elapsed >= interval_for_sufficient_eviction_s_;
    } else {
      return time_elapsed >= interval_for_insufficient_eviction_s_;
    }
  }

  bool reach_interval_to_decay_feature_statistics() {
    auto now_ts =
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch())
            .count();

    auto time_elapsed = now_ts - last_decay_ts_.load();
    return time_elapsed >= interval_for_feature_statistics_decay_s_;
  }

  // conditions where we need to break the evict loop
  // currently conditions are:
  // 1. evict is paused
  // 2. evict is finished
  // 3. evict is distroyed
  bool should_exit_evict_loop(int shard_id) {
    return evict_interrupt_.load() ||
        block_cursors_[shard_id] >= block_nums_snapshot_[shard_id];
  }

  // check whether there is any evict neither paused nor finished
  bool has_running_evict() {
    return (num_waiting_evicts_.load() + finished_evictions_.load()) !=
        num_shards_;
  }

  // the inner loop of each evict that can be paused
  void start_training_eviction_loop(
      int shard_id,
      std::vector<int64_t>& evicted_counts,
      std::vector<int64_t>& processed_counts) {
    // Capture the callback and SSD flag once into locals.
    // `set_writeback_callback` and `set_enable_ssd_writeback` are required to
    // be called before any eviction is triggered, but capturing locally also
    // avoids any TOCTOU between the truthiness check and the post-lock
    // invocation below.
    auto writeback_callback = writeback_callback_;
    bool enable_ssd_writeback = enable_ssd_writeback_.load();

    // Collect dirty evicted blocks for writeback to SSD.
    // Collection happens while holding wlock (to access block data),
    // but the callback is invoked after releasing wlock to avoid
    // holding DRAM locks during SSD I/O.
    std::vector<std::pair<int64_t, std::string>> writeback_batch;

    {
      auto wlock = kv_store_.by(shard_id).wlock();
      auto* pool = kv_store_.pool_by(shard_id);

      while (!should_exit_evict_loop(shard_id)) {
        auto* block =
            pool->template get_block<weight_type>(block_cursors_[shard_id]++);
        if (block == nullptr) {
          continue;
        }
        int64_t key = FixedBlockPool::get_key(block);
        int sub_table_id = get_sub_table_id(key);
        processed_counts[sub_table_id]++;
        if (evict_block(block, sub_table_id, shard_id)) {
          auto it = wlock->find(key);
          if (it != wlock->end() && block == it->second) {
            auto time_elapsed = FixedBlockPool::current_timestamp() -
                FixedBlockPool::get_timestamp(block);
            if (time_elapsed < 1800) { // 30 mins
              LOG_EVERY_N(WARNING, 1000)
                  << "Evicting key:" << key << " with " << time_elapsed
                  << " seconds, less than 30 mins elapsed since first seen,"
                  << " make sure this is expected";
            }
            // Serialize dirty block data before erase+deallocate
            if (enable_ssd_writeback) {
              if (writeback_callback && pool->get_dirty(block)) {
                size_t block_size = pool->get_block_size();
                std::string block_data(
                    reinterpret_cast<const char*>(block), block_size);
                writeback_batch.emplace_back(key, std::move(block_data));
              }
            }
            wlock->erase(key);
            on_block_evicted(block, sub_table_id, shard_id);
            pool->template deallocate_t<weight_type>(block);
            evicted_counts[sub_table_id]++;
          }
        } else {
          rebuild_block_histogram(block, sub_table_id, shard_id);
        }
      }
    } // wlock released here

    // Invoke writeback callback after releasing wlock
    if (enable_ssd_writeback) {
      if (writeback_callback && !writeback_batch.empty()) {
        LOG(INFO) << "[FeatureEvict] training eviction shard " << shard_id
                  << ": " << writeback_batch.size()
                  << " dirty blocks sent to SSD writeback";
        writeback_callback(std::move(writeback_batch));
      }
    }
  }

  // the inner loop of each evict that can be paused
  virtual void start_inference_eviction_loop(
      int shard_id,
      std::vector<int64_t>& evicted_counts,
      std::vector<int64_t>& processed_counts) {
    auto* pool = kv_store_.pool_by(shard_id);

    // Capture the callback and SSD flag once into locals; see comment in
    // start_training_eviction_loop.
    auto writeback_callback = writeback_callback_;
    bool enable_ssd_writeback = enable_ssd_writeback_.load();

    // Collect dirty evicted blocks for writeback to SSD.
    std::vector<std::pair<int64_t, std::string>> writeback_batch;

    // Erase keys from the map before freeing blocks; freeing first would leave
    // the map pointing at freed memory a reader (holding rlock) could write to.
    std::vector<std::pair<int64_t, weight_type*>> evicting_blocks;
    {
      // 1st step: pick victims under mempool lock, don't free yet.
      auto mem_pool_lock = pool->acquire_lock();
      evicting_blocks.reserve(block_nums_snapshot_[shard_id] / 100);
      while (!should_exit_evict_loop(shard_id)) {
        auto* block =
            pool->template get_block<weight_type>(block_cursors_[shard_id]++);
        if (block == nullptr) {
          continue;
        }
        int64_t key = FixedBlockPool::get_key(block);
        int sub_table_id = get_sub_table_id(key);
        processed_counts[sub_table_id]++;
        if (evict_block(block, sub_table_id, shard_id)) {
          evicting_blocks.emplace_back(key, block);
          evicted_counts[sub_table_id]++;
        }
      }
    }

    // 2nd step: drop keys from the map under wlock (excludes readers), only
    // those that still map to their victims, as the training loop does: a
    // throw in an earlier round's 3rd step leaves victims allocated but out of
    // the map, and their keys may map to newer rows by now. No
    // on_block_evicted: the incremental histogram is training only.
    {
      auto shard_map_wlock = kv_store_.by(shard_id).wlock();
      for (const auto& [key, block] : evicting_blocks) {
        auto it = shard_map_wlock->find(key);
        if (it != shard_map_wlock->end() && it->second == block) {
          shard_map_wlock->erase(it);
        }
      }
    }

    // 3rd step: keys unreachable and readers drained, now free the blocks.
    {
      auto mem_pool_lock = pool->acquire_lock();
      for (auto& [key, block] : evicting_blocks) {
        // Serialize dirty block data before deallocate
        if (enable_ssd_writeback) {
          if (writeback_callback && pool->get_dirty(block)) {
            size_t block_size = pool->get_block_size();
            std::string block_data(
                reinterpret_cast<const char*>(block), block_size);
            writeback_batch.emplace_back(key, std::move(block_data));
          }
        }
        pool->template deallocate_t<weight_type>(block);
      }
    }

    // Invoke writeback callback after releasing all locks
    if (enable_ssd_writeback) {
      if (writeback_callback && !writeback_batch.empty()) {
        writeback_callback(std::move(writeback_batch));
      }
    }
  }

  // return false when we should exit, true to continue evicting
  bool wait_until_resume(int shard_id) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (shutdown_.load()) {
      return false;
    }
    if (!should_exit_evict_loop(shard_id)) {
      return true;
    }

    num_waiting_evicts_++;
    evict_cv_.notify_all();
    evict_cv_.wait(lock, [this] { return !evict_interrupt_.load(); });
    num_waiting_evicts_--;
    if (shutdown_.load()) {
      // faster shutdown path, skip dealing with metrics
      return false;
    }
    return true;
  }

  // the outer loop of each evict round that only exits when evction round
  // is done
  void process_shard(int shard_id) {
    std::chrono::milliseconds duration{};

    std::vector<int64_t> evicted_counts(sub_table_hash_cumsum_.size(), 0);
    std::vector<int64_t> processed_counts(sub_table_hash_cumsum_.size(), 0);
    bool shard_histogram_reset = false;
    // each active eviction round
    while (block_cursors_[shard_id] < block_nums_snapshot_[shard_id]) {
      if (!wait_until_resume(shard_id)) {
        return;
      }
      if (!shard_histogram_reset) {
        // Reset after first wait_until_resume() so that compute_thresholds()
        // in resume() can still read the old histogram before we rebuild it.
        reset_shard_histogram(shard_id);
        shard_histogram_reset = true;
        if (histogram_reset_hook_) {
          histogram_reset_hook_();
        }
      }
      auto start_time = std::chrono::high_resolution_clock::now();
      if (is_training_) {
        start_training_eviction_loop(
            shard_id, evicted_counts, processed_counts);
      } else {
        start_inference_eviction_loop(
            shard_id, evicted_counts, processed_counts);
      }
      duration += std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::high_resolution_clock::now() - start_time);
    }
    if (test_mode_ == TestMode::PAUSE_ON_LAST_ITERATION &&
        block_cursors_[shard_id] == block_nums_snapshot_[shard_id]) {
      last_iter_shards_[shard_id]->store(true);
      should_call_.store(true);
      // hold on on the last iteration for a while waiting for the UT to
      // call pause before updating the shards_finished
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    {
      std::unique_lock<std::mutex> lock(metric_mtx_);
      metrics_.exec_duration_ms += duration.count();
      for (size_t i = 0; i < evicted_counts.size(); ++i) {
        metrics_.evicted_counts[i] += evicted_counts[i];
        metrics_.processed_counts[i] += processed_counts[i];
      }
    }
  }

  virtual bool
  evict_block(weight_type* block, int sub_table_id, int shard_id) = 0;

  virtual void compute_thresholds() {}

  // Called before eviction scan to reset per-shard histogram for rebuild.
  virtual void reset_shard_histogram(int /*shard_id*/) {}

  // Called for each non-evicted block during the eviction scan to rebuild
  // the histogram from actual block scores.
  virtual void rebuild_block_histogram(
      weight_type* /*block*/,
      int /*sub_table_id*/,
      int /*shard_id*/) {}

  // Called for each block the training scan evicts, before it is freed.
  virtual void on_block_evicted(
      weight_type* /*block*/,
      int /*sub_table_id*/,
      int /*shard_id*/) {}

  // Check and reset the eviction state .
  void update_evict_finish_flags(int /*shard_id*/) {
    std::unique_lock<std::mutex> lock(mutex_);
    finished_evictions_++;
    evict_cv_.notify_all();
    if (!has_running_evict()) {
      bool all_finished = finished_evictions_.load() == num_shards_;
      if (all_finished && evict_state_.load() == EvictState::Evict_Ongoing) {
        // A decay-only round evicts nothing by design, so it leaves the last
        // eviction round's metrics, sufficiency and time, which the eviction
        // backoff and the interval trigger read.
        if (!is_decay_only_round()) {
          // Caught: the shard task's SCOPE_EXIT runs this noexcept, so a
          // throw, e.g. a failed allocation, would terminate the process.
          try {
            record_metrics_to_report_tensor();
          } catch (...) {
            LOG(ERROR) << "Feature evict metrics failed: "
                       << folly::exceptionStr(std::current_exception());
          }
          int64_t num_evicts = 0;
          for (long evicted_count : metrics_.evicted_counts) {
            num_evicts += evicted_count;
          }
          is_last_eviction_sufficient_.store(num_evicts > 100);
          last_eviction_ts_ =
              std::chrono::duration_cast<std::chrono::seconds>(
                  std::chrono::high_resolution_clock::now().time_since_epoch())
                  .count();
        }
        // update evict_state_ in the last place, making sure the future
        // finishes around the same time as evict_state_ reset
        evict_state_.store(EvictState::Idle);
        if (should_decay_) {
          last_decay_ts_ =
              std::chrono::duration_cast<std::chrono::seconds>(
                  std::chrono::high_resolution_clock::now().time_since_epoch())
                  .count();
        }
      }
    }
  }

  [[nodiscard]] int get_sub_table_id(int64_t key) const {
    auto it = std::ranges::upper_bound(sub_table_hash_cumsum_, key);
    if (it == sub_table_hash_cumsum_.end()) {
      CHECK(false) << "key " << key << " doesn't belong to any feature";
    }

    return std::distance(sub_table_hash_cumsum_.begin(), it);
  }

  void record_metrics_to_report_tensor() {
    std::unique_lock<std::mutex> lock(metric_mtx_);
    metrics_.update_duration(num_shards_);
    // Replaces the last round's tensors only once all are built, so that a
    // throw leaves them whole.
    metric_tensors_ = FeatureEvictMetricTensors(
        at::from_blob(
            const_cast<int64_t*>(metrics_.evicted_counts.data()),
            {static_cast<int64_t>(metrics_.evicted_counts.size())},
            at::kLong)
            .clone(),
        at::from_blob(
            const_cast<int64_t*>(metrics_.processed_counts.data()),
            {static_cast<int64_t>(metrics_.processed_counts.size())},
            at::kLong)
            .clone(),
        at::from_blob(
            const_cast<float*>(metrics_.eviction_threshold_with_dry_run.data()),
            {static_cast<int64_t>(
                metrics_.eviction_threshold_with_dry_run.size())},
            at::kFloat)
            .clone(),
        at::scalar_tensor(metrics_.exec_duration_ms, at::kLong),
        at::scalar_tensor(metrics_.full_duration_ms, at::kLong));
    std::vector<float> evict_rates(metrics_.evicted_counts.size());
    for (size_t i = 0; i < metrics_.evicted_counts.size(); ++i) {
      evict_rates[i] = metrics_.processed_counts[i] > 0
          ? (metrics_.evicted_counts[i] * 100.0f) / metrics_.processed_counts[i]
          : 0.0f;
    }
    LOG(INFO) << fmt::format(
        "Feature evict completed: \n"
        "  - full Time taken: {}ms\n"
        "  - exec Time taken: {}ms\n"
        "  - exec / full: {:.2f}%\n"
        "  - Total blocks processed: [{}]\n"
        "  - Blocks evicted: [{}]\n"
        "  - Eviction rate: [{}]%\n"
        "  - Eviction threshold: [{}]\n",
        metrics_.full_duration_ms,
        metrics_.exec_duration_ms,
        metrics_.exec_duration_ms * 100.0f / metrics_.full_duration_ms,
        fmt::join(metrics_.processed_counts, ", "),
        fmt::join(metrics_.evicted_counts, ", "),
        fmt::join(evict_rates, ", "),
        fmt::join(metrics_.eviction_threshold_with_dry_run, ", "));
  }

  // Thread pool.
  std::unique_ptr<folly::CPUThreadPoolExecutor> executor_;
  // Sharded map.
  SynchronizedShardedMap<int64_t, weight_type*>& kv_store_;
  // Index of processed blocks.
  std::vector<std::size_t> block_cursors_;
  // Snapshot of total blocks at eviction trigger.
  std::vector<std::size_t> block_nums_snapshot_;
  // Indicates whether an eviction task is ongoing.
  std::atomic<EvictState> evict_state_;
  // Indicates whether the eviction task is paused.
  std::atomic<bool> evict_interrupt_;
  int64_t trigger_suspensions_{0};
  bool resume_after_suspensions_{false};
  std::atomic<bool> shutdown_;
  // cv to waking up when resume long running tasks
  std::condition_variable evict_cv_;

  // number waiting/finished evicts, used for blocking pause
  std::atomic<int> num_waiting_evicts_{0};
  std::atomic<int> finished_evictions_{0};

  // The last round's shard tasks, read and written with mutex_ held:
  // prepare_evict clears them as the next round starts, and the destructor
  // joins them, as a wait can return before they do.
  std::vector<folly::Future<folly::Unit>> futures_;
  // Rounds started, read and written with mutex_ held.
  uint64_t rounds_started_{0};
  // Interface lock to ensure thread safety for public methods.
  std::mutex mutex_;
  // Number of concurrent tasks.
  int num_shards_;
  // used to calculate which sub-table the key belongs to
  const std::vector<int64_t>& sub_table_hash_cumsum_;
  // metric lock
  std::mutex metric_mtx_;
  // record the statistical information of feature_evict
  FeatureEvictMetrics metrics_;
  // report the statistical information of feature_evict
  FeatureEvictMetricTensors metric_tensors_;

  // eviction intervals
  std::atomic<int64_t> last_eviction_ts_{0};
  std::atomic<bool> is_last_eviction_sufficient_{false};

  // decay
  std::atomic<bool> should_decay_ = false;
  // flag to compute thresholds in resume() before waking eviction threads
  std::atomic<bool> thresholds_need_computation_{false};
  std::atomic<int64_t> last_decay_ts_{
      std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::high_resolution_clock::now().time_since_epoch())
          .count()};

  const int64_t interval_for_insufficient_eviction_s_;
  const int64_t interval_for_sufficient_eviction_s_;
  const int64_t interval_for_feature_statistics_decay_s_;

  // TODO: use this 2 threshold to help decide whether an eviction is enough
  // absolute amount of evictions for eviction to be considered as "enough"
  const int64_t abs_evicts_enough_threshold{100};
  // pct amount of evictions for eviction to be considered as "enough"
  const double pct_evicts_enough_threshold{0.01}; // 0.01%

  const bool is_training_;

  // UT specific mode
  TestMode test_mode_;
  std::atomic<bool> should_call_ = false;
  std::vector<std::unique_ptr<std::atomic<bool>>> last_iter_shards_;

  // Flag to control SSD writeback behavior for evicted dirty blocks.
  // When true, dirty blocks are serialized and passed to writeback_callback_.
  // When false, eviction deletes blocks directly without SSD interaction.
  std::atomic<bool> enable_ssd_writeback_{false};

  // Callback for writing dirty evicted blocks to SSD.
  EvictionWritebackCallback writeback_callback_;

  FRIEND_TEST(FeatureEvictTest, DupAPINoOpCheck);
  FRIEND_TEST(FeatureEvictTest, EdgeCase_NoPause);
  FRIEND_TEST(FeatureEvictTest, EdgeCase_PauseOnLastIter);
  FRIEND_TEST(FeatureEvictTest, WritebackCallbackDirtyBlocks);
  FRIEND_TEST(FeatureEvictTest, WritebackCallbackNonDirtyBlocks);
  FRIEND_TEST(FeatureEvictTest, WritebackCallbackInferenceEviction);
};

template <typename weight_type>
class CounterBasedEvict : public FeatureEvict<weight_type> {
 public:
  CounterBasedEvict(
      SynchronizedShardedMap<int64_t, weight_type*>& kv_store,
      const std::vector<int64_t>& sub_table_hash_cumsum,
      const std::vector<double>& decay_rates,
      const std::vector<int64_t>& thresholds,
      int64_t interval_for_insufficient_eviction_s,
      int64_t interval_for_sufficient_eviction_s,
      int64_t interval_for_feature_statistics_decay_s,
      bool is_training,
      bool enable_ssd_writeback = false,
      TestMode test_mode = TestMode::DISABLED)
      : FeatureEvict<weight_type>(
            kv_store,
            sub_table_hash_cumsum,
            interval_for_insufficient_eviction_s,
            interval_for_sufficient_eviction_s,
            interval_for_feature_statistics_decay_s,
            is_training,
            enable_ssd_writeback,
            test_mode),
        decay_rates_(decay_rates),
        thresholds_(thresholds) {
    LOG(WARNING)
        << "CounterBasedEvict is not supported for Non-UT cases for now, "
        << "make sure you know what you are doing";
  }

  void update_feature_statistics(weight_type* block) override {
    FixedBlockPool::update_count(block);
  }

 protected:
  bool evict_block(weight_type* block, int sub_table_id, int /*shard_id*/)
      override {
    double decay_rate = decay_rates_[sub_table_id];
    int64_t threshold = thresholds_[sub_table_id];
    // Apply decay and check the threshold.
    auto current_count = FixedBlockPool::get_count(block);
    current_count *= decay_rate;
    FixedBlockPool::set_count(block, current_count);
    return current_count < threshold;
  }

 private:
  const std::vector<double>& decay_rates_; // Decay rate for the block count.
  const std::vector<int64_t>& thresholds_; // Threshold for eviction.
};

template <typename weight_type>
class FeatureScoreBasedEvict : public FeatureEvict<weight_type> {
 public:
  FeatureScoreBasedEvict(
      SynchronizedShardedMap<int64_t, weight_type*>& kv_store,
      const std::vector<int64_t>& sub_table_hash_cumsum,
      const std::vector<double>& decay_rates,
      const std::vector<int64_t>& training_id_eviction_trigger_count,
      const std::vector<int64_t>& training_id_keep_count,
      const std::vector<int64_t>& ttls_in_mins,
      const std::vector<int8_t>&
          enable_eviction_for_feature_score_eviction_policy,
      const double threshold_calculation_bucket_stride,
      const int64_t threshold_calculation_bucket_num,
      int64_t interval_for_insufficient_eviction_s,
      int64_t interval_for_sufficient_eviction_s,
      int64_t interval_for_feature_statistics_decay_s,
      bool is_training,
      bool enable_ssd_writeback = false,
      TestMode test_mode = TestMode::DISABLED)
      : FeatureEvict<weight_type>(
            kv_store,
            sub_table_hash_cumsum,
            interval_for_insufficient_eviction_s,
            interval_for_sufficient_eviction_s,
            interval_for_feature_statistics_decay_s,
            is_training,
            enable_ssd_writeback,
            test_mode),
        decay_rates_(decay_rates),
        training_id_eviction_trigger_count_(training_id_eviction_trigger_count),
        training_id_keep_count_(training_id_keep_count),
        ttls_in_mins_(ttls_in_mins),
        enable_eviction_for_feature_score_eviction_policy_(
            enable_eviction_for_feature_score_eviction_policy),
        threshold_calculation_bucket_stride_(
            threshold_calculation_bucket_stride),
        num_buckets_(threshold_calculation_bucket_num) {
    LOG(WARNING)
        << "FeatureScoreBasedEvict is not supported for Non-UT cases for now, "
        << "make sure you know what you are doing";
    if (incremental_histogram_) {
      LOG(INFO) << "KVZCH incremental feature score histogram enabled";
    }

    local_buckets_per_shard_per_table_ =
        std::vector<std::vector<std::vector<size_t>>>(
            num_tables_,
            std::vector<std::vector<size_t>>(
                this->num_shards_, std::vector<size_t>(num_buckets_, 0)));

    local_blocks_num_per_shard_per_table_ = std::vector<std::vector<size_t>>(
        num_tables_, std::vector<size_t>(this->num_shards_, 0));

    thresholds_.resize(sub_table_hash_cumsum.size(), 0.0);
    evict_modes_.resize(num_tables_);
    boundary_buckets_.resize(num_tables_, 0);
    boundary_evict_fractions_.resize(num_tables_, 0.0);
  }

  void update_feature_statistics(weight_type* block) override {
    FixedBlockPool::update_timestamp(block);
  }

  void update_feature_score_statistics(
      weight_type* block,
      double ratio,
      int shard_id,
      bool add_new_block = false) {
    int64_t key = FixedBlockPool::get_key(block);
    int sub_table_id = this->get_sub_table_id(key);

    if (ttls_in_mins_[sub_table_id] > 0) {
      // If ttl is enabled, we don't need to populate the feature score
      // bucket.
      return;
    }

    if (add_new_block) {
      double block_ratio = FixedBlockPool::get_feature_score_rate(block);
      int64_t idx = get_bucket_id_from_ratio(block_ratio);
      local_buckets_per_shard_per_table_[sub_table_id][shard_id][idx]++;
      local_blocks_num_per_shard_per_table_[sub_table_id][shard_id]++;
    } else {
      double old_ratio = FixedBlockPool::get_feature_score_rate(block);
      double new_ratio = old_ratio + ratio;
      FixedBlockPool::set_feature_score_rate(block, new_ratio);
      // Moved in both modes, unlike in add_feature_score: this keeps the
      // updates between rounds, which the next thresholds read, exact, at the
      // price of a count off in the rebuilt histogram for an update during a
      // paused round to a block its scan has not reached yet.
      move_bucket(block, sub_table_id, shard_id, old_ratio);
    }
  }

  // Recounts a block whose score was overwritten, e.g. by a restore into an
  // existing row, from old_ratio. As in add_feature_score, only the
  // incremental histogram moves its bucket.
  void update_feature_score_bucket(
      weight_type* block,
      double old_ratio,
      int shard_id) {
    if (!incremental_histogram_) {
      return;
    }
    int sub_table_id = this->get_sub_table_id(FixedBlockPool::get_key(block));
    if (ttls_in_mins_[sub_table_id] > 0) {
      return;
    }
    move_bucket(block, sub_table_id, shard_id, old_ratio);
  }

  // Adds ratio to the feature score of a block the table holds. Only the
  // incremental histogram moves its bucket: otherwise each round's scan counts
  // the new score, and a paused round may not have counted the block yet, so
  // its old bucket has nothing to leave.
  void add_feature_score(weight_type* block, double ratio, int shard_id) {
    int sub_table_id = this->get_sub_table_id(FixedBlockPool::get_key(block));
    if (ttls_in_mins_[sub_table_id] > 0) {
      return;
    }
    const double old_ratio = FixedBlockPool::get_feature_score_rate(block);
    FixedBlockPool::set_feature_score_rate(block, old_ratio + ratio);
    if (incremental_histogram_) {
      move_bucket(block, sub_table_id, shard_id, old_ratio);
    }
  }

  // Only tables without a TTL are counted; TTL tables report 0.
  std::vector<int64_t> count_bound_rows_per_table() override {
    std::vector<int64_t> rows(num_tables_, 0);
    for (int shard_id = 0; shard_id < this->num_shards_; ++shard_id) {
      auto rlmap = this->kv_store_.by(shard_id).rlock();
      for (int table_id = 0; table_id < num_tables_; ++table_id) {
        rows[table_id] += static_cast<int64_t>(
            local_blocks_num_per_shard_per_table_[table_id][shard_id]);
      }
    }
    return rows;
  }

  std::vector<double> get_thresholds() {
    return thresholds_;
  }

  void set_num_buckets(int num_buckets) {
    num_buckets_ = num_buckets;
  }

  // Whether a row inserted while a round is paused is counted once in the
  // histogram the next round's thresholds come from: with the incremental
  // histogram, with a TTL on every table, which then uses no histogram, or
  // outside training, where no scan rebuilds the histogram that each round
  // resets, so that it is partial anyway.
  bool counts_inserts_during_rounds() const {
    return incremental_histogram_ || !this->is_training_ ||
        std::ranges::all_of(ttls_in_mins_, [](int64_t ttl) { return ttl > 0; });
  }

  // With enabled, rounds decay the feature scores by the factors
  // decay_feature_scores queues only, no longer every
  // interval_for_feature_statistics_decay_s, so that a caller can decay them
  // on its own clock (e.g. training data time). A round takes the setting as
  // it starts.
  void set_external_decay(bool enabled) {
    std::unique_lock<std::mutex> lock(this->mutex_);
    external_decay_ = enabled;
  }

  bool external_decay() {
    std::unique_lock<std::mutex> lock(this->mutex_);
    return external_decay_;
  }

  // Queues a decay of the feature scores by factor for the next round with
  // external decay, on top of the factors of earlier calls no round has
  // taken yet. The product stops at the smallest normal double rather than
  // underflow to 0, so that pending_feature_score_decay() stays a factor that
  // can be queued again, e.g. at a checkpoint restore; the float scores are
  // zero long before.
  void decay_feature_scores(double factor) {
    std::unique_lock<std::mutex> lock(this->mutex_);
    pending_decay_factor_ = std::max(
        pending_decay_factor_ * factor, std::numeric_limits<double>::min());
  }

  // The factor decay_feature_scores queued that no round has taken yet, 1.0 if
  // none. A round takes it as it starts, so the scores owe it on top of the
  // ongoing round's.
  double pending_feature_score_decay() {
    std::unique_lock<std::mutex> lock(this->mutex_);
    return pending_decay_factor_;
  }

  // Applies the decay queued by decay_feature_scores now, in a round of its own
  // that evicts nothing, and waits for it, so that the rows written afterwards
  // escape it, unlike in the next round. Without external decay, nothing
  // happens. Otherwise it finishes the ongoing rounds first, including any that
  // another thread starts meanwhile, as each can take the queued decay. With
  // triggers suspended, it returns early, and the decay stays queued, or
  // finishes once they resume, in its own round or in one another thread
  // started, which may also evict. A wait_until_eviction_done on another thread
  // waits only for the round ongoing when it is called, so it may return
  // before this round ends.
  void apply_queued_decay() {
    std::unique_lock<std::mutex> lock(this->mutex_);
    // With external decay, rounds take the queued decay as they start, so this
    // waits until none is ongoing, not just the one ongoing now.
    while (external_decay_ && this->evict_state_.load() != EvictState::Idle) {
      if (!finish_round_locked(lock)) {
        return;
      }
    }
    // Started under the lock, so that no other round can start in its place,
    // or take its decay-only setting.
    if (!external_decay_ || pending_decay_factor_ == 1.0 ||
        !this->try_start_round(/*decay_only=*/true)) {
      return;
    }
    // This round only: a round started after it takes none of this decay.
    finish_round_locked(lock);
  }

 protected:
  // With external decay, the round decays by the factor decay_feature_scores
  // queued instead of on the decay interval.
  bool on_round_start(bool decay_only) override {
    decay_only_round_.store(decay_only);
    round_external_decay_.store(external_decay_);
    if (!external_decay_) {
      return FeatureEvict<weight_type>::on_round_start(decay_only);
    }
    decay_factor_.store(pending_decay_factor_);
    pending_decay_factor_ = 1.0;
    LOG(INFO) << "feature score round decay_factor=" << decay_factor_.load();
    return decay_factor_.load() != 1.0;
  }

  bool is_decay_only_round() const override {
    return decay_only_round_.load();
  }

  bool evict_block(weight_type* block, int sub_table_id, int shard_id)
      override {
    int8_t enable_eviction =
        enable_eviction_for_feature_score_eviction_policy_[sub_table_id];
    if (enable_eviction == 0) {
      // If enable_eviction is set to 0, we don't evict any block.
      return false;
    }

    double ttls_threshold = ttls_in_mins_[sub_table_id];
    if (ttls_threshold > 0) {
      if (decay_only_round_.load()) {
        return false;
      }
      auto current_time = FixedBlockPool::current_timestamp();
      return current_time - FixedBlockPool::get_timestamp(block) >
          ttls_threshold * 60;
    }
    // Decide on the pre-decay score: the boundary was computed from the
    // pre-decay histogram.
    const double ratio = FixedBlockPool::get_feature_score_rate(block);
    bool should_evict = false;
    switch (evict_modes_[sub_table_id]) {
      case EvictMode::NONE:
        should_evict = false;
        break;
      case EvictMode::ONLY_ZERO:
      case EvictMode::THRESHOLD:
        should_evict = below_eviction_boundary(block, ratio, sub_table_id);
        break;
      default:
        LOG(ERROR) << "Invalid evict mode";
        should_evict = false;
        break;
    }

    if (!should_evict && this->should_decay_) {
      // decay_feature_scores replaces the per-table rates with its factor.
      const double decayed = ratio *
          (round_external_decay_.load() ? decay_factor_.load()
                                        : decay_rates_[sub_table_id]);
      FixedBlockPool::set_feature_score_rate(block, decayed);
      if (incremental_histogram_) {
        move_bucket(block, sub_table_id, shard_id, ratio);
      }
    }
    return should_evict;
  }

  void compute_thresholds() override {
    compute_thresholds_from_buckets();
  }

  void reset_shard_histogram(int shard_id) override {
    if (incremental_histogram_) {
      return;
    }
    for (int table_id = 0; table_id < num_tables_; ++table_id) {
      if (ttls_in_mins_[table_id] > 0) {
        // TTL tables use no histogram and count no blocks.
        continue;
      }
      // Zeroed outside the shard lock, which the histogram's other writers
      // hold, and swapped in under it; the old buckets are freed outside it.
      // Freeing them relies on compute_thresholds_from_buckets, the one reader
      // without the lock, running before any reset of its round.
      std::vector<size_t> zeroed(num_buckets_, 0);
      {
        auto wlock = this->kv_store_.by(shard_id).wlock();
        local_buckets_per_shard_per_table_[table_id][shard_id].swap(zeroed);
        local_blocks_num_per_shard_per_table_[table_id][shard_id] = 0;
      }
    }
  }

  void rebuild_block_histogram(
      weight_type* block,
      int sub_table_id,
      int shard_id) override {
    if (incremental_histogram_ || ttls_in_mins_[sub_table_id] > 0) {
      return;
    }
    double ratio = FixedBlockPool::get_feature_score_rate(block);
    int64_t idx = get_bucket_id_from_ratio(ratio);
    local_buckets_per_shard_per_table_[sub_table_id][shard_id][idx]++;
    local_blocks_num_per_shard_per_table_[sub_table_id][shard_id]++;
  }

  void on_block_evicted(weight_type* block, int sub_table_id, int shard_id)
      override {
    if (!incremental_histogram_ || ttls_in_mins_[sub_table_id] > 0) {
      return;
    }
    remove_from_bucket(
        sub_table_id,
        shard_id,
        get_bucket_id_from_ratio(
            FixedBlockPool::get_feature_score_rate(block)));
    auto& num_blocks =
        local_blocks_num_per_shard_per_table_[sub_table_id][shard_id];
    if (num_blocks == 0) {
      histogram_drift_++;
      LOG_EVERY_N(ERROR, 10000)
          << "Feature score block count of table " << sub_table_id << " shard "
          << shard_id << " is already 0";
      return;
    }
    num_blocks--;
  }

 public:
  // Decrements of an empty bucket or block count the incremental histogram
  // skipped: each a block some path changed without counting it.
  int64_t histogram_drift() const {
    return histogram_drift_.load();
  }

 private:
  // Drives the round ongoing when called, if any, to its end, resuming it
  // whenever it is paused, and returns true once it has ended; returns false,
  // the round still ongoing, once triggers are suspended, which hold it until
  // they resume. With mutex_ held in `lock`.
  bool finish_round_locked(std::unique_lock<std::mutex>& lock) {
    const uint64_t round = this->rounds_started_;
    const auto round_done = [this, round] {
      return this->round_ended_since(round);
    };
    while (!round_done()) {
      if (this->trigger_suspensions_ > 0) {
        return false;
      }
      this->resume_locked();
      // Also wakes once a pause by another thread parks every shard task,
      // which a pause without a resume would otherwise leave parked.
      this->evict_cv_.wait(lock, [this, &round_done] {
        return round_done() || this->trigger_suspensions_ > 0 ||
            (this->evict_interrupt_.load() && !this->has_running_evict());
      });
    }
    return true;
  }

  // Moves a block from old_ratio's bucket to its stored score's: every later
  // read of the block buckets the stored float, not the double it came from.
  void move_bucket(
      weight_type* block,
      int sub_table_id,
      int shard_id,
      double old_ratio) {
    auto& buckets = local_buckets_per_shard_per_table_[sub_table_id][shard_id];
    buckets[get_bucket_id_from_ratio(
        FixedBlockPool::get_feature_score_rate(block))]++;
    remove_from_bucket(
        sub_table_id, shard_id, get_bucket_id_from_ratio(old_ratio));
  }

  void remove_from_bucket(int sub_table_id, int shard_id, int64_t idx) {
    auto& bucket_count =
        local_buckets_per_shard_per_table_[sub_table_id][shard_id][idx];
    // Never below zero: the wrapped size_t would count as -1 in the thresholds
    // until a round's scan rebuilds the bucket, and for good in the
    // incremental histogram. Rebuilt in each round's scan, the histogram has
    // not counted a block ahead of the cursor yet; incrementally, an empty
    // bucket means some path changed a block without counting it.
    if (bucket_count == 0) {
      if (incremental_histogram_) {
        histogram_drift_++;
        LOG_EVERY_N(ERROR, 10000)
            << "Feature score histogram bucket " << idx << " of table "
            << sub_table_id << " shard " << shard_id << " is already empty";
      }
      return;
    }
    bucket_count--;
  }

  int64_t get_bucket_id_from_ratio(double ratio) {
    int64_t idx = 0;
    constexpr double EPSILON = 1e-9;
    if (std::abs(ratio) < EPSILON) {
      idx = 0;
    } else if (ratio >= num_buckets_ * threshold_calculation_bucket_stride_) {
      idx = num_buckets_ - 1;
    } else {
      idx = static_cast<int64_t>(ratio / threshold_calculation_bucket_stride_) +
          1;
      if (idx >= num_buckets_ || idx < 0) {
        idx = num_buckets_ - 1;
      }
    }
    return idx;
  }

  static uint64_t mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  // Scores are discrete (many rows share one exact value), so evicting the
  // whole boundary bucket can overshoot the keep count several times over.
  // Instead, a per-round key hash evicts just the needed fraction of it.
  bool
  below_eviction_boundary(weight_type* block, double ratio, int sub_table_id) {
    const int64_t idx = get_bucket_id_from_ratio(ratio);
    const int64_t boundary = boundary_buckets_[sub_table_id];
    if (idx != boundary) {
      return idx < boundary;
    }
    const uint64_t h = mix64(
        static_cast<uint64_t>(FixedBlockPool::get_key(block)) ^ round_salt_);
    return static_cast<double>(h >> 11) * 0x1.0p-53 <
        boundary_evict_fractions_[sub_table_id];
  }

  void set_eviction_boundary(
      size_t table_id,
      int64_t bucket,
      int64_t below_count,
      int64_t bucket_count,
      int64_t evict_count) {
    boundary_buckets_[table_id] = bucket;
    boundary_evict_fractions_[table_id] = bucket_count > 0
        ? static_cast<double>(evict_count - below_count) / bucket_count
        : 0.0;
  }

  // Runs with mutex_ held at a round's first resume, before the round's shard
  // tasks touch the histogram, and sums it without the shard locks its other
  // writers (inserts and score changes) hold. As pause() counts no pausers,
  // and a writer that started before the round paused nothing, that resume can
  // come from another thread while a writer is still writing; the sums then
  // miss or double count the rows it changes meanwhile, which shifts the
  // round's boundary a little. Tolerated: taking the shard locks here would
  // hold up the resume, which can run on a CUDA host callback, behind those
  // writers.
  void compute_thresholds_from_buckets() {
    round_salt_ = mix64(++round_count_);
    // At most once a round, as the per-event logs are rate-limited, and only
    // when it grew.
    if (const int64_t drift = histogram_drift_.load();
        drift > logged_histogram_drift_) {
      LOG(ERROR) << "Feature score histogram drift so far: " << drift
                 << " decrements of an empty bucket or block count";
      logged_histogram_drift_ = drift;
    }
    if (decay_only_round_.load()) {
      std::ranges::fill(thresholds_, 0.0);
      std::ranges::fill(evict_modes_, EvictMode::NONE);
      LOG(INFO) << "[Dry Run Result] decay only, no eviction";
      return;
    }
    for (int table_id = 0; table_id < num_tables_; ++table_id) {
      int8_t enable_eviction =
          enable_eviction_for_feature_score_eviction_policy_[table_id];
      if (enable_eviction == 0) {
        // If enable_eviction is set to 0, we don't evict any block.
        thresholds_[table_id] = 0.0;
        evict_modes_[table_id] = EvictMode::NONE;
        continue;
      }

      int64_t total = 0;

      if (ttls_in_mins_[table_id] > 0) {
        LOG(INFO)
            << "[Dry Run Result]table " << table_id
            << " id enabled ttl eviction skip feature score threshold calculation";
        continue;
      }

      for (int shard_id = 0; shard_id < this->num_shards_; ++shard_id) {
        total +=
            this->local_blocks_num_per_shard_per_table_[table_id][shard_id];
      }

      int64_t keep_count = training_id_keep_count_[table_id];
      int64_t evict_count = total - keep_count;

      int64_t acc_count = 0;
      int64_t threshold_bucket = num_buckets_ - 1;
      int64_t bucket0_count = 0;
      for (int shard_id = 0; shard_id < this->num_shards_; ++shard_id) {
        bucket0_count +=
            local_buckets_per_shard_per_table_[table_id][shard_id][0];
      }
      if (total <= keep_count) {
        // Case 1: If the total blocks do not exceed the retention target,
        // no eviction is needed for this table.
        thresholds_[table_id] = 0.0;
        evict_modes_[table_id] = EvictMode::NONE;
      } else if (bucket0_count >= evict_count) {
        // Case 2: If bucket 0 alone contains sufficient blocks to satisfy
        // the eviction demand, restrict eviction only to bucket 0 (blocks
        // with score == 0).
        threshold_bucket = 0;
        acc_count = evict_count;
        set_eviction_boundary(table_id, 0, 0, bucket0_count, evict_count);
        thresholds_[table_id] = 0.0;
        evict_modes_[table_id] = EvictMode::ONLY_ZERO;
      } else {
        // Case 3: Need to evict across multiple buckets.
        // Accumulate candidate blocks from bucket 0 and higher until the
        // eviction quota is met.
        int64_t below_count = bucket0_count;
        int64_t boundary_count = 0;
        bool found_threshold_bucket = false;
        for (int bucket_id = 1; bucket_id < num_buckets_; ++bucket_id) {
          boundary_count = 0;
          for (int shard_id = 0; shard_id < this->num_shards_; ++shard_id) {
            boundary_count +=
                local_buckets_per_shard_per_table_[table_id][shard_id]
                                                  [bucket_id];
          }
          if (below_count + boundary_count >= evict_count) {
            threshold_bucket = bucket_id;
            found_threshold_bucket = true;
            break;
          }
          below_count += boundary_count;
        }
        if (found_threshold_bucket) {
          acc_count = evict_count;
          set_eviction_boundary(
              table_id,
              threshold_bucket,
              below_count,
              boundary_count,
              evict_count);
        } else {
          // The histogram can't cover the demand (it is rebuilt concurrently
          // with training updates); keep the top bucket rather than evicting
          // everything.
          acc_count = below_count - boundary_count;
          set_eviction_boundary(table_id, num_buckets_ - 1, 0, 0, 0);
        }

        double threshold =
            threshold_bucket * threshold_calculation_bucket_stride_;
        thresholds_[table_id] = threshold;
        evict_modes_[table_id] = EvictMode::THRESHOLD;
      }
      LOG(INFO) << "[Dry Run Result]table " << table_id
                << " threshold: " << thresholds_[table_id]
                << " threshold bucket: " << threshold_bucket
                << " boundary evict fraction: "
                << boundary_evict_fractions_[table_id]
                << " planned evict count: " << acc_count
                << " target evict count: " << evict_count
                << " total count: " << total
                << " evict mode: " << to_string(evict_modes_[table_id]);

      for (int metric_table_id = 0; metric_table_id < num_tables_;
           ++metric_table_id) {
        this->metrics_.eviction_threshold_with_dry_run[metric_table_id] =
            thresholds_[metric_table_id];
      }
    }
  }

 private:
  enum class EvictMode {
    NONE, // no evict
    ONLY_ZERO, // only blocks in bucket 0 (score == 0) are considered for
               // eviction
    THRESHOLD // blocks with scores below the computed threshold will be
              // evicted
  };
  inline std::string to_string(EvictMode mode) {
    switch (mode) {
      case EvictMode::NONE:
        return "NONE";
      case EvictMode::ONLY_ZERO:
        return "ONLY_ZERO";
      case EvictMode::THRESHOLD:
        return "THRESHOLD";
    }
  }
  std::vector<EvictMode> evict_modes_;

  const int num_tables_ = static_cast<int>(this->sub_table_hash_cumsum_.size());
  const std::vector<double>& decay_rates_; // Decay rate for the block count.
  std::vector<double> thresholds_; // Threshold for eviction.
  // Rows in buckets below boundary_buckets_ are evicted; rows inside it are
  // evicted with probability boundary_evict_fractions_.
  std::vector<int64_t> boundary_buckets_;
  std::vector<double> boundary_evict_fractions_;
  // Seeded from the clock so that a restarted job does not repeat the salts,
  // and with them the keys spared, of its previous run.
  uint64_t round_count_{static_cast<uint64_t>(
      std::chrono::system_clock::now().time_since_epoch().count())};
  uint64_t round_salt_{0};
  // set_external_decay; decay_factor_ is the factor of the ongoing round,
  // pending_decay_factor_ that of the next one, set by decay_feature_scores.
  // external_decay_ and pending_decay_factor_ are guarded by mutex_.
  bool external_decay_{false};
  double pending_decay_factor_ = 1.0;
  std::atomic<double> decay_factor_{1.0};
  // The ongoing round decays by decay_factor_ rather than the per-table rates,
  // as decided when it started: set_external_decay can switch external_decay_
  // during it.
  std::atomic<bool> round_external_decay_{false};
  // The ongoing round only decays (apply_queued_decay).
  std::atomic<bool> decay_only_round_{false};
  // histogram_drift().
  std::atomic<int64_t> histogram_drift_{0};
  // The histogram_drift_ the last round logged, guarded by mutex_.
  int64_t logged_histogram_drift_{0};

  const std::vector<int64_t>&
      training_id_eviction_trigger_count_; // training id num for trigger
                                           // eviction.
  const std::vector<int64_t>&
      training_id_keep_count_; // target keep training id num per table after
                               // eviction.

  const std::vector<int64_t>& ttls_in_mins_; // Time-to-live for eviction.
  const std::vector<int8_t>& enable_eviction_for_feature_score_eviction_policy_;
  std::vector<std::vector<std::vector<size_t>>>
      local_buckets_per_shard_per_table_;
  std::vector<std::vector<size_t>> local_blocks_num_per_shard_per_table_;

  const double threshold_calculation_bucket_stride_; // stride for bucketing
  int num_buckets_; // number of buckets for threshold calculation
  // Opt-in: training keeps the histogram exact on every insert, score update,
  // decay and eviction instead of rebuilding it in each round's scan, which
  // counts twice every block inserted or rescored ahead of the scan cursor.
  // DramKVEmbeddingCache::set_rows_with_feature_score, which inserts during
  // paused rounds, requires it (counts_inserts_during_rounds).
  // Const like the members above, which already make the class unassignable.
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
  const bool incremental_histogram_ = [this] {
    const char* value = std::getenv("KVZCH_FS_INCREMENTAL_HISTOGRAM");
    return this->is_training_ && value != nullptr &&
        std::string_view(value) == "1";
  }();
};

template <typename weight_type>
class TimeBasedEvict : public FeatureEvict<weight_type> {
 public:
  TimeBasedEvict(
      SynchronizedShardedMap<int64_t, weight_type*>& kv_store,
      const std::vector<int64_t>& sub_table_hash_cumsum,
      const std::vector<int64_t>& ttls_in_mins,
      const std::optional<std::vector<int64_t>>& training_id_keep_count,
      int64_t interval_for_insufficient_eviction_s,
      int64_t interval_for_sufficient_eviction_s,
      int64_t interval_for_feature_statistics_decay_s,
      bool is_training,
      bool enable_ssd_writeback = false)
      : FeatureEvict<weight_type>(
            kv_store,
            sub_table_hash_cumsum,
            interval_for_insufficient_eviction_s,
            interval_for_sufficient_eviction_s,
            interval_for_feature_statistics_decay_s,
            is_training,
            enable_ssd_writeback),
        ttls_in_mins_(ttls_in_mins),
        total_training_id_keep_count_(get_total_training_id_keep_count(
            training_id_keep_count,
            sub_table_hash_cumsum.size())) {}

  void update_feature_statistics(weight_type* block) override {
    FixedBlockPool::update_timestamp(block);
  }

 protected:
  bool evict_block(weight_type* block, int sub_table_id, int /*shard_id*/)
      override {
    int64_t ttl = ttls_in_mins_[sub_table_id];
    if (ttl == 0) {
      // ttl = 0 means no eviction
      return false;
    }
    auto current_time = FixedBlockPool::current_timestamp();
    if (current_time - FixedBlockPool::get_timestamp(block) <= ttl * 60) {
      return false;
    }

    if (total_training_id_keep_count_ <= 0) {
      return true;
    }

    int64_t remaining = remaining_evict_count_.load();
    while (remaining > 0) {
      if (remaining_evict_count_.compare_exchange_weak(
              remaining, remaining - 1)) {
        return true;
      }
    }
    return false;
  }

  void compute_thresholds() override {
    if (total_training_id_keep_count_ <= 0) {
      return;
    }

    const auto total = static_cast<int64_t>(this->kv_store_.getNumRows()) +
        this->untracked_rows();
    remaining_evict_count_.store(
        std::max<int64_t>(
            static_cast<int64_t>(total) - total_training_id_keep_count_, 0));
  }

 private:
  static int64_t get_total_training_id_keep_count(
      const std::optional<std::vector<int64_t>>& training_id_keep_count,
      size_t num_tables) {
    if (!training_id_keep_count.has_value()) {
      return 0;
    }
    if (training_id_keep_count->size() != num_tables) {
      throw std::invalid_argument(
          "training_id_keep_count must have one value per table");
    }
    return std::accumulate(
        training_id_keep_count->begin(),
        training_id_keep_count->end(),
        int64_t{0},
        [](int64_t total, int64_t keep_count) {
          return total + std::max<int64_t>(keep_count, 0);
        });
  }

  std::vector<int64_t> ttls_in_mins_; // Time-to-live for eviction.
  // Aggregate floor across all tables, enforced against the total row count
  // (including non-evictable rows), so individual tables are not guaranteed
  // their own keep count.
  int64_t total_training_id_keep_count_;
  // Decremented in evict_block() before the caller confirms the erase, so a
  // round may keep slightly more than total_training_id_keep_count_ (never
  // fewer). Reset from the live row count each round, so this does not
  // accumulate.
  std::atomic<int64_t> remaining_evict_count_{0};
};

template <typename weight_type>
class TimeThresholdBasedEvict : public FeatureEvict<weight_type> {
 public:
  TimeThresholdBasedEvict(
      SynchronizedShardedMap<int64_t, weight_type*>& kv_store,
      const std::vector<int64_t>& sub_table_hash_cumsum,
      int64_t interval_for_insufficient_eviction_s,
      int64_t interval_for_sufficient_eviction_s,
      int64_t interval_for_feature_statistics_decay_s,
      bool is_training,
      bool enable_ssd_writeback = false)
      : FeatureEvict<weight_type>(
            kv_store,
            sub_table_hash_cumsum,
            interval_for_insufficient_eviction_s,
            interval_for_sufficient_eviction_s,
            interval_for_feature_statistics_decay_s,
            is_training,
            enable_ssd_writeback) {}

  void update_feature_statistics(weight_type* block) override {
    FixedBlockPool::update_timestamp(block);
  }

  void set_eviction_timestamp_threshold(uint32_t timestamp) {
    eviction_timestamp_threshold_ = timestamp;
  }

 protected:
  bool evict_block(weight_type* block, int /*sub_table_id*/, int /*shard_id*/)
      override {
    return FixedBlockPool::get_timestamp(block) < eviction_timestamp_threshold_;
  }

  std::atomic<uint32_t> eviction_timestamp_threshold_{0};
};

template <typename weight_type>
class TimeCounterBasedEvict : public FeatureEvict<weight_type> {
 public:
  TimeCounterBasedEvict(
      SynchronizedShardedMap<int64_t, weight_type*>& kv_store,
      const std::vector<int64_t>& sub_table_hash_cumsum,
      const std::vector<int64_t>& ttls_in_mins,
      const std::vector<double>& decay_rates,
      const std::vector<int64_t>& thresholds,
      int64_t interval_for_insufficient_eviction_s,
      int64_t interval_for_sufficient_eviction_s,
      int64_t interval_for_feature_statistics_decay_s,
      bool is_training,
      bool enable_ssd_writeback = false)
      : FeatureEvict<weight_type>(
            kv_store,
            sub_table_hash_cumsum,
            interval_for_insufficient_eviction_s,
            interval_for_sufficient_eviction_s,
            interval_for_feature_statistics_decay_s,
            is_training,
            enable_ssd_writeback),
        ttls_in_mins_(ttls_in_mins),
        decay_rates_(decay_rates),
        thresholds_(thresholds) {}

  void update_feature_statistics(weight_type* block) override {
    FixedBlockPool::update_timestamp(block);
    FixedBlockPool::update_count(block);
  }

 protected:
  bool evict_block(weight_type* block, int sub_table_id, int /*shard_id*/)
      override {
    int64_t ttl = ttls_in_mins_[sub_table_id];
    if (ttl == 0) {
      // ttl = 0 means no eviction
      return false;
    }
    double decay_rate = decay_rates_[sub_table_id];
    int64_t threshold = thresholds_[sub_table_id];
    if (threshold == 0) {
      // threshold = 0 means no eviction
      return false;
    }

    // Apply decay and check the count threshold and ttl.
    auto current_time = FixedBlockPool::current_timestamp();
    auto current_count = FixedBlockPool::get_count(block);
    current_count *= decay_rate;
    FixedBlockPool::set_count(block, current_count);
    return (current_time - FixedBlockPool::get_timestamp(block) > ttl * 60) &&
        (current_count < threshold);
  }

 private:
  const std::vector<int64_t>& ttls_in_mins_; // Time-to-live for eviction.
  const std::vector<double>& decay_rates_; // Decay rate for the block count.
  const std::vector<int64_t>& thresholds_; // Count threshold for eviction.
};

template <typename weight_type>
class L2WeightBasedEvict : public FeatureEvict<weight_type> {
 public:
  L2WeightBasedEvict(
      SynchronizedShardedMap<int64_t, weight_type*>& kv_store,
      const std::vector<int64_t>& sub_table_hash_cumsum,
      const std::vector<double>& thresholds,
      const std::vector<int64_t>& sub_table_dims,
      int64_t interval_for_insufficient_eviction_s,
      int64_t interval_for_sufficient_eviction_s,
      int64_t interval_for_feature_statistics_decay_s,
      bool is_training,
      bool enable_ssd_writeback = false)
      : FeatureEvict<weight_type>(
            kv_store,
            sub_table_hash_cumsum,
            interval_for_insufficient_eviction_s,
            interval_for_sufficient_eviction_s,
            interval_for_feature_statistics_decay_s,
            is_training,
            enable_ssd_writeback),
        thresholds_(thresholds),
        sub_table_dims_(sub_table_dims) {}

  void update_feature_statistics([[maybe_unused]] weight_type* block) override {
  }

 protected:
  bool evict_block(weight_type* block, int sub_table_id, int /*shard_id*/)
      override {
    size_t dimension = sub_table_dims_[sub_table_id];
    double threshold = thresholds_[sub_table_id];
    if (threshold == 0.0) {
      // threshold = 0 means no eviction
      return false;
    }
    auto l2weight = FixedBlockPool::get_l2weight(block, dimension);
    return l2weight < threshold;
  }

 private:
  const std::vector<double>& thresholds_; // L2 weight threshold for eviction.
  const std::vector<int64_t>& sub_table_dims_; // Embedding dimension
};

template <typename weight_type>
std::unique_ptr<FeatureEvict<weight_type>> create_feature_evict(
    c10::intrusive_ptr<FeatureEvictConfig> config,
    SynchronizedShardedMap<int64_t, weight_type*>& kv_store,
    const std::vector<int64_t>& sub_table_hash_cumsum,
    bool is_training = true,
    TestMode test_mode = TestMode::DISABLED) {
  switch (config->trigger_strategy_) {
    case EvictTriggerStrategy::BY_TIMESTAMP: {
      return std::make_unique<TimeBasedEvict<weight_type>>(
          kv_store,
          sub_table_hash_cumsum,
          config->ttls_in_mins_.value(),
          config->training_id_keep_count_,
          config->interval_for_insufficient_eviction_s_,
          config->interval_for_sufficient_eviction_s_,
          config->interval_for_feature_statistics_decay_s_,
          is_training,
          config->enable_ssd_writeback_);
    }

    case EvictTriggerStrategy::BY_COUNTER: {
      for (auto count_decay_rate : config->counter_decay_rates_.value()) {
        if (count_decay_rate <= 0 || count_decay_rate > 1) {
          throw std::invalid_argument(
              "count_decay_rate must be in range (0,1]");
        }
      }
      return std::make_unique<CounterBasedEvict<weight_type>>(
          kv_store,
          sub_table_hash_cumsum,
          config->counter_decay_rates_.value(),
          config->counter_thresholds_.value(),
          config->interval_for_insufficient_eviction_s_,
          config->interval_for_sufficient_eviction_s_,
          config->interval_for_feature_statistics_decay_s_,
          is_training,
          config->enable_ssd_writeback_,
          test_mode);
    }

    case EvictTriggerStrategy::BY_FEATURE_SCORE: {
      for (auto count_decay_rate :
           config->feature_score_counter_decay_rates_.value()) {
        if (count_decay_rate <= 0 || count_decay_rate > 1) {
          throw std::invalid_argument(
              "feature_score_counter_decay_rates_ must be in range (0,1]");
        }
      }
      return std::make_unique<FeatureScoreBasedEvict<weight_type>>(
          kv_store,
          sub_table_hash_cumsum,
          config->feature_score_counter_decay_rates_.value(),
          config->training_id_eviction_trigger_count_.value(),
          config->training_id_keep_count_.value(),
          config->ttls_in_mins_.value(),
          config->enable_eviction_for_feature_score_eviction_policy_.value(),
          config->threshold_calculation_bucket_stride_.value(),
          config->threshold_calculation_bucket_num_.value(),
          config->interval_for_insufficient_eviction_s_,
          config->interval_for_sufficient_eviction_s_,
          config->interval_for_feature_statistics_decay_s_,
          is_training,
          config->enable_ssd_writeback_,
          test_mode);
    }

    case EvictTriggerStrategy::BY_TIMESTAMP_AND_COUNTER: {
      for (auto count_decay_rate : config->counter_decay_rates_.value()) {
        if (count_decay_rate <= 0 || count_decay_rate > 1) {
          throw std::invalid_argument(
              "count_decay_rate must be in range (0,1]");
        }
      }
      return std::make_unique<TimeCounterBasedEvict<weight_type>>(
          kv_store,
          sub_table_hash_cumsum,
          config->ttls_in_mins_.value(),
          config->counter_decay_rates_.value(),
          config->counter_thresholds_.value(),
          config->interval_for_insufficient_eviction_s_,
          config->interval_for_sufficient_eviction_s_,
          config->interval_for_feature_statistics_decay_s_,
          is_training,
          config->enable_ssd_writeback_);
    }

    case EvictTriggerStrategy::BY_L2WEIGHT: {
      for (auto l2_weight_threshold : config->l2_weight_thresholds_.value()) {
        if (l2_weight_threshold < 0) {
          throw std::invalid_argument("l2_weight_threshold must be positive");
        }
      }
      for (auto embedding_dim : config->embedding_dims_.value()) {
        if (embedding_dim <= 0) {
          throw std::invalid_argument("embedding_dim must be positive");
        }
      }

      return std::make_unique<L2WeightBasedEvict<weight_type>>(
          kv_store,
          sub_table_hash_cumsum,
          config->l2_weight_thresholds_.value(),
          config->embedding_dims_.value(),
          config->interval_for_insufficient_eviction_s_,
          config->interval_for_sufficient_eviction_s_,
          config->interval_for_feature_statistics_decay_s_,
          is_training,
          config->enable_ssd_writeback_);
    }

    case EvictTriggerStrategy::BY_TIMESTAMP_THRESHOLD: {
      return std::make_unique<TimeThresholdBasedEvict<weight_type>>(
          kv_store,
          sub_table_hash_cumsum,
          config->interval_for_insufficient_eviction_s_,
          config->interval_for_sufficient_eviction_s_,
          config->interval_for_feature_statistics_decay_s_,
          is_training,
          config->enable_ssd_writeback_);
    }

    default:
      throw std::runtime_error("Unknown evict trigger strategy");
  }
}
} // namespace kv_mem
