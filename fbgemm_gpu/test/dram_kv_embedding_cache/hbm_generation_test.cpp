/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <ATen/ATen.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <fb303/ServiceData.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "deeplearning/fbgemm/fbgemm_gpu/src/dram_kv_embedding_cache/dram_kv_embedding_inference_wrapper.h"
#include "deeplearning/fbgemm/fbgemm_gpu/src/dram_kv_embedding_cache/dram_kv_inference_embedding.h"

DECLARE_int32(kv_embedding_table_log_lookup_stats_interval_secs);

namespace fbgemm_gpu {
namespace {

class Gate {
 public:
  void pause() {
    std::unique_lock<std::mutex> lock(mutex_);
    entered_ = true;
    changed_.notify_all();
    TORCH_CHECK(
        changed_.wait_for(
            lock, std::chrono::seconds(60), [&] { return released_; }),
        "Timed out at controlled backend gate");
  }

  bool wait_entered() {
    std::unique_lock<std::mutex> lock(mutex_);
    return changed_.wait_for(
        lock, std::chrono::seconds(60), [&] { return entered_; });
  }

  void release() {
    std::scoped_lock lock(mutex_);
    released_ = true;
    changed_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable changed_;
  bool entered_ = false;
  bool released_ = false;
};

struct ReleaseGate {
  std::shared_ptr<Gate> gate;
  ~ReleaseGate() {
    gate->release();
  }
};

class ControlledBackend : public kv_mem::DramKVInferenceEmbedding<uint8_t> {
 public:
  ControlledBackend()
      : DramKVInferenceEmbedding(
            72,
            0,
            0,
            c10::make_intrusive<kv_mem::FeatureEvictConfig>(
                3,
                4,
                0,
                0,
                std::nullopt,
                std::nullopt,
                std::nullopt,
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
                0),
            4,
            4,
            8,
            false,
            std::nullopt,
            at::tensor({0, 10000}, at::kLong),
            /*disable_random_init=*/true) {}

  void pause_next_read(const std::shared_ptr<Gate>& gate) {
    std::scoped_lock lock(control_mutex_);
    read_gate_ = gate;
  }

  void pause_next_write(const std::shared_ptr<Gate>& gate) {
    std::scoped_lock lock(control_mutex_);
    write_gates_.push_back(gate);
  }

  void fail_next_write() {
    std::scoped_lock lock(control_mutex_);
    fail_write_ = true;
  }

  folly::SemiFuture<std::vector<folly::Unit>> get_kv_db_async(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count) override {
    std::shared_ptr<Gate> gate;
    {
      std::scoped_lock lock(control_mutex_);
      gate = std::exchange(read_gate_, nullptr);
    }
    return DramKVInferenceEmbedding::get_kv_db_async(indices, weights, count)
        .deferValue([gate](std::vector<folly::Unit> result) {
          if (gate) {
            gate->pause();
          }
          return result;
        });
  }

  folly::SemiFuture<std::vector<folly::Unit>> inference_set_kv_db_async(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      std::optional<uint32_t> timestamp) override {
    std::shared_ptr<Gate> gate;
    bool fail;
    {
      std::scoped_lock lock(control_mutex_);
      if (!write_gates_.empty()) {
        gate = write_gates_.front();
        write_gates_.pop_front();
      }
      fail = std::exchange(fail_write_, false);
    }
    return DramKVInferenceEmbedding::inference_set_kv_db_async(
               indices, weights, count, timestamp)
        .deferValue([gate, fail](std::vector<folly::Unit> result) {
          if (gate) {
            gate->pause();
          }
          TORCH_CHECK(!fail, "Controlled failure after backend write");
          return result;
        });
  }

  void set_kv_db_sync(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      std::optional<uint32_t> timestamp) override {
    folly::coro::blockingWait(
        inference_set_kv_db_async(indices, weights, count, timestamp));
  }

  void trigger_feature_evict(std::optional<uint32_t> /*timestamp*/) override {
    TORCH_CHECK(!fail_evict_start, "Controlled eviction start failure");
  }

  void resume_ongoing_eviction(bool /*force_resume*/) override {}

  void set_disable_random_init(bool disable_random_init) override {
    ++disable_random_init_calls;
    DramKVInferenceEmbedding::set_disable_random_init(disable_random_init);
  }

  void wait_until_eviction_done() override {
    if (evict_gate) {
      evict_gate->pause();
    }
    const auto keys = at::tensor({evicted_key}, at::kLong);
    const auto rows = at::zeros({1, 72}, at::kByte);
    const auto count = at::tensor({1}, at::kLong);
    folly::coro::blockingWait(
        DramKVInferenceEmbedding::inference_set_kv_db_async(
            keys, rows, count, 1000));
    TORCH_CHECK(
        !fail_evict_completion, "Controlled eviction completion failure");
  }

  std::shared_ptr<Gate> evict_gate;
  std::atomic<int> disable_random_init_calls{0};
  int64_t evicted_key = 1;
  bool fail_evict_start = false;
  bool fail_evict_completion = false;

 private:
  std::mutex control_mutex_;
  std::shared_ptr<Gate> read_gate_;
  std::deque<std::shared_ptr<Gate>> write_gates_;
  bool fail_write_ = false;
};

// {keys, zero rows, backend keys, HBM unique keys, HBM unique hits} exported
// to fb303 so far, summed over devices.
std::vector<int64_t> exported_coverage() {
  const std::vector<std::string> names{
      "keys",
      "zero_rows",
      "backend_keys",
      "hbm_unique_keys",
      "hbm_unique_hits"};
  std::map<std::string, int64_t> counters;
  facebook::fb303::fbData->getCounters(counters);
  std::vector<int64_t> totals(names.size());
  for (const auto& [key, value] : counters) {
    if (!key.starts_with("fbgemm.kv_lookup.")) {
      continue;
    }
    for (size_t i = 0; i < names.size(); ++i) {
      if (key.ends_with("." + names[i] + ".sum")) {
        totals[i] += value;
      }
    }
  }
  return totals;
}

std::vector<int64_t> minus(
    const std::vector<int64_t>& after,
    const std::vector<int64_t>& before) {
  std::vector<int64_t> delta(after.size());
  for (size_t i = 0; i < after.size(); ++i) {
    delta[i] = after[i] - before[i];
  }
  return delta;
}

// Seeded random batches over the ids 0..2999. Multiples of 3 and -1 are absent;
// every other id stores stored_rows() of itself.
struct SeededIds {
  explicit SeededIds(uint32_t seed = 0) : random(seed) {}

  static at::Tensor stored_rows(const at::Tensor& keys) {
    return (keys.unsqueeze(1) * 7 + at::arange(72, at::kLong))
        .remainder(255)
        .add(1)
        .to(at::kByte);
  }

  void store(DramKVEmbeddingInferenceWrapper& wrapper) const {
    wrapper.set_embeddings(present_ids, stored_rows(present_ids), 1000);
  }

  // `count` ids drawn from `from` with replacement.
  at::Tensor draw(const at::Tensor& from, int64_t count) {
    std::uniform_int_distribution<int64_t> pick(0, from.numel() - 1);
    std::vector<int64_t> positions(count);
    for (auto& position : positions) {
      position = pick(random);
    }
    return from.index_select(0, at::tensor(positions, at::kLong));
  }

  // The 80-byte rows a lookup of `keys` returns: the stored bytes, zeros for
  // absent ids, and zero padding.
  at::Tensor expected_rows(const at::Tensor& keys) const {
    auto expected = at::zeros({keys.numel(), 80}, at::kByte);
    expected.narrow(1, 0, 72).copy_(stored_rows(keys).masked_fill_(
        at::isin(keys, present_ids).logical_not().unsqueeze(1), 0));
    return expected;
  }

  at::Tensor ids = at::arange(3000, at::kLong);
  at::Tensor present_ids = ids.masked_select(ids.remainder(3).ne(0));
  std::mt19937 random;
};

int64_t disabled_backends_gauge() {
  return facebook::fb303::fbData
      ->getCounterIfExists("fbgemm.kv_hbm_cache.disabled_backends")
      .value_or(0);
}

// Sets --kv_hbm_cache_admit_zero_rows for the caches created in scope, samples
// every admission, and restores both.
struct AdmitZeroRows {
  AdmitZeroRows() : saved_{FLAGS_kv_hbm_cache_admit_zero_rows} {
    FLAGS_kv_hbm_cache_admit_zero_rows = true;
    set_kv_lookup_coverage_sample_every_for_testing(1);
  }
  ~AdmitZeroRows() {
    FLAGS_kv_hbm_cache_admit_zero_rows = saved_;
    set_kv_lookup_coverage_sample_every_for_testing(16);
  }
  bool saved_;
};

// Sets --kv_hbm_cache_lookup_phase_timing and restores it.
struct LookupPhaseTiming {
  explicit LookupPhaseTiming(bool timed)
      : saved_{FLAGS_kv_hbm_cache_lookup_phase_timing} {
    FLAGS_kv_hbm_cache_lookup_phase_timing = timed;
  }
  ~LookupPhaseTiming() {
    FLAGS_kv_hbm_cache_lookup_phase_timing = saved_;
  }
  bool saved_;
};

// Lets the caches log their lookup stats once a second, and restores the
// interval.
struct LookupStatsEverySecond {
  LookupStatsEverySecond()
      : saved_{FLAGS_kv_embedding_table_log_lookup_stats_interval_secs} {
    FLAGS_kv_embedding_table_log_lookup_stats_interval_secs = 1;
  }
  ~LookupStatsEverySecond() {
    FLAGS_kv_embedding_table_log_lookup_stats_interval_secs = saved_;
  }
  int32_t saved_;
};

// Collects the INFO lines that contain `needle` while it is alive.
class InfoLines : public google::LogSink {
 public:
  explicit InfoLines(std::string needle) : needle_(std::move(needle)) {
    google::AddLogSink(this);
  }
  ~InfoLines() override {
    google::RemoveLogSink(this);
  }

  void send(
      google::LogSeverity severity,
      const char* /* full_filename */,
      const char* /* base_filename */,
      int /* line */,
      const struct ::tm* /* tm_time */,
      const char* message,
      size_t message_len) override {
    std::string text(message, message_len);
    if (severity == google::GLOG_INFO &&
        text.find(needle_) != std::string::npos) {
      std::scoped_lock lock(mutex_);
      lines_.push_back(std::move(text));
    }
  }

  std::vector<std::string> lines() const {
    std::scoped_lock lock(mutex_);
    return lines_;
  }

 private:
  const std::string needle_;
  mutable std::mutex mutex_;
  std::vector<std::string> lines_;
};

// Sets --kv_hbm_cache_rocm_fast_paths and restores it.
struct RocmFastPaths {
  RocmFastPaths() : saved_{FLAGS_kv_hbm_cache_rocm_fast_paths} {
    FLAGS_kv_hbm_cache_rocm_fast_paths = true;
  }
  ~RocmFastPaths() {
    FLAGS_kv_hbm_cache_rocm_fast_paths = saved_;
  }
  bool saved_;
};

class HbmGenerationTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    if (at::getNumGPUs() < 2) {
      GTEST_SKIP() << "Needs 2 GPUs";
    }
    // Disabled caches stay disabled unless a test opts into recovery.
    set_kv_hbm_cache_recover_interval_ms_for_testing(0);
    backend_ = std::make_shared<ControlledBackend>();
    full_ = make_wrapper(backend_);
    early_ = make_wrapper(backend_);
    write(full_, 1, 10);
    write(full_, 2, 11);
  }

  void TearDown() override {
    set_kv_hbm_cache_recover_interval_ms_for_testing(60000);
  }

  static std::shared_ptr<DramKVEmbeddingInferenceWrapper>
  make_unplanned_wrapper(const std::shared_ptr<ControlledBackend>& backend) {
    auto wrapper = std::make_shared<DramKVEmbeddingInferenceWrapper>(
        4, 0.0, 0.0, /*disable_random_init=*/true);
    wrapper->set_kv_backend(backend);
    wrapper->init_with_row_alignments({{10000, 128, 3}}, 1, 1, 8, std::nullopt);
    return wrapper;
  }

  std::shared_ptr<DramKVEmbeddingInferenceWrapper> make_wrapper(
      const std::shared_ptr<ControlledBackend>& backend) {
    auto wrapper = make_unplanned_wrapper(backend);
    wrapper->set_hbm_cache_rows(1024);
    wrapper->set_hbm_cache_fused_lookup(true);
    wrapper->set_hbm_cache_fused_admission(true);
    wrapper->set_hbm_cache_direct_output(GetParam());
    return wrapper;
  }

  static void write(
      const std::shared_ptr<DramKVEmbeddingInferenceWrapper>& wrapper,
      int64_t key,
      uint8_t value) {
    wrapper->set_embeddings(
        at::tensor({key}, at::kLong),
        at::full({1, 72}, value, at::kByte),
        1000);
  }

  static at::Tensor read(
      const std::shared_ptr<DramKVEmbeddingInferenceWrapper>& wrapper,
      int64_t key,
      int device) {
    return read_keys(wrapper, at::tensor({key, key}, at::kLong), device);
  }

  void write_backend(int64_t key, uint8_t value) {
    backend_->set_kv_db_sync(
        at::tensor({key}, at::kLong),
        at::full({1, 72}, value, at::kByte),
        at::tensor({1}, at::kLong),
        1000);
  }

  static at::Tensor read_keys(
      const std::shared_ptr<DramKVEmbeddingInferenceWrapper>& wrapper,
      const at::Tensor& keys,
      int device) {
    const c10::Device cuda(at::kCUDA, device);
    const c10::DeviceGuard guard(cuda);
    return wrapper->get_embeddings(keys.to(cuda)).cpu();
  }

  static void expect_rows(const at::Tensor& rows, uint8_t value) {
    EXPECT_TRUE(rows.narrow(1, 0, 72).eq(value).all().item<bool>());
    EXPECT_TRUE(rows.narrow(1, 72, 8).eq(0).all().item<bool>());
  }

  std::shared_ptr<ControlledBackend> backend_;
  std::shared_ptr<DramKVEmbeddingInferenceWrapper> full_;
  std::shared_ptr<DramKVEmbeddingInferenceWrapper> early_;
};

TEST_P(HbmGenerationTest, RejectsAdmissionAfterCompletedUpdate) {
  const auto keys = at::arange(40, at::kLong);
  full_->set_embeddings(keys, at::full({40, 72}, 10, at::kByte), 1000);
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read(gate);
  auto pending =
      std::async(std::launch::async, [&] { return read_keys(full_, keys, 0); });
  const ReleaseGate release{gate};
  ASSERT_TRUE(gate->wait_entered());
  early_->set_embeddings(keys, at::full({40, 72}, 20, at::kByte), 1000);
  gate->release();
  expect_rows(pending.get(), 10);
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[3], 40);
  EXPECT_EQ(full_->get_hbm_cache_fused_admission_stats()[0], 0);
  expect_rows(read_keys(full_, keys, 0), 20);
  // Without --kv_hbm_cache_rocm_fast_paths ROCm admits through the host path.
  EXPECT_EQ(
      full_->get_hbm_cache_fused_admission_stats()[1],
      at::detail::getCUDAHooks().hasROCM() ? 0 : 1);
  EXPECT_GT(full_->get_hbm_cache_stats()[2], 0);
  const auto admitted = full_->get_hbm_cache_stats()[2];
  expect_rows(read_keys(full_, keys, 0), 20);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
}

// With --kv_hbm_cache_rocm_fast_paths, direct output (with the parameter) and
// fused admission serve the stored rows to two pool streams on each GPU at
// once, on ROCm as on CUDA.
TEST_P(HbmGenerationTest, FastPathsServeEveryStreamAndGpu) {
  const RocmFastPaths rocm_fast_paths;
  const auto backend = std::make_shared<ControlledBackend>();
  std::vector<std::shared_ptr<DramKVEmbeddingInferenceWrapper>> wrappers;
  wrappers.reserve(2);
  for (int device = 0; device < 2; ++device) {
    auto wrapper = make_unplanned_wrapper(backend);
    wrapper->set_hbm_cache_rows(1024);
    wrapper->set_hbm_cache_fused_lookup(true);
    wrapper->set_hbm_cache_fused_admission(true);
    wrapper->set_hbm_cache_direct_output(GetParam());
    wrappers.push_back(std::move(wrapper));
  }
  SeededIds().store(*wrappers[0]);

  constexpr int kRounds = 8;
  std::vector<std::future<void>> threads;
  threads.reserve(4);
  for (int thread = 0; thread < 4; ++thread) {
    threads.push_back(std::async(std::launch::async, [&, thread] {
      const int device = thread / 2;
      const c10::StreamGuard stream_guard(
          c10::impl::VirtualGuardImpl(at::kCUDA).getStreamFromGlobalPool(
              c10::Device(at::kCUDA, device)));
      SeededIds batches(20261223 + thread);
      for (int round = 0; round < kRounds; ++round) {
        // 40 ids no lookup read before, so that every round admits more than
        // 32 rows, shuffled with 40 repeats of them or of ids every thread
        // reads. On even rounds a third of the latter are absent and two -1
        // keys come along; odd rounds have no absent id, so that direct
        // lookups admit them through the fused kernel too.
        const bool absent = round % 2 == 0;
        const auto fresh = batches.present_ids.narrow(
            0, 200 + (thread * kRounds + round) * 40, 40);
        const auto shared = absent ? batches.ids.narrow(0, 0, 300)
                                   : batches.present_ids.narrow(0, 0, 200);
        auto drawn =
            at::cat({fresh, batches.draw(at::cat({fresh, shared}), 40)});
        if (absent) {
          drawn = at::cat({drawn, at::full({2}, -1, at::kLong)});
        }
        std::vector<int64_t> order(drawn.numel());
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), batches.random);
        const auto keys = drawn.index_select(0, at::tensor(order, at::kLong));
        EXPECT_TRUE(
            at::equal(
                read_keys(wrappers[device], keys, device),
                batches.expected_rows(keys)))
            << "thread " << thread << " round " << round;
      }
    }));
  }
  for (auto& thread : threads) {
    thread.get();
  }

  for (int device = 0; device < 2; ++device) {
    const auto& wrapper = wrappers[device];
    EXPECT_EQ(
        wrapper->get_hbm_cache_device(), "cuda:" + std::to_string(device));
    EXPECT_GT(wrapper->get_hbm_cache_fused_admission_stats()[1], 0);
    EXPECT_EQ(wrapper->get_hbm_cache_direct_output_stats()[0] > 0, GetParam());
  }
}

// Without --kv_hbm_cache_rocm_fast_paths direct output on ROCm falls back to
// the other lookup.
TEST_P(HbmGenerationTest, DirectOutputServesCorrectRowsOnEveryGpu) {
  const auto stored = at::arange(40, at::kLong);
  full_->set_embeddings(
      stored,
      (stored + 1).to(at::kByte).unsqueeze(1).expand({40, 72}).contiguous(),
      1000);
  const auto keys = at::cat({stored.flip(0), stored.narrow(0, 0, 8)});
  auto expected = at::zeros({48, 80}, at::kByte);
  expected.narrow(1, 0, 72).copy_((keys + 1).to(at::kByte).unsqueeze(1));

  EXPECT_TRUE(read_keys(full_, keys, 0).equal(expected));
  EXPECT_TRUE(read_keys(full_, keys, 0).equal(expected));

  const bool rocm = at::detail::getCUDAHooks().hasROCM();
  const auto direct = full_->get_hbm_cache_direct_output_stats();
  EXPECT_EQ(direct[0] > 0, GetParam() && !rocm);
  EXPECT_EQ(direct[2] > 0, GetParam() && rocm);
  EXPECT_GT(full_->get_hbm_cache_stats()[0], 0);
}

// Without --kv_hbm_cache_lookup_phase_timing nothing is timed and the stats
// log has no call timing line; with it, the line averages the cached lookups
// of the window. Both serve the same rows and end with the same cache stats.
TEST_P(HbmGenerationTest, LookupPhaseTimingIsLoggedOnlyWithTheFlag) {
  const RocmFastPaths rocm_fast_paths;
  const auto stored = at::arange(100, 140, at::kLong);
  // The stored ids twice, then absent id 140 and -1.
  const auto keys =
      at::cat({stored, stored.flip(0), at::tensor({140, -1}, at::kLong)});
  auto expected = at::zeros({keys.numel(), 80}, at::kByte);
  expected.narrow(0, 0, 80).narrow(1, 0, 72).copy_(
      (keys.narrow(0, 0, 80) + 1).to(at::kByte).unsqueeze(1));
  std::vector<std::vector<int64_t>> stats;
  for (const bool timed : {false, true}) {
    SCOPED_TRACE(timed ? "timed" : "untimed");
    const LookupPhaseTiming phase_timing(timed);
    auto backend = std::make_shared<ControlledBackend>();
    auto wrapper = make_wrapper(backend);
    wrapper->set_embeddings(
        stored,
        (stored + 1).to(at::kByte).unsqueeze(1).expand({40, 72}).contiguous(),
        1000);
    // The first lookup admits the stored ids, the second hits them.
    EXPECT_TRUE(read_keys(wrapper, keys, 0).equal(expected));
    EXPECT_TRUE(read_keys(wrapper, keys, 0).equal(expected));

    const InfoLines stats_lines("window unique-key hit rate");
    const InfoLines timing_lines("window call timing");
    {
      const LookupStatsEverySecond log_stats;
      std::this_thread::sleep_for(std::chrono::milliseconds(1100));
      // Its probe logs the stats of the two lookups above.
      EXPECT_TRUE(read_keys(wrapper, keys, 0).equal(expected));
    }
    EXPECT_EQ(stats_lines.lines().size(), 1);
    const auto lines = timing_lines.lines();
    if (timed) {
      ASSERT_EQ(lines.size(), 1);
      EXPECT_NE(lines[0].find(" calls=2 "), std::string::npos) << lines[0];
      // The phases sum nanoseconds, so however short the probes are, their
      // average is positive.
      const std::string probe = " avg_us probe=";
      const auto position = lines[0].find(probe);
      ASSERT_NE(position, std::string::npos) << lines[0];
      EXPECT_GT(std::stod(lines[0].substr(position + probe.size())), 0.0)
          << lines[0];
    } else {
      EXPECT_TRUE(lines.empty());
    }
    stats.push_back(wrapper->get_hbm_cache_stats());
  }
  EXPECT_EQ(stats[0], stats[1]);
}

// Seeded random batches of repeated, cached, uncached and absent ids, read
// through the fast paths (direct output, or the fused lookup, with fused
// admission) and through the sorted lookup with host admission: every round
// returns the same rows, and both caches hit, miss, admit and reject the same
// keys. With --kv_hbm_cache_rocm_fast_paths the fast paths run on ROCm too.
TEST_P(HbmGenerationTest, FastPathsMatchTheSortedLookupAndHostAdmission) {
  const RocmFastPaths rocm_fast_paths;
  SeededIds seeded(20261217);
  const auto make = [&](bool fast) {
    auto backend = std::make_shared<ControlledBackend>();
    auto wrapper = make_unplanned_wrapper(backend);
    wrapper->set_hbm_cache_rows(1024);
    wrapper->set_hbm_cache_fused_lookup(fast);
    wrapper->set_hbm_cache_fused_admission(fast);
    wrapper->set_hbm_cache_direct_output(fast && GetParam());
    seeded.store(*wrapper);
    return std::make_pair(backend, wrapper);
  };
  const auto [fast_backend, fast] = make(true);
  const auto [sorted_backend, sorted] = make(false);
  const auto cached = seeded.draw(seeded.present_ids, 700);
  const auto mixed = at::cat(
      {seeded.draw(at::cat({cached, seeded.ids}), 800),
       at::full({3}, -1, at::kLong)});
  // More distinct ids than the 1024 slots in the last batch, so it evicts.
  const std::vector<at::Tensor> batches{
      cached, mixed, mixed.flip(0), seeded.draw(seeded.present_ids, 2000)};

  for (size_t round = 0; round < batches.size(); ++round) {
    const auto& keys = batches[round];
    const auto expected = seeded.expected_rows(keys);
    EXPECT_TRUE(at::equal(read_keys(fast, keys, 0), expected)) << round;
    EXPECT_TRUE(at::equal(read_keys(sorted, keys, 0), expected)) << round;
    EXPECT_EQ(fast->get_hbm_cache_stats(), sorted->get_hbm_cache_stats())
        << round;
  }

  const auto fused = fast->get_hbm_cache_fused_admission_stats();
  EXPECT_GT(fused[1], 0);
  EXPECT_EQ(fused[6], 0);
  const auto direct = fast->get_hbm_cache_direct_output_stats();
  EXPECT_EQ(direct[0], GetParam() ? static_cast<int64_t>(batches.size()) : 0);
  EXPECT_EQ(direct[2], 0);
  EXPECT_EQ(sorted->get_hbm_cache_fused_admission_stats()[0], 0);
  EXPECT_EQ(sorted->get_hbm_cache_direct_output_stats()[0], 0);
}

TEST_P(HbmGenerationTest, LoaderShapedWriteInvalidatesLiveCache) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(early_, 1, 1), 10);
  full_->set_embeddings(
      at::tensor({1}, at::kLong).reshape({1, 1}),
      at::full({1, 72}, 20, at::kByte),
      1000);
  expect_rows(read(full_, 1, 0), 20);
  expect_rows(read(early_, 1, 1), 20);
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
}

// Invalidation probes a large write in chunks; keys in the first and last
// chunk are both invalidated.
TEST_P(HbmGenerationTest, LargeWriteInvalidatesKeysOfEveryChunk) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  auto keys = at::full({200000}, 3, at::kLong);
  keys[0] = 1;
  keys[-1] = 2;
  full_->set_embeddings(keys, at::full({200000, 72}, 20, at::kByte), 1000);
  expect_rows(read(full_, 1, 0), 20);
  expect_rows(read(full_, 2, 0), 20);
}

TEST_P(HbmGenerationTest, LoadAllocatedCacheIsTheOnlyCacheOfItsTable) {
  full_->allocate_hbm_cache(c10::Device(at::kCUDA, 0));
  EXPECT_NE(full_->get_hbm_cache_data_ptr(), 0);

  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(early_, 1, 0), 10);
  EXPECT_EQ(full_->get_hbm_cache_data_ptr(), early_->get_hbm_cache_data_ptr());
  EXPECT_THROW(read(early_, 1, 1), c10::Error);
  EXPECT_THROW(
      early_->allocate_hbm_cache(c10::Device(at::kCUDA, 1)), c10::Error);
}

TEST_P(HbmGenerationTest, AllocationAdoptingALazyCacheStaysExclusive) {
  expect_rows(read(full_, 1, 0), 10);
  full_->allocate_hbm_cache(c10::Device(at::kCUDA, 0));
  EXPECT_THROW(read(early_, 1, 1), c10::Error);

  auto backend = std::make_shared<ControlledBackend>();
  auto first = make_wrapper(backend);
  auto second = make_wrapper(backend);
  read(first, 1, 0);
  read(second, 1, 1);
  EXPECT_THROW(
      first->allocate_hbm_cache(c10::Device(at::kCUDA, 0)), c10::Error);
}

TEST_P(HbmGenerationTest, SharedCacheNeedsOneLookupRowWidth) {
  expect_rows(read(full_, 1, 0), 10);
  // 120 INT4 values plus scale and bias are 68 bytes; they pad to the same
  // 80-byte CUDA row as the fixture's 72-byte rows.
  auto narrower = std::make_shared<DramKVEmbeddingInferenceWrapper>(
      4, 0.0, 0.0, /*disable_random_init=*/true);
  narrower->set_kv_backend(backend_);
  narrower->init_with_row_alignments({{10000, 120, 3}}, 1, 1, 8, std::nullopt);
  narrower->set_hbm_cache_rows(1024);
  EXPECT_THROW(read(narrower, 1, 0), c10::Error);
}

TEST_P(HbmGenerationTest, LookupWidthMismatchIsAReuseMismatch) {
  expect_rows(read(full_, 1, 0), 10);
  auto narrower = std::make_shared<DramKVEmbeddingInferenceWrapper>(
      4, 0.0, 0.0, /*disable_random_init=*/true);
  narrower->set_kv_backend(backend_);
  narrower->init_with_row_alignments({{10000, 120, 3}}, 1, 1, 8, std::nullopt);
  narrower->set_hbm_cache_rows(1024);

  const auto mismatch =
      narrower->hbm_cache_reuse_mismatch(c10::Device(at::kCUDA, 0));
  ASSERT_TRUE(mismatch.has_value());
  EXPECT_NE(mismatch->find("68-byte rows"), std::string::npos);
  EXPECT_FALSE(
      early_->hbm_cache_reuse_mismatch(c10::Device(at::kCUDA, 0)).has_value());
}

TEST_P(HbmGenerationTest, RebindingTheSameBackendReappliesDisableRandomInit) {
  const auto calls = backend_->disable_random_init_calls.load();
  full_->set_kv_backend(backend_);
  EXPECT_EQ(backend_->disable_random_init_calls.load(), calls + 1);
}

TEST_P(HbmGenerationTest, PaddedRowsMustBeZeroPastTheStorageWidth) {
  auto padded = at::zeros({1, 80}, at::kByte);
  padded.narrow(1, 0, 72).fill_(30);
  full_->set_embeddings(at::tensor({3}, at::kLong), padded, 1000);
  expect_rows(read(full_, 3, 0), 30);

  padded.narrow(1, 72, 8).fill_(1);
  EXPECT_THROW(
      full_->set_embeddings(at::tensor({3}, at::kLong), padded, 1000),
      c10::Error);
}

// A table without planned HBM cache rows stores CUDA-padded rows only when the
// padding is all zero; other wider rows are rejected as on trunk.
TEST_P(HbmGenerationTest, OnlyAServingShardPlannedWithoutRowsTakesZeroPadding) {
  auto padded = at::zeros({1, 80}, at::kByte);
  padded.narrow(1, 0, 72).fill_(30);

  auto unplanned =
      make_unplanned_wrapper(std::make_shared<ControlledBackend>());
  EXPECT_THROW(
      unplanned->set_embeddings(at::tensor({3}, at::kLong), padded, 1000),
      c10::Error);

  auto no_rows = make_unplanned_wrapper(std::make_shared<ControlledBackend>());
  no_rows->set_hbm_cache_rows(0);
  no_rows->set_embeddings(at::tensor({3}, at::kLong), padded, 1000);
  expect_rows(read(no_rows, 3, 0), 30);

  padded.narrow(1, 72, 8).fill_(1);
  EXPECT_THROW(
      no_rows->set_embeddings(at::tensor({3}, at::kLong), padded, 1000),
      c10::Error);
  EXPECT_THROW(
      no_rows->set_embeddings(
          at::tensor({3}, at::kLong), at::zeros({1, 96}, at::kByte), 1000),
      c10::Error);
}

TEST_P(HbmGenerationTest, FailedSnapshotOfBackendWithoutCachesIsNotCounted) {
  auto unplanned =
      make_unplanned_wrapper(std::make_shared<ControlledBackend>());
  const auto before = disabled_backends_gauge();
  const auto failed_load = [&] {
    auto snapshot = unplanned->begin_snapshot_update();
    throw std::runtime_error("Controlled snapshot load failure");
  };
  EXPECT_THROW(failed_load(), std::runtime_error);
  EXPECT_EQ(disabled_backends_gauge(), before);
}

TEST_P(HbmGenerationTest, UncachedBackendEvictsWithoutTheEvictionLock) {
  auto backend = std::make_shared<ControlledBackend>();
  auto first = make_unplanned_wrapper(backend);
  auto second = make_unplanned_wrapper(backend);
  backend->evict_gate = std::make_shared<Gate>();
  const ReleaseGate release{backend->evict_gate};
  auto waiting =
      std::async(std::launch::async, [&] { first->wait_evict_completion(); });
  ASSERT_TRUE(backend->evict_gate->wait_entered());

  auto evicting =
      std::async(std::launch::async, [&] { second->trigger_evict(1000); });
  EXPECT_EQ(
      evicting.wait_for(std::chrono::seconds(10)), std::future_status::ready);
  backend->evict_gate->release();
  waiting.get();
  evicting.get();
}

TEST_P(HbmGenerationTest, DisabledBackendsAreExportedToFb303) {
  expect_rows(read(full_, 1, 0), 10);
  const auto before = disabled_backends_gauge();
  backend_->fail_evict_start = true;
  EXPECT_THROW(full_->trigger_evict(1000), c10::Error);
  backend_->fail_evict_start = false;
  EXPECT_EQ(disabled_backends_gauge(), before + 1);
  EXPECT_TRUE(full_->recover_hbm_caches());
}

TEST_P(HbmGenerationTest, RowsTheBackendSkipsAreZero) {
  // A host fetch leaves non-zero bytes in the pinned pool.
  expect_rows(read(full_, 2, 0), 11);
  for (const int64_t key : {-1, -2}) {
    expect_rows(read(full_, key, 0), 0);
    expect_rows(read(full_, key, 0), 0);
  }
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], 1);
}

// The registry does not keep a cache alive: it is freed with the last wrapper
// that uses it, even while its backend lives on, e.g. bound to a table that
// has no planned rows.
TEST_P(HbmGenerationTest, CacheIsFreedWithTheLastWrapperThatUsesIt) {
  auto backend = std::make_shared<ControlledBackend>();
  const auto unplanned = make_unplanned_wrapper(backend);
  const c10::Device cuda(at::kCUDA, 0);
  auto planned = make_wrapper(backend);
  auto sharing = make_wrapper(backend);
  planned->allocate_hbm_cache(cuda);
  expect_rows(read(sharing, 1, 0), 0);
  EXPECT_EQ(
      planned->get_hbm_cache_data_ptr(), sharing->get_hbm_cache_data_ptr());

  planned.reset();
  EXPECT_TRUE(unplanned->hbm_cache_reuse_mismatch(cuda).has_value());
  sharing.reset();
  EXPECT_EQ(unplanned->hbm_cache_reuse_mismatch(cuda), std::nullopt);
}

TEST_P(HbmGenerationTest, FootprintCoversRowsTagsAndLru) {
  EXPECT_EQ(
      full_->hbm_cache_footprint_bytes(),
      1024 * (full_->get_cuda_row_bytes() + 2 * sizeof(int64_t)));
}

// Rows sized from a byte budget are whole 32-way sets whose footprint fits it.
TEST(HbmCacheSizingTest, RowsForBytesAreTheWholeSetsThatFit) {
  constexpr int64_t kRowBytes = 80;
  constexpr int64_t kSetBytes = 32 * (kRowBytes + 2 * sizeof(int64_t));
  EXPECT_EQ(
      DramKVEmbeddingInferenceWrapper::hbm_cache_rows_for_bytes(
          3 * kSetBytes, kRowBytes),
      96);
  EXPECT_EQ(
      DramKVEmbeddingInferenceWrapper::hbm_cache_rows_for_bytes(
          4 * kSetBytes - 1, kRowBytes),
      96);
  EXPECT_EQ(
      DramKVEmbeddingInferenceWrapper::hbm_cache_rows_for_bytes(
          kSetBytes - 1, kRowBytes),
      0);
  EXPECT_EQ(
      DramKVEmbeddingInferenceWrapper::hbm_cache_bytes_for_rows(96, kRowBytes),
      3 * kSetBytes);
  EXPECT_EQ(
      DramKVEmbeddingInferenceWrapper::hbm_cache_bytes_for_rows(16, kRowBytes),
      kSetBytes);
}

// A cache sized from a byte budget, larger than the planned 1024 rows, serves
// the backend's rows and hits on the second read.
TEST_P(HbmGenerationTest, CacheSizedFromBytesServesItsRows) {
  const auto backend = std::make_shared<ControlledBackend>();
  auto wrapper = make_unplanned_wrapper(backend);
  const auto rows = DramKVEmbeddingInferenceWrapper::hbm_cache_rows_for_bytes(
      8 << 20, wrapper->get_cuda_row_bytes());
  ASSERT_GT(rows, 1024);
  wrapper->set_hbm_cache_rows(rows);
  wrapper->set_hbm_cache_direct_output(GetParam());
  wrapper->allocate_hbm_cache(c10::Device(at::kCUDA, 0));
  EXPECT_EQ(wrapper->get_hbm_cache_rows(), rows);
  EXPECT_EQ(
      wrapper->hbm_cache_footprint_bytes(),
      rows * (wrapper->get_cuda_row_bytes() + 2 * sizeof(int64_t)));
  // 64 distinct positive ids up to about 1e13, out of order.
  const auto keys = at::arange(1, 65, at::kLong)
                        .mul(6151)
                        .remainder(9973)
                        .mul(1'000'000'007LL);
  wrapper->set_embeddings(keys, at::full({64, 72}, 9, at::kByte), 1000);

  expect_rows(read_keys(wrapper, keys, 0), 9);
  const auto hits = wrapper->get_hbm_cache_stats()[0];
  expect_rows(read_keys(wrapper, keys, 0), 9);

  EXPECT_EQ(wrapper->get_hbm_cache_stats()[0], hits + 64);
}

TEST_P(HbmGenerationTest, InvalidatesBothMethodsAndCards) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(early_, 1, 1), 10);
  const auto address0 = full_->get_hbm_cache_data_ptr();
  const auto address1 = early_->get_hbm_cache_data_ptr();
  EXPECT_NE(address0, address1);
  write(early_, 1, 20);
  expect_rows(read(full_, 1, 0), 20);
  expect_rows(read(early_, 1, 1), 20);
  EXPECT_EQ(
      full_->get_hbm_cache_generation_stats()[0],
      early_->get_hbm_cache_generation_stats()[0]);
  EXPECT_GT(full_->get_hbm_cache_stats()[4], 0);
  EXPECT_GT(early_->get_hbm_cache_stats()[4], 0);
}

TEST_P(HbmGenerationTest, OverlappingWritersKeepCacheBypassed) {
  expect_rows(read(full_, 1, 0), 10);
  auto first_gate = std::make_shared<Gate>();
  auto second_gate = std::make_shared<Gate>();
  backend_->pause_next_write(first_gate);
  backend_->pause_next_write(second_gate);
  auto first = std::async(std::launch::async, [&] { write(full_, 1, 20); });
  const ReleaseGate release_first{first_gate};
  ASSERT_TRUE(first_gate->wait_entered());
  auto second = std::async(std::launch::async, [&] { write(early_, 2, 21); });
  const ReleaseGate release_second{second_gate};
  ASSERT_TRUE(second_gate->wait_entered());
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 2);
  const auto admitted = full_->get_hbm_cache_stats()[2];
  expect_rows(read(full_, 1, 0), 20);
  first_gate->release();
  first.get();
  EXPECT_EQ(early_->get_hbm_cache_generation_stats()[1], 1);
  expect_rows(read(full_, 2, 0), 21);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
  second_gate->release();
  second.get();
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
  expect_rows(read(full_, 1, 0), 20);
  expect_rows(read(early_, 2, 1), 21);
  EXPECT_GT(full_->get_hbm_cache_generation_stats()[2], 0);
}

TEST_P(HbmGenerationTest, FailedWriteClearsRowsAndReleasesWriter) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(early_, 1, 1), 10);
  backend_->fail_next_write();
  EXPECT_THROW(write(early_, 1, 20), c10::Error);
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
  expect_rows(read(full_, 1, 0), 20);
  expect_rows(read(early_, 1, 1), 20);
}

TEST_P(HbmGenerationTest, VersionedWriteInvalidatesCache) {
  expect_rows(read(full_, 1, 0), 10);
  early_->set_embeddings_with_value_versions(
      at::tensor({1}, at::kLong),
      at::full({1, 72}, 20, at::kByte),
      1000,
      at::tensor({1}, at::kLong),
      1,
      1);
  expect_rows(read(full_, 1, 0), 20);
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
}

TEST_P(HbmGenerationTest, EvictionGuardLastsThroughCompletion) {
  expect_rows(read(full_, 1, 0), 10);
  backend_->evict_gate = std::make_shared<Gate>();
  full_->trigger_evict(1000);
  auto pending =
      std::async(std::launch::async, [&] { early_->wait_evict_completion(); });
  const ReleaseGate release{backend_->evict_gate};
  ASSERT_TRUE(backend_->evict_gate->wait_entered());
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 1);
  const auto admitted = full_->get_hbm_cache_stats()[2];
  expect_rows(read(full_, 1, 0), 10);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
  backend_->evict_gate->release();
  pending.get();
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
  expect_rows(read(full_, 1, 0), 0);
}

TEST_P(HbmGenerationTest, FailedEvictionStartReleasesWriterAndBypassesCache) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(early_, 1, 1), 10);
  backend_->fail_evict_start = true;
  EXPECT_THROW(full_->trigger_evict(1000), c10::Error);
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
  write(early_, 1, 20);
  const auto admitted = full_->get_hbm_cache_stats()[2];
  expect_rows(read(full_, 1, 0), 20);
  expect_rows(read(early_, 1, 1), 20);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
}

TEST_P(HbmGenerationTest, FailedEvictionCompletionNeverUsesStaleRows) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(early_, 1, 1), 10);
  full_->trigger_evict(1000);
  backend_->fail_evict_completion = true;
  EXPECT_THROW(early_->wait_evict_completion(), c10::Error);
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
  const auto admitted = full_->get_hbm_cache_stats()[2];
  expect_rows(read(full_, 1, 0), 0);
  expect_rows(read(early_, 1, 1), 0);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
}

TEST_P(HbmGenerationTest, DisabledCachesAreClearedAndReenabled) {
  expect_rows(read(full_, 1, 0), 10);
  const auto gauge = disabled_backends_gauge();
  backend_->fail_evict_start = true;
  EXPECT_THROW(full_->trigger_evict(1000), c10::Error);
  backend_->fail_evict_start = false;
  ASSERT_TRUE(early_->hbm_cache_disabled());
  EXPECT_EQ(disabled_backends_gauge(), gauge + 1);
  // A write the caches never saw: recovery must not serve the cached row.
  write_backend(1, 20);
  const auto admitted = full_->get_hbm_cache_stats()[2];
  expect_rows(read(full_, 1, 0), 20);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);

  EXPECT_TRUE(early_->recover_hbm_caches());

  EXPECT_FALSE(full_->hbm_cache_disabled());
  EXPECT_EQ(disabled_backends_gauge(), gauge);
  expect_rows(read(full_, 1, 0), 20);
  EXPECT_GT(full_->get_hbm_cache_stats()[2], admitted);
  const auto hits = full_->get_hbm_cache_stats()[0];
  expect_rows(read(full_, 1, 0), 20);
  EXPECT_GT(full_->get_hbm_cache_stats()[0], hits);
}

TEST_P(HbmGenerationTest, RecoveryWaitsForWritersAndRunsFromLookups) {
  expect_rows(read(full_, 1, 0), 10);
  backend_->fail_evict_start = true;
  EXPECT_THROW(full_->trigger_evict(1000), c10::Error);
  backend_->fail_evict_start = false;
  ASSERT_TRUE(full_->hbm_cache_disabled());
  backend_->evict_gate = std::make_shared<Gate>();
  full_->trigger_evict(1000);
  auto pending =
      std::async(std::launch::async, [&] { early_->wait_evict_completion(); });
  {
    const ReleaseGate release{backend_->evict_gate};
    ASSERT_TRUE(backend_->evict_gate->wait_entered());
    EXPECT_FALSE(full_->recover_hbm_caches());
    EXPECT_TRUE(full_->hbm_cache_disabled());
    backend_->evict_gate->release();
    pending.get();
  }
  // Off in this fixture: lookups leave the caches disabled.
  read(full_, 2, 0);
  EXPECT_TRUE(full_->hbm_cache_disabled());
  set_kv_hbm_cache_recover_interval_ms_for_testing(1);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  expect_rows(read(full_, 2, 0), 11);
  EXPECT_FALSE(full_->hbm_cache_disabled());
}

TEST_P(HbmGenerationTest, ReplacementKeepsInflightReadOnOriginalBackend) {
  auto replacement_backend = std::make_shared<ControlledBackend>();
  auto replacement = make_wrapper(replacement_backend);
  write(replacement, 1, 20);
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read(gate);
  auto pending =
      std::async(std::launch::async, [&] { return read(full_, 1, 0); });
  const ReleaseGate release{gate};
  ASSERT_TRUE(gate->wait_entered());
  full_->set_kv_backend(replacement_backend);
  gate->release();
  expect_rows(pending.get(), 10);
  expect_rows(read(full_, 1, 0), 20);
  expect_rows(read(full_, 1, 0), 20);
  expect_rows(read(early_, 1, 1), 10);
}

TEST_P(HbmGenerationTest, SnapshotGuardLastsBetweenChunksOnBothCards) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(early_, 1, 1), 10);
  auto snapshot = full_->begin_snapshot_update();
  const auto admitted = full_->get_hbm_cache_stats()[2];
  write_backend(1, 20);
  expect_rows(read(full_, 1, 0), 20);
  expect_rows(read(early_, 1, 1), 20);
  write(early_, 2, 21);
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 1);
  expect_rows(read(full_, 2, 0), 21);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
  snapshot->complete();
  snapshot.reset();
  expect_rows(read(full_, 1, 0), 20);
  expect_rows(read(early_, 1, 1), 20);
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
  EXPECT_GT(full_->get_hbm_cache_stats()[2], admitted);
}

TEST_P(HbmGenerationTest, SnapshotFailureBypassesUntilSuccessfulSnapshot) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(early_, 1, 1), 10);
  const auto failed_load = [&] {
    auto snapshot = full_->begin_snapshot_update();
    write_backend(1, 20);
    throw std::runtime_error("Controlled snapshot load failure");
  };
  EXPECT_THROW(failed_load(), std::runtime_error);
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
  const auto admitted = full_->get_hbm_cache_stats()[2];
  expect_rows(read(full_, 1, 0), 20);
  expect_rows(read(early_, 1, 1), 20);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
  auto replacement = early_->begin_snapshot_update();
  write_backend(1, 30);
  replacement->complete();
  replacement.reset();
  expect_rows(read(full_, 1, 0), 30);
  expect_rows(read(early_, 1, 1), 30);
  EXPECT_GT(full_->get_hbm_cache_stats()[2], admitted);
}

TEST_P(HbmGenerationTest, OverlappingSuccessCannotClearSnapshotFailure) {
  expect_rows(read(full_, 1, 0), 10);
  auto first = full_->begin_snapshot_update();
  auto second = early_->begin_snapshot_update();
  write_backend(1, 20);
  first.reset();
  EXPECT_EQ(early_->get_hbm_cache_generation_stats()[1], 1);
  second->complete();
  second.reset();
  const auto admitted = full_->get_hbm_cache_stats()[2];
  expect_rows(read(full_, 1, 0), 20);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
  auto recovery = full_->begin_snapshot_update();
  write_backend(1, 30);
  recovery->complete();
  recovery.reset();
  expect_rows(read(full_, 1, 0), 30);
  EXPECT_GT(full_->get_hbm_cache_stats()[2], admitted);
}

TEST_P(HbmGenerationTest, SnapshotFailureIsReportedAsDisabled) {
  expect_rows(read(full_, 1, 0), 10);
  const auto before = disabled_backends_gauge();
  const auto failed_load = [&] {
    auto snapshot = full_->begin_snapshot_update();
    write_backend(1, 20);
    throw std::runtime_error("Controlled snapshot load failure");
  };
  EXPECT_THROW(failed_load(), std::runtime_error);
  const auto gauge = disabled_backends_gauge();
  EXPECT_EQ(gauge, before + 1);
  EXPECT_FALSE(early_->recover_hbm_caches());

  auto replacement = early_->begin_snapshot_update();
  replacement->complete();
  replacement.reset();

  EXPECT_EQ(disabled_backends_gauge(), gauge - 1);
  EXPECT_TRUE(early_->recover_hbm_caches());
}

TEST_P(HbmGenerationTest, SnapshotGuardSurvivesBackendReplacement) {
  auto replacement_backend = std::make_shared<ControlledBackend>();
  auto replacement = make_wrapper(replacement_backend);
  write(replacement, 1, 20);
  auto snapshot = full_->begin_snapshot_update();
  full_->set_kv_backend(replacement_backend);
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
  EXPECT_EQ(early_->get_hbm_cache_generation_stats()[1], 1);
  snapshot->complete();
  snapshot.reset();
  EXPECT_EQ(early_->get_hbm_cache_generation_stats()[1], 0);
  expect_rows(read(full_, 1, 0), 20);
  expect_rows(read(early_, 1, 1), 10);
}

TEST_P(HbmGenerationTest, SnapshotBeginRejectsInflightMissAdmission) {
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read(gate);
  auto pending =
      std::async(std::launch::async, [&] { return read(full_, 1, 0); });
  const ReleaseGate release{gate};
  ASSERT_TRUE(gate->wait_entered());
  auto snapshot = early_->begin_snapshot_update();
  write_backend(1, 20);
  snapshot->complete();
  snapshot.reset();
  gate->release();
  expect_rows(pending.get(), 10);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], 0);
  expect_rows(read(full_, 1, 0), 20);
}

TEST_P(HbmGenerationTest, SnapshotGuardSharesOwnerBetweenMethods) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(early_, 1, 0), 10);
  EXPECT_EQ(full_->get_hbm_cache_data_ptr(), early_->get_hbm_cache_data_ptr());
  auto snapshot = early_->begin_snapshot_update();
  const auto admitted = full_->get_hbm_cache_stats()[2];
  write_backend(1, 20);
  expect_rows(read(full_, 1, 0), 20);
  EXPECT_EQ(early_->get_hbm_cache_stats()[2], admitted);
  snapshot->complete();
  snapshot.reset();
  expect_rows(read(early_, 1, 0), 20);
  EXPECT_EQ(full_->get_hbm_cache_data_ptr(), early_->get_hbm_cache_data_ptr());
  EXPECT_GT(full_->get_hbm_cache_stats()[2], admitted);
}

TEST_P(HbmGenerationTest, AbsentIdsAreNotAdmitted) {
  const auto keys = at::tensor({1, 5}, at::kLong);
  for (int i = 0; i < 2; ++i) {
    const auto rows = read_keys(full_, keys, 0);
    expect_rows(rows.narrow(0, 0, 1), 10);
    expect_rows(rows.narrow(0, 1, 1), 0);
  }

  const std::vector<int64_t> expected_policy{0, 2};
  EXPECT_EQ(full_->get_hbm_cache_admission_policy_stats(), expected_policy);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], 1);
}

TEST_P(HbmGenerationTest, AbsentIdIsServedAndAdmittedAfterDelta) {
  const auto keys = at::tensor({5, 5}, at::kLong);
  expect_rows(read_keys(full_, keys, 0), 0);

  write(early_, 5, 30);
  expect_rows(read_keys(full_, keys, 0), 30);
  const auto admitted = full_->get_hbm_cache_stats()[2];
  const auto hits = full_->get_hbm_cache_stats()[0];
  expect_rows(read_keys(full_, keys, 0), 30);

  EXPECT_EQ(admitted, 1);
  EXPECT_GT(full_->get_hbm_cache_stats()[0], hits);
  EXPECT_EQ(full_->get_hbm_cache_admission_policy_stats()[1], 1);
}

TEST_P(HbmGenerationTest, AbsentIdsHitTheirCachedZeroRowsWithTheFlag) {
  const AdmitZeroRows admit_zero_rows;
  const auto keys = at::tensor({1, 5}, at::kLong);
  read_keys(full_, keys, 0);
  const auto before = full_->get_hbm_cache_stats();

  const auto rows = read_keys(full_, keys, 0);

  expect_rows(rows.narrow(0, 0, 1), 10);
  expect_rows(rows.narrow(0, 1, 1), 0);
  const auto after = full_->get_hbm_cache_stats();
  EXPECT_EQ(after[0] - before[0], 2);
  EXPECT_EQ(after[1], before[1]);
  EXPECT_EQ(full_->get_hbm_cache_admission_policy_stats()[1], 0);
  EXPECT_EQ(full_->get_hbm_cache_zero_row_stats()[0], 1);
}

// Present and absent ids, repeated, read through a cache with the flag and
// one without: every round returns the same bytes, and with the flag the
// absent ids stop missing after the first round.
TEST_P(HbmGenerationTest, ZeroRowCacheReturnsTheSameRowsAsTheDefault) {
  const auto ids = at::arange(96, at::kLong);
  const auto present = ids.remainder(2).eq(1);
  const auto present_ids = ids.masked_select(present);
  const auto present_rows =
      present_ids.remainder(250).add(1).to(at::kByte).unsqueeze(1).expand(
          {present_ids.numel(), 72});
  const auto keys =
      at::cat({ids, ids.flip(0), at::tensor({7, 8, 7}, at::kLong)});
  const auto make = [&] {
    auto backend = std::make_shared<ControlledBackend>();
    auto wrapper = make_wrapper(backend);
    wrapper->set_embeddings(present_ids, present_rows.contiguous(), 1000);
    // Creates the cache.
    read_keys(wrapper, at::tensor({7}, at::kLong), 0);
    return std::make_pair(backend, wrapper);
  };
  const auto [default_backend, without] = make();
  const AdmitZeroRows admit_zero_rows;
  const auto [zero_row_backend, with] = make();
  auto expected = at::zeros({keys.numel(), 80}, at::kByte);
  for (int64_t i = 0; i < keys.numel(); ++i) {
    const auto key = keys[i].item<int64_t>();
    if (key % 2 == 1) {
      expected[i].narrow(0, 0, 72).fill_(key % 250 + 1);
    }
  }

  for (int round = 0; round < 3; ++round) {
    const auto misses = with->get_hbm_cache_stats()[1];
    const auto default_rows = read_keys(without, keys, 0);
    const auto zero_row_rows = read_keys(with, keys, 0);
    EXPECT_TRUE(at::equal(default_rows, expected)) << round;
    EXPECT_TRUE(at::equal(zero_row_rows, default_rows)) << round;
    if (round > 0) {
      EXPECT_EQ(with->get_hbm_cache_stats()[1], misses) << round;
    }
  }
  // Without the flag the absent ids miss in every round.
  EXPECT_EQ(without->get_hbm_cache_admission_policy_stats()[1], 3 * 48);
  EXPECT_EQ(with->get_hbm_cache_admission_policy_stats()[1], 0);
  EXPECT_EQ(with->get_hbm_cache_zero_row_stats()[0], 48);
}

// A fill gives an absent id its first row without the write guard; its cached
// zero row must not outlive the fill, also when a lookup that read the zero
// row admits it while the fill or a delta lands.
TEST_P(HbmGenerationTest, WriteRacingAZeroRowAdmissionLeavesNoStaleZero) {
  const AdmitZeroRows admit_zero_rows;
  const auto fill = [&](int64_t key, uint8_t value) {
    full_->fill_new_embeddings(
        at::tensor({key}, at::kLong), at::full({1, 72}, value, at::kByte));
  };
  const auto delta = [&](int64_t key, uint8_t value) {
    write(early_, key, value);
  };
  const std::vector<std::function<void(int64_t, uint8_t)>> writes{fill, delta};
  int64_t key = 5;
  for (const auto& write_row : writes) {
    expect_rows(read(full_, key, 0), 0);
    write_row(key, 40);
    expect_rows(read(full_, key, 0), 40);

    ++key;
    auto gate = std::make_shared<Gate>();
    backend_->pause_next_read(gate);
    auto pending = std::async(
        std::launch::async, [&, key] { return read(full_, key, 0); });
    const ReleaseGate release{gate};
    ASSERT_TRUE(gate->wait_entered());
    write_row(key, 41);
    gate->release();
    expect_rows(pending.get(), 0);
    expect_rows(read(full_, key, 0), 41);
    expect_rows(read(full_, key, 0), 41);
    ++key;
  }
}

TEST_P(HbmGenerationTest, KeyMinusOneNeverMatchesInvalidatedSlots) {
  // Fill every set, then invalidate the rows so each empty way keeps the bytes
  // of the key it last held.
  const auto keys = at::arange(1, 4097, at::kLong);
  for (int64_t key = 1; key <= 4096; ++key) {
    write_backend(key, 7);
  }
  read_keys(full_, keys, 0);
  early_->set_embeddings(keys, at::full({4096, 72}, 9, at::kByte), 1000);
  expect_rows(read(full_, -1, 0), 0);
  expect_rows(read(full_, -1, 0), 0);
}

TEST_P(HbmGenerationTest, InvalidatedSlotIsReusedBeforeLiveRows) {
  auto backend = std::make_shared<ControlledBackend>();
  auto wrapper = make_unplanned_wrapper(backend);
  // One set of 32 ways: every key competes for the same slots.
  wrapper->set_hbm_cache_rows(32);
  wrapper->set_hbm_cache_direct_output(GetParam());
  wrapper->set_embeddings(
      at::arange(33, at::kLong), at::full({33, 72}, 20, at::kByte), 1000);
  read_keys(wrapper, at::arange(32, at::kLong), 0);
  read_keys(wrapper, at::tensor({5}, at::kLong), 0);
  write(wrapper, 5, 30);
  read_keys(wrapper, at::tensor({32}, at::kLong), 0);
  const auto before = wrapper->get_hbm_cache_stats();

  read_keys(
      wrapper,
      at::cat({at::arange(5, at::kLong), at::arange(6, 32, at::kLong)}),
      0);

  const auto after = wrapper->get_hbm_cache_stats();
  EXPECT_EQ(after[0] - before[0], 31);
  EXPECT_EQ(after[1], before[1]);
}

TEST_P(HbmGenerationTest, ReportsLookupCoverage) {
  if (GetParam()) {
    GTEST_SKIP() << "Direct output reports unique misses only";
  }
  set_kv_lookup_coverage_sample_every_for_testing(1);
  flush_kv_lookup_coverage();
  const auto before = exported_coverage();
  const auto keys = at::tensor({1, 1, 3}, at::kLong);
  full_->get_embeddings(keys);
  read_keys(full_, keys, 0);
  read_keys(full_, at::tensor({1, 1}, at::kLong), 0);
  flush_kv_lookup_coverage();
  set_kv_lookup_coverage_sample_every_for_testing(16);

  // {keys, zero rows, backend keys, HBM unique keys, HBM unique hits} summed
  // over a CPU lookup, a cold CUDA lookup and a warm CUDA lookup.
  const std::vector<int64_t> expected{3 + 3 + 2, 1 + 1, 3 + 3, 2 + 1, 1};
  EXPECT_EQ(minus(exported_coverage(), before), expected);
}

TEST_P(HbmGenerationTest, SamplesDeviceCoverageAndScalesIt) {
  if (GetParam()) {
    GTEST_SKIP() << "Direct output reports unique misses only";
  }
  // Warm the cache so every sampled lookup sees the same counts.
  const auto keys = at::tensor({1, 1, 3}, at::kLong);
  read_keys(full_, keys, 0);
  set_kv_lookup_coverage_sample_every_for_testing(4);
  flush_kv_lookup_coverage();
  const auto before = exported_coverage();
  for (int i = 0; i < 8; ++i) {
    read_keys(full_, keys, 0);
  }
  flush_kv_lookup_coverage();
  set_kv_lookup_coverage_sample_every_for_testing(16);

  // Host counts are exact. Two of the eight lookups compute the device counts,
  // each scaled by 4: key 3 is a zero row, which is never cached, so it is
  // one zero row and one backend key per lookup.
  const std::vector<int64_t> expected{8 * 3, 2 * 4 * 1, 2 * 4 * 1, 8 * 2, 8};
  EXPECT_EQ(minus(exported_coverage(), before), expected);
}

TEST_P(HbmGenerationTest, SamplesEachWrapperAtTheSameRate) {
  if (GetParam()) {
    GTEST_SKIP() << "Direct output reports unique misses only";
  }
  // Two tables looked up alternately on one thread: only full_'s lookups have
  // a zero row (key 3) and a backend key, early_'s key is a cached hit.
  const auto full_keys = at::tensor({1, 1, 3}, at::kLong);
  const auto early_keys = at::tensor({1}, at::kLong);
  read_keys(full_, full_keys, 0);
  read_keys(early_, early_keys, 0);
  set_kv_lookup_coverage_sample_every_for_testing(4);
  flush_kv_lookup_coverage();
  const auto before = exported_coverage();
  for (int i = 0; i < 8; ++i) {
    read_keys(full_, full_keys, 0);
    read_keys(early_, early_keys, 0);
  }
  flush_kv_lookup_coverage();
  set_kv_lookup_coverage_sample_every_for_testing(16);

  // Each wrapper computes the device counts on 2 of its 8 lookups, scaled by
  // 4, so full_'s zero row and backend key count 2 x 4 x 1 whatever the
  // interleaving. Host counts are exact.
  const std::vector<int64_t> expected{
      8 * 3 + 8 * 1, 2 * 4 * 1, 2 * 4 * 1, 8 * 2 + 8 * 1, 8 * 1 + 8 * 1};
  EXPECT_EQ(minus(exported_coverage(), before), expected);
}

// A KV table without a planned HBM cache (any table not declared
// KV_ZCH_GPU_BUCKET_WISE) keeps trunk behavior even when other tables in the
// process have caches and export coverage.
TEST_P(HbmGenerationTest, TableWithoutPlannedRowsHasNoCacheAndNoCoverage) {
  auto backend = std::make_shared<ControlledBackend>();
  auto unplanned = make_unplanned_wrapper(backend);
  write(unplanned, 1, 10);
  flush_kv_lookup_coverage();
  const auto before = exported_coverage();
  for (int i = 0; i < 2; ++i) {
    expect_rows(read(unplanned, 1, 0), 10);
  }
  unplanned->get_embeddings(at::tensor({1}, at::kLong));
  flush_kv_lookup_coverage();

  EXPECT_EQ(unplanned->get_hbm_cache_device(), "");
  EXPECT_EQ(unplanned->get_hbm_cache_stats(), std::vector<int64_t>(5, 0));
  EXPECT_EQ(unplanned->hbm_cache_footprint_bytes(), 0);
  EXPECT_EQ(minus(exported_coverage(), before), std::vector<int64_t>(5, 0));
}

// Writes of a table without a planned HBM cache take the trunk path: the
// backend's write guards are untouched while it has no HBM cache.
TEST_P(HbmGenerationTest, TableWithoutPlannedRowsWritesWithoutCacheGuards) {
  auto backend = std::make_shared<ControlledBackend>();
  auto unplanned = make_unplanned_wrapper(backend);
  const auto before = unplanned->get_hbm_cache_generation_stats();

  write(unplanned, 1, 10);
  unplanned->set_embeddings(
      at::tensor({2}, at::kLong), at::full({1, 72}, 11, at::kByte));

  EXPECT_EQ(unplanned->get_hbm_cache_generation_stats(), before);
  expect_rows(read(unplanned, 2, 0), 11);
  try {
    unplanned->set_embeddings(
        at::tensor({3}, at::kLong), at::full({1, 96}, 12, at::kByte));
    ADD_FAILURE() << "An over-wide row must be rejected";
  } catch (const c10::Error& e) {
    EXPECT_NE(
        std::string(e.what()).find(
            "Embedding update row is wider than KV storage"),
        std::string::npos);
  }
}

// A table without a planned cache that shares a backend with one that has a
// cache still guards that backend's caches on writes.
TEST_P(HbmGenerationTest, TableWithoutPlannedRowsGuardsASharedCachedBackend) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 1, 0), 10);
  auto unplanned = make_unplanned_wrapper(backend_);
  const auto generation = full_->get_hbm_cache_generation_stats()[0];

  write(unplanned, 1, 20);

  EXPECT_GT(full_->get_hbm_cache_generation_stats()[0], generation);
  expect_rows(read(full_, 1, 0), 20);
}

// Models a compact SSD backend: snapshot rows written while staging stay
// invisible until trigger_feature_evict publishes them as the only live rows.
class StagedBackend : public ControlledBackend {
 public:
  // Pauses the next write before it reaches the store.
  std::shared_ptr<Gate> write_gate;
  // Pauses the next key check, e.g. a snapshot guard's sweep.
  std::shared_ptr<Gate> contains_gate;

  // Whether the backend names the keys its publishes drop.
  std::atomic<bool> reports_dropped_keys{true};
  std::atomic<int> dropped_key_requests{0};
  std::atomic<int64_t> last_dropped_key_limit{0};

  void begin_staging() {
    std::scoped_lock lock(mutex_);
    staging_ = true;
    staged_.clear();
    ++started_;
    collecting_ = std::exchange(requested_, false);
  }

  void abort_staging() {
    std::scoped_lock lock(mutex_);
    staging_ = false;
    staged_.clear();
  }

  folly::SemiFuture<std::vector<folly::Unit>> inference_set_kv_db_async(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count,
      std::optional<uint32_t> timestamp) override {
    if (auto gate = std::exchange(write_gate, nullptr)) {
      gate->pause();
    }
    const auto keys = indices.reshape({-1});
    {
      std::scoped_lock lock(mutex_);
      for (int64_t i = 0; i < keys.numel(); ++i) {
        const auto key = keys[i].item<int64_t>();
        if (staging_ && timestamp) {
          staged_[key] = weights[i].clone();
        } else {
          live_.insert(key);
        }
      }
      if (staging_ && timestamp) {
        return folly::makeSemiFuture(std::vector<folly::Unit>{});
      }
    }
    return ControlledBackend::inference_set_kv_db_async(
        indices, weights, count, timestamp);
  }

  void trigger_feature_evict(std::optional<uint32_t> /*timestamp*/) override {
    std::scoped_lock lock(mutex_);
    staging_ = false;
    std::vector<int64_t> dropped;
    for (const auto key : live_) {
      if (!staged_.contains(key)) {
        write_live(key, at::zeros({72}, at::kByte));
        dropped.push_back(key);
      }
    }
    if (collecting_) {
      published_[started_] = std::move(dropped);
    }
    live_.clear();
    for (const auto& [key, row] : staged_) {
      write_live(key, row);
      live_.insert(key);
    }
    staged_.clear();
  }

  void wait_until_eviction_done() override {}

  std::optional<at::Tensor> contains_keys(const at::Tensor& indices) override {
    if (auto gate = std::exchange(contains_gate, nullptr)) {
      gate->pause();
    }
    std::scoped_lock lock(mutex_);
    auto present = at::zeros({indices.numel()}, at::kBool);
    for (int64_t i = 0; i < indices.numel(); ++i) {
      present[i] = live_.contains(indices[i].item<int64_t>());
    }
    return present;
  }

  std::optional<int64_t> request_dropped_keys(int64_t max_keys) override {
    std::scoped_lock lock(mutex_);
    ++dropped_key_requests;
    last_dropped_key_limit = max_keys;
    if (!reports_dropped_keys || staging_) {
      return std::nullopt;
    }
    requested_ = true;
    return started_ + 1;
  }

  std::optional<at::Tensor> take_published_snapshot_dropped_keys(
      int64_t token) override {
    std::scoped_lock lock(mutex_);
    const auto it = published_.find(token);
    if (it == published_.end()) {
      return std::nullopt;
    }
    auto keys = at::tensor(it->second, at::kLong);
    published_.erase(it);
    return keys;
  }

  // Writes a live row without staging it or touching any HBM cache.
  void write_live_row(int64_t key, uint8_t value) {
    std::scoped_lock lock(mutex_);
    write_live(key, at::full({72}, value, at::kByte));
    live_.insert(key);
  }

 private:
  void write_live(int64_t key, const at::Tensor& row) {
    // Skips ControlledBackend's override so staged rows reach live storage.
    folly::coro::blockingWait(
        // NOLINTNEXTLINE(bugprone-parent-virtual-call)
        DramKVInferenceEmbedding::inference_set_kv_db_async(
            at::tensor({key}, at::kLong),
            row.reshape({1, -1}),
            at::tensor({1}, at::kLong),
            1000));
  }

  mutable std::mutex mutex_;
  bool staging_ = false;
  std::set<int64_t> live_;
  std::map<int64_t, at::Tensor> staged_;
  int64_t started_ = 0;
  bool requested_ = false;
  bool collecting_ = false;
  std::map<int64_t, std::vector<int64_t>> published_;
};

// Sets --kv_hbm_cache_invalidate_dropped_keys_only and restores it.
struct InvalidateDroppedKeysOnly {
  explicit InvalidateDroppedKeysOnly(bool enabled)
      : saved_{FLAGS_kv_hbm_cache_invalidate_dropped_keys_only} {
    FLAGS_kv_hbm_cache_invalidate_dropped_keys_only = enabled;
  }
  ~InvalidateDroppedKeysOnly() {
    FLAGS_kv_hbm_cache_invalidate_dropped_keys_only = saved_;
    set_kv_hbm_cache_dropped_chunk_keys_for_testing(1 << 16);
  }
  bool saved_;
};

// Sets --kv_hbm_cache_sweep_absent_off_lock and restores it.
struct SweepAbsentOffLock {
  SweepAbsentOffLock() : saved_{FLAGS_kv_hbm_cache_sweep_absent_off_lock} {
    FLAGS_kv_hbm_cache_sweep_absent_off_lock = true;
  }
  ~SweepAbsentOffLock() {
    FLAGS_kv_hbm_cache_sweep_absent_off_lock = saved_;
  }
  bool saved_;
};

// Pauses post-snapshot sweeps at their hook until released, and clears the
// hook when it goes out of scope.
struct PausedSweep {
  PausedSweep() {
    set_kv_hbm_cache_sweep_hook_for_testing([gate = gate] { gate->pause(); });
  }
  ~PausedSweep() {
    gate->release();
    set_kv_hbm_cache_sweep_hook_for_testing({});
  }
  std::shared_ptr<Gate> gate = std::make_shared<Gate>();
};

// Restores the default, serving cached rows while a snapshot publishes.
struct ServeDuringPublish {
  explicit ServeDuringPublish(bool enabled) {
    set_kv_hbm_cache_serve_during_publish(enabled);
  }
  ~ServeDuringPublish() {
    set_kv_hbm_cache_serve_during_publish(true);
  }
};

class ServedSnapshotTest : public HbmGenerationTest {
 protected:
  void SetUp() override {
    HbmGenerationTest::SetUp();
    if (IsSkipped()) {
      return;
    }
    staged_ = std::make_shared<StagedBackend>();
    full_ = make_wrapper(staged_);
    early_ = make_wrapper(staged_);
    full_->set_values_immutable(true);
    write(full_, 1, 10);
    write(full_, 2, 11);
  }

  std::unique_ptr<KVBackendSnapshotGuard> begin_staged_snapshot() {
    auto snapshot = full_->begin_snapshot_update();
    staged_->begin_staging();
    return snapshot;
  }

  void publish(std::unique_ptr<KVBackendSnapshotGuard> snapshot) {
    publish_without_ending(*snapshot);
  }

  void publish_without_ending(KVBackendSnapshotGuard& snapshot) {
    full_->trigger_evict(1000);
    full_->wait_evict_completion();
    snapshot.complete();
  }

  int64_t hits() {
    return full_->get_hbm_cache_stats()[0];
  }

  // A publish gives rows to an absent id and to an id the snapshot stored as
  // an all-zero row, both cached as zero rows; lookups during and after it
  // serve the new rows.
  void expect_publish_replaces_cached_zero_rows(
      int64_t zero_row_sweeps,
      int64_t skipped_sweeps) {
    write(full_, 3, 0);
    expect_rows(read(full_, 3, 0), 0);
    expect_rows(read(full_, 5, 0), 0);
    const auto hits_before = hits();
    expect_rows(read(full_, 3, 0), 0);
    expect_rows(read(full_, 5, 0), 0);
    ASSERT_EQ(hits(), hits_before + 2);
    auto snapshot = begin_staged_snapshot();
    write(early_, 1, 10);
    write(early_, 2, 11);
    write(early_, 3, 33);
    write(early_, 5, 35);

    full_->trigger_evict(1000);
    expect_rows(read(full_, 3, 0), 33);
    expect_rows(read(full_, 5, 0), 35);
    full_->wait_evict_completion();
    snapshot->complete();
    snapshot.reset();

    expect_rows(read(full_, 3, 0), 33);
    expect_rows(read(full_, 5, 0), 35);
    const auto stats = full_->get_hbm_cache_zero_row_stats();
    EXPECT_EQ(stats[1], zero_row_sweeps);
    EXPECT_EQ(stats[2], skipped_sweeps);
  }

  std::shared_ptr<StagedBackend> staged_;
};

TEST_P(ServedSnapshotTest, CachedRowsServeWhileSnapshotIsStaged) {
  expect_rows(read(full_, 1, 0), 10);
  auto snapshot = begin_staged_snapshot();
  write(early_, 1, 10);
  write(early_, 3, 12);
  const auto hits_before = hits();

  expect_rows(read(full_, 1, 0), 10);

  EXPECT_EQ(hits(), hits_before + 1);
  expect_rows(read(full_, 3, 0), 0);
  publish(std::move(snapshot));
}

TEST_P(ServedSnapshotTest, TableWithoutImmutableValuesBypassesWhileStaged) {
  full_->set_values_immutable(false);
  expect_rows(read(full_, 1, 0), 10);
  auto snapshot = begin_staged_snapshot();
  const auto hits_before = hits();

  expect_rows(read(full_, 1, 0), 10);

  EXPECT_EQ(hits(), hits_before);
  publish(std::move(snapshot));
}

TEST_P(ServedSnapshotTest, PublicationInvalidatesKeysTheSnapshotDropped) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  auto snapshot = begin_staged_snapshot();
  write(early_, 1, 10);

  publish(std::move(snapshot));

  const auto hits_before = hits();
  expect_rows(read(full_, 1, 0), 10);
  EXPECT_EQ(hits(), hits_before + 1);
  expect_rows(read(full_, 2, 0), 0);
  const std::vector<int64_t> expected_sweep{1, 2, 1};
  const auto sweep = full_->get_hbm_cache_snapshot_sweep_stats();
  EXPECT_EQ(
      std::vector<int64_t>(sweep.begin(), sweep.begin() + 3), expected_sweep);
}

// Lookups proceed while a sweep sorts and checks the cached keys, which it does
// after it releases the cache lock.
TEST_P(ServedSnapshotTest, LookupsDoNotWaitForASweepToSortAndCheckKeys) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  auto snapshot = begin_staged_snapshot();
  write(early_, 1, 10);
  const PausedSweep paused;
  auto publication =
      std::async(std::launch::async, [&] { publish(std::move(snapshot)); });
  ASSERT_TRUE(paused.gate->wait_entered());

  auto lookup = std::async(std::launch::async, [&] {
    const auto hits_before = hits();
    expect_rows(read(full_, 1, 0), 10);
    return hits() - hits_before;
  });
  ASSERT_EQ(
      lookup.wait_for(std::chrono::seconds(30)), std::future_status::ready)
      << "a lookup waited for the paused sweep";
  EXPECT_EQ(lookup.get(), 1);

  paused.gate->release();
  publication.get();
  expect_rows(read(full_, 2, 0), 0);
  const auto sweep = full_->get_hbm_cache_snapshot_sweep_stats();
  EXPECT_EQ(sweep[0], 1);
  EXPECT_EQ(sweep[2], 1);
}

// A key the snapshot dropped but the backend has again by the time the sweep
// checks it keeps its cached row; a key read while the sweep runs is served
// from the backend and not admitted before the guard ends.
TEST_P(ServedSnapshotTest, KeyBackInTheBackendDuringASweepKeepsItsCachedRow) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  auto snapshot = begin_staged_snapshot();
  write(early_, 1, 10);
  const PausedSweep paused;
  auto publication =
      std::async(std::launch::async, [&] { publish(std::move(snapshot)); });
  ASSERT_TRUE(paused.gate->wait_entered());
  staged_->write_live_row(2, 11);
  staged_->write_live_row(3, 12);
  const auto rejected_before = full_->get_hbm_cache_generation_stats()[3];
  expect_rows(read(full_, 3, 0), 12);
  EXPECT_GT(full_->get_hbm_cache_generation_stats()[3], rejected_before);

  paused.gate->release();
  publication.get();
  EXPECT_EQ(full_->get_hbm_cache_snapshot_sweep_stats()[2], 0);
  const auto hits_before = hits();
  expect_rows(read(full_, 2, 0), 11);
  EXPECT_EQ(hits(), hits_before + 1);
  expect_rows(read(full_, 3, 0), 12);
}

TEST_P(ServedSnapshotTest, CachedKeysTheSnapshotDroppedAreInvalidated) {
  const InvalidateDroppedKeysOnly dropped_only(true);
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  auto snapshot = begin_staged_snapshot();
  EXPECT_EQ(staged_->dropped_key_requests, 1);
  write(early_, 1, 10);

  publish(std::move(snapshot));

  const auto sweep = full_->get_hbm_cache_snapshot_sweep_stats();
  EXPECT_EQ(sweep[0], 0);
  EXPECT_EQ(sweep[2], 1);
  EXPECT_EQ(sweep[4], 1);
  expect_rows(read(full_, 2, 0), 0);
  const auto hits_before = hits();
  expect_rows(read(full_, 1, 0), 10);
  EXPECT_EQ(hits(), hits_before + 1);
}

TEST_P(ServedSnapshotTest, CachedKeysTheSnapshotKeptStayCached) {
  const InvalidateDroppedKeysOnly dropped_only(true);
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  auto snapshot = begin_staged_snapshot();
  write(early_, 1, 10);
  write(early_, 2, 11);
  write(early_, 3, 12);

  publish(std::move(snapshot));

  const auto sweep = full_->get_hbm_cache_snapshot_sweep_stats();
  EXPECT_EQ(sweep[0], 0);
  EXPECT_EQ(sweep[2], 0);
  EXPECT_EQ(sweep[4], 1);
  const auto hits_before = hits();
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  EXPECT_EQ(hits(), hits_before + 2);
  expect_rows(read(full_, 3, 0), 12);
}

// The request is capped at the cache's slots: past them a sweep is cheaper.
TEST_P(ServedSnapshotTest, DroppedKeyRequestIsCappedAtTheCacheSlots) {
  const InvalidateDroppedKeysOnly dropped_only(true);
  expect_rows(read(full_, 1, 0), 10);
  auto snapshot = begin_staged_snapshot();
  EXPECT_EQ(staged_->dropped_key_requests, 1);
  // make_wrapper's 1024 cache rows.
  EXPECT_EQ(staged_->last_dropped_key_limit, 1024);
  publish(std::move(snapshot));
}

// A backend with no HBM cache has nothing to invalidate, so its guard asks
// for no dropped keys.
TEST_P(ServedSnapshotTest, BackendWithoutACacheRequestsNoDroppedKeys) {
  const InvalidateDroppedKeysOnly dropped_only(true);
  auto bare = std::make_shared<StagedBackend>();
  auto wrapper = make_unplanned_wrapper(bare);
  wrapper->set_values_immutable(true);

  const auto snapshot = wrapper->begin_snapshot_update();

  EXPECT_EQ(bare->dropped_key_requests, 0);
}

TEST_P(ServedSnapshotTest, BackendThatCannotNameDroppedKeysIsSwept) {
  const InvalidateDroppedKeysOnly dropped_only(true);
  staged_->reports_dropped_keys = false;
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  auto snapshot = begin_staged_snapshot();
  write(early_, 1, 10);

  publish(std::move(snapshot));

  const auto sweep = full_->get_hbm_cache_snapshot_sweep_stats();
  EXPECT_EQ(sweep[0], 1);
  EXPECT_EQ(sweep[2], 1);
  EXPECT_EQ(sweep[4], 0);
  expect_rows(read(full_, 2, 0), 0);
}

// Lookups proceed between the chunks of a dropped-key invalidation.
TEST_P(ServedSnapshotTest, DroppedKeyInvalidationLocksOneChunkAtATime) {
  const InvalidateDroppedKeysOnly dropped_only(true);
  set_kv_hbm_cache_dropped_chunk_keys_for_testing(1);
  write(full_, 3, 12);
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  expect_rows(read(full_, 3, 0), 12);
  auto snapshot = begin_staged_snapshot();
  write(early_, 1, 10);
  const PausedSweep paused;
  auto publication =
      std::async(std::launch::async, [&] { publish(std::move(snapshot)); });
  ASSERT_TRUE(paused.gate->wait_entered());

  auto lookup = std::async(std::launch::async, [&] {
    const auto hits_before = hits();
    expect_rows(read(full_, 1, 0), 10);
    // The first chunk, key 2, is already invalidated: it misses and the
    // backend serves its dropped row.
    expect_rows(read(full_, 2, 0), 0);
    return hits() - hits_before;
  });
  ASSERT_EQ(
      lookup.wait_for(std::chrono::seconds(30)), std::future_status::ready)
      << "a lookup waited for a paused dropped-key invalidation";
  EXPECT_EQ(lookup.get(), 1);

  paused.gate->release();
  publication.get();
  const auto sweep = full_->get_hbm_cache_snapshot_sweep_stats();
  EXPECT_EQ(sweep[2], 2);
  EXPECT_EQ(sweep[4], 1);
  expect_rows(read(full_, 2, 0), 0);
  expect_rows(read(full_, 3, 0), 0);
}

// A guard that ends after a later snapshot published still invalidates the
// keys its own snapshot dropped.
TEST_P(ServedSnapshotTest, OverlappingGuardsInvalidateTheirOwnDroppedKeys) {
  const InvalidateDroppedKeysOnly dropped_only(true);
  write(full_, 3, 12);
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  expect_rows(read(full_, 3, 0), 12);
  auto first = begin_staged_snapshot();
  write(early_, 1, 10);
  write(early_, 3, 12);
  publish_without_ending(*first);
  auto second = begin_staged_snapshot();
  write(early_, 1, 10);
  publish_without_ending(*second);

  first.reset();
  second.reset();

  const auto sweep = full_->get_hbm_cache_snapshot_sweep_stats();
  EXPECT_EQ(sweep[0], 0);
  EXPECT_EQ(sweep[2], 2);
  EXPECT_EQ(sweep[4], 2);
  expect_rows(read(full_, 2, 0), 0);
  expect_rows(read(full_, 3, 0), 0);
  const auto hits_before = hits();
  expect_rows(read(full_, 1, 0), 10);
  EXPECT_EQ(hits(), hits_before + 1);
}

// A rolled-back snapshot takes no dropped keys and keeps the cached rows.
TEST_P(ServedSnapshotTest, RolledBackSnapshotTakesNoDroppedKeys) {
  const InvalidateDroppedKeysOnly dropped_only(true);
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  auto snapshot = begin_staged_snapshot();
  write(early_, 1, 10);
  staged_->abort_staging();
  snapshot->rolled_back();
  snapshot.reset();

  const auto sweep = full_->get_hbm_cache_snapshot_sweep_stats();
  EXPECT_EQ(sweep[0], 0);
  EXPECT_EQ(sweep[4], 0);
  const auto hits_before = hits();
  expect_rows(read(full_, 2, 0), 11);
  EXPECT_EQ(hits(), hits_before + 1);
}

TEST_P(ServedSnapshotTest, WithoutTheFlagEveryCachedKeyIsChecked) {
  expect_rows(read(full_, 1, 0), 10);
  auto snapshot = begin_staged_snapshot();
  EXPECT_EQ(staged_->dropped_key_requests, 0);
  write(early_, 1, 10);
  write(early_, 2, 11);

  publish(std::move(snapshot));

  const auto sweep = full_->get_hbm_cache_snapshot_sweep_stats();
  EXPECT_EQ(sweep[0], 1);
  EXPECT_EQ(sweep[2], 0);
  EXPECT_EQ(sweep[4], 0);
}

TEST_P(ServedSnapshotTest, RollbackBypassesCachesUntilGuardRefreshes) {
  expect_rows(read(full_, 1, 0), 10);
  auto snapshot = begin_staged_snapshot();
  early_->set_embeddings(
      at::tensor({1}, at::kLong), at::full({1, 72}, 15, at::kByte));
  snapshot->begin_rollback();
  // The backend may expose the staged row from here on.
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 1);
  const auto hits_before = hits();
  read(full_, 1, 0);
  EXPECT_EQ(hits(), hits_before);

  staged_->abort_staging();
  snapshot->rolled_back();
  snapshot.reset();
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
}

TEST_P(ServedSnapshotTest, BypassOutlastsAnOverlappingRefresh) {
  const ServeDuringPublish bypass{false};
  expect_rows(read(full_, 1, 0), 10);
  auto first = begin_staged_snapshot();
  publish_without_ending(*first);
  staged_->contains_gate = std::make_shared<Gate>();
  auto gate = staged_->contains_gate;
  const ReleaseGate release{gate};
  // The first guard ends its snapshot and pauses in its refresh.
  auto refreshing = std::async(std::launch::async, [&] { first.reset(); });
  ASSERT_TRUE(gate->wait_entered());

  auto second = begin_staged_snapshot();
  publish(std::move(second));

  // The first refresh is still running, so lookups keep bypassing.
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 1);
  gate->release();
  refreshing.get();
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
}

// A snapshot staged while an earlier publish is still open publishes without
// beginning one, so it takes no staged keys; the open publish admits no rows,
// and the delta's write dropped the key's cached row.
TEST_P(ServedSnapshotTest, SnapshotStagedDuringAnOpenPublishAdmitsNoRows) {
  expect_rows(read(full_, 1, 0), 10);
  auto first = begin_staged_snapshot();
  write(early_, 1, 10);
  publish_without_ending(*first);
  staged_->contains_gate = std::make_shared<Gate>();
  auto gate = staged_->contains_gate;
  const ReleaseGate release{gate};
  // The first guard ends its snapshot and pauses in its refresh.
  auto refreshing = std::async(std::launch::async, [&] { first.reset(); });
  ASSERT_TRUE(gate->wait_entered());

  auto second = begin_staged_snapshot();
  write(early_, 1, 10);
  early_->set_embeddings(
      at::tensor({1}, at::kLong), at::full({1, 72}, 14, at::kByte));
  const auto hits_before = hits();
  expect_rows(read(full_, 1, 0), 14);
  expect_rows(read(full_, 1, 0), 14);
  EXPECT_EQ(hits(), hits_before);

  full_->trigger_evict(1000);
  gate->release();
  refreshing.get();

  expect_rows(read(full_, 1, 0), 10);
  full_->wait_evict_completion();
  second->complete();
  second.reset();
  expect_rows(read(full_, 1, 0), 10);
}

TEST_P(ServedSnapshotTest, PublicationBypassesCachesUntilGuardRefreshes) {
  const ServeDuringPublish bypass{false};
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  auto snapshot = begin_staged_snapshot();
  write(early_, 1, 10);
  early_->set_embeddings(
      at::tensor({1}, at::kLong), at::full({1, 72}, 14, at::kByte));
  expect_rows(read(full_, 1, 0), 14);

  full_->trigger_evict(1000);

  const auto hits_before = hits();
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 0);
  EXPECT_EQ(hits(), hits_before);
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 1);
  full_->wait_evict_completion();
  snapshot->complete();
  snapshot.reset();
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 0);
}

TEST_P(ServedSnapshotTest, PublicationKeepsServingCachedRows) {
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 2, 0), 11);
  auto snapshot = begin_staged_snapshot();
  write(early_, 1, 10);
  write(early_, 2, 11);
  early_->set_embeddings(
      at::tensor({1}, at::kLong), at::full({1, 72}, 14, at::kByte));
  expect_rows(read(full_, 1, 0), 14);

  full_->trigger_evict(1000);

  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[1], 0);
  const auto hits_before = hits();
  expect_rows(read(full_, 2, 0), 11);
  EXPECT_EQ(hits(), hits_before + 1);
  // The publish revealed key 1's snapshot row, so its cached delta row is
  // dropped, and backend rows read while publishing are not admitted.
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 1, 0), 10);
  EXPECT_EQ(hits(), hits_before + 1);
  full_->wait_evict_completion();
  snapshot->complete();
  snapshot.reset();
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 1, 0), 10);
  EXPECT_EQ(hits(), hits_before + 2);
}

TEST_P(ServedSnapshotTest, RolledBackSnapshotKeepsCachedRows) {
  expect_rows(read(full_, 1, 0), 10);
  auto snapshot = begin_staged_snapshot();
  write(early_, 3, 12);
  staged_->abort_staging();

  snapshot->rolled_back();
  snapshot.reset();

  const auto hits_before = hits();
  expect_rows(read(full_, 1, 0), 10);
  EXPECT_EQ(hits(), hits_before + 1);
  expect_rows(read(full_, 3, 0), 0);
}

// A failed served snapshot clears the caches, so it drops the keys of the
// deltas written while it staged instead of keeping them for a later one.
TEST_P(ServedSnapshotTest, FailedSnapshotDropsTheKeysOfDeltasItStaged) {
  expect_rows(read(full_, 1, 0), 10);
  auto snapshot = begin_staged_snapshot();
  early_->set_embeddings(
      at::tensor({1, 5}, at::kLong), at::full({2, 72}, 10, at::kByte));
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[4], 2);
  staged_->abort_staging();

  snapshot.reset();

  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[4], 0);
  const auto hits_before = hits();
  expect_rows(read(full_, 1, 0), 10);
  EXPECT_EQ(hits(), hits_before);
}

TEST_P(ServedSnapshotTest, StagedKeysOutliveAnOverlappingServedSnapshot) {
  expect_rows(read(full_, 1, 0), 10);
  auto first = begin_staged_snapshot();
  auto second = full_->begin_snapshot_update();
  early_->set_embeddings(
      at::tensor({5}, at::kLong), at::full({1, 72}, 13, at::kByte));
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[4], 1);

  first->rolled_back();
  first.reset();
  // The second snapshot still hides the delta's row, so its end must
  // invalidate the key again.
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[4], 1);

  staged_->abort_staging();
  second->rolled_back();
  second.reset();
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[4], 0);
}

// A delta that starts before a served snapshot and lands while it stages is
// hidden until it publishes, so its keys must be refreshed then.
TEST_P(ServedSnapshotTest, DeltaInFlightWhenSnapshotBeginsIsStaged) {
  expect_rows(read(full_, 1, 0), 10);
  for (const int64_t key : {1, 5}) {
    staged_->write_gate = std::make_shared<Gate>();
    const ReleaseGate release{staged_->write_gate};
    auto gate = staged_->write_gate;
    auto pending = std::async(std::launch::async, [&] {
      early_->set_embeddings(
          at::tensor({key}, at::kLong), at::full({1, 72}, 13, at::kByte));
    });
    ASSERT_TRUE(gate->wait_entered());
    auto snapshot = begin_staged_snapshot();
    gate->release();
    pending.get();

    EXPECT_EQ(full_->get_hbm_cache_generation_stats()[4], 1) << key;
    staged_->abort_staging();
    snapshot->rolled_back();
  }
}

// A delta that fails after a served snapshot began during it may have stored
// rows the snapshot hides, so its keys must be refreshed then as well.
TEST_P(ServedSnapshotTest, FailedDeltaInFlightWhenSnapshotBeginsIsStaged) {
  expect_rows(read(full_, 1, 0), 10);
  for (const int64_t key : {1, 5}) {
    staged_->write_gate = std::make_shared<Gate>();
    const ReleaseGate release{staged_->write_gate};
    auto gate = staged_->write_gate;
    staged_->fail_next_write();
    auto pending = std::async(std::launch::async, [&] {
      early_->set_embeddings(
          at::tensor({key}, at::kLong), at::full({1, 72}, 13, at::kByte));
    });
    ASSERT_TRUE(gate->wait_entered());
    auto snapshot = begin_staged_snapshot();
    gate->release();
    EXPECT_ANY_THROW(pending.get()) << key;

    EXPECT_EQ(full_->get_hbm_cache_generation_stats()[4], 1) << key;
    staged_->abort_staging();
    snapshot->rolled_back();
  }
}

// The snapshot that hides a delta's row can be a later one than the snapshot
// staging when the delta started.
TEST_P(ServedSnapshotTest, DeltaInFlightAcrossTwoSnapshotsIsStagedForTheLater) {
  expect_rows(read(full_, 1, 0), 10);
  for (const int64_t key : {1, 5}) {
    auto first = begin_staged_snapshot();
    staged_->write_gate = std::make_shared<Gate>();
    const ReleaseGate release{staged_->write_gate};
    auto gate = staged_->write_gate;
    auto pending = std::async(std::launch::async, [&] {
      early_->set_embeddings(
          at::tensor({key}, at::kLong), at::full({1, 72}, 13, at::kByte));
    });
    ASSERT_TRUE(gate->wait_entered());
    staged_->abort_staging();
    first->rolled_back();
    first.reset();
    auto second = begin_staged_snapshot();
    gate->release();
    pending.get();

    EXPECT_EQ(full_->get_hbm_cache_generation_stats()[4], 1) << key;
    staged_->abort_staging();
    second->rolled_back();
  }
}

TEST_P(ServedSnapshotTest, NewIdDeltaKeepsCachesServing) {
  expect_rows(read(full_, 1, 0), 10);
  staged_->write_gate = std::make_shared<Gate>();
  const ReleaseGate release{staged_->write_gate};
  auto gate = staged_->write_gate;
  auto pending = std::async(std::launch::async, [&] {
    early_->set_embeddings(
        at::tensor({5}, at::kLong), at::full({1, 72}, 13, at::kByte));
  });
  ASSERT_TRUE(gate->wait_entered());
  // While the new id is written, cached rows still serve.
  auto hits_before = hits();
  expect_rows(read(full_, 1, 0), 10);
  EXPECT_EQ(hits(), hits_before + 1);
  gate->release();
  pending.get();

  expect_rows(read(full_, 5, 0), 13);
  hits_before = hits();
  expect_rows(read(full_, 1, 0), 10);
  EXPECT_EQ(hits(), hits_before + 1);
}

TEST_P(ServedSnapshotTest, DeltaOfAnExistingIdStillBypassesCaches) {
  expect_rows(read(full_, 1, 0), 10);
  early_->set_embeddings(
      at::tensor({1}, at::kLong), at::full({1, 72}, 14, at::kByte));
  expect_rows(read(full_, 1, 0), 14);
}

// The new-id delta path belongs to tables with a planned HBM cache: a new-id
// delta through a wrapper without one, into a backend with caches, takes the
// regular write guard, which advances the backend generation at its begin and
// end.
TEST_P(ServedSnapshotTest, NewIdDeltaWithoutPlannedRowsTakesTheWriteGuard) {
  const auto delta =
      [](const std::shared_ptr<DramKVEmbeddingInferenceWrapper>& wrapper,
         int64_t key) {
        const auto before = wrapper->get_hbm_cache_generation_stats()[0];
        wrapper->set_embeddings(
            at::tensor({key}, at::kLong), at::full({1, 72}, 13, at::kByte));
        return wrapper->get_hbm_cache_generation_stats()[0] - before;
      };
  expect_rows(read(full_, 1, 0), 10);
  EXPECT_EQ(delta(early_, 5), 1);
  EXPECT_EQ(delta(make_unplanned_wrapper(staged_), 6), 2);
}

// An unfilled id of a snapshot is stored as an all-zero row, which a fill-only
// delta still fills even though the backend reports the key present.
TEST_P(ServedSnapshotTest, FillWritesStoredZeroRowsOncePerId) {
  write(full_, 3, 0);
  const auto rows = at::stack(
      {at::full({72}, 21, at::kByte),
       at::full({72}, 21, at::kByte),
       at::full({72}, 22, at::kByte)});

  EXPECT_EQ(
      full_->fill_new_embeddings(at::tensor({3, 3, 1}, at::kLong), rows), 1);

  EXPECT_EQ(full_->get_fill_stats(), (std::vector<int64_t>{1, 2}));
  const auto stored = full_->get_embeddings(at::tensor({3, 1}, at::kLong));
  EXPECT_TRUE(stored[0].eq(21).all().item<bool>());
  EXPECT_TRUE(stored[1].eq(10).all().item<bool>());
}

TEST_P(ServedSnapshotTest, PublicationMakesNewIdVisible) {
  auto snapshot = begin_staged_snapshot();
  write(early_, 1, 10);
  write(early_, 5, 30);

  publish(std::move(snapshot));

  expect_rows(read(full_, 5, 0), 30);
}

TEST_P(ServedSnapshotTest, PublicationInvalidatesCachedZeroRows) {
  const AdmitZeroRows admit_zero_rows;
  // When the publish begins; it admits nothing, so the guard's end skips.
  expect_publish_replaces_cached_zero_rows(1, 1);
}

TEST_P(ServedSnapshotTest, DroppedKeyPublicationInvalidatesCachedZeroRows) {
  const AdmitZeroRows admit_zero_rows;
  const InvalidateDroppedKeysOnly dropped_only(true);
  expect_publish_replaces_cached_zero_rows(1, 1);
}

TEST_P(ServedSnapshotTest, BypassingPublicationInvalidatesCachedZeroRows) {
  const AdmitZeroRows admit_zero_rows;
  const InvalidateDroppedKeysOnly dropped_only(true);
  const ServeDuringPublish bypass{false};
  // Lookups bypass the caches while it publishes, so only the guard sweeps.
  expect_publish_replaces_cached_zero_rows(1, 0);
}

// Lookups proceed between the chunks of a zero-row sweep.
TEST_P(ServedSnapshotTest, ZeroRowSweepLocksOneChunkAtATime) {
  const AdmitZeroRows admit_zero_rows;
  const InvalidateDroppedKeysOnly dropped_only(true);
  // Two chunks of make_wrapper's 1024 cache rows.
  set_kv_hbm_cache_dropped_chunk_keys_for_testing(512);
  expect_rows(read(full_, 1, 0), 10);
  expect_rows(read(full_, 5, 0), 0);
  auto snapshot = begin_staged_snapshot();
  write(early_, 1, 10);
  write(early_, 2, 11);
  const PausedSweep paused;
  auto publication =
      std::async(std::launch::async, [&] { publish(std::move(snapshot)); });
  ASSERT_TRUE(paused.gate->wait_entered());

  auto lookup = std::async(std::launch::async, [&] {
    const auto hits_before = hits();
    expect_rows(read(full_, 1, 0), 10);
    return hits() - hits_before;
  });
  ASSERT_EQ(
      lookup.wait_for(std::chrono::seconds(30)), std::future_status::ready)
      << "a lookup waited for a paused zero-row sweep";
  EXPECT_EQ(lookup.get(), 1);

  paused.gate->release();
  publication.get();
  EXPECT_EQ(full_->get_hbm_cache_zero_row_stats()[1], 1);
  expect_rows(read(full_, 5, 0), 0);
}

// A sweep with nothing admitted since the previous one does no work, and a
// sweep of a warm cache does not hold the cache lock for long. The bound is
// loose because shared test GPUs are noisy.
TEST_P(ServedSnapshotTest, ZeroRowSweepIsSkippedOrBrief) {
  const AdmitZeroRows admit_zero_rows;
  const auto absent = at::arange(100, 900, at::kLong);
  for (int i = 0; i < 2; ++i) {
    read_keys(full_, absent, 0);
    auto snapshot = begin_staged_snapshot();
    write(early_, 1, 10);
    write(early_, 2, 11);
    publish(std::move(snapshot));
    // The first sweep of the cache too: it allocates and warms up outside the
    // lock.
    EXPECT_LT(full_->get_hbm_cache_zero_row_stats()[3], 500000) << i;
  }

  const auto stats = full_->get_hbm_cache_zero_row_stats();
  // Each publish's begin sweeps; each guard's end has nothing new to sweep.
  EXPECT_EQ(stats[1], 2);
  EXPECT_EQ(stats[2], 2);
}

// The off-lock sweep invalidates the cached keys the snapshot dropped, keeps
// the ones it kept, and holds the cache lock briefly.
TEST_P(ServedSnapshotTest, OffLockSweepInvalidatesOnlyDroppedKeys) {
  const SweepAbsentOffLock off_lock;
  // Few enough keys that no set of make_wrapper's 1024 rows overflows.
  const auto keys = at::arange(100, 500, at::kLong);
  const auto kept = keys.narrow(0, 0, 200);
  const auto dropped = keys.narrow(0, 200, 200);
  full_->set_embeddings(keys, at::full({400, 72}, 15, at::kByte), 1000);
  read_keys(full_, keys, 0);
  ASSERT_EQ(full_->get_hbm_cache_stats()[2], 400);
  auto snapshot = begin_staged_snapshot();
  early_->set_embeddings(kept, at::full({200, 72}, 15, at::kByte), 1000);

  publish(std::move(snapshot));

  const auto sweep = full_->get_hbm_cache_snapshot_sweep_stats();
  EXPECT_EQ(sweep[2], 200);
  EXPECT_LT(sweep[5], 20000);
  const auto hits_before = hits();
  expect_rows(read_keys(full_, kept, 0), 15);
  EXPECT_EQ(hits() - hits_before, 200);
  expect_rows(read_keys(full_, dropped, 0), 0);
}

INSTANTIATE_TEST_SUITE_P(F1F2, HbmGenerationTest, ::testing::Bool());
INSTANTIATE_TEST_SUITE_P(F1F2, ServedSnapshotTest, ::testing::Bool());

} // namespace
} // namespace fbgemm_gpu
