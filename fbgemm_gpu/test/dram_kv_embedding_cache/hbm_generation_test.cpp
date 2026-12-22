/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <fb303/ServiceData.h>
#include <folly/synchronization/AtomicRef.h>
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
#include <optional>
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

  // The next read pauses before it writes any row.
  void pause_next_read_before_rows(const std::shared_ptr<Gate>& gate) {
    std::scoped_lock lock(control_mutex_);
    early_read_gate_ = gate;
  }

  void pause_next_write(const std::shared_ptr<Gate>& gate) {
    std::scoped_lock lock(control_mutex_);
    write_gates_.push_back(gate);
  }

  void fail_next_write() {
    std::scoped_lock lock(control_mutex_);
    fail_write_ = true;
  }

  // The next read fails after it wrote its rows.
  void fail_next_read() {
    std::scoped_lock lock(control_mutex_);
    fail_read_ = true;
  }

  folly::SemiFuture<std::vector<folly::Unit>> get_kv_db_async(
      const at::Tensor& indices,
      const at::Tensor& weights,
      const at::Tensor& count) override {
    std::shared_ptr<Gate> early_gate;
    std::shared_ptr<Gate> gate;
    bool fail;
    {
      std::scoped_lock lock(control_mutex_);
      early_gate = std::exchange(early_read_gate_, nullptr);
      gate = std::exchange(read_gate_, nullptr);
      fail = std::exchange(fail_read_, false);
    }
    if (early_gate) {
      early_gate->pause();
    }
    return DramKVInferenceEmbedding::get_kv_db_async(indices, weights, count)
        .deferValue([gate, fail](std::vector<folly::Unit> result) {
          if (gate) {
            gate->pause();
          }
          TORCH_CHECK(!fail, "Controlled failure after backend read");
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
  std::shared_ptr<Gate> early_read_gate_;
  std::shared_ptr<Gate> read_gate_;
  std::deque<std::shared_ptr<Gate>> write_gates_;
  bool fail_write_ = false;
  bool fail_read_ = false;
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

// The fb303 sum fbgemm.kv_hbm_cache.cuda:0.<name> exported so far.
int64_t exported_cuda0_sum(const std::string& name) {
  return facebook::fb303::fbData
      ->getCounterIfExists("fbgemm.kv_hbm_cache.cuda:0." + name + ".sum")
      .value_or(0);
}

// The fb303 sum of asynchronous miss reads on cuda:0 that served zero rows
// because they failed ("errors") or their stream stopped waiting for them
// ("timeouts").
int64_t exported_async_fetch_failures(const std::string& kind) {
  return exported_cuda0_sum("async_fetch_" + kind);
}

// The fb303 sums [waits, queue us, spin us] of the host functions in which the
// streams of asynchronous miss reads on cuda:0 waited for them.
std::vector<int64_t> exported_async_hostfn_timing() {
  std::vector<int64_t> sums;
  for (const std::string kind : {"waits", "queue_us", "spin_us"}) {
    sums.push_back(
        facebook::fb303::fbData
            ->getCounterIfExists(
                "fbgemm.kv_hbm_cache.cuda:0.async_hostfn_" + kind + ".sum")
            .value_or(0));
  }
  return sums;
}

using WaitHostFlagSignature = void(
    const at::Tensor&,
    const at::Tensor&,
    int64_t,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&);

c10::TypedOperatorHandle<WaitHostFlagSignature> wait_host_flag_op() {
  return c10::Dispatcher::singleton()
      .findSchemaOrThrow("fbgemm::kv_hbm_cache_wait_host_flag", "")
      .typed<WaitHostFlagSignature>();
}

using LookupDirectSignature =
    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t>(
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        int64_t);

c10::TypedOperatorHandle<LookupDirectSignature> lookup_direct_op() {
  return c10::Dispatcher::singleton()
      .findSchemaOrThrow("fbgemm::kv_hbm_cache_lookup_direct", "")
      .typed<LookupDirectSignature>();
}

using LookupDirectMappedSignature = std::tuple<
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    int64_t,
    int64_t>(
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    int64_t,
    const at::Tensor&,
    const at::Tensor&,
    int64_t);

c10::TypedOperatorHandle<LookupDirectMappedSignature>
lookup_direct_mapped_op() {
  return c10::Dispatcher::singleton()
      .findSchemaOrThrow("fbgemm::kv_hbm_cache_lookup_direct_mapped", "")
      .typed<LookupDirectMappedSignature>();
}

// The last output of kv_hbm_cache_lookup_direct_mapped
// (fbgemm_gpu::kKvHbmCacheMapped*): the status and miss keys came from the
// buffer, the miss keys were copied from the device, or both were.
constexpr int64_t kMappedFromBuffer = 0;
constexpr int64_t kMappedKeysCopied = 1;
constexpr int64_t kMappedStatusCopied = 2;

using WaitValueFlagSignature =
    std::tuple<at::Tensor, at::Tensor>(const at::Tensor&);

c10::TypedOperatorHandle<WaitValueFlagSignature> wait_value_flag_op() {
  return c10::Dispatcher::singleton()
      .findSchemaOrThrow("fbgemm::kv_hbm_cache_wait_value_flag", "")
      .typed<WaitValueFlagSignature>();
}

c10::TypedOperatorHandle<void(const at::Tensor&)> wait_value_op() {
  return c10::Dispatcher::singleton()
      .findSchemaOrThrow("fbgemm::kv_hbm_cache_wait_value", "")
      .typed<void(const at::Tensor&)>();
}

// Sets the flag behind `host`, a CPU view from kv_hbm_cache_wait_value_flag,
// from another thread, as a read or the deadline thread does.
void store_flag(const at::Tensor& host, int32_t value) {
  std::thread([flag = host.data_ptr<int32_t>(), value] {
    folly::atomic_ref<int32_t>(*flag).store(value, std::memory_order_release);
  }).join();
}

// Sets a wait-value flag at the end of the scope, so that a failed test leaves
// no stream waiting on it.
struct SetFlagAtExit {
  at::Tensor host;
  ~SetFlagAtExit() {
    store_flag(host, 1);
  }
};

// Tensors of a direct-lookup cache of one 32-way set on cuda:0 whose way w
// holds key cached[w] and a row of bytes w + 1; the other ways are empty.
struct OneSetCache {
  explicit OneSetCache(const at::Tensor& cached) {
    const c10::Device cuda(at::kCUDA, 0);
    auto host_tags = at::full({1, 32}, -1, at::kLong);
    host_tags.select(0, 0).narrow(0, 0, cached.numel()).copy_(cached);
    tags = host_tags.to(cuda);
    rows = (at::arange(32, at::kLong) + 1)
               .to(at::kByte)
               .unsqueeze(1)
               .expand({32, 80})
               .contiguous()
               .to(cuda);
    lru = at::zeros({1, 32}, at::TensorOptions(cuda).dtype(at::kLong));
  }

  at::Tensor tags;
  at::Tensor rows;
  at::Tensor lru;
};

// CPU and cuda:0 int64 views of a zeroed mapped status buffer: 3 header words,
// then room for `capacity` miss keys.
std::pair<at::Tensor, at::Tensor> zeroed_mapped_status(int64_t capacity) {
  using Signature =
      std::tuple<at::Tensor, at::Tensor>(int64_t, int64_t, const at::Tensor&);
  const auto mapped_rows =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("fbgemm::kv_hbm_cache_mapped_rows", "")
          .typed<Signature>();
  const auto [host, device] = mapped_rows.call(
      1, (3 + capacity) * 8, at::zeros({1}, c10::Device(at::kCUDA, 0)));
  host.zero_();
  return {host.view(at::kLong).view({-1}), device.view(at::kLong).view({-1})};
}

// Every miss position of a direct lookup (miss slot >= 0) maps, through its
// slot and that slot's rank, to a miss key equal to its own key.
void expect_misses_map_to_their_keys(
    const at::Tensor& keys,
    const at::Tensor& miss_slots,
    const at::Tensor& miss_rank,
    const at::Tensor& miss_keys) {
  const auto slots = miss_slots.cpu().to(at::kLong);
  const auto positions = slots.ge(0).nonzero().squeeze(1);
  const auto ranks = miss_rank.cpu().to(at::kLong).index_select(
      0, slots.index_select(0, positions));
  EXPECT_TRUE(miss_keys.cpu().index_select(0, ranks).equal(
      keys.index_select(0, positions)));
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

// Sets --kv_hbm_cache_min_fused_admission_keys and restores it.
struct MinFusedAdmissionKeys {
  explicit MinFusedAdmissionKeys(int32_t keys)
      : saved_{FLAGS_kv_hbm_cache_min_fused_admission_keys} {
    FLAGS_kv_hbm_cache_min_fused_admission_keys = keys;
  }
  ~MinFusedAdmissionKeys() {
    FLAGS_kv_hbm_cache_min_fused_admission_keys = saved_;
  }
  int32_t saved_;
};

// Sets --kv_hbm_cache_direct_max_keys and restores it.
struct DirectMaxKeys {
  explicit DirectMaxKeys(int64_t keys)
      : saved_{FLAGS_kv_hbm_cache_direct_max_keys} {
    FLAGS_kv_hbm_cache_direct_max_keys = keys;
  }
  ~DirectMaxKeys() {
    FLAGS_kv_hbm_cache_direct_max_keys = saved_;
  }
  int64_t saved_;
};

// Sets --kv_hbm_cache_skip_redundant_syncs and restores it.
struct SkipRedundantSyncs {
  explicit SkipRedundantSyncs(bool skip)
      : saved_{FLAGS_kv_hbm_cache_skip_redundant_syncs} {
    FLAGS_kv_hbm_cache_skip_redundant_syncs = skip;
  }
  ~SkipRedundantSyncs() {
    FLAGS_kv_hbm_cache_skip_redundant_syncs = saved_;
  }
  bool saved_;
};

// The rows of the wrapper's HBM cache on cuda:0, each set's rows ordered by
// their first byte, so caches holding the same rows in each set compare equal
// whichever ways their admissions took.
at::Tensor cache_rows_by_set(DramKVEmbeddingInferenceWrapper& wrapper) {
  constexpr int64_t kWays = DramKVEmbeddingInferenceWrapper::kHbmCacheSetRows;
  const auto rows =
      at::from_blob(
          // The wrapper exports the cache's device address as an int64.
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          reinterpret_cast<void*>(wrapper.get_hbm_cache_data_ptr()),
          {wrapper.get_hbm_cache_rows() / kWays, kWays, 80},
          at::TensorOptions().device(at::kCUDA, 0).dtype(at::kByte))
          .cpu();
  const auto order =
      rows.select(2, 0).argsort(/*stable=*/true, /*dim=*/1).unsqueeze(2);
  return rows.gather(1, order.expand_as(rows));
}

// Sets --kv_hbm_cache_async_fetch_threads and its timeout, and restores them.
struct AsyncFetch {
  explicit AsyncFetch(int32_t timeout_ms = 10000)
      : saved_threads_{FLAGS_kv_hbm_cache_async_fetch_threads},
        saved_timeout_ms_{FLAGS_kv_hbm_cache_async_fetch_timeout_ms} {
    FLAGS_kv_hbm_cache_async_fetch_threads = 2;
    FLAGS_kv_hbm_cache_async_fetch_timeout_ms = timeout_ms;
  }
  ~AsyncFetch() {
    FLAGS_kv_hbm_cache_async_fetch_threads = saved_threads_;
    FLAGS_kv_hbm_cache_async_fetch_timeout_ms = saved_timeout_ms_;
  }
  int32_t saved_threads_;
  int32_t saved_timeout_ms_;
};

// Sets --kv_hbm_cache_hostfn_timing and restores it.
struct HostfnTiming {
  HostfnTiming() : saved_{FLAGS_kv_hbm_cache_hostfn_timing} {
    FLAGS_kv_hbm_cache_hostfn_timing = true;
  }
  ~HostfnTiming() {
    FLAGS_kv_hbm_cache_hostfn_timing = saved_;
  }
  bool saved_;
};

// Sets --kv_hbm_cache_async_zero_copy_rows and the rows of the slots of the
// rings allocated in scope, and restores both.
struct AsyncZeroCopyRows {
  explicit AsyncZeroCopyRows(int64_t max_rows = 16384)
      : saved_{FLAGS_kv_hbm_cache_async_zero_copy_rows},
        saved_max_rows_{FLAGS_kv_hbm_cache_async_zero_copy_max_rows} {
    FLAGS_kv_hbm_cache_async_zero_copy_rows = true;
    FLAGS_kv_hbm_cache_async_zero_copy_max_rows = max_rows;
  }
  ~AsyncZeroCopyRows() {
    FLAGS_kv_hbm_cache_async_zero_copy_rows = saved_;
    FLAGS_kv_hbm_cache_async_zero_copy_max_rows = saved_max_rows_;
  }
  bool saved_;
  int64_t saved_max_rows_;
};

// Sets --kv_hbm_cache_direct_mapped_status and the miss keys of the buffers
// allocated in scope, and restores both.
struct DirectMappedStatus {
  explicit DirectMappedStatus(int64_t max_misses = 65536)
      : saved_{FLAGS_kv_hbm_cache_direct_mapped_status},
        saved_max_misses_{FLAGS_kv_hbm_cache_direct_mapped_status_max_misses} {
    FLAGS_kv_hbm_cache_direct_mapped_status = true;
    FLAGS_kv_hbm_cache_direct_mapped_status_max_misses = max_misses;
  }
  ~DirectMappedStatus() {
    FLAGS_kv_hbm_cache_direct_mapped_status = saved_;
    FLAGS_kv_hbm_cache_direct_mapped_status_max_misses = saved_max_misses_;
  }
  bool saved_;
  int64_t saved_max_misses_;
};

// Sets --kv_hbm_cache_async_fetch_wait_value and restores it.
struct AsyncFetchWaitValue {
  AsyncFetchWaitValue() : saved_{FLAGS_kv_hbm_cache_async_fetch_wait_value} {
    FLAGS_kv_hbm_cache_async_fetch_wait_value = true;
  }
  ~AsyncFetchWaitValue() {
    FLAGS_kv_hbm_cache_async_fetch_wait_value = saved_;
  }
  bool saved_;
};

// Runs `hook` on each lookup's thread right after it queued the stream wait for
// its asynchronous miss read, until the end of the scope.
struct AsyncFetchHook {
  explicit AsyncFetchHook(std::function<void()> hook) {
    set_kv_hbm_cache_async_fetch_hook_for_testing(std::move(hook));
  }
  ~AsyncFetchHook() {
    set_kv_hbm_cache_async_fetch_hook_for_testing(nullptr);
  }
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

  // Stored rows of `keys`: every byte is key + 1.
  static at::Tensor key_rows(const at::Tensor& keys) {
    return (keys + 1)
        .to(at::kByte)
        .unsqueeze(1)
        .expand({keys.numel(), 72})
        .contiguous();
  }

  // Lookup rows of `keys` when the ids in `present` store key_rows: zero for
  // the other ids, and zero past the 72 stored bytes.
  static at::Tensor expected_key_rows(
      const at::Tensor& keys,
      const at::Tensor& present) {
    auto rows = at::zeros({keys.numel(), 80}, at::kByte);
    rows.narrow(1, 0, 72).copy_(key_rows(keys).masked_fill_(
        at::isin(keys, present).logical_not().unsqueeze(1), 0));
    return rows;
  }

  // Waits until `count` asynchronous miss reads of the wrapper's cache have
  // finished, admissions included.
  static bool wait_async_fetches(
      const std::shared_ptr<DramKVEmbeddingInferenceWrapper>& wrapper,
      int64_t count) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (wrapper->get_hbm_cache_async_fetch_stats()[5] < count) {
      if (std::chrono::steady_clock::now() > deadline) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
  }

  // With the read of the misses of `keys`, all stored, paused before it writes
  // a row, a lookup of them through full_ on cuda:0 returns, but a copy of its
  // rows to the host queued after it has not run 200 ms later; once the read
  // is released, the copy holds the stored rows, and the stream saw the read
  // finish rather than giving up on it. With `wait_value` the stream waits on
  // a flag, which is in use until the read is done.
  void expect_stream_held_until_the_misses_are_read(
      const at::Tensor& keys,
      bool wait_value) {
    const RocmFastPaths rocm_fast_paths;
    const AsyncFetch async_fetch;
    std::optional<AsyncFetchWaitValue> wait_on_flags;
    if (wait_value) {
      wait_on_flags.emplace();
    }
    full_->set_embeddings(keys, key_rows(keys), 1000);
    auto gate = std::make_shared<Gate>();
    backend_->pause_next_read_before_rows(gate);
    const ReleaseGate release{gate};
    const c10::Device cuda(at::kCUDA, 0);
    const c10::DeviceGuard guard(cuda);

    const auto rows = full_->get_embeddings(keys.to(cuda));
    ASSERT_TRUE(gate->wait_entered());
    auto host = at::empty(
        {keys.numel(), 80},
        at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    host.copy_(rows, /*non_blocking=*/true);
    c10::Event copied(at::kCUDA);
    copied.record(c10::impl::VirtualGuardImpl(at::kCUDA).getStream(cuda));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_FALSE(copied.query());
    const int64_t flags = wait_value ? 1 : 0;
    EXPECT_EQ(
        full_->get_hbm_cache_async_wait_value_stats(),
        (std::vector<int64_t>{flags, 0, 0, flags}));

    gate->release();
    copied.synchronize();
    EXPECT_TRUE(host.equal(expected_key_rows(keys, keys)));
    ASSERT_TRUE(wait_async_fetches(full_, 1));
    EXPECT_EQ(
        full_->get_hbm_cache_async_fetch_stats(),
        (std::vector<int64_t>{1, 0, 0, 1, 0, 1}));
    EXPECT_EQ(
        full_->get_hbm_cache_async_wait_value_stats(),
        (std::vector<int64_t>{flags, 0, 0, 0}));
  }

  // A read of the misses of `keys`, all stored, through full_ on cuda:0, whose
  // stream waits on a flag and that outlasts a 100 ms timeout, is timed out by
  // the deadline thread, which releases the lookup's stream with zero rows for
  // the misses, as the host function does at its timeout: it is counted and
  // exported, and admits nothing. Its flag stays in use until the read is
  // done, then serves the next read, whose stream waits for its rows.
  void expect_wait_value_timeout_to_serve_the_rows_read_so_far(
      const at::Tensor& keys) {
    const RocmFastPaths rocm_fast_paths;
    const AsyncFetch async_fetch;
    const AsyncFetchWaitValue wait_on_flags;
    full_->set_embeddings(keys, key_rows(keys), 1000);
    const auto admitted = full_->get_hbm_cache_stats()[2];
    const auto exported_timeouts = exported_async_fetch_failures("timeouts");
    auto gate = std::make_shared<Gate>();
    backend_->pause_next_read_before_rows(gate);
    const ReleaseGate release{gate};

    {
      const AsyncFetch short_wait(/*timeout_ms=*/100);
      EXPECT_TRUE(read_keys(full_, keys, 0)
                      .equal(at::zeros({keys.numel(), 80}, at::kByte)));
    }
    ASSERT_TRUE(gate->wait_entered());
    EXPECT_EQ(
        full_->get_hbm_cache_async_wait_value_stats(),
        (std::vector<int64_t>{1, 0, 0, 1}));
    gate->release();
    ASSERT_TRUE(wait_async_fetches(full_, 1));
    EXPECT_EQ(
        full_->get_hbm_cache_async_fetch_stats(),
        (std::vector<int64_t>{1, 0, 1, 0, 0, 1}));
    EXPECT_EQ(exported_async_fetch_failures("timeouts"), exported_timeouts + 1);
    EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
    EXPECT_EQ(
        full_->get_hbm_cache_async_wait_value_stats(),
        (std::vector<int64_t>{1, 0, 0, 0}));

    EXPECT_TRUE(read_keys(full_, keys, 0).equal(expected_key_rows(keys, keys)));
    ASSERT_TRUE(wait_async_fetches(full_, 2));
    EXPECT_EQ(
        full_->get_hbm_cache_async_fetch_stats(),
        (std::vector<int64_t>{2, 0, 1, 1, 0, 2}));
    EXPECT_EQ(
        full_->get_hbm_cache_async_wait_value_stats(),
        (std::vector<int64_t>{2, 0, 0, 0}));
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

// With --kv_hbm_cache_min_fused_admission_keys=0, admissions of 1 to 33 keys
// take the fused kernels (direct output, or the fused lookup), which leave
// each cache set holding the rows host admission leaves there and the same
// cache stats; the next lookup serves every key from the cache. With the
// default 32, admissions of at most 32 keys take the host path.
TEST_P(HbmGenerationTest, SmallAdmissionsTakeTheFusedPathWithoutAMinimum) {
  const RocmFastPaths rocm_fast_paths;
  const auto stored = at::arange(100, 133, at::kLong);
  const auto make = [&](bool fast) {
    auto backend = std::make_shared<ControlledBackend>();
    auto wrapper = make_unplanned_wrapper(backend);
    wrapper->set_hbm_cache_rows(1024);
    wrapper->set_hbm_cache_fused_lookup(fast);
    wrapper->set_hbm_cache_fused_admission(fast);
    wrapper->set_hbm_cache_direct_output(fast && GetParam());
    wrapper->set_embeddings(stored, key_rows(stored), 1000);
    return std::make_pair(backend, wrapper);
  };
  for (const int32_t minimum : {0, 32}) {
    const MinFusedAdmissionKeys min_fused_keys(minimum);
    for (const int64_t count : {1, 2, 31, 32, 33}) {
      SCOPED_TRACE(
          "minimum " + std::to_string(minimum) + " keys " +
          std::to_string(count));
      const auto [fast_backend, fast] = make(true);
      const auto [host_backend, host] = make(false);
      const auto keys = stored.narrow(0, 0, count);
      const auto lookup = at::cat({keys, keys.flip(0)});
      const auto expected = expected_key_rows(lookup, stored);
      for (int pass = 0; pass < 2; ++pass) {
        EXPECT_TRUE(read_keys(fast, lookup, 0).equal(expected)) << pass;
        EXPECT_TRUE(read_keys(host, lookup, 0).equal(expected)) << pass;
        EXPECT_EQ(fast->get_hbm_cache_stats(), host->get_hbm_cache_stats())
            << pass;
      }
      const auto stats = fast->get_hbm_cache_stats();
      // [hits, misses, admitted, rejected]: the second pass hit every key.
      EXPECT_EQ(
          std::vector<int64_t>(stats.begin(), stats.begin() + 4),
          (std::vector<int64_t>{count, count, count, 0}));
      EXPECT_TRUE(cache_rows_by_set(*fast).equal(cache_rows_by_set(*host)));
      const int64_t fused = count > minimum;
      EXPECT_EQ(
          fast->get_hbm_cache_fused_admission_stats(),
          (std::vector<int64_t>{1, fused, fused * count, 1 - fused, 0, 0, 0}));
      EXPECT_EQ(host->get_hbm_cache_fused_admission_stats()[0], 0);
    }
  }
}

// Direct-output lookups of more than --kv_hbm_cache_direct_max_keys keys (512Ki
// by default) take the sorted lookup. Raising the flag lets the direct kernels
// serve lookups of up to 1Mi keys; larger values are taken as 1Mi.
TEST_P(HbmGenerationTest, DirectOutputKeyLimitFollowsTheFlag) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups have the key limit";
  }
  const RocmFastPaths rocm_fast_paths;
  const auto stored = at::arange(100, 140, at::kLong);
  full_->set_embeddings(stored, key_rows(stored), 1000);
  // The 40 stored ids and absent id 140, repeated.
  const auto batch = [](int64_t count) {
    return at::arange(count, at::kLong).remainder(41).add_(100);
  };
  const auto expect_rows = [&](const at::Tensor& keys) {
    EXPECT_TRUE(
        read_keys(full_, keys, 0).equal(expected_key_rows(keys, stored)))
        << keys.numel();
  };
  // [direct calls, sorted miss keys, unsupported fallbacks].
  const auto direct_stats = [&] {
    const auto stats = full_->get_hbm_cache_direct_output_stats();
    return std::vector<int64_t>(stats.begin(), stats.begin() + 3);
  };

  const auto over_default = batch(512 * 1024 + 1);
  expect_rows(over_default);
  EXPECT_EQ(direct_stats(), (std::vector<int64_t>{0, 0, 1}));
  {
    const DirectMaxKeys max_keys(1 << 20);
    // The sorted lookup cached every stored id, so only id 140 misses.
    expect_rows(over_default);
    expect_rows(batch(1 << 20));
    EXPECT_EQ(direct_stats(), (std::vector<int64_t>{2, 2, 1}));
  }
  {
    const DirectMaxKeys max_keys(int64_t{1} << 30);
    expect_rows(batch((1 << 20) + 1));
    EXPECT_EQ(direct_stats(), (std::vector<int64_t>{2, 2, 2}));
  }
}

// With and without --kv_hbm_cache_skip_redundant_syncs, direct-output lookups
// serve the same rows and leave the same stats through each of the syncs it
// skips: an admission of 20 misses through the host path, lookups without
// misses, and an admission rejected because a write completed during its read.
TEST_P(HbmGenerationTest, SkippingRedundantSyncsKeepsTheRowsAndStats) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups and admissions skip syncs";
  }
  const RocmFastPaths rocm_fast_paths;
  const auto small = at::arange(100, 120, at::kLong);
  const auto keys = at::arange(40, at::kLong);
  std::vector<std::vector<int64_t>> stats;
  for (const bool skip : {false, true}) {
    SCOPED_TRACE(skip ? "skipped" : "synced");
    const SkipRedundantSyncs skip_syncs(skip);
    auto backend = std::make_shared<ControlledBackend>();
    auto full = make_wrapper(backend);
    auto early = make_wrapper(backend);
    full->set_embeddings(small, key_rows(small), 1000);
    for (int pass = 0; pass < 2; ++pass) {
      EXPECT_TRUE(
          read_keys(full, small, 0).equal(expected_key_rows(small, small)))
          << pass;
    }
    full->set_embeddings(keys, at::full({40, 72}, 10, at::kByte), 1000);
    auto gate = std::make_shared<Gate>();
    backend->pause_next_read(gate);
    auto pending = std::async(
        std::launch::async, [&] { return read_keys(full, keys, 0); });
    const ReleaseGate release{gate};
    ASSERT_TRUE(gate->wait_entered());
    early->set_embeddings(keys, at::full({40, 72}, 20, at::kByte), 1000);
    gate->release();
    expect_rows(pending.get(), 10);
    expect_rows(read_keys(full, keys, 0), 20);
    expect_rows(read_keys(full, keys, 0), 20);

    EXPECT_EQ(full->get_hbm_cache_generation_stats()[3], 40);
    const auto fused = full->get_hbm_cache_fused_admission_stats();
    // [attempts, calls, rows, small-batch fallbacks].
    EXPECT_EQ(
        std::vector<int64_t>(fused.begin(), fused.begin() + 4),
        (std::vector<int64_t>{2, 1, 40, 1}));
    EXPECT_EQ(full->get_hbm_cache_direct_output_stats()[0], 5);
    auto all = full->get_hbm_cache_stats();
    for (const auto& more :
         {full->get_hbm_cache_generation_stats(),
          fused,
          full->get_hbm_cache_direct_output_stats()}) {
      all.insert(all.end(), more.begin(), more.end());
    }
    stats.push_back(std::move(all));
  }
  EXPECT_EQ(stats[0], stats[1]);
}

// kv_hbm_cache_wait_host_flag holds the work queued after it on its stream
// until another thread sets the flag, or until its timeout, which marks a flag
// still unset and counts it. A publishing flag (3) holds it until it is set,
// past the timeout too.
TEST(KvHbmCacheWaitHostFlagTest, HoldsTheStreamUntilTheFlagIsSetOrTimesOut) {
  if (at::getNumGPUs() < 1) {
    GTEST_SKIP() << "Needs a GPU";
  }
  const auto wait = wait_host_flag_op();
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);
  const auto timeouts = at::zeros({1}, at::kLong);
  // Queues the wait, then a device add whose result is copied to the host.
  const auto wait_then_copy = [&](const at::Tensor& ready, int64_t timeout) {
    const auto device = at::zeros({1}, at::TensorOptions(cuda).dtype(at::kInt));
    auto host =
        at::zeros({1}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
    wait.call(ready, device, timeout, timeouts, std::nullopt);
    host.copy_(device.add(7), /*non_blocking=*/true);
    c10::Event copied(at::kCUDA);
    copied.record(c10::impl::VirtualGuardImpl(at::kCUDA).getStream(cuda));
    return std::make_pair(std::move(copied), host);
  };
  const auto set_from_another_thread = [](const at::Tensor& flag) {
    std::thread([data = flag.data_ptr<int32_t>()] {
      folly::atomic_ref<int32_t>(*data).store(1, std::memory_order_release);
    }).join();
  };
  // The first launch of a kernel can wait for pending host functions (lazy
  // module loading), so the kernels queued after the wait are loaded first,
  // behind a flag that is already set.
  wait_then_copy(at::ones({1}, at::kInt), 10000).first.synchronize();

  const auto ready = at::zeros({1}, at::kInt);
  const auto [held, held_host] = wait_then_copy(ready, 10000);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_FALSE(held.query());
  set_from_another_thread(ready);
  held.synchronize();
  EXPECT_EQ(held_host.item<int32_t>(), 7);
  EXPECT_EQ(ready.item<int32_t>(), 1);
  EXPECT_EQ(timeouts.item<int64_t>(), 0);

  const auto unset = at::zeros({1}, at::kInt);
  const auto start = std::chrono::steady_clock::now();
  const auto [released, released_host] = wait_then_copy(unset, 300);
  released.synchronize();
  EXPECT_GE(
      std::chrono::steady_clock::now() - start, std::chrono::milliseconds(300));
  EXPECT_EQ(released_host.item<int32_t>(), 7);
  EXPECT_EQ(unset.item<int32_t>(), 2);
  EXPECT_EQ(timeouts.item<int64_t>(), 1);

  // A wait that starts late, behind another one, gives up timeout_ms after it
  // was queued, not after it started.
  const auto first = at::zeros({1}, at::kInt);
  const auto second = at::zeros({1}, at::kInt);
  wait.call(first, at::zeros({1}, cuda), 10000, std::nullopt, std::nullopt);
  const auto [late, late_host] = wait_then_copy(second, 3000);
  std::this_thread::sleep_for(std::chrono::milliseconds(3500));
  set_from_another_thread(first);
  const auto first_set = std::chrono::steady_clock::now();
  late.synchronize();
  EXPECT_LT(
      std::chrono::steady_clock::now() - first_set,
      std::chrono::milliseconds(2500));
  EXPECT_EQ(late_host.item<int32_t>(), 7);
  EXPECT_EQ(second.item<int32_t>(), 2);
  EXPECT_EQ(timeouts.item<int64_t>(), 2);

  // A read writing its rows into what the stream reads next keeps the flag
  // publishing until they are complete, so the stream waits for it even past
  // the timeout, and does not count a timeout.
  const auto publishing = at::full({1}, 3, at::kInt);
  const auto [published, published_host] = wait_then_copy(publishing, 100);
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  EXPECT_FALSE(published.query());
  set_from_another_thread(publishing);
  published.synchronize();
  EXPECT_EQ(published_host.item<int32_t>(), 7);
  EXPECT_EQ(publishing.item<int32_t>(), 1);
  EXPECT_EQ(timeouts.item<int64_t>(), 2);

  // Freeing pinned memory calls CUDA, which a host function must not.
  const auto pinned_int = [](at::ScalarType type) {
    return at::zeros({1}, at::TensorOptions().dtype(type).pinned_memory(true));
  };
  EXPECT_THROW(
      wait.call(
          pinned_int(at::kInt),
          at::zeros({1}, cuda),
          1000,
          std::nullopt,
          std::nullopt),
      c10::Error);
  EXPECT_THROW(
      wait.call(
          at::zeros({1}, at::kInt),
          at::zeros({1}, cuda),
          1000,
          pinned_int(at::kLong),
          std::nullopt),
      c10::Error);
}

// With timing totals, a wait adds 1, the microseconds from its queueing to its
// start, and the microseconds from its start to its end to them. A wait queued
// behind another on the same stream spends that one's spin in its queue, and a
// wait that times out ends at its timeout.
TEST(KvHbmCacheWaitHostFlagTest, AddsItsQueueAndSpinTimeToTheTimingTotals) {
  if (at::getNumGPUs() < 1) {
    GTEST_SKIP() << "Needs a GPU";
  }
  const auto wait = wait_host_flag_op();
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);
  const auto anchor = at::zeros({1}, cuda);
  const auto ready = at::zeros({1}, at::kInt);
  const auto spun = at::zeros({3}, at::kLong);
  const auto queued = at::zeros({3}, at::kLong);
  const auto timed_out = at::zeros({3}, at::kLong);

  wait.call(ready, anchor, 10000, std::nullopt, spun);
  wait.call(at::ones({1}, at::kInt), anchor, 10000, std::nullopt, queued);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  std::thread([flag = ready.data_ptr<int32_t>()] {
    folly::atomic_ref<int32_t>(*flag).store(1, std::memory_order_release);
  }).join();
  wait.call(at::zeros({1}, at::kInt), anchor, 100, std::nullopt, timed_out);
  c10::Event done(at::kCUDA);
  done.record(c10::impl::VirtualGuardImpl(at::kCUDA).getStream(cuda));
  done.synchronize();

  const auto totals = [](const at::Tensor& timing) {
    const auto* values = timing.const_data_ptr<int64_t>();
    return std::vector<int64_t>(values, values + 3);
  };
  // Started on the idle stream and spun until its flag was set 300 ms later.
  const auto first = totals(spun);
  EXPECT_EQ(first[0], 1);
  EXPECT_GE(first[1] + first[2], 300000);
  EXPECT_GE(first[2], 200000);
  // Queued behind the first until then, and found its flag set.
  const auto second = totals(queued);
  EXPECT_EQ(second[0], 1);
  EXPECT_GE(second[1], 300000);
  EXPECT_LT(second[2], 100000);
  const auto third = totals(timed_out);
  EXPECT_EQ(third[0], 1);
  EXPECT_GE(third[1] + third[2], 100000);

  EXPECT_THROW(
      wait.call(
          at::zeros({1}, at::kInt),
          anchor,
          1000,
          std::nullopt,
          at::zeros(
              {3}, at::TensorOptions().dtype(at::kLong).pinned_memory(true))),
      c10::Error);
}

// The admission stream of a device's caches is one that no other code gets:
// the op returns the same stream at every call, one per device, and the stream
// pool never returns it.
TEST(KvHbmCachePrivateStreamTest, IsTheSameStreamAndNoneOfThePool) {
  if (at::getNumGPUs() < 2) {
    GTEST_SKIP() << "Needs 2 GPUs";
  }
  using Signature = std::vector<int64_t>(const at::Tensor&);
  const auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("fbgemm::kv_hbm_cache_private_stream", "")
          .typed<Signature>();
  const auto private_stream = [&](int device) {
    const auto packed = op.call(at::zeros({1}, c10::Device(at::kCUDA, device)));
    return c10::Stream::unpack3(
        packed.at(0),
        static_cast<c10::DeviceIndex>(packed.at(1)),
        static_cast<c10::DeviceType>(packed.at(2)));
  };
  const c10::Device cuda(at::kCUDA, 0);
  const auto stream = private_stream(0);
  EXPECT_EQ(stream.device(), cuda);
  EXPECT_EQ(private_stream(0), stream);
  EXPECT_EQ(private_stream(1).device(), c10::Device(at::kCUDA, 1));
  EXPECT_NE(private_stream(1), stream);
  const c10::impl::VirtualGuardImpl impl(at::kCUDA);
  for (const bool high_priority : {false, true}) {
    for (int i = 0; i < 32; ++i) {
      EXPECT_NE(impl.getStreamFromGlobalPool(cuda, high_priority), stream);
    }
  }
  const c10::StreamGuard stream_guard(stream);
  EXPECT_EQ(at::ones({4}, cuda).sum().item<float>(), 4);
}

// kv_hbm_cache_mapped_rows returns a CPU view and a device view of one buffer:
// a kernel reading the device view sees the rows last written through the CPU
// view, each time they are rewritten, and the CPU view sees what a kernel
// writes.
TEST(KvHbmCacheMappedRowsTest, DeviceKernelsAccessTheRowsWrittenOnTheHost) {
  if (at::getNumGPUs() < 1) {
    GTEST_SKIP() << "Needs a GPU";
  }
  using Signature =
      std::tuple<at::Tensor, at::Tensor>(int64_t, int64_t, const at::Tensor&);
  const auto mapped_rows =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("fbgemm::kv_hbm_cache_mapped_rows", "")
          .typed<Signature>();
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);
  const auto [host, device] = mapped_rows.call(4, 80, at::zeros({1}, cuda));
  EXPECT_TRUE(host.is_cpu());
  EXPECT_EQ(device.device(), cuda);
  EXPECT_EQ(host.sizes().vec(), (std::vector<int64_t>{4, 80}));
  EXPECT_EQ(device.sizes().vec(), (std::vector<int64_t>{4, 80}));

  for (const int64_t salt : {1, 2}) {
    const auto rows = (at::arange(320, at::kLong) * salt)
                          .remainder(251)
                          .to(at::kByte)
                          .view({4, 80});
    host.copy_(rows);
    EXPECT_TRUE(device.to(at::kInt).cpu().equal(rows.to(at::kInt))) << salt;
  }
  device.fill_(7);
  c10::impl::VirtualGuardImpl(at::kCUDA).synchronizeDevice(0);
  EXPECT_TRUE(host.eq(7).all().item<bool>());
}

// kv_hbm_cache_lookup_direct_mapped serves the hit rows, hits, LRU stamps and
// misses that kv_hbm_cache_lookup_direct does, with the misses in compact
// order instead of sorted: its host miss keys are its device miss keys, and
// every miss position maps through its slot and that slot's rank to its own
// key. The second lookup reuses the buffer under the next sequence number.
TEST(KvHbmCacheLookupDirectMappedTest, ServesWhatTheSynchronizedLookupServes) {
  if (at::getNumGPUs() < 1) {
    GTEST_SKIP() << "Needs a GPU";
  }
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);
  const auto cached = at::arange(10, 30, at::kLong);
  const auto [host, device] = zeroed_mapped_status(64);
  for (int64_t sequence = 1; sequence <= 2; ++sequence) {
    SCOPED_TRACE("sequence " + std::to_string(sequence));
    // Cached and uncached ids, repeated, and -1, which never hits.
    const auto keys = at::cat(
        {at::arange(5 * sequence, 25 + 5 * sequence, at::kLong),
         at::arange(40, at::kLong).remainder(17 + sequence).add(100),
         at::tensor({-1, 12, -1}, at::kLong)});
    const auto hit = at::isin(keys, cached);
    const auto hit_positions = hit.nonzero().squeeze(1);
    // Way w holds key w + 10 and bytes w + 1.
    const auto expected_hit_rows = (keys.index_select(0, hit_positions) - 9)
                                       .to(at::kByte)
                                       .unsqueeze(1)
                                       .expand({hit_positions.numel(), 80});
    const auto expected_misses = std::get<0>(
        at::_unique2(keys.masked_select(hit.logical_not()), /*sorted=*/true));
    const auto stamped = at::isin(cached, keys);
    const auto expected_lru =
        at::cat({stamped.to(at::kLong) * 7, at::zeros({12}, at::kLong)})
            .view({1, 32});
    const OneSetCache synchronized_cache(cached);
    const OneSetCache mapped_cache(cached);

    const auto [rows, miss_keys, miss_slots, miss_rank, hits] =
        lookup_direct_op().call(
            keys.to(cuda),
            synchronized_cache.tags,
            synchronized_cache.rows,
            synchronized_cache.lru,
            7);
    const auto
        [mapped_rows,
         mapped_miss_keys,
         mapped_miss_keys_cpu,
         mapped_miss_slots,
         mapped_miss_rank,
         mapped_hits,
         mapped_copied] =
            lookup_direct_mapped_op().call(
                keys.to(cuda),
                mapped_cache.tags,
                mapped_cache.rows,
                mapped_cache.lru,
                7,
                host,
                device,
                sequence);

    EXPECT_EQ(hits, stamped.sum().item<int64_t>());
    EXPECT_EQ(mapped_hits, hits);
    EXPECT_EQ(mapped_copied, kMappedFromBuffer);
    EXPECT_TRUE(miss_slots.cpu().lt(0).equal(hit));
    EXPECT_TRUE(mapped_miss_slots.cpu().lt(0).equal(hit));
    EXPECT_TRUE(
        rows.cpu().index_select(0, hit_positions).equal(expected_hit_rows));
    EXPECT_TRUE(mapped_rows.cpu()
                    .index_select(0, hit_positions)
                    .equal(expected_hit_rows));
    EXPECT_TRUE(synchronized_cache.lru.cpu().equal(expected_lru));
    EXPECT_TRUE(mapped_cache.lru.cpu().equal(expected_lru));
    EXPECT_TRUE(miss_keys.cpu().equal(expected_misses));
    EXPECT_TRUE(mapped_miss_keys_cpu.equal(mapped_miss_keys.cpu()));
    EXPECT_TRUE(
        std::get<0>(mapped_miss_keys_cpu.sort()).equal(expected_misses));
    expect_misses_map_to_their_keys(keys, miss_slots, miss_rank, miss_keys);
    expect_misses_map_to_their_keys(
        keys, mapped_miss_slots, mapped_miss_rank, mapped_miss_keys);
  }
}

// Miss keys that do not fit in the buffer, none or 4 of the 10 here, are copied
// from the device; the buffer still holds [sequence, hits, misses].
TEST(
    KvHbmCacheLookupDirectMappedTest,
    CopiesMissKeysThatDoNotFitFromTheDevice) {
  if (at::getNumGPUs() < 1) {
    GTEST_SKIP() << "Needs a GPU";
  }
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);
  const auto uncached = at::arange(100, 110, at::kLong);
  const auto keys = at::cat({uncached, at::arange(10, 15, at::kLong)});
  for (const int64_t capacity : {0, 4}) {
    SCOPED_TRACE("capacity " + std::to_string(capacity));
    const OneSetCache cache(at::arange(10, 30, at::kLong));
    const auto [host, device] = zeroed_mapped_status(capacity);

    const auto
        [rows, miss_keys, miss_keys_cpu, miss_slots, miss_rank, hits, copied] =
            lookup_direct_mapped_op().call(
                keys.to(cuda),
                cache.tags,
                cache.rows,
                cache.lru,
                1,
                host,
                device,
                1);

    EXPECT_EQ(hits, 5);
    EXPECT_EQ(copied, kMappedKeysCopied);
    EXPECT_TRUE(miss_keys_cpu.equal(miss_keys.cpu()));
    EXPECT_TRUE(std::get<0>(miss_keys_cpu.sort()).equal(uncached));
    const auto* header = host.const_data_ptr<int64_t>();
    EXPECT_EQ(
        std::vector<int64_t>(header, header + 3),
        (std::vector<int64_t>{1, 5, 10}));
  }
}

// A lookup given the CPU view of one buffer and the device view of another
// never finds its sequence number where it polls, so once its stream is idle it
// copies its status and miss keys from the device, and says so. The buffer it
// polled stays as it was.
TEST(
    KvHbmCacheLookupDirectMappedTest,
    CopiesAStatusThatWasNotPublishedFromTheDevice) {
  if (at::getNumGPUs() < 1) {
    GTEST_SKIP() << "Needs a GPU";
  }
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);
  const OneSetCache cache(at::arange(10, 30, at::kLong));
  const auto uncached = at::arange(100, 110, at::kLong);
  const auto keys = at::cat({uncached, at::arange(10, 15, at::kLong)});
  const auto polled = zeroed_mapped_status(64);
  const auto published = zeroed_mapped_status(64);

  const auto
      [rows, miss_keys, miss_keys_cpu, miss_slots, miss_rank, hits, copied] =
          lookup_direct_mapped_op().call(
              keys.to(cuda),
              cache.tags,
              cache.rows,
              cache.lru,
              1,
              polled.first,
              published.second,
              1);

  EXPECT_EQ(copied, kMappedStatusCopied);
  EXPECT_EQ(hits, 5);
  EXPECT_TRUE(miss_keys_cpu.equal(miss_keys.cpu()));
  EXPECT_TRUE(std::get<0>(miss_keys_cpu.sort()).equal(uncached));
  expect_misses_map_to_their_keys(keys, miss_slots, miss_rank, miss_keys);
  const auto* header = polled.first.const_data_ptr<int64_t>();
  EXPECT_EQ(
      std::vector<int64_t>(header, header + 3),
      (std::vector<int64_t>{0, 0, 0}));
}

// A lookup waits for its own sequence number: while its kernels are held behind
// a host function, it does not return the status and miss keys of the previous
// lookup, still in the buffer, and once they run it returns its own. A sequence
// number already published there is rejected.
TEST(KvHbmCacheLookupDirectMappedTest, WaitsForItsOwnSequenceNumber) {
  if (at::getNumGPUs() < 1) {
    GTEST_SKIP() << "Needs a GPU";
  }
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);
  const OneSetCache cache(at::arange(10, 30, at::kLong));
  const auto status = zeroed_mapped_status(64);
  // The sorted host miss keys of a lookup of keys already on the device.
  const auto sorted_misses = [&](const at::Tensor& keys, int64_t sequence) {
    const c10::DeviceGuard thread_guard(cuda);
    const auto result = lookup_direct_mapped_op().call(
        keys,
        cache.tags,
        cache.rows,
        cache.lru,
        sequence,
        status.first,
        status.second,
        sequence);
    return std::get<0>(std::get<2>(result).sort());
  };
  const auto first = at::arange(100, 110, at::kLong);
  const auto second = at::arange(200, 205, at::kLong);
  const auto second_on_device = second.to(cuda);
  EXPECT_TRUE(sorted_misses(first.to(cuda), 1).equal(first));

  const auto ready = at::zeros({1}, at::kInt);
  wait_host_flag_op().call(
      ready, cache.tags, 60000, std::nullopt, std::nullopt);
  auto pending = std::async(
      std::launch::async, [&] { return sorted_misses(second_on_device, 2); });
  EXPECT_EQ(
      pending.wait_for(std::chrono::milliseconds(300)),
      std::future_status::timeout);
  folly::atomic_ref<int32_t>(*ready.data_ptr<int32_t>())
      .store(1, std::memory_order_release);
  EXPECT_TRUE(pending.get().equal(second));

  EXPECT_THROW(sorted_misses(second_on_device, 2), c10::Error);
}

// kv_hbm_cache_wait_value_flag returns a CPU view and a device view of one
// unset flag. kv_hbm_cache_wait_value holds the work queued after it on its
// stream until another thread sets the flag to 1, as a finished read does, or
// to 2, as the deadline thread does; once the stream is past the wait, the
// flag can be unset and waited on again.
TEST(KvHbmCacheWaitValueTest, HoldsTheStreamUntilTheFlagIsAtLeastOne) {
  if (at::getNumGPUs() < 1) {
    GTEST_SKIP() << "Needs a GPU";
  }
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);
  const auto flag = wait_value_flag_op().call(at::zeros({1}, cuda));
  const auto& host = std::get<0>(flag);
  const auto& device = std::get<1>(flag);
  const SetFlagAtExit set_at_exit{host};
  EXPECT_TRUE(host.is_cpu());
  EXPECT_EQ(device.device(), cuda);
  EXPECT_EQ(host.item<int32_t>(), 0);
  // Queues the wait, then a device add whose result is copied to the host.
  const auto wait_then_copy = [&] {
    const auto values = at::zeros({1}, at::TensorOptions(cuda).dtype(at::kInt));
    auto copied_host =
        at::zeros({1}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
    wait_value_op().call(device);
    copied_host.copy_(values.add(7), /*non_blocking=*/true);
    c10::Event copied(at::kCUDA);
    copied.record(c10::impl::VirtualGuardImpl(at::kCUDA).getStream(cuda));
    return std::make_pair(std::move(copied), copied_host);
  };
  // As in HoldsTheStreamUntilTheFlagIsSetOrTimesOut, the kernels queued after
  // the wait are loaded first, behind a set flag.
  store_flag(host, 1);
  wait_then_copy().first.synchronize();

  for (const int32_t released : {1, 2}) {
    SCOPED_TRACE("released by " + std::to_string(released));
    store_flag(host, 0);
    const auto [held, held_host] = wait_then_copy();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_FALSE(held.query());
    store_flag(host, released);
    held.synchronize();
    EXPECT_EQ(held_host.item<int32_t>(), 7);
  }

  EXPECT_THROW(wait_value_op().call(host), c10::Error);
}

// A stream waiting on a flag occupies no host thread: while it waits, a host
// function queued on the other GPU runs. ROCm runs the host functions of all
// streams of a process on one runtime thread, which a host function that polls
// for a read keeps until the read is done.
TEST(KvHbmCacheWaitValueTest, LeavesHostFunctionsOfOtherGpusFreeToRun) {
  if (at::getNumGPUs() < 2) {
    GTEST_SKIP() << "Needs 2 GPUs";
  }
  const c10::Device first(at::kCUDA, 0);
  const c10::Device second(at::kCUDA, 1);
  const c10::impl::VirtualGuardImpl impl(at::kCUDA);
  const auto flag = [&] {
    const c10::DeviceGuard guard(first);
    return wait_value_flag_op().call(at::zeros({1}, first));
  }();
  const SetFlagAtExit set_at_exit{std::get<0>(flag)};
  c10::Event waited(at::kCUDA);
  {
    const c10::DeviceGuard guard(first);
    wait_value_op().call(std::get<1>(flag));
    waited.record(impl.getStream(first));
  }
  c10::Event ran(at::kCUDA);
  {
    const c10::DeviceGuard guard(second);
    wait_host_flag_op().call(
        at::ones({1}, at::kInt),
        at::zeros({1}, second),
        10000,
        std::nullopt,
        std::nullopt);
    ran.record(impl.getStream(second));
  }

  ran.synchronize();
  EXPECT_FALSE(waited.query());
  store_flag(std::get<0>(flag), 1);
  waited.synchronize();
}

// With --kv_hbm_cache_async_fetch_threads a direct-output lookup serves what a
// synchronous one does: cached hits, the backend's rows of its misses, and
// zero rows for absent ids. Once its read has finished, the keys it read are
// cached. Without direct output, lookups stay synchronous.
TEST_P(HbmGenerationTest, AsyncFetchServesTheRowsOfASyncLookup) {
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const auto stored = at::arange(100, 140, at::kLong);
  full_->set_embeddings(stored, key_rows(stored), 1000);
  const int64_t reads_per_lookup = GetParam() ? 1 : 0;
  const auto cached = stored.narrow(0, 0, 16);
  EXPECT_TRUE(
      read_keys(full_, cached, 0).equal(expected_key_rows(cached, stored)));
  ASSERT_TRUE(wait_async_fetches(full_, reads_per_lookup));

  // Hits, misses, repeated keys, and the absent ids 7 and -1.
  const auto keys =
      at::cat({stored.flip(0), cached, at::tensor({7, -1, 7}, at::kLong)});
  EXPECT_TRUE(read_keys(full_, keys, 0).equal(expected_key_rows(keys, stored)));
  ASSERT_TRUE(wait_async_fetches(full_, 2 * reads_per_lookup));
  const auto reads = 2 * reads_per_lookup;
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{reads, 0, 0, reads, 0, reads}));

  const auto misses = full_->get_hbm_cache_stats()[1];
  EXPECT_TRUE(
      read_keys(full_, stored, 0).equal(expected_key_rows(stored, stored)));
  EXPECT_EQ(full_->get_hbm_cache_stats()[1], misses);
}

// The lookup returns before the read of its misses has written any row, and
// its stream runs nothing queued after the lookup, its own copy of the rows
// included, until the read is done.
TEST_P(HbmGenerationTest, AsyncFetchHoldsTheStreamUntilTheMissesAreRead) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const auto keys = at::arange(100, 140, at::kLong);
  full_->set_embeddings(keys, key_rows(keys), 1000);
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read_before_rows(gate);
  const ReleaseGate release{gate};
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);

  const auto rows = full_->get_embeddings(keys.to(cuda));
  ASSERT_TRUE(gate->wait_entered());
  auto host = at::empty(
      {keys.numel(), 80},
      at::TensorOptions().dtype(at::kByte).pinned_memory(true));
  host.copy_(rows, /*non_blocking=*/true);
  c10::Event copied(at::kCUDA);
  copied.record(c10::impl::VirtualGuardImpl(at::kCUDA).getStream(cuda));
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_FALSE(copied.query());

  gate->release();
  copied.synchronize();
  EXPECT_TRUE(host.equal(expected_key_rows(keys, keys)));
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  // The stream saw the read finish, rather than giving up on it.
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{1, 0, 0, 1, 0, 1}));
}

// A failed read serves zero rows for the lookup's misses and the cached rows
// for its hits, releases the stream, is counted and exported, and admits
// nothing.
TEST_P(HbmGenerationTest, AsyncFetchFailureServesZeroRowsForTheMisses) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const auto stored = at::arange(100, 140, at::kLong);
  full_->set_embeddings(stored, key_rows(stored), 1000);
  const auto cached = stored.narrow(0, 0, 16);
  EXPECT_TRUE(
      read_keys(full_, cached, 0).equal(expected_key_rows(cached, stored)));
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  const auto admitted = full_->get_hbm_cache_stats()[2];
  const auto exported_errors = exported_async_fetch_failures("errors");

  backend_->fail_next_read();
  EXPECT_TRUE(
      read_keys(full_, stored, 0).equal(expected_key_rows(stored, cached)));
  ASSERT_TRUE(wait_async_fetches(full_, 2));
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{2, 1, 0, 1, 0, 2}));
  EXPECT_EQ(exported_async_fetch_failures("errors"), exported_errors + 1);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
  EXPECT_TRUE(
      read_keys(full_, stored, 0).equal(expected_key_rows(stored, stored)));
  EXPECT_TRUE(wait_async_fetches(full_, 3));
}

// A read that outlasts --kv_hbm_cache_async_fetch_timeout_ms releases the
// lookup's stream at the timeout with zero rows for the misses and admits
// nothing. The timeout is counted when the stream stops waiting, and exported
// by the next lookup of the cache, before the read returns.
TEST_P(HbmGenerationTest, AsyncFetchTimeoutReleasesTheStreamAndAdmitsNothing) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch(/*timeout_ms=*/100);
  const auto keys = at::arange(100, 140, at::kLong);
  const auto cached = at::arange(200, 240, at::kLong);
  full_->set_embeddings(keys, key_rows(keys), 1000);
  full_->set_embeddings(cached, key_rows(cached), 1000);
  EXPECT_TRUE(
      read_keys(full_, cached, 0).equal(expected_key_rows(cached, cached)));
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  const auto admitted = full_->get_hbm_cache_stats()[2];
  const auto exported_timeouts = exported_async_fetch_failures("timeouts");
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read_before_rows(gate);
  const ReleaseGate release{gate};

  // The read cannot write a row before the gate is released, so only the
  // timeout lets the copy of the rows to the host complete.
  EXPECT_TRUE(read_keys(full_, keys, 0)
                  .equal(at::zeros({keys.numel(), 80}, at::kByte)));
  EXPECT_TRUE(gate->wait_entered());
  EXPECT_EQ(full_->get_hbm_cache_async_fetch_stats()[2], 1);
  {
    // A lookup of cached rows on another stream, which reads nothing.
    const c10::StreamGuard stream_guard(
        c10::impl::VirtualGuardImpl(at::kCUDA).getStreamFromGlobalPool(
            c10::Device(at::kCUDA, 0)));
    EXPECT_TRUE(
        read_keys(full_, cached, 0).equal(expected_key_rows(cached, cached)));
  }
  EXPECT_EQ(exported_async_fetch_failures("timeouts"), exported_timeouts + 1);
  gate->release();
  ASSERT_TRUE(wait_async_fetches(full_, 2));
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{2, 0, 1, 1, 0, 2}));
  EXPECT_EQ(exported_async_fetch_failures("timeouts"), exported_timeouts + 1);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
}

// A read that wrote its rows but returns after the timeout never publishes
// them: the stream that stopped waiting serves zero rows for the misses rather
// than rows read while it copied them, nothing is admitted, and a later lookup
// reads the rows again.
TEST_P(HbmGenerationTest, AsyncFetchTimeoutServesZeroRowsOfAReadThatWroteThem) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch(/*timeout_ms=*/200);
  const auto keys = at::arange(100, 140, at::kLong);
  full_->set_embeddings(keys, key_rows(keys), 1000);
  const auto admitted = full_->get_hbm_cache_stats()[2];
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read(gate);
  const ReleaseGate release{gate};

  EXPECT_TRUE(read_keys(full_, keys, 0)
                  .equal(at::zeros({keys.numel(), 80}, at::kByte)));
  EXPECT_TRUE(gate->wait_entered());
  gate->release();
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{1, 0, 1, 0, 0, 1}));
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
  EXPECT_TRUE(read_keys(full_, keys, 0).equal(expected_key_rows(keys, keys)));
}

// A lookup that throws after its stream's wait was queued releases the stream
// at once rather than at the timeout, and admits nothing; its read finishes.
TEST_P(HbmGenerationTest, AsyncFetchThrowAfterTheWaitReleasesTheStream) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch(/*timeout_ms=*/60000);
  const auto keys = at::arange(100, 140, at::kLong);
  full_->set_embeddings(keys, key_rows(keys), 1000);
  const auto admitted = full_->get_hbm_cache_stats()[2];
  {
    const AsyncFetchHook fail(
        [] { throw std::runtime_error("Controlled failure after the wait"); });
    EXPECT_THROW(read_keys(full_, keys, 0), std::runtime_error);
  }
  const auto start = std::chrono::steady_clock::now();
  c10::impl::VirtualGuardImpl(at::kCUDA)
      .getStream(c10::Device(at::kCUDA, 0))
      .synchronize();
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(30));
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{1, 0, 0, 0, 0, 1}));
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);
  EXPECT_TRUE(read_keys(full_, keys, 0).equal(expected_key_rows(keys, keys)));
}

// Asynchronous lookups on pool streams, which other code may share, serve the
// stored rows, and their reads are admitted.
TEST_P(HbmGenerationTest, AsyncFetchOnPoolStreamsServesTheRows) {
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const auto stored = at::arange(100, 180, at::kLong);
  full_->set_embeddings(stored, key_rows(stored), 1000);
  const int64_t reads = GetParam() ? 2 : 0;
  const c10::Device cuda(at::kCUDA, 0);
  const c10::impl::VirtualGuardImpl impl(at::kCUDA);
  const auto first = stored.narrow(0, 0, 40);
  const auto second = stored.narrow(0, 40, 40);
  {
    const c10::StreamGuard stream_guard(impl.getStreamFromGlobalPool(cuda));
    EXPECT_TRUE(
        read_keys(full_, first, 0).equal(expected_key_rows(first, stored)));
  }
  const c10::StreamGuard stream_guard(impl.getStreamFromGlobalPool(cuda));
  EXPECT_TRUE(
      read_keys(full_, second, 0).equal(expected_key_rows(second, stored)));
  ASSERT_TRUE(wait_async_fetches(full_, reads));
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{reads, 0, 0, reads, 0, reads}));
  const auto misses = full_->get_hbm_cache_stats()[1];
  EXPECT_TRUE(
      read_keys(full_, stored, 0).equal(expected_key_rows(stored, stored)));
  EXPECT_EQ(full_->get_hbm_cache_stats()[1], misses);
}

// A read that the read pool rejects is read on the lookup's thread before its
// stream waits for it. An admission that the admission pool rejects on a read
// thread, which must not wait for a device, is left to the next lookup, which
// admits it.
TEST_P(HbmGenerationTest, AsyncFetchPoolRejectionsStillServeAndAdmitTheRows) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  struct NoRejections {
    ~NoRejections() {
      set_kv_hbm_cache_async_pool_rejections_for_testing(0, 0);
    }
  } no_rejections;
  const auto stored = at::arange(100, 220, at::kLong);
  full_->set_embeddings(stored, key_rows(stored), 1000);
  const auto first = stored.narrow(0, 0, 40);
  const auto second = stored.narrow(0, 40, 40);
  const auto third = stored.narrow(0, 80, 40);
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);

  set_kv_hbm_cache_async_pool_rejections_for_testing(1, 0);
  EXPECT_TRUE(
      read_keys(full_, first, 0).equal(expected_key_rows(first, stored)));
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{1, 0, 0, 1, 0, 1}));

  // The read finishes after the lookup's thread, so the read thread hands the
  // fetch to the admission pool, which rejects it.
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read_before_rows(gate);
  const ReleaseGate release{gate};
  set_kv_hbm_cache_async_pool_rejections_for_testing(0, 1);
  const auto rows = full_->get_embeddings(second.to(cuda));
  ASSERT_TRUE(gate->wait_entered());
  gate->release();
  EXPECT_TRUE(rows.cpu().equal(expected_key_rows(second, stored)));
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (!kv_hbm_cache_async_orphans_pending_for_testing() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(kv_hbm_cache_async_orphans_pending_for_testing());
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{2, 0, 0, 1, 0, 1}));

  EXPECT_TRUE(
      read_keys(full_, third, 0).equal(expected_key_rows(third, stored)));
  ASSERT_TRUE(wait_async_fetches(full_, 3));
  EXPECT_FALSE(kv_hbm_cache_async_orphans_pending_for_testing());
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{3, 0, 0, 3, 0, 3}));
  const auto misses = full_->get_hbm_cache_stats()[1];
  EXPECT_TRUE(
      read_keys(full_, second, 0).equal(expected_key_rows(second, stored)));
  EXPECT_EQ(full_->get_hbm_cache_stats()[1], misses);
}

// An admission left to the next lookup is admitted by it also once
// --kv_hbm_cache_async_fetch_threads is back at 0, though that lookup reads its
// own misses synchronously, so the orphan does not keep its lookup's place
// among the direct lookups its cache runs at once.
TEST_P(HbmGenerationTest, AsyncFetchOrphanIsAdoptedAfterThePoolsAreTurnedOff) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  struct NoRejections {
    ~NoRejections() {
      set_kv_hbm_cache_async_pool_rejections_for_testing(0, 0);
    }
  } no_rejections;
  const auto stored = at::arange(100, 180, at::kLong);
  full_->set_embeddings(stored, key_rows(stored), 1000);
  const auto first = stored.narrow(0, 0, 40);
  const auto second = stored.narrow(0, 40, 40);
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);
  {
    const AsyncFetch async_fetch;
    auto gate = std::make_shared<Gate>();
    backend_->pause_next_read_before_rows(gate);
    const ReleaseGate release{gate};
    set_kv_hbm_cache_async_pool_rejections_for_testing(0, 1);
    const auto rows = full_->get_embeddings(first.to(cuda));
    ASSERT_TRUE(gate->wait_entered());
    gate->release();
    EXPECT_TRUE(rows.cpu().equal(expected_key_rows(first, stored)));
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!kv_hbm_cache_async_orphans_pending_for_testing() &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(kv_hbm_cache_async_orphans_pending_for_testing());
  }
  ASSERT_EQ(FLAGS_kv_hbm_cache_async_fetch_threads, 0);

  EXPECT_TRUE(
      read_keys(full_, second, 0).equal(expected_key_rows(second, stored)));
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  EXPECT_FALSE(kv_hbm_cache_async_orphans_pending_for_testing());
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{1, 0, 0, 1, 0, 1}));
  const auto misses = full_->get_hbm_cache_stats()[1];
  EXPECT_TRUE(
      read_keys(full_, first, 0).equal(expected_key_rows(first, stored)));
  EXPECT_EQ(full_->get_hbm_cache_stats()[1], misses);
}

// A direct lookup keeps its place among the 4 a cache runs at once until its
// read is admitted, so while 4 are in flight the next direct lookup reads its
// misses synchronously through the sorted lookup, as before, and with the
// pools on is exported as a capacity fallback.
TEST_P(HbmGenerationTest, AsyncFetchCapacityFallbacksAreExported) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const auto stored = at::arange(100, 200, at::kLong);
  full_->set_embeddings(stored, key_rows(stored), 1000);
  const auto fallbacks = exported_cuda0_sum("direct_capacity_fallbacks");
  auto gate = std::make_shared<Gate>();
  std::atomic<int> held{0};
  const AsyncFetchHook hold([&] {
    ++held;
    gate->pause();
  });
  std::vector<std::future<at::Tensor>> lookups;
  lookups.reserve(4);
  // Released before the lookups are waited for.
  const ReleaseGate release{gate};
  for (int lookup = 0; lookup < 4; ++lookup) {
    lookups.push_back(std::async(std::launch::async, [&, lookup] {
      const c10::StreamGuard stream_guard(
          c10::impl::VirtualGuardImpl(at::kCUDA).getStreamFromGlobalPool(
              c10::Device(at::kCUDA, 0)));
      return read_keys(full_, stored.narrow(0, 20 * lookup, 20), 0);
    }));
  }
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (held.load() < 4 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_EQ(held.load(), 4);

  const auto last = stored.narrow(0, 80, 20);
  EXPECT_TRUE(read_keys(full_, last, 0).equal(expected_key_rows(last, stored)));
  EXPECT_EQ(exported_cuda0_sum("direct_capacity_fallbacks"), fallbacks + 1);
  EXPECT_EQ(full_->get_hbm_cache_direct_output_stats()[3], 1);
  gate->release();
  for (int lookup = 0; lookup < 4; ++lookup) {
    const auto keys = stored.narrow(0, 20 * lookup, 20);
    EXPECT_TRUE(lookups[lookup].get().equal(expected_key_rows(keys, stored)));
  }
  ASSERT_TRUE(wait_async_fetches(full_, 4));
  // The fifth lookup read its misses on its own thread.
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{4, 0, 0, 4, 0, 4}));
}

// A lookup queues the read of its misses before its stream waits for it, so a
// wait for the whole device on the lookup's thread right after that, as an
// allocator freeing cached memory does, ends with the read instead of making
// the stream give up on it.
TEST_P(HbmGenerationTest, AsyncFetchReadIsQueuedBeforeTheStreamWaitsForIt) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const auto keys = at::arange(100, 140, at::kLong);
  full_->set_embeddings(keys, key_rows(keys), 1000);
  const AsyncFetchHook device_wait(
      [] { c10::impl::VirtualGuardImpl(at::kCUDA).synchronizeDevice(0); });

  EXPECT_TRUE(read_keys(full_, keys, 0).equal(expected_key_rows(keys, keys)));
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{1, 0, 0, 1, 0, 1}));
}

// A backend write that completes after a lookup's asynchronous read but before
// its deferred admission rejects the admission, as it does for a synchronous
// read: the lookup serves the rows it read, and the next lookup reads the
// written rows and admits them, more than the host admission takes at once, so
// that the lookup after it misses nothing.
TEST_P(HbmGenerationTest, AsyncFetchAdmissionAfterCompletedUpdateIsRejected) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const auto keys = at::arange(40, at::kLong);
  full_->set_embeddings(keys, at::full({40, 72}, 10, at::kByte), 1000);
  {
    // The admission cannot start before the lookup's thread is past the hook,
    // so the write lands between the read and the admission. Pausing the read
    // across the write instead would deadlock until the timeout: the write's
    // allocations can wait for the lookup's stream, which waits for the read.
    const AsyncFetchHook write_after_read([&] {
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(60);
      while (full_->get_hbm_cache_async_fetch_stats()[0] < 1 &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      early_->set_embeddings(keys, at::full({40, 72}, 20, at::kByte), 1000);
    });
    expect_rows(read_keys(full_, keys, 0), 10);
  }
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  EXPECT_EQ(full_->get_hbm_cache_generation_stats()[3], 40);
  EXPECT_EQ(full_->get_hbm_cache_fused_admission_stats()[0], 0);

  expect_rows(read_keys(full_, keys, 0), 20);
  ASSERT_TRUE(wait_async_fetches(full_, 2));
  EXPECT_EQ(full_->get_hbm_cache_fused_admission_stats()[1], 1);
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{2, 0, 0, 2, 0, 2}));
  const auto misses = full_->get_hbm_cache_stats()[1];
  expect_rows(read_keys(full_, keys, 0), 20);
  EXPECT_EQ(full_->get_hbm_cache_stats()[1], misses);
}

// Without --kv_hbm_cache_hostfn_timing nothing is timed. With it, the host
// function in which the lookup's stream waits for its read is timed: queued on
// the idle stream, it starts at once and holds the stream until the read,
// paused for 200 ms, is done. The read's end collects the timing into the stats
// and exports it to fb303, and the stats log reports it, with and without
// --kv_hbm_cache_lookup_phase_timing.
TEST_P(HbmGenerationTest, AsyncFetchTimesItsHostFunctionWithTheFlag) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const auto keys = at::arange(100, 180, at::kLong);
  full_->set_embeddings(keys, key_rows(keys), 1000);
  const auto exported = exported_async_hostfn_timing();
  const auto untimed = keys.narrow(0, 0, 20);
  EXPECT_TRUE(
      read_keys(full_, untimed, 0).equal(expected_key_rows(untimed, keys)));
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  EXPECT_EQ(
      full_->get_hbm_cache_async_hostfn_stats(),
      (std::vector<int64_t>{0, 0, 0}));
  EXPECT_EQ(exported_async_hostfn_timing(), exported);

  const HostfnTiming hostfn_timing;
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);
  std::vector<int64_t> timed{0, 0, 0};
  for (const bool phase_timing : {false, true}) {
    SCOPED_TRACE(phase_timing ? "phase timing" : "no phase timing");
    const LookupPhaseTiming lookup_phase_timing(phase_timing);
    // 20 then 40 misses.
    const auto batch = keys.narrow(0, phase_timing ? 40 : 0, 40);
    auto gate = std::make_shared<Gate>();
    backend_->pause_next_read_before_rows(gate);
    const ReleaseGate release{gate};
    const auto rows = full_->get_embeddings(batch.to(cuda));
    ASSERT_TRUE(gate->wait_entered());
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    gate->release();
    EXPECT_TRUE(rows.cpu().equal(expected_key_rows(batch, keys)));
    ASSERT_TRUE(wait_async_fetches(full_, phase_timing ? 3 : 2));
    const auto total = full_->get_hbm_cache_async_hostfn_stats();
    ASSERT_EQ(total.size(), 3);
    const auto added = minus(total, timed);
    EXPECT_EQ(added[0], 1);
    EXPECT_GE(added[1] + added[2], 200000);
    EXPECT_GE(added[2], 100000);
    timed = total;

    const InfoLines timing_lines("window call timing");
    {
      const LookupStatsEverySecond log_stats;
      std::this_thread::sleep_for(std::chrono::milliseconds(1100));
      // A lookup without misses, whose probe logs the stats.
      EXPECT_TRUE(
          read_keys(full_, untimed, 0).equal(expected_key_rows(untimed, keys)));
    }
    const auto lines = timing_lines.lines();
    ASSERT_EQ(lines.size(), 1);
    EXPECT_NE(lines[0].find(" hostfn_waits=1 "), std::string::npos) << lines[0];
    // Only the timed lookup with misses counts as a timed call.
    EXPECT_EQ(lines[0].find(" calls=1 ") != std::string::npos, phase_timing)
        << lines[0];
  }
  EXPECT_EQ(minus(exported_async_hostfn_timing(), exported), timed);
}

// Seeded random batches of repeated, cached, uncached and absent ids, each with
// ids never read before, read through a wrapper whose asynchronous reads copy
// their rows to the device and through one whose reads leave them in a slot of
// the zero-copy ring for the padding to read in place: every round returns the
// same rows, and both caches hit, miss and admit the same keys. Each read's
// slot goes back to the 4-slot ring, so all six reads find one.
TEST_P(HbmGenerationTest, AsyncZeroCopyRowsMatchTheCopiedRows) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const auto ids = at::arange(3000, at::kLong);
  // Multiples of 3 and -1 are absent.
  const auto present_ids = ids.masked_select(ids.remainder(3).ne(0));
  const auto stored_rows = [](const at::Tensor& keys) {
    return (keys.unsqueeze(1) * 7 + at::arange(72, at::kLong))
        .remainder(255)
        .add(1)
        .to(at::kByte);
  };
  const auto make = [&] {
    auto backend = std::make_shared<ControlledBackend>();
    auto wrapper = make_wrapper(backend);
    wrapper->set_embeddings(present_ids, stored_rows(present_ids), 1000);
    return std::make_pair(backend, wrapper);
  };
  const auto [copy_backend, copy] = make();
  const auto [zero_copy_backend, zero_copy] = make();
  std::mt19937 random(20261219);
  const auto draw = [&](const at::Tensor& from, int64_t count) {
    std::uniform_int_distribution<int64_t> pick(0, from.numel() - 1);
    std::vector<int64_t> positions(count);
    for (auto& position : positions) {
      position = pick(random);
    }
    return from.index_select(0, at::tensor(positions, at::kLong));
  };
  const auto pool =
      at::cat({present_ids.narrow(0, 0, 1000), ids.narrow(0, 0, 300)});
  constexpr int64_t kRounds = 6;

  for (int64_t round = 0; round < kRounds; ++round) {
    const auto keys = at::cat(
        {draw(pool, 300),
         present_ids.narrow(0, 1000 + 20 * round, 20),
         at::full({2}, -1, at::kLong)});
    auto expected = at::zeros({keys.numel(), 80}, at::kByte);
    expected.narrow(1, 0, 72).copy_(stored_rows(keys).masked_fill_(
        at::isin(keys, present_ids).logical_not().unsqueeze(1), 0));
    const auto copied = read_keys(copy, keys, 0);
    at::Tensor in_place;
    {
      const AsyncZeroCopyRows zero_copy_rows;
      in_place = read_keys(zero_copy, keys, 0);
    }
    EXPECT_TRUE(at::equal(copied, expected)) << round;
    EXPECT_TRUE(at::equal(in_place, copied)) << round;
    ASSERT_TRUE(wait_async_fetches(copy, round + 1));
    ASSERT_TRUE(wait_async_fetches(zero_copy, round + 1));
    EXPECT_EQ(copy->get_hbm_cache_stats(), zero_copy->get_hbm_cache_stats())
        << round;
  }

  EXPECT_EQ(
      zero_copy->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{kRounds, 0, 0, 0, 0}));
  EXPECT_EQ(
      copy->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{0, 0, 0, 0, 0}));
  EXPECT_EQ(
      copy->get_hbm_cache_async_fetch_stats(),
      zero_copy->get_hbm_cache_async_fetch_stats());
}

// A read of more misses than --kv_hbm_cache_async_zero_copy_max_rows copies its
// rows to the device, counted as oversize, and a read of at most that many
// leaves them in a slot; both serve the stored rows.
TEST_P(HbmGenerationTest, AsyncZeroCopyRowsFallBackToTheCopyAboveTheSlotRows) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const AsyncZeroCopyRows zero_copy_rows(/*max_rows=*/8);
  const auto stored = at::arange(100, 140, at::kLong);
  full_->set_embeddings(stored, key_rows(stored), 1000);

  const auto over = stored.narrow(0, 0, 9);
  EXPECT_TRUE(read_keys(full_, over, 0).equal(expected_key_rows(over, stored)));
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  EXPECT_EQ(
      full_->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{0, 1, 0, 0, 1}));

  // The 9 keys read above hit; 7 new keys and the absent id 7 miss.
  const auto within =
      at::cat({over, stored.narrow(0, 9, 7), at::tensor({7}, at::kLong)});
  EXPECT_TRUE(
      read_keys(full_, within, 0).equal(expected_key_rows(within, stored)));
  ASSERT_TRUE(wait_async_fetches(full_, 2));
  EXPECT_EQ(
      full_->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{1, 1, 0, 0, 1}));
}

// A cache created while --kv_hbm_cache_async_zero_copy_rows and
// --kv_hbm_cache_async_fetch_threads are set allocates its zero-copy ring then,
// with slots of the rows --kv_hbm_cache_async_zero_copy_max_rows gave at that
// time: a later read of more misses than that copies its rows, though the flag
// now allows more.
TEST_P(HbmGenerationTest, AsyncZeroCopyRingIsAllocatedWithTheCache) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const AsyncZeroCopyRows zero_copy_rows(/*max_rows=*/8);
  const auto backend = std::make_shared<ControlledBackend>();
  const auto wrapper = make_wrapper(backend);
  wrapper->allocate_hbm_cache(c10::Device(at::kCUDA, 0));
  FLAGS_kv_hbm_cache_async_zero_copy_max_rows = 16384;
  const auto stored = at::arange(100, 140, at::kLong);
  wrapper->set_embeddings(stored, key_rows(stored), 1000);

  const auto over = stored.narrow(0, 0, 9);
  EXPECT_TRUE(
      read_keys(wrapper, over, 0).equal(expected_key_rows(over, stored)));
  ASSERT_TRUE(wait_async_fetches(wrapper, 1));
  EXPECT_EQ(
      wrapper->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{0, 1, 0, 0, 1}));
}

// A read whose admission the admission pool rejects on the read thread keeps
// its zero-copy slot, as it keeps its lease, until the next lookup admits it;
// that admission returns the slot to the ring.
TEST_P(HbmGenerationTest, AsyncZeroCopySlotReturnsWithAnOrphanedAdmission) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const AsyncZeroCopyRows zero_copy_rows;
  struct NoRejections {
    ~NoRejections() {
      set_kv_hbm_cache_async_pool_rejections_for_testing(0, 0);
    }
  } no_rejections;
  const auto stored = at::arange(100, 180, at::kLong);
  full_->set_embeddings(stored, key_rows(stored), 1000);
  const auto first = stored.narrow(0, 0, 40);
  const auto second = stored.narrow(0, 40, 40);
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);

  // The read finishes after the lookup's thread, so the read thread hands the
  // fetch to the admission pool, which rejects it.
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read_before_rows(gate);
  const ReleaseGate release{gate};
  set_kv_hbm_cache_async_pool_rejections_for_testing(0, 1);
  const auto rows = full_->get_embeddings(first.to(cuda));
  ASSERT_TRUE(gate->wait_entered());
  gate->release();
  EXPECT_TRUE(rows.cpu().equal(expected_key_rows(first, stored)));
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (!kv_hbm_cache_async_orphans_pending_for_testing() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(kv_hbm_cache_async_orphans_pending_for_testing());
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{1, 0, 0, 0, 0, 0}));
  EXPECT_EQ(
      full_->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{1, 0, 0, 1, 0}));

  EXPECT_TRUE(
      read_keys(full_, second, 0).equal(expected_key_rows(second, stored)));
  ASSERT_TRUE(wait_async_fetches(full_, 2));
  EXPECT_FALSE(kv_hbm_cache_async_orphans_pending_for_testing());
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{2, 0, 0, 2, 0, 2}));
  EXPECT_EQ(
      full_->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{2, 0, 0, 0, 0}));
}

// A lookup that throws after its stream's wait was queued, before it queued the
// padding that reads its zero-copy slot, does not hold its stream, keeps the
// slot until its read is done, and then returns it to the ring rather than
// retiring it, as no stream reads it; the slot serves the next read.
TEST_P(HbmGenerationTest, AsyncZeroCopySlotReturnsWhenTheLookupThrows) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch(/*timeout_ms=*/60000);
  const AsyncZeroCopyRows zero_copy_rows;
  const auto keys = at::arange(100, 140, at::kLong);
  full_->set_embeddings(keys, key_rows(keys), 1000);
  const auto admitted = full_->get_hbm_cache_stats()[2];
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read_before_rows(gate);
  const ReleaseGate release{gate};
  {
    const AsyncFetchHook fail(
        [] { throw std::runtime_error("Controlled failure after the wait"); });
    EXPECT_THROW(read_keys(full_, keys, 0), std::runtime_error);
  }
  const auto start = std::chrono::steady_clock::now();
  c10::impl::VirtualGuardImpl(at::kCUDA)
      .getStream(c10::Device(at::kCUDA, 0))
      .synchronize();
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(30));
  ASSERT_TRUE(gate->wait_entered());
  EXPECT_EQ(
      full_->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{1, 0, 0, 1, 0}));

  gate->release();
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{1, 0, 0, 0, 0, 1}));
  EXPECT_EQ(
      full_->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{1, 0, 0, 0, 0}));
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);

  EXPECT_TRUE(read_keys(full_, keys, 0).equal(expected_key_rows(keys, keys)));
  ASSERT_TRUE(wait_async_fetches(full_, 2));
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{2, 0, 0, 1, 0, 2}));
  EXPECT_EQ(
      full_->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{2, 0, 0, 0, 0}));
}

// A read into a zero-copy slot is still waited for: the lookup's stream runs
// nothing queued after the lookup, its own padding from the slot included,
// until the read is done.
TEST_P(HbmGenerationTest, AsyncZeroCopyRowsAreReadOnlyOnceTheReadIsDone) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const AsyncZeroCopyRows zero_copy_rows;
  const auto keys = at::arange(100, 140, at::kLong);
  full_->set_embeddings(keys, key_rows(keys), 1000);
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read_before_rows(gate);
  const ReleaseGate release{gate};
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);

  const auto rows = full_->get_embeddings(keys.to(cuda));
  ASSERT_TRUE(gate->wait_entered());
  auto host = at::empty(
      {keys.numel(), 80},
      at::TensorOptions().dtype(at::kByte).pinned_memory(true));
  host.copy_(rows, /*non_blocking=*/true);
  c10::Event copied(at::kCUDA);
  copied.record(c10::impl::VirtualGuardImpl(at::kCUDA).getStream(cuda));
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_FALSE(copied.query());

  gate->release();
  copied.synchronize();
  EXPECT_TRUE(host.equal(expected_key_rows(keys, keys)));
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{1, 0, 0, 1, 0, 1}));
  EXPECT_EQ(
      full_->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{1, 0, 0, 0, 0}));
}

// A read into a zero-copy slot that outlasts its stream's wait serves zero rows
// for its misses and keeps its slot until it is done, though the padding from
// the slot was done long before; the slot then serves the next read.
TEST_P(HbmGenerationTest, AsyncZeroCopySlotOutlivesATimedOutRead) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const AsyncZeroCopyRows zero_copy_rows;
  const auto keys = at::arange(100, 140, at::kLong);
  full_->set_embeddings(keys, key_rows(keys), 1000);
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read_before_rows(gate);
  const ReleaseGate release{gate};

  {
    const AsyncFetch short_wait(/*timeout_ms=*/100);
    EXPECT_TRUE(read_keys(full_, keys, 0)
                    .equal(at::zeros({keys.numel(), 80}, at::kByte)));
  }
  ASSERT_TRUE(gate->wait_entered());
  EXPECT_EQ(
      full_->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{1, 0, 0, 1, 0}));
  gate->release();
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  EXPECT_EQ(
      full_->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{1, 0, 0, 0, 0}));

  EXPECT_TRUE(read_keys(full_, keys, 0).equal(expected_key_rows(keys, keys)));
  ASSERT_TRUE(wait_async_fetches(full_, 2));
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{2, 0, 1, 1, 0, 2}));
  EXPECT_EQ(
      full_->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{2, 0, 0, 0, 0}));
}

// Seeded random batches of repeated, cached, uncached and absent ids, each with
// ids never read before, read through a wrapper whose direct lookups copy their
// status to the host and through one whose lookups take the mapped status,
// with synchronous and then asynchronous miss reads: every round returns the
// same rows, and both caches hit, miss and admit the same keys. The caches have
// room for every id, so no admission depends on the order of the misses. A
// lookup with hit masks then returns the same rows and masks from both. Every
// mapped lookup finds its miss keys in the buffer it reuses, and only the
// copying wrapper sorts misses.
TEST_P(HbmGenerationTest, DirectMappedStatusMatchesTheCopiedStatus) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups hand their status to the host";
  }
  const RocmFastPaths rocm_fast_paths;
  const auto ids = at::arange(3000, at::kLong);
  // Multiples of 3 and -1 are absent.
  const auto present_ids = ids.masked_select(ids.remainder(3).ne(0));
  const auto stored_rows = [](const at::Tensor& keys) {
    return (keys.unsqueeze(1) * 7 + at::arange(72, at::kLong))
        .remainder(255)
        .add(1)
        .to(at::kByte);
  };
  const auto expected_rows = [&](const at::Tensor& keys) {
    auto rows = at::zeros({keys.numel(), 80}, at::kByte);
    rows.narrow(1, 0, 72).copy_(stored_rows(keys).masked_fill_(
        at::isin(keys, present_ids).logical_not().unsqueeze(1), 0));
    return rows;
  };
  const auto make = [&] {
    auto backend = std::make_shared<ControlledBackend>();
    auto wrapper = make_unplanned_wrapper(backend);
    wrapper->set_hbm_cache_rows(8192);
    wrapper->set_hbm_cache_fused_lookup(true);
    wrapper->set_hbm_cache_fused_admission(true);
    wrapper->set_hbm_cache_direct_output(true);
    wrapper->set_embeddings(present_ids, stored_rows(present_ids), 1000);
    return std::make_pair(backend, wrapper);
  };
  const auto with_hits = [](const auto& wrapper, const at::Tensor& keys) {
    const c10::Device cuda(at::kCUDA, 0);
    const c10::DeviceGuard guard(cuda);
    const auto [rows, hits] = wrapper->get_embeddings_with_hits(keys.to(cuda));
    return std::make_pair(rows.cpu(), hits.cpu());
  };
  std::mt19937 random(20261220);
  const auto draw = [&](const at::Tensor& from, int64_t count) {
    std::uniform_int_distribution<int64_t> pick(0, from.numel() - 1);
    std::vector<int64_t> positions(count);
    for (auto& position : positions) {
      position = pick(random);
    }
    return from.index_select(0, at::tensor(positions, at::kLong));
  };
  const auto pool =
      at::cat({present_ids.narrow(0, 0, 1000), ids.narrow(0, 0, 300)});
  constexpr int64_t kRounds = 6;

  for (const bool async : {false, true}) {
    SCOPED_TRACE(async ? "asynchronous reads" : "synchronous reads");
    std::optional<AsyncFetch> async_fetch;
    if (async) {
      async_fetch.emplace();
    }
    const auto [copy_backend, copy] = make();
    const auto [mapped_backend, mapped] = make();
    for (int64_t round = 0; round < kRounds; ++round) {
      const auto keys = at::cat(
          {draw(pool, 300),
           present_ids.narrow(0, 1000 + 20 * round, 20),
           at::full({2}, -1, at::kLong)});
      const auto copied = read_keys(copy, keys, 0);
      at::Tensor published;
      {
        const DirectMappedStatus mapped_status;
        published = read_keys(mapped, keys, 0);
      }
      EXPECT_TRUE(at::equal(copied, expected_rows(keys))) << round;
      EXPECT_TRUE(at::equal(published, copied)) << round;
      if (async) {
        ASSERT_TRUE(wait_async_fetches(copy, round + 1));
        ASSERT_TRUE(wait_async_fetches(mapped, round + 1));
      }
      EXPECT_EQ(copy->get_hbm_cache_stats(), mapped->get_hbm_cache_stats())
          << round;
    }

    // Cached, uncached and absent ids, and -1.
    const auto masked = at::cat(
        {pool.narrow(0, 0, 50),
         present_ids.narrow(0, 1500, 30),
         at::tensor({-1, 3}, at::kLong)});
    const auto [copied_rows, copied_hits] = with_hits(copy, masked);
    std::pair<at::Tensor, at::Tensor> published;
    {
      const DirectMappedStatus mapped_status;
      published = with_hits(mapped, masked);
    }
    EXPECT_TRUE(copied_rows.equal(expected_rows(masked)));
    EXPECT_TRUE(copied_hits.equal(at::isin(masked, present_ids)));
    EXPECT_TRUE(published.first.equal(copied_rows));
    EXPECT_TRUE(published.second.equal(copied_hits));
    EXPECT_EQ(copy->get_hbm_cache_stats(), mapped->get_hbm_cache_stats());

    EXPECT_EQ(
        mapped->get_hbm_cache_direct_mapped_status_stats(),
        (std::vector<int64_t>{kRounds + 1, 0, 0}));
    EXPECT_EQ(
        copy->get_hbm_cache_direct_mapped_status_stats(),
        (std::vector<int64_t>{0, 0, 0}));
    // [direct calls, sorted miss keys].
    const auto copy_direct = copy->get_hbm_cache_direct_output_stats();
    const auto mapped_direct = mapped->get_hbm_cache_direct_output_stats();
    EXPECT_EQ(
        std::vector<int64_t>(copy_direct.begin(), copy_direct.begin() + 2),
        (std::vector<int64_t>{kRounds + 1, copy->get_hbm_cache_stats()[1]}));
    EXPECT_EQ(
        std::vector<int64_t>(mapped_direct.begin(), mapped_direct.begin() + 2),
        (std::vector<int64_t>{kRounds + 1, 0}));
  }
}

// A 1024-row cache read through the mapped status with seeded shuffles of the
// ids 1..3000 and -1, with synchronous and then asynchronous miss reads, serves
// the stored rows every round, though its admissions overflow sets and evict,
// and the order of the misses, and so which keys an admission caches and which
// ways it evicts, may differ between runs. Each stored row starts with its id,
// so the cache's rows show that no key is cached twice.
TEST_P(
    HbmGenerationTest,
    DirectMappedStatusServesTheStoredRowsWhenSetsOverflow) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups hand their status to the host";
  }
  const RocmFastPaths rocm_fast_paths;
  const DirectMappedStatus mapped_status;
  std::vector<int64_t> ids(3000);
  std::iota(ids.begin(), ids.end(), 1);
  const auto all_ids = at::tensor(ids, at::kLong);
  // Multiples of 3 and -1 are absent.
  const auto present_ids = all_ids.masked_select(all_ids.remainder(3).ne(0));
  const auto stored_rows = [](const at::Tensor& keys) {
    auto rows = at::zeros({keys.numel(), 72}, at::kByte);
    rows.narrow(1, 0, 8).copy_(
        keys.contiguous().view(at::kByte).view({keys.numel(), 8}));
    return rows;
  };
  const auto expected_rows = [&](const at::Tensor& keys) {
    auto rows = at::zeros({keys.numel(), 80}, at::kByte);
    rows.narrow(1, 0, 72).copy_(stored_rows(keys).masked_fill_(
        at::isin(keys, present_ids).logical_not().unsqueeze(1), 0));
    return rows;
  };
  const auto backend = std::make_shared<ControlledBackend>();
  const auto wrapper = make_wrapper(backend);
  wrapper->set_embeddings(present_ids, stored_rows(present_ids), 1000);
  std::mt19937 random(20261224);
  constexpr int64_t kRounds = 6;

  for (int64_t round = 0; round < kRounds; ++round) {
    SCOPED_TRACE("round " + std::to_string(round));
    std::optional<AsyncFetch> async_fetch;
    if (round >= kRounds / 2) {
      async_fetch.emplace();
    }
    std::shuffle(ids.begin(), ids.end(), random);
    const auto keys =
        at::cat({at::tensor(ids, at::kLong), at::full({1}, -1, at::kLong)});
    EXPECT_TRUE(read_keys(wrapper, keys, 0).equal(expected_rows(keys)));
    if (async_fetch.has_value()) {
      ASSERT_TRUE(wait_async_fetches(wrapper, round - kRounds / 2 + 1));
    }
  }

  EXPECT_EQ(
      wrapper->get_hbm_cache_direct_mapped_status_stats(),
      (std::vector<int64_t>{kRounds, 0, 0}));
  // [hits, misses, admitted].
  EXPECT_GT(wrapper->get_hbm_cache_stats()[2], 1024);
  const auto leading = cache_rows_by_set(*wrapper)
                           .reshape({-1, 80})
                           .narrow(1, 0, 8)
                           .contiguous()
                           .view(at::kLong)
                           .view({-1});
  const auto cached = leading.masked_select(leading.ne(0));
  EXPECT_GT(cached.numel(), 0);
  EXPECT_EQ(std::get<0>(at::_unique2(cached)).numel(), cached.numel());
  EXPECT_TRUE(at::isin(cached, present_ids).all().item<bool>());
}

// A lookup of more misses than --kv_hbm_cache_direct_mapped_status_max_misses
// still takes its status from the buffer but copies its miss keys from the
// device, and a lookup of at most that many reads them from the buffer; both
// serve the stored rows, and the second hits the keys the first admitted.
TEST_P(HbmGenerationTest, DirectMappedStatusCopiesMissKeysThatDoNotFit) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups hand their status to the host";
  }
  const RocmFastPaths rocm_fast_paths;
  const DirectMappedStatus mapped_status(/*max_misses=*/8);
  const auto stored = at::arange(100, 140, at::kLong);
  full_->set_embeddings(stored, key_rows(stored), 1000);

  const auto over = stored.narrow(0, 0, 9);
  EXPECT_TRUE(read_keys(full_, over, 0).equal(expected_key_rows(over, stored)));
  EXPECT_EQ(
      full_->get_hbm_cache_direct_mapped_status_stats(),
      (std::vector<int64_t>{1, 1, 0}));

  // The 9 keys read above hit; 7 new keys and the absent id 7 miss.
  const auto within =
      at::cat({over, stored.narrow(0, 9, 7), at::tensor({7}, at::kLong)});
  EXPECT_TRUE(
      read_keys(full_, within, 0).equal(expected_key_rows(within, stored)));
  EXPECT_EQ(
      full_->get_hbm_cache_direct_mapped_status_stats(),
      (std::vector<int64_t>{2, 1, 0}));
  // [hits, misses].
  const auto stats = full_->get_hbm_cache_stats();
  EXPECT_EQ(
      std::vector<int64_t>(stats.begin(), stats.begin() + 2),
      (std::vector<int64_t>{9, 17}));
}

// Seeded random batches of repeated, cached, uncached and absent ids, each with
// ids never read before, read through a wrapper whose streams wait for their
// asynchronous reads in host functions and through one whose streams wait on
// flags, the last three of them with the rows read in place from the
// zero-copy ring: every round returns the same rows, and both caches hit, miss
// and admit the same keys. Each read's flag goes back to the 4-flag pool, so
// all six reads find one, and no host function waits for any of them.
TEST_P(HbmGenerationTest, AsyncWaitValueServesTheRowsOfTheHostFunction) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const HostfnTiming hostfn_timing;
  const auto ids = at::arange(3000, at::kLong);
  // Multiples of 3 and -1 are absent.
  const auto present_ids = ids.masked_select(ids.remainder(3).ne(0));
  const auto stored_rows = [](const at::Tensor& keys) {
    return (keys.unsqueeze(1) * 7 + at::arange(72, at::kLong))
        .remainder(255)
        .add(1)
        .to(at::kByte);
  };
  const auto make = [&] {
    auto backend = std::make_shared<ControlledBackend>();
    auto wrapper = make_wrapper(backend);
    wrapper->set_embeddings(present_ids, stored_rows(present_ids), 1000);
    return std::make_pair(backend, wrapper);
  };
  const auto [host_function_backend, host_function] = make();
  const auto [wait_value_backend, wait_value] = make();
  std::mt19937 random(20261221);
  const auto draw = [&](const at::Tensor& from, int64_t count) {
    std::uniform_int_distribution<int64_t> pick(0, from.numel() - 1);
    std::vector<int64_t> positions(count);
    for (auto& position : positions) {
      position = pick(random);
    }
    return from.index_select(0, at::tensor(positions, at::kLong));
  };
  const auto pool =
      at::cat({present_ids.narrow(0, 0, 1000), ids.narrow(0, 0, 300)});
  constexpr int64_t kRounds = 6;

  for (int64_t round = 0; round < kRounds; ++round) {
    const auto keys = at::cat(
        {draw(pool, 300),
         present_ids.narrow(0, 1000 + 20 * round, 20),
         at::full({2}, -1, at::kLong)});
    auto expected = at::zeros({keys.numel(), 80}, at::kByte);
    expected.narrow(1, 0, 72).copy_(stored_rows(keys).masked_fill_(
        at::isin(keys, present_ids).logical_not().unsqueeze(1), 0));
    const auto in_host_function = read_keys(host_function, keys, 0);
    at::Tensor on_flag;
    {
      const AsyncFetchWaitValue wait_on_flags;
      std::optional<AsyncZeroCopyRows> zero_copy_rows;
      if (round >= kRounds / 2) {
        zero_copy_rows.emplace();
      }
      on_flag = read_keys(wait_value, keys, 0);
    }
    EXPECT_TRUE(at::equal(in_host_function, expected)) << round;
    EXPECT_TRUE(at::equal(on_flag, in_host_function)) << round;
    ASSERT_TRUE(wait_async_fetches(host_function, round + 1));
    ASSERT_TRUE(wait_async_fetches(wait_value, round + 1));
    EXPECT_EQ(
        host_function->get_hbm_cache_stats(), wait_value->get_hbm_cache_stats())
        << round;
  }

  EXPECT_EQ(
      wait_value->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{kRounds, 0, 0, 0}));
  EXPECT_EQ(
      host_function->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{0, 0, 0, 0}));
  EXPECT_EQ(
      wait_value->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{kRounds / 2, 0, 0, 0, 0}));
  EXPECT_EQ(
      host_function->get_hbm_cache_async_fetch_stats(),
      wait_value->get_hbm_cache_async_fetch_stats());
  // [host function waits].
  EXPECT_EQ(host_function->get_hbm_cache_async_hostfn_stats()[0], kRounds);
  EXPECT_EQ(wait_value->get_hbm_cache_async_hostfn_stats()[0], 0);
}

// A stream waiting on a flag runs nothing queued after the lookup, its own copy
// of the rows included, until the read is done; the flag is in use until then.
TEST_P(HbmGenerationTest, AsyncWaitValueHoldsTheStreamUntilTheMissesAreRead) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  expect_stream_held_until_the_misses_are_read(
      at::arange(100, 140, at::kLong), /*wait_value=*/true);
}

// The 21600 bytes of rows of 300 misses are at least the 16 KiB from which ROCm
// copies them to the device on an SDMA engine (GPU_FORCE_BLIT_COPY_SIZE)
// rather than in a blit kernel on the stream's queue: that copy too waits for
// the stream's wait on the read's flag, or in its host function.
TEST_P(
    HbmGenerationTest,
    AsyncWaitValueHoldsTheStreamUntilTheMissesAreReadWithSdmaSizedRows) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  expect_stream_held_until_the_misses_are_read(
      at::arange(100, 400, at::kLong), /*wait_value=*/true);
}

TEST_P(
    HbmGenerationTest,
    AsyncFetchHoldsTheStreamUntilTheMissesAreReadWithSdmaSizedRows) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  expect_stream_held_until_the_misses_are_read(
      at::arange(100, 400, at::kLong), /*wait_value=*/false);
}

// A read on a flag that outlasts --kv_hbm_cache_async_fetch_timeout_ms is timed
// out by the deadline thread, which releases the lookup's stream with zero rows
// for the misses, as the host function does at its timeout: it is counted and
// exported, and admits nothing. Its flag stays in use until the read is done,
// then serves the next read, whose stream waits for its rows.
TEST_P(HbmGenerationTest, AsyncWaitValueTimeoutServesTheRowsReadSoFar) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  expect_wait_value_timeout_to_serve_the_rows_read_so_far(
      at::arange(100, 140, at::kLong));
}

// The same with 300 misses, whose rows ROCm copies on an SDMA engine: the
// deadline releases that copy, and the next read's copy waits for its rows.
TEST_P(
    HbmGenerationTest,
    AsyncWaitValueTimeoutServesTheRowsReadSoFarWithSdmaSizedRows) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  expect_wait_value_timeout_to_serve_the_rows_read_so_far(
      at::arange(100, 400, at::kLong));
}

// A read cancels its flag's deadline when it ends, long before the deadline:
// while the read is paused its deadline is pending, and once it returned none
// is, so no later read on the flag can be timed out by it. The next read serves
// its rows.
TEST_P(HbmGenerationTest, AsyncWaitValueDeadlineEndsWithItsRead) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch(/*timeout_ms=*/60000);
  const AsyncFetchWaitValue wait_on_flags;
  const auto keys = at::arange(100, 140, at::kLong);
  full_->set_embeddings(keys, key_rows(keys), 1000);
  const auto first = keys.narrow(0, 0, 20);
  const auto second = keys.narrow(0, 20, 20);
  const auto pending = kv_hbm_cache_wait_value_deadlines_for_testing();
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read_before_rows(gate);
  const ReleaseGate release{gate};
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);

  const auto rows = full_->get_embeddings(first.to(cuda));
  ASSERT_TRUE(gate->wait_entered());
  EXPECT_EQ(kv_hbm_cache_wait_value_deadlines_for_testing(), pending + 1);
  EXPECT_EQ(
      full_->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{1, 0, 0, 1}));
  gate->release();
  EXPECT_TRUE(rows.cpu().equal(expected_key_rows(first, keys)));
  ASSERT_TRUE(wait_async_fetches(full_, 1));
  EXPECT_EQ(kv_hbm_cache_wait_value_deadlines_for_testing(), pending);
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{1, 0, 0, 1, 0, 1}));
  EXPECT_EQ(
      full_->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{1, 0, 0, 0}));

  EXPECT_TRUE(
      read_keys(full_, second, 0).equal(expected_key_rows(second, keys)));
  ASSERT_TRUE(wait_async_fetches(full_, 2));
  EXPECT_EQ(kv_hbm_cache_wait_value_deadlines_for_testing(), pending);
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{2, 0, 0, 2, 0, 2}));
  EXPECT_EQ(
      full_->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{2, 0, 0, 0}));
}

// A lookup that throws after its stream's wait on a flag was queued retires
// the flag, as no event shows that the stream is past the wait, and admits
// nothing; its read still cancels the flag's deadline. Once all 4 flags are
// retired, the next read waits in a host function and serves its rows.
TEST_P(HbmGenerationTest, AsyncWaitValueRetiresTheFlagsOfFailedLookups) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch(/*timeout_ms=*/60000);
  const AsyncFetchWaitValue wait_on_flags;
  const auto stored = at::arange(100, 300, at::kLong);
  full_->set_embeddings(stored, key_rows(stored), 1000);
  const auto admitted = full_->get_hbm_cache_stats()[2];
  const auto pending = kv_hbm_cache_wait_value_deadlines_for_testing();
  constexpr int64_t kFlags = 4;
  {
    const AsyncFetchHook fail(
        [] { throw std::runtime_error("Controlled failure after the wait"); });
    for (int64_t lookup = 0; lookup < kFlags; ++lookup) {
      SCOPED_TRACE("lookup " + std::to_string(lookup));
      EXPECT_ANY_THROW(read_keys(full_, stored.narrow(0, 40 * lookup, 40), 0));
      ASSERT_TRUE(wait_async_fetches(full_, lookup + 1));
    }
  }
  EXPECT_EQ(
      full_->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{kFlags, 0, kFlags, 0}));
  EXPECT_EQ(kv_hbm_cache_wait_value_deadlines_for_testing(), pending);
  EXPECT_EQ(full_->get_hbm_cache_stats()[2], admitted);

  const auto last = stored.narrow(0, 40 * kFlags, 40);
  EXPECT_TRUE(read_keys(full_, last, 0).equal(expected_key_rows(last, stored)));
  ASSERT_TRUE(wait_async_fetches(full_, kFlags + 1));
  EXPECT_EQ(
      full_->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{kFlags, 1, kFlags, 0}));
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{kFlags + 1, 0, 0, 1, 0, kFlags + 1}));
}

// A read whose admission the admission pool rejects on the read thread keeps
// its wait-value flag, as it keeps its lease, until the next lookup admits it;
// that admission returns the flag to the pool.
TEST_P(HbmGenerationTest, AsyncWaitValueFlagReturnsWithAnOrphanedAdmission) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const AsyncFetchWaitValue wait_on_flags;
  struct NoRejections {
    ~NoRejections() {
      set_kv_hbm_cache_async_pool_rejections_for_testing(0, 0);
    }
  } no_rejections;
  const auto stored = at::arange(100, 180, at::kLong);
  full_->set_embeddings(stored, key_rows(stored), 1000);
  const auto first = stored.narrow(0, 0, 40);
  const auto second = stored.narrow(0, 40, 40);
  const c10::Device cuda(at::kCUDA, 0);
  const c10::DeviceGuard guard(cuda);

  // The read finishes after the lookup's thread, so the read thread hands the
  // fetch to the admission pool, which rejects it.
  auto gate = std::make_shared<Gate>();
  backend_->pause_next_read_before_rows(gate);
  const ReleaseGate release{gate};
  set_kv_hbm_cache_async_pool_rejections_for_testing(0, 1);
  const auto rows = full_->get_embeddings(first.to(cuda));
  ASSERT_TRUE(gate->wait_entered());
  gate->release();
  EXPECT_TRUE(rows.cpu().equal(expected_key_rows(first, stored)));
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (!kv_hbm_cache_async_orphans_pending_for_testing() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(kv_hbm_cache_async_orphans_pending_for_testing());
  EXPECT_EQ(
      full_->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{1, 0, 0, 1}));

  EXPECT_TRUE(
      read_keys(full_, second, 0).equal(expected_key_rows(second, stored)));
  ASSERT_TRUE(wait_async_fetches(full_, 2));
  EXPECT_FALSE(kv_hbm_cache_async_orphans_pending_for_testing());
  EXPECT_EQ(
      full_->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{2, 0, 0, 2, 0, 2}));
  EXPECT_EQ(
      full_->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{2, 0, 0, 0}));
}

// The four flags of the asynchronous miss reads together
// (--kv_hbm_cache_hostfn_timing, --kv_hbm_cache_async_zero_copy_rows,
// --kv_hbm_cache_direct_mapped_status and
// --kv_hbm_cache_async_fetch_wait_value). Seeded random batches of repeated,
// cached, uncached and absent ids, each with ids never read before, read with
// asynchronous miss reads through a wrapper with none of them and through one
// with all of them, return the same rows every round, and both caches hit,
// miss and admit the same keys; the caches have room for every id, so no
// admission depends on the order of the misses. Then a read paused past a
// 100 ms timeout serves zero rows, and a lookup behind it on the same stream
// polls for its mapped status under the cache lock until the deadline releases
// the stream, then serves its rows. The paused read admits nothing and keeps
// its zero-copy slot and its flag until it is done, and the next read reuses
// them.
TEST_P(HbmGenerationTest, AllAsyncFlagsServeTheDefaultRows) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only direct-output lookups read misses asynchronously";
  }
  const RocmFastPaths rocm_fast_paths;
  const AsyncFetch async_fetch;
  const auto ids = at::arange(3000, at::kLong);
  // Multiples of 3 and -1 are absent.
  const auto present_ids = ids.masked_select(ids.remainder(3).ne(0));
  const auto stored_rows = [](const at::Tensor& keys) {
    return (keys.unsqueeze(1) * 7 + at::arange(72, at::kLong))
        .remainder(255)
        .add(1)
        .to(at::kByte);
  };
  const auto expected_rows = [&](const at::Tensor& keys) {
    auto rows = at::zeros({keys.numel(), 80}, at::kByte);
    rows.narrow(1, 0, 72).copy_(stored_rows(keys).masked_fill_(
        at::isin(keys, present_ids).logical_not().unsqueeze(1), 0));
    return rows;
  };
  const auto make = [&] {
    auto backend = std::make_shared<ControlledBackend>();
    auto wrapper = make_unplanned_wrapper(backend);
    wrapper->set_hbm_cache_rows(8192);
    wrapper->set_hbm_cache_fused_lookup(true);
    wrapper->set_hbm_cache_fused_admission(true);
    wrapper->set_hbm_cache_direct_output(true);
    wrapper->set_embeddings(present_ids, stored_rows(present_ids), 1000);
    return std::make_pair(backend, wrapper);
  };
  const auto [default_backend, defaults] = make();
  const auto [flagged_backend, flagged] = make();
  struct AllFlags {
    HostfnTiming hostfn_timing;
    AsyncZeroCopyRows zero_copy_rows;
    DirectMappedStatus mapped_status;
    AsyncFetchWaitValue wait_on_flags;
  };
  std::mt19937 random(20261222);
  const auto draw = [&](const at::Tensor& from, int64_t count) {
    std::uniform_int_distribution<int64_t> pick(0, from.numel() - 1);
    std::vector<int64_t> positions(count);
    for (auto& position : positions) {
      position = pick(random);
    }
    return from.index_select(0, at::tensor(positions, at::kLong));
  };
  const auto pool =
      at::cat({present_ids.narrow(0, 0, 1000), ids.narrow(0, 0, 300)});
  constexpr int64_t kRounds = 6;

  for (int64_t round = 0; round < kRounds; ++round) {
    const auto keys = at::cat(
        {draw(pool, 300),
         present_ids.narrow(0, 1000 + 20 * round, 20),
         at::full({2}, -1, at::kLong)});
    const auto served = read_keys(defaults, keys, 0);
    at::Tensor served_with_flags;
    {
      const AllFlags all_flags;
      served_with_flags = read_keys(flagged, keys, 0);
    }
    EXPECT_TRUE(at::equal(served, expected_rows(keys))) << round;
    EXPECT_TRUE(at::equal(served_with_flags, served)) << round;
    ASSERT_TRUE(wait_async_fetches(defaults, round + 1));
    ASSERT_TRUE(wait_async_fetches(flagged, round + 1));
    EXPECT_EQ(defaults->get_hbm_cache_stats(), flagged->get_hbm_cache_stats())
        << round;
  }
  EXPECT_EQ(
      defaults->get_hbm_cache_async_fetch_stats(),
      flagged->get_hbm_cache_async_fetch_stats());
  EXPECT_EQ(
      flagged->get_hbm_cache_direct_mapped_status_stats(),
      (std::vector<int64_t>{kRounds, 0, 0}));
  EXPECT_EQ(
      flagged->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{kRounds, 0, 0, 0, 0}));
  EXPECT_EQ(
      flagged->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{kRounds, 0, 0, 0}));
  // [host function waits]: every stream waited on a flag.
  EXPECT_EQ(flagged->get_hbm_cache_async_hostfn_stats()[0], 0);
  EXPECT_EQ(
      defaults->get_hbm_cache_direct_mapped_status_stats(),
      (std::vector<int64_t>{0, 0, 0}));
  EXPECT_EQ(
      defaults->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{0, 0, 0, 0, 0}));
  EXPECT_EQ(
      defaults->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{0, 0, 0, 0}));

  // Present ids never read before.
  const auto paused = present_ids.narrow(0, 1500, 40);
  const auto behind = present_ids.narrow(0, 1600, 40);
  const auto stats = flagged->get_hbm_cache_stats();
  auto gate = std::make_shared<Gate>();
  flagged_backend->pause_next_read_before_rows(gate);
  const ReleaseGate release{gate};
  {
    const AllFlags all_flags;
    const c10::Device cuda(at::kCUDA, 0);
    const c10::DeviceGuard guard(cuda);
    at::Tensor paused_rows;
    {
      const AsyncFetch short_wait(/*timeout_ms=*/100);
      paused_rows = flagged->get_embeddings(paused.to(cuda));
    }
    ASSERT_TRUE(gate->wait_entered());
    // Its probe runs after the paused read's wait on the stream.
    const auto behind_rows = flagged->get_embeddings(behind.to(cuda));
    EXPECT_TRUE(
        paused_rows.cpu().equal(at::zeros({paused.numel(), 80}, at::kByte)));
    EXPECT_TRUE(behind_rows.cpu().equal(expected_rows(behind)));
  }
  ASSERT_TRUE(wait_async_fetches(flagged, kRounds + 1));
  // The paused read still holds its slot and its flag.
  EXPECT_EQ(
      flagged->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{kRounds + 2, 0, 0, 1, 0}));
  EXPECT_EQ(
      flagged->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{kRounds + 2, 0, 0, 1}));
  gate->release();
  ASSERT_TRUE(wait_async_fetches(flagged, kRounds + 2));
  EXPECT_EQ(
      flagged->get_hbm_cache_async_fetch_stats(),
      (std::vector<int64_t>{kRounds + 2, 0, 1, kRounds + 1, 0, kRounds + 2}));
  // [hits, misses, admitted]: only the lookup behind it admitted its misses.
  const auto after = flagged->get_hbm_cache_stats();
  EXPECT_EQ(
      std::vector<int64_t>(after.begin(), after.begin() + 3),
      (std::vector<int64_t>{stats[0], stats[1] + 80, stats[2] + 40}));
  EXPECT_EQ(
      flagged->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{kRounds + 2, 0, 0, 0, 0}));
  EXPECT_EQ(
      flagged->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{kRounds + 2, 0, 0, 0}));

  {
    const AllFlags all_flags;
    EXPECT_TRUE(read_keys(flagged, paused, 0).equal(expected_rows(paused)));
  }
  ASSERT_TRUE(wait_async_fetches(flagged, kRounds + 3));
  EXPECT_EQ(
      flagged->get_hbm_cache_async_zero_copy_stats(),
      (std::vector<int64_t>{kRounds + 3, 0, 0, 0, 0}));
  EXPECT_EQ(
      flagged->get_hbm_cache_async_wait_value_stats(),
      (std::vector<int64_t>{kRounds + 3, 0, 0, 0}));
  EXPECT_EQ(
      flagged->get_hbm_cache_direct_mapped_status_stats(),
      (std::vector<int64_t>{kRounds + 3, 0, 0}));
  EXPECT_EQ(flagged->get_hbm_cache_async_hostfn_stats()[0], 0);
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
