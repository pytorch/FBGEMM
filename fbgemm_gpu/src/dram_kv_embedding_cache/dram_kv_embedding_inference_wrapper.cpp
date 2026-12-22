/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "deeplearning/fbgemm/fbgemm_gpu/src/dram_kv_embedding_cache/dram_kv_embedding_inference_wrapper.h"
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/core/Event.h>
#include <c10/core/Stream.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <fb303/ServiceData.h>
#include <fmt/format.h>
#include <folly/ExceptionString.h>
#include <folly/container/F14Map.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/executors/thread_factory/NamedThreadFactory.h>
#include <folly/synchronization/AtomicRef.h>
#include <gflags/gflags.h>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include "deeplearning/fbgemm/fbgemm_gpu/include/fbgemm_gpu/embedding_common.h" // @manual=//deeplearning/fbgemm/fbgemm_gpu:fbgemm_gpu
#include "deeplearning/fbgemm/fbgemm_gpu/src/dram_kv_embedding_cache/dram_kv_inference_embedding.h"

DEFINE_int64(
    dram_kv_embedding_num_shards,
    32,
    "Number of shards for DRAM KV inference embedding");
DEFINE_bool(
    kv_embedding_async_get_set,
    true,
    "Whether to use async get/set for DRAM KV inference embedding."
    "This should be true for dram but might be different for other non-Dram backends.");
DEFINE_int32(
    kv_embedding_table_log_lookup_stats_interval_secs,
    0,
    "Periodic per-backend KV lookup statistics in INFO logs. Zero disables logging.");
DEFINE_bool(
    kv_hbm_cache_lookup_phase_timing,
    false,
    "Time every KV HBM row-cached lookup by phase (cache probe, backend read "
    "of the misses, admission, total) and the waits of lookups and admissions "
    "for the cache lock, at a few clock reads and relaxed atomic adds per "
    "lookup, and log the window averages with the periodic lookup statistics "
    "(--kv_embedding_table_log_lookup_stats_interval_secs).");
DEFINE_bool(
    kv_hbm_cache_invalidate_dropped_keys_only,
    false,
    "After a served snapshot publishes, invalidate only the keys the backend "
    "reports the snapshot dropped, instead of checking every cached key. "
    "Backends that cannot tell are swept as before.");
DEFINE_bool(
    kv_hbm_cache_direct_output,
    false,
    "Initial value of the KV HBM row cache direct-output lookup, which writes "
    "lookup rows in request order with one fused kernel instead of sorting "
    "unique ids. set_hbm_cache_direct_output overrides it.");
DEFINE_bool(
    kv_hbm_cache_rocm_fast_paths,
    false,
    "On ROCm, let KV HBM row caches run the direct-output lookup and fused "
    "admission kernels when they are enabled, as on CUDA. Without it ROCm "
    "uses the sorted lookup and host admission. No effect on CUDA.");
DEFINE_int32(
    kv_hbm_cache_min_fused_admission_keys,
    32,
    "KV HBM row cache admissions of at most this many keys, or of more keys "
    "of which the fused kernels find at most this many not cached yet, take "
    "the host admission path instead of the fused kernels. 0 leaves every "
    "admission the fused kernels can take to them; negative values are taken "
    "as 0.");
DEFINE_int64(
    kv_hbm_cache_direct_max_keys,
    512 * 1024,
    "KV HBM row cache direct-output lookups of more keys than this take the "
    "sorted lookup instead. Values above 1048576, the most the direct-output "
    "kernels take, are taken as 1048576.");
DEFINE_bool(
    kv_hbm_cache_skip_redundant_syncs,
    false,
    "Skip three KV HBM row cache stream syncs that follow work which already "
    "waited for the stream: in a direct-output lookup without misses, at the "
    "end of a direct-output admission through the host path, and after the "
    "padding of a direct-output admission rejected by generation.");
DEFINE_bool(
    kv_hbm_cache_admit_zero_rows,
    false,
    "Admit the all-zero rows the backend returns for absent ids to KV HBM row "
    "caches created from now on, so repeated absent ids hit in HBM instead of "
    "going to the backend on every lookup. Writes that give such ids rows "
    "and served snapshot publishes invalidate them.");

DEFINE_bool(
    kv_hbm_cache_sweep_absent_off_lock,
    false,
    "After a served snapshot publishes, copy the KV HBM row cache tags and "
    "recheck absent keys by slot without holding the cache lock, then "
    "invalidate them in chunks of about 1 ms of lock hold each, instead of "
    "copying every tag and invalidating every absent key under one lock.");

DEFINE_int32(
    kv_hbm_cache_async_fetch_threads,
    0,
    "Threads of a process-wide pool that read the backend rows of the KV HBM "
    "row cache misses of direct-output CUDA lookups without hit masks: such a "
    "lookup returns right after its cache probe, its stream waits for the "
    "rows before any later work, and as many more threads admit the rows "
    "afterwards, on one stream per device that no other code gets (on ROCm "
    "it can still share a hardware queue with other streams once there are "
    "more streams than queues). A failed read then serves all-zero rows for "
    "that lookup's misses instead of failing the lookup, and admits none of "
    "them. Other lookups read their misses on their own thread as before, "
    "with no timeout, and a failed read fails them: sorted lookups, lookups "
    "with hit masks, lookups through a backend binding without owners, and "
    "direct lookups past the 4 a cache runs at once, since a pending read "
    "keeps its lookup's place until its admission. The fb303 sums "
    "fbgemm.kv_hbm_cache.<device>.async_fetch_errors count the reads that "
    "failed, .async_fetch_timeouts the streams that stopped waiting for a "
    "read, counted when they stop, and .direct_capacity_fallbacks the direct "
    "lookups past the 4, so reads that never return show up there. A probe "
    "waits for its stream under the cache lock, so lookup streams should not "
    "be shared between threads: on a shared stream a probe can wait there for "
    "another lookup's read. 0 reads misses on the lookup's thread; the pool "
    "sizes are fixed at first use.");
DEFINE_int32(
    kv_hbm_cache_async_fetch_timeout_ms,
    500,
    "How long after a lookup queued it its stream waits for an asynchronous "
    "miss read (--kv_hbm_cache_async_fetch_threads) before it runs on with "
    "zero rows for the misses, of which it admits none: a read publishes its "
    "rows all at once, so the stream reads either all of them or none. A slow "
    "read also holds up whatever waits for the whole device, such as device "
    "syncs and device or pinned memory allocations and frees that reach the "
    "driver, the host functions of other streams, which may run one at a "
    "time, and on ROCm the streams that share its hardware queue. Values "
    "below 1 are taken as 1.");
DEFINE_bool(
    kv_hbm_cache_hostfn_timing,
    false,
    "Time the host functions in which the streams of asynchronous KV HBM miss "
    "reads (--kv_hbm_cache_async_fetch_threads) wait for them: how long each "
    "started after its lookup queued it, e.g. behind the host functions of "
    "other streams on the runtime thread that runs them, and how long it then "
    "held its stream until the read was done or timed out. Exported as the "
    "fb303 sums fbgemm.kv_hbm_cache.<device>.async_hostfn_waits, "
    ".async_hostfn_queue_us and .async_hostfn_spin_us, and logged with the "
    "KV HBM row cache call timing.");
DEFINE_bool(
    kv_hbm_cache_async_zero_copy_rows,
    false,
    "Have each asynchronous KV HBM miss read "
    "(--kv_hbm_cache_async_fetch_threads) write its rows into a slot of a "
    "ring of device-mapped pinned host buffers of its cache, which the kernel "
    "that pads them into the lookup's rows reads in place, instead of copying "
    "them to the device behind the stream's wait for the read, where the copy "
    "holds a copy engine until the read is done. A slot is reused once that "
    "kernel and the read are done. Reads of more rows than "
    "--kv_hbm_cache_async_zero_copy_max_rows, or that find no slot free, copy "
    "their rows as before.");
DEFINE_int64(
    kv_hbm_cache_async_zero_copy_max_rows,
    16384,
    "Rows in each slot of a KV HBM row cache's zero-copy ring "
    "(--kv_hbm_cache_async_zero_copy_rows), which has one slot per direct "
    "lookup the cache runs at once. The ring is pinned host memory of slots x "
    "80 x this many bytes per cache, and a process has one cache per KV "
    "backend and device. A cache created while "
    "--kv_hbm_cache_async_zero_copy_rows and "
    "--kv_hbm_cache_async_fetch_threads are set allocates its ring then, any "
    "other cache at its first zero-copy read; either way it logs the ring's "
    "size and keeps it. Values above 1048576, the most keys of a direct "
    "lookup, are taken as 1048576; values below 1 copy every read's rows.");
DEFINE_bool(
    kv_hbm_cache_direct_mapped_status,
    false,
    "Have each direct-output KV HBM row cache lookup hand its hit and miss "
    "counts and its miss keys to its thread through a device-mapped pinned "
    "host buffer of its cache, which its last kernel fills and then marks "
    "with a sequence number that the thread polls for, instead of copying "
    "the counts to the host, synchronizing its stream, sorting the misses by "
    "key on the device and copying them to the host. The misses then keep "
    "the order in which the kernels found them, which can differ between "
    "runs, and so can which keys an admission caches when more keys not "
    "cached yet than a set has ways map to it, and which of several equally "
    "recent ways it evicts; the served rows do not. Lookups of more misses "
    "than --kv_hbm_cache_direct_mapped_status_max_misses copy their keys "
    "from the device after the poll. A lookup that finds no valid status in "
    "the buffer once its stream is idle copies its status and keys from the "
    "device. A cache whose buffer cannot be allocated, or after such a "
    "lookup or a failed lookup through the buffer, keeps the synchronized "
    "copy, and logs why.");
DEFINE_int64(
    kv_hbm_cache_direct_mapped_status_max_misses,
    65536,
    "Miss keys that the mapped status buffer of each KV HBM row cache "
    "(--kv_hbm_cache_direct_mapped_status) holds, fixed at the cache's first "
    "such lookup: the buffer takes 8 x (3 + this many) bytes of pinned host "
    "memory (512 KiB at the default) per cache, and a process has one cache "
    "per KV backend and device. Values above 1048576, the most keys of a "
    "direct lookup, are taken as 1048576; values below 0 as 0, which copies "
    "every lookup's miss keys from the device.");
DEFINE_bool(
    kv_hbm_cache_async_fetch_wait_value,
    false,
    "Have the stream of a lookup wait for its asynchronous KV HBM miss read "
    "(--kv_hbm_cache_async_fetch_threads) in a stream wait on the read's "
    "flag, one of 4 per cache in host memory (hipStreamWaitValue32 on an HSA "
    "signal on ROCm, cuStreamWaitValue32 on CUDA), which no host thread runs, "
    "instead of in a host function that polls the flag on a runtime thread, "
    "which on ROCm runs the host functions of every stream one at a time. A "
    "process-wide thread sets the flags of reads that outlast "
    "--kv_hbm_cache_async_fetch_timeout_ms, counted from when the lookup "
    "queued the read, even if its stream has not reached its wait yet: a read "
    "that ends after that but before its stream reaches the wait counts as a "
    "timeout, serves zero rows for its misses and admits nothing, where a "
    "host function, which checks the flag first, would serve and admit its "
    "rows. That takes a stream that reaches its wait more than the timeout "
    "after the lookup. On ROCm only MI200, MI300 and MI350 GPUs wait on flags "
    "(caches on other GPUs keep host functions), and the command processor "
    "evaluates the wait (an AQL barrier-value packet) only with "
    "GPU_STREAMOPS_CP_WAIT=1 in the environment at startup. That setting "
    "applies to the whole process: every other hipStreamWaitValue* on memory "
    "that is not an HSA signal then fails with hipErrorInvalidValue (rcclx "
    "RMA, for one), so set it only where nothing else in the process waits "
    "that way. Without it each wait is a one-wave HIP kernel that polls the "
    "flag and stays resident until it is set, which rocprofiler-sdk counts "
    "against its 16 dispatch slots, so profiles need GPU_STREAMOPS_CP_WAIT=1. "
    "Either way the stream's hardware queue waits, as it does behind a host "
    "function. A cache whose device cannot wait on its flags, or that has no "
    "flag free, waits in a host function. Each cache allocates 5 flags of 8 "
    "bytes, each a page of pinned memory on CUDA.");

namespace fbgemm_gpu {
namespace {

// Exports coverage as fb303 sums, keyed by device.
void export_kv_lookup_coverage(
    const c10::Device& device,
    const KVLookupCoverage& coverage) {
  const auto add = [&](std::string_view name, int64_t value) {
    if (value != 0) {
      facebook::fb303::fbData->addStatValue(
          fmt::format("fbgemm.kv_lookup.{}.{}", device.str(), name),
          value,
          facebook::fb303::SUM);
    }
  };
  add("keys", coverage.keys);
  add("zero_rows", coverage.zero_rows);
  add("backend_keys", coverage.backend_keys);
  add("hbm_unique_keys", coverage.hbm_unique_keys);
  add("hbm_unique_hits", coverage.hbm_unique_hits);
}

std::atomic<int64_t>& coverage_sample_every() {
  static std::atomic<int64_t> every{16};
  return every;
}

at::Tensor zero_row_count(const at::Tensor& rows, int64_t row_bytes) {
  return rows.narrow(1, 0, row_bytes).ne(0).any(1).logical_not().sum();
}

// Accumulates [zero rows, backend keys] on one device and exports deltas
// without blocking a lookup on the device.
class DeviceCoverage {
 public:
  explicit DeviceCoverage(const c10::Device& device)
      : device_{device},
        totals_{at::zeros({2}, at::TensorOptions(device).dtype(at::kLong))},
        positions_{at::arange(2, at::TensorOptions(device).dtype(at::kLong))},
        host_{at::zeros(
            {2},
            at::TensorOptions().dtype(at::kLong).pinned_memory(true))},
        copied_{device.type()} {
    // Lookups on other streams add once it is registered; the blocking copy
    // waits for the initialization queued on this stream.
    positions_.to(at::kCPU);
  }

  void flush() {
    // Adds may still be pending on other streams of this device.
    c10::impl::VirtualGuardImpl(device_.type())
        .synchronizeDevice(device_.index());
    std::scoped_lock lock(mutex_);
    for (int i = 0; i < 2; ++i) {
      if (copy_pending_) {
        copied_.synchronize();
      }
      last_copy_ = {};
      drain_locked();
    }
  }

  void add(const at::Tensor& counts) {
    // Atomic, since lookups on other streams add concurrently.
    totals_.index_add_(0, positions_, counts);
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (lock.owns_lock()) {
      drain_locked();
    }
  }

 private:
  void drain_locked() {
    if (copy_pending_) {
      if (!copied_.query()) {
        return;
      }
      copy_pending_ = false;
      const auto* totals = host_.const_data_ptr<int64_t>();
      export_kv_lookup_coverage(
          device_,
          {.zero_rows = totals[0] - reported_[0],
           .backend_keys = totals[1] - reported_[1]});
      reported_ = {totals[0], totals[1]};
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - last_copy_ < std::chrono::seconds(1)) {
      return;
    }
    last_copy_ = now;
    host_.copy_(totals_, /*non_blocking=*/true);
    copied_.record(
        c10::impl::VirtualGuardImpl(device_.type()).getStream(device_));
    copy_pending_ = true;
  }

  const c10::Device device_;
  const at::Tensor totals_;
  const at::Tensor positions_;
  const at::Tensor host_;
  std::mutex mutex_;
  c10::Event copied_;
  bool copy_pending_ = false;
  std::array<int64_t, 2> reported_{};
  std::chrono::steady_clock::time_point last_copy_;
};

// Leaked so totals outlive device teardown at exit.
std::mutex& device_coverages_mutex() {
  static auto* mutex = new std::mutex();
  return *mutex;
}

folly::F14FastMap<c10::Device, DeviceCoverage*>& device_coverages() {
  static auto* coverages =
      new folly::F14FastMap<c10::Device, DeviceCoverage*>();
  return *coverages;
}

DeviceCoverage& device_coverage(const c10::Device& device) {
  std::scoped_lock lock(device_coverages_mutex());
  auto& coverage = device_coverages()[device];
  if (coverage == nullptr) {
    coverage = new DeviceCoverage(device);
  }
  return *coverage;
}

using SerializedSpec = DramKVEmbeddingInferenceWrapper::SerializedSepcType;

std::pair<int64_t, int64_t> legacy_row_sizes(
    const std::vector<SerializedSpec>& specs,
    const int64_t row_alignment,
    const int64_t scale_bias_size_in_bytes) {
  int64_t max_dim = 0;
  for (const auto& spec : specs) {
    max_dim = std::max(max_dim, std::get<1>(spec));
  }
  const auto row_bytes = nbit::padded_row_size_in_bytes(
      static_cast<int32_t>(max_dim),
      static_cast<fbgemm_gpu::SparseType>(std::get<2>(specs.front())),
      static_cast<int32_t>(row_alignment),
      static_cast<int32_t>(scale_bias_size_in_bytes));
  return {row_bytes, row_bytes};
}

std::pair<int64_t, int64_t> separate_row_sizes(
    const std::vector<SerializedSpec>& specs,
    const int64_t logical_row_alignment,
    const int64_t storage_row_alignment,
    const int64_t scale_bias_size_in_bytes) {
  std::optional<int64_t> expected_storage_row_bytes;
  std::optional<int64_t> expected_lookup_row_bytes;
  for (const auto& spec : specs) {
    const auto dim = std::get<1>(spec);
    const auto sparse_type =
        static_cast<fbgemm_gpu::SparseType>(std::get<2>(spec));
    const auto storage_row_bytes = nbit::padded_row_size_in_bytes(
        static_cast<int32_t>(dim),
        sparse_type,
        static_cast<int32_t>(storage_row_alignment),
        static_cast<int32_t>(scale_bias_size_in_bytes));
    const auto lookup_row_bytes = nbit::padded_row_size_in_bytes(
        static_cast<int32_t>(dim),
        sparse_type,
        static_cast<int32_t>(logical_row_alignment),
        static_cast<int32_t>(scale_bias_size_in_bytes));
    TORCH_CHECK(
        lookup_row_bytes <= storage_row_bytes,
        "Dram KV logical row width must not exceed storage row width");
    if (expected_lookup_row_bytes.has_value()) {
      TORCH_CHECK(
          lookup_row_bytes == expected_lookup_row_bytes.value(),
          "Dram KV embedding requires one logical row width across tables");
      TORCH_CHECK(
          storage_row_bytes == expected_storage_row_bytes.value(),
          "Dram KV embedding requires one storage row width across tables");
    }
    expected_lookup_row_bytes = lookup_row_bytes;
    expected_storage_row_bytes = storage_row_bytes;
  }
  return {
      expected_storage_row_bytes.value(), expected_lookup_row_bytes.value()};
}

constexpr int64_t kCudaRowAlignment = 16;
constexpr int64_t kHbmCacheAssoc =
    DramKVEmbeddingInferenceWrapper::kHbmCacheSetRows;
// Device bytes of a cache slot besides its row: its tag and LRU stamp.
constexpr int64_t kHbmCacheTagAndLruBytes = 2 * sizeof(int64_t);
// Keys probed per step by cache maintenance (invalidation), so its device
// scratch, about 320 bytes per key, stays bounded however many keys a write
// or a snapshot names.
constexpr int64_t kHbmCacheProbeChunkKeys = 1 << 16;
// The most keys fbgemm::kv_hbm_cache_lookup_direct takes.
constexpr int64_t kHbmCacheDirectMaxKeys = kKvHbmCacheDirectMaxKeys;

// USE_ROCM is not defined for this CPU library, so ROCm is detected at run
// time. There the direct-output lookup and fused admission kernels run only
// with --kv_hbm_cache_rocm_fast_paths.
bool hbm_cache_fast_paths_supported() {
  static const bool rocm = at::detail::getCUDAHooks().hasROCM();
  return !rocm || FLAGS_kv_hbm_cache_rocm_fast_paths;
}

// fbgemm::kv_hbm_cache_wait_value, which holds the current stream until a
// wait-value flag is set (--kv_hbm_cache_async_fetch_wait_value).
const c10::TypedOperatorHandle<void(const at::Tensor&)>&
kv_hbm_cache_wait_value_op() {
  static const auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("fbgemm::kv_hbm_cache_wait_value", "")
          .typed<void(const at::Tensor&)>();
  return op;
}

// Timing sums are kept in nanoseconds and converted only when logged.
int64_t nanos_between(
    std::chrono::steady_clock::time_point from,
    std::chrono::steady_clock::time_point to) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(to - from)
      .count();
}

int64_t nanos_since(std::chrono::steady_clock::time_point start) {
  return nanos_between(start, std::chrono::steady_clock::now());
}

// How often lookups retry HBM caches disabled after a failed cache update;
// zero keeps them disabled.
std::atomic<int64_t>& hbm_cache_recover_interval_ms() {
  static std::atomic<int64_t> interval{60000};
  return interval;
}

// Whether publishing a served snapshot keeps lookups on the HBM caches
// instead of bypassing them until the snapshot's guard refreshes them.
std::atomic<bool>& hbm_cache_serve_during_publish() {
  static std::atomic<bool> enabled{true};
  return enabled;
}

// Tests only: runs in a post-snapshot sweep after it copies the cache tags
// and releases the cache lock, and between the chunks of a dropped-key or
// zero-row invalidation, outside the cache lock.
std::function<void()>& hbm_cache_sweep_hook() {
  static std::function<void()> hook;
  return hook;
}

// Keys a dropped-key invalidation probes per cache lock.
std::atomic<int64_t>& hbm_cache_dropped_chunk_keys() {
  static std::atomic<int64_t> keys{kHbmCacheProbeChunkKeys};
  return keys;
}

// Set once any KV HBM row cache admits zero rows.
std::atomic<bool>& hbm_caches_admit_zero_rows() {
  static std::atomic<bool> admit{false};
  return admit;
}

// Tests only: runs on a lookup's thread right after it queued the stream wait
// for its asynchronous miss read.
std::function<void()>& hbm_cache_async_fetch_hook() {
  static std::function<void()> hook;
  return hook;
}

// Tests only: how many of their next tasks the read and the admission pools
// reject, as they do when allocating a task fails.
std::atomic<int>& hbm_cache_async_read_rejections() {
  static std::atomic<int> rejections{0};
  return rejections;
}

std::atomic<int>& hbm_cache_async_admission_rejections() {
  static std::atomic<int> rejections{0};
  return rejections;
}

// Throws, as adding a task to a pool does when allocating it fails, if a test
// asked the pool to reject its next task.
void reject_async_task_for_testing(std::atomic<int>& rejections) {
  auto left = rejections.load(std::memory_order_relaxed);
  while (left > 0) {
    if (rejections.compare_exchange_weak(left, left - 1)) {
      TORCH_CHECK(false, "Test rejection of an asynchronous KV HBM task");
    }
  }
}

// A fixed pool of --kv_hbm_cache_async_fetch_threads threads, all started at
// once so no task waits for a thread to start, with an unbounded queue, so
// adding a task fails only if allocating it does. Never joined or destroyed:
// exit does not wait for its tasks.
folly::CPUThreadPoolExecutor* make_async_fetch_pool(const std::string& name) {
  const auto threads =
      static_cast<size_t>(std::max(FLAGS_kv_hbm_cache_async_fetch_threads, 1));
  return new folly::CPUThreadPoolExecutor(
      std::make_pair(threads, threads),
      folly::CPUThreadPoolExecutor::makeLifoSemQueue(),
      std::make_shared<folly::NamedThreadFactory>(name));
}

// A lookup's stream waits for its miss read in a host function, and host
// functions of different streams may run one at a time. So reads never wait
// for a device, and never queue behind admissions, which do: an admission
// waiting for a stream held up by a read queued behind it would never finish.
folly::CPUThreadPoolExecutor& async_read_pool() {
  static auto* pool = make_async_fetch_pool("KVHbmMissRead");
  return *pool;
}

folly::CPUThreadPoolExecutor& async_admission_pool() {
  static auto* pool = make_async_fetch_pool("KVHbmMissAdmit");
  return *pool;
}

int64_t round_up(int64_t value, int64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

} // namespace

namespace {

void export_disabled_hbm_backends(int64_t disabled_backends) {
  facebook::fb303::fbData->setCounter(
      "fbgemm.kv_hbm_cache.disabled_backends", disabled_backends);
}

// Unlike the gauge, which the next recovery resets, a sum shows every disable.
void export_hbm_cache_disable_event() {
  facebook::fb303::fbData->addStatValue(
      "fbgemm.kv_hbm_cache.disable_events", 1, facebook::fb303::SUM);
}

// Adds `value` to the fb303 sum fbgemm.kv_hbm_cache.<device>.<name>. Runs on
// read and admission threads too, so it never throws.
void export_kv_hbm_cache_sum(
    const c10::Device& device,
    std::string_view name,
    int64_t value) noexcept {
  try {
    facebook::fb303::fbData->addStatValue(
        fmt::format("fbgemm.kv_hbm_cache.{}.{}", device.str(), name),
        value,
        facebook::fb303::SUM);
  } catch (const std::exception& e) {
    LOG_EVERY_MS(ERROR, 10000)
        << "Cannot add " << value << " to the fb303 sum fbgemm.kv_hbm_cache."
        << device << "." << name << ": " << e.what();
  }
}

std::atomic<int64_t>& disabled_hbm_backends() {
  static std::atomic<int64_t> count{0};
  return count;
}

void report_disabled_hbm_backends(int64_t delta) {
  // Serializes the update with its report so the gauge ends at the latest
  // count when backends change state concurrently.
  static std::mutex mutex;
  std::scoped_lock lock(mutex);
  export_disabled_hbm_backends(
      disabled_hbm_backends().fetch_add(delta) + delta);
}

} // namespace

class KVBackendMutationState {
 public:
  ~KVBackendMutationState() {
    if (gauge_counted_) {
      report_disabled_hbm_backends(-1);
    }
  }

  void mark_has_hbm_caches() {
    std::scoped_lock lock(mutex_);
    has_hbm_caches.store(true, std::memory_order_release);
    update_gauge_locked();
  }

  std::optional<int64_t> read_generation() const {
    std::scoped_lock lock(mutex_);
    return writers_ || disabled_ || snapshot_failed_
        ? std::nullopt
        : std::make_optional(generation_);
  }

  bool can_admit(int64_t generation) const {
    std::scoped_lock lock(mutex_);
    return !writers_ && !disabled_ && !snapshot_failed_ && !publish_serving_ &&
        generation_ == generation;
  }

  void begin() {
    std::scoped_lock lock(mutex_);
    advance_locked();
    ++writers_;
  }

  // Rejects admissions of reads from before now without bypassing lookups.
  void advance() {
    std::scoped_lock lock(mutex_);
    advance_locked();
  }

  void end() {
    std::scoped_lock lock(mutex_);
    advance_locked();
    --writers_;
  }

  // A served snapshot keeps lookups on the caches while it is staged.
  int64_t begin_snapshot(bool served) {
    std::scoped_lock lock(mutex_);
    advance_locked();
    ++(served ? served_snapshots_ : writers_);
    return generation_;
  }

  void end_snapshot(int64_t begin_generation, bool completed, bool served) {
    std::scoped_lock lock(mutex_);
    advance_locked();
    --(served ? served_snapshots_ : writers_);
    // The guard of a served snapshot refreshes the caches after this, and the
    // publish bypass must outlast every overlapping refresh.
    refreshing_snapshots_ += served;
    if (!completed) {
      snapshot_failed_ = true;
      last_snapshot_failure_generation_ = generation_;
      // The guard clears every cache after this, and no snapshot still stages
      // to hide these keys' rows from later lookups.
      if (served_snapshots_ == 0) {
        clear_staged_writes_locked();
      }
    } else if (last_snapshot_failure_generation_ <= begin_generation) {
      snapshot_failed_ = false;
    }
    update_gauge_locked();
  }

  // Publishing a served snapshot changes rows in place: lookups bypass the
  // caches until the last served snapshot's guard has refreshed them. With
  // serve_cached, values never change per id, so lookups keep their cached
  // rows and only admissions stop; the caller first invalidates the keys of
  // delta rows the publish reveals. Returns whether this call began it.
  bool begin_publish(bool serve_cached = false) {
    std::scoped_lock lock(mutex_);
    if (served_snapshots_ == 0 || publishing_) {
      return false;
    }
    advance_locked();
    publishing_ = true;
    publish_serving_ = serve_cached;
    if (!serve_cached) {
      ++writers_;
    }
    return true;
  }

  // Called once by every snapshot guard; served is the guard's.
  void end_publish(bool served) {
    std::scoped_lock lock(mutex_);
    refreshing_snapshots_ -= served;
    if (publishing_ && served_snapshots_ == 0 && refreshing_snapshots_ == 0) {
      advance_locked();
      if (!publish_serving_) {
        --writers_;
      }
      publishing_ = false;
      publish_serving_ = false;
    }
  }

  // Rows written with a snapshot timestamp while one is served are staged and
  // invisible to lookups until it publishes.
  bool serving_snapshot() const {
    std::scoped_lock lock(mutex_);
    return served_snapshots_ > 0;
  }

  // Keys of delta rows written while a served snapshot stages. The backend
  // shows them only when the snapshot publishes or rolls back, and lookups in
  // between cache the keys' previous rows again.
  // Returns the clear count the keys were recorded under, if they were.
  std::optional<int64_t> record_staged_writes(const at::Tensor& keys) {
    std::scoped_lock lock(mutex_);
    if (served_snapshots_ == 0) {
      return std::nullopt;
    }
    staged_writes_.push_back(
        keys.to(at::kCPU, at::kLong).reshape({-1}).clone());
    return staged_writes_clears_;
  }

  // Records the keys again after their write if a served snapshot is staging
  // that the first record does not cover: none was staging then, or the keys
  // it recorded were taken since.
  void record_staged_writes_after_write(
      const at::Tensor& keys,
      std::optional<int64_t> first_record) {
    std::scoped_lock lock(mutex_);
    if (served_snapshots_ > 0 &&
        (!first_record || *first_record != staged_writes_clears_)) {
      staged_writes_.push_back(
          keys.to(at::kCPU, at::kLong).reshape({-1}).clone());
    }
  }

  // Keys stay recorded while another served snapshot still stages and hides
  // their rows, so that snapshot's end invalidates them again.
  std::optional<at::Tensor> take_staged_writes() {
    std::scoped_lock lock(mutex_);
    if (staged_writes_.empty()) {
      return std::nullopt;
    }
    auto keys = at::cat(staged_writes_);
    if (served_snapshots_ == 0) {
      clear_staged_writes_locked();
    }
    return keys;
  }

  void disable() {
    std::scoped_lock lock(mutex_);
    disable_locked();
  }

  bool disabled() const {
    std::scoped_lock lock(mutex_);
    return disabled_;
  }

  // Lookups bypass the caches until a later snapshot completes.
  bool snapshot_failed() const {
    std::scoped_lock lock(mutex_);
    return snapshot_failed_;
  }

  // Starts re-enabling disabled caches when nothing writes the backend: like a
  // writer, it rejects admissions of reads from before it while the caller
  // clears the caches.
  bool begin_recovery() {
    std::scoped_lock lock(mutex_);
    if (!disabled_ || writers_ > 0 || served_snapshots_ > 0 ||
        generation_ == std::numeric_limits<int64_t>::max()) {
      return false;
    }
    advance_locked();
    ++writers_;
    return true;
  }

  // Re-enables the caches if the caller cleared them.
  void end_recovery(bool cleared) {
    std::scoped_lock lock(mutex_);
    advance_locked();
    --writers_;
    if (cleared && generation_ != std::numeric_limits<int64_t>::max()) {
      disabled_ = false;
      update_gauge_locked();
    }
  }

  // Rate-limits recovery attempts from lookups.
  bool recovery_due(std::chrono::milliseconds interval) {
    const auto now =
        std::chrono::steady_clock::now().time_since_epoch().count();
    auto last = last_recovery_attempt_.load(std::memory_order_relaxed);
    return now - last >=
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            interval)
            .count() &&
        last_recovery_attempt_.compare_exchange_strong(last, now);
  }

  // Eviction state is reached only through these, each taking the lock that
  // lock_eviction() returns.
  [[nodiscard]] std::unique_lock<std::mutex> lock_eviction() {
    return std::unique_lock<std::mutex>(eviction_mutex_);
  }

  bool eviction_active(const std::unique_lock<std::mutex>& held) const {
    check_eviction_lock(held);
    return eviction_active_;
  }

  // Lookups bypass the caches from here until end_eviction.
  void begin_eviction(const std::unique_lock<std::mutex>& held) {
    check_eviction_lock(held);
    if (!eviction_active_) {
      begin();
      eviction_active_ = true;
    }
  }

  void end_eviction(const std::unique_lock<std::mutex>& held) {
    check_eviction_lock(held);
    if (eviction_active_) {
      end();
      eviction_active_ = false;
    }
  }

  void fail_eviction(const std::unique_lock<std::mutex>& held) {
    disable();
    end_eviction(held);
  }

  std::vector<int64_t> stats() const {
    std::scoped_lock lock(mutex_);
    return {generation_, writers_};
  }

  int64_t staged_write_keys() const {
    std::scoped_lock lock(mutex_);
    int64_t keys = 0;
    for (const auto& staged : staged_writes_) {
      keys += staged.numel();
    }
    return keys;
  }

 private:
  void check_eviction_lock(const std::unique_lock<std::mutex>& held) const {
    TORCH_CHECK(
        held.owns_lock() && held.mutex() == &eviction_mutex_,
        "KV eviction state needs the backend's eviction lock");
  }

  void advance_locked() {
    if (generation_ == std::numeric_limits<int64_t>::max()) {
      disable_locked();
    } else {
      ++generation_;
    }
  }

  void disable_locked() {
    if (!disabled_) {
      export_hbm_cache_disable_event();
    }
    disabled_ = true;
    update_gauge_locked();
  }

  bool off_locked() const {
    return disabled_ || snapshot_failed_;
  }

  // The disabled-backends gauge counts backends with HBM caches whose lookups
  // bypass them until a recovery or a later snapshot.
  void update_gauge_locked() {
    const bool counted =
        off_locked() && has_hbm_caches.load(std::memory_order_acquire);
    if (counted != gauge_counted_) {
      gauge_counted_ = counted;
      report_disabled_hbm_backends(counted ? 1 : -1);
    }
  }

  int64_t generation_ = 0;
  int64_t writers_ = 0;
  int64_t served_snapshots_ = 0;
  // Served snapshots that ended and whose guards are still refreshing.
  int64_t refreshing_snapshots_ = 0;
  std::atomic<std::chrono::steady_clock::rep> last_recovery_attempt_{0};
  int64_t last_snapshot_failure_generation_ = 0;
  void clear_staged_writes_locked() {
    staged_writes_.clear();
    ++staged_writes_clears_;
  }

  std::vector<at::Tensor> staged_writes_;
  int64_t staged_writes_clears_ = 0;
  std::mutex eviction_mutex_;
  mutable std::mutex mutex_;

 public:
  // Set once the backend has an HBM cache on any device.
  std::atomic<bool> has_hbm_caches{false};

 private:
  bool eviction_active_ = false; // Guarded by eviction_mutex_.
  bool publishing_ = false;
  // The current publish keeps lookups on the caches (begin_publish).
  bool publish_serving_ = false;
  bool disabled_ = false;
  bool snapshot_failed_ = false;
  bool gauge_counted_ = false;
};

// Set-associative LRU cache of KV rows in HBM, shared by every wrapper bound to
// the same backend on the same device. Lookups copy hit rows into a per-call
// buffer under the lock, so later evictions cannot change rows a caller has
// already taken. Every locked section waits for its stream after the last
// kernel it queued on the cache's tensors (a direct lookup with
// --kv_hbm_cache_direct_mapped_status waits instead for a later kernel on its
// stream to publish its status to the host), which orders cache mutations
// across the callers' streams; kernels on a call's own tensors may still be
// running when the lock is released.
class KVHbmRowCache {
 public:
  // Tag of empty and invalidated ways. Key -1 is never cached, so it cannot
  // match them.
  static constexpr int64_t kEmptyTag = -1;

  KVHbmRowCache(
      int64_t rows,
      int64_t assoc,
      int64_t row_bytes,
      const c10::Device& device,
      std::shared_ptr<KVBackendMutationState> mutation)
      : assoc_{assoc},
        num_sets_{std::max<int64_t>(rows / assoc, 1)},
        row_bytes_{row_bytes},
        device_{device},
        mutation_{std::move(mutation)},
        admit_zero_rows_{FLAGS_kv_hbm_cache_admit_zero_rows} {
    const auto options = at::TensorOptions().device(device);
    tags_ = at::full({num_sets_, assoc_}, kEmptyTag, options.dtype(at::kLong));
    lru_ = at::zeros({num_sets_, assoc_}, options.dtype(at::kLong));
    rows_ =
        at::zeros({num_sets_ * assoc_, row_bytes_}, options.dtype(at::kByte));
    if (admit_zero_rows_) {
      zero_row_admits_ = at::zeros({}, options.dtype(at::kLong));
      hbm_caches_admit_zero_rows().store(true, std::memory_order_release);
    }
    // Wrappers on other streams may probe the cache once it is registered.
    // The initialization above ran only on the current stream.
    sync();
    LOG(INFO) << "KV HBM row cache on " << device << ": " << num_sets_
              << " sets x " << assoc_ << " ways x " << row_bytes_
              << " B = " << (rows_.nbytes() >> 20) << " MiB"
              << (admit_zero_rows_ ? ", admits zero rows of absent ids" : "");
    // A cache that direct lookups can take pins its zero-copy ring here, so a
    // planned cache pins it at model load rather than on a lookup. A failure
    // is logged, and the cache's reads copy their rows.
    if (FLAGS_kv_hbm_cache_async_zero_copy_rows &&
        FLAGS_kv_hbm_cache_async_fetch_threads > 0 && assoc_ <= 32 &&
        row_bytes_ == 80 && hbm_cache_fast_paths_supported()) {
      std::scoped_lock lock(zero_copy_mutex_);
      zero_copy_ring_locked();
    }
  }

  // Lookups may have used the rows on any stream of the device, so freeing
  // them waits for the device first.
  ~KVHbmRowCache() {
    try {
      c10::impl::VirtualGuardImpl(device_.type())
          .synchronizeDevice(device_.index());
    } catch (const std::exception& e) {
      LOG(ERROR) << "Cannot synchronize " << device_
                 << " before freeing a KV HBM row cache: " << e.what();
    }
  }

  KVHbmRowCache(const KVHbmRowCache&) = delete;
  KVHbmRowCache& operator=(const KVHbmRowCache&) = delete;

  struct Lookup {
    int64_t generation;
    at::Tensor rows; // [U, row_bytes], hit rows filled
    at::Tensor inverse; // [N] position of each key in unique keys
    at::Tensor miss_positions; // [M] positions of misses in unique keys
    at::Tensor miss_keys; // [M] on device
    at::Tensor miss_keys_cpu; // [M]
  };

  struct DirectLease {
    explicit DirectLease(std::atomic<int64_t>& active) : active_{&active} {
      ++*active_;
    }

    ~DirectLease() {
      --*active_;
    }

    std::atomic<int64_t>* active_;
  };

  struct DirectLookup {
    int64_t generation;
    std::shared_ptr<DirectLease> lease;
    at::Tensor rows;
    at::Tensor miss_keys;
    at::Tensor miss_keys_cpu;
    at::Tensor miss_slots;
    at::Tensor miss_rank;
  };

  std::optional<DirectLookup> lookup_direct(
      const at::Tensor& keys,
      int64_t logical_row_bytes,
      bool fused_enabled) {
    const auto max_keys = std::min<int64_t>(
        FLAGS_kv_hbm_cache_direct_max_keys, kHbmCacheDirectMaxKeys);
    if (!fused_enabled || !keys.is_cuda() || keys.dim() != 1 ||
        keys.numel() == 0 || keys.numel() > max_keys || assoc_ > 32 ||
        row_bytes_ != 80 ||
        (logical_row_bytes != 72 && logical_row_bytes != 80)) {
      ++direct_fallback_unsupported_;
      return std::nullopt;
    }
    if (!hbm_cache_fast_paths_supported()) {
      LOG_FIRST_N(WARNING, 1)
          << "KV HBM direct output on ROCm needs "
             "--kv_hbm_cache_rocm_fast_paths; using the non-direct lookup";
      ++direct_fallback_unsupported_;
      return std::nullopt;
    }
    // Bypassing is always safe, so lookups skip the cache lock while a writer
    // holds the backend; the check repeats under the lock.
    if (!mutation_->read_generation()) {
      ++generation_bypasses_;
      return std::nullopt;
    }
    const auto lock_start = lock_wait_start();
    std::unique_lock<std::mutex> lock(mutex_);
    const auto generation = mutation_->read_generation();
    if (!generation) {
      ++generation_bypasses_;
      return std::nullopt;
    }
    if (direct_inflight_.load() >= kDirectMaxInflight) {
      ++direct_fallback_capacity_;
      if (FLAGS_kv_hbm_cache_async_fetch_threads > 0) {
        lock.unlock();
        export_kv_hbm_cache_sum(device_, "direct_capacity_fallbacks", 1);
        collect_async_timeouts();
      }
      return std::nullopt;
    }
    record_lock_wait(kProbeLockNs, lock_start);
    auto lease = std::make_shared<DirectLease>(direct_inflight_);
    if (FLAGS_kv_hbm_cache_direct_mapped_status) {
      if (mapped_status_locked()) {
        return lookup_direct_mapped_locked(keys, *generation, std::move(lease));
      }
      call_timing_[kMappedFallbacks].fetch_add(1, std::memory_order_relaxed);
    }
    using Result =
        std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t>;
    using Signature = Result(
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        int64_t);
    static const auto op =
        c10::Dispatcher::singleton()
            .findSchemaOrThrow("fbgemm::kv_hbm_cache_lookup_direct", "")
            .typed<Signature>();
    const auto next_tick = tick_ + 1;
    auto [rows, miss_keys, miss_slots, miss_rank, hits] =
        op.call(keys, tags_, rows_, lru_, next_tick);
    tick_ = next_tick;
    auto miss_keys_cpu = miss_keys.to(at::kCPU);
    // The miss key copy waits for the stream unless there is nothing to copy.
    if (miss_keys.numel() == 0) {
      // The op waited for the stream after its probe, its only kernel on the
      // cache's tensors.
      redundant_sync();
    }
    hits_ += hits;
    misses_ += miss_keys.numel();
    lookups_ += keys.numel();
    ++direct_lookup_calls_;
    direct_sorted_miss_keys_ += miss_keys.numel();
    maybe_log_stats_locked();
    return DirectLookup{
        *generation,
        std::move(lease),
        std::move(rows),
        std::move(miss_keys),
        std::move(miss_keys_cpu),
        std::move(miss_slots),
        std::move(miss_rank)};
  }

  std::optional<Lookup> lookup(const at::Tensor& keys, bool fused_lookup) {
    // As in lookup_direct, before the sort as well.
    if (!mutation_->read_generation()) {
      ++generation_bypasses_;
      return std::nullopt;
    }
    auto unique = at::_unique2(keys, /*sorted=*/true, /*return_inverse=*/true);
    const auto& unique_keys = std::get<0>(unique);
    const auto lock_start = lock_wait_start();
    std::scoped_lock lock(mutex_);
    const auto generation = mutation_->read_generation();
    if (!generation) {
      ++generation_bypasses_;
      return std::nullopt;
    }
    record_lock_wait(kProbeLockNs, lock_start);
    ++tick_;
    at::Tensor rows;
    at::Tensor hit;
    if (fused_lookup && unique_keys.is_cuda() && assoc_ > 0 && assoc_ <= 32) {
      std::tie(rows, hit) = fused_probe_locked(unique_keys);
    } else {
      const auto probe = probe_locked(unique_keys);
      rows = at::empty({unique_keys.numel(), row_bytes_}, rows_.options());
      hit = probe.hit;
      const auto hit_positions = hit.nonzero().squeeze(1);
      const auto hit_slots = probe.slots.index_select(0, hit_positions);
      rows.index_copy_(0, hit_positions, rows_.index_select(0, hit_slots));
      lru_.view(-1).index_fill_(0, hit_slots, tick_);
    }
    auto result = finish_lookup(
        *generation, std::move(unique), std::move(rows), hit, keys.numel());
    // finish_lookup's nonzero and miss key copy already waited for the stream.
    maybe_log_stats_locked();
    return result;
  }

  // Inserts rows for keys that are still absent, replacing the least recently
  // used ways of each set. Keys beyond the associativity of their set in one
  // call are not admitted.
  // `asynchronous` admissions (admit_async_misses) count their wait for the
  // lock apart from the lookups' admissions.
  void admit(
      const at::Tensor& keys,
      const at::Tensor& rows,
      bool fused_admission,
      int64_t generation,
      bool asynchronous = false) {
    const auto lock_start = lock_wait_start();
    std::scoped_lock lock(mutex_);
    record_lock_wait(
        asynchronous ? kAsyncAdmitLockNs : kAdmitLockNs, lock_start);
    if (!mutation_->can_admit(generation)) {
      generation_rejected_ += keys.numel();
      return;
    }
    auto admitted_keys = keys;
    auto admitted_rows = rows;
    if (const auto kept = nonzero_row_positions_locked(admitted_rows)) {
      if (kept->numel() == 0) {
        sync();
        return;
      }
      admitted_keys = admitted_keys.index_select(0, *kept);
      admitted_rows = admitted_rows.index_select(0, *kept);
    }
    if (fused_admission &&
        try_fused_admission_locked(admitted_keys, admitted_rows)) {
      return;
    }
    admit_locked(admitted_keys, admitted_rows);
  }

  void admit_direct(
      const DirectLookup& lookup,
      const at::Tensor& packed_rows,
      bool fused_admission) {
    const auto lock_start = lock_wait_start();
    std::scoped_lock lock(mutex_);
    record_lock_wait(kAdmitLockNs, lock_start);
    // The padding touches only the lookup's tensors; the fused op and
    // admit_locked wait for the stream after their kernels on the cache's.
    if (!mutation_->can_admit(lookup.generation)) {
      generation_rejected_ += lookup.miss_keys.numel();
      pad_direct_output(lookup, packed_rows);
      redundant_sync();
      return;
    }
    const auto kept = nonzero_row_positions_locked(packed_rows);
    if (!kept.has_value() && fused_admission &&
        try_fused_admission_locked(lookup.miss_keys, packed_rows, &lookup)) {
      return;
    }
    auto padded_rows = pad_direct_output(lookup, packed_rows);
    if (!kept.has_value()) {
      admit_locked(lookup.miss_keys, padded_rows);
    } else if (kept->numel() > 0) {
      admit_locked(
          lookup.miss_keys.index_select(0, *kept),
          padded_rows.index_select(0, *kept));
    }
    redundant_sync();
  }

  // Writes the packed miss rows into the lookup's rows and returns them padded
  // to the cache row width. Touches only the lookup's tensors, so it needs no
  // lock.
  static at::Tensor pad_direct_output(
      const DirectLookup& lookup,
      const at::Tensor& packed_rows) {
    using Signature = at::Tensor(
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&);
    static const auto op =
        c10::Dispatcher::singleton()
            .findSchemaOrThrow("fbgemm::kv_hbm_cache_pad_output", "")
            .typed<Signature>();
    return op.call(
        packed_rows, lookup.miss_slots, lookup.miss_rank, lookup.rows);
  }

  std::vector<int64_t> direct_stats() const {
    return {
        direct_lookup_calls_.load(),
        direct_sorted_miss_keys_.load(),
        direct_fallback_unsupported_.load(),
        direct_fallback_capacity_.load()};
  }

  // [direct lookups through the mapped status buffer, those of them that
  // copied their miss keys from the device, direct lookups that copied their
  // status because the cache had no buffer] with
  // --kv_hbm_cache_direct_mapped_status.
  std::vector<int64_t> direct_mapped_status_stats() const {
    return {
        call_timing_[kMappedLookups].load(),
        call_timing_[kMappedKeyCopies].load(),
        call_timing_[kMappedFallbacks].load()};
  }

  // Wall time of one cached lookup, split where the backend read of its misses
  // starts and where it ends.
  struct CallTiming {
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point probed;
    std::chrono::steady_clock::time_point read;
    std::chrono::steady_clock::time_point admitted;
    std::chrono::steady_clock::time_point end;
    int64_t backend_keys;
  };

  void record_call_timing(const CallTiming& timing) {
    constexpr auto relaxed = std::memory_order_relaxed;
    call_timing_[0].fetch_add(1, relaxed);
    call_timing_[1].fetch_add(
        nanos_between(timing.start, timing.probed), relaxed);
    call_timing_[2].fetch_add(
        nanos_between(timing.probed, timing.read), relaxed);
    call_timing_[3].fetch_add(
        nanos_between(timing.read, timing.admitted), relaxed);
    call_timing_[4].fetch_add(nanos_between(timing.start, timing.end), relaxed);
    call_timing_[5].fetch_add(timing.backend_keys, relaxed);
  }

  static std::optional<std::chrono::steady_clock::time_point>
  lock_wait_start() {
    if (!FLAGS_kv_hbm_cache_lookup_phase_timing) {
      return std::nullopt;
    }
    return std::chrono::steady_clock::now();
  }

  void record_lock_wait(
      size_t field,
      std::optional<std::chrono::steady_clock::time_point> start) {
    if (!start.has_value()) {
      return;
    }
    call_timing_[field].fetch_add(
        nanos_since(*start), std::memory_order_relaxed);
  }

  // An asynchronous miss read (--kv_hbm_cache_async_fetch_threads) of `keys`
  // keys in `ns` nanoseconds; a failed one is exported to fb303.
  void record_async_fetch(int64_t ns, int64_t keys, bool failed) noexcept {
    constexpr auto relaxed = std::memory_order_relaxed;
    call_timing_[kAsyncFetches].fetch_add(1, relaxed);
    call_timing_[kAsyncFetchNs].fetch_add(ns, relaxed);
    call_timing_[kAsyncFetchKeys].fetch_add(keys, relaxed);
    call_timing_[kAsyncFetchErrors].fetch_add(failed, relaxed);
    if (failed) {
      export_kv_hbm_cache_sum(device_, "async_fetch_errors", 1);
    }
  }

  // The stream of this cache's asynchronous admissions, which admit() syncs
  // under the cache lock: one per device that no other code gets
  // (fbgemm::kv_hbm_cache_private_stream), so those syncs never wait for work
  // that lookups or other code queued, such as a lookup's stream waiting for
  // a read.
  c10::Stream async_admission_stream() {
    std::call_once(async_admission_stream_once_, [this] {
      using Signature = std::vector<int64_t>(const at::Tensor&);
      static const auto op =
          c10::Dispatcher::singleton()
              .findSchemaOrThrow("fbgemm::kv_hbm_cache_private_stream", "")
              .typed<Signature>();
      const auto packed = op.call(rows_);
      async_admission_stream_.emplace(
          c10::Stream::unpack3(
              packed.at(0),
              static_cast<c10::DeviceIndex>(packed.at(1)),
              static_cast<c10::DeviceType>(packed.at(2))));
    });
    return *async_admission_stream_;
  }

  // The int64 that the host functions in which this cache's lookup streams
  // wait for asynchronous reads add their timeouts to
  // (fbgemm::kv_hbm_cache_wait_host_flag), created at the first call.
  // Unpinned, since a host function may drop the last reference to it.
  at::Tensor async_timeouts() {
    std::scoped_lock lock(async_timeouts_mutex_);
    if (!async_timeouts_.defined()) {
      async_timeouts_ = at::zeros({1}, at::kLong);
      async_timeouts_data_.store(
          async_timeouts_.data_ptr<int64_t>(), std::memory_order_release);
    }
    return async_timeouts_;
  }

  // Moves the timeouts that those host functions counted since the last
  // collection into the call timing and the fb303 sum
  // fbgemm.kv_hbm_cache.<device>.async_fetch_timeouts, unless another thread
  // holds the counter; a later collection picks up the rest. Cheap when there
  // is nothing new. Never throws.
  void collect_async_timeouts() noexcept {
    auto* const counted = async_timeouts_data_.load(std::memory_order_acquire);
    if (counted == nullptr ||
        folly::atomic_ref<int64_t>(*counted).load(std::memory_order_relaxed) ==
            async_timeouts_collected_.load(std::memory_order_relaxed)) {
      return;
    }
    std::unique_lock<std::mutex> lock(async_timeouts_mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
      return;
    }
    const auto total =
        folly::atomic_ref<int64_t>(*counted).load(std::memory_order_relaxed);
    const auto added =
        total - async_timeouts_collected_.load(std::memory_order_relaxed);
    async_timeouts_collected_.store(total, std::memory_order_relaxed);
    if (added > 0) {
      call_timing_[kAsyncTimeouts].fetch_add(added, std::memory_order_relaxed);
      export_kv_hbm_cache_sum(device_, "async_fetch_timeouts", added);
    }
  }

  // The end of an asynchronous miss read, after its admission of `admit_ns`
  // nanoseconds if it had one.
  void record_async_fetch_done(
      std::optional<int64_t> admit_ns,
      bool admit_failed) {
    constexpr auto relaxed = std::memory_order_relaxed;
    if (admit_ns.has_value()) {
      call_timing_[kAsyncAdmits].fetch_add(1, relaxed);
      call_timing_[kAsyncAdmitNs].fetch_add(*admit_ns, relaxed);
      call_timing_[kAsyncAdmitErrors].fetch_add(admit_failed, relaxed);
    }
    if (FLAGS_kv_hbm_cache_hostfn_timing) {
      collect_host_wait_timing();
    }
    collect_async_timeouts();
    call_timing_[kAsyncDone].fetch_add(1, std::memory_order_release);
  }

  // [waits, queue us, spin us] totals that the host functions in which the
  // streams of this cache's asynchronous reads wait add to, with
  // --kv_hbm_cache_hostfn_timing (fbgemm::kv_hbm_cache_wait_host_flag).
  const at::Tensor& host_wait_totals() const {
    return host_wait_totals_;
  }

  // [waits, queue us, spin us] of those host functions collected so far.
  std::vector<int64_t> async_hostfn_stats() const {
    return {
        call_timing_[kHostWaits].load(),
        call_timing_[kHostQueueUs].load(),
        call_timing_[kHostSpinUs].load()};
  }

  // A slot of this cache's zero-copy ring holding the rows of one asynchronous
  // read (--kv_hbm_cache_async_zero_copy_rows).
  struct ZeroCopyRows {
    int64_t slot;
    at::Tensor host; // [misses, row bytes]
    at::Tensor device; // The same memory, as kernels on device_ access it.
  };

  // A free slot for `misses` rows of `row_bytes` bytes, allocating the ring at
  // the first call unless the cache did at its creation; nullopt, counted as a
  // fallback, when there is no ring, the rows do not fit a slot (also counted
  // as oversize), or every slot is in use.
  std::optional<ZeroCopyRows> acquire_zero_copy_rows(
      int64_t misses,
      int64_t row_bytes) {
    std::scoped_lock lock(zero_copy_mutex_);
    const bool has_ring = zero_copy_ring_locked();
    const bool oversize =
        has_ring && (misses > zero_copy_slot_rows_ || row_bytes > row_bytes_);
    if (!has_ring || oversize || zero_copy_free_.empty()) {
      call_timing_[kZeroCopyFallbacks].fetch_add(1, std::memory_order_relaxed);
      if (oversize) {
        call_timing_[kZeroCopyOversize].fetch_add(1, std::memory_order_relaxed);
      }
      return std::nullopt;
    }
    const auto slot = zero_copy_free_.back();
    const auto rows = [&](const at::Tensor& ring) {
      return ring.select(0, slot)
          .narrow(0, 0, misses * row_bytes)
          .view({misses, row_bytes});
    };
    // Before the slot leaves the free list, so that a throw leaves it there.
    auto host = rows(zero_copy_host_);
    auto device = rows(zero_copy_device_);
    zero_copy_free_.pop_back();
    call_timing_[kZeroCopyReads].fetch_add(1, std::memory_order_relaxed);
    return ZeroCopyRows{slot, std::move(host), std::move(device)};
  }

  // Returns a slot that nothing reads or writes any more to the ring. A slot
  // that a kernel may still read (reusable false) is retired instead, and
  // freed with the ring.
  void release_zero_copy_rows(int64_t slot, bool reusable) noexcept {
    if (!reusable) {
      call_timing_[kZeroCopyRetired].fetch_add(1, std::memory_order_relaxed);
      return;
    }
    std::scoped_lock lock(zero_copy_mutex_);
    // Within the capacity reserved for every slot, so it does not allocate.
    zero_copy_free_.push_back(slot);
  }

  // [zero-copy reads, reads that fell back to the copy, retired slots, slots
  // in use, fallbacks with more rows than a slot holds] of this cache's
  // zero-copy ring.
  std::vector<int64_t> async_zero_copy_stats() {
    std::scoped_lock lock(zero_copy_mutex_);
    const auto retired = call_timing_[kZeroCopyRetired].load();
    const auto slots = zero_copy_host_.defined() ? kZeroCopySlots : 0;
    return {
        call_timing_[kZeroCopyReads].load(),
        call_timing_[kZeroCopyFallbacks].load(),
        retired,
        slots - retired - static_cast<int64_t>(zero_copy_free_.size()),
        call_timing_[kZeroCopyOversize].load()};
  }

  // A flag of this cache's wait-value pool, on which the stream of one
  // asynchronous read waits (--kv_hbm_cache_async_fetch_wait_value).
  struct WaitValueFlag {
    int64_t slot;
    at::Tensor host; // int32 [1]
    at::Tensor device; // The same flag, as streams on device_ wait on it.
  };

  // A free flag of the pool, unset, creating the pool at the first call;
  // nullopt when the device cannot wait on flags or every flag is in use.
  std::optional<WaitValueFlag> acquire_wait_value_flag() {
    std::scoped_lock lock(wait_value_mutex_);
    if (!wait_value_pool_locked() || wait_value_free_.empty()) {
      return std::nullopt;
    }
    const auto slot = wait_value_free_.back();
    wait_value_free_.pop_back();
    const auto& host = wait_value_host_[slot];
    // Unset; no stream waits on it any more (release_wait_value_flag).
    folly::atomic_ref<int32_t>(*host.data_ptr<int32_t>())
        .store(0, std::memory_order_release);
    return WaitValueFlag{slot, host, wait_value_device_[slot]};
  }

  // Returns a flag that no stream waits on, and that no read or deadline sets,
  // any more to the pool. A flag that a stream may still wait on (reusable
  // false) is retired instead, and freed with the pool.
  void release_wait_value_flag(int64_t slot, bool reusable) noexcept {
    if (!reusable) {
      call_timing_[kWaitValueRetired].fetch_add(1, std::memory_order_relaxed);
      return;
    }
    std::scoped_lock lock(wait_value_mutex_);
    // Within the capacity reserved for every flag, so it does not allocate.
    wait_value_free_.push_back(slot);
  }

  // An asynchronous read whose stream waits on a flag of the pool (on_flag),
  // or in a host function because there was no flag for it.
  void record_wait_value(bool on_flag) noexcept {
    call_timing_[on_flag ? kWaitValueWaits : kWaitValueFallbacks].fetch_add(
        1, std::memory_order_relaxed);
  }

  // [reads whose stream waited on a flag, reads whose stream waited in a host
  // function because there was no flag for it, retired flags, flags in use] of
  // this cache's wait-value pool.
  std::vector<int64_t> async_wait_value_stats() {
    std::scoped_lock lock(wait_value_mutex_);
    const auto retired = call_timing_[kWaitValueRetired].load();
    const auto flags = static_cast<int64_t>(wait_value_host_.size());
    return {
        call_timing_[kWaitValueWaits].load(),
        call_timing_[kWaitValueFallbacks].load(),
        retired,
        flags - retired - static_cast<int64_t>(wait_value_free_.size())};
  }

  // [reads, failed reads, timed-out reads, admissions, failed admissions,
  // finished reads] of the asynchronous miss reads. The timed-out reads are
  // the streams whose wait gave up on a read, as the host functions count
  // them.
  std::vector<int64_t> async_fetch_stats() const {
    auto* const counted = async_timeouts_data_.load(std::memory_order_acquire);
    return {
        call_timing_[kAsyncFetches].load(),
        call_timing_[kAsyncFetchErrors].load(),
        counted == nullptr ? 0
                           : folly::atomic_ref<int64_t>(*counted).load(
                                 std::memory_order_relaxed),
        call_timing_[kAsyncAdmits].load(),
        call_timing_[kAsyncAdmitErrors].load(),
        call_timing_[kAsyncDone].load()};
  }

  std::vector<int64_t> generation_stats() const {
    return {generation_bypasses_.load(), generation_rejected_.load()};
  }

  int64_t zero_rows_not_admitted() const {
    return zero_rows_not_admitted_.load();
  }

  bool admits_zero_rows() const {
    return admit_zero_rows_;
  }

  // Zero rows admitted, estimated from the sampled admissions.
  int64_t zero_row_admits() {
    std::scoped_lock lock(mutex_);
    return zero_row_admits_locked();
  }

  // With admit_zero_rows, a cached all-zero row is an id the backend had no
  // row for, which a publish may have given one. Invalidates every such row
  // admitted since the last sweep. Each chunk of slots is scanned on a side
  // stream without the cache lock; the lock is held only to recheck and drop
  // the chunk's candidates, with no allocation and no host sync but the
  // closing one.
  void invalidate_zero_rows() {
    {
      std::scoped_lock lock(mutex_);
      if (!admitted_since_zero_row_sweep_) {
        ++zero_row_sweeps_skipped_;
        return;
      }
      admitted_since_zero_row_sweep_ = false;
    }
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const c10::impl::VirtualGuardImpl guard_impl(device_.type());
    const c10::StreamGuard stream_guard(
        guard_impl.getStreamFromGlobalPool(device_));
    const auto num_slots = rows_.size(0);
    const auto chunk_slots =
        std::max<int64_t>(hbm_cache_dropped_chunk_keys().load(), 1);
    auto scratch = make_slot_scratch(
        std::min(chunk_slots, num_slots), /*check_rows=*/true);
    int64_t chunks = 0;
    int64_t max_lock_us = 0;
    for (int64_t begin = 0; begin < num_slots; begin += chunk_slots) {
      if (begin > 0) {
        if (const auto& hook = hbm_cache_sweep_hook()) {
          hook();
        }
        std::this_thread::yield();
      }
      ++chunks;
      const auto length = std::min(chunk_slots, num_slots - begin);
      const auto candidates = zero_row_slots(
                                  rows_.narrow(0, begin, length),
                                  tags_.view(-1).narrow(0, begin, length))
                                  .nonzero()
                                  .squeeze(1)
                                  .add_(begin);
      if (candidates.numel() == 0) {
        continue;
      }
      Clock::time_point locked;
      {
        std::scoped_lock lock(mutex_);
        locked = Clock::now();
        clear_slots(
            scratch,
            candidates,
            /*keys=*/{},
            tags_.view(-1),
            lru_.view(-1),
            rows_);
        sync();
      }
      max_lock_us = std::max<int64_t>(
          max_lock_us,
          std::chrono::duration_cast<std::chrono::microseconds>(
              Clock::now() - locked)
              .count());
    }
    const auto total = scratch.cleared.item<int64_t>();
    invalidated_ += total;
    ++zero_row_sweeps_;
    last_zero_row_sweep_max_lock_us_ = max_lock_us;
    LOG(INFO) << "KV HBM row cache on " << device_ << " invalidated " << total
              << " cached zero rows, "
              << std::chrono::duration_cast<std::chrono::milliseconds>(
                     Clock::now() - start)
                     .count()
              << " ms in " << chunks << " chunks (longest lock " << max_lock_us
              << " us)";
  }

  // [sweeps, sweeps skipped because nothing was admitted since the last one,
  // longest lock hold of the last sweep in us].
  std::vector<int64_t> zero_row_sweep_stats() const {
    return {
        zero_row_sweeps_.load(),
        zero_row_sweeps_skipped_.load(),
        last_zero_row_sweep_max_lock_us_.load()};
  }

  void invalidate(const at::Tensor& keys) {
    std::scoped_lock lock(mutex_);
    // Snapshot loaders pass [N, 1] indices.
    const auto flat_keys = keys.reshape({-1});
    const auto num_keys = flat_keys.numel();
    for (int64_t start = 0; start < num_keys;
         start += kHbmCacheProbeChunkKeys) {
      const auto device_keys =
          flat_keys
              .narrow(
                  0, start, std::min(kHbmCacheProbeChunkKeys, num_keys - start))
              .to(tags_.device(), at::kLong)
              .contiguous();
      const auto probe = probe_locked(device_keys);
      const auto slots = probe.slots.masked_select(probe.hit);
      tags_.view(-1).index_fill_(0, slots, kEmptyTag);
      // Live rows have ticks of at least 1, so empty slots are replaced first.
      lru_.view(-1).index_fill_(0, slots, 0);
      invalidated_ += slots.numel();
    }
    sync();
  }

  void clear() {
    std::scoped_lock lock(mutex_);
    tags_.fill_(kEmptyTag);
    lru_.zero_();
    sync();
    invalidated_ += tags_.numel();
  }

  // Invalidates the cached keys `contains_keys` reports absent from the
  // backend's published snapshot. Without that answer, clears every row.
  // Lookups wait for the cache lock only while the tags are copied and while
  // absent keys are invalidated, not while the keys are sorted and checked.
  // A row admitted after the copy was read from the published snapshot (the
  // generation rejects earlier reads), so it needs no check.
  void sweep_absent(kv_mem::KVInferenceEmbeddingInterface<uint8_t>& backend) {
    if (FLAGS_kv_hbm_cache_sweep_absent_off_lock) {
      sweep_absent_off_lock(backend);
      return;
    }
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point from, Clock::time_point to) {
      return std::chrono::duration_cast<std::chrono::milliseconds>(to - from)
          .count();
    };
    const auto start = Clock::now();
    at::Tensor tags;
    {
      std::scoped_lock lock(mutex_);
      tags = tags_.to(at::kCPU);
    }
    const auto copied = Clock::now();
    if (const auto& hook = hbm_cache_sweep_hook()) {
      hook();
    }
    const auto keys =
        std::get<0>(tags.masked_select(tags.ne(kEmptyTag)).sort());
    const auto sorted = Clock::now();
    const auto present = backend.contains_keys(keys);
    const auto checked = Clock::now();
    int64_t absent = 0;
    if (present) {
      const auto absent_keys = keys.masked_select(present->logical_not());
      absent = absent_keys.numel();
      if (absent > 0) {
        invalidate(absent_keys);
      }
    } else {
      absent = keys.numel();
      clear();
    }
    const auto end = Clock::now();
    ++sweeps_;
    swept_keys_ += keys.numel();
    swept_absent_ += absent;
    last_sweep_ms_ = ms(start, end);
    LOG(INFO) << "KV HBM row cache on " << device_
              << " swept after a snapshot: " << keys.numel() << " keys, "
              << absent << " invalidated as absent"
              << (present ? "" : " (backend cannot check keys)") << ", "
              << ms(start, end) << " ms (locked copy " << ms(start, copied)
              << " ms, sort " << ms(copied, sorted) << " ms, check "
              << ms(sorted, checked) << " ms, invalidate " << ms(checked, end)
              << " ms)";
  }

  // sweep_absent with --kv_hbm_cache_sweep_absent_off_lock: copies the tags on
  // a side stream without the cache lock, and keeps each absent key's slot, so
  // invalidation rechecks the slot's tag under the lock instead of probing. A
  // slot whose tag changed since the copy holds a row admitted from the
  // published snapshot and is kept.
  void sweep_absent_off_lock(
      kv_mem::KVInferenceEmbeddingInterface<uint8_t>& backend) {
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point from, Clock::time_point to) {
      return std::chrono::duration_cast<std::chrono::milliseconds>(to - from)
          .count();
    };
    const auto start = Clock::now();
    const c10::impl::VirtualGuardImpl guard_impl(device_.type());
    const c10::StreamGuard stream_guard(
        guard_impl.getStreamFromGlobalPool(device_));
    // Drains admissions that passed can_admit before the publish advanced, so
    // the copy sees their tags.
    {
      std::scoped_lock lock(mutex_);
    }
    const auto tags = tags_.view(-1).to(at::kCPU);
    const auto copied = Clock::now();
    if (const auto& hook = hbm_cache_sweep_hook()) {
      hook();
    }
    const auto occupied = tags.ne(kEmptyTag).nonzero().squeeze(1);
    const auto [keys, order] = tags.index_select(0, occupied).sort();
    const auto slots = occupied.index_select(0, order);
    const auto sorted = Clock::now();
    const auto present = backend.contains_keys(keys);
    const auto checked = Clock::now();
    int64_t absent = 0;
    int64_t max_lock_us = 0;
    if (present) {
      const auto absent_mask = present->logical_not();
      absent = invalidate_slots_if_tagged(
          slots.masked_select(absent_mask),
          keys.masked_select(absent_mask),
          max_lock_us);
    } else {
      absent = keys.numel();
      clear();
    }
    const auto end = Clock::now();
    ++sweeps_;
    swept_keys_ += keys.numel();
    swept_absent_ += absent;
    last_sweep_ms_ = ms(start, end);
    last_sweep_max_lock_us_ = max_lock_us;
    LOG(INFO) << "KV HBM row cache on " << device_
              << " swept after a snapshot off the lock: " << keys.numel()
              << " keys, " << absent << " invalidated as absent"
              << (present ? "" : " (backend cannot check keys)") << ", "
              << ms(start, end) << " ms (copy " << ms(start, copied)
              << " ms, sort " << ms(copied, sorted) << " ms, check "
              << ms(sorted, checked) << " ms, invalidate " << ms(checked, end)
              << " ms, longest lock " << max_lock_us << " us)";
  }

  // Invalidates the slots that still hold the given keys, in chunks sized so
  // each takes about 1 ms under the cache lock. Returns the slots invalidated.
  int64_t invalidate_slots_if_tagged(
      const at::Tensor& slots,
      const at::Tensor& keys,
      int64_t& max_lock_us) {
    using Clock = std::chrono::steady_clock;
    constexpr int64_t kTargetLockUs = 1000;
    constexpr int64_t kMinChunkSlots = 256;
    const auto num_slots = slots.numel();
    if (num_slots == 0) {
      return 0;
    }
    const auto max_chunk = std::min(
        std::max<int64_t>(hbm_cache_dropped_chunk_keys().load(), 1), num_slots);
    auto chunk = std::min(max_chunk, kMinChunkSlots * 16);
    auto scratch = make_slot_scratch(max_chunk, /*check_rows=*/false);
    for (int64_t begin = 0; begin < num_slots;) {
      const auto length = std::min(chunk, num_slots - begin);
      const auto device_slots =
          slots.narrow(0, begin, length).to(tags_.device());
      const auto device_keys = keys.narrow(0, begin, length).to(tags_.device());
      Clock::time_point locked;
      {
        std::scoped_lock lock(mutex_);
        locked = Clock::now();
        clear_slots(
            scratch,
            device_slots,
            device_keys,
            tags_.view(-1),
            lru_.view(-1),
            /*rows=*/{});
        sync();
      }
      const auto lock_us =
          std::chrono::duration_cast<std::chrono::microseconds>(
              Clock::now() - locked)
              .count();
      max_lock_us = std::max<int64_t>(max_lock_us, lock_us);
      begin += length;
      if (lock_us > 2 * kTargetLockUs) {
        chunk = std::min(std::max(chunk / 2, kMinChunkSlots), max_chunk);
      } else if (lock_us < kTargetLockUs / 2) {
        chunk = std::min(chunk * 2, max_chunk);
      }
      if (begin < num_slots) {
        if (const auto& hook = hbm_cache_sweep_hook()) {
          hook();
        }
        std::this_thread::yield();
      }
    }
    const auto total = scratch.cleared.item<int64_t>();
    invalidated_ += total;
    return total;
  }

  // In place of sweep_absent when the backend names the keys the published
  // snapshot dropped: invalidates those that are cached, taking the cache lock
  // for one chunk of keys at a time.
  void invalidate_dropped(const at::Tensor& dropped) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto keys = dropped.reshape({-1});
    const auto num_keys = keys.numel();
    const auto chunk_keys =
        std::max<int64_t>(hbm_cache_dropped_chunk_keys().load(), 1);
    int64_t invalidated = 0;
    int64_t chunks = 0;
    int64_t max_lock_us = 0;
    for (int64_t begin = 0; begin < num_keys; begin += chunk_keys) {
      if (begin > 0) {
        if (const auto& hook = hbm_cache_sweep_hook()) {
          hook();
        }
      }
      const auto device_keys =
          keys.narrow(0, begin, std::min(chunk_keys, num_keys - begin))
              .to(tags_.device(), at::kLong)
              .contiguous();
      const auto locked = Clock::now();
      {
        std::scoped_lock lock(mutex_);
        const auto probe = probe_locked(device_keys);
        const auto slots = probe.slots.masked_select(probe.hit);
        tags_.view(-1).index_fill_(0, slots, kEmptyTag);
        lru_.view(-1).index_fill_(0, slots, 0);
        const auto hits = slots.numel();
        invalidated_ += hits;
        invalidated += hits;
        sync();
      }
      max_lock_us = std::max<int64_t>(
          max_lock_us,
          std::chrono::duration_cast<std::chrono::microseconds>(
              Clock::now() - locked)
              .count());
      ++chunks;
    }
    const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
                            Clock::now() - start)
                            .count();
    ++dropped_refreshes_;
    swept_absent_ += invalidated;
    last_sweep_ms_ = millis;
    LOG(INFO) << "KV HBM row cache on " << device_ << " invalidated "
              << invalidated << " of " << num_keys
              << " keys the snapshot dropped, " << millis << " ms in " << chunks
              << " chunks (longest lock " << max_lock_us << " us)";
  }

  // [sweeps, keys checked, keys invalidated, last refresh ms, dropped-key
  // refreshes, longest lock hold of the last off-lock sweep in us].
  std::vector<int64_t> sweep_stats() const {
    return {
        sweeps_.load(),
        swept_keys_.load(),
        swept_absent_.load(),
        last_sweep_ms_.load(),
        dropped_refreshes_.load(),
        last_sweep_max_lock_us_.load()};
  }

  int64_t slots() const {
    return num_sets_ * assoc_;
  }

  int64_t row_bytes() const {
    return row_bytes_;
  }

  const c10::Device& device() const {
    return device_;
  }

  const at::Tensor& rows() const {
    return rows_;
  }

  std::vector<int64_t> stats() const {
    return {
        hits_.load(),
        misses_.load(),
        admitted_.load(),
        rejected_.load(),
        invalidated_.load()};
  }

  std::vector<int64_t> fused_admission_stats() const {
    return {
        fused_admission_attempts_.load(),
        fused_admission_calls_.load(),
        fused_admission_rows_.load(),
        fallback_small_batch_.load(),
        fallback_set_overflow_.load(),
        fallback_generation_overflow_.load(),
        fallback_unsupported_.load()};
  }

 private:
  // A direct lookup through the mapped status buffer: the op's last kernel
  // publishes the status and miss keys there after the probe kernel, the only
  // kernel on the cache's tensors, and the op polls for them, so it returns
  // only after that kernel. After a failure a kernel may still publish there
  // later, so the buffer is retired, as it is after a lookup that found no
  // valid status there and copied it from the device.
  DirectLookup lookup_direct_mapped_locked(
      const at::Tensor& keys,
      int64_t generation,
      std::shared_ptr<DirectLease> lease) {
    using Result = std::tuple<
        at::Tensor,
        at::Tensor,
        at::Tensor,
        at::Tensor,
        at::Tensor,
        int64_t,
        int64_t>;
    using Signature = Result(
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        int64_t,
        const at::Tensor&,
        const at::Tensor&,
        int64_t);
    static const auto op =
        c10::Dispatcher::singleton()
            .findSchemaOrThrow("fbgemm::kv_hbm_cache_lookup_direct_mapped", "")
            .typed<Signature>();
    const auto next_tick = tick_ + 1;
    Result result;
    try {
      result = op.call(
          keys,
          tags_,
          rows_,
          lru_,
          next_tick,
          mapped_status_host_,
          mapped_status_device_,
          ++mapped_status_sequence_);
    } catch (...) {
      mapped_status_retired_ = true;
      LOG(ERROR) << "KV HBM row cache on " << device_
                 << ": a direct lookup through the mapped status buffer "
                 << "failed, so the buffer is retired, as a kernel of the "
                 << "lookup may still write it: "
                 << folly::exceptionStr(std::current_exception());
      throw;
    }
    auto& [rows, miss_keys, miss_keys_cpu, miss_slots, miss_rank, hits, copied] =
        result;
    tick_ = next_tick;
    hits_ += hits;
    misses_ += miss_keys.numel();
    lookups_ += keys.numel();
    ++direct_lookup_calls_;
    call_timing_[kMappedLookups].fetch_add(1, std::memory_order_relaxed);
    if (copied != kKvHbmCacheMappedFromBuffer) {
      call_timing_[kMappedKeyCopies].fetch_add(1, std::memory_order_relaxed);
    }
    if (copied == kKvHbmCacheMappedStatusCopied) {
      mapped_status_retired_ = true;
      LOG(ERROR) << "KV HBM row cache on " << device_ << ": direct lookup "
                 << mapped_status_sequence_
                 << " found no valid status in its mapped status buffer once "
                 << "its stream was idle, so it copied its status from the "
                 << "device, and the buffer is retired";
    }
    maybe_log_stats_locked();
    return DirectLookup{
        generation,
        std::move(lease),
        std::move(rows),
        std::move(miss_keys),
        std::move(miss_keys_cpu),
        std::move(miss_slots),
        std::move(miss_rank)};
  }

  // Whether direct lookups can take the mapped status buffer, allocating it at
  // the first call: the header words, then
  // --kv_hbm_cache_direct_mapped_status_max_misses miss keys, in one
  // device-mapped pinned host allocation.
  bool mapped_status_locked() {
    if (mapped_status_retired_) {
      return false;
    }
    if (mapped_status_host_.defined()) {
      return true;
    }
    const auto max_misses = std::clamp<int64_t>(
        FLAGS_kv_hbm_cache_direct_mapped_status_max_misses,
        0,
        kHbmCacheDirectMaxKeys);
    try {
      using Signature = std::tuple<at::Tensor, at::Tensor>(
          int64_t, int64_t, const at::Tensor&);
      static const auto op =
          c10::Dispatcher::singleton()
              .findSchemaOrThrow("fbgemm::kv_hbm_cache_mapped_rows", "")
              .typed<Signature>();
      const auto [host, device] = op.call(
          1,
          (kMappedStatusHeaderWords + max_misses) *
              static_cast<int64_t>(sizeof(int64_t)),
          rows_);
      // No sequence number is 0. No in-place op: the buffer may come from
      // another inference mode.
      std::memset(host.data_ptr(), 0, host.nbytes());
      mapped_status_host_ = host.view(at::kLong).view({-1});
      mapped_status_device_ = device.view(at::kLong).view({-1});
    } catch (const std::exception& e) {
      mapped_status_retired_ = true;
      LOG(ERROR) << "KV HBM row cache on " << device_
                 << ": cannot allocate its mapped status buffer, so direct "
                 << "lookups copy their status to the host: " << e.what();
      return false;
    }
    LOG(INFO) << "KV HBM row cache on " << device_
              << ": mapped direct-lookup status of " << max_misses
              << " miss keys";
    return true;
  }

  std::tuple<at::Tensor, at::Tensor> fused_probe_locked(
      const at::Tensor& unique_keys) {
    using Signature = std::tuple<at::Tensor, at::Tensor>(
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        int64_t);
    static const auto op =
        c10::Dispatcher::singleton()
            .findSchemaOrThrow("fbgemm::kv_hbm_cache_lookup", "")
            .typed<Signature>();
    return op.call(unique_keys, tags_, rows_, lru_, tick_);
  }

  // Splits probed unique keys into misses for the backend and copies the miss
  // keys to the host. Touches only per-call tensors.
  Lookup finish_lookup(
      int64_t generation,
      std::tuple<at::Tensor, at::Tensor, at::Tensor> unique,
      at::Tensor rows,
      const at::Tensor& hit,
      int64_t num_keys) {
    const auto& unique_keys = std::get<0>(unique);
    const auto miss_positions = hit.logical_not().nonzero().squeeze(1);
    auto miss_keys = unique_keys.index_select(0, miss_positions);
    auto miss_keys_cpu = miss_keys.to(at::kCPU);
    hits_ += unique_keys.numel() - miss_positions.numel();
    misses_ += miss_positions.numel();
    lookups_ += num_keys;
    return Lookup{
        generation,
        std::move(rows),
        std::move(std::get<1>(unique)),
        miss_positions,
        std::move(miss_keys),
        std::move(miss_keys_cpu)};
  }

  // All-zero rows are what the backend returns for absent ids, so caching them
  // would spend slots on ids with no row. Returns the positions of the other
  // rows, or nullopt when every row is kept. With admit_zero_rows every row is
  // kept, and an id served from its cached zero row skips the backend.
  std::optional<at::Tensor> nonzero_row_positions_locked(
      const at::Tensor& rows) {
    if (admit_zero_rows_) {
      admitted_since_zero_row_sweep_ = true;
      sample_zero_row_admits_locked(rows);
      return std::nullopt;
    }
    auto kept = rows.ne(0).any(1).nonzero().squeeze(1);
    const auto skipped = rows.size(0) - kept.numel();
    if (skipped == 0) {
      return std::nullopt;
    }
    zero_rows_not_admitted_ += skipped;
    return kept;
  }

  // Device buffers for clearing up to a fixed number of slots under the cache
  // lock without allocating there.
  struct SlotScratch {
    at::Tensor tags;
    at::Tensor lru;
    at::Tensor drop;
    at::Tensor occupied;
    at::Tensor rows;
    at::Tensor nonzero;
    at::Tensor count;
    at::Tensor cleared;
  };

  // Allocates the buffers on the current stream, then clears placeholder slots
  // of its own once, so no clear under the lock allocates or loads a kernel
  // for the first time.
  SlotScratch make_slot_scratch(int64_t capacity, bool check_rows) const {
    const auto options = tags_.options();
    SlotScratch scratch{
        .tags = at::empty({capacity}, options),
        .lru = at::empty({capacity}, options),
        .drop = at::empty({capacity}, options.dtype(at::kBool)),
        .occupied = at::empty({capacity}, options.dtype(at::kBool)),
        .count = at::zeros({}, options),
        .cleared = at::zeros({}, options)};
    const auto slots = at::arange(capacity, options);
    at::Tensor rows;
    if (check_rows) {
      scratch.rows = at::empty({capacity, row_bytes_}, rows_.options());
      scratch.nonzero =
          at::empty({capacity, row_bytes_}, options.dtype(at::kBool));
      rows = at::zeros({capacity, row_bytes_}, rows_.options());
    }
    clear_slots(
        scratch,
        slots,
        check_rows ? at::Tensor() : slots,
        at::full({capacity}, kEmptyTag, options),
        at::zeros({capacity}, options),
        rows);
    scratch.cleared.zero_();
    return scratch;
  }

  // Clears the given slots that hold `keys` or, without keys, a zero row, and
  // adds how many to scratch.cleared. Allocates nothing.
  static void clear_slots(
      SlotScratch& scratch,
      const at::Tensor& slots,
      const at::Tensor& keys,
      const at::Tensor& tags,
      const at::Tensor& lru,
      const at::Tensor& rows) {
    const auto count = slots.numel();
    auto slot_tags = scratch.tags.narrow(0, 0, count);
    auto drop = scratch.drop.narrow(0, 0, count);
    at::index_select_out(slot_tags, tags, 0, slots);
    if (keys.defined()) {
      at::eq_out(drop, slot_tags, keys);
    } else {
      auto slot_rows = scratch.rows.narrow(0, 0, count);
      auto nonzero = scratch.nonzero.narrow(0, 0, count);
      auto occupied = scratch.occupied.narrow(0, 0, count);
      at::index_select_out(slot_rows, rows, 0, slots);
      at::ne_out(nonzero, slot_rows, 0);
      at::any_out(drop, nonzero, 1);
      drop.logical_not_();
      at::ne_out(occupied, slot_tags, kEmptyTag);
      drop.logical_and_(occupied);
    }
    tags.index_copy_(0, slots, slot_tags.masked_fill_(drop, kEmptyTag));
    auto slot_lru = scratch.lru.narrow(0, 0, count);
    at::index_select_out(slot_lru, lru, 0, slots);
    lru.index_copy_(0, slots, slot_lru.masked_fill_(drop, 0));
    at::sum_out(scratch.count, drop, std::nullopt, false, at::kLong);
    scratch.cleared.add_(scratch.count);
  }

  // Whether each slot holds a cached all-zero row.
  static at::Tensor zero_row_slots(
      const at::Tensor& rows,
      const at::Tensor& tags) {
    return rows.ne(0).any(1).logical_not_().logical_and_(tags.ne(kEmptyTag));
  }

  // Counts the zero rows of one admission in coverage_sample_every() on the
  // device; a later stream wait in the same locked section (the fused op's
  // sync, or admit_locked's nonzero) orders the add across streams.
  void sample_zero_row_admits_locked(const at::Tensor& rows) {
    const auto every = coverage_sample_every().load(std::memory_order_relaxed);
    if (++zero_row_admit_calls_ % every != 0) {
      return;
    }
    zero_row_admits_.add_(rows.ne(0).any(1).logical_not().sum().mul_(every));
  }

  int64_t zero_row_admits_locked() const {
    return admit_zero_rows_ ? zero_row_admits_.item<int64_t>() : 0;
  }

  void admit_locked(const at::Tensor& keys, const at::Tensor& rows) {
    const auto probe = probe_locked(keys);
    const auto absent = probe.hit.logical_not()
                            .logical_and(keys.ne(kEmptyTag))
                            .nonzero()
                            .squeeze(1);
    if (absent.numel() == 0) {
      return;
    }
    const auto [source, slots] = place_absent(probe, absent, lru_);
    // Allocate before mutating any slot, so a failure leaves the cache as it
    // was; if a write itself fails, the slots may pair a key with another
    // key's row, so lookups bypass the caches until they are cleared.
    const auto selected_rows = rows.index_select(0, source);
    const auto selected_keys = keys.index_select(0, source);
    try {
      rows_.index_copy_(0, slots, selected_rows);
      tags_.view(-1).index_copy_(0, slots, selected_keys);
      lru_.view(-1).index_fill_(0, slots, tick_);
      // Device-side faults of these writes surface here.
      sync();
    } catch (...) {
      mutation_->disable();
      throw;
    }
    admitted_ += source.numel();
    rejected_ += absent.numel() - source.numel();
  }

  struct Probe {
    at::Tensor sets;
    at::Tensor hit;
    at::Tensor slots;
  };

  // Picks the least recently used ways for the absent positions of a probe,
  // at most one per way of a set. Returns the placed positions and slots.
  static std::pair<at::Tensor, at::Tensor> place_absent(
      const Probe& probe,
      const at::Tensor& absent,
      const at::Tensor& lru) {
    const auto assoc = lru.size(1);
    auto sets = probe.sets.index_select(0, absent);
    const auto [sorted_sets, order] = sets.sort();
    const auto first_in_set = at::searchsorted(sorted_sets, sorted_sets);
    const auto rank =
        at::arange(sorted_sets.numel(), sorted_sets.options()) - first_in_set;
    const auto admitted = rank.lt(assoc).nonzero().squeeze(1);
    auto source = absent.index_select(0, order.index_select(0, admitted));
    sets = sorted_sets.index_select(0, admitted);
    const auto ways =
        lru.index_select(0, sets)
            .argsort(/*stable=*/false, /*dim=*/1, /*descending=*/false)
            .gather(1, rank.index_select(0, admitted).unsqueeze(1))
            .squeeze(1);
    return {std::move(source), sets * assoc + ways};
  }

  static Probe probe_tags(const at::Tensor& tags, const at::Tensor& keys) {
    // splitmix-style mixing; int64 multiplication wraps on both CPU and CUDA.
    auto mixed = keys.bitwise_xor(keys.bitwise_right_shift(31))
                     .mul(static_cast<int64_t>(0x9E3779B97F4A7C15ULL));
    mixed = mixed.bitwise_xor(mixed.bitwise_right_shift(29));
    auto sets = mixed.remainder(tags.size(0));
    const auto matches = tags.index_select(0, sets).eq(keys.unsqueeze(1));
    auto hit = matches.any(1).logical_and(keys.ne(kEmptyTag));
    auto slots = sets * tags.size(1) + matches.to(at::kByte).argmax(1);
    return {std::move(sets), std::move(hit), std::move(slots)};
  }

  bool try_fused_admission_locked(
      const at::Tensor& keys,
      const at::Tensor& rows,
      const DirectLookup* direct = nullptr) {
    ++fused_admission_attempts_;
    if (!keys.is_cuda() || assoc_ > 32 ||
        keys.numel() > std::numeric_limits<int32_t>::max() ||
        num_sets_ > std::numeric_limits<int32_t>::max()) {
      ++fallback_unsupported_;
      return false;
    }
    // Read once: the op applies the same minimum to the keys it finds absent.
    const int64_t min_fused_keys =
        std::max(FLAGS_kv_hbm_cache_min_fused_admission_keys, 0);
    if (keys.numel() <= min_fused_keys) {
      ++fallback_small_batch_;
      return false;
    }
    if (!hbm_cache_fast_paths_supported()) {
      ++fallback_unsupported_;
      return false;
    }
    if (!admission_epochs_.defined()) {
      admission_epochs_ = at::zeros({num_sets_}, tags_.options());
      admission_heads_ =
          at::empty({num_sets_}, tags_.options().dtype(at::kInt));
      admission_counts_ =
          at::empty({num_sets_}, tags_.options().dtype(at::kInt));
    }
    const auto scratch_options = tags_.options().dtype(at::kInt);
    auto next = at::empty({keys.numel()}, scratch_options);
    auto touched = at::empty({keys.numel()}, scratch_options);
    if (admission_generation_ <= std::numeric_limits<int64_t>::max() / 2) {
      ++admission_generation_;
    }
    using Result = std::tuple<int64_t, int64_t, bool, bool, bool, bool>;
    using Signature = Result(
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        const at::Tensor&,
        int64_t,
        int64_t,
        int64_t);
    Result result;
    // A kernel fault after the write began can leave tags paired with other
    // keys' rows, so lookups bypass the caches until they are cleared.
    try {
      if (direct) {
        using DirectSignature = Result(
            const at::Tensor&,
            const at::Tensor&,
            const at::Tensor&,
            const at::Tensor&,
            const at::Tensor&,
            const at::Tensor&,
            const at::Tensor&,
            const at::Tensor&,
            const at::Tensor&,
            const at::Tensor&,
            const at::Tensor&,
            const at::Tensor&,
            const at::Tensor&,
            int64_t,
            int64_t,
            int64_t);
        static const auto op =
            c10::Dispatcher::singleton()
                .findSchemaOrThrow("fbgemm::kv_hbm_cache_admit_direct", "")
                .typed<DirectSignature>();
        result = op.call(
            keys,
            rows,
            tags_,
            rows_,
            lru_,
            admission_epochs_,
            admission_heads_,
            admission_counts_,
            next,
            touched,
            direct->miss_slots,
            direct->miss_rank,
            direct->rows,
            tick_,
            admission_generation_,
            min_fused_keys);
      } else {
        static const auto op =
            c10::Dispatcher::singleton()
                .findSchemaOrThrow("fbgemm::kv_hbm_cache_admit", "")
                .typed<Signature>();
        result = op.call(
            keys,
            rows,
            tags_,
            rows_,
            lru_,
            admission_epochs_,
            admission_heads_,
            admission_counts_,
            next,
            touched,
            tick_,
            admission_generation_,
            min_fused_keys);
      }
    } catch (...) {
      mutation_->disable();
      throw;
    }
    const auto [admitted, rejected, small, overflow, generation, unsupported] =
        result;
    if (small || overflow || generation || unsupported) {
      fallback_small_batch_ += small;
      fallback_set_overflow_ += overflow;
      fallback_generation_overflow_ += generation;
      fallback_unsupported_ += unsupported;
      return false;
    }
    ++fused_admission_calls_;
    fused_admission_rows_ += admitted;
    admitted_ += admitted;
    rejected_ += rejected;
    // The op synchronized the stream after its write kernel, so lookups on
    // other streams see its tags only with its rows.
    return true;
  }

  Probe probe_locked(const at::Tensor& keys) const {
    return probe_tags(tags_, keys);
  }

  // Moves what the host functions added to host_wait_totals_ since the last
  // collection into the call timing and fb303, unless another thread is
  // collecting it; a later collection picks up the rest.
  void collect_host_wait_timing() noexcept {
    std::unique_lock<std::mutex> lock(host_wait_mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
      return;
    }
    constexpr std::array<std::string_view, 3> kNames{
        "async_hostfn_waits", "async_hostfn_queue_us", "async_hostfn_spin_us"};
    auto* totals = host_wait_totals_.data_ptr<int64_t>();
    for (size_t i = 0; i < kNames.size(); ++i) {
      const auto total =
          folly::atomic_ref<int64_t>(totals[i]).load(std::memory_order_relaxed);
      const auto added = total - host_wait_collected_[i];
      host_wait_collected_[i] = total;
      call_timing_[kHostWaits + i].fetch_add(added, std::memory_order_relaxed);
      if (added != 0) {
        export_kv_hbm_cache_sum(device_, kNames[i], added);
      }
    }
  }

  // Whether the zero-copy ring exists, allocating it at the first call:
  // kZeroCopySlots slots of --kv_hbm_cache_async_zero_copy_max_rows rows of the
  // cache's row width, in one device-mapped pinned host allocation. Nothing is
  // set until the allocation succeeded; a failure is logged once, and the
  // cache's reads then copy their rows.
  bool zero_copy_ring_locked() {
    if (zero_copy_host_.defined()) {
      return true;
    }
    const auto slot_rows = std::min<int64_t>(
        FLAGS_kv_hbm_cache_async_zero_copy_max_rows, kHbmCacheDirectMaxKeys);
    if (zero_copy_failed_ || slot_rows < 1) {
      return false;
    }
    try {
      using Signature = std::tuple<at::Tensor, at::Tensor>(
          int64_t, int64_t, const at::Tensor&);
      static const auto op =
          c10::Dispatcher::singleton()
              .findSchemaOrThrow("fbgemm::kv_hbm_cache_mapped_rows", "")
              .typed<Signature>();
      zero_copy_free_.reserve(kZeroCopySlots);
      std::tie(zero_copy_host_, zero_copy_device_) =
          op.call(kZeroCopySlots, slot_rows * row_bytes_, rows_);
    } catch (const std::exception& e) {
      zero_copy_failed_ = true;
      LOG(ERROR) << "KV HBM row cache on " << device_
                 << ": cannot allocate its zero-copy ring, so asynchronously "
                 << "read rows are copied to the device: " << e.what();
      return false;
    }
    zero_copy_slot_rows_ = slot_rows;
    for (int64_t slot = kZeroCopySlots - 1; slot >= 0; --slot) {
      zero_copy_free_.push_back(slot);
    }
    LOG(INFO) << "KV HBM row cache on " << device_ << ": zero-copy ring of "
              << kZeroCopySlots << " slots x " << slot_rows << " rows x "
              << row_bytes_ << " B";
    return true;
  }

  // Whether the wait-value pool exists, creating it at the first call:
  // kWaitValueFlags flags, and one more, set, that the caller's current stream
  // waits on once, which shows that the device can wait on flags.
  bool wait_value_pool_locked() {
    if (!wait_value_host_.empty()) {
      return true;
    }
    if (wait_value_failed_) {
      return false;
    }
    std::vector<at::Tensor> host;
    std::vector<at::Tensor> device;
    try {
      using FlagSignature =
          std::tuple<at::Tensor, at::Tensor>(const at::Tensor&);
      static const auto flag_op =
          c10::Dispatcher::singleton()
              .findSchemaOrThrow("fbgemm::kv_hbm_cache_wait_value_flag", "")
              .typed<FlagSignature>();
      const auto& wait_op = kv_hbm_cache_wait_value_op();
      wait_value_free_.reserve(kWaitValueFlags);
      for (int64_t flag = 0; flag <= kWaitValueFlags; ++flag) {
        auto [flag_host, flag_device] = flag_op.call(rows_);
        host.push_back(std::move(flag_host));
        device.push_back(std::move(flag_device));
      }
      // Any value of at least 1 releases a wait.
      folly::atomic_ref<int32_t>(*host.back().data_ptr<int32_t>())
          .store(1, std::memory_order_release);
      wait_op.call(device.back());
    } catch (const std::exception& e) {
      wait_value_failed_ = true;
      LOG(ERROR) << "KV HBM row cache on " << device_
                 << ": its streams cannot wait on flags, so they wait for "
                 << "asynchronous reads in host functions: " << e.what();
      return false;
    }
    // Kept until the device was synchronized, as the stream may still wait.
    wait_value_probe_ = std::move(host.back());
    host.pop_back();
    device.pop_back();
    wait_value_host_ = std::move(host);
    wait_value_device_ = std::move(device);
    for (int64_t slot = kWaitValueFlags - 1; slot >= 0; --slot) {
      wait_value_free_.push_back(slot);
    }
    LOG(INFO) << "KV HBM row cache on " << device_ << ": " << kWaitValueFlags
              << " wait-value flags";
    return true;
  }

  void maybe_log_stats_locked() {
    const auto interval = std::chrono::seconds{
        FLAGS_kv_embedding_table_log_lookup_stats_interval_secs};
    const auto now = std::chrono::steady_clock::now();
    if (interval.count() <= 0 || now - last_log_time_ < interval) {
      return;
    }
    const auto current = stats();
    const auto window_hits = current[0] - last_logged_[0];
    const auto window_unique = window_hits + current[1] - last_logged_[1];
    const auto fused = fused_admission_stats();
    const auto direct = direct_stats();
    LOG(INFO) << "KV HBM row cache on " << device_
              << ": window unique-key hit rate "
              << (window_unique ? 100.0 * window_hits / window_unique : 0.0)
              << "% (" << window_hits << "/" << window_unique << "), lookups "
              << lookups_.load() - last_logged_lookups_
              << "; lifetime hits=" << current[0] << " misses=" << current[1]
              << " admitted=" << current[2] << " rejected=" << current[3]
              << " invalidated=" << current[4]
              << "; fused admission window attempts="
              << fused[0] - last_logged_fused_[0]
              << " calls=" << fused[1] - last_logged_fused_[1]
              << " rows=" << fused[2] - last_logged_fused_[2]
              << " fallback_small_batch=" << fused[3] - last_logged_fused_[3]
              << " fallback_set_overflow=" << fused[4] - last_logged_fused_[4]
              << " fallback_generation_overflow="
              << fused[5] - last_logged_fused_[5]
              << " fallback_unsupported=" << fused[6] - last_logged_fused_[6]
              << "; direct output window executions="
              << direct[0] - last_logged_direct_[0]
              << " miss_keys_sorted=" << direct[1] - last_logged_direct_[1]
              << " unsupported=" << direct[2] - last_logged_direct_[2]
              << " capacity_limit=" << direct[3] - last_logged_direct_[3]
              << "; backend generation=" << mutation_->stats()[0]
              << " generation_bypass=" << generation_bypasses_.load()
              << " generation_rejected_rows=" << generation_rejected_.load()
              << " zero_rows_not_admitted=" << zero_rows_not_admitted_.load();
    if (admit_zero_rows_) {
      LOG(INFO) << "KV HBM row cache on " << device_
                << ": lifetime zero_row_admits=" << zero_row_admits_locked()
                << " zero_row_sweeps=" << zero_row_sweeps_.load()
                << " skipped=" << zero_row_sweeps_skipped_.load();
    }
    if (FLAGS_kv_hbm_cache_lookup_phase_timing ||
        FLAGS_kv_hbm_cache_async_fetch_threads > 0 ||
        FLAGS_kv_hbm_cache_hostfn_timing ||
        FLAGS_kv_hbm_cache_async_zero_copy_rows ||
        FLAGS_kv_hbm_cache_direct_mapped_status ||
        FLAGS_kv_hbm_cache_async_fetch_wait_value) {
      log_call_timing_locked();
    }
    last_log_time_ = now;
    last_logged_ = current;
    last_logged_fused_ = fused;
    last_logged_direct_ = direct;
    last_logged_lookups_ = lookups_.load();
  }

  void log_call_timing_locked() {
    std::array<int64_t, kCallTimingFields> timing{};
    for (size_t i = 0; i < timing.size(); ++i) {
      timing[i] = call_timing_[i].load() - last_logged_timing_[i];
      last_logged_timing_[i] += timing[i];
    }
    const auto average = [&](size_t field, size_t count) {
      return timing[count] ? static_cast<double>(timing[field]) / timing[count]
                           : 0.0;
    };
    // The time sums are nanoseconds; their averages are logged in
    // microseconds.
    const auto average_us = [&](size_t field, size_t count) {
      return average(field, count) / 1000.0;
    };
    const auto phases = FLAGS_kv_hbm_cache_lookup_phase_timing
        ? fmt::format(
              " calls={} avg_us probe={:.6g} backend={:.6g} admit={:.6g} "
              "total={:.6g} (lock waits in probe={:.6g} admit={:.6g}) "
              "backend_keys={:.6g} backend_ns_per_key={:.6g}",
              timing[0],
              average_us(1, 0),
              average_us(2, 0),
              average_us(3, 0),
              average_us(4, 0),
              average_us(kProbeLockNs, 0),
              average_us(kAdmitLockNs, 0),
              average(5, 0),
              average(2, 5))
        : std::string();
    const auto async_admit_lock_wait = FLAGS_kv_hbm_cache_lookup_phase_timing
        ? fmt::format(
              " (lock wait {:.6g})",
              average_us(kAsyncAdmitLockNs, kAsyncAdmits))
        : std::string();
    const auto host_waits = FLAGS_kv_hbm_cache_hostfn_timing
        ? fmt::format(
              " hostfn_waits={} avg_us hostfn_queue={:.6g} hostfn_spin={:.6g}",
              timing[kHostWaits],
              average(kHostQueueUs, kHostWaits),
              average(kHostSpinUs, kHostWaits))
        : std::string();
    const auto zero_copy = FLAGS_kv_hbm_cache_async_zero_copy_rows
        ? fmt::format(
              " zero_copy_reads={} zero_copy_fallbacks={} zero_copy_retired={} "
              "zero_copy_oversize={}",
              timing[kZeroCopyReads],
              timing[kZeroCopyFallbacks],
              timing[kZeroCopyRetired],
              timing[kZeroCopyOversize])
        : std::string();
    const auto mapped_status = FLAGS_kv_hbm_cache_direct_mapped_status
        ? fmt::format(
              " mapped_status_lookups={} mapped_status_key_copies={} "
              "mapped_status_fallbacks={}",
              timing[kMappedLookups],
              timing[kMappedKeyCopies],
              timing[kMappedFallbacks])
        : std::string();
    const auto wait_value = FLAGS_kv_hbm_cache_async_fetch_wait_value
        ? fmt::format(
              " wait_value_waits={} wait_value_fallbacks={} "
              "wait_value_retired={}",
              timing[kWaitValueWaits],
              timing[kWaitValueFallbacks],
              timing[kWaitValueRetired])
        : std::string();
    LOG(INFO) << "KV HBM row cache on " << device_ << ": window call timing"
              << phases << "; async fetches=" << timing[kAsyncFetches]
              << " avg_us fetch=" << average_us(kAsyncFetchNs, kAsyncFetches)
              << " admit=" << average_us(kAsyncAdmitNs, kAsyncAdmits)
              << async_admit_lock_wait
              << " keys=" << average(kAsyncFetchKeys, kAsyncFetches)
              << " errors=" << timing[kAsyncFetchErrors]
              << " admit_errors=" << timing[kAsyncAdmitErrors]
              << " timeouts=" << timing[kAsyncTimeouts] << host_waits
              << zero_copy << mapped_status << wait_value;
  }

  // Copying a cache value to the host waits for all prior work on the stream.
  void sync() const {
    tags_.view(-1).narrow(0, 0, 1).to(at::kCPU);
  }

  // A sync after work that already waited for the stream.
  void redundant_sync() const {
    if (!FLAGS_kv_hbm_cache_skip_redundant_syncs) {
      sync();
    }
  }

  const int64_t assoc_;
  const int64_t num_sets_;
  const int64_t row_bytes_;
  const c10::Device device_;
  const std::shared_ptr<KVBackendMutationState> mutation_;
  const bool admit_zero_rows_;
  std::mutex mutex_;
  int64_t tick_ = 0;
  at::Tensor zero_row_admits_;
  int64_t zero_row_admit_calls_ = 0;
  bool admitted_since_zero_row_sweep_ = false;
  std::atomic<int64_t> zero_row_sweeps_{0};
  std::atomic<int64_t> zero_row_sweeps_skipped_{0};
  std::atomic<int64_t> last_zero_row_sweep_max_lock_us_{0};
  at::Tensor tags_;
  at::Tensor lru_;
  at::Tensor rows_;
  at::Tensor admission_epochs_;
  at::Tensor admission_heads_;
  at::Tensor admission_counts_;
  int64_t admission_generation_ = 0;
  std::atomic<int64_t> hits_{0};
  std::atomic<int64_t> misses_{0};
  std::atomic<int64_t> admitted_{0};
  std::atomic<int64_t> rejected_{0};
  std::atomic<int64_t> invalidated_{0};
  std::atomic<int64_t> lookups_{0};
  std::atomic<int64_t> generation_bypasses_{0};
  std::atomic<int64_t> generation_rejected_{0};
  std::atomic<int64_t> zero_rows_not_admitted_{0};
  std::atomic<int64_t> fused_admission_attempts_{0};
  std::atomic<int64_t> fused_admission_calls_{0};
  std::atomic<int64_t> fused_admission_rows_{0};
  std::atomic<int64_t> fallback_small_batch_{0};
  std::atomic<int64_t> fallback_set_overflow_{0};
  std::atomic<int64_t> fallback_generation_overflow_{0};
  std::atomic<int64_t> fallback_unsupported_{0};
  // Direct lookups that may hold a lease at once; lookup_direct sends the
  // lookups past it to the non-direct lookup.
  static constexpr int64_t kDirectMaxInflight = 4;
  std::atomic<int64_t> direct_inflight_{0};
  std::atomic<int64_t> direct_lookup_calls_{0};
  std::atomic<int64_t> direct_sorted_miss_keys_{0};
  std::atomic<int64_t> direct_fallback_unsupported_{0};
  std::atomic<int64_t> direct_fallback_capacity_{0};
  std::atomic<int64_t> sweeps_{0};
  std::atomic<int64_t> swept_keys_{0};
  std::atomic<int64_t> swept_absent_{0};
  std::atomic<int64_t> last_sweep_ms_{0};
  std::atomic<int64_t> dropped_refreshes_{0};
  std::atomic<int64_t> last_sweep_max_lock_us_{0};
  std::chrono::steady_clock::time_point last_log_time_{
      std::chrono::steady_clock::now()};
  std::vector<int64_t> last_logged_ = std::vector<int64_t>(5, 0);
  std::vector<int64_t> last_logged_fused_ = std::vector<int64_t>(7, 0);
  std::vector<int64_t> last_logged_direct_ = std::vector<int64_t>(4, 0);
  int64_t last_logged_lookups_ = 0;
  // Calls, then probe, backend, admit and total nanoseconds, then backend
  // keys, summed over record_call_timing; then the nanoseconds that the
  // lookups and admissions of those calls waited for mutex_, which their probe
  // and admit times include. A direct lookup that falls back past its
  // capacity check counts its wait only in the lookup it falls back to. With
  // --kv_hbm_cache_async_fetch_threads the probe time of a call includes
  // draining its stream. A lookup that reads its misses asynchronously has no
  // backend time or keys, and its admit time is the time to queue the read,
  // the copy and the padding; the read and its admission are counted from
  // kAsyncFetches on, the admission's wait for mutex_ in kAsyncAdmitLockNs.
  // With --kv_hbm_cache_hostfn_timing the host functions in which the reads
  // are waited for are counted from kHostWaits on, in microseconds, as
  // collected, with
  // --kv_hbm_cache_async_zero_copy_rows the zero-copy ring from
  // kZeroCopyReads on, with --kv_hbm_cache_direct_mapped_status the mapped
  // status of direct lookups from kMappedLookups on, and with
  // --kv_hbm_cache_async_fetch_wait_value the wait-value pool from
  // kWaitValueWaits on.
  static constexpr size_t kProbeLockNs = 6;
  static constexpr size_t kAdmitLockNs = 7;
  static constexpr size_t kAsyncFetches = 8;
  static constexpr size_t kAsyncFetchNs = 9;
  static constexpr size_t kAsyncFetchKeys = 10;
  static constexpr size_t kAsyncFetchErrors = 11;
  static constexpr size_t kAsyncTimeouts = 12;
  static constexpr size_t kAsyncAdmits = 13;
  static constexpr size_t kAsyncAdmitNs = 14;
  static constexpr size_t kAsyncAdmitErrors = 15;
  static constexpr size_t kAsyncDone = 16;
  static constexpr size_t kAsyncAdmitLockNs = 17;
  static constexpr size_t kHostWaits = 18;
  static constexpr size_t kHostQueueUs = 19;
  static constexpr size_t kHostSpinUs = 20;
  static constexpr size_t kZeroCopyReads = 21;
  static constexpr size_t kZeroCopyFallbacks = 22;
  static constexpr size_t kZeroCopyRetired = 23;
  static constexpr size_t kZeroCopyOversize = 24;
  static constexpr size_t kMappedLookups = 25;
  static constexpr size_t kMappedKeyCopies = 26;
  static constexpr size_t kMappedFallbacks = 27;
  static constexpr size_t kWaitValueWaits = 28;
  static constexpr size_t kWaitValueFallbacks = 29;
  static constexpr size_t kWaitValueRetired = 30;
  static constexpr size_t kCallTimingFields = 31;
  std::array<std::atomic<int64_t>, kCallTimingFields> call_timing_{};
  std::array<int64_t, kCallTimingFields> last_logged_timing_{};
  // The timeout counter of async_timeouts(), its data once it exists, and the
  // part of it that collect_async_timeouts() moved to call_timing_ and fb303.
  std::mutex async_timeouts_mutex_;
  at::Tensor async_timeouts_;
  std::atomic<int64_t*> async_timeouts_data_{nullptr};
  std::atomic<int64_t> async_timeouts_collected_{0};
  // Unpinned, since a host function may drop the last reference to it.
  const at::Tensor host_wait_totals_ = at::zeros({3}, at::kLong);
  std::mutex host_wait_mutex_;
  std::array<int64_t, 3> host_wait_collected_{};
  // One slot per direct lookup that may hold a lease.
  static constexpr int64_t kZeroCopySlots = kDirectMaxInflight;
  std::mutex zero_copy_mutex_;
  // [slots, slot bytes] CPU and device views of the zero-copy ring, freed with
  // the cache after its destructor synchronized the device.
  at::Tensor zero_copy_host_;
  at::Tensor zero_copy_device_;
  int64_t zero_copy_slot_rows_ = 0;
  std::vector<int64_t> zero_copy_free_;
  // [sequence, hits, misses] before the miss keys in the mapped status buffer,
  // as fbgemm::kv_hbm_cache_lookup_direct_mapped lays it out.
  static constexpr int64_t kMappedStatusHeaderWords =
      kKvHbmCacheMappedStatusHeaderWords;
  // int64 CPU and device views of the mapped status buffer, guarded by mutex_
  // like the sequence of the last lookup through it, and freed with the cache
  // after its destructor synchronized the device. A retired buffer is not used
  // again, nor allocated if it never was.
  at::Tensor mapped_status_host_;
  at::Tensor mapped_status_device_;
  int64_t mapped_status_sequence_ = 0;
  // One flag per direct lookup that may hold a lease.
  static constexpr int64_t kWaitValueFlags = kDirectMaxInflight;
  std::mutex wait_value_mutex_;
  // CPU and device views of the wait-value flags, and the CPU view of the set
  // flag that the pool's first stream waited on, freed with the cache after
  // its destructor synchronized the device.
  std::vector<at::Tensor> wait_value_host_;
  std::vector<at::Tensor> wait_value_device_;
  at::Tensor wait_value_probe_;
  std::vector<int64_t> wait_value_free_;
  // Guarded by zero_copy_mutex_, mutex_ and wait_value_mutex_ respectively,
  // and kept together to share one padded word.
  bool zero_copy_failed_ = false;
  bool mapped_status_retired_ = false;
  bool wait_value_failed_ = false;
  std::once_flag async_admission_stream_once_;
  std::optional<c10::Stream> async_admission_stream_;
};

namespace {

struct HbmCacheEntry {
  std::weak_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>> backend;
  c10::Device device;
  // Owned by the wrappers that use it (owned_hbm_caches_).
  std::weak_ptr<KVHbmRowCache> cache;
  // Bytes of each row the wrappers sharing the cache look up and admit.
  int64_t lookup_row_bytes;
  // Allocated at load for a KV leaf placed on this device: the backend may
  // have no cache on any other device.
  bool exclusive = false;
};

struct BackendMutationEntry {
  std::weak_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>> backend;
  std::shared_ptr<KVBackendMutationState> mutation;
};

std::mutex& hbm_cache_registry_mutex() {
  static std::mutex mutex;
  return mutex;
}

// Leaked so it outlives the wrappers that free caches at exit.
std::vector<HbmCacheEntry>& hbm_cache_registry() {
  static auto* registry = new std::vector<HbmCacheEntry>();
  return *registry;
}

std::shared_ptr<KVBackendMutationState> get_or_create_backend_mutation(
    const std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>>&
        backend) {
  std::scoped_lock lock(hbm_cache_registry_mutex());
  // Leaked like the cache registry: an entry may hold the last reference to a
  // mutation state, whose destructor updates the disabled-backends gauge.
  static auto& registry = *new std::vector<BackendMutationEntry>();
  std::erase_if(registry, [](const BackendMutationEntry& entry) {
    return entry.backend.expired();
  });
  for (const auto& entry : registry) {
    if (entry.backend.lock() == backend) {
      return entry.mutation;
    }
  }
  auto mutation = std::make_shared<KVBackendMutationState>();
  registry.push_back({backend, mutation});
  return mutation;
}

// Only wrappers with planned rows create caches. Writers of a backend without
// planned rows check has_hbm_caches without the registry lock, so every cache
// of a backend such a wrapper writes must exist before its first write: the
// predictor allocates planned caches before loading any row
// (applyPlannedKVHbmCacheRows) and refuses in-place loads that would mix
// planned and unplanned wrappers on one backend
// (checkInplaceKVHbmCacheReusable). See
// TableWithoutPlannedRowsGuardsASharedCachedBackend.
std::shared_ptr<KVHbmRowCache> get_or_create_hbm_cache(
    const std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>>&
        backend,
    const std::shared_ptr<KVBackendMutationState>& mutation,
    const c10::Device& device,
    int64_t rows,
    int64_t row_bytes,
    int64_t lookup_row_bytes,
    bool exclusive = false) {
  std::scoped_lock lock(hbm_cache_registry_mutex());
  auto& registry = hbm_cache_registry();
  std::erase_if(registry, [](const HbmCacheEntry& entry) {
    return entry.backend.expired() || entry.cache.expired();
  });
  // Every entry of the backend is checked: an exclusive allocation may adopt a
  // cache created lazily on its device after others were created elsewhere.
  const bool any_exclusive =
      exclusive ||
      std::ranges::any_of(registry, [&](const HbmCacheEntry& entry) {
        return entry.exclusive && entry.backend.lock() == backend;
      });
  HbmCacheEntry* same_device = nullptr;
  for (auto& entry : registry) {
    if (entry.backend.lock() != backend) {
      continue;
    }
    TORCH_CHECK(
        entry.device == device || !any_exclusive,
        "KV HBM row cache is allocated on ",
        entry.device,
        " for this KV table, but it is used on ",
        device,
        "; the KV leaf must run on one device with one cache");
    if (entry.device == device) {
      same_device = &entry;
    }
  }
  auto cache = same_device != nullptr ? same_device->cache.lock() : nullptr;
  if (cache != nullptr) {
    TORCH_CHECK(cache->row_bytes() == row_bytes);
    // Rows admitted through a narrower wrapper end in zeros where a wider one
    // expects backend bytes.
    TORCH_CHECK(
        same_device->lookup_row_bytes == lookup_row_bytes,
        "KV HBM row cache is shared by wrappers that look up ",
        same_device->lookup_row_bytes,
        " and ",
        lookup_row_bytes,
        " bytes per row");
    same_device->exclusive = same_device->exclusive || exclusive;
    return cache;
  }
  cache = std::make_shared<KVHbmRowCache>(
      rows, kHbmCacheAssoc, row_bytes, device, mutation);
  registry.push_back({backend, device, cache, lookup_row_bytes, exclusive});
  mutation->mark_has_hbm_caches();
  return cache;
}

std::vector<std::shared_ptr<KVHbmRowCache>> hbm_caches_for_backend(
    const kv_mem::KVInferenceEmbeddingInterface<uint8_t>* backend) {
  std::scoped_lock lock(hbm_cache_registry_mutex());
  std::vector<std::shared_ptr<KVHbmRowCache>> caches;
  for (const auto& entry : hbm_cache_registry()) {
    if (entry.backend.lock().get() != backend) {
      continue;
    }
    if (auto cache = entry.cache.lock()) {
      caches.push_back(std::move(cache));
    }
  }
  return caches;
}

// Bytes per row that the wrappers sharing backend's cache on device look up.
std::optional<int64_t> hbm_cache_lookup_row_bytes(
    const kv_mem::KVInferenceEmbeddingInterface<uint8_t>* backend,
    const c10::Device& device) {
  std::scoped_lock lock(hbm_cache_registry_mutex());
  for (const auto& entry : hbm_cache_registry()) {
    if (entry.backend.lock().get() == backend && entry.device == device &&
        !entry.cache.expired()) {
      return entry.lookup_row_bytes;
    }
  }
  return std::nullopt;
}

void invalidate_hbm_caches(
    const kv_mem::KVInferenceEmbeddingInterface<uint8_t>* backend,
    const at::Tensor* indices) {
  for (const auto& cache : hbm_caches_for_backend(backend)) {
    if (indices) {
      cache->invalidate(*indices);
    } else {
      cache->clear();
    }
  }
}

// Fill-only writes give ids their first rows without a write guard, but caches
// that admit zero rows may hold those ids' zero rows. Advancing first rejects
// admissions of rows read before the write; an admission that already passed
// that check finished under the cache lock, which the invalidation takes after.
void invalidate_filled_ids(
    const kv_mem::KVInferenceEmbeddingInterface<uint8_t>* backend,
    KVBackendMutationState& mutation,
    const at::Tensor& keys) {
  if (!hbm_caches_admit_zero_rows().load(std::memory_order_acquire)) {
    return;
  }
  const auto caches = hbm_caches_for_backend(backend);
  if (std::ranges::none_of(caches, [](const auto& cache) {
        return cache->admits_zero_rows();
      })) {
    return;
  }
  mutation.advance();
  try {
    for (const auto& cache : caches) {
      cache->invalidate(keys);
    }
  } catch (const std::exception& e) {
    LOG(ERROR) << "KV HBM cache invalidation after a fill failed, disabling "
               << "the caches: " << e.what();
    mutation.disable();
  }
}

// Caches that admit zero rows invalidate them when a publish may have given
// their ids rows.
void invalidate_zero_rows(
    const kv_mem::KVInferenceEmbeddingInterface<uint8_t>* backend) {
  if (!hbm_caches_admit_zero_rows().load(std::memory_order_acquire)) {
    return;
  }
  for (const auto& cache : hbm_caches_for_backend(backend)) {
    if (cache->admits_zero_rows()) {
      cache->invalidate_zero_rows();
    }
  }
}

class HbmCacheMutation {
 public:
  HbmCacheMutation(
      kv_mem::KVInferenceEmbeddingInterface<uint8_t>* backend,
      KVBackendMutationState* mutation)
      : backend_{backend}, mutation_{mutation} {
    mutation_->begin();
  }

  ~HbmCacheMutation() {
    if (!finished_) {
      try {
        invalidate_hbm_caches(backend_, nullptr);
      } catch (const std::exception& e) {
        LOG(ERROR) << "KV HBM cache invalidation after a failed write failed, "
                   << "disabling the caches: " << e.what();
        mutation_->disable();
      } catch (...) {
        LOG(ERROR) << "KV HBM cache invalidation after a failed write failed, "
                   << "disabling the caches";
        mutation_->disable();
      }
      mutation_->end();
    }
  }

  // The write succeeded, so a failed invalidation does not fail it: the
  // destructor then clears every cache, or disables them.
  void finish(const at::Tensor& indices) {
    try {
      invalidate_hbm_caches(backend_, &indices);
    } catch (const std::exception& e) {
      LOG(ERROR) << "KV HBM cache invalidation after a write failed, clearing "
                 << "the caches: " << e.what();
      return;
    } catch (...) {
      LOG(ERROR) << "KV HBM cache invalidation after a write failed, clearing "
                 << "the caches";
      return;
    }
    mutation_->end();
    finished_ = true;
  }

  HbmCacheMutation(const HbmCacheMutation&) = delete;
  HbmCacheMutation& operator=(const HbmCacheMutation&) = delete;

 private:
  kv_mem::KVInferenceEmbeddingInterface<uint8_t>* const backend_;
  KVBackendMutationState* const mutation_;
  bool finished_ = false;
};

// Snapshots can begin or end during a write, and a failed write may have
// staged some of its rows, so this runs whether or not the write returned. If
// the keys cannot be recorded, a served snapshot's end could miss them, so the
// caches are disabled.
void record_staged_writes_after_write(
    KVBackendMutationState& mutation,
    const at::Tensor& keys,
    std::optional<int64_t> first_record) {
  try {
    mutation.record_staged_writes_after_write(keys, first_record);
  } catch (const std::exception& e) {
    LOG(ERROR) << "Cannot record KV delta keys staged under a served snapshot, "
               << "disabling the HBM caches: " << e.what();
    mutation.disable();
  } catch (...) {
    LOG(ERROR) << "Cannot record KV delta keys staged under a served snapshot, "
               << "disabling the HBM caches";
    mutation.disable();
  }
}

// Times out the wait-value flags of asynchronous reads
// (--kv_hbm_cache_async_fetch_wait_value): at its deadline, a flag still
// unset is set to kKvHbmCacheHostFlagTimedOut, which releases the stream
// waiting on it with zero rows for the misses, and counted in its cache's
// timeouts, as the host function does at its timeout. Unlike the host
// function, which runs only once its stream reaches it and checks the flag
// first, the deadline counts from when the lookup queued its read and fires
// even if the stream has not reached its wait yet: a read that ends after the
// deadline but before its stream reaches the wait counts as a timeout, serves
// zero rows for its misses and admits nothing, where the host function would
// find the read done and serve and admit its rows. That takes a stream that
// reaches its wait more than the timeout after the lookup.
class WaitValueDeadlines {
 public:
  // The deadline of one flag, unique among the pending ones.
  using Key = std::pair<std::chrono::steady_clock::time_point, uint64_t>;

  WaitValueDeadlines()
      : thread_{folly::NamedThreadFactory("KVHbmWaitValue").newThread([this] {
          run();
        })} {}

  // Times out `flag` timeout_ms from now, and adds 1 to `timeouts` then,
  // unless cancel() comes first.
  Key add(int32_t* flag, int64_t timeout_ms, int64_t* timeouts) {
    std::scoped_lock lock(mutex_);
    const Key key{
        std::chrono::steady_clock::now() +
            std::chrono::milliseconds(timeout_ms),
        next_id_++};
    const bool earliest = pending_.empty() || key < pending_.begin()->first;
    pending_.emplace(key, Pending{flag, timeout_ms, timeouts});
    if (earliest) {
      wake_.notify_one();
    }
    return key;
  }

  // Once this returns, the thread no longer touches the key's flag.
  void cancel(const Key& key) noexcept {
    std::scoped_lock lock(mutex_);
    pending_.erase(key);
  }

  // Deadlines neither cancelled nor past.
  int64_t pending() {
    std::scoped_lock lock(mutex_);
    return static_cast<int64_t>(pending_.size());
  }

 private:
  struct Pending {
    int32_t* flag;
    int64_t timeout_ms;
    int64_t* timeouts;
  };

  [[noreturn]] void run() noexcept {
    std::unique_lock lock(mutex_);
    while (true) {
      if (pending_.empty()) {
        wake_.wait(lock);
        continue;
      }
      const auto next = pending_.begin();
      // A copy: cancel() may erase the entry while the thread waits.
      const auto deadline = next->first.first;
      if (std::chrono::steady_clock::now() < deadline) {
        wake_.wait_until(lock, deadline);
        continue;
      }
      const auto [flag, timeout_ms, timeouts] = next->second;
      pending_.erase(next);
      // Under the lock, so the flag cannot be cancelled and reused meanwhile.
      auto unset = kKvHbmCacheHostFlagUnset;
      if (folly::atomic_ref<int32_t>(*flag).compare_exchange_strong(
              unset, kKvHbmCacheHostFlagTimedOut, std::memory_order_acq_rel)) {
        folly::atomic_ref<int64_t>(*timeouts).fetch_add(
            1, std::memory_order_relaxed);
        lock.unlock();
        LOG_EVERY_MS(ERROR, 10000)
            << "KV HBM wait-value flag still unset " << timeout_ms
            << " ms after its read was queued; its stream runs on";
        lock.lock();
      }
    }
  }

  std::mutex mutex_;
  std::condition_variable wake_;
  std::map<Key, Pending> pending_;
  uint64_t next_id_ = 0;
  // Last, so that it starts after the members it uses.
  std::thread thread_;
};

// The process-wide deadline thread, started at the first call; nullptr, logged
// once, when it cannot start. Never destroyed, so it outlives every cache.
WaitValueDeadlines* wait_value_deadlines() noexcept {
  static WaitValueDeadlines* const deadlines = []() -> WaitValueDeadlines* {
    try {
      return new WaitValueDeadlines();
    } catch (const std::exception& e) {
      LOG(ERROR) << "Cannot start the KV HBM wait-value deadline thread, so "
                 << "streams wait for asynchronous reads in host functions: "
                 << e.what();
      return nullptr;
    }
  }();
  return deadlines;
}

// The misses of a direct lookup. The read pool reads them into `staging`,
// publishes them into `rows` (read_async_misses) and sets `ready`, which the
// lookup's stream waits for before it copies `rows`, or reads them in place,
// and pads them into the lookup's rows; the admission pool then admits the
// padded rows.
struct AsyncMissFetch {
  std::shared_ptr<KVHbmRowCache> cache;
  std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>> backend;
  // Declared after the cache, which its lease refers to.
  KVHbmRowCache::DirectLookup lookup;
  bool fused_admission;
  // Pageable [misses, lookup row bytes] that only the read writes.
  at::Tensor staging;
  // Pinned [misses, lookup row bytes] that the stream copies: zeros, or every
  // row of the read once it published them.
  at::Tensor rows;
  at::Tensor ready;
  at::Tensor padded_rows;
  // With --kv_hbm_cache_async_zero_copy_rows, the slot of the cache's zero-copy
  // ring that `rows` is in, and the same rows as the padding reads them.
  std::optional<int64_t> zero_copy_slot;
  at::Tensor device_rows;
  // With --kv_hbm_cache_async_fetch_wait_value, the flag of the cache's
  // wait-value pool that `ready` is, the same flag as the stream waits on it,
  // and the deadline that times it out.
  std::optional<int64_t> wait_value_slot;
  at::Tensor wait_value_flag;
  std::optional<WaitValueDeadlines::Key> deadline;
  // Recorded on the lookup's stream after the padding.
  c10::Event padded;
  // Whether the read left rows to admit, and whether the lookup's thread
  // queued their padding; each is set before its side finishes.
  bool read_ok = false;
  bool padded_ok = false;
  // Whether the lookup's stream may read the zero-copy slot: set once the
  // padding is queued, before its event is.
  bool slot_queued = false;
  // Whether the lookup's stream may wait on the wait-value flag: set before
  // the wait is queued.
  bool wait_queued = false;
  // Whether the padding is done, once padding_done() waited for it.
  std::optional<bool> padded_synced;
  // Owns the fetch until the read and the lookup's thread have both finished
  // with it (finish_async_fetch), and until its admission.
  std::shared_ptr<AsyncMissFetch> self;
  // The next fetch whose admission a read thread could not queue
  // (orphaned_async_fetches).
  AsyncMissFetch* next_orphan = nullptr;
  alignas(folly::atomic_ref<int>::required_alignment) int unfinished = 2;
};

// Reads the misses as get_embeddings_cpu does into `staging`, then publishes
// them into `rows`: only after moving the flag from unset to publishing, which
// a wait that gave up on the read can no longer do, and only if the read
// succeeded. So the stream copies either every row of the read or the zeros
// that `rows` started as, and nothing writes them once it may copy them. Never
// waits for a device and never throws.
void read_async_misses(AsyncMissFetch& fetch) noexcept {
  const auto start = std::chrono::steady_clock::now();
  const auto misses = fetch.staging.size(0);
  bool failed = false;
  try {
    const auto count = at::tensor({misses}, at::ScalarType::Long);
    folly::coro::blockingWait(fetch.backend->get_kv_db_async(
        fetch.lookup.miss_keys_cpu, fetch.staging, count));
  } catch (...) {
    failed = true;
    LOG_EVERY_MS(ERROR, 10000)
        << "KV HBM row cache on " << fetch.cache->device()
        << ": asynchronous read of " << misses
        << " misses failed, serving zero rows for them: "
        << folly::exceptionStr(std::current_exception());
  }
  folly::atomic_ref<int32_t> ready(*fetch.ready.data_ptr<int32_t>());
  bool published = false;
  if (fetch.deadline.has_value()) {
    // A stream waiting on a wait-value flag runs on at any value of at least
    // 1, so the flag has no publishing state. Once its deadline is cancelled,
    // only a failed lookup still sets it, so an unset flag means the stream
    // still waits for the rows.
    wait_value_deadlines()->cancel(*fetch.deadline);
    published =
        ready.load(std::memory_order_acquire) == kKvHbmCacheHostFlagUnset;
  } else {
    auto unset = kKvHbmCacheHostFlagUnset;
    // Fails if the stream stopped waiting, or if the lookup failed and
    // released it.
    published = ready.compare_exchange_strong(
        unset, kKvHbmCacheHostFlagPublishing, std::memory_order_acq_rel);
  }
  if (published) {
    if (!failed) {
      std::memcpy(
          fetch.rows.data_ptr(),
          fetch.staging.const_data_ptr(),
          fetch.staging.nbytes());
    }
    ready.store(kKvHbmCacheHostFlagSet, std::memory_order_release);
  }
  fetch.cache->record_async_fetch(nanos_since(start), misses, failed);
  fetch.read_ok = published && !failed;
}

// Zeroed rows that the read publishes into, and that a stream which gave up on
// the read serves as they are. With --kv_hbm_cache_async_zero_copy_rows they
// are a slot of the cache's zero-copy ring, which the padding reads in place;
// otherwise, without a slot for them, or if taking one failed, pinned memory
// that the stream copies to the device.
void stage_async_miss_rows(AsyncMissFetch& fetch, int64_t row_bytes) {
  const auto misses = fetch.lookup.miss_keys.numel();
  std::optional<KVHbmRowCache::ZeroCopyRows> staged;
  if (FLAGS_kv_hbm_cache_async_zero_copy_rows) {
    try {
      staged = fetch.cache->acquire_zero_copy_rows(misses, row_bytes);
    } catch (const std::exception& e) {
      LOG_EVERY_MS(ERROR, 10000)
          << "KV HBM row cache on " << fetch.cache->device()
          << ": cannot take a zero-copy slot for an asynchronous miss read, "
          << "so its rows are copied to the device: " << e.what();
    }
  }
  if (staged.has_value()) {
    fetch.zero_copy_slot = staged->slot;
    fetch.rows = std::move(staged->host);
    fetch.device_rows = std::move(staged->device);
    // No in-place op: the ring may come from another inference mode.
    std::memset(fetch.rows.data_ptr(), 0, fetch.rows.nbytes());
    return;
  }
  fetch.rows = at::zeros(
      {misses, row_bytes},
      at::TensorOptions().dtype(at::kByte).pinned_memory(true));
}

// Whether the padding of the fetch's rows is done: false if the lookup's
// thread did not queue it; otherwise waits for its event, once per fetch, and
// keeps the result, logging a failed wait. Never throws.
bool padding_done(AsyncMissFetch& fetch) noexcept {
  if (!fetch.padded_ok) {
    return false;
  }
  if (!fetch.padded_synced.has_value()) {
    try {
      fetch.padded.synchronize();
      fetch.padded_synced = true;
    } catch (...) {
      fetch.padded_synced = false;
      LOG_EVERY_MS(ERROR, 10000)
          << "KV HBM row cache on " << fetch.cache->device()
          << ": cannot wait for the padding of an asynchronous miss read, so "
          << "its rows are not admitted and its zero-copy slot and wait-value "
          << "flag, if any, are retired: "
          << folly::exceptionStr(std::current_exception());
    }
  }
  return *fetch.padded_synced;
}

// Returns the fetch's zero-copy slot, which its read no longer writes, to the
// ring once the padding that reads it is done; retires it if the padding was
// queued but is not known to be done. Never throws.
void release_zero_copy_slot(AsyncMissFetch& fetch) noexcept {
  if (!fetch.zero_copy_slot.has_value()) {
    return;
  }
  fetch.cache->release_zero_copy_rows(
      *fetch.zero_copy_slot, padding_done(fetch) || !fetch.slot_queued);
}

// Returns the fetch's wait-value flag, which its read set and whose deadline
// it cancelled, to the pool once the lookup's stream is past its wait on it,
// as the padding queued after the wait is done; retires it if the wait may
// have been queued but the padding is not known to be done. Never throws.
void release_wait_value_slot(AsyncMissFetch& fetch) noexcept {
  if (!fetch.wait_value_slot.has_value()) {
    return;
  }
  fetch.cache->release_wait_value_flag(
      *fetch.wait_value_slot, padding_done(fetch) || !fetch.wait_queued);
}

// Admits the read rows once the lookup's stream has padded them, through the
// admission of the sorted lookup, on the cache's admission stream. Never
// throws.
void admit_async_misses(AsyncMissFetch& fetch) noexcept {
  std::optional<int64_t> admit_ns;
  bool failed = false;
  if (fetch.read_ok && fetch.padded_ok) {
    const auto start = std::chrono::steady_clock::now();
    failed = !padding_done(fetch);
    if (!failed) {
      try {
        const c10::StreamGuard stream_guard(
            fetch.cache->async_admission_stream());
        // The rows and keys came from the lookup's stream and go back to it
        // when freed; admit() syncs the admission stream, so nothing there
        // still reads them by then.
        fetch.cache->admit(
            fetch.lookup.miss_keys,
            fetch.padded_rows,
            fetch.fused_admission,
            fetch.lookup.generation,
            /*asynchronous=*/true);
      } catch (...) {
        failed = true;
        LOG_EVERY_MS(ERROR, 10000)
            << "KV HBM row cache on " << fetch.cache->device() << ": admitting "
            << fetch.lookup.miss_keys.numel()
            << " asynchronously read rows failed: "
            << folly::exceptionStr(std::current_exception());
      }
    }
    admit_ns = nanos_since(start);
  }
  release_zero_copy_slot(fetch);
  release_wait_value_slot(fetch);
  fetch.cache->record_async_fetch_done(admit_ns, failed);
}

// Fetches whose admission a read thread could not queue, linked through
// next_orphan, each still owning itself, until a lookup's thread takes them
// (adopt_orphaned_fetches). Pushing allocates nothing.
std::atomic<AsyncMissFetch*>& orphaned_async_fetches() {
  static std::atomic<AsyncMissFetch*> head{nullptr};
  return head;
}

// Queues the fetch's admission on the admission pool, whose threads may wait
// for a device and so free the fetch. False if the pool rejects it, which only
// a failure to allocate the task makes it do. Never throws.
bool queue_async_admission(AsyncMissFetch& fetch) noexcept {
  try {
    reject_async_task_for_testing(hbm_cache_async_admission_rejections());
    async_admission_pool().add([&fetch] {
      const auto owned = std::move(fetch.self);
      admit_async_misses(*owned);
    });
    return true;
  } catch (...) {
    LOG_EVERY_MS(ERROR, 10000)
        << "Cannot queue the admission of " << fetch.lookup.miss_keys.numel()
        << " asynchronously read KV rows: "
        << folly::exceptionStr(std::current_exception());
    return false;
  }
}

// The read and the lookup's thread each call this once they are done with the
// fetch, and do not touch it afterwards. The last of them hands it to the
// admission pool. If the pool rejects it, a lookup's thread admits it itself,
// while a read thread, which must never wait for a device, as freeing the
// fetch can, leaves it to the next lookup (adopt_orphaned_fetches).
void finish_async_fetch(
    AsyncMissFetch& fetch,
    bool may_wait_for_device) noexcept {
  if (folly::atomic_ref<int>(fetch.unfinished)
          .fetch_sub(1, std::memory_order_acq_rel) != 1) {
    return;
  }
  if (queue_async_admission(fetch)) {
    return;
  }
  if (may_wait_for_device) {
    const auto owned = std::move(fetch.self);
    admit_async_misses(*owned);
    return;
  }
  auto& orphans = orphaned_async_fetches();
  fetch.next_orphan = orphans.load(std::memory_order_relaxed);
  while (!orphans.compare_exchange_weak(
      fetch.next_orphan,
      &fetch,
      std::memory_order_release,
      std::memory_order_relaxed)) {
  }
}

// Admits the fetches that read threads could not hand to the admission pool:
// queues them there again, or else admits them on this lookup's thread, which
// may wait for a device. Every CUDA lookup calls it, with the pools on or off,
// so orphans, which keep their lookups' places among the direct lookups a cache
// runs at once, cannot keep every direct lookup from reaching it. Without
// orphans it is one relaxed load. Never throws.
void adopt_orphaned_fetches() noexcept {
  auto& orphans = orphaned_async_fetches();
  if (orphans.load(std::memory_order_relaxed) == nullptr) {
    return;
  }
  auto* fetch = orphans.exchange(nullptr, std::memory_order_acquire);
  while (fetch != nullptr) {
    // Read first: once queued, the fetch may be freed at any time.
    auto* const next = fetch->next_orphan;
    if (!queue_async_admission(*fetch)) {
      const auto owned = std::move(fetch->self);
      admit_async_misses(*owned);
    }
    fetch = next;
  }
}

// Gives the fetch an unset flag of its cache's wait-value pool, as `ready`,
// and a deadline that times the flag out, so that its stream waits on the flag
// instead of in a host function. Returns false, leaving the fetch to the host
// function, when the cache has no flag for it or there is no deadline thread,
// which starts only once a cache has a flag to time out. Called before the
// read is queued, so the read cancels the deadline after it was added. Never
// throws.
bool arm_wait_value(AsyncMissFetch& fetch) noexcept {
  std::optional<KVHbmRowCache::WaitValueFlag> flag;
  try {
    flag = fetch.cache->acquire_wait_value_flag();
    if (!flag.has_value()) {
      return false;
    }
    auto* const deadlines = wait_value_deadlines();
    if (deadlines == nullptr) {
      fetch.cache->release_wait_value_flag(flag->slot, /*reusable=*/true);
      return false;
    }
    fetch.deadline = deadlines->add(
        flag->host.data_ptr<int32_t>(),
        std::max<int64_t>(FLAGS_kv_hbm_cache_async_fetch_timeout_ms, 1),
        fetch.cache->async_timeouts().data_ptr<int64_t>());
  } catch (...) {
    if (flag.has_value()) {
      fetch.cache->release_wait_value_flag(flag->slot, /*reusable=*/true);
    }
    return false;
  }
  fetch.wait_value_slot = flag->slot;
  fetch.ready = std::move(flag->host);
  fetch.wait_value_flag = std::move(flag->device);
  return true;
}

// Lets a direct lookup return before its misses are read: the read pool reads
// them while the lookup's stream waits in a host function, or on a flag with
// --kv_hbm_cache_async_fetch_wait_value, the stream then copies the rows,
// or reads them in place, and pads them into the lookup's rows, and the
// admission pool admits them afterwards.
void queue_async_miss_fetch(
    std::shared_ptr<KVHbmRowCache> cache,
    std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>> backend,
    const KVHbmRowCache::DirectLookup& lookup,
    int64_t lookup_row_bytes,
    bool fused_admission) {
  const auto device = lookup.rows.device();
  using Signature = void(
      const at::Tensor&,
      const at::Tensor&,
      int64_t,
      const std::optional<at::Tensor>&,
      const std::optional<at::Tensor>&);
  static const auto wait =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("fbgemm::kv_hbm_cache_wait_host_flag", "")
          .typed<Signature>();
  const auto timeouts = cache->async_timeouts();
  const auto misses = lookup.miss_keys.numel();
  auto fetch = std::make_shared<AsyncMissFetch>(AsyncMissFetch{
      .cache = std::move(cache),
      .backend = std::move(backend),
      .lookup = lookup,
      .fused_admission = fused_admission,
      // Zeroed as in get_embeddings_cpu: the backend skips negative keys.
      .staging = at::zeros({misses, lookup_row_bytes}, at::kByte),
      .ready = at::zeros({1}, at::kInt),
      .padded = c10::Event(device.type())});
  stage_async_miss_rows(*fetch, lookup_row_bytes);
  if (FLAGS_kv_hbm_cache_async_fetch_wait_value) {
    fetch->cache->record_wait_value(arm_wait_value(*fetch));
  }
  fetch->self = fetch;
  // The read is queued before the stream waits for it, so whatever below waits
  // for the device (an allocation that frees cached memory, a blocking launch,
  // a first kernel load) waits for the read rather than for this thread. The
  // admission pool is created first, so the read can fail to hand the fetch
  // over only if allocating the task fails.
  try {
    async_admission_pool();
    reject_async_task_for_testing(hbm_cache_async_read_rejections());
    async_read_pool().add([pending = fetch.get()] {
      read_async_misses(*pending);
      finish_async_fetch(*pending, /*may_wait_for_device=*/false);
    });
  } catch (...) {
    read_async_misses(*fetch);
    finish_async_fetch(*fetch, /*may_wait_for_device=*/true);
  }
  try {
    if (fetch->wait_value_slot.has_value()) {
      // Before wait_queued, so that failing to find the op leaves the flag
      // reusable.
      const auto& wait_value = kv_hbm_cache_wait_value_op();
      fetch->wait_queued = true;
      wait_value.call(fetch->wait_value_flag);
    } else {
      wait.call(
          fetch->ready,
          lookup.rows,
          std::max<int64_t>(FLAGS_kv_hbm_cache_async_fetch_timeout_ms, 1),
          timeouts,
          FLAGS_kv_hbm_cache_hostfn_timing
              ? std::make_optional(fetch->cache->host_wait_totals())
              : std::nullopt);
    }
    if (const auto& hook = hbm_cache_async_fetch_hook()) {
      hook();
    }
    const auto input_rows = fetch->zero_copy_slot.has_value()
        ? fetch->device_rows
        : fetch->rows.to(device, /*non_blocking=*/true);
    fetch->padded_rows = KVHbmRowCache::pad_direct_output(lookup, input_rows);
    fetch->slot_queued = fetch->zero_copy_slot.has_value();
    fetch->padded.record(
        c10::impl::VirtualGuardImpl(device.type()).getStream(device));
    fetch->padded_ok = true;
  } catch (...) {
    // The lookup fails, so its stream need not wait for the read; a read
    // publishing its rows sets the flag itself.
    auto unset = kKvHbmCacheHostFlagUnset;
    folly::atomic_ref<int32_t>(*fetch->ready.data_ptr<int32_t>())
        .compare_exchange_strong(
            unset, kKvHbmCacheHostFlagSet, std::memory_order_acq_rel);
    finish_async_fetch(*fetch, /*may_wait_for_device=*/true);
    throw;
  }
  finish_async_fetch(*fetch, /*may_wait_for_device=*/true);
}

} // namespace

KVBackendSnapshotGuard::KVBackendSnapshotGuard(
    std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>> backend,
    std::shared_ptr<KVBackendMutationState> mutation,
    bool served)
    : backend_{std::move(backend)},
      mutation_{std::move(mutation)},
      served_{served},
      begin_generation_{mutation_->begin_snapshot(served_)} {
  if (!served_ || !FLAGS_kv_hbm_cache_invalidate_dropped_keys_only) {
    return;
  }
  // Past the slots of the largest cache, checking every cached key is cheaper
  // than invalidating the dropped ones.
  int64_t slots = 0;
  for (const auto& cache : hbm_caches_for_backend(backend_.get())) {
    slots = std::max(slots, cache->rows().size(0));
  }
  if (slots > 0) {
    dropped_keys_token_ = backend_->request_dropped_keys(slots);
  }
}

KVBackendSnapshotGuard::~KVBackendSnapshotGuard() {
  if (served_ && completed_) {
    end_served();
    return;
  }
  const auto invalidate = [this] {
    try {
      invalidate_hbm_caches(backend_.get(), nullptr);
    } catch (const std::exception& e) {
      LOG(ERROR) << "KV HBM cache invalidation after a snapshot failed, "
                 << "disabling the caches: " << e.what();
      mutation_->disable();
    } catch (...) {
      LOG(ERROR) << "KV HBM cache invalidation after a snapshot failed, "
                 << "disabling the caches";
      mutation_->disable();
    }
  };
  // A failed snapshot bypasses the caches and rejects admissions of earlier
  // reads once it ends, so clearing them afterwards also drops rows that a
  // served snapshot's lookups admitted until then.
  if (!completed_) {
    mutation_->end_snapshot(begin_generation_, completed_, served_);
    invalidate();
  } else {
    invalidate();
    mutation_->end_snapshot(begin_generation_, completed_, served_);
  }
  mutation_->end_publish(served_);
}

// Ending the snapshot first rejects admissions of rows read before it
// published. Other cached rows stay valid, except those of keys written by
// deltas while it staged, and since values never change per id, except that
// cached keys may have been dropped.
void KVBackendSnapshotGuard::end_served() {
  mutation_->end_snapshot(begin_generation_, /*completed=*/true, served_);
  try {
    const auto staged_writes = mutation_->take_staged_writes();
    const auto caches = hbm_caches_for_backend(backend_.get());
    // Only keys this guard's snapshot dropped can be absent from the backend.
    std::optional<at::Tensor> dropped;
    if (!rolled_back_ && dropped_keys_token_ && !caches.empty()) {
      dropped =
          backend_->take_published_snapshot_dropped_keys(*dropped_keys_token_);
    }
    for (const auto& cache : caches) {
      if (staged_writes) {
        cache->invalidate(*staged_writes);
      }
      if (!rolled_back_) {
        if (dropped) {
          cache->invalidate_dropped(*dropped);
        } else {
          cache->sweep_absent(*backend_);
        }
      }
    }
    // Unlike the other cached rows, a zero row changes when a snapshot gives
    // its id a row, rolled back or not.
    invalidate_zero_rows(backend_.get());
  } catch (const std::exception& e) {
    LOG(ERROR) << "KV HBM cache refresh after a snapshot failed, disabling "
               << "the caches: " << e.what();
    mutation_->disable();
  } catch (...) {
    LOG(ERROR) << "KV HBM cache refresh after a snapshot failed, disabling "
               << "the caches";
    mutation_->disable();
  }
  mutation_->end_publish(served_);
}

void KVBackendSnapshotGuard::complete() {
  completed_ = true;
}

void KVBackendSnapshotGuard::begin_rollback() {
  mutation_->begin_publish();
}

void KVBackendSnapshotGuard::rolled_back() {
  completed_ = true;
  rolled_back_ = true;
}

DramKVEmbeddingInferenceWrapper::DramKVEmbeddingInferenceWrapper(
    int64_t num_shards,
    double uniform_init_lower,
    double uniform_init_upper,
    bool disable_random_init)
    : num_shards_(num_shards),
      uniform_init_lower_(uniform_init_lower),
      uniform_init_upper_(uniform_init_upper),
      disable_random_init_(disable_random_init) {
  LOG(INFO) << "DramKVEmbeddingInferenceWrapper constructed with "
            << "disable_random_init = " << disable_random_init_
            << ", num_shards = " << num_shards_ << ", this = " << this
            << " (deserialize() may overwrite this if a 3+-entry payload is "
            << "present)";
}

void DramKVEmbeddingInferenceWrapper::init(
    const std::vector<SerializedSepcType>& specs,
    const int64_t row_alignment,
    const int64_t scale_bias_size_in_bytes,
    const std::optional<at::Tensor>& hash_size_cumsum) {
  init_impl(
      specs,
      row_alignment,
      row_alignment,
      scale_bias_size_in_bytes,
      hash_size_cumsum,
      InitMode::Legacy);
}

void DramKVEmbeddingInferenceWrapper::init_with_row_alignments(
    const std::vector<SerializedSepcType>& specs,
    const int64_t logical_row_alignment,
    const int64_t storage_row_alignment,
    const int64_t scale_bias_size_in_bytes,
    const std::optional<at::Tensor>& hash_size_cumsum) {
  init_impl(
      specs,
      logical_row_alignment,
      storage_row_alignment,
      scale_bias_size_in_bytes,
      hash_size_cumsum,
      InitMode::SeparateAlignments);
}

void DramKVEmbeddingInferenceWrapper::init_impl(
    const std::vector<SerializedSepcType>& specs,
    const int64_t logical_row_alignment,
    const int64_t storage_row_alignment,
    const int64_t scale_bias_size_in_bytes,
    const std::optional<at::Tensor>& hash_size_cumsum,
    const InitMode mode) {
  LOG(INFO) << "DramKVEmbeddingInferenceWrapper::init_impl() starts with "
            << "disable_random_init = " << disable_random_init_
            << ", backend already set = " << (kv_backend_ != nullptr)
            << ", this = " << this;
  TORCH_CHECK(!specs.empty(), "Dram KV embedding specs must not be empty");
  TORCH_CHECK(
      logical_row_alignment > 0,
      "Dram KV logical row alignment must be positive");
  TORCH_CHECK(
      storage_row_alignment > 0,
      "Dram KV storage row alignment must be positive");
  const auto [storage_max_row_bytes, lookup_max_row_bytes] =
      mode == InitMode::Legacy
      ? legacy_row_sizes(specs, storage_row_alignment, scale_bias_size_in_bytes)
      : separate_row_sizes(
            specs,
            logical_row_alignment,
            storage_row_alignment,
            scale_bias_size_in_bytes);
  LOG(INFO) << "Initialize dram_kv with logical_row_alignment: "
            << logical_row_alignment
            << ", storage_row_alignment: " << storage_row_alignment
            << ", scale_bias_size_in_bytes: " << scale_bias_size_in_bytes
            << ", storage_max_row_bytes: " << storage_max_row_bytes
            << ", lookup_max_row_bytes: " << lookup_max_row_bytes;
  if (initialized_) {
    TORCH_CHECK(
        storage_max_row_bytes == storage_max_row_bytes_,
        "Cannot change KV storage row width after backend initialization: "
        "existing width=",
        storage_max_row_bytes_,
        ", requested width=",
        storage_max_row_bytes);
    TORCH_CHECK(
        lookup_max_row_bytes == lookup_max_row_bytes_,
        "Cannot change KV lookup row width after backend initialization: "
        "existing width=",
        lookup_max_row_bytes_,
        ", requested width=",
        lookup_max_row_bytes);
  }
  if (backend_storage_row_bytes_.has_value()) {
    TORCH_CHECK(
        storage_max_row_bytes <= backend_storage_row_bytes_.value(),
        "KV storage row width exceeds backend capacity: backend capacity=",
        backend_storage_row_bytes_.value(),
        ", requested width=",
        storage_max_row_bytes);
  }
  storage_max_row_bytes_ = storage_max_row_bytes;
  lookup_max_row_bytes_ = lookup_max_row_bytes;
  initialized_ = true;
  if (kv_backend_ != nullptr) {
    return;
  }
  kv_backend_ = std::make_shared<kv_mem::DramKVInferenceEmbedding<uint8_t>>(
      storage_max_row_bytes_,
      uniform_init_lower_,
      uniform_init_upper_,
      c10::make_intrusive<kv_mem::FeatureEvictConfig>(
          3 /* EvictTriggerMode.MANUAL */,
          4 /* EvictTriggerStrategy::BY_TIMESTAMP_THRESHOLD */,
          0 /* trigger_step_intervals */,
          0 /* mem_util_threshold_in_GB */,
          std::nullopt /* ttls_in_mins */,
          std::nullopt /* counter_thresholds */,
          std::nullopt /* counter_decay_rates */,
          std::nullopt /* feature_score_counter_decay_rates */,
          std::nullopt /* training_id_eviction_trigger_count */,
          std::nullopt /* training_id_keep_count */,
          std::nullopt /* enable_eviction_for_feature_score_eviction_policy */,
          std::nullopt /* l2_weight_thresholds */,
          std::nullopt /* embedding_dims */,
          std::nullopt /* threshold_calculation_bucket_stride */,
          std::nullopt /* threshold_calculation_bucket_num */,
          0 /* interval for insufficient eviction s*/,
          0 /* interval for sufficient eviction s*/,
          0 /* interval_for_feature_statistics_decay_s_*/),
      num_shards_ /* num_shards */,
      num_shards_ /* num_threads */,
      8 /* row_storage_bitwidth */,
      false /* enable_async_update */,
      std::nullopt /* table_dims */,
      hash_size_cumsum.has_value() ? std::make_optional(hash_size_cumsum->cpu())
                                   : std::nullopt,
      disable_random_init_);
  uses_dram_backend_ = true;
  backend_storage_row_bytes_ = storage_max_row_bytes_;
  backend_mutation_ = get_or_create_backend_mutation(kv_backend_);
}

int64_t DramKVEmbeddingInferenceWrapper::get_max_row_bytes() const {
  return storage_max_row_bytes_;
}

int64_t DramKVEmbeddingInferenceWrapper::get_lookup_row_bytes() const {
  return lookup_max_row_bytes_;
}

std::unique_lock<std::mutex> DramKVEmbeddingInferenceWrapper::lock_if_planned()
    const {
  return planned_hbm_cache_.load(std::memory_order_relaxed)
      ? std::unique_lock<std::mutex>(hbm_cache_mutex_)
      : std::unique_lock<std::mutex>();
}

std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>>
DramKVEmbeddingInferenceWrapper::get_kv_backend() {
  const auto lock = lock_if_planned();
  return kv_backend_;
}

void DramKVEmbeddingInferenceWrapper::set_kv_backend(
    std::shared_ptr<kv_mem::KVInferenceEmbeddingInterface<uint8_t>>
        kv_backend) {
  TORCH_CHECK(kv_backend != nullptr, "KV backend must not be null");
  const auto lock = lock_if_planned();
  if (kv_backend == kv_backend_) {
    kv_backend_->set_disable_random_init(disable_random_init_);
    return;
  }
  const auto backend_storage_row_bytes = kv_backend->get_storage_row_bytes();
  if (initialized_ && backend_storage_row_bytes.has_value()) {
    TORCH_CHECK(
        storage_max_row_bytes_ <= backend_storage_row_bytes.value(),
        "KV storage row width exceeds backend capacity: backend capacity=",
        backend_storage_row_bytes.value(),
        ", requested width=",
        storage_max_row_bytes_);
  }
  kv_backend_ = std::move(kv_backend);
  if (kv_backend_ != nullptr) {
    kv_backend_->set_disable_random_init(disable_random_init_);
  }
  hbm_cache_.reset();
  owned_hbm_caches_.clear();
  backend_mutation_ = get_or_create_backend_mutation(kv_backend_);
  const auto* dram_backend =
      dynamic_cast<kv_mem::DramKVInferenceEmbedding<uint8_t>*>(
          kv_backend_.get());
  uses_dram_backend_ = dram_backend != nullptr;
  backend_storage_row_bytes_ = backend_storage_row_bytes;
}

std::unique_ptr<KVBackendSnapshotGuard>
DramKVEmbeddingInferenceWrapper::begin_snapshot_update() {
  const auto binding = backend_binding(/*owned=*/true);
  const bool served = [this] {
    std::scoped_lock lock(hbm_cache_mutex_);
    return values_immutable_;
  }();
  return std::unique_ptr<KVBackendSnapshotGuard>(new KVBackendSnapshotGuard(
      binding.backend_owner, binding.mutation_owner, served));
}

void DramKVEmbeddingInferenceWrapper::set_values_immutable(bool immutable) {
  std::scoped_lock lock(hbm_cache_mutex_);
  values_immutable_ = immutable;
}

bool DramKVEmbeddingInferenceWrapper::values_immutable() const {
  std::scoped_lock lock(hbm_cache_mutex_);
  return values_immutable_;
}

bool DramKVEmbeddingInferenceWrapper::is_initialized() const {
  const auto lock = lock_if_planned();
  return initialized_ && kv_backend_ != nullptr;
}

void DramKVEmbeddingInferenceWrapper::check_initialized() const {
  const auto lock = lock_if_planned();
  TORCH_CHECK(
      initialized_ && kv_backend_ != nullptr,
      "KV embedding cache must be initialized before use");
}

DramKVEmbeddingInferenceWrapper::BackendBinding
DramKVEmbeddingInferenceWrapper::backend_binding(bool owned) const {
  const auto lock = owned ? std::unique_lock<std::mutex>(hbm_cache_mutex_)
                          : lock_if_planned();
  TORCH_CHECK(
      initialized_ && kv_backend_ && backend_mutation_,
      "KV embedding cache must be initialized before use");
  BackendBinding binding{
      kv_backend_.get(),
      backend_mutation_.get(),
      nullptr,
      nullptr,
      backend_storage_row_bytes_,
      uses_dram_backend_};
  if (lock.owns_lock()) {
    binding.backend_owner = kv_backend_;
    binding.mutation_owner = backend_mutation_;
  }
  return binding;
}

void DramKVEmbeddingInferenceWrapper::set_embeddings(
    const at::Tensor& indices,
    const at::Tensor& weights,
    std::optional<int64_t> inplace_update_ts_opt) {
  set_embeddings_impl(indices, weights, inplace_update_ts_opt, nullptr, 0, 0);
}

void DramKVEmbeddingInferenceWrapper::set_embeddings_with_value_versions(
    const at::Tensor& indices,
    const at::Tensor& weights,
    std::optional<int64_t> inplace_update_ts_opt,
    const at::Tensor& value_versions,
    int64_t watermark,
    int64_t epoch) {
  TORCH_CHECK(
      watermark >= 0 && epoch >= 0, "Invalid KV value version metadata");
  set_embeddings_impl(
      indices,
      weights,
      inplace_update_ts_opt,
      epoch ? &value_versions : nullptr,
      watermark,
      epoch);
}

at::Tensor DramKVEmbeddingInferenceWrapper::stored_rows(
    const at::Tensor& weights,
    int64_t backend_row_bytes) const {
  // Loaders targeting CUDA pad rows to 16 bytes, including those of a KV-ZCH
  // GPU serving shard planned with no HBM cache rows; its all-zero padding is
  // not stored. Other wrappers reject the wider rows as on trunk.
  const bool cuda_padded = kv_gpu_serving_.load(std::memory_order_relaxed) &&
      weights.size(1) > storage_max_row_bytes_ &&
      weights.size(1) == round_up(storage_max_row_bytes_, kCudaRowAlignment);
  TORCH_CHECK(
      !cuda_padded ||
          !weights
               .narrow(
                   1,
                   storage_max_row_bytes_,
                   weights.size(1) - storage_max_row_bytes_)
               .ne(0)
               .any()
               .item<bool>(),
      "Embedding update rows carry non-zero bytes past the KV storage width");
  auto stored = cuda_padded
      ? weights.narrow(1, 0, storage_max_row_bytes_).contiguous()
      : weights;
  TORCH_CHECK(
      stored.size(1) <= storage_max_row_bytes_,
      "Embedding update row is wider than KV storage");
  TORCH_CHECK(
      stored.size(1) <= backend_row_bytes,
      "Embedding update row is wider than backend storage capacity");
  return stored;
}

int64_t DramKVEmbeddingInferenceWrapper::fill_new_embeddings(
    const at::Tensor& indices,
    const at::Tensor& weights) {
  TORCH_CHECK(
      indices.device().is_cpu() && weights.device().is_cpu(),
      "Fill-only KV writes take CPU indices and rows");
  TORCH_CHECK(
      weights.dim() == 2 && weights.size(0) == indices.numel(),
      "Fill-only KV writes need one row per index");
  if (indices.numel() == 0) {
    return 0;
  }
  // Absent ids reach an HBM cache only if it admits zero rows, so only then
  // does the write invalidate them.
  const auto binding = backend_binding();
  const auto backend_row_bytes =
      binding.storage_row_bytes.value_or(storage_max_row_bytes_);
  const auto stored_weights = stored_rows(weights, backend_row_bytes);
  const auto flat_indices = indices.reshape({-1});
  // An all-zero row is an unfilled row, as for an HBM cache that does not admit
  // zero rows: a backend that keeps such a row still counts it absent.
  at::Tensor absent;
  if (const auto present = binding.backend->contains_keys(flat_indices)) {
    absent = present->logical_not();
    const auto stored = present->nonzero().squeeze(1);
    if (stored.numel() > 0) {
      absent.index_copy_(
          0,
          stored,
          get_embeddings_cpu(
              flat_indices.index_select(0, stored),
              /*for_cuda=*/false,
              binding)
              .eq(0)
              .all(1));
    }
  } else {
    TORCH_CHECK(
        binding.backend->missing_rows_are_zero().value_or(disable_random_init_),
        "Fill-only KV writes need a backend that answers contains_keys or "
        "returns zero rows for absent ids");
    absent = get_embeddings_cpu(flat_indices, /*for_cuda=*/false, binding)
                 .eq(0)
                 .all(1);
  }
  auto positions = absent.nonzero().squeeze(1);
  if (positions.numel() > 1) {
    // One row per id: the first of an id repeated in the call.
    const auto [sorted_keys, order] =
        flat_indices.index_select(0, positions)
            .sort(/*stable=*/true, /*dim=*/0, /*descending=*/false);
    auto first = at::ones_like(sorted_keys, at::kBool);
    first.narrow(0, 1, first.numel() - 1)
        .copy_(sorted_keys.narrow(0, 1, sorted_keys.numel() - 1)
                   .ne(sorted_keys.narrow(0, 0, sorted_keys.numel() - 1)));
    positions = positions.index_select(0, order.masked_select(first));
  }
  const auto num_new = positions.numel();
  const auto existing = indices.numel() - num_new;
  fill_existing_rows_ += existing;
  facebook::fb303::fbData->addStatValue(
      "fbgemm.kv_fill.existing_rows", existing, facebook::fb303::SUM);
  if (num_new == 0) {
    return 0;
  }
  const auto keys = flat_indices.index_select(0, positions);
  auto rows = stored_weights.index_select(0, positions);
  if (!binding.uses_dram && rows.size(1) < backend_row_bytes) {
    auto padded = at::zeros({rows.size(0), backend_row_bytes}, rows.options());
    padded.slice(1, 0, rows.size(1)).copy_(rows);
    rows = padded;
  }
  try {
    folly::coro::blockingWait(binding.backend->inference_set_kv_db_async(
        keys, rows, at::tensor({num_new}, at::ScalarType::Long), std::nullopt));
  } catch (...) {
    // Some shards may have been written before the throw.
    invalidate_filled_ids(binding.backend, *binding.mutation, keys);
    throw;
  }
  invalidate_filled_ids(binding.backend, *binding.mutation, keys);
  fill_written_rows_ += num_new;
  facebook::fb303::fbData->addStatValue(
      "fbgemm.kv_fill.written_rows", num_new, facebook::fb303::SUM);
  return num_new;
}

std::vector<int64_t> DramKVEmbeddingInferenceWrapper::get_fill_stats() const {
  return {fill_written_rows_.load(), fill_existing_rows_.load()};
}

int64_t DramKVEmbeddingInferenceWrapper::spool_fill_embeddings(
    const at::Tensor& indices,
    const at::Tensor& weights,
    std::optional<int64_t> inplace_update_ts_opt) {
  TORCH_CHECK(
      indices.device().is_cpu() && weights.device().is_cpu(),
      "Fill-only KV writes take CPU indices and rows");
  TORCH_CHECK(
      weights.dim() == 2 && weights.size(0) == indices.numel(),
      "Fill-only KV writes need one row per index");
  const auto count = indices.numel();
  if (count == 0) {
    return 0;
  }
  const auto binding = backend_binding();
  const auto backend_row_bytes =
      binding.storage_row_bytes.value_or(storage_max_row_bytes_);
  auto rows = stored_rows(weights, backend_row_bytes);
  if (!binding.uses_dram && rows.size(1) < backend_row_bytes) {
    auto padded = at::zeros({rows.size(0), backend_row_bytes}, rows.options());
    padded.slice(1, 0, rows.size(1)).copy_(rows);
    rows = padded;
  }
  std::optional<uint32_t> ts;
  if (inplace_update_ts_opt.has_value()) {
    ts = static_cast<uint32_t>(*inplace_update_ts_opt);
  }
  try {
    folly::coro::blockingWait(binding.backend->inference_set_kv_db_async(
        indices.reshape({-1}),
        rows,
        at::tensor({count}, at::ScalarType::Long),
        ts));
  } catch (...) {
    invalidate_filled_ids(binding.backend, *binding.mutation, indices);
    throw;
  }
  invalidate_filled_ids(binding.backend, *binding.mutation, indices);
  facebook::fb303::fbData->addStatValue(
      "fbgemm.kv_fill.spooled_rows", count, facebook::fb303::SUM);
  return count;
}

void DramKVEmbeddingInferenceWrapper::set_embeddings_impl(
    const at::Tensor& indices,
    const at::Tensor& weights,
    std::optional<int64_t> inplace_update_ts_opt,
    const at::Tensor* value_versions,
    int64_t watermark,
    int64_t epoch) {
  const auto binding = backend_binding();
  TORCH_CHECK(
      weights.dim() == 2, "Embedding updates must be a two-dimensional tensor");
  const auto backend_row_bytes =
      binding.storage_row_bytes.value_or(storage_max_row_bytes_);
  const auto stored_weights = stored_rows(weights, backend_row_bytes);
  const auto count = at::tensor({indices.numel()}, at::ScalarType::Long);
  std::optional<uint32_t> inplacee_update_ts = std::nullopt;
  if (inplace_update_ts_opt.has_value()) {
    inplacee_update_ts =
        static_cast<std::uint32_t>(inplace_update_ts_opt.value());
  }

  auto backend_weights = stored_weights;
  if (!binding.uses_dram && stored_weights.size(1) < backend_row_bytes) {
    // External backends consume physical rows. A shared scratch tensor is
    // unsafe because updates can run concurrently.
    backend_weights = at::zeros(
        {stored_weights.size(0), backend_row_bytes}, weights.options());
    backend_weights.slice(1, 0, stored_weights.size(1)).copy_(stored_weights);
  }

  const auto write = [&] {
    if (value_versions) {
      TORCH_CHECK(
          value_versions->device().is_cpu() &&
              value_versions->scalar_type() == at::kLong &&
              value_versions->is_contiguous() &&
              value_versions->numel() == indices.numel(),
          "KV value versions must be row-aligned contiguous CPU int64 data");
      binding.backend->set_kv_db_sync_with_value_versions(
          indices,
          backend_weights,
          count,
          inplacee_update_ts,
          *value_versions,
          watermark,
          epoch);
    } else {
      folly::coro::blockingWait(binding.backend->inference_set_kv_db_async(
          indices, backend_weights, count, inplacee_update_ts));
    }
  };
  // A table without a planned HBM cache, e.g. every CPU-served KV table,
  // writes as on trunk: no cache bookkeeping and no registry lock. It still
  // guards the caches of a backend it shares with a table that has one, which
  // exist before its first write (see get_or_create_hbm_cache).
  if (!planned_hbm_cache_.load(std::memory_order_relaxed) &&
      !binding.mutation->has_hbm_caches.load(std::memory_order_acquire)) {
    write();
    return;
  }
  if (inplacee_update_ts && binding.mutation->serving_snapshot()) {
    write();
    return;
  }
  if (planned_hbm_cache_.load(std::memory_order_relaxed) &&
      !inplacee_update_ts) {
    const auto present = binding.backend->contains_keys(indices);
    if (present.has_value() && !present->any().item<bool>()) {
      // A key cannot be in a row cache before it has a row, except as a zero
      // row, which invalidate() below drops. Advancing rejects admissions of
      // reads from before the write.
      const auto staged = binding.mutation->record_staged_writes(indices);
      const auto invalidate = [&] {
        binding.mutation->advance();
        try {
          invalidate_hbm_caches(binding.backend, &indices);
        } catch (...) {
          binding.mutation->disable();
        }
      };
      try {
        write();
      } catch (...) {
        record_staged_writes_after_write(*binding.mutation, indices, staged);
        invalidate();
        throw;
      }
      record_staged_writes_after_write(*binding.mutation, indices, staged);
      invalidate();
      return;
    }
  }
  HbmCacheMutation mutation(binding.backend, binding.mutation);
  const auto staged = binding.mutation->record_staged_writes(indices);
  try {
    write();
  } catch (...) {
    record_staged_writes_after_write(*binding.mutation, indices, staged);
    throw;
  }
  record_staged_writes_after_write(*binding.mutation, indices, staged);
  mutation.finish(indices);
}

void DramKVEmbeddingInferenceWrapper::set_value_version_metadata(
    int64_t watermark,
    int64_t epoch) {
  TORCH_CHECK(watermark >= 0 && epoch > 0, "Invalid KV value version metadata");
  value_version_watermark_ = watermark;
  value_version_epoch_ = epoch;
}

int64_t DramKVEmbeddingInferenceWrapper::get_value_version_watermark() const {
  return value_version_watermark_;
}

int64_t DramKVEmbeddingInferenceWrapper::get_value_version_epoch() const {
  return value_version_epoch_.value_or(0);
}

void set_kv_hbm_cache_recover_interval_ms_for_testing(int64_t interval_ms) {
  hbm_cache_recover_interval_ms().store(interval_ms, std::memory_order_relaxed);
}

void set_kv_hbm_cache_serve_during_publish(bool enabled) {
  hbm_cache_serve_during_publish().store(enabled, std::memory_order_relaxed);
}

void set_kv_hbm_cache_sweep_hook_for_testing(std::function<void()> hook) {
  hbm_cache_sweep_hook() = std::move(hook);
}

void set_kv_hbm_cache_async_fetch_hook_for_testing(std::function<void()> hook) {
  hbm_cache_async_fetch_hook() = std::move(hook);
}

void set_kv_hbm_cache_async_pool_rejections_for_testing(
    int read,
    int admission) {
  hbm_cache_async_read_rejections().store(read, std::memory_order_relaxed);
  hbm_cache_async_admission_rejections().store(
      admission, std::memory_order_relaxed);
}

bool kv_hbm_cache_async_orphans_pending_for_testing() {
  return orphaned_async_fetches().load(std::memory_order_acquire) != nullptr;
}

int64_t kv_hbm_cache_wait_value_deadlines_for_testing() {
  auto* const deadlines = wait_value_deadlines();
  return deadlines != nullptr ? deadlines->pending() : 0;
}

void set_kv_hbm_cache_dropped_chunk_keys_for_testing(int64_t keys) {
  TORCH_CHECK(keys > 0, "dropped-key chunk size must be positive");
  hbm_cache_dropped_chunk_keys().store(keys, std::memory_order_relaxed);
}

void set_kv_lookup_coverage_sample_every_for_testing(int64_t every) {
  TORCH_CHECK(every > 0, "coverage sample interval must be positive");
  coverage_sample_every().store(every, std::memory_order_relaxed);
}

void flush_kv_lookup_coverage() {
  std::scoped_lock lock(device_coverages_mutex());
  for (auto& [device, coverage] : device_coverages()) {
    coverage->flush();
  }
}

at::Tensor DramKVEmbeddingInferenceWrapper::get_embeddings(
    const at::Tensor& indices) {
  return get_embeddings_impl(indices);
}

std::tuple<at::Tensor, at::Tensor>
DramKVEmbeddingInferenceWrapper::get_embeddings_with_hits(
    const at::Tensor& indices) {
  at::Tensor hits;
  auto rows = get_embeddings_impl(indices, &hits);
  return {std::move(rows), std::move(hits)};
}

at::Tensor DramKVEmbeddingInferenceWrapper::get_embeddings_impl(
    const at::Tensor& indices,
    at::Tensor* hits) {
  const auto binding = backend_binding();
  // Only KV-ZCH GPU serving tables, which have a planned HBM cache, report.
  const bool report = planned_hbm_cache_.load(std::memory_order_relaxed);
  KVLookupCoverage coverage{.keys = indices.numel()};
  if (!indices.is_cuda()) {
    auto rows = get_embeddings_cpu(indices, /*for_cuda=*/false, binding, hits);
    if (report) {
      coverage.backend_keys = coverage.keys;
      coverage.zero_rows =
          zero_row_count(rows, lookup_max_row_bytes_).item<int64_t>();
      export_kv_lookup_coverage(indices.device(), coverage);
    }
    return rows;
  }
  CudaLookupCoverage cuda_coverage{
      .host = coverage,
      // One call in coverage_sample_every() per wrapper, so most lookups launch
      // no reductions and every table is sampled at the same rate.
      .device_counts = report &&
          (coverage_calls_.fetch_add(1, std::memory_order_relaxed) + 1) %
                  coverage_sample_every().load(std::memory_order_relaxed) ==
              0};
  auto rows = get_embeddings_cuda(
      indices, binding, report ? &cuda_coverage : nullptr, hits);
  if (report) {
    export_kv_lookup_coverage(indices.device(), cuda_coverage.host);
  }
  if (cuda_coverage.device_counts) {
    const auto zero_rows = zero_row_count(rows, lookup_max_row_bytes_);
    const auto& backend_keys = cuda_coverage.device_backend_keys;
    device_coverage(rows.device())
        .add(
            at::stack({zero_rows,
                       backend_keys.defined() ? backend_keys
                                              : at::zeros_like(zero_rows)})
                .mul_(coverage_sample_every().load(std::memory_order_relaxed)));
  }
  return rows;
}

at::Tensor DramKVEmbeddingInferenceWrapper::get_embeddings_cpu(
    const at::Tensor& indices,
    bool for_cuda,
    const BackendBinding& binding,
    at::Tensor* hits) {
  const auto count = at::tensor({indices.numel()}, at::ScalarType::Long);
  const auto options =
      at::TensorOptions().dtype(at::kByte).pinned_memory(for_cuda);
  const std::array<int64_t, 2> shape{indices.numel(), lookup_max_row_bytes_};
  auto weights =
      for_cuda ? at::zeros(shape, options) : at::empty(shape, options);

  if (hits != nullptr) {
    *hits = at::empty({indices.numel()}, options.dtype(at::kBool));
    binding.backend->get_kv_db_with_hits(indices, weights, count, *hits);
  } else {
    folly::coro::blockingWait(
        binding.backend->get_kv_db_async(indices, weights, count));
  }
  return weights;
}

at::Tensor DramKVEmbeddingInferenceWrapper::get_embeddings_cuda(
    const at::Tensor& indices,
    const BackendBinding& binding,
    CudaLookupCoverage* coverage,
    at::Tensor* hits) {
  using Clock = std::chrono::steady_clock;
  const bool timed = FLAGS_kv_hbm_cache_lookup_phase_timing;
  const auto now = [timed] {
    return timed ? Clock::now() : Clock::time_point();
  };
  KVHbmRowCache::CallTiming timing{.start = now()};
  const auto keys = indices.to(at::kLong).contiguous();
  const bool direct_output =
      hbm_cache_direct_output_.load(std::memory_order_relaxed);
  // Direct lookups that need no hit mask and own their backend read their
  // misses on the async pools, and their streams wait for those reads. With
  // the pools on, every direct lookup drains its stream first, outside every
  // lock, since its probe waits for the stream under the cache lock, as do
  // hbm_cache_for's cache recovery and new caches, under the cache and
  // registry locks: none of them then waits there for a read queued earlier
  // on the stream. A stream other threads also use can get one of their reads
  // queued after the drain.
  const bool async_mode =
      direct_output && FLAGS_kv_hbm_cache_async_fetch_threads > 0;
  if (async_mode) {
    c10::impl::VirtualGuardImpl(keys.device().type())
        .getStream(keys.device())
        .synchronize();
  }
  // Not only in async_mode: an orphan keeps its lookup's direct lease until it
  // is admitted, also once --kv_hbm_cache_async_fetch_threads is back at 0.
  adopt_orphaned_fetches();
  const auto uncached = [&] {
    if (coverage != nullptr) {
      coverage->host.backend_keys = keys.numel();
    }
    return get_embeddings_cuda_uncached(keys, binding, hits);
  };
  const auto cache = hbm_cache_for(keys, binding);
  if (cache == nullptr) {
    return uncached();
  }
  if (async_mode) {
    cache->collect_async_timeouts();
  }
  const bool fused_lookup =
      hbm_cache_fused_lookup_.load(std::memory_order_relaxed);
  if (direct_output) {
    const bool fused_admission =
        hbm_cache_fused_admission_.load(std::memory_order_relaxed);
    const bool async_fetch =
        async_mode && hits == nullptr && binding.backend_owner != nullptr;
    if (auto direct = cache->lookup_direct(
            keys, lookup_max_row_bytes_, fused_lookup && fused_admission)) {
      timing.probed = timing.read = timing.admitted = now();
      timing.backend_keys = direct->miss_keys.numel();
      if (async_fetch && direct->miss_keys.numel() > 0) {
        timing.backend_keys = 0;
        queue_async_miss_fetch(
            cache,
            binding.backend_owner,
            *direct,
            lookup_max_row_bytes_,
            fused_admission);
        timing.admitted = now();
      } else if (direct->miss_keys.numel() > 0) {
        at::Tensor dram_hits;
        // The pinned rows are freed once their copy is queued.
        auto packed_rows = [&] {
          const auto miss_rows = get_embeddings_cpu(
              direct->miss_keys_cpu,
              /*for_cuda=*/true,
              binding,
              hits != nullptr ? &dram_hits : nullptr);
          timing.read = now();
          return miss_rows.to(keys.device(), /*non_blocking=*/true);
        }();
        if (hits != nullptr) {
          using Signature = at::Tensor(
              const at::Tensor&, const at::Tensor&, const at::Tensor&);
          static const auto merge_hits =
              c10::Dispatcher::singleton()
                  .findSchemaOrThrow(
                      "fbgemm::kv_hbm_cache_merge_direct_hits", "")
                  .typed<Signature>();
          *hits = merge_hits.call(
              direct->miss_slots,
              direct->miss_rank,
              dram_hits.to(keys.device(), /*non_blocking=*/true));
        }
        cache->admit_direct(
            *direct,
            packed_rows,
            hbm_cache_fused_admission_.load(std::memory_order_relaxed));
        timing.admitted = now();
      } else if (hits != nullptr) {
        *hits = at::ones({keys.numel()}, keys.options().dtype(at::kBool));
      }
      if (coverage != nullptr) {
        coverage->host.backend_keys = direct->miss_keys.numel();
      }
      timing.end = now();
      if (timed) {
        cache->record_call_timing(timing);
      }
      return direct->rows;
    }
  }
  auto lookup = cache->lookup(keys, fused_lookup);
  if (!lookup) {
    return uncached();
  }
  timing.probed = timing.read = timing.admitted = now();
  timing.backend_keys = lookup->miss_keys.numel();
  auto unique_hits = hits != nullptr
      ? at::ones({lookup->rows.size(0)}, keys.options().dtype(at::kBool))
      : at::Tensor();
  if (lookup->miss_keys.numel() > 0) {
    at::Tensor dram_hits;
    auto miss_rows = at::zeros(
        {lookup->miss_keys.numel(), cache->row_bytes()},
        lookup->rows.options());
    timing.probed = now();
    // As on the direct path, the pinned rows are freed once their copy is
    // queued.
    miss_rows.narrow(1, 0, lookup_max_row_bytes_).copy_([&] {
      const auto backend_rows = get_embeddings_cpu(
          lookup->miss_keys_cpu,
          /*for_cuda=*/true,
          binding,
          hits != nullptr ? &dram_hits : nullptr);
      timing.read = now();
      return backend_rows.to(keys.device(), /*non_blocking=*/true);
    }());
    if (hits != nullptr) {
      unique_hits.index_copy_(
          0,
          lookup->miss_positions,
          dram_hits.to(keys.device(), /*non_blocking=*/true));
    }
    lookup->rows.index_copy_(0, lookup->miss_positions, miss_rows);
    cache->admit(
        lookup->miss_keys,
        miss_rows,
        hbm_cache_fused_admission_.load(std::memory_order_relaxed),
        lookup->generation);
    timing.admitted = now();
  }
  auto rows = lookup->rows.index_select(0, lookup->inverse);
  if (hits != nullptr) {
    *hits = unique_hits.index_select(0, lookup->inverse);
  }
  if (coverage != nullptr) {
    const auto unique_keys = lookup->rows.size(0);
    if (coverage->device_counts) {
      coverage->device_backend_keys =
          at::zeros({unique_keys}, lookup->inverse.options().dtype(at::kBool))
              .index_fill_(0, lookup->miss_positions, true)
              .index_select(0, lookup->inverse)
              .sum();
    }
    coverage->host.hbm_unique_keys = unique_keys;
    coverage->host.hbm_unique_hits = unique_keys - lookup->miss_keys.numel();
  }
  timing.end = now();
  if (timed) {
    cache->record_call_timing(timing);
  }
  return rows;
}

at::Tensor DramKVEmbeddingInferenceWrapper::get_embeddings_cuda_uncached(
    const at::Tensor& keys,
    const BackendBinding& binding,
    at::Tensor* hits) {
  // Batches repeat ids, so each distinct id is read from the backend once.
  const auto [unique_keys, inverse, counts] =
      at::_unique2(keys, /*sorted=*/false, /*return_inverse=*/true);
  auto rows = at::zeros(
      {unique_keys.numel(), get_cuda_row_bytes()},
      keys.options().dtype(at::kByte));
  at::Tensor unique_hits;
  rows.narrow(1, 0, lookup_max_row_bytes_)
      .copy_(get_embeddings_cpu(
          unique_keys.to(at::kCPU),
          /*for_cuda=*/true,
          binding,
          hits != nullptr ? &unique_hits : nullptr));
  if (hits != nullptr) {
    *hits = unique_hits.to(keys.device(), /*non_blocking=*/true)
                .index_select(0, inverse.reshape({-1}));
  }
  return rows.index_select(0, inverse.reshape({-1}));
}

int64_t DramKVEmbeddingInferenceWrapper::get_cuda_row_bytes() const {
  return round_up(lookup_max_row_bytes_, kCudaRowAlignment);
}

std::shared_ptr<KVHbmRowCache> DramKVEmbeddingInferenceWrapper::hbm_cache_for(
    const at::Tensor& indices,
    const BackendBinding& binding) {
  if (const auto interval =
          hbm_cache_recover_interval_ms().load(std::memory_order_relaxed);
      interval > 0 && binding.mutation->disabled() &&
      binding.mutation->recovery_due(std::chrono::milliseconds(interval))) {
    recover_hbm_caches(binding);
  }
  std::scoped_lock lock(hbm_cache_mutex_);
  const auto rows = hbm_cache_rows_.value_or(0);
  if (rows <= 0) {
    return nullptr;
  }
  // A backend that serves default rows for absent ids (random, or another
  // id's row) would make them sticky in HBM, so those lookups go to the
  // backend instead.
  if (!binding.backend->missing_rows_are_zero().value_or(
          disable_random_init_)) {
    ++random_init_bypasses_;
    LOG_FIRST_N(WARNING, 1)
        << "KV HBM row cache bypassed: the backend may return random rows "
           "for absent ids (set disable_random_init, and for SSD "
           "--kv_embedding_table_ssd_honor_disable_random_init)";
    return nullptr;
  }
  if (binding.backend == kv_backend_.get() && hbm_cache_ != nullptr &&
      hbm_cache_->device() == indices.device()) {
    return hbm_cache_;
  }
  // Taken before the rows were planned; this lookup goes uncached.
  if (binding.backend_owner == nullptr) {
    return nullptr;
  }
  auto cache = get_or_create_hbm_cache(
      binding.backend_owner,
      binding.mutation_owner,
      indices.device(),
      rows,
      get_cuda_row_bytes(),
      lookup_max_row_bytes_);
  if (binding.backend == kv_backend_.get()) {
    own_hbm_cache_locked(cache);
  }
  return cache;
}

int64_t DramKVEmbeddingInferenceWrapper::get_hbm_cache_rows() const {
  std::scoped_lock lock(hbm_cache_mutex_);
  return hbm_cache_rows_.value_or(0);
}

int64_t DramKVEmbeddingInferenceWrapper::hbm_cache_footprint_bytes() const {
  const auto rows = get_hbm_cache_rows();
  return rows > 0 ? hbm_cache_bytes_for_rows(rows, get_cuda_row_bytes()) : 0;
}

int64_t DramKVEmbeddingInferenceWrapper::hbm_cache_bytes_for_rows(
    int64_t rows,
    int64_t cuda_row_bytes) {
  TORCH_CHECK(
      rows > 0 && cuda_row_bytes > 0,
      "HBM row cache of ",
      rows,
      " rows of ",
      cuda_row_bytes,
      " bytes");
  const auto slots =
      std::max<int64_t>(rows / kHbmCacheAssoc, 1) * kHbmCacheAssoc;
  return slots * (cuda_row_bytes + kHbmCacheTagAndLruBytes);
}

int64_t DramKVEmbeddingInferenceWrapper::hbm_cache_rows_for_bytes(
    int64_t bytes,
    int64_t cuda_row_bytes) {
  TORCH_CHECK(
      bytes >= 0 && cuda_row_bytes > 0,
      "HBM row cache of ",
      bytes,
      " bytes of ",
      cuda_row_bytes,
      "-byte rows");
  const auto set_bytes =
      kHbmCacheAssoc * (cuda_row_bytes + kHbmCacheTagAndLruBytes);
  return bytes / set_bytes * kHbmCacheAssoc;
}

void DramKVEmbeddingInferenceWrapper::allocate_hbm_cache(
    const c10::Device& device) {
  TORCH_CHECK(device.is_cuda(), "KV HBM row cache needs a CUDA device");
  const auto binding = backend_binding(/*owned=*/true);
  std::scoped_lock lock(hbm_cache_mutex_);
  const auto rows = hbm_cache_rows_.value_or(0);
  if (rows <= 0 ||
      !binding.backend->missing_rows_are_zero().value_or(
          disable_random_init_)) {
    return;
  }
  auto cache = get_or_create_hbm_cache(
      binding.backend_owner,
      binding.mutation_owner,
      device,
      rows,
      get_cuda_row_bytes(),
      lookup_max_row_bytes_,
      /*exclusive=*/true);
  if (binding.backend == kv_backend_.get()) {
    own_hbm_cache_locked(cache);
  }
}

std::optional<std::string>
DramKVEmbeddingInferenceWrapper::hbm_cache_reuse_mismatch(
    const c10::Device& device) {
  const auto binding = backend_binding();
  const auto caches = hbm_caches_for_backend(binding.backend);
  const auto rows = [this] {
    std::scoped_lock lock(hbm_cache_mutex_);
    return hbm_cache_rows_.value_or(0);
  }();
  if (caches.empty()) {
    // Lookups of a backend that may return non-zero rows for absent ids
    // bypass the cache, so such a backend never has one.
    if (rows > 0 &&
        binding.backend->missing_rows_are_zero().value_or(
            disable_random_init_)) {
      return std::string("the plan has an HBM cache but the backend has none");
    }
    return std::nullopt;
  }
  if (rows <= 0) {
    return c10::str(
        "the backend has ", caches.size(), " HBM caches but the plan has none");
  }
  if (caches.size() != 1) {
    return c10::str(
        "the backend has ", caches.size(), " HBM caches but the plan has one");
  }
  const auto& cache = *caches.front();
  if (cache.device() != device) {
    return c10::str(
        "the HBM cache is on ",
        cache.device(),
        " but the plan places it on ",
        device);
  }
  const auto slots =
      std::max<int64_t>(rows / kHbmCacheAssoc, 1) * kHbmCacheAssoc;
  if (cache.slots() != slots) {
    return c10::str(
        "the HBM cache has ", cache.slots(), " slots but the plan has ", slots);
  }
  if (cache.row_bytes() != get_cuda_row_bytes()) {
    return c10::str(
        "the HBM cache holds ",
        cache.row_bytes(),
        "-byte rows but the plan has ",
        get_cuda_row_bytes(),
        "-byte rows");
  }
  // get_or_create_hbm_cache also refuses to share a cache across logical row
  // widths that pad to the same CUDA row.
  const auto shared_lookup_row_bytes =
      hbm_cache_lookup_row_bytes(binding.backend, device);
  if (shared_lookup_row_bytes.has_value() &&
      shared_lookup_row_bytes.value() != lookup_max_row_bytes_) {
    return c10::str(
        "the HBM cache is looked up with ",
        shared_lookup_row_bytes.value(),
        "-byte rows but the plan looks up ",
        lookup_max_row_bytes_,
        "-byte rows");
  }
  return std::nullopt;
}

bool DramKVEmbeddingInferenceWrapper::recover_hbm_caches() {
  return recover_hbm_caches(backend_binding());
}

bool DramKVEmbeddingInferenceWrapper::recover_hbm_caches(
    const BackendBinding& binding) {
  auto& mutation = *binding.mutation;
  if (!mutation.disabled()) {
    return !mutation.snapshot_failed();
  }
  if (!mutation.begin_recovery()) {
    return false;
  }
  bool cleared = false;
  try {
    invalidate_hbm_caches(binding.backend, nullptr);
    cleared = true;
  } catch (const std::exception& e) {
    LOG(ERROR) << "KV HBM cache recovery failed to clear the caches: "
               << e.what();
  }
  mutation.end_recovery(cleared);
  LOG(WARNING) << "KV HBM caches of a disabled backend "
               << (cleared ? "were cleared and re-enabled" : "stay disabled");
  return cleared && !mutation.snapshot_failed();
}

bool DramKVEmbeddingInferenceWrapper::hbm_cache_disabled() {
  return backend_binding().mutation->disabled();
}

void DramKVEmbeddingInferenceWrapper::set_hbm_cache_rows(int64_t rows) {
  planned_hbm_cache_.store(rows > 0, std::memory_order_relaxed);
  kv_gpu_serving_.store(true, std::memory_order_relaxed);
  std::scoped_lock lock(hbm_cache_mutex_);
  hbm_cache_rows_ = rows;
  hbm_cache_.reset();
  owned_hbm_caches_.clear();
}

void DramKVEmbeddingInferenceWrapper::own_hbm_cache_locked(
    const std::shared_ptr<KVHbmRowCache>& cache) {
  hbm_cache_ = cache;
  if (std::ranges::find(owned_hbm_caches_, cache) == owned_hbm_caches_.end()) {
    owned_hbm_caches_.push_back(cache);
  }
}

void DramKVEmbeddingInferenceWrapper::set_hbm_cache_fused_lookup(bool enabled) {
  hbm_cache_fused_lookup_.store(enabled, std::memory_order_relaxed);
}

void DramKVEmbeddingInferenceWrapper::set_hbm_cache_fused_admission(
    bool enabled) {
  hbm_cache_fused_admission_.store(enabled, std::memory_order_relaxed);
}

void DramKVEmbeddingInferenceWrapper::set_hbm_cache_direct_output(
    bool enabled) {
  hbm_cache_direct_output_.store(enabled, std::memory_order_relaxed);
}

std::vector<int64_t>
DramKVEmbeddingInferenceWrapper::get_hbm_cache_direct_output_stats() {
  std::scoped_lock lock(hbm_cache_mutex_);
  return hbm_cache_ ? hbm_cache_->direct_stats() : std::vector<int64_t>(4, 0);
}

std::vector<int64_t>
DramKVEmbeddingInferenceWrapper::get_hbm_cache_direct_mapped_status_stats() {
  std::scoped_lock lock(hbm_cache_mutex_);
  return hbm_cache_ ? hbm_cache_->direct_mapped_status_stats()
                    : std::vector<int64_t>(3, 0);
}

std::vector<int64_t>
DramKVEmbeddingInferenceWrapper::get_hbm_cache_async_fetch_stats() {
  std::scoped_lock lock(hbm_cache_mutex_);
  return hbm_cache_ ? hbm_cache_->async_fetch_stats()
                    : std::vector<int64_t>(6, 0);
}

std::vector<int64_t>
DramKVEmbeddingInferenceWrapper::get_hbm_cache_async_hostfn_stats() {
  std::scoped_lock lock(hbm_cache_mutex_);
  return hbm_cache_ ? hbm_cache_->async_hostfn_stats()
                    : std::vector<int64_t>(3, 0);
}

std::vector<int64_t>
DramKVEmbeddingInferenceWrapper::get_hbm_cache_async_zero_copy_stats() {
  std::scoped_lock lock(hbm_cache_mutex_);
  return hbm_cache_ ? hbm_cache_->async_zero_copy_stats()
                    : std::vector<int64_t>(5, 0);
}

std::vector<int64_t>
DramKVEmbeddingInferenceWrapper::get_hbm_cache_async_wait_value_stats() {
  std::scoped_lock lock(hbm_cache_mutex_);
  return hbm_cache_ ? hbm_cache_->async_wait_value_stats()
                    : std::vector<int64_t>(4, 0);
}

std::string DramKVEmbeddingInferenceWrapper::get_hbm_cache_device() {
  std::scoped_lock lock(hbm_cache_mutex_);
  return hbm_cache_ ? hbm_cache_->device().str() : "";
}

int64_t DramKVEmbeddingInferenceWrapper::get_hbm_cache_data_ptr() {
  std::scoped_lock lock(hbm_cache_mutex_);
  return hbm_cache_
      ? reinterpret_cast<int64_t>(hbm_cache_->rows().const_data_ptr())
      : 0;
}

void DramKVEmbeddingInferenceWrapper::share_kv_backend(
    const c10::intrusive_ptr<DramKVEmbeddingInferenceWrapper>& other) {
  set_kv_backend(other->get_kv_backend());
}

std::vector<int64_t> DramKVEmbeddingInferenceWrapper::get_hbm_cache_stats() {
  std::scoped_lock lock(hbm_cache_mutex_);
  return hbm_cache_ ? hbm_cache_->stats() : std::vector<int64_t>(5, 0);
}

std::vector<int64_t>
DramKVEmbeddingInferenceWrapper::get_hbm_cache_fused_admission_stats() {
  std::scoped_lock lock(hbm_cache_mutex_);
  return hbm_cache_ ? hbm_cache_->fused_admission_stats()
                    : std::vector<int64_t>(7, 0);
}

std::vector<int64_t>
DramKVEmbeddingInferenceWrapper::get_hbm_cache_admission_policy_stats() {
  std::scoped_lock lock(hbm_cache_mutex_);
  return {
      random_init_bypasses_.load(),
      hbm_cache_ ? hbm_cache_->zero_rows_not_admitted() : 0};
}

std::vector<int64_t>
DramKVEmbeddingInferenceWrapper::get_hbm_cache_zero_row_stats() {
  // The cache's own lock can be held across a sweep; don't hold
  // hbm_cache_mutex_, which lookups take, while waiting for it.
  const auto cache = [&] {
    std::scoped_lock lock(hbm_cache_mutex_);
    return hbm_cache_;
  }();
  if (!cache) {
    return {0, 0, 0, 0};
  }
  auto stats = cache->zero_row_sweep_stats();
  stats.insert(stats.begin(), cache->zero_row_admits());
  return stats;
}

std::vector<int64_t>
DramKVEmbeddingInferenceWrapper::get_hbm_cache_snapshot_sweep_stats() {
  std::scoped_lock lock(hbm_cache_mutex_);
  return hbm_cache_ ? hbm_cache_->sweep_stats() : std::vector<int64_t>(6, 0);
}

std::vector<int64_t>
DramKVEmbeddingInferenceWrapper::get_hbm_cache_generation_stats() {
  std::scoped_lock lock(hbm_cache_mutex_);
  auto stats = backend_mutation_ ? backend_mutation_->stats()
                                 : std::vector<int64_t>(2, 0);
  const auto cache_stats =
      hbm_cache_ ? hbm_cache_->generation_stats() : std::vector<int64_t>(2, 0);
  stats.insert(stats.end(), cache_stats.begin(), cache_stats.end());
  stats.push_back(
      backend_mutation_ ? backend_mutation_->staged_write_keys() : 0);
  return stats;
}

int64_t DramKVEmbeddingInferenceWrapper::mark_existing_keys(
    const at::Tensor& indices,
    int64_t inplace_update_ts_64b) {
  const auto binding = backend_binding();
  const auto count = at::tensor({indices.numel()}, at::ScalarType::Long);
  return binding.backend->mark_existing_keys(
      indices, count, static_cast<std::uint32_t>(inplace_update_ts_64b));
}

std::optional<int64_t> DramKVEmbeddingInferenceWrapper::keep_live_keys(
    const at::Tensor& indices,
    int64_t inplace_update_ts_64b) {
  TORCH_CHECK(indices.device().is_cpu(), "keep_live_keys takes CPU indices");
  const auto keys = indices.to(at::kLong).contiguous().reshape({-1});
  const auto count = at::tensor({keys.numel()}, at::ScalarType::Long);
  return backend_binding().backend->keep_live_keys(
      keys, count, static_cast<std::uint32_t>(inplace_update_ts_64b));
}

void DramKVEmbeddingInferenceWrapper::log_inplace_update_stats() {
  backend_binding().backend->log_inplace_update_stats();
  const auto written = fill_written_rows_.load();
  const auto existing = fill_existing_rows_.load();
  if (written + existing > 0) {
    LOG(INFO) << "[KV fill] this = " << this << " written=" << written
              << " existing=" << existing;
  }
}

std::vector<int64_t>
DramKVEmbeddingInferenceWrapper::get_read_hit_rate_stats() {
  return backend_binding().backend->get_read_hit_rate_stats();
}

void DramKVEmbeddingInferenceWrapper::trigger_evict(
    int64_t inplace_update_ts_64b) {
  const auto binding = backend_binding();
  uint32_t inplace_update_ts_32b =
      static_cast<std::uint32_t>(inplace_update_ts_64b);
  // A backend without HBM caches evicts as before: its caches, if planned,
  // exist before its first row (get_or_create_hbm_cache).
  if (!binding.mutation->has_hbm_caches.load(std::memory_order_acquire)) {
    binding.backend->trigger_feature_evict(inplace_update_ts_32b);
    binding.backend->resume_ongoing_eviction();
    return;
  }
  const auto lock = binding.mutation->lock_eviction();
  // Publishes the served snapshot; its guard refreshes the caches after.
  if (binding.mutation->serving_snapshot() &&
      !binding.mutation->eviction_active(lock)) {
    const bool serve_cached =
        hbm_cache_serve_during_publish().load(std::memory_order_relaxed);
    if (binding.mutation->begin_publish(serve_cached) && serve_cached) {
      // The publish reveals the rows of keys that deltas wrote while the
      // snapshot staged; the guard invalidates them again when it ends.
      try {
        if (const auto staged = binding.mutation->take_staged_writes()) {
          for (const auto& cache : hbm_caches_for_backend(binding.backend)) {
            cache->invalidate(*staged);
          }
        }
        // The publish also gives absent ids rows, and admits nothing until it
        // ends.
        invalidate_zero_rows(binding.backend);
      } catch (const std::exception& e) {
        LOG(ERROR) << "KV HBM cache invalidation before a publish failed, "
                   << "disabling the caches: " << e.what();
        binding.mutation->disable();
      } catch (...) {
        LOG(ERROR) << "KV HBM cache invalidation before a publish failed, "
                   << "disabling the caches";
        binding.mutation->disable();
      }
    }
    binding.backend->trigger_feature_evict(inplace_update_ts_32b);
    binding.backend->resume_ongoing_eviction();
    return;
  }
  binding.mutation->begin_eviction(lock);
  try {
    binding.backend->trigger_feature_evict(inplace_update_ts_32b);
    binding.backend->resume_ongoing_eviction();
    invalidate_hbm_caches(binding.backend, nullptr);
  } catch (...) {
    binding.mutation->fail_eviction(lock);
    throw;
  }
}

void DramKVEmbeddingInferenceWrapper::wait_evict_completion() {
  const auto binding = backend_binding();
  if (!binding.mutation->has_hbm_caches.load(std::memory_order_acquire)) {
    binding.backend->wait_until_eviction_done();
    return;
  }
  const auto lock = binding.mutation->lock_eviction();
  try {
    binding.backend->wait_until_eviction_done();
    if (binding.mutation->eviction_active(lock)) {
      invalidate_hbm_caches(binding.backend, nullptr);
      binding.mutation->end_eviction(lock);
    }
  } catch (...) {
    binding.mutation->fail_eviction(lock);
    throw;
  }
}

c10::List<at::Tensor> DramKVEmbeddingInferenceWrapper::serialize() const {
  c10::List<at::Tensor> results;
  results.push_back(torch::tensor({num_shards_}, torch::kInt64));
  results.push_back(
      torch::tensor(
          {uniform_init_lower_, uniform_init_upper_}, torch::kDouble));
  results.push_back(
      torch::tensor(
          {static_cast<int64_t>(disable_random_init_)}, torch::kInt64));
  if (value_version_epoch_) {
    results.push_back(torch::tensor({value_version_watermark_}, torch::kInt64));
    results.push_back(torch::tensor({*value_version_epoch_}, torch::kInt64));
  }
  LOG(INFO) << "DramKVEmbeddingInferenceWrapper serialized " << results.size()
            << " entries with disable_random_init = " << disable_random_init_
            << ", this = " << this;
  return results;
}

void DramKVEmbeddingInferenceWrapper::deserialize(
    const c10::List<at::Tensor>& device_states) {
  value_version_watermark_ = 0;
  value_version_epoch_.reset();
  if (device_states.empty()) {
    return;
  }
  TORCH_CHECK(device_states.size() >= 2);
  // Loading with a CUDA map_location places the pickled states on the device.
  std::vector<at::Tensor> states;
  states.reserve(device_states.size());
  for (const at::Tensor& state : device_states) {
    states.push_back(state.cpu().contiguous());
  }

  const auto* intPtr = states[0].const_data_ptr<int64_t>();
  TORCH_CHECK(states[0].numel() >= 1)
  num_shards_ = intPtr[0];

  TORCH_CHECK(states[1].numel() >= 2)
  const auto* floatPtr = states[1].const_data_ptr<double>();
  uniform_init_lower_ = floatPtr[0];
  uniform_init_upper_ = floatPtr[1];

  // Payloads published before disable_random_init_ was serialized carry only
  // the two entries above; leave the constructor default in place for those.
  if (states.size() >= 3 && states[2].numel() >= 1) {
    disable_random_init_ = states[2].const_data_ptr<int64_t>()[0] != 0;
  }
  if (states.size() >= 5) {
    for (const auto i : {3, 4})
      TORCH_CHECK(
          states[i].device().is_cpu() && states[i].scalar_type() == at::kLong &&
              states[i].is_contiguous() && states[i].numel() == 1,
          "KV value version state must be CPU int64[1]");
    const auto watermark = states[3].item<int64_t>();
    const auto epoch = states[4].item<int64_t>();
    TORCH_CHECK(watermark >= 0 && epoch >= 0, "Invalid KV value version state");
    if (epoch)
      set_value_version_metadata(watermark, epoch);
  }
  if (kv_backend_ != nullptr) {
    kv_backend_->set_disable_random_init(disable_random_init_);
  }
  LOG(INFO) << "DramKVEmbeddingInferenceWrapper deserialized " << states.size()
            << " entries, final disable_random_init = " << disable_random_init_
            << ", num_shards = " << num_shards_ << ", this = " << this;
}

} // namespace fbgemm_gpu

static auto dram_kv_embedding_inference_wrapper =
    torch::class_<fbgemm_gpu::DramKVEmbeddingInferenceWrapper>(
        "fbgemm",
        "DramKVEmbeddingInferenceWrapper")
        .def(torch::init<int64_t, double, double, bool>())
        .def(
            "init",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::init,
            "",
            {
                torch::arg("specs"),
                torch::arg("row_alignment"),
                torch::arg("scale_bias_size_in_bytes"),
                torch::arg("hash_size_cumsum"),
            })
        .def(
            "init_with_row_alignments",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                init_with_row_alignments,
            "",
            {
                torch::arg("specs"),
                torch::arg("logical_row_alignment"),
                torch::arg("storage_row_alignment"),
                torch::arg("scale_bias_size_in_bytes"),
                torch::arg("hash_size_cumsum"),
            })
        .def(
            "set_embeddings",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::set_embeddings,
            "",
            {
                torch::arg("indices"),
                torch::arg("weights"),
                torch::arg("inplace_update_ts_opt") = std::nullopt,
            })
        .def(
            "fill_new_embeddings",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::fill_new_embeddings)
        .def(
            "get_fill_stats",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::get_fill_stats)
        .def(
            "get_embeddings",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::get_embeddings)
        .def(
            "get_embeddings_with_hits",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                get_embeddings_with_hits)
        .def(
            "get_max_row_bytes",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::get_max_row_bytes)
        .def(
            "get_lookup_row_bytes",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::get_lookup_row_bytes)
        .def(
            "get_cuda_row_bytes",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::get_cuda_row_bytes)
        .def(
            "get_hbm_cache_stats",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::get_hbm_cache_stats)
        .def(
            "set_hbm_cache_rows",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::set_hbm_cache_rows)
        .def(
            "set_hbm_cache_fused_lookup",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                set_hbm_cache_fused_lookup)
        .def(
            "set_hbm_cache_fused_admission",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                set_hbm_cache_fused_admission)
        .def(
            "get_hbm_cache_fused_admission_stats",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                get_hbm_cache_fused_admission_stats)
        .def(
            "get_hbm_cache_admission_policy_stats",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                get_hbm_cache_admission_policy_stats)
        .def(
            "get_hbm_cache_zero_row_stats",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                get_hbm_cache_zero_row_stats)
        .def(
            "get_hbm_cache_snapshot_sweep_stats",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                get_hbm_cache_snapshot_sweep_stats)
        .def(
            "get_hbm_cache_generation_stats",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                get_hbm_cache_generation_stats)
        .def(
            "set_hbm_cache_direct_output",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                set_hbm_cache_direct_output)
        .def(
            "get_hbm_cache_direct_output_stats",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                get_hbm_cache_direct_output_stats)
        .def(
            "get_hbm_cache_device",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::get_hbm_cache_device)
        .def(
            "get_hbm_cache_data_ptr",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                get_hbm_cache_data_ptr)
        .def(
            "is_initialized",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::is_initialized)
        .def(
            "share_kv_backend",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::share_kv_backend)
        .def(
            "set_value_version_metadata",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                set_value_version_metadata)
        .def(
            "get_value_version_watermark",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                get_value_version_watermark)
        .def(
            "get_value_version_epoch",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                get_value_version_epoch)
        .def(
            "mark_existing_keys",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::mark_existing_keys,
            "",
            {
                torch::arg("indices"),
                torch::arg("inplace_update_ts_64b"),
            })
        .def(
            "trigger_evict",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::trigger_evict)
        .def(
            "wait_evict_completion",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::wait_evict_completion)
        // Kept for TorchScript archives that call it.
        .def(
            "log_message",
            [](const c10::intrusive_ptr<
                   fbgemm_gpu::DramKVEmbeddingInferenceWrapper>&,
               const std::string& message) { LOG(INFO) << message; })
        .def(
            "log_inplace_update_stats",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                log_inplace_update_stats)
        .def(
            "get_read_hit_rate_stats",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::
                get_read_hit_rate_stats)
        .def(
            "serialize",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::serialize)
        .def(
            "deserialize",
            &fbgemm_gpu::DramKVEmbeddingInferenceWrapper::deserialize)
        .def_pickle(
            // __getstate__
            [](const c10::intrusive_ptr<
                fbgemm_gpu::DramKVEmbeddingInferenceWrapper>& self)
                -> c10::List<at::Tensor> { return self->serialize(); },
            // __setstate__
            [](const c10::List<at::Tensor>& states) {
              auto ptr = c10::make_intrusive<
                  fbgemm_gpu::DramKVEmbeddingInferenceWrapper>();
              ptr->deserialize(states);
              return ptr;
            });
