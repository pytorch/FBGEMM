/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "common.h"

// clang-format off
#include "fbgemm_gpu/utils/cub_namespace_prefix.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_select.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include "fbgemm_gpu/utils/cub_namespace_postfix.cuh"
// clang-format on

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/detail/KernelUtils.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <ATen/cuda/Atomic.cuh>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include "fbgemm_gpu/split_embeddings_cache_cuda.cuh"
#include "fbgemm_gpu/split_embeddings_utils.cuh"
#include "fbgemm_gpu/utils/bitonic_sort.cuh"
#include "fbgemm_gpu/utils/cuda_prelude.cuh"
#include "fbgemm_gpu/utils/find_qparams.cuh"
#include "fbgemm_gpu/utils/fixed_divisor.cuh"
#include "fbgemm_gpu/utils/kernel_launcher.cuh"
#include "fbgemm_gpu/utils/stochastic_rounding.cuh"
#include "fbgemm_gpu/utils/vec4.cuh"
#include "fbgemm_gpu/utils/vec4acc.cuh"
#include "fbgemm_gpu/utils/weight_row.cuh"

using Tensor = at::Tensor;

std::tuple<Tensor, Tensor> kv_hbm_cache_lookup_cuda(
    const Tensor& unique_keys,
    const Tensor& tags,
    const Tensor& cache_rows,
    const Tensor& lru,
    int64_t tick);

std::tuple<Tensor, Tensor, Tensor, Tensor, int64_t>
kv_hbm_cache_lookup_direct_cuda(
    const Tensor& keys,
    const Tensor& tags,
    const Tensor& cache_rows,
    const Tensor& lru,
    int64_t tick);

// kv_hbm_cache_lookup_direct_cuda without its status copy, stream sync, sort
// and miss key copy: its last kernel writes the [hits, misses] status and, when
// they fit, the miss keys after the 3-word header of `status_host` (through
// `status_device`, the device view of the same mapped memory), then publishes
// `sequence` in its first word, which the host polls for. The op cannot check
// that the two views alias, and only one call at a time may use a buffer.
// Returns [rows, device miss keys, host miss keys, miss slots, miss rank, hits,
// copied], the misses in compact order. Host miss keys that do not fit are
// copied from the device (copied kKvHbmCacheMappedKeysCopied); a status not
// published there once the stream is idle, e.g. through views of different
// buffers, or out of range, is copied from the device with the miss keys
// (kKvHbmCacheMappedStatusCopied).
std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, int64_t, int64_t>
kv_hbm_cache_lookup_direct_mapped_cuda(
    const Tensor& keys,
    const Tensor& tags,
    const Tensor& cache_rows,
    const Tensor& lru,
    int64_t tick,
    const Tensor& status_host,
    const Tensor& status_device,
    int64_t sequence);

Tensor kv_hbm_cache_merge_direct_hits_cuda(
    const Tensor& miss_slots,
    const Tensor& miss_rank,
    const Tensor& backend_hits);

Tensor kv_hbm_cache_pad_output_cuda(
    const Tensor& input_rows,
    const Tensor& miss_slots,
    const Tensor& miss_rank,
    const Tensor& output_rows);

// Holds the work queued after it on the current stream of device_anchor's
// device until `ready`, one int32 in unpinned CPU memory, is set or timed out
// (fbgemm_gpu::kKvHbmCacheHostFlag*). timeout_ms after it was queued it moves a
// flag still unset to timed out and adds 1 to `timeouts`, one int64 in
// unpinned CPU memory, if given; a publishing flag holds it until it is set.
// With `timing`, three int64 in unpinned CPU memory, the wait then adds 1, the
// microseconds from its queueing to its start, and the microseconds from its
// start to its end to them, with relaxed atomics.
void kv_hbm_cache_wait_host_flag_cuda(
    const Tensor& ready,
    const Tensor& device_anchor,
    int64_t timeout_ms,
    const std::optional<Tensor>& timeouts,
    const std::optional<Tensor>& timing);

// [stream id, device index, device type] of a non-blocking stream of
// device_anchor's device that is created at the first call for that device,
// never destroyed, and not in the stream pool, so that no other code gets it.
std::vector<int64_t> kv_hbm_cache_private_stream_cuda(
    const Tensor& device_anchor);

// [rows, row_bytes] uint8 views of one pinned host allocation mapped for
// device_anchor's device: a CPU view, and a view on that device through which
// kernels read and write the host memory. Freed with the last of them.
std::tuple<Tensor, Tensor> kv_hbm_cache_mapped_rows_cuda(
    int64_t rows,
    int64_t row_bytes,
    const Tensor& device_anchor);

// One int32 flag in host memory that streams on device_anchor's device can wait
// on with kv_hbm_cache_wait_value_cuda, set to 0: the value of an HSA signal
// (hipMallocSignalMemory) on ROCm, mapped pinned memory on CUDA. Returns its
// CPU view and its device view, freed with the last of them. On ROCm it throws
// on GPUs other than gfx90a, gfx940, gfx941, gfx942 and gfx950.
std::tuple<Tensor, Tensor> kv_hbm_cache_wait_value_flag_cuda(
    const Tensor& device_anchor);

// Holds the work queued after it on the current stream of `flag`'s device
// until the flag, the device view of one from
// kv_hbm_cache_wait_value_flag_cuda, is at least 1, without a host function:
// hipStreamWaitValue32 on ROCm, cuStreamWaitValue32 on CUDA.
void kv_hbm_cache_wait_value_cuda(const Tensor& flag);

std::tuple<int64_t, int64_t, bool, bool, bool, bool> kv_hbm_cache_admit_cuda(
    const Tensor& keys,
    const Tensor& input_rows,
    const Tensor& tags,
    const Tensor& cache_rows,
    const Tensor& lru,
    const Tensor& epochs,
    const Tensor& heads,
    const Tensor& counts,
    const Tensor& next,
    const Tensor& touched,
    int64_t tick,
    int64_t generation,
    int64_t min_fused_keys);

std::tuple<int64_t, int64_t, bool, bool, bool, bool>
kv_hbm_cache_admit_direct_cuda(
    const Tensor& keys,
    const Tensor& input_rows,
    const Tensor& tags,
    const Tensor& cache_rows,
    const Tensor& lru,
    const Tensor& epochs,
    const Tensor& heads,
    const Tensor& counts,
    const Tensor& next,
    const Tensor& touched,
    const Tensor& miss_slots,
    const Tensor& miss_rank,
    const Tensor& output_rows,
    int64_t tick,
    int64_t generation,
    int64_t min_fused_keys);

namespace {

constexpr size_t kCacheMaxThreads = 512;
constexpr int32_t kCacheLocationMissing = -1;
constexpr int64_t kCacheStateInvalid = -1;

constexpr int32_t kCacheSetBits = 24;
constexpr int32_t kLFUCounterBits = 40;
static_assert(kCacheSetBits + kLFUCounterBits == 8 * sizeof(int64_t), "");

// Experiments showed that performance of lru/lxu_cache_find_uncached_kernel is
// not sensitive to grid size as long as the number thread blocks per SM is not
// too small nor too big.
constexpr int MAX_THREAD_BLOCKS_PER_SM_FOR_CACHE_KERNELS = 16;

[[maybe_unused]] int get_max_thread_blocks_for_cache_kernels_() {
  return get_device_sm_cnt_() * MAX_THREAD_BLOCKS_PER_SM_FOR_CACHE_KERNELS;
}

} // namespace

namespace fbgemm_gpu {

void lfu_update_counts_cuda(
    Tensor unique_indices,
    Tensor unique_indices_length,
    Tensor unique_indices_count,
    Tensor lfu_state);

std::pair<Tensor, Tensor> lfu_cache_find_uncached_cuda(
    Tensor unique_indices,
    Tensor unique_indices_length,
    int64_t max_indices,
    Tensor lxu_cache_state,
    Tensor lfu_state);

} // namespace fbgemm_gpu
