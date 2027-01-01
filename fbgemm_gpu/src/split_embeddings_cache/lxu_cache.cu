/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <ATen/native/cuda/SortingCommon.cuh>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include "common.cuh"
#include "fbgemm_gpu/utils/cuda_utilities.cuh"

using Tensor = at::Tensor;
using namespace fbgemm_gpu;

namespace {

// Tag of empty and invalidated ways; key -1 never matches or is admitted.
constexpr int64_t kKvHbmEmptyTag = -1;
// Ways of a set probed by one warp.
constexpr int64_t kKvHbmMaxWays = 32;

constexpr int64_t kKvDirectHit = -1;
constexpr int64_t kKvDirectBadMapping = -2;

// Row of the packed input rows for direct output position `index`;
// kKvDirectHit for a hit, and kKvDirectBadMapping for an out-of-range
// miss-slot or rank mapping, which the wrapper never passes.
__device__ __forceinline__ int64_t kv_hbm_direct_source_row(
    const int32_t* __restrict__ miss_slots,
    const int32_t* __restrict__ miss_rank,
    int64_t index,
    int64_t num_ranks,
    int64_t num_inputs) {
  const int64_t slot = miss_slots[index];
  if (slot < 0) {
    return kKvDirectHit;
  }
  if (slot >= num_ranks) {
    return kKvDirectBadMapping;
  }
  const int64_t rank = miss_rank[slot];
  return rank >= 0 && rank < num_inputs ? rank : kKvDirectBadMapping;
}

__global__
__launch_bounds__(kMaxThreads) void kv_hbm_cache_merge_direct_hits_kernel(
    const int32_t* __restrict__ miss_slots,
    const int32_t* __restrict__ miss_rank,
    const bool* __restrict__ backend_hits,
    bool* __restrict__ hits,
    int64_t num_keys,
    int64_t num_ranks,
    int64_t num_misses) {
  const int64_t first =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t index = first; index < num_keys; index += stride) {
    const auto rank = kv_hbm_direct_source_row(
        miss_slots, miss_rank, index, num_ranks, num_misses);
    hits[index] = rank == kKvDirectHit || (rank >= 0 && backend_hits[rank]);
  }
}

__device__ __forceinline__ int64_t
kv_hbm_cache_set(int64_t key, int64_t num_sets) {
  uint64_t mixed = static_cast<uint64_t>(key ^ (key >> 31));
  mixed *= 0x9E3779B97F4A7C15ULL;
  mixed ^= static_cast<uint64_t>(static_cast<int64_t>(mixed) >> 29);
  const auto remainder = static_cast<int64_t>(mixed) % num_sets;
  return remainder < 0 ? remainder + num_sets : remainder;
}

__global__ __launch_bounds__(kMaxThreads) void kv_hbm_cache_lookup_kernel(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ tags,
    const uint8_t* __restrict__ cache_rows,
    int64_t* __restrict__ lru,
    uint8_t* __restrict__ output_rows,
    bool* __restrict__ hit_mask,
    int64_t num_keys,
    int64_t num_sets,
    int64_t assoc,
    int64_t row_bytes,
    int64_t tick) {
  const auto lane = threadIdx.x;
  const int64_t first =
      static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.y;
  for (int64_t index = first; index < num_keys; index += stride) {
    const auto key = keys[index];
    const auto set = kv_hbm_cache_set(key, num_sets);
    const bool found = key != kKvHbmEmptyTag && lane < assoc &&
        tags[set * assoc + lane] == key;
    const auto bitmap = fbgemm_gpu::ballot_sync(found);
    const auto way = bitmap ? __ffsll(static_cast<long long>(bitmap)) - 1 : -1;
    if (lane == 0) {
      hit_mask[index] = way >= 0;
      if (way >= 0) {
        lru[set * assoc + way] = tick;
      }
    }
    if (way < 0) {
      continue;
    }
    const auto* source = cache_rows + (set * assoc + way) * row_bytes;
    auto* destination = output_rows + index * row_bytes;
    constexpr int64_t kVectorBytes = sizeof(uint4);
    if (row_bytes % kVectorBytes == 0 &&
        reinterpret_cast<uintptr_t>(source) % kVectorBytes == 0 &&
        reinterpret_cast<uintptr_t>(destination) % kVectorBytes == 0) {
      const auto* source_vectors = reinterpret_cast<const uint4*>(source);
      auto* destination_vectors = reinterpret_cast<uint4*>(destination);
      for (int64_t chunk = lane; chunk < row_bytes / kVectorBytes;
           chunk += blockDim.x) {
        destination_vectors[chunk] = source_vectors[chunk];
      }
    } else {
      for (int64_t byte = lane; byte < row_bytes; byte += blockDim.x) {
        destination[byte] = source[byte];
      }
    }
  }
}

constexpr int kKvAdmitWarps = 8;
constexpr int kKvDirectThreads = 256;
// The workspace of a direct lookup of this many keys stays well under its cap
// in kv_hbm_cache_lookup_direct_cuda, and its key indices and miss-table slots
// fit int32. KVHbmRowCache::lookup_direct takes at most
// --kv_hbm_cache_direct_max_keys.
constexpr int64_t kKvDirectMaxKeys = kKvHbmCacheDirectMaxKeys;
constexpr int64_t kKvDirectRowBytes = 80;
// Rowwise INT4 rows of 128 dims pad to 72 bytes; group-wise INT4 rows of 128
// dims are 80 bytes.
constexpr int64_t kKvRowwisePackedRowBytes = 72;

__device__ __forceinline__ uint64_t kv_hbm_direct_hash(int64_t key) {
  auto mixed = static_cast<uint64_t>(key ^ (key >> 31));
  mixed *= 0x9E3779B97F4A7C15ULL;
  return mixed ^ static_cast<uint64_t>(static_cast<int64_t>(mixed) >> 29);
}

__global__
__launch_bounds__(kKvDirectThreads) void kv_hbm_cache_direct_probe_kernel(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ tags,
    const uint8_t* __restrict__ cache_rows,
    int64_t* __restrict__ lru,
    uint8_t* __restrict__ output_rows,
    int32_t* __restrict__ miss_table,
    int32_t* __restrict__ miss_slots,
    int32_t* __restrict__ block_hits,
    int64_t num_keys,
    int64_t num_sets,
    int64_t assoc,
    int64_t table_mask,
    int64_t tick) {
  const auto lane = threadIdx.x % kWarpSize;
  const auto warp = threadIdx.x / kWarpSize;
  constexpr int kWarps = kKvDirectThreads / kWarpSize;
  int hits = 0;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
       index < num_keys;
       index += static_cast<int64_t>(gridDim.x) * kWarps) {
    const auto key = keys[index];
    const auto set = kv_hbm_cache_set(key, num_sets);
    const auto bitmap = fbgemm_gpu::ballot_sync(
        key != kKvHbmEmptyTag && lane < assoc &&
        tags[set * assoc + lane] == key);
    const auto way = bitmap ? __ffsll(static_cast<long long>(bitmap)) - 1 : -1;
    if (way >= 0) {
      if (lane == 0) {
        auto* stamp =
            reinterpret_cast<unsigned long long*>(lru + set * assoc + way);
        hits += atomicExch(stamp, static_cast<unsigned long long>(tick)) !=
            static_cast<unsigned long long>(tick);
        miss_slots[index] = -1;
      }
      const auto* source = reinterpret_cast<const uint4*>(
          cache_rows + (set * assoc + way) * kKvDirectRowBytes);
      auto* destination =
          reinterpret_cast<uint4*>(output_rows + index * kKvDirectRowBytes);
      for (int chunk = lane;
           chunk < static_cast<int>(kKvDirectRowBytes / sizeof(uint4));
           chunk += kWarpSize) {
        destination[chunk] = source[chunk];
      }
    } else if (lane == 0) {
      auto slot = static_cast<int32_t>(kv_hbm_direct_hash(key) & table_mask);
      while (true) {
        const auto owner =
            atomicCAS(miss_table + slot, -1, static_cast<int32_t>(index));
        if (owner == -1 || keys[owner] == key) {
          miss_slots[index] = slot;
          break;
        }
        slot = static_cast<int32_t>((slot + 1) & table_mask);
      }
    }
  }
  using Reduce =
      FBGEMM_GPU_CUB_NS_PREFIX cub::BlockReduce<int, kKvDirectThreads>;
  __shared__ typename Reduce::TempStorage temp;
  const auto total = Reduce(temp).Sum(hits);
  if (threadIdx.x == 0) {
    block_hits[blockIdx.x] = total;
  }
}

__global__
__launch_bounds__(kKvDirectThreads) void kv_hbm_cache_direct_compact_kernel(
    const int64_t* __restrict__ keys,
    const int32_t* __restrict__ miss_table,
    const int32_t* __restrict__ block_hits,
    int64_t* __restrict__ miss_keys,
    int32_t* __restrict__ compact_slots,
    int32_t* __restrict__ status,
    int64_t table_capacity,
    int64_t num_probe_blocks) {
  using Reduce =
      FBGEMM_GPU_CUB_NS_PREFIX cub::BlockReduce<int, kKvDirectThreads>;
  using Scan = FBGEMM_GPU_CUB_NS_PREFIX cub::BlockScan<int, kKvDirectThreads>;
  __shared__ union {
    typename Reduce::TempStorage reduce;
    typename Scan::TempStorage scan;
  } temp;
  __shared__ int base;
  int hits = 0;
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < num_probe_blocks;
       index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    hits += block_hits[index];
  }
  const auto total_hits = Reduce(temp.reduce).Sum(hits);
  if (threadIdx.x == 0 && total_hits != 0) {
    atomicAdd(status, total_hits);
  }
  __syncthreads();
  for (int64_t tile = static_cast<int64_t>(blockIdx.x) * blockDim.x;
       tile < table_capacity;
       tile += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const auto slot = tile + threadIdx.x;
    const auto owner = slot < table_capacity ? miss_table[slot] : -1;
    int offset;
    int count;
    Scan(temp.scan).ExclusiveSum(owner >= 0 ? 1 : 0, offset, count);
    if (threadIdx.x == 0) {
      base = count == 0 ? 0 : atomicAdd(status + 1, count);
    }
    __syncthreads();
    if (owner >= 0) {
      miss_keys[base + offset] = keys[owner];
      compact_slots[base + offset] = static_cast<int32_t>(slot);
    }
    __syncthreads();
  }
}

__global__
__launch_bounds__(kKvDirectThreads) void kv_hbm_cache_direct_rank_kernel(
    const int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ miss_rank,
    int64_t num_misses) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < num_misses;
       index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    miss_rank[sorted_slots[index]] = static_cast<int32_t>(index);
  }
}

// kv_hbm_cache_direct_compact_kernel for kv_hbm_cache_lookup_direct_mapped,
// which does not sort the misses: writes the miss keys in the order the blocks
// reach them (compact order) and, for the miss at each compact position, that
// position as the rank of its miss-table slot in miss_rank.
__global__
__launch_bounds__(kKvDirectThreads) void kv_hbm_cache_direct_compact_ranked_kernel(
    const int64_t* __restrict__ keys,
    const int32_t* __restrict__ miss_table,
    const int32_t* __restrict__ block_hits,
    int64_t* __restrict__ miss_keys,
    int32_t* __restrict__ miss_rank,
    int32_t* __restrict__ status,
    int64_t table_capacity,
    int64_t num_probe_blocks) {
  using Reduce =
      FBGEMM_GPU_CUB_NS_PREFIX cub::BlockReduce<int, kKvDirectThreads>;
  using Scan = FBGEMM_GPU_CUB_NS_PREFIX cub::BlockScan<int, kKvDirectThreads>;
  __shared__ union {
    typename Reduce::TempStorage reduce;
    typename Scan::TempStorage scan;
  } temp;
  __shared__ int base;
  int hits = 0;
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < num_probe_blocks;
       index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    hits += block_hits[index];
  }
  const auto total_hits = Reduce(temp.reduce).Sum(hits);
  if (threadIdx.x == 0 && total_hits != 0) {
    atomicAdd(status, total_hits);
  }
  __syncthreads();
  for (int64_t tile = static_cast<int64_t>(blockIdx.x) * blockDim.x;
       tile < table_capacity;
       tile += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const auto slot = tile + threadIdx.x;
    const auto owner = slot < table_capacity ? miss_table[slot] : -1;
    int offset;
    int count;
    Scan(temp.scan).ExclusiveSum(owner >= 0 ? 1 : 0, offset, count);
    if (threadIdx.x == 0) {
      base = count == 0 ? 0 : atomicAdd(status + 1, count);
    }
    __syncthreads();
    if (owner >= 0) {
      miss_keys[base + offset] = keys[owner];
      miss_rank[slot] = base + offset;
    }
    __syncthreads();
  }
}

// Words of the mapped status of kv_hbm_cache_lookup_direct_mapped: the
// sequence number its publish kernel writes last, the hits, the misses, and
// then the miss keys when they fit.
constexpr int64_t kKvMappedSequence = 0;
constexpr int64_t kKvMappedHits = 1;
constexpr int64_t kKvMappedMisses = 2;
constexpr int64_t kKvMappedHeader = kKvHbmCacheMappedStatusHeaderWords;

// One block. Copies the [hits, misses] status and, when they fit in
// `capacity`, the miss keys to the mapped status, then publishes `sequence`.
// Every thread fences its writes at system scope before the barrier, and
// thread 0 then writes the sequence with system-scope release semantics, so a
// host thread that reads the sequence with acquire semantics reads everything
// written before it.
__global__
__launch_bounds__(kKvDirectThreads) void kv_hbm_cache_direct_publish_kernel(
    const int64_t* __restrict__ miss_keys,
    const int32_t* __restrict__ status,
    int64_t* mapped,
    int64_t capacity,
    int64_t sequence) {
  const int64_t misses = status[1];
  if (misses <= capacity) {
    for (int64_t index = threadIdx.x; index < misses; index += blockDim.x) {
      mapped[kKvMappedHeader + index] = miss_keys[index];
    }
  }
  if (threadIdx.x == 0) {
    mapped[kKvMappedHits] = status[0];
    mapped[kKvMappedMisses] = misses;
  }
#ifdef USE_ROCM
  // Release only: the kernel reads nothing after the fences, so it skips the
  // L2 invalidate that the acquire half of __threadfence_system adds on gfx94x
  // and gfx950.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
  __syncthreads();
  if (threadIdx.x == 0) {
#if defined(__gfx1250__) ||                                      \
    (!defined(__HIP_DEVICE_COMPILE__) && defined(HIP_VERSION) && \
     HIP_VERSION >= 71800000)
    __scoped_atomic_store_n(
        mapped + kKvMappedSequence,
        sequence,
        __ATOMIC_RELEASE,
        __MEMORY_SCOPE_SYSTEM);
#else
    __hip_atomic_store(
        mapped + kKvMappedSequence,
        sequence,
        __ATOMIC_RELEASE,
        __HIP_MEMORY_SCOPE_SYSTEM);
#endif
  }
#else
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    *reinterpret_cast<volatile int64_t*>(mapped + kKvMappedSequence) = sequence;
  }
#endif
}

__device__ __forceinline__ void kv_hbm_copy_packed_row(
    const uint8_t* source,
    uint8_t* destination,
    int64_t packed_row_bytes,
    int lane,
    int lanes) {
  if (reinterpret_cast<uintptr_t>(source) % sizeof(uint2) == 0 &&
      reinterpret_cast<uintptr_t>(destination) % sizeof(uint2) == 0) {
    const auto* source_vectors = reinterpret_cast<const uint2*>(source);
    auto* destination_vectors = reinterpret_cast<uint2*>(destination);
    for (int chunk = lane;
         chunk < static_cast<int>(kKvDirectRowBytes / sizeof(uint2));
         chunk += lanes) {
      destination_vectors[chunk] =
          chunk < static_cast<int>(packed_row_bytes / sizeof(uint2))
          ? source_vectors[chunk]
          : make_uint2(0, 0);
    }
  } else {
    for (int byte = lane; byte < kKvDirectRowBytes; byte += lanes) {
      destination[byte] = byte < packed_row_bytes ? source[byte] : 0;
    }
  }
}

// Fills direct output row `index` with its miss row, unless it is a hit. A
// bad mapping gets a zero row, as for an absent id.
__device__ __forceinline__ void kv_hbm_write_direct_output(
    const uint8_t* __restrict__ input_rows,
    const int32_t* __restrict__ miss_slots,
    const int32_t* __restrict__ miss_rank,
    uint8_t* __restrict__ output_rows,
    int64_t index,
    int64_t num_ranks,
    int64_t num_inputs,
    int64_t packed_row_bytes,
    int lane,
    int lanes) {
  const auto source = kv_hbm_direct_source_row(
      miss_slots, miss_rank, index, num_ranks, num_inputs);
  auto* destination = output_rows + index * kKvDirectRowBytes;
  if (source >= 0) {
    kv_hbm_copy_packed_row(
        input_rows + source * packed_row_bytes,
        destination,
        packed_row_bytes,
        lane,
        lanes);
  } else if (source == kKvDirectBadMapping) {
    for (int byte = lane; byte < kKvDirectRowBytes; byte += lanes) {
      destination[byte] = 0;
    }
  }
}

__global__
__launch_bounds__(32 * kKvAdmitWarps) void kv_hbm_cache_pad_output_kernel(
    const uint8_t* __restrict__ input_rows,
    const int32_t* __restrict__ miss_slots,
    const int32_t* __restrict__ miss_rank,
    uint8_t* __restrict__ padded_rows,
    uint8_t* __restrict__ output_rows,
    int64_t num_misses,
    int64_t num_outputs,
    int64_t num_ranks,
    int64_t packed_row_bytes,
    int64_t padding_blocks) {
  const auto lane = threadIdx.x;
  const auto warp = threadIdx.y;
  if (blockIdx.x < padding_blocks) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.y + warp;
         index < num_misses;
         index += padding_blocks * blockDim.y) {
      kv_hbm_copy_packed_row(
          input_rows + index * packed_row_bytes,
          padded_rows + index * kKvDirectRowBytes,
          packed_row_bytes,
          lane,
          blockDim.x);
    }
  } else {
    const auto output_blocks = gridDim.x - padding_blocks;
    for (int64_t index =
             (static_cast<int64_t>(blockIdx.x) - padding_blocks) * blockDim.y +
             warp;
         index < num_outputs;
         index += output_blocks * blockDim.y) {
      kv_hbm_write_direct_output(
          input_rows,
          miss_slots,
          miss_rank,
          output_rows,
          index,
          num_ranks,
          num_misses,
          packed_row_bytes,
          lane,
          blockDim.x);
    }
  }
}

constexpr int kKvAdmitRows = 4;
constexpr int kKvAdmitCandidates = 128;
constexpr int kKvAdmitAbsent = 0;
constexpr int kKvAdmitTouched = 1;
constexpr int kKvAdmitAccepted = 2;
constexpr int kKvAdmitOverflow = 3;

__device__ __forceinline__ void kv_hbm_lru_compare_swap(
    int64_t* recency,
    int64_t* ways,
    bool* valid,
    unsigned int first,
    unsigned int second,
    bool direction) {
  const auto less = at::native::LTOp<int64_t, true>();
  const bool swap =
      (less(recency[first], recency[second]) && valid[first]) || !valid[second];
  if (swap == direction) {
    const auto key = recency[first];
    recency[first] = recency[second];
    recency[second] = key;
    const auto way = ways[first];
    ways[first] = ways[second];
    ways[second] = way;
    const auto is_valid = valid[first];
    valid[first] = valid[second];
    valid[second] = is_valid;
  }
}

// Matches ATen's 32-element bitonic compare-exchange network.
__device__ __forceinline__ void
kv_hbm_sort_lru(int64_t* recency, int64_t* ways, bool* valid) {
#pragma unroll
  for (unsigned int size = 2; size < 32; size *= 2) {
    const bool direction = (threadIdx.x & (size / 2)) != 0;
#pragma unroll
    for (unsigned int stride = size / 2; stride > 0; stride /= 2) {
      __syncthreads();
      const unsigned int first = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
      kv_hbm_lru_compare_swap(
          recency, ways, valid, first, first + stride, direction);
    }
  }
#pragma unroll
  for (unsigned int stride = 16; stride > 0; stride /= 2) {
    __syncthreads();
    const unsigned int first = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
    kv_hbm_lru_compare_swap(recency, ways, valid, first, first + stride, false);
  }
  __syncthreads();
}

__device__ bool kv_hbm_prepare_admission_set(
    int64_t set,
    int64_t generation,
    int64_t* epochs,
    int32_t* heads,
    int32_t* counts) {
  auto* epoch = reinterpret_cast<unsigned long long*>(epochs + set);
  const auto busy = static_cast<unsigned long long>(generation) * 2;
  const auto ready = busy + 1;
  auto observed = atomicAdd(epoch, 0ULL);
  while (observed != ready) {
    if (observed != busy && atomicCAS(epoch, observed, busy) == observed) {
      heads[set] = -1;
      counts[set] = 0;
      __threadfence();
      atomicExch(epoch, ready);
      return true;
    }
    observed = atomicAdd(epoch, 0ULL);
  }
  return false;
}

__global__
__launch_bounds__(kWarpSize* kKvAdmitWarps) void kv_hbm_cache_admission_probe_kernel(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ tags,
    int64_t* __restrict__ epochs,
    int32_t* __restrict__ heads,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ next,
    int32_t* __restrict__ touched,
    int32_t* __restrict__ status,
    int64_t num_keys,
    int64_t num_sets,
    int64_t assoc,
    int64_t generation) {
  __shared__ int first[kKvAdmitWarps];
  __shared__ int absent[kKvAdmitWarps];
  __shared__ int accepted[kKvAdmitWarps];
  __shared__ int overflow[kKvAdmitWarps];
  __shared__ int touched_base;
  const auto lane = threadIdx.x;
  const auto warp = threadIdx.y;
  const int64_t num_tiles = div_round_up(num_keys, kKvAdmitWarps);
  for (int64_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const int64_t index = tile * kKvAdmitWarps + warp;
    const bool in_range = index < num_keys;
    const auto key = in_range ? keys[index] : 0;
    const bool valid = in_range && key != kKvHbmEmptyTag;
    const auto set = kv_hbm_cache_set(key, num_sets);
    const bool found = valid && lane < assoc && tags[set * assoc + lane] == key;
    const bool missing = valid && fbgemm_gpu::ballot_sync(found) == 0;
    if (lane == 0) {
      first[warp] = 0;
      absent[warp] = 0;
      accepted[warp] = 0;
      overflow[warp] = 0;
      if (missing) {
        first[warp] = kv_hbm_prepare_admission_set(
            set, generation, epochs, heads, counts);
        const auto rank = atomicAdd(counts + set, 1);
        const auto predecessor =
            atomicExch(heads + set, static_cast<int32_t>(index));
        next[index] = predecessor;
        absent[warp] = 1;
        accepted[warp] = rank < assoc;
        overflow[warp] = rank >= kKvAdmitCandidates;
      }
    }
    __syncthreads();
    if (lane == 0 && warp == 0) {
      int first_total = 0;
      int absent_total = 0;
      int accepted_total = 0;
      int overflow_total = 0;
      for (int i = 0; i < kKvAdmitWarps; ++i) {
        first_total += first[i];
        absent_total += absent[i];
        accepted_total += accepted[i];
        overflow_total |= overflow[i];
      }
      touched_base = atomicAdd(status + kKvAdmitTouched, first_total);
      atomicAdd(status + kKvAdmitAbsent, absent_total);
      atomicAdd(status + kKvAdmitAccepted, accepted_total);
      if (overflow_total) {
        atomicExch(status + kKvAdmitOverflow, 1);
      }
    }
    __syncthreads();
    if (lane == 0 && first[warp]) {
      int offset = 0;
      for (int i = 0; i < static_cast<int>(warp); ++i) {
        offset += first[i];
      }
      touched[touched_base + offset] = static_cast<int32_t>(set);
    }
    __syncthreads();
  }
}

template <bool DirectOutput>
__global__
__launch_bounds__(16 * kKvAdmitRows) void kv_hbm_cache_admission_write_kernel(
    const int64_t* __restrict__ keys,
    const uint8_t* __restrict__ input_rows,
    int64_t* __restrict__ tags,
    uint8_t* __restrict__ cache_rows,
    int64_t* __restrict__ lru,
    const int32_t* __restrict__ heads,
    const int32_t* __restrict__ next,
    const int32_t* __restrict__ touched,
    int64_t num_touched,
    int64_t assoc,
    int64_t row_bytes,
    int64_t tick,
    const int32_t* __restrict__ miss_slots,
    const int32_t* __restrict__ miss_rank,
    uint8_t* __restrict__ output_rows,
    int64_t num_outputs,
    int64_t num_ranks,
    int64_t num_inputs,
    int64_t packed_row_bytes,
    int64_t cache_blocks) {
  __shared__ int32_t candidates[kKvAdmitRows][32];
  __shared__ int candidate_count[kKvAdmitRows];
  __shared__ int64_t recency[kKvAdmitRows][32];
  __shared__ int64_t ways[kKvAdmitRows][32];
  __shared__ bool valid_ways[kKvAdmitRows][32];
  const auto lane = threadIdx.x;
  const auto row = threadIdx.y;
  if constexpr (DirectOutput) {
    if (blockIdx.x >= cache_blocks) {
      const auto output_blocks = gridDim.x - cache_blocks;
      for (int64_t index =
               (static_cast<int64_t>(blockIdx.x) - cache_blocks) * blockDim.y +
               row;
           index < num_outputs;
           index += output_blocks * blockDim.y) {
        kv_hbm_write_direct_output(
            input_rows,
            miss_slots,
            miss_rank,
            output_rows,
            index,
            num_ranks,
            num_inputs,
            packed_row_bytes,
            lane,
            blockDim.x);
      }
      return;
    }
  }
  const int64_t num_tiles = div_round_up(num_touched, kKvAdmitRows);
  for (int64_t tile = blockIdx.x; tile < num_tiles; tile += cache_blocks) {
    const int64_t index = tile * kKvAdmitRows + row;
    const bool row_valid = index < num_touched;
    const int64_t set = row_valid ? touched[index] : 0;
    if (lane == 0) {
      int count = 0;
      auto node = row_valid ? heads[set] : -1;
      for (int visited = 0; node >= 0 && visited < kKvAdmitCandidates;
           ++visited) {
        if (count < assoc || node < candidates[row][assoc - 1]) {
          int position = count < assoc ? count++ : assoc - 1;
          while (position > 0 && candidates[row][position - 1] > node) {
            candidates[row][position] = candidates[row][position - 1];
            --position;
          }
          candidates[row][position] = node;
        }
        node = next[node];
      }
      candidate_count[row] = count;
    }
    for (int i = 0; i < 2; ++i) {
      const auto way = lane + i * blockDim.x;
      const bool valid = row_valid && way < assoc;
      recency[row][way] = valid ? lru[set * assoc + way] : 0;
      ways[row][way] = valid ? way : 0;
      valid_ways[row][way] = valid;
    }
    kv_hbm_sort_lru(recency[row], ways[row], valid_ways[row]);
    for (int rank = 0; rank < candidate_count[row]; ++rank) {
      const auto source_index = candidates[row][rank];
      const auto slot = set * assoc + ways[row][rank];
      const auto* source = input_rows +
          static_cast<int64_t>(source_index) *
              (DirectOutput ? packed_row_bytes : row_bytes);
      auto* destination = cache_rows + slot * row_bytes;
      constexpr int64_t kVectorBytes = sizeof(uint4);
      if constexpr (DirectOutput) {
        kv_hbm_copy_packed_row(
            source, destination, packed_row_bytes, lane, blockDim.x);
      } else {
        if (row_bytes % kVectorBytes == 0 &&
            reinterpret_cast<uintptr_t>(source) % kVectorBytes == 0 &&
            reinterpret_cast<uintptr_t>(destination) % kVectorBytes == 0) {
          const auto* source_vectors = reinterpret_cast<const uint4*>(source);
          auto* destination_vectors = reinterpret_cast<uint4*>(destination);
          for (int64_t chunk = lane; chunk < row_bytes / kVectorBytes;
               chunk += blockDim.x) {
            destination_vectors[chunk] = source_vectors[chunk];
          }
        } else {
          for (int64_t byte = lane; byte < row_bytes; byte += blockDim.x) {
            destination[byte] = source[byte];
          }
        }
      }
      if (lane == 0) {
        tags[slot] = keys[source_index];
        lru[slot] = tick;
      }
    }
    __syncthreads();
  }
}

} // namespace

DLL_PUBLIC std::tuple<Tensor, Tensor> kv_hbm_cache_lookup_cuda(
    const Tensor& unique_keys,
    const Tensor& tags,
    const Tensor& cache_rows,
    const Tensor& lru,
    int64_t tick) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(unique_keys, tags, cache_rows, lru);
  TORCH_CHECK(
      unique_keys.dim() == 1 && unique_keys.scalar_type() == at::kLong &&
          unique_keys.is_contiguous(),
      "KV HBM keys must be contiguous one-dimensional int64 data");
  TORCH_CHECK(
      tags.dim() == 2 && tags.scalar_type() == at::kLong &&
          tags.is_contiguous() && tags.size(0) > 0 && tags.size(1) > 0 &&
          tags.size(1) <= kKvHbmMaxWays,
      "KV HBM tags must be contiguous int64 data with 1 to 32 ways");
  TORCH_CHECK(
      lru.sizes() == tags.sizes() && lru.scalar_type() == at::kLong &&
          lru.is_contiguous(),
      "KV HBM LRU data must match the tags");
  TORCH_CHECK(
      cache_rows.dim() == 2 && cache_rows.scalar_type() == at::kByte &&
          cache_rows.is_contiguous() &&
          cache_rows.size(0) == tags.size(0) * tags.size(1),
      "KV HBM rows must be contiguous uint8 data matching the cache capacity");
  CUDA_DEVICE_GUARD(unique_keys);
  const auto num_keys = unique_keys.numel();
  const auto row_bytes = cache_rows.size(1);
  auto output_rows = at::empty({num_keys, row_bytes}, cache_rows.options());
  auto hit_mask = at::empty({num_keys}, unique_keys.options().dtype(at::kBool));
  if (num_keys == 0) {
    return {output_rows, hit_mask};
  }
  const auto warps_per_block = kMaxThreads / kWarpSizeHost();
  const dim3 blocks(
      std::min<int64_t>(
          div_round_up(num_keys, warps_per_block),
          get_max_thread_blocks_for_cache_kernels_()));
  FBGEMM_LAUNCH_KERNEL(
      kv_hbm_cache_lookup_kernel,
      blocks,
      dim3(kWarpSizeHost(), warps_per_block),
      0,
      at::cuda::getCurrentCUDAStream(),
      unique_keys.const_data_ptr<int64_t>(),
      tags.const_data_ptr<int64_t>(),
      cache_rows.const_data_ptr<uint8_t>(),
      lru.data_ptr<int64_t>(),
      output_rows.data_ptr<uint8_t>(),
      hit_mask.data_ptr<bool>(),
      num_keys,
      tags.size(0),
      tags.size(1),
      row_bytes,
      tick);
  return {output_rows, hit_mask};
}

DLL_PUBLIC std::tuple<Tensor, Tensor, Tensor, Tensor, int64_t>
kv_hbm_cache_lookup_direct_cuda(
    const Tensor& keys,
    const Tensor& tags,
    const Tensor& cache_rows,
    const Tensor& lru,
    int64_t tick) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(keys, tags, cache_rows, lru);
  TORCH_CHECK(
      keys.dim() == 1 && keys.scalar_type() == at::kLong &&
          keys.is_contiguous() && keys.numel() <= kKvDirectMaxKeys,
      "KV HBM direct keys must be contiguous int64 data with at most 1M keys");
  TORCH_CHECK(
      tags.dim() == 2 && tags.scalar_type() == at::kLong &&
          tags.is_contiguous() && tags.size(0) > 0 && tags.size(1) > 0 &&
          tags.size(1) <= kKvHbmMaxWays,
      "KV HBM direct tags must be contiguous int64 data with 1 to 32 ways");
  TORCH_CHECK(
      lru.sizes() == tags.sizes() && lru.scalar_type() == at::kLong &&
          lru.is_contiguous(),
      "KV HBM direct LRU data must match the tags");
  TORCH_CHECK(
      cache_rows.dim() == 2 && cache_rows.scalar_type() == at::kByte &&
          cache_rows.is_contiguous() && cache_rows.size(0) == tags.numel() &&
          cache_rows.size(1) == kKvDirectRowBytes &&
          reinterpret_cast<uintptr_t>(cache_rows.const_data_ptr<uint8_t>()) %
                  sizeof(uint4) ==
              0,
      "KV HBM direct rows must be 16-byte-aligned contiguous uint8 80-byte rows");
  CUDA_DEVICE_GUARD(keys);
  const auto num_keys = keys.numel();
  auto output_rows =
      at::empty({num_keys, kKvDirectRowBytes}, cache_rows.options());
  auto miss_slots = at::empty({num_keys}, keys.options().dtype(at::kInt));
  if (num_keys == 0) {
    return {
        output_rows,
        at::empty({0}, keys.options()),
        miss_slots,
        at::empty({0}, keys.options().dtype(at::kInt)),
        0};
  }
  int64_t table_capacity = 1;
  while (table_capacity < 2 * num_keys) {
    table_capacity *= 2;
  }
  const auto probe_blocks = std::min<int64_t>(
      div_round_up(num_keys, kKvDirectThreads / kWarpSizeHost()),
      get_max_thread_blocks_for_cache_kernels_());
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto miss_keys_in = at::empty({num_keys}, keys.options());
  auto miss_keys_out = at::empty({num_keys}, keys.options());
  auto compact_slots = at::empty({num_keys}, keys.options().dtype(at::kInt));
  auto sorted_slots = at::empty({num_keys}, keys.options().dtype(at::kInt));
  size_t sort_bytes = 0;
  AT_CUDA_CHECK(
      FBGEMM_GPU_CUB_NS_PREFIX cub::DeviceRadixSort::SortPairs(
          nullptr,
          sort_bytes,
          miss_keys_in.const_data_ptr<int64_t>(),
          miss_keys_out.data_ptr<int64_t>(),
          compact_slots.const_data_ptr<int32_t>(),
          sorted_slots.data_ptr<int32_t>(),
          num_keys,
          0,
          64,
          stream));
  constexpr int64_t kMaxScratchBytes = 128 * 1024 * 1024;
  TORCH_CHECK(
      sort_bytes + 8 * table_capacity + 28 * num_keys + 4 * probe_blocks + 8 <=
          kMaxScratchBytes,
      "KV HBM direct workspace exceeds 128 MiB");
  auto sort_temp = at::empty(
      {static_cast<int64_t>(sort_bytes)}, keys.options().dtype(at::kByte));
  auto miss_table =
      at::full({table_capacity}, -1, keys.options().dtype(at::kInt));
  auto miss_rank = at::empty({table_capacity}, keys.options().dtype(at::kInt));
  auto block_hits = at::empty({probe_blocks}, keys.options().dtype(at::kInt));
  auto status = at::zeros({2}, keys.options().dtype(at::kInt));
  auto status_cpu = at::empty(
      {2},
      at::TensorOptions().device(at::kCPU).dtype(at::kInt).pinned_memory(true));
  FBGEMM_LAUNCH_KERNEL(
      kv_hbm_cache_direct_probe_kernel,
      dim3(probe_blocks),
      dim3(kKvDirectThreads),
      0,
      stream,
      keys.const_data_ptr<int64_t>(),
      tags.const_data_ptr<int64_t>(),
      cache_rows.const_data_ptr<uint8_t>(),
      lru.data_ptr<int64_t>(),
      output_rows.data_ptr<uint8_t>(),
      miss_table.data_ptr<int32_t>(),
      miss_slots.data_ptr<int32_t>(),
      block_hits.data_ptr<int32_t>(),
      num_keys,
      tags.size(0),
      tags.size(1),
      table_capacity - 1,
      tick);
  const auto compact_blocks = std::min<int64_t>(
      div_round_up(table_capacity, kKvDirectThreads),
      get_max_thread_blocks_for_cache_kernels_());
  FBGEMM_LAUNCH_KERNEL(
      kv_hbm_cache_direct_compact_kernel,
      dim3(compact_blocks),
      dim3(kKvDirectThreads),
      0,
      stream,
      keys.const_data_ptr<int64_t>(),
      miss_table.const_data_ptr<int32_t>(),
      block_hits.const_data_ptr<int32_t>(),
      miss_keys_in.data_ptr<int64_t>(),
      compact_slots.data_ptr<int32_t>(),
      status.data_ptr<int32_t>(),
      table_capacity,
      probe_blocks);
  AT_CUDA_CHECK(cudaMemcpyAsync(
      status_cpu.data_ptr<int32_t>(),
      status.const_data_ptr<int32_t>(),
      2 * sizeof(int32_t),
      cudaMemcpyDeviceToHost,
      stream));
  AT_CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto* observed = status_cpu.const_data_ptr<int32_t>();
  const auto num_misses = observed[1];
  if (num_misses > 0) {
    AT_CUDA_CHECK(
        FBGEMM_GPU_CUB_NS_PREFIX cub::DeviceRadixSort::SortPairs(
            sort_temp.data_ptr<uint8_t>(),
            sort_bytes,
            miss_keys_in.const_data_ptr<int64_t>(),
            miss_keys_out.data_ptr<int64_t>(),
            compact_slots.const_data_ptr<int32_t>(),
            sorted_slots.data_ptr<int32_t>(),
            num_misses,
            0,
            64,
            stream));
    FBGEMM_LAUNCH_KERNEL(
        kv_hbm_cache_direct_rank_kernel,
        dim3(
            std::min<int64_t>(
                div_round_up(num_misses, kKvDirectThreads),
                get_max_thread_blocks_for_cache_kernels_())),
        dim3(kKvDirectThreads),
        0,
        stream,
        sorted_slots.const_data_ptr<int32_t>(),
        miss_rank.data_ptr<int32_t>(),
        num_misses);
  }
  return {
      output_rows,
      miss_keys_out.narrow(0, 0, num_misses),
      miss_slots,
      miss_rank,
      observed[0]};
}

namespace {

// Polls the sequence word of a mapped status until it holds `sequence`,
// spinning for 50 us and then yielding between polls, without any CUDA call
// and without sleeping, so it sees the sequence as soon as a spinning stream
// sync would. Every 100 ms it queries the stream instead: a failed stream
// throws, and once the stream is idle its kernels have run, so a sequence
// still missing then was not published there. Returns whether it was.
bool kv_hbm_wait_for_mapped_sequence(
    const int64_t* sequence_word,
    int64_t sequence,
    const at::cuda::CUDAStream& stream) {
  using Clock = std::chrono::steady_clock;
  constexpr auto kSpin = std::chrono::microseconds(50);
  constexpr auto kQueryInterval = std::chrono::milliseconds(100);
  const auto published = [&] {
    return __atomic_load_n(sequence_word, __ATOMIC_ACQUIRE) == sequence;
  };
  const auto start = Clock::now();
  auto next_query = start + kQueryInterval;
  while (!published()) {
    const auto now = Clock::now();
    if (now >= next_query) {
      if (stream.query()) {
        return published();
      }
      next_query = now + kQueryInterval;
    }
    if (now - start >= kSpin) {
      std::this_thread::yield();
    }
  }
  return true;
}

} // namespace

// The lookup of kv_hbm_cache_lookup_direct_cuda, except that the status and
// miss keys reach the host through the mapped status, which the last kernel
// publishes under `sequence` and the host polls for, instead of a copy and a
// stream sync, and that the misses stay in compact order instead of being
// sorted. A status that is not there once the stream is idle, or that is out of
// range, is copied from the device instead, with the miss keys.
DLL_PUBLIC std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, int64_t, int64_t>
kv_hbm_cache_lookup_direct_mapped_cuda(
    const Tensor& keys,
    const Tensor& tags,
    const Tensor& cache_rows,
    const Tensor& lru,
    int64_t tick,
    const Tensor& status_host,
    const Tensor& status_device,
    int64_t sequence) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(keys, tags, cache_rows, lru);
  TORCH_CHECK(
      keys.dim() == 1 && keys.scalar_type() == at::kLong &&
          keys.is_contiguous() && keys.numel() <= kKvDirectMaxKeys,
      "KV HBM direct keys must be contiguous int64 data with at most 1M keys");
  TORCH_CHECK(
      tags.dim() == 2 && tags.scalar_type() == at::kLong &&
          tags.is_contiguous() && tags.size(0) > 0 && tags.size(1) > 0 &&
          tags.size(1) <= kKvHbmMaxWays,
      "KV HBM direct tags must be contiguous int64 data with 1 to 32 ways");
  TORCH_CHECK(
      lru.sizes() == tags.sizes() && lru.scalar_type() == at::kLong &&
          lru.is_contiguous(),
      "KV HBM direct LRU data must match the tags");
  TORCH_CHECK(
      cache_rows.dim() == 2 && cache_rows.scalar_type() == at::kByte &&
          cache_rows.is_contiguous() && cache_rows.size(0) == tags.numel() &&
          cache_rows.size(1) == kKvDirectRowBytes &&
          reinterpret_cast<uintptr_t>(cache_rows.const_data_ptr<uint8_t>()) %
                  sizeof(uint4) ==
              0,
      "KV HBM direct rows must be 16-byte-aligned contiguous uint8 80-byte rows");
  TORCH_CHECK(
      status_host.is_cpu() && status_host.dim() == 1 &&
          status_host.scalar_type() == at::kLong &&
          status_host.is_contiguous() &&
          status_host.numel() >= kKvMappedHeader &&
          status_device.device() == keys.device() && status_device.dim() == 1 &&
          status_device.scalar_type() == at::kLong &&
          status_device.is_contiguous() &&
          status_device.numel() == status_host.numel(),
      "KV HBM mapped status must be contiguous CPU and device int64 views of "
      "one mapped buffer of at least 3 words, on the keys' device");
  auto* mapped = status_host.data_ptr<int64_t>();
  TORCH_CHECK(
      sequence > 0 &&
          __atomic_load_n(mapped + kKvMappedSequence, __ATOMIC_ACQUIRE) !=
              sequence,
      "KV HBM mapped status sequence ",
      sequence,
      " must be positive and not yet published there");
  CUDA_DEVICE_GUARD(keys);
  const auto num_keys = keys.numel();
  auto output_rows =
      at::empty({num_keys, kKvDirectRowBytes}, cache_rows.options());
  auto miss_slots = at::empty({num_keys}, keys.options().dtype(at::kInt));
  if (num_keys == 0) {
    return {
        output_rows,
        at::empty({0}, keys.options()),
        at::empty({0}, at::kLong),
        miss_slots,
        at::empty({0}, keys.options().dtype(at::kInt)),
        0,
        kKvHbmCacheMappedFromBuffer};
  }
  int64_t table_capacity = 1;
  while (table_capacity < 2 * num_keys) {
    table_capacity *= 2;
  }
  const auto probe_blocks = std::min<int64_t>(
      div_round_up(num_keys, kKvDirectThreads / kWarpSizeHost()),
      get_max_thread_blocks_for_cache_kernels_());
  constexpr int64_t kMaxScratchBytes = 128 * 1024 * 1024;
  TORCH_CHECK(
      8 * table_capacity + 12 * num_keys + 4 * probe_blocks + 8 <=
          kMaxScratchBytes,
      "KV HBM direct workspace exceeds 128 MiB");
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto miss_keys = at::empty({num_keys}, keys.options());
  auto miss_table =
      at::full({table_capacity}, -1, keys.options().dtype(at::kInt));
  auto miss_rank = at::empty({table_capacity}, keys.options().dtype(at::kInt));
  auto block_hits = at::empty({probe_blocks}, keys.options().dtype(at::kInt));
  auto status = at::zeros({2}, keys.options().dtype(at::kInt));
  FBGEMM_LAUNCH_KERNEL(
      kv_hbm_cache_direct_probe_kernel,
      dim3(probe_blocks),
      dim3(kKvDirectThreads),
      0,
      stream,
      keys.const_data_ptr<int64_t>(),
      tags.const_data_ptr<int64_t>(),
      cache_rows.const_data_ptr<uint8_t>(),
      lru.data_ptr<int64_t>(),
      output_rows.data_ptr<uint8_t>(),
      miss_table.data_ptr<int32_t>(),
      miss_slots.data_ptr<int32_t>(),
      block_hits.data_ptr<int32_t>(),
      num_keys,
      tags.size(0),
      tags.size(1),
      table_capacity - 1,
      tick);
  const auto compact_blocks = std::min<int64_t>(
      div_round_up(table_capacity, kKvDirectThreads),
      get_max_thread_blocks_for_cache_kernels_());
  FBGEMM_LAUNCH_KERNEL(
      kv_hbm_cache_direct_compact_ranked_kernel,
      dim3(compact_blocks),
      dim3(kKvDirectThreads),
      0,
      stream,
      keys.const_data_ptr<int64_t>(),
      miss_table.const_data_ptr<int32_t>(),
      block_hits.const_data_ptr<int32_t>(),
      miss_keys.data_ptr<int64_t>(),
      miss_rank.data_ptr<int32_t>(),
      status.data_ptr<int32_t>(),
      table_capacity,
      probe_blocks);
  const auto capacity = status_host.numel() - kKvMappedHeader;
  FBGEMM_LAUNCH_KERNEL(
      kv_hbm_cache_direct_publish_kernel,
      dim3(1),
      dim3(kKvDirectThreads),
      0,
      stream,
      miss_keys.const_data_ptr<int64_t>(),
      status.const_data_ptr<int32_t>(),
      status_device.data_ptr<int64_t>(),
      capacity,
      sequence);
  // The publish kernel runs after the probe kernel, the only one on the cache
  // tensors, so the poll returns only after that kernel, as a stream sync
  // would.
  const bool published = kv_hbm_wait_for_mapped_sequence(
      mapped + kKvMappedSequence, sequence, stream);
  int64_t hits = published ? mapped[kKvMappedHits] : 0;
  int64_t misses = published ? mapped[kKvMappedMisses] : -1;
  if (misses < 0 || misses > num_keys) {
    // Not published as the publish kernel writes it, e.g. through views of
    // different buffers: the status and miss keys are copied from the device,
    // as kv_hbm_cache_lookup_direct_cuda copies its status. The copies wait for
    // the stream.
    const auto observed = status.to(at::kCPU);
    hits = observed.const_data_ptr<int32_t>()[0];
    misses = observed.const_data_ptr<int32_t>()[1];
    TORCH_CHECK(
        misses >= 0 && misses <= num_keys,
        "KV HBM direct lookup found ",
        misses,
        " misses of ",
        num_keys,
        " keys");
    miss_keys = miss_keys.narrow(0, 0, misses);
    return {
        output_rows,
        miss_keys,
        miss_keys.to(at::kCPU),
        miss_slots,
        miss_rank,
        hits,
        kKvHbmCacheMappedStatusCopied};
  }
  miss_keys = miss_keys.narrow(0, 0, misses);
  if (misses > capacity) {
    return {
        output_rows,
        miss_keys,
        miss_keys.to(at::kCPU),
        miss_slots,
        miss_rank,
        hits,
        kKvHbmCacheMappedKeysCopied};
  }
  auto miss_keys_cpu = at::empty({misses}, at::kLong);
  if (misses > 0) {
    std::memcpy(
        miss_keys_cpu.data_ptr<int64_t>(),
        mapped + kKvMappedHeader,
        misses * sizeof(int64_t));
  }
  return {
      output_rows,
      miss_keys,
      miss_keys_cpu,
      miss_slots,
      miss_rank,
      hits,
      kKvHbmCacheMappedFromBuffer};
}

namespace {

void kv_hbm_check_direct_output(
    const Tensor& input_rows,
    const Tensor& miss_slots,
    const Tensor& miss_rank,
    const Tensor& output_rows) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
      input_rows, miss_slots, miss_rank, output_rows);
  TORCH_CHECK(
      input_rows.dim() == 2 && input_rows.scalar_type() == at::kByte &&
          input_rows.is_contiguous() &&
          (input_rows.size(1) == kKvRowwisePackedRowBytes ||
           input_rows.size(1) == kKvDirectRowBytes) &&
          output_rows.dim() == 2 && output_rows.scalar_type() == at::kByte &&
          output_rows.is_contiguous() &&
          output_rows.size(1) == kKvDirectRowBytes &&
          output_rows.size(0) >= input_rows.size(0) && miss_slots.dim() == 1 &&
          miss_slots.scalar_type() == at::kInt && miss_slots.is_contiguous() &&
          miss_slots.numel() == output_rows.size(0) && miss_rank.dim() == 1 &&
          miss_rank.scalar_type() == at::kInt && miss_rank.is_contiguous() &&
          miss_rank.numel() >= input_rows.size(0),
      "KV HBM direct output requires packed 72- or 80-byte rows, 80-byte "
      "output rows, and int32 miss-slot and rank mappings");
}

} // namespace

DLL_PUBLIC Tensor kv_hbm_cache_merge_direct_hits_cuda(
    const Tensor& miss_slots,
    const Tensor& miss_rank,
    const Tensor& backend_hits) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(miss_slots, miss_rank, backend_hits);
  TORCH_CHECK(
      miss_slots.dim() == 1 && miss_slots.scalar_type() == at::kInt &&
          miss_slots.is_contiguous() && miss_rank.dim() == 1 &&
          miss_rank.scalar_type() == at::kInt && miss_rank.is_contiguous() &&
          backend_hits.dim() == 1 && backend_hits.scalar_type() == at::kBool &&
          backend_hits.is_contiguous(),
      "KV HBM hit merge requires int32 miss-slot and rank mappings and bool backend hits");
  CUDA_DEVICE_GUARD(miss_slots);
  const auto num_keys = miss_slots.numel();
  auto hits = at::empty({num_keys}, backend_hits.options());
  if (num_keys == 0) {
    return hits;
  }
  const auto blocks = std::min<int64_t>(
      div_round_up(num_keys, kMaxThreads),
      get_max_thread_blocks_for_cache_kernels_());
  FBGEMM_LAUNCH_KERNEL(
      kv_hbm_cache_merge_direct_hits_kernel,
      dim3(blocks),
      dim3(kMaxThreads),
      0,
      at::cuda::getCurrentCUDAStream(),
      miss_slots.const_data_ptr<int32_t>(),
      miss_rank.const_data_ptr<int32_t>(),
      backend_hits.const_data_ptr<bool>(),
      hits.data_ptr<bool>(),
      num_keys,
      miss_rank.numel(),
      backend_hits.numel());
  return hits;
}

DLL_PUBLIC Tensor kv_hbm_cache_pad_output_cuda(
    const Tensor& input_rows,
    const Tensor& miss_slots,
    const Tensor& miss_rank,
    const Tensor& output_rows) {
  kv_hbm_check_direct_output(input_rows, miss_slots, miss_rank, output_rows);
  CUDA_DEVICE_GUARD(input_rows);
  const auto num_misses = input_rows.size(0);
  auto padded_rows =
      at::empty({num_misses, kKvDirectRowBytes}, input_rows.options());
  if (num_misses == 0) {
    return padded_rows;
  }
  const auto padding_blocks = std::min<int64_t>(
      div_round_up(num_misses, kKvAdmitWarps),
      get_max_thread_blocks_for_cache_kernels_());
  const auto output_blocks = std::min<int64_t>(
      div_round_up(output_rows.size(0), kKvAdmitWarps),
      get_max_thread_blocks_for_cache_kernels_());
  FBGEMM_LAUNCH_KERNEL(
      kv_hbm_cache_pad_output_kernel,
      dim3(padding_blocks + output_blocks),
      dim3(32, kKvAdmitWarps),
      0,
      at::cuda::getCurrentCUDAStream(),
      input_rows.const_data_ptr<uint8_t>(),
      miss_slots.const_data_ptr<int32_t>(),
      miss_rank.const_data_ptr<int32_t>(),
      padded_rows.data_ptr<uint8_t>(),
      output_rows.data_ptr<uint8_t>(),
      num_misses,
      output_rows.size(0),
      miss_rank.numel(),
      input_rows.size(1),
      padding_blocks);
  return padded_rows;
}

namespace {

struct KvHostFlagWait {
  Tensor ready;
  int64_t timeout_ms;
  std::chrono::steady_clock::time_point queued;
  // timeout_ms after the wait was queued, so a host function that starts late,
  // e.g. behind another stream's, does not wait the whole timeout again.
  std::chrono::steady_clock::time_point deadline;
  // One int64 that a timeout adds 1 to; undefined when the caller passed none.
  Tensor timeouts;
  // [waits, queue us, spin us] totals the host function adds to; undefined
  // when the caller passed none.
  Tensor timing;
};

// Whether the stream still waits on a flag of this value: an unset flag may yet
// be set or time out, and a publishing one is set once its rows are written.
bool kv_host_flag_pending(int32_t value) {
  return value == kKvHbmCacheHostFlagUnset ||
      value == kKvHbmCacheHostFlagPublishing;
}

// Adds one wait, the microseconds from queueing it to `started`, and the
// microseconds from `started` until now, to `wait.timing`.
void kv_host_flag_add_timing(
    const KvHostFlagWait& wait,
    std::chrono::steady_clock::time_point started) {
  const auto micros = [](std::chrono::steady_clock::duration elapsed) {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count());
  };
  auto* totals = wait.timing.data_ptr<int64_t>();
  __atomic_fetch_add(totals, int64_t{1}, __ATOMIC_RELAXED);
  __atomic_fetch_add(
      totals + 1, micros(started - wait.queued), __ATOMIC_RELAXED);
  __atomic_fetch_add(
      totals + 2,
      micros(std::chrono::steady_clock::now() - started),
      __ATOMIC_RELAXED);
}

// Whether a timed-out or failed wait may log: at most once every 10 s per
// process.
bool kv_host_flag_timeout_log_due() {
  static std::atomic<int64_t> next_log_ms{0};
  const int64_t now_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count();
  auto next = next_log_ms.load(std::memory_order_relaxed);
  return now_ms >= next &&
      next_log_ms.compare_exchange_strong(next, now_ms + 10000);
}

// A host function runs on a CUDA runtime thread, so this one makes no CUDA call
// and throws nothing. The flag, the timeout counter and the timing totals are
// not pinned, so dropping what may be the last references to them frees
// ordinary host memory. Past the deadline only an unset flag times out: a
// publishing one is waited for until it is set.
void kv_hbm_cache_wait_host_flag_fn(void* user_data) noexcept {
  const std::unique_ptr<KvHostFlagWait> wait(
      static_cast<KvHostFlagWait*>(user_data));
  try {
    const bool timed = wait->timing.defined();
    const auto started =
        timed ? std::chrono::steady_clock::now() : wait->queued;
    auto* flag = wait->ready.data_ptr<int32_t>();
    for (int64_t polls = 0;
         kv_host_flag_pending(__atomic_load_n(flag, __ATOMIC_ACQUIRE));
         ++polls) {
      auto unset = kKvHbmCacheHostFlagUnset;
      if (std::chrono::steady_clock::now() >= wait->deadline &&
          __atomic_compare_exchange_n(
              flag,
              &unset,
              kKvHbmCacheHostFlagTimedOut,
              /*weak=*/false,
              __ATOMIC_ACQ_REL,
              __ATOMIC_ACQUIRE)) {
        if (wait->timeouts.defined()) {
          __atomic_fetch_add(
              wait->timeouts.data_ptr<int64_t>(), int64_t{1}, __ATOMIC_RELAXED);
        }
        if (kv_host_flag_timeout_log_due()) {
          LOG(ERROR) << "KV HBM host flag still unset " << wait->timeout_ms
                     << " ms after its wait was queued; its stream runs on";
        }
        break;
      }
      if (polls < 64) {
        std::this_thread::yield();
      } else {
        std::this_thread::sleep_for(std::chrono::microseconds(10));
      }
    }
    if (timed) {
      kv_host_flag_add_timing(*wait, started);
    }
  } catch (...) {
    if (kv_host_flag_timeout_log_due()) {
      LOG(ERROR) << "KV HBM host flag wait failed; its stream runs on";
    }
  }
}

} // namespace

DLL_PUBLIC void kv_hbm_cache_wait_host_flag_cuda(
    const Tensor& ready,
    const Tensor& device_anchor,
    int64_t timeout_ms,
    const std::optional<Tensor>& timeouts,
    const std::optional<Tensor>& timing) {
  TORCH_CHECK(
      device_anchor.is_cuda(), "KV HBM host flag waits need a CUDA anchor");
  TORCH_CHECK(
      ready.is_cpu() && ready.scalar_type() == at::kInt && ready.numel() == 1 &&
          !ready.is_pinned(),
      "KV HBM host flag must be one int32 in unpinned CPU memory: its host "
      "function may free it, and freeing pinned memory calls CUDA");
  TORCH_CHECK(
      !timeouts.has_value() ||
          (timeouts->is_cpu() && timeouts->scalar_type() == at::kLong &&
           timeouts->numel() == 1 && !timeouts->is_pinned()),
      "KV HBM host flag timeout counter must be one int64 in unpinned CPU "
      "memory: its host function may free it");
  TORCH_CHECK(
      !timing.has_value() ||
          (timing->is_cpu() && timing->scalar_type() == at::kLong &&
           timing->numel() == 3 && timing->is_contiguous() &&
           !timing->is_pinned()),
      "KV HBM host flag timing must be three contiguous int64 in unpinned CPU "
      "memory: its host function may free it");
  TORCH_CHECK(timeout_ms > 0, "KV HBM host flag timeout must be positive");
  CUDA_DEVICE_GUARD(device_anchor);
  const auto queued = std::chrono::steady_clock::now();
  auto wait = std::make_unique<KvHostFlagWait>(KvHostFlagWait{
      ready,
      timeout_ms,
      queued,
      queued + std::chrono::milliseconds(timeout_ms),
      timeouts.value_or(Tensor()),
      timing.value_or(Tensor())});
  AT_CUDA_CHECK(cudaLaunchHostFunc(
      at::cuda::getCurrentCUDAStream(),
      kv_hbm_cache_wait_host_flag_fn,
      wait.get()));
  // The host function frees it.
  static_cast<void>(wait.release());
}

DLL_PUBLIC std::vector<int64_t> kv_hbm_cache_private_stream_cuda(
    const Tensor& device_anchor) {
  TORCH_CHECK(
      device_anchor.is_cuda(), "KV HBM private streams need a CUDA anchor");
  const auto index = device_anchor.get_device();
  TORCH_CHECK(index >= 0 && index < C10_COMPILE_TIME_MAX_GPUS);
  static std::mutex mutex;
  // Never destroyed: their users may queue work on them until exit.
  static std::array<cudaStream_t, C10_COMPILE_TIME_MAX_GPUS> streams{};
  cudaStream_t stream = nullptr;
  {
    std::scoped_lock lock(mutex);
    if (streams[index] == nullptr) {
      CUDA_DEVICE_GUARD(device_anchor);
      cudaStream_t created = nullptr;
      AT_CUDA_CHECK(cudaStreamCreateWithFlags(&created, cudaStreamNonBlocking));
      streams[index] = created;
    }
    stream = streams[index];
  }
  const auto packed = c10::cuda::getStreamFromExternal(stream, index).pack3();
  return {
      packed.stream_id,
      packed.device_index,
      static_cast<int64_t>(packed.device_type)};
}

DLL_PUBLIC std::tuple<Tensor, Tensor> kv_hbm_cache_mapped_rows_cuda(
    int64_t rows,
    int64_t row_bytes,
    const Tensor& device_anchor) {
  TORCH_CHECK(device_anchor.is_cuda(), "KV HBM mapped rows need a CUDA anchor");
  TORCH_CHECK(
      rows > 0 && row_bytes > 0 &&
          rows <= std::numeric_limits<int64_t>::max() / row_bytes,
      "KV HBM mapped rows need a positive row count and row width");
  CUDA_DEVICE_GUARD(device_anchor);
  void* host = nullptr;
  AT_CUDA_CHECK(cudaHostAlloc(
      &host, static_cast<size_t>(rows * row_bytes), cudaHostAllocMapped));
  // Freed with the last view of it.
  const std::shared_ptr<void> memory(
      host, [](void* pointer) { C10_CUDA_CHECK_WARN(cudaFreeHost(pointer)); });
  void* device = nullptr;
  AT_CUDA_CHECK(cudaHostGetDevicePointer(&device, host, 0));
  const auto view = [&](void* data, const at::TensorOptions& options) {
    return at::from_blob(
        data,
        {rows, row_bytes},
        [memory](void*) {},
        options.dtype(at::kByte),
        options.device());
  };
  return {
      view(host, at::TensorOptions(at::kCPU)),
      view(device, device_anchor.options())};
}

namespace {

// Bytes of a kv_hbm_cache_wait_value flag allocation: an HSA signal value on
// ROCm, whose low 4 bytes are the flag.
constexpr size_t kKvWaitValueFlagBytes = 8;
// kv_hbm_cache_wait_value releases its stream once the flag is at least this.
constexpr uint32_t kKvWaitValueReleased = 1;

#ifdef USE_ROCM
// Whether HIP evaluates stream waits on memory values in the command processor
// (an AQL barrier-value packet) rather than in a one-wave blit kernel that
// polls the value: GPU_STREAMOPS_CP_WAIT, which HIP reads at startup and parses
// this way (rocclr/utils/flags.cpp). The environment may have changed since
// HIP read it, so only the log line of kv_hbm_cache_wait_value_flag_cuda reads
// it.
bool kv_hip_stream_waits_in_cp() {
  const char* value = std::getenv("GPU_STREAMOPS_CP_WAIT");
  return value != nullptr &&
      (std::strcmp(value, "true") == 0 || std::atoi(value) != 0);
}
#else
using KvStreamWaitValue32 =
    CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);

// The driver's cuStreamWaitValue32 of CUDA 12.0, or nullptr when the driver
// has none. Looked up through the runtime, as c10/cuda/driver_api.cpp does, so
// fbgemm does not link the driver library.
KvStreamWaitValue32 kv_stream_wait_value32() {
  static const auto function = []() -> KvStreamWaitValue32 {
    void* symbol = nullptr;
    cudaDriverEntryPointQueryResult found{};
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
    const auto status = cudaGetDriverEntryPointByVersion(
        "cuStreamWaitValue32", &symbol, 12000, cudaEnableDefault, &found);
#else
    const auto status = cudaGetDriverEntryPoint(
        "cuStreamWaitValue32", &symbol, cudaEnableDefault, &found);
#endif
    if (status == cudaSuccess && found == cudaDriverEntryPointSuccess &&
        symbol != nullptr) {
      return reinterpret_cast<KvStreamWaitValue32>(symbol);
    }
    // Leaves no error of the failed lookup for the next CUDA check.
    static_cast<void>(cudaGetLastError());
    return nullptr;
  }();
  return function;
}
#endif

} // namespace

DLL_PUBLIC std::tuple<Tensor, Tensor> kv_hbm_cache_wait_value_flag_cuda(
    const Tensor& device_anchor) {
  TORCH_CHECK(
      device_anchor.is_cuda(), "KV HBM wait-value flags need a CUDA anchor");
  CUDA_DEVICE_GUARD(device_anchor);
  void* host = nullptr;
  void* device = nullptr;
  std::shared_ptr<void> memory;
#ifdef USE_ROCM
  // With GPU_STREAMOPS_CP_WAIT=1, HIP sends barrier-value packets for these
  // waits without checking the GPU, and only these GPUs take them
  // (rocclr/device/rocm/rocsettings.cpp). The check does not depend on the
  // environment, which may differ from what HIP read at startup.
  const std::string arch =
      at::cuda::getDeviceProperties(device_anchor.get_device())->gcnArchName;
  TORCH_CHECK(
      arch.rfind("gfx90a", 0) == 0 || arch.rfind("gfx940", 0) == 0 ||
          arch.rfind("gfx941", 0) == 0 || arch.rfind("gfx942", 0) == 0 ||
          arch.rfind("gfx950", 0) == 0,
      "KV HBM wait-value flags need a GPU that takes AQL barrier-value "
      "packets (gfx90a, gfx940, gfx941, gfx942, gfx950), which ",
      arch,
      " is not");
  // The value of an HSA signal that ROCr created for HIP as a GPU-only default
  // signal, in fine-grained host memory, which the host may access with
  // atomics. With GPU_STREAMOPS_CP_WAIT=1, hipStreamWaitValue32 takes no other
  // memory.
  AT_CUDA_CHECK(hipExtMallocWithFlags(
      &host, kKvWaitValueFlagBytes, hipMallocSignalMemory));
  memory.reset(
      host, [](void* pointer) { C10_CUDA_CHECK_WARN(hipFree(pointer)); });
  // Signals start at 1.
  __atomic_store_n(static_cast<int64_t*>(host), int64_t{0}, __ATOMIC_RELEASE);
  device = host;
  static std::once_flag logged;
  std::call_once(logged, [] {
    if (kv_hip_stream_waits_in_cp()) {
      LOG(INFO) << "KV HBM wait-value flags: GPU_STREAMOPS_CP_WAIT is set, so "
                << "streams wait on them in AQL barrier-value packets";
    } else {
      LOG(WARNING)
          << "KV HBM wait-value flags: GPU_STREAMOPS_CP_WAIT is not "
          << "set, so each wait on one is a dispatch of a one-wave HIP "
          << "kernel that polls it and stays resident until it is set, "
          << "which rocprofiler-sdk counts against its 16 dispatch "
          << "slots; set GPU_STREAMOPS_CP_WAIT=1 for barrier-value "
          << "packets, which it does not count";
    }
  });
#else
  TORCH_CHECK(
      kv_stream_wait_value32() != nullptr,
      "KV HBM wait-value flags need cuStreamWaitValue32, which the CUDA driver "
      "does not have");
  AT_CUDA_CHECK(
      cudaHostAlloc(&host, kKvWaitValueFlagBytes, cudaHostAllocMapped));
  memory.reset(
      host, [](void* pointer) { C10_CUDA_CHECK_WARN(cudaFreeHost(pointer)); });
  std::memset(host, 0, kKvWaitValueFlagBytes);
  AT_CUDA_CHECK(cudaHostGetDevicePointer(&device, host, 0));
#endif
  // Freed with the last view of it.
  const auto view = [&](void* data, const at::TensorOptions& options) {
    return at::from_blob(
        data,
        {1},
        [memory](void*) {},
        options.dtype(at::kInt),
        options.device());
  };
  return {
      view(host, at::TensorOptions(at::kCPU)),
      view(device, device_anchor.options())};
}

DLL_PUBLIC void kv_hbm_cache_wait_value_cuda(const Tensor& flag) {
  TORCH_CHECK(
      flag.is_cuda() && flag.scalar_type() == at::kInt && flag.numel() == 1,
      "KV HBM wait-value flag must be the device view of a flag from "
      "kv_hbm_cache_wait_value_flag");
  CUDA_DEVICE_GUARD(flag);
  const auto stream = at::cuda::getCurrentCUDAStream();
#ifdef USE_ROCM
  AT_CUDA_CHECK(hipStreamWaitValue32(
      stream,
      flag.data_ptr(),
      kKvWaitValueReleased,
      hipStreamWaitValueGte,
      0xFFFFFFFFu));
#else
  const auto wait_value = kv_stream_wait_value32();
  TORCH_CHECK(
      wait_value != nullptr,
      "KV HBM wait-value waits need cuStreamWaitValue32, which the CUDA "
      "driver does not have");
  // A cyclic greater-or-equal: (int32_t)(flag - 1) >= 0.
  const auto result = wait_value(
      stream.stream(),
      reinterpret_cast<CUdeviceptr>(flag.data_ptr()),
      kKvWaitValueReleased,
      CU_STREAM_WAIT_VALUE_GEQ);
  TORCH_CHECK(
      result == CUDA_SUCCESS,
      "cuStreamWaitValue32 failed with CUresult ",
      static_cast<int>(result));
#endif
}

namespace {

std::tuple<int64_t, int64_t, bool, bool, bool, bool> kv_hbm_cache_admit_impl(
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
    const Tensor* miss_slots,
    const Tensor* miss_rank,
    const Tensor* output_rows,
    int64_t tick,
    int64_t generation,
    int64_t min_fused_keys) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
      keys,
      input_rows,
      tags,
      cache_rows,
      lru,
      epochs,
      heads,
      counts,
      next,
      touched);
  const bool direct = output_rows != nullptr;
  if (direct) {
    kv_hbm_check_direct_output(
        input_rows, *miss_slots, *miss_rank, *output_rows);
  }
  TORCH_CHECK(
      keys.dim() == 1 && keys.scalar_type() == at::kLong &&
          keys.is_contiguous(),
      "KV HBM admission keys must be contiguous one-dimensional int64 data");
  TORCH_CHECK(
      tags.dim() == 2 && tags.scalar_type() == at::kLong &&
          tags.is_contiguous() && tags.size(0) > 0 && tags.size(1) > 0,
      "KV HBM admission tags must be contiguous int64 data");
  TORCH_CHECK(
      lru.sizes() == tags.sizes() && lru.scalar_type() == at::kLong &&
          lru.is_contiguous(),
      "KV HBM admission LRU data must match the tags");
  TORCH_CHECK(
      cache_rows.dim() == 2 && cache_rows.scalar_type() == at::kByte &&
          cache_rows.is_contiguous() && cache_rows.size(0) == tags.numel() &&
          input_rows.dim() == 2 && input_rows.scalar_type() == at::kByte &&
          input_rows.is_contiguous() && input_rows.size(0) == keys.numel() &&
          (direct || input_rows.size(1) == cache_rows.size(1)) &&
          (!direct || cache_rows.size(1) == kKvDirectRowBytes),
      "KV HBM admission rows must match the input and cache capacity");
  CUDA_DEVICE_GUARD(keys);
  const auto num_keys = keys.numel();
  const auto num_sets = tags.size(0);
  const auto assoc = tags.size(1);
  if (num_keys == 0) {
    return {0, 0, false, false, false, false};
  }
  if (generation <= 0 || generation > std::numeric_limits<int64_t>::max() / 2) {
    return {0, 0, false, false, true, false};
  }
  if (assoc > kKvHbmMaxWays || num_keys > std::numeric_limits<int32_t>::max() ||
      num_sets > std::numeric_limits<int32_t>::max()) {
    return {0, 0, false, false, false, true};
  }
  // Admissions of at most min_fused_keys keys, or with at most that many
  // absent keys, are left to the caller's host path.
  if (num_keys <= min_fused_keys) {
    return {0, 0, true, false, false, false};
  }
  TORCH_CHECK(
      epochs.dim() == 1 && epochs.numel() == num_sets &&
          epochs.scalar_type() == at::kLong && epochs.is_contiguous() &&
          heads.dim() == 1 && heads.numel() == num_sets &&
          heads.scalar_type() == at::kInt && heads.is_contiguous() &&
          counts.dim() == 1 && counts.numel() == num_sets &&
          counts.scalar_type() == at::kInt && counts.is_contiguous() &&
          next.dim() == 1 && next.numel() == num_keys &&
          next.scalar_type() == at::kInt && next.is_contiguous() &&
          touched.dim() == 1 && touched.numel() == num_keys &&
          touched.scalar_type() == at::kInt && touched.is_contiguous(),
      "KV HBM admission scratch must match the sets and input capacity");
  auto status = at::zeros({4}, keys.options().dtype(at::kInt));
  auto status_cpu = at::empty(
      {4},
      at::TensorOptions().device(at::kCPU).dtype(at::kInt).pinned_memory(true));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 probe_blocks(
      std::min<int64_t>(
          div_round_up(num_keys, kKvAdmitWarps),
          get_max_thread_blocks_for_cache_kernels_()));
  FBGEMM_LAUNCH_KERNEL(
      kv_hbm_cache_admission_probe_kernel,
      probe_blocks,
      dim3(kWarpSizeHost(), kKvAdmitWarps),
      0,
      stream,
      keys.const_data_ptr<int64_t>(),
      tags.const_data_ptr<int64_t>(),
      epochs.data_ptr<int64_t>(),
      heads.data_ptr<int32_t>(),
      counts.data_ptr<int32_t>(),
      next.data_ptr<int32_t>(),
      touched.data_ptr<int32_t>(),
      status.data_ptr<int32_t>(),
      num_keys,
      num_sets,
      assoc,
      generation);
  C10_CUDA_CHECK(cudaMemcpyAsync(
      status_cpu.data_ptr<int32_t>(),
      status.const_data_ptr<int32_t>(),
      4 * sizeof(int32_t),
      cudaMemcpyDeviceToHost,
      stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto* result = status_cpu.const_data_ptr<int32_t>();
  const int64_t absent = result[kKvAdmitAbsent];
  if (absent == 0 && !direct) {
    return {0, 0, false, false, false, false};
  }
  if (absent > 0 && absent <= min_fused_keys) {
    return {0, 0, true, false, false, false};
  }
  if (result[kKvAdmitOverflow]) {
    return {0, 0, false, true, false, false};
  }
  const int64_t num_touched = result[kKvAdmitTouched];
  const auto cache_blocks = std::min<int64_t>(
      div_round_up(num_touched, kKvAdmitRows),
      get_max_thread_blocks_for_cache_kernels_());
  if (direct) {
    const auto output_blocks = std::min<int64_t>(
        div_round_up(output_rows->size(0), kKvAdmitRows),
        get_max_thread_blocks_for_cache_kernels_());
    FBGEMM_LAUNCH_KERNEL(
        kv_hbm_cache_admission_write_kernel<true>,
        dim3(cache_blocks + output_blocks),
        dim3(16, kKvAdmitRows),
        0,
        stream,
        keys.const_data_ptr<int64_t>(),
        input_rows.const_data_ptr<uint8_t>(),
        tags.data_ptr<int64_t>(),
        cache_rows.data_ptr<uint8_t>(),
        lru.data_ptr<int64_t>(),
        heads.const_data_ptr<int32_t>(),
        next.const_data_ptr<int32_t>(),
        touched.const_data_ptr<int32_t>(),
        num_touched,
        assoc,
        cache_rows.size(1),
        tick,
        miss_slots->const_data_ptr<int32_t>(),
        miss_rank->const_data_ptr<int32_t>(),
        output_rows->data_ptr<uint8_t>(),
        output_rows->size(0),
        miss_rank->numel(),
        num_keys,
        input_rows.size(1),
        cache_blocks);
  } else {
    FBGEMM_LAUNCH_KERNEL(
        kv_hbm_cache_admission_write_kernel<false>,
        dim3(cache_blocks),
        dim3(16, kKvAdmitRows),
        0,
        stream,
        keys.const_data_ptr<int64_t>(),
        input_rows.const_data_ptr<uint8_t>(),
        tags.data_ptr<int64_t>(),
        cache_rows.data_ptr<uint8_t>(),
        lru.data_ptr<int64_t>(),
        heads.const_data_ptr<int32_t>(),
        next.const_data_ptr<int32_t>(),
        touched.const_data_ptr<int32_t>(),
        num_touched,
        assoc,
        cache_rows.size(1),
        tick,
        nullptr,
        nullptr,
        nullptr,
        0,
        0,
        0,
        0,
        cache_blocks);
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  const int64_t accepted = result[kKvAdmitAccepted];
  return {accepted, absent - accepted, false, false, false, false};
}

} // namespace

DLL_PUBLIC std::tuple<int64_t, int64_t, bool, bool, bool, bool>
kv_hbm_cache_admit_cuda(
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
    int64_t min_fused_keys) {
  return kv_hbm_cache_admit_impl(
      keys,
      input_rows,
      tags,
      cache_rows,
      lru,
      epochs,
      heads,
      counts,
      next,
      touched,
      nullptr,
      nullptr,
      nullptr,
      tick,
      generation,
      min_fused_keys);
}

DLL_PUBLIC std::tuple<int64_t, int64_t, bool, bool, bool, bool>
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
    int64_t min_fused_keys) {
  return kv_hbm_cache_admit_impl(
      keys,
      input_rows,
      tags,
      cache_rows,
      lru,
      epochs,
      heads,
      counts,
      next,
      touched,
      &miss_slots,
      &miss_rank,
      &output_rows,
      tick,
      generation,
      min_fused_keys);
}

DLL_PUBLIC int64_t host_lxu_cache_slot(int64_t h_in, int64_t C) {
  return static_cast<int64_t>(cache_slot(h_in, static_cast<int32_t>(C)));
}

namespace {

template <typename emb_t, typename cache_t>
__global__ __launch_bounds__(kMaxThreads) void lxu_cache_flush_kernel(
    pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> weights,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits>
        cache_hash_size_cumsum,
    const pta::PackedTensorAccessor64<int32_t, 1, at::RestrictPtrTraits>
        cache_index_table_map,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits>
        weights_offsets,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        D_offsets,
    const pta::PackedTensorAccessor32<int64_t, 2, at::RestrictPtrTraits>
        lxu_cache_state,
    pta::PackedTensorAccessor64<cache_t, 2, at::RestrictPtrTraits>
        lxu_cache_weights,
    bool stochastic_rounding,
    at::PhiloxCudaState stochastic_rounding_philox_args) {
  const int64_t B = lxu_cache_weights.size(0);
  for (int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
       b < B;
       b += static_cast<int64_t>(gridDim.x) * blockDim.y) {
    const int32_t slot = static_cast<int32_t>(b % kWarpSize);
    const int32_t cache_set = static_cast<int32_t>(b / kWarpSize);
    const int64_t current_idx = lxu_cache_state[cache_set][slot];
    if (current_idx != static_cast<int64_t>(kCacheStateInvalid)) {
      // evict from slot to backing storage
      const int32_t t_current = cache_index_table_map[current_idx];
      const int64_t idx_current =
          current_idx - cache_hash_size_cumsum[t_current];
      const int64_t weights_offset_current = weights_offsets[t_current];
      const int32_t D_start_current = D_offsets[t_current];
      const int32_t D_end_current = D_offsets[t_current + 1];
      const int32_t D_current = D_end_current - D_start_current;

      int32_t D_emb = D_current;
      if constexpr (std::is_same_v<emb_t, uint8_t>) {
        D_emb += kINT8QparamsBytes;
      }

      auto weight_row = WeightRow<emb_t, cache_t, at::acc_type<cache_t, true>>(
          &weights[weights_offset_current + idx_current * D_emb + 0],
          &lxu_cache_weights[b][0],
          D_current,
          stochastic_rounding,
          &stochastic_rounding_philox_args,
          static_cast<uint64_t>(b) * blockDim.x + threadIdx.x);

      float2 qparams;
      if constexpr (std::is_same_v<emb_t, uint8_t>) {
        qparams =
            thrust_find_qparams<cache_t>(&lxu_cache_weights[b][0], D_current);
        if (threadIdx.x == 0) {
          weight_row.store_qparams(qparams);
        }
      }
      for (int64_t d = static_cast<int64_t>(threadIdx.x) * 4; d < D_current;
           d += blockDim.x * 4) {
        weight_row.evict_cache(d, qparams);
      }
    }
  }
}

} // namespace

DLL_PUBLIC void lxu_cache_flush_cuda(
    Tensor uvm_weights,
    Tensor cache_hash_size_cumsum,
    Tensor cache_index_table_map,
    Tensor weights_offsets,
    Tensor D_offsets,
    int64_t total_D,
    Tensor lxu_cache_state,
    Tensor lxu_cache_weights,
    bool stochastic_rounding) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
      uvm_weights,
      cache_hash_size_cumsum,
      cache_index_table_map,
      weights_offsets,
      D_offsets,
      lxu_cache_state,
      lxu_cache_weights);

  CUDA_DEVICE_GUARD(lxu_cache_weights);

  const auto dispatch_uvm_weights =
      fbgemm_gpu::relabel_nfp8_for_dispatch(uvm_weights);

  const int32_t T = D_offsets.numel() - 1;
  TORCH_CHECK(
      T > 0,
      "lxu_cache_flush_cuda: D_offsets must contain at least 2 elements (got ",
      D_offsets.numel(),
      ")");
  const int64_t S = lxu_cache_weights.size(0);
  const int32_t tx = std::min<int32_t>(total_D / 4 / T, kMaxThreads);
  TORCH_CHECK(
      tx > 0,
      "lxu_cache_flush_cuda: total_D (",
      total_D,
      ") is too small relative to T (",
      T,
      "); need total_D >= 4");
  const dim3 threads(tx, kMaxThreads / tx);
  const uint64_t max_grid_x = static_cast<uint64_t>(
      at::cuda::getCurrentDeviceProperties()->maxGridSize[0]);
  const int64_t blocks_per_row = kMaxThreads / tx;
  const uint64_t requested_blocks =
      static_cast<uint64_t>((S + blocks_per_row - 1) / blocks_per_row);
  const uint64_t capped_blocks = std::min<uint64_t>(
      requested_blocks,
      std::min<uint64_t>(
          max_grid_x,
          static_cast<uint64_t>(get_max_thread_blocks_for_cache_kernels_())));
  const dim3 blocks(static_cast<uint32_t>(capped_blocks));

  fbgemm_gpu::dispatch_emb_cache_types(
      dispatch_uvm_weights.scalar_type(),
      lxu_cache_weights.scalar_type(),
      "lxu_cache_flush_kernel_2",
      ([&]<typename emb_t, typename cache_t>() {
        // Stochastic rounding is required only when emb_t and cache_t are
        // not the same type and emb_t is not float
        const bool stochastic_rounding_ = stochastic_rounding &&
            !std::is_same_v<emb_t, float> && !std::is_same_v<emb_t, cache_t>;

        at::PhiloxCudaState rng_engine_inputs;
        if (stochastic_rounding_) {
          auto gen = at::cuda::detail::getDefaultCUDAGenerator();
          std::lock_guard<std::mutex> lock(gen.mutex());
          rng_engine_inputs = at::check_generator<at::CUDAGeneratorImpl>(gen)
                                  ->philox_cuda_state(4);
        }

        FBGEMM_LAUNCH_KERNEL(
            (lxu_cache_flush_kernel<emb_t, cache_t>),
            blocks,
            threads,
            0,
            at::cuda::getCurrentCUDAStream(),
            PTA_B(dispatch_uvm_weights, emb_t, 1, 64),
            PTA_B(cache_hash_size_cumsum, int64_t, 1, 32),
            PTA_B(cache_index_table_map, int32_t, 1, 64),
            PTA_B(weights_offsets, int64_t, 1, 32),
            PTA_B(D_offsets, int32_t, 1, 32),
            PTA_B(lxu_cache_state, int64_t, 2, 32),
            PTA_B(lxu_cache_weights, cache_t, 2, 64),
            stochastic_rounding_,
            rng_engine_inputs);
      }));
}

namespace {

// count the number of times that a cache_slot appears in lxu_cache_locations
// we actually only care about whether the number is 0 or > 0.
__global__ __launch_bounds__(kMaxThreads) void lxu_cache_locations_count_kernel(
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        lxu_cache_locations,
    pta::PackedTensorAccessor32<int32_t, 2, at::RestrictPtrTraits> count,
    FixedDivisor fd) {
  const int32_t N = lxu_cache_locations.size(0);
  CUDA_KERNEL_LOOP(n, N) {
    if (lxu_cache_locations[n] >= 0) {
      int32_t cache_set;
      int32_t slot;
      fd.DivMod(lxu_cache_locations[n], &cache_set, &slot);
      atomicAdd(&count[cache_set][slot], 1);
    }
  }
}

// if a cache_slot is in lxu_cache_locations (count > 0),
// decrement the counter of that cache_slot.
__global__
__launch_bounds__(kMaxThreads) void lxu_cache_locking_counter_decrement_kernel(
    pta::PackedTensorAccessor32<int32_t, 2, at::RestrictPtrTraits>
        lxu_cache_locking_counter,
    pta::PackedTensorAccessor32<int32_t, 2, at::RestrictPtrTraits> count) {
  const int32_t C = lxu_cache_locking_counter.size(0);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
       i < C;
       i += gridDim.x * blockDim.y) {
    const auto j = threadIdx.x;
    if (count[i][j] > 0) {
      atomicAdd(&lxu_cache_locking_counter[i][j], -1);
    }
  }
}

} // namespace

// for any cache_slot in lxu_cache_locations,
// decrement the counter of that cache_slot.
// duplicate cache_slot only decrement once.
void lxu_cache_locking_counter_decrement_cuda(
    at::Tensor lxu_cache_locking_counter,
    at::Tensor lxu_cache_locations) {
  TENSOR_ON_CUDA_GPU(lxu_cache_locking_counter);
  TENSOR_ON_CUDA_GPU(lxu_cache_locations);

  CUDA_DEVICE_GUARD(lxu_cache_locations);

  const auto N = lxu_cache_locations.numel();
  if (N == 0) {
    return;
  }

  auto count = at::zeros_like(lxu_cache_locking_counter);
  const int32_t C = lxu_cache_locking_counter.size(0);
  TORCH_CHECK(lxu_cache_locking_counter.size(1) == kWarpSizeHost());
  auto fd = FixedDivisor(kWarpSizeHost());

  const dim3 blocks(
      std::min(
          div_round_up(N, kMaxThreads),
          get_max_thread_blocks_for_cache_kernels_()));

  FBGEMM_LAUNCH_KERNEL(
      lxu_cache_locations_count_kernel,
      blocks,
      kMaxThreads,
      0,
      at::cuda::getCurrentCUDAStream(),
      PTA_B(lxu_cache_locations, int32_t, 1, 32),
      PTA_B(count, int32_t, 2, 32),
      fd);

  FBGEMM_LAUNCH_KERNEL(
      lxu_cache_locking_counter_decrement_kernel,
      std::min(
          div_round_up(C, kMaxThreads / kWarpSizeHost()),
          get_max_thread_blocks_for_cache_kernels_()),
      dim3(kWarpSizeHost(), kMaxThreads / kWarpSizeHost()),
      0,
      at::cuda::getCurrentCUDAStream(),
      PTA_B(lxu_cache_locking_counter, int32_t, 2, 32),
      PTA_B(count, int32_t, 2, 32));
}

namespace {

template <typename index_t>
__global__ __launch_bounds__(kMaxThreads) void lxu_cache_lookup_kernel(
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        linear_cache_indices,
    const pta::PackedTensorAccessor32<int64_t, 2, at::RestrictPtrTraits>
        lxu_cache_state,
    int64_t invalid_index,
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        lxu_cache_locations,
    const bool gather_cache_stats,
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        uvm_cache_stats,
    const int32_t* N_unique) {
  const int32_t C = lxu_cache_state.size(0);
  const int64_t N =
      N_unique == nullptr ? linear_cache_indices.size(0) : *N_unique;
  // On ROCm the launch caps the grid to stay within the HIP 2^32
  // threads-per-launch limit, so we grid-stride to cover the full workload.
  // On CUDA the grid is not capped and the loop body runs once per warp.
  const int64_t block_width = blockDim.x;
  const int64_t n_stride =
      static_cast<int64_t>(gridDim.x) * blockDim.y * block_width;
#ifdef USE_ROCM
  for (int64_t n0 =
           static_cast<int64_t>(blockIdx.x) * blockDim.y * block_width +
           static_cast<int64_t>(threadIdx.y) * block_width;
       n0 < N;
       n0 += n_stride) {
#else
  const int64_t n0 =
      static_cast<int64_t>(blockIdx.x) * blockDim.y * block_width +
      static_cast<int64_t>(threadIdx.y) * block_width;
  if (n0 >= N) {
    return;
  }
#endif

    int32_t cache_location = kCacheLocationMissing;
    int32_t n_indices = 0;
    int32_t n_hits = 0;
    const auto slot = threadIdx.x;
    for (int64_t i = 0; i < block_width; ++i) {
      const auto n = n0 + i;
      if (n >= N) {
        continue;
      }
      const int64_t idx = linear_cache_indices[n];
      if (idx == invalid_index) {
        continue;
      }
      const int32_t cache_set = cache_slot(idx, C);
      n_indices++;
      const bool found =
          (::__ldg((&lxu_cache_state[cache_set][0]) + slot) == idx);
      // fbgemm_gpu::ballot_sync wraps __ballot (ROCm, unsynchronized) vs
      // __ballot_sync (CUDA). Return type is uint64_t on ROCm and uint32_t
      // on CUDA, so __ffsll handles both via implicit promotion.
      const auto bitmap = fbgemm_gpu::ballot_sync(found);
      if (bitmap) {
        // LSB == 1 hence we need to subtract one to get lane ID.
        const auto way = __ffsll(static_cast<long long>(bitmap)) - 1;
        if (i == threadIdx.x) {
          cache_location = cache_set * kWarpSize + way;
        }
        n_hits++;
      }
    }

    const auto n = n0 + threadIdx.x;
    if (n < N) {
      lxu_cache_locations[n] = cache_location;
    }
    if (gather_cache_stats && threadIdx.x == 0 && n_indices > n_hits) {
      atomicAdd(
          &uvm_cache_stats[uvm_cache_stats_index::num_conflict_misses],
          (n_indices - n_hits));
    }
#ifdef USE_ROCM
  } // for n0 (grid-stride loop, ROCm only)
#endif
}

template <typename index_t>
__global__
__launch_bounds__(kMaxThreads) void direct_mapped_lxu_cache_lookup_kernel(
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        linear_cache_indices,
    const pta::PackedTensorAccessor32<int64_t, 2, at::RestrictPtrTraits>
        lxu_cache_state,
    int64_t invalid_index,
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        lxu_cache_locations,
    const bool gather_cache_stats,
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        uvm_cache_stats) {
  const int32_t C = lxu_cache_state.size(0);
  const int32_t N = linear_cache_indices.size(0);

  int32_t n_indices = 0;
  int32_t n_hits = 0;

  CUDA_KERNEL_LOOP(n, N) {
    int32_t cache_location = kCacheLocationMissing;
    const auto slot = 0;

    const int64_t idx = linear_cache_indices[n];
    if (idx == invalid_index) {
      lxu_cache_locations[n] = kCacheLocationMissing;
      continue;
    }

    const int32_t cache_set = cache_slot(idx, C);
    n_indices++;
    const bool found =
        (::__ldg((&lxu_cache_state[cache_set][0]) + slot) == idx);
    if (found) {
      cache_location = cache_set;
      n_hits++;
    }
    lxu_cache_locations[n] = cache_location;
  }

  if (gather_cache_stats) {
    typedef cub::BlockReduce<int32_t, kMaxThreads> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp;

    const int32_t conflict_miss = n_indices - n_hits;
    const int32_t conflict_miss_sum = BlockReduce(temp).Sum(conflict_miss);

    if (threadIdx.x == 0) {
      atomicAdd(
          &uvm_cache_stats[uvm_cache_stats_index::num_conflict_misses],
          conflict_miss_sum);
    }
  }
}

} // namespace

/// Lookup the cache locations for each linear cache indices in
/// linear_cache_indices and return lxu_cache_locations
///
/// lxu_cache_locations A 1D tensor with the same length as
///                     linear_cache_indices.  It contains the cache locations
///                     (the row indices in the cache) of the corresponding
///                     indices in linear_cache_indices, i.e.,
///                     lxu_cache_locations[i] is the cache location for
///                     linear_cache_indices[i], where 0 <= i <
///                     linear_cache_indices.numel().
///
/// @param linear_cache_indices        Linear cache indices tensor (1D)
/// @param lxu_cache_state             LXU cache state tensor (2D tensor of
///                                    shape (# of cache sets, # of cache
///                                    slots per set)).  It contains linear
///                                    indices of rows that are in the
///                                    corresponding cache slots. If the cache
///                                    slot is empty, a sentinel value is
///                                    stored.
/// @param invalid_index               A sentinel value for linear cache
///                                    indices.  A cache index is skipped if it
///                                    is a sentinel value.
/// @param gather_cache_stats          A flag to enable/disable cache stats
///                                    collection.
/// @param uvm_cache_stats             A tensor for storing cache stats.
/// @param num_uniq_cache_indices      An optional GPU tensor that contains the
///                                    number of unique cache indices.  If this
///                                    tensor is passed, the kernel will only
///                                    lookup num_uniq_cache_indices number of
///                                    indices instead of looking up the entire
///                                    linear_cache_indices.
/// @param lxu_cache_locations_output  An optional output tensor.  If the
///                                    tensor is passed, the operator will not
///                                    allocate a new output tensor and use
///                                    this tensor as an output tensor.
DLL_PUBLIC Tensor lxu_cache_lookup_cuda(
    const Tensor linear_cache_indices,
    const Tensor lxu_cache_state,
    const int64_t invalid_index,
    const bool gather_cache_stats,
    const std::optional<Tensor> uvm_cache_stats,
    const std::optional<Tensor> num_uniq_cache_indices,
    const std::optional<Tensor> lxu_cache_locations_output) {
  const auto uniq_lookup = num_uniq_cache_indices.has_value();
  // TODO: Support gather_cache_stats=true when uniq_lookup=true
  TORCH_CHECK(
      !uniq_lookup || !gather_cache_stats,
      "Unique lxu_cache_locations generation does not support gather_cache_stats=true");
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
      linear_cache_indices, lxu_cache_state, num_uniq_cache_indices);
  Tensor uvm_cache_stats_ =
      at::empty({0}, linear_cache_indices.options().dtype(at::kInt));
  if (gather_cache_stats) {
    TORCH_CHECK(uvm_cache_stats.has_value());
    uvm_cache_stats_ = uvm_cache_stats.value();
  }

  CUDA_DEVICE_GUARD(linear_cache_indices);

  const auto lxu_cache_locations =
      lxu_cache_locations_output.value_or(empty_like(
          linear_cache_indices,
          linear_cache_indices.options().dtype(at::kInt)));

  const auto N = linear_cache_indices.numel();
  if (linear_cache_indices.numel() == 0) {
    // nothing to do
    return lxu_cache_locations;
  }

  const dim3 threads(kWarpSizeHost(), kMaxThreads / kWarpSizeHost());
  // HIP enforces a hard limit of 2^32 total threads per launch;
  // lxu_cache_lookup_kernel grid-strides over n0, so capping is
  // correctness-preserving. See: https://github.com/ROCm/hip/issues/2253
  const dim3 blocks(
      utils::cuda::cap_grid_dim_x_from_workload(
          N, kMaxThreads, at::cuda::getCurrentCUDAStream()));

  AT_DISPATCH_INDEX_TYPES(
      linear_cache_indices.scalar_type(), "lxu_cache_lookup_cuda", [&] {
        FBGEMM_LAUNCH_KERNEL(
            (lxu_cache_lookup_kernel<index_t>),
            blocks,
            threads,
            0,
            at::cuda::getCurrentCUDAStream(),
            PTA_B(linear_cache_indices, index_t, 1, 32),
            PTA_B(lxu_cache_state, int64_t, 2, 32),
            invalid_index,
            PTA_B(lxu_cache_locations, int32_t, 1, 32),
            gather_cache_stats,
            PTA_B(uvm_cache_stats_, int32_t, 1, 32),
            num_uniq_cache_indices.has_value()
                ? num_uniq_cache_indices.value().data_ptr<int32_t>()
                : nullptr);
      });
  return lxu_cache_locations;
}

DLL_PUBLIC Tensor direct_mapped_lxu_cache_lookup_cuda(
    Tensor linear_cache_indices,
    Tensor lxu_cache_state,
    int64_t invalid_index,
    bool gather_cache_stats,
    std::optional<Tensor> uvm_cache_stats) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
      linear_cache_indices, lxu_cache_state);
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(uvm_cache_stats, lxu_cache_state);

  if (gather_cache_stats) {
    TORCH_CHECK(uvm_cache_stats.has_value());
  }
  auto uvm_cache_stats_ = uvm_cache_stats.value_or(
      at::empty({0}, linear_cache_indices.options().dtype(at::kInt)));

  CUDA_DEVICE_GUARD(linear_cache_indices);

  const auto N = linear_cache_indices.numel();
  auto lxu_cache_locations = empty_like(
      linear_cache_indices, linear_cache_indices.options().dtype(at::kInt));
  if (linear_cache_indices.numel() == 0) {
    // nothing to do
    return lxu_cache_locations;
  }

  // HIP enforces a hard limit of 2^32 total threads per launch.
  // direct_mapped_lxu_cache_lookup_kernel uses CUDA_KERNEL_LOOP, which
  // already grid-strides over n, so capping is correctness-preserving.
  // See: https://github.com/ROCm/hip/issues/2253
  const dim3 blocks(
      utils::cuda::cap_grid_dim_x_from_workload(
          N, kMaxThreads, at::cuda::getCurrentCUDAStream()));

  AT_DISPATCH_INDEX_TYPES(
      linear_cache_indices.scalar_type(),
      "direct_mapped_lxu_cache_lookup_cuda",
      [&] {
        FBGEMM_LAUNCH_KERNEL(
            (direct_mapped_lxu_cache_lookup_kernel<index_t>),
            blocks,
            kMaxThreads,
            0,
            at::cuda::getCurrentCUDAStream(),
            PTA_B(linear_cache_indices, index_t, 1, 32),
            PTA_B(lxu_cache_state, int64_t, 2, 32),
            invalid_index,
            PTA_B(lxu_cache_locations, int32_t, 1, 32),
            gather_cache_stats,
            PTA_B(uvm_cache_stats_, int32_t, 1, 32));
      });

  return lxu_cache_locations;
}

namespace {

__global__
__launch_bounds__(kMaxThreads) void lxu_cache_locations_update_kernel(
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        lxu_cache_locations,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        lxu_cache_locations_new,
    const int32_t* N_unique) {
  const auto N = N_unique == nullptr ? lxu_cache_locations.size(0) : *N_unique;
  CUDA_KERNEL_LOOP(n, N) {
    if (N_unique != nullptr ||
        (lxu_cache_locations[n] == kCacheLocationMissing &&
         lxu_cache_locations_new[n] >= 0)) {
      lxu_cache_locations[n] = lxu_cache_locations_new[n];
    }
  }
}

} // namespace

DLL_PUBLIC void lxu_cache_locations_update_cuda(
    Tensor lxu_cache_locations,
    Tensor lxu_cache_locations_new,
    std::optional<Tensor> num_uniq_cache_indices) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
      lxu_cache_locations, lxu_cache_locations_new, num_uniq_cache_indices);

  CUDA_DEVICE_GUARD(lxu_cache_locations);

  const auto N = lxu_cache_locations.numel();

  if (N == 0) {
    return;
  }

  const dim3 blocks(
      std::min(
          div_round_up(N, kMaxThreads),
          get_max_thread_blocks_for_cache_kernels_()));

  FBGEMM_LAUNCH_KERNEL(
      lxu_cache_locations_update_kernel,
      blocks,
      kMaxThreads,
      0,
      at::cuda::getCurrentCUDAStream(),
      PTA_B(lxu_cache_locations, int32_t, 1, 32),
      PTA_B(lxu_cache_locations_new, int32_t, 1, 32),
      num_uniq_cache_indices.has_value()
          ? num_uniq_cache_indices.value().data_ptr<int32_t>()
          : nullptr);

  return;
}
