/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstdlib>
#include <type_traits>
#include "fbgemm_gpu/embedding_backward_template_helpers.cuh" // @manual
#include "fbgemm_gpu/split_embeddings_utils.cuh" // @manual
#include "fbgemm_gpu/utils/kernel_launcher.cuh" // @manual
#include "fbgemm_gpu/utils/ops_utils.h" // @manual
#include "fbgemm_gpu/utils/tensor_accessor_builder.h" // @manual
#ifdef USE_ROCM
#include <rocprim/device/device_radix_sort.hpp>
#endif
// clang-format off
#include "fbgemm_gpu/utils/cub_namespace_prefix.cuh" // @manual
#ifndef USE_ROCM
#include <cub/agent/single_pass_scan_operators.cuh>
#include <cub/block/block_load.cuh>
#include <cub/block/block_radix_rank.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_store.cuh>
#endif
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#ifndef USE_ROCM
#include <cub/device/device_select.cuh>
#endif
#include "fbgemm_gpu/utils/cub_namespace_postfix.cuh" // @manual
// clang-format on

using Tensor = at::Tensor;
using namespace fbgemm_gpu;

inline at::Tensor asynchronous_complete_cumsum(at::Tensor t_in) {
  CUDA_DEVICE_GUARD(t_in);

  size_t temp_storage_bytes = 0;
  TORCH_CHECK(t_in.is_contiguous());
  TORCH_CHECK(t_in.dtype() == at::kInt || t_in.dtype() == at::kLong);
  // CUB only handles up to INT_MAX elements.
  TORCH_CHECK_LT(t_in.numel(), std::numeric_limits<int32_t>::max());
  TORCH_CHECK_EQ(t_in.dim(), 1);
  auto t_out = at::empty({t_in.numel() + 1}, t_in.options());
  t_out[0].zero_();
  AT_DISPATCH_INDEX_TYPES(
      t_in.scalar_type(), "cub_inclusive_sum_wrapper1", [&] {
        AT_CUDA_CHECK(
            FBGEMM_GPU_CUB_NS_PREFIX cub::DeviceScan::InclusiveSum(
                nullptr,
                temp_storage_bytes,
                t_in.data_ptr<index_t>(),
                t_out.data_ptr<index_t>() + 1,
                t_in.numel(),
                at::cuda::getCurrentCUDAStream()));
      });
  auto temp_storage = at::empty(
      {static_cast<int64_t>(temp_storage_bytes)},
      t_in.options().dtype(at::kByte));
  AT_DISPATCH_INDEX_TYPES(
      t_in.scalar_type(), "cub_inclusive_sum_wrapper2", [&] {
        AT_CUDA_CHECK(
            FBGEMM_GPU_CUB_NS_PREFIX cub::DeviceScan::InclusiveSum(
                temp_storage.data_ptr(),
                temp_storage_bytes,
                t_in.const_data_ptr<index_t>(),
                t_out.data_ptr<index_t>() + 1,
                t_in.numel(),
                at::cuda::getCurrentCUDAStream()));
      });
  return t_out;
}

// TBE_ROCM_LINEARIZE_GROUP=8|16|32 (ROCm only): lanes per bag in
// linearize_index_kernel's bag loop. 0, the value for unset, invalid values and
// every CUDA build, selects the stock whole-wave loop. Read once per process.
static int32_t linearize_lane_group() {
#ifdef USE_ROCM
  static const int32_t g = [] {
    const char* v = std::getenv("TBE_ROCM_LINEARIZE_GROUP");
    if (v == nullptr) {
      return 0;
    }
    // the whole string must be the number: "8x" or "8 " is invalid
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') {
      return 0;
    }
    return (x == 8 || x == 16 || x == 32) ? static_cast<int32_t>(x) : 0;
  }();
  return g;
#else
  return 0;
#endif
}

template <typename info_t>
__device__ __forceinline__ void store_bag_info(
    info_t* infos,
    int64_t position,
    uint32_t info,
    const float* per_sample_weights) {
  if constexpr (sizeof(info_t) == sizeof(int64_t)) {
    const auto weight = __float_as_uint(per_sample_weights[position]);
    infos[position] = static_cast<int64_t>((uint64_t{weight} << 32) | info);
  } else {
    reinterpret_cast<uint32_t*>(infos)[position] = info;
  }
}

constexpr int32_t kUnpackThreads = 256;

__global__ __launch_bounds__(kUnpackThreads) void unpack_weighted_bag_info(
    const int64_t* packed,
    int32_t* infos,
    float* weights,
    int64_t n) {
  const auto thread = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const auto stride = int64_t{gridDim.x} * blockDim.x;
  // These tensors are allocated contiguously by the transpose. Move two
  // entries per lane so the input load and both output stores are vectorized.
  const auto* packed_pairs = reinterpret_cast<const longlong2*>(packed);
  auto* info_pairs = reinterpret_cast<int2*>(infos);
  auto* weight_pairs = reinterpret_cast<float2*>(weights);
  for (int64_t i = thread; i < n / 2; i += stride) {
    const auto entries = packed_pairs[i];
    info_pairs[i] = make_int2(int32_t(entries.x), int32_t(entries.y));
    weight_pairs[i] = make_float2(
        __uint_as_float(uint32_t(uint64_t(entries.x) >> 32)),
        __uint_as_float(uint32_t(uint64_t(entries.y) >> 32)));
  }
  if ((n & 1) && thread == 0) {
    const auto entry = static_cast<uint64_t>(packed[n - 1]);
    infos[n - 1] = static_cast<int32_t>(entry);
    weights[n - 1] = __uint_as_float(static_cast<uint32_t>(entry >> 32));
  }
}

#ifndef USE_ROCM
struct CountingIndexIterator {
  using difference_type = ptrdiff_t;
  using value_type = int32_t;
  using pointer = const int32_t*;
  using reference = int32_t;
  using iterator_category = std::random_access_iterator_tag;

  int32_t base;

  __host__ __device__ __forceinline__ int32_t operator*() const {
    return base;
  }
  __host__ __device__ __forceinline__ int32_t operator[](ptrdiff_t n) const {
    return base + static_cast<int32_t>(n);
  }
  __host__ __device__ __forceinline__ CountingIndexIterator
  operator+(ptrdiff_t n) const {
    return {base + static_cast<int32_t>(n)};
  }
  __host__ __device__ __forceinline__ CountingIndexIterator& operator++() {
    ++base;
    return *this;
  }
};

__global__ void write_cum_tail_kernel(
    int32_t* cum_lengths,
    const int32_t* num_runs,
    int32_t n) {
  cum_lengths[*num_runs] = n;
}

constexpr int32_t kFlatLinearizeThreads = 256;

template <typename index_t, typename info_acc_t, bool vbe, typename key_t>
__global__
__launch_bounds__(kFlatLinearizeThreads) void linearize_index_flat_kernel(
    const int64_t* __restrict__ hash_size_cumsum,
    const index_t* __restrict__ indices,
    const index_t* __restrict__ offsets,
    info_acc_t* __restrict__ infos,
    key_t* __restrict__ linear_indices,
    const int32_t info_B_num_bits,
    const uint32_t* __restrict__ vbe_b_t_map,
    const int32_t* __restrict__ vbe_B_offsets,
    const int32_t T_features,
    FixedDivisor fd,
    const int64_t total_B,
    const float* __restrict__ per_sample_weights) {
  constexpr int32_t kWarps = kFlatLinearizeThreads / 32;
  const auto lane = threadIdx.x & 31;
  const auto wid = threadIdx.x >> 5;

  __shared__ int64_t s_end[kWarps][32];
  __shared__ uint32_t s_info[kWarps][32];
  __shared__ int64_t s_hash[kWarps][32];

  const int64_t warp_stride =
      static_cast<int64_t>(gridDim.x) * kFlatLinearizeThreads;
  for (int64_t b0 = static_cast<int64_t>(blockIdx.x) * kFlatLinearizeThreads +
           (threadIdx.x & ~31);
       b0 < total_B;
       b0 += warp_stride) {
    const int64_t b_t = b0 + lane;
    const bool valid = b_t < total_B;
    const int64_t last_bag = (b0 + 32 < total_B) ? (b0 + 32) : total_B;
    const int64_t my_start =
        static_cast<int64_t>(__ldg(offsets + (valid ? b_t : last_bag)));
    int64_t my_end = __shfl_down_sync(0xffffffff, my_start, 1);
    if (lane == 31) {
      my_end = static_cast<int64_t>(__ldg(offsets + last_bag));
    }
    const int64_t start0 = __shfl_sync(0xffffffff, my_start, 0);
    const int64_t end31 = __shfl_sync(0xffffffff, my_end, 31);
    if (start0 == end31) {
      continue;
    }

    uint32_t info = 0;
    int32_t t = 0;
    if (valid) {
      if constexpr (vbe) {
        if (vbe_b_t_map != nullptr) {
          info = __ldg(vbe_b_t_map + b_t);
          t = static_cast<int32_t>(info >> info_B_num_bits);
        } else {
          int32_t lo = 0;
          int32_t hi = T_features;
          while (lo + 1 < hi) {
            const int32_t mid = (lo + hi) >> 1;
            if (__ldg(vbe_B_offsets + mid) <= static_cast<int32_t>(b_t)) {
              lo = mid;
            } else {
              hi = mid;
            }
          }
          t = lo;
          const int32_t b =
              static_cast<int32_t>(b_t) - __ldg(vbe_B_offsets + lo);
          info = (static_cast<uint32_t>(t) << info_B_num_bits) |
              static_cast<uint32_t>(b);
        }
      } else {
        int32_t b = 0;
        fd.DivMod(static_cast<int32_t>(b_t), &t, &b);
        info = (static_cast<uint32_t>(t) << info_B_num_bits) |
            static_cast<uint32_t>(b);
      }
    }
    const int64_t hash_off = valid ? __ldg(hash_size_cumsum + t) : int64_t{0};

    if (__all_sync(0xffffffff, valid && (my_end - my_start == 1))) {
      const int64_t pos = start0 + lane;
      const auto idx = __ldg(indices + pos);
      store_bag_info(infos, pos, info, per_sample_weights);
      linear_indices[pos] = static_cast<key_t>(hash_off + idx);
      continue;
    }

    s_end[wid][lane] = my_end;
    s_info[wid][lane] = info;
    s_hash[wid][lane] = hash_off;
    __syncwarp();

    const int32_t t0 = __shfl_sync(0xffffffff, t, 0);
    const bool same_feat = __all_sync(0xffffffff, !valid || t == t0);
    const int64_t uniform_hash = __shfl_sync(0xffffffff, hash_off, 0);

    for (int64_t pos = start0 + lane; pos < end31; pos += 32) {
      int32_t lo = 0;
      if (s_end[wid][lo + 15] <= pos) {
        lo += 16;
      }
      if (s_end[wid][lo + 7] <= pos) {
        lo += 8;
      }
      if (s_end[wid][lo + 3] <= pos) {
        lo += 4;
      }
      if (s_end[wid][lo + 1] <= pos) {
        lo += 2;
      }
      if (s_end[wid][lo] <= pos) {
        lo += 1;
      }
      const auto idx = __ldg(indices + pos);
      const uint32_t inf = s_info[wid][lo];
      const int64_t ho = same_feat ? uniform_hash : s_hash[wid][lo];
      store_bag_info(infos, pos, inf, per_sample_weights);
      linear_indices[pos] = static_cast<key_t>(ho + idx);
    }
  }
}

template <int RADIX_BITS>
__global__ __launch_bounds__(256) void pooled_radix_hist_kernel(
    const uint32_t* __restrict__ keys,
    uint32_t* __restrict__ hist,
    const int32_t n,
    const int32_t num_passes,
    const uint32_t last_pass_mask) {
  constexpr int32_t kBins = 1 << RADIX_BITS;
  constexpr uint32_t kMask = static_cast<uint32_t>(kBins - 1);
  __shared__ uint32_t s_hist[4][kBins];
  for (auto i = threadIdx.x; i < num_passes * kBins; i += 256) {
    (&s_hist[0][0])[i] = 0u;
  }
  __syncthreads();

  const auto tid = blockIdx.x * 256 + threadIdx.x;
  const auto stride = gridDim.x * 256;
  const int32_t n4 = n >> 2;
  const uint4* k4 = reinterpret_cast<const uint4*>(keys);

  if (num_passes == 4) {
    for (int32_t i = tid; i < n4; i += stride) {
      const uint4 v = __ldg(k4 + i);
      const uint32_t ks[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const uint32_t k = ks[j];
        atomicAdd(&s_hist[0][k & kMask], 1u);
        atomicAdd(&s_hist[1][(k >> RADIX_BITS) & kMask], 1u);
        atomicAdd(&s_hist[2][(k >> (2 * RADIX_BITS)) & kMask], 1u);
        atomicAdd(&s_hist[3][(k >> (3 * RADIX_BITS)) & last_pass_mask], 1u);
      }
    }
    for (int32_t i = (n4 << 2) + tid; i < n; i += stride) {
      const uint32_t k = __ldg(keys + i);
      atomicAdd(&s_hist[0][k & kMask], 1u);
      atomicAdd(&s_hist[1][(k >> RADIX_BITS) & kMask], 1u);
      atomicAdd(&s_hist[2][(k >> (2 * RADIX_BITS)) & kMask], 1u);
      atomicAdd(&s_hist[3][(k >> (3 * RADIX_BITS)) & last_pass_mask], 1u);
    }
  } else {
    for (int32_t i = tid; i < n4; i += stride) {
      const uint4 v = __ldg(k4 + i);
      const uint32_t ks[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const uint32_t k = ks[j];
#pragma unroll
        for (int32_t p = 0; p < 3; ++p) {
          if (p < num_passes) {
            const uint32_t m = (p == num_passes - 1) ? last_pass_mask : kMask;
            atomicAdd(&s_hist[p][(k >> (p * RADIX_BITS)) & m], 1u);
          }
        }
      }
    }
    for (int32_t i = (n4 << 2) + tid; i < n; i += stride) {
      const uint32_t k = __ldg(keys + i);
#pragma unroll
      for (int32_t p = 0; p < 3; ++p) {
        if (p < num_passes) {
          const uint32_t m = (p == num_passes - 1) ? last_pass_mask : kMask;
          atomicAdd(&s_hist[p][(k >> (p * RADIX_BITS)) & m], 1u);
        }
      }
    }
  }

  __syncthreads();
  for (auto i = threadIdx.x; i < num_passes * kBins; i += 256) {
    const uint32_t c = (&s_hist[0][0])[i];
    if (c != 0u) {
      atomicAdd(hist + i, c);
    }
  }
}

template <int RADIX_BITS>
__global__ __launch_bounds__(256) void pooled_hist_prefix_kernel(
    uint32_t* __restrict__ hist,
    const int32_t num_passes) {
  constexpr int kBins = 1 << RADIX_BITS;
  using BlockScan = FBGEMM_GPU_CUB_NS_PREFIX cub::BlockScan<uint32_t, kBins>;
  __shared__ typename BlockScan::TempStorage smem;
  if (threadIdx.x < kBins) {
    for (int32_t p = 0; p < num_passes; ++p) {
      const uint32_t v = hist[p * kBins + threadIdx.x];
      uint32_t out = 0;
      BlockScan(smem).ExclusiveSum(v, out);
      hist[p * kBins + threadIdx.x] = out;
      __syncthreads();
    }
  }
}

// Drop-in graph-safe onesweep radix sort agent tuned for 32-bit narrow keys:
// - 7-bit radix (128 bins) for total_hash_size_bits <= 28, 8-bit for 29..31
// - Consumes the histogram fused into linearize_index_flat_kernel
// - Uses streaming global stores (st.global.cs) to reduce L2 write-allocate
// - Keeps static shared memory <= 48 KiB (zero opt-in attribute calls during
//   CUDA graph capture)
// - Optionally unpacks packed int64 weighted (weight << 32 | bag_info) pairs
//   directly on the final pass
template <
    typename ValueT,
    int BT,
    int IPT,
    int RADIX_BITS,
    bool UNPACK_WEIGHTED>
struct PooledOnesweepAgent {
  static constexpr int kItemsPerThread = IPT;
  static constexpr int kBlockThreads = BT;
  static constexpr int kTileItems = BT * IPT;
  static constexpr int kRadixDigits = 1 << RADIX_BITS;
  static constexpr int kBinsPerThread = (kRadixDigits + BT - 1) / BT;
  static constexpr bool kFullBins = (kBinsPerThread * BT == kRadixDigits);
  static constexpr uint32_t kLookbackPartialMask = 1U << 30;
  static constexpr uint32_t kLookbackGlobalMask = 1U << 31;
  static constexpr uint32_t kLookbackValueMask =
      ~(kLookbackPartialMask | kLookbackGlobalMask);

  using BlockRadixRankT =
      FBGEMM_GPU_CUB_NS_PREFIX cub::BlockRadixRankMatchEarlyCounts<
          BT,
          RADIX_BITS,
          false,
          FBGEMM_GPU_CUB_NS_PREFIX cub::BLOCK_SCAN_RAKING_MEMOIZE,
          FBGEMM_GPU_CUB_NS_PREFIX cub::WARP_MATCH_ANY,
          1>;

  struct DigitExtractor {
    int current_bit;
    uint32_t digit_mask;
    __device__ __forceinline__ uint32_t Digit(uint32_t k) const {
      return (k >> current_bit) & digit_mask;
    }
  };

  struct TempStorage_ {
    union {
      uint32_t keys_out[kTileItems];
      ValueT values_out[kTileItems];
      typename BlockRadixRankT::TempStorage rank_temp;
    };
    union {
      uint32_t global_offsets[kRadixDigits];
      uint32_t block_idx;
    };
  };
  using TempStorage = FBGEMM_GPU_CUB_NS_PREFIX cub::Uninitialized<TempStorage_>;

  TempStorage_& s;
  uint32_t* d_lookback;
  uint32_t* d_ctrs;
  const uint32_t* d_bins_in;
  uint32_t* d_keys_out;
  const uint32_t* d_keys_in;
  ValueT* d_values_out;
  const ValueT* d_values_in;
  int32_t* d_unpacked_infos;
  float* d_unpacked_weights;
  int32_t num_items;
  int current_bit;
  uint32_t digit_mask;
  int block_idx;
  bool full_block;

  __device__ __forceinline__ int ThreadBin(int u) const {
    return threadIdx.x * kBinsPerThread + u;
  }

  __device__ __forceinline__ uint32_t Digit(uint32_t k) const {
    return (k >> current_bit) & digit_mask;
  }

  __device__ __forceinline__ void LookbackPartial(int (&bins)[kBinsPerThread]) {
#pragma unroll
    for (int u = 0; u < kBinsPerThread; ++u) {
      const int bin = ThreadBin(u);
      if (kFullBins || bin < kRadixDigits) {
        const uint32_t val =
            static_cast<uint32_t>(bins[u]) | kLookbackPartialMask;
        FBGEMM_GPU_CUB_NS_PREFIX
        cub::ThreadStore<FBGEMM_GPU_CUB_NS_PREFIX cub::STORE_VOLATILE>(
            &d_lookback[block_idx * kRadixDigits + bin], val);
      }
    }
  }

  __device__ __forceinline__ void LookbackGlobal(int (&bins)[kBinsPerThread]) {
#pragma unroll
    for (int u = 0; u < kBinsPerThread; ++u) {
      const int bin = ThreadBin(u);
      if (kFullBins || bin < kRadixDigits) {
        uint32_t inc_sum = static_cast<uint32_t>(bins[u]);
        for (int block_jdx = block_idx - 1; block_jdx >= 0; --block_jdx) {
          uint32_t val_j = 0;
          uint32_t* loc_j = &d_lookback[block_jdx * kRadixDigits + bin];
          do {
            __threadfence_block();
            val_j = FBGEMM_GPU_CUB_NS_PREFIX
                cub::ThreadLoad<FBGEMM_GPU_CUB_NS_PREFIX cub::LOAD_VOLATILE>(
                    loc_j);
          } while (val_j == 0);
          inc_sum += (val_j & kLookbackValueMask);
          if (val_j & kLookbackGlobalMask) {
            break;
          }
        }
        FBGEMM_GPU_CUB_NS_PREFIX
        cub::ThreadStore<FBGEMM_GPU_CUB_NS_PREFIX cub::STORE_VOLATILE>(
            &d_lookback[block_idx * kRadixDigits + bin],
            inc_sum | kLookbackGlobalMask);
        s.global_offsets[bin] += inc_sum - static_cast<uint32_t>(bins[u]);
      }
    }
  }

  struct CountsCallback {
    PooledOnesweepAgent& agent;
    int (&bins)[kBinsPerThread];
    uint32_t (&keys)[IPT];
    static constexpr bool EMPTY = false;
    __device__ __forceinline__ void operator()(
        int (&other_bins)[kBinsPerThread]) {
#pragma unroll
      for (int u = 0; u < kBinsPerThread; ++u) {
        bins[u] = other_bins[u];
      }
      agent.LookbackPartial(bins);
      bool sc = false;
      if (agent.full_block) {
#pragma unroll
        for (int u = 0; u < kBinsPerThread; ++u) {
          if (kFullBins || agent.ThreadBin(u) < kRadixDigits) {
            sc = sc || (bins[u] == kTileItems);
          }
        }
      }
      if (__syncthreads_or(sc)) {
        agent.ShortCircuitCopy(keys, bins);
      }
    }
  };

  __device__ __forceinline__ void StoreKeyCS(uint32_t gidx, uint32_t k) {
    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(d_keys_out + gidx), "r"(k));
  }

  __device__ __forceinline__ void StoreValCS(uint32_t gidx, ValueT v) {
    if constexpr (UNPACK_WEIGHTED) {
      const uint64_t entry = static_cast<uint64_t>(v);
      const int32_t inf = static_cast<int32_t>(entry);
      const float w = __uint_as_float(static_cast<uint32_t>(entry >> 32));
      asm volatile(
          "st.global.cs.s32 [%0], %1;" ::"l"(d_unpacked_infos + gidx),
          "r"(inf));
      asm volatile(
          "st.global.cs.f32 [%0], %1;" ::"l"(d_unpacked_weights + gidx),
          "f"(w));
    } else if constexpr (sizeof(ValueT) == 4) {
      const uint32_t u = *reinterpret_cast<const uint32_t*>(&v);
      asm volatile(
          "st.global.cs.u32 [%0], %1;" ::"l"(d_values_out + gidx), "r"(u));
    } else {
      const uint64_t u = *reinterpret_cast<const uint64_t*>(&v);
      asm volatile(
          "st.global.cs.u64 [%0], %1;" ::"l"(d_values_out + gidx), "l"(u));
    }
  }

  __device__ __forceinline__ void ShortCircuitCopy(
      uint32_t (&keys)[IPT],
      int (&bins)[kBinsPerThread]) {
    const uint32_t cbin = Digit(keys[0]);
    int offs[kBinsPerThread];
#pragma unroll
    for (int u = 0; u < kBinsPerThread; ++u) {
      const int bin = ThreadBin(u);
      offs[u] = (bin > static_cast<int>(cbin)) ? kTileItems : 0;
    }
#pragma unroll
    for (int u = 0; u < kBinsPerThread; ++u) {
      const int bin = ThreadBin(u);
      if (kFullBins || bin < kRadixDigits) {
        s.global_offsets[bin] = d_bins_in[bin] - offs[u];
      }
    }
    LookbackGlobal(bins);
    __syncthreads();
    const uint32_t goff = s.global_offsets[cbin];
    FBGEMM_GPU_CUB_NS_PREFIX cub::StoreDirectWarpStriped(
        threadIdx.x, d_keys_out + goff, keys);
    ValueT vals[IPT];
    FBGEMM_GPU_CUB_NS_PREFIX cub::LoadDirectWarpStriped(
        threadIdx.x, d_values_in + block_idx * kTileItems, vals);
    if constexpr (UNPACK_WEIGHTED) {
      const auto wid = threadIdx.x >> 5;
      const auto lane = threadIdx.x & 31;
      const uint32_t base = goff + wid * (32 * IPT);
#pragma unroll
      for (int u = 0; u < IPT; ++u) {
        StoreValCS(base + u * 32 + lane, vals[u]);
      }
    } else {
      FBGEMM_GPU_CUB_NS_PREFIX cub::StoreDirectWarpStriped(
          threadIdx.x, d_values_out + goff, vals);
    }
    FBGEMM_GPU_CUB_NS_PREFIX cub::ThreadExit();
  }

  __device__ __forceinline__ void Process() {
    uint32_t keys[IPT];
    const int tile_items =
        full_block ? kTileItems : (num_items - block_idx * kTileItems);
    if (full_block) {
      FBGEMM_GPU_CUB_NS_PREFIX cub::LoadDirectWarpStriped(
          threadIdx.x, d_keys_in + block_idx * kTileItems, keys);
    } else {
      FBGEMM_GPU_CUB_NS_PREFIX cub::LoadDirectWarpStriped(
          threadIdx.x,
          d_keys_in + block_idx * kTileItems,
          keys,
          tile_items,
          ~uint32_t{0});
    }

    int ranks[IPT];
    int excl_prefix[kBinsPerThread];
    int bins[kBinsPerThread];
    CountsCallback cb{*this, bins, keys};
    BlockRadixRankT(s.rank_temp)
        .RankKeys(
            keys,
            ranks,
            DigitExtractor{current_bit, digit_mask},
            excl_prefix,
            cb);

    __syncthreads();
#pragma unroll
    for (int u = 0; u < IPT; ++u) {
      s.keys_out[ranks[u]] = keys[u];
    }
#pragma unroll
    for (int u = 0; u < kBinsPerThread; ++u) {
      const int bin = ThreadBin(u);
      if (kFullBins || bin < kRadixDigits) {
        s.global_offsets[bin] = d_bins_in[bin] - excl_prefix[u];
      }
    }
    LookbackGlobal(bins);
    __syncthreads();

    if (full_block) {
#pragma unroll
      for (int u = 0; u < IPT; ++u) {
        const auto idx = threadIdx.x + u * BT;
        const uint32_t k = s.keys_out[idx];
        const uint32_t gidx =
            static_cast<uint32_t>(idx) + s.global_offsets[Digit(k)];
        StoreKeyCS(gidx, k);
        __syncwarp(0xffffffffu);
      }
    } else {
#pragma unroll
      for (int u = 0; u < IPT; ++u) {
        const auto idx = threadIdx.x + u * BT;
        if (idx < tile_items) {
          const uint32_t k = s.keys_out[idx];
          const uint32_t gidx =
              static_cast<uint32_t>(idx) + s.global_offsets[Digit(k)];
          d_keys_out[gidx] = k;
        }
        __syncwarp(0xffffffffu);
      }
    }

    int digits[IPT];
#pragma unroll
    for (int u = 0; u < IPT; ++u) {
      const auto idx = threadIdx.x + u * BT;
      digits[u] = static_cast<int>(Digit(s.keys_out[idx]));
    }

    ValueT vals[IPT];
    if (full_block) {
      FBGEMM_GPU_CUB_NS_PREFIX cub::LoadDirectWarpStriped(
          threadIdx.x, d_values_in + block_idx * kTileItems, vals);
    } else {
      FBGEMM_GPU_CUB_NS_PREFIX cub::LoadDirectWarpStriped(
          threadIdx.x, d_values_in + block_idx * kTileItems, vals, tile_items);
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < IPT; ++u) {
      s.values_out[ranks[u]] = vals[u];
    }
    __syncthreads();

    if (full_block) {
#pragma unroll
      for (int u = 0; u < IPT; ++u) {
        const auto idx = threadIdx.x + u * BT;
        StoreValCS(
            static_cast<uint32_t>(idx) + s.global_offsets[digits[u]],
            s.values_out[idx]);
        __syncwarp(0xffffffffu);
      }
    } else {
#pragma unroll
      for (int u = 0; u < IPT; ++u) {
        const auto idx = threadIdx.x + u * BT;
        if (idx < tile_items) {
          StoreValCS(
              static_cast<uint32_t>(idx) + s.global_offsets[digits[u]],
              s.values_out[idx]);
        }
        __syncwarp(0xffffffffu);
      }
    }
  }

  __device__ __forceinline__ PooledOnesweepAgent(
      TempStorage& ts,
      uint32_t* lb,
      uint32_t* ctrs,
      const uint32_t* bins_in,
      int32_t* ko,
      const int32_t* ki,
      ValueT* vo,
      const ValueT* vi,
      int32_t* u_inf,
      float* u_w,
      int32_t n,
      int cbit,
      uint32_t dmask)
      : s(ts.Alias()),
        d_lookback(lb),
        d_ctrs(ctrs),
        d_bins_in(bins_in),
        d_keys_out(reinterpret_cast<uint32_t*>(ko)),
        d_keys_in(reinterpret_cast<const uint32_t*>(ki)),
        d_values_out(vo),
        d_values_in(vi),
        d_unpacked_infos(u_inf),
        d_unpacked_weights(u_w),
        num_items(n),
        current_bit(cbit),
        digit_mask(dmask) {
    if (threadIdx.x == 0) {
      s.block_idx = atomicAdd(d_ctrs, 1u);
    }
    __syncthreads();
    block_idx = static_cast<int>(s.block_idx);
    full_block = (block_idx + 1) * kTileItems <= num_items;
  }
};

template <
    typename ValueT,
    int BT,
    int IPT,
    int RADIX_BITS,
    bool UNPACK_WEIGHTED>
__global__ __launch_bounds__(BT, 2) void pooled_radix_onesweep_kernel(
    uint32_t* lb,
    uint32_t* ctrs,
    const uint32_t* bins_in,
    int32_t* ko,
    const int32_t* ki,
    ValueT* vo,
    const ValueT* vi,
    int32_t* u_inf,
    float* u_w,
    int32_t n,
    int cbit,
    uint32_t dmask) {
  using Agent =
      PooledOnesweepAgent<ValueT, BT, IPT, RADIX_BITS, UNPACK_WEIGHTED>;
  __shared__ typename Agent::TempStorage ts;
  Agent(ts, lb, ctrs, bins_in, ko, ki, vo, vi, u_inf, u_w, n, cbit, dmask)
      .Process();
}

template <typename ValueT, int RADIX_BITS>
static void launch_pooled_radix_sort(
    Tensor& linear_indices,
    Tensor& linear_indices_sorted,
    Tensor& infos,
    Tensor& infos_sorted,
    int32_t n_items,
    int32_t total_hash_size_bits,
    bool weighted_unpack,
    int32_t* unpacked_infos,
    float* unpacked_weights,
    at::cuda::CUDAStream stream) {
  constexpr int kBT = 384;
  constexpr int kIPT = (sizeof(ValueT) == 4) ? 23 : 15;
  constexpr int kTile = kBT * kIPT;
  constexpr int kBins = 1 << RADIX_BITS;
  const int32_t num_passes =
      (total_hash_size_bits + RADIX_BITS - 1) / RADIX_BITS;
  const int32_t num_tiles = (n_items + kTile - 1) / kTile;
  const int32_t last_bits =
      total_hash_size_bits - (num_passes - 1) * RADIX_BITS;
  const uint32_t last_pass_mask = (uint32_t{1} << last_bits) - 1u;

  auto radix_hist = at::zeros(
      {static_cast<int64_t>(num_passes) * kBins},
      linear_indices.options().dtype(at::kInt));
  auto* hist_ptr = reinterpret_cast<uint32_t*>(radix_hist.data_ptr<int32_t>());

  const int32_t hist_grid_cap =
      at::cuda::getCurrentDeviceProperties()->multiProcessorCount * 4;
  const int32_t hist_grid = std::max<int32_t>(
      1, std::min<int32_t>(((n_items >> 2) + 255) / 256, hist_grid_cap));
  FBGEMM_LAUNCH_KERNEL(
      (pooled_radix_hist_kernel<RADIX_BITS>),
      static_cast<unsigned int>(hist_grid),
      256,
      0,
      stream,
      reinterpret_cast<const uint32_t*>(
          linear_indices.const_data_ptr<int32_t>()),
      hist_ptr,
      n_items,
      num_passes,
      last_pass_mask);

  FBGEMM_LAUNCH_KERNEL(
      (pooled_hist_prefix_kernel<RADIX_BITS>),
      1,
      256,
      0,
      stream,
      hist_ptr,
      num_passes);

  auto ctrs = at::zeros({num_passes}, linear_indices.options().dtype(at::kInt));
  auto lb = at::empty(
      {static_cast<int64_t>(num_tiles) * kBins},
      linear_indices.options().dtype(at::kInt));

  auto* ctrs_ptr = reinterpret_cast<uint32_t*>(ctrs.data_ptr<int32_t>());
  auto* lb_ptr = reinterpret_cast<uint32_t*>(lb.data_ptr<int32_t>());

  int32_t* ki = linear_indices.data_ptr<int32_t>();
  int32_t* ko = linear_indices_sorted.data_ptr<int32_t>();
  ValueT* vi = infos.data_ptr<ValueT>();
  ValueT* vo = infos_sorted.data_ptr<ValueT>();

  for (int32_t p = 0; p < num_passes; ++p) {
    AT_CUDA_CHECK(cudaMemsetAsync(
        lb_ptr,
        0,
        static_cast<size_t>(num_tiles) * kBins * sizeof(uint32_t),
        stream.stream()));
    const int32_t cbit = p * RADIX_BITS;
    const int32_t pass_bits =
        std::min<int32_t>(RADIX_BITS, total_hash_size_bits - cbit);
    const uint32_t dmask = (uint32_t{1} << pass_bits) - 1u;
    if (weighted_unpack && p == num_passes - 1) {
      if constexpr (sizeof(ValueT) == sizeof(int64_t)) {
        FBGEMM_LAUNCH_KERNEL(
            (pooled_radix_onesweep_kernel<ValueT, kBT, kIPT, RADIX_BITS, true>),
            static_cast<unsigned int>(num_tiles),
            kBT,
            0,
            stream,
            lb_ptr,
            ctrs_ptr + p,
            hist_ptr + p * kBins,
            ko,
            ki,
            vo,
            vi,
            unpacked_infos,
            unpacked_weights,
            n_items,
            cbit,
            dmask);
      }
    } else {
      FBGEMM_LAUNCH_KERNEL(
          (pooled_radix_onesweep_kernel<ValueT, kBT, kIPT, RADIX_BITS, false>),
          static_cast<unsigned int>(num_tiles),
          kBT,
          0,
          stream,
          lb_ptr,
          ctrs_ptr + p,
          hist_ptr + p * kBins,
          ko,
          ki,
          vo,
          vi,
          nullptr,
          nullptr,
          n_items,
          cbit,
          dmask);
    }
    std::swap(ki, ko);
    std::swap(vi, vo);
  }

  if (ki != linear_indices_sorted.data_ptr<int32_t>()) {
    std::swap(linear_indices, linear_indices_sorted);
  }
  if (!weighted_unpack && vi != infos_sorted.data_ptr<ValueT>()) {
    std::swap(infos, infos_sorted);
  }
}

// Device-driven adaptive direct-low-127 + high-slice 7-bit radix sort.
// Completely CUDA-graph safe (zero host sync, fixed launch sequence): when at
// least half the keys lie in [0, 128), one 129-bin Onesweep pass places all
// low keys in final sorted order and compacts high keys (>= 128) into [z0, n),
// so the 7-bit passes run only on the compacted high slice.
struct AdaptiveSortMeta {
  uint32_t use_direct_low;
  uint32_t z0;
  uint32_t n_high;
  uint32_t high_tiles;
};

__global__ __launch_bounds__(256) void pooled_radix_hist_adaptive7_kernel(
    const uint32_t* __restrict__ keys,
    uint32_t* __restrict__ hist,
    uint32_t* __restrict__ low_hist,
    const int32_t n,
    const int32_t num_passes,
    const uint32_t last_pass_mask) {
  constexpr int32_t kBins = 128;
  constexpr uint32_t kMask = 127u;
  __shared__ uint32_t s_hist[4][kBins];
  __shared__ uint32_t s_low[kBins];
  for (auto i = threadIdx.x; i < num_passes * kBins; i += 256) {
    (&s_hist[0][0])[i] = 0u;
  }
  if (threadIdx.x < kBins) {
    s_low[threadIdx.x] = 0u;
  }
  __syncthreads();

  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  const uint32_t stride = gridDim.x * 256u;
  const uint32_t n4 = static_cast<uint32_t>(n) >> 2;
  const auto* k4 = reinterpret_cast<const uint4*>(keys);

  auto accum_key = [&](const uint32_t k) {
    if (num_passes >= 1) {
      atomicAdd(&s_hist[0][k & kMask], 1u);
    }
    if (num_passes >= 2) {
      const uint32_t m1 = (num_passes == 2) ? last_pass_mask : kMask;
      atomicAdd(&s_hist[1][(k >> 7) & m1], 1u);
    }
    if (num_passes >= 3) {
      const uint32_t m2 = (num_passes == 3) ? last_pass_mask : kMask;
      atomicAdd(&s_hist[2][(k >> 14) & m2], 1u);
    }
    if (num_passes >= 4) {
      atomicAdd(&s_hist[3][(k >> 21) & last_pass_mask], 1u);
    }
  };

  for (uint32_t i = tid; i < n4; i += stride) {
    const uint4 v = __ldg(k4 + i);
    accum_key(v.x);
    accum_key(v.y);
    accum_key(v.z);
    accum_key(v.w);
    const uint32_t any_low = static_cast<uint32_t>(v.x < 128u) |
        static_cast<uint32_t>(v.y < 128u) | static_cast<uint32_t>(v.z < 128u) |
        static_cast<uint32_t>(v.w < 128u);
    if (any_low != 0u) {
      if (v.x < 128u) {
        atomicAdd(&s_low[v.x], 1u);
      }
      if (v.y < 128u) {
        atomicAdd(&s_low[v.y], 1u);
      }
      if (v.z < 128u) {
        atomicAdd(&s_low[v.z], 1u);
      }
      if (v.w < 128u) {
        atomicAdd(&s_low[v.w], 1u);
      }
    }
  }
  for (uint32_t i = (n4 << 2) + tid; i < static_cast<uint32_t>(n);
       i += stride) {
    const uint32_t k = __ldg(keys + i);
    accum_key(k);
    if (k < 128u) {
      atomicAdd(&s_low[k], 1u);
    }
  }
  __syncthreads();

  if (threadIdx.x < kBins) {
    for (int32_t p = 0; p < num_passes; ++p) {
      const uint32_t c = s_hist[p][threadIdx.x];
      if (c != 0u) {
        atomicAdd(hist + p * kBins + threadIdx.x, c);
      }
    }
    const uint32_t lc = s_low[threadIdx.x];
    if (lc != 0u) {
      atomicAdd(low_hist + threadIdx.x, lc);
    }
  }
}

__global__ __launch_bounds__(256) void pooled_adaptive_prefix7_kernel(
    uint32_t* __restrict__ hist,
    uint32_t* __restrict__ low_hist,
    AdaptiveSortMeta* __restrict__ meta,
    const int32_t n,
    const int32_t num_passes,
    const int32_t tile_items) {
  using Scan256 = FBGEMM_GPU_CUB_NS_PREFIX cub::BlockScan<uint32_t, 256>;
  __shared__ typename Scan256::TempStorage smem;
  __shared__ uint32_t s_use;
  __shared__ uint32_t s_z0;

  const uint32_t my_low = (threadIdx.x < 128u) ? low_hist[threadIdx.x] : 0u;
  uint32_t low_out = 0u;
  uint32_t z0_total = 0u;
  Scan256(smem).ExclusiveSum(my_low, low_out, z0_total);
  if (threadIdx.x == 0) {
    const uint32_t z0 = z0_total;
    const uint32_t n_hi = static_cast<uint32_t>(n) - z0;
    const uint32_t use =
        (num_passes >= 2 && z0 >= (static_cast<uint32_t>(n) >> 1)) ? 1u : 0u;
    s_use = use;
    s_z0 = z0;
    meta->use_direct_low = use;
    meta->z0 = use ? z0 : 0u;
    meta->n_high = use ? n_hi : static_cast<uint32_t>(n);
    meta->high_tiles = (meta->n_high + static_cast<uint32_t>(tile_items) - 1u) /
        static_cast<uint32_t>(tile_items);
  }
  if (threadIdx.x < 128u) {
    low_hist[threadIdx.x] = low_out;
  } else if (threadIdx.x == 128u) {
    low_hist[128] = z0_total;
  }
  __syncthreads();

  const uint32_t use = s_use;
  const uint32_t z0 = s_z0;
  for (int32_t p = 0; p < num_passes; ++p) {
    uint32_t c = 0u;
    if (threadIdx.x < 128u) {
      c = hist[p * 128 + threadIdx.x];
      if (use != 0u) {
        if (p == 0) {
          c -= my_low;
        } else if (threadIdx.x == 0u) {
          c -= z0;
        }
      }
    }
    uint32_t out = 0u;
    Scan256(smem).ExclusiveSum(c, out);
    if (threadIdx.x < 128u) {
      hist[p * 128 + threadIdx.x] = out;
    }
    __syncthreads();
  }
}

struct DirectLowDigitExtractor {
  __device__ __forceinline__ uint32_t Digit(uint32_t k) const {
    return (k < 128u) ? k : 128u;
  }
};

struct DirectLowLookbackCB {
  uint32_t* lb;
  int bidx;
  int (&bins)[1];
  static constexpr bool EMPTY = false;
  __device__ __forceinline__ void operator()(int (&ob)[1]) {
    bins[0] = ob[0];
    if (threadIdx.x < 129) {
      FBGEMM_GPU_CUB_NS_PREFIX
      cub::ThreadStore<FBGEMM_GPU_CUB_NS_PREFIX cub::STORE_VOLATILE>(
          &lb[bidx * 129 + threadIdx.x], uint32_t(bins[0]) | (1u << 30));
    }
  }
};

__global__ __launch_bounds__(256) void pooled_zero_lb_if_direct_low_kernel(
    uint32_t* __restrict__ lb,
    const AdaptiveSortMeta* __restrict__ meta,
    const size_t count) {
  if (meta->use_direct_low == 0u) {
    return;
  }
  const size_t tid = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
  const size_t n4 = count >> 2;
  auto* p4 = reinterpret_cast<uint4*>(lb);
  for (size_t i = tid; i < n4; i += stride) {
    p4[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  for (size_t i = (n4 << 2) + tid; i < count; i += stride) {
    lb[i] = 0u;
  }
}

__global__ __launch_bounds__(256) void pooled_zero_lb_bounded_kernel(
    uint32_t* __restrict__ lb,
    const AdaptiveSortMeta* __restrict__ meta) {
  const size_t count = static_cast<size_t>(meta->high_tiles) * 128u;
  const size_t tid = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
  const size_t n4 = count >> 2;
  auto* p4 = reinterpret_cast<uint4*>(lb);
  for (size_t i = tid; i < n4; i += stride) {
    p4[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  for (size_t i = (n4 << 2) + tid; i < count; i += stride) {
    lb[i] = 0u;
  }
}

template <int BT, int IPT>
__global__ __launch_bounds__(BT, 2) void pooled_direct_low_onesweep_kernel(
    uint32_t* lb,
    uint32_t* ctr,
    const uint32_t* low_offs,
    int32_t* ko,
    const int32_t* ki,
    int32_t* vo,
    const int32_t* vi,
    const AdaptiveSortMeta* meta,
    const int32_t n) {
  if (meta->use_direct_low == 0u) {
    return;
  }
  constexpr int kTile = BT * IPT;
  using RankT = FBGEMM_GPU_CUB_NS_PREFIX cub::BlockRadixRankMatchEarlyCounts<
      BT,
      8,
      false,
      FBGEMM_GPU_CUB_NS_PREFIX cub::BLOCK_SCAN_RAKING_MEMOIZE,
      FBGEMM_GPU_CUB_NS_PREFIX cub::WARP_MATCH_ANY,
      1>;
  __shared__ union {
    uint32_t keys_out[kTile];
    int32_t vals_out[kTile];
    typename RankT::TempStorage rank_temp;
  } s;
  __shared__ uint32_t s_goff[256];
  __shared__ uint32_t s_bidx;
  if (threadIdx.x == 0) {
    s_bidx = atomicAdd(ctr, 1u);
  }
  __syncthreads();
  const int bidx = static_cast<int>(s_bidx);
  const bool full = (bidx + 1) * kTile <= n;
  const int tile_items = full ? kTile : (n - bidx * kTile);

  uint32_t keys[IPT];
  const auto* uki = reinterpret_cast<const uint32_t*>(ki) + bidx * kTile;
  if (full) {
    FBGEMM_GPU_CUB_NS_PREFIX cub::LoadDirectWarpStriped(threadIdx.x, uki, keys);
  } else {
    FBGEMM_GPU_CUB_NS_PREFIX cub::LoadDirectWarpStriped(
        threadIdx.x, uki, keys, tile_items, ~uint32_t{0});
  }

  int ranks[IPT];
  int excl[1];
  int bins[1];
  DirectLowLookbackCB cb{lb, bidx, bins};
  RankT(s.rank_temp).RankKeys(keys, ranks, DirectLowDigitExtractor{}, excl, cb);
  __syncthreads();
#pragma unroll
  for (int u = 0; u < IPT; ++u) {
    s.keys_out[ranks[u]] = keys[u];
  }
  if (threadIdx.x < 129) {
    uint32_t inc = static_cast<uint32_t>(bins[0]);
    for (int j = bidx - 1; j >= 0; --j) {
      uint32_t vj = 0u;
      uint32_t* loc = &lb[j * 129 + threadIdx.x];
      do {
        __threadfence_block();
        vj = FBGEMM_GPU_CUB_NS_PREFIX
            cub::ThreadLoad<FBGEMM_GPU_CUB_NS_PREFIX cub::LOAD_VOLATILE>(loc);
      } while (vj == 0u);
      inc += (vj & 0x3fffffffu);
      if (vj & (1u << 31)) {
        break;
      }
    }
    FBGEMM_GPU_CUB_NS_PREFIX
    cub::ThreadStore<FBGEMM_GPU_CUB_NS_PREFIX cub::STORE_VOLATILE>(
        &lb[bidx * 129 + threadIdx.x], inc | (1u << 31));
    s_goff[threadIdx.x] = low_offs[threadIdx.x] + inc -
        static_cast<uint32_t>(bins[0]) - static_cast<uint32_t>(excl[0]);
  }
  __syncthreads();

  auto* uko = reinterpret_cast<uint32_t*>(ko);
  if (full) {
#pragma unroll
    for (int u = 0; u < IPT; ++u) {
      const auto idx = threadIdx.x + u * BT;
      const uint32_t k = s.keys_out[idx];
      const uint32_t d = (k < 128u) ? k : 128u;
      asm volatile(
          "st.global.cs.u32 [%0], %1;" ::"l"(
              uko + static_cast<uint32_t>(idx) + s_goff[d]),
          "r"(k));
      __syncwarp(0xffffffffu);
    }
  } else {
#pragma unroll
    for (int u = 0; u < IPT; ++u) {
      const auto idx = threadIdx.x + u * BT;
      if (idx < tile_items) {
        const uint32_t k = s.keys_out[idx];
        const uint32_t d = (k < 128u) ? k : 128u;
        uko[static_cast<uint32_t>(idx) + s_goff[d]] = k;
      }
      __syncwarp(0xffffffffu);
    }
  }

  int digits[IPT];
#pragma unroll
  for (int u = 0; u < IPT; ++u) {
    const uint32_t k = s.keys_out[threadIdx.x + u * BT];
    digits[u] = static_cast<int>((k < 128u) ? k : 128u);
  }
  int32_t vals[IPT];
  if (full) {
    FBGEMM_GPU_CUB_NS_PREFIX cub::LoadDirectWarpStriped(
        threadIdx.x, vi + bidx * kTile, vals);
  } else {
    FBGEMM_GPU_CUB_NS_PREFIX cub::LoadDirectWarpStriped(
        threadIdx.x, vi + bidx * kTile, vals, tile_items);
  }
  __syncthreads();
#pragma unroll
  for (int u = 0; u < IPT; ++u) {
    s.vals_out[ranks[u]] = vals[u];
  }
  __syncthreads();
  if (full) {
#pragma unroll
    for (int u = 0; u < IPT; ++u) {
      const auto idx = threadIdx.x + u * BT;
      asm volatile(
          "st.global.cs.s32 [%0], %1;" ::"l"(
              vo + static_cast<uint32_t>(idx) + s_goff[digits[u]]),
          "r"(s.vals_out[idx]));
      __syncwarp(0xffffffffu);
    }
  } else {
#pragma unroll
    for (int u = 0; u < IPT; ++u) {
      const auto idx = threadIdx.x + u * BT;
      if (idx < tile_items) {
        vo[static_cast<uint32_t>(idx) + s_goff[digits[u]]] = s.vals_out[idx];
      }
      __syncwarp(0xffffffffu);
    }
  }
}

template <int BT, int IPT>
__global__ __launch_bounds__(BT, 2) void pooled_radix_onesweep_adaptive7_kernel(
    uint32_t* lb,
    uint32_t* ctr,
    const uint32_t* bins_in,
    int32_t* k0,
    int32_t* k1,
    int32_t* v0,
    int32_t* v1,
    const AdaptiveSortMeta* meta,
    const int pass,
    const int cbit,
    const uint32_t dmask) {
  if (blockIdx.x >= meta->high_tiles) {
    return;
  }
  const uint32_t use = meta->use_direct_low;
  const uint32_t z0 = meta->z0;
  const int32_t n = static_cast<int32_t>(meta->n_high);
  const bool flip = ((pass & 1) ^ static_cast<int>(use)) != 0;
  int32_t* ki = (flip ? k1 : k0) + z0;
  int32_t* ko = (flip ? k0 : k1) + z0;
  int32_t* vi = (flip ? v1 : v0) + z0;
  int32_t* vo = (flip ? v0 : v1) + z0;
  using Agent = PooledOnesweepAgent<int32_t, BT, IPT, 7, false>;
  __shared__ typename Agent::TempStorage ts;
  Agent(ts, lb, ctr, bins_in, ko, ki, vo, vi, nullptr, nullptr, n, cbit, dmask)
      .Process();
}

__global__ __launch_bounds__(256) void pooled_copy_vals_if_direct_low_kernel(
    const int32_t* __restrict__ src,
    int32_t* __restrict__ dst,
    const AdaptiveSortMeta* __restrict__ meta,
    const int32_t n) {
  if (meta->use_direct_low == 0u) {
    return;
  }
  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  const uint32_t stride = gridDim.x * 256u;
  const uint32_t n4 = static_cast<uint32_t>(n) >> 2;
  const auto* s4 = reinterpret_cast<const uint4*>(src);
  auto* d4 = reinterpret_cast<uint4*>(dst);
  for (uint32_t i = tid; i < n4; i += stride) {
    d4[i] = __ldg(s4 + i);
  }
  for (uint32_t i = (n4 << 2) + tid; i < static_cast<uint32_t>(n);
       i += stride) {
    dst[i] = __ldg(src + i);
  }
}

__global__ __launch_bounds__(256) void pooled_copy_high_if_direct_low_kernel(
    const int32_t* __restrict__ k_src,
    int32_t* __restrict__ k_dst,
    const int32_t* __restrict__ v_src,
    int32_t* __restrict__ v_dst,
    const AdaptiveSortMeta* __restrict__ meta) {
  if (meta->use_direct_low == 0u) {
    return;
  }
  const uint32_t z0 = meta->z0;
  const uint32_t nh = meta->n_high;
  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  const uint32_t stride = gridDim.x * 256u;
  for (uint32_t i = tid; i < nh; i += stride) {
    k_dst[z0 + i] = __ldg(k_src + z0 + i);
    v_dst[z0 + i] = __ldg(v_src + z0 + i);
  }
}

static Tensor launch_pooled_radix_sort_adaptive7(
    Tensor& linear_indices,
    Tensor& linear_indices_sorted,
    Tensor& infos,
    Tensor& infos_sorted,
    const int32_t n_items,
    const int32_t total_hash_size_bits,
    at::cuda::CUDAStream stream) {
  constexpr int kBT = 384;
  constexpr int kIPT = 23;
  constexpr int kTile = kBT * kIPT;
  constexpr int kBins = 128;
  const int32_t num_passes = (total_hash_size_bits + 6) / 7;
  const int32_t num_tiles = (n_items + kTile - 1) / kTile;
  const int32_t last_bits = total_hash_size_bits - (num_passes - 1) * 7;
  const uint32_t last_pass_mask = (uint32_t{1} << last_bits) - 1u;

  auto radix_hist = at::zeros(
      {static_cast<int64_t>(num_passes) * kBins},
      linear_indices.options().dtype(at::kInt));
  auto low_hist = at::zeros({256}, linear_indices.options().dtype(at::kInt));
  auto meta_t = at::empty(
      {static_cast<int64_t>(sizeof(AdaptiveSortMeta))},
      linear_indices.options().dtype(at::kByte));
  auto* hist_ptr = reinterpret_cast<uint32_t*>(radix_hist.data_ptr<int32_t>());
  auto* low_ptr = reinterpret_cast<uint32_t*>(low_hist.data_ptr<int32_t>());
  auto* meta_ptr = reinterpret_cast<AdaptiveSortMeta*>(meta_t.data_ptr());

  const int32_t sms =
      at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int32_t hist_grid = std::max<int32_t>(
      1, std::min<int32_t>(((n_items >> 2) + 255) / 256, sms * 4));
  FBGEMM_LAUNCH_KERNEL(
      pooled_radix_hist_adaptive7_kernel,
      static_cast<unsigned int>(hist_grid),
      256,
      0,
      stream,
      reinterpret_cast<const uint32_t*>(
          linear_indices.const_data_ptr<int32_t>()),
      hist_ptr,
      low_ptr,
      n_items,
      num_passes,
      last_pass_mask);

  FBGEMM_LAUNCH_KERNEL(
      pooled_adaptive_prefix7_kernel,
      1,
      256,
      0,
      stream,
      hist_ptr,
      low_ptr,
      meta_ptr,
      n_items,
      num_passes,
      kTile);

  auto ctrs =
      at::zeros({num_passes + 1}, linear_indices.options().dtype(at::kInt));
  auto lb = at::empty(
      {static_cast<int64_t>(num_tiles) * 129},
      linear_indices.options().dtype(at::kInt));
  auto* ctrs_ptr = reinterpret_cast<uint32_t*>(ctrs.data_ptr<int32_t>());
  auto* lb_ptr = reinterpret_cast<uint32_t*>(lb.data_ptr<int32_t>());

  int32_t* k0 = linear_indices.data_ptr<int32_t>();
  int32_t* k1 = linear_indices_sorted.data_ptr<int32_t>();
  int32_t* v0 = infos.data_ptr<int32_t>();
  int32_t* v1 = infos_sorted.data_ptr<int32_t>();

  FBGEMM_LAUNCH_KERNEL(
      pooled_zero_lb_if_direct_low_kernel,
      static_cast<unsigned int>(sms * 4),
      256,
      0,
      stream,
      lb_ptr,
      meta_ptr,
      static_cast<size_t>(num_tiles) * 129u);
  FBGEMM_LAUNCH_KERNEL(
      (pooled_direct_low_onesweep_kernel<kBT, kIPT>),
      static_cast<unsigned int>(num_tiles),
      kBT,
      0,
      stream,
      lb_ptr,
      ctrs_ptr + num_passes,
      low_ptr,
      k1,
      k0,
      v1,
      v0,
      meta_ptr,
      n_items);

  for (int32_t p = 0; p < num_passes; ++p) {
    FBGEMM_LAUNCH_KERNEL(
        pooled_zero_lb_bounded_kernel,
        static_cast<unsigned int>(sms * 4),
        256,
        0,
        stream,
        lb_ptr,
        meta_ptr);
    const int32_t cbit = p * 7;
    const int32_t pass_bits = std::min<int32_t>(7, total_hash_size_bits - cbit);
    const uint32_t dmask = (uint32_t{1} << pass_bits) - 1u;
    FBGEMM_LAUNCH_KERNEL(
        (pooled_radix_onesweep_adaptive7_kernel<kBT, kIPT>),
        static_cast<unsigned int>(num_tiles),
        kBT,
        0,
        stream,
        lb_ptr,
        ctrs_ptr + p,
        hist_ptr + p * kBins,
        k0,
        k1,
        v0,
        v1,
        meta_ptr,
        p,
        cbit,
        dmask);
  }

  if ((num_passes & 1) == 0) {
    FBGEMM_LAUNCH_KERNEL(
        pooled_copy_vals_if_direct_low_kernel,
        static_cast<unsigned int>(sms * 8),
        256,
        0,
        stream,
        v1,
        v0,
        meta_ptr,
        n_items);
    std::swap(linear_indices, linear_indices_sorted);
    std::swap(infos, infos_sorted);
    return meta_t;
  }
  FBGEMM_LAUNCH_KERNEL(
      pooled_copy_high_if_direct_low_kernel,
      static_cast<unsigned int>(sms * 8),
      256,
      0,
      stream,
      k0,
      k1,
      v0,
      v1,
      meta_ptr);
  return Tensor{};
}

// Zero-spill vectorized 128-bit single-pass run-key + cumulative-offset
// extractor for sorted int32 keys. Keeps static SMEM at 40 KiB (< 48 KiB) for
// zero-setup CUDA graph capture and writes num_runs + cum_lengths[num_runs] = n
// in the final tile (eliminating write_cum_tail_kernel).
constexpr int32_t kExtractBlock = 256;
constexpr int32_t kExtractSteps = 5;
constexpr int32_t kExtractTile = kExtractBlock * 4 * kExtractSteps; // 5120

__global__ void init_extract_tile_state_kernel(
    FBGEMM_GPU_CUB_NS_PREFIX cub::ScanTileState<int32_t> ts,
    int32_t num_tiles) {
  ts.InitializeStatus(num_tiles);
}

struct Int32Add {
  __device__ __forceinline__ int32_t operator()(int32_t a, int32_t b) const {
    return a + b;
  }
};

__global__ __launch_bounds__(kExtractBlock, 2) void pooled_extract_runs_kernel(
    const int32_t* __restrict__ keys_primary,
    const int32_t* __restrict__ keys_alt,
    const AdaptiveSortMeta* __restrict__ adaptive_meta,
    int32_t* __restrict__ run_keys,
    int32_t* __restrict__ cum_lengths,
    int32_t* __restrict__ num_runs_out,
    FBGEMM_GPU_CUB_NS_PREFIX cub::ScanTileState<int32_t> tile_state,
    int32_t n,
    int32_t num_tiles) {
  const int32_t* __restrict__ keys =
      (adaptive_meta != nullptr && adaptive_meta->use_direct_low != 0u)
      ? keys_alt
      : keys_primary;
  constexpr int32_t kWarps = kExtractBlock / 32;
  constexpr int32_t kWarpTile = 32 * 4 * kExtractSteps;
  using TilePrefixOp = FBGEMM_GPU_CUB_NS_PREFIX cub::TilePrefixCallbackOp<
      int32_t,
      Int32Add,
      FBGEMM_GPU_CUB_NS_PREFIX cub::ScanTileState<int32_t>>;

  __shared__ int32_t s_keys[kExtractTile];
  __shared__ int32_t s_offs[kExtractTile];
  __shared__ typename TilePrefixOp::TempStorage s_prefix;
  __shared__ int32_t s_warp_cnt[kWarps];
  __shared__ int32_t s_tile_excl;

  const auto tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  const auto tile_id = blockIdx.x;
  const int32_t tile_start = tile_id * kExtractTile;
  const int32_t warp_start = tile_start + wid * kWarpTile;

  int32_t ks[kExtractSteps][4];
  uint8_t masks[kExtractSteps];
  int32_t step_lane_excl[kExtractSteps];
  int32_t warp_total = 0;

  int32_t prev_step_last =
      (warp_start > 0 && warp_start < n) ? __ldg(keys + warp_start - 1) : 0;

  if (tile_start + kExtractTile <= n) {
#pragma unroll
    for (int32_t s = 0; s < kExtractSteps; ++s) {
      const int32_t base = warp_start + s * 128 + lane * 4;
      const int4 v = __ldg(reinterpret_cast<const int4*>(keys + base));
      ks[s][0] = v.x;
      ks[s][1] = v.y;
      ks[s][2] = v.z;
      ks[s][3] = v.w;
      const int32_t up = __shfl_up_sync(0xffffffffu, v.w, 1);
      const int32_t prev = (lane == 0) ? prev_step_last : up;
      prev_step_last = __shfl_sync(0xffffffffu, v.w, 31);
      uint8_t m = 0;
      if (base == 0 || v.x != prev) {
        m |= 1u;
      }
      if (v.y != v.x) {
        m |= 2u;
      }
      if (v.z != v.y) {
        m |= 4u;
      }
      if (v.w != v.z) {
        m |= 8u;
      }
      masks[s] = m;
      const int32_t c = __popc(m);
      int32_t x = c;
#pragma unroll
      for (int32_t off = 1; off < 32; off <<= 1) {
        const int32_t u = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) {
          x += u;
        }
      }
      step_lane_excl[s] = warp_total + (x - c);
      warp_total += __shfl_sync(0xffffffffu, x, 31);
    }
  } else {
#pragma unroll
    for (int32_t s = 0; s < kExtractSteps; ++s) {
      const int32_t base = warp_start + s * 128 + lane * 4;
      int32_t last_k = 0;
      uint8_t m = 0;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const int32_t pos = base + j;
        if (pos < n) {
          const int32_t k = __ldg(keys + pos);
          ks[s][j] = k;
          last_k = k;
        }
      }
      const int32_t up = __shfl_up_sync(0xffffffffu, last_k, 1);
      int32_t prev = (lane == 0) ? prev_step_last : up;
      prev_step_last = __shfl_sync(0xffffffffu, last_k, 31);
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const int32_t pos = base + j;
        if (pos < n) {
          const int32_t k = ks[s][j];
          if (pos == 0 || k != prev) {
            m |= static_cast<uint8_t>(1u << j);
          }
          prev = k;
        }
      }
      masks[s] = m;
      const int32_t c = __popc(m);
      int32_t x = c;
#pragma unroll
      for (int32_t off = 1; off < 32; off <<= 1) {
        const int32_t u = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) {
          x += u;
        }
      }
      step_lane_excl[s] = warp_total + (x - c);
      warp_total += __shfl_sync(0xffffffffu, x, 31);
    }
  }

  if (lane == 31) {
    s_warp_cnt[wid] = warp_total;
  }
  __syncthreads();

  int32_t warp_excl = 0;
  int32_t tile_total = 0;
#pragma unroll
  for (int32_t w = 0; w < kWarps; ++w) {
    if (w < wid) {
      warp_excl += s_warp_cnt[w];
    }
    tile_total += s_warp_cnt[w];
  }

  if (wid == 0) {
    if (tile_id == 0) {
      if (lane == 0) {
        tile_state.SetInclusive(0, tile_total);
        s_tile_excl = 0;
      }
    } else {
      TilePrefixOp prefix_op(tile_state, s_prefix, Int32Add{}, tile_id);
      const int32_t excl = prefix_op(tile_total);
      if (lane == 0) {
        s_tile_excl = excl;
      }
    }
  }

#pragma unroll
  for (int32_t s = 0; s < kExtractSteps; ++s) {
    const uint8_t m = masks[s];
    if (m != 0u) {
      int32_t dst = warp_excl + step_lane_excl[s];
      const int32_t base = warp_start + s * 128 + lane * 4;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        if (m & (1u << j)) {
          s_keys[dst] = ks[s][j];
          s_offs[dst] = base + j;
          ++dst;
        }
      }
    }
  }
  __syncthreads();

  const int32_t excl = s_tile_excl;
  for (int32_t i = tid; i < tile_total; i += kExtractBlock) {
    const int32_t k = s_keys[i];
    const int32_t o = s_offs[i];
    asm volatile(
        "st.global.cs.s32 [%0], %1;" ::"l"(run_keys + excl + i), "r"(k));
    asm volatile(
        "st.global.cs.s32 [%0], %1;" ::"l"(cum_lengths + excl + i), "r"(o));
  }
  if (tile_id == num_tiles - 1 && tid == 0) {
    const int32_t tot = excl + tile_total;
    *num_runs_out = tot;
    cum_lengths[tot] = n;
  }
}
#endif

template <typename index_t, typename info_acc_t, bool vbe, typename key_t>
static bool launch_linearize_flat(
    [[maybe_unused]] const Tensor& hash_size_cumsum,
    [[maybe_unused]] const Tensor& indices,
    [[maybe_unused]] const Tensor& offsets,
    [[maybe_unused]] Tensor& infos,
    [[maybe_unused]] Tensor& linear_indices,
    [[maybe_unused]] int64_t info_B_num_bits,
    [[maybe_unused]] const std::optional<Tensor>& vbe_b_t_map,
    [[maybe_unused]] const std::optional<Tensor>& vbe_B_offsets,
    [[maybe_unused]] int64_t total_B,
    [[maybe_unused]] int64_t T,
    [[maybe_unused]] const Tensor* per_sample_weights) {
#ifndef USE_ROCM
  if (total_B > 0 && indices.numel() > 0) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto grid = std::min<int64_t>(
        (total_B + kFlatLinearizeThreads - 1) / kFlatLinearizeThreads,
        int64_t{1024} * 16);
    FBGEMM_LAUNCH_KERNEL(
        (linearize_index_flat_kernel<index_t, info_acc_t, vbe, key_t>),
        static_cast<unsigned int>(grid),
        kFlatLinearizeThreads,
        0,
        stream,
        hash_size_cumsum.const_data_ptr<int64_t>(),
        indices.const_data_ptr<index_t>(),
        offsets.const_data_ptr<index_t>(),
        infos.data_ptr<info_acc_t>(),
        linear_indices.data_ptr<key_t>(),
        static_cast<int32_t>(info_B_num_bits),
        (vbe && vbe_b_t_map.has_value())
            ? reinterpret_cast<const uint32_t*>(
                  vbe_b_t_map.value().const_data_ptr())
            : nullptr,
        (vbe && !vbe_b_t_map.has_value() && vbe_B_offsets.has_value())
            ? vbe_B_offsets.value().const_data_ptr<int32_t>()
            : nullptr,
        static_cast<int32_t>(T),
        FixedDivisor(static_cast<int32_t>(T > 0 ? total_B / T : 1)),
        total_B,
        per_sample_weights != nullptr
            ? per_sample_weights->const_data_ptr<float>()
            : nullptr);
  }
  return true;
#else
  return false;
#endif
}

template <
    typename index_t,
    typename info_acc_t,
    bool nobag,
    bool vbe,
    typename key_t>
__global__ __launch_bounds__(kMaxThreads) void linearize_index_kernel(
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits>
        hash_size_cumsum,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        indices,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        offsets,
    pta::PackedTensorAccessor32<info_acc_t, 1, at::RestrictPtrTraits> infos,
    pta::PackedTensorAccessor32<key_t, 1, at::RestrictPtrTraits> linear_indices,
    const int32_t info_B_num_bits,
    const uint32_t info_B_mask,
    [[maybe_unused]] const uint32_t max_T,
    [[maybe_unused]] const uint32_t max_B,
    // Use a raw pointer to avoid creating dummy PackedTensorAccessor
    const uint32_t* const __restrict__ vbe_b_t_map,
    FixedDivisor fd,
    const int32_t lane_group,
    const float* per_sample_weights) {
  const auto T = hash_size_cumsum.size(0) - 1;
  const auto total_B = offsets.size(0) - 1;
  const auto lane_id = threadIdx.x % fbgemm_gpu::kWarpSize;
  int32_t b;
  int32_t t;
  // Grid-stride over b_t so the kernel covers the whole workload even when the
  // launch caps grid.x -- ROCm does that to stay within the HIP 2^32
  // threads-per-launch limit. On CUDA the grid already spans total_B, so the
  // body executes exactly once per thread.
  //
  // The bound is warp-aligned (b_t - lane_id) so whole warps iterate together
  // and the shfl_sync collectives below always have every lane present; the
  // per-lane `valid` masking keeps out-of-range lanes inert. The comparison is
  // done in 64 bits so a large total_B cannot truncate.
  for (auto b_t = blockIdx.x * blockDim.x + threadIdx.x;
       static_cast<int64_t>(b_t - lane_id) < total_B;
       b_t += gridDim.x * blockDim.x) {
    const bool valid = static_cast<int64_t>(b_t) < total_B;
    // info must be uint32_t (using auto will assign int32_t to info)
    uint32_t info = 0;

    if (vbe && valid) {
      info = vbe_b_t_map[b_t];
      reinterpret_cast<uint32_t*>(&t)[0] = info >> info_B_num_bits;
      reinterpret_cast<uint32_t*>(&b)[0] = info & info_B_mask;
    } else {
      fd.DivMod(b_t, &t, &b);
    }

    const index_t hash_offset = valid ? hash_size_cumsum[t] : -1;
    const auto indices_start = valid ? offsets[b_t] : -1;
    const auto L = valid ? offsets[b_t + 1] - indices_start : 0;

    // Compile-time conditional
    if (nobag) {
      for (int32_t j = 0; j < fbgemm_gpu::kWarpSize; ++j) {
        const auto indices_start_warp = fbgemm_gpu::shfl_sync(indices_start, j);
        const auto t_warp = fbgemm_gpu::shfl_sync(t, j);
        const auto L_warp = fbgemm_gpu::shfl_sync(L, j);
        const index_t hash_offset_warp = fbgemm_gpu::shfl_sync(hash_offset, j);
        for (int64_t i = lane_id; i < L_warp; i += fbgemm_gpu::kWarpSize) {
          const index_t idx = __ldg(&indices[indices_start_warp + i]);
          const auto l_t = (indices_start_warp + i) * T + t_warp;
          infos[indices_start_warp + i] = l_t;
          linear_indices[indices_start_warp + i] = hash_offset_warp + idx;
        }
      }
    } else {
      // Store t in upper (32 - DEFAULT_INFO_B_NUM_BITS).
      // Store b in lower (DEFAULT_INFO_B_NUM_BITS).
      if (!vbe && valid) {
        info = (reinterpret_cast<uint32_t*>(&t)[0] << info_B_num_bits) |
            reinterpret_cast<uint32_t*>(&b)[0];
      }
#ifndef USE_ROCM
      if constexpr (vbe) {
        if (lane_group == 1) {
          auto warp_L = L;
          if (L <= 4) {
            for (int32_t i = 0; i < L; ++i) {
              const auto pos = indices_start + i;
              const auto idx = __ldg(&indices[pos]);
              store_bag_info(&infos[0], pos, info, per_sample_weights);
              linear_indices[pos] = hash_offset + idx;
            }
            warp_L = 0;
          }
          // Only long bags need cooperative loads. All lanes still participate.
          auto pending = __ballot_sync(0xffffffff, warp_L > 0);
          while (pending != 0) {
            const int32_t j = __ffs(pending) - 1;
            pending &= pending - 1;
            const auto start = fbgemm_gpu::shfl_sync(indices_start, j);
            const auto info_j = fbgemm_gpu::shfl_sync(info, j);
            const auto length = fbgemm_gpu::shfl_sync(warp_L, j);
            const auto hash_j = fbgemm_gpu::shfl_sync(hash_offset, j);
            for (int64_t i = lane_id; i < length; i += fbgemm_gpu::kWarpSize) {
              const auto pos = start + i;
              store_bag_info(&infos[0], pos, info_j, per_sample_weights);
              linear_indices[pos] = hash_j + __ldg(&indices[pos]);
            }
          }
          continue;
        }
      }
#endif
      if (lane_group <= 0 || lane_group >= fbgemm_gpu::kWarpSize) {
        for (int32_t j = 0; j < fbgemm_gpu::kWarpSize; ++j) {
          const auto indices_start_warp =
              fbgemm_gpu::shfl_sync(indices_start, j);
          const auto info_warp = fbgemm_gpu::shfl_sync(info, j);
          const auto L_warp = fbgemm_gpu::shfl_sync(L, j);
          const index_t hash_offset_warp =
              fbgemm_gpu::shfl_sync(hash_offset, j);
          for (int64_t i = lane_id; i < L_warp; i += fbgemm_gpu::kWarpSize) {
            const index_t idx = __ldg(&indices[indices_start_warp + i]);
            store_bag_info(
                &infos[0],
                indices_start_warp + i,
                info_warp,
                per_sample_weights);
            linear_indices[indices_start_warp + i] = hash_offset_warp + idx;
          }
        }
      } else {
        // lane_group lanes per bag, kWarpSize / lane_group bags at a time
        const int32_t sub = lane_id / lane_group;
        const int32_t sub_lane = lane_id % lane_group;
        const int32_t n_sub = fbgemm_gpu::kWarpSize / lane_group;
        for (int32_t j0 = 0; j0 < fbgemm_gpu::kWarpSize; j0 += n_sub) {
          const int32_t j = j0 + sub;
          const auto indices_start_warp =
              fbgemm_gpu::shfl_sync(indices_start, j);
          const auto info_warp = fbgemm_gpu::shfl_sync(info, j);
          const auto L_warp = fbgemm_gpu::shfl_sync(L, j);
          const index_t hash_offset_warp =
              fbgemm_gpu::shfl_sync(hash_offset, j);
          for (int32_t i = sub_lane; i < L_warp; i += lane_group) {
            const index_t idx = __ldg(&indices[indices_start_warp + i]);
            store_bag_info(
                &infos[0],
                indices_start_warp + i,
                info_warp,
                per_sample_weights);
            linear_indices[indices_start_warp + i] = hash_offset_warp + idx;
          }
        }
      }
    }
  } // for b_t (warp-aligned grid-stride loop)
}

template <typename index_t, typename info_acc_t>
__global__
__launch_bounds__(kMaxThreads) void linearize_index_index_select_kernel(
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits>
        hash_size_cumsum,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        indices,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        total_L_offsets,
    pta::PackedTensorAccessor32<info_acc_t, 1, at::RestrictPtrTraits> infos,
    pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        linear_indices,
    FixedDivisor fd,
    int32_t fixed_L_per_warp) {
  const auto T = hash_size_cumsum.size(0) - 1;
  // Flattened (B * T) extent this kernel walks. Computed in 64 bits so it
  // cannot truncate.
  const auto total_b_t = static_cast<int64_t>(fd.D()) * T;
  const auto lane_id = threadIdx.x % fbgemm_gpu::kWarpSize;
  int32_t b;
  int32_t t;
  // Grid-stride over b_t so the kernel covers the whole workload even when the
  // launch caps grid.x -- ROCm does that to stay within the HIP 2^32
  // threads-per-launch limit. On CUDA the grid already spans the workload, so
  // the body executes exactly once per thread.
  //
  // The bound is warp-aligned (b_t - lane_id) so whole warps iterate together
  // and the shfl_sync collectives below always have every lane present; the
  // per-lane `valid` / `t < T` masking keeps out-of-range lanes inert.
  for (auto b_t = blockIdx.x * blockDim.x + threadIdx.x;
       static_cast<int64_t>(b_t - lane_id) < total_b_t;
       b_t += gridDim.x * blockDim.x) {
    // Tail lanes of the final warp can hold b_t >= total_b_t, because the loop
    // bound is warp-aligned. Mask them explicitly rather than relying on
    // `t < T`: DivMod takes an int32_t, so a b_t past INT32_MAX converts to a
    // negative t, which would satisfy `t < T` and index total_L_offsets /
    // hash_size_cumsum out of bounds. These lanes must stay in the loop (no
    // `continue`) so every lane is still present for the shfl_sync below.
    const bool valid = static_cast<int64_t>(b_t) < total_b_t;

    fd.DivMod(b_t, &t, &b);

    index_t hash_offset = -1;
    index_t indices_start = -1;
    int32_t L = 0;
    int32_t L_start = 0;
    if (valid && t < T) {
      const auto total_L_start = total_L_offsets[t];
      const auto total_L = total_L_offsets[t + 1] - total_L_start;
      L_start = b * fixed_L_per_warp;
      if (L_start < total_L) {
        hash_offset = hash_size_cumsum[t];
        indices_start = total_L_start + L_start;
        L = (total_L - L_start >= fixed_L_per_warp) ? fixed_L_per_warp
                                                    : (total_L - L_start);
      }
    }

    // Compile-time conditional
    for (int32_t j = 0; j < fbgemm_gpu::kWarpSize; ++j) {
      const index_t indices_start_warp =
          fbgemm_gpu::shfl_sync(indices_start, j);
      const auto t_warp = fbgemm_gpu::shfl_sync(t, j);
      const auto L_warp = fbgemm_gpu::shfl_sync(L, j);
      const auto L_start_warp = fbgemm_gpu::shfl_sync(L_start, j);
      const index_t hash_offset_warp = fbgemm_gpu::shfl_sync(hash_offset, j);
      for (int64_t i = lane_id; i < L_warp; i += fbgemm_gpu::kWarpSize) {
        const index_t idx = __ldg(&indices[indices_start_warp + i]);
        // l is the relative l in the feature (i.e., the first l in the feature
        // is 0)
        const int64_t l_t = (L_start_warp + i) * T + t_warp;
        infos[indices_start_warp + i] = l_t;
        linear_indices[indices_start_warp + i] = hash_offset_warp + idx;
      }
    }
  } // for b_t (warp-aligned grid-stride loop)
}

template <typename index_t, typename info_acc_t, bool nobag, typename key_t>
static void invoke_linearize_index_kernel(
    const Tensor& hash_size_cumsum,
    const Tensor& indices,
    const Tensor& offsets,
    Tensor& infos,
    Tensor& linear_indices,
    const int64_t info_B_num_bits,
    const int64_t info_B_mask,
    const std::optional<Tensor>& vbe_b_t_map,
    const std::optional<Tensor>& vbe_B_offsets,
    const int64_t total_B,
    const int64_t T,
    const int32_t lane_group,
    const bool vbe,
    const bool weighted,
    const bool pooled_fast,
    const Tensor* per_sample_weights) {
  bool launched_flat = false;
  if constexpr (!nobag) {
    if (pooled_fast) {
      launched_flat =
          (vbe ? launch_linearize_flat<index_t, info_acc_t, true, key_t>(
                     hash_size_cumsum,
                     indices,
                     offsets,
                     infos,
                     linear_indices,
                     info_B_num_bits,
                     vbe_b_t_map,
                     vbe_B_offsets,
                     total_B,
                     T,
                     per_sample_weights)
               : launch_linearize_flat<index_t, info_acc_t, false, key_t>(
                     hash_size_cumsum,
                     indices,
                     offsets,
                     infos,
                     linear_indices,
                     info_B_num_bits,
                     vbe_b_t_map,
                     vbe_B_offsets,
                     total_B,
                     T,
                     per_sample_weights));
    }
  }
  if (!launched_flat) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto grid =
        utils::cuda::cap_grid_dim_x_from_workload(total_B, kMaxThreads, stream);
    const auto max_T = (1u << (DEFAULT_INFO_NUM_BITS - info_B_num_bits)) - 1;
    const auto max_B = (1u << info_B_num_bits) - 1;
    const auto fd = FixedDivisor(total_B / T);
    const float* psw_ptr =
        weighted ? per_sample_weights->const_data_ptr<float>() : nullptr;
    if (vbe) {
      FBGEMM_LAUNCH_KERNEL(
          (linearize_index_kernel<index_t, info_acc_t, nobag, true, key_t>),
          grid,
          kMaxThreads,
          0,
          stream,
          PTA_B(hash_size_cumsum, int64_t, 1, 32),
          PTA_B(indices, index_t, 1, 32),
          PTA_B(offsets, index_t, 1, 32),
          PTA_B(infos, info_acc_t, 1, 32),
          PTA_B(linear_indices, key_t, 1, 32),
          info_B_num_bits,
          info_B_mask,
          max_T,
          max_B,
          reinterpret_cast<const uint32_t*>(
              vbe_b_t_map.value().const_data_ptr()),
          fd,
          lane_group,
          psw_ptr);
    } else {
      FBGEMM_LAUNCH_KERNEL(
          (linearize_index_kernel<index_t, info_acc_t, nobag, false, key_t>),
          grid,
          kMaxThreads,
          0,
          stream,
          PTA_B(hash_size_cumsum, int64_t, 1, 32),
          PTA_B(indices, index_t, 1, 32),
          PTA_B(offsets, index_t, 1, 32),
          PTA_B(infos, info_acc_t, 1, 32),
          PTA_B(linear_indices, key_t, 1, 32),
          info_B_num_bits,
          info_B_mask,
          max_T,
          max_B,
          nullptr,
          fd,
          lane_group,
          psw_ptr);
    }
  }
}

template <typename index_t, typename info_t, typename key_t>
static void transpose_embedding_input_for_keys(
    const Tensor& hash_size_cumsum,
    const int64_t total_hash_size_bits,
    const Tensor& indices,
    const Tensor& offsets,
    [[maybe_unused]] const bool nobag,
    const bool vbe,
    const bool weighted,
    const bool is_index_select,
    const bool pooled_fast,
    const std::optional<Tensor>& vbe_b_t_map,
    const std::optional<Tensor>& vbe_B_offsets,
    const int64_t info_B_num_bits,
    const int64_t info_B_mask,
    const int64_t total_unique_indices,
    const std::optional<Tensor>& total_L_offsets,
    const int64_t fixed_L_per_warp,
    const int64_t T,
    const int64_t total_B,
    const int32_t lane_group,
    const Tensor* per_sample_weights,
    [[maybe_unused]] Tensor* sorted_sample_weights,
    Tensor& infos,
    Tensor& infos_sorted,
    Tensor& linear_indices,
    Tensor& linear_indices_sorted,
    Tensor& sorted_linear_indices_run,
    Tensor& sorted_linear_indices_run_lengths,
    Tensor& sorted_linear_indices_num_runs,
    [[maybe_unused]] Tensor& sorted_linear_indices_cumulative_run_lengths,
    [[maybe_unused]] bool& direct_cum_ready,
    [[maybe_unused]] bool& weighted_unpacked) {
  if (!is_index_select) {
    if constexpr (std::is_same_v<info_t, int64_t>) {
      if (weighted) {
        invoke_linearize_index_kernel<index_t, int64_t, false, key_t>(
            hash_size_cumsum,
            indices,
            offsets,
            infos,
            linear_indices,
            info_B_num_bits,
            info_B_mask,
            vbe_b_t_map,
            vbe_B_offsets,
            total_B,
            T,
            lane_group,
            vbe,
            weighted,
            pooled_fast,
            per_sample_weights);
      } else {
        invoke_linearize_index_kernel<index_t, int64_t, true, key_t>(
            hash_size_cumsum,
            indices,
            offsets,
            infos,
            linear_indices,
            info_B_num_bits,
            info_B_mask,
            vbe_b_t_map,
            vbe_B_offsets,
            total_B,
            T,
            lane_group,
            vbe,
            weighted,
            pooled_fast,
            per_sample_weights);
      }
    } else {
      invoke_linearize_index_kernel<index_t, int32_t, false, key_t>(
          hash_size_cumsum,
          indices,
          offsets,
          infos,
          linear_indices,
          info_B_num_bits,
          info_B_mask,
          vbe_b_t_map,
          vbe_B_offsets,
          total_B,
          T,
          lane_group,
          vbe,
          weighted,
          pooled_fast,
          per_sample_weights);
    }
  } else if constexpr (
      std::is_same_v<index_t, key_t> && std::is_same_v<info_t, int64_t>) {
    // index_select is a special case of TBE (dense, nobag, with
    // fixed_L_per_warp)
    FBGEMM_LAUNCH_KERNEL(
        (linearize_index_index_select_kernel<index_t, int64_t>),
        utils::cuda::cap_grid_dim_x_from_workload(
            total_B, kMaxThreads, at::cuda::getCurrentCUDAStream()),
        kMaxThreads,
        0,
        at::cuda::getCurrentCUDAStream(),
        PTA_B(hash_size_cumsum, int64_t, 1, 32),
        PTA_B(indices, index_t, 1, 32),
        PTA_B(total_L_offsets.value(), index_t, 1, 32),
        PTA_B(infos, int64_t, 1, 32),
        PTA_B(linear_indices, key_t, 1, 32),
        FixedDivisor(total_B / T),
        fixed_L_per_warp);
  }
#ifndef USE_ROCM
  Tensor adaptive_meta_t;
#endif
  {
    size_t temp_storage_bytes = 0;
#ifndef USE_ROCM
    const auto n_items = linear_indices.numel();
    const auto stream = at::cuda::getCurrentCUDAStream();
    const bool use_pooled_radix = pooled_fast && !nobag && !is_index_select &&
        sizeof(key_t) == sizeof(int32_t) && total_hash_size_bits > 0 &&
        total_hash_size_bits <= 31 && n_items > 0 &&
        n_items <= std::numeric_limits<int32_t>::max();
    if (use_pooled_radix) {
      if constexpr (std::is_same_v<key_t, int32_t>) {
        Tensor bag_info_out;
        int32_t* unpacked_infos = nullptr;
        float* unpacked_weights = nullptr;
        if (weighted) {
          bag_info_out =
              at::empty_like(indices, indices.options().dtype(at::kInt));
          *sorted_sample_weights = at::empty_like(*per_sample_weights);
          unpacked_infos = bag_info_out.data_ptr<int32_t>();
          unpacked_weights = sorted_sample_weights->data_ptr<float>();
        }
        const bool use_adaptive7 = !weighted && total_hash_size_bits > 7 &&
            total_hash_size_bits <= 28 && n_items >= 1000000;
        if constexpr (std::is_same_v<info_t, int32_t>) {
          if (use_adaptive7) {
            adaptive_meta_t = launch_pooled_radix_sort_adaptive7(
                linear_indices,
                linear_indices_sorted,
                infos,
                infos_sorted,
                static_cast<int32_t>(n_items),
                static_cast<int32_t>(total_hash_size_bits),
                stream);
          } else if (total_hash_size_bits <= 28) {
            launch_pooled_radix_sort<info_t, 7>(
                linear_indices,
                linear_indices_sorted,
                infos,
                infos_sorted,
                static_cast<int32_t>(n_items),
                static_cast<int32_t>(total_hash_size_bits),
                weighted,
                unpacked_infos,
                unpacked_weights,
                stream);
          } else {
            launch_pooled_radix_sort<info_t, 8>(
                linear_indices,
                linear_indices_sorted,
                infos,
                infos_sorted,
                static_cast<int32_t>(n_items),
                static_cast<int32_t>(total_hash_size_bits),
                weighted,
                unpacked_infos,
                unpacked_weights,
                stream);
          }
        } else if (total_hash_size_bits <= 28) {
          launch_pooled_radix_sort<info_t, 7>(
              linear_indices,
              linear_indices_sorted,
              infos,
              infos_sorted,
              static_cast<int32_t>(n_items),
              static_cast<int32_t>(total_hash_size_bits),
              weighted,
              unpacked_infos,
              unpacked_weights,
              stream);
        } else {
          launch_pooled_radix_sort<info_t, 8>(
              linear_indices,
              linear_indices_sorted,
              infos,
              infos_sorted,
              static_cast<int32_t>(n_items),
              static_cast<int32_t>(total_hash_size_bits),
              weighted,
              unpacked_infos,
              unpacked_weights,
              stream);
        }
        if (weighted) {
          infos_sorted = std::move(bag_info_out);
          weighted_unpacked = true;
        }
      }
    } else if (
        pooled_fast && n_items > 0 &&
        n_items <= std::numeric_limits<int32_t>::max()) {
      FBGEMM_GPU_CUB_NS_PREFIX cub::DoubleBuffer<key_t> d_keys(
          linear_indices.data_ptr<key_t>(),
          linear_indices_sorted.data_ptr<key_t>());
      FBGEMM_GPU_CUB_NS_PREFIX cub::DoubleBuffer<info_t> d_vals(
          infos.data_ptr<info_t>(), infos_sorted.data_ptr<info_t>());
      AT_CUDA_CHECK(
          FBGEMM_GPU_CUB_NS_PREFIX cub::DeviceRadixSort::SortPairs(
              nullptr,
              temp_storage_bytes,
              d_keys,
              d_vals,
              static_cast<int32_t>(n_items),
              0,
              static_cast<int>(total_hash_size_bits),
              stream));
      auto temp_storage = at::empty(
          {static_cast<int64_t>(temp_storage_bytes)},
          indices.options().dtype(at::kByte));
      AT_CUDA_CHECK(
          FBGEMM_GPU_CUB_NS_PREFIX cub::DeviceRadixSort::SortPairs(
              temp_storage.data_ptr(),
              temp_storage_bytes,
              d_keys,
              d_vals,
              static_cast<int32_t>(n_items),
              0,
              static_cast<int>(total_hash_size_bits),
              stream));
      if (d_keys.Current() != linear_indices_sorted.data_ptr<key_t>()) {
        std::swap(linear_indices, linear_indices_sorted);
      }
      if (d_vals.Current() != infos_sorted.data_ptr<info_t>()) {
        std::swap(infos, infos_sorted);
      }
    } else {
      AT_CUDA_CHECK(
          FBGEMM_GPU_CUB_NS_PREFIX cub::DeviceRadixSort::SortPairs(
              nullptr,
              temp_storage_bytes,
              linear_indices.const_data_ptr<key_t>(),
              linear_indices_sorted.data_ptr<key_t>(),
              infos.data_ptr<info_t>(),
              infos_sorted.data_ptr<info_t>(),
              n_items,
              0,
              total_hash_size_bits,
              stream));
      auto temp_storage = at::empty(
          {static_cast<int64_t>(temp_storage_bytes)},
          indices.options().dtype(at::kByte));
      AT_CUDA_CHECK(
          FBGEMM_GPU_CUB_NS_PREFIX cub::DeviceRadixSort::SortPairs(
              temp_storage.data_ptr(),
              temp_storage_bytes,
              linear_indices.data_ptr<key_t>(),
              linear_indices_sorted.data_ptr<key_t>(),
              infos.data_ptr<info_t>(),
              infos_sorted.data_ptr<info_t>(),
              n_items,
              0,
              total_hash_size_bits,
              stream));
    }
#else
    using config = rocprim::radix_sort_config<
        rocprim::default_config,
        rocprim::default_config,
        rocprim::default_config,
        400000>;
    using config7 = rocprim::radix_sort_config<
        rocprim::default_config,
        rocprim::default_config,
        rocprim::radix_sort_onesweep_config<
            rocprim::kernel_config<1024, 32>,
            rocprim::kernel_config<1024, 12>,
            7,
            rocprim::block_radix_rank_algorithm::match>,
        400000>;
    static const bool sort_radix7_env = [] {
      const char* v = std::getenv("TBE_ROCM_SORT_RADIX_BITS");
      return v != nullptr && v[0] == '7' && v[1] == '\0';
    }();
    const bool sort_radix7 = sort_radix7_env &&
        (total_hash_size_bits + 6) / 7 == (total_hash_size_bits + 7) / 8;
    auto sort_pairs = [&](auto config_tag) {
      using C = decltype(config_tag);
      AT_CUDA_CHECK(
          rocprim::radix_sort_pairs<C>(
              nullptr,
              temp_storage_bytes,
              linear_indices.data_ptr<key_t>(),
              linear_indices_sorted.data_ptr<key_t>(),
              infos.data_ptr<info_t>(),
              infos_sorted.data_ptr<info_t>(),
              linear_indices.numel(),
              0,
              total_hash_size_bits,
              at::cuda::getCurrentCUDAStream(),
              false));
      auto temp_storage = at::empty(
          {static_cast<int64_t>(temp_storage_bytes)},
          indices.options().dtype(at::kByte));
      AT_CUDA_CHECK(
          rocprim::radix_sort_pairs<C>(
              temp_storage.data_ptr(),
              temp_storage_bytes,
              linear_indices.data_ptr<key_t>(),
              linear_indices_sorted.data_ptr<key_t>(),
              infos.data_ptr<info_t>(),
              infos_sorted.data_ptr<info_t>(),
              linear_indices.numel(),
              0,
              total_hash_size_bits,
              at::cuda::getCurrentCUDAStream(),
              false));
    };
    using config7_or_stock = std::conditional_t<
        sizeof(index_t) == 4 && sizeof(info_t) == 4,
        config7,
        config>;
    if (sort_radix7) {
      sort_pairs(config7_or_stock{});
    } else {
      sort_pairs(config{});
    }
#endif
  }
#ifndef USE_ROCM
  if (pooled_fast && total_unique_indices == -1 &&
      linear_indices_sorted.numel() <= std::numeric_limits<int32_t>::max()) {
    const auto n_sorted = static_cast<int32_t>(linear_indices_sorted.numel());
    const auto stream = at::cuda::getCurrentCUDAStream();
    sorted_linear_indices_run = at::empty_like(linear_indices_sorted);
    sorted_linear_indices_cumulative_run_lengths = at::empty(
        {static_cast<int64_t>(n_sorted) + 1},
        indices.options().dtype(at::kInt));
    if (n_sorted == 0) {
      sorted_linear_indices_num_runs =
          at::zeros({1}, indices.options().dtype(at::kInt));
      sorted_linear_indices_cumulative_run_lengths.zero_();
    } else if constexpr (std::is_same_v<key_t, int32_t>) {
      sorted_linear_indices_num_runs =
          at::empty({1}, indices.options().dtype(at::kInt));
      const int32_t num_tiles = (n_sorted + kExtractTile - 1) / kExtractTile;
      size_t ts_bytes = 0;
      AT_CUDA_CHECK(
          FBGEMM_GPU_CUB_NS_PREFIX cub::ScanTileState<int32_t>::AllocationSize(
              num_tiles, ts_bytes));
      auto ts_buf = at::empty(
          {static_cast<int64_t>(ts_bytes)}, indices.options().dtype(at::kByte));
      FBGEMM_GPU_CUB_NS_PREFIX cub::ScanTileState<int32_t> ts;
      AT_CUDA_CHECK(ts.Init(num_tiles, ts_buf.data_ptr(), ts_bytes));
      FBGEMM_LAUNCH_KERNEL(
          init_extract_tile_state_kernel,
          static_cast<unsigned int>((num_tiles + 127) / 128),
          128,
          0,
          stream,
          ts,
          num_tiles);
      FBGEMM_LAUNCH_KERNEL(
          pooled_extract_runs_kernel,
          static_cast<unsigned int>(num_tiles),
          kExtractBlock,
          0,
          stream,
          linear_indices_sorted.const_data_ptr<int32_t>(),
          linear_indices.const_data_ptr<int32_t>(),
          adaptive_meta_t.defined() ? reinterpret_cast<const AdaptiveSortMeta*>(
                                          adaptive_meta_t.const_data_ptr())
                                    : nullptr,
          sorted_linear_indices_run.data_ptr<int32_t>(),
          sorted_linear_indices_cumulative_run_lengths.data_ptr<int32_t>(),
          sorted_linear_indices_num_runs.data_ptr<int32_t>(),
          ts,
          n_sorted,
          num_tiles);
    } else {
      sorted_linear_indices_num_runs =
          at::zeros({1}, indices.options().dtype(at::kInt));
      size_t temp_storage_bytes = 0;
      AT_CUDA_CHECK(
          FBGEMM_GPU_CUB_NS_PREFIX cub::DeviceSelect::UniqueByKey(
              nullptr,
              temp_storage_bytes,
              linear_indices_sorted.const_data_ptr<key_t>(),
              CountingIndexIterator{0},
              sorted_linear_indices_run.data_ptr<key_t>(),
              sorted_linear_indices_cumulative_run_lengths.data_ptr<int32_t>(),
              sorted_linear_indices_num_runs.data_ptr<int32_t>(),
              n_sorted,
              stream));
      auto temp_storage = at::empty(
          {static_cast<int64_t>(temp_storage_bytes)},
          indices.options().dtype(at::kByte));
      AT_CUDA_CHECK(
          FBGEMM_GPU_CUB_NS_PREFIX cub::DeviceSelect::UniqueByKey(
              temp_storage.data_ptr(),
              temp_storage_bytes,
              linear_indices_sorted.const_data_ptr<key_t>(),
              CountingIndexIterator{0},
              sorted_linear_indices_run.data_ptr<key_t>(),
              sorted_linear_indices_cumulative_run_lengths.data_ptr<int32_t>(),
              sorted_linear_indices_num_runs.data_ptr<int32_t>(),
              n_sorted,
              stream));
      FBGEMM_LAUNCH_KERNEL(
          write_cum_tail_kernel,
          1,
          1,
          0,
          stream,
          sorted_linear_indices_cumulative_run_lengths.data_ptr<int32_t>(),
          sorted_linear_indices_num_runs.const_data_ptr<int32_t>(),
          n_sorted);
    }
    direct_cum_ready = true;
  } else
#endif
  {
    if (total_unique_indices != -1) {
      TORCH_CHECK(total_unique_indices >= 0);
      sorted_linear_indices_run =
          at::empty({total_unique_indices}, linear_indices.options());
      sorted_linear_indices_run_lengths =
          at::zeros({total_unique_indices}, indices.options().dtype(at::kInt));
    } else {
      sorted_linear_indices_run = at::empty_like(linear_indices);
      sorted_linear_indices_run_lengths =
          at::zeros_like(indices, indices.options().dtype(at::kInt));
    }
    sorted_linear_indices_num_runs =
        at::zeros({1}, indices.options().dtype(at::kInt));

    {
      size_t temp_storage_bytes = 0;
      AT_CUDA_CHECK(
          FBGEMM_GPU_CUB_NS_PREFIX cub::DeviceRunLengthEncode::Encode(
              nullptr,
              temp_storage_bytes,
              linear_indices_sorted.data_ptr<key_t>(),
              sorted_linear_indices_run.data_ptr<key_t>(),
              sorted_linear_indices_run_lengths.data_ptr<int32_t>(),
              sorted_linear_indices_num_runs.data_ptr<int32_t>(),
              linear_indices_sorted.numel(),
              at::cuda::getCurrentCUDAStream()));
      auto temp_storage = at::empty(
          {static_cast<int64_t>(temp_storage_bytes)},
          indices.options().dtype(at::kByte));
      AT_CUDA_CHECK(
          FBGEMM_GPU_CUB_NS_PREFIX cub::DeviceRunLengthEncode::Encode(
              temp_storage.data_ptr(),
              temp_storage_bytes,
              linear_indices_sorted.data_ptr<key_t>(),
              sorted_linear_indices_run.data_ptr<key_t>(),
              sorted_linear_indices_run_lengths.data_ptr<int32_t>(),
              sorted_linear_indices_num_runs.data_ptr<int32_t>(),
              linear_indices_sorted.numel(),
              at::cuda::getCurrentCUDAStream()));
    }
  }
}

using TransposedEmbeddingInput = std::tuple<
    Tensor /*linear_indices*/,
    Tensor /*linear_indices_sorted*/,
    Tensor /*infos_sorted*/,
    Tensor /*sorted_linear_indices_run*/,
    Tensor /*sorted_linear_indices_run_lengths*/,
    Tensor /*sorted_linear_indices_num_runs*/,
    Tensor /*sorted_linear_indices_cumulative_run_lengths*/>;

static TransposedEmbeddingInput transpose_embedding_input_impl(
    Tensor hash_size_cumsum,
    int64_t total_hash_size_bits,
    Tensor indices,
    Tensor offsets,
    bool nobag,
    const std::optional<Tensor>& vbe_b_t_map,
    const int64_t info_B_num_bits,
    const int64_t info_B_mask,
    const int64_t total_unique_indices,
    const bool is_index_select,
    const std::optional<Tensor>& total_L_offsets,
    const int64_t fixed_L_per_warp,
    const int64_t num_warps_per_feature,
    const Tensor* per_sample_weights,
    Tensor* sorted_sample_weights,
    bool narrow_sort_keys = false,
    bool pooled_fast = false,
    const std::optional<Tensor>& vbe_B_offsets = std::nullopt) {
  CUDA_DEVICE_GUARD(indices);
  const bool weighted = per_sample_weights != nullptr;
  const bool vbe_from_bofs =
      !vbe_b_t_map.has_value() && vbe_B_offsets.has_value();
  const bool vbe = vbe_b_t_map.has_value() || vbe_from_bofs;
  int32_t lane_group = linearize_lane_group();
#ifndef USE_ROCM
  if (vbe && !nobag && !is_index_select && offsets.numel() > 1 &&
      indices.numel() <= 8 * (offsets.numel() - 1)) {
    const char* enabled = std::getenv("TBE_CUDA_VBE_SHORT_BAGS");
    if (enabled != nullptr && enabled[0] == '1' && enabled[1] == '\0') {
      lane_group = 1;
    }
  }
#endif
  TORCH_CHECK(nobag || !vbe || info_B_num_bits > 0);
  TORCH_CHECK(!vbe || info_B_mask > 0);
  TORCH_CHECK(
      !is_index_select || (fixed_L_per_warp > 0 && num_warps_per_feature > 0));

  const auto T = hash_size_cumsum.size(0) - 1;
  const auto total_B =
      !is_index_select ? (offsets.size(0) - 1) : (num_warps_per_feature * T);

  TORCH_CHECK(
      !is_index_select ||
      (total_L_offsets.has_value() &&
       total_L_offsets.value().numel() == T + 1));

  // The linearize_index kernels flatten (B, T) into a 32-bit thread index b_t
  // and hand it to FixedDivisor::DivMod, which takes an int32_t. Assert the
  // bound here so an oversized workload fails loudly instead of silently
  // wrapping the grid-stride index inside the kernel.
  TORCH_CHECK_LE(total_B, std::numeric_limits<int32_t>::max());

  auto infos = at::empty_like(
      indices,
      indices.options().dtype(
          (nobag || is_index_select || weighted) ? at::kLong : at::kInt));
  auto infos_sorted = at::empty_like(infos);
  const auto key_dtype = narrow_sort_keys && !nobag && !is_index_select &&
          indices.scalar_type() == at::kLong && total_hash_size_bits > 0 &&
          total_hash_size_bits <= 31
      ? at::kInt
      : indices.scalar_type();
  auto linear_indices =
      at::empty_like(indices, indices.options().dtype(key_dtype));
  auto linear_indices_sorted = at::empty_like(linear_indices);

  Tensor sorted_linear_indices_run;
  Tensor sorted_linear_indices_run_lengths;
  Tensor sorted_linear_indices_num_runs;
  Tensor sorted_linear_indices_cumulative_run_lengths;
  bool direct_cum_ready = false;
  bool weighted_unpacked = false;

  using at::RestrictPtrTraits;

#define FBGEMM_DISPATCH_INFO_TYPES(TYPE, NAME, ...) \
  AT_DISPATCH_SWITCH(                               \
      TYPE,                                         \
      NAME,                                         \
      AT_PRIVATE_CASE_TYPE_USING_HINT(              \
          at::ScalarType::Int, info_t, __VA_ARGS__) \
          AT_PRIVATE_CASE_TYPE_USING_HINT(          \
              at::ScalarType::Long, info_t, __VA_ARGS__))

  FBGEMM_DISPATCH_INFO_TYPES(
      infos.scalar_type(), "transpose_embedding_input_1", [&] {
        AT_DISPATCH_INDEX_TYPES(
            indices.scalar_type(), "transpose_embedding_input_2", [&] {
              if constexpr (std::is_same_v<index_t, int64_t>) {
                if (narrow_sort_keys && key_dtype == at::kInt) {
                  transpose_embedding_input_for_keys<index_t, info_t, int32_t>(
                      hash_size_cumsum,
                      total_hash_size_bits,
                      indices,
                      offsets,
                      nobag,
                      vbe,
                      weighted,
                      is_index_select,
                      pooled_fast,
                      vbe_b_t_map,
                      vbe_B_offsets,
                      info_B_num_bits,
                      info_B_mask,
                      total_unique_indices,
                      total_L_offsets,
                      fixed_L_per_warp,
                      T,
                      total_B,
                      lane_group,
                      per_sample_weights,
                      sorted_sample_weights,
                      infos,
                      infos_sorted,
                      linear_indices,
                      linear_indices_sorted,
                      sorted_linear_indices_run,
                      sorted_linear_indices_run_lengths,
                      sorted_linear_indices_num_runs,
                      sorted_linear_indices_cumulative_run_lengths,
                      direct_cum_ready,
                      weighted_unpacked);
                } else {
                  transpose_embedding_input_for_keys<index_t, info_t, index_t>(
                      hash_size_cumsum,
                      total_hash_size_bits,
                      indices,
                      offsets,
                      nobag,
                      vbe,
                      weighted,
                      is_index_select,
                      pooled_fast,
                      vbe_b_t_map,
                      vbe_B_offsets,
                      info_B_num_bits,
                      info_B_mask,
                      total_unique_indices,
                      total_L_offsets,
                      fixed_L_per_warp,
                      T,
                      total_B,
                      lane_group,
                      per_sample_weights,
                      sorted_sample_weights,
                      infos,
                      infos_sorted,
                      linear_indices,
                      linear_indices_sorted,
                      sorted_linear_indices_run,
                      sorted_linear_indices_run_lengths,
                      sorted_linear_indices_num_runs,
                      sorted_linear_indices_cumulative_run_lengths,
                      direct_cum_ready,
                      weighted_unpacked);
                }
              } else {
                transpose_embedding_input_for_keys<index_t, info_t, index_t>(
                    hash_size_cumsum,
                    total_hash_size_bits,
                    indices,
                    offsets,
                    nobag,
                    vbe,
                    weighted,
                    is_index_select,
                    pooled_fast,
                    vbe_b_t_map,
                    vbe_B_offsets,
                    info_B_num_bits,
                    info_B_mask,
                    total_unique_indices,
                    total_L_offsets,
                    fixed_L_per_warp,
                    T,
                    total_B,
                    lane_group,
                    per_sample_weights,
                    sorted_sample_weights,
                    infos,
                    infos_sorted,
                    linear_indices,
                    linear_indices_sorted,
                    sorted_linear_indices_run,
                    sorted_linear_indices_run_lengths,
                    sorted_linear_indices_num_runs,
                    sorted_linear_indices_cumulative_run_lengths,
                    direct_cum_ready,
                    weighted_unpacked);
              }
            });
      });

  if (weighted && !weighted_unpacked) {
    auto bag_info = at::empty_like(indices, indices.options().dtype(at::kInt));
    *sorted_sample_weights = at::empty_like(*per_sample_weights);
    if (indices.numel() > 0) {
      const auto stream = at::cuda::getCurrentCUDAStream();
      FBGEMM_LAUNCH_KERNEL(
          unpack_weighted_bag_info,
          utils::cuda::cap_grid_dim_x_from_workload(
              (indices.numel() + 1) / 2, kUnpackThreads, stream),
          kUnpackThreads,
          0,
          stream,
          infos_sorted.const_data_ptr<int64_t>(),
          bag_info.data_ptr<int32_t>(),
          sorted_sample_weights->data_ptr<float>(),
          indices.numel());
    }
    infos_sorted = std::move(bag_info);
  }
  if (!direct_cum_ready) {
    sorted_linear_indices_cumulative_run_lengths =
        asynchronous_complete_cumsum(sorted_linear_indices_run_lengths);
  }

#undef FBGEMM_DISPATCH_INFO_TYPES

  return {
      linear_indices,
      linear_indices_sorted,
      infos_sorted,
      sorted_linear_indices_run,
      sorted_linear_indices_run_lengths,
      sorted_linear_indices_num_runs,
      sorted_linear_indices_cumulative_run_lengths};
}

DLL_PUBLIC TransposedEmbeddingInput transpose_embedding_input(
    Tensor hash_size_cumsum,
    int64_t total_hash_size_bits,
    Tensor indices,
    Tensor offsets,
    bool nobag,
    const std::optional<Tensor>& vbe_b_t_map,
    int64_t info_B_num_bits,
    int64_t info_B_mask,
    int64_t total_unique_indices,
    bool is_index_select,
    const std::optional<Tensor>& total_L_offsets,
    int64_t fixed_L_per_warp,
    int64_t num_warps_per_feature) {
  return transpose_embedding_input_impl(
      hash_size_cumsum,
      total_hash_size_bits,
      indices,
      offsets,
      nobag,
      vbe_b_t_map,
      info_B_num_bits,
      info_B_mask,
      total_unique_indices,
      is_index_select,
      total_L_offsets,
      fixed_L_per_warp,
      num_warps_per_feature,
      nullptr,
      nullptr);
}

DLL_PUBLIC std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>
transpose_embedding_input_pooled(
    Tensor hash_size_cumsum,
    int64_t total_hash_size_bits,
    Tensor indices,
    Tensor offsets,
    const std::optional<Tensor>& per_sample_weights,
    const std::optional<Tensor>& vbe_b_t_map,
    int64_t info_B_num_bits,
    int64_t info_B_mask,
    bool narrow_sort_keys,
    const std::optional<Tensor>& vbe_B_offsets) {
  Tensor weights;
  if (per_sample_weights.has_value()) {
    const auto& supplied = *per_sample_weights;
    TORCH_CHECK(supplied.device() == indices.device());
    TORCH_CHECK(supplied.dim() == 1);
    TORCH_CHECK(supplied.numel() == indices.numel());
    TORCH_CHECK(supplied.scalar_type() == at::kFloat);
    weights = supplied.contiguous();
  }
  auto sorted_sample_weights = weights.defined()
      ? Tensor{}
      : at::empty({0}, indices.options().dtype(at::kFloat));
  auto transposed = transpose_embedding_input_impl(
      hash_size_cumsum,
      total_hash_size_bits,
      indices,
      offsets,
      false,
      vbe_b_t_map,
      info_B_num_bits,
      info_B_mask,
      -1,
      false,
      std::nullopt,
      0,
      0,
      weights.defined() ? &weights : nullptr,
      &sorted_sample_weights,
      narrow_sort_keys,
      /*pooled_fast=*/true,
      vbe_B_offsets);
  return {
      std::get<2>(transposed),
      std::get<3>(transposed),
      std::get<5>(transposed),
      std::get<6>(transposed),
      sorted_sample_weights};
}
