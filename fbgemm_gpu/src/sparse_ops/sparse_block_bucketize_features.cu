/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "common.cuh"

#include <c10/util/irange.h>
#include "fbgemm_gpu/config/feature_gates.h"

using Tensor = at::Tensor;

namespace fbgemm_gpu {

// Kernel for calulating lengthh idx to feature id mapping. Used for block
// bucketize sparse features with variable batch size for row-wise partition
template <typename offset_t>
__global__
__launch_bounds__(kMaxThreads) void _populate_length_to_feature_id_inplace_kernel(
    const uint64_t max_B,
    const int T,
    const offset_t* const __restrict__ batch_size_per_feature,
    const offset_t* const __restrict__ batch_size_offsets,
    offset_t* const __restrict__ length_to_feature_idx) {
  // Explicit int64_t grid-stride loop (instead of CUDA_KERNEL_LOOP_TYPE) so
  // that the workload bound and the per-iteration thread stride are computed
  // in 64-bit. CUDA_KERNEL_LOOP_TYPE increments by the 32-bit unsigned
  // `blockDim.x * gridDim.x` product, which is implicitly widened to int64_t
  // and trips facebook-security-vulnerable-integer-implicit-cast. Casting the
  // first operand to int64_t keeps the multiply in 64-bit.
  const int64_t b_t_total = static_cast<int64_t>(max_B) * T;
  const int64_t b_t_stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t b_t =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       b_t < b_t_total;
       b_t += b_t_stride) {
    const int64_t signed_max_B = static_cast<int64_t>(max_B);
    const int64_t t = b_t / signed_max_B;
    const int64_t b = b_t % signed_max_B;

    if (b >= batch_size_per_feature[t]) {
      continue;
    }

    length_to_feature_idx[batch_size_offsets[t] + b] = t;
  }
}

void adjust_block_bucketize_sparse_features_kernel_launch_configs_based_on_smem(
    int* smem_size,
    dim3* block_dims,
    dim3* grid_dims,
    int* max_smem,
    const int lengths_size,
    const int my_size,
    const int device) {
  // V100: 96 KB; A100: 160 KB; H100: 228 KB.
  int max_shared_bytes = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &max_shared_bytes,
#ifndef __HIP_PLATFORM_AMD__
      cudaDevAttrMaxSharedMemoryPerBlockOptin,
#else
      hipDeviceAttributeMaxSharedMemoryPerBlock,
#endif
      device));

  int shared_kb = max_shared_bytes >> 10;
  // Use 2/3 of the available GPU shared mem; leave rooms for L1$.
  // V100: 64 KB; A100: 96 KB; H100: 144 KB
  int used_shared_kb = round_down(shared_kb * 2 / 3, 16);
  TORCH_CHECK(used_shared_kb > 0);

  *max_smem = used_shared_kb << 10;
  while (*smem_size > *max_smem && block_dims->y > 0) {
    block_dims->y--;
    *smem_size = my_size * block_dims->y * sizeof(uint64_t);
  }
  TORCH_CHECK(
      block_dims->y > 0,
      "block_bucketize_sparse_features does not have sufficient shared memory."
      "Please contact the FBGEMM team.")
  grid_dims->x = utils::cuda::cap_grid_dim_x(
      cuda_calc_xblock_count(lengths_size, block_dims->y),
      block_dims->x * block_dims->y,
      at::cuda::getCurrentCUDAStream());
}

// Kernel for bucketize lengths, with the Block distribution (vs. cyclic,
// block-cyclic distribution). Used for bucketize sparse feature, especially for
// checkpointing with row-wise partition (sparse_feature is partitioned
// continuously along the sparse dimension into my_size blocks)
template <typename offset_t, typename index_t>
__global__
__launch_bounds__(kMaxThreads) void _block_bucketize_sparse_features_cuda_kernel1(
    const int32_t lengths_size,
    const int32_t B,
    const index_t* const __restrict__ block_sizes_data,
    const index_t* const __restrict__ total_num_blocks,
    const int my_size,
    const offset_t* const __restrict__ offsets_data,
    const index_t* const __restrict__ indices_data,
    offset_t* const __restrict__ new_lengths_data,
    offset_t* __restrict__ length_to_feature_idx,
    const index_t* const __restrict__ block_bucketize_pos_concat,
    const index_t* const __restrict__ block_bucketize_pos_offsets,
    index_t* __restrict__ indices_to_lb) {
  using uindex_t = std::make_unsigned_t<index_t>;
  using row_counter_t = std::conditional_t<
      std::is_same_v<offset_t, int32_t> && std::is_same_v<index_t, int32_t>,
      uint32_t,
      int64_t>;
  const int64_t bt_start =
      static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.y;
  for (int64_t b_t = bt_start; b_t < lengths_size; b_t += stride) {
    const auto t = length_to_feature_idx ? length_to_feature_idx[b_t] : b_t / B;
    index_t blk_size = block_sizes_data[t];
    const index_t local_num_blks =
        total_num_blocks == nullptr ? 1 : (total_num_blocks[t] / my_size);
    const index_t global_num_blks =
        total_num_blocks == nullptr ? my_size : total_num_blocks[t];
    const index_t global_idx_size = blk_size * global_num_blks;
    const index_t local_idx_size = blk_size * local_num_blks;
    offset_t rowstart = (b_t == 0 ? 0 : offsets_data[b_t - 1]);
    offset_t rowend = offsets_data[b_t];
    const auto use_block_bucketize_pos =
        (block_bucketize_pos_concat != nullptr);
    // We have use cases using none-hashed raw indices that can be either
    // negative or larger than embedding table hash_size (blk_size *
    // my_size). In cases of none-hashed indices we need to ensure
    // bucketization can distribute them into different ranks and within
    // range of blk_size, we expect the later embedding module to take care
    // of hashing indices calculation.
    if (!use_block_bucketize_pos) {
      for (row_counter_t i = static_cast<row_counter_t>(rowstart) + threadIdx.x;
           static_cast<int64_t>(i) < rowend;
           i += blockDim.x) {
        uindex_t idx = static_cast<uindex_t>(indices_data[i]);
        const uindex_t unsigned_global_idx_size =
            static_cast<uindex_t>(global_idx_size);
        const uindex_t unsigned_local_idx_size =
            static_cast<uindex_t>(local_idx_size);
        const uindex_t unsigned_global_num_blks =
            static_cast<uindex_t>(global_num_blks);
        const uindex_t unsigned_local_num_blks =
            static_cast<uindex_t>(local_num_blks);
        uindex_t p = idx < unsigned_global_idx_size
            ? idx / unsigned_local_idx_size
            : (idx % unsigned_global_num_blks) / unsigned_local_num_blks;
        atomicAdd(&new_lengths_data[p * lengths_size + b_t], 1);
      }
      continue;
    }

    const index_t bucketize_max_idx = (t + 1) * (my_size + 1) - 1;
    const uindex_t blk_scalar =
        block_bucketize_pos_concat[bucketize_max_idx] / global_num_blks;
    for (row_counter_t i = static_cast<row_counter_t>(rowstart) + threadIdx.x;
         static_cast<int64_t>(i) < rowend;
         i += blockDim.x) {
      uindex_t idx = static_cast<uindex_t>(indices_data[i]);
      uindex_t p = 0;
      index_t first = block_bucketize_pos_offsets[t];
      index_t last = block_bucketize_pos_offsets[t + 1];
      if (blk_size == 0) {
        idx = (idx % global_num_blks) * blk_scalar;
      }

      while (first < last) {
        index_t middle = first + ((last - first) / 2);
        if (static_cast<uindex_t>(block_bucketize_pos_concat[middle]) <= idx) {
          first = ++middle;
        } else {
          last = middle;
        }
      }
      uindex_t lb =
          static_cast<uindex_t>(first - block_bucketize_pos_offsets[t] - 1);
      indices_to_lb[i] = lb;
      const uindex_t unsigned_my_size = static_cast<uindex_t>(my_size);
      p = lb < unsigned_my_size ? lb : idx % unsigned_my_size;
      atomicAdd(&new_lengths_data[p * lengths_size + b_t], 1);
    }
  }
}

// Kernel for bucketize offsets, indices, and positional weights, with the Block
// distribution (vs. cyclic, block-cyclic distribution). Used for bucketize
// sparse feature, especially for checkpointing with row-wise partition
// (sparse_feature is partitioned continuously along the sparse dimension into
// my_size blocks)
// This kernel handles pooled sparse features
// WHERE THE ORDER OF INDICES DOES NOT MATTER
template <
    bool has_weight,
    bool bucketize_pos,
    typename offset_t,
    typename index_t,
    typename scalar_t>
__global__
__launch_bounds__(kMaxThreads) void _block_bucketize_pooled_sparse_features_cuda_kernel2(
    int lengths_size,
    int32_t B,
    const index_t* __restrict__ block_sizes_data,
    const index_t* __restrict__ total_num_blocks,
    int my_size,
    const offset_t* __restrict__ offsets_data,
    const index_t* __restrict__ indices_data,
    const scalar_t* __restrict__ weights_data,
    offset_t* __restrict__ new_offsets_data,
    index_t* __restrict__ new_indices_data,
    scalar_t* __restrict__ new_weights_data,
    index_t* __restrict__ new_pos_data,
    const offset_t* const __restrict__ length_to_feature_idx,
    const index_t* const __restrict__ block_bucketize_pos_concat,
    const index_t* const __restrict__ block_bucketize_pos_offsets,
    const index_t* const __restrict__ indices_to_lb,
    const bool keep_orig_idx,
    const bool* const __restrict__ keep_orig_idx_per_feature) {
  using uindex_t = std::make_unsigned_t<index_t>;
  using row_counter_t = std::conditional_t<
      std::is_same_v<offset_t, int32_t> && std::is_same_v<index_t, int32_t>,
      uint32_t,
      int64_t>;
  const int64_t bt_start =
      static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.y;

  extern __shared__ uint64_t smem[];
  uint64_t* offset_in_different_ranks = &smem[my_size * threadIdx.y];

  for (int64_t b_t = bt_start; b_t < lengths_size; b_t += stride) {
    const auto t = length_to_feature_idx ? length_to_feature_idx[b_t] : b_t / B;
    const index_t blk_size = block_sizes_data[t];
    const offset_t rowstart = (b_t == 0 ? 0 : offsets_data[b_t - 1]);
    const offset_t rowend = offsets_data[b_t];
    const row_counter_t rowend_bound =
        std::is_unsigned_v<row_counter_t> && rowend < 0
        ? 0
        : static_cast<row_counter_t>(rowend);
    const auto use_block_bucketize_pos =
        (block_bucketize_pos_concat != nullptr);

    /* Re-init the offset array to be 0 for the current iteration */
    syncwarp();
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < my_size;
         i += static_cast<int64_t>(blockDim.x)) {
      offset_in_different_ranks[i] = 0;
    }
    syncwarp();

    const index_t local_num_blks =
        total_num_blocks == nullptr ? 1 : (total_num_blocks[t] / my_size);
    const index_t global_num_blks =
        total_num_blocks == nullptr ? my_size : total_num_blocks[t];
    const index_t global_idx_size = blk_size * global_num_blks;
    const index_t local_idx_size = blk_size * local_num_blks;
    auto keep_idx = keep_orig_idx;
    if (keep_orig_idx_per_feature != nullptr) {
      // When keep_orig_idx_per_feature is set, override global
      // keep_orig_idx settings
      keep_idx = keep_orig_idx_per_feature[t];
    }
    for (row_counter_t i = static_cast<row_counter_t>(rowstart) + threadIdx.x;
         i < rowend_bound;
         i += blockDim.x) {
      // We have use cases using none-hashed raw indices that can be either
      // negative or larger than embedding table hash_size (blk_size *
      // my_size). In cases of none-hashed indices we need to ensure
      // bucketization can distribute them into different ranks and within
      // range of blk_size, we expect the later embedding module to take care
      // of hashing indices calculation.
      const uindex_t idx = static_cast<uindex_t>(indices_data[i]);
      uindex_t p = 0;
      uindex_t new_idx = 0;
      const uindex_t unsigned_global_idx_size =
          static_cast<uindex_t>(global_idx_size);
      const uindex_t unsigned_local_idx_size =
          static_cast<uindex_t>(local_idx_size);
      const uindex_t unsigned_global_num_blks =
          static_cast<uindex_t>(global_num_blks);
      const uindex_t unsigned_local_num_blks =
          static_cast<uindex_t>(local_num_blks);
      const uindex_t unsigned_my_size = static_cast<uindex_t>(my_size);
      if (!use_block_bucketize_pos) { // uniform bucket sizes
        p = idx < unsigned_global_idx_size
            ? idx / unsigned_local_idx_size
            : (idx % unsigned_global_num_blks) / unsigned_local_num_blks;
        if (keep_idx) {
          new_idx = idx;
        } else if (idx < unsigned_global_idx_size) {
          new_idx = idx % unsigned_local_idx_size;
        } else {
          new_idx = idx / unsigned_global_num_blks;
        }
      } else { // variable bucket sizes
        uindex_t lb = indices_to_lb[i];
        p = lb < unsigned_my_size ? lb : idx % unsigned_my_size;
        if (keep_idx) {
          new_idx = idx;
        } else if (blk_size == 0) {
          new_idx = idx / unsigned_global_num_blks;
        } else if (lb < unsigned_my_size) {
          new_idx = idx -
              block_bucketize_pos_concat[lb + block_bucketize_pos_offsets[t]];
        } else {
          new_idx = idx / unsigned_my_size;
        }
      }
      static_assert(
          sizeof(unsigned long long int) == sizeof(uint64_t),
          "bitwidth change is not allowed");
      const uint64_t pos = atomicAdd(
                               reinterpret_cast<unsigned long long int*>(
                                   &offset_in_different_ranks[p]),
                               1) +
          new_offsets_data[p * lengths_size + b_t];
      new_indices_data[pos] = new_idx;
      if (has_weight) {
        new_weights_data[pos] = weights_data[i];
      }
      if (bucketize_pos) {
        new_pos_data[pos] = i - rowstart;
      }
    }
  }
}

// Kernel for bucketize offsets, indices, and positional weights, with the Block
// distribution (vs. cyclic, block-cyclic distribution). Used for bucketize
// sparse feature, especially for checkpointing with row-wise partition
// (sparse_feature is partitioned continuously along the sparse dimension into
// my_size blocks)
// This kernel handles SEQUENCE sparse features WHERE THE ORDER OF INDICES
// MATTERS
template <
    bool has_weight,
    bool bucketize_pos,
    bool return_bucket_mapping,
    typename offset_t,
    typename index_t,
    typename scalar_t>
__global__
__launch_bounds__(kMaxThreads) void _block_bucketize_sequence_sparse_features_cuda_kernel2(
    int lengths_size,
    int32_t B,
    const index_t* __restrict__ block_sizes_data,
    const index_t* __restrict__ total_num_blocks,
    int my_size,
    const offset_t* __restrict__ offsets_data,
    const index_t* __restrict__ indices_data,
    const scalar_t* __restrict__ weights_data,
    offset_t* __restrict__ new_offsets_data,
    index_t* __restrict__ new_indices_data,
    scalar_t* __restrict__ new_weights_data,
    index_t* __restrict__ new_pos_data,
    index_t* const __restrict__ unbucketize_permute_data,
    index_t* const __restrict__ bag_mapping_data,
    const offset_t* const __restrict__ length_to_feature_idx,
    const index_t* const __restrict__ block_bucketize_pos_concat,
    const index_t* const __restrict__ block_bucketize_pos_offsets,
    const index_t* const __restrict__ indices_to_lb,
    const bool keep_orig_idx,
    const bool* const __restrict__ keep_orig_idx_per_feature) {
  using uindex_t = std::make_unsigned_t<index_t>;
  using uoffset_t = std::make_unsigned_t<offset_t>;
  CUDA_KERNEL_LOOP(b_t, lengths_size) {
    const auto t = length_to_feature_idx ? length_to_feature_idx[b_t] : b_t / B;
    index_t blk_size = block_sizes_data[t];
    const index_t local_num_blks =
        total_num_blocks == nullptr ? 1 : (total_num_blocks[t] / my_size);
    const index_t global_num_blks =
        total_num_blocks == nullptr ? my_size : total_num_blocks[t];
    const index_t global_idx_size = blk_size * global_num_blks;
    const index_t local_idx_size = blk_size * local_num_blks;

    offset_t rowstart = (b_t == 0 ? 0 : offsets_data[b_t - 1]);
    offset_t rowend = offsets_data[b_t];
    const auto use_block_bucketize_pos =
        (block_bucketize_pos_concat != nullptr);
    auto keep_idx = keep_orig_idx;
    if (keep_orig_idx_per_feature != nullptr) {
      // When keep_orig_idx_per_feature is set, override global
      // keep_orig_idx settings
      keep_idx = keep_orig_idx_per_feature[t];
    }
    for (offset_t i = rowstart; i < rowend; ++i) {
      // We have use cases using none-hashed raw indices that can be either
      // negative or larger than embedding table hash_size (blk_size *
      // my_size). In cases of none-hashed indices we need to ensure
      // bucketization can distribute them into different ranks and within
      // range of blk_size, we expect the later embedding module to take care
      // of hashing indices calculation.
      uindex_t idx = static_cast<uindex_t>(indices_data[i]);
      uindex_t p = 0;
      uindex_t new_idx = 0;
      const uindex_t unsigned_global_num_blks =
          static_cast<uindex_t>(global_num_blks);
      if (!use_block_bucketize_pos) {
        const uindex_t unsigned_global_idx_size =
            static_cast<uindex_t>(global_idx_size);
        const uindex_t unsigned_local_idx_size =
            static_cast<uindex_t>(local_idx_size);
        const uindex_t unsigned_local_num_blks =
            static_cast<uindex_t>(local_num_blks);
        p = idx < unsigned_global_idx_size
            ? idx / unsigned_local_idx_size
            : (idx % unsigned_global_num_blks) / unsigned_local_num_blks;
        if (keep_idx) {
          new_idx = idx;
        } else if (idx < unsigned_global_idx_size) {
          new_idx = idx % unsigned_local_idx_size;
        } else {
          new_idx = idx / unsigned_global_num_blks;
        }
      } else {
        uindex_t lb = indices_to_lb[i];
        const uindex_t unsigned_my_size = static_cast<uindex_t>(my_size);
        p = lb < unsigned_my_size ? lb : idx % unsigned_my_size;
        if (keep_idx) {
          new_idx = idx;
        } else if (blk_size == 0) {
          new_idx = idx / unsigned_global_num_blks;
        } else if (lb < unsigned_my_size) {
          new_idx = idx -
              block_bucketize_pos_concat[lb + block_bucketize_pos_offsets[t]];
        } else {
          new_idx = idx / unsigned_my_size;
        }
      }
      uoffset_t pos = new_offsets_data[p * lengths_size + b_t];
      new_indices_data[pos] = new_idx;
      new_offsets_data[p * lengths_size + b_t]++;
      unbucketize_permute_data[i] = pos;
      if constexpr (return_bucket_mapping) {
        bag_mapping_data[i] = p;
      }
      if (has_weight) {
        new_weights_data[pos] = weights_data[i];
      }
      if (bucketize_pos) {
        new_pos_data[pos] = i - rowstart;
      }
    }
  }
}

// Long-sequence specialization: one warp owns one segment and cooperatively
// processes its indices in input order. __match_any_sync groups lanes with the
// same destination bucket, so one leader can reserve the group's output range
// while each lane derives a stable rank within that range. Keeping the running
// bucket offsets in shared memory avoids a global atomic for every index and
// preserves the exact ordering of the one-thread-per-segment implementation.
template <
    bool has_weight,
    bool bucketize_pos,
    bool return_bucket_mapping,
    typename offset_t,
    typename index_t,
    typename scalar_t>
__global__
__launch_bounds__(kWarpSize) void _block_bucketize_sequence_sparse_features_cuda_kernel2_warp(
    int lengths_size,
    int32_t B,
    const index_t* __restrict__ block_sizes_data,
    const index_t* __restrict__ total_num_blocks,
    int my_size,
    const offset_t* __restrict__ offsets_data,
    const index_t* __restrict__ indices_data,
    const scalar_t* __restrict__ weights_data,
    offset_t* __restrict__ new_offsets_data,
    index_t* __restrict__ new_indices_data,
    scalar_t* __restrict__ new_weights_data,
    index_t* __restrict__ new_pos_data,
    index_t* const __restrict__ unbucketize_permute_data,
    index_t* const __restrict__ bag_mapping_data,
    const offset_t* const __restrict__ length_to_feature_idx,
    const index_t* const __restrict__ block_bucketize_pos_concat,
    const index_t* const __restrict__ block_bucketize_pos_offsets,
    const index_t* const __restrict__ indices_to_lb,
    const bool keep_orig_idx,
    const bool* const __restrict__ keep_orig_idx_per_feature) {
  using uindex_t = std::make_unsigned_t<index_t>;
  extern __shared__ __align__(8) char shared_memory[];
  auto* bucket_offsets = reinterpret_cast<offset_t*>(shared_memory);
  const auto lane = getLaneId();

  for (int64_t b_t = blockIdx.x; b_t < lengths_size; b_t += gridDim.x) {
    for (int p = lane; p < my_size; p += kWarpSize) {
      bucket_offsets[p] = new_offsets_data[p * lengths_size + b_t];
    }
    __syncthreads();

    const auto t = length_to_feature_idx ? length_to_feature_idx[b_t] : b_t / B;
    const index_t blk_size = block_sizes_data[t];
    const index_t local_num_blks =
        total_num_blocks == nullptr ? 1 : (total_num_blocks[t] / my_size);
    const index_t global_num_blks =
        total_num_blocks == nullptr ? my_size : total_num_blocks[t];
    const index_t global_idx_size = blk_size * global_num_blks;
    const index_t local_idx_size = blk_size * local_num_blks;
    const uindex_t unsigned_global_idx_size =
        static_cast<uindex_t>(global_idx_size);
    const uindex_t unsigned_local_idx_size =
        static_cast<uindex_t>(local_idx_size);
    const uindex_t unsigned_global_num_blks =
        static_cast<uindex_t>(global_num_blks);
    const uindex_t unsigned_local_num_blks =
        static_cast<uindex_t>(local_num_blks);
    const uindex_t unsigned_my_size = static_cast<uindex_t>(my_size);
    const offset_t rowstart = b_t == 0 ? 0 : offsets_data[b_t - 1];
    const offset_t rowend = offsets_data[b_t];
    const bool use_block_bucketize_pos = block_bucketize_pos_concat != nullptr;
    bool keep_idx = keep_orig_idx;
    if (keep_orig_idx_per_feature != nullptr) {
      keep_idx = keep_orig_idx_per_feature[t];
    }

    for (offset_t chunk = rowstart; chunk < rowend; chunk += kWarpSize) {
      const offset_t i = chunk + lane;
      const bool valid = i < rowend;
      const uindex_t idx =
          valid ? static_cast<uindex_t>(indices_data[i]) : uindex_t{0};
      uindex_t p = unsigned_my_size;
      uindex_t new_idx = 0;
      if (valid && !use_block_bucketize_pos) {
        p = idx < unsigned_global_idx_size
            ? idx / unsigned_local_idx_size
            : (idx % unsigned_global_num_blks) / unsigned_local_num_blks;
        if (keep_idx) {
          new_idx = idx;
        } else if (idx < unsigned_global_idx_size) {
          new_idx = idx % unsigned_local_idx_size;
        } else {
          new_idx = idx / unsigned_global_num_blks;
        }
      } else if (valid) {
        const uindex_t lb = indices_to_lb[i];
        p = lb < unsigned_my_size ? lb : idx % unsigned_my_size;
        if (keep_idx) {
          new_idx = idx;
        } else if (blk_size == 0) {
          new_idx = idx / unsigned_global_num_blks;
        } else if (lb < unsigned_my_size) {
          new_idx = idx -
              block_bucketize_pos_concat[lb + block_bucketize_pos_offsets[t]];
        } else {
          new_idx = idx / unsigned_my_size;
        }
      }

      const auto peers = __match_any_sync(kFullWarpMask, p);
      const int leader = __ffsll(static_cast<unsigned long long>(peers)) - 1;
      const int rank = __popcll(
          static_cast<unsigned long long>(peers) &
          static_cast<unsigned long long>(getLaneMaskLt()));
      offset_t base = 0;
      if (valid && lane == leader) {
        base = bucket_offsets[p];
        bucket_offsets[p] += __popcll(static_cast<unsigned long long>(peers));
      }
      base = shfl_sync(base, leader);
      if (valid) {
        const offset_t pos = base + rank;
        new_indices_data[pos] = new_idx;
        unbucketize_permute_data[i] = pos;
        if constexpr (return_bucket_mapping) {
          bag_mapping_data[i] = p;
        }
        if (has_weight) {
          new_weights_data[pos] = weights_data[i];
        }
        if (bucketize_pos) {
          new_pos_data[pos] = i - rowstart;
        }
      }
    }
    __syncthreads();
  }
}

template <typename offset_t, typename index_t>
__global__
__launch_bounds__(kMaxThreads) void _populate_bucketized_permute_cuda_kernel(
    const offset_t* const length_data,
    const offset_t* const offset_data,
    offset_t* const bucketized_offsets_data,
    const index_t* const bucket_mapping_data,
    index_t* const bucketized_permute_data_out,
    int32_t lengths_size) {
  CUDA_KERNEL_LOOP(b_t, lengths_size) {
    const auto length = length_data[b_t];
    const auto offset = offset_data[b_t];
    for (offset_t i = 0; i < length; i++) {
      const auto index = offset + i;
      const auto bucket = bucket_mapping_data[index];
      bucketized_permute_data_out[index] =
          bucketized_offsets_data[bucket * lengths_size + b_t]++;
    }
  }
}

// Optimized kernel using warp-parallel processing with ballot + popc.
// Each warp handles one sequence, processing elements in 32-element chunks.
// Uses ballot_sync + popc to count preceding elements with same bucket,
// which preserves the original ordering within each bucket.
// All threads execute the same instructions (no branch divergence).
// Note: my_size is limited to kWarpSizeHost() (32 on CUDA warp32, 64 on ROCm
// wavefront64) because we use warp-level ballot operations and store per-bucket
// counts in registers.

template <typename offset_t, typename index_t>
__global__
__launch_bounds__(kMaxThreads) void _populate_bucketized_permute_warp_parallel_kernel(
    const offset_t* const length_data,
    const offset_t* const offset_data,
    const offset_t* const bucketized_offsets_data,
    const index_t* const bucket_mapping_data,
    index_t* const bucketized_permute_data_out,
    const int32_t lengths_size,
    const int32_t my_size) {
  // Safety check: my_size must be <= kWarpSize
  CUDA_KERNEL_ASSERT(
      my_size <= kWarpSize &&
      "my_size exceeds kWarpSize for warp-parallel kernel");

  // Each warp processes one sequence. Use a warp-stride loop so that a
  // capped grid (used on ROCm to avoid the 2^32 launch-side limit) still
  // covers all `lengths_size` rows. All lanes within a warp share the same
  // warp_id, so __ballot_sync / __popc semantics are preserved across
  // iterations.
  //
  // The init/stride are computed in int64_t: on CUDA the grid is not capped,
  // so `gridDim.x * blockDim.x` overflows uint32_t once total threads reach
  // 2^32. A 32-bit stride would wrap to a small value (redundant work) or to
  // exactly 0 (infinite loop) when the product is a multiple of 2^32.
  const int64_t warp_id_init =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kWarpSize;
  const int64_t warp_stride =
      (static_cast<int64_t>(gridDim.x) * blockDim.x) / kWarpSize;

  for (int64_t warp_id = warp_id_init; warp_id < lengths_size;
       warp_id += warp_stride) {
    const auto b_t = warp_id;
    const auto length = length_data[b_t];
    const auto row_offset = offset_data[b_t];

    // Early-skip for zero-length sequences (must be `continue`, not
    // `return`, to keep all warps in lockstep across the outer stride loop).
    if (length == 0) {
      continue;
    }

    // RESET per-warp register state at the top of each iteration.
    // Use registers for cumulative bucket counts (works for small my_size).
    // Each thread tracks counts for all buckets across chunks.
    offset_t cumulative_counts[kWarpSize] = {0};

    // Load base offsets for each bucket
    offset_t base_offsets[kWarpSize];
    for (const auto p : c10::irange(my_size)) {
      CUDA_KERNEL_ASSERT(
          p * lengths_size + b_t >= 0 &&
          "bucketized_offsets index out of bounds");
      base_offsets[p] = bucketized_offsets_data[p * lengths_size + b_t];
    }

    // Process in warp-sized chunks
    for (offset_t chunk_start = 0; chunk_start < length;
         chunk_start += kWarpSize) {
      const auto i = chunk_start + getLaneId();
      const bool valid = (i < length);

      // Load bucket for this element (-1 for invalid lanes)
      const index_t my_bucket =
          valid ? bucket_mapping_data[row_offset + i] : -1;

      int preceding_count = 0;

      // Compute ballot for all buckets - no branch divergence!
      // All threads execute the same loop iterations
      for (const auto p : c10::irange(my_size)) {
        // ballot_sync() returns a width-correct mask (uint64_t on ROCm
        // wavefront64, uint32_t on CUDA warp32). Pairing it with __popcll is
        // required: a 32-bit mask + __popc would silently truncate lanes 32-63
        // on AMD CDNA and undercount preceding elements.
        const auto bucket_mask = ballot_sync(valid && (my_bucket == p));

        // Each thread checks if this is its bucket and stores the count
        // This is a simple conditional assignment, not a divergent branch
        if (my_bucket == p) {
          preceding_count = __popcll(bucket_mask & getLaneMaskLt());
        }
      }

      // Write output for valid lanes
      if (valid) {
        bucketized_permute_data_out[row_offset + i] = base_offsets[my_bucket] +
            cumulative_counts[my_bucket] + preceding_count;
      }

      // Update cumulative counts for all buckets for the next chunk.
      // We call __ballot_sync again here instead of reusing the result from
      // the preceding_count loop above because that result was consumed inside
      // a per-bucket conditional (my_bucket == p) and not stored for all
      // buckets. Each thread only captured the ballot for its own bucket,
      // but here we need the popcount for every bucket to update all
      // cumulative_counts entries.
      for (const auto p : c10::irange(my_size)) {
        // Width-correct ballot + __popcll, same rationale as above.
        const auto bucket_mask = ballot_sync(valid && (my_bucket == p));
        cumulative_counts[p] += __popcll(bucket_mask);
      }
    }
  }
}

#define LAUNCH_BLOCK_BUCKETIZE_SEQUENCE_SPARSE_FEATURES_CUDA_KERNEL_WITH_WEIGHT(       \
    bucketize_pos, return_bucket_mapping)                                              \
  dispatch_index_types(                                                                \
      offsets_contig.scalar_type(),                                                    \
      "_block_bucketize_sequence_sparse_features_cuda_kernel2_1",                      \
      [&]<typename offset_t>() {                                                       \
        dispatch_index_types(                                                          \
            indices_contig.scalar_type(),                                              \
            "_block_bucketize_sequence_sparse_features_cuda_kernel2_2",                \
            [&]<typename index_t>() {                                                  \
              dispatch_float_and_double(                                               \
                  weights_value.scalar_type(),                                         \
                  "_block_bucketize_sequence_sparse_features_cuda_kernel2_3",          \
                  [&]<typename scalar_t>() {                                           \
                    const auto block_bucketize_kernel =                                \
                        use_warp_parallel_sequence_kernel                              \
                        ? _block_bucketize_sequence_sparse_features_cuda_kernel2_warp< \
                              true,                                                    \
                              bucketize_pos,                                           \
                              return_bucket_mapping,                                   \
                              offset_t,                                                \
                              index_t,                                                 \
                              scalar_t>                                                \
                        : _block_bucketize_sequence_sparse_features_cuda_kernel2<      \
                              true,                                                    \
                              bucketize_pos,                                           \
                              return_bucket_mapping,                                   \
                              offset_t,                                                \
                              index_t,                                                 \
                              scalar_t>;                                               \
                    FBGEMM_LAUNCH_KERNEL(                                              \
                        block_bucketize_kernel,                                        \
                        use_warp_parallel_sequence_kernel ? warp_num_blocks            \
                                                          : num_blocks,                \
                        use_warp_parallel_sequence_kernel                              \
                            ? warp_threads_per_block                                   \
                            : threads_per_block,                                       \
                        use_warp_parallel_sequence_kernel ? warp_smem_size             \
                                                          : 0,                         \
                        at::cuda::getCurrentCUDAStream(),                              \
                        lengths_size,                                                  \
                        B,                                                             \
                        block_sizes.data_ptr<index_t>(),                               \
                        total_num_blocks.has_value()                                   \
                            ? total_num_blocks.value().data_ptr<index_t>()             \
                            : static_cast<index_t*>(nullptr),                          \
                        my_size,                                                       \
                        offsets_contig.data_ptr<offset_t>(),                           \
                        indices_contig.data_ptr<index_t>(),                            \
                        weights_value_contig.data_ptr<scalar_t>(),                     \
                        new_offsets.data_ptr<offset_t>(),                              \
                        new_indices.data_ptr<index_t>(),                               \
                        new_weights.data_ptr<scalar_t>(),                              \
                        bucketize_pos ? new_pos.data_ptr<index_t>()                    \
                                      : static_cast<index_t*>(nullptr),                \
                        unbucketize_permute.data_ptr<index_t>(),                       \
                        (return_bucket_mapping)                                        \
                            ? bucket_mapping.data_ptr<index_t>()                       \
                            : static_cast<index_t*>(nullptr),                          \
                        batch_size_per_feature.has_value()                             \
                            ? length_to_feature_idx.data_ptr<offset_t>()               \
                            : static_cast<offset_t*>(nullptr),                         \
                        block_bucketize_pos.has_value()                                \
                            ? block_bucketize_pos_concat.data_ptr<index_t>()           \
                            : static_cast<index_t*>(nullptr),                          \
                        block_bucketize_pos.has_value()                                \
                            ? block_bucketize_pos_offsets.data_ptr<index_t>()          \
                            : static_cast<index_t*>(nullptr),                          \
                        block_bucketize_pos.has_value()                                \
                            ? indices_to_lb.data_ptr<index_t>()                        \
                            : static_cast<index_t*>(nullptr),                          \
                        keep_orig_idx,                                                 \
                        keep_orig_idx_per_feature.has_value()                          \
                            ? keep_orig_idx_per_feature                                \
                                  ->const_data_ptr<bool>()                             \
                            : static_cast<bool*>(nullptr));                            \
                  });                                                                  \
            });                                                                        \
      });

#define LAUNCH_BLOCK_BUCKETIZE_SEQUENCE_SPARSE_FEATURES_CUDA_KERNEL_WITHOUT_WEIGHT( \
    bucketize_pos, return_bucket_mapping)                                           \
  dispatch_index_types(                                                             \
      offsets_contig.scalar_type(),                                                 \
      "_block_bucketize_sequence_sparse_features_cuda_kernel2_1",                   \
      [&]<typename offset_t>() {                                                    \
        dispatch_index_types(                                                       \
            indices_contig.scalar_type(),                                           \
            "_block_bucketize_sequence_sparse_features_cuda_kernel_2",              \
            [&]<typename index_t>() {                                               \
              const auto block_bucketize_kernel =                                   \
                  use_warp_parallel_sequence_kernel                                 \
                  ? _block_bucketize_sequence_sparse_features_cuda_kernel2_warp<    \
                        false,                                                      \
                        bucketize_pos,                                              \
                        return_bucket_mapping,                                      \
                        offset_t,                                                   \
                        index_t,                                                    \
                        std::nullptr_t>                                             \
                  : _block_bucketize_sequence_sparse_features_cuda_kernel2<         \
                        false,                                                      \
                        bucketize_pos,                                              \
                        return_bucket_mapping,                                      \
                        offset_t,                                                   \
                        index_t,                                                    \
                        std::nullptr_t>;                                            \
              FBGEMM_LAUNCH_KERNEL(                                                 \
                  block_bucketize_kernel,                                           \
                  use_warp_parallel_sequence_kernel ? warp_num_blocks               \
                                                    : num_blocks,                   \
                  use_warp_parallel_sequence_kernel ? warp_threads_per_block        \
                                                    : threads_per_block,            \
                  use_warp_parallel_sequence_kernel ? warp_smem_size : 0,           \
                  at::cuda::getCurrentCUDAStream(),                                 \
                  lengths_size,                                                     \
                  B,                                                                \
                  block_sizes.data_ptr<index_t>(),                                  \
                  total_num_blocks.has_value()                                      \
                      ? total_num_blocks.value().data_ptr<index_t>()                \
                      : static_cast<index_t*>(nullptr),                             \
                  my_size,                                                          \
                  offsets_contig.data_ptr<offset_t>(),                              \
                  indices_contig.data_ptr<index_t>(),                               \
                  nullptr,                                                          \
                  new_offsets.data_ptr<offset_t>(),                                 \
                  new_indices.data_ptr<index_t>(),                                  \
                  nullptr,                                                          \
                  bucketize_pos ? new_pos.data_ptr<index_t>()                       \
                                : static_cast<index_t*>(nullptr),                   \
                  unbucketize_permute.data_ptr<index_t>(),                          \
                  return_bucket_mapping ? bucket_mapping.data_ptr<index_t>()        \
                                        : static_cast<index_t*>(nullptr),           \
                  batch_size_per_feature.has_value()                                \
                      ? length_to_feature_idx.data_ptr<offset_t>()                  \
                      : static_cast<offset_t*>(nullptr),                            \
                  block_bucketize_pos.has_value()                                   \
                      ? block_bucketize_pos_concat.data_ptr<index_t>()              \
                      : static_cast<index_t*>(nullptr),                             \
                  block_bucketize_pos.has_value()                                   \
                      ? block_bucketize_pos_offsets.data_ptr<index_t>()             \
                      : static_cast<index_t*>(nullptr),                             \
                  block_bucketize_pos.has_value()                                   \
                      ? indices_to_lb.data_ptr<index_t>()                           \
                      : static_cast<index_t*>(nullptr),                             \
                  keep_orig_idx,                                                    \
                  keep_orig_idx_per_feature.has_value()                             \
                      ? keep_orig_idx_per_feature->const_data_ptr<bool>()           \
                      : static_cast<bool*>(nullptr));                               \
            });                                                                     \
      });

#define LAUNCH_BLOCK_BUCKETIZE_POOLED_SPARSE_FEATURES_CUDA_KERNEL_2_WITH_WEIGHT( \
    bucketize_pos, return_new_pos)                                               \
  dispatch_index_types(                                                          \
      offsets_contig.scalar_type(),                                              \
      "_block_bucketize_pooled_sparse_features_cuda_kernel2_1",                  \
      [&]<typename offset_t>() {                                                 \
        dispatch_index_types(                                                    \
            indices_contig.scalar_type(),                                        \
            "_block_bucketize_pooled_sparse_features_cuda_kernel2_2",            \
            [&]<typename index_t>() {                                            \
              dispatch_float_and_double(                                         \
                  weights_value.scalar_type(),                                   \
                  "_block_bucketize_pooled_sparse_features_cuda_kernel2_3",      \
                  [&]<typename scalar_t>() {                                     \
                    const auto block_bucketize_kernel =                          \
                        _block_bucketize_pooled_sparse_features_cuda_kernel2<    \
                            true,                                                \
                            bucketize_pos,                                       \
                            offset_t,                                            \
                            index_t,                                             \
                            scalar_t>;                                           \
                                                                                 \
                    if (smem_size >= 0 &&                                        \
                        static_cast<int64_t>(smem_size) >                        \
                            static_cast<int64_t>(smem_adjust_threshold)) {       \
                      utils::cuda::set_max_dynamic_smem(                         \
                          block_bucketize_kernel, max_smem);                     \
                    }                                                            \
                                                                                 \
                    FBGEMM_LAUNCH_KERNEL(                                        \
                        (block_bucketize_kernel),                                \
                        grid_dims,                                               \
                        block_dims,                                              \
                        smem_size,                                               \
                        at::cuda::getCurrentCUDAStream(),                        \
                        lengths_size,                                            \
                        B,                                                       \
                        block_sizes.data_ptr<index_t>(),                         \
                        total_num_blocks.has_value()                             \
                            ? total_num_blocks.value().data_ptr<index_t>()       \
                            : static_cast<index_t*>(nullptr),                    \
                        my_size,                                                 \
                        offsets_contig.data_ptr<offset_t>(),                     \
                        indices_contig.data_ptr<index_t>(),                      \
                        weights_value_contig.data_ptr<scalar_t>(),               \
                        new_offsets.data_ptr<offset_t>(),                        \
                        new_indices.data_ptr<index_t>(),                         \
                        new_weights.data_ptr<scalar_t>(),                        \
                        (return_new_pos) ? new_pos.data_ptr<index_t>()           \
                                         : static_cast<index_t*>(nullptr),       \
                        batch_size_per_feature.has_value()                       \
                            ? length_to_feature_idx.data_ptr<offset_t>()         \
                            : static_cast<offset_t*>(nullptr),                   \
                        block_bucketize_pos.has_value()                          \
                            ? block_bucketize_pos_concat.data_ptr<index_t>()     \
                            : static_cast<index_t*>(nullptr),                    \
                        block_bucketize_pos.has_value()                          \
                            ? block_bucketize_pos_offsets.data_ptr<index_t>()    \
                            : static_cast<index_t*>(nullptr),                    \
                        block_bucketize_pos.has_value()                          \
                            ? indices_to_lb.data_ptr<index_t>()                  \
                            : static_cast<index_t*>(nullptr),                    \
                        keep_orig_idx,                                           \
                        keep_orig_idx_per_feature.has_value()                    \
                            ? keep_orig_idx_per_feature                          \
                                  ->const_data_ptr<bool>()                       \
                            : static_cast<bool*>(nullptr));                      \
                  });                                                            \
            });                                                                  \
      });

#define LAUNCH_BLOCK_BUCKETIZE_POOLED_SPARSE_FEATURES_CUDA_KERNEL_2_WITHOUT_WEIGHT( \
    bucketize_pos, return_new_pos)                                                  \
  dispatch_index_types(                                                             \
      offsets_contig.scalar_type(),                                                 \
      "_block_bucketize_pooled_sparse_features_cuda_kernel2_1",                     \
      [&]<typename offset_t>() {                                                    \
        dispatch_index_types(                                                       \
            indices_contig.scalar_type(),                                           \
            "_block_bucketize_pooled_sparse_features_cuda_kernel2_2",               \
            [&]<typename index_t>() {                                               \
              const auto block_bucketize_kernel =                                   \
                  _block_bucketize_pooled_sparse_features_cuda_kernel2<             \
                      false,                                                        \
                      bucketize_pos,                                                \
                      offset_t,                                                     \
                      index_t,                                                      \
                      std::nullptr_t>;                                              \
                                                                                    \
              if (smem_size >= 0 &&                                                 \
                  static_cast<int64_t>(smem_size) >                                 \
                      static_cast<int64_t>(smem_adjust_threshold)) {                \
                utils::cuda::set_max_dynamic_smem(                                  \
                    block_bucketize_kernel, max_smem);                              \
              }                                                                     \
                                                                                    \
              FBGEMM_LAUNCH_KERNEL(                                                 \
                  (block_bucketize_kernel),                                         \
                  grid_dims,                                                        \
                  block_dims,                                                       \
                  smem_size,                                                        \
                  at::cuda::getCurrentCUDAStream(),                                 \
                  lengths_size,                                                     \
                  B,                                                                \
                  block_sizes.data_ptr<index_t>(),                                  \
                  total_num_blocks.has_value()                                      \
                      ? total_num_blocks.value().data_ptr<index_t>()                \
                      : static_cast<index_t*>(nullptr),                             \
                  my_size,                                                          \
                  offsets_contig.data_ptr<offset_t>(),                              \
                  indices_contig.data_ptr<index_t>(),                               \
                  nullptr,                                                          \
                  new_offsets.data_ptr<offset_t>(),                                 \
                  new_indices.data_ptr<index_t>(),                                  \
                  nullptr,                                                          \
                  (return_new_pos) ? new_pos.data_ptr<index_t>()                    \
                                   : static_cast<index_t*>(nullptr),                \
                  batch_size_per_feature.has_value()                                \
                      ? length_to_feature_idx.data_ptr<offset_t>()                  \
                      : static_cast<offset_t*>(nullptr),                            \
                  block_bucketize_pos.has_value()                                   \
                      ? block_bucketize_pos_concat.data_ptr<index_t>()              \
                      : static_cast<index_t*>(nullptr),                             \
                  block_bucketize_pos.has_value()                                   \
                      ? block_bucketize_pos_offsets.data_ptr<index_t>()             \
                      : static_cast<index_t*>(nullptr),                             \
                  block_bucketize_pos.has_value()                                   \
                      ? indices_to_lb.data_ptr<index_t>()                           \
                      : static_cast<index_t*>(nullptr),                             \
                  keep_orig_idx,                                                    \
                  keep_orig_idx_per_feature.has_value()                             \
                      ? keep_orig_idx_per_feature->const_data_ptr<bool>()           \
                      : static_cast<bool*>(nullptr));                               \
            });                                                                     \
      });

// This function partitions sparse features
// continuously along the sparse dimension into
// my_size blocks
std::tuple<
    Tensor,
    Tensor,
    std::optional<Tensor>,
    std::optional<Tensor>,
    std::optional<Tensor>,
    std::optional<Tensor>>
_block_bucketize_sparse_features_cuda(
    const Tensor& lengths,
    const Tensor& indices,
    const bool bucketize_pos,
    const bool sequence,
    const Tensor& block_sizes,
    const std::optional<Tensor>& total_num_blocks,
    const int64_t my_size,
    const std::optional<Tensor>& weights,
    const std::optional<Tensor>& batch_size_per_feature,
    const int64_t max_B,
    const std::optional<std::vector<at::Tensor>>& block_bucketize_pos,
    const bool return_bucket_mapping,
    const bool keep_orig_idx,
    const std::optional<Tensor>& keep_orig_idx_per_feature) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(lengths, indices);

  // Validate dtype consistency for key tensor arguments
  TORCH_CHECK(
      block_sizes.scalar_type() == indices.scalar_type(),
      "block_bucketize_sparse_features: block_sizes has dtype ",
      block_sizes.scalar_type(),
      " but expected ",
      indices.scalar_type(),
      " (must match indices dtype)");

  CUDA_DEVICE_GUARD(lengths);

  if (total_num_blocks.has_value() &&
      (!block_bucketize_pos.has_value() ||
       block_bucketize_pos.value().empty())) {
    fbgemm_gpu::check_total_num_blocks_divisibility(
        total_num_blocks.value(), my_size);
  }

  // allocate tensors and buffers
  const auto lengths_size = lengths.numel();
  const auto T = block_sizes.numel();
  const auto B = lengths_size / T;
  const auto new_lengths_size = lengths_size * my_size;
  auto offsets = at::empty({lengths_size}, lengths.options());
  auto new_lengths = at::zeros({new_lengths_size}, lengths.options());
  auto new_offsets = at::empty({new_lengths_size}, lengths.options());
  auto new_indices = at::empty_like(indices);
  auto lengths_contig = lengths.contiguous();
  auto indices_contig = indices.contiguous();
  auto offsets_contig = offsets.contiguous();
  auto batch_sizes_contig =
      batch_size_per_feature.value_or(at::empty({T}, lengths.options()))
          .contiguous();
  auto batch_sizes_offsets_contig =
      at::empty({T}, batch_sizes_contig.options());
  Tensor new_weights;
  Tensor new_pos;
  Tensor unbucketize_permute;
  Tensor bucket_mapping;
  // count nonzeros
  offsets_contig = asynchronous_inclusive_cumsum_gpu(lengths);
  if (batch_size_per_feature.has_value()) {
    TORCH_CHECK(max_B > 0);
    batch_sizes_offsets_contig =
        asynchronous_exclusive_cumsum_gpu(batch_size_per_feature.value());
  }
  auto length_to_feature_idx =
      at::empty({lengths_size}, lengths_contig.options());
  auto indices_to_lb = at::empty_like(indices);
  if (batch_size_per_feature.has_value()) {
    constexpr auto threads_per_block = 256;
    // HIP enforces a hard limit of 2^32 total threads per launch (unlike CUDA,
    // which silently wraps). _populate_length_to_feature_id_inplace_kernel
    // uses CUDA_KERNEL_LOOP, which already grid-strides, so capping is
    // correctness-preserving.
    // See: https://github.com/ROCm/hip/issues/2253
    const auto num_blocks = utils::cuda::cap_grid_dim_x_from_workload(
        max_B * T, threads_per_block, at::cuda::getCurrentCUDAStream());

    AT_DISPATCH_INDEX_TYPES(
        offsets_contig.scalar_type(),
        "_populate_length_to_feature_id_inplace_kernel",
        [&] {
          using offset_t = index_t;
          FBGEMM_LAUNCH_KERNEL(
              (_populate_length_to_feature_id_inplace_kernel<offset_t>),
              num_blocks,
              threads_per_block,
              0,
              at::cuda::getCurrentCUDAStream(),
              max_B,
              T,
              batch_sizes_contig.data_ptr<offset_t>(),
              batch_sizes_offsets_contig.data_ptr<offset_t>(),
              length_to_feature_idx.data_ptr<offset_t>());
        });
  }

  at::Tensor block_bucketize_pos_concat =
      at::empty({1}, indices_contig.options());
  at::Tensor block_bucketize_pos_offsets =
      at::empty({1}, indices_contig.options());

  if (block_bucketize_pos.has_value()) {
    // Validate dtype of block_bucketize_pos tensors before concatenation
    const auto& pos_tensors = block_bucketize_pos.value();
    const auto expected_dtype = indices_contig.scalar_type();
    for (const auto i : c10::irange(pos_tensors.size())) {
      TORCH_CHECK(
          pos_tensors[i].scalar_type() == expected_dtype,
          "block_bucketize_sparse_features: block_bucketize_pos[",
          i,
          "] has dtype ",
          pos_tensors[i].scalar_type(),
          " but expected ",
          expected_dtype,
          " (must match indices dtype)");
    }
    block_bucketize_pos_concat = at::cat(pos_tensors, 0);
    std::vector<int64_t> sizes_;
    sizes_.reserve(pos_tensors.size() + 1);
    for (auto const& t : pos_tensors) {
      sizes_.push_back(t.numel());
    }
    sizes_.push_back(0);
    at::Tensor sizes_vec =
        at::tensor(sizes_, at::TensorOptions().dtype(indices_contig.dtype()));
    block_bucketize_pos_offsets = asynchronous_exclusive_cumsum_cpu(
        sizes_vec); // expect sizes_vec to be a
                    // small tensor, using cpu
                    // instead of gpu for cumsum
    block_bucketize_pos_offsets = block_bucketize_pos_offsets.to(
        block_bucketize_pos_concat.device(), true);
  }
  static_assert(kMaxThreads % kWarpSize == 0);
  dim3 block_dims(kWarpSizeHost(), kMaxThreads / kWarpSizeHost());
  dim3 grid_dims(
      utils::cuda::cap_grid_dim_x(
          cuda_calc_xblock_count(lengths_size, block_dims.y),
          block_dims.x * block_dims.y,
          at::cuda::getCurrentCUDAStream()));
  const auto smem_adjust_threshold =
      at::cuda::getCurrentDeviceProperties()->sharedMemPerBlock;
  dispatch_index_types(
      offsets_contig.scalar_type(),
      "_block_bucketize_sparse_features_cuda_kernel1",
      [&]<typename offset_t>() {
        dispatch_index_types(
            indices_contig.scalar_type(),
            "_block_bucketize_sparse_features_cuda_kernel2",
            [&]<typename index_t>() {
              FBGEMM_LAUNCH_KERNEL(
                  (_block_bucketize_sparse_features_cuda_kernel1<
                      offset_t,
                      index_t>),
                  grid_dims,
                  block_dims,
                  0,
                  at::cuda::getCurrentCUDAStream(),
                  lengths_size,
                  B,
                  block_sizes.data_ptr<index_t>(),
                  total_num_blocks.has_value()
                      ? total_num_blocks.value().data_ptr<index_t>()
                      : static_cast<index_t*>(nullptr),
                  my_size,
                  offsets_contig.data_ptr<offset_t>(),
                  indices_contig.data_ptr<index_t>(),
                  new_lengths.data_ptr<offset_t>(),
                  batch_size_per_feature.has_value()
                      ? length_to_feature_idx.data_ptr<offset_t>()
                      : static_cast<offset_t*>(nullptr),
                  block_bucketize_pos.has_value()
                      ? block_bucketize_pos_concat.data_ptr<index_t>()
                      : static_cast<index_t*>(nullptr),
                  block_bucketize_pos.has_value()
                      ? block_bucketize_pos_offsets.data_ptr<index_t>()
                      : static_cast<index_t*>(nullptr),
                  block_bucketize_pos.has_value()
                      ? indices_to_lb.data_ptr<index_t>()
                      : static_cast<index_t*>(nullptr));
            });
      });
  constexpr auto threads_per_block = 256;
  const auto num_blocks = utils::cuda::cap_grid_dim_x_from_workload(
      lengths_size, threads_per_block, at::cuda::getCurrentCUDAStream());
  const auto warp_threads_per_block = kWarpSizeHost();
  const auto warp_num_blocks = utils::cuda::cap_grid_dim_x_from_workload(
      static_cast<int64_t>(lengths_size) * warp_threads_per_block,
      warp_threads_per_block,
      at::cuda::getCurrentCUDAStream());
  const auto warp_smem_size =
      static_cast<size_t>(my_size * offsets_contig.element_size());
  constexpr int64_t kWarpParallelMinAverageLength = 256;
  const bool use_warp_parallel_sequence_kernel = sequence && !bucketize_pos &&
      !return_bucket_mapping && !batch_size_per_feature.has_value() &&
      !block_bucketize_pos.has_value() && !keep_orig_idx &&
      !keep_orig_idx_per_feature.has_value() && lengths_size > 0 &&
      indices.numel() / lengths_size >= kWarpParallelMinAverageLength &&
      warp_smem_size <=
          at::cuda::getCurrentDeviceProperties()->sharedMemPerBlock;
  // bucketize nonzeros
  new_offsets = asynchronous_exclusive_cumsum_gpu(new_lengths);
  if (sequence) {
    const auto lengths_sum = indices.numel();
    unbucketize_permute = at::empty({lengths_sum}, indices.options());

    if (weights.has_value() & bucketize_pos) {
      Tensor weights_value = weights.value();
      auto weights_value_contig = weights_value.contiguous();
      new_weights = at::empty_like(weights_value);
      new_pos = at::empty_like(indices);
      if (return_bucket_mapping) {
        bucket_mapping = at::empty({lengths_sum}, indices.options());
        LAUNCH_BLOCK_BUCKETIZE_SEQUENCE_SPARSE_FEATURES_CUDA_KERNEL_WITH_WEIGHT(
            true, true);
      } else {
        LAUNCH_BLOCK_BUCKETIZE_SEQUENCE_SPARSE_FEATURES_CUDA_KERNEL_WITH_WEIGHT(
            true, false);
      }
    } else if (weights.has_value()) {
      Tensor weights_value = weights.value();
      auto weights_value_contig = weights_value.contiguous();
      new_weights = at::empty_like(weights_value);
      if (return_bucket_mapping) {
        bucket_mapping = at::empty({lengths_sum}, indices.options());
        LAUNCH_BLOCK_BUCKETIZE_SEQUENCE_SPARSE_FEATURES_CUDA_KERNEL_WITH_WEIGHT(
            false, true);
      } else {
        LAUNCH_BLOCK_BUCKETIZE_SEQUENCE_SPARSE_FEATURES_CUDA_KERNEL_WITH_WEIGHT(
            false, false);
      }
    } else if (bucketize_pos) {
      new_pos = at::empty_like(indices);
      if (return_bucket_mapping) {
        bucket_mapping = at::empty({lengths_sum}, indices.options());
        LAUNCH_BLOCK_BUCKETIZE_SEQUENCE_SPARSE_FEATURES_CUDA_KERNEL_WITHOUT_WEIGHT(
            true, true);
      } else {
        LAUNCH_BLOCK_BUCKETIZE_SEQUENCE_SPARSE_FEATURES_CUDA_KERNEL_WITHOUT_WEIGHT(
            true, false);
      }
    } else {
      if (return_bucket_mapping) {
        bucket_mapping = at::empty({lengths_sum}, indices.options());
        LAUNCH_BLOCK_BUCKETIZE_SEQUENCE_SPARSE_FEATURES_CUDA_KERNEL_WITHOUT_WEIGHT(
            false, true);
      } else {
        LAUNCH_BLOCK_BUCKETIZE_SEQUENCE_SPARSE_FEATURES_CUDA_KERNEL_WITHOUT_WEIGHT(
            false, false);
      }
    }

  } else {
    int smem_size = my_size * block_dims.y * sizeof(uint64_t);
    int max_smem = 0;
    adjust_block_bucketize_sparse_features_kernel_launch_configs_based_on_smem(
        &smem_size,
        &block_dims,
        &grid_dims,
        &max_smem,
        lengths_size,
        my_size,
        lengths.get_device());
    if (weights.has_value() & bucketize_pos) {
      Tensor weights_value = weights.value();
      auto weights_value_contig = weights_value.contiguous();
      new_weights = at::empty_like(weights_value);
      new_pos = at::empty_like(indices);
      LAUNCH_BLOCK_BUCKETIZE_POOLED_SPARSE_FEATURES_CUDA_KERNEL_2_WITH_WEIGHT(
          true, true);

    } else if (weights.has_value()) {
      Tensor weights_value = weights.value();
      auto weights_value_contig = weights_value.contiguous();
      new_weights = at::empty_like(weights_value);
      LAUNCH_BLOCK_BUCKETIZE_POOLED_SPARSE_FEATURES_CUDA_KERNEL_2_WITH_WEIGHT(
          false, false);

    } else if (bucketize_pos) {
      new_pos = at::empty_like(indices);
      LAUNCH_BLOCK_BUCKETIZE_POOLED_SPARSE_FEATURES_CUDA_KERNEL_2_WITHOUT_WEIGHT(
          true, true);

    } else {
      LAUNCH_BLOCK_BUCKETIZE_POOLED_SPARSE_FEATURES_CUDA_KERNEL_2_WITHOUT_WEIGHT(
          false, false);
    }
  }

  return {
      new_lengths,
      new_indices,
      new_weights,
      new_pos,
      unbucketize_permute,
      bucket_mapping};
}

#undef LAUNCH_BLOCK_BUCKETIZE_SEQUENCE_SPARSE_FEATURES_CUDA_KERNEL_WITHOUT_WEIGHT
#undef LAUNCH_BLOCK_BUCKETIZE_SEQUENCE_SPARSE_FEATURES_CUDA_KERNEL_WITH_WEIGHT
#undef LAUNCH_BLOCK_BUCKETIZE_POOLED_SPARSE_FEATURES_CUDA_KERNEL_2_WITH_WEIGHT
#undef LAUNCH_BLOCK_BUCKETIZE_POOLED_SPARSE_FEATURES_CUDA_KERNEL_2_WITHOUT_WEIGHT

// This function partitions sparse features
// continuously along the sparse dimension into
// my_size blocks
DLL_PUBLIC std::tuple<
    Tensor,
    Tensor,
    std::optional<Tensor>,
    std::optional<Tensor>,
    std::optional<Tensor>>
block_bucketize_sparse_features_cuda(
    const Tensor& lengths,
    const Tensor& indices,
    const bool bucketize_pos,
    const bool sequence,
    const Tensor& block_sizes,
    const int64_t my_size,
    const std::optional<Tensor>& weights,
    const std::optional<Tensor>& batch_size_per_feature,
    const int64_t max_B,
    const std::optional<std::vector<at::Tensor>>& block_bucketize_pos,
    const bool keep_orig_idx,
    const std::optional<Tensor>& total_num_blocks,
    const std::optional<at::Tensor>& keep_orig_idx_per_feature) {
  auto
      [new_lengths, new_indices, new_weights, new_pos, unbucketize_permute, _] =
          _block_bucketize_sparse_features_cuda(
              lengths,
              indices,
              bucketize_pos,
              sequence,
              block_sizes,
              total_num_blocks,
              my_size,
              weights,
              batch_size_per_feature,
              max_B,
              block_bucketize_pos,
              false,
              keep_orig_idx,
              keep_orig_idx_per_feature);
  return {new_lengths, new_indices, new_weights, new_pos, unbucketize_permute};
}

// This function partitions sparse features
// continuously along the sparse dimension into
// my_size blocks
DLL_PUBLIC std::tuple<
    Tensor,
    Tensor,
    std::optional<Tensor>,
    std::optional<Tensor>,
    std::optional<Tensor>,
    std::optional<Tensor>>
block_bucketize_sparse_features_inference_cuda(
    const Tensor& lengths,
    const Tensor& indices,
    const bool bucketize_pos,
    const bool sequence,
    const Tensor& block_sizes,
    const int64_t my_size,
    const std::optional<Tensor>& weights,
    const std::optional<Tensor>& batch_size_per_feature,
    const int64_t max_B,
    const std::optional<std::vector<at::Tensor>>& block_bucketize_pos,
    const bool return_bucket_mapping,
    const bool keep_orig_idx,
    const std::optional<Tensor>& total_num_blocks,
    const std::optional<at::Tensor>& keep_orig_idx_per_feature) {
  return _block_bucketize_sparse_features_cuda(
      lengths,
      indices,
      bucketize_pos,
      sequence,
      block_sizes,
      total_num_blocks,
      my_size,
      weights,
      batch_size_per_feature,
      max_B,
      block_bucketize_pos,
      return_bucket_mapping,
      keep_orig_idx,
      keep_orig_idx_per_feature);
}

DLL_PUBLIC Tensor populate_bucketized_permute_cuda(
    const Tensor& lengths,
    const Tensor& bucketized_lengths,
    const Tensor& bucket_mapping) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
      lengths, bucketized_lengths, bucket_mapping);
  CUDA_DEVICE_GUARD(lengths);
  const auto lengths_contig = lengths.expect_contiguous();
  const auto bucketized_lengths_contig = bucketized_lengths.expect_contiguous();
  const auto bucket_mapping_contig = bucket_mapping.expect_contiguous();
  Tensor bucketized_permute = at::empty_like(*bucket_mapping_contig);
  const auto offsets = asynchronous_complete_cumsum_gpu(*lengths_contig);
  const auto bucketized_offsets =
      asynchronous_complete_cumsum_gpu(*bucketized_lengths_contig);
  const auto lengths_size = lengths.numel();

  // Calculate my_size (number of buckets) from bucketized_lengths shape
  const auto my_size = bucketized_lengths.numel() / lengths_size;

  auto stream = at::cuda::getCurrentCUDAStream();

  dispatch_index_types(
      lengths_contig->scalar_type(),
      "_populate_bucketized_permute_cuda_kernel1",
      [&]<typename offset_t>() {
        dispatch_index_types(
            bucket_mapping_contig->scalar_type(),
            "_populate_bucketized_permute_cuda_kernel2",
            [&]<typename index_t>() {
              // Use warp-parallel kernel when my_size is small enough
              // Each warp handles one sequence with ballot+popc for ordering
              // This preserves order and parallelizes the inner loop
              const static bool warp_kernel_enabled =
                  config::is_feature_enabled(
                      config::FeatureGateName::BUCKETIZED_PERMUTE_WARP_KERNEL);
              if (my_size <= kWarpSizeHost() && warp_kernel_enabled) {
                const auto warps_per_block = kMaxThreads / kWarpSizeHost();
                // HIP enforces a hard limit of 2^32 total threads per launch
                // (unlike CUDA, which silently wraps).
                // _populate_bucketized_permute_warp_parallel_kernel
                // grid-strides over warp_id, so capping is
                // correctness-preserving. See:
                // https://github.com/ROCm/hip/issues/2253
                const auto num_blocks = utils::cuda::cap_grid_dim_x(
                    cuda_calc_xblock_count(lengths_size, warps_per_block),
                    kMaxThreads,
                    stream);
                FBGEMM_LAUNCH_KERNEL(
                    (_populate_bucketized_permute_warp_parallel_kernel<
                        offset_t,
                        index_t>),
                    num_blocks,
                    kMaxThreads,
                    0,
                    stream,
                    lengths_contig->data_ptr<offset_t>(),
                    offsets.data_ptr<offset_t>(),
                    bucketized_offsets.data_ptr<offset_t>(),
                    bucket_mapping_contig->data_ptr<index_t>(),
                    bucketized_permute.data_ptr<index_t>(),
                    lengths_size,
                    my_size);
              } else {
                // Fall back to original kernel for larger bucket counts
                constexpr auto threads_per_block = 256;
                const auto num_blocks =
                    utils::cuda::cap_grid_dim_x_from_workload(
                        lengths_size,
                        threads_per_block,
                        at::cuda::getCurrentCUDAStream());
                FBGEMM_LAUNCH_KERNEL(
                    (_populate_bucketized_permute_cuda_kernel<
                        offset_t,
                        index_t>),
                    num_blocks,
                    threads_per_block,
                    0,
                    stream,
                    lengths_contig->const_data_ptr<offset_t>(),
                    offsets.data_ptr<offset_t>(),
                    bucketized_offsets.data_ptr<offset_t>(),
                    bucket_mapping_contig->const_data_ptr<index_t>(),
                    bucketized_permute.data_ptr<index_t>(),
                    lengths_size);
              }
            });
      });
  return bucketized_permute;
}

} // namespace fbgemm_gpu

FBGEMM_OP_DISPATCH(
    CUDA,
    "block_bucketize_sparse_features",
    fbgemm_gpu::block_bucketize_sparse_features_cuda);
FBGEMM_OP_DISPATCH(
    CUDA,
    "block_bucketize_sparse_features_inference",
    fbgemm_gpu::block_bucketize_sparse_features_inference_cuda);
FBGEMM_OP_DISPATCH(
    CUDA,
    "populate_bucketized_permute",
    fbgemm_gpu::populate_bucketized_permute_cuda);
