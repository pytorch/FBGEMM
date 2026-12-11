/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <limits>
#include <type_traits>

#include <ATen/cuda/Atomic.cuh>

#include "common.cuh"

using Tensor = at::Tensor;

namespace fbgemm_gpu {

// Kernel for calculating the segmented sum for sparse matrix with CSR format.
// See https://moderngpu.github.io/segreduce.html
template <typename values_t, typename index_t>
__global__ __launch_bounds__(kMaxThreads) void _segment_sum_csr_cuda_kernel(
    int num_segments,
    int64_t batch_size,
    const index_t* csr_seg_data,
    const values_t* values_data,
    values_t* output_data) {
  typedef FBGEMM_GPU_CUB_NS_PREFIX cub::BlockReduce<values_t, 256> BlockReduce;

  __shared__ typename BlockReduce::TempStorage temp_storage;

  // Grid-stride over segments so a capped grid (used on ROCm to avoid the
  // 2^32 launch-side limit) still covers all segments.
  for (int64_t seg = blockIdx.x; seg < num_segments; seg += gridDim.x) {
    // 64-bit segment offsets: csr_seg_data[seg] (index_t) * batch_size
    // (int64_t) can exceed INT_MAX, so accumulate in int64_t to avoid
    // truncation.
    int64_t seg_start = csr_seg_data[seg] * batch_size;
    int64_t seg_end = csr_seg_data[seg + 1] * batch_size;

    // Integer sums do not depend on the order, so the gridDim.y blocks of a
    // segment each accumulate a strided slice and add their block sum into
    // output_data[seg] (zeroed by the host when gridDim.y > 1). Floating-point
    // types are launched with gridDim.y == 1 and keep the reduce-per-tile
    // order below.
    if constexpr (std::is_integral_v<values_t>) {
      values_t thread_sum = 0;
      const int64_t stride = static_cast<int64_t>(gridDim.y) * blockDim.x;
      for (int64_t i = seg_start +
               static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
           i < seg_end;
           i += stride) {
        thread_sum += values_data[i];
      }
      const values_t aggregate = BlockReduce(temp_storage).Sum(thread_sum);
      if (threadIdx.x == 0) {
        if (gridDim.y == 1) {
          output_data[seg] = aggregate;
        } else {
          gpuAtomicAdd(&output_data[seg], aggregate);
        }
      }
      __syncthreads();
      continue;
    }

    values_t sum = 0;

    for (int64_t i = seg_start; i < seg_end; i += blockDim.x) {
      values_t thread_data = 0;
      if (threadIdx.x < seg_end - i) {
        thread_data = values_data[i + threadIdx.x];
      }

      // cap at blockDim.x to fit cub's int num_valid without truncation
      const int num_valid =
          static_cast<int>(seg_end - i < blockDim.x ? seg_end - i : blockDim.x);
      values_t aggregate =
          BlockReduce(temp_storage).Sum(thread_data, num_valid);

      __syncthreads();

      if (threadIdx.x == 0) {
        sum += aggregate;
      }
    }

    if (threadIdx.x == 0) {
      output_data[seg] = sum;
    }

    // Ensure all threads have finished using temp_storage before the next
    // outer-iteration's BlockReduce overwrites it.
    __syncthreads();
  }
}

DLL_PUBLIC Tensor segment_sum_csr_cuda(
    const int64_t batch_size,
    const Tensor& csr_seg,
    const Tensor& values) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(csr_seg, values);

  CUDA_DEVICE_GUARD(values);

  TORCH_CHECK(csr_seg.numel() >= 1, "The csr_seg tensor should not be empty")

  const int64_t num_segments = csr_seg.numel() - 1;
  constexpr uint32_t threads_per_block = 256;

  // Integer values let several blocks share a segment (see the kernel). Size
  // the split from the mean segment length so a few long segments still fill
  // the GPU: about 16 values per thread, and at most ~4K blocks in total.
  int64_t blocks_per_segment = 1;
  if (at::isIntegralType(values.scalar_type(), /*includeBool=*/false) &&
      num_segments > 0) {
    constexpr int64_t kValuesPerBlock = 16 * threads_per_block;
    constexpr int64_t kMaxBlocks = 4096;
    const int64_t mean_values = values.numel() / num_segments;
    blocks_per_segment = std::clamp<int64_t>(
        std::min(
            (mean_values + kValuesPerBlock - 1) / kValuesPerBlock,
            kMaxBlocks / num_segments),
        1,
        utils::cuda::kMaxGridDimY);
  }

  auto output = blocks_per_segment > 1
      ? at::zeros(num_segments, values.options())
      : at::empty(num_segments, values.options());

  if (num_segments == 0) {
    return output;
  }

  TORCH_CHECK(
      num_segments <= std::numeric_limits<int32_t>::max(),
      "segment_sum_csr: number of segments (",
      num_segments,
      ") exceeds the maximum CUDA grid dimension");
  // HIP enforces a hard limit of 2^32 total threads per launch (unlike CUDA,
  // which silently wraps). _segment_sum_csr_cuda_kernel grid-strides over
  // segments, so capping the launch grid is correctness-preserving.
  // See: https://github.com/ROCm/hip/issues/2253
  const dim3 num_blocks(
      utils::cuda::cap_grid_dim_x_with_yz_blocks(
          num_segments,
          threads_per_block,
          blocks_per_segment,
          at::cuda::getCurrentCUDAStream()),
      static_cast<uint32_t>(blocks_per_segment));

  FBGEMM_DISPATCH_ALL_TYPES(
      values.scalar_type(), "_segment_sum_csr_cuda_1", [&] {
        using values_t = scalar_t;
        AT_DISPATCH_INDEX_TYPES(
            csr_seg.scalar_type(), "_segment_sum_csr_cuda_2", [&] {
              FBGEMM_LAUNCH_KERNEL(
                  (_segment_sum_csr_cuda_kernel<values_t, index_t>),
                  num_blocks,
                  threads_per_block,
                  0,
                  at::cuda::getCurrentCUDAStream(),
                  static_cast<int32_t>(num_segments),
                  batch_size,
                  csr_seg.data_ptr<index_t>(),
                  values.data_ptr<values_t>(),
                  output.mutable_data_ptr<values_t>());
            });
      });

  return output;
}

} // namespace fbgemm_gpu

FBGEMM_OP_DISPATCH(CUDA, "segment_sum_csr", fbgemm_gpu::segment_sum_csr_cuda);
