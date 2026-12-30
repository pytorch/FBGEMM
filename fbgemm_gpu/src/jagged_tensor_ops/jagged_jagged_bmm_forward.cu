/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <type_traits>

#include "common.cuh"

using Tensor = at::Tensor;

namespace fbgemm_gpu {

template <
    const int BLOCK_TILE_M, // tile height of C that each thread block
                            // calculates
    const int BLOCK_TILE_N, // tile width of C that each thread block
                            // calculates
    const int BLOCK_TILE_K, // tile width of A that each thread block calculates
    const int THREAD_TILE_M, // tile height of C that each thread
                             // calculates
    const int THREAD_TILE_N, // tile width of C that each thread calcualtes
    typename index_t,
    typename scalar_t>
__global__ __launch_bounds__(kMaxThreads) void jagged_jagged_bmm_kernel(
    const pta::PackedTensorAccessor32<scalar_t, 2, at::RestrictPtrTraits>
        x_values,
    const pta::PackedTensorAccessor32<scalar_t, 2, at::RestrictPtrTraits>
        y_values,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        offsets,
    pta::PackedTensorAccessor32<scalar_t, 3, at::RestrictPtrTraits> output,
    const int max_L) {
  const auto B = offsets.size(0) - 1;
  const auto M = x_values.size(1);
  const auto N = y_values.size(1);

  const auto NUM_BLOCK_COLS = (N + BLOCK_TILE_N - 1) / BLOCK_TILE_N;
  const auto NUM_BLOCK_ROWS = (M + BLOCK_TILE_M - 1) / BLOCK_TILE_M;

  const int32_t tx = static_cast<int32_t>(threadIdx.x);

  const auto THREADS_X_PER_BLOCK = BLOCK_TILE_N / THREAD_TILE_N;
  const auto THREADS_Y_PER_BLOCK = BLOCK_TILE_M / THREAD_TILE_M;
  const auto THREADS_PER_BLOCK = THREADS_X_PER_BLOCK * THREADS_Y_PER_BLOCK;
  const auto thread_row = tx / THREADS_X_PER_BLOCK;
  const auto thread_col = tx % THREADS_X_PER_BLOCK;

  // Grid-stride over (block_col, block_row, b) so a capped grid (used on
  // ROCm to avoid the 2^32 launch-side limit) still covers every output
  // tile.
  for (int64_t block_col = blockIdx.x; block_col < NUM_BLOCK_COLS;
       block_col += gridDim.x) {
    for (int64_t block_row = blockIdx.y; block_row < NUM_BLOCK_ROWS;
         block_row += gridDim.y) {
      // Once we remove ROCm<=5.3 support, we should replace uint32_t with auto.
      // See #1655
      for (int64_t b = blockIdx.z; b < B; b += gridDim.z) {
        const index_t row_start = offsets[b];
        const index_t row_end = offsets[b + 1];
        const auto length = min(row_end - row_start, (index_t)max_L);

        if (length > 0) {
          static_assert(
              BLOCK_TILE_K >= 2 && (BLOCK_TILE_K & (BLOCK_TILE_K - 1)) == 0,
              "BLOCK_TILE_K must be a power of 2 >= 2");
          alignas(16) __shared__ scalar_t As[BLOCK_TILE_M][BLOCK_TILE_K];
          __shared__ scalar_t Bs[BLOCK_TILE_K][BLOCK_TILE_N];
          // XOR-swizzle bits [log2(BLOCK_TILE_K)-1 : 1] so row-strided loads
          // across a warp hit distinct SMEM banks while keeping even/odd K
          // pairs contiguous and 8-byte aligned for LDS.64 vectorization.
          auto swizzle_a_col = [](int row, int col) {
            return col ^ (((row >> 2) & ((BLOCK_TILE_K >> 1) - 1)) << 1);
          };

          const auto NUM_K_BLOCKS = (length + BLOCK_TILE_K - 1) / BLOCK_TILE_K;

          // The indices that this thread are in the current block tile
          const auto inner_row_a = tx / BLOCK_TILE_K;
          const auto inner_col_a = tx % BLOCK_TILE_K;
          // The number of rows of As that will be loaded per step by a thread
          // block
          const auto A_TILE_ROW_STRIDE = THREADS_PER_BLOCK / BLOCK_TILE_K;

          const auto inner_row_b = tx / BLOCK_TILE_N;
          const auto inner_col_b = tx % BLOCK_TILE_N;
          const auto B_TILE_ROW_STRIDE = THREADS_PER_BLOCK / BLOCK_TILE_N;

          // Registers for C
          scalar_t accum[THREAD_TILE_M][THREAD_TILE_N] = {};

          // Registers for As and Bs
          scalar_t fragment_a[THREAD_TILE_M] = {0};
          scalar_t fragment_b[THREAD_TILE_N] = {0};

          for (auto block = 0; block < NUM_K_BLOCKS; block++) {
            // Load a block of x_values from global memory to shared memory
            // apply tiling for threads in a block
#pragma unroll
            for (auto offset = 0; offset < BLOCK_TILE_M;
                 offset += A_TILE_ROW_STRIDE) {
              auto x_row_offset =
                  block_row * BLOCK_TILE_M + inner_row_a + offset;
              auto x_col_offset = block * BLOCK_TILE_K + inner_col_a;
              const auto a_row = inner_row_a + offset;
              const auto a_col = swizzle_a_col(a_row, inner_col_a);
              if ((x_row_offset < M) && (x_col_offset < length)) {
                As[a_row][a_col] =
                    x_values[row_start + x_col_offset][x_row_offset];
              } else {
                As[a_row][a_col] = 0;
              }
            }

            // Load a block of y from global memory to shared memory
            // apply tiling for threads in a block
#pragma unroll
            for (auto offset = 0; offset < BLOCK_TILE_K;
                 offset += B_TILE_ROW_STRIDE) {
              auto y_row_offset = block * BLOCK_TILE_K + inner_row_b + offset;
              auto y_col_offset = block_col * BLOCK_TILE_N + inner_col_b;
              if ((y_row_offset < length) && (y_col_offset < N)) {
                Bs[inner_row_b + offset][inner_col_b] =
                    y_values[row_start + y_row_offset][y_col_offset];
              } else {
                Bs[inner_row_b + offset][inner_col_b] = 0;
              }
            }

            // Wait for the data in shared memoty to be available
            __syncthreads();

            // Calculate the results per thread
            if constexpr (std::is_same_v<scalar_t, float>) {
#pragma unroll
              for (auto k = 0; k < BLOCK_TILE_K; k += 2) {
                float2 fragment_a2[THREAD_TILE_M];
#pragma unroll
                for (auto row = 0; row < THREAD_TILE_M; row++) {
                  const auto a_row = thread_row * THREAD_TILE_M + row;
                  fragment_a2[row] = *reinterpret_cast<const float2*>(
                      &As[a_row][swizzle_a_col(a_row, k)]);
                }
#pragma unroll
                for (auto col = 0; col < THREAD_TILE_N; col++) {
                  fragment_b[col] = Bs[k][thread_col * THREAD_TILE_N + col];
                }
#pragma unroll
                for (auto row = 0; row < THREAD_TILE_M; row++) {
#pragma unroll
                  for (auto col = 0; col < THREAD_TILE_N; col++) {
                    accum[row][col] += fragment_a2[row].x * fragment_b[col];
                  }
                }
#pragma unroll
                for (auto col = 0; col < THREAD_TILE_N; col++) {
                  fragment_b[col] = Bs[k + 1][thread_col * THREAD_TILE_N + col];
                }
#pragma unroll
                for (auto row = 0; row < THREAD_TILE_M; row++) {
#pragma unroll
                  for (auto col = 0; col < THREAD_TILE_N; col++) {
                    accum[row][col] += fragment_a2[row].y * fragment_b[col];
                  }
                }
              }
            } else {
#pragma unroll
              for (auto k = 0; k < BLOCK_TILE_K; k++) {
                // Load values from shared memory to registers for x_values
                for (auto row = 0; row < THREAD_TILE_M; row++) {
                  const auto a_row = thread_row * THREAD_TILE_M + row;
                  fragment_a[row] = As[a_row][swizzle_a_col(a_row, k)];
                }

                // Load values from shared memory to registers for y
#pragma unroll
                for (auto col = 0; col < THREAD_TILE_N; col++) {
                  fragment_b[col] = Bs[k][thread_col * THREAD_TILE_N + col];
                }

                // Each thread calcualtes THREAD_TILE_M * THREAD_TILE_N elements
#pragma unroll
                for (auto row = 0; row < THREAD_TILE_M; row++) {
#pragma unroll
                  for (auto col = 0; col < THREAD_TILE_N; col++) {
                    accum[row][col] += fragment_a[row] * fragment_b[col];
                  }
                }
              }
            }

            // Wait for the current tile to finish before going to the next one
            __syncthreads();
          }

          // Write the result to the output
#pragma unroll
          for (auto row = 0; row < THREAD_TILE_M; row++) {
#pragma unroll
            for (auto col = 0; col < THREAD_TILE_N; col++) {
              auto out_row_offset =
                  block_row * BLOCK_TILE_M + thread_row * THREAD_TILE_M + row;
              auto out_col_offset =
                  block_col * BLOCK_TILE_N + thread_col * THREAD_TILE_N + col;
              if ((out_row_offset < M) && (out_col_offset < N)) {
                output[b][out_row_offset][out_col_offset] = accum[row][col];
              }
            }
          }
          // Fence shared memory between (block_col, block_row, b) iterations
          // so the next iteration's tile load doesn't race with the previous
          // read.
          __syncthreads();
        }
      }
    }
  }
}

Tensor jagged_jagged_bmm_forward_cuda(
    const Tensor& x_values,
    const Tensor& y_values,
    const Tensor& offsets,
    const int64_t max_L) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(x_values, y_values, offsets);
  CUDA_DEVICE_GUARD(x_values);

  const int B = offsets.numel() - 1;
  const int M = x_values.size(-1);
  const int N = y_values.size(-1);
  auto output = at::zeros({B, M, N}, x_values.options());

  if (B > 0 && M > 0 && N > 0) {
    // The shared memory size is (BLOCK_TILE_M + BLOCK_TILE_N) * BLOCK_TILE_K
    // BLOCK_TILE_M needs to be multiple of THREAD_TILE_M, and
    // BLOCK_TILE_N needs to be multiple of THREAD_TILE_N
    // The setting of these parameters needs to balance the hardware's shared
    // memory size limit and occupancy
    // TODO: autotune these parameters based on max_L and input and output
    // tensor sizes

    constexpr int BLOCK_TILE_K = 8;
    constexpr int THREAD_TILE_M = 2;
    constexpr int THREAD_TILE_N = 2;

    if (M > N) {
      constexpr int BLOCK_TILE_M = 32;
      constexpr int BLOCK_TILE_N = 8;

      constexpr int THREADS_PER_BLOCK =
          (BLOCK_TILE_M * BLOCK_TILE_N) / (THREAD_TILE_M * THREAD_TILE_N);

      TORCH_CHECK(
          THREADS_PER_BLOCK % BLOCK_TILE_K == 0,
          "THREADS_PER_BLOCK needs to be multiple of BLOCK_TILE_K");
      TORCH_CHECK(
          THREADS_PER_BLOCK % BLOCK_TILE_N == 0,
          "THREADS_PER_BLOCK needs to be multiple of BLOCK_TILE_N");

      const auto grid_dim_y = div_round_up(M, BLOCK_TILE_M);
      TORCH_CHECK(
          grid_dim_y <= kMaxBlockYDim,
          "M cannot be larger than",
          kMaxBlockYDim * BLOCK_TILE_M + 1 - BLOCK_TILE_M);
      const auto grid_dim_z = std::min(B, kMaxBlockZDim);

      const int64_t yz_blocks = static_cast<int64_t>(grid_dim_y) * grid_dim_z;
      const auto grid_dim_x = utils::cuda::cap_grid_dim_x_with_yz_blocks(
          div_round_up(N, BLOCK_TILE_N),
          THREADS_PER_BLOCK,
          yz_blocks,
          at::cuda::getCurrentCUDAStream(),
          utils::cuda::BlockCapPolicy::OverflowOnly);
      const dim3 grid(grid_dim_x, grid_dim_y, grid_dim_z);

      AT_DISPATCH_INDEX_TYPES(
          offsets.scalar_type(), "jagged_jagged_bmm_kernel_1", [&] {
            FBGEMM_DISPATCH_FLOATING_TYPES(
                x_values.scalar_type(), "jagged_jagged_bmm_kernel_2", [&] {
                  FBGEMM_LAUNCH_KERNEL(
                      (jagged_jagged_bmm_kernel<
                          BLOCK_TILE_M,
                          BLOCK_TILE_N,
                          BLOCK_TILE_K,
                          THREAD_TILE_M,
                          THREAD_TILE_N,
                          index_t,
                          scalar_t>),
                      grid,
                      THREADS_PER_BLOCK,
                      0,
                      at::cuda::getCurrentCUDAStream(),
                      PTA_B(x_values, scalar_t, 2, 32),
                      PTA_B(y_values, scalar_t, 2, 32),
                      PTA_B(offsets, index_t, 1, 32),
                      PTA_B(output, scalar_t, 3, 32),
                      (int)max_L);
                });
          });
    } else {
      constexpr int BLOCK_TILE_M = 8;
      constexpr int BLOCK_TILE_N = 32;

      constexpr int THREADS_PER_BLOCK =
          (BLOCK_TILE_M * BLOCK_TILE_N) / (THREAD_TILE_M * THREAD_TILE_N);

      TORCH_CHECK(
          THREADS_PER_BLOCK % BLOCK_TILE_K == 0,
          "THREADS_PER_BLOCK needs to be multiple of BLOCK_TILE_K");
      TORCH_CHECK(
          THREADS_PER_BLOCK % BLOCK_TILE_N == 0,
          "THREADS_PER_BLOCK needs to be multiple of BLOCK_TILE_N");

      const auto grid_dim_y = div_round_up(M, BLOCK_TILE_M);
      TORCH_CHECK(
          grid_dim_y <= kMaxBlockYDim,
          "M cannot be larger than",
          kMaxBlockYDim * BLOCK_TILE_M + 1 - BLOCK_TILE_M);
      const auto grid_dim_z = std::min(B, kMaxBlockZDim);

      const int64_t yz_blocks = static_cast<int64_t>(grid_dim_y) * grid_dim_z;
      const auto grid_dim_x = utils::cuda::cap_grid_dim_x_with_yz_blocks(
          div_round_up(N, BLOCK_TILE_N),
          THREADS_PER_BLOCK,
          yz_blocks,
          at::cuda::getCurrentCUDAStream(),
          utils::cuda::BlockCapPolicy::OverflowOnly);
      const dim3 grid(grid_dim_x, grid_dim_y, grid_dim_z);

      AT_DISPATCH_INDEX_TYPES(
          offsets.scalar_type(), "jagged_jagged_bmm_kernel_1", [&] {
            FBGEMM_DISPATCH_FLOATING_TYPES(
                x_values.scalar_type(), "jagged_jagged_bmm_kernel_2", [&] {
                  FBGEMM_LAUNCH_KERNEL(
                      (jagged_jagged_bmm_kernel<
                          BLOCK_TILE_M,
                          BLOCK_TILE_N,
                          BLOCK_TILE_K,
                          THREAD_TILE_M,
                          THREAD_TILE_N,
                          index_t,
                          scalar_t>),
                      grid,
                      THREADS_PER_BLOCK,
                      0,
                      at::cuda::getCurrentCUDAStream(),
                      PTA_B(x_values, scalar_t, 2, 32),
                      PTA_B(y_values, scalar_t, 2, 32),
                      PTA_B(offsets, index_t, 1, 32),
                      PTA_B(output, scalar_t, 3, 32),
                      (int)max_L);
                });
          });
    }
  }
  return output;
}
} // namespace fbgemm_gpu

FBGEMM_OP_DISPATCH(
    CUDA,
    "jagged_jagged_bmm_forward",
    fbgemm_gpu::jagged_jagged_bmm_forward_cuda);
