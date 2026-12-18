/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <cstdlib>

#include "common.cuh"
#include "fbgemm_gpu/utils/cuda_utilities.cuh"

namespace {
// Opt-in device-wide sync before permute kernel launches, gated by the
// FBGEMM_GPU_DEVICE_SYNC_BEFORE_LAUNCH environment variable. Disabled by
// default (zero behavior/perf change). See the launch site in
// permute_2D_sparse_preallocated_out_cuda for the cross-stream
// read-after-write rationale.
inline bool fbgemm_sync_before_permute_launch() {
  static const int val = std::getenv("FBGEMM_GPU_DEVICE_SYNC_BEFORE_LAUNCH")
      ? std::atoi(std::getenv("FBGEMM_GPU_DEVICE_SYNC_BEFORE_LAUNCH"))
      : 0;
  return val != 0;
}
} // namespace

using Tensor = at::Tensor;

namespace fbgemm_gpu {

// Kernel for permuting the indices and weights. Used for permutation of sparse
// data
template <
    bool has_weight,
    typename offsets_t,
    typename indices_t,
    typename weights_t,
    bool debug = kPermuteDeviceAssert>
__global__ __launch_bounds__(kMaxThreads) void permute_2D_data_kernel(
    int64_t len,
    int32_t T,
    int32_t B,
    const indices_t* __restrict__ indices,
    const weights_t* __restrict__ weights,
    const int32_t weights_columns,
    const int32_t* __restrict__ permute,
    const offsets_t* __restrict__ input_offsets,
    const offsets_t* __restrict__ output_offsets,
    indices_t* __restrict__ permuted_indices,
    weights_t* __restrict__ permuted_weights) {
  auto b_t_start = blockIdx.x * blockDim.y + threadIdx.y;
  const auto stride = gridDim.x * blockDim.y;
  for (int b_t = b_t_start; b_t < B * T; b_t += stride) {
    int32_t b = b_t % B;
    int32_t t = b_t / B;
    offsets_t output_start = output_offsets[b_t];
    offsets_t segment_length;
    if (b_t == B * T - 1) {
      segment_length = len - output_offsets[b_t];
    } else {
      segment_length = output_offsets[b_t + 1] - output_offsets[b_t];
    }
    offsets_t input_start = input_offsets[permute[t] * B + b];
    if constexpr (debug) {
      const bool in_bounds = output_start >= 0 && segment_length >= 0 &&
          static_cast<int64_t>(output_start) +
                  static_cast<int64_t>(segment_length) <=
              len;
      CUDA_KERNEL_ASSERT_PRINTF(
          in_bounds,
          "permute_2D_data_kernel: output segment out of bounds of "
          "permuted_indices (b_t=%d, output_start=%lld, segment_length=%lld, "
          "len=%lld)",
          b_t,
          static_cast<long long>(output_start),
          static_cast<long long>(segment_length),
          static_cast<long long>(len));
    }
    using loop_index_t = std::
        conditional_t<std::is_same_v<offsets_t, int32_t>, uint32_t, int64_t>;
    const loop_index_t loop_end =
        segment_length > 0 ? static_cast<loop_index_t>(segment_length) : 0;
    for (loop_index_t i = threadIdx.x; i < loop_end; i += blockDim.x) {
      const int64_t index = static_cast<int64_t>(i);
      permuted_indices[output_start + index] = indices[input_start + index];
      if (has_weight) {
        for (auto w_col = 0; w_col < weights_columns; ++w_col) {
          permuted_weights[(output_start + index) * weights_columns + w_col] =
              weights[(input_start + index) * weights_columns + w_col];
        }
      }
    }
  }
}

// Copy `n` elements from `src` to `dst` across the x-dimension threads of the
// thread block (one warp-row handles one segment) using 16-byte uint4
// loads/stores. The caller guarantees `dst` and `src` are 16-byte aligned. `E`
// elements pack into each uint4 (8/4/2 for 2/4/8-byte elements), with a scalar
// tail handling the (< E) leftover. uint4 vectorizes any element size dividing
// 16, including 2-byte (bf16/fp16) data.
template <typename elem_t>
__device__ __forceinline__ void vec4_copy_segment(
    elem_t* __restrict__ dst,
    const elem_t* __restrict__ src,
    const int32_t n) {
  static_assert(sizeof(elem_t) <= 16, "elem_t too large for vectorized path");
  constexpr int32_t E = 16 / static_cast<int32_t>(sizeof(elem_t));
  const int32_t nvec = n / E;
  auto* __restrict__ dst_vec = reinterpret_cast<uint4*>(dst);
  const auto* __restrict__ src_vec = reinterpret_cast<const uint4*>(src);
#pragma unroll
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < nvec;
       i += blockDim.x) {
    dst_vec[i] = src_vec[i];
  }
  const int32_t remainder = n - nvec * E;
  if (static_cast<int32_t>(threadIdx.x) < remainder) {
    const auto offset = nvec * E + threadIdx.x;
    dst[offset] = src[offset];
  }
}

// Copy one segment, using 16-byte uint4 loads/stores when both pointers are
// 16-byte aligned and a scalar loop otherwise. Used for the indices and weights
// streams when they have different element sizes (e.g. int64 indices + fp32
// weights), where the fused two-stream path does not apply.
template <typename elem_t>
__device__ __forceinline__ void copy_segment_maybe_vec(
    elem_t* __restrict__ dst,
    const elem_t* __restrict__ src,
    const int32_t n) {
  const uintptr_t coalign =
      reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
  if ((coalign & 0xF) == 0) {
    vec4_copy_segment(dst, src, n);
  } else {
#pragma unroll 4
    for (uint32_t i = threadIdx.x; static_cast<int64_t>(i) < n;
         i += blockDim.x) {
      dst[i] = src[i];
    }
  }
}

// Vectorized kernel for permuting 2D indices and weights. Uses 128-bit (uint4)
// loads/stores for 16-byte-aligned segments (fusing the indices+weights streams
// when present) and falls back to scalar copies otherwise.
template <
    bool has_weight,
    typename offsets_t,
    typename indices_t,
    typename weights_t,
    bool debug = kPermuteDeviceAssert>
__global__ __launch_bounds__(kMaxThreads) void permute_2D_data_kernel_vec(
    int64_t len,
    int32_t T,
    int32_t B,
    const indices_t* __restrict__ indices,
    const weights_t* __restrict__ weights,
    const int32_t* __restrict__ permute,
    const offsets_t* __restrict__ input_offsets,
    const offsets_t* __restrict__ output_offsets,
    indices_t* __restrict__ permuted_indices,
    weights_t* __restrict__ permuted_weights) {
  const auto b_t_start = blockIdx.x * blockDim.y + threadIdx.y;
  const auto stride = gridDim.x * blockDim.y;
  const int32_t BT = B * T;

  for (int b_t = b_t_start; b_t < BT; b_t += stride) {
    const int32_t b = b_t % B;
    const int32_t t = b_t / B;

    const offsets_t output_start = output_offsets[b_t];
    const offsets_t output_end =
        (b_t == BT - 1) ? len : output_offsets[b_t + 1];
    const int32_t segment_length =
        static_cast<int32_t>(output_end - output_start);
    const offsets_t input_start = input_offsets[permute[t] * B + b];

    if constexpr (debug) {
      // output_end wrapping negative (int32 offsets overflow) is caught by the
      // output_end >= output_start term.
      const bool in_bounds =
          output_start >= 0 && output_end >= output_start && output_end <= len;
      CUDA_KERNEL_ASSERT_PRINTF(
          in_bounds,
          "permute_2D_data_kernel_vec: output segment out of bounds of "
          "permuted_indices (b_t=%d, output_start=%lld, output_end=%lld, "
          "len=%lld)",
          b_t,
          static_cast<long long>(output_start),
          static_cast<long long>(output_end),
          static_cast<long long>(len));
    }

    indices_t* __restrict__ indices_dst = permuted_indices + output_start;
    const indices_t* __restrict__ indices_src = indices + input_start;

    if constexpr (has_weight) {
      weights_t* __restrict__ weights_dst = permuted_weights + output_start;
      const weights_t* __restrict__ weights_src = weights + input_start;

      if constexpr (sizeof(indices_t) == sizeof(weights_t)) {
        // Equal element sizes: when all four pointers are 16-byte aligned (the
        // common case, segment offsets are emb_dim-aligned), copy both as fused
        // uint4 streams to reach peak bandwidth. uint4 also vectorizes 2-byte
        // (bf16/fp16) data, which the previous kernel left scalar. Keeping this
        // instantiation lean (fused + scalar) is what lets it hit peak HBM.
        const uintptr_t coalign = reinterpret_cast<uintptr_t>(indices_dst) |
            reinterpret_cast<uintptr_t>(indices_src) |
            reinterpret_cast<uintptr_t>(weights_dst) |
            reinterpret_cast<uintptr_t>(weights_src);
        if ((coalign & 0xF) == 0) {
          // Inlined (not a helper call): the fused two-stream loop must be
          // emitted directly in the kernel body to reach peak bandwidth -- the
          // same loop behind a __forceinline__ helper measures ~13% slower.
          static_assert(
              sizeof(indices_t) <= 16,
              "indices_t too large for vectorized path");
          constexpr int32_t E = 16 / static_cast<int32_t>(sizeof(indices_t));
          const int32_t nvec = segment_length / E;
          auto* id = reinterpret_cast<uint4*>(indices_dst);
          const auto* is = reinterpret_cast<const uint4*>(indices_src);
          auto* wd = reinterpret_cast<uint4*>(weights_dst);
          const auto* ws = reinterpret_cast<const uint4*>(weights_src);
#pragma unroll
          for (int32_t i = static_cast<int32_t>(threadIdx.x); i < nvec;
               i += blockDim.x) {
            id[i] = is[i];
            wd[i] = ws[i];
          }
          const int32_t remainder = segment_length - nvec * E;
          if (static_cast<int32_t>(threadIdx.x) < remainder) {
            const auto offset = nvec * E + threadIdx.x;
            indices_dst[offset] = indices_src[offset];
            weights_dst[offset] = weights_src[offset];
          }
          continue;
        }
        // Equal size but not 16-byte aligned (rare, odd emb_dim): scalar.
#pragma unroll 4
        for (uint32_t i = threadIdx.x; static_cast<int64_t>(i) < segment_length;
             i += blockDim.x) {
          indices_dst[i] = indices_src[i];
          weights_dst[i] = weights_src[i];
        }
      } else {
        // Mixed element sizes (e.g. int64 indices + fp32 weights): the fused
        // two-stream path does not apply, so vectorize each stream on its own.
        copy_segment_maybe_vec(indices_dst, indices_src, segment_length);
        copy_segment_maybe_vec(weights_dst, weights_src, segment_length);
      }
    } else {
      copy_segment_maybe_vec(indices_dst, indices_src, segment_length);
    }
  }
}

// Flat counterpart to permute_2D_data_kernel_vec for short segments.
//
// The vec kernel gives one warp to each (table, sample) row. That is the right
// shape when rows are long, but production sparse features average around five
// elements per row, so most of a warp idles and the four offset loads per row
// cost more than the copy. This version gives each thread a contiguous run of
// output elements instead, and the block cooperatively stages the offsets for
// the rows it spans into shared memory, so the permute indirection is paid once
// per row per block. Measured on GB300 at 4.79 elements per row: 2398 -> 690
// us.
//
// Blocks spanning more rows than fit in shared memory fall back to resolving
// rows from global memory, which is still correct, just slower.
template <
    int ELEMS_PER_THREAD,
    int SMEM_ROWS,
    typename offsets_t,
    typename indices_t,
    bool debug = kPermuteDeviceAssert>
__global__ __launch_bounds__(kMaxThreads) void permute_2D_data_kernel_flat(
    int64_t len,
    int32_t T,
    int32_t B,
    int64_t virtual_block_offset,
    const indices_t* __restrict__ indices,
    const int32_t* __restrict__ permute,
    const offsets_t* __restrict__ input_offsets,
    const offsets_t* __restrict__ output_offsets,
    indices_t* __restrict__ permuted_indices) {
  __shared__ int64_t s_out_off[SMEM_ROWS + 1];
  __shared__ int64_t s_src_base[SMEM_ROWS];
  __shared__ int32_t s_span[2];

  const int32_t BT = B * T;
  const int64_t block_base =
      (static_cast<int64_t>(blockIdx.x) + virtual_block_offset) * blockDim.x *
      ELEMS_PER_THREAD;
  if (block_base >= len) {
    return;
  }
  if (threadIdx.x == 0) {
    const int64_t last_elem =
        min(block_base + blockDim.x * ELEMS_PER_THREAD - 1, len - 1);
    s_span[0] = find_row_for_element(output_offsets, BT, block_base);
    s_span[1] = find_row_for_element(output_offsets, BT, last_elem);
  }
  __syncthreads();
  const int32_t row_lo = s_span[0];
  const int32_t nrows = s_span[1] - row_lo + 1;
  const bool use_smem = nrows <= SMEM_ROWS;

  if (use_smem) {
    for (auto r = static_cast<int32_t>(threadIdx.x); r <= nrows;
         r += static_cast<int32_t>(blockDim.x)) {
      const int32_t row = row_lo + r;
      s_out_off[r] =
          (row < BT) ? static_cast<int64_t>(output_offsets[row]) : len;
      if (r < nrows && row < BT) {
        s_src_base[r] = static_cast<int64_t>(
                            input_offsets[permute[row / B] * B + (row % B)]) -
            static_cast<int64_t>(output_offsets[row]);
      }
    }
    __syncthreads();
  }

  const int64_t base =
      block_base + static_cast<int64_t>(threadIdx.x) * ELEMS_PER_THREAD;
  if (base >= len) {
    return;
  }

  int32_t r = 0;
  int64_t row_end;
  int64_t src_base;
  if (use_smem) {
    r = find_row_for_element(s_out_off, nrows, base);
    row_end = s_out_off[r + 1];
    src_base = s_src_base[r];
  } else {
    // Binary search: one thread per contiguous run means a linear scan would
    // make the block cost O(threads * rows_in_block).
    r = find_row_for_element(output_offsets, BT, base);
    row_end = (r + 1 < BT) ? static_cast<int64_t>(output_offsets[r + 1]) : len;
    src_base =
        static_cast<int64_t>(input_offsets[permute[r / B] * B + (r % B)]) -
        static_cast<int64_t>(output_offsets[r]);
  }

  if constexpr (debug) {
    CUDA_KERNEL_ASSERT_PRINTF(
        src_base + base >= 0,
        "permute_2D_data_kernel_flat: negative source index (base=%lld)",
        static_cast<long long>(base));
  }

  // Whole run inside one row and 16-byte aligned: copy it as uint4.
  const int64_t last = min(base + ELEMS_PER_THREAD, len);
  if (last == base + ELEMS_PER_THREAD && last <= row_end) {
    const int64_t src = src_base + base;
    const uintptr_t coalign =
        reinterpret_cast<uintptr_t>(permuted_indices + base) |
        reinterpret_cast<uintptr_t>(indices + src);
    constexpr int32_t E = 16 / static_cast<int32_t>(sizeof(indices_t));
    if ((coalign & 0xF) == 0 && E > 0 && (ELEMS_PER_THREAD % E) == 0) {
      auto* dst4 = reinterpret_cast<uint4*>(permuted_indices + base);
      const auto* src4 = reinterpret_cast<const uint4*>(indices + src);
#pragma unroll
      for (int v = 0; v < ELEMS_PER_THREAD / E; ++v) {
        dst4[v] = src4[v];
      }
      return;
    }
  }

#pragma unroll
  for (int e = 0; e < ELEMS_PER_THREAD; ++e) {
    const int64_t i = base + e;
    if (i >= len) {
      return;
    }
    if (i >= row_end) {
      // Binary search rather than stepping row by row: a run of empty rows
      // between two elements is unbounded, so a walk here costs O(rows) for a
      // single thread whenever the length distribution is skewed.
      if (use_smem) {
        r = find_row_for_element(s_out_off, nrows, i);
        row_end = s_out_off[r + 1];
        src_base = s_src_base[r];
      } else {
        r = find_row_for_element(output_offsets, BT, i);
        row_end =
            (r + 1 < BT) ? static_cast<int64_t>(output_offsets[r + 1]) : len;
        src_base =
            static_cast<int64_t>(input_offsets[permute[r / B] * B + (r % B)]) -
            static_cast<int64_t>(output_offsets[r]);
      }
    }
    permuted_indices[i] = indices[src_base + i];
  }
}

// Kernel for permuting the lengths. Used for permutation of sparse features.
//
// The bounds checks are compiled in only for debug=true, which defaults to the
// compile-time kPermuteDeviceAssert (see common.cuh).
template <typename index_t, bool debug = kPermuteDeviceAssert>
__global__ __launch_bounds__(kMaxThreads) void permute_2D_lengths_kernel(
    int32_t T,
    int32_t B,
    const index_t* __restrict__ lengths,
    const int32_t* __restrict__ permute,
    int64_t lengths_size,
    int64_t indices_size,
    index_t* __restrict__ permuted_lengths) {
  CUDA_KERNEL_LOOP(b_t, B * T) {
    int32_t b = b_t % B;
    int32_t t = b_t / B;
    const int64_t input_idx = static_cast<int64_t>(permute[t]) * B + b;
    if constexpr (debug) {
      // An out-of-range permute index makes lengths[permute[t] * B + b] read
      // out of bounds and poisons permuted_lengths with garbage that only
      // surfaces later as a non-deterministic CUDA illegal memory access.
      // Asserting here localizes the fault to its origin.
      CUDA_KERNEL_ASSERT_PRINTF(
          input_idx >= 0 && input_idx < lengths_size,
          "permute_2D_lengths_kernel: input index out of bounds "
          "(b_t=%d, t=%d, b=%d, permute[t]=%d, input_idx=%lld, "
          "lengths_size=%lld)",
          b_t,
          t,
          b,
          permute[t],
          static_cast<long long>(input_idx),
          static_cast<long long>(lengths_size));
    }
    const index_t length = lengths[input_idx];
    if constexpr (debug) {
      // A corrupt length *value* even when the index is in range: a valid
      // per-(feature, batch) length is in [0, indices_size]. Out of that range
      // means the lengths contents were poisoned (e.g. a concurrent
      // write/free), which otherwise surfaces only as a garbage output_offsets
      // sum. Firing here rather than the index assert distinguishes the two.
      CUDA_KERNEL_ASSERT_PRINTF(
          static_cast<int64_t>(length) >= 0 &&
              static_cast<int64_t>(length) <= indices_size,
          "permute_2D_lengths_kernel: length value out of range "
          "(b_t=%d, t=%d, b=%d, input_idx=%lld, length=%lld, "
          "indices_size=%lld)",
          b_t,
          t,
          b,
          static_cast<long long>(input_idx),
          static_cast<long long>(length),
          static_cast<long long>(indices_size));
    }
    permuted_lengths[b_t] = length;
  }
}

DLL_PUBLIC std::tuple<Tensor, Tensor, std::optional<Tensor>>
permute_2D_sparse_preallocated_out_cuda(
    const Tensor& permute,
    const Tensor& lengths,
    const Tensor& indices,
    const std::optional<Tensor>& weights,
    const std::optional<int64_t>& permuted_lengths_sum,
    const std::optional<Tensor>& permuted_lengths_out,
    const std::optional<Tensor>& permuted_indices_out,
    const std::optional<Tensor>& permuted_weights_out) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(permute, lengths, indices, weights);
  TORCH_CHECK(lengths.dim() == 2);

  CUDA_DEVICE_GUARD(indices);

  const auto permute_contig = permute.contiguous();
  const auto lengths_contig = lengths.contiguous();
  const auto indices_contig = indices.contiguous();
  // the data to permute over can be less or more with or without
  // repetitions
  const auto T = permute.numel();
  const auto B = lengths.size(1);

  if (T == 0 || B == 0) {
    // When T = 0 or B = 0, permutation will not be performed.  Return the
    // input tensors.
    return {
        lengths.clone(),
        indices.clone(),
        weights.has_value() ? std::make_optional(weights->clone())
                            : std::nullopt,
    };
  }

  // T and B are narrowed to int32_t at the kernel boundary, and the data
  // kernels grid-stride over b_t < B * T (also int32_t). Guard the product so
  // neither the narrowing nor the loop bound silently overflows.
  TORCH_CHECK(
      B * T <= std::numeric_limits<int32_t>::max(),
      "B * T must be within int32. B = ",
      B,
      ", T = ",
      T);

  int64_t debug_permuted_lengths_sum = 0;
  if (is_debug_permute_enabled()) {
    debug_check_permute_inputs(
        "permute_2D",
        permute_contig,
        lengths_contig,
        indices_contig,
        lengths.size(0),
        weights);
  }

  // Opt-in guard for cross-stream read-after-write hazards.
  //
  // When the input tensors are produced by kernels on a DIFFERENT stream
  // (e.g. a custom embedding-table / hierarchical-KV lookup stream) and are
  // consumed here on the current stream with no explicit stream dependency,
  // the permute kernels may start reading before the producer stream has
  // finished writing, causing an illegal memory access on some platforms.
  // recordStream() alone does NOT fix this (it prevents premature free, not
  // premature read). Setting FBGEMM_GPU_DEVICE_SYNC_BEFORE_LAUNCH=1 waits
  // for all streams at this op point before any kernel is launched.
  if (fbgemm_sync_before_permute_launch()) {
    cudaDeviceSynchronize();
  }

  Tensor permuted_lengths;
  Tensor permuted_indices;
  std::optional<Tensor> permuted_weights;

  permuted_lengths = permuted_lengths_out.has_value()
      ? permuted_lengths_out.value()
      : at::empty({T, B}, lengths.options());

  constexpr int32_t threads_1 = 256;
  // HIP enforces a hard limit of 2^32 total threads per launch (unlike CUDA,
  // which silently wraps). permute_2D_lengths_kernel uses CUDA_KERNEL_LOOP,
  // which already grid-strides, so capping is correctness-preserving.
  // See: https://github.com/ROCm/hip/issues/2253
  const auto blocks_1 = utils::cuda::cap_grid_dim_x_from_workload(
      B * T, threads_1, at::cuda::getCurrentCUDAStream());
  AT_DISPATCH_INDEX_TYPES(
      lengths.scalar_type(), "permute_2D_lengths_kernel", [&] {
        FBGEMM_LAUNCH_KERNEL(
            (permute_2D_lengths_kernel<index_t>),
            blocks_1,
            threads_1,
            0,
            at::cuda::getCurrentCUDAStream(),
            T,
            B,
            lengths_contig.data_ptr<index_t>(),
            permute_contig.data_ptr<int32_t>(),
            lengths_contig.numel(),
            indices_contig.numel(),
            permuted_lengths.data_ptr<index_t>());
      });

  if (is_debug_permute_enabled()) {
    debug_permuted_lengths_sum = debug_check_permuted_lengths(
        "permute_2D", permuted_lengths, indices_contig.numel());
  }

  // convert lengths to offsets
  const auto input_offsets = asynchronous_exclusive_cumsum_gpu(lengths_contig);
  const auto output_offsets =
      asynchronous_complete_cumsum_gpu(permuted_lengths.flatten());

  if (is_debug_permute_enabled()) {
    debug_check_output_offsets(
        "permute_2D", output_offsets, debug_permuted_lengths_sum);
  }

  // The hint only sizes permuted_indices; the kernels address writes via
  // output_offsets, so a hint that disagrees causes out-of-bounds writes.
  int64_t permuted_indices_size = 0;
  if (permuted_lengths_sum.has_value()) {
    permuted_indices_size = permuted_lengths_sum.value();
    if (is_debug_permute_enabled()) {
      const int64_t true_size = output_offsets[-1].item<int64_t>();
      TORCH_CHECK(
          permuted_indices_size == true_size,
          "permute_2D_sparse_data: permuted_lengths_sum hint (",
          permuted_indices_size,
          ") != actual sum of permuted lengths (",
          true_size,
          "). The preallocated permuted_indices buffer is undersized and the "
          "permute kernel would write out of bounds. This usually means the "
          "caller's cached length metadata is stale relative to the GPU lengths "
          "tensor.");
    }
  } else {
    permuted_indices_size = output_offsets[-1].item<int64_t>();
  }

  constexpr int32_t BT_blocks = 32;
  dim3 threads_2(32, BT_blocks);
  // HIP enforces a hard limit of 2^32 total threads per launch (unlike CUDA,
  // which silently wraps). Both permute_2D_data_kernel and
  // permute_2D_data_kernel_vec grid-stride over b_t, so capping is
  // correctness-preserving.
  // See: https://github.com/ROCm/hip/issues/2253
  const auto blocks_2 = utils::cuda::cap_grid_dim_x(
      cuda_calc_xblock_count(B * T, BT_blocks),
      BT_blocks * 32,
      at::cuda::getCurrentCUDAStream());
  // Short rows leave most of a warp idle in the vec kernel, so route them to
  // the flat kernel instead. The threshold is where the two measured equal on
  // GB300; above it the vec kernel's longer per-row runs win. Weighted permutes
  // keep the vec path: the flat kernel moves one stream only.
  constexpr int32_t kFlatElemsPerThread = 4;
  constexpr int32_t kFlatSmemRows = 1024;
  constexpr int32_t kFlatThreads = 256;
  constexpr int64_t kFlatMaxAvgSegment = 24;
  const int64_t avg_segment_length =
      (B * T > 0) ? (permuted_indices_size / (B * T)) : 0;
  // FBGEMM_FLAT_PERMUTE_2D forces the choice either way; unset keeps the
  // heuristic. The weights guard is not overridable because the flat kernel
  // moves a single stream.
  // The flat path dispatches over index types only, so a float index tensor
  // has to keep the original kernel even when the env var forces flat on.
  const auto integral_indices =
      indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong;
  const bool use_flat_kernel = !weights.has_value() && integral_indices &&
      permuted_indices_size > 0 &&
      is_flat_permute_2d_enabled(avg_segment_length <= kFlatMaxAvgSegment);
  permuted_indices = permuted_indices_out.has_value()
      ? permuted_indices_out.value()
      : at::empty(permuted_indices_size, indices.options());

  if (use_flat_kernel) {
    const int64_t elems_per_block =
        static_cast<int64_t>(kFlatThreads) * kFlatElemsPerThread;
    const int64_t num_blocks =
        (permuted_indices_size + elems_per_block - 1) / elems_per_block;
#ifdef USE_ROCM
    static const int64_t max_blocks_per_launch = [] {
      constexpr int64_t limit =
          utils::cuda::kMaxThreadsPerLaunch / kFlatThreads;
      const char* const value =
          std::getenv("FBGEMM_TEST_FLAT_PERMUTE_2D_MAX_BLOCKS");
      if (value == nullptr) {
        return limit;
      }
      char* end = nullptr;
      const int64_t cap = std::strtoll(value, &end, 10);
      TORCH_CHECK(
          end != value && *end == '\0' && cap > 0 && cap <= limit,
          "FBGEMM_TEST_FLAT_PERMUTE_2D_MAX_BLOCKS must be in [1, ",
          limit,
          "]");
      return cap;
    }();
#else
    const int64_t max_blocks_per_launch = num_blocks;
#endif
    dispatch_index_types(
        output_offsets.scalar_type(),
        "permute_2D_block_first_row",
        [&]<typename offsets_t>() {
          dispatch_index_types(
              indices.scalar_type(),
              "permute_2D_data_kernel_flat",
              [&]<typename indices_t>() {
                for (int64_t virtual_block_offset = 0;
                     virtual_block_offset < num_blocks;
                     virtual_block_offset += max_blocks_per_launch) {
                  const auto launch_blocks = std::min<int64_t>(
                      max_blocks_per_launch, num_blocks - virtual_block_offset);
                  FBGEMM_LAUNCH_KERNEL(
                      (permute_2D_data_kernel_flat<
                          kFlatElemsPerThread,
                          kFlatSmemRows,
                          offsets_t,
                          indices_t>),
                      launch_blocks,
                      kFlatThreads,
                      0,
                      at::cuda::getCurrentCUDAStream(),
                      permuted_indices_size,
                      T,
                      B,
                      virtual_block_offset,
                      indices_contig.data_ptr<indices_t>(),
                      permute_contig.data_ptr<int32_t>(),
                      input_offsets.data_ptr<offsets_t>(),
                      output_offsets.data_ptr<offsets_t>(),
                      permuted_indices.data_ptr<indices_t>());
                }
              });
        });

    return {permuted_lengths, permuted_indices, permuted_weights};
  }

  dispatch_index_types(
      input_offsets.scalar_type(),
      "permute_2D_data_kernel_1",
      [&]<typename offsets_t>() {
        dispatch_all_types(
            indices.scalar_type(),
            "permute_2D_data_kernel_2",
            [&]<typename indices_t>() {
              if (weights.has_value()) {
                const Tensor weights_value = weights.value();
                const auto weights_value_contig = weights_value.contiguous();
                int32_t weights_columns = 1;
                if (weights_value.dense_dim() > 1) {
                  TORCH_CHECK(
                      weights_value.size(1) >= 0 &&
                          weights_value.size(1) <=
                              std::numeric_limits<int32_t>::max(),
                      "weights_columns must be >= 0 and within int32. "
                      "weights.size(1) = ",
                      weights_value.size(1));
                  weights_columns = weights_value.size(1);
                  permuted_weights = permuted_weights_out.has_value()
                      ? permuted_weights_out.value()
                      : at::empty(
                            {permuted_indices_size, weights_columns},
                            weights_value.options());
                } else {
                  permuted_weights = permuted_weights_out.has_value()
                      ? permuted_weights_out.value()
                      : at::empty(
                            permuted_indices_size, weights_value.options());
                }
                dispatch_all_types_and_double(
                    weights_value.scalar_type(),
                    "permute_2D_data_kernel_3",
                    [&]<typename weights_t>() {
                      if (weights_columns == 1) {
                        FBGEMM_LAUNCH_KERNEL(
                            (permute_2D_data_kernel_vec<
                                true,
                                offsets_t,
                                indices_t,
                                weights_t>),
                            blocks_2,
                            threads_2,
                            0,
                            at::cuda::getCurrentCUDAStream(),
                            permuted_indices_size,
                            T,
                            B,
                            indices_contig.data_ptr<indices_t>(),
                            weights_value_contig.data_ptr<weights_t>(),
                            permute_contig.data_ptr<int32_t>(),
                            input_offsets.data_ptr<offsets_t>(),
                            output_offsets.data_ptr<offsets_t>(),
                            permuted_indices.data_ptr<indices_t>(),
                            permuted_weights->data_ptr<weights_t>());
                      } else {
                        FBGEMM_LAUNCH_KERNEL(
                            (permute_2D_data_kernel<
                                true,
                                offsets_t,
                                indices_t,
                                weights_t>),
                            blocks_2,
                            threads_2,
                            0,
                            at::cuda::getCurrentCUDAStream(),
                            permuted_indices_size,
                            T,
                            B,
                            indices_contig.data_ptr<indices_t>(),
                            weights_value_contig.data_ptr<weights_t>(),
                            weights_columns,
                            permute_contig.data_ptr<int32_t>(),
                            input_offsets.data_ptr<offsets_t>(),
                            output_offsets.data_ptr<offsets_t>(),
                            permuted_indices.data_ptr<indices_t>(),
                            permuted_weights->data_ptr<weights_t>());
                      }
                    }); // for each weights_t
              } else {
                FBGEMM_LAUNCH_KERNEL(
                    (permute_2D_data_kernel_vec<
                        false,
                        offsets_t,
                        indices_t,
                        std::nullptr_t>),
                    blocks_2,
                    threads_2,
                    0,
                    at::cuda::getCurrentCUDAStream(),
                    permuted_indices_size,
                    T,
                    B,
                    indices_contig.data_ptr<indices_t>(),
                    nullptr,
                    permute_contig.data_ptr<int32_t>(),
                    input_offsets.data_ptr<offsets_t>(),
                    output_offsets.data_ptr<offsets_t>(),
                    permuted_indices.data_ptr<indices_t>(),
                    nullptr);
              }
            }); // for each indices_t
      }); // for each offsets_t

  return {permuted_lengths, permuted_indices, permuted_weights};
}

// Functional (allocating) entry point. Delegates to the shared implementation
// with no pre-allocated output buffers.
DLL_PUBLIC std::tuple<Tensor, Tensor, std::optional<Tensor>>
permute_2D_sparse_data_cuda(
    const Tensor& permute,
    const Tensor& lengths,
    const Tensor& indices,
    const std::optional<Tensor>& weights,
    const std::optional<int64_t>& permuted_lengths_sum) {
  return permute_2D_sparse_preallocated_out_cuda(
      permute,
      lengths,
      indices,
      weights,
      permuted_lengths_sum,
      std::nullopt,
      std::nullopt,
      std::nullopt);
}

// Kernel for permuting the indices and weights. Used for permutation of
// sparse features
template <bool has_weight, typename index_t, typename scalar_t>
__global__ __launch_bounds__(kMaxThreads) void permute_indices_weights_kernel(
    int32_t T,
    int32_t B,
    const index_t* __restrict__ indices,
    const scalar_t* __restrict__ weights,
    const int32_t* __restrict__ permute,
    const index_t* __restrict__ input_offsets,
    const index_t* __restrict__ output_offsets,
    index_t* __restrict__ permuted_indices,
    scalar_t* __restrict__ permuted_weights) {
  auto b_t_start = blockIdx.x * blockDim.y + threadIdx.y;
  const auto stride = gridDim.x * blockDim.y;
  for (int b_t = b_t_start; b_t < B * T; b_t += stride) {
    int32_t b = b_t % B;
    int32_t t = b_t / B;
    index_t output_start = output_offsets[b_t];
    index_t segment_length = output_offsets[b_t + 1] - output_offsets[b_t];
    index_t input_start = input_offsets[permute[t] * B + b];
    for (int64_t i = threadIdx.x; i < segment_length; i += blockDim.x) {
      permuted_indices[output_start + i] = indices[input_start + i];
      if (has_weight) {
        permuted_weights[output_start + i] = weights[input_start + i];
      }
    }
  }
}

DLL_PUBLIC std::tuple<Tensor, Tensor, std::optional<Tensor>>
permute_sparse_features_cuda(
    const Tensor& permute,
    const Tensor& lengths,
    const Tensor& indices,
    const std::optional<Tensor>& weights) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(permute, lengths, indices, weights);

  CUDA_DEVICE_GUARD(indices);

  // the following implementation requires lengths and indices has the same
  // dtype if usecase comes up that requires different dtype (e.g. int32 for
  // lengths and int64 for indices, this will give a better error msg for
  // debugging
  TENSORS_HAVE_SAME_TYPE(lengths, indices);

  TORCH_CHECK(
      lengths.dim() == 2,
      "The dimension of lengths tensor should be equal to 2 to correctly infer number of features and batch size.")

  const auto permute_contig = permute.contiguous();
  const auto lengths_contig = lengths.contiguous();
  const auto indices_contig = indices.contiguous();
  // the features to permute over can be less or more with or without
  // repetitions
  const auto num_output_features = permute.numel();
  const auto num_features = lengths.size(0);
  const auto B = lengths.size(1);

  // num_output_features and B are each narrowed to int32_t at the kernel
  // boundary, and permute_indices_weights_kernel grid-strides over
  // b_t < B * num_output_features (also int32_t). Unlike
  // permute_2D_sparse_preallocated_out_cuda there is no early return for a zero
  // dimension here, so guard each value in addition to the product: the product
  // check alone would miss a degenerate case such as num_output_features == 0
  // with B > INT32_MAX, where B still truncates.
  TORCH_CHECK(
      B <= std::numeric_limits<int32_t>::max() &&
          num_output_features <= std::numeric_limits<int32_t>::max() &&
          B * num_output_features <= std::numeric_limits<int32_t>::max(),
      "B, num_output_features, and their product must be within int32. B = ",
      B,
      ", num_output_features = ",
      num_output_features);

  Tensor permuted_lengths;
  Tensor permuted_indices;
  std::optional<Tensor> permuted_weights;

  permuted_lengths = at::empty({num_output_features, B}, lengths.options());

  constexpr int32_t threads_1 = 256;
  // HIP enforces a hard limit of 2^32 total threads per launch (unlike CUDA,
  // which silently wraps). permute_2D_lengths_kernel uses CUDA_KERNEL_LOOP,
  // which already grid-strides, so capping is correctness-preserving.
  // See: https://github.com/ROCm/hip/issues/2253
  const auto blocks_1 = utils::cuda::cap_grid_dim_x_from_workload(
      B * num_output_features, threads_1, at::cuda::getCurrentCUDAStream());
  AT_DISPATCH_INDEX_TYPES(
      lengths.scalar_type(), "permute_2D_lengths_kernel", [&] {
        FBGEMM_LAUNCH_KERNEL(
            (permute_2D_lengths_kernel<index_t>),
            blocks_1,
            threads_1,
            0,
            at::cuda::getCurrentCUDAStream(),
            num_output_features,
            B,
            lengths_contig.data_ptr<index_t>(),
            permute.data_ptr<int32_t>(),
            lengths_contig.numel(),
            indices_contig.numel(),
            permuted_lengths.data_ptr<index_t>());
      });

  // convert lengths to offsets
  const auto input_offsets =
      fbgemm_gpu::asynchronous_exclusive_cumsum_gpu(lengths_contig);
  const auto output_offsets =
      fbgemm_gpu::asynchronous_complete_cumsum_gpu(permuted_lengths.flatten());
  int64_t permuted_lengths_sum = indices.numel();

  /* TODO: Remove the condition protecting the slow path because even when the
   * condition below is true permuted_lengths.sum() could still be needed. For
   * instance if there are three features with indices `[0, 1, 2]`, `permute`
   * can be `[0, 1, 1]` for which permuted lengths sum would be needed to
   * create permuted_{indices, weights} and `permuted_lengths_sum =
   * indices.numel() or weights.numdel() would be incorrect.
   */
  if (num_features != num_output_features) {
    permuted_lengths_sum = output_offsets[-1].item<int64_t>();
  }

  constexpr int32_t BT_blocks = 32;
  dim3 threads_2(32, BT_blocks);
  // HIP enforces a hard limit of 2^32 total threads per launch (unlike CUDA,
  // which silently wraps). permute_indices_weights_kernel grid-strides over
  // b_t, so capping is correctness-preserving.
  // See: https://github.com/ROCm/hip/issues/2253
  const auto blocks_2 = utils::cuda::cap_grid_dim_x(
      cuda_calc_xblock_count(B * num_output_features, BT_blocks),
      BT_blocks * 32,
      at::cuda::getCurrentCUDAStream());
  permuted_indices = at::empty(permuted_lengths_sum, indices.options());
  if (weights.has_value()) {
    const Tensor weights_value = weights.value();
    const auto weights_value_contig = weights_value.contiguous();
    permuted_weights = at::empty(permuted_lengths_sum, weights_value.options());
    AT_DISPATCH_INDEX_TYPES(
        input_offsets.scalar_type(), "permute_indices_weights_kernel_1", [&] {
          FBGEMM_DISPATCH_FLOATING_TYPES_AND(
              at::ScalarType::Int,
              weights_value.scalar_type(),
              "permute_indices_weights_kernel_2",
              [&] {
                FBGEMM_LAUNCH_KERNEL(
                    (permute_indices_weights_kernel<true, index_t, scalar_t>),
                    blocks_2,
                    threads_2,
                    0,
                    at::cuda::getCurrentCUDAStream(),
                    num_output_features,
                    B,
                    indices_contig.data_ptr<index_t>(),
                    weights_value_contig.data_ptr<scalar_t>(),
                    permute_contig.data_ptr<int32_t>(),
                    input_offsets.data_ptr<index_t>(),
                    output_offsets.data_ptr<index_t>(),
                    permuted_indices.data_ptr<index_t>(),
                    permuted_weights->data_ptr<scalar_t>());
              });
        });
  } else {
    AT_DISPATCH_INDEX_TYPES(
        indices.scalar_type(), "permute_indices_kernel", [&] {
          FBGEMM_LAUNCH_KERNEL(
              (permute_indices_weights_kernel<false, index_t, std::nullptr_t>),
              blocks_2,
              threads_2,
              0,
              at::cuda::getCurrentCUDAStream(),
              num_output_features,
              B,
              indices_contig.data_ptr<index_t>(),
              nullptr,
              permute_contig.data_ptr<int32_t>(),
              input_offsets.data_ptr<index_t>(),
              output_offsets.data_ptr<index_t>(),
              permuted_indices.data_ptr<index_t>(),
              nullptr);
        });
  }
  return {permuted_lengths, permuted_indices, permuted_weights};
}

DLL_PUBLIC std::tuple<Tensor, Tensor, std::optional<Tensor>>
permute_2D_sparse_data_input1D_cuda(
    const Tensor& permute,
    const Tensor& lengths,
    const Tensor& indices,
    const int64_t& stride,
    const std::optional<Tensor>& weights,
    const std::optional<int64_t>& permuted_lengths_sum) {
  auto [permuted_lengths, permuted_indices, permuted_weights] =
      permute_2D_sparse_data_cuda(
          permute,
          lengths.view({-1, stride}),
          indices,
          weights,
          permuted_lengths_sum);
  return {permuted_lengths.view(-1), permuted_indices, permuted_weights};
}

} // namespace fbgemm_gpu

FBGEMM_OP_DISPATCH(
    CUDA,
    "permute_sparse_data",
    fbgemm_gpu::permute_2D_sparse_data_cuda);
FBGEMM_OP_DISPATCH(
    CUDA,
    "permute_2D_sparse_data",
    fbgemm_gpu::permute_2D_sparse_data_cuda);
FBGEMM_OP_DISPATCH(
    CUDA,
    "permute_2D_sparse_preallocated_out",
    fbgemm_gpu::permute_2D_sparse_preallocated_out_cuda);
FBGEMM_OP_DISPATCH(
    CUDA,
    "permute_2D_sparse_data_input1D",
    fbgemm_gpu::permute_2D_sparse_data_input1D_cuda);
FBGEMM_OP_DISPATCH(
    CUDA,
    "permute_sparse_features",
    fbgemm_gpu::permute_sparse_features_cuda);
