/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "fbgemm_gpu/embedding_forward_template_helpers.cuh"
#include "fbgemm_gpu/utils/cuda_utilities.cuh"
#include "fbgemm_gpu/utils/embedding_nobag_l_split.h"
#include "fbgemm_gpu/utils/kernel_launcher.cuh"
#include "fbgemm_gpu/utils/tensor_accessor_builder.h"

using namespace fbgemm_gpu;
using Tensor = at::Tensor;

namespace nbit {

// The INT4 sequence gather copies one stored row per warp -- a 512-dim row is
// 260 bytes, so 32 lanes cover it in two passes -- and runs this many warps per
// block so that a (t, b) pair with several indices makes progress on all of
// them at once.
constexpr int32_t kInt4GatherWarpsPerBlock = 8;

template <typename index_t, typename hash_t>
__global__
__launch_bounds__(kMaxThreads) void int_nbit_split_embedding_codegen_forward_pruned_hashmap_lookup_kernel(
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        indices,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        offsets,
    const pta::PackedTensorAccessor64<hash_t, 2, at::RestrictPtrTraits>
        hash_table,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits>
        hash_table_offsets,
    const int32_t B,
    const int32_t T,
    pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        dense_indices) {
  // uint32_t capacity = hash_table.size(0);
#ifdef USE_ROCM
  for (int64_t b_t =
           static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
       b_t < static_cast<int64_t>(B) * T;
       b_t += static_cast<int64_t>(blockDim.y) * gridDim.x) {
#else
  const int64_t b_t =
      static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  if (b_t >= static_cast<int64_t>(B) * T) {
    return;
  }
#endif
    const int32_t t = static_cast<int32_t>(b_t / B);
    const int32_t b = static_cast<int32_t>(b_t % B);
    const auto indices_start = offsets[t * B + b];
    const auto indices_end = offsets[t * B + b + 1];
    const auto L = indices_end - indices_start;

    const auto table_start = hash_table_offsets[t];
    const auto table_end = hash_table_offsets[t + 1];
    const auto capacity = table_end - table_start;

    if (capacity == 0) {
      // No pruning applied on the indices associated with this table.
      for (int64_t l = threadIdx.x; l < L; l += blockDim.x) {
        dense_indices[indices_start + l] = indices[indices_start + l];
      }
#ifdef USE_ROCM
      continue;
#else
    return;
#endif
    }

    using uidx_t = std::
        conditional_t<std::is_same_v<index_t, int64_t>, uint64_t, uint32_t>;

    // Use nv type of size (hash_t x 2)
    using nv_hash_t =
        std::conditional_t<std::is_same_v<hash_t, int64_t>, longlong2, int2>;

    const int32_t subwarp_id = static_cast<int32_t>(threadIdx.x / 4);
    const uint32_t subwarp_tid = threadIdx.x % 4;
#ifdef USE_ROCM
    // HIP __any_sync / __ballot_sync statically require a 64-bit mask type.
    const uint64_t subwarp_mask = static_cast<uint64_t>(0xF)
        << (4 * subwarp_id);
#else
  const uint32_t subwarp_mask = static_cast<uint32_t>(0xF) << (4 * subwarp_id);
#endif

    for (int64_t l_start = 0; l_start + subwarp_id < L;
         l_start += kWarpSize / 4) {
      const index_t idx = indices[indices_start + l_start + subwarp_id];
      auto slot_start =
          pruned_hash_function(static_cast<uidx_t>(idx)) % capacity;

      while (true) {
        const auto slot = (slot_start + subwarp_tid) % capacity;

        const nv_hash_t val = *reinterpret_cast<const nv_hash_t*>(
            &hash_table[table_start + static_cast<int64_t>(slot)][0]);
        const auto slot_sparse_idx = val.x;
        const auto slot_dense_idx = val.y;

        bool found = false;
        bool empty = false;
        if (slot_sparse_idx == -1) {
          empty = true;
        } else if (slot_sparse_idx == idx) {
          found = true;
          dense_indices[indices_start + l_start + subwarp_id] = slot_dense_idx;
        }

        if (__any_sync(subwarp_mask, found)) {
          break;
        } else if (__any_sync(subwarp_mask, empty)) {
          dense_indices[indices_start + l_start + subwarp_id] = -1;
          break;
        }
        slot_start += 4;
      }
    }
#ifdef USE_ROCM
  } // for b_t (grid-stride loop, ROCm only)
#endif
}

template <typename index_t, typename remap_t>
__global__
__launch_bounds__(kMaxThreads) void int_nbit_split_embedding_codegen_forward_pruned_array_lookup_kernel(
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        indices,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        offsets,
    const pta::PackedTensorAccessor64<remap_t, 1, at::RestrictPtrTraits>
        index_remappings,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits>
        index_remappings_offsets,
    const int32_t B,
    const int32_t T,
    pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        dense_indices) {
#ifdef USE_ROCM
  for (int64_t b_t =
           static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
       b_t < static_cast<int64_t>(B) * T;
       b_t += static_cast<int64_t>(blockDim.y) * gridDim.x) {
#else
  const int64_t b_t =
      static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  if (b_t >= static_cast<int64_t>(B) * T) {
    return;
  }
#endif
    const int32_t t = static_cast<int32_t>(b_t / B);
    const int32_t b = static_cast<int32_t>(b_t % B);
    const auto indices_start = offsets[t * B + b];
    const auto indices_end = offsets[t * B + b + 1];
    const auto L = indices_end - indices_start;

    const auto index_remappings_start = index_remappings_offsets[t];
    const auto index_remappings_end = index_remappings_offsets[t + 1];
    const auto capacity = index_remappings_end - index_remappings_start;

    if (capacity > 0) {
      for (int64_t l = threadIdx.x; l < L; l += blockDim.x) {
        const overflow_safe_int_t idx = indices[indices_start + l];
        dense_indices[indices_start + l] = static_cast<index_t>(
            index_remappings[index_remappings_start + idx]);
      }
    } else {
      for (int64_t l = threadIdx.x; l < L; l += blockDim.x) {
        dense_indices[indices_start + l] = indices[indices_start + l];
      }
    }
#ifdef USE_ROCM
  } // for b_t (grid-stride loop, ROCm only)
#endif
}

// INT4 weights -> INT4 output, sequence (nobag) TBE. One block per (t, b), one
// warp per index, lanes split the row. See the declaration in
// embedding_forward_template_helpers.cuh for why this is a copy and not a
// lookup.
template <typename index_t>
__global__
__launch_bounds__(kWarpSize* kInt4GatherWarpsPerBlock) void int4_sequence_output_gather_kernel(
    const pta::PackedTensorAccessor64<uint8_t, 1, at::RestrictPtrTraits>
        dev_weights,
    const pta::PackedTensorAccessor64<uint8_t, 1, at::RestrictPtrTraits>
        uvm_weights,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        weights_placements,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits>
        weights_offsets,
    const pta::PackedTensorAccessor32<uint8_t, 1, at::RestrictPtrTraits>
        weights_tys,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        indices,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits>
        offsets,
    const pta::PackedTensorAccessor64<uint8_t, 2, at::RestrictPtrTraits>
        lxu_cache_weights,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        lxu_cache_locations,
    const int32_t B,
    const int32_t T,
    const int32_t D,
    // Stride of a stored row: includes the row_alignment padding.
    const int32_t input_row_bytes,
    // Bytes actually handed to the caller: scale, bias and the nibbles, with
    // the padding dropped.
    const int32_t output_row_bytes,
    const bool allow_split_qparams,
    pta::PackedTensorAccessor64<uint8_t, 2, at::RestrictPtrTraits> output) {
  const bool has_cache = lxu_cache_weights.size(0) > 0;
  // Stored rows start at a multiple of row_alignment and output rows at a
  // multiple of output_row_bytes, so word copies are only safe when that is
  // itself a multiple of 4. D is a multiple of 2 for INT4 but not necessarily
  // of 8, so this really can be false: D = 130 gives a 69-byte row.
  const bool word_copy = (output_row_bytes % sizeof(uint32_t)) == 0;
  const auto num_words = static_cast<uint32_t>(output_row_bytes) /
      static_cast<uint32_t>(sizeof(uint32_t));
  const auto row_bytes = static_cast<uint32_t>(output_row_bytes);

  for (auto b_t = blockIdx.x; b_t < static_cast<uint32_t>(B) * T;
       b_t += gridDim.x) {
    const int32_t t = b_t / B;
    const auto indices_start = static_cast<int64_t>(offsets[b_t]);
    const auto indices_end = static_cast<int64_t>(offsets[b_t + 1]);

    const auto placement = static_cast<PlacementType>(weights_placements[t]);
    const int64_t weight_offset = weights_offsets[t];
    const bool use_split_qp = allow_split_qparams &&
        placement == PlacementType::DEVICE &&
        is_split_qparams_eligible(D, static_cast<SparseType>(weights_tys[t]));
    const auto* split_qp_hdr = use_split_qp
        ? get_valid_split_qparams_header(
              dev_weights.data(), weight_offset, dev_weights.size(0), D)
        : nullptr;

    // FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS: block (x, y) handles slice y of the
    // sequence. The slices partition [indices_start, indices_end) and every row
    // has a single writer, so no synchronisation is needed.
    int64_t l_begin = indices_start;
    int64_t l_end = indices_end;
    if (gridDim.y > 1) {
      const int64_t l_per_slice =
          (indices_end - indices_start + gridDim.y - 1) / gridDim.y;
      l_begin = indices_start + static_cast<int64_t>(blockIdx.y) * l_per_slice;
      l_end = min(indices_end, l_begin + l_per_slice);
    }

    for (int64_t l = l_begin + threadIdx.y; l < l_end; l += blockDim.y) {
      const auto idx = static_cast<int64_t>(indices[l]);
      const int32_t cache_idx =
          (has_cache && placement == PlacementType::MANAGED_CACHING)
          ? lxu_cache_locations[l]
          : kCacheLocationMissing;

      uint8_t* __restrict__ const dst = &output[l][0];
      // Invalid split tables and pruned indices both produce a zero row.
      if (idx < 0 ||
          (use_split_qp &&
           (split_qp_hdr == nullptr || idx >= split_qp_hdr->num_rows))) {
        if (word_copy) {
          for (auto w = threadIdx.x; w < num_words; w += blockDim.x) {
            reinterpret_cast<uint32_t*>(dst)[w] = 0;
          }
        } else {
          for (auto r = threadIdx.x; r < row_bytes; r += blockDim.x) {
            dst[r] = 0;
          }
        }
        continue;
      }
      const uint8_t* __restrict__ const weights =
          (placement == PlacementType::DEVICE) ? &dev_weights[weight_offset]
                                               : &uvm_weights[weight_offset];
      if (split_qp_hdr != nullptr) {
        const uint8_t* payload_src = weights +
            split_qp_hdr->payload_rel_offset +
            idx * static_cast<int64_t>(split_qp_hdr->payload_bytes);
        const uint8_t* qp_src =
            weights + split_qp_hdr->qparams_rel_offset + idx * 4;
        if (threadIdx.x == 0) {
          *reinterpret_cast<uint32_t*>(dst) =
              *reinterpret_cast<const uint32_t*>(qp_src);
        }
        const auto payload_words =
            static_cast<uint32_t>(split_qp_hdr->payload_bytes) /
            static_cast<uint32_t>(sizeof(uint32_t));
        for (auto w = threadIdx.x; w < payload_words; w += blockDim.x) {
          reinterpret_cast<uint32_t*>(dst + 4)[w] =
              reinterpret_cast<const uint32_t*>(payload_src)[w];
        }
        continue;
      }

      const uint8_t* __restrict__ const src =
          (cache_idx != kCacheLocationMissing)
          ? &lxu_cache_weights[static_cast<int64_t>(cache_idx)][0]
          : &weights[idx * input_row_bytes];

      if (word_copy) {
        for (auto w = threadIdx.x; w < num_words; w += blockDim.x) {
          reinterpret_cast<uint32_t*>(dst)[w] =
              reinterpret_cast<const uint32_t*>(src)[w];
        }
      } else {
        for (auto r = threadIdx.x; r < row_bytes; r += blockDim.x) {
          dst[r] = src[r];
        }
      }
    }
  }
}

} // namespace nbit

using namespace nbit;

Tensor nbit::int4_sequence_output_gather_cuda(
    const Tensor& dev_weights,
    const Tensor& uvm_weights,
    const Tensor& weights_placements,
    const Tensor& weights_offsets,
    const Tensor& weights_tys,
    const int64_t D,
    const Tensor& indices,
    const Tensor& offsets,
    const int64_t row_alignment,
    const Tensor& lxu_cache_weights,
    const Tensor& lxu_cache_locations,
    Tensor& output) {
  const int32_t T = weights_offsets.numel();
  TORCH_CHECK(T > 0);
  TORCH_CHECK(
      weights_tys.numel() >= T,
      "weights_tys.numel() must be at least T! weights_tys.numel(): ",
      weights_tys.numel(),
      ", T: ",
      T);
  TORCH_CHECK(
      (offsets.size(0) - 1) % T == 0,
      "offsets.size() - 1 is not divisible by T! offsets.size: ",
      offsets.size(0),
      ", T: ",
      T);
  const int32_t B = (offsets.size(0) - 1) / T;
  TORCH_CHECK(B >= 0);
  if (B == 0 || indices.numel() == 0) {
    return output;
  }

  const auto input_row_bytes = padded_row_size_in_bytes(
      static_cast<int32_t>(D),
      SparseType::INT4,
      static_cast<int32_t>(row_alignment));
  const auto output_row_bytes =
      unpadded_row_size_in_bytes(static_cast<int32_t>(D), SparseType::INT4);
  TORCH_CHECK(
      output.numel() ==
          indices.numel() * padded_D(static_cast<int32_t>(D), SparseType::INT4),
      "INT4 output tensor is the wrong size for ",
      indices.numel(),
      " indices of dimension ",
      D);

  // The kernel writes bytes, but `output` is kQUInt4x2, which no accessor can
  // index. Alias its storage: two nibbles to the byte, so the row is
  // output_row_bytes wide.
  auto output_bytes = at::from_blob(
      output.data_ptr(),
      {indices.numel(), static_cast<int64_t>(output_row_bytes)},
      output.options().dtype(at::kByte));

  const auto warp_size = kWarpSizeHost();
  AT_DISPATCH_INDEX_TYPES(
      indices.scalar_type(), "int4_sequence_output_gather_cuda", [&] {
        FBGEMM_LAUNCH_KERNEL(
            (int4_sequence_output_gather_kernel<index_t>),
            dim3(
                utils::cuda::cap_grid_dim_x_with_yz_blocks(
                    B * T,
                    warp_size * kInt4GatherWarpsPerBlock,
                    nobag_l_split(),
                    at::cuda::getCurrentCUDAStream()),
                nobag_l_split()),
            dim3(warp_size, kInt4GatherWarpsPerBlock),
            0,
            at::cuda::getCurrentCUDAStream(),
            PTA_B(dev_weights, uint8_t, 1, 64),
            PTA_B(uvm_weights, uint8_t, 1, 64),
            PTA_B(weights_placements, int32_t, 1, 32),
            PTA_B(weights_offsets, int64_t, 1, 32),
            PTA_B(weights_tys, uint8_t, 1, 32),
            PTA_B(indices, index_t, 1, 32),
            PTA_B(offsets, index_t, 1, 32),
            PTA_B(lxu_cache_weights, uint8_t, 2, 64),
            PTA_B(lxu_cache_locations, int32_t, 1, 32),
            B,
            T,
            static_cast<int32_t>(D),
            input_row_bytes,
            output_row_bytes,
            is_split_qparams_row_alignment(row_alignment),
            PTA_B(output_bytes, uint8_t, 2, 64));
      });

  return output;
}

Tensor pruned_hashmap_lookup_cuda(
    Tensor indices,
    Tensor offsets,
    Tensor hash_table,
    Tensor hash_table_offsets) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
      indices, offsets, hash_table, hash_table_offsets);
  TENSORS_HAVE_SAME_SCALAR_TYPE(indices, offsets);

  CUDA_DEVICE_GUARD(indices);

  auto dense_indices = at::empty_like(indices);
  const int32_t T = hash_table_offsets.size(0) - 1;
  const int32_t B = (offsets.size(0) - 1) / T;
  TORCH_CHECK(B > 0);
  TORCH_CHECK(hash_table.size(0) < std::numeric_limits<int32_t>::max());
  constexpr size_t kLookupMaxThreads = 256;
  const auto warp_size = kWarpSizeHost();
  const auto warps_per_block = kLookupMaxThreads / warp_size;

  AT_DISPATCH_INDEX_TYPES(
      hash_table.scalar_type(), "pruned_hashmap_lookup_cuda_0", [&] {
        using hash_t = index_t;

        AT_DISPATCH_INDEX_TYPES(
            indices.scalar_type(), "pruned_hashmap_lookup_cuda_1", [&] {
              FBGEMM_LAUNCH_KERNEL(
                  (int_nbit_split_embedding_codegen_forward_pruned_hashmap_lookup_kernel<
                      index_t,
                      hash_t>),
                  utils::cuda::cap_grid_dim_x(
                      nbit::div_round_up(B * T + 1, warps_per_block),
                      kLookupMaxThreads,
                      at::cuda::getCurrentCUDAStream()),
                  dim3(warp_size, warps_per_block),
                  0,
                  at::cuda::getCurrentCUDAStream(),
                  PTA_B(indices, index_t, 1, 32),
                  PTA_B(offsets, index_t, 1, 32),
                  PTA_B(hash_table, hash_t, 2, 64),
                  PTA_B(hash_table_offsets, int64_t, 1, 32),
                  B,
                  T,
                  PTA_B(dense_indices, index_t, 1, 32));
            });
      });

  return dense_indices;
}

Tensor pruned_array_lookup_cuda(
    Tensor indices,
    Tensor offsets,
    Tensor index_remappings,
    Tensor index_remappings_offsets) {
  TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
      indices, offsets, index_remappings, index_remappings_offsets);
  TENSORS_HAVE_SAME_SCALAR_TYPE(indices, offsets);

  CUDA_DEVICE_GUARD(indices);

  auto dense_indices = at::empty_like(indices);
  const int32_t T = index_remappings_offsets.size(0) - 1;
  TORCH_CHECK(
      (offsets.size(0) - 1) % T == 0,
      "offsets.size() - 1 is not divisible by T! offsets.size: ",
      offsets.size(0),
      "T: ",
      T);
  const int32_t B = (offsets.size(0) - 1) / T;
  TORCH_CHECK(
      B > 0, "offsets.size(): ", offsets.size(0), ", T: ", T, ", B: ", B);
  TORCH_CHECK(index_remappings.size(0) < std::numeric_limits<int64_t>::max());
  TORCH_CHECK(indices.dim() == 1, "Tensor dim: ", indices.dim());
  TORCH_CHECK(offsets.dim() == 1, "Tensor dim: ", offsets.dim());
  TORCH_CHECK(
      index_remappings.dim() == 1, "Tensor dim: ", index_remappings.dim());
  TORCH_CHECK(
      index_remappings_offsets.dim() == 1,
      "Tensor dim: ",
      index_remappings_offsets.dim());
  TORCH_CHECK(dense_indices.dim() == 1, "Tensor dim: ", dense_indices.dim());
  constexpr size_t kLookupMaxThreads = 256;
  const auto warp_size = kWarpSizeHost();
  const auto warps_per_block = kLookupMaxThreads / warp_size;

  AT_DISPATCH_INDEX_TYPES(
      index_remappings.scalar_type(), "pruned_array_lookup_cuda_0", [&] {
        using remap_t = index_t;

        AT_DISPATCH_INDEX_TYPES(
            indices.scalar_type(), "pruned_array_lookup_cuda_1", [&] {
              FBGEMM_LAUNCH_KERNEL(
                  (int_nbit_split_embedding_codegen_forward_pruned_array_lookup_kernel<
                      index_t,
                      remap_t>),
                  utils::cuda::cap_grid_dim_x(
                      nbit::div_round_up(offsets.size(0), warps_per_block),
                      kLookupMaxThreads,
                      at::cuda::getCurrentCUDAStream()),
                  dim3(warp_size, warps_per_block),
                  0,
                  at::cuda::getCurrentCUDAStream(),
                  PTA_B(indices, index_t, 1, 32),
                  PTA_B(offsets, index_t, 1, 32),
                  PTA_B(index_remappings, remap_t, 1, 64),
                  PTA_B(index_remappings_offsets, int64_t, 1, 32),
                  B,
                  T,
                  PTA_B(dense_indices, index_t, 1, 32));
            });
      });

  return dense_indices;
}
