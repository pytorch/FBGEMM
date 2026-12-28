/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <ATen/ATen.h>
#include <ATen/AccumulateType.h>
#include <ATen/TensorUtils.h>
#include <ATen/core/TensorAccessor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/Atomic.cuh>

// clang-format off
#include "fbgemm_gpu/utils/cub_namespace_prefix.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include "fbgemm_gpu/utils/cub_namespace_postfix.cuh"
// clang-format on

#include <cuda.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <limits>
#include <mutex>

#include "fbgemm_gpu/embedding_common.h"
#include "fbgemm_gpu/utils/chunked_weights.cuh"
#include "fbgemm_gpu/utils/dispatch_macros.h"
#include "fbgemm_gpu/utils/find_qparams.cuh"
#include "fbgemm_gpu/utils/fixed_divisor.cuh"
#include "fbgemm_gpu/utils/tensor_accessor_builder.h"
#include "fbgemm_gpu/utils/tensor_utils.h"
#include "fbgemm_gpu/utils/vec4.cuh"
#include "fbgemm_gpu/utils/vec4acc.cuh"
#include "fbgemm_gpu/utils/vecn.cuh"
#include "fbgemm_gpu/utils/weight_row.cuh"

#define SHFL_SYNC(val, srcLane) \
  shfl_sync(val, srcLane, kThreadGroupSize, shfl_sync_mask)

constexpr int32_t kCacheLocationMissing = -1;
constexpr size_t kForwardMaxThreads = 512;

namespace fbgemm_gpu {

enum cache_conflict_miss_rate {
  // Cache conflict misses will sometimes occur
  mixed = 0,
  // Cache conflict misses will always occur, i.e. every weight row to be
  // accessed is NOT in the cache
  all = 1,
  // Cache conflict misses will never occur, i.e. every weight row to be
  // accessed IS in the cache
  zero = 2,
};

} // namespace fbgemm_gpu

namespace nbit {
// "Effective" number of elements in the row when we include the row-wise
// quantization parameters.
__host__ __device__ inline int32_t padded_D(
    const int32_t dim,
    const fbgemm_gpu::SparseType weight_ty) {
  switch (weight_ty) {
    case fbgemm_gpu::SparseType::FP32:
      return dim;
    case fbgemm_gpu::SparseType::FP16:
      return dim;
    case fbgemm_gpu::SparseType::FP8:
      return dim;
    case fbgemm_gpu::SparseType::INT8:
      return dim + 4;
    case fbgemm_gpu::SparseType::INT4:
      return dim + 8;
    case fbgemm_gpu::SparseType::INT2:
      return dim + 16;
    default:
      return 0;
  }
}

__device__ inline uint32_t pruned_hash_function(uint32_t h) {
  // MurmorHash3 32-bit mixing function.
  // https://github.com/aappleby/smhasher/blob/master/src/MurmurHash3.cpp
  h ^= h >> 16;
  h *= 0x85ebca6b;
  h ^= h >> 13;
  h *= 0xc2b2ae35;
  h ^= h >> 16;
  return h;
}

__device__ inline uint64_t pruned_hash_function(uint64_t k) {
  // MurmorHash3 64-bit mixing function.
  // https://github.com/aappleby/smhasher/blob/master/src/MurmurHash3.cpp
  k ^= k >> 33;
  k *= (0xff51afd7ed558ccd);
  k ^= k >> 33;
  k *= (0xc4ceb9fe1a85ec53);
  k ^= k >> 33;
  return k;
}

// Sequence (nobag) inference TBE with INT4 weights *and* INT4 output.
//
// This case never dequantises: the stored row already is the payload the
// caller wants, so the forward is a gather of whole quantised rows. The CPU
// kernel does exactly that -- see the `no_bag` branch of
// EmbeddingSpMDMNBit_ref in fbgemm's RefImplementations.cc, which memcpy's
// input_stride bytes per index and is gated on input_bit_rate == 4 &&
// output_bit_rate == 4. `output` is a [total_L, D + 8] kQUInt4x2 tensor, whose
// rows are unpadded_row_size_in_bytes(D, INT4) = D / 2 + 4 bytes: the fp16
// scale and bias, then the packed nibbles. Note that this is narrower than the
// *stored* row, which is padded out to `row_alignment`.
//
// Kept out of the big split_nbit kernel template on purpose. There is no
// accumulation, no VecNT and no requantisation here, and output_t would be
// uint8_t for both INT8 and INT4 outputs, so folding it in would mean a new
// template parameter on every weight type for the sake of a memcpy.
at::Tensor int4_sequence_output_gather_cuda(
    const at::Tensor& dev_weights,
    const at::Tensor& uvm_weights,
    const at::Tensor& weights_placements,
    const at::Tensor& weights_offsets,
    const at::Tensor& weights_tys,
    int64_t D,
    const at::Tensor& indices,
    const at::Tensor& offsets,
    int64_t row_alignment,
    const at::Tensor& lxu_cache_weights,
    const at::Tensor& lxu_cache_locations,
    at::Tensor& output);

// ---------------------- START cp.async helpers, copied from CUTLASS

/// CUTLASS helper to get SMEM pointer
inline __device__ unsigned cutlass_get_smem_pointer(void* ptr) {
// Use the CVTA intrinsic to convert shared memory address to plain unsigned.
#if (!defined(__clang__) && defined(__CUDA_ARCH__))
  return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
#elif defined(__CUDA_ARCH__)
  uint32_t smem_ptr;
  asm("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1; cvt.u32.u64 %0, smem_ptr; }\n"
      : "=r"(smem_ptr)
      : "l"(ptr));
  return smem_ptr;
#else
  (void)ptr;
  return 0;
#endif
}

/// CUTLASS helper to get SMEM pointer
inline __device__ unsigned cutlass_get_smem_pointer(void const* ptr) {
  return cutlass_get_smem_pointer(const_cast<void*>(ptr));
}

__device__ __forceinline__ void cp_async_fence() {
#if __CUDA_ARCH__ >= 800

  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

/// Partial specialization

/// Blocks until all but N previous cp.async.commit_group operations have
/// committed.

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800

  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#elif defined(USE_ROCM) &&                                   \
    (ROCM_VERSION_MAJOR < 7 ||                               \
     (ROCM_VERSION_MAJOR == 7 && ROCM_VERSION_MINOR < 2)) && \
    defined(__gfx950__)

  __builtin_amdgcn_s_waitcnt(0);
#elif defined(USE_ROCM) && defined(__gfx1250__)
  __builtin_amdgcn_s_wait_asynccnt(0);
#endif
}

/// Blocks until all previous cp.async.commit_group operations have committed.
template <>
__device__ __forceinline__ void cp_async_wait<0>() {
#if __CUDA_ARCH__ >= 800

  asm volatile("cp.async.wait_all;\n" ::);
#elif defined(USE_ROCM) &&                                   \
    (ROCM_VERSION_MAJOR < 7 ||                               \
     (ROCM_VERSION_MAJOR == 7 && ROCM_VERSION_MINOR < 2)) && \
    defined(__gfx950__)

  __builtin_amdgcn_s_waitcnt(0);
#elif defined(USE_ROCM) && defined(__gfx1250__)
  __builtin_amdgcn_s_wait_asynccnt(0);
#endif
}

#if defined(USE_ROCM)
template <typename T>
__device__ __forceinline__ uint32_t hip_cvta_to_shared_address(const T* ptr) {
  // Use clang's address-space-qualified cast (generic AS=0 → group/LDS AS=3)
  // so the compiler emits the proper aperture subtraction. The 32-bit LDS
  // offset is then well-defined regardless of how `SH_MEM_BASES` is
  // configured. This is the canonical Clang/HIP idiom — analogous to
  // `__cvta_generic_to_shared` on CUDA paths (see `cutlass_get_smem_pointer`
  // earlier in this file).
  //
  // This replaces a `reinterpret_cast<size_t>(ptr) & 0xFFFFFFFF` form that
  // relied on the undocumented invariant `flat_lo == lds_offset`. That
  // invariant happens to hold on current CDNA hardware but is not
  // architecturally guaranteed across firmware revisions or future
  // generations.
  __attribute__((address_space(3))) const T* lds_ptr =
      (__attribute__((address_space(3))) const T*)ptr;
  return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds_ptr));
}
#endif

/// Partial specialization
template <int SizeInBytes>
__device__ __forceinline__ void cp_async_zfill_cg(
    __shared__ void* smem_ptr,
    void const* global_ptr,
    bool pred_guard) {
#if __CUDA_ARCH__ >= 800
  static_assert(
      SizeInBytes == 16,
      "cp.async only supports CacheOperation::Global when access size is 16B.");

  unsigned smem_int_ptr = cutlass_get_smem_pointer(smem_ptr);
  int src_in_bytes = (pred_guard ? SizeInBytes : 0);
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], %2, %3;\n" ::"r"(smem_int_ptr),
      "l"(global_ptr),
      "n"(SizeInBytes),
      "r"(src_in_bytes));

// if ROCm version >= 7.2 and MI350
#elif defined(USE_ROCM) &&                                    \
    (ROCM_VERSION_MAJOR > 7 ||                                \
     (ROCM_VERSION_MAJOR == 7 && ROCM_VERSION_MINOR >= 2)) && \
    defined(__gfx950__)
  static __device__ __constant__ uint4 zero_tile = {0, 0, 0, 0};
  static_assert(
      SizeInBytes == 16,
      "cp_async_zfill_cg() function is implemented for 16B inputs only");
  // Due to LLVM bug, we can't use SizeInBytes directly
  // in __builtin_amdgcn_global_load_lds intrinsic until
  // ROCm 7.11:
  // https://github.com/llvm/llvm-project/pull/175767
  //
  // Make sure you modify this #if branch if SizeInBytes
  // support range is extended
  const void* src_ptr = (pred_guard) ? global_ptr : &zero_tile;
  __builtin_amdgcn_global_load_lds(
      const_cast<void*>(src_ptr), smem_ptr, 16, 0, 0);
// if MI350
#elif defined(USE_ROCM) && defined(__gfx950__)
  static __device__ __constant__ uint4 zero_tile = {0, 0, 0, 0};
  static_assert(
      SizeInBytes == 16,
      "cp_async_zfill_cg() function is implemented for 16B inputs only");

  uint32_t smem =
      __builtin_amdgcn_readfirstlane(hip_cvta_to_shared_address(smem_ptr));
  const void* src_ptr = (pred_guard) ? global_ptr : &zero_tile;
  asm volatile(
      "s_mov_b32 m0, %0\n"
      "global_load_lds_dwordx4 %1, off\n" ::"s"(smem),
      "v"(static_cast<const uint32_t*>(src_ptr))
      :);
// if MI450
#elif defined(USE_ROCM) && defined(__gfx1250__)
  static __device__ __constant__ uint4 zero_tile = {0, 0, 0, 0};
  static_assert(
      SizeInBytes == 16,
      "cp_async_zfill_cg() function is implemented for 16B inputs only");
  using v4i32 = int __attribute__((ext_vector_type(4)));
  const void* src_ptr = (pred_guard) ? global_ptr : &zero_tile;
  __builtin_amdgcn_global_load_async_to_lds_b128(
      (__attribute__((address_space(1))) v4i32*)(src_ptr),
      (__attribute__((address_space(3))) v4i32*)(smem_ptr),
      0,
      0);
#else
  static_assert(SizeInBytes == 16, "");
  using AccessType = uint4;
  if (pred_guard) {
    *static_cast<AccessType*>(smem_ptr) =
        *static_cast<AccessType const*>(global_ptr);
  } else {
    AccessType zeros;
    zeros.x = 0;
    zeros.y = 0;
    zeros.z = 0;
    zeros.w = 0;
    *static_cast<AccessType*>(smem_ptr) = zeros;
  }

#endif
}

/// Copy with zero fill
template <int SizeInBytes>
__device__ __forceinline__ void
cp_async_zfill(void* smem_ptr, void const* global_ptr, bool pred_guard) {
#if __CUDA_ARCH__ >= 800
  // Make sure the size is supported.
  static_assert(
      (SizeInBytes == 4 || SizeInBytes == 8 || SizeInBytes == 16),
      "Size is not supported");

  unsigned smem_int_ptr = cutlass_get_smem_pointer(smem_ptr);
  const int src_in_bytes = pred_guard ? SizeInBytes : 0;

  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], %2, %3;\n" ::"r"(smem_int_ptr),
      "l"(global_ptr),
      "n"(SizeInBytes),
      "r"(src_in_bytes));

#else
  static_assert(
      SizeInBytes == 4 || SizeInBytes == 8 || SizeInBytes == 16,
      "Size is not supported");
  if constexpr (SizeInBytes == 4) {
    *static_cast<uint32_t*>(smem_ptr) =
        pred_guard ? *static_cast<uint32_t const*>(global_ptr) : 0u;
  } else if constexpr (SizeInBytes == 8) {
    if (pred_guard) {
      *static_cast<uint2*>(smem_ptr) = *static_cast<uint2 const*>(global_ptr);
    } else {
      *static_cast<uint2*>(smem_ptr) = make_uint2(0u, 0u);
    }
  } else {
    using AccessType = uint4;
    if (pred_guard) {
      *static_cast<AccessType*>(smem_ptr) =
          *static_cast<AccessType const*>(global_ptr);
    } else {
      AccessType zeros;
      zeros.x = 0;
      zeros.y = 0;
      zeros.z = 0;
      zeros.w = 0;
      *static_cast<AccessType*>(smem_ptr) = zeros;
    }
  }

#endif
}

// ---------------------- END cp.async helpers, copied from CUTLASS
} // namespace nbit
