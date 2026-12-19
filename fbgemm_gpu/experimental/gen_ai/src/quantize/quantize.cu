// @lint-ignore-every LICENSELINT

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Aparch 2.0 License
// FP4 quantization routines in this file follow Aparch 2.0 license.
/*
 * Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <ATen/ATen.h>
#include <ATen/DeviceGuard.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/Atomic.cuh>
#include <algorithm>
#include <cstdint>

#include "fbgemm_gpu/embedding_common.h"
#include "fbgemm_gpu/utils/cuda_block_count.h"
#include "fbgemm_gpu/utils/cuda_prelude.cuh"
#include "fbgemm_gpu/utils/cuda_utilities.cuh"
#include "fbgemm_gpu/utils/device_sort.cuh"
#include "fbgemm_gpu/utils/dispatch_macros.h"
#include "fbgemm_gpu/utils/kernel_launcher.cuh"
#include "fbgemm_gpu/utils/stochastic_rounding.cuh"

#if !(defined(USE_ROCM) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)))
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#elif (defined(USE_ROCM))
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#endif

#ifndef USE_ROCM
#include <mma.h>
#endif

#include <torch/torch.h>

#if CUDART_VERSION >= 12000
#include <cuda_fp8.h>
#elif (defined(USE_ROCM) && ROCM_VERSION >= 60200)
#include <hip/hip_fp8.h>
#endif

#include <fbgemm_gpu/utils/vec_quant.cuh>

/// @defgroup FP8/INT8 quantized FC Operators
///

#include <c10/util/irange.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
namespace fbgemm_gpu {

// Each block handles a single batch and head

// Each warp handles separate D dimension.

// Load Q into registers in all warps.
// Split T across warps in a block
// Compute S[MAX_T] = for i in range(T): S[t] = sum(Q[d] * K[t, d])
// Use shared reduction to compute max and compute softmax on shared memory.

// Split T across warps in a block

// each warp compute sum(t_subset) P[t] * V[t_subset, d]
// outputs are of size float[D]

#if defined(__gfx950__) || defined(__gfx1250__) || \
    defined(__gfx1250_strict__) || (HIP_FP8_TYPE_OCP && !HIP_FP8_TYPE_FNUZ)
#define FBGEMM_GENAI_DEVICE_OCP_FP8 1
#else
#define FBGEMM_GENAI_DEVICE_OCP_FP8 0
#endif

#if (defined(USE_ROCM) && ROCM_VERSION >= 60200)
#if FBGEMM_GENAI_DEVICE_OCP_FP8
using __nv_fp8x4_e4m3 = __hip_fp8x4_e4m3;
using __nv_fp8x2_e4m3 = __hip_fp8x2_e4m3;
using __nv_fp8_e4m3 = __hip_fp8_e4m3;
using __nv_fp8_e5m2 = __hip_fp8_e5m2;
#define torch_fp8_e4m3 at::kFloat8_e4m3fn
#define torch_fp8_e5m2 at::kFloat8_e5m2
#else // HIP_FP8_TYPE_OCP
using __nv_fp8x4_e4m3 = __hip_fp8x4_e4m3_fnuz;
using __nv_fp8x2_e4m3 = __hip_fp8x2_e4m3_fnuz;
using __nv_fp8_e4m3 = __hip_fp8_e4m3_fnuz;
using __nv_fp8_e5m2 = __hip_fp8_e5m2_fnuz;
#define torch_fp8_e4m3 at::kFloat8_e4m3fnuz
#define torch_fp8_e5m2 at::kFloat8_e5m2fnuz
#endif // HIP_FP8_TYPE_OCP
#else // USE_ROCM
#define torch_fp8_e4m3 at::kFloat8_e4m3fn
#define torch_fp8_e5m2 at::kFloat8_e5m2
#endif // USE_ROCM

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12080)
#include <torch/all.h>

#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

#define CUDA_CHECK(cmd)                      \
  do {                                       \
    cudaError_t e = cmd;                     \
    if (e != cudaSuccess) {                  \
      printf(                                \
          "Failed: Cuda error %s:%d '%s'\n", \
          __FILE__,                          \
          __LINE__,                          \
          cudaGetErrorString(e));            \
      exit(EXIT_FAILURE);                    \
    }                                        \
  } while (0)

// Get type2 from type or vice versa (applied to half and bfloat16)
template <typename T>
struct TypeConverter {
  using Type = half2;
}; // keep for generality

template <>
struct TypeConverter<half2> {
  using Type = half;
};

template <>
struct TypeConverter<half> {
  using Type = half2;
};

template <>
struct TypeConverter<__nv_bfloat162> {
  using Type = __nv_bfloat16;
};

template <>
struct TypeConverter<__nv_bfloat16> {
  using Type = __nv_bfloat162;
};

#define ELTS_PER_THREAD 8

constexpr int CVT_FP4_ELTS_PER_THREAD = 8;
constexpr int CVT_FP4_SF_VEC_SIZE = 16;
#endif

struct __align__(8) i8x8 {
  int8_t vals[8];
};

namespace {

void check_same_device(
    const at::Tensor& input,
    const at::Tensor& auxiliary,
    const char* auxiliary_name) {
  TORCH_CHECK(
      auxiliary.device() == input.device(),
      auxiliary_name,
      " must be on the same device as input");
}

void check_optional_same_device(
    const at::Tensor& input,
    const std::optional<at::Tensor>& auxiliary,
    const char* auxiliary_name) {
  if (auxiliary.has_value()) {
    check_same_device(input, auxiliary.value(), auxiliary_name);
  }
}

void validate_per_tensor_quantize_i8_input(const at::Tensor& X) {
  TORCH_CHECK(X.is_cuda(), "X must be a CUDA tensor");
  TORCH_CHECK(
      X.scalar_type() == at::kBFloat16,
      "X must have dtype BFloat16, got ",
      X.scalar_type());
  TORCH_CHECK(X.dim() == 1, "X must be a 1-D tensor, got ", X.dim(), "-D");
  TORCH_CHECK(X.is_contiguous(), "X must be contiguous");
  TORCH_CHECK(
      X.numel() % 8 == 0, "X.numel() must be divisible by 8, got ", X.numel());
  TORCH_CHECK(
      reinterpret_cast<std::uintptr_t>(X.const_data_ptr()) % alignof(uint4) ==
          0,
      "X data pointer must be ",
      alignof(uint4),
      "-byte aligned");
}

at::Tensor make_per_tensor_quantize_i8_output(const at::Tensor& X) {
  auto XQ = at::empty({X.numel()}, X.options().dtype(at::kChar));
  TORCH_INTERNAL_ASSERT(
      reinterpret_cast<std::uintptr_t>(XQ.mutable_data_ptr()) %
              alignof(uint2) ==
          0,
      "XQ data pointer must be ",
      alignof(uint2),
      "-byte aligned");
  return XQ;
}

} // namespace

__global__ void per_tensor_quantize_i8_kernel(
    pta::PackedTensorAccessor64<at::BFloat16, 1, at::RestrictPtrTraits> X,
    pta::PackedTensorAccessor64<int8_t, 1, at::RestrictPtrTraits> XQ,
    at::BFloat16* scale_device,
    float inv_scale) {
  auto N = X.size(0);
  if (scale_device) {
    auto scale = *reinterpret_cast<const __nv_bfloat16*>(scale_device);
    inv_scale = 1.0 / (__bfloat162float(scale) + 1.0e-8);
  }

  const int64_t first_i = static_cast<int64_t>(threadIdx.x) * 8 +
      static_cast<int64_t>(blockIdx.x) * blockDim.x * 8;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x * 8;
  for (int64_t i = first_i; i < N; i += stride) {
    bf16x8 src;
    *reinterpret_cast<uint4*>(&src) = *reinterpret_cast<uint4*>(&X[i]);

    auto x1_0 = __bfloat162float(src.vals[0].x);
    auto x1_1 = __bfloat162float(src.vals[0].y);
    auto x1_2 = __bfloat162float(src.vals[1].x);
    auto x1_3 = __bfloat162float(src.vals[1].y);
    auto x1_4 = __bfloat162float(src.vals[2].x);
    auto x1_5 = __bfloat162float(src.vals[2].y);
    auto x1_6 = __bfloat162float(src.vals[3].x);
    auto x1_7 = __bfloat162float(src.vals[3].y);

    auto y_0 = x1_0 * inv_scale;
    auto y_1 = x1_1 * inv_scale;
    auto y_2 = x1_2 * inv_scale;
    auto y_3 = x1_3 * inv_scale;
    auto y_4 = x1_4 * inv_scale;
    auto y_5 = x1_5 * inv_scale;
    auto y_6 = x1_6 * inv_scale;
    auto y_7 = x1_7 * inv_scale;

    y_0 = fmaxf(-128.0, fminf(y_0, 127));
    y_1 = fmaxf(-128.0, fminf(y_1, 127));
    y_2 = fmaxf(-128.0, fminf(y_2, 127));
    y_3 = fmaxf(-128.0, fminf(y_3, 127));
    y_4 = fmaxf(-128.0, fminf(y_4, 127));
    y_5 = fmaxf(-128.0, fminf(y_5, 127));
    y_6 = fmaxf(-128.0, fminf(y_6, 127));
    y_7 = fmaxf(-128.0, fminf(y_7, 127));

    i8x8 dst;
    dst.vals[0] = __float2int_rn(y_0);
    dst.vals[1] = __float2int_rn(y_1);
    dst.vals[2] = __float2int_rn(y_2);
    dst.vals[3] = __float2int_rn(y_3);
    dst.vals[4] = __float2int_rn(y_4);
    dst.vals[5] = __float2int_rn(y_5);
    dst.vals[6] = __float2int_rn(y_6);
    dst.vals[7] = __float2int_rn(y_7);
    *reinterpret_cast<uint2*>(&XQ[i]) = *reinterpret_cast<uint2*>(&dst);
  }
}

/// @ingroup int8 per tensor quantization op
///
/// Apply int8 tensor-wise quantization on the input tensor X, with the scale
///
/// @param X The input tensor
/// @param scale The scaling factor
///
/// @return int8 tensor-wise quantized tensor
at::Tensor per_tensor_quantize_i8(at::Tensor X, double scale) {
  validate_per_tensor_quantize_i8_input(X);
  CUDA_DEVICE_GUARD(X);
  TORCH_CHECK(scale != 0.0);
  float inv_scale = 1.0 / (scale + 1.0e-8);
  constexpr int32_t kThreadsPerBlock = 1024;
  const auto num_chunks = X.numel() / 8;
  auto XQ = make_per_tensor_quantize_i8_output(X);
  dim3 threads = kThreadsPerBlock;
  const dim3 blocks = std::max<uint32_t>(
      1,
      std::min(
          cuda_calc_block_count(num_chunks, kThreadsPerBlock),
          utils::cuda::cap_grid_dim_x_from_workload(
              num_chunks, kThreadsPerBlock, at::cuda::getCurrentCUDAStream())));

  FBGEMM_LAUNCH_KERNEL(
      (per_tensor_quantize_i8_kernel),
      blocks,
      threads,
      0,
      at::cuda::getCurrentCUDAStream(),
      PTA_B(X, at::BFloat16, 1, 64),
      PTA_B(XQ, int8_t, 1, 64),
      nullptr,
      inv_scale);
  return XQ;
}

std::tuple<at::Tensor, at::Tensor> per_tensor_dynamic_quantize_i8(
    at::Tensor X) {
  validate_per_tensor_quantize_i8_input(X);
  CUDA_DEVICE_GUARD(X);
  constexpr int32_t kThreadsPerBlock = 1024;
  const auto num_chunks = X.numel() / 8;
  auto XQ = make_per_tensor_quantize_i8_output(X);

  auto scale = at::norm(X, std::numeric_limits<double>::infinity())
                   .div_(127.0)
                   .to(X.dtype());

  dim3 threads = kThreadsPerBlock;
  const dim3 blocks = std::max<uint32_t>(
      1,
      std::min(
          cuda_calc_block_count(num_chunks, kThreadsPerBlock),
          utils::cuda::cap_grid_dim_x_from_workload(
              num_chunks, kThreadsPerBlock, at::cuda::getCurrentCUDAStream())));

  FBGEMM_LAUNCH_KERNEL(
      (per_tensor_quantize_i8_kernel),
      blocks,
      threads,
      0,
      at::cuda::getCurrentCUDAStream(),
      PTA_B(X, at::BFloat16, 1, 64),
      PTA_B(XQ, int8_t, 1, 64),
      scale.data_ptr<at::BFloat16>(),
      0.0);
  return {XQ, scale};
}

DEVICE_INLINE float __sigmoid(float a) {
  return 1.0 / (1.0 + __expf(-a));
}

__global__ void silu_mul_quantize_i8_kernel(
    at::PackedTensorAccessor64<at::BFloat16, 2, at::RestrictPtrTraits>
        X1, // [B][MAX_T][N_KVH][D_H]
    at::PackedTensorAccessor64<at::BFloat16, 2, at::RestrictPtrTraits>
        X2, // [B][MAX_T][N_KVH][D_H]
    at::PackedTensorAccessor64<int8_t, 2, at::RestrictPtrTraits>
        Y, // [B][MAX_T][N_KVH][D_H]
    float inv_scale) {
  for (int64_t b = blockIdx.x; b < X1.size(0); b += gridDim.x) {
    auto N = X1.size(1);
    for (auto i = threadIdx.x * 8; i < N; i += 8 * blockDim.x) {
      bf16x8 src1;
      *reinterpret_cast<uint4*>(&src1) = *reinterpret_cast<uint4*>(&X1[b][i]);
      bf16x8 src2;
      *reinterpret_cast<uint4*>(&src2) = *reinterpret_cast<uint4*>(&X2[b][i]);

      auto x1_0 = __bfloat162float(src1.vals[0].x);
      auto x1_1 = __bfloat162float(src1.vals[0].y);
      auto x1_2 = __bfloat162float(src1.vals[1].x);
      auto x1_3 = __bfloat162float(src1.vals[1].y);
      auto x1_4 = __bfloat162float(src1.vals[2].x);
      auto x1_5 = __bfloat162float(src1.vals[2].y);
      auto x1_6 = __bfloat162float(src1.vals[3].x);
      auto x1_7 = __bfloat162float(src1.vals[3].y);

      auto x2_0 = __bfloat162float(src2.vals[0].x);
      auto x2_1 = __bfloat162float(src2.vals[0].y);
      auto x2_2 = __bfloat162float(src2.vals[1].x);
      auto x2_3 = __bfloat162float(src2.vals[1].y);
      auto x2_4 = __bfloat162float(src2.vals[2].x);
      auto x2_5 = __bfloat162float(src2.vals[2].y);
      auto x2_6 = __bfloat162float(src2.vals[3].x);
      auto x2_7 = __bfloat162float(src2.vals[3].y);

      auto y_0 = x1_0 * __sigmoid(x1_0) * x2_0 * inv_scale;
      auto y_1 = x1_1 * __sigmoid(x1_1) * x2_1 * inv_scale;
      auto y_2 = x1_2 * __sigmoid(x1_2) * x2_2 * inv_scale;
      auto y_3 = x1_3 * __sigmoid(x1_3) * x2_3 * inv_scale;
      auto y_4 = x1_4 * __sigmoid(x1_4) * x2_4 * inv_scale;
      auto y_5 = x1_5 * __sigmoid(x1_5) * x2_5 * inv_scale;
      auto y_6 = x1_6 * __sigmoid(x1_6) * x2_6 * inv_scale;
      auto y_7 = x1_7 * __sigmoid(x1_7) * x2_7 * inv_scale;

      y_0 = fmaxf(-128.0, fminf(y_0, 127));
      y_1 = fmaxf(-128.0, fminf(y_1, 127));
      y_2 = fmaxf(-128.0, fminf(y_2, 127));
      y_3 = fmaxf(-128.0, fminf(y_3, 127));
      y_4 = fmaxf(-128.0, fminf(y_4, 127));
      y_5 = fmaxf(-128.0, fminf(y_5, 127));
      y_6 = fmaxf(-128.0, fminf(y_6, 127));
      y_7 = fmaxf(-128.0, fminf(y_7, 127));

      i8x8 dst;
      dst.vals[0] = __float2int_rn(y_0);
      dst.vals[1] = __float2int_rn(y_1);
      dst.vals[2] = __float2int_rn(y_2);
      dst.vals[3] = __float2int_rn(y_3);
      dst.vals[4] = __float2int_rn(y_4);
      dst.vals[5] = __float2int_rn(y_5);
      dst.vals[6] = __float2int_rn(y_6);
      dst.vals[7] = __float2int_rn(y_7);

      *reinterpret_cast<uint2*>(&Y[b][i]) = *reinterpret_cast<uint2*>(&dst);
    }
  }
}

at::Tensor silu_mul_quantize_i8(at::Tensor X1, at::Tensor X2, double scale) {
  CUDA_DEVICE_GUARD(X1);
  TORCH_CHECK(
      X2.device() == X1.device(), "X1 and X2 must be on the same device");
  TORCH_CHECK(X2.sizes() == X1.sizes(), "X1 and X2 must have the same shape");
  float inv_scale = 1.0 / (scale + 1.0e-8);
  auto Y = at::empty(X1.sizes(), X1.options().dtype(at::kChar));
  TORCH_CHECK(X1.size(1) % 8 == 0);
  if (X1.size(0) == 0) {
    return Y;
  }
  constexpr int32_t kThreadsPerBlock = 1024;
  dim3 threads = std::min<int32_t>(kThreadsPerBlock, X1.size(1) / 8);
  const dim3 blocks = utils::cuda::cap_grid_dim_x(
      X1.size(0), threads.x, at::cuda::getCurrentCUDAStream());
  FBGEMM_LAUNCH_KERNEL(
      (silu_mul_quantize_i8_kernel),
      blocks,
      threads,
      0,
      at::cuda::getCurrentCUDAStream(),
      X1.packed_accessor64<at::BFloat16, 2, at::RestrictPtrTraits>(),
      X2.packed_accessor64<at::BFloat16, 2, at::RestrictPtrTraits>(),
      Y.packed_accessor64<int8_t, 2, at::RestrictPtrTraits>(),
      inv_scale);
  return Y;
}

#if (defined(USE_ROCM) && ROCM_VERSION >= 60200) || \
    (defined(CUDA_VERSION) && CUDA_VERSION >= 12000)
class FP8_E4M3_MAX {
 public:
#ifndef USE_ROCM
  static constexpr float value = 448.0;
#elif FBGEMM_GENAI_DEVICE_OCP_FP8
  static constexpr float value = 448.0;
#else
  static constexpr float value = 240.0;
#endif
};
class FP8_E5M2_MAX {
 public:
  static constexpr float value = 57344.0;
};
constexpr int CTA_SIZE = 256;

__global__ void markInvalidQuantizeOutputs(
    const int64_t* bs,
    const int64_t max_bs,
    const float* scale_ub,
    const float* fixed_scale,
    void* quantized,
    const int64_t quantized_numel,
    float* scales,
    const int64_t scales_numel) {
  const bool valid_bs = bs == nullptr || (*bs >= 0 && *bs <= max_bs);
  const bool valid_scale_ub =
      scale_ub == nullptr || (isfinite(*scale_ub) && *scale_ub >= 0.0f);
  const bool valid_fixed_scale =
      fixed_scale == nullptr || (isfinite(*fixed_scale) && *fixed_scale > 0.0f);
  if (valid_bs && valid_scale_ub && valid_fixed_scale) {
    return;
  }
  for (int64_t i = threadIdx.x + blockIdx.x * blockDim.x; i < scales_numel;
       i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    scales[i] = NAN;
  }
  if (scales == nullptr) {
    auto* const typed_quantized = static_cast<__nv_fp8_e4m3*>(quantized);
    for (int64_t i = threadIdx.x + blockIdx.x * blockDim.x; i < quantized_numel;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
      typed_quantized[i] = __nv_fp8_e4m3(NAN);
    }
  }
}

void invokeMarkInvalidQuantizeOutputs(
    const int64_t* bs,
    const int64_t max_bs,
    const float* scale_ub,
    const float* fixed_scale,
    void* quantized,
    const int64_t quantized_numel,
    float* scales,
    const int64_t scales_numel,
    const c10::cuda::CUDAStream stream) {
  if (bs == nullptr && scale_ub == nullptr && fixed_scale == nullptr) {
    return;
  }
  constexpr int threads = 256;
  const int64_t output_numel = std::max(quantized_numel, scales_numel);
  const dim3 blocks(
      std::max<int64_t>(1, (output_numel + threads - 1) / threads));
  FBGEMM_LAUNCH_KERNEL(
      markInvalidQuantizeOutputs,
      blocks,
      threads,
      0,
      stream,
      bs,
      max_bs,
      scale_ub,
      fixed_scale,
      quantized,
      quantized_numel,
      scales,
      scales_numel);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void validateQuantizeOptionalMetadata(
    const at::Tensor& input,
    const std::optional<at::Tensor>& bs,
    const std::optional<at::Tensor>& scale_ub) {
  if (bs.has_value()) {
    TORCH_CHECK(bs->scalar_type() == at::kLong, "bs must be int64");
    TORCH_CHECK(bs->numel() == 1, "bs must contain one element");
    TORCH_CHECK(
        bs->device() == input.device(), "bs must be on the input device");
  }
  if (scale_ub.has_value()) {
    TORCH_CHECK(
        scale_ub->scalar_type() == at::kFloat, "scale_ub must be float32");
    TORCH_CHECK(scale_ub->numel() == 1, "scale_ub must contain one element");
    TORCH_CHECK(
        scale_ub->device() == input.device(),
        "scale_ub must be on the input device");
  }
}

template <bool QUANTIZE>
__inline__ __device__ float scale(float a, float b) {
  return QUANTIZE ? a / b : a * b;
}

// Correct for cases where x is not subnormal.
// Ref:
// https://github.com/pytorch/FBGEMM/blob/main/fbgemm_gpu/include/fbgemm_gpu/utils/stochastic_rounding.cuh
// https://fb.quip.com/zNWAAmYREHhz : AssembleFloat algorithm
DEVICE_INLINE float stochastic_rounding_scalar_fp8(
    float x,
    uint32_t random_value) {
  uint32_t w_int = __float_as_uint(x);

#if defined(USE_ROCM) && !FBGEMM_GENAI_DEVICE_OCP_FP8
  constexpr int32_t min_normal_exp = -7;
#else
  constexpr int32_t min_normal_exp = -6;
#endif
  // Adjust subnormal values to normal values before assembling the mantissa.
  uint32_t x_exp = (w_int << 1) >> 24;
  int32_t x_exp_int = static_cast<int32_t>(x_exp);
  x_exp_int = x_exp_int - 127;
  uint32_t x_sign = w_int & 0x80000000;
  constexpr uint32_t shift_bits_unsigned = ((127 + min_normal_exp) << 23);
  uint32_t shift_bits = shift_bits_unsigned | x_sign;
  float shift_value = __uint_as_float(shift_bits);
  if (x_exp_int < min_normal_exp) {
    x = x + shift_value;
    w_int = __float_as_uint(x);
  }

  // 1-bit sign + 8-bit exponent
  constexpr uint32_t sign_exp_mask = ((1U << 9) - 1) << (32 - 9);
  unsigned subtract = (w_int & sign_exp_mask);
  // FP32 has 23-bit mantissa, fp8 e4m3 has 3-bit mantissa
  // 12 = 32 - (23 - 3)
  unsigned assembled_bits = subtract | (random_value >> 12);
  float assemble_float =
      __uint_as_float(assembled_bits) - __uint_as_float(subtract);
  // truncate the last 20 bit (keep 3 bit mantissa) to simulate round to zero
  uint32_t ret_int = __float_as_uint(x + assemble_float);
  const uint32_t sign_exp_3bit_mantissa_mask = ((1U << 12) - 1) << (32 - 12);
  float ret = __uint_as_float(ret_int & sign_exp_3bit_mantissa_mask);

  // Remove the normalizing shift from subnormal values before returning.
  if (x_exp_int < min_normal_exp) {
    ret = ret - shift_value;
  }
  return ret;
}

template <bool QUANTIZE, typename T_S, typename T_IN>
__global__ void scaleMatrix1(
    void* const output,
    T_S const* const input_scale,
    T_IN const* const input,
    const int64_t numel,
    [[maybe_unused]] const int64_t lda) {
  for (int64_t i = threadIdx.x + blockIdx.x * blockDim.x; i < numel;
       i += (size_t)blockDim.x * gridDim.x) {
    reinterpret_cast<__nv_fp8_e4m3*>(output)[i] = __nv_fp8_e4m3(
        scale<QUANTIZE>(
            static_cast<float>(input[i]), static_cast<float>(input_scale[0])));
  }
}

template <bool QUANTIZE, typename T_S, typename T_IN>
__global__ void scaleMatrix2(
    void* const output,
    T_S const* const input_scale,
    T_IN const* const input,
    const int64_t numel,
    [[maybe_unused]] const int64_t lda,
    at::PhiloxCudaState stochastic_rounding_philox_args) {
  auto stoc_rounding_state = StochasticRoundingRNGState(
      stochastic_rounding_philox_args, threadIdx.x + blockIdx.x * blockDim.x);
  auto input_scal = static_cast<float>(input_scale[0]);

  auto vec_output = reinterpret_cast<__nv_fp8x4_e4m3*>(output);
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t d = threadIdx.x + blockIdx.x * blockDim.x; d < numel / 4;
       d += stride) {
    const auto random_bits = stoc_rounding_state.rand4();
    const int64_t input_offset = d * 4;
    float4 v_float;
    v_float.x = stochastic_rounding_scalar_fp8(
        scale<QUANTIZE>(
            static_cast<float>(input[input_offset + 0]), input_scal),
        random_bits.x);
    v_float.y = stochastic_rounding_scalar_fp8(
        scale<QUANTIZE>(
            static_cast<float>(input[input_offset + 1]), input_scal),
        random_bits.y);
    v_float.z = stochastic_rounding_scalar_fp8(
        scale<QUANTIZE>(
            static_cast<float>(input[input_offset + 2]), input_scal),
        random_bits.z);
    v_float.w = stochastic_rounding_scalar_fp8(
        scale<QUANTIZE>(
            static_cast<float>(input[input_offset + 3]), input_scal),
        random_bits.w);
    vec_output[d] = __nv_fp8x4_e4m3(v_float);
  }
}

template <bool QUANTIZE, typename T_S, typename T_IN>
__global__ void scaleMatrixRowwise2(
    void* const output,
    T_S const* const input_scale,
    T_IN const* const input,
    const int64_t numel,
    const int64_t lda,
    at::PhiloxCudaState stochastic_rounding_philox_args) {
  auto stoc_rounding_state = StochasticRoundingRNGState(
      stochastic_rounding_philox_args, threadIdx.x + blockIdx.x * blockDim.x);

  auto vec_output = reinterpret_cast<__nv_fp8x4_e4m3*>(output);
  auto vec_input = reinterpret_cast<const bfx4*>(&input[0]);
  auto vec_scale = reinterpret_cast<const float4*>(&input_scale[0]);
  for (int32_t d = (threadIdx.x + blockIdx.x * blockDim.x); d * 4 < numel;
       d += (size_t)blockDim.x * gridDim.x) {
    const auto random_bits = stoc_rounding_state.rand4();
    bfx4 v_in = vec_input[d];
    float4 v_float;
    float4 v_scale = vec_scale[d / lda];
    v_float.x = stochastic_rounding_scalar_fp8(
        scale<QUANTIZE>(
            static_cast<float>(v_in.vals[0].x), static_cast<float>(v_scale.x)),
        random_bits.x);
    v_float.y = stochastic_rounding_scalar_fp8(
        scale<QUANTIZE>(
            static_cast<float>(v_in.vals[0].y), static_cast<float>(v_scale.y)),
        random_bits.y);
    v_float.z = stochastic_rounding_scalar_fp8(
        scale<QUANTIZE>(
            static_cast<float>(v_in.vals[1].x), static_cast<float>(v_scale.z)),
        random_bits.z);
    v_float.w = stochastic_rounding_scalar_fp8(
        scale<QUANTIZE>(
            static_cast<float>(v_in.vals[1].y), static_cast<float>(v_scale.w)),
        random_bits.w);
    vec_output[d] = __nv_fp8x4_e4m3(v_float);
  }
}

template <bool QUANTIZE, bool E5M2, typename T_S, typename T_IN>
__global__ void scaleMatrixRowwise1(
    void* const output,
    T_S const* const input_scale,
    T_IN const* const input,
    const int64_t numel,
    const int64_t lda) {
  using T_OUT = std::conditional_t<E5M2, __nv_fp8_e5m2, __nv_fp8_e4m3>;
  auto* const typed_output = static_cast<T_OUT*>(output);
  for (int64_t i = threadIdx.x + blockIdx.x * blockDim.x; i < numel;
       i += (size_t)blockDim.x * gridDim.x) {
    typed_output[i] = T_OUT(
        scale<QUANTIZE>(
            static_cast<float>(input[i]),
            static_cast<float>(input_scale[i / lda])));
  }
}

template <bool QUANTIZE, typename T_S, typename T_IN>
__global__ void scaleMatrixColwise(
    void* const output,
    T_S const* const input_scale,
    T_IN const* const input,
    const int64_t numel,
    const int64_t lda) {
  for (int64_t i = threadIdx.x + blockIdx.x * blockDim.x; i < numel;
       i += (size_t)blockDim.x * gridDim.x) {
    reinterpret_cast<__nv_fp8_e4m3*>(output)[i] = __nv_fp8_e4m3(
        scale<QUANTIZE>(
            static_cast<float>(input[i]),
            static_cast<float>(input_scale[i % lda])));
  }
}

template <typename T_S, typename T_IN>
void invokeQuantizeMatrix(
    void* const output,
    T_S const* const input_scale,
    T_IN const* const input,
    const int64_t numel,
    const int64_t lda,
    bool stochastic_rounding,
    const c10::cuda::CUDAStream stream) {
  constexpr dim3 grid(1024);
  const dim3 block(CTA_SIZE);
  if (stochastic_rounding) {
    at::PhiloxCudaState rng_engine_inputs;
    auto gen = at::cuda::detail::getDefaultCUDAGenerator();
    std::lock_guard<std::mutex> lock(gen.mutex());
    rng_engine_inputs =
        at::check_generator<at::CUDAGeneratorImpl>(gen)->philox_cuda_state(4);
    FBGEMM_LAUNCH_KERNEL(
        (scaleMatrix2<true, T_S, T_IN>),
        grid,
        block,
        0,
        stream,
        output,
        input_scale,
        input,
        numel,
        lda,
        rng_engine_inputs);
  } else {
    FBGEMM_LAUNCH_KERNEL(
        (scaleMatrix1<true, T_S, T_IN>),
        grid,
        block,
        0,
        stream,
        output,
        input_scale,
        input,
        numel,
        lda);
  }
}

template <bool E5M2, typename T_S, typename T_IN>
void invokeQuantizeMatrixRowwise(
    void* const output,
    T_S const* const input_scale,
    T_IN const* const input,
    const int64_t numel,
    const int64_t lda,
    bool stochastic_rounding,
    const c10::cuda::CUDAStream stream) {
  constexpr dim3 grid(1024);
  const dim3 block(CTA_SIZE);

  if (stochastic_rounding) {
    at::PhiloxCudaState rng_engine_inputs;
    auto gen = at::cuda::detail::getDefaultCUDAGenerator();
    std::lock_guard<std::mutex> lock(gen.mutex());
    rng_engine_inputs =
        at::check_generator<at::CUDAGeneratorImpl>(gen)->philox_cuda_state(4);

    FBGEMM_LAUNCH_KERNEL(
        (scaleMatrixRowwise2<true, T_S, T_IN>),
        grid,
        block,
        0,
        stream,
        output,
        input_scale,
        input,
        numel,
        lda,
        rng_engine_inputs);
  } else {
    FBGEMM_LAUNCH_KERNEL(
        (scaleMatrixRowwise1<true, E5M2, T_S, T_IN>),
        grid,
        block,
        0,
        stream,
        output,
        input_scale,
        input,
        numel,
        lda);
  }
}

template <typename T_S, typename T_IN>
void invokeQuantizeMatrixColwise(
    void* const output,
    T_S const* const input_scale,
    T_IN const* const input,
    const int64_t numel,
    const int64_t lda,
    const c10::cuda::CUDAStream stream) {
  constexpr dim3 grid(1024);
  const dim3 block(CTA_SIZE);
  FBGEMM_LAUNCH_KERNEL(
      (scaleMatrixColwise<true, T_S, T_IN>),
      grid,
      block,
      0,
      stream,
      output,
      input_scale,
      input,
      numel,
      lda);
}

template <typename T>
__inline__ __device__ T blockReduceMax(T val) {
  static __shared__ T shared[32];
  // Wait for every thread to finish reading shared state from the previous
  // invocation before any thread overwrites it.
  __syncthreads();
  const uint32_t lane = threadIdx.x & 0x1f; // in-warp idx
  const uint32_t wid = threadIdx.x >> 5; // warp idx

  val = warpReduceMax(val);

  if (lane == 0) {
    shared[wid] = val;
  }

  __syncthreads();

  val = (threadIdx.x < (blockDim.x / 32.f)) ? shared[lane] : -1e20f;
  val = warpReduceMax(val);

  return val;
}

__device__ float atomicMaxExtd(float* address, float val) {
  CUDA_KERNEL_ASSERT(val >= 0 && "atomicMaxExtd requires non-negative val");
  unsigned int* address_as_u = reinterpret_cast<unsigned int*>(address);
  unsigned int old = atomicMax(address_as_u, __float_as_uint(val));
  return __uint_as_float(old);
}

template <typename T_S, typename T_W>
__global__ void computeFP8QuantizeScale(
    T_S* const quant_ptr,
    const T_W* const weights,
    const int64_t size,
    [[maybe_unused]] const int64_t n,
    const int64_t total_elements_per_slice,
    const int64_t* bs,
    const float* scale_ub) {
  float max = 0.f;
  int64_t numel_scale = size;
  if (total_elements_per_slice != -1 && bs != nullptr) {
    const int64_t batch_size = *bs;
    if (batch_size < 0 || batch_size > total_elements_per_slice) {
      return;
    }
    numel_scale = size / total_elements_per_slice * batch_size;
  }
  constexpr float min_scaling_factor = 1.0f / (FP8_E4M3_MAX::value * 512.f);
  for (int64_t i = threadIdx.x + blockIdx.x * blockDim.x; i < numel_scale;
       i += (size_t)gridDim.x * blockDim.x) {
    auto val = fabs(static_cast<float>(weights[i]));
    max = max > val ? max : val;
  }
  max = blockReduceMax<float>(max);
  if (threadIdx.x == 0) {
    auto bounded_max = max;
    if (scale_ub != nullptr) {
      bounded_max = std::min(max, *scale_ub);
    }
    const auto scale =
        (T_S)std::max(bounded_max / FP8_E4M3_MAX::value, min_scaling_factor);
    atomicMaxExtd(quant_ptr, scale);
  }
}

template <typename T_S, typename T_W>
__global__ void computeFP8QuantizeScaleColwise(
    T_S* quant_ptr,
    const T_W* weights,
    const int64_t size,
    const int64_t n,
    const float* scale_ub) {
  constexpr float min_scaling_factor = 1.0f / (FP8_E4M3_MAX::value * 512.f);

  for (int64_t col = threadIdx.x; col < n; col += blockDim.x) {
    float max = 0.f;
    for (int64_t i = col + n * blockIdx.x; i < size; i += gridDim.x * n) {
      auto val = fabs(static_cast<float>(weights[i]));
      max = max > val ? max : val;
    }
    const float bounded_max =
        scale_ub == nullptr ? max : std::min(max, *scale_ub);
    auto const scale =
        (T_S)std::max(bounded_max / FP8_E4M3_MAX::value, min_scaling_factor);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (std::is_same_v<T_S, float>) {
      atomicMaxExtd(quant_ptr + col, scale);
    } else {
      auto const address_u64 = reinterpret_cast<uint64_t>(quant_ptr + col);
      if ((col == 0 && address_u64 % 4 != 0) ||
          (col == n - 1 && address_u64 % 4 == 0))
        atomicMaxExtd(quant_ptr + col, scale);
      else
        atomicMaxExtdV2(quant_ptr + col, scale);
    }
#else // Vector atomics require __CUDA_ARCH__ >= 900
    atomicMaxExtd(quant_ptr + col, scale);
#endif
  }
}

template <typename T_S, typename T_IN>
void invokeComputeScale(
    T_S* const quant_ptr,
    const T_IN* const input,
    const int64_t numel,
    const int64_t lda,
    const int64_t total_elements_per_slice,
    const int64_t* bs,
    const float* scale_ub,
    const c10::cuda::CUDAStream stream) {
  constexpr dim3 block(1024);
  constexpr dim3 grid(1024);
  int64_t numel_scale = numel;
  C10_CUDA_CHECK(cudaMemsetAsync(quant_ptr, 0, sizeof(T_S), stream));
  FBGEMM_LAUNCH_KERNEL(
      (computeFP8QuantizeScale<T_S, T_IN>),
      grid,
      block,
      0,
      stream,
      quant_ptr,
      input,
      numel_scale,
      lda,
      total_elements_per_slice,
      bs,
      scale_ub);
}

at::Tensor get_fp8_per_tensor_scale(
    at::Tensor input,
    std::optional<at::Tensor> bs, // batch size
    std::optional<at::Tensor> scale_ub) // scale upper bound
{
  TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
  CUDA_DEVICE_GUARD(input);
  check_optional_same_device(input, bs, "bs");
  check_optional_same_device(input, scale_ub, "scale_ub");
  TORCH_CHECK(
      input.dim() >= 2,
      "Invalid dim. The dim of input should be greater than or equal to 2");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  auto _st = input.scalar_type();
  TORCH_CHECK(_st == torch::kBFloat16, "Invalid datatype. input must be BF16");
  if (bs.has_value()) {
    TORCH_CHECK(bs->scalar_type() == at::kLong, "bs must be int64");
    TORCH_CHECK(bs->numel() == 1, "bs must contain one element");
    TORCH_CHECK(
        bs->device() == input.device(), "bs must be on the input device");
  }
  if (scale_ub.has_value()) {
    TORCH_CHECK(
        scale_ub->scalar_type() == at::kFloat, "scale_ub must be float32");
    TORCH_CHECK(scale_ub->numel() == 1, "scale_ub must contain one element");
    TORCH_CHECK(
        scale_ub->device() == input.device(),
        "scale_ub must be on the input device");
  }

  int out_size = input.numel() == 0 ? 0 : 1;

  at::Tensor scale = torch::empty(
      {out_size},
      torch::dtype(torch::kFloat32)
          .device(torch::kCUDA, at::cuda::current_device())
          .requires_grad(false));
  const auto stream = at::cuda::getCurrentCUDAStream();

  // Handle case where input is empty.
  if (input.numel() == 0) {
    return scale;
  }

  invokeComputeScale(
      reinterpret_cast<float*>(scale.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(input.const_data_ptr()),
      input.numel(),
      input.size(-1),
      input.size(0),
      bs.has_value() ? reinterpret_cast<int64_t*>(bs.value().data_ptr())
                     : nullptr,
      scale_ub.has_value()
          ? reinterpret_cast<float*>(scale_ub.value().data_ptr())
          : nullptr,
      stream);
  invokeMarkInvalidQuantizeOutputs(
      bs.has_value() ? bs->const_data_ptr<int64_t>() : nullptr,
      input.size(0),
      scale_ub.has_value() ? scale_ub->const_data_ptr<float>() : nullptr,
      nullptr,
      nullptr,
      0,
      scale.data_ptr<float>(),
      scale.numel(),
      stream);

  return scale;
}

at::Tensor quantize_fp8_per_tensor_fixed_scale(
    at::Tensor input,
    at::Tensor scale,
    std::optional<at::Tensor> bs, // batch size
    bool stochastic_rounding) {
  TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
  CUDA_DEVICE_GUARD(input);
  check_same_device(input, scale, "scale");
  TORCH_CHECK(
      input.dim() >= 2,
      "Invalid dim. The dim of input should be greater than or equal to 2");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(
      !stochastic_rounding || input.size(-1) % 4 == 0,
      "input row dimension must be a multiple of 4 when stochastic_rounding is true");
  auto _st = input.scalar_type();
  TORCH_CHECK(_st == torch::kBFloat16, "Invalid datatype. input must be BF16");
  TORCH_CHECK(scale.scalar_type() == at::kFloat, "scale must be float32");
  TORCH_CHECK(scale.numel() == 1, "scale must contain one element");
  TORCH_CHECK(
      scale.device() == input.device(), "scale must be on the input device");
  if (bs.has_value()) {
    TORCH_CHECK(bs->scalar_type() == at::kLong, "bs must be int64");
    TORCH_CHECK(bs->numel() == 1, "bs must contain one element");
    TORCH_CHECK(
        bs->device() == input.device(), "bs must be on the input device");
  }

  std::vector<long int> quantized_input_shape;
  quantized_input_shape.reserve(input.dim());
  for (int i = 0; i < input.dim(); i++) {
    quantized_input_shape.push_back(input.size(i));
  }

  at::Tensor quantized_input = torch::empty(
      quantized_input_shape,
      torch::dtype(getNFP8ScalarType(input.get_device()))
          .device(torch::kCUDA, at::cuda::current_device())
          .requires_grad(false));
  const auto stream = at::cuda::getCurrentCUDAStream();

  // When input is empty, return empty scale as well.
  if (input.numel() == 0) {
    return quantized_input;
  }

  invokeQuantizeMatrix(
      quantized_input.data_ptr(),
      reinterpret_cast<float*>(scale.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(input.const_data_ptr()),
      input.numel(),
      input.size(-1),
      stochastic_rounding,
      stream);
  invokeMarkInvalidQuantizeOutputs(
      bs.has_value() ? bs->const_data_ptr<int64_t>() : nullptr,
      input.size(0),
      nullptr,
      scale.const_data_ptr<float>(),
      quantized_input.data_ptr(),
      quantized_input.numel(),
      nullptr,
      0,
      stream);

  return quantized_input;
}

// TODO: Extend to support other data types for other
// usecases/models when needed
std::vector<at::Tensor> quantize_fp8_per_tensor(
    at::Tensor input,
    std::optional<at::Tensor> bs, // batch size
    std::optional<at::Tensor> scale_ub, // scale upperbound
    bool stochastic_rounding,
    std::optional<c10::ScalarType> output_dtype) {
  TORCH_CHECK(
      input.dim() == 2 || input.dim() == 3,
      "Invalid dim. The dim of input should be 2 or 3");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(
      input.scalar_type() == torch::kBFloat16 ||
          input.scalar_type() == torch::kFloat,
      "Invalid datatype. input must be BF16 or FP32");
  TORCH_CHECK(
      !stochastic_rounding || input.size(-1) % 4 == 0,
      "input row dimension must be a multiple of 4 when stochastic_rounding is true");
  validateQuantizeOptionalMetadata(input, bs, scale_ub);
  if (!input.is_cuda()) {
    auto outputs = quantize_fp8_per_tensor(
        input.cuda(),
        bs.has_value() ? std::optional<at::Tensor>(bs->cuda()) : std::nullopt,
        scale_ub.has_value() ? std::optional<at::Tensor>(scale_ub->cuda())
                             : std::nullopt,
        stochastic_rounding,
        output_dtype);
    return {outputs[0].cpu(), outputs[1].cpu()};
  }
  CUDA_DEVICE_GUARD(input);
  const auto native_dtype = getNFP8ScalarType(input.get_device());
  TORCH_CHECK(
      !output_dtype || *output_dtype == native_dtype,
      "output_dtype must match the device native E4M3 dtype");
  int64_t rows = 1;
  for (int64_t dim = 0; dim < input.dim() - 1; ++dim) {
    rows *= input.size(dim);
  }
  if (bs.has_value()) {
    TORCH_CHECK(bs->scalar_type() == at::kLong, "bs must be int64");
    TORCH_CHECK(bs->numel() == 1, "bs must contain one element");
    TORCH_CHECK(
        bs->device() == input.device(), "bs must be on the input device");
  }
  if (scale_ub.has_value()) {
    TORCH_CHECK(
        scale_ub->scalar_type() == at::kFloat, "scale_ub must be float32");
    TORCH_CHECK(scale_ub->numel() == 1, "scale_ub must contain one element");
    TORCH_CHECK(
        scale_ub->device() == input.device(),
        "scale_ub must be on the input device");
  }
  std::vector<long int> quantized_input_shape;
  quantized_input_shape.reserve(input.dim());
  for (int i = 0; i < input.dim(); i++) {
    quantized_input_shape.push_back(input.size(i));
  }
  std::vector<long int> scale_shape = {};
  at::Tensor quantized_input = torch::empty(
      quantized_input_shape,
      torch::dtype(native_dtype)
          .device(torch::kCUDA, at::cuda::current_device())
          .requires_grad(false));
  at::Tensor scales = torch::empty(
      scale_shape,
      torch::dtype(torch::kFloat32)
          .device(torch::kCUDA, at::cuda::current_device())
          .requires_grad(false));
  const auto stream = at::cuda::getCurrentCUDAStream();
  // When input is empty, return empty tensors.
  if (input.numel() == 0) {
    scales.zero_();
    invokeMarkInvalidQuantizeOutputs(
        bs.has_value() ? bs->const_data_ptr<int64_t>() : nullptr,
        rows,
        scale_ub.has_value() ? scale_ub->const_data_ptr<float>() : nullptr,
        nullptr,
        quantized_input.data_ptr(),
        quantized_input.numel(),
        scales.data_ptr<float>(),
        scales.numel(),
        stream);
    return std::vector<at::Tensor>{quantized_input, scales};
  }
  int64_t total_elements_per_slice = -1;
  if (bs) {
    total_elements_per_slice = rows;
  }
  AT_DISPATCH_FLOATING_TYPES_AND(
      at::kBFloat16, input.scalar_type(), "quantize_fp8_per_tensor", [&] {
        invokeComputeScale(
            scales.data_ptr<float>(),
            input.const_data_ptr<scalar_t>(),
            input.numel(),
            input.size(-1),
            total_elements_per_slice,
            bs ? bs->data_ptr<int64_t>() : nullptr,
            scale_ub ? scale_ub->data_ptr<float>() : nullptr,
            stream);
        invokeQuantizeMatrix(
            quantized_input.data_ptr(),
            scales.data_ptr<float>(),
            input.const_data_ptr<scalar_t>(),
            input.numel(),
            input.size(-1),
            stochastic_rounding,
            stream);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  invokeMarkInvalidQuantizeOutputs(
      bs.has_value() ? bs->const_data_ptr<int64_t>() : nullptr,
      rows,
      scale_ub.has_value() ? scale_ub->const_data_ptr<float>() : nullptr,
      nullptr,
      quantized_input.data_ptr(),
      quantized_input.numel(),
      scales.data_ptr<float>(),
      scales.numel(),
      stream);
  return {quantized_input, scales};
}

template <typename T>
__inline__ __device__ T blockAllReduceMax(T val) {
  static __shared__ T shared[32];
  // Wait for every thread to finish reading shared state from the previous
  // invocation before any thread overwrites it.
  __syncthreads();
  auto lane = threadIdx.x & 0x1f;
  auto wid = threadIdx.x >> 5;
  val = warpReduceMax(val);
  if (lane == 0)
    shared[wid] = val;
  __syncthreads();

  val = (lane < (blockDim.x / 32.f)) ? shared[lane] : -1e20f;
  val = warpReduceMax(val);

  return val;
}

template <typename SCALE, bool E5M2, typename T_S, typename T_IN>
__global__ void dynamicQuantizeMatrixRowwise(
    void* output,
    T_S* quant_ptr,
    T_IN const* input,
    int64_t numel,
    int64_t lda,
    const float* scale_ub) {
  using T_OUT = std::conditional_t<E5M2, __nv_fp8_e5m2, __nv_fp8_e4m3>;
  auto* const typed_output = static_cast<T_OUT*>(output);
  extern __shared__ __align__(sizeof(float)) char _shmem[];
  T_IN* shmem = reinterpret_cast<T_IN*>(_shmem);
  constexpr float min_scaling_factor = 1.0f / (SCALE::value * 512.f);
  auto const nrows = numel / lda;
  for (int64_t row = blockIdx.x; row < nrows; row += gridDim.x) {
    float max = 0.f;
    for (int64_t i = threadIdx.x; i < lda; i += blockDim.x) {
      auto const in = input[row * lda + i];
      shmem[i] = in;
      auto val = fabs(static_cast<float>(in));
      max = max > val ? max : val;
    }
    max = blockAllReduceMax<float>(max);
    auto bounded_max = max;
    if (scale_ub != nullptr) {
      bounded_max = std::min(max, *scale_ub);
    }
    auto const s =
        (T_S)std::max(bounded_max / SCALE::value, min_scaling_factor);
    for (int64_t i = threadIdx.x; i < lda; i += blockDim.x) {
      typed_output[row * lda + i] = (T_OUT)scale<true>(
          static_cast<float>(shmem[i]), static_cast<float>(s));
    }
    if (threadIdx.x == 0) {
      quant_ptr[row] = s;
    }
    __syncthreads();
  }
}

template <typename SCALE, typename T_S, typename T_IN>
__global__ void dynamicQuantizeMatrixRowwiseStoc(
    void* output,
    T_S* quant_ptr,
    T_IN const* input,
    int64_t numel,
    int64_t lda,
    const float* scale_ub,
    at::PhiloxCudaState stochastic_rounding_philox_args) {
  auto* const typed_output = static_cast<__nv_fp8_e4m3*>(output);
  extern __shared__ __align__(sizeof(float)) char _shmem[];
  T_IN* shmem = reinterpret_cast<T_IN*>(_shmem);
  constexpr float min_scaling_factor = 1.0f / (SCALE::value * 512.f);
  auto const nrows = numel / lda;
  for (int64_t row = blockIdx.x; row < nrows; row += gridDim.x) {
    // StochasticRoundingRNGState hashes this logical-row salt with the Philox
    // seed; it does not consume an additional Philox offset per row.
    auto stoc_rounding_state = StochasticRoundingRNGState(
        stochastic_rounding_philox_args,
        static_cast<uint64_t>(row) * blockDim.x + threadIdx.x);
    const auto random_bits = stoc_rounding_state.rand4();
    float max = 0.f;
    for (int64_t i = threadIdx.x; i < lda; i += blockDim.x) {
      auto const in = input[row * lda + i];
      shmem[i] = in;
      auto val = fabs(static_cast<float>(in));
      max = max > val ? max : val;
    }
    max = blockAllReduceMax<float>(max);
    auto bounded_max = max;
    if (scale_ub != nullptr) {
      bounded_max = std::min(max, *scale_ub);
    }
    auto const s =
        (T_S)std::max(bounded_max / SCALE::value, min_scaling_factor);
    for (int64_t i = threadIdx.x; i < lda; i += blockDim.x) {
      typed_output[row * lda + i] =
          (__nv_fp8_e4m3)(stochastic_rounding_scalar_fp8(
              scale<true>(static_cast<float>(shmem[i]), static_cast<float>(s)),
              random_bits.x));
    }
    if (threadIdx.x == 0) {
      quant_ptr[row] = s;
    }
    __syncthreads();
  }
}

template <typename SCALE, typename T_S, typename T_W>
__global__ void computeFP8QuantizeScaleRowwise(
    T_S* quant_ptr,
    const T_W* weights,
    const int64_t size,
    const int64_t n,
    const float* scale_ub) {
  constexpr float min_scaling_factor = 1.0f / (SCALE::value * 512.f);
  auto const nrows = size / n;
  for (int64_t row = blockIdx.x; row < nrows; row += gridDim.x) {
    float max = 0.f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
      auto val = fabs(static_cast<float>(weights[row * n + i]));
      max = max > val ? max : val;
    }
    max = blockReduceMax<float>(max);
    if (threadIdx.x == 0) {
      auto bounded_max = max;
      if (scale_ub != nullptr) {
        bounded_max = std::min(max, *scale_ub);
      }
      auto const scale =
          (T_S)std::max(bounded_max / SCALE::value, min_scaling_factor);
      quant_ptr[row] = scale;
    }
  }
}

template <typename SCALE, bool E5M2, typename T_S, typename T_IN>
void invokeComputeScalesAndQuantizeMatrix(
    void* output,
    T_S* quant_ptr,
    const T_IN* input,
    const int64_t numel,
    const int64_t lda,
    const float* scale_ub,
    bool stochastic_rounding,
    const c10::cuda::CUDAStream stream) {
#ifdef USE_ROCM
  bool use_shmem = true;
#else
  bool use_shmem = false;
#endif
  auto const shmem_size = lda * sizeof(T_IN);
  if (shmem_size >= (48 << 10)) {
#ifndef USE_ROCM
    cudaError_t ret;
    if (stochastic_rounding) {
      ret = cudaFuncSetAttribute(
          dynamicQuantizeMatrixRowwiseStoc<SCALE, T_S, T_IN>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          shmem_size);
    } else {
      ret = cudaFuncSetAttribute(
          dynamicQuantizeMatrixRowwise<SCALE, E5M2, T_S, T_IN>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          shmem_size);
    }
    use_shmem = ret == cudaSuccess;
#else
    use_shmem = false;
#endif
  }
  const auto grid_for_block = [&](const dim3 block) {
    return dim3(
        utils::cuda::cap_grid_dim_x(
            numel / lda,
            block.x,
            stream,
            utils::cuda::BlockCapPolicy::OverflowOnly));
  };
  if (use_shmem) {
    dim3 block(std::min((lda + 31) / 32 * 32, static_cast<int64_t>(1024)));
    const dim3 grid = grid_for_block(block);

    if (stochastic_rounding) {
      at::PhiloxCudaState rng_engine_inputs;
      auto gen = at::cuda::detail::getDefaultCUDAGenerator();
      std::lock_guard<std::mutex> lock(gen.mutex());
      rng_engine_inputs =
          at::check_generator<at::CUDAGeneratorImpl>(gen)->philox_cuda_state(4);

      FBGEMM_LAUNCH_KERNEL(
          (dynamicQuantizeMatrixRowwiseStoc<SCALE, T_S, T_IN>),
          grid,
          block,
          shmem_size,
          stream,
          output,
          quant_ptr,
          input,
          numel,
          lda,
          scale_ub,
          rng_engine_inputs);
    } else {
      FBGEMM_LAUNCH_KERNEL(
          (dynamicQuantizeMatrixRowwise<SCALE, E5M2, T_S, T_IN>),
          grid,
          block,
          shmem_size,
          stream,
          output,
          quant_ptr,
          input,
          numel,
          lda,
          scale_ub);
    }
  } else {
    dim3 block(CTA_SIZE);
    const dim3 grid = grid_for_block(block);
    FBGEMM_LAUNCH_KERNEL(
        (computeFP8QuantizeScaleRowwise<SCALE, T_S, T_IN>),
        grid,
        block,
        0,
        stream,
        quant_ptr,
        input,
        numel,
        lda,
        scale_ub);
    invokeQuantizeMatrixRowwise<E5M2>(
        output, quant_ptr, input, numel, lda, stochastic_rounding, stream);
  }
}

template <typename T_S, typename T_IN>
void invokeComputeScalesAndQuantizeMatrixCol(
    void* output,
    T_S* quant_ptr,
    const T_IN* input,
    const int64_t numel,
    const int64_t lda,
    const float* scale_ub,
    c10::cuda::CUDAStream stream) {
  dim3 block(CTA_SIZE);
  dim3 grid((lda + CTA_SIZE - 1) / CTA_SIZE);
  C10_CUDA_CHECK(cudaMemsetAsync(quant_ptr, 0, lda * sizeof(T_S), stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  FBGEMM_LAUNCH_KERNEL(
      (computeFP8QuantizeScaleColwise<T_S, T_IN>),
      grid,
      block,
      0,
      stream,
      quant_ptr,
      input,
      numel,
      lda,
      scale_ub);
  invokeQuantizeMatrixColwise(output, quant_ptr, input, numel, lda, stream);
}

template <typename T_OUT, typename SCALE>
__global__ void fused_quantize_rowwise(
    T_OUT* __restrict__ output,
    float* __restrict__ scales,
    const __nv_bfloat16* __restrict__ input,
#ifdef USE_ROCM
    int64_t rows,
#endif
    int K,
    const float* __restrict__ scale_ub) {
#ifdef USE_ROCM
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
#else
  const uint32_t row = blockIdx.x;
#endif
    const uint32_t tid = threadIdx.x; // 0 … 127
    const int vecK = K / 2; // K is even (4096)
    // ------------------------------------------------------------------
    // 1) Load row into shared memory (vectorised) and compute per‑row max
    // ------------------------------------------------------------------
    extern __shared__ __nv_bfloat16 shmem[]; // size K * sizeof(bf16) = 8 KiB
    float thread_max = 0.0f;
    for (int i = tid; i < vecK; i += 128) {
      // load two bf16 values at once
      __nv_bfloat162 v =
          *reinterpret_cast<const __nv_bfloat162*>(input + row * K + i * 2);
      // store to shared memory
      reinterpret_cast<__nv_bfloat162*>(shmem)[i] = v;
      // compute max
      float f0 = __bfloat162float(reinterpret_cast<__nv_bfloat16*>(&v)[0]);
      float f1 = __bfloat162float(reinterpret_cast<__nv_bfloat16*>(&v)[1]);
      thread_max = fmaxf(thread_max, fmaxf(fabsf(f0), fabsf(f1)));
    }
    // ------------------------------------------------------------------
    // 2) Reduce to obtain row‑wise max
    // ------------------------------------------------------------------
    float row_max = blockReduceMax(thread_max);
    // ------------------------------------------------------------------
    // 3) Compute scale and broadcast it
    // ------------------------------------------------------------------
    __shared__ float s_val;
    if (tid == 0) {
      float bounded = row_max;
      if (scale_ub != nullptr)
        bounded = fminf(bounded, *scale_ub);
      constexpr float min_scale = 1.0f / (SCALE::value * 512.0f);
      float s = fmaxf(bounded / SCALE::value, min_scale);
      scales[row] = s;
      s_val = s;
    }
    __syncthreads(); // make sure s_val is visible to all threads
    // ------------------------------------------------------------------
    // 4) Quantise the row (vectorised) using the broadcast scale
    // ------------------------------------------------------------------
    for (int i = tid; i < vecK; i += 128) {
      __nv_bfloat162 v = reinterpret_cast<__nv_bfloat162*>(shmem)[i];
      float f0 = __bfloat162float(reinterpret_cast<__nv_bfloat16*>(&v)[0]);
      float f1 = __bfloat162float(reinterpret_cast<__nv_bfloat16*>(&v)[1]);
      float q0 = f0 / s_val;
      float q1 = f1 / s_val;
      // write back as FP8
      reinterpret_cast<T_OUT*>(output)[row * K + i * 2] =
          static_cast<T_OUT>(q0);
      reinterpret_cast<T_OUT*>(output)[row * K + i * 2 + 1] =
          static_cast<T_OUT>(q1);
    }
#ifdef USE_ROCM
    __syncthreads();
  } // for row (block-uniform grid-stride loop, ROCm only)
#endif
}

// A ROCm fat binary can select different FP8 C++ aliases in its host and
// device passes. Keep those aliases out of kernel signatures so both passes
// produce the same symbol name.
template <typename SCALE>
struct Fp8OutputType;

template <>
struct Fp8OutputType<FP8_E4M3_MAX> {
  using type = __nv_fp8_e4m3;
};

template <>
struct Fp8OutputType<FP8_E5M2_MAX> {
  using type = __nv_fp8_e5m2;
};

template <typename SCALE, typename T_IN>
__global__ void fused_quantize_rowwise_typed(
    void* __restrict__ output,
    float* __restrict__ scales,
    const T_IN* __restrict__ input,
    int K,
    const float* __restrict__ scale_ub) {
  using T_OUT = typename Fp8OutputType<SCALE>::type;
  auto* const typed_output = static_cast<T_OUT*>(output);
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  extern __shared__ __align__(sizeof(float)) char shmem_buffer[];
  T_IN* shmem = reinterpret_cast<T_IN*>(shmem_buffer);
  float thread_max = 0.0f;
  for (int i = tid; i < K; i += blockDim.x) {
    const T_IN value = input[row * K + i];
    shmem[i] = value;
    thread_max = fmaxf(thread_max, fabsf(static_cast<float>(value)));
  }
  const float row_max = blockReduceMax(thread_max);
  __shared__ float row_scale;
  if (tid == 0) {
    const float bounded_max =
        scale_ub == nullptr ? row_max : fminf(row_max, *scale_ub);
    constexpr float min_scale = 1.0f / (SCALE::value * 512.0f);
    row_scale = fmaxf(bounded_max / SCALE::value, min_scale);
    scales[row] = row_scale;
  }
  __syncthreads();
  for (int i = tid; i < K; i += blockDim.x) {
    typed_output[row * K + i] =
        static_cast<T_OUT>(static_cast<float>(shmem[i]) / row_scale);
  }
}

template <typename T_IN, bool kAligned>
__global__ void fused_quantize_rowwise_stochastic(
    void* __restrict__ output,
    float* __restrict__ scales,
    const T_IN* __restrict__ input,
    int K,
    const float* __restrict__ scale_ub,
    at::PhiloxCudaState philox_args) {
  auto* const typed_output = static_cast<__nv_fp8_e4m3*>(output);
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const int vecK = K / 4;
  extern __shared__ __align__(sizeof(float)) char shmem_buffer[];
  T_IN* shmem = reinterpret_cast<T_IN*>(shmem_buffer);
  float thread_max = 0.0f;
  for (int i = tid; i < vecK; i += blockDim.x) {
    const int col = i * 4;
    const Vec4T<float> values =
        Vec4T<float>::from<kAligned>(input + row * K + col);
    shmem[col] = static_cast<T_IN>(values.acc.x);
    shmem[col + 1] = static_cast<T_IN>(values.acc.y);
    shmem[col + 2] = static_cast<T_IN>(values.acc.z);
    shmem[col + 3] = static_cast<T_IN>(values.acc.w);
    thread_max = fmaxf(thread_max, fabsf(values.acc.x));
    thread_max = fmaxf(thread_max, fabsf(values.acc.y));
    thread_max = fmaxf(thread_max, fabsf(values.acc.z));
    thread_max = fmaxf(thread_max, fabsf(values.acc.w));
  }
  const float row_max = blockReduceMax(thread_max);
  __shared__ float row_scale;
  if (tid == 0) {
    const float bounded_max =
        scale_ub == nullptr ? row_max : fminf(row_max, *scale_ub);
    constexpr float min_scale = 1.0f / (FP8_E4M3_MAX::value * 512.0f);
    row_scale = fmaxf(bounded_max / FP8_E4M3_MAX::value, min_scale);
    scales[row] = row_scale;
  }
  __syncthreads();

  auto rng = StochasticRoundingRNGState(
      philox_args, static_cast<uint64_t>(row) * blockDim.x + tid);
  auto* const output_vec =
      reinterpret_cast<__nv_fp8x4_e4m3*>(typed_output + row * K);
  for (int i = tid; i < vecK; i += blockDim.x) {
    const int col = i * 4;
    const auto random_bits = rng.rand4();
    float4 rounded;
    rounded.x = stochastic_rounding_scalar_fp8(
        static_cast<float>(shmem[col]) / row_scale, random_bits.x);
    rounded.y = stochastic_rounding_scalar_fp8(
        static_cast<float>(shmem[col + 1]) / row_scale, random_bits.y);
    rounded.z = stochastic_rounding_scalar_fp8(
        static_cast<float>(shmem[col + 2]) / row_scale, random_bits.z);
    rounded.w = stochastic_rounding_scalar_fp8(
        static_cast<float>(shmem[col + 3]) / row_scale, random_bits.w);
    output_vec[i] = __nv_fp8x4_e4m3(rounded);
  }
}

template <typename SCALE, typename T_IN>
void invokeFusedQuantizeRowwiseTyped(
    void* output,
    float* scales,
    const T_IN* input,
    const int64_t rows,
    const int64_t K,
    const float* scale_ub,
    const c10::cuda::CUDAStream stream) {
  constexpr int threads = 128;
  const size_t shmem_bytes = static_cast<size_t>(K) * sizeof(T_IN);
#ifndef USE_ROCM
  if (shmem_bytes >= (48 << 10)) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fused_quantize_rowwise_typed<SCALE, T_IN>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        shmem_bytes));
  }
#endif
  fused_quantize_rowwise_typed<SCALE, T_IN>
      <<<dim3(rows), dim3(threads), shmem_bytes, stream>>>(
          output, scales, input, static_cast<int>(K), scale_ub);
}

template <typename T_IN>
void invokeFusedQuantizeRowwiseStochastic(
    void* output,
    float* scales,
    const T_IN* input,
    const int64_t rows,
    const int64_t K,
    const float* scale_ub,
    const c10::cuda::CUDAStream stream) {
  at::PhiloxCudaState philox_args;
  auto gen = at::cuda::detail::getDefaultCUDAGenerator();
  {
    std::lock_guard<std::mutex> lock(gen.mutex());
    // Philox seeds the per-thread xorshift states; rand4() advances those
    // local states without consuming additional Philox offsets.
    philox_args =
        at::check_generator<at::CUDAGeneratorImpl>(gen)->philox_cuda_state(4);
  }
  constexpr int threads = 128;
  const size_t shmem_bytes = static_cast<size_t>(K) * sizeof(T_IN);
  const bool aligned =
      reinterpret_cast<uintptr_t>(input) % (4 * sizeof(T_IN)) == 0 &&
      K % 4 == 0;
#ifndef USE_ROCM
  if (shmem_bytes >= (48 << 10)) {
    if (aligned) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          fused_quantize_rowwise_stochastic<T_IN, true>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          shmem_bytes));
    } else {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          fused_quantize_rowwise_stochastic<T_IN, false>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          shmem_bytes));
    }
  }
#endif
  if (aligned) {
    fused_quantize_rowwise_stochastic<T_IN, true>
        <<<dim3(rows), dim3(threads), shmem_bytes, stream>>>(
            output, scales, input, static_cast<int>(K), scale_ub, philox_args);
  } else {
    fused_quantize_rowwise_stochastic<T_IN, false>
        <<<dim3(rows), dim3(threads), shmem_bytes, stream>>>(
            output, scales, input, static_cast<int>(K), scale_ub, philox_args);
  }
}

std::vector<at::Tensor> quantize_fp8_per_row(
    at::Tensor input,
    std::optional<at::Tensor> bs, // batch size
    std::optional<at::Tensor> scale_ub, // scale upperbound
    std::optional<c10::ScalarType> output_dtype, // Quantization type
    bool stochastic_rounding) {
  TORCH_CHECK(
      input.dim() == 2 || input.dim() == 3,
      "Invalid dim. The dim of input should be 2 or 3");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(
      input.scalar_type() == torch::kBFloat16 ||
          input.scalar_type() == torch::kFloat ||
          input.scalar_type() == torch::kHalf,
      "input must be BF16, FP16 or FP32");
  validateQuantizeOptionalMetadata(input, bs, scale_ub);
  if (!input.is_cuda()) {
    auto outputs = quantize_fp8_per_row(
        input.cuda(),
        bs.has_value() ? std::optional<at::Tensor>(bs->cuda()) : std::nullopt,
        scale_ub.has_value() ? std::optional<at::Tensor>(scale_ub->cuda())
                             : std::nullopt,
        output_dtype,
        stochastic_rounding);
    return {outputs[0].cpu(), outputs[1].cpu()};
  }
  CUDA_DEVICE_GUARD(input);
  check_optional_same_device(input, scale_ub, "scale_ub");
#ifdef USE_ROCM
  const auto native_e4m3_type = getNFP8ScalarType(input.get_device());
  const bool use_ocp_fp8 = native_e4m3_type == at::kFloat8_e4m3fn;
  const auto native_e5m2_type =
      use_ocp_fp8 ? at::kFloat8_e5m2 : at::kFloat8_e5m2fnuz;
#else
  constexpr bool use_ocp_fp8 = false;
  constexpr auto native_e4m3_type = at::kFloat8_e4m3fn;
  constexpr auto native_e5m2_type = at::kFloat8_e5m2;
#endif
  c10::ScalarType qtype = native_e4m3_type;
  if (output_dtype.has_value()) {
    TORCH_CHECK(
        output_dtype.value() == native_e4m3_type ||
            output_dtype.value() == native_e5m2_type,
        "output must be e4m3 or e5m2");
    qtype = output_dtype.value();
  }
  const int64_t K = input.size(-1);
  int64_t rows = 1;
  for (int64_t dim = 0; dim < input.dim() - 1; ++dim) {
    rows *= input.size(dim);
  }
  if (bs.has_value()) {
    TORCH_CHECK(bs->scalar_type() == at::kLong, "bs must be int64");
    TORCH_CHECK(bs->numel() == 1, "bs must contain one element");
    TORCH_CHECK(
        bs->device() == input.device(), "bs must be on the input device");
  }
  if (scale_ub.has_value()) {
    TORCH_CHECK(
        scale_ub->scalar_type() == at::kFloat, "scale_ub must be float32");
    TORCH_CHECK(scale_ub->numel() == 1, "scale_ub must contain one element");
    TORCH_CHECK(
        scale_ub->device() == input.device(),
        "scale_ub must be on the input device");
  }
  // allocate output tensors
  at::Tensor quantized = torch::empty(
      input.sizes(),
      torch::dtype(qtype).device(input.device()).requires_grad(false));
  at::Tensor scales = torch::empty(
      {rows},
      torch::dtype(torch::kFloat32)
          .device(input.device())
          .requires_grad(false));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto mark_invalid_outputs = [&] {
    invokeMarkInvalidQuantizeOutputs(
        bs.has_value() ? bs->const_data_ptr<int64_t>() : nullptr,
        rows,
        scale_ub.has_value() ? scale_ub->const_data_ptr<float>() : nullptr,
        nullptr,
        quantized.data_ptr(),
        quantized.numel(),
        scales.data_ptr<float>(),
        scales.numel(),
        stream);
  };
  if (input.numel() == 0) {
    scales.zero_();
    mark_invalid_outputs();
    return {quantized, scales};
  }
  // optional upper‑bound pointer
  const float* scale_ub_ptr = nullptr;
  if (scale_ub.has_value()) {
    scale_ub_ptr = scale_ub->const_data_ptr<float>();
  }
#ifdef USE_ROCM
  const size_t input_row_bytes = static_cast<size_t>(K) * input.element_size();
  if (!stochastic_rounding && input_row_bytes >= (48 << 10)) {
    if (qtype == native_e4m3_type) {
      FBGEMM_DISPATCH_FLOATING_TYPES(
          input.scalar_type(), "quantize_rowwise_large_e4m3", [&] {
            invokeComputeScalesAndQuantizeMatrix<FP8_E4M3_MAX, false>(
                quantized.data_ptr(),
                scales.data_ptr<float>(),
                input.const_data_ptr<scalar_t>(),
                input.numel(),
                K,
                scale_ub_ptr,
                false,
                stream);
          });
    } else {
      FBGEMM_DISPATCH_FLOATING_TYPES(
          input.scalar_type(), "quantize_rowwise_large_e5m2", [&] {
            invokeComputeScalesAndQuantizeMatrix<FP8_E5M2_MAX, true>(
                quantized.data_ptr(),
                scales.data_ptr<float>(),
                input.const_data_ptr<scalar_t>(),
                input.numel(),
                K,
                scale_ub_ptr,
                false,
                stream);
          });
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    mark_invalid_outputs();
    return {quantized, scales};
  }
#endif
  if (stochastic_rounding) {
    TORCH_CHECK(
        qtype == native_e4m3_type,
        "Stochastic rounding is only supported for FP8 E4M3 output");
    TORCH_CHECK(
        K % 4 == 0,
        "input row dim must be a multiple of 4 when stochastic_rounding is True");
    auto* const scales_ptr = reinterpret_cast<float*>(scales.data_ptr());
    FBGEMM_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "fused_quantize_rowwise_stochastic", [&] {
          invokeFusedQuantizeRowwiseStochastic(
              quantized.data_ptr(),
              scales_ptr,
              input.const_data_ptr<scalar_t>(),
              rows,
              K,
              scale_ub_ptr,
              stream);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    mark_invalid_outputs();
    return {quantized, scales};
  }
  // launch parameters
  const int threads = 128; // 128 threads / block
  const dim3 block(threads);
#ifdef USE_ROCM
  const dim3 grid = utils::cuda::cap_grid_dim_x(rows, threads, stream);
#else
  const dim3 grid(rows);
#endif
  const size_t shmem_bytes =
      static_cast<size_t>(K) * sizeof(__nv_bfloat16); // 8 KB
  const bool use_typed_kernel =
      input.scalar_type() != torch::kBFloat16 || K % 2 != 0 || use_ocp_fp8;
  if (use_typed_kernel) {
    if (qtype == native_e4m3_type) {
      FBGEMM_DISPATCH_FLOATING_TYPES(
          input.scalar_type(), "fused_quantize_rowwise_typed_e4m3", [&] {
            invokeFusedQuantizeRowwiseTyped<FP8_E4M3_MAX>(
                quantized.data_ptr(),
                reinterpret_cast<float*>(scales.data_ptr()),
                input.const_data_ptr<scalar_t>(),
                rows,
                K,
                scale_ub_ptr,
                stream);
          });
    } else {
      FBGEMM_DISPATCH_FLOATING_TYPES(
          input.scalar_type(), "fused_quantize_rowwise_typed_e5m2", [&] {
            invokeFusedQuantizeRowwiseTyped<FP8_E5M2_MAX>(
                quantized.data_ptr(),
                reinterpret_cast<float*>(scales.data_ptr()),
                input.const_data_ptr<scalar_t>(),
                rows,
                K,
                scale_ub_ptr,
                stream);
          });
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    mark_invalid_outputs();
    return {quantized, scales};
  }
#ifndef USE_ROCM
  if (shmem_bytes >= (48 << 10)) {
    if (qtype == native_e4m3_type) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          fused_quantize_rowwise<__nv_fp8_e4m3, FP8_E4M3_MAX>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          shmem_bytes));
    } else {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          fused_quantize_rowwise<__nv_fp8_e5m2, FP8_E5M2_MAX>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          shmem_bytes));
    }
  }
#endif
  if (qtype == native_e4m3_type) {
    fused_quantize_rowwise<__nv_fp8_e4m3, FP8_E4M3_MAX>
        <<<grid, block, shmem_bytes, stream>>>(
            reinterpret_cast<__nv_fp8_e4m3*>(quantized.data_ptr()),
            reinterpret_cast<float*>(scales.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(input.const_data_ptr()),
#ifdef USE_ROCM
            rows,
#endif
            static_cast<int>(K),
            scale_ub_ptr);
  } else {
    fused_quantize_rowwise<__nv_fp8_e5m2, FP8_E5M2_MAX>
        <<<grid, block, shmem_bytes, stream>>>(
            reinterpret_cast<__nv_fp8_e5m2*>(quantized.data_ptr()),
            reinterpret_cast<float*>(scales.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(input.const_data_ptr()),
#ifdef USE_ROCM
            rows,
#endif
            static_cast<int>(K),
            scale_ub_ptr);
  }
  // optional error check
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    AT_ERROR("CUDA kernel launch failed: ", cudaGetErrorString(err));
  }
  mark_invalid_outputs();
  return {quantized, scales};
}

std::vector<at::Tensor> quantize_fp8_per_col(
    at::Tensor input,
    [[maybe_unused]] std::optional<at::Tensor> bs, // batch size
    std::optional<at::Tensor> scale_ub,
    std::optional<c10::ScalarType> output_dtype) {
  TORCH_CHECK(
      input.dim() == 2 || input.dim() == 3,
      "Invalid dim. The dim of input should be 2 or 3");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  auto _st = input.scalar_type();
  TORCH_CHECK(_st == torch::kBFloat16, "Invalid datatype. input must be BF16");
  validateQuantizeOptionalMetadata(input, bs, scale_ub);
  if (!input.is_cuda()) {
    auto outputs = quantize_fp8_per_col(
        input.cuda(),
        bs.has_value() ? std::optional<at::Tensor>(bs->cuda()) : std::nullopt,
        scale_ub.has_value() ? std::optional<at::Tensor>(scale_ub->cuda())
                             : std::nullopt,
        output_dtype);
    return {outputs[0].cpu(), outputs[1].cpu()};
  }
  CUDA_DEVICE_GUARD(input);
  const auto native_dtype = getNFP8ScalarType(input.get_device());
  TORCH_CHECK(
      !output_dtype || *output_dtype == native_dtype,
      "output_dtype must match the device native E4M3 dtype");
  if (scale_ub.has_value()) {
    TORCH_CHECK(
        scale_ub->scalar_type() == at::kFloat, "scale_ub must be float32");
    TORCH_CHECK(scale_ub->numel() == 1, "scale_ub must contain one element");
    TORCH_CHECK(
        scale_ub->device() == input.device(),
        "scale_ub must be on the input device");
  }
  std::vector<long int> quantized_input_shape;
  quantized_input_shape.reserve(input.dim());
  for (int i = 0; i < input.dim(); i++)
    quantized_input_shape.push_back(input.size(i));
  std::vector<int64_t> scale_shape;
  scale_shape.reserve(input.dim() - 1);
  int64_t columns = 1;
  for (int i = 1; i < input.dim(); i++) {
    scale_shape.push_back(input.size(i));
    columns *= input.size(i);
  }

  input = input.cuda();
  at::Tensor quantized_input = torch::empty(
      quantized_input_shape,
      torch::dtype(native_dtype)
          .device(torch::kCUDA, at::cuda::current_device())
          .requires_grad(false));
  at::Tensor scales = torch::empty(
      scale_shape,
      torch::dtype(torch::kFloat32)
          .device(torch::kCUDA, at::cuda::current_device())
          .requires_grad(false));
  const auto stream = at::cuda::getCurrentCUDAStream();
  // When input is empty, return empty tensors.
  if (input.numel() == 0) {
    scales.zero_();
    invokeMarkInvalidQuantizeOutputs(
        bs.has_value() ? bs->const_data_ptr<int64_t>() : nullptr,
        input.size(0),
        scale_ub.has_value() ? scale_ub->const_data_ptr<float>() : nullptr,
        nullptr,
        quantized_input.data_ptr(),
        quantized_input.numel(),
        scales.data_ptr<float>(),
        scales.numel(),
        stream);
    return std::vector<at::Tensor>{quantized_input, scales};
  }
  auto* const quantized_input_ptr = quantized_input.data_ptr();
  invokeComputeScalesAndQuantizeMatrixCol(
      quantized_input_ptr,
      reinterpret_cast<float*>(scales.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(input.const_data_ptr()),
      input.numel(),
      columns,
      scale_ub.has_value() ? scale_ub->const_data_ptr<float>() : nullptr,
      stream);
  invokeMarkInvalidQuantizeOutputs(
      bs.has_value() ? bs->const_data_ptr<int64_t>() : nullptr,
      input.size(0),
      scale_ub.has_value() ? scale_ub->const_data_ptr<float>() : nullptr,
      nullptr,
      quantized_input.data_ptr(),
      quantized_input.numel(),
      scales.data_ptr<float>(),
      scales.numel(),
      stream);

  return std::vector<at::Tensor>{quantized_input, scales};
}

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12080)
// cvt.rn.satfinite.e2m1x2.f32 is available on sm_100a, sm_103a, sm_120a and
// sm_121a, and on the SM100 and SM120 family targets (sm_100f, sm_120f).
// Family targets such as the 10.0f used by the CUDA 13 builds define
// __CUDA_ARCH_FAMILY_SPECIFIC__ but not the __CUDA_ARCH_FEAT_SM1xx_ALL
// macros, so checking only the latter compiles the NVFP4 quantize kernel to
// an empty body there.
#if defined(__CUDA_ARCH__) &&                    \
    (defined(__CUDA_ARCH_FEAT_SM100_ALL) ||      \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) ||      \
     defined(__CUDA_ARCH_FEAT_SM121_ALL) ||      \
     (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) &&  \
      ((__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000 && \
        __CUDA_ARCH_FAMILY_SPECIFIC__ < 1100) || \
       (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && \
        __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300))))
#define FBGEMM_NVFP4_CVT_ENABLED
#endif

// Convert 8 float32 values into 8 e2m1 values (represented as one uint32_t).
inline __device__ uint32_t fp32_vec_to_e2m1(float (&array)[8]) {
#if defined(FBGEMM_NVFP4_CVT_ENABLED)
  uint32_t val;
  asm volatile(
      "{\n"
      ".reg .b8 byte0;\n"
      ".reg .b8 byte1;\n"
      ".reg .b8 byte2;\n"
      ".reg .b8 byte3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
      "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
      "}"
      : "=r"(val)
      : "f"(array[0]),
        "f"(array[1]),
        "f"(array[2]),
        "f"(array[3]),
        "f"(array[4]),
        "f"(array[5]),
        "f"(array[6]),
        "f"(array[7]));
  return val;
#else
  return 0;
#endif
}

// Convert 4 float2 values into 8 e2m1 values (represented as one uint32_t).
inline __device__ uint32_t fp32_vec_to_e2m1(float2 (&array)[4]) {
#if defined(FBGEMM_NVFP4_CVT_ENABLED)
  uint32_t val;
  asm volatile(
      "{\n"
      ".reg .b8 byte0;\n"
      ".reg .b8 byte1;\n"
      ".reg .b8 byte2;\n"
      ".reg .b8 byte3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
      "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
      "}"
      : "=r"(val)
      : "f"(array[0].x),
        "f"(array[0].y),
        "f"(array[1].x),
        "f"(array[1].y),
        "f"(array[2].x),
        "f"(array[2].y),
        "f"(array[3].x),
        "f"(array[3].y));
  return val;
#else
  return 0;
#endif
}

// Fast reciprocal.
inline __device__ float reciprocal_approximate_ftz(float a) {
  float b;
  asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
  return b;
}

template <class SFType, int CVT_FP4_NUM_THREADS_PER_SF>
__device__ uint8_t* cvt_quant_to_fp4_get_sf_out_offset(
    int rowIdx,
    int colIdx,
    int numCols,
    SFType* SFout) {
#if defined(FBGEMM_NVFP4_CVT_ENABLED)
  static_assert(
      CVT_FP4_NUM_THREADS_PER_SF == 1 || CVT_FP4_NUM_THREADS_PER_SF == 2);

  // One pair of threads write one SF to global memory.
  // TODO: stage through smem for packed STG.32
  // is it better than STG.8 from 4 threads ?
  if (threadIdx.x % CVT_FP4_NUM_THREADS_PER_SF == 0) {
    // SF vector index (16 elements share one SF in the K dimension).
    int32_t kIdx = colIdx / CVT_FP4_NUM_THREADS_PER_SF;
    int32_t mIdx = rowIdx;

    // SF layout [numMTiles, numKTiles, 32 (mTile), 4 (mTile), 4(kTile)]
    // --> index [mTileIdx, kTileIdx, outerMIdx, innerMIdx, innerKIdx]

    int32_t mTileIdx = mIdx / (32 * 4);
    // SF vector size 16.
    int factor = CVT_FP4_SF_VEC_SIZE * 4;
    int32_t numKTiles = (numCols + factor - 1) / factor;
    int64_t mTileStride = numKTiles * 32 * 4 * 4;

    int32_t kTileIdx = (kIdx / 4);
    int64_t kTileStride = 32 * 4 * 4;

    // M tile layout [32, 4] is column-major.
    int32_t outerMIdx = (mIdx % 32);
    int64_t outerMStride = 4 * 4;

    int32_t innerMIdx = (mIdx % (32 * 4)) / 32;
    int64_t innerMStride = 4;

    int32_t innerKIdx = (kIdx % 4);
    int64_t innerKStride = 1;

    // Compute the global offset.
    int64_t SFOffset = mTileIdx * mTileStride + kTileIdx * kTileStride +
        outerMIdx * outerMStride + innerMIdx * innerMStride +
        innerKIdx * innerKStride;

    return reinterpret_cast<uint8_t*>(SFout) + SFOffset;
  }
#endif
  return nullptr;
}

// Define a 16 bytes packed data type.
template <class Type>
struct PackedVec {
  typename TypeConverter<Type>::Type elts[4];
};

template <>
struct PackedVec<__nv_fp8_e4m3> {
  __nv_fp8x2_e4m3 elts[8];
};

// Quantizes the provided PackedVec into the uint32_t output
template <class Type, bool UE8M0_SF = false>
__device__ uint32_t
cvt_warp_fp16_to_fp4(PackedVec<Type>& vec, float SFScaleVal, uint8_t* SFout) {
#if defined(FBGEMM_NVFP4_CVT_ENABLED)
  // Get absolute maximum values among the local 8 values.
  auto localMax = __habs2(vec.elts[0]);

// Local maximum value.
#pragma unroll
  for (const auto i : c10::irange(1, CVT_FP4_ELTS_PER_THREAD / 2)) {
    localMax = __hmax2(localMax, __habs2(vec.elts[i]));
  }

  // Get the absolute maximum among all 16 values (two threads).
  localMax = __hmax2(__shfl_xor_sync(uint32_t(-1), localMax, 1), localMax);
  // Get the final absolute maximum values.
  float vecMax = float(__hmax(localMax.x, localMax.y));

  // Get the SF (max value of the vector / max value of e2m1).
  // maximum value of e2m1 = 6.0.
  // TODO: use half as compute data type.
  float SFValue = SFScaleVal * (vecMax * reciprocal_approximate_ftz(6.0f));
  // 8 bits representation of the SF.
  uint8_t fp8SFVal;
  // Write the SF to global memory (STG.8).
  if constexpr (UE8M0_SF) {
    // Extract the 8 exponent bits from float32.
    // float 32bits = 1 sign bit + 8 exponent bits + 23 mantissa bits.
    uint32_t tmp = reinterpret_cast<uint32_t&>(SFValue) >> 23;
    fp8SFVal = tmp & 0xff;
    // Convert back to fp32.
    reinterpret_cast<uint32_t&>(SFValue) = tmp << 23;
  } else {
    // Here SFValue is always positive, so E4M3 is the same as UE4M3.
    __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
    reinterpret_cast<__nv_fp8_e4m3&>(fp8SFVal) = tmp;
    // Convert back to fp32.
    SFValue = float(tmp);
  }
  // Get the output scale.
  // Recipe: final_scale = reciprocal(fp32(fp8(SFValue * SFScaleVal))) *
  //                       reciprocal(SFScaleVal))
  float outputScale = SFValue != 0
      ? reciprocal_approximate_ftz(
            SFValue * reciprocal_approximate_ftz(SFScaleVal))
      : 0.0f;

  if (SFout) {
    // Write the SF to global memory (STG.8).
    *SFout = fp8SFVal;
  }

  // Convert the input to float.
  float2 fp2Vals[CVT_FP4_ELTS_PER_THREAD / 2];

#pragma unroll
  for (const auto i : c10::irange(CVT_FP4_ELTS_PER_THREAD / 2)) {
    if constexpr (std::is_same_v<Type, half>) {
      fp2Vals[i] = __half22float2(vec.elts[i]);
    } else {
      fp2Vals[i] = __bfloat1622float2(vec.elts[i]);
    }
    fp2Vals[i].x *= outputScale;
    fp2Vals[i].y *= outputScale;
  }

  // Convert to e2m1 values.
  uint32_t e2m1Vec = fp32_vec_to_e2m1(fp2Vals);

  // Write the e2m1 values to global memory.
  return e2m1Vec;
#else
  return 0;
#endif
}

// Use UE4M3 by default.
template <class Type, bool UE8M0_SF = false>
__global__ void
#if defined(FBGEMM_NVFP4_CVT_ENABLED)
__launch_bounds__(512, 4) cvt_fp16_to_fp4(
#else
cvt_fp16_to_fp4(
#endif
    int32_t numRows,
    int32_t numCols,
    Type const* in,
    float const* SFScale,
    uint32_t* out,
    uint32_t* SFout) {
#if defined(FBGEMM_NVFP4_CVT_ENABLED)
  using PackedVec = PackedVec<Type>;
  static constexpr int CVT_FP4_NUM_THREADS_PER_SF =
      (CVT_FP4_SF_VEC_SIZE / CVT_FP4_ELTS_PER_THREAD);
  static_assert(
      sizeof(PackedVec) == sizeof(Type) * CVT_FP4_ELTS_PER_THREAD,
      "Vec size is not matched.");

  // Get the global scaling factor, which will be applied to the SF.
  // Note SFScale is the same as next GEMM's alpha, which is
  // (448.f / (Alpha_A / 6.f)).
  float const SFScaleVal = SFScale == nullptr ? 1.0f : SFScale[0];

  // Input tensor row/col loops.
  for (int64_t rowIdx = blockIdx.x; rowIdx < numRows; rowIdx += gridDim.x) {
    for (int64_t colIdx = threadIdx.x;
         colIdx < numCols / CVT_FP4_ELTS_PER_THREAD;
         colIdx += blockDim.x) {
      int64_t inOffset = rowIdx * (numCols / CVT_FP4_ELTS_PER_THREAD) + colIdx;
      PackedVec in_vec = reinterpret_cast<PackedVec const*>(in)[inOffset];
      // Get the output tensor offset.
      // Same as inOffset because 8 elements are packed into one uint32_t.
      int64_t outOffset = inOffset;
      auto& out_pos = out[outOffset];

      auto sf_out = cvt_quant_to_fp4_get_sf_out_offset<
          uint32_t,
          CVT_FP4_NUM_THREADS_PER_SF>(rowIdx, colIdx, numCols, SFout);

      out_pos =
          cvt_warp_fp16_to_fp4<Type, UE8M0_SF>(in_vec, SFScaleVal, sf_out);
    }
  }
#elif defined(__CUDA_ARCH__)
  // Built for a target without cvt.rn.satfinite.e2m1x2.f32, such as plain
  // sm_100 or sm_120 rather than sm_100a/f or sm_120a/f: fail instead of
  // returning without writing the output.
  __trap();
#endif
}

template <typename T>
void invokeFP4Quantization(
    int m,
    int n,
    T const* input,
    float const* SFScale,
    int64_t* output,
    int32_t* SFOuput,
    bool useUE8M0,
    int multiProcessorCount,
    c10::cuda::CUDAStream stream) {
  // Grid, Block size.
  // Each thread converts 8 values.
  dim3 block(std::min(int(n / ELTS_PER_THREAD), 512));
  // Get number of blocks per SM (assume we can fully utilize the SM).
  int const numBlocksPerSM = 2048 / block.x;
  dim3 grid(std::min(int(m), multiProcessorCount * numBlocksPerSM));

  // Launch the cvt kernel.
  if (useUE8M0) {
    FBGEMM_LAUNCH_KERNEL(
        (cvt_fp16_to_fp4<T, true>),
        grid,
        block,
        0,
        stream,
        m,
        n,
        input,
        SFScale,
        reinterpret_cast<uint32_t*>(output),
        reinterpret_cast<uint32_t*>(SFOuput));
  } else {
    FBGEMM_LAUNCH_KERNEL(
        (cvt_fp16_to_fp4<T, false>),
        grid,
        block,
        0,
        stream,
        m,
        n,
        input,
        SFScale,
        reinterpret_cast<uint32_t*>(output),
        reinterpret_cast<uint32_t*>(SFOuput));
  }
}

// Instantiate the function.
template void invokeFP4Quantization(
    int m,
    int n,
    half const* input,
    float const* SFScale,
    int64_t* output,
    int32_t* SFOuput,
    bool useUE8M0,
    int multiProcessorCount,
    c10::cuda::CUDAStream stream);

template void invokeFP4Quantization(
    int m,
    int n,
    __nv_bfloat16 const* input,
    float const* SFScale,
    int64_t* output,
    int32_t* SFOuput,
    bool useUE8M0,
    int multiProcessorCount,
    c10::cuda::CUDAStream stream);

int64_t get_device_attribute(int64_t attribute, int64_t device_id) {
  // Return the cached value on subsequent calls
  static int value = [=]() {
    int device = static_cast<int>(device_id);
    if (device < 0) {
      CUDA_CHECK(cudaGetDevice(&device));
    }
    int value;
    CUDA_CHECK(cudaDeviceGetAttribute(
        &value, static_cast<cudaDeviceAttr>(attribute), device));
    return static_cast<int>(value);
  }();

  return value;
}

#ifdef __CUDA_ARCH__
#define CONSTANT __constant__
#else
#define CONSTANT static
#endif
CONSTANT float e2m1_table_values[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
CONSTANT float e2m1_table_bounds[7] = {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5};

__device__ __host__ __inline__ float quantize_amax_e4m3(const float x) {
  return static_cast<float>(static_cast<__nv_fp8_e4m3>(x));
}

// Compute scaling factor.
__device__ __host__ __inline__ void
compute_scale(float& scale, float& inv_scale, const float amax) {
  if (amax == 0 || isinf(amax) || isnan(amax)) {
    scale = 1.f;
    inv_scale = 1.f;
  } else {
    const float emax = 6.f; // maxbound for E2M1 quantized block elements
    scale = emax / amax;
    inv_scale = quantize_amax_e4m3(1. / scale);
    scale = 1. / inv_scale;
  }
}

__device__ __host__ __inline__ void compute_scale_with_global(
    float& scale,
    float& inv_scale,
    const float global_amax,
    const float local_amax) {
  bool local_amax_invalid =
      local_amax == 0 || isinf(local_amax) || isnan(local_amax);
  bool global_amax_invalid =
      global_amax == 0 || isinf(global_amax) || isnan(global_amax);
  if (local_amax_invalid || global_amax_invalid) {
    scale = 1.f;
    inv_scale = 1.f;
  } else {
    const float elem_format_max =
        6.f; // maxbound for E2M1 quantized block elements
    const float scale_format_max =
        448.f; // maxbound for E4M3 quantized block scale

    const float local_unscale = local_amax / elem_format_max;
    // Note: if elem_format_max / global_amax > 1 and scale_format_max
    // is close to FLT_MAX, we can overflow here, WAR is to just do these
    // few calculations in double.
    const double two_level_scale =
        static_cast<double>(scale_format_max) * (elem_format_max / global_amax);

    const double local_unscale_q =
        quantize_amax_e4m3(
            static_cast<float>(local_unscale * two_level_scale)) /
        two_level_scale;
    double eps = FLT_MIN;
    scale = 1. / (local_unscale_q + eps);
    inv_scale = static_cast<float>(local_unscale_q);
  }
}

template <int THREAD_X, int THREAD_Y = 4>
__device__ float compute_max_block(
    const float x,
    const int block_size,
    const float clamp = FLT_MAX) {
  float xabs = fabsf(x);
  xabs = (xabs > clamp) ? clamp : xabs;

  typedef cub::BlockReduce<float, THREAD_X> BlockReduce;

  __shared__ typename BlockReduce::TempStorage temp_storage[THREAD_Y];

  float amax =
      BlockReduce(temp_storage[threadIdx.y]).Reduce(xabs, Max<float>());

  __shared__ float amax_smem[THREAD_Y];
  if (threadIdx.x == 0)
    amax_smem[threadIdx.y] = amax;

  __syncthreads();

  return amax_smem[threadIdx.y];
}

template <int THREAD_Y>
__device__ float compute_max_warp(
    const float x,
    const int block_size,
    const float clamp = FLT_MAX) {
  float xabs = fabsf(x);
  xabs = (xabs > clamp) ? clamp : xabs;

  typedef cub::WarpReduce<float> WarpReduce;
  __shared__ typename WarpReduce::TempStorage temp_storage[THREAD_Y];

  float amax = WarpReduce(temp_storage[threadIdx.y]).Reduce(xabs, Max<float>());
  amax = __shfl_sync(0xffffffff, amax, 0);
  return amax;
}

template <int THREAD_X, int THREAD_Y>
__device__ float
compute_max(const float x, const int block_size, const float clamp = FLT_MAX) {
  if (THREAD_X == 32) {
    return compute_max_warp<THREAD_Y>(x, block_size, clamp);
  } else {
    return compute_max_block<THREAD_X, THREAD_Y>(x, block_size, clamp);
  }
}

// Rounding function. Round to nearest, ties to even
__device__ __host__ __inline__ float
round_to_even(float x, const float* values, const float* bounds, int n) {
  // Within current bounds.
  for (const auto i : c10::irange(n - 1)) {
    // If less than tie, round down
    if (x < bounds[i]) {
      return values[i];
    }
    // If equals to tie, round to representable value that has 0 in lsb of
    // the mantissa
    if (x == bounds[i]) {
      // Since lsb alternates between 0 and 1, we can round down
      // if the index is even, and round up if the index is odd
      if (i % 2 == 0) {
        return values[i];
      } else
        return values[i + 1];
    }
  }
  // Max bounds.
  return values[n - 1];
}

// Encoding function.
// (1) Saturate when x > maxnorm (no infs or nans).
// (2) Rounding.
__device__ __host__ __inline__ float
encode(float x, const int n, const float* values, const float* bounds) {
  float sign;
  if (x < 0.f) {
    sign = -1.f;
    x = -x;
  } else {
    sign = 1.f;
  }
  // Encoding table for 4-bit formats.
  // Saturate infs and nans.
  if (isinf(x) || isnan(x)) {
    return sign * values[n - 1];
  }

  // Round.
  float value = round_to_even(x, values, bounds, n);

  return value * sign;
}

static __device__ __host__ __inline__ float
quantize(const float x, const float scale, const float unscale) {
  //  Get the sign.
  int sign;
  if (x < 0.0) {
    sign = -1;
  }
  if (x > 0.0) {
    sign = 1;
  }
  // Absolute value of x.
  float xabs = fabsf(x);
  // Scale.
  xabs = xabs * scale;
  // Quantize.
  xabs = encode(xabs, 8, e2m1_table_values, e2m1_table_bounds);
  // Unscale.
  xabs = xabs * unscale;

  // Apply sign.
  return sign * xabs;
}

template <typename T, int THREAD_X, int THREAD_Y>
__global__ void compute_amax_and_quantize_kernel(
    const T* x,
    T* y,
    const int64_t n,
    const int blocksize,
    const float* global_amax = nullptr) {
  // map thread -> element
  const uint64_t block_idx = (uint64_t)blockIdx.x * blockDim.y;
  const auto thread_id = threadIdx.x;
  const auto warp_id = threadIdx.y;
  const int64_t idx = (block_idx + warp_id) * blocksize + thread_id;

  // Do NOT early-return for out-of-range threads: compute_max() below uses a
  // block-wide cub::BlockReduce + __syncthreads() that every thread must reach,
  // otherwise the block deadlocks on ROCm/AMD. Mask the work with `active`.
  const bool active = idx < n;

  float scale = 1.f, unscale = 1.f;

  // Inactive lanes feed 0 into the fabsf-max reduction (neutral).
  float thread_val = active ? static_cast<float>(x[idx]) : 0.0f;
  float block_amax = compute_max<THREAD_X, THREAD_Y>(thread_val, blocksize);

  if (global_amax) {
    float global_amax_val = global_amax[0];
    compute_scale_with_global(scale, unscale, global_amax_val, block_amax);
  } else {
    compute_scale(scale, unscale, block_amax);
  }

  if (active) {
    y[idx] = quantize(thread_val, scale, unscale);
  }
}

int ceil_div(const int a, const int b) {
  return (a + b - 1) / b;
}

void fp4_fused_amax_quantize(
    __nv_bfloat16* const y,
    float const* const global_amax_ptr,
    __nv_bfloat16 const* const x,
    const int64_t numel,
    const int blocksize,
    const c10::cuda::CUDAStream stream) {
  const int blocks_per_cta = 4;

  const dim3 block(blocksize, blocks_per_cta);
  const int blocks = ceil_div(numel, blocksize * blocks_per_cta);

  FBGEMM_LAUNCH_KERNEL(
      (compute_amax_and_quantize_kernel<__nv_bfloat16, 16, 4>),
      blocks,
      block,
      0,
      stream,
      x,
      y,
      numel,
      blocksize,
      global_amax_ptr);
}

template <typename T_S, typename T_W>
__global__ void computeFP4GlobalAmax(
    T_S* const quant_ptr,
    const T_W* const weights,
    const int64_t size,
    const int64_t n,
    const int64_t total_elements_per_slice,
    const int64_t* bs,
    const float* scale_ub) {
  float max = 0.f;
  int64_t numel_scale = size;
  if (total_elements_per_slice != -1 && bs != nullptr) {
    numel_scale = size / total_elements_per_slice * (*bs);
  }
  for (int64_t i = threadIdx.x + blockIdx.x * blockDim.x; i < numel_scale;
       i += (size_t)gridDim.x * blockDim.x) {
    auto val = fabs(static_cast<float>(weights[i]));
    max = max > val ? max : val;
  }
  max = blockReduceMax<float>(max);
  if (threadIdx.x == 0) {
    auto bounded_max = max;
    if (scale_ub != nullptr) {
      bounded_max = std::min(max, *scale_ub);
    }

    atomicMaxExtd(quant_ptr, bounded_max);
  }
}

template <typename T_S, typename T_IN>
void invokeComputeFP4GlobalAmax(
    T_S* const quant_ptr,
    const T_IN* const input,
    const int64_t numel,
    const int64_t lda,
    const int64_t total_elements_per_slice,
    const int64_t* bs,
    const float* scale_ub,
    const c10::cuda::CUDAStream stream) {
  constexpr dim3 block(1024);
  constexpr dim3 grid(1024);
  int64_t numel_scale = numel;
  C10_CUDA_CHECK(cudaMemsetAsync(quant_ptr, 0, sizeof(T_S), stream));
  FBGEMM_LAUNCH_KERNEL(
      (computeFP4GlobalAmax<T_S, T_IN>),
      grid,
      block,
      0,
      stream,
      quant_ptr,
      input,
      numel_scale,
      lda,
      total_elements_per_slice,
      bs,
      scale_ub);
}

std::vector<at::Tensor> fake_quantize_nvfp4_per_tensor(
    at::Tensor input,
    std::optional<at::Tensor> static_scales, // static scale is optional
    std::optional<at::Tensor> bs, // batch size
    std::optional<at::Tensor> scale_ub) // scale upperbound)
{
  TORCH_CHECK(input.numel() != 0, "input should not be empty tensor");
  TORCH_CHECK(
      input.dim() >= 2,
      "Invalid dim. The dim of input should be greater than or equal to 2");
  auto _st = input.scalar_type();
  TORCH_CHECK(_st == torch::kBFloat16, "Invalid datatype. input must be BF16");
  std::vector<long int> quantized_input_shape;
  quantized_input_shape.reserve(input.dim());
  for (int i = 0; i < input.dim(); i++) {
    quantized_input_shape.push_back(input.size(i));
  }
  std::vector<long int> scale_shape = {1};
  input = input.cuda();
  at::Tensor quantized_input = torch::empty(
      quantized_input_shape,
      torch::dtype(torch::kBFloat16)
          .device(torch::kCUDA, at::cuda::current_device())
          .requires_grad(false));
  at::Tensor scales;
  if (!static_scales.has_value()) {
    scales = torch::empty(
        scale_shape,
        torch::dtype(torch::kFloat32)
            .device(torch::kCUDA, at::cuda::current_device())
            .requires_grad(false));
  } else {
    scales = static_scales.value();
  }
  auto* const quantized_input_ptr =
      reinterpret_cast<__nv_bfloat16*>(quantized_input.data_ptr());
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (bs.has_value()) {
    int64_t total_elements_per_slice = quantized_input_shape[0];
    for (int i = 1; i < input.dim() - 1; i++) {
      total_elements_per_slice =
          total_elements_per_slice * quantized_input_shape[i];
    }
    if (!static_scales.has_value()) {
      invokeComputeFP4GlobalAmax(
          reinterpret_cast<float*>(scales.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(input.const_data_ptr()),
          input.numel(),
          input.size(-1),
          total_elements_per_slice,
          reinterpret_cast<int64_t*>(bs.value().data_ptr()),
          scale_ub.has_value()
              ? reinterpret_cast<float*>(scale_ub.value().data_ptr())
              : nullptr,
          stream);
    }
    fp4_fused_amax_quantize(
        quantized_input_ptr,
        reinterpret_cast<const float*>(scales.const_data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(input.const_data_ptr()),
        input.numel(),
        16,
        stream);
  } else {
    if (!static_scales.has_value()) {
      invokeComputeFP4GlobalAmax(
          reinterpret_cast<float*>(scales.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(input.const_data_ptr()),
          input.numel(),
          input.size(-1),
          -1,
          nullptr,
          scale_ub.has_value()
              ? reinterpret_cast<float*>(scale_ub.value().data_ptr())
              : nullptr,
          stream);
    }
    fp4_fused_amax_quantize(
        quantized_input_ptr,
        reinterpret_cast<const float*>(scales.const_data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(input.const_data_ptr()),
        input.numel(),
        16,
        stream);
  }
  return std::vector<at::Tensor>{quantized_input, scales};
}

// This is originally from
// https://github.com/vllm-project/vllm/blob/7fcc4223dca53ea1531093cbbfcf59ddfea1800d/csrc/quantization/fp4/nvfp4_quant_kernels.cu
void scaled_fp4_quant(
    at::Tensor const& output,
    at::Tensor const& input,
    at::Tensor const& output_sf,
    at::Tensor const& input_sf) {
  int32_t m = input.size(0);
  int32_t n = input.size(1);

  TORCH_CHECK(n % 16 == 0, "The N dimension must be multiple of 16.");
  // The kernel body is only compiled for the SM100 and SM120 families (see
  // FBGEMM_NVFP4_CVT_ENABLED); on other GPUs it would trap.
  const auto* prop = at::cuda::getDeviceProperties(input.get_device());
  TORCH_CHECK(
      prop->major == 10 || prop->major == 12,
      "scaled_fp4_quant requires an SM100- or SM120-family GPU (sm_10x or "
      "sm_12x), got sm_",
      prop->major,
      prop->minor);

  int multiProcessorCount =
      get_device_attribute(cudaDevAttrMultiProcessorCount, -1);

  auto input_sf_ptr = static_cast<float const*>(input_sf.const_data_ptr());
  auto sf_out = static_cast<int32_t*>(output_sf.data_ptr());
  auto output_ptr = static_cast<int64_t*>(output.mutable_data_ptr());
  at::cuda::CUDAGuard device_guard{(char)input.get_device()};
  // Launch on the caller's stream so that the kernel is ordered after the
  // producer of `input` and before the consumers of `output`.
  auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

  // We don't support e8m0 scales at this moment.
  bool useUE8M0 = false;

  switch (input.scalar_type()) {
    case torch::kHalf: {
      auto input_ptr = reinterpret_cast<half const*>(input.const_data_ptr());
      invokeFP4Quantization(
          m,
          n,
          input_ptr,
          input_sf_ptr,
          output_ptr,
          sf_out,
          useUE8M0,
          multiProcessorCount,
          stream);
      break;
    }
    case torch::kBFloat16: {
      auto input_ptr =
          reinterpret_cast<__nv_bfloat16 const*>(input.const_data_ptr());
      invokeFP4Quantization(
          m,
          n,
          input_ptr,
          input_sf_ptr,
          output_ptr,
          sf_out,
          useUE8M0,
          multiProcessorCount,
          stream);
      break;
    }
    default: {
      std::cerr << "Observing: " << input.scalar_type()
                << " for the input datatype which is invalid";
      throw std::runtime_error(
          "Unsupported input data type for quantize_to_fp4.");
    }
  }
}
#else
void scaled_fp4_quant(
    [[maybe_unused]] at::Tensor const& output,
    [[maybe_unused]] at::Tensor const& input,
    [[maybe_unused]] at::Tensor const& output_sf,
    [[maybe_unused]] at::Tensor const& input_sf) {
  throw std::runtime_error(
      "CUDA version is older than 12.8"); // requires CUDA>=12.8
}
std::vector<at::Tensor> fake_quantize_nvfp4_per_tensor(
    [[maybe_unused]] at::Tensor input,
    [[maybe_unused]] std::optional<at::Tensor>
        static_scales, // static scale is optional
    [[maybe_unused]] std::optional<at::Tensor> bs, // batch size
    [[maybe_unused]] std::optional<at::Tensor> scale_ub) // scale upperbound)
{
  throw std::runtime_error(
      "CUDA version is older than 12.8"); // requires CUDA>=12.8
}
#endif

#else
std::vector<at::Tensor> quantize_fp8_per_tensor(
    [[maybe_unused]] at::Tensor input,
    [[maybe_unused]] std::optional<at::Tensor> bs, // batch size
    [[maybe_unused]] std::optional<at::Tensor> scale_ub,
    [[maybe_unused]] bool stochastic_rounding,
    [[maybe_unused]] std::optional<c10::ScalarType>
        output_dtype) { // scale upperbound
  throw std::runtime_error(
      "CUDA version is older than 12.0"); // requires CUDA>=12
}

std::vector<at::Tensor> quantize_fp8_per_row(
    [[maybe_unused]] at::Tensor input,
    [[maybe_unused]] std::optional<at::Tensor> bs, // batch size
    [[maybe_unused]] std::optional<at::Tensor> scale_ub, // scale upperbound
    [[maybe_unused]] std::optional<c10::ScalarType> output_dtype,
    [[maybe_unused]] bool stochastic_rounding) { // quantization type
  throw std::runtime_error(
      "CUDA version is older than 12.0"); // requires CUDA>=12
}

at::Tensor quantize_fp8_per_tensor_fixed_scale(
    [[maybe_unused]] at::Tensor input,
    [[maybe_unused]] at::Tensor scale,
    [[maybe_unused]] std::optional<at::Tensor> bs,
    [[maybe_unused]] bool stochastic_rounding) { // batch size
  throw std::runtime_error(
      "CUDA version is older than 12.0"); // requires CUDA>=12
}

at::Tensor get_fp8_per_tensor_scale(
    [[maybe_unused]] at::Tensor input,
    [[maybe_unused]] std::optional<at::Tensor> bs, // batch size
    [[maybe_unused]] std::optional<at::Tensor> scale_ub) { // scale upperbound
  throw std::runtime_error(
      "CUDA version is older than 12.0"); // requires CUDA>=12
}

std::vector<at::Tensor> quantize_fp8_per_col(
    [[maybe_unused]] at::Tensor input,
    [[maybe_unused]] std::optional<at::Tensor> bs, // batch size
    [[maybe_unused]] std::optional<at::Tensor> scale_ub,
    [[maybe_unused]] std::optional<c10::ScalarType>
        output_dtype) { // scale upperbound
  throw std::runtime_error(
      "CUDA version is older than 12.0"); // requires CUDA>=12
}

void scaled_fp4_quant(
    [[maybe_unused]] at::Tensor const& output,
    [[maybe_unused]] at::Tensor const& input,
    [[maybe_unused]] at::Tensor const& output_sf,
    [[maybe_unused]] at::Tensor const& input_sf) {
  throw std::runtime_error(
      "CUDA version is older than 12.8"); // requires CUDA>=12.8
}
std::vector<at::Tensor> fake_quantize_nvfp4_per_tensor(
    [[maybe_unused]] at::Tensor input,
    [[maybe_unused]] std::optional<at::Tensor>
        static_scales, // static scale is optional
    [[maybe_unused]] std::optional<at::Tensor> bs, // batch size
    [[maybe_unused]] std::optional<at::Tensor> scale_ub) // scale upperbound)
{
  throw std::runtime_error(
      "CUDA version is older than 12.8"); // requires CUDA>=12.8
}

#endif
} // namespace fbgemm_gpu
