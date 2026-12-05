/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// clang-format off

{%- set mdesc =  "dense" if dense else ("ssd" if ssd else "split") %}

{%- set locs_or_addrs_tensor = "ssd_row_addrs" if ssd else "lxu_cache_locations" %}
{%- set locs_or_addrs_type = "int64_t" if ssd else "int32_t" %}
{%- set locs_or_addrs_idx = "row_idx" if ssd else "cache_idx" %}
{%- set supports_chunked = not dense and not ssd %}

////////////////////////////////////////////////////////////////////////////////
// Required for op registrations
////////////////////////////////////////////////////////////////////////////////
#include "fbgemm_gpu/embedding_forward_template_helpers.cuh"
#include "fbgemm_gpu/utils/cuda_utilities.cuh"
#include "fbgemm_gpu/utils/ops_utils.h"
#include "fbgemm_gpu/utils/tensor_utils.h"
#include "fbgemm_gpu/utils/assert_macros.h"
#include "fbgemm_gpu/utils/kernel_launcher.cuh"

{%- if is_rocm %}
#include "fbgemm_gpu/rocm/cdna_guard.h"
{%- endif %}

using Tensor = at::Tensor;
using namespace fbgemm_gpu;

{%- if has_wave64 %}
#define DISPATCH_NON_VEC_BLOCKING_KERNEL_WAVE64(MAX_D, ...) \
  [&] {                                                     \
    {{
       dispatch_non_vec_blocking_kernel(
           items_per_wave64,
           fixed_max_vecs_per_thread["backward_indice_weights"],
           use_subwarp_shuffle=False,
       )
    -}}
  }()
#define DISPATCH_VEC_BLOCKING_KERNEL_WAVE64(MAX_D, ...) \
  [&] {                                                 \
    {{
       dispatch_vec_blocking_kernel(
           items_per_wave64,
           fixed_max_vecs_per_thread["backward_indice_weights"],
       )
    -}}
  }()
{%- endif %}

{%- if has_wave32 %}
#define DISPATCH_NON_VEC_BLOCKING_KERNEL_WAVE32(MAX_D, ...) \
  [&] {                                                     \
    {{
       dispatch_non_vec_blocking_kernel(
           items_per_wave32,
           fixed_max_vecs_per_thread["backward_indice_weights"],
           use_subwarp_shuffle=False,
       )
    -}}
  }()
#define DISPATCH_VEC_BLOCKING_KERNEL_WAVE32(MAX_D, ...) \
  [&] {                                                 \
    {{
       dispatch_vec_blocking_kernel(
           items_per_wave32,
           fixed_max_vecs_per_thread["backward_indice_weights"],
       )
    -}}
  }()
{%- endif %}

#define DISPATCH_NON_VEC_BLOCKING_KERNEL(MAX_D, ...) \
  [&] {                                              \
{%- if has_wave32 and has_wave64 %}
    if (kWarpSizeHost() == 64) {                                                 \
      return DISPATCH_NON_VEC_BLOCKING_KERNEL_WAVE64(MAX_D, __VA_ARGS__);      \
    } else {                                                                   \
      return DISPATCH_NON_VEC_BLOCKING_KERNEL_WAVE32(MAX_D, __VA_ARGS__);      \
    }                                                                          \
{%- elif has_wave64 %}
    return DISPATCH_NON_VEC_BLOCKING_KERNEL_WAVE64(MAX_D, __VA_ARGS__);        \
{%- else %}
    return DISPATCH_NON_VEC_BLOCKING_KERNEL_WAVE32(MAX_D, __VA_ARGS__);        \
{%- endif %}
  }()

#define DISPATCH_VEC_BLOCKING_KERNEL(MAX_D, ...)     \
  [&] {                                              \
{%- if has_wave32 and has_wave64 %}
    if (kWarpSizeHost() == 64) {                                                 \
      return DISPATCH_VEC_BLOCKING_KERNEL_WAVE64(MAX_D, __VA_ARGS__);          \
    } else {                                                                   \
      return DISPATCH_VEC_BLOCKING_KERNEL_WAVE32(MAX_D, __VA_ARGS__);          \
    }                                                                          \
{%- elif has_wave64 %}
    return DISPATCH_VEC_BLOCKING_KERNEL_WAVE64(MAX_D, __VA_ARGS__);            \
{%- else %}
    return DISPATCH_VEC_BLOCKING_KERNEL_WAVE32(MAX_D, __VA_ARGS__);            \
{%- endif %}
  }()

{%- for vbe in ([True, False]) %}
{%- set vdesc = "_vbe" if vbe else "" %}

{#-
  /* Generate different kernels for different kUseVecBlocking using Jinja
     instead of using C++ template because the kernel is sensitive to the
     number of registers. Introducing new variables into the kernel can
     increase the number of registers and reduce the kernel occupancy which can
     result in kernel slowdown
   */
#}
{%- for use_vec_blocking in [True, False] %}
{%- set vbdesc = "vec_blocking_" if use_vec_blocking else "" %}

// TODO: optimization to use multiple warps per row.
template <
  typename emb_t,
  typename grad_t,
  typename cache_t,
  typename index_t,
  int32_t kFixedMaxVecsPerThread
>
__global__ __launch_bounds__(kForwardMaxThreads) void
{{ mdesc }}_embedding_codegen_grad_indice_weights{{ vdesc }}_{{ vbdesc }}kernel(
    // [\sum_t E_t x D_t]
    const pta::PackedTensorAccessor64<grad_t, 2, at::RestrictPtrTraits> grad_output,
    pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> dev_weights,
    {%- if not dense %}
    pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> uvm_weights,
    pta::PackedTensorAccessor64<cache_t, 2, at::RestrictPtrTraits> lxu_cache_weights{{ " [[maybe_unused]]" if ssd else "" }},
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> weights_placements,
    {%- endif %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> weights_offsets,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> D_offsets,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> indices, // [N = \sum_{b,t} L_{b,t} total indices, i.e. flattened [B][T][L]
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> offsets, // [B x T + 1]
    {%- if not dense %}
    const pta::PackedTensorAccessor32<{{ locs_or_addrs_type }}, 1, at::RestrictPtrTraits> {{ locs_or_addrs_tensor }},
    {%- endif %}
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> feature_requires_grad, // [T],
    pta::PackedTensorAccessor32<at::acc_type<cache_t, true>, 1, at::RestrictPtrTraits> grad_indice_weights,
    {%- if vbe %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> row_grad_offsets,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> b_t_map,
    const int32_t info_B_num_bits,
    const uint32_t info_B_mask
    {%- else %}
    FixedDivisor fd_B
    {%- endif %}
    ) {
    constexpr int32_t kVecWidth = 4;
    [[maybe_unused]] int error_code = 0;
    [[maybe_unused]] int64_t error_value = 0;

    // On ROCm the launch caps the grid to stay within the HIP 2^32
    // threads-per-launch limit, so we grid-stride to cover the full workload.
    // On CUDA the grid is not capped and the loop body runs once per warp.
#ifdef USE_ROCM
    for (auto b_t = blockIdx.x * blockDim.y + threadIdx.y;
         b_t < static_cast<uint32_t>(offsets.size(0) - 1);
         b_t += blockDim.y * gridDim.x) {
#else
    auto b_t = blockIdx.x * blockDim.y + threadIdx.y;
    if (b_t >= static_cast<uint32_t>(offsets.size(0) - 1)) {
        return;
    }
#endif

    int32_t t;
    [[maybe_unused]] int32_t b;

    {%- if vbe %}
    const auto info = reinterpret_cast<const uint32_t*>(&b_t_map[b_t])[0];
    reinterpret_cast<uint32_t*>(&t)[0] = info >> info_B_num_bits;
    reinterpret_cast<uint32_t*>(&b)[0] = info & info_B_mask;
    {%- else %}
    fd_B.DivMod(b_t, &t, &b);
    {%- endif %}

    const auto weights_offset = weights_offsets[t];
    const auto D_start = D_offsets[t];
    const auto D_end = D_offsets[t + 1];
    const auto D = D_end - D_start;
    auto D_emb = D;
    if constexpr (std::is_same_v<emb_t, uint8_t>) {
      D_emb += kINT8QparamsBytes;
    }
    const auto indices_start = offsets[b_t];
    const auto indices_end = offsets[b_t + 1];
    const auto L = indices_end - indices_start;
    if (feature_requires_grad.size(0) > 0 && !feature_requires_grad[t]) {
        // If the table does not require gradient computation, we set the gradient to zero.
        for (auto l_start = 0; l_start < L; l_start += kWarpSize) {
            auto l = l_start + threadIdx.x;
            if (static_cast<decltype(l + L)>(l) < static_cast<decltype(l + L)>(L)) {
                grad_indice_weights[indices_start + l] = 0.0;
            }
        }
        // This b_t has no gradient to compute; move on to the next strided warp.
#ifdef USE_ROCM
        continue;
#else
        return;
#endif
    }

    emb_t* __restrict__ weights;
    {%- if not ssd %}
    overflow_safe_int_t weights_numel;
    {%- endif %}
    {%- if not dense %}
    const auto placement = static_cast<PlacementType>(weights_placements[t]);
    if (placement == PlacementType::DEVICE) {
        {%- if supports_chunked %}
        weights = tbe_weights_table_ptr(&dev_weights[0], weights_offset);
        {%- else %}
        weights = &dev_weights[weights_offset];
        {%- endif %}
        {%- if not ssd %}
        weights_numel = dev_weights.size(0) - weights_offset;
        {%- endif %}
    } else {
        weights = &uvm_weights[weights_offset];
        {%- if not ssd %}
        weights_numel = uvm_weights.size(0) - weights_offset;
        {%- endif %}
    }
    {%- else %}
    weights = &dev_weights[weights_offset];
    {%- if not ssd %}
    weights_numel = dev_weights.size(0) - weights_offset;
    {%- endif %}
    {%- endif %}

    {%- if vbe %}
    const grad_t* grad_output_ = &grad_output[0][row_grad_offsets[b_t]];
    {%- else %}
    const grad_t* grad_output_ = &grad_output[b][D_start];
    {%- endif %}

    Vec4TAcc<cache_t> grad_out[kFixedMaxVecsPerThread];

    {%- if use_vec_blocking %}
    const int32_t num_vecs = div_round_up(D, kWarpSize * kVecWidth);
    for (int32_t vec_start = 0;
         vec_start < num_vecs;
         vec_start += kFixedMaxVecsPerThread) {
        {%- set d = "(kWarpSize * (vec + vec_start) + threadIdx.x) * kVecWidth" %}
    {%- else %}
        {%- set d = "(kWarpSize * vec + threadIdx.x) * kVecWidth" %}
    {%- endif %} {# /* if use_vec_blocking */ #}

        // Load gradients
        // TODO: Maybe using a combination of shared memory and registers is
        // better for performance
        #pragma unroll kFixedMaxVecsPerThread
        for (int32_t vec = 0; vec < kFixedMaxVecsPerThread && {{ d }} < static_cast<uint32_t>(D); ++vec) {
            const int32_t d = {{ d }};
            Vec4TAcc<grad_t> go(grad_output_ + d);
            grad_out[vec] = go;
        }

        for (int32_t l_start = 0; l_start < L; l_start += kWarpSize) {
            auto l = l_start + threadIdx.x;
            {%- if supports_chunked %}
            const bool in_range =
                static_cast<decltype(l + L)>(l) < static_cast<decltype(l + L)>(L);
            const overflow_safe_int_t idx = in_range ? indices[indices_start + l] : 0;
            if (weights_offset < 0) {
                // Chunked tables check the row before reading its chunk offset
                FBGEMM_KERNEL_ERROR_CHECK(
                    3, idx >= 0 && idx < tbe_chunked_table_rows(weights_offset), idx
                )
            }
            const auto offset_idx = in_range
                ? tbe_weights_row_rel_offset(weights_offset, idx, D_emb)
                : 0;
            {%- else %}
            const auto offset_idx = static_cast<decltype(l + L)>(l) < static_cast<decltype(l + L)>(L)
                ? (static_cast<overflow_safe_int_t>(indices[indices_start + l]) * D_emb)
                : 0;
            {%- endif %}
            {%- if not dense %}
            const auto {{ locs_or_addrs_idx }} =
                (placement == PlacementType::MANAGED_CACHING && static_cast<decltype(l + L)>(l) < static_cast<decltype(l + L)>(L))
                    ? {{ locs_or_addrs_tensor }}[indices_start + l] : 0;
            {%- endif %}

            {%- if not ssd %}
            {%- if supports_chunked %}
            if (weights_offset >= 0) {
            {%- endif %}
            FBGEMM_KERNEL_ERROR_CHECK(
                1, offset_idx >= 0 && offset_idx < weights_numel, offset_idx
            )
            FBGEMM_KERNEL_ERROR_CHECK(
                2, offset_idx + D_emb <= weights_numel, offset_idx
            )
            {%- if supports_chunked %}
            }
            {%- endif %}
            {%- endif %}
            int32_t j = 0;
            {%- if is_rocm and not ssd and not dense and not use_vec_blocking and not vbe %}
            // Currently for split_embedding_codegen_grad_indice_weights_kernel only
            if (placement != PlacementType::MANAGED_CACHING) {
                for (; j < kWarpSize && l_start + j + 3 < L; j += 4) {
                    const auto offset_idx_j0 = shfl_sync(offset_idx, j);
                    const auto offset_idx_j1 = shfl_sync(offset_idx, j+1);
                    const auto offset_idx_j2 = shfl_sync(offset_idx, j+2);
                    const auto offset_idx_j3 = shfl_sync(offset_idx, j+3);

                    at::acc_type<cache_t, true> grad_indice_weight0 = 0.0;
                    at::acc_type<cache_t, true> grad_indice_weight1 = 0.0;
                    at::acc_type<cache_t, true> grad_indice_weight2 = 0.0;
                    at::acc_type<cache_t, true> grad_indice_weight3 = 0.0;

                    const auto weight_row0 = WeightRowAccessor<emb_t, at::acc_type<cache_t, true>>(&weights[offset_idx_j0], D);
                    const auto weight_row1 = WeightRowAccessor<emb_t, at::acc_type<cache_t, true>>(&weights[offset_idx_j1], D);
                    const auto weight_row2 = WeightRowAccessor<emb_t, at::acc_type<cache_t, true>>(&weights[offset_idx_j2], D);
                    const auto weight_row3 = WeightRowAccessor<emb_t, at::acc_type<cache_t, true>>(&weights[offset_idx_j3], D);

                    #pragma unroll kFixedMaxVecsPerThread
                    for (int32_t vec = 0; vec < kFixedMaxVecsPerThread && (kWarpSize * vec + threadIdx.x) * kVecWidth < static_cast<uint32_t>(D); ++vec) {
                        const int32_t d = (kWarpSize * vec + threadIdx.x) * kVecWidth;

                        Vec4T<at::acc_type<cache_t, true>> weight0, weight1, weight2, weight3;
                        weight0 = weight_row0.load(d);
                        weight1 = weight_row1.load(d);
                        weight2 = weight_row2.load(d);
                        weight3 = weight_row3.load(d);

                        grad_indice_weight0 += weight0.acc.x * grad_out[vec].acc.x + weight0.acc.y * grad_out[vec].acc.y +
                                weight0.acc.z * grad_out[vec].acc.z + weight0.acc.w * grad_out[vec].acc.w;
                        grad_indice_weight1 += weight1.acc.x * grad_out[vec].acc.x + weight1.acc.y * grad_out[vec].acc.y +
                            weight1.acc.z * grad_out[vec].acc.z + weight1.acc.w * grad_out[vec].acc.w;
                        grad_indice_weight2 += weight2.acc.x * grad_out[vec].acc.x + weight2.acc.y * grad_out[vec].acc.y +
                            weight2.acc.z * grad_out[vec].acc.z + weight2.acc.w * grad_out[vec].acc.w;
                        grad_indice_weight3 += weight3.acc.x * grad_out[vec].acc.x + weight3.acc.y * grad_out[vec].acc.y +
                            weight3.acc.z * grad_out[vec].acc.z + weight3.acc.w * grad_out[vec].acc.w;
                    }

                    grad_indice_weight0 = warpReduceAllSum<at::acc_type<cache_t, true>>(grad_indice_weight0);
                    grad_indice_weight1 = warpReduceAllSum<at::acc_type<cache_t, true>>(grad_indice_weight1);
                    grad_indice_weight2 = warpReduceAllSum<at::acc_type<cache_t, true>>(grad_indice_weight2);
                    grad_indice_weight3 = warpReduceAllSum<at::acc_type<cache_t, true>>(grad_indice_weight3);

                    if (threadIdx.x == 0) {
                        grad_indice_weights[indices_start + l_start + j] = grad_indice_weight0;
                        grad_indice_weights[indices_start + l_start + j+1] = grad_indice_weight1;
                        grad_indice_weights[indices_start + l_start + j+2] = grad_indice_weight2;
                        grad_indice_weights[indices_start + l_start + j+3] = grad_indice_weight3;
                    }
                }
            } else {
                for (; j < kWarpSize && l_start + j + 3 < L; j += 4) {
                    const auto offset_idx_j0 = shfl_sync(offset_idx, j);
                    const auto offset_idx_j1 = shfl_sync(offset_idx, j+1);
                    const auto offset_idx_j2 = shfl_sync(offset_idx, j+2);
                    const auto offset_idx_j3 = shfl_sync(offset_idx, j+3);

                    const auto cache_idx_j0 = shfl_sync(cache_idx, j);
                    const auto cache_idx_j1 = shfl_sync(cache_idx, j+1);
                    const auto cache_idx_j2 = shfl_sync(cache_idx, j+2);
                    const auto cache_idx_j3 = shfl_sync(cache_idx, j+3);

                    at::acc_type<cache_t, true> grad_indice_weight0 = 0.0;
                    at::acc_type<cache_t, true> grad_indice_weight1 = 0.0;
                    at::acc_type<cache_t, true> grad_indice_weight2 = 0.0;
                    at::acc_type<cache_t, true> grad_indice_weight3 = 0.0;

                    const auto weight_row0 = WeightRowAccessor<emb_t, at::acc_type<cache_t, true>>(&weights[offset_idx_j0], D);
                    const auto weight_row1 = WeightRowAccessor<emb_t, at::acc_type<cache_t, true>>(&weights[offset_idx_j1], D);
                    const auto weight_row2 = WeightRowAccessor<emb_t, at::acc_type<cache_t, true>>(&weights[offset_idx_j2], D);
                    const auto weight_row3 = WeightRowAccessor<emb_t, at::acc_type<cache_t, true>>(&weights[offset_idx_j3], D);

                    #pragma unroll kFixedMaxVecsPerThread
                    for (int32_t vec = 0; vec < kFixedMaxVecsPerThread && (kWarpSize * vec + threadIdx.x) * kVecWidth < static_cast<uint32_t>(D); ++vec) {
                        const int32_t d = (kWarpSize * vec + threadIdx.x) * kVecWidth;

                        Vec4T<at::acc_type<cache_t, true>> weight0, weight1, weight2, weight3;
                        weight0 = (cache_idx_j0 != kCacheLocationMissing) ?
                        Vec4T<at::acc_type<cache_t, true>>(&lxu_cache_weights[cache_idx_j0][d]) :
                        weight_row0.load(d);

                        weight1 = (cache_idx_j1 != kCacheLocationMissing) ?
                        Vec4T<at::acc_type<cache_t, true>>(&lxu_cache_weights[cache_idx_j1][d]) :
                        weight_row1.load(d);

                        weight2 = (cache_idx_j2 != kCacheLocationMissing) ?
                        Vec4T<at::acc_type<cache_t, true>>(&lxu_cache_weights[cache_idx_j2][d]) :
                        weight_row2.load(d);

                        weight3 = (cache_idx_j3 != kCacheLocationMissing) ?
                        Vec4T<at::acc_type<cache_t, true>>(&lxu_cache_weights[cache_idx_j3][d]) :
                        weight_row3.load(d);


                        grad_indice_weight0 += weight0.acc.x * grad_out[vec].acc.x + weight0.acc.y * grad_out[vec].acc.y +
                                weight0.acc.z * grad_out[vec].acc.z + weight0.acc.w * grad_out[vec].acc.w;
                        grad_indice_weight1 += weight1.acc.x * grad_out[vec].acc.x + weight1.acc.y * grad_out[vec].acc.y +
                            weight1.acc.z * grad_out[vec].acc.z + weight1.acc.w * grad_out[vec].acc.w;
                        grad_indice_weight2 += weight2.acc.x * grad_out[vec].acc.x + weight2.acc.y * grad_out[vec].acc.y +
                            weight2.acc.z * grad_out[vec].acc.z + weight2.acc.w * grad_out[vec].acc.w;
                        grad_indice_weight3 += weight3.acc.x * grad_out[vec].acc.x + weight3.acc.y * grad_out[vec].acc.y +
                            weight3.acc.z * grad_out[vec].acc.z + weight3.acc.w * grad_out[vec].acc.w;
                    }

                    grad_indice_weight0 = warpReduceAllSum<at::acc_type<cache_t, true>>(grad_indice_weight0);
                    grad_indice_weight1 = warpReduceAllSum<at::acc_type<cache_t, true>>(grad_indice_weight1);
                    grad_indice_weight2 = warpReduceAllSum<at::acc_type<cache_t, true>>(grad_indice_weight2);
                    grad_indice_weight3 = warpReduceAllSum<at::acc_type<cache_t, true>>(grad_indice_weight3);

                    if (threadIdx.x == 0) {
                        grad_indice_weights[indices_start + l_start + j] = grad_indice_weight0;
                        grad_indice_weights[indices_start + l_start + j+1] = grad_indice_weight1;
                        grad_indice_weights[indices_start + l_start + j+2] = grad_indice_weight2;
                        grad_indice_weights[indices_start + l_start + j+3] = grad_indice_weight3;
                    }
                }
            }
            {%- endif %}{#-/* if is_rocm and not ssd and not dense and not use_vec_blocking and not vbe */#}
            for (; j < kWarpSize && l_start + j < L; ++j) {
                const auto offset_idx_j = shfl_sync(offset_idx, j);
                {%- if not dense %}
                const auto {{ locs_or_addrs_idx }}_j = shfl_sync({{ locs_or_addrs_idx }}, j);
                {%- endif %}

                at::acc_type<cache_t, true> grad_indice_weight = 0.0;
                [[maybe_unused]] const auto weight_row =
                    WeightRowAccessor<emb_t, at::acc_type<cache_t, true>>(&weights[offset_idx_j], D);

                #pragma unroll kFixedMaxVecsPerThread
                for (int32_t vec = 0;
                    vec < kFixedMaxVecsPerThread && {{ d }} < static_cast<uint32_t>(D);
                    ++vec) {
                    const int32_t d = {{ d }};
                    {%- if not dense %}
                    if ({{ "true || " if ssd else "" }}
                      (
                          placement == PlacementType::MANAGED_CACHING
                          && ({{ locs_or_addrs_idx }}_j != kCacheLocationMissing)
                      )
                    ) {
                        const cache_t* cache_weights =
                          {%- if ssd  %}
                          reinterpret_cast<cache_t*>(
                              *reinterpret_cast<const uint64_t*>(&{{ locs_or_addrs_idx }}_j));
                          {%- else %}
                          &lxu_cache_weights[{{ locs_or_addrs_idx }}_j][d];
                          {%- endif %}
                        Vec4T<cache_t> weight(cache_weights);
                        grad_indice_weight += weight.acc.x * grad_out[vec].acc.x +
                            weight.acc.y * grad_out[vec].acc.y +
                            weight.acc.z * grad_out[vec].acc.z +
                            weight.acc.w * grad_out[vec].acc.w;
                    } else {
                        const auto weight = weight_row.load(d);
                        grad_indice_weight += weight.acc.x * grad_out[vec].acc.x +
                            weight.acc.y * grad_out[vec].acc.y +
                            weight.acc.z * grad_out[vec].acc.z +
                            weight.acc.w * grad_out[vec].acc.w;
                    }
                    {%- else %}
                    const auto weight = weight_row.load(d);

                    grad_indice_weight += weight.acc.x * grad_out[vec].acc.x +
                        weight.acc.y * grad_out[vec].acc.y +
                        weight.acc.z * grad_out[vec].acc.z +
                        weight.acc.w * grad_out[vec].acc.w;
                    {%- endif %}
                }
                grad_indice_weight =
                    warpReduceAllSum<at::acc_type<cache_t, true>>(grad_indice_weight);
                if (threadIdx.x == 0) {
                    {%- if use_vec_blocking %}
                    if (vec_start == 0) {
                        grad_indice_weights[indices_start + l_start + j] =
                            grad_indice_weight;
                    }
                    else {
                        grad_indice_weights[indices_start + l_start + j] +=
                            grad_indice_weight;
                    }
                    {%- else %}
                    grad_indice_weights[indices_start + l_start + j] =
                        grad_indice_weight;
                    {%- endif %}
                }
            }
        }
    {%- if use_vec_blocking %}
    } // for vec_start
    {%- endif %}

{%- if not ssd %}
kernel_error_handler:
    FBGEMM_KERNEL_ERROR_THROW(
        1,
        offset_idx >= 0 && offset_idx < weights_numel,
        (offset_idx=%lld, weights_numel=%lld),
        error_value,
        weights_numel
    )
    FBGEMM_KERNEL_ERROR_THROW(
        2,
        offset_idx + D_emb <= weights_numel,
        (offset_idx=%lld, D_emb=%d, weights_numel=%lld),
        error_value,
        D_emb,
        weights_numel
    )
    {%- if supports_chunked %}
    FBGEMM_KERNEL_ERROR_THROW(
        3,
        idx >= 0 && idx < num_rows,
        (idx=%lld, num_rows=%lld),
        error_value,
        tbe_chunked_table_rows(weights_offset)
    )
    {%- endif %}
{%- endif %}
#ifdef USE_ROCM
    } // for b_t (grid-stride loop, ROCm only)
#endif
}
{%- endfor %} {# /* for use_vec_blocking */ #}

Tensor {{ mdesc }}_embedding_codegen_grad_indice_weights{{ vdesc }}_cuda(
    const Tensor& grad_output,
    const Tensor& dev_weights,
    {%- if not dense %}
    const Tensor& uvm_weights,
    const Tensor& lxu_cache_weights,
    const Tensor& weights_placements,
    {%- endif %}
    const Tensor& weights_offsets,
    const Tensor& D_offsets,
    const c10::SymInt max_D_,
    const Tensor& indices,
    const Tensor& offsets,
    {%- if not dense %}
    const Tensor& {{ locs_or_addrs_tensor }},
    {%- endif %}
    {%- if vbe %}
    const Tensor& feature_requires_grad,
    const Tensor& vbe_row_output_offsets,
    const Tensor& vbe_b_t_map,
    const int64_t info_B_num_bits, // int32_t
    const int64_t info_B_mask_int64 // uint32_t
    {%- else %}
    const Tensor& feature_requires_grad
    {%- endif %}
) {
   const int64_t max_D = max_D_.guard_int(__FILE__, __LINE__);
   TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
        dev_weights,
        {%- if not dense %}
        uvm_weights,
        lxu_cache_weights,
        weights_placements,
        {%- endif %}
        weights_offsets,
        D_offsets,
        indices,
        offsets,
        {%- if not dense %}
        {{ locs_or_addrs_tensor }},
        {%- endif %}
        {%- if vbe %}
        vbe_row_output_offsets,
        vbe_b_t_map,
        {%- endif %}
        grad_output
    );

    if (feature_requires_grad.defined()) {
        TENSOR_ON_CUDA_GPU(feature_requires_grad);
    }

    auto aligned_grad_output = aligned_grad_output_tensor_for_cuda_backwards(grad_output);

    CUDA_DEVICE_GUARD(dev_weights);
    #ifdef USE_ROCM
        if (!rocm::is_supported_cdna()) {
            TORCH_WARN_ONCE("Running on non-CDNA architecture. Performance may be suboptimal.");
        }
        else {
            // Ensure we're running on a supported CDNA architecture (including MI350)
            TORCH_WARN_ONCE("Running on CDNA architecture");
        }
    #endif

    const auto T = D_offsets.size(0) - 1;
    TORCH_CHECK_GT(T, 0);
    // offsets = [B x T  + 1]
    const auto total_B = offsets.size(0) - 1;
    TORCH_CHECK_GE(total_B, 0);
    TORCH_CHECK_LE(max_D, {{ max_embedding_dim }});
    auto grad_indice_weights = empty_like(indices, indices.options().dtype(
          at::toAccumulateType(aligned_grad_output.scalar_type(), true)));

    if (total_B == 0) {
      return grad_indice_weights;
    }

    const auto feature_requires_grad_ = feature_requires_grad.defined()
        ? feature_requires_grad
        : at::empty({0}, indices.options().dtype(at::kInt));

    {%- if vbe %}
    // Cast info_B_mask from int64_t to uint32_t
    const uint32_t info_B_mask = info_B_mask_int64;
    {%- endif %}

    fbgemm_gpu::dispatch_index_types(indices.scalar_type(), "split_embedding_codegen_grad_indice_weights{{ vdesc }}_kernel_1", [&]<typename index_t>() {
    fbgemm_gpu::dispatch_emb_grad_cache_types(
        dev_weights.scalar_type(),
        aligned_grad_output.scalar_type(),
        {%- if not dense %}
        lxu_cache_weights.scalar_type(),
        {%- else %}
        dev_weights.scalar_type(),
        {%- endif %}
        "split_embedding_codegen_grad_indice_weights{{ vdesc }}_kernel_2",
        [&]<typename emb_t, typename grad_t, typename cache_t>() {
            {%- if vbe %}
            const auto& grad_output_reshaped = aligned_grad_output.reshape({1, -1});
            {%- else %}
            const auto& grad_output_reshaped = aligned_grad_output;
            {%- endif %}
            const auto warp_size = kWarpSizeHost();
            const auto warps_per_block = kForwardMaxThreads / warp_size;

            {%- for use_vec_blocking in [False, True] %}
            {%- set vbdesc = "vec_blocking_" if use_vec_blocking else "" %}
            {%- set dpdesc = "NON_" if not use_vec_blocking else "" %}
            DISPATCH_{{ dpdesc }}VEC_BLOCKING_KERNEL(max_D, [&] {
                {%- set kernel_name =
                    "{}_embedding_codegen_grad_indice_weights{}_{}kernel".format(
                        mdesc, vdesc, vbdesc)
                %}
                FBGEMM_LAUNCH_KERNEL(
                    ({{ kernel_name }}<
                        emb_t,
                        grad_t,
                        cache_t,
                        index_t,
                        kFixedMaxVecsPerThread>),
                    utils::cuda::cap_grid_dim_x(
                        div_round_up(total_B, warps_per_block),
                        kForwardMaxThreads,
                        at::cuda::getCurrentCUDAStream()),
                    dim3(warp_size, warps_per_block),
                    0,
                    at::cuda::getCurrentCUDAStream(),
                    PTA_B(grad_output_reshaped, grad_t, 2, 64),
                    PTA_B(dev_weights, emb_t, 1, 64),
                    {%- if not dense %}
                    PTA_B(uvm_weights, emb_t, 1, 64),
                    PTA_B(lxu_cache_weights, cache_t, 2, 64),
                    PTA_B(weights_placements, int32_t, 1, 32),
                    {%- endif %}
                    PTA_B(weights_offsets, int64_t, 1, 32),
                    PTA_B(D_offsets, int32_t, 1, 32),
                    PTA_B(indices, index_t, 1, 32),
                    PTA_B(offsets, index_t, 1, 32),
                    {%- if not dense %}
                    PTA_B({{ locs_or_addrs_tensor }}, {{ locs_or_addrs_type }}, 1, 32),
                    {%- endif %}
                    PTA_B(feature_requires_grad_, int32_t, 1, 32),
                    PTA_ACC_B(grad_indice_weights, grad_t, 1, 32),
                    {%- if vbe %}
                    PTA_B(vbe_row_output_offsets, int64_t, 1, 32),
                    PTA_B(vbe_b_t_map, int32_t, 1, 32),
                    info_B_num_bits,
                    info_B_mask
                    {%- else %}
                    FixedDivisor(total_B / T)
                    {%- endif %}
                );
                return;
            });
            {%- endfor %} {# /* for use_vec_blocking */ #}
        });
    });

  return grad_indice_weights;
}


{#- /* The meta shadow mirrors the CUDA op's schema but only needs the shapes
      that determine the output, so the weight, cache, and VBE metadata
      arguments below are declared for the contract and never read. */ #}
Tensor {{ mdesc }}_embedding_codegen_grad_indice_weights{{ vdesc }}_meta(
    const Tensor& grad_output,
    [[maybe_unused]] const Tensor& dev_weights,
    {%- if not dense %}
    [[maybe_unused]] const Tensor& uvm_weights,
    [[maybe_unused]] const Tensor& lxu_cache_weights,
    [[maybe_unused]] const Tensor& weights_placements,
    {%- endif %}
    [[maybe_unused]] const Tensor& weights_offsets,
    const Tensor& D_offsets,
    const c10::SymInt max_D,
    const Tensor& indices,
    const Tensor& offsets,
    {%- if not dense %}
    [[maybe_unused]] const Tensor& {{ locs_or_addrs_tensor }},
    {%- endif %}
    {%- if vbe %}
    [[maybe_unused]] const Tensor& feature_requires_grad,
    [[maybe_unused]] const Tensor& vbe_row_output_offsets,
    [[maybe_unused]] const Tensor& vbe_b_t_map,
    [[maybe_unused]] const int64_t info_B_num_bits, // int32_t
    [[maybe_unused]] const int64_t info_B_mask_int64 // uint32_t
    {%- else %}
    [[maybe_unused]] const Tensor& feature_requires_grad
    {%- endif %}
) {

    const auto T = D_offsets.sym_size(0) - 1;
    TORCH_CHECK_GT(T, 0);
    // offsets = [B x T  + 1]
    const auto total_B = offsets.sym_size(0) - 1;
    TORCH_CHECK_GE(total_B, 0);
    TORCH_CHECK_LE(max_D, {{ max_embedding_dim }});

    auto grad_indice_weights = empty_like(indices, indices.options().dtype(
          at::toAccumulateType(grad_output.scalar_type(), true)));

    return grad_indice_weights;
}

////////////////////////////////////////////////////////////////////////////////
// Op registrations
////////////////////////////////////////////////////////////////////////////////
TORCH_LIBRARY_FRAGMENT(fbgemm, m) {
    {%- set embedding_codegen_grad_indice_weights_op =
        "{}_embedding_codegen_grad_indice_weights{}".format(
            mdesc, vdesc
        )
    %}
    {%- set embedding_codegen_grad_indice_weights_op_cuda = embedding_codegen_grad_indice_weights_op + "_cuda" %}
    m.def("{{ embedding_codegen_grad_indice_weights_op_cuda }}("
          "    Tensor grad_output, "
          "    Tensor dev_weights, "
          {%- if not dense %}
          "    Tensor uvm_weights, "
          "    Tensor lxu_cache_weights, "
          "    Tensor weights_placements, "
          {%- endif %}
          "    Tensor weights_offsets, "
          "    Tensor D_offsets, "
          "    SymInt max_D, "
          "    Tensor indices, "
          "    Tensor offsets, "
          {%- if not dense %}
          "    Tensor {{ locs_or_addrs_tensor }}, "
          {%- endif %}
          {%- if vbe %}
          "    Tensor feature_requires_grad, "
          "    Tensor vbe_row_output_offsets, "
          "    Tensor vbe_b_t_map, "
          "    int info_B_num_bits, "
          "    int info_B_mask_int64"
          {%- else %}
          "    Tensor feature_requires_grad"
          {%- endif %}
          ") -> Tensor");
    DISPATCH_TO_CUDA(
        "{{ embedding_codegen_grad_indice_weights_op_cuda }}",
        {{ embedding_codegen_grad_indice_weights_op_cuda }}
    );
    m.impl("{{ embedding_codegen_grad_indice_weights_op_cuda }}",
        torch::dispatch(c10::DispatchKey::Meta,
          TORCH_FN({{ embedding_codegen_grad_indice_weights_op }}_meta)));
}
{%- endfor %} {#-/* for vbe */#}
  // clang-format on
