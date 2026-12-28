/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// clang-format off
{%- set wdesc =  "weighted" if weighted else "unweighted" %}
#include "fbgemm_gpu/embedding_forward_template_helpers.cuh"
#include "fbgemm_gpu/utils/cuda_utilities.cuh"
{%- if nobag %}
#include "fbgemm_gpu/utils/embedding_nobag_l_split.h"
{%- endif %}
#include "fbgemm_gpu/utils/kernel_launcher.cuh"
#include "fbgemm_gpu/utils/tensor_accessor_builder.h"
#include "fbgemm_gpu/config/feature_gates.h"

{% if is_rocm and nobag and not weighted %}
#include <string_view>
{% endif %}

using namespace fbgemm_gpu;
using Tensor = at::Tensor;

namespace nbit {

{% if nobag and not weighted %}
{% for long_l_type, long_l_dim in [("INT4", 64), ("INT8", 128)] + ([] if is_rocm else [("INT8", 64)]) %}
{%- if not is_rocm %}
template <int32_t kRowAlignment>
{%- endif %}
__launch_bounds__(4 * {{ 64 if is_rocm else 32 }})
__global__ void
{{ long_l_type }}_split_embedding_nobag_codegen_forward_unweighted_kernel_long_L_d{{ long_l_dim }}{{ "_gfx942" if is_rocm and long_l_type == "INT4" else "" }}(
    const pta::PackedTensorAccessor64<uint8_t, 1, at::RestrictPtrTraits>
        dev_weights,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits>
        weights_offsets,
    const pta::PackedTensorAccessor32<uint8_t, 1, at::RestrictPtrTraits>
        weights_tys,
    const int32_t B,
    const int32_t total_L,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        indices,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        offsets,
    pta::PackedTensorAccessor32<at::Half, 2, at::RestrictPtrTraits> output);

{% endfor %}
{% endif %}

/*
  Looping over the weight types is required to generate all the C++ template
  declarations (not definitions) that will be invoked by the function
  `Tensor int_nbit_split_embedding*_codegen_forward_*_cuda(...)` later in the
  same generated source file.
*/
{%- for emb_weight_type in ["FP32", "FP16", "FP8", "INT8", "INT4", "INT2"] %}
template<typename index_t, typename output_t, size_t OutputRowsPerThread, size_t WarpsPerBlock, size_t InputRowsInFlight, size_t MinNum128BRows, size_t MaxNum128BRows, bool DeviceOnly, bool PackedMode, bool Inline16>
__launch_bounds__(WarpsPerBlock * kWarpSize)
__global__ void {{ type_map[emb_weight_type].enum_name }}_split_embedding{{ "_nobag" if nobag else "" }}_codegen_forward_{{ wdesc }}_kernel_small_L(
  const pta::PackedTensorAccessor64<uint8_t, 1, at::RestrictPtrTraits> dev_weights,
  const pta::PackedTensorAccessor64<uint8_t, 1, at::RestrictPtrTraits> uvm_weights,
  const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> weights_placements,
  const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> weights_offsets,
  const pta::PackedTensorAccessor32<uint8_t, 1, at::RestrictPtrTraits> weights_tys,
  {%- if not nobag %}
  const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> D_offsets,
  {%- else %}
  const int64_t D,
  {%- endif %}
  FixedDivisor fd_B, // FixedDivisor(div_round_up(B, OutputRowsPerThread))
  const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> indices,
  const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> offsets,
  {%- if not nobag %}
  const int64_t pooling_mode,
  {%- endif %}
  const int64_t row_alignment,
  {%- if weighted %}
  pta::PackedTensorAccessor32<float, 1, at::RestrictPtrTraits> indice_weights,
  {%- endif %}
  {%- if type_map[emb_weight_type].enum_name == "FP8" %}
  const int fp8_exponent_bits,
  const int fp8_exponent_bias,
  {%- endif %}
  const int32_t num_packed_bags,
  pta::PackedTensorAccessor32<output_t, 2, at::RestrictPtrTraits> output, // [B][total_D],
  const pta::PackedTensorAccessor64<uint8_t, 2, at::RestrictPtrTraits> lxu_cache_weights,
  const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> lxu_cache_locations
  );
{%- endfor %} // for emb_weight_type in ["FP32", "FP16", "FP8", "INT8", "INT4", "INT2"]

}

{%- macro define_kernel_invocation(emb_weight_type) %}
    {%- set func_name = "nbit::" + emb_weight_type + "_split_embedding" + ("_nobag" if nobag else "") + "_codegen_forward_" + wdesc + "_kernel_small_L" %}

    #ifdef X
    #undef X
    #endif
{# grid_arg expands inside a multi-line #define, so it must be one physical line. #}
{%- if nobag %}
{%- set grid_arg = "dim3(utils::cuda::cap_grid_dim_x_with_yz_blocks(nbit::div_round_up(T * nbit::div_round_up(B, num_packed_bags * OutputRowsPerThread), kWarpsPerBlock), warp_size * kWarpsPerBlock, nobag_l_split(), at::cuda::getCurrentCUDAStream()), nobag_l_split())" %}
{%- else %}
{%- set grid_arg = "utils::cuda::cap_grid_dim_x( \\\n            nbit::div_round_up(T * nbit::div_round_up(B, num_packed_bags * OutputRowsPerThread), kWarpsPerBlock), \\\n            warp_size * kWarpsPerBlock, \\\n            at::cuda::getCurrentCUDAStream())" %}
{%- endif %}
    #define X(DeviceOnly, PackedMode, Inline16, OutputRowsPerThread, InputRowsInFlight, MinNum128BRows, MaxNum128BRows) \
      do { \
        {%- if not is_rocm and emb_weight_type == "INT4" %}
        const size_t split_qp_smem_bytes = \
            (!(Inline16) && (DeviceOnly) && !(PackedMode) && \
             nbit::is_split_qparams_row_alignment(row_alignment)) \
                ? static_cast<size_t>(kWarpsPerBlock) * (OutputRowsPerThread) * \
                      (InputRowsInFlight) * sizeof(half2) \
                : static_cast<size_t>(0); \
        {%- else %}
        constexpr size_t split_qp_smem_bytes = 0; \
        {%- endif %}
        FBGEMM_LAUNCH_KERNEL( \
          ({{ func_name }}<index_t, output_t, OutputRowsPerThread, kWarpsPerBlock, InputRowsInFlight, MinNum128BRows, MaxNum128BRows, DeviceOnly, PackedMode, Inline16>), \
          {{ grid_arg }}, \
          dim3(warp_size, kWarpsPerBlock), \
          split_qp_smem_bytes, \
          at::cuda::getCurrentCUDAStream(), \
          PTA_B(dev_weights, uint8_t, 1, 64), \
          PTA_B(uvm_weights, uint8_t, 1, 64), \
          PTA_B(weights_placements, int32_t, 1, 32), \
          PTA_B(weights_offsets, int64_t, 1, 32), \
          PTA_B(weights_tys, uint8_t, 1, 32), \
          {%- if not nobag %}
          PTA_B(D_offsets, int32_t, 1, 32), \
          {%- else %}
          D, \
          {%- endif %}
          FixedDivisor(div_round_up(B, num_packed_bags * OutputRowsPerThread)), \
          PTA_B(indices, index_t, 1, 32), \
          PTA_B(offsets, index_t, 1, 32), \
          {%- if not nobag %}
          pooling_mode, \
          {%- endif %}
          row_alignment, \
          {%- if weighted %}
          PTA_B(indice_weights, float, 1, 32), \
          {%- endif %}
          {%- if emb_weight_type == "FP8" %}
          fp8_exponent_bits, \
          fp8_exponent_bias, \
          {%- endif %}
          num_packed_bags, \
          PTA_B(output, output_t, 2, 32), \
          PTA_B(lxu_cache_weights, uint8_t, 2, 64), \
          PTA_B(lxu_cache_locations, int32_t, 1, 32) \
        ); \
      } while (0);
{%- endmacro %}

{%- macro launch_cuda_long_l(weight_type, dimension, lanes_per_row, blocks_per_sm) %}
        if constexpr (
            std::is_same_v<index_t, int32_t> &&
            std::is_same_v<output_t, at::Half>) {
          constexpr int32_t kLongLMinRowsPerBag = 8;
          constexpr int32_t kLongLMaxBags = 4096;
          constexpr int32_t kLongLTargetBlocksPerSm = {{ blocks_per_sm }};
          constexpr int32_t kLongLRowsPerBlock =
              kWarpsPerBlock * 32 / {{ lanes_per_row }};
          const int64_t num_bags = static_cast<int64_t>(T) * B;
          const int32_t long_l_base_align =
              nbit::base_row_alignment(row_alignment);
          const bool long_l_row_alignment_ok =
              long_l_base_align == 16 || long_l_base_align == 4;
          if (device_only && D == {{ dimension }} && long_l_row_alignment_ok &&
              num_bags > 0 && num_bags <= kLongLMaxBags &&
              total_L >= num_bags * kLongLMinRowsPerBag &&
              fbgemm_gpu::config::is_feature_enabled(
                  fbgemm_gpu::config::FeatureGateName::
                      TBE_CUDA_INFERENCE_NOBAG_LONG_L)) {
            const auto* device_properties =
                at::cuda::getCurrentDeviceProperties();
            const int64_t requested_blocks_per_table =
                nbit::div_round_up(
                    total_L, static_cast<int64_t>(T) * kLongLRowsPerBlock);
            const int64_t target_blocks_per_table =
                nbit::div_round_up(
                    static_cast<int64_t>(device_properties->multiProcessorCount) *
                        kLongLTargetBlocksPerSm,
                    T);
            if (long_l_base_align == 4) {
              FBGEMM_LAUNCH_KERNEL(
                  (nbit::{{ weight_type }}_split_embedding_nobag_codegen_forward_unweighted_kernel_long_L_d{{ dimension }}<4>),
                  dim3(std::min(requested_blocks_per_table, target_blocks_per_table), T),
                  dim3(32, kWarpsPerBlock),
                  0,
                  at::cuda::getCurrentCUDAStream(),
                  PTA_B(dev_weights, uint8_t, 1, 64),
                  PTA_B(weights_offsets, int64_t, 1, 32),
                  PTA_B(weights_tys, uint8_t, 1, 32),
                  B,
                  total_L,
                  PTA_B(indices, int32_t, 1, 32),
                  PTA_B(offsets, int32_t, 1, 32),
                  PTA_B(output, at::Half, 2, 32));
            } else {
              FBGEMM_LAUNCH_KERNEL(
                  (nbit::{{ weight_type }}_split_embedding_nobag_codegen_forward_unweighted_kernel_long_L_d{{ dimension }}<16>),
                  dim3(std::min(requested_blocks_per_table, target_blocks_per_table), T),
                  dim3(32, kWarpsPerBlock),
                  0,
                  at::cuda::getCurrentCUDAStream(),
                  PTA_B(dev_weights, uint8_t, 1, 64),
                  PTA_B(weights_offsets, int64_t, 1, 32),
                  PTA_B(weights_tys, uint8_t, 1, 32),
                  B,
                  total_L,
                  PTA_B(indices, int32_t, 1, 32),
                  PTA_B(offsets, int32_t, 1, 32),
                  PTA_B(output, at::Half, 2, 32));
            }
            return;
          }
        }
{%- endmacro %}

{%- macro construct_and_return_output_tensor() %}
    // kernels assume indices are contiguous.
    indices = indices.contiguous();

    {%- if not nobag %}
    const int32_t T = D_offsets.numel() - 1;
    {%- else %}
    const int32_t total_L = indices.numel();
    const int32_t T = weights_offsets.numel();
    {%- endif %}

    TORCH_CHECK(T > 0);
    // offsets = [B x T  + 1]
    const int32_t B = (offsets.size(0) - 1) / T;
    TORCH_CHECK(B >= 0);

    {%- if not nobag %}
    TORCH_CHECK(total_D > 0);
    {%- else %}
    TORCH_CHECK(D > 0);
    {%- endif %}

    // Construct output tensor
    Tensor output;

    SparseType o_dtype = static_cast<SparseType>(output_dtype);
    {%- if not nobag %}
    TORCH_CHECK(o_dtype == SparseType::FP32 || o_dtype == SparseType::FP16 || o_dtype == SparseType::BF16 || o_dtype == SparseType::INT8,
        "unsupported output dtype for the pooled kernel. INT4 output is sequence (nobag) only, as it is on CPU");
    {%- else %}
    TORCH_CHECK(o_dtype == SparseType::FP32 || o_dtype == SparseType::FP16 || o_dtype == SparseType::BF16 || o_dtype == SparseType::INT8 || o_dtype == SparseType::INT4);
    {%- endif %}

    {%- if not nobag %}
    const int output_qparams_bytes = 8;
    int64_t total_adjusted_D = total_D;
    if (o_dtype == SparseType::INT8) {
        total_adjusted_D += T * output_qparams_bytes;
    }

    if (indices.numel() == 0) {
      output = at::zeros({B, total_adjusted_D}, dev_weights.options().dtype(getScalarType(o_dtype)));
    } else {
      output = at::empty({B, total_adjusted_D}, dev_weights.options().dtype(getScalarType(o_dtype)));
    }

    {%- else %}
    // TODO: Change to use half to match CPU/Meta implementation
    const int output_qparams_bytes = 8; // using float for scale and bias
    const int kINT4QparamsElems = 8; // scale + bias takes 4 bytes, which are 8 int4 elements
    int64_t adjusted_D = D;
    if (o_dtype == SparseType::INT8) {
        adjusted_D += output_qparams_bytes;
    } else if (o_dtype == SparseType::INT4) {
        adjusted_D += kINT4QparamsElems;
    }

    // at::zeros cannot fill a kQUInt4x2 tensor -- aten::zero_ has no
    // QuantizedCUDA kernel -- so INT4 output always comes from at::empty. That
    // is safe for the same reason it is for the dequantising kernels below:
    // int4_sequence_output_gather_cuda writes every output row, and a pruned
    // (-1) index gets a zero row rather than being skipped.
    if (total_L == 0 && o_dtype != SparseType::INT4) {
      output = at::zeros({total_L, adjusted_D}, dev_weights.options().dtype(getScalarType(o_dtype)));
    } else {
      output = at::empty({total_L, adjusted_D}, dev_weights.options().dtype(getScalarType(o_dtype)));
    }

    {%- endif %}

    if (B == 0 || indices.numel() == 0) {
      return output;
    }
{%- endmacro %}

template <typename index_t>
Tensor int_nbit_split_embedding{{ "_nobag" if nobag else "" }}_codegen_forward_{{ wdesc }}_cuda_impl(
    Tensor dev_weights,
    Tensor uvm_weights,
    Tensor weights_placements,
    Tensor weights_offsets,
    Tensor weights_tys,
    {%- if not nobag %}
    Tensor D_offsets,
    const int64_t total_D,
    {%- else %}
    const int64_t D,
    {%- endif %}
    const int64_t max_int2_D,
    const int64_t max_int4_D,
    const int64_t max_int8_D,
    const int64_t max_float16_D,
    const int64_t max_float32_D,
    Tensor indices,
    Tensor offsets,
    {%- if not nobag %}
    const int64_t pooling_mode,
    {%- endif %}
    const int64_t row_alignment,
    {%- if weighted %}
    Tensor indice_weights,
    {%- endif %}
    const int64_t output_dtype,
    Tensor lxu_cache_weights,
    Tensor lxu_cache_locations,
    const int64_t max_float8_D,
    const int64_t fp8_exponent_bits,
    const int64_t fp8_exponent_bias
) {
    TENSOR_ON_CUDA_GPU(dev_weights);
    TENSORS_ON_SAME_DEVICE(uvm_weights, dev_weights);
    TENSORS_ON_SAME_DEVICE(weights_placements, dev_weights);
    TENSORS_ON_SAME_DEVICE(weights_offsets, dev_weights);
    TENSORS_ON_SAME_DEVICE(weights_tys, dev_weights);
    {%- if not nobag %}
    TENSORS_ON_SAME_DEVICE(D_offsets, dev_weights);
    {%- endif %}
    TENSORS_ON_SAME_DEVICE(indices, dev_weights);
    TENSORS_ON_SAME_DEVICE(offsets, dev_weights);
    {%- if weighted %}
    TENSORS_EMPTY_OR_ON_SAME_DEVICE(indice_weights, dev_weights);
    {%- endif %}
    TENSORS_EMPTY_OR_ON_SAME_DEVICE(lxu_cache_weights, dev_weights);
    TENSORS_EMPTY_OR_ON_SAME_DEVICE(lxu_cache_locations, dev_weights);

    CUDA_DEVICE_GUARD(dev_weights);

    {{- construct_and_return_output_tensor() }}

    {%- if nobag %}
    if (o_dtype == SparseType::INT4) {
      // int4 -> int4 is a gather of whole stored rows, so it bypasses the
      // dequantise/accumulate kernels below entirely. The CPU kernel restricts
      // it to all-INT4 tables (fbgemm's nbit_embedding_sanity_check); check the
      // same thing here, off the max_*_D the caller already computed, so that
      // no weights_tys read has to come back from the device.
      TORCH_CHECK(
          max_int4_D == D && max_int2_D == 0 && max_int8_D == 0 &&
              max_float8_D == 0 && max_float16_D == 0 && max_float32_D == 0,
          "INT4 output requires every table to hold INT4 weights of dimension ",
          D,
          ", matching the CPU kernel. Got max_int2_D ", max_int2_D,
          ", max_int4_D ", max_int4_D,
          ", max_int8_D ", max_int8_D,
          ", max_float8_D ", max_float8_D,
          ", max_float16_D ", max_float16_D,
          ", max_float32_D ", max_float32_D);
      return nbit::int4_sequence_output_gather_cuda(
          dev_weights,
          uvm_weights,
          weights_placements,
          weights_offsets,
          weights_tys,
          D,
          indices,
          offsets,
          row_alignment,
          lxu_cache_weights,
          lxu_cache_locations,
          output);
    }
    {%- endif %}

    const int32_t base_align = nbit::base_row_alignment(row_alignment);
    TORCH_CHECK(
        base_align >= 4 && (base_align % 4 == 0),
        "CUDA TBE requires base row_alignment to be a positive multiple of 4, got ",
        row_alignment);
    constexpr int32_t kWarpsPerBlock = 4;
    const auto warp_size = kWarpSizeHost();
    const auto device_only = lxu_cache_weights.numel() == 0 && uvm_weights.numel() == 0;
    constexpr bool kIsRocm = {{ "true" if is_rocm else "false" }};
    // PackedMode is only available for ROCm devices with 16B inline row alignment
    {%- if not nobag %}
    const static bool rocm_packed_bag_gate = kIsRocm && fbgemm_gpu::config::is_feature_enabled(fbgemm_gpu::config::FeatureGateName::TBE_ROCM_INFERENCE_PACKED_BAGS);
    const bool use_rocm_packed_bag_mode = rocm_packed_bag_gate && base_align >= 16 && !nbit::is_split_qparams_row_alignment(row_alignment);
    {%- else %}
    constexpr bool use_rocm_packed_bag_mode = false;
    {%- endif %}
    /*
     * Helper macro for run-time packed mode dispatch. Computes maximum number of bags
     * (num_packed_bags) that fits into NumUint4LoadsPerRow given embeddings' type and
     * size. num_packed_bags is to be used for additional bags indexing
     *
     * Current support range: ROCm and output_t != uint8_t and sparse_type != FP32
     */
    #define PACKED_MODE_SWITCH(dev_only, OutputRowsPerThread, InputRowsInFlight, MinNum128BRows, MaxNum128BRows) \
      int32_t num_packed_bags = 1;                                                    \
      {%-if is_rocm and not nobag %}
      if(use_rocm_packed_bag_mode) {                                                  \
        /* The actual maximum number of uint4 reads per row w.r.t. row size, type and alignment */ \
        const int32_t num_uint4_loads_per_row = nbit::div_round_up(nbit::padded_row_size_in_bytes(max_D, sparse_type, row_alignment), sizeof(uint4)); \
        constexpr int32_t NumUint4LoadsPerRow = MaxNum128BRows * 128 / sizeof(uint4); \
        /* Number of bags that might be fitted to shared memory. */                   \
        num_packed_bags = NumUint4LoadsPerRow > num_uint4_loads_per_row && !std::is_same_v<output_t, uint8_t> && sparse_type != SparseType::FP32 ? NumUint4LoadsPerRow / num_uint4_loads_per_row : 1; \
        if (kWarpSizeHost() == 32) { \
          /* RDNA's accumulate/store stage maps packed_bag_*_idx from */ \
          /* threadIdx.x, so every bag must fit within the 32-lane wave. */ \
          const int32_t uints_per_row_host = 4 /* uints per uint4 */ * num_uint4_loads_per_row; \
          const int32_t max_bags_by_warp = uints_per_row_host > 0 ? kWarpSizeHost() / uints_per_row_host : 1; \
          num_packed_bags = std::min(num_packed_bags, std::max(1, max_bags_by_warp)); \
        } \
      } \
      if (num_packed_bags > 1) { \
        X(dev_only, true, false, OutputRowsPerThread, InputRowsInFlight, MinNum128BRows, MaxNum128BRows) \
      } else \
      {%- endif %}
      if (row_alignment == 16) { \
        X(dev_only, false, true, OutputRowsPerThread, InputRowsInFlight, MinNum128BRows, MaxNum128BRows) \
      } else { \
        X(dev_only, false, false, OutputRowsPerThread, InputRowsInFlight, MinNum128BRows, MaxNum128BRows) \
      };

    #define Y(...) \
      if (device_only) { \
        PACKED_MODE_SWITCH(true, __VA_ARGS__) \
      } else { \
        PACKED_MODE_SWITCH(false, __VA_ARGS__) \
      };


    ////////////////////////////////////////////////////////////////////////////
    // Launch INT2 kernel
    ////////////////////////////////////////////////////////////////////////////

    {{- define_kernel_invocation("INT2") }}

    fbgemm_gpu::dispatch_output_types(output.scalar_type(), "int2_split_embedding{{ "_nobag" if nobag else "" }}_codegen_forward_kernel", ([&]<typename output_t>() {
      if (max_int2_D > 0) {
        const auto max_D = max_int2_D;
        constexpr auto sparse_type = SparseType::INT2;
        auto max_int2_128b_rows = nbit::div_round_up(nbit::padded_row_size_in_bytes(max_D, sparse_type, row_alignment), 128);
        TORCH_CHECK(max_int2_128b_rows <= 8);
        if (max_int2_128b_rows > 0) {
          Y(2, 16, 0, 1);
        }
        if (max_int2_128b_rows > 1) {
          Y(2, 8, 1, 2);
        }
        if (max_int2_128b_rows > 2) {
          Y(2, 8, 2, 4);
        }
        if (max_int2_128b_rows > 4) {
          Y(2, 4, 4, 8);
        }
      }
    }));
    #undef X


    ////////////////////////////////////////////////////////////////////////////
    // Launch INT4 kernel
    ////////////////////////////////////////////////////////////////////////////

    {{- define_kernel_invocation("INT4") }}

    fbgemm_gpu::dispatch_output_types(output.scalar_type(), "int4_split_embedding{{ "_nobag" if nobag else "" }}_codegen_forward_kernel", ([&]<typename output_t>() {
      if (max_int4_D > 0) {
        const auto max_D = max_int4_D;
        constexpr auto sparse_type = SparseType::INT4;
        const int32_t max_int4_row_bytes = (!kIsRocm && device_only)
            ? nbit::effective_row_load_bytes(static_cast<int32_t>(max_D), sparse_type, row_alignment)
            : nbit::padded_row_size_in_bytes(max_D, sparse_type, row_alignment);
        auto max_int4_128b_rows = nbit::div_round_up(max_int4_row_bytes, 128);
        TORCH_CHECK(max_int4_128b_rows <= 16);
        {%- if is_rocm and nobag and not weighted %}
        if constexpr (
            std::is_same_v<index_t, int32_t> &&
            std::is_same_v<output_t, at::Half>) {
          constexpr int32_t kLongLMinRowsPerBag = 8;
          constexpr int32_t kLongLMaxBags = 4096;
          constexpr int32_t kLongLTargetWavesPerCu = 32;
          constexpr int32_t kLongLWarpsPerBlock = 4;
          // Matches the kernel's launch contract: blockDim is
          // (gfx942 wave size, kLongLWarpsPerBlock) and each row uses 8 lanes.
          // kWarpSize cannot stand in for the wave size: this code also
          // compiles in the device passes of wave32 targets, where it is 32.
          constexpr int32_t kGfx942WaveSize = 64;
          constexpr int32_t kLongLRowsPerWave = kGfx942WaveSize / 8;
          const int64_t num_bags = static_cast<int64_t>(T) * B;
          // The guard and grid size use total_L, the input length, as a proxy
          // for the bagged INT4 workload: the real workload is the INT4 tables'
          // share of [offsets[0], offsets[num_bags]), which is on the device,
          // and reading it here would need a host/device sync. total_L
          // overstates it when indices precede offsets[0] or follow
          // offsets[num_bags], or when other weight types share the call. The
          // kernel bounds its loop by the device offsets and skips other
          // tables' rows a table at a time, so an overstated total_L costs at
          // most one capped grid of mostly idle waves.
          const auto* device_properties =
              at::cuda::getCurrentDeviceProperties();
          const bool is_gfx942 =
              std::string_view(device_properties->gcnArchName)
                      .compare(0, 6, "gfx942") == 0;
          const static bool use_rocm_nobag_long_l =
              fbgemm_gpu::config::is_feature_enabled(
                  fbgemm_gpu::config::FeatureGateName::
                      TBE_ROCM_INFERENCE_NOBAG_LONG_L);
          if (use_rocm_nobag_long_l && is_gfx942 && device_only && D == 64 &&
              num_bags > 0 && row_alignment == 16 &&
              num_bags <= kLongLMaxBags &&
              total_L >= num_bags * kLongLMinRowsPerBag) {
            constexpr int32_t rows_per_block =
                kLongLWarpsPerBlock * kLongLRowsPerWave;
            const int64_t requested_blocks =
                nbit::div_round_up(total_L, rows_per_block);
            const int64_t resident_blocks =
                device_properties->multiProcessorCount *
                kLongLTargetWavesPerCu / kLongLWarpsPerBlock;
            const int64_t blocks =
                std::min(requested_blocks, resident_blocks);
            FBGEMM_LAUNCH_KERNEL(
                (nbit::INT4_split_embedding_nobag_codegen_forward_unweighted_kernel_long_L_d64_gfx942),
                blocks,
                dim3(kGfx942WaveSize, kLongLWarpsPerBlock),
                0,
                at::cuda::getCurrentCUDAStream(),
                PTA_B(dev_weights, uint8_t, 1, 64),
                PTA_B(weights_offsets, int64_t, 1, 32),
                PTA_B(weights_tys, uint8_t, 1, 32),
                B,
                total_L,
                PTA_B(indices, int32_t, 1, 32),
                PTA_B(offsets, int32_t, 1, 32),
                PTA_B(output, at::Half, 2, 32));
            return;
          }
        }
        {%- endif %}
        {%- if nobag and not weighted and not is_rocm %}
        {{- launch_cuda_long_l("INT4", 64, 8, 32) }}
        {%- endif %}
        if(use_rocm_packed_bag_mode) {
          if (max_int4_128b_rows > 0) {
            Y(2, 4, 0, 2);
          }
        } else {
          if (max_int4_128b_rows > 0) {
            Y(4, 8, 0, 1);
          }
          if (max_int4_128b_rows > 1) {
            Y(2, 8, 1, 2);
          }
        }
        if (max_int4_128b_rows > 2) {
          Y(1, 4, 2, 4);
        }
        if (max_int4_128b_rows > 4) {
          if(use_rocm_packed_bag_mode) {
            Y(1, 2, 4, 8);
          } else {
            Y(1, 4, 4, 8);
          }
        }
        if (max_int4_128b_rows > 8) {
          if(use_rocm_packed_bag_mode) {
            Y(1, 1, 8, 16);
          } else {
            Y(1, 4, 8, 16);
          }
        }
      }
    }));
    #undef X


    ////////////////////////////////////////////////////////////////////////////
    // Launch INT8 kernel
    ////////////////////////////////////////////////////////////////////////////

    {{- define_kernel_invocation("INT8") }}

    fbgemm_gpu::dispatch_output_types(output.scalar_type(), "int8_split_embedding{{ "_nobag" if nobag else "" }}_codegen_forward_kernel", ([&]<typename output_t>() {
      if (max_int8_D > 0) {
        const auto max_D = max_int8_D;
        constexpr auto sparse_type = SparseType::INT8;
        auto max_int8_128b_rows = nbit::div_round_up(nbit::padded_row_size_in_bytes(max_D, sparse_type, row_alignment), 128);
        TORCH_CHECK(max_int8_128b_rows <= 32);
        {%- if is_rocm and nobag and not weighted %}
        if constexpr (
            std::is_same_v<index_t, int32_t> &&
            std::is_same_v<output_t, at::Half>) {
          // Same guard, grid sizing and launch contract as the INT4 D64
          // long-L dispatch above, for INT8 D128 tables: each row uses 32
          // lanes, so a wave covers 2 rows.
          constexpr int32_t kLongLMinRowsPerBag = 8;
          constexpr int32_t kLongLMaxBags = 4096;
          constexpr int32_t kLongLTargetWavesPerCu = 32;
          constexpr int32_t kLongLWarpsPerBlock = 4;
          constexpr int32_t kWave64Size = 64;
          constexpr int32_t kLongLRowsPerWave = kWave64Size / 32;
          const int64_t num_bags = static_cast<int64_t>(T) * B;
          const auto* device_properties =
              at::cuda::getCurrentDeviceProperties();
          const std::string_view arch(device_properties->gcnArchName);
          const bool is_supported_arch =
              arch.compare(0, 6, "gfx942") == 0 ||
              arch.compare(0, 6, "gfx950") == 0;
          // The gate is read last, so only calls inside the guard look it up.
          const auto use_rocm_nobag_long_l_int8 = [] {
            const static bool enabled =
                fbgemm_gpu::config::is_feature_enabled(
                    fbgemm_gpu::config::FeatureGateName::
                        TBE_ROCM_INFERENCE_NOBAG_LONG_L_INT8);
            return enabled;
          };
          if (is_supported_arch && device_only && D == 128 && num_bags > 0 &&
              row_alignment == 16 && num_bags <= kLongLMaxBags &&
              total_L >= num_bags * kLongLMinRowsPerBag &&
              use_rocm_nobag_long_l_int8()) {
            constexpr int32_t rows_per_block =
                kLongLWarpsPerBlock * kLongLRowsPerWave;
            const int64_t requested_blocks =
                nbit::div_round_up(total_L, rows_per_block);
            const int64_t resident_blocks =
                device_properties->multiProcessorCount *
                kLongLTargetWavesPerCu / kLongLWarpsPerBlock;
            const int64_t blocks =
                std::min(requested_blocks, resident_blocks);
            FBGEMM_LAUNCH_KERNEL(
                (nbit::INT8_split_embedding_nobag_codegen_forward_unweighted_kernel_long_L_d128),
                blocks,
                dim3(kWave64Size, kLongLWarpsPerBlock),
                0,
                at::cuda::getCurrentCUDAStream(),
                PTA_B(dev_weights, uint8_t, 1, 64),
                PTA_B(weights_offsets, int64_t, 1, 32),
                PTA_B(weights_tys, uint8_t, 1, 32),
                B,
                total_L,
                PTA_B(indices, int32_t, 1, 32),
                PTA_B(offsets, int32_t, 1, 32),
                PTA_B(output, at::Half, 2, 32));
            return;
          }
        }
        {%- endif %}
        {%- if nobag and not weighted and not is_rocm %}
        {{- launch_cuda_long_l("INT8", 128, 32, 64) }}
        {{- launch_cuda_long_l("INT8", 64, 16, 32) }}
        {%- endif %}
        if(use_rocm_packed_bag_mode) {
          if (max_int8_128b_rows > 0) {
            Y(2, 4, 0, 2);
          }
        } else {
          if (max_int8_128b_rows > 0) {
            Y(2, 8, 0, 1);
          }
          if (max_int8_128b_rows > 1) {
            Y(2, 4, 1, 2);
          }
        }
        if (max_int8_128b_rows > 2) {
          if(use_rocm_packed_bag_mode) {
            Y(2, 2, 2, 4);
          } else {
            Y(2, 4, 2, 4);
          }
        }
        if (max_int8_128b_rows > 4) {
          if(use_rocm_packed_bag_mode) {
            Y(2, 1, 4, 8);
          } else {
            Y(2, 4, 4, 8);
          }
        }
        if (max_int8_128b_rows > 8) {
          if(use_rocm_packed_bag_mode) {
            Y(1, 1, 8, 16);
          } else {
            Y(2, 2, 8, 16);
          }
        }
        if (max_int8_128b_rows > 16) {
          if(use_rocm_packed_bag_mode) {
            Y(1, 1, 16, 32);
          } else {
            Y(1, 2, 16, 32);
          }
        }
      }
    }));
    #undef X


    ////////////////////////////////////////////////////////////////////////////
    // Launch FP8 kernel
    ////////////////////////////////////////////////////////////////////////////

    {{- define_kernel_invocation("FP8") }}

    fbgemm_gpu::dispatch_output_types(output.scalar_type(), "fp8_split_embedding{{ "_nobag" if nobag else "" }}_codegen_forward_kernel", ([&]<typename output_t>() {
      if (max_float8_D > 0) {
        const auto max_D = max_float8_D;
        constexpr auto sparse_type = SparseType::FP8;
        auto max_fp8_128b_rows = nbit::div_round_up(nbit::padded_row_size_in_bytes(max_D, sparse_type, row_alignment), 128);
        TORCH_CHECK(max_fp8_128b_rows <= 32);
        if (max_fp8_128b_rows > 0) {
          Y(2, 8, 0, 1);
        }
        if (max_fp8_128b_rows > 1) {
          Y(2, 4, 1, 2);
        }
        if (max_fp8_128b_rows > 2) {
          Y(2, 4, 2, 4);
        }
        if (max_fp8_128b_rows > 4) {
          Y(2, 4, 4, 8);
        }
        if (max_fp8_128b_rows > 8) {
          Y(2, 2, 8, 16);
        }
        if (max_fp8_128b_rows > 16) {
          Y(1, 2, 16, 32);
        }
      }
    }));
    #undef X


    ////////////////////////////////////////////////////////////////////////////
    // Launch FP16 kernel
    ////////////////////////////////////////////////////////////////////////////

    {{- define_kernel_invocation("FP16") }}

    fbgemm_gpu::dispatch_output_types(output.scalar_type(), "fp16_split_embedding{{ "_nobag" if nobag else "" }}_codegen_forward_kernel", ([&]<typename output_t>() {
      if (max_float16_D > 0) {
        const auto max_D = max_float16_D;
        constexpr auto sparse_type = SparseType::FP16;
        auto max_fp16_128b_rows = nbit::div_round_up(nbit::padded_row_size_in_bytes(max_D, sparse_type, row_alignment), 128);
        TORCH_CHECK(max_fp16_128b_rows <= 64);
        if (max_fp16_128b_rows > 0) {
          Y(2, 8, 0, 2);
        }
        if (max_fp16_128b_rows > 2) {
          Y(2, 8, 2, 4);
        }
        if (max_fp16_128b_rows > 4) {
          Y(2, 4, 4, 8);
        }
        if (max_fp16_128b_rows > 8) {
          Y(2, 2, 8, 16);
        }
        if (max_fp16_128b_rows > 16) {
          Y(1, 2, 16, 32);
        }
        if (max_fp16_128b_rows > 32) {
          Y(1, 1, 32, 64);
        }
      }
    }));
    #undef X


    ////////////////////////////////////////////////////////////////////////////
    // Launch FP32 kernel
    ////////////////////////////////////////////////////////////////////////////

    {{- define_kernel_invocation("FP32") }}

    fbgemm_gpu::dispatch_output_types(output.scalar_type(), "fp32_split_embedding{{ "_nobag" if nobag else "" }}_codegen_forward_kernel", ([&]<typename output_t>() {
      if (max_float32_D > 0) {
        const auto max_D = max_float32_D;
        constexpr auto sparse_type = SparseType::FP32;
        auto max_fp32_128b_rows = nbit::div_round_up(nbit::padded_row_size_in_bytes(max_D, sparse_type, row_alignment), 128);
        TORCH_CHECK(max_fp32_128b_rows <= 64); // 128 doesn't fit in 48KB SM, so FP32 TBE supports a smaller dimension than others
        if (max_fp32_128b_rows > 0) {
          Y(2, 4, 0, 4);
        }
        if (max_fp32_128b_rows > 4) {
          Y(2, 2, 4, 16);
        }
        if (max_fp32_128b_rows > 16) {
          Y(1, 1, 16, 32);
        }
        if (max_fp32_128b_rows > 32) {
          Y(1, 1, 32, 64);
        }
      }
    }));
    #undef X

    return output;
}

Tensor int_nbit_split_embedding{{ "_nobag" if nobag else "" }}_codegen_forward_{{ wdesc }}_cuda(
    Tensor dev_weights,
    Tensor uvm_weights,
    Tensor weights_placements,
    Tensor weights_offsets,
    Tensor weights_tys,
    {%- if not nobag %}
    Tensor D_offsets,
    const int64_t total_D,
    {%- else %}
    const int64_t D,
    {%- endif %}
    const int64_t max_int2_D,
    const int64_t max_int4_D,
    const int64_t max_int8_D,
    const int64_t max_float16_D,
    const int64_t max_float32_D,
    Tensor indices,
    Tensor offsets,
    {%- if not nobag %}
    const int64_t pooling_mode,
    {%- endif %}
    const int64_t row_alignment,
    {%- if weighted %}
    Tensor indice_weights,
    {%- endif %}
    const int64_t output_dtype,
    Tensor lxu_cache_weights,
    Tensor lxu_cache_locations,
    const int64_t max_float8_D,
    const int64_t fp8_exponent_bits,
    const int64_t fp8_exponent_bias
) {
    // All argument tensors need to be on the same CUDA device
    TENSOR_ON_CUDA_GPU(dev_weights);
    TENSORS_ON_SAME_DEVICE(uvm_weights, dev_weights);
    TENSORS_ON_SAME_DEVICE(weights_placements, dev_weights);
    TENSORS_ON_SAME_DEVICE(weights_offsets, dev_weights);
    TENSORS_ON_SAME_DEVICE(weights_tys, dev_weights);
    {%- if not nobag %}
    TENSORS_ON_SAME_DEVICE(D_offsets, dev_weights);
    {%- endif %}
    TENSORS_ON_SAME_DEVICE(indices, dev_weights);
    TENSORS_ON_SAME_DEVICE(offsets, dev_weights);
    {%- if weighted %}
    TENSORS_EMPTY_OR_ON_SAME_DEVICE(indice_weights, dev_weights);
    {%- endif %}
    TENSORS_EMPTY_OR_ON_SAME_DEVICE(lxu_cache_weights, dev_weights);
    TENSORS_EMPTY_OR_ON_SAME_DEVICE(lxu_cache_locations, dev_weights);

    // indices and offsets need to have the same scalar type
    TENSORS_HAVE_SAME_TYPE(indices, offsets);
    // Only int32_t and int64_t indices are supported at the moment
    TENSOR_SCALAR_TYPE_IS_ONE_OF(indices, at::ScalarType::Long, at::ScalarType::Int);

    CUDA_DEVICE_GUARD(dev_weights);

    // Create output tensor ref
    Tensor output;

    AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "{{ 'int_nbit_split_embedding' + ('_nobag' if nobag else '') + '_codegen_forward_' + wdesc + '_cuda' }}", [&] {
      output = int_nbit_split_embedding{{ "_nobag" if nobag else "" }}_codegen_forward_{{ wdesc }}_cuda_impl<index_t>(
        dev_weights,
        uvm_weights,
        weights_placements,
        weights_offsets,
        weights_tys,
        {%- if not nobag %}
        D_offsets,
        total_D,
        {%- else %}
        D,
        {%- endif %}
        max_int2_D,
        max_int4_D,
        max_int8_D,
        max_float16_D,
        max_float32_D,
        indices,
        offsets,
        {%- if not nobag %}
        pooling_mode,
        {%- endif %}
        // The UVM caching schema uses -1 for the default GPU alignment.
        row_alignment == -1 ? 16 : row_alignment,
        {%- if weighted %}
        indice_weights,
        {%- endif %}
        output_dtype,
        lxu_cache_weights,
        lxu_cache_locations,
        max_float8_D,
        fp8_exponent_bits,
        fp8_exponent_bias);
    });

    return output;
}

        // clang-format on
