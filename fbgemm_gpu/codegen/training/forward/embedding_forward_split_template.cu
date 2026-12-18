/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// clang-format off

{%- set mdesc = "dense" if dense else ("ssd" if ssd else "split") %}
{%- set wdesc = "weighted" if weighted else "unweighted" %}

{%- macro get_desc_suffix(gwd) %}
{%- set vdesc = "_vbe" if vbe else "" %}
{%- set gwddesc = "_gwd" if gwd else "" %}
{{- wdesc + vdesc + gwddesc }}
{%- endmacro %}

{%- set locs_or_addrs_tensor = "ssd_row_addrs" if ssd else "lxu_cache_locations" %}
{%- set locs_or_addrs_type = "int64_t" if ssd else "int32_t" %}
{%- set supports_chunked = not dense and not ssd and not is_index_select %}

{%- if not dense and not nobag and not vbe %}
#include "fbgemm_gpu/utils/dispatch_macros.h"
{%- endif %}
#include <cstdlib>
#include <cstring>

{%- if is_rocm %}
#include "fbgemm_gpu/rocm/cdna_guard.h"
{%- endif %}

{%- if not is_index_select %}
////////////////////////////////////////////////////////////////////////////////
// Required for op registrations
////////////////////////////////////////////////////////////////////////////////
#include "fbgemm_gpu/utils/ops_utils.h"
{%- endif %}
#include "fbgemm_gpu/utils/cuda_utilities.cuh"
#include "fbgemm_gpu/utils/kernel_launcher.cuh"
#include "fbgemm_gpu/embedding_forward_template_helpers.cuh"
#include "fbgemm_gpu/utils/prev_iter_ref.cuh"
#include "fbgemm_gpu/split_embeddings_cache_cuda.cuh"

using Tensor = at::Tensor;
using namespace fbgemm_gpu;

////////////////////////////////////////////////////////////////////////////////
// External Function Declarations
////////////////////////////////////////////////////////////////////////////////

{%- if not weighted %}
{%- for chunked in ([False, True] if supports_chunked else [False]) %}
template <
    typename emb_t,
    typename cache_t,
    typename output_t,
    typename index_t,
    size_t kThreadGroupSize
    >
{%- if chunked %}
__launch_bounds__(kForwardMaxThreads, kThreadGroupSize > 1 ? 3 : 0) __global__ void
{%- else %}
__launch_bounds__(kForwardMaxThreads) __global__ void
{%- endif %}
{%- if is_index_select %}
batch_index_select_dim0_codegen_forward_small_kernel(
{%- else %}
{{ mdesc }}_embedding_nobag_codegen_forward_unweighted_small{{ "_chunked" if chunked else "" }}_kernel(
{%- endif %}
    const pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> dev_weights,
    {%- if not dense %}
    const pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> uvm_weights,
    const pta::PackedTensorAccessor64<cache_t, 2, at::RestrictPtrTraits> lxu_cache_weights,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> weights_placements,
    {%- endif %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> weights_offsets,
    {%- if is_index_select %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> D_offsets,
    {%- else %}
    int64_t D,
    {%- endif %}
    FixedDivisor fd_B,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> indices,
    {%- if not is_index_select %}
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> offsets,
    {%- endif %}
    {%- if not dense %}
    const pta::PackedTensorAccessor32<{{ locs_or_addrs_type }}, 1, at::RestrictPtrTraits> {{ locs_or_addrs_tensor }},
    {%- endif %}
    {%- if is_index_select %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> output_offsets,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> total_L_offsets,
    const int32_t fixed_L_per_warp,
    const bool permute_output_dim_0_1,
    {%- endif %}
    pta::PackedTensorAccessor64<output_t, {{ "1" if is_index_select else "2" }}, at::RestrictPtrTraits> output
    );
{%- endfor %} {#-/* for chunked */#}
{%- endif %} {#-/* if not weighted */#}

{% if not dense %}
// Support only the split-pooled TBE case
template <
    typename emb_t,
    typename cache_t,
    typename output_t,
    typename index_t,
    bool use_lxu_cache
    >
__launch_bounds__(kForwardMaxThreads, 2048 / kForwardMaxThreads)
__global__ void split_embedding_codegen_forward_{{ wdesc }}_v2_kernel(
    const emb_t* __restrict__ const dev_weights,
    const emb_t* __restrict__ const uvm_weights,
    const cache_t* __restrict__ const lxu_cache_weights,
    const int32_t* __restrict__ const weights_placements,
    const uint32_t B,
    const uint32_t T,
    const bool mean_pooling,
    const uint32_t max_D_cache,
    const uint32_t max_D,
    const FixedDivisor fd_num_warps_per_table,
    const index_t* __restrict__ const indices,
    {%- if weighted %}
    const float* __restrict__ const index_weights,
    {%- endif %}
    const index_t* __restrict__ const  offsets,
    const uint32_t* __restrict__ const D_offsets,
    const int64_t* __restrict__ const weights_offsets,
    const int32_t* __restrict__ const lxu_cache_locations,
    output_t* __restrict__ const output);
{% endif %} {#-/* if not dense */#}


{%- for nobag in ([True, False] if (not is_gwd) else [False]) %}
{%- set ndesc = "_nobag" if nobag else "" %}
{%- if is_valid_forward_config(nobag, weighted, vbe, is_index_select) %}
{%- set has_experimental = has_experimental_support(dense, nobag, vbe, is_index_select, ssd) %}

{%- set is_gwd_kernel = is_gwd and is_valid_gwd_config(
    dense,
    nobag,
    vbe,
    is_index_select,
    has_global_weight_decay_support=True,
    ssd=ssd) %}
{%- for chunked in ([False, True] if supports_chunked else [False]) %}
template <
    typename emb_t,
    typename cache_t,
    typename output_t,
    {%- if not dense %}
    bool use_lxu_cache,
    {%- endif %}
    typename index_t,
    {%- if not nobag %}
    size_t kMaxVecsPerThread,
    {%- endif %}
    size_t kSubwarpDivisor
    >
{%- if chunked and not nobag %}
__launch_bounds__(kForwardMaxThreads, kMaxVecsPerThread == 1 ? 4 : 0) __global__ void
{%- else %}
__launch_bounds__(kForwardMaxThreads) __global__ void
{%- endif %}
{%- if is_index_select %}
batch_index_select_dim0_codegen_forward_kernel(
{%- else %}
{{ mdesc }}_embedding{{ ndesc }}_codegen_forward_{{ get_desc_suffix(is_gwd_kernel) }}{{ "_chunked" if chunked else "" }}_kernel(
{%- endif %}
    const pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> dev_weights,
    {%- if not dense %}
    const pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> uvm_weights,
    const pta::PackedTensorAccessor64<cache_t, 2, at::RestrictPtrTraits> lxu_cache_weights,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> weights_placements,
    {%- endif %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> weights_offsets,
    {%- if not nobag or is_index_select %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> D_offsets,
    {%- else %}
    int64_t D,
    {%- endif %}
    {%- if vbe %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> row_output_offsets,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> b_t_map,
    const int32_t info_B_num_bits,
    const uint32_t info_B_mask,
    {%- else %}
    FixedDivisor fd_B,
    {%- endif %}
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> indices,
    {%- if not is_index_select %}
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> offsets,
    {%- endif %}
    {%- if not nobag %}
    int64_t pooling_mode,
    {%- endif %}
    {%- if weighted %}
    pta::PackedTensorAccessor32<at::acc_type<cache_t, true>, 1, at::RestrictPtrTraits> indice_weights,
    {%- endif %}
    {%- if not dense %}
    const pta::PackedTensorAccessor32<{{ locs_or_addrs_type }}, 1, at::RestrictPtrTraits> {{ locs_or_addrs_tensor }},
    const int32_t* lxu_cache_conflict_misses,
    {%- endif %}
    {%- if is_index_select %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> output_offsets,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> total_L_offsets,
    const int32_t fixed_L_per_warp,
    const bool permute_output_dim_0_1,
    {%- endif %} // if dense
    {%- if is_gwd_kernel %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> hash_size_cumsum,
    const PrevIterRef prev_iter_dev,
    const float learning_rate,
    const float weight_decay,
    const int64_t iter,
    const float gwd_lower_bound,
    {%- endif %}
    pta::PackedTensorAccessor64<output_t, {{ "1" if is_index_select else "2" }}, at::RestrictPtrTraits> output
    );
{%- endfor %} {#-/* for chunked */#}
{%- endif %} {#-/* if is_valid_forward_config(...) */#}
{%- endfor %} {#-/* for nobag in [True, False] */#}


////////////////////////////////////////////////////////////////////////////////
// Utility Macros
////////////////////////////////////////////////////////////////////////////////

/*
  The macro definition for both cases are almost the same except for the
  definition of kThreadGroupSize.  In the FBGEMM_USE_SUBWARP_SHUFFLE case, if
  MAX_D is small, then we use fewer number of threads than kWarpSize.

  NOTE: kMaxVecsPerThread is computed using the ternary operator because HIPCC
  is unable to use std::max in constexpr context.
*/
{%- macro dispatch_optimal_forward_kernel(
    dispatch_macro_name,
    max_forward_embedding_dim
  )
%}
  {%- set fixed_max_vecs_per_thread_wave32 = max_forward_embedding_dim // items_per_wave32 %}
  {%- set fixed_max_vecs_per_thread_wave64 = max_forward_embedding_dim // items_per_wave64 %}
{%- if has_wave64 %}
#ifdef FBGEMM_USE_SUBWARP_SHUFFLE
#define {{ dispatch_macro_name }}_WAVE64(MAX_D, ...) \
  [&] {                                              \
    {{
       dispatch_non_vec_blocking_kernel(
           items_per_wave64,
           fixed_max_vecs_per_thread_wave64,
           use_subwarp_shuffle=True)
    -}}
    return;                                          \
  }()
#else
#define {{ dispatch_macro_name }}_WAVE64(MAX_D, ...) \
  [&] {                                              \
    {%- if is_rocm and vbe and not dense and not ssd and not weighted and not is_gwd %}
    if constexpr (                              \
        std::is_same_v<emb_t, at::Half> &&      \
        std::is_same_v<cache_t, at::Half> &&    \
        std::is_same_v<output_t, float> &&      \
        (std::is_same_v<index_t, int64_t> ||    \
         std::is_same_v<index_t, int32_t>) && !use_cache_t) { \
      /* Use two half-wave groups: at small D most full-wave lanes are idle, */ \
      /* so a 32-lane group doubles the fraction of useful lanes. int32 */ \
      /* indices take it only behind TBE_ROCM_VBE_HALFWAVE_INT32. */ \
      /* Env-only gate (no JustKnob): FBGEMM_TBE_ROCM_VBE_HALFWAVE_INT32=1. */ \
      static const bool halfwave_int32 = [] {  \
        const char* v = std::getenv("FBGEMM_TBE_ROCM_VBE_HALFWAVE_INT32"); \
        return v != nullptr && std::strcmp(v, "1") == 0; \
      }();                                     \
      if (MAX_D <= 128 &&                      \
          (std::is_same_v<index_t, int64_t> || halfwave_int32)) { \
        [[maybe_unused]] const int max_vecs_per_thread = 1; \
        constexpr int kFixedMaxVecsPerThread = 1; \
        [[maybe_unused]] constexpr int kSubwarpDivisor = 2; \
        [[maybe_unused]] const int kThreadGroupSize = kWarpSizeHost() / kSubwarpDivisor; \
        [[maybe_unused]] constexpr bool kUseVecBlocking = false; \
        return __VA_ARGS__();                  \
      }                                       \
    }                                         \
    {%- endif %}
    {{
       dispatch_non_vec_blocking_kernel(
           items_per_wave64,
           fixed_max_vecs_per_thread_wave64,
           use_subwarp_shuffle=False)
    -}}
    return;                                          \
  }()
#endif
{%- endif %}
{%- if has_wave32 %}
#ifdef FBGEMM_USE_SUBWARP_SHUFFLE
#define {{ dispatch_macro_name }}_WAVE32(MAX_D, ...) \
  [&] {                                              \
    {{
       dispatch_non_vec_blocking_kernel(
           items_per_wave32,
           fixed_max_vecs_per_thread_wave32,
           use_subwarp_shuffle=True)
    -}}
    return;                                          \
  }()
#else
#define {{ dispatch_macro_name }}_WAVE32(MAX_D, ...) \
  [&] {                                              \
    {{
       dispatch_non_vec_blocking_kernel(
           items_per_wave32,
           fixed_max_vecs_per_thread_wave32,
           use_subwarp_shuffle=False)
    -}}
    return;                                          \
  }()
#endif
{%- endif %}
#define {{ dispatch_macro_name }}(MAX_D, ...) \
  [&] {                                       \
{%- if has_wave32 and has_wave64 %}
    if (kWarpSizeHost() == 64) {                                              \
      {{ dispatch_macro_name }}_WAVE64(MAX_D, __VA_ARGS__);                 \
    } else {                                                                \
      {{ dispatch_macro_name }}_WAVE32(MAX_D, __VA_ARGS__);                 \
    }                                                                       \
{%- elif has_wave64 %}
    {{ dispatch_macro_name }}_WAVE64(MAX_D, __VA_ARGS__);                   \
{%- else %}
    {{ dispatch_macro_name }}_WAVE32(MAX_D, __VA_ARGS__);                   \
{%- endif %}
    return;                                   \
  }()
{% endmacro %}

{#-
  /* Generate a dispatch macro for forward kernels that
     has_experimental=False. We generate kernel templates up to
     max_embedding_dim.
   */
#}
{{
  dispatch_optimal_forward_kernel(
      "DISPATCH_OPTIMAL_FORWARD_KERNEL",
      max_embedding_dim
  )
}}

{#-
  /* Generate a dispatch macro for forward kernels that
     has_experimental=True. We generate kernel templates up to
     legacy_max_embedding_dim which <= max_embedding_dim. If max_D is larger
     than legacy_max_embedding_dim, TBE v2 (experimental TBE) will be used
     instead of the legacy kernel.
   */
#}
{{
  dispatch_optimal_forward_kernel(
      "DISPATCH_OPTIMAL_LEGACY_FORWARD_KERNEL",
      legacy_max_embedding_dim
  )
}}

#define DISPATCH_OPTIMAL_NOBAG_FORWARD_KERNEL(DD_, ...)                        \
  [&] {                                                                        \
    {%- for kEmbeddingSize in [4, 8, 16, 32] %}
    if (DD_ <= {{ kEmbeddingSize }}) {                                         \
      constexpr int kEmbeddingSize = {{ kEmbeddingSize }};                     \
      return __VA_ARGS__();                                                    \
    }                                                                          \
    {%- endfor %}
    return;                                                                    \
  }()


#define DISPATCH_KERNEL_FOR_CACHE_CASE(CACHE_CASE_, ...)                       \
  [&] {                                                                        \
    {%- if dense %}
      return __VA_ARGS__();                                                    \
    {%- else %}
    {%- for use_cache in ["false", "true"] %}
    if (CACHE_CASE_ == {{ use_cache }}) {                                      \
      constexpr auto use_cache_t = {{ use_cache }};                            \
      return __VA_ARGS__();                                                    \
    }                                                                          \
    {%- endfor %}
    return;                                                                    \
    {%- endif %}
  }(){%- if supports_chunked %}


// Sets kChunked for TBEs with chunked weights. The chunked kernels only exist
// for FP32/FP16 weights.
#define DISPATCH_CHUNKED_WEIGHTS(CHUNKED_, ...)                                \
  [&] {                                                                        \
    if constexpr (                                                             \
        std::is_same_v<emb_t, float> || std::is_same_v<emb_t, at::Half>) {     \
      if (CHUNKED_) {                                                          \
        constexpr bool kChunked = true;                                        \
        return __VA_ARGS__();                                                  \
      }                                                                        \
    }                                                                          \
    constexpr bool kChunked = false;                                           \
    return __VA_ARGS__();                                                      \
  }()
{%- endif %}

{#-/*
    Launches the forward kernel, or its *_chunked_kernel twin for TBEs with
    chunked weights. chunked_cond is the compile-time condition under which the
    chunked kernel exists (the pooled and nobag ones have no cached variant).
*/#}
{%- macro launch_forward_kernel(kernel, tparams, args, chunked_cond="kChunked") %}
{%- if supports_chunked %}
DISPATCH_CHUNKED_WEIGHTS(chunked_weights, [&] {
  if constexpr ({{ chunked_cond }}) {
    FBGEMM_LAUNCH_KERNEL(
      ({{ kernel[:-7] }}_chunked_kernel{{ tparams }}),{{ args }}
    );
  } else {
    FBGEMM_LAUNCH_KERNEL(
      ({{ kernel }}{{ tparams }}),{{ args }}
    );
  }
});
{%- else %}
FBGEMM_LAUNCH_KERNEL(
  ({{ kernel }}{{ tparams }}),{{ args }}
);
{%- endif %}
{%- endmacro %}


////////////////////////////////////////////////////////////////////////////////
// Kernel Definitions
////////////////////////////////////////////////////////////////////////////////

{%- for nobag in ([True, False] if (not is_gwd) else [False]) %}
{%- set ndesc = "_nobag" if nobag else "" %}
{%- if is_valid_forward_config(nobag, weighted, vbe, is_index_select) %}
{%- set has_experimental = has_experimental_support(dense, nobag, vbe, is_index_select, ssd) %}

{#- /* Generate a separate cuda host to enable global weight decay using Jinja */ #}
{%- set is_gwd_kernel = is_gwd and is_valid_gwd_config(
    dense,
    nobag,
    vbe,
    is_index_select,
    has_global_weight_decay_support=True,
    ssd=ssd) %}
{%- set desc_suffix = get_desc_suffix(is_gwd_kernel) %}
Tensor
{%- if is_index_select %}
batch_index_select_dim0_codegen_forward_cuda(
{%- else %}
{{ mdesc }}_embedding{{ ndesc }}_codegen_forward_{{ desc_suffix }}_cuda(
{%- endif %}
    const Tensor& dev_weights,
    {%- if not dense %}
    const Tensor& uvm_weights,
    const Tensor& lxu_cache_weights,
    const Tensor& weights_placements,
    {%- endif %}
    const Tensor& weights_offsets,
    {%- if not nobag or is_index_select %}
    const Tensor& D_offsets,
    {%- else %}
    const c10::SymInt D_,
    {%- endif %}
    {%- if not nobag %}
    const c10::SymInt total_D_,
    {%- endif %}
    {%- if not nobag or is_index_select %}
    const c10::SymInt max_D_,
    {% endif %}
    const Tensor& indices,
    {%- if not is_index_select %}
    const Tensor& offsets,
    {%- endif %}
    {%- if not nobag %}
    const int64_t pooling_mode,
    {%- endif %}
    {%- if weighted %}
    const Tensor& indice_weights,
    {%- endif %}
    {%- if not dense %}
    const Tensor& {{ locs_or_addrs_tensor }},
    const Tensor& uvm_cache_stats,
    {%- endif %}
    const int64_t output_dtype,
    {%- if is_index_select %}
    const Tensor& output_offsets,
    const Tensor& total_L_offsets,
    const int64_t output_size,
    const int32_t fixed_L_per_warp,
    const int32_t num_warps_per_feature,
    const bool permute_output_dim_0_1
    {%- else %}
    {%- if vbe %}
    const Tensor& vbe_row_output_offsets,
    const Tensor& vbe_b_t_map,
    const c10::SymInt vbe_output_size_,
    const int64_t info_B_num_bits, // int32_t
    const int64_t info_B_mask_int64, // uint32_t
    {%- endif %}
    {%- if is_gwd_kernel %}
    const Tensor& hash_size_cumsum,
    const Tensor& prev_iter_dev,
    const Tensor& learning_rate_tensor,
    const double weight_decay,
    const int64_t iter,
    const double gwd_lower_bound,
    {%- endif %}
    {%- if vbe and not dense %}
    {#- /* Selects the TBE v2 forward, which exists only for the bagged,
          non-VBE, non-SSD configuration. */ #}
    {{ "" if has_experimental else "[[maybe_unused]] " }}const bool is_experimental,
    const std::optional<Tensor>& vbe_output
    {%- else %}
    {{ "" if has_experimental else "[[maybe_unused]] " }}const bool is_experimental
    {%- endif %}
    {%- endif %} {#- /*if is_index_select*/ #}
) {
    {%- if not nobag or is_index_select %}
    {%- else %}
    const int64_t D = D_.guard_int(__FILE__, __LINE__);
    {%- endif %}

    {%- if not nobag %}
    const int64_t total_D = total_D_.guard_int(__FILE__, __LINE__);
    {%- endif %}

    {%- if not nobag or is_index_select %}
    const int64_t max_D = max_D_.guard_int(__FILE__, __LINE__);
    {%- endif %}
    {%- if vbe %}
    const int64_t vbe_output_size = vbe_output_size_.guard_int(__FILE__, __LINE__);
    {%- endif %}

    TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
        {%- if not dense %}
        uvm_weights,
        lxu_cache_weights,
        weights_placements,
        {%- endif %}
        weights_offsets,
        {%- if not nobag or is_index_select %}
        D_offsets,
        {%- endif %}
        indices,
        {%- if not is_index_select %}
        offsets,
        {%- endif %}
        {%- if weighted %}
        indice_weights,
        {%- endif %}
        {%- if not dense %}
        {{ locs_or_addrs_tensor }},
        {%- endif %}
        {%- if vbe %}
        vbe_row_output_offsets,
        vbe_b_t_map,
        {%- endif %}
        {%- if is_index_select %}
        total_L_offsets,
        {%- endif %}
        {%- if is_gwd_kernel %}
        prev_iter_dev,
        {%- endif %}
        dev_weights
    );

    {%- if is_index_select %}
    if (!permute_output_dim_0_1) {
        TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
            output_offsets,
            dev_weights
        );
    }
    {%- endif %}

    CUDA_DEVICE_GUARD(dev_weights);

    {% if is_rocm %}
        if (!rocm::is_supported_cdna()) {
            TORCH_WARN_ONCE("Running on non-CDNA architecture. Performance may be suboptimal.");
        }
        else {
            // Ensure we're running on a supported CDNA architecture (including MI350)
            TORCH_WARN_ONCE("Running on CDNA architecture");
        }
    {%- endif %}

    {%- if not nobag %}
    int32_t T = D_offsets.numel() - 1;
    {%- else %}
    {%- if not is_index_select %}
    int32_t total_L = indices.numel();
    {%- endif %}
    int32_t T = weights_offsets.numel();
    {%- endif %}
    TORCH_CHECK_GT(T, 0);
    // offsets = [B x T  + 1]
    {%- if is_index_select %}
    const auto total_B = num_warps_per_feature * T;
    const int32_t B = num_warps_per_feature;
    {%- else %}
    const auto total_B = offsets.size(0) - 1;
    const int32_t B = total_B / T;
    {%- endif %}
    TORCH_CHECK_GE(B, 0);
    {%- if not nobag or is_index_select %}
    {%- if not nobag %}
    TORCH_CHECK_GT(total_D, 0);
    TORCH_CHECK_EQ(total_D % 4, 0);
    {%- endif %}
    TORCH_CHECK_LE(max_D, {{ max_embedding_dim }});
    {%- elif not is_index_select %}
    TORCH_CHECK_GT(D, 0);
    TORCH_CHECK_EQ(D % 4, 0);
    {%- endif %}
    {%- if vbe %}
    TORCH_CHECK_EQ(vbe_row_output_offsets.numel(), total_B);
    TENSORS_HAVE_SAME_NUMEL(vbe_row_output_offsets, vbe_b_t_map);
    TORCH_CHECK_GE(vbe_output_size, 0);

    // Cast info_B_mask from int64_t to uint32_t
    const uint32_t info_B_mask = info_B_mask_int64;
    {%- endif %}

    {%- if is_gwd_kernel %}
    // convert `learning rate` to float since `learning rate` is float in kernels
    const float learning_rate = learning_rate_tensor.item<float>();
    TORCH_CHECK(learning_rate >= 0, "Expect to apply weight decay but learning rate is < 0");
    warn_if_prev_iter_inexact(prev_iter_dev, iter);
    {%- endif %}

    Tensor output;
    {%- if nobag %}
    SparseType o_dtype = static_cast<SparseType>(output_dtype);
    {%- if is_index_select %}
    TORCH_CHECK(o_dtype == SparseType::FP32 || o_dtype == SparseType::FP16 ||
                o_dtype == SparseType::BF16);

    TORCH_CHECK_GT(fixed_L_per_warp, 0);
    TORCH_CHECK_GT(num_warps_per_feature, 0);
    if (!permute_output_dim_0_1) {
        TORCH_CHECK_GE(output_size, 0);
        TORCH_CHECK_GT(output_offsets.numel(), 0);
    }

    // If permute_output_dim_0_1 is true, output shape is (batch_size * total_D)
    // Else, output shape is (output_size)
    output = at::empty({output_size}, dev_weights.options().dtype(getScalarType(o_dtype)));
    {%- else %}
    TORCH_CHECK(o_dtype == SparseType::FP32 || o_dtype == SparseType::FP16 ||
                o_dtype == SparseType::BF16 || o_dtype == SparseType::INT8);

    int64_t adjusted_D = D;
    if (o_dtype == SparseType::INT8) {
        adjusted_D += T * kINT8QparamsBytes;
    }

    output = at::empty({total_L, adjusted_D}, dev_weights.options().dtype(getScalarType(o_dtype)));
    {%- endif %}
    {%- else %}
    SparseType o_dtype = static_cast<SparseType>(output_dtype);
    TORCH_CHECK(o_dtype == SparseType::FP32 || o_dtype == SparseType::FP16 ||
                o_dtype == SparseType::BF16 || o_dtype == SparseType::INT8);

    {%- if vbe %}
    {%- if dense %}
    output = at::empty(
        {1, vbe_output_size},
        dev_weights.options().dtype(getScalarType(o_dtype))
      );
    {%- else %}
    // Use a 2D tensor to make it compatible with 2D PackedTensorsAccessor of other output
    TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(vbe_row_output_offsets, vbe_output);
    if (vbe_output.has_value()){
      output = vbe_output.value().reshape({1, -1});
    }
    else {
      output = at::empty(
        {1, vbe_output_size},
        dev_weights.options().dtype(getScalarType(o_dtype))
      );
    }
    {%- endif %} {#-/* if dense */#}
    {%- else %}
    int64_t total_adjusted_D = total_D;
    if (o_dtype == SparseType::INT8) {
        total_adjusted_D += T * kINT8QparamsBytes;
    }

    output = at::empty(
        {B, total_adjusted_D},
        dev_weights.options().dtype(getScalarType(o_dtype))
    );
    {%- endif %}
    {%- endif %} // if nobag

    if (B == 0) {
        {%- if vbe %}
        output = output.reshape({-1});
        {%- endif %}
        return output;
    }


    fbgemm_gpu::dispatch_index_types(indices.scalar_type(), "batched_embedding{{ ndesc }}_forward_kernel_1", [&]<typename index_t>() {
    fbgemm_gpu::dispatch_emb_cache_output_types(
        dev_weights.scalar_type(),
        {%- if not dense %}
        lxu_cache_weights.scalar_type(),
        {%- else %}
        dev_weights.scalar_type(),
        {%- endif %}
        output.scalar_type(),
        "batched_embedding{{ ndesc }}_forward_kernel_2",
        [&]<typename emb_t, typename cache_t, typename output_t>() {

        {%- if dense %}
        [[maybe_unused]] bool use_lxu_cache = false;
        {%- else %}
        // Check if LXU cache is used
        bool use_lxu_cache = lxu_cache_weights.numel() > 0;
        {%- endif %}
        {%- if supports_chunked %}
        [[maybe_unused]] const bool chunked_weights = tbe_may_have_chunked_weights(dev_weights);
        {%- endif %}
        {%- if nobag %}
        const auto nobag_warp_size = kWarpSizeHost();
        const auto nobag_warps_per_block =
            kForwardMaxThreads / nobag_warp_size;
        {%- endif %}

        {%- if has_experimental %}
        const bool is_experimental_ = (
            is_experimental
            && !(std::is_same_v<emb_t, uint8_t> || std::is_same_v<output_t, uint8_t>)
        );
        // if max_D > {{ legacy_max_embedding_dim }}, use TBE v2
        if (!is_experimental_ && max_D <= {{ legacy_max_embedding_dim }}) {
        {%- endif %} {#-/* if has_experimental */#}

        {#-/* Sequence TBE Case (nobag=True) ****************************************************/#}
        {%- if nobag %}

        DISPATCH_OPTIMAL_NOBAG_FORWARD_KERNEL({{ "D" if not is_index_select else "max_D" }}, [&] {
          {%- set nobag_small_kernel =
              "batch_index_select_dim0_codegen_forward_small_kernel"
              if is_index_select else
              "{}_embedding_nobag_codegen_forward_unweighted_small_kernel".format(mdesc)
          %}

          {%- set nobag_small_tparams %}<
              emb_t,
              cache_t,
              output_t,
              index_t,
              kEmbeddingSize / 4>
          {%- endset %}
          {%- set nobag_small_args %}
            {%- if is_index_select %}
            div_round_up(total_B, nobag_warps_per_block),
            {%- else %}
            utils::cuda::cap_grid_dim_x(
                div_round_up(total_B, nobag_warps_per_block),
                kForwardMaxThreads,
                at::cuda::getCurrentCUDAStream()),
            {%- endif %}
            dim3(nobag_warp_size, nobag_warps_per_block),
            0,
            at::cuda::getCurrentCUDAStream(),
            PTA_B(dev_weights, emb_t, 1, 64),
            {%- if not dense %}
            PTA_B(uvm_weights, emb_t, 1, 64),
            PTA_B(lxu_cache_weights, cache_t, 2, 64),
            PTA_B(weights_placements, int32_t, 1, 32),
            {%- endif %}
            PTA_B(weights_offsets, int64_t, 1, 32),
            {%- if is_index_select %}
            PTA_B(D_offsets, int32_t, 1, 32),
            {%- else %}
            D,
            {%- endif %}
            FixedDivisor(B),
            PTA_B(indices, index_t, 1, 32),
            {%- if not is_index_select %}
            PTA_B(offsets, index_t, 1, 32),
            {%- endif %}
            {%- if not dense %}
            PTA_B({{ locs_or_addrs_tensor }}, {{ locs_or_addrs_type }}, 1, 32),
            {%- endif %}
            {%- if is_index_select %}
            PTA_B(output_offsets, int64_t, 1, 32),
            PTA_B(total_L_offsets, int64_t, 1, 32),
            fixed_L_per_warp,
            permute_output_dim_0_1,
            {%- endif %}
            PTA_B(output, output_t, {{ "1" if is_index_select else "2" }}, 64)
          {%- endset %}
          {{ launch_forward_kernel(nobag_small_kernel, nobag_small_tparams, nobag_small_args) }}

          return;
        });

        DISPATCH_KERNEL_FOR_CACHE_CASE(use_lxu_cache, [&] {
          {%- set nobag_kernel =
              "batch_index_select_dim0_codegen_forward_kernel"
              if is_index_select else
              "{}_embedding_nobag_codegen_forward_unweighted_kernel".format(mdesc)
          %}
          {%- set nobag_tparams %}
              {%- if dense or is_index_select %}
              <emb_t, cache_t, output_t, index_t, /*kSubwarpDivisor=*/1>
              {%- else %}
              <emb_t, cache_t, output_t, use_cache_t, index_t, /*kSubwarpDivisor=*/1>
              {%- endif %}
          {% endset %}
          {%- set nobag_args %}
            {%- if is_index_select %}
            div_round_up(total_B, nobag_warps_per_block),
            {%- else %}
            utils::cuda::cap_grid_dim_x(
                div_round_up(total_B, nobag_warps_per_block),
                kForwardMaxThreads,
                at::cuda::getCurrentCUDAStream()),
            {%- endif %}
            dim3(nobag_warp_size, nobag_warps_per_block),
            0,
            at::cuda::getCurrentCUDAStream(),
            PTA_B(dev_weights, emb_t, 1, 64),
            {%- if not dense %}
            PTA_B(uvm_weights, emb_t, 1, 64),
            PTA_B(lxu_cache_weights, cache_t, 2, 64),
            PTA_B(weights_placements, int32_t, 1, 32),
            {%- endif %}
            PTA_B(weights_offsets, int64_t, 1, 32),
            {%- if is_index_select %}
            PTA_B(D_offsets, int32_t, 1, 32),
            {%- else %}
            D,
            {%- endif %}
            FixedDivisor(B),
            PTA_B(indices, index_t, 1, 32),
            {%- if not is_index_select %}
            PTA_B(offsets, index_t, 1, 32),
            {%- endif %}
            {%- if not dense %}
            PTA_B({{ locs_or_addrs_tensor }}, {{ locs_or_addrs_type }}, 1, 32),
            uvm_cache_stats.size(0) == 0
                ? nullptr
                : (uvm_cache_stats.data_ptr<int32_t>() + uvm_cache_stats_index::num_conflict_unique_misses),
            {%- endif %}
            {%- if is_index_select %}
            PTA_B(output_offsets, int64_t, 1, 32),
            PTA_B(total_L_offsets, int64_t, 1, 32),
            fixed_L_per_warp,
            permute_output_dim_0_1,
            {%- endif %}
            PTA_B(output, output_t, {{ "1" if is_index_select else "2" }}, 64)
          {%- endset %}
          {{ launch_forward_kernel(nobag_kernel, nobag_tparams, nobag_args, "kChunked && !use_cache_t") }}
          return;
        });


        {#-/* Pooled TBE Case (nobag=False) *********************************/#}
        {%- else %}

        DISPATCH_KERNEL_FOR_CACHE_CASE(use_lxu_cache, [&] {
          {%- set dispatcher =
                "DISPATCH_OPTIMAL_LEGACY_FORWARD_KERNEL"
                if has_experimental
                else "DISPATCH_OPTIMAL_FORWARD_KERNEL"
          %}
          {{ dispatcher }}(max_D, [&] {
            // Other components in TBE (backward, backward_indice_weights) use
            // kFixedMaxVecsPerThread. Thus, the codegen generates
            // kFixedMaxVecsPerThread instead of kMaxVecsPerThread. But
            // kMaxVecsPerThread and kFixedMaxVecsPerThread are the same
            // forward
            constexpr auto kMaxVecsPerThread = kFixedMaxVecsPerThread;

            auto grid = utils::cuda::cap_grid_dim_x(
              cuda_calc_xblock_count(total_B, kForwardMaxThreads / kThreadGroupSize),
              kForwardMaxThreads,
              at::cuda::getCurrentCUDAStream(),
              utils::cuda::BlockCapPolicy::Always);

            {%- if not dense %}
            // For the UVM case, the maximum number of thread blocks to launch is
            // configurable via the FBGEMM_FORWARD_UVM_BLOCK_LIMIT env var. The
            // kernel grid-strides over the workload, so capping the grid is
            // correctness-preserving.
            if (uvm_weights.numel() > 0) {
              static const int32_t uvm_block_limit = [] {
                const char* const value =
                    std::getenv("FBGEMM_FORWARD_UVM_BLOCK_LIMIT");
                return value != nullptr ? std::atoi(value) : 0;
              }();
              if (uvm_block_limit > 0) {
                grid = min(grid, uvm_block_limit);
              }
            }
            {%- endif %}

            {%- set pooled_tparams %}
                <emb_t,
                cache_t,
                output_t,
                {%- if not dense%}
                use_cache_t,
                {%- endif %}
                index_t,
                kMaxVecsPerThread,
                kSubwarpDivisor>
            {%- endset %}
            {%- set pooled_args %}
              grid,
              dim3(kThreadGroupSize, kForwardMaxThreads / kThreadGroupSize),
              0,
              at::cuda::getCurrentCUDAStream(),
              PTA_B(dev_weights, emb_t, 1, 64),
              {%- if not dense %}
              PTA_B(uvm_weights, emb_t, 1, 64),
              PTA_B(lxu_cache_weights, cache_t, 2, 64),
              PTA_B(weights_placements, int32_t, 1, 32),
              {%- endif %}
              PTA_B(weights_offsets, int64_t, 1, 32),
              PTA_B(D_offsets, int32_t, 1, 32),
              {%- if vbe %}
              PTA_B(vbe_row_output_offsets, int64_t, 1, 32),
              PTA_B(vbe_b_t_map, int32_t, 1, 32),
              info_B_num_bits,
              info_B_mask,
              {%- else %}
              FixedDivisor(B),
              {%- endif %}
              PTA_B(indices, index_t, 1, 32),
              PTA_B(offsets, index_t, 1, 32),
              pooling_mode,
              {%- if weighted %}
              PTA_ACC_B(indice_weights, cache_t, 1, 32),
              {%- endif %}
              {%- if not dense %}
              PTA_B({{ locs_or_addrs_tensor }}, {{ locs_or_addrs_type }}, 1, 32),
              uvm_cache_stats.size(0) == 0
                  ? nullptr
                  : (uvm_cache_stats.data_ptr<int32_t>() + uvm_cache_stats_index::num_conflict_unique_misses),
              {%- endif %} // if not dense
              {%- if is_gwd_kernel %}
              PTA_B(hash_size_cumsum, int64_t, 1, 32),
              make_prev_iter_ref(prev_iter_dev),
              learning_rate,
              weight_decay,
              iter,
              gwd_lower_bound,
              {%- endif %} // if not dense
              PTA_B(output, output_t, 2, 64)
            {%- endset %}
            {{ launch_forward_kernel(
                  mdesc ~ "_embedding_codegen_forward_" ~ desc_suffix ~ "_kernel",
                  pooled_tparams,
                  pooled_args,
                  "kChunked && !use_cache_t") }}

            {%- if vbe %}
            output = output.reshape({-1});
            {%- endif %}
            return;
          });
        });

        {#-/* End NoBag Check ***********************************************/#}
        {%- endif %}

        {%- if has_experimental %}
        // if (!is_experimental)
        } else {
            // Allocate num warps per table based on max_D

            const int warp_size = at::cuda::warp_size();
            const int num_warps_per_table = B * div_round_up(max_D, warp_size * 4);
            #ifdef USE_ROCM
              const uint32_t num_warps_per_threadblock = kForwardMaxThreads / (warp_size * 2);
              // HIP enforces a hard 2^32 thread-per-launch limit. Cap the grid
              // only when the unguarded launch would exceed it; the kernel's
              // grid-striding loop handles the overflow.
              // See: https://github.com/ROCm/hip/issues/2253
              const auto grid = utils::cuda::cap_grid_dim_x(
                  cuda_calc_xblock_count(
                      T * num_warps_per_table, num_warps_per_threadblock),
                  warp_size * num_warps_per_threadblock,
                  at::cuda::getCurrentCUDAStream());
            #else
              const uint32_t num_warps_per_threadblock = kForwardMaxThreads / warp_size;
              const auto grid = div_round_up(T * num_warps_per_table, num_warps_per_threadblock);
            #endif

            const auto kernel_func =
              (use_lxu_cache ? split_embedding_codegen_forward_{{ wdesc }}_v2_kernel<
                                  emb_t, cache_t, output_t, index_t, true>
                              : split_embedding_codegen_forward_{{ wdesc }}_v2_kernel<
                                  emb_t, cache_t, output_t, index_t, false>);

            FBGEMM_LAUNCH_KERNEL(
              kernel_func,
              grid,
              dim3(warp_size, num_warps_per_threadblock),
              0,
              at::cuda::getCurrentCUDAStream(),
              dev_weights.data_ptr<emb_t>(),
              uvm_weights.data_ptr<emb_t>(),
              lxu_cache_weights.data_ptr<cache_t>(),
              weights_placements.data_ptr<int32_t>(),
              B,
              T,
              static_cast<PoolingMode>(pooling_mode) == PoolingMode::MEAN,
              use_lxu_cache ? lxu_cache_weights.size(1) : 0,
              static_cast<uint32_t>(max_D),
              FixedDivisor(num_warps_per_table),
              indices.data_ptr<index_t>(),
              {%- if weighted %}
              // TODO: update indice_weights type
              indice_weights.data_ptr<float>(),
              {%- endif %}
              offsets.data_ptr<index_t>(),
              reinterpret_cast<uint32_t*>(D_offsets.data_ptr<int32_t>()),
              weights_offsets.data_ptr<int64_t>(),
              lxu_cache_locations.data_ptr<int32_t>(),
              output.mutable_data_ptr<output_t>()
            );
        }
        {%- endif %} // if has_experimental
        });
      });
  return output;
}


////////////////////////////////////////////////////////////////////////////////
// Op registrations
////////////////////////////////////////////////////////////////////////////////
{%- if not is_index_select %}
TORCH_LIBRARY_FRAGMENT(fbgemm, m) {
    {%- set embedding_codegen_forward_op =
        "{}_embedding{}_codegen_forward_{}_cuda".format(
            mdesc, ndesc, desc_suffix
        )
    %}
    m.def("{{ embedding_codegen_forward_op }}("
          "    Tensor dev_weights, "
          {%- if not dense %}
          "    Tensor uvm_weights, "
          "    Tensor lxu_cache_weights, "
          "    Tensor weights_placements, "
          {%- endif %}
          "    Tensor weights_offsets, "
          {%- if nobag %}
          "    SymInt D, "
          {%- else %}
          "    Tensor D_offsets, "
          "    SymInt total_D, "
          "    SymInt max_D, "
          {%- endif %}
          "    Tensor indices, "
          "    Tensor offsets, "
          {%- if not nobag %}
          "    int pooling_mode, "
          {%- endif %}
          {%- if weighted %}
          "    Tensor indice_weights, "
          {%- endif %}
          {%- if not dense %}
          "    Tensor {{ locs_or_addrs_tensor }}, "
          "    Tensor uvm_cache_stats, "
          {%- endif %}
          "    int output_dtype, "
          {%- if vbe %}
          "    Tensor vbe_row_output_offsets, "
          "    Tensor vbe_b_t_map, "
          "    SymInt vbe_output_size, "
          "    int info_B_num_bits, "
          "    int info_B_mask_int64, "
          {%- endif %}
          {%- if is_gwd_kernel %}
          "    Tensor hash_size_cumsum, "
          "    Tensor prev_iter_dev, "
          "    Tensor learning_rate_tensor, "
          "    float weight_decay, "
          "    int iter, "
          "    float gwd_lower_bound, "
          {%- endif %}
          {%- if vbe and not dense %}
          "    bool is_experimental,"
          "    Tensor? vbe_output"
          {%- else %}
          "    bool is_experimental"
          {%- endif %}
          ") -> Tensor"
          {%- if not dense and not nobag and not vbe %}
          // only split_embedding_codegen_forward_[un]weighted_cuda
          // are tested to be PT2 compliant
          , {PT2_COMPLIANT_TAG}
          {%- endif %}
    );
    DISPATCH_TO_CUDA(
        "{{ embedding_codegen_forward_op }}",
        {{ embedding_codegen_forward_op }}
    );
}
{%- endif %} {#-/* if not is_index_select */#}
{%- endif %} {#-/* if is_valid_forward_config(...) */#}
{%- endfor %} {#-/* for nobag */#}
    // clang-format on
