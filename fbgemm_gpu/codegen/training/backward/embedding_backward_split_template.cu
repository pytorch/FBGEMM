/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// clang-format off
{%- set wdesc = "weighted" if weighted else "unweighted" %}
{%- set ndesc = "_nobag" if nobag else "" %}
{%- set vdesc = "_vbe" if vbe else "" %}
{%- set mdesc = "ssd" if ssd else "split" %}

{%- macro get_desc_suffix(gwd) %}
{%- set gwddesc = "_gwd" if gwd else "" %}
{{- wdesc + vdesc + gwddesc }}
{%- endmacro %}

{%- set locs_or_addrs_tensor = "ssd_row_addrs" if ssd else "lxu_cache_locations" %}
{%- set locs_or_addrs_type = "int64_t" if ssd else "int32_t" %}

#include "fbgemm_gpu/embedding_backward_template_helpers.cuh"
#include "fbgemm_gpu/utils/prev_iter_ref.cuh"
#include "fbgemm_gpu/sparse_ops.h"
#include "fbgemm_gpu/config/feature_gates.h"
#include "fbgemm_gpu/split_embeddings_utils.cuh"
#include "fbgemm_gpu/utils/cuda_utilities.cuh"
#include "fbgemm_gpu/utils/kernel_launcher.cuh"
#include "fbgemm_gpu/utils/ops_utils.h"
#include "fbgemm_gpu/utils/tensor_accessor_builder.h"

{%- if is_rocm %}
#include "fbgemm_gpu/rocm/cdna_guard.h"
{%- endif %}

using Tensor = at::Tensor;
using namespace fbgemm_gpu;

////////////////////////////////////////////////////////////////////////////////
// External Function Declarations
////////////////////////////////////////////////////////////////////////////////

{%- set is_gwd_kernel = is_gwd and is_valid_gwd_config(
    dense,
    nobag,
    vbe,
    is_index_select,
    has_global_weight_decay_support,
    ssd) %}
{%- set desc_suffix = get_desc_suffix(is_gwd_kernel) %}
{#- /* This jinja flag only gates the code generation, i.e.,
    whether to add code chunks for hip_mixed_d WARP kernel
    used in mixed D and VBE cases.
    The feature-gate TBE_ROCM_HIP_BACKWARD_KERNEL
    decides whether the optimized hip_mixed_d_warp kernel will
    be launched. */ #}
{%- set has_hip_optimized_support = is_rocm and
                                    optimizer == "rowwise_adagrad" and
                                    not dense and
                                    not is_index_select and
                                    not is_gwd_kernel and
                                    not nobag and
                                    not ssd %}
{#- /* This jinja flag only gates the code generation, i.e.,
    whether to add code chunks for hip_warp kernel.
    The feature-gate TBE_ROCM_HIP_BACKWARD_KERNEL
    decides whether the optimized hip_warp kernel will
    be launched. */ #}
{%- set has_hip_optimized_nonvbe_support = has_hip_optimized_support and not vbe %}

template <
    typename emb_t,
    typename grad_t,
    typename cache_t,
    typename index_t,
    {%- for ph_name in args.placeholder_tensor_names %}
    typename {{ ph_name + "_ph_t" }},
    {%- endfor %}
    int32_t kFixedMaxVecsPerThread,
    int32_t kSubwarpDivisor,
    bool kUseVecBlocking>
__global__ __launch_bounds__(kMaxThreads) void
{%- if is_index_select %}
batch_index_select_dim0_codegen_backward_kernel_cta_per_row(
{%- else %}
{{ mdesc }}_embedding{{ ndesc }}_backward_codegen_{{ optimizer }}_{{ desc_suffix }}_kernel_cta_per_row_1(
{%- endif %}
    const pta::PackedTensorAccessor64<grad_t, {{ "1" if is_index_select else "2" }}, at::RestrictPtrTraits> grad_output,
    {%- if optimizer != "none" %}
    pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> dev_weights,
    {%- if not dense %}
    pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> uvm_weights,
    pta::PackedTensorAccessor64<cache_t, 2, at::RestrictPtrTraits> lxu_cache_weights,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> weights_placements,
    {%- endif %}
    {%- endif %} // if optimizer != "none"
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> weights_offsets,
    {%- if not nobag or is_index_select %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> D_offsets,
    {%- else %}
    int64_t D,
    {%- endif %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> hash_size_cumsum,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> sorted_linear_indices_run,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_linear_indices_cumulative_run_lengths,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> long_run_ids,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> num_long_run_ids,
    {%- if not nobag %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_infos,
    {%- else %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> sorted_infos,
    {%- endif %}
    {%- if not dense %}
    const pta::PackedTensorAccessor32<{{ locs_or_addrs_type }}, 1, at::RestrictPtrTraits> sorted_{{ locs_or_addrs_tensor }},
    const bool use_uniq_cache_locations [[maybe_unused]],
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> table_unique_indices_offsets [[maybe_unused]],
    {%- endif %}
    {%- if weighted %}
    const pta::PackedTensorAccessor32<at::acc_type<cache_t, true>, 1, at::RestrictPtrTraits> sorted_indice_weights,
    {%- endif %}
    {%- if not dense and optimizer != "none" %}
    bool stochastic_rounding,
    at::PhiloxCudaState stochastic_rounding_philox_args,
    {%- else %}
    pta::PackedTensorAccessor64<{{ "float" if optimizer == "none" else "emb_t" }}, 1, at::RestrictPtrTraits> grad_dev_weights,
    {%- if optimizer == "none" %}
    const int32_t max_D [[maybe_unused]],
    {%- endif %}
    {%- endif %} // if not dense and optimizer != "none"
    {%- if vbe %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> B_offsets,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> row_output_offsets,
    {%- endif %}
    {%- if not nobag %}
    const int32_t info_B_num_bits,
    const uint32_t info_B_mask,
    {%- endif %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> long_run_id_to_really_long_run_ids,
    pta::PackedTensorAccessor32<at::acc_type<cache_t, true>, 2, at::RestrictPtrTraits> temp_grad_accum,
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> grad_accum_counter,
    const int32_t max_segment_length_per_cta,
    const bool use_deterministic_algorithms,
    const int32_t max_vecs_per_thread,
    {%- if is_gwd_kernel %}
    {%- if "prev_iter_dev" not in args.split_function_arg_names %}
    const PrevIterRef prev_iter_dev,
    {%- endif %}
    {%- if "iter" not in args.split_function_arg_names %}
    const int64_t iter,
    {%- endif %}
    const float gwd_lower_bound,
    {%- endif %}
    {%- if ssd %}
    const bool enable_optimizer_offloading [[maybe_unused]],
    {%- endif %}
    {%- if is_index_select %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> grad_offsets,
    const bool permute_output_dim_0_1
    {%- else %}
    {{ args.split_kernel_args | replace_pta_namespace() | join(",\n    ") }}
    {%- endif %}
);

template <
    typename emb_t,
    typename grad_t,
    typename cache_t,
    typename index_t,
    {%- for ph_name in args.placeholder_tensor_names %}
    typename {{ ph_name + "_ph_t" }},
    {%- endfor %}
    int32_t kFixedMaxVecsPerThread,
    int32_t kSubwarpDivisor,
    bool kUseVecBlocking>
__global__ __launch_bounds__(kBackwardMaxThreads) void
{%- if is_index_select %}
batch_index_select_dim0_codegen_backward_kernel_warp_per_row(
{%- else %}
{{ mdesc }}_embedding{{ ndesc }}_backward_codegen_{{ optimizer }}_{{ desc_suffix }}_kernel_warp_per_row_1(
{%- endif %}
    const pta::PackedTensorAccessor64<grad_t, {{ "1" if is_index_select else "2" }}, at::RestrictPtrTraits> grad_output,
    {%- if optimizer != "none" %}
    pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> dev_weights,
    {%- if not dense %}
    pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> uvm_weights,
    pta::PackedTensorAccessor64<cache_t, 2, at::RestrictPtrTraits> lxu_cache_weights,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> weights_placements,
    {%- endif %}
    {%- endif %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> weights_offsets,
    {%- if not nobag or is_index_select %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> D_offsets,
    {%- else %}
    int64_t D,
    {%- endif %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> hash_size_cumsum,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> sorted_linear_indices_run,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_linear_indices_cumulative_run_lengths,
    {%- if not nobag %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_infos,
    {%- else %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> sorted_infos,
    {%- endif %}
    {%- if not dense %}
    const pta::PackedTensorAccessor32<{{ locs_or_addrs_type }}, 1, at::RestrictPtrTraits> sorted_{{ locs_or_addrs_tensor }},
    const bool use_uniq_cache_locations [[maybe_unused]],
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> table_unique_indices_offsets [[maybe_unused]],
    {%- endif %}
    {%- if weighted %}
    const pta::PackedTensorAccessor32<at::acc_type<cache_t, true>, 1, at::RestrictPtrTraits> sorted_indice_weights,
    {%- endif %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_linear_indices_num_runs,
    int32_t max_segment_length_per_warp,
    {%- if not dense and optimizer != "none" %}
    bool stochastic_rounding,
    at::PhiloxCudaState stochastic_rounding_philox_args,
    {%- else %}
    pta::PackedTensorAccessor64<{{ "float" if optimizer == "none" else "emb_t" }}, 1, at::RestrictPtrTraits> grad_dev_weights,
    {%- endif %} // if not dense and optimizer != "none"
    {%- if vbe %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> B_offsets,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> row_output_offsets,
    {%- endif %}
    {%- if not nobag %}
    const int32_t info_B_num_bits,
    const uint32_t info_B_mask,
    {%- endif %}
    const int32_t max_D,
    const int32_t max_vecs_per_thread,
    {%- if is_gwd_kernel %}
    {%- if "prev_iter_dev" not in args.split_function_arg_names %}
    const PrevIterRef prev_iter_dev,
    {%- endif %}
    {%- if "iter" not in args.split_function_arg_names %}
    const int64_t iter,
    {%- endif %}
    const float gwd_lower_bound,
    {%- endif %}
    {%- if ssd %}
    const bool enable_optimizer_offloading [[maybe_unused]],
    {%- endif %}
    {%- if is_index_select %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> grad_offsets,
    const bool permute_output_dim_0_1
    {%- else %}
    {{ args.split_kernel_args | replace_pta_namespace() | join(",\n    ") }}
    {%- endif %}
);

{%- if has_hip_optimized_nonvbe_support %}
#include "fbgemm_gpu/rocm/split_embeddings_common.h"
template <
    typename emb_t,
    typename grad_t,
    typename cache_t,
    typename index_t,
    int32_t kFixedMaxVecsPerThread,
    int32_t kSubwarpDivisor,
    bool kUseVecBlocking,
    int32_t embedding_dim,
    int32_t weight_decay_mode_v>
__global__ void
hip_split_embedding{{ ndesc }}_backward_codegen_{{ optimizer }}_{{ wdesc }}{{ vdesc }}_kernel_warp_per_row_1(
    const pta::PackedTensorAccessor64<grad_t, {{ "1" if is_index_select else "2" }}, at::RestrictPtrTraits> grad_output,
    {%- if optimizer != "none" %}
    pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> dev_weights,
    {%- if not dense %}
    pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> uvm_weights,
    pta::PackedTensorAccessor64<cache_t, 2, at::RestrictPtrTraits> lxu_cache_weights,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> weights_placements,
    {%- endif %}
    {%- endif %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> weights_offsets,
    {%- if not nobag or is_index_select %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> D_offsets,
    {%- else %}
    int64_t D,
    {%- endif %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> hash_size_cumsum,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> sorted_linear_indices_run,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_linear_indices_cumulative_run_lengths,
    {%- if not nobag %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_infos,
    {%- else %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> sorted_infos,
    {%- endif %}
    {%- if not dense %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_lxu_cache_locations,
    const bool use_uniq_cache_locations [[maybe_unused]],
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> table_unique_indices_offsets [[maybe_unused]],
    {%- endif %}
    {%- if weighted %}
    const pta::PackedTensorAccessor32<at::acc_type<cache_t, true>, 1, at::RestrictPtrTraits> sorted_indice_weights,
    {%- endif %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_linear_indices_num_runs,
    int32_t max_segment_length_per_warp,
    {%- if not dense and optimizer != "none" %}
    bool stochastic_rounding,
    at::PhiloxCudaState stochastic_rounding_philox_args,
    {%- else %}
    pta::PackedTensorAccessor64<{{ "float" if optimizer == "none" else "emb_t" }}, 1, at::RestrictPtrTraits> grad_dev_weights,
    {%- endif %} // if not dense and optimizer != "none"
    {%- if not nobag and vbe %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> B_offsets,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> row_output_offsets,
    {%- endif %}
    {%- if not nobag %}
    const int32_t info_B_num_bits,
    const uint32_t info_B_mask,
    {%- endif %}
    const int32_t max_D,
    const int32_t max_vecs_per_thread,
    {%- if is_index_select %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> grad_offsets,
    const bool permute_output_dim_0_1
    {%- else %}
    {{ args.split_kernel_args | replace_pta_namespace() | join(",\n    ") }}
    {%- endif %}
);
{%- endif %}
{%- if has_hip_optimized_support  %}

template <
    typename emb_t,
    typename grad_t,
    typename cache_t,
    typename index_t,
    {%- for ph_name in args.placeholder_tensor_names %}
    typename {{ ph_name + "_ph_t" }},
    {%- endfor %}
    int32_t kFixedMaxVecsPerThread,
    int32_t kSubwarpDivisor,
    bool kUseVecBlocking>
__global__ __launch_bounds__(kBackwardMaxThreads) void
hip_mixed_d_split_embedding{{ ndesc }}_backward_codegen_{{ optimizer }}_{{ wdesc }}{{ vdesc }}_kernel_warp_per_row_1(
    const pta::PackedTensorAccessor64<grad_t, {{ "1" if is_index_select else "2" }}, at::RestrictPtrTraits> grad_output,
    {%- if optimizer != "none" %}
    pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> dev_weights,
    {%- if not dense %}
    pta::PackedTensorAccessor64<emb_t, 1, at::RestrictPtrTraits> uvm_weights,
    pta::PackedTensorAccessor64<cache_t, 2, at::RestrictPtrTraits> lxu_cache_weights,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> weights_placements,
    {%- endif %}
    {%- endif %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> weights_offsets,
    {%- if not nobag or is_index_select %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> D_offsets,
    {%- else %}
    int64_t D,
    {%- endif %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> hash_size_cumsum,
    const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> sorted_linear_indices_run,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_linear_indices_cumulative_run_lengths,
    {%- if not nobag %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_infos,
    {%- else %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> sorted_infos,
    {%- endif %}
    {%- if not dense %}
    const pta::PackedTensorAccessor32<{{ locs_or_addrs_type }}, 1, at::RestrictPtrTraits> sorted_{{ locs_or_addrs_tensor }},
    const bool use_uniq_cache_locations,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> table_unique_indices_offsets,
    {%- endif %}
    {%- if weighted %}
    const pta::PackedTensorAccessor32<at::acc_type<cache_t, true>, 1, at::RestrictPtrTraits> sorted_indice_weights,
    {%- endif %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_linear_indices_num_runs,
    int32_t max_segment_length_per_warp,
    {%- if not dense and optimizer != "none" %}
    bool stochastic_rounding,
    at::PhiloxCudaState stochastic_rounding_philox_args,
    {%- else %}
    pta::PackedTensorAccessor64<{{ "float" if optimizer == "none" else "emb_t" }}, 1, at::RestrictPtrTraits> grad_dev_weights,
    {%- endif %} // if not dense and optimizer != "none"
    {%- if vbe %}
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> B_offsets,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> row_output_offsets,
    {%- endif %}
    {%- if not nobag %}
    const int32_t info_B_num_bits,
    const uint32_t info_B_mask,
    {%- endif %}
    const int32_t max_D,
    const int32_t max_vecs_per_thread,
    {{ args.split_kernel_args | replace_pta_namespace() | join(",\n    ") }}
);

{%- endif %}
{% if is_index_select %}
namespace index_select {
{% else %}
namespace embedding_ops {
{% endif %}


__global__ __launch_bounds__(kMaxThreads) void
split_embedding_backward_codegen_find_long_segments(
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_linear_indices_num_runs,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> sorted_linear_indices_run_lengths,
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> long_run_ids,
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> num_long_run_ids,
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> long_run_id_to_really_long_run_ids,
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> num_really_long_run_ids,
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> grad_accum_counter,
    const int32_t max_segment_length_per_warp,
    const int32_t max_segment_length_per_cta,
    const bool use_deterministic_algorithms);


template <typename grad_t, typename offset_t>
__global__ __launch_bounds__(kMaxThreads) void
grad_mean{{ vdesc }}_kernel(
    pta::PackedTensorAccessor64<grad_t, 2, at::RestrictPtrTraits> grad_output_mean,
    const pta::PackedTensorAccessor64<grad_t, 2, at::RestrictPtrTraits> grad_output,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> D_offsets,
    const pta::PackedTensorAccessor32<offset_t, 1, at::RestrictPtrTraits> offsets,
    {%- if vbe %}
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> grad_offsets,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> b_t_map,
    const int32_t info_B_num_bits,
    const uint32_t info_B_mask
    {%- else %}
    FixedDivisor fd_B
    {%- endif %}
);

template <typename info_pta_t, typename info_t, bool nobag>
__global__ __launch_bounds__(kMaxThreads) void
split_embedding_backward_count_unique_indices_kernel(
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        sorted_linear_indices_num_runs,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        sorted_linear_indices_cumulative_run_lengths,
    const pta::PackedTensorAccessor32<info_pta_t, 1, at::RestrictPtrTraits>
        sorted_infos,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        weights_placements,
    pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        dev_or_uvm_unique_indices,
    const int info_B_num_bits
);

}

{% if is_index_select %}
using namespace index_select;
{% else %}
using namespace embedding_ops;
{% endif %}

////////////////////////////////////////////////////////////////////////////////
// Utility Macros
////////////////////////////////////////////////////////////////////////////////

{%- if is_experimental_optimizer %}

/*
  For the experimental optimizers, kSubwarpDivisor, kFixedMaxVecsPerThread,
  and kUseVecBlocking are fixed to 1 (full warp), {{ fixed_max_vecs_per_thread["backward"] }},
  and true. kThreadGroupSize falls out of kWarpSizeHost() on host (or kWarpSize
  in the kernel body) and equals the full per-arch warp size.
*/
#define DISPATCH_OPTIMAL_KERNEL(MAX_D, ...)                                     \
  [&] {                                                                         \
    constexpr int kSubwarpDivisor = 1;                                          \
    const int kThreadGroupSize = kWarpSizeHost();                                 \
    /* Derive max_vecs_per_thread from the runtime warp width (VEC_SIZE is the  \
       Vec4TAcc width). A compile-time items_per_warp is baked to 256 on ROCm   \
       and would drop dims >= 128 on wave32; this is correct on all archs. */   \
    constexpr int VEC_SIZE = 4;                                                 \
    const int max_vecs_per_thread =                                             \
      (max_D + (kThreadGroupSize * VEC_SIZE) - 1)                               \
      / (kThreadGroupSize * VEC_SIZE);                                          \
    constexpr int kFixedMaxVecsPerThread =                                      \
      {{ fixed_max_vecs_per_thread["backward"] }};                              \
    constexpr bool kUseVecBlocking = true;                                      \
    return __VA_ARGS__();                                                       \
  }()

{%- else %}

/*
  For the non-experimental optimizers, we determine the kernel template
  instantiation that is best optimized for MAX_D and invoke it.

  On ROCm multi-arch builds (both has_wave32 and has_wave64), the wave32
  and wave64 bracket tables are emitted as separate _WAVE{32,64} macros and
  the unified macro picks at runtime via kWarpSizeHost(). Single-wave builds
  emit only the matching table.

  Please see dispatch_optimal_kernel in
  codegen/embedding_common_code_generator.py for more details
*/
{%- if has_wave64 %}
#ifdef FBGEMM_USE_SUBWARP_SHUFFLE
#define DISPATCH_OPTIMAL_KERNEL_WAVE64(MAX_D, ...)                            \
  [&] {                                                                       \
    {{
       dispatch_optimal_kernel(
           items_per_wave64,
           fixed_max_vecs_per_thread["backward"],
           use_subwarp_shuffle=True)
    -}}
  }()
#else
#define DISPATCH_OPTIMAL_KERNEL_WAVE64(MAX_D, ...)                            \
  [&] {                                                                       \
    {{
       dispatch_optimal_kernel(
           items_per_wave64,
           fixed_max_vecs_per_thread["backward"],
           use_subwarp_shuffle=False)
    -}}
  }()
#endif
{%- endif %}

{%- if has_wave32 %}
#ifdef FBGEMM_USE_SUBWARP_SHUFFLE
#define DISPATCH_OPTIMAL_KERNEL_WAVE32(MAX_D, ...)                            \
  [&] {                                                                       \
    {{
       dispatch_optimal_kernel(
           items_per_wave32,
           fixed_max_vecs_per_thread["backward"],
           use_subwarp_shuffle=True)
    -}}
  }()
#else
#define DISPATCH_OPTIMAL_KERNEL_WAVE32(MAX_D, ...)                            \
  [&] {                                                                       \
    {{
       dispatch_optimal_kernel(
           items_per_wave32,
           fixed_max_vecs_per_thread["backward"],
           use_subwarp_shuffle=False)
    -}}
  }()
#endif
{%- endif %}

#define DISPATCH_OPTIMAL_KERNEL(MAX_D, ...)                                   \
  [&] {                                                                       \
{%- if has_wave32 and has_wave64 %}
    if (kWarpSizeHost() == 64) {                                                \
      return DISPATCH_OPTIMAL_KERNEL_WAVE64(MAX_D, __VA_ARGS__);              \
    } else {                                                                  \
      return DISPATCH_OPTIMAL_KERNEL_WAVE32(MAX_D, __VA_ARGS__);              \
    }                                                                         \
{%- elif has_wave64 %}
    return DISPATCH_OPTIMAL_KERNEL_WAVE64(MAX_D, __VA_ARGS__);                \
{%- else %}
    return DISPATCH_OPTIMAL_KERNEL_WAVE32(MAX_D, __VA_ARGS__);                \
{%- endif %}
  }()

{%- endif %}

////////////////////////////////////////////////////////////////////////////////
// Auto generated placeholder tensor dispatch macros
////////////////////////////////////////////////////////////////////////////////

{%- if args.placeholder_tensor_names | length == 0 %}

#define DISPATCH_PLACEHOLDER_TYPES(NAME, ...) \
  return __VA_ARGS__();

{%- else %}

// TODO: create a macro for this
#define DISPATCH_PLACEHOLDER_TYPES({{ args.placeholder_tensor_names | to_upper_placeholder_types() | join(", ") }}, NAME, ...) \
  {%- for ph_name in args.placeholder_tensor_names %}
  at::ScalarType _{{ph_name}}_t =                                       \
    {{ ph_name.upper() + "_T" }};                                       \
  {%- endfor %}
  {%- for ph_combo in args.placeholder_type_combos %}
  if (                                                                  \
    {%- for ph_name, ph_ty in ph_combo.items() %}
    {{ ph_name.upper() + "_T" }} == {{ ph_ty.scalar_type }} &&          \
    {%- endfor %}
    true                                                                \
  ) {                                                                   \
    return (__VA_ARGS__).template operator()<                           \
    {%- for ph_name, ph_ty in ph_combo.items() %}
        {{ ph_ty.primitive_type }}{{ "," if not loop.last }}           \
    {%- endfor  %}
        >();                                                            \
  }                                                                     \
  {%- endfor %}
  else {                                                                \
    TORCH_CHECK(                                                        \
        false, \
        #NAME, \
        " not implemented for ",                                        \
        {%- for ph_name in args.placeholder_tensor_names %}
        "{{ ph_name + "_ph_t" }} = '", toString(_{{ph_name}}_t) , "' ", \
        {%- endfor %}
        ""                                                              \
    );                                                                  \
  }

{%- endif %}


////////////////////////////////////////////////////////////////////////////////
// Helper functions
////////////////////////////////////////////////////////////////////////////////

template<typename func_t, typename bwd_func_t>
int32_t compute_num_groups_and_dynamic_smem_bytes(
    int32_t* num_groups,
    const func_t compute_smem_bytes_fn,
    const bwd_func_t bwd_kernel_fn,
    const int32_t used_shared_bytes) {
  int32_t smem_bytes = 0;
  // Stay under used_shared_kb of shared memory (V100: 64 KB;
  // A100: 96 KB; H100: 144 KB), num_groups must be a power
  // of two.
  while (
      (smem_bytes = compute_smem_bytes_fn(*num_groups))
      >= used_shared_bytes
  ) {
    *num_groups /= 2;
  }
  TORCH_CHECK_GE(*num_groups, 1);

  utils::cuda::set_max_dynamic_smem(bwd_kernel_fn, used_shared_bytes);

  return smem_bytes;
}

////////////////////////////////////////////////////////////////////////////////
// Kernel Definition
////////////////////////////////////////////////////////////////////////////////

{#- /* Generate a separate cuda host to enable global weight decay using Jinja */ #}
{%- set is_gwd_kernel = is_gwd and is_valid_gwd_config(
    dense,
    nobag,
    vbe,
    is_index_select,
    has_global_weight_decay_support,
    ssd) %}
{%- set desc_suffix = get_desc_suffix(is_gwd_kernel) %}

{%- set embedding_cuda_op =
    "batch_index_select_dim0_codegen_backward_cuda"
    if is_index_select
    else "{}_embedding{}_backward_codegen_{}_{}_exact_cuda".format(
    mdesc,
    ndesc,
    optimizer,
    desc_suffix)
%}

Tensor {{ embedding_cuda_op }}(
    const Tensor& grad_output,
    const Tensor& dev_weights,
    {%- if not dense %}
    const Tensor& uvm_weights,
    const Tensor& lxu_cache_weights,
    const Tensor& weights_placements,
    {%- endif %}
    const Tensor& weights_offsets,
    {%- if not nobag or is_index_select %}
    const Tensor& D_offsets,
    const c10::SymInt max_D_,
    {%- else %}
    const c10::SymInt D_,
    {%- endif %}
    {%- if not nobag and not is_index_select %}
    {#- /* Read only by the ROCm-optimized non-VBE warp kernel dispatch below. */ #}
    {{ "" if has_hip_optimized_nonvbe_support else "[[maybe_unused]] " }}const bool mixed_D,
    {%- endif %}
    const Tensor& hash_size_cumsum,
    const int64_t total_hash_size_bits,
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
    {%- endif %}
    {%- if not is_index_select %}
    const int64_t unused_ [[maybe_unused]],
    {%- endif %}
    const int64_t max_segment_length_per_warp,
    {%- if not dense %}
    {%- if optimizer != "none" %}
    const bool stochastic_rounding,
    {%- endif %}
    const int64_t info_B_num_bits, // int32_t
    const int64_t info_B_mask_int64, // uint32_t
    {%- endif %}
    {%- if vbe %}
    const Tensor& B_offsets,
    const Tensor& vbe_row_output_offsets,
    const Tensor& vbe_b_t_map,
    {%- endif %}
    {%- if not is_index_select and not dense %}
    const bool use_uniq_cache_locations,
    const bool use_homogeneous_placements,
    {%- endif %}
    {%- if ssd %}
    const bool enable_optimizer_offloading,
    {%- endif %}
    {%- if is_index_select %}
    const Tensor& grad_offsets,
    const Tensor& total_L_offsets,
    const int32_t fixed_L_per_warp,
    const int32_t num_warps_per_feature,
    const bool permute_output_dim_0_1
    {%- elif optimizer != "none" %}
    {%- if is_gwd_kernel %}
    {%- if "prev_iter_dev" not in args.split_function_arg_names %}
    const Tensor& prev_iter_dev,
    {%- endif %}
    {%- if "iter" not in args.split_function_arg_names %}
    const int64_t iter,
    {%- endif %}
    const double gwd_lower_bound,
    {%- endif %}
    {{ args.split_function_args_no_defaults | join(", ") }}
    {%- else %}
    // This is actually passed via args.split_function_args_no_defaults but explicitly list
    // it here for code readability
    int64_t total_hash_size,
    c10::SymInt total_unique_indices_
    {%- endif %}
) {
    {%- if not nobag or is_index_select %}
    const int64_t max_D = max_D_.guard_int(__FILE__, __LINE__);
    {%- else %}
    const int64_t D = D_.guard_int(__FILE__, __LINE__);
    {%- endif %}

    {%- if "learning_rate" in args.split_kernel_arg_names %}
    // convert `learning rate` to float since `learning rate` is float in kernels
    TORCH_CHECK(learning_rate_tensor.is_cpu(), "learning_rate_tensor tensor needs to be on CPU. Ensure learning_rate_tensor is on CPU or contact FBGEMM team if you get this error.")
    const float learning_rate = learning_rate_tensor.item<float>();
    {%- endif %}

    TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
        {%- if optimizer != "none" %}
        dev_weights,
        {%- endif %}
        {%- if not dense %}
        uvm_weights,
        lxu_cache_weights,
        weights_placements,
        {%- endif %}
        {%- if vbe %}
        B_offsets,
        vbe_row_output_offsets,
        vbe_b_t_map,
        {%- endif %}
        weights_offsets,
        {%- if not nobag or is_index_select %}
        D_offsets,
        {%- endif %}
        hash_size_cumsum,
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
        {%- if is_gwd_kernel %}
        prev_iter_dev,
        {%- endif %}
        grad_output);

    {%- if is_index_select %}
    if (!permute_output_dim_0_1) {
        TENSORS_ON_SAME_CUDA_GPU_IF_NOT_OPTIONAL(
            grad_offsets,
            dev_weights
        );
    }
    {%- endif %}

    {%- if is_gwd_kernel %}
    warn_if_prev_iter_inexact(prev_iter_dev, iter);
    {%- endif %}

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

    {%- if nobag and not is_index_select %}
    auto max_D = D;
    {%- endif %}
    {%- if not is_index_select %}
    TORCH_CHECK_LE(max_D, {{ max_embedding_dim }});
    {%- endif %}

    {%- if optimizer == "none" %}
    const auto total_unique_indices = total_unique_indices_.guard_int(__FILE__, __LINE__);
    // Gradients are FP32 regardless of weight precision.
    auto grad_dev_weights = at::empty({total_unique_indices * max_D}, dev_weights.options().dtype(at::kFloat));
    {%- else %}
    // Set total_unique_indices to total num indices by default
    const auto total_unique_indices = indices.numel();
    {%- if dense %}
    auto grad_dev_weights = zeros_like(dev_weights);
    {%- endif %}
    {%- endif %}

    // short-circuit if there are zero indices.
    if (indices.numel() == 0) {
        {%- if dense %}
        return grad_dev_weights;
        {%- elif optimizer == "none" %}
        return at::sparse_coo_tensor(
            at::empty({1, 0}, indices.options()),
            grad_dev_weights.reshape({0, max_D}),
            {total_hash_size, max_D},
            dev_weights.options().dtype(at::kFloat).layout(at::kSparse)
        );
        {%- else %}
        return Tensor();
        {%- endif %}
    }

    {%- if not nobag %}
    int32_t T = D_offsets.numel() - 1;
    {%- else %}
    int32_t T = weights_offsets.numel();
    {%- endif %}

    TORCH_CHECK_GT(T, 0);
    // offsets = [B x T  + 1]
    {%- if is_index_select %}
    const auto total_B = num_warps_per_feature * T;
    {%- else %}
    const auto total_B = offsets.size(0) - 1;
    {%- endif %}
    TORCH_CHECK_GT(total_B, 0);

    {%- if vbe %}
    TORCH_CHECK_EQ(B_offsets.numel(), T + 1);
    TORCH_CHECK_EQ(vbe_row_output_offsets.numel(), total_B);
    TENSORS_HAVE_SAME_NUMEL(vbe_row_output_offsets, vbe_b_t_map);
    {%- endif %}

    {%- if dense %}
    int32_t info_B_num_bits;
    uint32_t info_B_mask;
    std::tie(info_B_num_bits, info_B_mask) = adjust_info_B_num_bits(total_B / T, T);
    {%- else %}
    // Cast info_B_mask from int64_t to uint32_t
    const uint32_t info_B_mask = info_B_mask_int64;
    {%- endif %}

    // V100: 96 KB; A100: 160 KB; H100: 228 KB.
    int max_shared_bytes = 0;
#ifndef USE_ROCM
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_shared_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_weights.get_device()));
#else
    // MI100 has 64 KB local memory (shared memory) per workgroup
    max_shared_bytes = 64 << 10;
#endif
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    int shared_kb = max_shared_bytes >> 10;
    // V100: 64 KB; A100: 96 KB; H100: 144 KB
#ifndef USE_ROCM
    // Use 2/3 of the available GPU shared mem; leave rooms for L1$.
    int used_shared_kb = round_down(shared_kb * 2 / 3, 16);
    TORCH_CHECK_GT(used_shared_kb, 0);
#else
    // MI100 has independent shared mem and L1
    int used_shared_kb = shared_kb;
#endif
    const int used_shared_bytes = used_shared_kb << 10;

    Tensor linear_indices, linear_indices_sorted, infos_sorted,
        sorted_linear_indices_run, sorted_linear_indices_run_lengths,
        sorted_linear_indices_num_runs,
        sorted_linear_indices_cumulative_run_lengths;
    std::tie(
        linear_indices,
        linear_indices_sorted,
        infos_sorted,
        sorted_linear_indices_run,
        sorted_linear_indices_run_lengths,
        sorted_linear_indices_num_runs,
        sorted_linear_indices_cumulative_run_lengths) =
        transpose_embedding_input(
            hash_size_cumsum,
            total_hash_size_bits,
            indices,
            {{ "offsets" if not is_index_select else "Tensor()" }},
            {{ "true" if nobag else "false" }},
            {{ "std::optional<Tensor>(vbe_b_t_map)" if vbe else "std::optional<Tensor>()" }},
            info_B_num_bits,
            info_B_mask,
            total_unique_indices,
            {%- if is_index_select %}
            true, // is_index_select
            std::optional<Tensor>(total_L_offsets),
            fixed_L_per_warp,
            num_warps_per_feature
            {%- else %}
            false // is_index_select
            {%- endif %}
        );

    {%- if not dense %}
    Tensor {{ locs_or_addrs_tensor }}_sorted = {{ locs_or_addrs_tensor }};
    Tensor table_unique_indices_offsets;
    if ({{ locs_or_addrs_tensor }}.size(0) > 0) {
      if (use_uniq_cache_locations) {
        if (!use_homogeneous_placements) {
          // When use_uniq_cache_locations=true, {{ locs_or_addrs_tensor }} are unique
          // and sorted in an ascending order based on the linear cache indices.
          // Linear cache indices of tables that are not placed in cache are set
          // to a sentinel value (i.e., the sum of hash sizes of all embedding
          // tables).  Since the sentinel value is larger than the max linear
          // cache index value, the {{ locs_or_addrs_tensor }} can be sorted differently
          // than the sorted_linear_indices.
          //
          // For this reason, the run ids of sorted and unique
          // {{ locs_or_addrs_tensor }} can be different from those of the
          // sorted_linear_indices.  We need the following code to compute
          // table_unique_indices_offsets which contains the differences between
          // {{ locs_or_addrs_tensor }} run ids and sorted_linear_indices run ids.
          auto dev_or_uvm_unique_indices = at::zeros_like(weights_placements);

          FBGEMM_LAUNCH_KERNEL(
            (split_embedding_backward_count_unique_indices_kernel<
                {{ "int64_t" if nobag else "int32_t" }},
                {{ "int64_t" if nobag else "uint32_t" }},
                {{ "true" if nobag else "false" }}
                >),
            utils::cuda::cap_grid_dim_x_from_workload(
                total_unique_indices, kMaxThreads, at::cuda::getCurrentCUDAStream()),
            kMaxThreads,
            0,
            at::cuda::getCurrentCUDAStream(),
            PTA_B(sorted_linear_indices_num_runs, int32_t, 1, 32),
            PTA_B(sorted_linear_indices_cumulative_run_lengths, int32_t, 1, 32),
            PTA_B(infos_sorted, {{ "int64_t" if nobag else "int32_t" }}, 1, 32),
            PTA_B(weights_placements, int32_t, 1, 32),
            PTA_B(dev_or_uvm_unique_indices, int32_t, 1, 32), info_B_num_bits
          );

          table_unique_indices_offsets =
            fbgemm_gpu::asynchronous_complete_cumsum_gpu(dev_or_uvm_unique_indices).to(at::kInt);
        }
      }
      else {
        {{ locs_or_addrs_tensor }}_sorted = at::empty_like({{ locs_or_addrs_tensor }});
        size_t temp_storage_bytes = 0;
        AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "{{ embedding_cuda_op }}_1", [&] {
        AT_CUDA_CHECK(radix_sort_pairs(
              nullptr,
              temp_storage_bytes,
              linear_indices.data_ptr<index_t>(),
              linear_indices_sorted.data_ptr<index_t>(),
              {{ locs_or_addrs_tensor }}.data_ptr<{{ locs_or_addrs_type }}>(),
              {{ locs_or_addrs_tensor }}_sorted.data_ptr<{{ locs_or_addrs_type }}>(),
              linear_indices.numel(),
              0,
              total_hash_size_bits,
              at::cuda::getCurrentCUDAStream()));

        auto temp_storage = at::empty(
            {static_cast<int64_t>(temp_storage_bytes)},
            indices.options().dtype(at::kByte));

        AT_CUDA_CHECK(radix_sort_pairs(
              temp_storage.data_ptr(),
              temp_storage_bytes,
              linear_indices.data_ptr<index_t>(),
              linear_indices_sorted.data_ptr<index_t>(),
              {{ locs_or_addrs_tensor }}.data_ptr<{{ locs_or_addrs_type }}>(),
              {{ locs_or_addrs_tensor }}_sorted.data_ptr<{{ locs_or_addrs_type }}>(),
              linear_indices.numel(),
              0,
              total_hash_size_bits,
              at::cuda::getCurrentCUDAStream()));
        });
      }
    }

    if ({{ locs_or_addrs_tensor }}.size(0) == 0 || !use_uniq_cache_locations || use_homogeneous_placements) {
        table_unique_indices_offsets = at::zeros_like(weights_placements);
    }
    {%- endif %}

    {%- if has_hip_optimized_nonvbe_support %}
    {%- set hip_kernel = "hip_split_embedding{}_backward_codegen_{}_{}{}_kernel_warp_per_row_1".format(
            ndesc,
            optimizer,
            wdesc,
            vdesc,
            )
    %}
    {%- endif %}

    {%- if has_hip_optimized_support  %}
    {%- set hip_mixed_d_warp_kernel = "hip_mixed_d_split_embedding{}_backward_codegen_{}_{}{}_kernel_warp_per_row_1".format(
            ndesc,
            optimizer,
            wdesc,
            vdesc,
            )
    %}
    {%- endif %}

    fbgemm_gpu::dispatch_index_types(indices.scalar_type(), "{{ embedding_cuda_op }}_2", [&]<typename index_t>() {
    fbgemm_gpu::dispatch_emb_grad_cache_types(
        dev_weights.scalar_type(),
        aligned_grad_output.scalar_type(),
        {%- if not dense %}
        lxu_cache_weights.scalar_type(),
        {%- else %}
        dev_weights.scalar_type(),
        {%- endif %}
            "{{ embedding_cuda_op }}",
        [&]<typename emb_t, typename grad_t, typename cache_t>() {
            {%- if weighted %}
            auto indice_weights_sorted = at::empty_like(indice_weights);
            {
            size_t temp_storage_bytes = 0;
            AT_CUDA_CHECK(radix_sort_pairs(
                nullptr,
                temp_storage_bytes,
                linear_indices.data_ptr<index_t>(),
                linear_indices_sorted.data_ptr<index_t>(),
                indice_weights.data_ptr<at::acc_type<cache_t, true>>(),
                indice_weights_sorted.data_ptr<at::acc_type<cache_t, true>>(),
                linear_indices.numel(),
                0,
                total_hash_size_bits,
                at::cuda::getCurrentCUDAStream()));

            auto temp_storage = at::empty(
                {static_cast<int64_t>(temp_storage_bytes)},
                indices.options().dtype(at::kByte));

            AT_CUDA_CHECK(radix_sort_pairs(
                temp_storage.data_ptr(),
                temp_storage_bytes,
                linear_indices.data_ptr<index_t>(),
                linear_indices_sorted.data_ptr<index_t>(),
                indice_weights.data_ptr<at::acc_type<cache_t, true>>(),
                indice_weights_sorted.data_ptr<at::acc_type<cache_t, true>>(),
                linear_indices.numel(),
                0,
                total_hash_size_bits,
                at::cuda::getCurrentCUDAStream()));
            }
            {%- endif %}

            // early memory release
            linear_indices.reset();
            linear_indices_sorted.reset();

            {%- if vbe %}
            const auto grad_output_reshaped = aligned_grad_output.reshape({1, -1});
            {%- else %}
            const auto grad_output_reshaped = aligned_grad_output;
            {%- endif %}

            auto grad_output_accessor = PTA_B(
                grad_output_reshaped,
                grad_t,
                {{ "1" if is_index_select else "2" }},
                64
            ).build("{{ embedding_cuda_op }}.1");

            {%- if not nobag %}
            Tensor grad_output_mean;
            if (static_cast<PoolingMode>(pooling_mode) == PoolingMode::MEAN) {
                grad_output_mean = at::empty_like(grad_output_reshaped);

                const int grad_mean_warp_size = at::cuda::warp_size();
                FBGEMM_LAUNCH_KERNEL(
                    (grad_mean{{ vdesc }}_kernel<grad_t, index_t>),
                    utils::cuda::cap_grid_dim_x(
                        div_round_up(total_B, kMaxThreads / grad_mean_warp_size),
                        kMaxThreads,
                        at::cuda::getCurrentCUDAStream()),
                    dim3(grad_mean_warp_size, kMaxThreads / grad_mean_warp_size),
                    0,
                    at::cuda::getCurrentCUDAStream(),
                    PTA_B(grad_output_mean, grad_t, 2, 64),
                    PTA_B(grad_output_reshaped, grad_t, 2, 64),
                    PTA_B(D_offsets, int32_t, 1, 32),
                    PTA_B(offsets, index_t, 1, 32),
                    {%- if vbe %}
                    PTA_B(vbe_row_output_offsets, int64_t, 1, 32),
                    PTA_B(vbe_b_t_map, int32_t, 1, 32),
                    info_B_num_bits,
                    info_B_mask
                    {%- else %}
                    FixedDivisor(total_B / T)
                    {%- endif %}
                );

                grad_output_accessor = PTA_B(grad_output_mean, grad_t, 2, 64).build("{{ embedding_cuda_op }}.2");
            }
            {%- endif %}

            {%- if not dense and optimizer != "none" %}
            at::PhiloxCudaState rng_engine_inputs;
            if constexpr (!std::is_same_v<emb_t, float>) { if (stochastic_rounding) {
                auto gen = at::cuda::detail::getDefaultCUDAGenerator();
                std::lock_guard<std::mutex> lock(gen.mutex());
                rng_engine_inputs =
                    at::check_generator<at::CUDAGeneratorImpl>(gen)
                        ->philox_cuda_state(4);
            } }
            {%- endif %}

            DISPATCH_OPTIMAL_KERNEL(max_D, [&] {
                auto long_run_ids = at::empty({indices.numel()}, sorted_linear_indices_run_lengths.options());
                auto num_long_run_ids = at::zeros({1}, indices.options().dtype(at::kInt));

                const bool use_deterministic_algorithms = at::globalContext().deterministicAlgorithms();

                {% if is_rocm %}
                    const int max_segment_length_per_cta = 4096;
                {% else %}
                    //optimize for B200
                    const auto device_properties = at::cuda::getCurrentDeviceProperties();
                    int default_segment_length = 1024;
                    const bool b200_feature_enabled = (device_properties->major >= 10) && fbgemm_gpu::config::is_feature_enabled(fbgemm_gpu::config::FeatureGateName::TBE_USE_TUNED_SEGMENT_LENGTHS_CTA_B200);
                    if (b200_feature_enabled) {
                      default_segment_length = 4096;
                    }
                    // Debug logging - remove after verification
                    TORCH_WARN_ONCE("TBE B200 optimization: device_major=", device_properties->major,
                                    ", feature_enabled=", b200_feature_enabled,
                                    ", segment_length=", default_segment_length);
                    const int max_segment_length_per_cta = default_segment_length;

                {%- endif %}

                auto long_run_id_to_really_long_run_ids =
                    at::empty({indices.numel()}, sorted_linear_indices_run_lengths.options());

                // A run needs partial-gradient slots only when it is longer than
                // max_segment_length_per_cta (M), so at most numel / M runs do.
                // Non-deterministic mode uses one shared slot per such run.
                // Deterministic mode uses one slot per CTA: a run of length s > M
                // takes ceil(s / M) <= floor(s / M) + 1 <= 2 * floor(s / M) slots,
                // and the floor(s / M) terms sum to at most floor(numel / M), so
                // 2 * floor(numel / M) slots are always enough.
                const auto max_really_long_runs = indices.numel() / max_segment_length_per_cta;
                auto num_really_long_run_ids = at::zeros({1}, indices.options().dtype(at::kInt));
                auto grad_accum_counter = at::empty(
                    use_deterministic_algorithms ? 2 * max_really_long_runs : max_really_long_runs,
                    indices.options().dtype(at::kInt));

                constexpr auto fls_ctx = "find_long_segments";
                FBGEMM_LAUNCH_KERNEL(
                    split_embedding_backward_codegen_find_long_segments,
                    utils::cuda::cap_grid_dim_x_from_workload(
                        total_unique_indices, kMaxThreads, at::cuda::getCurrentCUDAStream()),
                    kMaxThreads,
                    0,
                    at::cuda::getCurrentCUDAStream(),
                    PTA_B(sorted_linear_indices_num_runs, int32_t, 1, 32).build(fls_ctx),
                    PTA_B(sorted_linear_indices_run_lengths, int32_t, 1, 32).build(fls_ctx),
                    PTA_B(long_run_ids, int32_t, 1, 32).build(fls_ctx),
                    PTA_B(num_long_run_ids, int32_t, 1, 32).build(fls_ctx),
                    PTA_B(long_run_id_to_really_long_run_ids, int32_t, 1, 32).build(fls_ctx),
                    PTA_B(num_really_long_run_ids, int32_t, 1, 32).build(fls_ctx),
                    PTA_B(grad_accum_counter, int32_t, 1, 32).build(fls_ctx),
                    max_segment_length_per_warp,
                    max_segment_length_per_cta,
                    use_deterministic_algorithms
                );

                // A temp buffer to accumulate gradients with atomics, or to hold
                // per-CTA partial gradients in deterministic mode.
                const auto temp_grad_accum_options =
                    aligned_grad_output.options().dtype(std::is_same_v<cache_t, double> ? at::kDouble : at::kFloat);
                auto temp_grad_accum = use_deterministic_algorithms
                    ? at::empty({grad_accum_counter.numel(), max_D}, temp_grad_accum_options)
                    : at::zeros({grad_accum_counter.numel(), max_D}, temp_grad_accum_options);

                {%- if has_hip_optimized_support  %}
                const static auto use_hip_kernel = fbgemm_gpu::config::is_feature_enabled(fbgemm_gpu::config::FeatureGateName::TBE_ROCM_HIP_BACKWARD_KERNEL);
                {%- endif %}

                DISPATCH_PLACEHOLDER_TYPES(
                  {%- for ph_name in args.placeholder_tensor_names %}
                  {{ ph_name + "_dev" }}.scalar_type(),
                  {%- endfor %}
                  "{{ mdesc }}_embedding_backward_{{ optimizer }}_exact_placeholder_type_kernel",
                  [&]{% if args.placeholder_tensor_names %}<{% for ph_name in args.placeholder_tensor_names %}typename {{ ph_name + "_ph_t" }}{{ ", " if not loop.last }}{% endfor %}>{% endif %}() {

                    {%- set cta_kernel =
                        "batch_index_select_dim0_codegen_backward_kernel_cta_per_row"
                        if is_index_select else
                        "{}_embedding{}_backward_codegen_{}_{}_kernel_cta_per_row_1".format(
                            mdesc,
                            ndesc,
                            optimizer,
                            desc_suffix,
                        )
                    %}

                    auto backward_cta_per_row_kernel =
                        {{ cta_kernel }}
                            <emb_t,
                             grad_t,
                             cache_t,
                             index_t,
                             {%- for ph_name in args.placeholder_tensor_names %}
                             {{ ph_name + "_ph_t" }},
                             {%- endfor %}
                             kFixedMaxVecsPerThread,
                             kSubwarpDivisor,
                             kUseVecBlocking>;

                    constexpr auto kCacheAccBytes = sizeof(at::acc_type<cache_t, true>);
                    auto thread_group_size = kThreadGroupSize;
                    const int cta_warp_size = at::cuda::warp_size();
                    {% if is_rocm %}
                    int32_t total_L = indices.numel();
                    int32_t num_cta_per_row_groups;
                    int32_t work_group_size;
                    if (total_L/total_B > 1) {
                        num_cta_per_row_groups = (kMaxThreads/4) / cta_warp_size;
                        work_group_size = (kMaxThreads/4);
                    }
                    else {
                        num_cta_per_row_groups = kMaxThreads / cta_warp_size;
                        work_group_size = kMaxThreads;
                    }
                    {%- else %}
                    // A 1024-thread CTA holds a whole SM's register file at 50
                    // regs/thread (50% occupancy) and spends most of a short
                    // long-run on cross-warp reduction. FBGEMM_BWD_CTA_THREADS
                    // (a power of two in [64, kMaxThreads]) shrinks it.
                    static const int32_t cta_threads = []() -> int32_t {
                      const char* v = std::getenv("FBGEMM_BWD_CTA_THREADS");
                      if (v == nullptr || v[0] == '\0') {
                        return kMaxThreads;
                      }
                      const int32_t parsed = std::atoi(v);
                      // The cta_per_row cross-warp smem reduction only folds a
                      // power-of-two number of warps; other counts would drop
                      // the upper warps' partial gradients.
                      if (parsed >= 64 && parsed <= kMaxThreads &&
                          (parsed & (parsed - 1)) == 0) {
                        return parsed;
                      }
                      TORCH_WARN_ONCE(
                          "FBGEMM_BWD_CTA_THREADS=", v,
                          " ignored: must be a power of two in [64, ",
                          kMaxThreads, "]; using ", kMaxThreads, " threads.");
                      return kMaxThreads;
                    }();
                    int32_t num_cta_per_row_groups = cta_threads / cta_warp_size;
                    const int32_t work_group_size = cta_threads;
                    {%- endif %}{# /*if is_rocm*/ #}

                    // Compute shared memory size for cta_per_row. These smem-sizing
                    // params default to the launched kernel's (cta_warp_size, max_vecs_per_thread);
                    // the max_D <= 128 override below re-instantiates a smaller kernel and updates them.
                    int cta_smem_group_size = cta_warp_size;
                    int cta_smem_vecs = max_vecs_per_thread;
                    {%- if has_hip_optimized_support and has_wave64 %}
                    // max_D <= 128 uses a 32-lane thread group: half a wave64
                    // warp. kThreadGroupSize is kWarpSize / kSubwarpDivisor, so a
                    // 32-lane group on wave64 is kSubwarpDivisor = 64 / 32 = 2.
                    // This is a wave64-only optimization: on wave32 the default
                    // full-warp kernel is already a 32-lane group and doubling
                    // the group count would oversubscribe threads, so gate on the
                    // running device being wave64 when this build also has wave32.
                    if (max_D <= 128{% if has_wave32 %} && kWarpSizeHost() == 64{% endif %}) {
                        backward_cta_per_row_kernel =
                        {{ cta_kernel }}
                            <emb_t,
                             grad_t,
                             cache_t,
                             index_t,
                             {%- for ph_name in args.placeholder_tensor_names %}
                             {{ ph_name + "_ph_t" }},
                             {%- endfor %}
                             1,
                             2,
                             false>;
                        num_cta_per_row_groups = num_cta_per_row_groups * 2;
                        thread_group_size = 32;
                        cta_smem_group_size = 32;
                        cta_smem_vecs = 1;
                        // Notice that, kThreadGroupSize * kFixedMaxVecsPerThread * vec_width should >= max_D
                    }
                    {%- endif %}
                    const size_t cta_per_row_smem_bytes = compute_num_groups_and_dynamic_smem_bytes(
                        &num_cta_per_row_groups,
                        [&] (int num_groups) {
                          return num_groups * kCacheAccBytes * 4 * cta_smem_group_size * cta_smem_vecs;
                        },
                        backward_cta_per_row_kernel,
                        used_shared_bytes
                    );
                    const auto cta_blockSize = dim3(thread_group_size, num_cta_per_row_groups);

                    const auto cta_per_row_grid_size = utils::cuda::cap_grid_dim_x(
                            cuda_calc_xblock_count(total_unique_indices, work_group_size),
                            thread_group_size * num_cta_per_row_groups, // block size
                            at::cuda::getCurrentCUDAStream(),
                            utils::cuda::BlockCapPolicy::Always);

                    FBGEMM_LAUNCH_KERNEL(
                        backward_cta_per_row_kernel,
                        cta_per_row_grid_size,
                        cta_blockSize,
                        cta_per_row_smem_bytes,
                        at::cuda::getCurrentCUDAStream(),
                        grad_output_accessor,
                        {%- if optimizer != "none" %}
                        {%- if not dense %}
                        PTA_B(dev_weights, emb_t, 1, 64),
                        PTA_B(uvm_weights, emb_t, 1, 64),
                        PTA_B(lxu_cache_weights, cache_t, 2, 64),
                        PTA_B(weights_placements, int32_t, 1, 32),
                        {%- else %}
                        PTA_B(dev_weights, emb_t, 1, 64),
                        {%- endif %}
                        {%- endif %} // if optimizer != "none"
                        PTA_B(weights_offsets, int64_t, 1, 32),
                        {%- if not nobag or is_index_select %}
                        PTA_B(D_offsets, int32_t, 1, 32),
                        {%- else %}
                        D,
                        {%- endif %}
                        PTA_B(hash_size_cumsum, int64_t, 1, 32),
                        PTA_B(sorted_linear_indices_run, index_t, 1, 32),
                        PTA_B(sorted_linear_indices_cumulative_run_lengths, int32_t, 1, 32),
                        PTA_B(long_run_ids, int32_t, 1, 32),
                        PTA_B(num_long_run_ids, int32_t, 1, 32),
                        {%- if not nobag %}
                        PTA_B(infos_sorted, int32_t, 1, 32),
                        {%- else %}
                        PTA_B(infos_sorted, int64_t, 1, 32),
                        {%- endif %}
                        {%- if not dense %}
                        PTA_B({{ locs_or_addrs_tensor }}_sorted, {{ locs_or_addrs_type }}, 1, 32),
                        use_uniq_cache_locations,
                        PTA_B(table_unique_indices_offsets, int32_t, 1, 32),
                        {%- endif %}
                        {%- if weighted %}
                        PTA_ACC_B(indice_weights_sorted, cache_t, 1, 32),
                        {%- endif %}
                        {%- if not dense and optimizer != "none" %}
                        stochastic_rounding,
                        rng_engine_inputs,
                        {%- else %}
                        PTA_B(grad_dev_weights, {{ "float" if optimizer == "none" else "emb_t" }}, 1, 64),
                        {%- if optimizer == "none" %}
                        max_D,
                        {%- endif %}
                        {%- endif %} // if not dense and optimizer != "none"
                        {%- if vbe %}
                        PTA_B(B_offsets, int32_t, 1, 32),
                        PTA_B(vbe_row_output_offsets, int64_t, 1, 32),
                        {%- endif %}
                        {%- if not nobag %}
                        info_B_num_bits,
                        info_B_mask,
                        {%- endif %}
                        PTA_B(long_run_id_to_really_long_run_ids, int32_t, 1, 32),
                        PTA_ACC_B(temp_grad_accum, cache_t, 2, 32),
                        PTA_B(grad_accum_counter, int32_t, 1, 32),
                        max_segment_length_per_cta,
                        use_deterministic_algorithms,
                        max_vecs_per_thread,
                        {%- if is_gwd_kernel %}
                        make_prev_iter_ref(prev_iter_dev),
                        {%- if "iter" not in args.split_function_arg_names %}
                        iter,
                        {%- endif %}
                        gwd_lower_bound,
                        {%- endif %}
                        {%- if ssd %}
                        enable_optimizer_offloading,
                        {%- endif %}
                        {%- if is_index_select %}
                        PTA_B(grad_offsets, int64_t, 1, 32),
                        permute_output_dim_0_1
                        {%- else %}
                        {{ args.split_kernel_arg_constructors | make_pta_acc_builder_format() | join(",\n                        ") }}
                        {%- endif %}
                    );

                    {%- set warp_kernel =
                        "batch_index_select_dim0_codegen_backward_kernel_warp_per_row"
                        if is_index_select else
                        "{}_embedding{}_backward_codegen_{}_{}_kernel_warp_per_row_1".format(
                            mdesc,
                            ndesc,
                            optimizer,
                            desc_suffix,
                        )
                    %}
                    {%- if is_rocm %}
                    // When both 'has_hip_optimized_support' and 'has_hip_optimized_nonvbe_support' are False, we use the default kernel.
                    {%- endif %}
                    auto backward_warp_per_row_kernel =
                        {{ warp_kernel }}
                            <emb_t,
                             grad_t,
                             cache_t,
                             index_t,
                             {%- for ph_name in args.placeholder_tensor_names %}
                             {{ ph_name + "_ph_t" }},
                             {%- endfor %}
                             kFixedMaxVecsPerThread,
                             kSubwarpDivisor,
                             kUseVecBlocking>;

                    // Compute shared memory size for warp_per_row
                    {%- if is_rocm %}
                        int32_t num_warp_per_row_groups;
                        if (total_L/total_B > 1){
                            num_warp_per_row_groups = (kBackwardMaxThreads/2) / kThreadGroupSize;
                        }
                        else{
                            num_warp_per_row_groups = kBackwardMaxThreads / kThreadGroupSize;
                        }
                    {%- else %}
                        int32_t num_warp_per_row_groups = kBackwardMaxThreads / kThreadGroupSize;
                    {%- endif %}
                    {%- if is_rocm %}
                    // In ROCm, we override the thread group size when max_D <= 128.
                    auto warp_thread_group_size = kThreadGroupSize;
                    {%- endif %}
                    {%- if has_hip_optimized_support %}
                    // If the flag is set (use_hip_kernel=true), hip_warp kernel is launched for uniform D with certain conditions and hip_mixed_d is launched
                    // for mixed D and vbe. Otherwise, the regular warp kernel will be launched.
                    {%- if vbe %}
                    if (use_hip_kernel) {
                    {%- else %}
                    // Default off: TBE_ROCM_HIP_MIXED_D_UNIFORM=1 also sends uniform-D non-VBE TBEs here. A uniform D the
                    // specialized HIP kernel covers (64, 128, 160, 192, 256, 320) is still overridden by it below; any
                    // other uniform D (e.g. 96) would otherwise fall back to the generic warp_per_row kernel.
                    static const bool hip_mixed_d_uniform = [] {
                      const char* v = std::getenv("TBE_ROCM_HIP_MIXED_D_UNIFORM");
                      return v != nullptr && std::string(v) == "1";
                    }();
                    if (use_hip_kernel && (mixed_D || hip_mixed_d_uniform)) {
                    {%- endif %}
                        backward_warp_per_row_kernel =
                        {{ hip_mixed_d_warp_kernel }}
                            <emb_t,
                             grad_t,
                             cache_t,
                             index_t,
                             {%- for ph_name in args.placeholder_tensor_names %}
                             {{ ph_name + "_ph_t" }},
                             {%- endfor %}
                             kFixedMaxVecsPerThread,
                             kSubwarpDivisor,
                             kUseVecBlocking>;
                        {%- if has_wave64 %}
                        // Like the cta_per_row override above, the 32-lane
                        // (kSubwarpDivisor = 2) hip_mixed_d kernel is a
                        // wave64-only optimization; on wave32 the full-warp
                        // kernel already runs 32-lane groups.
                        if (max_D <= 128{% if has_wave32 %} && kWarpSizeHost() == 64{% endif %}) {
                            backward_warp_per_row_kernel =
                            {{ hip_mixed_d_warp_kernel }}
                                <emb_t,
                                grad_t,
                                cache_t,
                                index_t,
                                {%- for ph_name in args.placeholder_tensor_names %}
                                {{ ph_name + "_ph_t" }},
                                {%- endfor %}
                                1,
                                2,
                                false>;
                            // Notice that, kThreadGroupSize * kFixedMaxVecsPerThread * vec_width should >= max_D
                            // Use (kBackwardMaxThreads/2)/32 instead of previous num_warp_per_row_groups to maintain
                            // 4 AMD wavefronts per block (kThreadGroupSize=32 is half a wavefront, so we need
                            // 8 warp groups to fill 4 physical wavefronts, matching the baseline blockDim.y=4
                            // with kThreadGroupSize=64)
                            num_warp_per_row_groups = (kBackwardMaxThreads / 2) / 32;
                            warp_thread_group_size = 32;
                            // Default off: 8-lane groups with four vectors per lane, so a wave64
                            // carries eight rows instead of two (8 * 4 * vec_width >= max_D).
                            static const bool eighth_wave = [] {
                              const char* v = std::getenv("TBE_ROCM_HIP_MIXED_D_EIGHTH_WAVE");
                              return v != nullptr && std::string(v) == "1";
                            }();
                            if (eighth_wave) {
                              backward_warp_per_row_kernel =
                              {{ hip_mixed_d_warp_kernel }}
                                  <emb_t,
                                  grad_t,
                                  cache_t,
                                  index_t,
                                  {%- for ph_name in args.placeholder_tensor_names %}
                                  {{ ph_name + "_ph_t" }},
                                  {%- endfor %}
                                  4,
                                  8,
                                  false>;
                              // Default off: tables with max_D <= 96 take three vectors per lane (8 * 3 * 4 = 96)
                              // in an instantiation built for at least 4 waves per SIMD. The warp kernel is
                              // latency-bound at register-limited occupancy (152 registers, 3 waves per SIMD, for
                              // <4, 8>); fewer vectors and the occupancy bound let more waves hide the latency.
                              static const bool occupancy = [] {
                                const char* v = std::getenv("TBE_ROCM_HIP_MIXED_D_OCCUPANCY");
                                return v != nullptr && std::string(v) == "1";
                              }();
                              if (occupancy && max_D <= 96) {
                                backward_warp_per_row_kernel =
                                {{ hip_mixed_d_warp_kernel }}
                                    <emb_t,
                                    grad_t,
                                    cache_t,
                                    index_t,
                                    {%- for ph_name in args.placeholder_tensor_names %}
                                    {{ ph_name + "_ph_t" }},
                                    {%- endfor %}
                                    3,
                                    8,
                                    false>;
                              }
                              num_warp_per_row_groups = (kBackwardMaxThreads / 2) / 8;
                              warp_thread_group_size = 8;
                            }
                        }
                        {%- endif %}
                    }
                    {%- endif %}
                    int32_t warp_per_row_smem_bytes = 0;
                    if constexpr (kUseVecBlocking) {
                      warp_per_row_smem_bytes = compute_num_groups_and_dynamic_smem_bytes(
                          &num_warp_per_row_groups,
                          // Use max_D to compute shmem_bytes (for smem_grad_sum)
                          // instead of using kMaxVecsPerThread to minimize the
                          // shared memory allocation
                          [&] (int32_t num_groups) {
                              return max_D * num_groups * kCacheAccBytes;
                          },
                          backward_warp_per_row_kernel,
                          used_shared_bytes);
                    }

                    auto blockSize = dim3({{ "warp_thread_group_size" if is_rocm else "kThreadGroupSize" }}, num_warp_per_row_groups);

                    // One warp per unique row leaves each warp with a single
                    // row of work when rows are barely duplicated, which is the
                    // common case here (measured dup factor 1.165). The kernel
                    // already grid-strides over run_id, so capping the grid at a
                    // few waves lets each warp carry several rows and keeps more
                    // bytes in flight; measured on GB300, four rows per warp is
                    // worth 1.46x and sixteen 1.52x. FBGEMM_BWD_ROWS_PER_WARP
                    // sets the target. It defaults to 0, i.e. no cap, because
                    // those numbers are GB300-only; set it explicitly there.
                    auto warp_per_row_grid_size = utils::cuda::cap_grid_dim_x(
                        cuda_calc_xblock_count(total_unique_indices, num_warp_per_row_groups),
                        {{ "blockSize.x * blockSize.y" if is_rocm else "kThreadGroupSize * num_warp_per_row_groups" }}, // block size
                        at::cuda::getCurrentCUDAStream(),
                        utils::cuda::BlockCapPolicy::Always);

                    {
                      static const int32_t rows_per_warp = [] {
                        const char* v = std::getenv("FBGEMM_BWD_ROWS_PER_WARP");
                        if (v == nullptr || v[0] == '\0') {
                          return 0;
                        }
                        const int32_t parsed = std::atoi(v);
                        return parsed >= 0 ? parsed : 0;
                      }();
                      if (rows_per_warp > 1) {
                        const auto capped = cuda_calc_xblock_count(
                            div_round_up(total_unique_indices, rows_per_warp),
                            num_warp_per_row_groups);
                        warp_per_row_grid_size =
                            std::min(warp_per_row_grid_size, capped);
                      }
                    }

#ifdef USE_ROCM
                    {%- if has_hip_optimized_nonvbe_support %}

                    {#- /* use_hip_kernel is declared once above, outside DISPATCH_PLACEHOLDER_TYPES,
                          and captured by reference here; re-declaring it would shadow it. */ #}
                    constexpr bool supported_weights_type = std::is_same_v<emb_t, float> || std::is_same_v<emb_t, at::Half>;
                    constexpr bool supported_grad_type = std::is_same_v<grad_t, float> || std::is_same_v<grad_t, at::Half> || std::is_same_v<grad_t, at::BFloat16>;
                    const bool cached = uvm_weights.numel() > 0 || lxu_cache_weights.numel() > 0;

                    // FP8 must stay out of supported_weights_type. Unlike the generic
                    // backward, this path converts emb_t through the *c10* FP8 types
                    // (nearest_rounding_store_vector in
                    // rocm/embedding_backward_split_device_kernel_template.hip,
                    // accumulate_row_per_warp in rocm/split_embeddings_common.h) rather
                    // than the arch-bound __nv_fp8_e4m3 alias. c10::Float8_e4m3fnuz uses
                    // exponent bias 8 and c10::Float8_e4m3fn uses bias 7, so the
                    // conversion is label-bound. dispatch_emb_cache_types() routes the
                    // gfx950 "fn" tensor label into the single at::Float8_e4m3fnuz
                    // instantiation, so admitting FP8 here would apply bias-8 math to OCP
                    // data on gfx950, silently. Move those device sites onto the alias
                    // before relaxing this.
                    static_assert(
                        !supported_weights_type ||
                            (!std::is_same_v<emb_t, at::Float8_e4m3fnuz> &&
                             !std::is_same_v<emb_t, at::Float8_e4m3fn>),
                        "ROCm optimized backward converts emb_t via the label-bound c10 FP8 types; "
                        "admitting FP8 emb_t here is incorrect on gfx950. See comment above.");

                    // The optimized HIP backward kernel uses warpSize-64-only
                    // intrinsics; it must only be dispatched on warpSize 64
                    // devices. warpSize 32 devices fall through to the generic
                    // shuffle-based backward kernel.

                    if (use_hip_kernel && !mixed_D && !cached && supported_weights_type && supported_grad_type && rocm::is_supported_cdna())
                    {
                        constexpr int segments_per_workgroup = 4;
                        {%- for kDimSize in [64, 128, 160, 192, 256, 320] %}
                        {%- for kWeightDecayMode in [0, 1, 2] %}
                        if (max_D == {{ kDimSize }} && weight_decay_mode == {{ kWeightDecayMode }})
                        {
                            // HIP kernel: Use OverflowOnly to match original behavior (no cap on CUDA,
                            // cap only on ROCm when exceeding HIP 2^32 thread limit). The original code
                            // did not apply get_max_thread_blocks_() cap.
                            warp_per_row_grid_size = utils::cuda::cap_grid_dim_x(
                                cuda_calc_xblock_count(
                                    total_unique_indices,
                                    segments_per_workgroup),
                                256, // blockSize = dim3(256) = 256 threads
                                at::cuda::getCurrentCUDAStream(),
                                utils::cuda::BlockCapPolicy::OverflowOnly);
                            blockSize = dim3(256);
                            warp_per_row_smem_bytes = 0;

                            backward_warp_per_row_kernel =
                                {{ hip_kernel }}
                                    <emb_t,
                                    grad_t,
                                    cache_t,
                                    index_t,
                                    kFixedMaxVecsPerThread,
                                    kSubwarpDivisor,
                                    kUseVecBlocking,
                                    {{ kDimSize }},
                                    {{ kWeightDecayMode }}>;
                        }
                        {%- endfor %}
                        {%- endfor %}
                    }
                    {%- endif %}
#endif

                    FBGEMM_LAUNCH_KERNEL(
                        backward_warp_per_row_kernel,
                        warp_per_row_grid_size,
                        blockSize,
                        warp_per_row_smem_bytes,
                        at::cuda::getCurrentCUDAStream(),
                        grad_output_accessor,
                        {%- if optimizer != "none" %}
                        {%- if not dense %}
                        PTA_B(dev_weights, emb_t, 1, 64),
                        PTA_B(uvm_weights, emb_t, 1, 64),
                        PTA_B(lxu_cache_weights, cache_t, 2, 64),
                        PTA_B(weights_placements, int32_t, 1, 32),
                        {%- else %}
                        PTA_B(dev_weights, emb_t, 1, 64),
                        {%- endif %}
                        {%- endif %}
                        PTA_B(weights_offsets, int64_t, 1, 32),
                        {%- if not nobag or is_index_select %}
                        PTA_B(D_offsets, int32_t, 1, 32),
                        {%- else %}
                        D,
                        {%- endif %}
                        PTA_B(hash_size_cumsum, int64_t, 1, 32),
                        PTA_B(sorted_linear_indices_run, index_t, 1, 32),
                        PTA_B(sorted_linear_indices_cumulative_run_lengths, int32_t, 1, 32),
                        {%- if not nobag %}
                        PTA_B(infos_sorted, int32_t, 1, 32),
                        {%- else %}
                        PTA_B(infos_sorted, int64_t, 1, 32),
                        {%- endif %}
                        {%- if not dense %}
                        PTA_B({{ locs_or_addrs_tensor }}_sorted, {{ locs_or_addrs_type }}, 1, 32),
                        use_uniq_cache_locations,
                        PTA_B(table_unique_indices_offsets, int32_t, 1, 32),
                        {%- endif %}
                        {%- if weighted %}
                        PTA_ACC_B(indice_weights_sorted, cache_t, 1, 32),
                        {%- endif %}
                        PTA_B(sorted_linear_indices_num_runs, int32_t, 1, 32),
                        max_segment_length_per_warp,
                        {%- if not dense and optimizer != "none" %}
                        stochastic_rounding,
                        rng_engine_inputs,
                        {%- else %}
                        PTA_B(grad_dev_weights, {{ "float" if optimizer == "none" else "emb_t" }}, 1, 64),
                        {%- endif %} // if not dense and optimizer != "none"
                        {%- if vbe %}
                        PTA_B(B_offsets, int32_t, 1, 32),
                        PTA_B(vbe_row_output_offsets, int64_t, 1, 32),
                        {%- endif %}
                        {%- if not nobag %}
                        info_B_num_bits,
                        info_B_mask,
                        {%- endif %}
                        max_D,
                        max_vecs_per_thread,
                        {%- if is_gwd_kernel %}
                        make_prev_iter_ref(prev_iter_dev),
                        {%- if "iter" not in args.split_function_arg_names %}
                        iter,
                        {%- endif %}
                        gwd_lower_bound,
                        {%- endif %}
                        {%- if ssd %}
                        enable_optimizer_offloading,
                        {%- endif %}
                        {%- if is_index_select %}
                        PTA_B(grad_offsets, int64_t, 1, 32),
                        permute_output_dim_0_1
                        {%- else %}
                        {{ args.split_kernel_arg_constructors | make_pta_acc_builder_format() | join(",\n                        ") }}
                        {%- endif %}
                    );
                }); // DISPATCH_PLACEHOLDER_TYPES
                return;

            }); // DISPATCH_OPTIMAL_KERNEL
        }); // dispatch_emb_grad_cache_types
        }); // AT_DISPATCH_INDEX_TYPES

    {%- if dense %}
    return grad_dev_weights;

    {%- elif optimizer == "none" %}
    return at::sparse_coo_tensor(
        sorted_linear_indices_run.unsqueeze(0),
        grad_dev_weights.reshape({total_unique_indices, max_D}),
        {total_hash_size, max_D},
        dev_weights.options().dtype(at::kFloat).layout(at::kSparse));

    {%- else %}
    return Tensor();
    {%- endif %}
}

////////////////////////////////////////////////////////////////////////////////
// Op registrations
////////////////////////////////////////////////////////////////////////////////
{%- if not is_index_select %}
TORCH_LIBRARY_FRAGMENT(fbgemm, m) {
    {%- set embedding_codegen_backward_op =
        "{}_embedding{}_backward_codegen_{}_{}_exact_cuda".format(
            mdesc, ndesc, optimizer, desc_suffix
        )
    %}
    m.def("{{ embedding_codegen_backward_op }}("
          "    Tensor grad_output, "
          "    Tensor(a!) dev_weights, "
          {%- if not dense %}
          "    Tensor(b!) uvm_weights, "
          "    Tensor lxu_cache_weights, "
          "    Tensor weights_placements, "
          {%- endif %}
          "    Tensor weights_offsets, "
          {%- if not nobag or is_index_select %}
          "    Tensor D_offsets, "
          "    SymInt max_D, "
          {%- else %}
          "    SymInt D, "
          {%- endif %}
          {%- if not nobag and not is_index_select %}
          "    bool mixed_D, "
          {%- endif %}
          "    Tensor hash_size_cumsum, "
          "    int total_hash_size_bits, "
          "    Tensor indices, "
          {%- if not is_index_select %}
          "    Tensor offsets, "
          {%- endif %}
          {%- if not nobag %}
          "    int pooling_mode, "
          {%- endif %}
          {%- if weighted %}
          "    Tensor indice_weights, "
          {%- endif %}
          {%- if not dense %}
          "    Tensor {{ locs_or_addrs_tensor }}, "
          {%- endif %}
          {%- if not is_index_select %}
          "    int unused_, "
          {%- endif %}
          "    int max_segment_length_per_warp, "
          {%- if not dense %}
          {%- if optimizer != "none" %}
          "    bool stochastic_rounding, "
          {%- endif %}
          "    int info_B_num_bits, "
          "    int info_B_mask_int64, "
          {%- endif %}
          {%- if vbe %}
          "    Tensor B_offsets, "
          "    Tensor vbe_row_output_offsets, "
          "    Tensor vbe_b_t_map, "
          {%- endif %}
          {%- if not is_index_select and not dense %}
          "    bool use_uniq_cache_locations, "
          "    bool use_homogeneous_placements, "
          {%- endif %}
          {%- if ssd %}
          "    bool enable_optimizer_offloading, "
          {%- endif %}
          {%- if is_gwd_kernel %}
          {%- if "prev_iter_dev" not in args.split_function_arg_names %}
          "    Tensor prev_iter_dev, "
          {%- endif %}
          {%- if "iter" not in args.split_function_arg_names %}
          "    int iter, "
          {%- endif %}
          "    float gwd_lower_bound, "
          {%- endif %}
          "    {{ args.split_function_schemas | join(", ") }}"
          ") -> Tensor");
    DISPATCH_TO_CUDA(
        "{{ embedding_codegen_backward_op }}",
        {{ embedding_codegen_backward_op }}
    );
}
{%- endif %} {#-/* if not is_index_select */#}
    // clang-format on
