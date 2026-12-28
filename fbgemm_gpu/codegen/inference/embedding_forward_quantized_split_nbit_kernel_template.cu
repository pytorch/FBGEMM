/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// clang-format off
{% set wdesc =  "weighted" if weighted else "unweighted" %}
#include "fbgemm_gpu/embedding_forward_template_helpers.cuh"
#include "fbgemm_gpu/utils/tensor_accessor_builder.h"

using namespace fbgemm_gpu;
using Tensor = at::Tensor;

namespace nbit {

{% if is_rocm and nobag and not weighted and emb_weight_type.enum_name in ["INT4", "INT8"] %}
// Returns the table that owns output_row, which must be in
// [offsets[0], offsets[T * B]): the first t with offsets[(t + 1) * B] >
// output_row. Only the table matters, since a no-bag output row is its input
// position, so this searches the T table boundaries rather than all T * B
// bags. The first lane of each row's lane group searches and broadcasts.
template <int32_t kLanesPerRow>
__device__ __forceinline__ int32_t find_table_for_output_row_long_l(
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits>
        offsets,
    const uint32_t output_row,
    const int32_t T,
    const int32_t B) {
  // shfl_sync broadcasts within physical lane groups of a wave, so each
  // kLanesPerRow subgroup must not straddle a wave boundary.
  static_assert(kWarpSize % kLanesPerRow == 0);
  int32_t table = 0;
  if (threadIdx.x % kLanesPerRow == 0) {
    int32_t first = 0;
    int32_t count = T;
    while (count > 0) {
      const int32_t step = count / 2;
      const int32_t candidate = first + step;
      if (static_cast<uint32_t>(offsets[(candidate + 1) * B]) <= output_row) {
        first = candidate + 1;
        count -= step + 1;
      } else {
        count = step;
      }
    }
    table = first;
  }
  return shfl_sync(table, 0, kLanesPerRow);
}
{% endif %}

{% if nobag and not weighted and emb_weight_type.enum_name in ["INT4", "INT8"] %}
{% set long_l_int4 = emb_weight_type.enum_name == "INT4" %}
{% set long_l_outputs_per_thread = 8 if long_l_int4 else 4 %}
{% for long_l_dim in ([64] if long_l_int4 else ([128] if is_rocm else [128, 64])) %}

{%- if not is_rocm %}
template <int32_t kRowAlignment>
{%- endif %}
__launch_bounds__(4 * {{ 64 if is_rocm else 32 }})
__global__ void
{{ emb_weight_type.enum_name }}_split_embedding_nobag_codegen_forward_unweighted_kernel_long_L_d{{ long_l_dim }}{{ "_gfx942" if is_rocm and long_l_int4 else "" }}(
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
    pta::PackedTensorAccessor32<at::Half, 2, at::RestrictPtrTraits> output) {
  constexpr int32_t kWarpsPerBlock = 4;
  {%- if is_rocm %}
  // The host launches wave64 on gfx942/gfx950, including wave32 build passes.
  constexpr int32_t kWaveSize = 64;
  constexpr int32_t kRowAlignment = 16;
  {%- else %}
  constexpr int32_t kWaveSize = 32;
  static_assert(kRowAlignment == 16 || kRowAlignment == 4);
  {%- endif %}
  constexpr int32_t kD = {{ long_l_dim }};
  constexpr int32_t kOutputsPerThread = {{ long_l_outputs_per_thread }};
  constexpr int32_t kLanesPerRow = kD / kOutputsPerThread;
  constexpr int32_t kRowsPerWave = kWaveSize / kLanesPerRow;
  constexpr int32_t kRowsPerBlock = kWarpsPerBlock * kRowsPerWave;
  constexpr int32_t kShiftScaleBytes = sizeof(half2);
  constexpr int32_t kRowBytes =
      (kShiftScaleBytes + kD / {{ 2 if long_l_int4 else 1 }} + kRowAlignment - 1) / kRowAlignment *
      kRowAlignment;
  static_assert(kLanesPerRow * kOutputsPerThread == kD);
  static_assert(kLanesPerRow * sizeof(uint32_t) == kD / {{ 2 if long_l_int4 else 1 }});
  static_assert(kWaveSize % kLanesPerRow == 0);
  static_assert(
      kRowBytes ==
      (kRowAlignment == 16
           ? {{ 48 if long_l_int4 else (144 if long_l_dim == 128 else 80) }}
           : {{ 36 if long_l_int4 else (132 if long_l_dim == 128 else 68) }}));

  {%- if is_rocm %}
  const int32_t T = weights_offsets.size(0);
  // Only indices in [offsets[0], offsets[T * B]) belong to a bag, and only
  // those are bounds checked. Indices before offsets[0] or past
  // offsets[T * B] (allowed by WARNING_ALLOW_TRAILING_INDICES) are neither
  // read nor written, like in the generic kernels.
  const int32_t first_row = offsets[0];
  // Clamp at 0: with bounds_check_mode=NONE offsets[T * B] can be negative,
  // which must give no rows (as a negative bag length does in the generic
  // kernels), not a huge unsigned bound.
  const uint32_t num_rows = max(min(total_L, offsets[T * B]), 0);
  {%- else %}
  const auto t = blockIdx.y;
  if (static_cast<SparseType>(weights_tys[t]) != SparseType::{{ emb_weight_type.enum_name }}) {
    return;
  }
  const int32_t first_row = offsets[t * B];
  const uint32_t num_rows = max(min(total_L, offsets[(t + 1) * B]), 0);
  const uint8_t* table_weights = &dev_weights[weights_offsets[t]];
  {%- endif %}
  const auto row_in_wave = threadIdx.x / kLanesPerRow;
  const auto lane_in_row = threadIdx.x % kLanesPerRow;
  const uint32_t row_idx =
      blockIdx.x * kRowsPerBlock + threadIdx.y * kRowsPerWave + row_in_wave;
  const uint32_t row_stride = gridDim.x * kRowsPerBlock;

  for (uint32_t output_row = first_row + row_idx; output_row < num_rows;
       output_row += row_stride) {
    {%- if is_rocm %}
    const int32_t t =
        find_table_for_output_row_long_l<kLanesPerRow>(
            offsets, output_row, T, B);
    if (static_cast<SparseType>(weights_tys[t]) != SparseType::{{ emb_weight_type.enum_name }}) {
      // Another weight type's kernel owns this table. Skip all of its rows at
      // once: advance to this thread's last grid-stride row before the
      // table's end, so the loop increment lands at or past it.
      // Capped at num_rows so a malformed (negative) offset cannot wrap
      // output_row.
      const uint32_t table_end =
          min(static_cast<uint32_t>(offsets[(t + 1) * B]), num_rows);
      output_row += (table_end - 1 - output_row) / row_stride * row_stride;
      continue;
    }
    {%- endif %}

    uint32_t value = 0;
    half2 shift_scale{};
    const int32_t idx = indices[output_row];
    if (idx != -1) {
      {%- if is_rocm %}
      const uint8_t* weight_row =
          &dev_weights
              [weights_offsets[t] + static_cast<int64_t>(idx) * kRowBytes];
      {%- else %}
      const uint8_t* weight_row =
          table_weights + static_cast<int64_t>(idx) * kRowBytes;
      {%- endif %}
      shift_scale = *reinterpret_cast<const half2*>(weight_row);
      value = reinterpret_cast<const uint32_t*>(weight_row)[lane_in_row + 1];
    }
    VecNT<kOutputsPerThread, PrimitiveType::INT> acc(value, shift_scale);
    acc.store(
        &output[output_row][lane_in_row * kOutputsPerThread],
        kOutputsPerThread);
  }
}
{%- if not is_rocm %}
{% for long_l_align in [16, 4] %}
template __launch_bounds__(4 * 32) __global__ void
{{ emb_weight_type.enum_name }}_split_embedding_nobag_codegen_forward_unweighted_kernel_long_L_d{{ long_l_dim }}<{{ long_l_align }}>(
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
{%- endif %}
{% endfor %}
{% endif %}

// TODO: increase code sharing (templates for accumulator_ty, accumulation, outputs per thread, etc?)
template<typename index_t, typename output_t, size_t OutputRowsPerThread_, size_t WarpsPerBlock_, size_t InputRowsInFlight_, size_t MinNum128BRows_, size_t MaxNum128BRows_, bool DeviceOnly, bool PackedMode, bool Inline16>
__launch_bounds__(WarpsPerBlock_ * kWarpSize)
__global__ void {{ emb_weight_type.enum_name }}_split_embedding{{ "_nobag" if nobag else "" }}_codegen_forward_{{ wdesc }}_kernel_small_L(
  const pta::PackedTensorAccessor64<uint8_t, 1, at::RestrictPtrTraits> dev_weights,
  const pta::PackedTensorAccessor64<uint8_t, 1, at::RestrictPtrTraits> uvm_weights,
  const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> weights_placements,
  const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> weights_offsets,
  const pta::PackedTensorAccessor32<uint8_t, 1, at::RestrictPtrTraits> weights_tys,
  {% if not nobag %}
  const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> D_offsets,
  {% else %}
  const int64_t D,
  {% endif %}
  FixedDivisor fd_B, // FixedDivisor(div_round_up(B, OutputRowsPerThread))
  const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> indices,
  const pta::PackedTensorAccessor32<index_t, 1, at::RestrictPtrTraits> offsets,
  {% if not nobag %}
  const int64_t pooling_mode,
  {% endif %}
  const int64_t row_alignment,
  {% if weighted %}
  pta::PackedTensorAccessor32<float, 1, at::RestrictPtrTraits> indice_weights,
  {% endif %}
  {% if emb_weight_type.enum_name == "FP8" %}
  const int exponent_bits,
  const int exponent_bias,
  {% endif %}
  // The number of bags that one warp/wave is able to process in one go. (NumUint4LoadsPerRow / uint4_loads_per_row)
  const int32_t num_packed_bags,
  pta::PackedTensorAccessor32<output_t, 2, at::RestrictPtrTraits> output, // [B][total_D],
  const pta::PackedTensorAccessor64<uint8_t, 2, at::RestrictPtrTraits> lxu_cache_weights,
  const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> lxu_cache_locations
  ) {
  static_assert(
      OutputRowsPerThread_ <= std::numeric_limits<int32_t>::max() &&
      WarpsPerBlock_ <= std::numeric_limits<int32_t>::max() &&
      InputRowsInFlight_ <= std::numeric_limits<int32_t>::max() &&
      MinNum128BRows_ <= std::numeric_limits<int32_t>::max() &&
      MaxNum128BRows_ <= std::numeric_limits<int32_t>::max());
  constexpr int32_t OutputRowsPerThread =
      static_cast<int32_t>(OutputRowsPerThread_);
  constexpr int32_t WarpsPerBlock = static_cast<int32_t>(WarpsPerBlock_);
  constexpr int32_t InputRowsInFlight =
      static_cast<int32_t>(InputRowsInFlight_);
  constexpr int32_t MinNum128BRows =
      static_cast<int32_t>(MinNum128BRows_);
  constexpr int32_t MaxNum128BRows =
      static_cast<int32_t>(MaxNum128BRows_);
  const int32_t T = weights_offsets.size(0);
  {% if not nobag %}
  const bool mean_pooling = static_cast<PoolingMode>(pooling_mode) == PoolingMode::MEAN;
  const int32_t B = output.size(0);
  {% else %}
  const int32_t B = (offsets.size(0) - 1) / T;
  {% endif %}
  // On ROCm the launch caps the grid to stay within the HIP 2^32
  // threads-per-launch limit, so we grid-stride to cover the full workload.
  // On CUDA the grid is not capped and the loop body runs once per warp.
#ifdef USE_ROCM
  for (int64_t bb_t =
           static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
       bb_t < static_cast<int64_t>(fd_B.D()) * T;
       bb_t += static_cast<int64_t>(blockDim.y) * gridDim.x) {
#else
  const int64_t bb_t =
      static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  if (bb_t >= static_cast<int64_t>(fd_B.D()) * T) {
    return;
  }
#endif
  static_assert(
    std::is_same_v<output_t, float> || std::is_same_v<output_t, at::BFloat16> || std::is_same_v<output_t, at::Half> || std::is_same_v<output_t, uint8_t>,
    "output_t can only be float or half or bytes now"
  );

  int32_t t;
  int32_t bb;
  if (bb_t <= std::numeric_limits<int32_t>::max()) {
    fd_B.DivMod(static_cast<int32_t>(bb_t), &t, &bb);
  } else {
    // FixedDivisor accepts only int32_t dividends. The quotient is bounded by
    // T and the remainder by fd_B.D(), so both results still fit in int32_t.
    const int64_t B_divisor = fd_B.D();
    t = static_cast<int32_t>(bb_t / B_divisor);
    bb = static_cast<int32_t>(bb_t % B_divisor);
  }

  {% if not nobag %}
  const int32_t D_start = D_offsets[t];
  const int32_t D_end = D_offsets[t + 1];
  const int32_t D = D_end - D_start;
  {% endif %}
  SparseType weight_ty = static_cast<SparseType>(weights_tys[t]);
  if (weight_ty != SparseType::{{ emb_weight_type.enum_name }}) {
#ifdef USE_ROCM
      continue;
#else
      return;
#endif
  }

  // Keep compact loads and split metadata out of the 16-byte kernel.
  const int32_t base_align = Inline16
      ? static_cast<int32_t>(row_alignment)
      : base_row_alignment(row_alignment);
  {% if not is_rocm and emb_weight_type.enum_name == "INT4" %}
  // Match the host dispatch width even when the header is invalid.
  const bool use_split_qp = !Inline16 && DeviceOnly && !PackedMode &&
      is_split_qparams_row_alignment(row_alignment) &&
      is_split_qparams_eligible(D, SparseType::INT4);
  {% else %}
  constexpr bool use_split_qp = false;
  {% endif %}
  const int32_t D_bytes = use_split_qp
      ? (D / 2)
      : static_cast<int32_t>(round_up(
            static_cast<uint64_t>(unpadded_row_size_in_bytes(D, weight_ty)),
            static_cast<uint64_t>(base_align)));

  if (D_bytes <= MinNum128BRows * 128 || D_bytes > MaxNum128BRows * 128) {
#ifdef USE_ROCM
    continue;
#else
    return;
#endif
  }
  // Number of requests to row during accumulate and store stages w.r.t. different warp/wave sizes
  constexpr int32_t AccumulateStoreRequests = (kWarpSize == 64) ? (MaxNum128BRows + 1) / 2 : MaxNum128BRows;
  const int64_t weights_offset = weights_offsets[t];
  {% if not is_rocm and emb_weight_type.enum_name == "INT4" %}
  const SplitQParamsTableHeader* split_qp_hdr = nullptr;
  if (use_split_qp) {
    split_qp_hdr = get_valid_split_qparams_header(
        dev_weights.data(), weights_offset, dev_weights.size(0), D);
    if (split_qp_hdr == nullptr) {
      // Only the owning warp writes this table's slice of the uninitialized output.
      constexpr int32_t qparam_bytes = std::is_same_v<output_t, uint8_t> ? 8 : 0;
      const int32_t first_b = bb * OutputRowsPerThread;
      const int32_t end_b = first_b + min(OutputRowsPerThread, B - first_b);
      {% if nobag %}
      const int64_t first_row = offsets[t * B + first_b];
      const int64_t end_row = offsets[t * B + end_b];
      constexpr int32_t start_d = 0;
      {% else %}
      const int64_t first_row = first_b;
      const int64_t end_row = end_b;
      const int32_t start_d = D_start + t * qparam_bytes;
      {% endif %}
      const auto width = static_cast<uint32_t>(D + qparam_bytes);
      for (int64_t r = first_row + blockIdx.y; r < end_row; r += gridDim.y) {
        for (auto d = threadIdx.x; d < width; d += kWarpSize) {
          output[r][start_d + d] = output_t(0);
        }
      }
      return;
    }
  }
  {% endif %}
  const int32_t D_total = padded_D(D, weight_ty);
  const int32_t D_padding = use_split_qp ? 0 : (D_total - D);

  const int32_t warp_idx = static_cast<int32_t>(threadIdx.y);
  const int32_t thread_idx = static_cast<int32_t>(threadIdx.x);
  int32_t indices_starts[OutputRowsPerThread];
  int32_t Ls[OutputRowsPerThread];
  int32_t max_Ls = 0;
  constexpr int32_t kOutputsPerThread = {{ (32 // emb_weight_type.bit_width) }};

  constexpr int32_t kUint4Bytes = sizeof(uint4);
  constexpr int32_t NumUint4LoadsPerRow =
      MaxNum128BRows * 128 / kUint4Bytes;
  const int32_t uint4_loads_per_row = div_round_up(D_bytes, kUint4Bytes);

  // Index of packed bag during load stage in current warp/wave. Should fit into NumUint4LoadsPerRow (3rd) shared
  // memory buffer's dimension w.r.t. the actual size of the row in the bag.
  const int32_t packed_bag_load_idx =
      PackedMode
      ? (thread_idx % NumUint4LoadsPerRow) /
          uint4_loads_per_row
      : 0;
  constexpr int32_t kUintsInUint4 = 4;
  const int32_t uints_per_row = kUintsInUint4 * uint4_loads_per_row;
  // Packed bag accumulation index in current warp/wave. Each thread/lane process 1 uint instead of
  // 4 uints during load stage, so the index should be recomputed accordingly.
  const int32_t packed_bag_acc_idx = PackedMode ? (threadIdx.x / uints_per_row) % num_packed_bags : 0;

  for (int32_t i = 0; i < OutputRowsPerThread; ++i) {
    // In case of PackedMode, b should be offseted with num_packed_bags and indexed with packed_bag_load_idx
    // to take into account reduced grid size in host kernel call and that the warp/wave may contain several
    // different bags.
    uint32_t b = PackedMode ? min(static_cast<uint32_t>(bb * num_packed_bags * OutputRowsPerThread + i * num_packed_bags + packed_bag_load_idx), static_cast<uint32_t>(B - 1))
                            : min(static_cast<uint32_t>(bb * OutputRowsPerThread + i), static_cast<uint32_t>(B - 1));
    int32_t indices_start = offsets[t * B + b];
    int32_t indices_end = offsets[t * B + b + 1];
    indices_starts[i] = indices_start;
    Ls[i] = indices_end - indices_start;
    max_Ls = max(max_Ls, Ls[i]);
  }

  if constexpr (PackedMode) {
    // Each lane's max_Ls covers only its own bags, but the L_start loop below is
    // wave-collective (syncwarp, shfl_sync), so a per-lane bound would let the
    // short-bag lanes exit while the rest still shuffle against them.  Adds no
    // iterations: a divergent wave already runs the union of all lanes'.
    max_Ls = warp_reduce_max(max_Ls);
  }

  // Accumulate and store map lanes to bags at uint granularity, the load stage
  // at uint4 granularity, so they need a different bag's pooling length.  Ls[]
  // must stay intact for the load stage: overwriting it corrupts later loads
  // and the shuffle sources themselves.  Loop-invariant, so broadcast once.
  int32_t Ls_acc[OutputRowsPerThread];
  #pragma unroll OutputRowsPerThread
  for (int32_t i = 0; i < OutputRowsPerThread; ++i) {
    Ls_acc[i] = PackedMode ? shfl_sync(Ls[i], packed_bag_acc_idx * uint4_loads_per_row) : Ls[i];
  }

  const index_t* indices_ = &indices[0];

  const uint8_t* __restrict__ weights;
  const auto placement = DeviceOnly ? PlacementType::DEVICE : static_cast<PlacementType>(weights_placements[t]);
  if (placement == PlacementType::DEVICE) {
      weights = &dev_weights[weights_offset];
  } else {
      weights = &uvm_weights[weights_offset];
  }
  {% if not is_rocm and emb_weight_type.enum_name == "INT4" %}
  [[maybe_unused]] const uint8_t* __restrict__ payload_weights = weights;
  [[maybe_unused]] const half2* __restrict__ qparams_weights = nullptr;
  [[maybe_unused]] int64_t split_qp_num_rows = 0;
  if (use_split_qp) {
    payload_weights = weights + split_qp_hdr->payload_rel_offset;
    qparams_weights =
        reinterpret_cast<const half2*>(weights + split_qp_hdr->qparams_rel_offset);
    split_qp_num_rows = split_qp_hdr->num_rows;
  }
  {% else %}
  [[maybe_unused]] const uint8_t* __restrict__ payload_weights = weights;
  {% endif %}

  {% if not nobag %}
  VecNT<{{ (32 // emb_weight_type.bit_width) }}, PrimitiveType::{{ emb_weight_type.primitive_type }}> accumulators[OutputRowsPerThread][AccumulateStoreRequests];
  {% endif %}

  {%- if nobag %}
  // Block blockIdx.y covers one slice of [0, max_Ls). Each output row comes from
  // exactly one index, so slices never overlap and need no synchronisation.
  int64_t l_begin = 0;
  int64_t l_end = max_Ls;
  if (gridDim.y > 1) {
    const int64_t l_per_slice = (l_end + gridDim.y - 1) / gridDim.y;
    const int64_t l_chunk =
        (l_per_slice + InputRowsInFlight - 1) / InputRowsInFlight * InputRowsInFlight;
    l_begin = blockIdx.y * l_chunk;
    l_end = min(l_end, l_begin + l_chunk);
  }
  {%- set loop_begin = "l_begin" %}
  {%- set loop_end = "l_end" %}
  {%- set loop_remaining = "l_end" %}
  {%- else %}
  {%- set loop_begin = "0" %}
  {%- set loop_end = "max_Ls" %}
  {%- set loop_remaining = "static_cast<int64_t>(max_Ls)" %}
  {%- endif %}

  for (int64_t L_start = {{ loop_begin }}; L_start < {{ loop_end }};
       L_start += InputRowsInFlight) {
    const int32_t input_rows_in_flight =
        static_cast<int32_t>(min(
            static_cast<int64_t>(InputRowsInFlight),
            {{ loop_remaining }} - L_start));

    using AllBuffers = uint4[WarpsPerBlock][OutputRowsPerThread][InputRowsInFlight][NumUint4LoadsPerRow];
    __shared__ AllBuffers buffers;
    {% if not is_rocm and emb_weight_type.enum_name == "INT4" %}
    extern __shared__ half2 dynamic_qparams_smem[];
    {% endif %}

    {% if weighted %}
    // In case of PackedMode, overallocate indice weights buffer to store additional per-row weights for
    // packed bags.
    using AllIndiceWeights = float[WarpsPerBlock][OutputRowsPerThread][InputRowsInFlight][PackedMode ? NumUint4LoadsPerRow : 1];
    __shared__ AllIndiceWeights buffers_indice_weights;
    {% endif %}

    if (!Inline16 && !PackedMode && !use_split_qp && base_align < static_cast<int32_t>(sizeof(uint4))) {
      const int32_t uint32_loads_per_row =
          div_round_up(D_bytes, sizeof(uint32_t));
      for (int32_t load_idx = thread_idx;
           load_idx < input_rows_in_flight * uint32_loads_per_row;
           load_idx += kWarpSize) {
        const int32_t row_load_idx = load_idx % uint32_loads_per_row;
        const int32_t input_row_idx = load_idx / uint32_loads_per_row;
        #pragma unroll OutputRowsPerThread
        for (int32_t i = 0; i < OutputRowsPerThread; ++i) {
          bool valid = L_start + input_row_idx < Ls[i];
          bool cache_valid = !DeviceOnly && (placement == PlacementType::MANAGED_CACHING && valid);
          int32_t idx = valid ? indices_[indices_starts[i] + L_start + input_row_idx] : -1;
          int32_t cache_idx = (!DeviceOnly && cache_valid) ? lxu_cache_locations[indices_starts[i] + L_start + input_row_idx] : -1;
          valid = valid && (idx != -1);
          const uint32_t* row;
          if (!DeviceOnly && cache_valid && cache_idx != kCacheLocationMissing) {
            row = reinterpret_cast<const uint32_t*>(&lxu_cache_weights[static_cast<int64_t>(cache_idx)][0]);
          } else if (valid) {
            row = reinterpret_cast<const uint32_t*>(&weights[static_cast<int64_t>(idx) * D_bytes]);
          } else {
            row = reinterpret_cast<const uint32_t*>(&weights[0]);
          }
          uint32_t* smem_row = reinterpret_cast<uint32_t*>(&buffers[warp_idx][i][input_row_idx][0]);
          cp_async_zfill<sizeof(uint32_t)>(&smem_row[row_load_idx], &row[row_load_idx], valid);
          {% if weighted %}
          if (row_load_idx == 0) {
            buffers_indice_weights[warp_idx][i][input_row_idx][0] =
              valid ? indice_weights[indices_starts[i] + L_start + input_row_idx] : 0.0;
          }
          {% endif %}
        }
      }
    } else
    for (int32_t load_idx = thread_idx;
         load_idx < input_rows_in_flight * NumUint4LoadsPerRow;
         load_idx += kWarpSize) {
      int32_t row_load_idx = load_idx % NumUint4LoadsPerRow;
      if constexpr (PackedMode) {
        // The actual row index in packed bag w.r.t. the required uint4 loads.
        row_load_idx %= uint4_loads_per_row;
      }
      const int32_t input_row_idx = load_idx / NumUint4LoadsPerRow;
      // In case of PackedMode, packed_bag_load_idx already takes into account uint4_loads_per_row,
      // so only the packed_bag index should be evaluated against total number of packed bags.
      bool load_idx_valid = PackedMode ? packed_bag_load_idx < num_packed_bags : row_load_idx < uint4_loads_per_row;
      {%- if is_rocm %}
      constexpr int32_t kMaxRowUnroll = 4;
      constexpr int32_t kRowUnroll =
          OutputRowsPerThread < kMaxRowUnroll ? OutputRowsPerThread
                                              : kMaxRowUnroll;

      #pragma unroll
      for (int32_t outer_i = 0;
           outer_i < OutputRowsPerThread - OutputRowsPerThread % kRowUnroll;
           outer_i += kRowUnroll) {
        const uint4* row_v[kRowUnroll];
        int32_t idx_v[kRowUnroll];
        int32_t cache_idx_v[kRowUnroll];
        bool row_valid_v[kRowUnroll];
        #pragma unroll
        for (int32_t inner_i = 0; inner_i < kRowUnroll; ++inner_i) {
          const int32_t i = outer_i + inner_i;
          bool valid = load_idx_valid && L_start + input_row_idx < Ls[i];
          bool cache_valid = !DeviceOnly && (placement == PlacementType::MANAGED_CACHING && valid);
          idx_v[inner_i] = valid ? indices_[indices_starts[i] + L_start + input_row_idx] : -1;
          cache_idx_v[inner_i] = (!DeviceOnly && cache_valid) ? lxu_cache_locations[indices_starts[i] + L_start + input_row_idx] : -1;
          row_valid_v[inner_i] = valid;
        }


        #pragma unroll
        for (int32_t inner_i = 0; inner_i < kRowUnroll; ++inner_i) {
          bool cache_valid = !DeviceOnly && (placement == PlacementType::MANAGED_CACHING && row_valid_v[inner_i]);
          bool final_valid = row_valid_v[inner_i] && (idx_v[inner_i] != -1);
          if (!DeviceOnly && cache_valid && cache_idx_v[inner_i] != kCacheLocationMissing) {
            row_v[inner_i] = reinterpret_cast<const uint4*>(&lxu_cache_weights[static_cast<int64_t>(cache_idx_v[inner_i])][0]);
          } else if (final_valid) {
            row_v[inner_i] = reinterpret_cast<const uint4*>(&weights[static_cast<int64_t>(idx_v[inner_i]) * D_bytes]);
          } else {
            row_v[inner_i] = reinterpret_cast<const uint4*>(&weights[0]);
          }
          row_valid_v[inner_i] = final_valid;
        }
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || (defined(USE_ROCM) && (defined(__gfx950__) || defined(__gfx1250__)))
        #pragma unroll
        for (int32_t inner_i = 0; inner_i < kRowUnroll; inner_i++) {
          const int32_t i = outer_i + inner_i;
          bool final_valid = row_valid_v[inner_i];
          if constexpr (PackedMode) {
            // Store row data with uint4_loads_per_row offset
            cp_async_zfill_cg<sizeof(uint4)>(
                &buffers[warp_idx][i][input_row_idx][row_load_idx + uint4_loads_per_row * packed_bag_load_idx],
                &row_v[inner_i][row_load_idx],
                final_valid);
          } else {
            cp_async_zfill_cg<sizeof(uint4)>(
                &buffers[warp_idx][i][input_row_idx][row_load_idx],
                &row_v[inner_i][row_load_idx],
                final_valid);
          }
        }
        {% if weighted %}
        #pragma unroll
        for (int32_t inner_i = 0; inner_i < kRowUnroll; inner_i++) {
          uint32_t i = outer_i + inner_i;
          bool final_valid = row_valid_v[inner_i] && (idx_v[inner_i] != -1);
          if (row_load_idx == 0)  {
            // Use only one thread to load the index weight to prevent a race
            // condition when writing to the shared memory
            buffers_indice_weights[warp_idx][i][input_row_idx][packed_bag_load_idx] =
              final_valid ? indice_weights[indices_starts[i] + L_start + input_row_idx] : 0.0;
          }
        }
        {% endif %}
#else
        // Maintain pipelining of load and store operations when async shared memory/lds
        // loads are not available.
        uint4 row_data_v[kRowUnroll];
        #pragma unroll
        for (int32_t inner_i = 0; inner_i < kRowUnroll; inner_i++) {
          row_data_v[inner_i] = row_v[inner_i][row_load_idx];
        }
        uint4 zeros = {0, 0, 0, 0};
        #pragma unroll
        for (int32_t inner_i = 0; inner_i < kRowUnroll; inner_i++) {
          const int32_t i = outer_i + inner_i;
          bool final_valid = row_valid_v[inner_i];
          uint4 data = final_valid ? row_data_v[inner_i] : zeros;
          if constexpr (PackedMode) {
            // Store row data with uint4_loads_per_row offset
            buffers[warp_idx][i][input_row_idx][row_load_idx + uint4_loads_per_row * packed_bag_load_idx] = data;
          } else {
            buffers[warp_idx][i][input_row_idx][row_load_idx] = data;
          }
          {% if weighted %}
          if (row_load_idx == 0)  {
            // Use only one thread to load the index weight to prevent a race
            // condition when writing to the shared memory
            buffers_indice_weights[warp_idx][i][input_row_idx][packed_bag_load_idx] =
              final_valid ? indice_weights[indices_starts[i] + L_start + input_row_idx] : 0.0;
          }
          {% endif %}
        }
#endif
      }
      {%- endif %}

      {%- if is_rocm %}
      if constexpr (OutputRowsPerThread % kRowUnroll)
      {
      #pragma unroll
      for (int32_t i = OutputRowsPerThread - OutputRowsPerThread % kRowUnroll;
           i < OutputRowsPerThread;
           ++i) {
      {%- else %}
      #pragma unroll OutputRowsPerThread
      for (int32_t i = 0; i < OutputRowsPerThread; ++i) {
      {%- endif %}
        bool valid = load_idx_valid && L_start + input_row_idx < Ls[i];
        bool cache_valid = !DeviceOnly && (placement == PlacementType::MANAGED_CACHING && valid);
        int32_t idx = valid ? indices_[indices_starts[i] + L_start + input_row_idx] : -1;
        int32_t cache_idx = (!DeviceOnly && cache_valid) ? lxu_cache_locations[indices_starts[i] + L_start + input_row_idx] : -1;
        valid = valid && (idx != -1);
        {% if not is_rocm and emb_weight_type.enum_name == "INT4" %}
        if (use_split_qp) {
          valid = valid && (idx >= 0) &&
              (static_cast<int64_t>(idx) < split_qp_num_rows);
        }
        {% endif %}
        const uint4* row;
        if (!DeviceOnly && cache_valid && cache_idx != kCacheLocationMissing) {
          row = reinterpret_cast<const uint4*>(&lxu_cache_weights[static_cast<int64_t>(cache_idx)][0]);
        } else if (valid) {
          row = reinterpret_cast<const uint4*>(&payload_weights[static_cast<int64_t>(idx) * D_bytes]);
        } else {
          row = reinterpret_cast<const uint4*>(&payload_weights[0]);
        }
        if constexpr (PackedMode) {
          // Load valid packed row data w.r.t. packed_bag offset
          cp_async_zfill_cg<sizeof(uint4)>(&buffers[warp_idx][i][input_row_idx][row_load_idx + uint4_loads_per_row * packed_bag_load_idx], &row[row_load_idx], valid);
        } else {
          cp_async_zfill_cg<sizeof(uint4)>(&buffers[warp_idx][i][input_row_idx][row_load_idx], &row[row_load_idx], valid);
          {% if not is_rocm and emb_weight_type.enum_name == "INT4" %}
          if (use_split_qp && row_load_idx == 0) {
            cp_async_zfill<sizeof(half2)>(
                &dynamic_qparams_smem[(warp_idx * OutputRowsPerThread + i) * InputRowsInFlight + input_row_idx],
                valid ? &qparams_weights[idx] : qparams_weights,
                valid);
          }
          {% endif %}
        }
        {% if weighted %}
        if (row_load_idx == 0) {
          // Use only one thread to load the index weight to prevent a race
          // condition when writing to the shared memory
          buffers_indice_weights[warp_idx][i][input_row_idx][packed_bag_load_idx] =
            valid ? indice_weights[indices_starts[i] + L_start + input_row_idx] : 0.0;
        }
        {% endif %}
      }
      {%- if is_rocm %}
      } // constexpr if (OutputRowsPerThread % kRowUnroll)
      {%- endif %}
    }
    // equivalent to fence + wait.
    cp_async_wait<0>();
    syncwarp();

    {% if not nobag %}
    for (int32_t input_row_idx = 0; input_row_idx < input_rows_in_flight;
         ++input_row_idx) {
      #pragma unroll OutputRowsPerThread
      for (int32_t i = 0; i < OutputRowsPerThread; ++i) {
        bool valid = L_start + input_row_idx < Ls_acc[i];
        if (!valid) {
          continue;
        }
        const uint32_t* row = reinterpret_cast<const uint32_t*>(&buffers[warp_idx][i][input_row_idx][0]);
        // scale and bias are at the beginning of each row.
        // rationale: have scale/shift at start since these get loaded first
        // and then broadcasted around so it might speed up the first cache miss.
        {% if not is_rocm and emb_weight_type.enum_name == "INT4" %}
        half2 shift_scale = use_split_qp
            ? dynamic_qparams_smem[(warp_idx * OutputRowsPerThread + i) * InputRowsInFlight + input_row_idx]
            : reinterpret_cast<const half2*>(row)[PackedMode ? packed_bag_acc_idx * uints_per_row : 0];
        {% elif emb_weight_type.primitive_type == "INT" %}
        // In PackedMode, row pointer may contain several rows from different bags, so each thread/lane should
        // read the certain shift_scale related to the row in the packed_bag.
        half2 shift_scale = reinterpret_cast<const half2*>(row)[PackedMode ? packed_bag_acc_idx * uints_per_row : 0];
        {% endif %}

        {% if weighted %}
        float row_weight = buffers_indice_weights[warp_idx][i][input_row_idx][PackedMode ? packed_bag_acc_idx : 0];
        {% endif %}

        using scalar_t = {{ emb_weight_type.cpp_type_name }};

        #pragma unroll AccumulateStoreRequests
        for (int32_t j = 0; j < AccumulateStoreRequests; ++j) {
          scalar_t v = reinterpret_cast<const scalar_t*>(row)[kWarpSize * j + threadIdx.x];
          {% if weighted %}
          accumulators[i][j].fma(v, {% if emb_weight_type.primitive_type == "INT" %} shift_scale, {% elif emb_weight_type.enum_name == "FP8" %} exponent_bits, exponent_bias, {% endif %} row_weight);
          {% else %}
          accumulators[i][j].add(v{% if emb_weight_type.primitive_type == "INT" %}, shift_scale {% elif emb_weight_type.enum_name == "FP8" %}, exponent_bits, exponent_bias {% endif %});
          {% endif %}
        }
      }
    }
    {% else %}
    using scalar_t = {{ emb_weight_type.cpp_type_name }};
    {% if emb_weight_type.primitive_type == "INT" and is_rocm %}
    if (D % (kWarpSize * kOutputsPerThread) == 0 && D_padding > 0) {
      for (int32_t input_row_idx = 0; input_row_idx < input_rows_in_flight;
           ++input_row_idx) {
        #pragma unroll OutputRowsPerThread
        for (int32_t i = 0; i < OutputRowsPerThread; ++i) {
          bool valid = L_start + input_row_idx < Ls_acc[i];
          if (!valid) {
            continue;
          }
          const uint32_t* row = reinterpret_cast<const uint32_t*>(&buffers[warp_idx][i][input_row_idx][0]);
          half2 shift_scale = reinterpret_cast<const half2*>(row)[PackedMode ? packed_bag_acc_idx * uints_per_row : 0];
          // Size of the per-row scale/bias header in scalar_t units; derived from shift_scale's type.
          constexpr int32_t kHeaderScalarOffset =
              sizeof(decltype(shift_scale)) / sizeof(scalar_t);
          const int32_t opt_iters = D / (kWarpSize * kOutputsPerThread);
          const int64_t output_j =
              indices_starts[i] + L_start + input_row_idx;
          if constexpr (std::is_same_v<output_t, float> || std::is_same_v<output_t, at::Half> || std::is_same_v<output_t, at::BFloat16>) {
            for (int32_t j = 0; j < opt_iters; ++j) {
              const int32_t output_d =
                  j * kWarpSize * kOutputsPerThread +
                  thread_idx * kOutputsPerThread;
              // +kHeaderScalarOffset skips the half2 scale/bias header at row[0]
              scalar_t v = reinterpret_cast<const scalar_t*>(row)[j * kWarpSize + threadIdx.x + kHeaderScalarOffset];
              VecNT<{{ (32 // emb_weight_type.bit_width) }}, PrimitiveType::INT> acc(v, shift_scale);
              acc.store(&output[output_j][output_d], {{ (32 // emb_weight_type.bit_width) }});
            }
          } else if constexpr (std::is_same_v<output_t, uint8_t>) {
            auto thread_local_min = std::numeric_limits<float>::max();
            auto thread_local_max = std::numeric_limits<float>::lowest();
            float2 qparams;
            // Pass 1: min/max scan
            for (int32_t j = 0; j < opt_iters; ++j) {
              scalar_t v = reinterpret_cast<const scalar_t*>(row)[j * kWarpSize + threadIdx.x + kHeaderScalarOffset];
              VecNT<{{ (32 // emb_weight_type.bit_width) }}, PrimitiveType::INT> acc(v, shift_scale);
              thread_local_max = max(thread_local_max, float{{ (32 // emb_weight_type.bit_width) }}_max(acc.acc));
              thread_local_min = min(thread_local_min, float{{ (32 // emb_weight_type.bit_width) }}_min(acc.acc));
            }
            qparams = warp_find_qparams(thread_local_min, thread_local_max);
            // Pass 2: requantize and store
            for (int32_t j = 0; j < opt_iters; ++j) {
              const int32_t output_d =
                  j * kWarpSize * kOutputsPerThread +
                  thread_idx * kOutputsPerThread;
              scalar_t v = reinterpret_cast<const scalar_t*>(row)[j * kWarpSize + threadIdx.x + kHeaderScalarOffset];
              VecNT<{{ (32 // emb_weight_type.bit_width) }}, PrimitiveType::INT> acc(v, shift_scale);
              acc.store(&output[output_j][output_d], qparams, {{ (32 // emb_weight_type.bit_width) }});
            }
            if (threadIdx.x == 0) {
              store_qparams_to_row(&output[output_j][D], qparams);
            }
          }
        }
      }
    } else
    {% endif %}
    {#- For non-INT weight types or non-ROCm builds the {%- if %} above renders
        nothing; this block then becomes a bare scope holding the unmodified loop. -#}
    {
      for (int32_t input_row_idx = 0; input_row_idx < input_rows_in_flight;
           ++input_row_idx) {
        #pragma unroll OutputRowsPerThread
        for (int32_t i = 0; i < OutputRowsPerThread; ++i) {
          bool valid = L_start + input_row_idx < Ls_acc[i];
          if (!valid) {
            continue;
          }
          const uint32_t* row = reinterpret_cast<const uint32_t*>(&buffers[warp_idx][i][input_row_idx][0]);
          // scale and bias are at the beginning of each row.
          // rationale: have scale/shift at start since these get loaded first
          // and then broadcasted around so it might speed up the first cache miss.
          {% if not is_rocm and emb_weight_type.enum_name == "INT4" %}
          half2 shift_scale = use_split_qp
              ? dynamic_qparams_smem[(warp_idx * OutputRowsPerThread + i) * InputRowsInFlight + input_row_idx]
              : reinterpret_cast<const half2*>(row)[PackedMode ? packed_bag_acc_idx * uints_per_row : 0];
          {% elif emb_weight_type.primitive_type == "INT" %}
          // In PackedMode, row pointer may contain several rows from different bags, so each thread/lane should
          // read the certain shift_scale related to the row in the packed_bag.
          half2 shift_scale = reinterpret_cast<const half2*>(row)[PackedMode ? packed_bag_acc_idx * uints_per_row : 0];
          {% endif %}

          {% if weighted %}
          float row_weight = buffers_indice_weights[warp_idx][i][input_row_idx][PackedMode ? packed_bag_acc_idx : 0];
          {% endif %}

          const int64_t output_j =
              indices_starts[i] + L_start + input_row_idx;
          if constexpr (std::is_same_v<output_t, float> || std::is_same_v<output_t, at::Half> || std::is_same_v<output_t, at::BFloat16>) {
            #pragma unroll AccumulateStoreRequests
            for (int32_t j = 0; j < AccumulateStoreRequests; ++j) {
              // Read the uint8/4/2 values: note that first 4 Bytes will be ditched later:
              // We shift back by 4/8/16 elements to remove the first 4 Bytes (which is garbage due to
              // the scale/shift handling).
              // Reason: to avoid divergence the first thread in the warp computes garbage.
              const int32_t output_d =
                  kWarpSize * j * kOutputsPerThread +
                  thread_idx * kOutputsPerThread -
                  D_padding;
              scalar_t v = reinterpret_cast<const scalar_t*>(row)[kWarpSize * j + threadIdx.x];
              if (output_d >= 0 && output_d < D) {
                const int num_valid_outputs = min(static_cast<int>(D - output_d), static_cast<int>({{ (32 // emb_weight_type.bit_width) }}));
                VecNT<{{ (32 // emb_weight_type.bit_width) }}, PrimitiveType::{{ emb_weight_type.primitive_type }}> acc(v{% if emb_weight_type.primitive_type == "INT" %}, shift_scale {% elif emb_weight_type.enum_name == "FP8" %}, exponent_bits, exponent_bias {% endif %});
                acc.store(&output[output_j][output_d], num_valid_outputs);
              }
            }
          } else if constexpr (std::is_same_v<output_t, uint8_t>) {
            // INT8:
            // apply per feature row-wise int8
            auto thread_local_min = std::numeric_limits<float>::max();
            auto thread_local_max = std::numeric_limits<float>::lowest();
            float2 qparams;
            #pragma unroll AccumulateStoreRequests
            for (int32_t j = 0; j < AccumulateStoreRequests; ++j) {
              const int32_t output_d =
                  kWarpSize * j * kOutputsPerThread +
                  thread_idx * kOutputsPerThread -
                  D_padding;
              scalar_t v = reinterpret_cast<const scalar_t*>(row)[kWarpSize * j + threadIdx.x];
              VecNT<{{ (32 // emb_weight_type.bit_width) }}, PrimitiveType::{{ emb_weight_type.primitive_type }}> acc(v{% if emb_weight_type.primitive_type == "INT" %}, shift_scale {% elif emb_weight_type.enum_name == "FP8" %}, exponent_bits, exponent_bias {% endif %});
              if (output_d >= 0 && output_d < D) {
                thread_local_max = max(thread_local_max, float{{ (32 // emb_weight_type.bit_width) }}_max(acc.acc));
                thread_local_min = min(thread_local_min, float{{ (32 // emb_weight_type.bit_width) }}_min(acc.acc));
              }
            }
            qparams = warp_find_qparams(thread_local_min, thread_local_max);
            #pragma unroll AccumulateStoreRequests
            for (int32_t j = 0; j < AccumulateStoreRequests; ++j) {
              const int32_t output_d =
                  kWarpSize * j * kOutputsPerThread +
                  thread_idx * kOutputsPerThread -
                  D_padding;
              scalar_t v = reinterpret_cast<const scalar_t*>(row)[kWarpSize * j + threadIdx.x];
              if (output_d >= 0 && output_d < D) {
                const int num_valid_outputs = min(static_cast<int>(D - output_d), static_cast<int>({{ (32 // emb_weight_type.bit_width) }}));
                VecNT<{{ (32 // emb_weight_type.bit_width) }}, PrimitiveType::{{ emb_weight_type.primitive_type }}> acc(v{% if emb_weight_type.primitive_type == "INT" %}, shift_scale {% elif emb_weight_type.enum_name == "FP8" %}, exponent_bits, exponent_bias {% endif %});
                acc.store(&output[output_j][output_d], qparams, num_valid_outputs);
              }
            }
            if (threadIdx.x == 0) {
              store_qparams_to_row(&output[output_j][D], qparams);
            }
          }
        }
      }
    }
    {% endif %}
  }

  {% if not nobag %}
  // In case of PackedMode, computes the packed bag index during store stage w.r.t.
  // the real number of uints in the rows.
  const int32_t packed_bag_store_idx =
      PackedMode ? thread_idx / uints_per_row : 0;

  #pragma unroll OutputRowsPerThread
  for (int32_t i = 0; i < OutputRowsPerThread; ++i) {
    const uint32_t b = min(static_cast<uint32_t>(bb * num_packed_bags * OutputRowsPerThread + i * num_packed_bags + packed_bag_store_idx), static_cast<uint32_t>(B - 1));
    const float inv_L = (mean_pooling && Ls_acc[i] != 0) ? static_cast<float>(1.0) / Ls_acc[i] : static_cast<float>(1.0);

    if constexpr (std::is_same_v<output_t, float> || std::is_same_v<output_t, at::Half> || std::is_same_v<output_t, at::BFloat16>) {
      #pragma unroll AccumulateStoreRequests
      for (int32_t j = 0; j < AccumulateStoreRequests; ++j) {
        int32_t output_d =
            kWarpSize * j * kOutputsPerThread +
            thread_idx * kOutputsPerThread - D_padding;
        if constexpr (PackedMode) {
          // Offset global output_d index with the size of outputs per bag w.r.t. current
          // packed bag index
          output_d -= packed_bag_store_idx * kOutputsPerThread * uints_per_row;
        }
        accumulators[i][j].mul(inv_L);

        if constexpr (PackedMode) {
          // Take into account the packed bag index overflow
          if (output_d >= 0 && output_d < D &&
              packed_bag_store_idx < num_packed_bags) {
            const int num_valid_outputs = min(static_cast<int>(D - output_d), static_cast<int>({{ (32 // emb_weight_type.bit_width) }}));
            accumulators[i][j].store(&output[b][D_start + output_d], num_valid_outputs);
          }
        } else {
          if (output_d >= 0 && output_d < D) {
            const int num_valid_outputs = min(static_cast<int>(D - output_d), static_cast<int>({{ (32 // emb_weight_type.bit_width) }}));
            accumulators[i][j].store(&output[b][D_start + output_d], num_valid_outputs);
          }
        }

      }
    } else if constexpr (std::is_same_v<output_t, uint8_t>) {
      // INT8:
      // apply per feature row-wise int8
      float thread_local_min = std::numeric_limits<float>::max();
      float thread_local_max = std::numeric_limits<float>::lowest();
      float2 qparams;
      #pragma unroll AccumulateStoreRequests
      for (int32_t j = 0; j < AccumulateStoreRequests; ++j) {
        const int32_t output_d =
            kWarpSize * j * kOutputsPerThread +
            thread_idx * kOutputsPerThread - D_padding;
        accumulators[i][j].mul(inv_L);
        if (output_d >= 0 && output_d < D) {
          thread_local_max = max(thread_local_max, float{{ (32 // emb_weight_type.bit_width) }}_max(accumulators[i][j].acc));
          thread_local_min = min(thread_local_min, float{{ (32 // emb_weight_type.bit_width) }}_min(accumulators[i][j].acc));
        }
      }

      qparams = warp_find_qparams(thread_local_min, thread_local_max);
      const int output_D_start = D_start + t * 8;
      const int output_D_end = output_D_start + D;
      #pragma unroll AccumulateStoreRequests
      for (int32_t j = 0; j < AccumulateStoreRequests; ++j) {
        const int32_t output_d =
            kWarpSize * j * kOutputsPerThread +
            thread_idx * kOutputsPerThread - D_padding;
        if (output_d >= 0 && output_d < D) {
          const int num_valid_outputs = min(static_cast<int>(D - output_d), static_cast<int>({{ (32 // emb_weight_type.bit_width) }}));
          accumulators[i][j].store(&output[b][output_D_start + output_d], qparams, num_valid_outputs);
        }
      }
      if (threadIdx.x == 0) {
        store_qparams_to_row(&output[b][output_D_end], qparams);
      }
    } else {
      // INT4: not implemented yet
    }
  }
  {% endif %}
#ifdef USE_ROCM
  } // for bb_t (grid-stride loop, ROCm only)
#endif
}

// kWarpsPerBlock is defined in embedding_forward_quantized_split_nbit_host_template.cu
{% set warps_per_block = '4' %}

{# Packed bags are only dispatched for pooled ROCm kernels. #}
{% set layouts = [('false', 'true'), ('false', 'false')] %}
{% if is_rocm and not nobag %}
{% set layouts = layouts + [('true', 'false')] %}
{% endif %}
{% for packed_mode, inline16 in layouts %}
{% for device_only in ['true', 'false'] %}
{% for output_type in ['at::Half', 'at::BFloat16', 'float', 'uint8_t'] %}
{% for index_type in ['int32_t', 'int64_t'] %}
{% for params in emb_weight_type.template_params %}

{% if output_type == 'at::BFloat16' %}
#if defined(USE_ROCM) || !(                             \
    (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)))
{% endif %}

template __launch_bounds__({{ warps_per_block }} * kWarpSize) __global__
void {{ emb_weight_type.enum_name }}_split_embedding{{ "_nobag" if nobag else "" }}_codegen_forward_{{ wdesc }}_kernel_small_L
< {{ index_type }},
  {{ output_type }},
  {{ params.output_rows_per_thread }},
  {{ warps_per_block }},
  {{ params.input_rows_in_flight }},
  {{ params.min_128b_rows }},
  {{ params.max_128b_rows }},
  {{ device_only }},
  {{ packed_mode }},
  {{ inline16 }} > (
  const pta::PackedTensorAccessor64<uint8_t, 1, at::RestrictPtrTraits> dev_weights,
  const pta::PackedTensorAccessor64<uint8_t, 1, at::RestrictPtrTraits> uvm_weights,
  const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> weights_placements,
  const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> weights_offsets,
  const pta::PackedTensorAccessor32<uint8_t, 1, at::RestrictPtrTraits> weights_tys,
  {% if not nobag %}
  const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> D_offsets,
  {% else %}
  const int64_t D,
  {% endif %}
  FixedDivisor fd_B, // FixedDivisor(div_round_up(B, OutputRowsPerThread))
  const pta::PackedTensorAccessor32<{{ index_type }}, 1, at::RestrictPtrTraits> indices,
  const pta::PackedTensorAccessor32<{{ index_type }}, 1, at::RestrictPtrTraits> offsets,
  {% if not nobag %}
  const int64_t pooling_mode,
  {% endif %}
  const int64_t row_alignment,
  {% if weighted %}
  pta::PackedTensorAccessor32<float, 1, at::RestrictPtrTraits> indice_weights,
  {% endif %}
  {% if emb_weight_type.enum_name == "FP8" %}
  const int exponent_bits,
  const int exponent_bias,
  {% endif %}
  const int32_t num_packed_bags,
  pta::PackedTensorAccessor32<{{ output_type }}, 2, at::RestrictPtrTraits> output, // [B][total_D],
  const pta::PackedTensorAccessor64<uint8_t, 2, at::RestrictPtrTraits> lxu_cache_weights,
  const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> lxu_cache_locations
  );

{% if output_type == 'at::BFloat16' %}
#endif
{% endif %}

{% endfor %} // for params in emb_weight_type.template_params
{% endfor %} // for index_type in ['int32_t', 'int64_t']
{% endfor %} // for output_type in [True, False]
{% endfor %} // device_only in [True, False]
{% endfor %} // for packed_mode, inline16 in layouts

}

                                                                              // clang-format on
