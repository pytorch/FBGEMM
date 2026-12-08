/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <ATen/ATen.h>
#include <torch/library.h>

using Tensor = at::Tensor;

namespace {

std::tuple<Tensor /*row_output_offsets*/, Tensor /*b_t_map*/>
generate_vbe_metadata_meta(
    const Tensor& B_offsets,
    const Tensor& /*B_offsets_rank_per_feature*/,
    const Tensor& output_offsets_feature_rank,
    const Tensor& /*D_offsets*/,
    const int64_t /*D*/,
    const bool /*nobag*/,
    const c10::SymInt /*max_B_feature_rank*/,
    const int64_t /*info_B_num_bits*/,
    const c10::SymInt total_B,
    const std::optional<Tensor>& /*vbe_output_offsets*/ = std::nullopt) {
  Tensor row_output_offsets =
      at::empty_symint({total_B}, output_offsets_feature_rank.options());
  Tensor b_t_map = at::empty_symint({total_B}, B_offsets.options());
  return {row_output_offsets, b_t_map};
}

std::tuple<int64_t, int64_t>
get_infos_metadata_meta(Tensor /*unused*/, int64_t /*B*/, int64_t /*T*/) {
  return {-1, -1};
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>
transpose_embedding_input_pooled_meta(
    Tensor /*hash_size_cumsum*/,
    int64_t total_hash_size_bits,
    Tensor indices,
    Tensor /*offsets*/,
    const std::optional<Tensor>& per_sample_weights,
    const std::optional<Tensor>& /*vbe_b_t_map*/,
    int64_t /*info_B_num_bits*/,
    int64_t /*info_B_mask*/,
    bool narrow_sort_keys,
    const std::optional<Tensor>& /*vbe_B_offsets*/) {
  auto infos = at::empty_like(indices, indices.options().dtype(at::kInt));
  const auto key_dtype = narrow_sort_keys &&
          indices.scalar_type() == at::kLong && total_hash_size_bits > 0 &&
          total_hash_size_bits <= 31
      ? at::kInt
      : indices.scalar_type();
  auto runs = at::empty_like(indices, indices.options().dtype(key_dtype));
  auto num_runs = at::empty({1}, infos.options());
  auto cumulative =
      at::empty_symint({indices.sym_numel() + 1}, infos.options());
  return {
      infos,
      runs,
      num_runs,
      cumulative,
      per_sample_weights.has_value()
          ? at::empty_like(*per_sample_weights)
          : at::empty({0}, indices.options().dtype(at::kFloat))};
}

} // namespace

TORCH_LIBRARY_IMPL(fbgemm, Meta, m) {
  m.impl(
      "transpose_embedding_input_pooled",
      &transpose_embedding_input_pooled_meta);
  m.impl("generate_vbe_metadata", &generate_vbe_metadata_meta);
  m.impl("get_infos_metadata", &get_infos_metadata_meta);
}
