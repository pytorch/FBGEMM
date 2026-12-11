/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>

namespace fbgemm_gpu::utils {

template <
    typename T,
    typename Index,
    typename AllocateValues,
    typename AllocateLengths>
void masked_select_jagged_1d_ignoring_contract_violations(
    std::span<const T> values,
    std::span<const bool> mask,
    std::span<const Index> lengths,
    const AllocateValues& allocate_values,
    const AllocateLengths& allocate_lengths) {
  // This function is only called if your input is out of contract.
  // It indicates a bug.
  // It will try to give you some answer that resembles what the legacy code
  // would give, modulo out of bounds violations.
  const size_t num_elements = std::min(values.size(), mask.size());
  Index* const masked_lengths = allocate_lengths(lengths.size());
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays)
  const auto kept_values = std::make_unique_for_overwrite<T[]>(num_elements);

  size_t in = 0;
  size_t kept = 0;
  for (size_t b = 0; b != lengths.size(); ++b) {
    const Index length = lengths[b];
    const size_t end = length > 0
        ? in + std::min(static_cast<size_t>(length), num_elements - in)
        : in;
    const size_t row_start = kept;
    for (; in != end; ++in) {
      if (mask[in]) {
        kept_values[kept] = values[in];
        ++kept;
      }
    }
    masked_lengths[b] = static_cast<Index>(kept - row_start);
  }
  std::copy_n(kept_values.get(), kept, allocate_values(kept));
}

} // namespace fbgemm_gpu::utils
