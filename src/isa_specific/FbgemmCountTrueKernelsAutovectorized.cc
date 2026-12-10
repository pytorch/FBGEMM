/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "./PlatformSpecificKernelsIsa.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>

namespace fbgemm::FBGEMM_SIMD_NAMESPACE {

#if FBGEMM_SIMD_IN(ref)
size_t Kernels::CountTrue(const bool* mask, size_t size) const noexcept {
  PlatformGuard _;
  size_t count = 0;
  for (size_t i = 0; i != size; ++i) {
    count += mask[i] ? 1 : 0;
  }
  return count;
}
#endif

#if FBGEMM_SIMD_IN(avx2, avx512, neon)
namespace {

template <std::size_t N, typename T>
constexpr auto split_first_chunk(std::span<T> s)
    -> std::optional<std::pair<std::span<T, N>, std::span<T>>> {
  if (s.size() < N) {
    return std::nullopt;
  }
  return std::pair{s.template first<N>(), s.subspan(N)};
}

} // namespace

size_t Kernels::CountTrue(const bool* maskData, size_t size) const noexcept {
  PlatformGuard _;
  std::span<const bool> mask(maskData, size);
  constexpr std::size_t kChunkSize = std::numeric_limits<uint16_t>::max();
  // Autovectorizes counting as a reduction to uint16_t. This is good enough for
  // how important it is at the moment; if we ever need to, a better
  // vectorization can count into uint8_ts and deal with the overflows.
  const auto count_chunk = [](auto chunk) {
    uint16_t count = 0;
    for (const bool x : chunk) {
      count += x ? 1 : 0;
    }
    return count;
  };

  size_t count = 0;
  while (const auto split = split_first_chunk<kChunkSize>(mask)) {
    count += count_chunk(split->first);
    mask = split->second;
  }
  return count + count_chunk(mask);
}
#endif

} // namespace fbgemm::FBGEMM_SIMD_NAMESPACE
