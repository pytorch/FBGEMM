/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "fbgemm/Abi.h"
#include "fbgemm/FbgemmCountTrue.h"
#include "fbgemm/Utils.h"
#include "fbgemm/detail/PlatformSpecificKernelsInterface.h"

namespace fbgemm {

template <typename T>
concept SupportedSegmentedCopyElementType =
    // Trivially copyable implies triviality of other methods as well, so this
    // is enough for us
    std::is_trivially_copyable_v<T> &&
    (sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8) &&
    alignof(T) == sizeof(T);

template <typename Index>
concept SupportedSegmentedCopyIndexType = is_one_of<Index, int32_t, int64_t>;

namespace detail {

template <SupportedSegmentedCopyIndexType Index>
bool validateSegmentLengths(
    std::span<const Index> segmentLengths,
    size_t numElements) {
  size_t total = 0;
  for (Index length : segmentLengths) {
    if (length < 0) {
      return false;
    }
    total += static_cast<size_t>(length);
  }
  return total == numElements;
}

template <typename T, typename Index>
SegmentedCopyByMaskOutputSizes segmentedCopyByMaskGeneric(
    const PlatformSpecificKernels::SegmentedCopyByMaskArgs<T, Index>& args) {
  T* const outElements =
      args.allocateElements(countTrue({args.mask, args.numElements}));
  Index* const outSegmentLengths =
      args.allocateSegmentLengths(args.numSegments);
  size_t in = 0;
  size_t kept = 0;
  for (size_t b = 0; b != args.numSegments; ++b) {
    const size_t segmentEnd = in + static_cast<size_t>(args.segmentLengths[b]);
    const size_t segmentStart = kept;
    for (; in != segmentEnd; ++in) {
      if (args.mask[in]) {
        outElements[kept] = args.elements[in];
        ++kept;
      }
    }
    outSegmentLengths[b] = static_cast<Index>(kept - segmentStart);
  }
  return {.elements = kept, .segmentLengths = args.numSegments};
}

} // namespace detail

template <
    SupportedSegmentedCopyElementType T,
    SupportedSegmentedCopyIndexType Index,
    typename AllocateElements,
    typename AllocateSegmentLengths>
  requires std::is_invocable_r_v<T*, AllocateElements&, size_t> &&
    std::is_invocable_r_v<Index*, AllocateSegmentLengths&, size_t>
SegmentedCopyByMaskOutputSizes segmentedCopyByMask(
    std::span<const T> elements,
    std::span<const bool> mask,
    std::span<const Index> segmentLengths,
    AllocateElements&& allocateElements,
    AllocateSegmentLengths&& allocateSegmentLengths) {
  assert(elements.size() == mask.size());
  assert(detail::validateSegmentLengths(segmentLengths, elements.size()));
  using Bits = uint_n_t<sizeof(T)>;
  const auto allocateBits = [&](size_t size) {
    T* const out = allocateElements(size);
    return reinterpret_cast<Bits*>(out);
  };
  const PlatformSpecificKernels::SegmentedCopyByMaskArgs<Bits, Index> args{
      .numElements = elements.size(),
      .elements = reinterpret_cast<const Bits*>(elements.data()),
      .mask = mask.data(),
      .numSegments = segmentLengths.size(),
      .segmentLengths = segmentLengths.data(),
      .allocateElements = abiCallback<Bits*(size_t)>(allocateBits),
      .allocateSegmentLengths =
          abiCallback<Index*(size_t)>(allocateSegmentLengths),
  };
  // At the time of writing the only important case.
  if constexpr (sizeof(T) == 8 && std::same_as<Index, int64_t>) {
    return platformKernels().SegmentedCopyByMask(args);
  } else {
    return detail::segmentedCopyByMaskGeneric(args);
  }
}

} // namespace fbgemm
