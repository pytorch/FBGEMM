/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>

#include "fbgemm/Assert.h"
#include "fbgemm/FbgemmCountTrue.h"
#include "fbgemm/Utils.h"
#include "fbgemm/detail/Abi.h"
#include "fbgemm/detail/PlatformSpecificKernels.h"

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
std::string invalidSegmentLengthsMessage(
    std::span<const Index> segmentLengths,
    size_t numElements) {
  size_t total = 0;
  for (size_t b = 0; b != segmentLengths.size(); ++b) {
    const Index length = segmentLengths[b];
    if (length < 0) {
      return str("lengths[", b, "] is negative: ", length);
    }
    if (!isValidLength(length, numElements - total)) {
      return str(
          "lengths[",
          b,
          "] = ",
          length,
          " ends past the last of ",
          numElements,
          " elements");
    }
    total += static_cast<size_t>(length);
  }
  return str(
      "lengths add up to ",
      total,
      ", but there are ",
      numElements,
      " elements");
}

template <typename T, typename Index>
PlatformSpecificKernels::SegmentedCopyByMaskOutputSizes
segmentedCopyByMaskGeneric(
    const PlatformSpecificKernels::SegmentedCopyByMaskArgs<T, Index>& args) {
  T* const outElements =
      args.allocateElements(countTrue({args.mask, args.numElements}));
  Index* const outSegmentLengths =
      args.allocateSegmentLengths(args.numSegments);
  size_t in = 0;
  size_t kept = 0;
  for (size_t b = 0; b != args.numSegments; ++b) {
    const Index length = args.segmentLengths[b];
    if (!isValidLength(length, args.numElements - in)) [[unlikely]] {
      return {.invalidInput = true};
    }
    const size_t segmentEnd = in + static_cast<size_t>(length);
    const size_t segmentStart = kept;
    for (; in != segmentEnd; ++in) {
      if (args.mask[in]) {
        outElements[kept] = args.elements[in];
        ++kept;
      }
    }
    outSegmentLengths[b] = static_cast<Index>(kept - segmentStart);
  }
  if (in != args.numElements) [[unlikely]] {
    return {.invalidInput = true};
  }
  return {.elements = kept, .segmentLengths = args.numSegments};
}

} // namespace detail

struct SegmentedCopyByMaskResult {
  size_t elementsSize = 0;
  size_t segmentLengthsSize = 0;
};

template <
    SupportedSegmentedCopyElementType T,
    SupportedSegmentedCopyIndexType Index,
    typename AllocateElements,
    typename AllocateSegmentLengths>
  requires std::is_invocable_r_v<T*, AllocateElements&, size_t> &&
    std::is_invocable_r_v<Index*, AllocateSegmentLengths&, size_t>
SegmentedCopyByMaskResult segmentedCopyByMask(
    std::span<const T> elements,
    std::span<const bool> mask,
    std::span<const Index> segmentLengths,
    AllocateElements&& allocateElements,
    AllocateSegmentLengths&& allocateSegmentLengths) {
  FBGEMM_CHECK(elements.size() == mask.size());
  using Bits = uint_n_t<sizeof(T)>;
  const auto allocateBits = [&](size_t size) {
    T* const out = allocateElements(size);
    return reinterpret_cast<Bits*>(out);
  };
  const detail::PlatformSpecificKernels::SegmentedCopyByMaskArgs<Bits, Index>
      args{
          .numElements = elements.size(),
          .elements = reinterpret_cast<const Bits*>(elements.data()),
          .mask = mask.data(),
          .numSegments = segmentLengths.size(),
          .segmentLengths = segmentLengths.data(),
          .allocateElements = detail::abiCallback<Bits*(size_t)>(allocateBits),
          .allocateSegmentLengths =
              detail::abiCallback<Index*(size_t)>(allocateSegmentLengths),
      };
  const detail::PlatformSpecificKernels::SegmentedCopyByMaskOutputSizes sizes =
      [&] {
        // At the time of writing the only important case.
        if constexpr (sizeof(T) == 8 && std::same_as<Index, int64_t>) {
          return detail::platformSpecificKernels().SegmentedCopyByMask(args);
        } else {
          return detail::segmentedCopyByMaskGeneric(args);
        }
      }();
  FBGEMM_CHECK(
      !sizes.invalidInput,
      detail::invalidSegmentLengthsMessage(segmentLengths, elements.size()));
  return {
      .elementsSize = sizes.elements,
      .segmentLengthsSize = sizes.segmentLengths};
}

} // namespace fbgemm
