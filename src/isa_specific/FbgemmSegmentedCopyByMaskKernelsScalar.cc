/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "./PlatformSpecificKernelsIsa.h"

#if FBGEMM_SIMD_IN(ref)

namespace fbgemm::FBGEMM_SIMD_NAMESPACE {

static_assert(sizeof(size_t) == 8);

SegmentedCopyByMaskOutputSizes Kernels::SegmentedCopyByMask(
    const SegmentedCopyByMaskArgs<uint64_t, int64_t>& args) const {
  uint64_t* const outElements =
      args.allocateElements(this->CountTrue(args.mask, args.numElements));
  int64_t* const outSegmentLengths =
      args.allocateSegmentLengths(args.numSegments);
  size_t in = 0;
  size_t kept = 0;
  for (size_t b = 0; b != args.numSegments; ++b) {
    const int64_t length = args.segmentLengths[b];
    // numElements is known to be <= int64_t max,
    // so if the length is negative, the condition will fire.
    if (static_cast<size_t>(length) > args.numElements - in) [[unlikely]] {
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
    outSegmentLengths[b] = static_cast<int64_t>(kept - segmentStart);
  }
  if (in != args.numElements) [[unlikely]] {
    return {.invalidInput = true};
  }
  return {.elements = kept, .segmentLengths = args.numSegments};
}

} // namespace fbgemm::FBGEMM_SIMD_NAMESPACE

#endif
