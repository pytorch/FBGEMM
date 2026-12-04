/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "test/PlatformSpecificKernelsTests/SegmentedCopyByMaskTestUtils.h" // @manual

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <string>

#include "fbgemm/Abi.h"
#include "fbgemm/Assert.h"
#include "test/PlatformSpecificKernelsTests/PlatformSpecificKernelsTestUtils.h" // @manual

namespace fbgemm {

namespace {

size_t segmentedCopyByMaskControl(
    std::span<const uint64_t> elements,
    std::span<const bool> mask,
    std::span<const int64_t> segmentLengths,
    std::span<uint64_t> outElements,
    std::span<int64_t> outSegmentLengths) {
  size_t in = 0;
  size_t kept = 0;
  for (size_t b = 0; b != segmentLengths.size(); ++b) {
    const size_t segmentStart = kept;
    for (int64_t i = 0; i != segmentLengths[b]; ++i, ++in) {
      if (mask[in]) {
        outElements[kept] = elements[in];
        ++kept;
      }
    }
    outSegmentLengths[b] = static_cast<int64_t>(kept - segmentStart);
  }
  return kept;
}

SegmentedCopyByMaskOutputSizes runSegmentedCopyByMaskKernel(
    const PlatformSpecificKernels& kernel,
    std::span<const uint64_t> elements,
    std::span<const bool> mask,
    std::span<const int64_t> segmentLengths,
    const AbiCallbackBase<uint64_t*(size_t)>& allocateElements,
    const AbiCallbackBase<int64_t*(size_t)>& allocateSegmentLengths) {
  FBGEMM_CHECK(
      elements.size() == mask.size(),
      "elements ",
      elements.size(),
      ", mask ",
      mask.size());
  return kernel.SegmentedCopyByMask({
      .numElements = elements.size(),
      .elements = elements.data(),
      .mask = mask.data(),
      .numSegments = segmentLengths.size(),
      .segmentLengths = segmentLengths.data(),
      .allocateElements = allocateElements,
      .allocateSegmentLengths = allocateSegmentLengths,
  });
}

} // namespace

std::pair<std::vector<uint64_t>, std::vector<int64_t>>
SegmentedCopyByMaskTestUtils::test(
    std::span<const uint64_t> elements,
    std::span<const bool> mask,
    std::span<const int64_t> segmentLengths,
    OutputOffsets outputOffsets,
    std::source_location loc) const {
  FBGEMM_CHECK(
      std::ranges::all_of(
          segmentLengths, [](int64_t length) { return length >= 0; }),
      "negative length");
  FBGEMM_CHECK(
      elements.size() == mask.size() &&
          static_cast<uint64_t>(std::accumulate(
              segmentLengths.begin(), segmentLengths.end(), int64_t{0})) ==
              mask.size(),
      "inconsistent sizes: elements ",
      elements.size(),
      ", mask ",
      mask.size());

  std::vector<uint64_t> expectedElements(mask.size());
  std::vector<int64_t> expectedSegmentLengths(segmentLengths.size());
  expectedElements.resize(segmentedCopyByMaskControl(
      elements,
      mask,
      segmentLengths,
      expectedElements,
      expectedSegmentLengths));

  std::vector<uint64_t> outElements;
  std::vector<int64_t> outSegmentLengths;
  size_t elementsAllocations = 0;
  size_t segmentLengthsAllocations = 0;
  for (const PlatformSpecificKernels* kernel : kernels) {
    outElements.clear();
    outSegmentLengths.clear();
    elementsAllocations = 0;
    segmentLengthsAllocations = 0;
    const SegmentedCopyByMaskOutputSizes sizes = runSegmentedCopyByMaskKernel(
        *kernel,
        elements,
        mask,
        segmentLengths,
        abiCallback<uint64_t*(size_t)>([&](size_t size) {
          ++elementsAllocations;
          outElements.assign(outputOffsets.elements + size, ~uint64_t{0});
          outElements.shrink_to_fit();
          return outElements.data() + outputOffsets.elements;
        }),
        abiCallback<int64_t*(size_t)>([&](size_t size) {
          ++segmentLengthsAllocations;
          outSegmentLengths.assign(outputOffsets.segmentLengths + size, -1);
          outSegmentLengths.shrink_to_fit();
          return outSegmentLengths.data() + outputOffsets.segmentLengths;
        }));
    const std::string name(kernel->name());
    expectEqual(
        elementsAllocations, size_t{1}, name + " elements allocations", loc);
    expectEqual(
        segmentLengthsAllocations,
        size_t{1},
        name + " segmentLengths allocations",
        loc);
    expectEqual(
        sizes.elements, expectedElements.size(), name + " elements size", loc);
    expectEqual(
        sizes.segmentLengths,
        expectedSegmentLengths.size(),
        name + " segmentLengths size",
        loc);
    expectEqual(
        outputOffsets.elements + sizes.elements <= outElements.size(),
        true,
        name + " allocated enough elements",
        loc);
    expectEqual(
        outputOffsets.segmentLengths + sizes.segmentLengths <=
            outSegmentLengths.size(),
        true,
        name + " allocated enough segmentLengths",
        loc);
    expectRangesEqual(
        std::span(outElements).first(outputOffsets.elements),
        std::vector(outputOffsets.elements, ~uint64_t{0}),
        name + " before elements",
        loc);
    expectRangesEqual(
        std::span(outSegmentLengths).first(outputOffsets.segmentLengths),
        std::vector(outputOffsets.segmentLengths, int64_t{-1}),
        name + " before segmentLengths",
        loc);
    expectRangesEqual(
        std::span(outElements).subspan(outputOffsets.elements, sizes.elements),
        expectedElements,
        name + " elements",
        loc);
    expectRangesEqual(
        std::span(outSegmentLengths)
            .subspan(outputOffsets.segmentLengths, sizes.segmentLengths),
        expectedSegmentLengths,
        name + " segmentLengths",
        loc);
  }
  return {std::move(expectedElements), std::move(expectedSegmentLengths)};
}

} // namespace fbgemm
