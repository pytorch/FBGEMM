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
    const Allocate& allocate,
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
  const std::vector<uint64_t> inputElements(elements.begin(), elements.end());
  const std::span<const uint8_t> maskBytes(
      reinterpret_cast<const uint8_t*>(mask.data()), mask.size());
  const std::vector<uint8_t> inputMask(maskBytes.begin(), maskBytes.end());
  const std::vector<int64_t> inputSegmentLengths(
      segmentLengths.begin(), segmentLengths.end());

  TestAllocator::Allocation<uint64_t> outElements;
  TestAllocator::Allocation<int64_t> outSegmentLengths;
  size_t elementsAllocations = 0;
  size_t segmentLengthsAllocations = 0;
  size_t allocatedElements = 0;
  size_t allocatedSegmentLengths = 0;
  for (const PlatformSpecificKernels* kernel : kernels) {
    outElements.reset();
    outSegmentLengths.reset();
    allocate.repoison();
    elementsAllocations = 0;
    segmentLengthsAllocations = 0;
    allocatedElements = 0;
    allocatedSegmentLengths = 0;
    const SegmentedCopyByMaskOutputSizes sizes = runSegmentedCopyByMaskKernel(
        *kernel,
        elements,
        mask,
        segmentLengths,
        abiCallback<uint64_t*(size_t)>([&](size_t size) {
          ++elementsAllocations;
          allocatedElements = size;
          outElements = allocate.elements(size);
          return outElements.get();
        }),
        abiCallback<int64_t*(size_t)>([&](size_t size) {
          ++segmentLengthsAllocations;
          allocatedSegmentLengths = size;
          outSegmentLengths = allocate.segmentLengths(size);
          return outSegmentLengths.get();
        }));
    const std::string name(kernel->name());
    expectRangesEqual(elements, inputElements, name + " input elements", loc);
    expectRangesEqual(maskBytes, inputMask, name + " input mask", loc);
    expectRangesEqual(
        segmentLengths,
        inputSegmentLengths,
        name + " input segmentLengths",
        loc);
    expectEqual(
        elementsAllocations, size_t{1}, name + " elements allocations", loc);
    expectEqual(
        segmentLengthsAllocations,
        size_t{1},
        name + " segmentLengths allocations",
        loc);
    expectLessEqual(
        sizes.elements,
        allocatedElements,
        name + " elements size vs allocation",
        loc);
    expectLessEqual(
        sizes.segmentLengths,
        allocatedSegmentLengths,
        name + " segmentLengths size vs allocation",
        loc);
    expectEqual(
        sizes.elements, expectedElements.size(), name + " elements size", loc);
    expectEqual(
        sizes.segmentLengths,
        expectedSegmentLengths.size(),
        name + " segmentLengths size",
        loc);
    expectRangesEqual(
        std::span(outElements.get(), sizes.elements),
        expectedElements,
        name + " elements",
        loc);
    expectRangesEqual(
        std::span(outSegmentLengths.get(), sizes.segmentLengths),
        expectedSegmentLengths,
        name + " segmentLengths",
        loc);
  }
  return {std::move(expectedElements), std::move(expectedSegmentLengths)};
}

} // namespace fbgemm
