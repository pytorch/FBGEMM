/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "test/PlatformSpecificKernelsTests/SegmentedCopyByMaskTestUtils.h" // @manual

#include <cstddef>
#include <optional>
#include <string>

#include "fbgemm/Assert.h"
#include "fbgemm/detail/Abi.h"
#include "test/PlatformSpecificKernelsTests/PlatformSpecificKernelsTestUtils.h" // @manual

namespace fbgemm {

namespace {

bool validSegmentLengths(
    std::span<const int64_t> segmentLengths,
    size_t numElements) {
  size_t left = numElements;
  for (const int64_t length : segmentLengths) {
    // NOLINTNEXTLINE(modernize-use-integer-sign-comparison)
    if (length < 0 || static_cast<size_t>(length) > left) {
      return false;
    }
    left -= static_cast<size_t>(length);
  }
  return left == 0;
}

std::optional<SegmentedCopyByMaskTestUtils::Output> segmentedCopyByMaskControl(
    std::span<const uint64_t> elements,
    std::span<const bool> mask,
    std::span<const int64_t> segmentLengths) {
  if (!validSegmentLengths(segmentLengths, mask.size())) {
    return std::nullopt;
  }
  std::vector<uint64_t> outElements(mask.size());
  std::vector<int64_t> outSegmentLengths(segmentLengths.size());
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
  outElements.resize(kept);
  return SegmentedCopyByMaskTestUtils::Output{
      std::move(outElements), std::move(outSegmentLengths)};
}

detail::PlatformSpecificKernels::SegmentedCopyByMaskOutputSizes callKernel(
    const detail::PlatformSpecificKernels& kernel,
    std::span<const uint64_t> elements,
    std::span<const bool> mask,
    std::span<const int64_t> segmentLengths,
    const detail::AbiCallbackBase<uint64_t*(size_t)>& allocateElements,
    const detail::AbiCallbackBase<int64_t*(size_t)>& allocateSegmentLengths) {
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

std::optional<SegmentedCopyByMaskTestUtils::Output> kernelOutput(
    const detail::PlatformSpecificKernels& kernel,
    std::span<const uint64_t> elements,
    std::span<const bool> mask,
    std::span<const int64_t> segmentLengths,
    const SegmentedCopyByMaskTestUtils::Allocate& allocate,
    std::source_location loc) {
  allocate.repoison();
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
  const detail::PlatformSpecificKernels::SegmentedCopyByMaskOutputSizes sizes =
      callKernel(
          kernel,
          elements,
          mask,
          segmentLengths,
          detail::abiCallback<uint64_t*(size_t)>([&](size_t size) {
            ++elementsAllocations;
            allocatedElements = size;
            outElements = allocate.elements(size);
            return outElements.get();
          }),
          detail::abiCallback<int64_t*(size_t)>([&](size_t size) {
            ++segmentLengthsAllocations;
            allocatedSegmentLengths = size;
            outSegmentLengths = allocate.segmentLengths(size);
            return outSegmentLengths.get();
          }));

  const std::string name(kernel.name());
  expectRangesEqual(elements, inputElements, name + " input elements", loc);
  expectRangesEqual(maskBytes, inputMask, name + " input mask", loc);
  expectRangesEqual(
      segmentLengths, inputSegmentLengths, name + " input segmentLengths", loc);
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
  if (sizes.invalidInput) {
    return std::nullopt;
  }
  return SegmentedCopyByMaskTestUtils::Output{
      {outElements.get(), outElements.get() + sizes.elements},
      {outSegmentLengths.get(),
       outSegmentLengths.get() + sizes.segmentLengths}};
}

} // namespace

std::optional<SegmentedCopyByMaskTestUtils::Output>
SegmentedCopyByMaskTestUtils::test(
    std::span<const uint64_t> elements,
    std::span<const bool> mask,
    std::span<const int64_t> segmentLengths,
    const Allocate& allocate,
    std::source_location loc) const {
  FBGEMM_CHECK(
      elements.size() == mask.size(),
      "inconsistent sizes: elements ",
      elements.size(),
      ", mask ",
      mask.size());

  const std::optional<Output> expected =
      segmentedCopyByMaskControl(elements, mask, segmentLengths);
  for (const detail::PlatformSpecificKernels* kernel : kernels) {
    const std::optional<Output> got =
        kernelOutput(*kernel, elements, mask, segmentLengths, allocate, loc);
    const std::string name(kernel->name());
    expectEqual(got.has_value(), expected.has_value(), name + " valid", loc);
    if (!expected) {
      continue;
    }
    expectRangesEqual(got->first, expected->first, name + " elements", loc);
    expectRangesEqual(
        got->second, expected->second, name + " segmentLengths", loc);
  }
  return expected;
}

} // namespace fbgemm
