/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "fbgemm/FbgemmSegmentedCopyByMask.h"

namespace fbgemm {
namespace {

static_assert(!SupportedSegmentedCopyElementType<std::array<uint8_t, 8>>);

struct Case {
  std::vector<int64_t> segmentLengths;
  std::vector<int64_t> elements;
  std::vector<uint8_t> mask;
  std::vector<int64_t> expectedElements;
  std::vector<int64_t> expectedSegmentLengths;
};

const std::vector<Case> kCases{
    {
        .segmentLengths = {},
        .elements = {},
        .mask = {},
        .expectedElements = {},
        .expectedSegmentLengths = {},
    },
    {
        .segmentLengths = {3},
        .elements = {1, 2, 3},
        .mask = {1, 1, 1},
        .expectedElements = {1, 2, 3},
        .expectedSegmentLengths = {3},
    },
    {
        .segmentLengths = {3},
        .elements = {1, 2, 3},
        .mask = {0, 0, 0},
        .expectedElements = {},
        .expectedSegmentLengths = {0},
    },
    {
        .segmentLengths = {2, 0, 3, 1},
        .elements = {1, 2, 3, 4, 5, 6},
        .mask = {1, 0, 1, 1, 0, 1},
        .expectedElements = {1, 3, 4, 6},
        .expectedSegmentLengths = {1, 0, 2, 1},
    },
};

template <typename T, typename Index>
void testCases() {
  for (const Case& c : kCases) {
    const std::vector<T> elements(c.elements.begin(), c.elements.end());
    const std::vector<Index> segmentLengths(
        c.segmentLengths.begin(), c.segmentLengths.end());
    std::vector<T> outElements;
    std::vector<Index> outSegmentLengths;
    const SegmentedCopyByMaskOutputSizes sizes = segmentedCopyByMask<T, Index>(
        elements,
        {reinterpret_cast<const bool*>(c.mask.data()), c.mask.size()},
        segmentLengths,
        [&](size_t size) {
          outElements.resize(size);
          return outElements.data();
        },
        [&](size_t size) {
          outSegmentLengths.resize(size);
          return outSegmentLengths.data();
        });
    outElements.resize(sizes.elements);
    outSegmentLengths.resize(sizes.segmentLengths);
    EXPECT_EQ(
        outElements,
        std::vector<T>(c.expectedElements.begin(), c.expectedElements.end()));
    EXPECT_EQ(
        outSegmentLengths,
        std::vector<Index>(
            c.expectedSegmentLengths.begin(), c.expectedSegmentLengths.end()));
  }
}

TEST(SegmentedCopyByMaskTest, Int16) {
  testCases<int16_t, int32_t>();
  testCases<int16_t, int64_t>();
}

TEST(SegmentedCopyByMaskTest, Float) {
  testCases<float, int32_t>();
  testCases<float, int64_t>();
}

TEST(SegmentedCopyByMaskTest, Int64) {
  testCases<int64_t, int32_t>();
  testCases<int64_t, int64_t>();
}

} // namespace
} // namespace fbgemm
