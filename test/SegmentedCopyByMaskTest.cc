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
#include <limits>
#include <string_view>
#include <vector>

#include "fbgemm/Assert.h"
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

template <typename T, typename Index>
void testInvalidInputMessages() {
  constexpr Index kMax = std::numeric_limits<Index>::max();
  const struct TestCase {
    std::vector<Index> segmentLengths;
    size_t numElements;
    std::string_view expectedMessage;
  } testCases[] = {
      {
          .segmentLengths = {1, -2},
          .numElements = 3,
          .expectedMessage = "segment 1 has a negative length: -2",
      },
      {
          .segmentLengths = {2, 2},
          .numElements = 3,
          .expectedMessage = "segment 1 ends past the last of 3 elements",
      },
      {
          .segmentLengths = {kMax, kMax, 5},
          .numElements = 3,
          .expectedMessage = "segment 0 ends past the last of 3 elements",
      },
      {
          .segmentLengths = {1},
          .numElements = 0,
          .expectedMessage = "segment 0 ends past the last of 0 elements",
      },
      {
          .segmentLengths = {1, 1},
          .numElements = 3,
          .expectedMessage =
              "segment lengths add up to 2, but there are 3 elements",
      },
      {
          .segmentLengths = {},
          .numElements = 3,
          .expectedMessage =
              "segment lengths add up to 0, but there are 3 elements",
      },
  };

  for (const TestCase& testCase : testCases) {
    const std::vector<T> elements(testCase.numElements);
    const std::vector<uint8_t> mask(testCase.numElements, 1);
    std::vector<T> outElements;
    std::vector<Index> outSegmentLengths;
    try {
      segmentedCopyByMask<T, Index>(
          elements,
          {reinterpret_cast<const bool*>(mask.data()), mask.size()},
          testCase.segmentLengths,
          [&](size_t n) {
            outElements.resize(n);
            return outElements.data();
          },
          [&](size_t n) {
            outSegmentLengths.resize(n);
            return outSegmentLengths.data();
          });
      FAIL() << "no error, expected: " << testCase.expectedMessage;
    } catch (const Error& e) {
      EXPECT_TRUE(
          std::string_view(e.what()).ends_with(testCase.expectedMessage))
          << e.what();
    }
  }
}

TEST(SegmentedCopyByMaskTest, InvalidInputMessages) {
  testInvalidInputMessages<int16_t, int32_t>();
  testInvalidInputMessages<int16_t, int64_t>();
  testInvalidInputMessages<float, int32_t>();
  testInvalidInputMessages<float, int64_t>();
  testInvalidInputMessages<int64_t, int32_t>();
  testInvalidInputMessages<int64_t, int64_t>();
}

TEST(SegmentedCopyByMaskTest, InvalidSizes) {
  const std::vector<int64_t> elements(3);
  const std::vector<uint8_t> mask(3, 1);
  const std::vector<int64_t> segmentLengths = {3};
  const auto call = [&](size_t numElements, size_t maskSize) {
    segmentedCopyByMask<int64_t, int64_t>(
        {elements.data(), numElements},
        {reinterpret_cast<const bool*>(mask.data()), maskSize},
        segmentLengths,
        [](size_t) -> int64_t* { return nullptr; },
        [](size_t) -> int64_t* { return nullptr; });
  };
  constexpr size_t kTooMany =
      static_cast<size_t>(std::numeric_limits<int64_t>::max()) + 1;
  EXPECT_THROW(call(3, 2), Error);
  EXPECT_THROW(call(kTooMany, kTooMany), Error);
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
