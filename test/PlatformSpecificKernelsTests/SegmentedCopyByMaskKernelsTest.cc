/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <source_location>
#include <span>
#include <utility>
#include <vector>

#include "test/PlatformSpecificKernelsTests/SegmentedCopyByMaskTestUtils.h" // @manual

namespace fbgemm {
namespace {

constexpr size_t kMaxOffset = 64;

struct SegmentedInput {
  std::vector<int64_t> segmentLengths;
  std::vector<uint8_t> mask;
};

using Output = std::pair<std::vector<uint64_t>, std::vector<int64_t>>;

template <std::integral T>
std::span<T> offsetVectorAllocation(std::mt19937& gen, std::vector<T>* v) {
  const size_t offset =
      std::uniform_int_distribution<size_t>{0, kMaxOffset}(gen);
  v->insert(v->begin(), offset, static_cast<T>(~T{}));
  v->shrink_to_fit();
  return std::span(*v).subspan(offset);
}

SegmentedInput
randomSegmentedInput(std::mt19937& gen, size_t numSegments, int64_t maxLength) {
  SegmentedInput res;
  std::uniform_int_distribution<int64_t> lengthDist{0, maxLength};
  std::uniform_real_distribution<double> keepProbabilityDist{0, 1};
  for (size_t b = 0; b != numSegments; ++b) {
    const int64_t length = lengthDist(gen);
    res.segmentLengths.push_back(length);
    std::bernoulli_distribution keepDist{keepProbabilityDist(gen)};
    for (int64_t i = 0; i != length; ++i) {
      res.mask.push_back(keepDist(gen));
    }
  }
  return res;
}

Output testInput(
    const SegmentedCopyByMaskTestUtils& utils,
    std::mt19937& gen,
    SegmentedInput input,
    std::source_location loc = std::source_location::current()) {
  std::vector<uint64_t> elementsBuffer(input.mask.size());
  std::iota(elementsBuffer.begin(), elementsBuffer.end(), uint64_t{1});
  const std::span<const uint64_t> elements =
      offsetVectorAllocation(gen, &elementsBuffer);
  const std::span<const uint8_t> mask =
      offsetVectorAllocation(gen, &input.mask);
  const std::span<const int64_t> segmentLengths =
      offsetVectorAllocation(gen, &input.segmentLengths);
  std::uniform_int_distribution<size_t> offsetDist{0, kMaxOffset};
  return utils.test(
      elements,
      {reinterpret_cast<const bool*>(mask.data()), mask.size()},
      segmentLengths,
      {.elements = offsetDist(gen), .segmentLengths = offsetDist(gen)},
      loc);
}

void testRandomInputs(
    const SegmentedCopyByMaskTestUtils& utils,
    std::source_location loc = std::source_location::current()) {
  std::mt19937 gen{0};
  for (const int64_t maxLength : {0, 1, 4, 33, 512, 2048}) {
    for (const size_t numSegments : {0, 1, 32, 1024}) {
      testInput(
          utils, gen, randomSegmentedInput(gen, numSegments, maxLength), loc);
    }
  }
}

void testOffsets(
    const SegmentedCopyByMaskTestUtils& utils,
    std::source_location loc = std::source_location::current()) {
  std::mt19937 gen{0};
  for (int i = 0; i != 64; ++i) {
    for (const int64_t maxLength : {4, 100}) {
      testInput(utils, gen, randomSegmentedInput(gen, 16, maxLength), loc);
    }
  }
}

TEST(SegmentedCopyByMaskKernelsTest, SmokeTest) {
  const SegmentedCopyByMaskTestUtils utils;
  std::mt19937 gen{0};
  EXPECT_EQ(
      testInput(utils, gen, {.segmentLengths = {5}, .mask = {1, 0, 1, 1, 0}}),
      (Output{{1, 3, 4}, {3}}));
  EXPECT_EQ(
      testInput(
          utils,
          gen,
          {.segmentLengths = {2, 0, 3, 1}, .mask = {0, 1, 1, 0, 1, 0}}),
      (Output{{2, 3, 5}, {1, 0, 2, 0}}));
  EXPECT_EQ(
      testInput(utils, gen, {.segmentLengths = {2, 2}, .mask = {0, 0, 0, 0}}),
      (Output{{}, {0, 0}}));
}

TEST(SegmentedCopyByMaskKernelsTest, MatchesControl) {
  const SegmentedCopyByMaskTestUtils utils;
  EXPECT_NO_THROW(testRandomInputs(utils));
}

TEST(SegmentedCopyByMaskKernelsTest, Offsets) {
  const SegmentedCopyByMaskTestUtils utils;
  EXPECT_NO_THROW(testOffsets(utils));
}

} // namespace
} // namespace fbgemm
