/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <source_location>
#include <span>
#include <vector>

#include "test/PlatformSpecificKernelsTests/CountTrueTestUtils.h" // @manual
#include "test/PlatformSpecificKernelsTests/PlatformSpecificKernelsTestUtils.h" // @manual

namespace fbgemm {
namespace {

constexpr size_t kMaxSize = 200000;
constexpr size_t kLargeSize = size_t{1} << 22;
constexpr size_t kMaxOffset = 64;

std::span<const bool> asBools(const std::vector<uint8_t>& mask) {
  return {reinterpret_cast<const bool*>(mask.data()), mask.size()};
}

std::vector<uint8_t> randomMask(size_t size) {
  std::mt19937 gen{0};
  std::bernoulli_distribution keepDist;
  std::vector<uint8_t> res(size);
  std::ranges::generate(res, [&] { return keepDist(gen); });
  return res;
}

void testChunkBoundaries(
    const CountTrueTestUtils& utils,
    std::source_location loc = std::source_location::current()) {
  const std::vector<uint8_t> allTrue(kMaxSize, 1);
  const std::vector<uint8_t> allFalse(kMaxSize, 0);
  const std::vector<uint8_t> random = randomMask(kMaxSize);
  for (const size_t size :
       {0, 1, 7, 65534, 65535, 65536, 131069, 131070, 131071, 200000}) {
    utils.test(asBools(allTrue).first(size), loc);
    utils.test(asBools(allFalse).first(size), loc);
    utils.test(asBools(random).first(size), loc);
  }
}

void testLargeAllTrue(
    const CountTrueTestUtils& utils,
    std::source_location loc = std::source_location::current()) {
  std::vector<uint8_t> allTrue(kLargeSize + kMaxOffset, 1);
  for (size_t offset = 0; offset <= kMaxOffset; ++offset) {
    const std::span<const bool> mask = asBools(allTrue).subspan(offset);
    expectEqual(utils.test(mask, loc), mask.size(), "count", loc);
  }
}

TEST(CountTrueKernelsTest, Smoke) {
  const CountTrueTestUtils utils;
  EXPECT_EQ(utils.test(asBools({})), size_t{0});
  EXPECT_EQ(utils.test(asBools({1, 0, 1, 1, 0})), size_t{3});
  EXPECT_EQ(utils.test(asBools(std::vector<uint8_t>(65535, 1))), size_t{65535});
  EXPECT_EQ(utils.test(asBools(std::vector<uint8_t>(65536, 1))), size_t{65536});
}

TEST(CountTrueKernelsTest, ChunkBoundaries) {
  const CountTrueTestUtils utils;
  EXPECT_NO_THROW(testChunkBoundaries(utils));
}

TEST(CountTrueKernelsTest, LargeAllTrue) {
  const CountTrueTestUtils utils;
  EXPECT_NO_THROW(testLargeAllTrue(utils));
}

TEST(CountTrueKernelsTest, Subspans) {
  const CountTrueTestUtils utils;
  const std::vector<uint8_t> mask = randomMask(kMaxSize);
  EXPECT_NO_THROW(forEachTestSubspan(
      [&](std::span<const bool> sub) { utils.test(sub); }, asBools(mask)));
}

} // namespace
} // namespace fbgemm
