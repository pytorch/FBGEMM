/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <source_location>
#include <span>
#include <utility>
#include <vector>

#include "test/PlatformSpecificKernelsTests/PlatformSpecificKernelsTestUtils.h" // @manual
#include "test/PlatformSpecificKernelsTests/SegmentedCopyByMaskTestUtils.h" // @manual

namespace fbgemm {
namespace {

constexpr size_t kMaxOffset = 63;

struct SegmentedInput {
  std::vector<int64_t> segmentLengths;
  std::vector<uint8_t> mask;
};

using Output = std::pair<std::vector<uint64_t>, std::vector<int64_t>>;

class RandomTestAllocator : public TestAllocator {
 public:
  explicit RandomTestAllocator(std::mt19937& gen)
      : TestAllocator(randomByte(gen)), gen_(gen) {}

  template <std::integral T>
  Allocation<T> allocate(size_t size) {
    const size_t offset =
        std::uniform_int_distribution<size_t>{0, kMaxOffset / sizeof(T)}(gen_);
    Allocation<T> res = [&] {
      switch (std::uniform_int_distribution<int>{0, 2}(gen_)) {
        case 0:
          return allocateOnTheHeap<T>(offset, size);
        case 1:
          return allocateAtTheFront<T>(offset, size);
        default:
          return allocateAtTheBack<T>(offset, size);
      }
    }();
    if (std::bernoulli_distribution{}(gen_)) {
      std::fill_n(res.get(), size, static_cast<T>(~T{}));
    }
    if (std::bernoulli_distribution{}(gen_)) {
      repoison();
    }
    return res;
  }

  void repoison() {
    poisonFreeRegions(randomByte(gen_));
  }

 private:
  template <std::integral T>
  Allocation<T> allocateAtTheFront(size_t offset, size_t size) {
    const size_t start = (front_ + sizeof(T) - 1) / sizeof(T) + offset;
    if (start >= page().size() / sizeof(T)) {
      return allocateOnTheHeap<T>(offset, size);
    }
    Allocation<T> res = allocateOnThePage<T>(start, size);
    if (onThePage(res.get())) {
      front_ = (start + size) * sizeof(T);
    }
    return res;
  }

  template <std::integral T>
  Allocation<T> allocateAtTheBack(size_t offset, size_t size) {
    const size_t end = back_ / sizeof(T);
    if (end < offset + size) {
      return allocateOnTheHeap<T>(offset, size);
    }
    const size_t start = end - offset - size;
    Allocation<T> res = allocateOnThePage<T>(start, size);
    if (onThePage(res.get())) {
      back_ = start * sizeof(T);
    }
    return res;
  }

  static std::byte randomByte(std::mt19937& gen) {
    return static_cast<std::byte>(
        std::uniform_int_distribution<int>{0, 255}(gen));
  }

  bool onThePage(const void* p) const {
    const auto address = reinterpret_cast<uintptr_t>(p);
    const auto begin = reinterpret_cast<uintptr_t>(page().data());
    return begin <= address && address < begin + page().size();
  }

  std::mt19937& gen_;
  size_t front_ = 0;
  size_t back_ = GuardedPage::size();
};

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

std::vector<uint8_t> generateRandomMask(std::mt19937& gen, size_t size) {
  std::bernoulli_distribution keepDist{
      std::uniform_real_distribution<double>{0, 1}(gen)};
  std::vector<uint8_t> res(size);
  std::ranges::generate(res, [&] { return keepDist(gen); });
  return res;
}

std::optional<Output> testInput(
    const SegmentedCopyByMaskTestUtils& utils,
    std::mt19937& gen,
    SegmentedInput input,
    std::source_location loc = std::source_location::current()) {
  RandomTestAllocator allocator{gen};
  const size_t size = input.mask.size();
  const TestAllocator::Allocation<uint64_t> elements =
      allocator.allocate<uint64_t>(size);
  std::iota(elements.get(), elements.get() + size, uint64_t{1});
  const TestAllocator::Allocation<uint8_t> mask =
      allocator.allocate<uint8_t>(size);
  std::ranges::copy(input.mask, mask.get());
  const TestAllocator::Allocation<int64_t> segmentLengths =
      allocator.allocate<int64_t>(input.segmentLengths.size());
  std::ranges::copy(input.segmentLengths, segmentLengths.get());
  return utils.test(
      {elements.get(), size},
      {reinterpret_cast<const bool*>(mask.get()), size},
      {segmentLengths.get(), input.segmentLengths.size()},
      {.elements = [&](size_t n) { return allocator.allocate<uint64_t>(n); },
       .segmentLengths =
           [&](size_t n) { return allocator.allocate<int64_t>(n); },
       .repoison = [&] { allocator.repoison(); }},
      loc);
}

void testRandomInputs(
    const SegmentedCopyByMaskTestUtils& utils,
    std::source_location loc = std::source_location::current()) {
  std::mt19937 gen{0};
  for (int i = 0; i != 8; ++i) {
    for (const int64_t maxLength : {0, 1, 2, 4, 16, 33, 64, 100, 512}) {
      for (const size_t numSegments : {0, 1, 2, 16, 32, 1024}) {
        EXPECT_TRUE(testInput(
                        utils,
                        gen,
                        randomSegmentedInput(gen, numSegments, maxLength),
                        loc)
                        .has_value());
      }
    }
  }
}

void testSpecificInputs(
    const SegmentedCopyByMaskTestUtils& utils,
    std::source_location loc = std::source_location::current()) {
  const std::vector<std::vector<int64_t>> inputs = {
      {},
      {0, 0},
      {0, 3, 0, 0},
      std::vector<int64_t>(40, 1),
      {64, 64},
      {2047},
      {4095},
      {8191},
  };
  std::mt19937 gen{0};
  for (const std::vector<int64_t>& segmentLengths : inputs) {
    const auto size = static_cast<size_t>(std::accumulate(
        segmentLengths.begin(), segmentLengths.end(), int64_t{0}));
    for (const uint8_t keep : {0, 1}) {
      EXPECT_TRUE(testInput(
                      utils,
                      gen,
                      {.segmentLengths = segmentLengths,
                       .mask = std::vector<uint8_t>(size, keep)},
                      loc)
                      .has_value());
    }
    for (int i = 0; i != 16; ++i) {
      EXPECT_TRUE(testInput(
                      utils,
                      gen,
                      {.segmentLengths = segmentLengths,
                       .mask = generateRandomMask(gen, size)},
                      loc)
                      .has_value());
    }
  }
}

bool runArbitraryInputTest(
    const SegmentedCopyByMaskTestUtils& utils,
    std::mt19937& gen,
    size_t numElements,
    std::span<const int64_t> segmentLengths,
    std::source_location loc = std::source_location::current()) {
  std::optional<bool> valid;
  for (const std::vector<uint8_t>& mask :
       {std::vector<uint8_t>(numElements, 1),
        std::vector<uint8_t>(numElements, 0),
        generateRandomMask(gen, numElements),
        generateRandomMask(gen, numElements),
        generateRandomMask(gen, numElements)}) {
    const bool maskValid =
        testInput(
            utils,
            gen,
            {.segmentLengths = {segmentLengths.begin(), segmentLengths.end()},
             .mask = mask},
            loc)
            .has_value();
    if (valid) {
      // sanity check
      expectEqual(maskValid, *valid, "valid", loc);
    }
    valid = maskValid;
  }
  return *valid;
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

TEST(SegmentedCopyByMaskKernelsTest, SpecificInputs) {
  const SegmentedCopyByMaskTestUtils utils;
  EXPECT_NO_THROW(testSpecificInputs(utils));
}

TEST(SegmentedCopyByMaskKernelsTest, InvalidInputs) {
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  const std::vector<std::pair<size_t, std::vector<int64_t>>> inputs = {
      {0, {1}},
      {0, {-1}},
      {0, {0, 1}},
      {3, {}},
      {3, {0, 0}},
      {3, {1, 1}},
      {3, {2, 2}},
      {3, {-1, 4}},
      {3, {4, -1}},
      {3, {4, 3}},
      {3, {3, -1}},
      {3, {2, -1, 2}},
      {3, {kMin}},
      {3, {kMax}},
      {3, {kMin, kMin, 3}},
      {3, {kMax, kMax, 5}},
      {3, {1, kMax, 2}},
      {3, {1, kMax, kMax, 4}},
      {3, {3, int64_t{1} << 32}},
      {3, {(int64_t{1} << 32) + 3}},
      {1000, {999}},
      {1000, {999, 0, 0}},
      {1000, {500, 501}},
      {1000, {600, -100, 500}},
      {1000, {kMax, kMax, 1002}},
      {1000, std::vector<int64_t>(999, 1)},
      {1000, std::vector<int64_t>(1001, 1)},
      {10000, {5000, 5001}},
  };
  const SegmentedCopyByMaskTestUtils utils;
  std::mt19937 gen{0};
  for (const auto& [numElements, segmentLengths] : inputs) {
    EXPECT_FALSE(
        runArbitraryInputTest(utils, gen, numElements, segmentLengths));
  }
}

// special case that doesn't get hit by random inputs
TEST(SegmentedCopyByMaskKernelsTest, InvalidInputMaskAtThePageEnd) {
  const SegmentedCopyByMaskTestUtils utils;
  constexpr size_t kSize = 64;
  TestAllocator allocator{std::byte{0xFF}};
  const TestAllocator::Allocation<uint64_t> elements =
      allocator.allocateOnTheHeap<uint64_t>(0, kSize);
  std::iota(elements.get(), elements.get() + kSize, uint64_t{1});
  const TestAllocator::Allocation<uint8_t> mask =
      allocator.allocateOnThePage<uint8_t>(GuardedPage::size() - kSize, kSize);
  std::fill_n(mask.get(), kSize, uint8_t{1});
  for (const std::vector<int64_t>& segmentLengths :
       {std::vector<int64_t>{kSize, 1},
        std::vector<int64_t>{kSize / 2, kSize / 2, 1}}) {
    EXPECT_FALSE(
        utils
            .test(
                {elements.get(), kSize},
                {reinterpret_cast<const bool*>(mask.get()), kSize},
                segmentLengths,
                {.elements =
                     [&](size_t n) {
                       return allocator.allocateOnTheHeap<uint64_t>(0, n);
                     },
                 .segmentLengths =
                     [&](size_t n) {
                       return allocator.allocateOnTheHeap<int64_t>(0, n);
                     },
                 .repoison = [] {}})
            .has_value());
  }
}

TEST(SegmentedCopyByMaskKernelsTest, RandomMostlyInvalidInputs) {
  const SegmentedCopyByMaskTestUtils utils;
  std::mt19937 gen{0};
  std::uniform_int_distribution<size_t> numElementsDist{0, 512};
  std::uniform_int_distribution<size_t> numSegmentsDist{0, 64};
  std::uniform_int_distribution<int64_t> lengthDist{-2, 32};
  for (int i = 0; i != 256; ++i) {
    std::vector<int64_t> segmentLengths(numSegmentsDist(gen));
    std::ranges::generate(segmentLengths, [&] { return lengthDist(gen); });
    const size_t numElements = numElementsDist(gen);
    (void)runArbitraryInputTest(utils, gen, numElements, segmentLengths);
  }
}

} // namespace
} // namespace fbgemm
