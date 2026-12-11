/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

#include "fbgemm_gpu/utils/masked_select_jagged_1d_ignoring_contract_violations.h"

namespace fbgemm_gpu::utils {
namespace {

// logic doesn't depend on the element type
template <typename Index>
struct TestCase {
  size_t numValues;
  std::vector<Index> lengths;
  std::vector<uint8_t> mask;
  std::vector<std::vector<int64_t>> expected;
};

template <typename Index>
void runTestCase(const TestCase<Index>& testCase) {
  std::vector<int64_t> values(testCase.numValues);
  std::iota(values.begin(), values.end(), 0);
  const std::span<const bool> mask(
      reinterpret_cast<const bool*>(testCase.mask.data()),
      testCase.mask.size());

  std::vector<int64_t> maskedValues;
  std::vector<Index> maskedLengths;
  masked_select_jagged_1d_ignoring_contract_violations(
      std::span<const int64_t>(values),
      mask,
      std::span<const Index>(testCase.lengths),
      [&](size_t size) {
        maskedValues.resize(size);
        return maskedValues.data();
      },
      [&](size_t size) {
        maskedLengths.resize(size);
        return maskedLengths.data();
      });

  std::vector<int64_t> expectedValues;
  std::vector<Index> expectedLengths;
  for (const auto& row : testCase.expected) {
    expectedValues.insert(expectedValues.end(), row.begin(), row.end());
    expectedLengths.push_back(static_cast<Index>(row.size()));
  }
  EXPECT_EQ(maskedValues, expectedValues);
  EXPECT_EQ(maskedLengths, expectedLengths);
}

template <typename Index>
void runTestCases(const std::vector<TestCase<Index>>& testCases) {
  for (size_t i = 0; i != testCases.size(); ++i) {
    SCOPED_TRACE(i);
    runTestCase(testCases[i]);
  }
}

template <typename Index>
std::vector<TestCase<Index>> commonTestCases() {
  constexpr Index kMin = std::numeric_limits<Index>::min();
  constexpr Index kMax = std::numeric_limits<Index>::max();
  const std::vector<uint8_t> mask = {1, 0, 1, 1, 0, 1};
  return {
      // valid
      {6, {2, 0, 4}, mask, {{0}, {}, {2, 3, 5}}},
      // lengths short of the elements
      {6, {2, 2}, mask, {{0}, {2, 3}}},
      {6, {}, mask, {}},
      // lengths past the end
      {6, {4, 3, 2}, mask, {{0, 2, 3}, {5}, {}}},
      {6, {1, kMax, 1}, mask, {{0}, {2, 3, 5}, {}}},
      // negative lengths
      {6, {2, -1, kMin, 2}, mask, {{0}, {}, {}, {2, 3}}},
      // short mask
      {6, {2, 4}, {1, 1, 1}, {{0, 1}, {2}}},
      {6, {6}, {}, {{}}},
      // short values
      {3, {2, 4}, mask, {{0}, {2}}},
      // long mask
      {4, {4}, mask, {{0, 2, 3}}},
  };
}

TEST(MaskedSelectJagged1dIgnoringContractViolationsTest, Int32Lengths) {
  runTestCases(commonTestCases<int32_t>());
}

TEST(MaskedSelectJagged1dIgnoringContractViolationsTest, Int64Lengths) {
  runTestCases(commonTestCases<int64_t>());
}

TEST(
    MaskedSelectJagged1dIgnoringContractViolationsTest,
    Int64LengthsOutsideInt32) {
  constexpr int64_t k2To32 = int64_t{1} << 32;
  const std::vector<uint8_t> mask = {1, 0, 1, 1, 0, 1};
  runTestCases<int64_t>({
      {6, {1, k2To32 + 1, 1}, mask, {{0}, {2, 3, 5}, {}}},
      {6, {2, -k2To32 + 1, 2}, mask, {{0}, {}, {2, 3}}},
  });
}

} // namespace
} // namespace fbgemm_gpu::utils
