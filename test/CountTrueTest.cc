/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <span>
#include <vector>

#include "fbgemm/FbgemmCountTrue.h"

namespace fbgemm {
namespace {

size_t countTrueOf(const std::vector<uint8_t>& mask) {
  return countTrue(
      std::span{reinterpret_cast<const bool*>(mask.data()), mask.size()});
}

TEST(CountTrueTest, Basic) {
  EXPECT_EQ(countTrueOf({}), size_t{0});
  EXPECT_EQ(countTrueOf({0, 0, 0}), size_t{0});
  EXPECT_EQ(countTrueOf({1, 1, 1}), size_t{3});
  EXPECT_EQ(countTrueOf({1, 0, 1, 1, 0, 1}), size_t{4});
  EXPECT_EQ(countTrueOf(std::vector<uint8_t>(100000, 1)), size_t{100000});
}

} // namespace
} // namespace fbgemm
