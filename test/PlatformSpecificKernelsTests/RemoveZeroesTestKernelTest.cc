/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

#include "src/PlatformSpecificKernels.h" // @manual

namespace fbgemm {
namespace {

TEST(RemoveZeroesTestKernelTest, RemovesZeroes) {
  const std::vector<int32_t> input{0, 1, 2, 0, 0, 3, 4,  5,  0,  6,
                                   7, 0, 8, 9, 0, 0, 10, 11, 12, 0};
  std::vector<int32_t> expected = input;
  std::erase(expected, 0);
  for (const PlatformSpecificKernels* kernels : supportedPlatformKernels()) {
    std::vector<int32_t> data = input;
    data.resize(kernels->RemoveZeroesTestKernel(data.data(), data.size()));
    EXPECT_EQ(data, expected) << kernels->name();
  }
}

} // namespace
} // namespace fbgemm
