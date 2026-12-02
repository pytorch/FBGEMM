/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "fbgemm/Utils.h"

namespace fbgemm {
namespace {

template <std::size_t N>
concept HasUintN = requires { typename uint_n_t<N>; };

TEST(UtilsTest, IsOneOf) {
  static_assert(is_one_of<int, char, int>);
  static_assert(!is_one_of<long, char, int>);
}

TEST(UtilsTest, UintN) {
  static_assert(std::is_same_v<uint_n_t<1>, std::uint8_t>);
  static_assert(std::is_same_v<uint_n_t<2>, std::uint16_t>);
  static_assert(std::is_same_v<uint_n_t<4>, std::uint32_t>);
  static_assert(std::is_same_v<uint_n_t<8>, std::uint64_t>);
  static_assert(!HasUintN<3>);
  static_assert(!HasUintN<16>);
}

} // namespace
} // namespace fbgemm
