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
#include <limits>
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

TEST(UtilsTest, IsValidLength) {
  constexpr auto kMaxLength =
      static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
  static_assert(isValidLength(0, 0));
  static_assert(isValidLength(3, 3));
  static_assert(!isValidLength(4, 3));
  static_assert(!isValidLength(-1, 3));
  static_assert(isValidLength(std::numeric_limits<int64_t>::max(), kMaxLength));
  static_assert(
      !isValidLength(std::numeric_limits<int64_t>::min(), kMaxLength));
  static_assert(
      !isValidLength(std::numeric_limits<int32_t>::min(), kMaxLength));
  static_assert(isValidLength(uint32_t{3}, 3));
  static_assert(!isValidLength(uint32_t{4}, 3));
}

} // namespace
} // namespace fbgemm
