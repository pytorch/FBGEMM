/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <type_traits>

#include "fbgemm/detail/Abi.h"

namespace fbgemm::detail {
namespace {

TEST(AbiTest, ConstAndNoexcept) {
  using Callback = AbiCallbackBase<int()>;
  using ConstCallback = AbiCallbackBase<int() const>;
  using NoexceptCallback = AbiCallbackBase<int() noexcept>;
  using ConstNoexceptCallback = AbiCallbackBase<int() const noexcept>;

  const auto f = [](const Callback& callback) { return callback(); };
  const auto f_const = [](const ConstCallback& callback) { return callback(); };
  const auto f_noexcept = [](const NoexceptCallback& callback) {
    return callback();
  };
  const auto f_const_noexcept = [](const ConstNoexceptCallback& callback) {
    return callback();
  };

  struct Callable {
    int operator()() noexcept {
      return 1;
    }
    int operator()() const noexcept {
      return 2;
    }
  };
  Callable callable;
  EXPECT_EQ(f(abiCallback<int()>(callable)), 1);
  EXPECT_EQ(f_const(abiCallback<int() const>(callable)), 2);
  EXPECT_EQ(f_noexcept(abiCallback<int() noexcept>(callable)), 1);
  EXPECT_EQ(f_const_noexcept(abiCallback<int() const noexcept>(callable)), 2);

  static_assert(!std::is_nothrow_invocable_v<const Callback&>);
  static_assert(std::is_nothrow_invocable_v<const NoexceptCallback&>);

  static_assert(!std::is_invocable_v<decltype(f_const), Callback>);
  static_assert(!std::is_invocable_v<decltype(f_noexcept), Callback>);
  static_assert(
      !std::is_invocable_v<decltype(f_const_noexcept), ConstCallback>);
  static_assert(
      !std::is_invocable_v<decltype(f_const_noexcept), NoexceptCallback>);
}

TEST(AbiTest, AcceptsAllKindsOfCallables) {
  const auto f = [](const AbiCallbackBase<int()>& callback) {
    return callback();
  };

  int calls = 0;
  const auto count = [&calls] { return ++calls; };
  EXPECT_EQ(f(abiCallback<int()>(count)), 1);
  EXPECT_EQ(f(abiCallback<int()>([&calls] { return ++calls; })), 2);

  auto counter = [n = 0]() mutable { return ++n; };
  EXPECT_EQ(f(abiCallback<int()>(counter)), 1);
  EXPECT_EQ(counter(), 2);

  struct Callable {
    int operator()() const {
      return 3;
    }
  };
  const Callable callable;
  EXPECT_EQ(f(abiCallback<int()>(callable)), 3);

  int (*const one)() = [] { return 1; };
  EXPECT_EQ(f(abiCallback<int()>(one)), 1);
  EXPECT_EQ(f(abiCallback<int()>(*one)), 1);

  struct Point {
    int x;

    int getX() const {
      return x;
    }
  };
  const Point point{.x = 4};
  const auto getX = &Point::getX;
  const auto x = &Point::x;
  EXPECT_EQ(abiCallback<int(const Point&)>(getX)(point), 4);
  EXPECT_EQ(abiCallback<const int&(const Point&)>(x)(point), 4);
}

} // namespace
} // namespace fbgemm::detail
