/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <functional>
#include <type_traits>
#include <utility>

#include "fbgemm/FbgemmBuild.h"

namespace fbgemm {

namespace detail {

template <typename Stripped, bool Const, bool Noexcept>
struct AbiSignatureFacts {
  using StrippedSignature = Stripped;
  static constexpr bool kConst = Const;
  static constexpr bool kNoexcept = Noexcept;
};

template <typename Signature>
struct AbiSignature;

template <typename Ret, typename... Args>
struct AbiSignature<Ret(Args...)>
    : AbiSignatureFacts<Ret(Args...), /*Const=*/false, /*Noexcept=*/false> {};

template <typename Ret, typename... Args>
struct AbiSignature<Ret(Args...) noexcept>
    : AbiSignatureFacts<Ret(Args...), /*Const=*/false, /*Noexcept=*/true> {};

template <typename Ret, typename... Args>
struct AbiSignature<Ret(Args...) const>
    : AbiSignatureFacts<Ret(Args...), /*Const=*/true, /*Noexcept=*/false> {};

template <typename Ret, typename... Args>
struct AbiSignature<Ret(Args...) const noexcept>
    : AbiSignatureFacts<Ret(Args...), /*Const=*/true, /*Noexcept=*/true> {};

} // namespace detail

// AbiCallback - a utility that allows to pass a reference to a callable
// through an abi boundary (to different compiler flags) safely.
template <
    typename Signature,
    typename = typename detail::AbiSignature<Signature>::StrippedSignature>
class AbiCallbackBase;

template <typename Signature, typename Ret, typename... Args>
class AbiCallbackBase<Signature, Ret(Args...)> {
 public:
  virtual Ret operator()(Args... args) const
      noexcept(detail::AbiSignature<Signature>::kNoexcept) = 0;

 protected:
  ~AbiCallbackBase() = default;
};

inline namespace FBGEMM_ABI_NAMESPACE {

template <
    typename Signature,
    typename F,
    typename = typename detail::AbiSignature<Signature>::StrippedSignature>
class AbiCallback;

template <typename Signature, typename F, typename Ret, typename... Args>
class AbiCallback<Signature, F, Ret(Args...)> final
    : public AbiCallbackBase<Signature> {
  using Traits = detail::AbiSignature<Signature>;
  using Callable = std::conditional_t<Traits::kConst, const F, F>;

  static_assert(
      Traits::kNoexcept ? std::is_nothrow_invocable_r_v<Ret, Callable&, Args...>
                        : std::is_invocable_r_v<Ret, Callable&, Args...>);
  static_assert(
      !std::is_reference_v<Ret> ||
      std::is_reference_v<std::invoke_result_t<Callable&, Args...>>);

 public:
  explicit AbiCallback(Callable& f FBGEMM_LIFETIMEBOUND) : f_(f) {}

  Ret operator()(Args... args) const noexcept(Traits::kNoexcept) final {
    return static_cast<Ret>(std::invoke(f_, std::forward<Args>(args)...));
  }

 private:
  Callable& f_;
};

template <typename Signature, typename F>
AbiCallback<Signature, std::remove_reference_t<F>> abiCallback(
    F&& f FBGEMM_LIFETIMEBOUND) {
  return AbiCallback<Signature, std::remove_reference_t<F>>(f);
}

} // namespace FBGEMM_ABI_NAMESPACE

} // namespace fbgemm
