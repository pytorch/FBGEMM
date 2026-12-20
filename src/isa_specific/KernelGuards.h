/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>

#include "fbgemm/UtilsSve.h"

namespace fbgemm::FBGEMM_SIMD_NAMESPACE {

#if FBGEMM_SIMD_IN(sve128) && defined(__linux__)

class Kernels::PlatformGuard {
 public:
  PlatformGuard() noexcept {
    if (volatileSvcntb() != __ARM_FEATURE_SVE_BITS / 8) [[unlikely]] {
      previousSveConfig_ = forceExpectedLength();
    }
  }

  ~PlatformGuard() {
    if (previousSveConfig_ != 0) [[unlikely]] {
      onLengthMismatch(previousSveConfig_);
    }
  }

  PlatformGuard(PlatformGuard&&) = delete;
  PlatformGuard& operator=(PlatformGuard&&) = delete;

 private:
  static int forceExpectedLength() noexcept;
  static void onLengthMismatch(int previousSveConfig) noexcept;

  int previousSveConfig_ = 0;
};

#else

class [[maybe_unused]] Kernels::PlatformGuard {};

#endif

} // namespace fbgemm::FBGEMM_SIMD_NAMESPACE
