/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "./PlatformSpecificKernelsIsa.h"

#if FBGEMM_SIMD_IN(sve128) && defined(__linux__)

#include <cstdlib>

#include <sys/prctl.h>

namespace fbgemm::FBGEMM_SIMD_NAMESPACE {

int Kernels::PlatformGuard::forceExpectedLength() noexcept {
  constexpr int kBytes = __ARM_FEATURE_SVE_BITS / 8;
  const int previousSveConfig = prctl(PR_SVE_GET_VL);
  if ((prctl(PR_SVE_SET_VL, kBytes) & PR_SVE_VL_LEN_MASK) != kBytes) {
    std::abort();
  }
  return previousSveConfig;
}

void Kernels::PlatformGuard::onLengthMismatch(int previousSveConfig) noexcept {
  prctl(PR_SVE_SET_VL, previousSveConfig);
  initializePlatformDispatch(/*force=*/true);
}

} // namespace fbgemm::FBGEMM_SIMD_NAMESPACE

#endif
