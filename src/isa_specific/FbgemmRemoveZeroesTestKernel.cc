/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "./PlatformSpecificKernelsIsa.h"

#if FBGEMM_EVE_ENABLED
#include <eve/module/algo.hpp>
#endif

namespace fbgemm::FBGEMM_SIMD_NAMESPACE {

#if FBGEMM_SIMD_IN(ref)
size_t Kernels::RemoveZeroesTestKernel(int32_t* data, size_t size)
    const noexcept {
  size_t kept = 0;
  for (size_t i = 0; i != size; ++i) {
    if (data[i] != 0) {
      data[kept] = data[i];
      ++kept;
    }
  }
  return kept;
}
#endif

#if FBGEMM_EVE_ENABLED && \
    FBGEMM_SIMD_IN(avx2, avx2_bmi, avx512_256, avx512, neon, sve128)
size_t Kernels::RemoveZeroesTestKernel(int32_t* data, size_t size)
    const noexcept {
  int32_t* const end =
      eve::algo::remove(eve::algo::as_range(data, data + size), 0);
  return static_cast<size_t>(end - data);
}
#endif

} // namespace fbgemm::FBGEMM_SIMD_NAMESPACE
