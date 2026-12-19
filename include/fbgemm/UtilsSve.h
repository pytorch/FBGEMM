/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>

#include "./FbgemmBuild.h" // @manual

#ifdef __aarch64__
namespace fbgemm::inline FBGEMM_ABI_NAMESPACE {

// Like svcntb(), but the compiler is not allowed to replace it with a
// constant even if the compiler flags specify the length.
__attribute__((target("+sve"))) inline std::uint64_t volatileSvcntb() noexcept {
  std::uint64_t bytes = 0;
  asm volatile("rdvl %0, #1" : "=r"(bytes));
  return bytes;
}

} // namespace fbgemm::inline FBGEMM_ABI_NAMESPACE
#endif
