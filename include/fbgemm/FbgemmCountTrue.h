/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <span>

#include "fbgemm/detail/PlatformSpecificKernels.h"

namespace fbgemm {

inline size_t countTrue(std::span<const bool> mask) noexcept {
  return detail::platformSpecificKernels().CountTrue(mask.data(), mask.size());
}

} // namespace fbgemm
