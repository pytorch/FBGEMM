/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <source_location>
#include <span>
#include <vector>

#include "src/PlatformSpecificKernelsDispatch.h" // @manual

namespace fbgemm {

struct CountTrueTestUtils {
  std::vector<const detail::PlatformSpecificKernels*> kernels =
      supportedPlatformKernels();

  size_t test(
      std::span<const bool> mask,
      std::source_location loc = std::source_location::current()) const;
};

} // namespace fbgemm
