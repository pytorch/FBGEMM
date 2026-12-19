/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "test/PlatformSpecificKernelsTests/CountTrueTestUtils.h" // @manual

#include <algorithm>
#include <string>

#include "test/PlatformSpecificKernelsTests/PlatformSpecificKernelsTestUtils.h" // @manual

namespace fbgemm {

size_t CountTrueTestUtils::test(
    std::span<const bool> mask,
    std::source_location loc) const {
  const auto expected = static_cast<size_t>(std::ranges::count(mask, true));
  for (const detail::PlatformSpecificKernels* kernel : kernels) {
    expectEqual(
        kernel->CountTrue(mask.data(), mask.size()),
        expected,
        std::string(kernel->name()) + " vs std::ranges::count",
        loc);
  }
  return expected;
}

} // namespace fbgemm
