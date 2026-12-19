/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <vector>

#include <gtest/gtest.h>

#include "src/PlatformSpecificKernelsDispatch.h" // @manual

namespace fbgemm {
namespace {

const detail::PlatformSpecificKernels& initialKernels =
    detail::platformSpecificKernels();

TEST(PlatformSpecificKernelsFirstCallTest, SelectsOnFirstCall) {
  const std::vector<const detail::PlatformSpecificKernels*> supported =
      supportedPlatformKernels();
  ASSERT_EQ(std::ranges::find(supported, &initialKernels), supported.end());
  EXPECT_EQ(initialKernels.name(), supported.back()->name());
  EXPECT_EQ(&detail::platformSpecificKernels(), supported.back());
}

} // namespace
} // namespace fbgemm
