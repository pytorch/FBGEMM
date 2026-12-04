/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <source_location>
#include <span>
#include <utility>
#include <vector>

#include "src/PlatformSpecificKernels.h" // @manual

namespace fbgemm {

struct SegmentedCopyByMaskTestUtils {
  struct OutputOffsets {
    size_t elements = 0;
    size_t segmentLengths = 0;
  };

  std::vector<const PlatformSpecificKernels*> kernels =
      supportedPlatformKernels();

  std::pair<std::vector<uint64_t>, std::vector<int64_t>> test(
      std::span<const uint64_t> elements,
      std::span<const bool> mask,
      std::span<const int64_t> segmentLengths,
      OutputOffsets outputOffsets,
      std::source_location loc = std::source_location::current()) const;
};

} // namespace fbgemm
