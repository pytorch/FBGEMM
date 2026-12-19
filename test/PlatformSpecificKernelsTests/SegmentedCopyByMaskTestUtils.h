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
#include <functional>
#include <optional>
#include <source_location>
#include <span>
#include <utility>
#include <vector>

#include "src/PlatformSpecificKernelsDispatch.h" // @manual
#include "test/TestAllocator.h" // @manual

namespace fbgemm {

struct SegmentedCopyByMaskTestUtils {
  using Output = std::pair<std::vector<uint64_t>, std::vector<int64_t>>;

  struct Allocate {
    std::function<TestAllocator::Allocation<uint64_t>(size_t)> elements;
    std::function<TestAllocator::Allocation<int64_t>(size_t)> segmentLengths;
    std::function<void()> repoison;
  };

  std::vector<const detail::PlatformSpecificKernels*> kernels =
      supportedPlatformKernels();

  std::optional<Output> test(
      std::span<const uint64_t> elements,
      std::span<const bool> mask,
      std::span<const int64_t> segmentLengths,
      const Allocate& allocate,
      std::source_location loc = std::source_location::current()) const;
};

} // namespace fbgemm
