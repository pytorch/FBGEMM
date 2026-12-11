/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "fbgemm/Abi.h"
#include "fbgemm/FbgemmBuild.h"
#include "fbgemm/Types.h"

namespace fbgemm {

struct SegmentedCopyByMaskOutputSizes {
  size_t elements = 0;
  size_t segmentLengths = 0;
  bool invalidInput = false;
};

struct PlatformSpecificKernels {
  PlatformSpecificKernels(const PlatformSpecificKernels&) = delete;
  PlatformSpecificKernels(PlatformSpecificKernels&&) = delete;
  PlatformSpecificKernels& operator=(const PlatformSpecificKernels&) = delete;
  PlatformSpecificKernels& operator=(PlatformSpecificKernels&&) = delete;

  virtual std::string_view name() const noexcept = 0;

  virtual void BFloat16ToFloat32(const bfloat16* src, float* dst, size_t size)
      const noexcept = 0;

  virtual void Float32ToBFloat16(const float* src, bfloat16* dst, size_t size)
      const noexcept = 0;

  virtual void Float16ToFloat32(const float16* src, float* dst, size_t size)
      const noexcept = 0;

  virtual void Float32ToFloat16(const float* src, float16* dst, size_t size)
      const noexcept = 0;

  virtual void Float32ToFloat16Clipping(
      const float* src,
      float16* dst,
      size_t size) const noexcept = 0;

  virtual size_t CountTrue(const bool* mask, size_t size) const noexcept = 0;

  template <typename T, typename Index>
  struct SegmentedCopyByMaskArgs {
    size_t numElements; // same for elements and mask
    const T* elements;
    const bool* mask;
    size_t numSegments;
    const Index* segmentLengths;
    // Both callbacks might overallocate by a small amount if it's reasonable
    // for the algorithm. The algorithm returns the sizes it actually used.
    const AbiCallbackBase<T*(size_t)>& allocateElements;
    const AbiCallbackBase<Index*(size_t)>& allocateSegmentLengths;
  };

  virtual SegmentedCopyByMaskOutputSizes SegmentedCopyByMask(
      const SegmentedCopyByMaskArgs<uint64_t, int64_t>& args) const = 0;

  virtual size_t RemoveZeroesTestKernel(int32_t* data, size_t size)
      const noexcept = 0;

 protected:
  constexpr PlatformSpecificKernels() = default;
  ~PlatformSpecificKernels() = default;
};

extern FBGEMM_API constinit std::atomic<const PlatformSpecificKernels*>
    platformSpecificKernels;

inline const PlatformSpecificKernels& platformKernels() noexcept {
  return *platformSpecificKernels.load(std::memory_order_relaxed);
}

} // namespace fbgemm
