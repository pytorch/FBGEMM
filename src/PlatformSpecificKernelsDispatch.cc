/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#define FBGEMM_EXPORTS
#include "./PlatformSpecificKernelsDispatch.h"

#include <stdexcept>

#include <cpuinfo.h>

#include "fbgemm/Utils.h"

namespace fbgemm {

#if defined(FBGEMM_PLATFORM_KERNELS_AVX2_BMI) && \
    !defined(FBGEMM_PLATFORM_KERNELS_AVX2)
#error "avx2_bmi derives from avx2, which isn't built"
#endif
#if defined(FBGEMM_PLATFORM_KERNELS_AVX512_256) && \
    !defined(FBGEMM_PLATFORM_KERNELS_AVX2_BMI)
#error "avx512_256 derives from avx2_bmi, which isn't built"
#endif
#if defined(FBGEMM_PLATFORM_KERNELS_AVX512_256_BF16) && \
    !defined(FBGEMM_PLATFORM_KERNELS_AVX512_256)
#error "avx512_256_bf16 derives from avx512_256, which isn't built"
#endif
#if defined(FBGEMM_PLATFORM_KERNELS_AVX512) && \
    !defined(FBGEMM_PLATFORM_KERNELS_AVX512_256)
#error "avx512 derives from avx512_256, which isn't built"
#endif
#if defined(FBGEMM_PLATFORM_KERNELS_AVX512_BF16) && \
    !defined(FBGEMM_PLATFORM_KERNELS_AVX512)
#error "avx512_bf16 derives from avx512, which isn't built"
#endif
#if defined(FBGEMM_PLATFORM_KERNELS_SVE128) && \
    !defined(FBGEMM_PLATFORM_KERNELS_NEON)
#error "sve128 derives from neon, which isn't built"
#endif

std::vector<const detail::PlatformSpecificKernels*> supportedPlatformKernels() {
  if (!cpuinfo_initialize()) {
    throw std::runtime_error("Failed to initialize cpuinfo!");
  }
  std::vector<const detail::PlatformSpecificKernels*> res{&ref::kernels()};
#if CPUINFO_ARCH_X86 || CPUINFO_ARCH_X86_64
  using enum inst_set_t;
  const inst_set_t isa = fbgemmInstructionSet();
  const bool allow_avx512_bf16 = isa == avx512_vnni;
  const bool allow_avx512 = allow_avx512_bf16 || isa == avx512;
  const bool allow_avx512_256_bf16 =
      allow_avx512_bf16 || isa == avx512_vnni_ymm;
  const bool allow_avx512_256 =
      allow_avx512 || allow_avx512_256_bf16 || isa == avx512_ymm;
  [[maybe_unused]] const bool allow_avx2 = allow_avx512_256 || isa == avx2;
#ifdef FBGEMM_PLATFORM_KERNELS_AVX2
  if (allow_avx2 && fbgemmHasAvx2Support()) {
    res.push_back(&avx2::kernels());
  }
#endif
#ifdef FBGEMM_PLATFORM_KERNELS_AVX2_BMI
  if (allow_avx2 && fbgemmHasAvx2Support() && fbgemmHasFastBmi2()) {
    res.push_back(&avx2_bmi::kernels());
  }
#endif
#ifdef FBGEMM_PLATFORM_KERNELS_AVX512_256
  if (allow_avx512_256 && fbgemmHasAvx512Support()) {
    res.push_back(&avx512_256::kernels());
  }
#endif
#ifdef FBGEMM_PLATFORM_KERNELS_AVX512_256_BF16
  if (allow_avx512_256_bf16 && fbgemmHasAvx512Support() &&
      fbgemmHasAvx512Bf16Support()) {
    res.push_back(&avx512_256_bf16::kernels());
  }
#endif
#ifdef FBGEMM_PLATFORM_KERNELS_AVX512
  if (allow_avx512 && fbgemmHasAvx512Support()) {
    res.push_back(&avx512::kernels());
  }
#endif
#ifdef FBGEMM_PLATFORM_KERNELS_AVX512_BF16
  if (allow_avx512_bf16 && fbgemmHasAvx512Support() &&
      fbgemmHasAvx512Bf16Support()) {
    res.push_back(&avx512_bf16::kernels());
  }
#endif
#elif CPUINFO_ARCH_ARM64
#ifdef FBGEMM_PLATFORM_KERNELS_NEON
  if (cpuinfo_has_arm_neon()) {
    res.push_back(&neon::kernels());
  }
#endif
#ifdef FBGEMM_PLATFORM_KERNELS_SVE128
  if (cpuinfo_has_arm_sve2() && volatileSvcntb() == 16) {
    res.push_back(&sve128::kernels());
  }
#endif
#endif
  return res;
}

namespace {

struct SelectingKernels final : detail::PlatformSpecificKernels {
  std::string_view name() const noexcept override {
    initializePlatformDispatch();
    return detail::platformSpecificKernels().name();
  }

  void BFloat16ToFloat32(const bfloat16* src, float* dst, size_t size)
      const noexcept override {
    initializePlatformDispatch();
    detail::platformSpecificKernels().BFloat16ToFloat32(src, dst, size);
  }

  void Float32ToBFloat16(const float* src, bfloat16* dst, size_t size)
      const noexcept override {
    initializePlatformDispatch();
    detail::platformSpecificKernels().Float32ToBFloat16(src, dst, size);
  }

  void Float16ToFloat32(const float16* src, float* dst, size_t size)
      const noexcept override {
    initializePlatformDispatch();
    detail::platformSpecificKernels().Float16ToFloat32(src, dst, size);
  }

  void Float32ToFloat16(const float* src, float16* dst, size_t size)
      const noexcept override {
    initializePlatformDispatch();
    detail::platformSpecificKernels().Float32ToFloat16(src, dst, size);
  }

  void Float32ToFloat16Clipping(const float* src, float16* dst, size_t size)
      const noexcept override {
    initializePlatformDispatch();
    detail::platformSpecificKernels().Float32ToFloat16Clipping(src, dst, size);
  }

  size_t CountTrue(const bool* mask, size_t size) const noexcept override {
    initializePlatformDispatch();
    return detail::platformSpecificKernels().CountTrue(mask, size);
  }

  SegmentedCopyByMaskOutputSizes SegmentedCopyByMask(
      const SegmentedCopyByMaskArgs<uint64_t, int64_t>& args) const override {
    initializePlatformDispatch();
    return detail::platformSpecificKernels().SegmentedCopyByMask(args);
  }
};

constinit SelectingKernels defaultKernels;

} // namespace

constinit std::atomic<const detail::PlatformSpecificKernels*>
    detail::platformSpecificKernelsPtr{&defaultKernels};

void initializePlatformDispatch(bool force) noexcept {
  const detail::PlatformSpecificKernels* selected =
      []() -> const detail::PlatformSpecificKernels* {
    try {
      return supportedPlatformKernels().back();
    } catch (...) {
      return &ref::kernels();
    }
  }();
  if (force) {
    detail::platformSpecificKernelsPtr.store(
        selected, std::memory_order_relaxed);
    return;
  }
  const detail::PlatformSpecificKernels* expected = &defaultKernels;
  detail::platformSpecificKernelsPtr.compare_exchange_strong(
      expected, selected, std::memory_order_relaxed);
}

} // namespace fbgemm
