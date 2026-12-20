/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "fbgemm/FbgemmBuild.h"

// Arm compilers don't support enabling a single feature (there is no -msve2).
// You can only override -march as a whole, which can set it to an older
// architecture instead of adding capabilities. So the build system can opt out
// of our -march, and SVE2 may end up not enabled through no fault of the build.
// We accommodate that instead of reporting a misconfiguration: sve128 overrides
// nothing and gets neon's kernels.
#if defined(FBGEMM_SIMD_SVE128) && !defined(__ARM_FEATURE_SVE2)
#define FBGEMM_SIMD_DISABLED sve128
#endif

#if defined(FBGEMM_DISABLE_EVE) ||                                 \
    (defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 13) || \
    (defined(__clang__) && !defined(__apple_build_version__) &&    \
     __clang_major__ < 16)
#define FBGEMM_EVE_ENABLED 0
#else
#define FBGEMM_EVE_ENABLED 1
#endif

#undef EVE_USE_BMI_ON_AVX2
#ifdef FBGEMM_USE_BMI_ON_AVX2
#define EVE_USE_BMI_ON_AVX2
#endif

#ifndef FBGEMM_PREFERRED_VECTOR_WIDTH
#define EVE_AVX512_DEFAULT_64_BYTES
#elif FBGEMM_PREFERRED_VECTOR_WIDTH != 256
#error \
    "Update eve's register width (EVE_AVX512_DEFAULT_64_BYTES) for this FBGEMM_PREFERRED_VECTOR_WIDTH"
#endif

#ifndef FBGEMM_SIMD_DISABLED
#include "./PlatformConfigValidation.h"
#endif

#ifndef FBGEMM_SIMD_NAMESPACE
#error "Define FBGEMM_SIMD_<ISA> before including"
#endif
