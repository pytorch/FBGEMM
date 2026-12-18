/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <c10/util/Exception.h>

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <system_error>

namespace fbgemm_gpu {

// CUDA's grid.y limit.
inline constexpr uint32_t kMaxNobagRowSplits = 65535;

enum class NobagRowSplitsStatus {
  // Unset or empty: 1, the original launch.
  kDefault,
  // An integer in [1, kMaxNobagRowSplits], used as written.
  kOk,
  // An integer outside [1, kMaxNobagRowSplits], including values beyond
  // int64: clamped to the nearer bound.
  kClamped,
  // Anything else ("256oops", " 256", "+256", "abc", "-"): 1.
  kMalformed,
};

struct NobagRowSplits {
  uint32_t value;
  NobagRowSplitsStatus status;
};

// Parses a FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS value. The accepted syntax is an
// optional '-' followed by decimal digits and nothing else: no surrounding
// whitespace, no '+'. The range check runs in 64 bits, and a digit string too
// long for int64 still clamps by its sign.
inline NobagRowSplits parse_nobag_row_splits(const char* raw) noexcept {
  if (raw == nullptr || *raw == '\0') {
    return {1, NobagRowSplitsStatus::kDefault};
  }
  const char* const end = raw + std::strlen(raw);
  int64_t parsed = 0;
  const auto [ptr, ec] = std::from_chars(raw, end, parsed);
  if (ptr != end ||
      (ec != std::errc{} && ec != std::errc::result_out_of_range)) {
    return {1, NobagRowSplitsStatus::kMalformed};
  }
  if (ec == std::errc::result_out_of_range) {
    return {
        *raw == '-' ? uint32_t{1} : kMaxNobagRowSplits,
        NobagRowSplitsStatus::kClamped};
  }
  if (parsed < 1) {
    return {1, NobagRowSplitsStatus::kClamped};
  }
  if (parsed > static_cast<int64_t>(kMaxNobagRowSplits)) {
    return {kMaxNobagRowSplits, NobagRowSplitsStatus::kClamped};
  }
  return {static_cast<uint32_t>(parsed), NobagRowSplitsStatus::kOk};
}

// FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS: grid.y slices per nobag sequence, parsed by
// parse_nobag_row_splits. A value that is not used as written warns. Read once
// per process.
//
// ROCm always gets 1, with a warning if a larger value was requested: the split
// has never run on an AMD GPU.
inline uint32_t nobag_l_split() {
  static const uint32_t value = [] {
    const auto* const raw = std::getenv("FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS");
    const NobagRowSplits parsed = parse_nobag_row_splits(raw);
    if (parsed.status == NobagRowSplitsStatus::kMalformed) {
      TORCH_WARN(
          "FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS=\"",
          raw,
          "\" is not an integer, so the nbit inference TBE nobag kernel uses "
          "the original unsplit launch (FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS=1).");
    } else if (parsed.status == NobagRowSplitsStatus::kClamped) {
      TORCH_WARN(
          "FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS=",
          raw,
          " is outside [1, ",
          kMaxNobagRowSplits,
          "]; using ",
          parsed.value,
          ".");
    }
#if defined(USE_ROCM)
    if (parsed.value > 1) {
      TORCH_WARN(
          "FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS=",
          raw,
          " is IGNORED on ROCm: the nobag row split is not validated on AMD GPUs, "
          "so the nbit inference TBE nobag kernel uses the original unsplit "
          "launch (FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS=1).");
      return uint32_t{1};
    }
#endif
    return parsed.value;
  }();
  return value;
}

} // namespace fbgemm_gpu
