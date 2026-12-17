/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <c10/util/Exception.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace fbgemm_gpu {

// FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS: grid.y slices per nobag sequence, clamped
// to [1, 65535] (CUDA's grid.y limit). Unset means 1, the original launch.
// Read once per process.
//
// ROCm always gets 1, with a warning if a larger value was requested: the split
// has never run on an AMD GPU.
inline uint32_t nobag_l_split() {
  static const uint32_t value = [] {
    const auto* const raw = std::getenv("FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS");
    const int parsed = raw ? std::atoi(raw) : 1;
    const auto requested = static_cast<uint32_t>(std::clamp(parsed, 1, 65535));
#if defined(USE_ROCM)
    if (requested > 1) {
      TORCH_WARN(
          "FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS=",
          raw,
          " is IGNORED on ROCm: the nobag row split is not validated on AMD GPUs, "
          "so the nbit inference TBE nobag kernel uses the original unsplit "
          "launch (FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS=1).");
      return uint32_t{1};
    }
#endif
    return requested;
  }();
  return value;
}

} // namespace fbgemm_gpu
