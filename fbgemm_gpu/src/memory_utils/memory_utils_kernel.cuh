/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace fbgemm_gpu {

void launch_copy_to_shared(
    uint8_t* data,
    int nbytes,
    int shared_mem_per_block,
    int multiprocessor_count,
    c10::cuda::CUDAStream stream);

} // namespace fbgemm_gpu
