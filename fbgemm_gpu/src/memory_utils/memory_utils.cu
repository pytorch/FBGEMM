/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "fbgemm_gpu/utils/kernel_launcher.cuh"
#include "memory_utils_kernel.cuh"

namespace fbgemm_gpu {

namespace {

__global__ void copy_kernel(uint8_t* x, int x_size, int shared_mem_size) {
  // Create dynamically allocated shared memory array.
  extern __shared__ uint8_t shared_mem[];
  for (int i = 0; i < shared_mem_size && i < x_size; i++) {
    shared_mem[i] = x[i];
  }
}

} // namespace

void launch_copy_to_shared(
    uint8_t* data,
    int nbytes,
    int shared_mem_per_block,
    int multiprocessor_count,
    c10::cuda::CUDAStream stream) {
  FBGEMM_LAUNCH_KERNEL(
      (copy_kernel),
      multiprocessor_count,
      1,
      shared_mem_per_block,
      stream,
      data,
      nbytes,
      shared_mem_per_block);
}

} // namespace fbgemm_gpu
