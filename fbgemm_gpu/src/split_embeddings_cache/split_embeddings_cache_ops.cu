/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "common.cuh"

namespace {

TORCH_LIBRARY_FRAGMENT(fbgemm, m) {
  DISPATCH_TO_CUDA("linearize_cache_indices", linearize_cache_indices_cuda);
  DISPATCH_TO_CUDA(
      "linearize_cache_indices_from_row_idx",
      linearize_cache_indices_from_row_idx_cuda);
  DISPATCH_TO_CUDA("lru_cache_populate", lru_cache_populate_cuda);
  DISPATCH_TO_CUDA("lru_cache_populate_byte", lru_cache_populate_byte_cuda);
  DISPATCH_TO_CUDA(
      "direct_mapped_lru_cache_populate_byte",
      direct_mapped_lru_cache_populate_byte_cuda);
  DISPATCH_TO_CUDA("lfu_cache_populate", lfu_cache_populate_cuda);
  DISPATCH_TO_CUDA("lfu_cache_populate_byte", lfu_cache_populate_byte_cuda);
  DISPATCH_TO_CUDA("lxu_cache_lookup", lxu_cache_lookup_cuda);
  DISPATCH_TO_CUDA("kv_hbm_cache_lookup", kv_hbm_cache_lookup_cuda);
  DISPATCH_TO_CUDA("kv_hbm_cache_admit", kv_hbm_cache_admit_cuda);
  DISPATCH_TO_CUDA(
      "kv_hbm_cache_lookup_direct", kv_hbm_cache_lookup_direct_cuda);
  DISPATCH_TO_CUDA(
      "kv_hbm_cache_lookup_direct_mapped",
      kv_hbm_cache_lookup_direct_mapped_cuda);
  DISPATCH_TO_CUDA("kv_hbm_cache_admit_direct", kv_hbm_cache_admit_direct_cuda);
  DISPATCH_TO_CUDA(
      "kv_hbm_cache_merge_direct_hits", kv_hbm_cache_merge_direct_hits_cuda);
  DISPATCH_TO_CUDA("kv_hbm_cache_pad_output", kv_hbm_cache_pad_output_cuda);
  DISPATCH_TO_CUDA(
      "kv_hbm_cache_wait_host_flag", kv_hbm_cache_wait_host_flag_cuda);
  DISPATCH_TO_CUDA(
      "kv_hbm_cache_private_stream", kv_hbm_cache_private_stream_cuda);
  DISPATCH_TO_CUDA("kv_hbm_cache_mapped_rows", kv_hbm_cache_mapped_rows_cuda);
  DISPATCH_TO_CUDA(
      "kv_hbm_cache_wait_value_flag", kv_hbm_cache_wait_value_flag_cuda);
  DISPATCH_TO_CUDA("kv_hbm_cache_wait_value", kv_hbm_cache_wait_value_cuda);
  DISPATCH_TO_CUDA(
      "direct_mapped_lxu_cache_lookup", direct_mapped_lxu_cache_lookup_cuda);
  DISPATCH_TO_CUDA("lxu_cache_flush", lxu_cache_flush_cuda);
  DISPATCH_TO_ALL("lxu_cache_slot", host_lxu_cache_slot);
  DISPATCH_TO_CUDA("reset_weight_momentum", reset_weight_momentum_cuda);
  DISPATCH_TO_CUDA(
      "lxu_cache_locking_counter_decrement",
      lxu_cache_locking_counter_decrement_cuda);
  DISPATCH_TO_CUDA(
      "lxu_cache_locations_update", lxu_cache_locations_update_cuda);
  DISPATCH_TO_CUDA("get_unique_indices", get_unique_indices_cuda);
  DISPATCH_TO_CUDA(
      "get_unique_indices_with_inverse", get_unique_indices_with_inverse_cuda);
}

} // namespace
