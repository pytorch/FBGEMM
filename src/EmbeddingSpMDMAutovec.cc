/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Instantiations split over EmbeddingSpMDMAutovec*.cc compile in parallel.
#define FBGEMM_EXPORTS
#define FBGEMM_AUTOVEC_IMPL_SOURCE
#include "./EmbeddingSpMDMAutovecImpl.h" // @manual

namespace fbgemm {

INSTANTIATE_SPMDM_INDEX_T(float)

INSTANTIATE_SPMDM_NBIT_ROWWISE_SPARSE(int32_t, int32_t)
INSTANTIATE_SPMDM_NBIT_ROWWISE_SPARSE(int32_t, int64_t)
INSTANTIATE_SPMDM_NBIT_ROWWISE_SPARSE(int64_t, int32_t)
INSTANTIATE_SPMDM_NBIT_ROWWISE_SPARSE(int64_t, int64_t)

} // namespace fbgemm
