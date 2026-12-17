/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

INSTANTIATE_SPMDM_INDEX_T(std::uint8_t)

} // namespace fbgemm
