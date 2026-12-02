/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <torch/script.h>

namespace kv_mem {

/// How a DRAM KV table stores its rows, with or without an enrichment config.
/// packed_storage and int8_storage encode every row written, whoever writes
/// it; serving_qdq_bit_rate alone applies to the writes its comment lists.
struct RowStorage {
  /// Leading columns of a written row; the storage formats encode these, and
  /// the columns past them stay fp16. In [1, max_D] for a RowStorageConfig;
  /// without one, an enrichment config's enrichment_dim as it is.
  int64_t dim{0};
  /// Rowwise bit rate the table is published at (0 = off). When set, enrichment
  /// writes, set_embedding_cache_rows_async, set_rows_with_feature_score and
  /// rewritten checkpoint rows (serving_qdq_existing_rows) are stored as the
  /// values serving decodes at that rate; set_kv_db_async stores rows as given
  /// unless packed_storage.
  int64_t serving_qdq_bit_rate{0};
  /// 0 for the rowwise publish (fp16 scale and bias); else the group size of a
  /// group-wise INT4 publish with float8_e4m3fn scales (requires
  /// serving_qdq_bit_rate 4).
  int64_t serving_qdq_group_size{0};
  /// Store rows in DRAM in that group-wise INT4 encoding instead of fp16
  /// (requires serving_qdq_bit_rate 4 and a serving_qdq_group_size, which
  /// RowStoragePolicy fixes at 8). Reads and writes take and return fp16 rows,
  /// except get_int8_payloads and the raw checkpoint rows of
  /// get_int8_rows_with_metaheader and set_int8_rows_with_metaheader, which
  /// carry the stored bytes.
  bool packed_storage{false};
  /// Store rows in DRAM as row-wise INT8 (codes, then fp32 scale and bias)
  /// instead of fp16, with the same exceptions to fp16 reads and writes.
  /// Excludes packed_storage and serving_qdq_bit_rate; needs a dim divisible
  /// by 4.
  bool int8_storage{false};
};

/// RowStorage passed from Python as a TorchScript custom class, with or without
/// an enrichment config.
struct RowStorageConfig : public torch::jit::CustomClassHolder {
  explicit RowStorageConfig(
      int64_t dim,
      int64_t serving_qdq_bit_rate = 0,
      int64_t serving_qdq_group_size = 0,
      bool packed_storage = false,
      bool int8_storage = false)
      : storage_{
            dim,
            serving_qdq_bit_rate,
            serving_qdq_group_size,
            packed_storage,
            int8_storage} {}

  RowStorage storage_;
};

} // namespace kv_mem
