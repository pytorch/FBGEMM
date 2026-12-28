/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <limits>

#include "fbgemm_gpu/embedding_common.h"

namespace {

using fbgemm_gpu::SparseType;

nbit::SplitQParamsTableHeader makeValidHeader(
    const int64_t num_rows,
    const int32_t dim) {
  nbit::SplitQParamsTableHeader hdr{};
  std::memset(&hdr, 0, sizeof(hdr));
  const int32_t payload_bytes = dim / 2;
  hdr.magic = nbit::kSplitQParamsHeaderMagic;
  hdr.payload_rel_offset = nbit::kSplitQParamsHeaderBytes;
  hdr.qparams_rel_offset =
      nbit::split_qparams_qparams_rel_offset(num_rows, payload_bytes);
  hdr.num_rows = num_rows;
  hdr.payload_bytes = payload_bytes;
  hdr.dim = dim;
  return hdr;
}

TEST(NBitRowAlignmentLayoutTest, BaseRowAlignmentAndSplitQParamsFlag) {
  EXPECT_EQ(nbit::base_row_alignment(16), 16);
  EXPECT_EQ(nbit::base_row_alignment(4), 4);
  EXPECT_EQ(nbit::base_row_alignment(8), 8);
  EXPECT_EQ(nbit::base_row_alignment(32), 32);

  EXPECT_EQ(nbit::base_row_alignment(nbit::kRowAlignmentSplitQParamsHybrid), 4);
  EXPECT_EQ(
      nbit::base_row_alignment(nbit::make_split_qparams_row_alignment(16)), 16);
  EXPECT_EQ(nbit::base_row_alignment(0), 16);
  EXPECT_EQ(nbit::base_row_alignment(-4), 16);
  EXPECT_EQ(nbit::base_row_alignment(nbit::kSplitQParamsAlignmentFlag), 16);

  EXPECT_FALSE(nbit::is_split_qparams_row_alignment(0));
  EXPECT_FALSE(nbit::is_split_qparams_row_alignment(-1));
  EXPECT_FALSE(nbit::is_split_qparams_row_alignment(-4));
  EXPECT_FALSE(
      nbit::is_split_qparams_row_alignment(
          std::numeric_limits<int64_t>::min()));
  EXPECT_FALSE(nbit::is_split_qparams_row_alignment(4));
  EXPECT_FALSE(nbit::is_split_qparams_row_alignment(16));
  EXPECT_EQ(
      nbit::effective_row_load_bytes(256, SparseType::INT4, -1),
      nbit::padded_row_size_in_bytes(256, SparseType::INT4, 16));
  EXPECT_TRUE(
      nbit::is_split_qparams_row_alignment(
          nbit::kRowAlignmentSplitQParamsHybrid));
  EXPECT_TRUE(
      nbit::is_split_qparams_row_alignment(
          nbit::make_split_qparams_row_alignment(16)));
}

TEST(NBitRowAlignmentLayoutTest, SplitQParamsEligibility) {
  EXPECT_TRUE(nbit::is_split_qparams_eligible(256, SparseType::INT4));
  EXPECT_TRUE(nbit::is_split_qparams_eligible(288, SparseType::INT4));
  EXPECT_TRUE(nbit::is_split_qparams_eligible(512, SparseType::INT4));

  // Payload below 128B or not a multiple of 16B is ineligible.
  EXPECT_FALSE(nbit::is_split_qparams_eligible(64, SparseType::INT4));
  EXPECT_FALSE(nbit::is_split_qparams_eligible(240, SparseType::INT4));
  EXPECT_FALSE(nbit::is_split_qparams_eligible(260, SparseType::INT4));

  // Only INT4 is eligible.
  EXPECT_FALSE(nbit::is_split_qparams_eligible(256, SparseType::INT8));
  EXPECT_FALSE(nbit::is_split_qparams_eligible(256, SparseType::INT2));
  EXPECT_FALSE(nbit::is_split_qparams_eligible(256, SparseType::FP16));
  EXPECT_FALSE(nbit::is_split_qparams_eligible(256, SparseType::FP32));
  EXPECT_FALSE(nbit::is_split_qparams_eligible(256, SparseType::FP8));
}

TEST(NBitRowAlignmentLayoutTest, PaddedAndEffectiveRowLoadBytes) {
  EXPECT_EQ(nbit::padded_row_size_in_bytes(64, SparseType::INT4, 16), 48);
  EXPECT_EQ(nbit::padded_row_size_in_bytes(64, SparseType::INT4, 4), 36);
  EXPECT_EQ(
      nbit::padded_row_size_in_bytes(
          64,
          SparseType::INT4,
          static_cast<int32_t>(nbit::kRowAlignmentSplitQParamsHybrid)),
      36);

  EXPECT_EQ(nbit::padded_row_size_in_bytes(256, SparseType::INT4, 16), 144);
  EXPECT_EQ(nbit::padded_row_size_in_bytes(256, SparseType::INT4, 4), 132);

  EXPECT_EQ(nbit::padded_row_size_in_bytes(64, SparseType::INT8, 16), 80);
  EXPECT_EQ(nbit::padded_row_size_in_bytes(64, SparseType::INT8, 4), 68);
  EXPECT_EQ(nbit::padded_row_size_in_bytes(128, SparseType::INT8, 16), 144);
  EXPECT_EQ(nbit::padded_row_size_in_bytes(128, SparseType::INT8, 4), 132);

  // Eligible INT4 with Split-QParams loads only D/2 payload bytes in main smem.
  EXPECT_EQ(
      nbit::effective_row_load_bytes(
          256, SparseType::INT4, nbit::kRowAlignmentSplitQParamsHybrid),
      128);
  EXPECT_EQ(
      nbit::effective_row_load_bytes(
          512, SparseType::INT4, nbit::kRowAlignmentSplitQParamsHybrid),
      256);

  // Non-Split-QParams or ineligible tables keep inline padded row bytes.
  EXPECT_EQ(nbit::effective_row_load_bytes(256, SparseType::INT4, 4), 132);
  EXPECT_EQ(nbit::effective_row_load_bytes(256, SparseType::INT4, 16), 144);
  EXPECT_EQ(
      nbit::effective_row_load_bytes(
          64, SparseType::INT4, nbit::kRowAlignmentSplitQParamsHybrid),
      36);
  EXPECT_EQ(
      nbit::effective_row_load_bytes(
          256, SparseType::INT8, nbit::kRowAlignmentSplitQParamsHybrid),
      260);
}

TEST(NBitRowAlignmentLayoutTest, SplitQParamsTableSizeMath) {
  EXPECT_EQ(nbit::split_qparams_qparams_rel_offset(0, 128), 128);
  EXPECT_EQ(nbit::split_qparams_table_size_in_bytes(0, 128), 128);

  EXPECT_EQ(nbit::split_qparams_qparams_rel_offset(1, 128), 256);
  EXPECT_EQ(nbit::split_qparams_table_size_in_bytes(1, 128), 384);

  // 33 rows * 128B = 4224B (already 128B aligned); 33 * 4B = 132B -> 256B.
  EXPECT_EQ(nbit::split_qparams_qparams_rel_offset(33, 128), 128 + 4224);
  EXPECT_EQ(nbit::split_qparams_table_size_in_bytes(33, 128), 128 + 4224 + 256);
}

TEST(NBitRowAlignmentLayoutTest, ValidHeaderChecks) {
  const int32_t dim = 256;
  const int64_t rows = 33;
  const auto hdr = makeValidHeader(rows, dim);
  const int64_t table_size =
      nbit::split_qparams_table_size_in_bytes(rows, dim / 2);

  EXPECT_TRUE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, dim));
  EXPECT_TRUE(
      nbit::is_valid_split_qparams_header(&hdr, 256, 256 + table_size, dim));

  // Zero-row table is valid if header fits.
  const auto empty_hdr = makeValidHeader(0, dim);
  EXPECT_TRUE(
      nbit::is_valid_split_qparams_header(
          &empty_hdr, 0, nbit::kSplitQParamsHeaderBytes, dim));
}

TEST(NBitRowAlignmentLayoutTest, HeaderRequiresCompleteAlignedStorage) {
  constexpr int32_t dim = 256;
  const auto hdr = makeValidHeader(0, dim);
  const auto* base = reinterpret_cast<const uint8_t*>(&hdr);
  constexpr int64_t bytes = nbit::kSplitQParamsHeaderBytes;
  EXPECT_EQ(nbit::get_valid_split_qparams_header(base, 0, bytes, dim), &hdr);
  EXPECT_EQ(
      nbit::get_valid_split_qparams_header(base, 0, bytes - 1, dim), nullptr);
  EXPECT_EQ(
      nbit::get_valid_split_qparams_header(base, -1, bytes, dim), nullptr);
  EXPECT_EQ(
      nbit::get_valid_split_qparams_header(base + 16, 0, bytes, dim), nullptr);
}

TEST(NBitRowAlignmentLayoutTest, MalformedHeadersRejected) {
  const int32_t dim = 256;
  const int64_t rows = 16;
  const int64_t table_size =
      nbit::split_qparams_table_size_in_bytes(rows, dim / 2);

  EXPECT_FALSE(
      nbit::is_valid_split_qparams_header(nullptr, 0, table_size, dim));

  // Bad outer bounds / alignment.
  {
    const auto hdr = makeValidHeader(rows, dim);
    EXPECT_FALSE(
        nbit::is_valid_split_qparams_header(&hdr, -16, table_size, dim));
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, -1, dim));
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, 64, dim));
    EXPECT_FALSE(
        nbit::is_valid_split_qparams_header(&hdr, 4, table_size + 4, dim));
    EXPECT_FALSE(
        nbit::is_valid_split_qparams_header(
            &hdr, std::numeric_limits<int64_t>::max(), table_size, dim));
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, 0));
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, 255));
  }

  // Bad magic.
  {
    auto hdr = makeValidHeader(rows, dim);
    hdr.magic ^= 1ULL;
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, dim));
  }

  // Wrong dim / payload_bytes.
  {
    auto hdr = makeValidHeader(rows, dim);
    hdr.dim = 512;
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, dim));
  }
  {
    auto hdr = makeValidHeader(rows, dim);
    hdr.payload_bytes = 64;
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, dim));
  }
  {
    auto hdr = makeValidHeader(rows, 64);
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, 4096, 64));
  }

  // Negative num_rows.
  {
    auto hdr = makeValidHeader(rows, dim);
    hdr.num_rows = -1;
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, dim));
  }

  // Bad payload_rel_offset (inside header or unaligned).
  {
    auto hdr = makeValidHeader(rows, dim);
    hdr.payload_rel_offset = 64;
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, dim));
  }
  {
    auto hdr = makeValidHeader(rows, dim);
    hdr.payload_rel_offset = 132;
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, dim));
  }

  // Bad qparams_rel_offset (before payload, unaligned, or overlapping payload).
  {
    auto hdr = makeValidHeader(rows, dim);
    hdr.qparams_rel_offset = hdr.payload_rel_offset - 16;
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, dim));
  }
  {
    auto hdr = makeValidHeader(rows, dim);
    hdr.qparams_rel_offset += 2;
    EXPECT_FALSE(
        nbit::is_valid_split_qparams_header(&hdr, 0, table_size + 128, dim));
  }
  {
    auto hdr = makeValidHeader(rows, dim);
    hdr.qparams_rel_offset = hdr.payload_rel_offset + (rows - 1) * (dim / 2);
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, dim));
  }

  // QParams span exceeds dev_weights_size.
  {
    const auto hdr = makeValidHeader(rows, dim);
    const int64_t exact_end = hdr.qparams_rel_offset + rows * 4;
    EXPECT_TRUE(nbit::is_valid_split_qparams_header(&hdr, 0, exact_end, dim));
    EXPECT_FALSE(
        nbit::is_valid_split_qparams_header(&hdr, 0, exact_end - 1, dim));
  }

  // Overflow in num_rows * payload_bytes or num_rows * 4.
  {
    auto hdr = makeValidHeader(rows, dim);
    hdr.num_rows = std::numeric_limits<int64_t>::max();
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, dim));
  }
  {
    auto hdr = makeValidHeader(rows, dim);
    hdr.num_rows = std::numeric_limits<int64_t>::max() / 4;
    EXPECT_FALSE(nbit::is_valid_split_qparams_header(&hdr, 0, table_size, dim));
  }
}

} // namespace
