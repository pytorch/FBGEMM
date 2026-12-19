/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <c10/core/ConstantSymNodeImpl.h>
#include <c10/core/SymInt.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fbgemm_gpu/embedding_common.h"
#include "fbgemm_gpu/utils/embedding_cpu_prefetch.h"

using fbgemm_gpu::CrossTablePrefetcher;
using fbgemm_gpu::LookupIndices;
using fbgemm_gpu::LookupTables;
using fbgemm_gpu::PlacementType;
using fbgemm_gpu::SparseType;
using fbgemm_gpu::TableRows;
using fbgemm_gpu::WeightsBuffer;

namespace fbgemm_gpu {
void PrintTo(const TableRows& rows, std::ostream* os) {
  *os << "{base=" << static_cast<const void*>(rows.base)
      << ", row_bytes=" << rows.row_bytes << ", num_rows=" << rows.num_rows
      << "}";
}
} // namespace fbgemm_gpu

namespace {

constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();

// ---------------------------------------------------------------------------
// CrossTablePrefetcher: which index positions it reads and which rows it hints
// ---------------------------------------------------------------------------

// The test tables share one buffer: table t's rows start at t * kTableBytes.
constexpr int64_t kRowBytes = 8;
constexpr int64_t kRows = 4;
constexpr int64_t kTableBytes = kRowBytes * kRows;
constexpr int kMaxTables = 4;

struct Hint {
  int64_t table;
  int64_t row;

  bool operator==(const Hint&) const = default;
};

void PrintTo(const Hint& hint, std::ostream* os) {
  *os << "(table " << hint.table << ", row " << hint.row << ")";
}

struct PrefetchRun {
  bool active;
  std::vector<Hint> hints;
};

// Drives a CrossTablePrefetcher over tables [begin, end) the way the table
// loop does. table_rows[t] rows of table t are prefetchable.
template <typename index_t>
PrefetchRun run_prefetcher(
    const std::vector<index_t>& indices,
    const std::vector<index_t>& offsets,
    int64_t batch_size,
    int begin,
    int end,
    int rows_ahead,
    const std::vector<int64_t>& table_rows =
        std::vector<int64_t>(kMaxTables, kRows)) {
  const std::vector<uint8_t> weights(kTableBytes * kMaxTables);
  PrefetchRun run{};
  const auto rows_of = [&](int t) {
    return TableRows{
        weights.data() + t * kTableBytes, kRowBytes, table_rows[t]};
  };
  const auto record = [&](const uint8_t* row, int64_t row_bytes) {
    EXPECT_EQ(row_bytes, kRowBytes);
    const int64_t offset = row - weights.data();
    run.hints.push_back(
        {offset / kTableBytes, offset % kTableBytes / kRowBytes});
  };
  CrossTablePrefetcher prefetcher(
      LookupIndices<index_t>{indices, offsets, batch_size},
      begin,
      end,
      rows_ahead,
      rows_of,
      record);
  run.active = prefetcher.active();
  for (int t = begin; t < end; ++t) {
    prefetcher.prefetch_after(t);
  }
  return run;
}

template <typename T>
class CrossTablePrefetcherTest : public ::testing::Test {};

using IndexTypes = ::testing::Types<int32_t, int64_t>;
TYPED_TEST_SUITE(CrossTablePrefetcherTest, IndexTypes);

// Before table t runs: the ids of the following tables up to K positions past
// t's end. The positions of the table about to run are left to its kernel.
TYPED_TEST(CrossTablePrefetcherTest, HintsUpToKPositionsPastEachTable) {
  using index_t = TypeParam;
  // Tables own positions [0, 2), [2, 5) and [5, 6).
  const std::vector<index_t> indices = {0, 1, 2, 3, 1, 3};
  const std::vector<index_t> offsets = {0, 2, 5, 6};

  const auto run = run_prefetcher(indices, offsets, 1, 0, 3, /*rows_ahead=*/2);

  const std::vector<Hint> expected = {{1, 2}, {1, 3}, {2, 3}};
  EXPECT_EQ(run.hints, expected);
}

// K far past the last table hints every id after table 0 once, without
// overflowing the window arithmetic.
TYPED_TEST(CrossTablePrefetcherTest, KPastTheEndHintsEveryLaterIdOnce) {
  using index_t = TypeParam;
  const std::vector<index_t> indices = {0, 1, 2, 3, 1, 3};
  const std::vector<index_t> offsets = {0, 2, 5, 6};

  const auto run = run_prefetcher(
      indices, offsets, 1, 0, 3, std::numeric_limits<int>::max());

  const std::vector<Hint> expected = {{1, 2}, {1, 3}, {1, 1}, {2, 3}};
  EXPECT_EQ(run.hints, expected);
}

// With B bags per table, table t starts at offsets[t * B].
TYPED_TEST(CrossTablePrefetcherTest, TableBoundariesAreEveryBthOffset) {
  using index_t = TypeParam;
  // B=2: table 0 owns [0, 3) as bags [0, 1) and [1, 3); table 1 owns [3, 4).
  const std::vector<index_t> indices = {0, 1, 2, 3};
  const std::vector<index_t> offsets = {0, 1, 3, 3, 4};

  const auto run = run_prefetcher(indices, offsets, 2, 0, 2, 8);

  const std::vector<Hint> expected = {{1, 3}};
  EXPECT_EQ(run.hints, expected);
}

TYPED_TEST(CrossTablePrefetcherTest, OffOrOneTableRangesHintNothing) {
  using index_t = TypeParam;
  const std::vector<index_t> indices = {0, 1, 2, 3};
  const std::vector<index_t> offsets = {0, 1, 2, 3, 4};

  const auto off = run_prefetcher(indices, offsets, 1, 0, 4, /*rows_ahead=*/0);
  const auto one_table = run_prefetcher(indices, offsets, 1, 1, 2, 8);

  EXPECT_FALSE(off.active);
  EXPECT_TRUE(off.hints.empty());
  EXPECT_FALSE(one_table.active);
  EXPECT_TRUE(one_table.hints.empty());
}

// Ids outside [0, num_rows) are dropped before any address is formed: the last
// row is hinted; the first row past the table, the largest id and -1 are not.
TYPED_TEST(CrossTablePrefetcherTest, HintsOnlyRowsInsideTheTable) {
  using index_t = TypeParam;
  const index_t max_id = std::numeric_limits<index_t>::max();
  const std::vector<index_t> indices = {0, kRows - 1, kRows, max_id, -1};
  const std::vector<index_t> offsets = {0, 1, 5};

  const auto run = run_prefetcher(indices, offsets, 1, 0, 2, 8);

  const std::vector<Hint> expected = {{1, kRows - 1}};
  EXPECT_EQ(run.hints, expected);
}

// A table with no prefetchable rows (no rows, or rows outside its buffer) is
// skipped; the tables after it are still hinted.
TYPED_TEST(CrossTablePrefetcherTest, SkipsTablesWithoutRows) {
  using index_t = TypeParam;
  const std::vector<index_t> indices = {0, 1, 2, 3};
  const std::vector<index_t> offsets = {0, 1, 3, 4};

  const auto run =
      run_prefetcher(indices, offsets, 1, 0, 3, 8, {kRows, 0, kRows, kRows});

  const std::vector<Hint> expected = {{2, 3}};
  EXPECT_EQ(run.hints, expected);
}

// Boundaries that are negative, decreasing, past the index list or past the
// offsets array turn the prefetcher off before it reads any index. Under ASAN
// a read past the one-element index lists below fails the test.
TYPED_TEST(CrossTablePrefetcherTest, InvalidBoundariesDisablePrefetch) {
  using index_t = TypeParam;
  const index_t max_offset = std::numeric_limits<index_t>::max();
  const std::vector<index_t> one_index = {0};
  const std::vector<index_t> two_indices = {0, 1};
  const std::vector<std::pair<std::vector<index_t>, std::vector<index_t>>>
      invalid = {
          // B=1, T=2 offsets that claim two indices for a one-index list.
          {one_index, {0, 1, 2}},
          {one_index, {0, 1, max_offset}},
          {two_indices, {0, -1, 2}},
          {two_indices, {-1, 0, 1}},
          {two_indices, {0, 2, 1}},
      };
  for (const auto& [indices, offsets] : invalid) {
    const auto run = run_prefetcher(indices, offsets, 1, 0, 2, 8);
    EXPECT_FALSE(run.active)
        << "offsets[1]=" << offsets[1] << ", offsets[2]=" << offsets[2];
    EXPECT_TRUE(run.hints.empty());
  }
  // B=2 with two tables needs five offsets.
  EXPECT_FALSE(run_prefetcher(two_indices, {0, 1, 2}, 2, 0, 2, 8).active);
  // The same ranges with valid boundaries do prefetch.
  EXPECT_TRUE(run_prefetcher(two_indices, {0, 1, 2}, 1, 0, 2, 8).active);
}

// ---------------------------------------------------------------------------
// prefetchable_rows: the validated byte span of each table
// ---------------------------------------------------------------------------

TEST(RowsInSpanTest, CountsWholeRowsInsideTheBuffer) {
  const std::vector<uint8_t> buffer(64);

  // 28 bytes from offset 16 hold three whole 8-byte rows.
  const TableRows expected{buffer.data() + 16, 8, 3};
  EXPECT_EQ(fbgemm_gpu::rows_in_span(buffer, 16, 44, 8, 8), expected);
  // 52 bytes hold three 17-byte rows as the lookup counts them, which the
  // kernel reads 16 bytes apart.
  const TableRows narrower_stride{buffer.data(), 16, 3};
  EXPECT_EQ(fbgemm_gpu::rows_in_span(buffer, 0, 52, 17, 16), narrower_stride);
}

// A span that runs past the buffer keeps the rows that fit in the buffer at
// the kernel's stride: of the five 17-byte rows the lookup counts in 85
// bytes, four 16-byte rows fit in the 64-byte buffer.
TEST(RowsInSpanTest, SpanPastTheBufferKeepsTheRowsThatFit) {
  const std::vector<uint8_t> buffer(64);

  const TableRows expected{buffer.data(), 16, 4};
  EXPECT_EQ(fbgemm_gpu::rows_in_span(buffer, 0, 85, 17, 16), expected);
  const TableRows same_stride{buffer.data(), 8, 8};
  EXPECT_EQ(fbgemm_gpu::rows_in_span(buffer, 0, 72, 8, 8), same_stride);
}

TEST(RowsInSpanTest, UnsafeSpansHaveNoRows) {
  const std::vector<uint8_t> buffer(64);

  EXPECT_EQ(fbgemm_gpu::rows_in_span(buffer, -8, 16, 8, 8), TableRows{});
  EXPECT_EQ(fbgemm_gpu::rows_in_span(buffer, 32, 16, 8, 8), TableRows{});
  EXPECT_EQ(fbgemm_gpu::rows_in_span(buffer, 72, 80, 8, 8), TableRows{});
  EXPECT_EQ(fbgemm_gpu::rows_in_span(buffer, 0, 64, 0, 0), TableRows{});
  EXPECT_EQ(fbgemm_gpu::rows_in_span(buffer, 0, 64, 8, -8), TableRows{});
  // A stride wider than the lookup's row would walk past the span.
  EXPECT_EQ(fbgemm_gpu::rows_in_span(buffer, 0, 64, 8, 9), TableRows{});
  EXPECT_EQ(fbgemm_gpu::rows_in_span({}, 0, 0, 8, 8), TableRows{});
}

constexpr auto kHost = static_cast<int32_t>(PlacementType::HOST);
constexpr auto kManaged = static_cast<int32_t>(PlacementType::MANAGED);
constexpr auto kDevice = static_cast<int32_t>(PlacementType::DEVICE);
constexpr auto kInt8 = static_cast<uint8_t>(SparseType::INT8);
constexpr auto kFp16 = static_cast<uint8_t>(SparseType::FP16);
constexpr auto kFp32 = static_cast<uint8_t>(SparseType::FP32);

const uint8_t* data_of(const at::Tensor& buffer) {
  return buffer.const_data_ptr<uint8_t>();
}

// The metadata and weights buffers of one pooled lookup; tables() views them,
// reading each weights buffer through `read`.
struct TableSet {
  at::Tensor host;
  at::Tensor uvm = at::empty({0}, at::kByte);
  std::vector<int32_t> placements;
  std::vector<uint8_t> weight_tys;
  std::vector<int64_t> weights_offsets;
  std::vector<int32_t> D_offsets;
  std::vector<int64_t> sorted_offsets;
  int64_t row_alignment = 1;
  WeightsBuffer::Reader read = fbgemm_gpu::readable_weights;

  LookupTables tables() const {
    return LookupTables{
        .placements = placements,
        .weight_tys = weight_tys,
        .weights_offsets = weights_offsets,
        .D_offsets = D_offsets,
        .sorted_offsets = sorted_offsets,
        .host_weights = WeightsBuffer{host, read},
        .uvm_weights = WeightsBuffer{uvm, read},
        .row_alignment = row_alignment,
        .scale_bias_last = false,
    };
  }

  TableRows rows(int t) const {
    return fbgemm_gpu::prefetchable_rows(tables(), t);
  }
};

// INT8 tables of D=4 have 8-byte rows (4 bytes of scale/bias first).
// Tables: HOST at 0 and 32 of a 48-byte dev buffer, MANAGED at 0 and 16 of a
// 24-byte uvm buffer, and a DEVICE table.
TableSet mixed_placements() {
  return {
      .host = at::zeros({48}, at::kByte),
      .uvm = at::zeros({24}, at::kByte),
      .placements = {kHost, kManaged, kHost, kManaged, kDevice},
      .weight_tys = std::vector<uint8_t>(5, kInt8),
      .weights_offsets = {0, 0, 32, 16, 0},
      .D_offsets = {0, 4, 8, 12, 16, 20},
      .sorted_offsets = {0, 16, 32},
  };
}

TEST(PrefetchableRowsTest, BoundsEachTableByTheBufferItsPlacementSelects) {
  const auto set = mixed_placements();
  const uint8_t* host = data_of(set.host);
  const uint8_t* uvm = data_of(set.uvm);

  // HOST at 0 ends at the next sorted offset, 16, as in run_chunk.
  EXPECT_EQ(set.rows(0), (TableRows{host, 8, 2}));
  EXPECT_EQ(set.rows(1), (TableRows{uvm, 8, 2}));
  // The last HOST table runs to the end of the dev buffer.
  EXPECT_EQ(set.rows(2), (TableRows{host + 32, 8, 2}));
  // MANAGED at 16: run_chunk ends it at the next sorted offset, 32, a HOST
  // table's, past the end of the 24-byte uvm buffer. Only its row 0 lies
  // inside that buffer.
  EXPECT_EQ(set.rows(3), (TableRows{uvm + 16, 8, 1}));
  // The CPU lookup never reads DEVICE tables.
  EXPECT_EQ(set.rows(4), TableRows{});
}

// Features that share a table (reordered weights_offsets) get the same rows.
TEST(PrefetchableRowsTest, SharedTablesGetTheSameRows) {
  const TableSet set{
      .host = at::zeros({64}, at::kByte),
      .placements = std::vector<int32_t>(3, kHost),
      .weight_tys = std::vector<uint8_t>(3, kInt8),
      .weights_offsets = {32, 0, 32},
      .D_offsets = {0, 4, 8, 12},
      .sorted_offsets = {0, 32},
  };
  const uint8_t* host = data_of(set.host);

  const TableRows shared{host + 32, 8, 4};
  EXPECT_EQ(set.rows(0), shared);
  EXPECT_EQ(set.rows(1), (TableRows{host, 8, 4}));
  EXPECT_EQ(set.rows(2), shared);
}

// The FP16 and FP32 kernels address rows in whole elements (input_stride =
// row bytes / sizeof(T)). With 17-byte FP32 rows they read 16 bytes per row,
// 16 apart; 9-byte FP16 rows, 8 bytes 8 apart. The row count stays the
// lookup's.
TEST(PrefetchableRowsTest, FloatRowsUseTheKernelElementStride) {
  const TableSet fp32{
      .host = at::zeros({17 * 3}, at::kByte),
      .placements = {kHost},
      .weight_tys = {kFp32},
      .weights_offsets = {0},
      .D_offsets = {0, 4},
      .sorted_offsets = {0},
      .row_alignment = 17,
  };
  const TableSet fp16{
      .host = at::zeros({9 * 4}, at::kByte),
      .placements = {kHost},
      .weight_tys = {kFp16},
      .weights_offsets = {0},
      .D_offsets = {0, 4},
      .sorted_offsets = {0},
      .row_alignment = 9,
  };

  EXPECT_EQ(fp32.rows(0), (TableRows{data_of(fp32.host), 16, 3}));
  EXPECT_EQ(fp16.rows(0), (TableRows{data_of(fp16.host), 8, 4}));
}

// A MANAGED FP32 table at 0 of a 32-byte uvm buffer, its rows padded to 17
// bytes, runs to the next sorted offset, a HOST table's at 51: the lookup
// counts three rows, which the kernel reads at bytes [0, 16), [16, 32) and
// [32, 48). The first two fit in the buffer; the third does not.
TEST(PrefetchableRowsTest, FloatRowsAreKeptUpToTheBufferEnd) {
  const TableSet set{
      .host = at::zeros({51 + 17}, at::kByte),
      .uvm = at::zeros({32}, at::kByte),
      .placements = {kManaged, kHost},
      .weight_tys = {kFp32, kFp32},
      .weights_offsets = {0, 51},
      .D_offsets = {0, 4, 8},
      .sorted_offsets = {0, 51},
      .row_alignment = 17,
  };

  EXPECT_EQ(set.rows(0), (TableRows{data_of(set.uvm), 16, 2}));
}

// One HOST INT8 table, valid unless a test breaks one field.
TableSet one_table() {
  return {
      .host = at::zeros({64}, at::kByte),
      .placements = {kHost},
      .weight_tys = {kInt8},
      .weights_offsets = {0},
      .D_offsets = {0, 4},
      .sorted_offsets = {0},
  };
}

TEST(PrefetchableRowsTest, BadMetadataGivesNoRows) {
  const auto valid = one_table();
  EXPECT_EQ(valid.rows(0), (TableRows{data_of(valid.host), 8, 8}));

  auto zero_width = one_table();
  zero_width.D_offsets = {4, 4};
  auto negative_width = one_table();
  negative_width.D_offsets = {4, 0};
  auto zero_alignment = one_table();
  zero_alignment.row_alignment = 0;
  auto unsupported_type = one_table();
  unsupported_type.weight_tys = {static_cast<uint8_t>(SparseType::NFP8)};
  // A weight type byte no SparseType enumerator names.
  auto unnamed_type = one_table();
  unnamed_type.weight_tys = {200};
  auto negative_offset = one_table();
  negative_offset.weights_offsets = {-8};
  negative_offset.sorted_offsets = {-8};
  auto offset_past_buffer = one_table();
  offset_past_buffer.weights_offsets = {72};
  offset_past_buffer.sorted_offsets = {72};
  auto short_metadata = one_table();
  short_metadata.placements = {};
  auto no_storage = one_table();
  no_storage.host = at::empty({0}, at::kByte);
  for (const auto* set :
       {&zero_width,
        &negative_width,
        &zero_alignment,
        &unsupported_type,
        &unnamed_type,
        &negative_offset,
        &offset_past_buffer,
        &short_metadata,
        &no_storage}) {
    EXPECT_EQ(set->rows(0), TableRows{});
  }
}

TEST(CheckedRowBytesTest, MatchesTheLookupRowSize) {
  // INT8 rows carry 8 bytes of scale/bias with scale_bias_last, else 4.
  EXPECT_EQ(fbgemm_gpu::checked_row_bytes(4, SparseType::INT8, 1, false), 8);
  EXPECT_EQ(fbgemm_gpu::checked_row_bytes(4, SparseType::INT8, 1, true), 12);
  EXPECT_EQ(fbgemm_gpu::checked_row_bytes(16, SparseType::INT4, 1, true), 12);
  EXPECT_EQ(fbgemm_gpu::checked_row_bytes(16, SparseType::INT2, 1, true), 8);
  EXPECT_EQ(fbgemm_gpu::checked_row_bytes(5, SparseType::FP8, 1, true), 5);
  EXPECT_EQ(fbgemm_gpu::checked_row_bytes(3, SparseType::FP16, 16, true), 16);
  EXPECT_EQ(fbgemm_gpu::checked_row_bytes(4, SparseType::FP32, 1, true), 16);
  // The same as nbit::padded_row_size_in_bytes, which run_chunk calls, for
  // each weight type the CPU lookup runs.
  for (const auto weight_ty :
       {SparseType::FP32,
        SparseType::FP16,
        SparseType::FP8,
        SparseType::INT8,
        SparseType::INT4,
        SparseType::INT2}) {
    for (const int32_t dim : {1, 7, 128}) {
      for (const int32_t alignment : {1, 16, 17}) {
        for (const bool scale_bias_last : {false, true}) {
          const int32_t scale_bias_bytes =
              (weight_ty == SparseType::INT8 && scale_bias_last) ? 8 : 4;
          EXPECT_EQ(
              fbgemm_gpu::checked_row_bytes(
                  dim, weight_ty, alignment, scale_bias_last),
              nbit::padded_row_size_in_bytes(
                  dim, weight_ty, alignment, scale_bias_bytes))
              << "weight_ty=" << static_cast<int>(weight_ty) << " dim=" << dim
              << " alignment=" << alignment
              << " scale_bias_last=" << scale_bias_last;
        }
      }
    }
  }
}

TEST(CheckedRowBytesTest, OutOfRangeInputsGiveZero) {
  EXPECT_EQ(fbgemm_gpu::checked_row_bytes(0, SparseType::INT8, 1, false), 0);
  EXPECT_EQ(fbgemm_gpu::checked_row_bytes(-4, SparseType::INT8, 1, false), 0);
  EXPECT_EQ(
      fbgemm_gpu::checked_row_bytes(
          int64_t{1} << 40, SparseType::FP32, 1, false),
      0);
  EXPECT_EQ(fbgemm_gpu::checked_row_bytes(4, SparseType::INT8, 0, false), 0);
  EXPECT_EQ(
      fbgemm_gpu::checked_row_bytes(
          4, SparseType::INT8, int64_t{1} << 32, false),
      0);
}

// The padded size is rounded up in 64 bits and kept only if it fits in int32,
// where the lookup computes it. Where the lookup's arithmetic is defined, the
// kept sizes are the lookup's.
TEST(CheckedRowBytesTest, RoundsUpPastInt32IntermediatesAndRejectsWideRows) {
  // 64 bytes round up to INT32_MAX and to INT32_MAX - 16, which fit although
  // raw + alignment - 1 does not.
  EXPECT_EQ(
      fbgemm_gpu::checked_row_bytes(16, SparseType::FP32, kInt32Max, false),
      kInt32Max);
  EXPECT_EQ(
      nbit::padded_row_size_in_bytes(
          16, SparseType::FP32, static_cast<int32_t>(kInt32Max)),
      kInt32Max);
  EXPECT_EQ(
      fbgemm_gpu::checked_row_bytes(
          16, SparseType::FP32, kInt32Max - 16, false),
      kInt32Max - 16);
  EXPECT_EQ(
      nbit::padded_row_size_in_bytes(
          16, SparseType::FP32, static_cast<int32_t>(kInt32Max - 16)),
      kInt32Max - 16);
  // FP32 rows of (INT32_MAX - 3) / 4 values are INT32_MAX - 3 bytes; aligned
  // to 8 they would be 2^31.
  constexpr int64_t kWidestFp32Dim = (kInt32Max - 3) / 4;
  EXPECT_EQ(
      fbgemm_gpu::checked_row_bytes(kWidestFp32Dim, SparseType::FP32, 4, false),
      kInt32Max - 3);
  EXPECT_EQ(
      nbit::padded_row_size_in_bytes(
          static_cast<int32_t>(kWidestFp32Dim), SparseType::FP32, 4),
      kInt32Max - 3);
  EXPECT_EQ(
      fbgemm_gpu::checked_row_bytes(kWidestFp32Dim, SparseType::FP32, 8, false),
      0);
  // 1.6e9 bytes aligned to 1.5e9 would be 3e9.
  EXPECT_EQ(
      fbgemm_gpu::checked_row_bytes(
          400'000'000, SparseType::FP32, 1'500'000'000, false),
      0);
  // INT8 with 8 bytes of scale/bias: INT32_MAX - 8 values fill INT32_MAX
  // bytes, one more does not fit.
  EXPECT_EQ(
      fbgemm_gpu::checked_row_bytes(kInt32Max - 8, SparseType::INT8, 1, true),
      kInt32Max);
  EXPECT_EQ(
      nbit::padded_row_size_in_bytes(
          static_cast<int32_t>(kInt32Max - 8), SparseType::INT8, 1, 8),
      kInt32Max);
  EXPECT_EQ(
      fbgemm_gpu::checked_row_bytes(kInt32Max - 7, SparseType::INT8, 1, true),
      0);
}

// The CPU lookup runs six weight types; any other enumerator gives 0,
// including NFP8, which nbit::padded_row_size_in_bytes sizes but run_chunk
// rejects. A weight type byte no enumerator names is covered by
// PrefetchableRowsTest.BadMetadataGivesNoRows.
TEST(CheckedRowBytesTest, OtherWeightTypesGiveZero) {
  ASSERT_GT(nbit::padded_row_size_in_bytes(16, SparseType::NFP8, 1), 0);
  for (const auto weight_ty :
       {SparseType::BF16,
        SparseType::NFP8,
        SparseType::MX4,
        SparseType::INVALID}) {
    EXPECT_EQ(fbgemm_gpu::checked_row_bytes(16, weight_ty, 1, false), 0)
        << "weight_ty=" << static_cast<int>(weight_ty);
  }
}

TEST(ReadableWeightsTest, OnlyNonEmptyContiguousUint8Buffers) {
  const auto bytes = at::arange(16, at::kByte);
  const auto readable = fbgemm_gpu::readable_weights(bytes);
  EXPECT_EQ(readable.data(), bytes.const_data_ptr<uint8_t>());
  EXPECT_EQ(readable.size(), 16u);

  EXPECT_TRUE(fbgemm_gpu::readable_weights(at::Tensor()).empty());
  EXPECT_TRUE(fbgemm_gpu::readable_weights(at::empty({0}, at::kByte)).empty());
  EXPECT_TRUE(fbgemm_gpu::readable_weights(at::zeros({4}, at::kFloat)).empty());
  EXPECT_TRUE(
      fbgemm_gpu::readable_weights(at::zeros({4, 4}, at::kByte).t()).empty());
}

// A 16-byte buffer whose storage data was freed, as
// untyped_storage().resize_(0) leaves it: the tensor still has 16 elements.
at::Tensor freed_buffer() {
  auto buffer = at::zeros({16}, at::kByte);
  buffer.storage().set_nbytes(0);
  buffer.storage().set_data_ptr_noswap(at::DataPtr(nullptr, buffer.device()));
  return buffer;
}

// A 16-byte buffer whose storage forbids reading its data, as a fake tensor's
// does: const_data_ptr() throws.
at::Tensor forbidden_buffer() {
  auto buffer = at::zeros({16}, at::kByte);
  buffer.storage()
      .unsafeGetStorageImpl()
      ->release_data_and_set_meta_custom_data_ptr_error_msg_(std::nullopt);
  return buffer;
}

// `tensor` with its storage reallocated to hold only its first `kept`
// elements, as untyped_storage().resize_() does: the shape stays, and a read
// of the other elements leaves the allocation, which ASAN reports.
at::Tensor shortened(at::Tensor tensor, int64_t kept) {
  const auto bytes = static_cast<size_t>(kept) * tensor.element_size();
  const auto& storage = tensor.storage();
  at::DataPtr data = storage.allocator()->allocate(bytes);
  std::memcpy(data.get(), tensor.const_data_ptr(), bytes);
  storage.set_data_ptr_noswap(std::move(data));
  storage.set_nbytes(bytes);
  return tensor;
}

// A tensor of `capacity` elements viewed as `numel` elements from storage
// offset `offset`, set directly on its TensorImpl as inconsistent metadata
// could set them.
at::Tensor
view_of(at::ScalarType dtype, int64_t capacity, int64_t offset, int64_t numel) {
  auto tensor = at::zeros({capacity}, dtype);
  tensor.unsafeGetTensorImpl()->set_sizes_contiguous({numel});
  tensor.unsafeGetTensorImpl()->set_storage_offset(offset);
  return tensor;
}

// `tensor`'s elements copied into storage of exactly their size (at::from_blob
// sets nbytes = numel * element size) that starts `shift` bytes past a 64-byte
// aligned address: fully backed, and misaligned for the element type unless
// shift is a multiple of its alignment.
at::Tensor copy_at(const at::Tensor& tensor, int64_t shift) {
  const size_t bytes = tensor.nbytes();
  const auto owner =
      at::empty({shift + static_cast<int64_t>(bytes)}, at::kByte);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(owner.const_data_ptr()) % 64 == 0);
  uint8_t* data = owner.mutable_data_ptr<uint8_t>() + shift;
  std::memcpy(data, tensor.const_data_ptr(), bytes);
  // The deleter's copy of `owner` keeps the allocation alive.
  return at::from_blob(
      data, tensor.sizes(), [owner](void*) {}, tensor.options());
}

// `value` as a SymInt node (a constant one), as symbolic shapes hold sizes.
c10::SymInt sym_int(int64_t value) {
  return c10::SymInt{c10::SymNode{
      c10::make_intrusive<c10::ConstantSymNodeImpl<int64_t>>(value)}};
}

// `tensor` with its size given as a SymInt node, the state of a tensor with
// symbolic sizes: has_symbolic_sizes_strides() is set, and numel() and
// storage_offset() throw.
at::Tensor with_symbolic_size(at::Tensor tensor) {
  const std::vector<c10::SymInt> sizes = {sym_int(tensor.numel())};
  const std::vector<c10::SymInt> strides = {c10::SymInt{1}};
  tensor.unsafeGetTensorImpl()->set_sizes_and_strides(sizes, strides);
  return tensor;
}

// A 16-byte buffer whose storage size is a SymInt node, as the storage of a
// tensor with symbolic sizes has; nbytes() does not give it.
at::Tensor buffer_with_symbolic_nbytes() {
  auto buffer = at::zeros({16}, at::kByte);
  buffer.storage().unsafeGetStorageImpl()->set_nbytes(sym_int(16));
  return buffer;
}

// A CPU tensor of four int32 elements without storage, as the TensorImpl
// constructor that takes none makes it.
at::Tensor without_storage() {
  auto tensor = at::detail::make_tensor<c10::TensorImpl>(
      c10::DispatchKeySet(c10::DispatchKey::CPU),
      caffe2::TypeMeta::Make<int32_t>(),
      at::Device(at::kCPU));
  tensor.unsafeGetTensorImpl()->set_sizes_contiguous({4});
  return tensor;
}

// A 16-byte buffer whose storage keeps its size of 16 bytes but holds no data.
at::Tensor buffer_without_data() {
  auto buffer = at::zeros({16}, at::kByte);
  buffer.storage().set_data_ptr_noswap(at::DataPtr(nullptr, buffer.device()));
  return buffer;
}

// Storage without usable data gives no bytes, and asking does not throw.
TEST(ReadableWeightsTest, StorageWithoutUsableDataIsEmpty) {
  EXPECT_TRUE(fbgemm_gpu::readable_weights(freed_buffer()).empty());
  EXPECT_TRUE(fbgemm_gpu::readable_weights(forbidden_buffer()).empty());
  EXPECT_TRUE(
      fbgemm_gpu::readable_weights(shortened(at::zeros({16}, at::kByte), 8))
          .empty());
}

// A view's bytes count only if they lie inside its storage; extents at the
// int64 limits are rejected without overflowing.
TEST(ReadableWeightsTest, ViewsMustLieInsideTheirStorage) {
  const auto slice = at::arange(16, at::kByte).slice(0, 4, 12);
  const auto readable = fbgemm_gpu::readable_weights(slice);
  EXPECT_EQ(readable.data(), slice.const_data_ptr<uint8_t>());
  EXPECT_EQ(readable.size(), 8u);
  EXPECT_EQ(
      fbgemm_gpu::readable_weights(view_of(at::kByte, 16, 4, 12)).size(), 12u);

  constexpr int64_t kInt64Max = std::numeric_limits<int64_t>::max();
  const std::vector<std::pair<int64_t, int64_t>> outside = {
      {4, 13}, {-1, 1}, {kInt64Max, 1}, {1, kInt64Max}};
  for (const auto& [offset, numel] : outside) {
    EXPECT_TRUE(
        fbgemm_gpu::readable_weights(view_of(at::kByte, 16, offset, numel))
            .empty())
        << "offset=" << offset << " numel=" << numel;
  }
}

TEST(ReadableSpanTest, OnlyContiguousCpuTensorsOfTheElementType) {
  const auto values = at::arange(8, at::kInt);
  const auto readable = fbgemm_gpu::readable_span<int32_t>(values);
  ASSERT_TRUE(readable.has_value());
  EXPECT_EQ(readable->data(), values.const_data_ptr<int32_t>());
  EXPECT_EQ(readable->size(), 8u);

  EXPECT_FALSE(
      fbgemm_gpu::readable_span<int32_t>(values.slice(0, 0, 8, 2)).has_value());
  EXPECT_FALSE(fbgemm_gpu::readable_span<int64_t>(values).has_value());
  EXPECT_FALSE(fbgemm_gpu::readable_span<int32_t>(at::Tensor()).has_value());
}

// An empty index list is readable, so a lookup without indices still runs a
// pass.
TEST(ReadableSpanTest, EmptyTensorsAreReadable) {
  const auto empty =
      fbgemm_gpu::readable_span<int64_t>(at::empty({0}, at::kLong));
  ASSERT_TRUE(empty.has_value());
  EXPECT_TRUE(empty->empty());
}

// Index, offset and metadata tensors of each element type, reallocated one
// element short of their shape, are unreadable.
TEST(ReadableSpanTest, StorageShorterThanTheTensorIsUnreadable) {
  EXPECT_FALSE(
      fbgemm_gpu::readable_span<int32_t>(shortened(at::arange(4, at::kInt), 3))
          .has_value());
  EXPECT_FALSE(
      fbgemm_gpu::readable_span<int64_t>(shortened(at::arange(4, at::kLong), 3))
          .has_value());
  EXPECT_FALSE(
      fbgemm_gpu::readable_span<uint8_t>(shortened(at::arange(4, at::kByte), 3))
          .has_value());
}

// The storage extent is counted in elements: 3 int64 values from offset 5 of
// 8 fit, 4 do not.
TEST(ReadableSpanTest, StorageExtentIsCountedInElements) {
  const auto tail = view_of(at::kLong, 8, 5, 3);
  const auto readable = fbgemm_gpu::readable_span<int64_t>(tail);
  ASSERT_TRUE(readable.has_value());
  EXPECT_EQ(readable->data(), tail.const_data_ptr<int64_t>());
  EXPECT_EQ(readable->size(), 3u);
  EXPECT_FALSE(
      fbgemm_gpu::readable_span<int64_t>(view_of(at::kLong, 8, 5, 4))
          .has_value());
}

// A storage can start at any address (at::from_blob). Elements that are not
// aligned for their type are unreadable, by the type's own alignment: 1 byte
// past an aligned address suits neither int32 nor int64, 4 bytes int32 only.
// The same copy at an aligned address is readable.
TEST(ReadableSpanTest, MisalignedElementsAreUnreadable) {
  const auto ints = at::arange(4, at::kInt);
  const auto longs = at::arange(4, at::kLong);
  const auto aligned = copy_at(longs, 0);

  EXPECT_FALSE(
      fbgemm_gpu::readable_span<int32_t>(copy_at(ints, 1)).has_value());
  EXPECT_FALSE(
      fbgemm_gpu::readable_span<int64_t>(copy_at(longs, 1)).has_value());
  EXPECT_TRUE(fbgemm_gpu::readable_span<int32_t>(copy_at(ints, 4)).has_value());
  EXPECT_FALSE(
      fbgemm_gpu::readable_span<int64_t>(copy_at(longs, 4)).has_value());
  const auto readable = fbgemm_gpu::readable_span<int64_t>(aligned);
  ASSERT_TRUE(readable.has_value());
  EXPECT_EQ(readable->data(), aligned.const_data_ptr<int64_t>());
  EXPECT_EQ(readable->size(), 4u);
}

// A meta tensor (no data), a sparse tensor, a tensor with symbolic sizes,
// whose numel() throws, and a buffer whose storage size is symbolic are
// unreadable, and asking does not throw.
TEST(ReadableSpanTest, MetaSparseAndSymbolicTensorsAreUnreadable) {
  const auto symbolic = with_symbolic_size(at::arange(4, at::kInt));
  ASSERT_ANY_THROW((void)symbolic.numel());

  EXPECT_FALSE(
      fbgemm_gpu::readable_span<int32_t>(
          at::empty({4}, at::device(at::kMeta).dtype(at::kInt)))
          .has_value());
  EXPECT_FALSE(
      fbgemm_gpu::readable_span<int32_t>(at::arange(4, at::kInt).to_sparse())
          .has_value());
  EXPECT_FALSE(fbgemm_gpu::readable_span<int32_t>(symbolic).has_value());
  EXPECT_FALSE(
      fbgemm_gpu::readable_span<uint8_t>(buffer_with_symbolic_nbytes())
          .has_value());
}

// Contiguity skips the stride of a size-1 dim, which is never stepped, and
// holds for any shape with a size-0 dim: the first tensor reads as its
// elements in order, the second as nothing.
TEST(ReadableSpanTest, SizeOneAndSizeZeroDimsAreContiguous) {
  const auto column = at::arange(4, at::kInt).as_strided({4, 1}, {1, 7});
  const auto empty = at::empty({0}, at::kInt).as_strided({0, 3}, {5, 9});
  ASSERT_TRUE(column.is_contiguous());
  ASSERT_TRUE(empty.is_contiguous());

  const auto elements = fbgemm_gpu::readable_span<int32_t>(column);
  const auto nothing = fbgemm_gpu::readable_span<int32_t>(empty);

  ASSERT_TRUE(elements.has_value());
  EXPECT_EQ(
      std::vector<int32_t>(elements->begin(), elements->end()),
      (std::vector<int32_t>{0, 1, 2, 3}));
  ASSERT_TRUE(nothing.has_value());
  EXPECT_TRUE(nothing->empty());
}

// A tensor without storage, and one whose storage claims 16 bytes but holds
// no data, are unreadable.
TEST(ReadableSpanTest, TensorsWithoutStorageOrDataAreUnreadable) {
  EXPECT_FALSE(
      fbgemm_gpu::readable_span<int32_t>(without_storage()).has_value());
  EXPECT_FALSE(
      fbgemm_gpu::readable_span<uint8_t>(buffer_without_data()).has_value());
}

// ---------------------------------------------------------------------------
// run_tables_with_cross_table_prefetch: the table loop, the cache lines it
// hints, and its profiler event
// ---------------------------------------------------------------------------

// The lines a pass should hint for one row: the row's first byte, then the
// first byte of each later 64-byte line it overlaps.
std::vector<const uint8_t*> lines_of(const uint8_t* row, int64_t row_bytes) {
  constexpr uintptr_t kLine = 64;
  const auto first = reinterpret_cast<uintptr_t>(row);
  std::vector<const uint8_t*> lines = {row};
  for (uintptr_t line = first / kLine + 1;
       line <= (first + row_bytes - 1) / kLine;
       ++line) {
    lines.push_back(row + (line * kLine - first));
  }
  return lines;
}

// One step of a table loop: table `ran` ran or, if ran is -1, `line` was
// hinted.
struct LoopEvent {
  int ran = -1;
  const uint8_t* line = nullptr;

  bool operator==(const LoopEvent&) const = default;
};

void PrintTo(const LoopEvent& event, std::ostream* os) {
  if (event.ran >= 0) {
    *os << "ran " << event.ran;
  } else {
    *os << "hint " << static_cast<const void*>(event.line);
  }
}

// The hints of `lines`, as trace events.
std::vector<LoopEvent> hints_of(const std::vector<const uint8_t*>& lines) {
  std::vector<LoopEvent> events;
  events.reserve(lines.size());
  for (const uint8_t* line : lines) {
    events.push_back({.line = line});
  }
  return events;
}

// What one call did: the tables it ran and the lines it hinted, each in order,
// and both in one trace in the order they happened.
struct TableLoop {
  std::vector<int> ran;
  std::vector<const uint8_t*> lines;
  std::vector<LoopEvent> trace;

  void record_run(int t) {
    ran.push_back(t);
    trace.push_back({.ran = t});
  }
};

// Records each line a pass hints: the test seam for the hardware prefetch.
struct RecordLines {
  TableLoop* loop;

  void operator()(const uint8_t* line) const {
    loop->lines.push_back(line);
    loop->trace.push_back({.line = line});
  }
};

// Runs the B=1 lookup of `set` over its tables with K = rows_ahead, each table
// first rejecting DEVICE placement as run_chunk does, into `loop`.
void run_tables(
    const TableSet& set,
    const std::vector<int64_t>& indices,
    const std::vector<int64_t>& offsets,
    int rows_ahead,
    TableLoop& loop) {
  fbgemm_gpu::run_tables_with_cross_table_prefetch(
      std::optional{LookupIndices<int64_t>{indices, offsets, 1}},
      std::optional{set.tables()},
      0,
      static_cast<int>(offsets.size()) - 1,
      rows_ahead,
      [&](int t) {
        TORCH_CHECK(
            static_cast<PlacementType>(set.placements.at(t)) !=
            PlacementType::DEVICE);
        loop.record_run(t);
      },
      RecordLines{&loop});
}

TableLoop run_tables(
    const TableSet& set,
    const std::vector<int64_t>& indices,
    const std::vector<int64_t>& offsets,
    int rows_ahead = 8) {
  TableLoop loop;
  run_tables(set, indices, offsets, rows_ahead, loop);
  return loop;
}

// The error `run` raises, without its backtrace, or "" if it raises none.
template <typename Run>
std::string error_of(const Run& run) {
  try {
    run();
  } catch (const c10::Error& e) {
    return e.what_without_backtrace();
  }
  return "";
}

// Three HOST INT8 tables of two 8-byte rows (D=4), at 0, 16 and 32.
TableSet three_tables() {
  return {
      .host = at::zeros({48}, at::kByte),
      .placements = {kHost, kHost, kHost},
      .weight_tys = std::vector<uint8_t>(3, kInt8),
      .weights_offsets = {0, 16, 32},
      .D_offsets = {0, 4, 8, 12},
      .sorted_offsets = {0, 16, 32},
  };
}

// Two HOST INT8 tables of two 96-byte rows each (D=92 plus 4 bytes of
// scale/bias), so each row spans two or three cache lines. Table 1's ids are
// 0, 1 and 2; row 2 is past its end.
struct TwoHostTables {
  static constexpr int64_t kRow = 96;

  TableSet set{
      .host = at::zeros({4 * kRow}, at::kByte),
      .placements = {kHost, kHost},
      .weight_tys = {kInt8, kInt8},
      .weights_offsets = {0, 2 * kRow},
      .D_offsets = {0, 92, 184},
      .sorted_offsets = {0, 2 * kRow},
  };
  std::vector<int64_t> indices = {0, 1, 0, 1, 2};
  std::vector<int64_t> offsets = {0, 2, 5};

  TableLoop run(int rows_ahead = 8) const {
    return run_tables(set, indices, offsets, rows_ahead);
  }

  // What a pass hints before table 0 runs: every line of table 1's rows 0
  // and 1.
  std::vector<const uint8_t*> table1_lines() const {
    const uint8_t* table1 = data_of(set.host) + 2 * kRow;
    auto lines = lines_of(table1, kRow);
    const auto row1 = lines_of(table1 + kRow, kRow);
    lines.insert(lines.end(), row1.begin(), row1.end());
    return lines;
  }
};

// Without the profiler the pass hints through the same emitter, so dropping
// the hints from the unprofiled path fails here.
TEST(RunTablesWithCrossTablePrefetchTest, UnprofiledPassHintsEveryRowLine) {
  const at::DisableRecordFunctionGuard no_profiler;
  const TwoHostTables lookup;

  const auto loop = lookup.run();

  EXPECT_EQ(loop.ran, (std::vector<int>{0, 1}));
  EXPECT_EQ(loop.lines, lookup.table1_lines());
}

std::vector<std::pair<std::string, int64_t>>* recorded_events = nullptr;

// Records each USER_SCOPE event with its "hints" kwinput (-1 if none).
std::unique_ptr<at::ObserverContext> record_event(
    const at::RecordFunction& fn) {
  const auto kwinputs = fn.kwinputs();
  const auto hints = kwinputs.find("hints");
  recorded_events->emplace_back(
      fn.name(), hints == kwinputs.end() ? -1 : hints->second.toInt());
  return nullptr;
}

// Under the profiler the same lines are hinted, and one event with a fixed
// name carries the number of rows hinted.
TEST(RunTablesWithCrossTablePrefetchTest, ReportsTheHintCountToTheProfiler) {
  std::vector<std::pair<std::string, int64_t>> events;
  recorded_events = &events;
  const auto handle = at::addThreadLocalCallback(
      at::RecordFunctionCallback(record_event)
          .scopes({at::RecordScope::USER_SCOPE}));
  const TwoHostTables lookup;

  const auto loop = lookup.run();

  at::removeCallback(handle);
  recorded_events = nullptr;
  EXPECT_EQ(loop.ran, (std::vector<int>{0, 1}));
  EXPECT_EQ(loop.lines, lookup.table1_lines());
  const std::vector<std::pair<std::string, int64_t>> expected = {
      {"fbgemm::tbe_cpu_cross_table_prefetch", 2}};
  EXPECT_EQ(events, expected);
}

// Before table t runs, the pass hints what the next table reads: with K=1 and
// one id per table, table t + 1's row is hinted right before table t runs, a
// whole table ahead of its use. Hinting after table t ran would leave the same
// lines in the same order, with no lead time.
TEST(
    RunTablesWithCrossTablePrefetchTest,
    HintsTheNextTableBeforeTheCurrentOneRuns) {
  const auto set = three_tables();
  const uint8_t* host = data_of(set.host);

  const auto loop = run_tables(set, {0, 1, 0}, {0, 1, 2, 3}, /*rows_ahead=*/1);

  // Table 1's id 1 is its row 1, at 16 + 8; table 2's id 0 is its row 0.
  auto expected = hints_of(lines_of(host + 24, 8));
  expected.push_back({.ran = 0});
  const auto table2_hints = hints_of(lines_of(host + 32, 8));
  expected.insert(expected.end(), table2_hints.begin(), table2_hints.end());
  expected.push_back({.ran = 1});
  expected.push_back({.ran = 2});
  EXPECT_EQ(loop.trace, expected);
}

// run_chunk raises at a DEVICE table before it reads its weights. With table 0
// on DEVICE, K > 0 raises what K = 0 raises and hints nothing first: table 1,
// whose rows would be hinted otherwise, is not sized ahead of that error.
TEST(RunTablesWithCrossTablePrefetchTest, DeviceTableErrorComesFirst) {
  TwoHostTables lookup;
  lookup.set.placements = {kDevice, kHost};
  TableLoop off;
  TableLoop on;

  const auto error_off = error_of(
      [&] { run_tables(lookup.set, lookup.indices, lookup.offsets, 0, off); });
  const auto error_on = error_of(
      [&] { run_tables(lookup.set, lookup.indices, lookup.offsets, 8, on); });

  EXPECT_NE(error_off, "");
  EXPECT_EQ(error_on, error_off);
  EXPECT_TRUE(on.ran.empty());
  EXPECT_TRUE(on.lines.empty());
}

// A DEVICE table in the middle of the range also turns the pass off, although
// the HOST table after it has a row to hint: table 0 runs, table 1 raises,
// and nothing is hinted before either.
TEST(RunTablesWithCrossTablePrefetchTest, DeviceTableMidRangeTurnsThePassOff) {
  auto set = three_tables();
  set.placements[1] = kDevice;
  const std::vector<int64_t> indices = {0, 1, 1};
  const std::vector<int64_t> offsets = {0, 1, 2, 3};
  TableLoop off;
  TableLoop on;

  const auto error_off =
      error_of([&] { run_tables(set, indices, offsets, 0, off); });
  const auto error_on =
      error_of([&] { run_tables(set, indices, offsets, 8, on); });

  EXPECT_NE(error_off, "");
  EXPECT_EQ(error_on, error_off);
  EXPECT_EQ(on.ran, (std::vector<int>{0}));
  EXPECT_TRUE(on.lines.empty());
}

std::vector<const at::Tensor*>* recorded_reads = nullptr;

// Records which weights buffer is read, then reads it as the lookup does.
std::span<const uint8_t> record_read(const at::Tensor& weights) {
  recorded_reads->push_back(&weights);
  return fbgemm_gpu::readable_weights(weights);
}

// A weights buffer is read once, the first time a table selects it, and a uvm
// buffer no table selects is never read: with three HOST tables, the pass
// hints rows of tables 1 and 2 yet reads only the dev buffer, once, and a uvm
// tensor whose data was freed or may not be read leaves the run as it is.
TEST(
    RunTablesWithCrossTablePrefetchTest,
    ReadsTheSelectedBufferOnceAndTheUnusedOneNever) {
  for (const auto& uvm : {freed_buffer(), forbidden_buffer()}) {
    std::vector<const at::Tensor*> reads;
    recorded_reads = &reads;
    auto set = three_tables();
    set.uvm = uvm;
    set.read = record_read;
    const uint8_t* host = data_of(set.host);

    // Table 1's id 1 is its row 1, at 16 + 8; table 2's id 0 is its row 0.
    const auto loop = run_tables(set, {0, 1, 0}, {0, 1, 2, 3});

    recorded_reads = nullptr;
    auto expected = lines_of(host + 24, 8);
    const auto table2_lines = lines_of(host + 32, 8);
    expected.insert(expected.end(), table2_lines.begin(), table2_lines.end());
    EXPECT_EQ(loop.ran, (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(loop.lines, expected);
    EXPECT_EQ(reads, (std::vector<const at::Tensor*>{&set.host}));
  }
}

// Two HOST INT8 tables of three 8-byte rows (D=4) as tensors, B=1. Table 0's
// only id, 3, is past its rows, so the lookup raises at table 0; table 1's id
// is 0.
struct TensorLookup {
  at::Tensor indices = at::tensor(std::vector<int64_t>{3, 0});
  at::Tensor offsets = at::tensor(std::vector<int64_t>{0, 1, 2});
  at::Tensor placements = at::tensor(std::vector<int32_t>{kHost, kHost});
  at::Tensor weight_tys = at::tensor(std::vector<uint8_t>{kInt8, kInt8});
  at::Tensor weights_offsets = at::tensor(std::vector<int64_t>{0, 24});
  at::Tensor D_offsets = at::tensor(std::vector<int32_t>{0, 4, 8});
  std::vector<int64_t> sorted_offsets = {0, 24};
  at::Tensor host = at::zeros({48}, at::kByte);
  at::Tensor uvm = at::empty({0}, at::kByte);

  // Table t as run_chunk reads it, through the tensors' data pointers: its
  // placement, its bag's two offsets and its ids. Raises where run_chunk does,
  // at a DEVICE table or an id past the table's three rows.
  void run_table(int t, TableLoop& loop) const {
    TORCH_CHECK(
        static_cast<PlacementType>(placements.const_data_ptr<int32_t>()[t]) !=
        PlacementType::DEVICE);
    const int64_t* bag = offsets.const_data_ptr<int64_t>() + t;
    const int64_t* ids = indices.const_data_ptr<int64_t>();
    for (int64_t p = bag[0]; p < bag[1]; ++p) {
      TORCH_CHECK(
          0 <= ids[p] && ids[p] < 3,
          "Index ",
          p,
          " is out of bounds: ",
          ids[p]);
    }
    loop.record_run(t);
  }

  // The error the lookup raises with K = 0, which runs the plain loop.
  std::string error_without_prefetch(TableLoop& loop) const {
    return error_of([&] {
      for (int t = 0; t < 2; ++t) {
        run_table(t, loop);
      }
    });
  }

  // The per-table views, made from the tensors as the lookup makes them.
  std::optional<LookupTables> tables() const {
    return fbgemm_gpu::readable_lookup_tables(
        placements,
        weight_tys,
        weights_offsets,
        D_offsets,
        sorted_offsets,
        host,
        uvm,
        /*row_alignment=*/1,
        /*scale_bias_last=*/false);
  }

  // The error the lookup raises with K = rows_ahead, its views made from the
  // tensors as the lookup makes them.
  std::string error_with_prefetch(int rows_ahead, TableLoop& loop) const {
    return error_of([&] {
      fbgemm_gpu::run_tables_with_cross_table_prefetch(
          fbgemm_gpu::readable_lookup_indices<int64_t>(indices, offsets, 1),
          tables(),
          0,
          2,
          rows_ahead,
          [&](int t) { run_table(t, loop); },
          RecordLines{&loop});
    });
  }
};

// With every tensor backed, K > 0 hints table 1's row before table 0 raises
// the error K = 0 raises.
TEST(RunTablesWithCrossTablePrefetchTest, BackedLookupHintsBeforeTheError) {
  const TensorLookup lookup;
  TableLoop off;
  TableLoop on;

  const auto error_off = lookup.error_without_prefetch(off);
  const auto error_on = lookup.error_with_prefetch(8, on);

  EXPECT_NE(error_off, "");
  EXPECT_EQ(error_on, error_off);
  EXPECT_EQ(on.lines, lines_of(data_of(lookup.host) + 24, 8));
}

// A tensor keeps its shape when its storage is resized smaller, so numel()
// bounds nothing. With `tensor` of the lookup reallocated to its first `kept`
// elements, leaving unbacked an element only K > 0 would read, table 0 still
// raises first, so K = 0 reads none of them; K > 0 must run the plain loop too
// (ASAN reports a read past an allocation) and raise the same error.
void expect_plain_loop_when_short(
    at::Tensor TensorLookup::* tensor,
    int64_t kept) {
  TableLoop backed;
  const auto error = TensorLookup{}.error_without_prefetch(backed);
  TensorLookup lookup;
  lookup.*tensor = shortened(lookup.*tensor, kept);
  TableLoop off;
  TableLoop on;

  const auto error_off = lookup.error_without_prefetch(off);
  const auto error_on = lookup.error_with_prefetch(8, on);

  EXPECT_EQ(error_off, error);
  EXPECT_EQ(error_on, error);
  EXPECT_TRUE(on.ran.empty());
  EXPECT_TRUE(on.lines.empty());
}

// Table 1's placement is unbacked; the DEVICE scan would read it.
TEST(RunTablesWithCrossTablePrefetchTest, ShortPlacementsRunThePlainLoop) {
  expect_plain_loop_when_short(&TensorLookup::placements, 1);
}

// The terminal offset is unbacked; the boundary scan would read it.
TEST(RunTablesWithCrossTablePrefetchTest, ShortOffsetsRunThePlainLoop) {
  expect_plain_loop_when_short(&TensorLookup::offsets, 2);
}

// Table 1's id is unbacked; the window before table 0 would read it.
TEST(RunTablesWithCrossTablePrefetchTest, ShortIndicesRunThePlainLoop) {
  expect_plain_loop_when_short(&TensorLookup::indices, 1);
}

// The two tables of TensorLookup with index_t ids {0, 0}, copied to `shift`
// bytes past an aligned address (copy_at), and offsets {0, 1, 2}. Table 0
// raises before it reads an id, as run_chunk does for an FP8 table whose
// exponent bits are not positive, so K = 0 never reads the ids; a pass reads
// table 1's id before table 0 runs, to hint its row 0.
template <typename index_t>
struct ShiftedIdsLookup {
  TensorLookup metadata;
  at::Tensor indices;
  at::Tensor offsets = at::tensor(std::vector<index_t>{0, 1, 2});

  explicit ShiftedIdsLookup(int64_t shift)
      : indices{copy_at(at::tensor(std::vector<index_t>{0, 0}), shift)} {}

  static void run_table(int t, TableLoop& loop) {
    TORCH_CHECK(t != 0, "FP8 requires fp8_exponent_bits > 0");
    loop.record_run(t);
  }

  // The error the lookup raises with K = rows_ahead; K = 0 is the plain loop.
  std::string error(int rows_ahead, TableLoop& loop) const {
    return error_of([&] {
      if (rows_ahead == 0) {
        for (int t = 0; t < 2; ++t) {
          run_table(t, loop);
        }
        return;
      }
      fbgemm_gpu::run_tables_with_cross_table_prefetch(
          fbgemm_gpu::readable_lookup_indices<index_t>(indices, offsets, 1),
          metadata.tables(),
          0,
          2,
          rows_ahead,
          [&](int t) { run_table(t, loop); },
          RecordLines{&loop});
    });
  }
};

template <typename T>
class MisalignedIndexTensorsTest : public ::testing::Test {};

TYPED_TEST_SUITE(MisalignedIndexTensorsTest, IndexTypes);

// Ids that are backed but start 1 byte past an aligned address: a pass would
// load table 1's id from a misaligned address before table 0 runs (undefined
// behavior, which UBSan's alignment check reports), so K > 0 runs the plain
// loop and raises the error K = 0 raises.
TYPED_TEST(MisalignedIndexTensorsTest, MisalignedIdsRunThePlainLoop) {
  const ShiftedIdsLookup<TypeParam> lookup(/*shift=*/1);
  TableLoop off;
  TableLoop on;

  const auto error_off = lookup.error(0, off);
  const auto error_on = lookup.error(8, on);

  EXPECT_NE(error_off, "");
  EXPECT_EQ(error_on, error_off);
  EXPECT_TRUE(on.ran.empty());
  EXPECT_TRUE(on.lines.empty());
}

// The same ids at an aligned address: K > 0 hints table 1's row before the
// error K = 0 raises.
TYPED_TEST(MisalignedIndexTensorsTest, AlignedIdsHintBeforeTheError) {
  const ShiftedIdsLookup<TypeParam> lookup(/*shift=*/0);
  TableLoop off;
  TableLoop on;

  const auto error_off = lookup.error(0, off);
  const auto error_on = lookup.error(8, on);

  EXPECT_NE(error_off, "");
  EXPECT_EQ(error_on, error_off);
  EXPECT_EQ(
      on.trace, hints_of(lines_of(data_of(lookup.metadata.host) + 24, 8)));
}

// Offsets that are backed but misaligned give no index views, so the boundary
// scan never loads them; the same offsets aligned do.
TYPED_TEST(MisalignedIndexTensorsTest, MisalignedOffsetsGiveNoViews) {
  using index_t = TypeParam;
  const auto indices = at::tensor(std::vector<index_t>{0, 0});
  const auto offsets = at::tensor(std::vector<index_t>{0, 1, 2});

  EXPECT_FALSE(
      fbgemm_gpu::readable_lookup_indices<index_t>(
          indices, copy_at(offsets, 1), 1)
          .has_value());
  EXPECT_TRUE(
      fbgemm_gpu::readable_lookup_indices<index_t>(
          indices, copy_at(offsets, 0), 1)
          .has_value());
}

// Placements and D offsets (int32) and weights offsets (int64) that are
// backed but misaligned give no table views; aligned, they do.
TEST(RunTablesWithCrossTablePrefetchTest, MisalignedMetadataGivesNoViews) {
  for (const auto member :
       {&TensorLookup::placements,
        &TensorLookup::D_offsets,
        &TensorLookup::weights_offsets}) {
    TensorLookup misaligned;
    misaligned.*member = copy_at(misaligned.*member, 1);
    TensorLookup aligned;
    aligned.*member = copy_at(aligned.*member, 0);

    EXPECT_FALSE(misaligned.tables().has_value());
    EXPECT_TRUE(aligned.tables().has_value());
  }
}

// The MANAGED table at 16 of mixed_placements ends at 32 by the lookup's
// count, past its 24-byte buffer: its row 0 is hinted and its row 1 is not.
TEST(
    RunTablesWithCrossTablePrefetchTest,
    HintsOnlyRowsInsideTheSelectedBuffer) {
  const auto set = mixed_placements();
  // Tables 0 to 3: table 0 has id 0, tables 1 and 2 none, table 3 ids 0, 1.
  const std::vector<int64_t> indices = {0, 0, 1};
  const std::vector<int64_t> offsets = {0, 1, 1, 1, 3};

  const auto loop = run_tables(set, indices, offsets);

  EXPECT_EQ(loop.ran, (std::vector<int>{0, 1, 2, 3}));
  EXPECT_EQ(loop.lines, lines_of(data_of(set.uvm) + 16, 8));
}

// FP32 rows padded to 17 bytes are read 16 bytes apart (input_stride = 17 /
// sizeof(float) elements). At row 70 that is 70 bytes before where a 17-byte
// stride would point, in another cache line; the pass hints the kernel's.
TEST(RunTablesWithCrossTablePrefetchTest, FloatRowHintsFollowTheKernelStride) {
  constexpr int64_t kPadded = 17;
  constexpr int64_t kFloatBytes = sizeof(float);
  constexpr int64_t kKernelStride = kPadded / kFloatBytes * kFloatBytes;
  constexpr int64_t kRow = 70;
  // Table 0 has one row at 0; table 1 has 72 rows from byte 17.
  const TableSet set{
      .host = at::zeros({kPadded + kPadded * 72}, at::kByte),
      .placements = {kHost, kHost},
      .weight_tys = {kFp32, kFp32},
      .weights_offsets = {0, kPadded},
      .D_offsets = {0, 4, 8},
      .sorted_offsets = {0, kPadded},
      .row_alignment = kPadded,
  };
  const uint8_t* table1 = data_of(set.host) + kPadded;
  const uint8_t* kernel_row = table1 + kRow * kKernelStride;
  const auto line = [](const uint8_t* p) {
    return reinterpret_cast<uintptr_t>(p) / 64;
  };
  ASSERT_NE(line(kernel_row), line(table1 + kRow * kPadded));

  const auto loop = run_tables(set, {0, kRow}, {0, 1, 2});

  EXPECT_EQ(loop.lines, lines_of(kernel_row, kKernelStride));
}

} // namespace
