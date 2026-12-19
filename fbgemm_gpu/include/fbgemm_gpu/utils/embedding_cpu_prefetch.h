/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <c10/util/Logging.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "fbgemm_gpu/embedding_common.h"

namespace fbgemm_gpu {

// ---------------------------------------------------------------------------
// Cross-table prefetch for the serial pooled CPU int-nbit TBE.
//
// The int-nbit kernels prefetch a fixed distance ahead inside the index list
// they are given, so their look-ahead stops at the end of each table: the
// first rows of the next table are always cold, dependent loads. Lookups that
// spread a few dozen random reads over hundreds of tables in one call (B=1
// request-only lookups) stall on memory latency at every table boundary.
// CrossTablePrefetcher walks the flat index list ahead of the table loop so
// the next tables' rows are already in flight when their kernel starts. It only
// issues prefetches, so within the input contract below results are bitwise
// identical.
//
// The prefetcher reads input the lookup has not validated yet, so it checks
// before it reads or forms an address: every index and metadata tensor must be
// backed by its storage and aligned for its element type or the range runs the
// plain loop, table boundaries must be ordered and inside the index list, a
// table's row size must be one the lookup computes exactly, a weights buffer
// is read only once a table selects it and only if its data is usable, and a
// row is hinted only if it lies inside that buffer. Anything else is skipped
// silently, and a lookup with a DEVICE table gets no prefetch at all.
//
// Input contract, the lookup's own for the values it reads: the index and
// metadata tensors are fully initialized, host-readable and not modified
// during the call. Within it, the pass reads only their elements inside the
// checked extents. Outside it, behavior is unspecified with or without
// prefetch.
//
// Everything here is inert unless FBGEMM_TBE_CROSS_TABLE_PREFETCH is set.
// ---------------------------------------------------------------------------

// Like get_env_int, but 0 is a valid value ("off"); negative or malformed
// values keep the default.
inline int get_env_non_negative_int(const char* name, int default_val) {
  const char* env = std::getenv(name);
  if (!env || *env == '\0') {
    return default_val;
  }
  int val = 0;
  auto [ptr, ec] = std::from_chars(env, env + std::strlen(env), val);
  if (ec != std::errc{} || *ptr != '\0' || val < 0) {
    return default_val;
  }
  return val;
}

// Index positions past the end of the current table to keep prefetched, from
// env FBGEMM_TBE_CROSS_TABLE_PREFETCH. 0 = off. Read and logged once per
// process.
inline int get_tbe_cross_table_prefetch_rows() {
  static const int n = [] {
    const int rows =
        get_env_non_negative_int("FBGEMM_TBE_CROSS_TABLE_PREFETCH", 0);
    LOG(INFO) << "FBGEMM_TBE_CROSS_TABLE_PREFETCH effective K=" << rows;
    return rows;
  }();
  return n;
}

// Prefetches the cache line holding `line` for reading, with high temporal
// locality.
struct PrefetchLine {
  void operator()([[maybe_unused]] const uint8_t* line) const {
#ifndef _WIN32
    __builtin_prefetch(line, 0, 3);
#endif
  }
};

// Hints every cache line of each row it is given through hint_line: the row's
// first byte, then the first byte of each later line the row overlaps. Counts
// the rows into *rows_hinted when that is set (only while a RecordFunction
// callback is active; otherwise nothing is counted).
template <typename LineHint>
struct RowLineHints {
  LineHint hint_line;
  int64_t* rows_hinted = nullptr;

  void operator()(const uint8_t* row, int64_t row_bytes) const {
    constexpr int64_t kLine = 64;
    const auto misalign = static_cast<int64_t>(
        reinterpret_cast<uintptr_t>(row) % uintptr_t{kLine});
    for (int64_t off = -misalign; off < row_bytes; off += kLine) {
      hint_line(row + std::max<int64_t>(off, 0));
    }
    if (rows_hinted != nullptr) {
      ++*rows_hinted;
    }
  }
};

// The elements of `tensor`, or nullopt unless it is a contiguous strided CPU
// tensor of T with concrete sizes whose storage data is allocated and may be
// read, and whose storage holds every element at an address aligned for T:
// storage_offset() >= 0 and, with capacity = nbytes / sizeof(T),
// offset <= capacity and numel <= capacity - offset (compared without
// overflow), and data + offset * sizeof(T) a multiple of alignof(T), checked
// before a T* is formed. numel() alone bounds nothing, as a tensor keeps its
// shape when its storage is resized smaller, and a storage can start at any
// address (at::from_blob). Unless a tensor subclass overrides its layout,
// device, sizes or strides, it throws for none of the states it checks. An
// empty tensor gives an empty span.
template <typename T>
std::optional<std::span<const T>> readable_span(const at::Tensor& tensor) {
  if (!tensor.defined() ||
      tensor.unsafeGetTensorImpl()->has_symbolic_sizes_strides() ||
      tensor.layout() != at::kStrided || !tensor.is_cpu() ||
      !tensor.dtype().Match<T>() || !tensor.is_contiguous()) {
    return std::nullopt;
  }
  if (tensor.numel() == 0) {
    return std::span<const T>{};
  }
  if (!tensor.has_storage()) {
    return std::nullopt;
  }
  // unsafe_storage() skips storage()'s access check; these rule out, without
  // throwing, a storage whose data may not be read, is not allocated or has a
  // symbolic size.
  const c10::StorageImpl* storage =
      tensor.unsafeGetTensorImpl()->unsafe_storage().unsafeGetStorageImpl();
  if (storage == nullptr || storage->throw_on_immutable_data_ptr() ||
      storage->data() == nullptr || storage->sym_nbytes().is_heap_allocated()) {
    return std::nullopt;
  }
  const int64_t offset = tensor.storage_offset();
  const uint64_t capacity = storage->nbytes() / sizeof(T);
  const auto numel = static_cast<uint64_t>(tensor.numel());
  if (offset < 0 || static_cast<uint64_t>(offset) > capacity ||
      numel > capacity - static_cast<uint64_t>(offset)) {
    return std::nullopt;
  }
  const auto first_element = reinterpret_cast<uintptr_t>(storage->data()) +
      static_cast<uintptr_t>(offset) * sizeof(T);
  if (first_element % alignof(T) != 0) {
    return std::nullopt;
  }
  return std::span<const T>{
      static_cast<const T*>(storage->data()) + offset,
      static_cast<size_t>(numel)};
}

// The bytes of a weights buffer (dev_weights or uvm_weights) as readable_span
// gives them, or none if it gives none.
inline std::span<const uint8_t> readable_weights(const at::Tensor& weights) {
  return readable_span<uint8_t>(weights).value_or(std::span<const uint8_t>{});
}

// A weights buffer (dev_weights or uvm_weights) whose bytes are read from its
// tensor (readable_weights) the first time a table selects it, so a buffer no
// table reads is never touched. One per table loop: not thread-safe.
class WeightsBuffer {
 public:
  using Reader = std::span<const uint8_t> (*)(const at::Tensor&);

  WeightsBuffer() = default;
  // Keeps a pointer to the tensor, which must outlive it. `read` gives its
  // bytes (tests pass a recorder).
  explicit WeightsBuffer(
      const at::Tensor& tensor,
      Reader read = readable_weights)
      : tensor_{&tensor}, read_{read} {}
  explicit WeightsBuffer(at::Tensor&&, Reader = readable_weights) = delete;

  std::span<const uint8_t> bytes() const {
    if (!bytes_.has_value()) {
      bytes_ =
          tensor_ == nullptr ? std::span<const uint8_t>{} : read_(*tensor_);
    }
    return *bytes_;
  }

 private:
  const at::Tensor* tensor_ = nullptr;
  Reader read_ = readable_weights;
  mutable std::optional<std::span<const uint8_t>> bytes_;
};

// nbit::padded_row_size_in_bytes with the lookup's scale/bias size, for the
// six weight types the CPU lookup runs, computed in 64 bits. 0 for any other
// weight type, a dim or alignment outside [1, INT32_MAX], or a padded size
// past INT32_MAX, as the lookup computes it in int32. On inputs where the
// lookup's int32 arithmetic is defined, a result that is not 0 is the
// lookup's row size.
inline int64_t checked_row_bytes(
    int64_t dim,
    SparseType weight_ty,
    int64_t row_alignment,
    bool scale_bias_last) {
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  if (dim <= 0 || dim > kInt32Max || row_alignment <= 0 ||
      row_alignment > kInt32Max) {
    return 0;
  }
  const int64_t scale_bias_bytes =
      (weight_ty == SparseType::INT8 && scale_bias_last) ? 8 : 4;
  int64_t raw_bytes = 0;
  switch (weight_ty) {
    case SparseType::FP32:
      raw_bytes = dim * 4;
      break;
    case SparseType::FP16:
      raw_bytes = dim * 2;
      break;
    case SparseType::FP8:
      raw_bytes = dim;
      break;
    case SparseType::INT8:
      raw_bytes = dim + scale_bias_bytes;
      break;
    case SparseType::INT4:
      raw_bytes = dim / 2 + scale_bias_bytes;
      break;
    case SparseType::INT2:
      raw_bytes = dim / 4 + scale_bias_bytes;
      break;
    default:
      return 0;
  }
  const int64_t padded_bytes =
      (raw_bytes + row_alignment - 1) / row_alignment * row_alignment;
  return padded_bytes <= kInt32Max ? padded_bytes : 0;
}

// Bytes from one row to the next as the kernels read a table of row_bytes
// rows: the FP16 and FP32 kernels step input_stride = row_bytes / sizeof(T)
// whole elements, the others row_bytes bytes.
inline int64_t kernel_row_stride(SparseType weight_ty, int64_t row_bytes) {
  const int64_t element_bytes = weight_ty == SparseType::FP32 ? 4
      : weight_ty == SparseType::FP16                         ? 2
                                                              : 1;
  return row_bytes / element_bytes * element_bytes;
}

// Rows of one table that are safe to prefetch: rows [0, num_rows), row_bytes
// apart and row_bytes long, starting at base, all lie inside the table's
// weights buffer. num_rows == 0 means "no hints".
struct TableRows {
  const uint8_t* base = nullptr;
  int64_t row_bytes = 0;
  int64_t num_rows = 0;

  bool operator==(const TableRows&) const = default;
};

// The rows the lookup counts in bytes [begin, end) of a table, (end - begin) /
// padded_bytes, row_stride apart as the kernel reads them, up to the last row
// that fits in `buffer`: end can lie past the buffer, as the lookup ends a
// table at the next sorted offset of either buffer. None unless
// 0 <= begin <= end, begin <= buffer size and 0 < row_stride <= padded_bytes,
// which keeps every row inside both [begin, end) and the buffer.
inline TableRows rows_in_span(
    std::span<const uint8_t> buffer,
    int64_t begin,
    int64_t end,
    int64_t padded_bytes,
    int64_t row_stride) {
  const auto buffer_end = static_cast<int64_t>(buffer.size());
  if (buffer.empty() || row_stride <= 0 || row_stride > padded_bytes ||
      begin < 0 || begin > end || begin > buffer_end) {
    return {};
  }
  return {
      buffer.data() + begin,
      row_stride,
      std::min(
          (end - begin) / padded_bytes, (buffer_end - begin) / row_stride)};
}

// The per-table metadata of one pooled lookup, as run_chunk reads it. Each
// span is the readable extent of its array (readable_span). sorted_offsets is
// run_chunk's physical_offsets (the sorted, unique weights_offsets of all
// placements).
struct LookupTables {
  std::span<const int32_t> placements;
  std::span<const uint8_t> weight_tys;
  std::span<const int64_t> weights_offsets;
  std::span<const int32_t> D_offsets;
  std::span<const int64_t> sorted_offsets;
  WeightsBuffer host_weights;
  WeightsBuffer uvm_weights;
  int64_t row_alignment;
  bool scale_bias_last;
};

// The LookupTables of one pooled lookup's tensors, or nullopt unless
// placements, weight_tys, weights_offsets and D_offsets are all readable
// (readable_span). The weights buffers are read later, when a table selects
// one (WeightsBuffer), and must outlive the result.
inline std::optional<LookupTables> readable_lookup_tables(
    const at::Tensor& placements,
    const at::Tensor& weight_tys,
    const at::Tensor& weights_offsets,
    const at::Tensor& D_offsets,
    std::span<const int64_t> sorted_offsets,
    const at::Tensor& host_weights,
    const at::Tensor& uvm_weights,
    int64_t row_alignment,
    bool scale_bias_last) {
  const auto placements_span = readable_span<int32_t>(placements);
  const auto weight_tys_span = readable_span<uint8_t>(weight_tys);
  const auto weights_offsets_span = readable_span<int64_t>(weights_offsets);
  const auto D_offsets_span = readable_span<int32_t>(D_offsets);
  if (!placements_span || !weight_tys_span || !weights_offsets_span ||
      !D_offsets_span) {
    return std::nullopt;
  }
  return LookupTables{
      .placements = *placements_span,
      .weight_tys = *weight_tys_span,
      .weights_offsets = *weights_offsets_span,
      .D_offsets = *D_offsets_span,
      .sorted_offsets = sorted_offsets,
      .host_weights = WeightsBuffer{host_weights},
      .uvm_weights = WeightsBuffer{uvm_weights},
      .row_alignment = row_alignment,
      .scale_bias_last = scale_bias_last,
  };
}

// The rows of table t that run_chunk would accept and that lie inside the
// buffer it reads for t (dev_weights for HOST, uvm_weights otherwise), at the
// stride t's kernel reads them. None if t's metadata is unreadable, t is a
// DEVICE table, or its weight type or row size is one checked_row_bytes
// rejects; the buffer is read only after these checks pass. run_chunk ends t
// at the next sorted offset, which can belong to the other buffer, so the rows
// that do not fit in t's buffer are dropped.
inline TableRows prefetchable_rows(const LookupTables& tables, int t) {
  const auto table = static_cast<size_t>(t);
  if (t < 0 || table >= tables.placements.size() ||
      table >= tables.weight_tys.size() ||
      table >= tables.weights_offsets.size() ||
      table + 1 >= tables.D_offsets.size()) {
    return {};
  }
  const auto placement = static_cast<PlacementType>(tables.placements[table]);
  const auto weight_ty = static_cast<SparseType>(tables.weight_tys[table]);
  const int64_t row_bytes = checked_row_bytes(
      int64_t{tables.D_offsets[table + 1]} - tables.D_offsets[table],
      weight_ty,
      tables.row_alignment,
      tables.scale_bias_last);
  if (placement == PlacementType::DEVICE || row_bytes == 0) {
    return {};
  }
  const auto buffer = placement == PlacementType::HOST
      ? tables.host_weights.bytes()
      : tables.uvm_weights.bytes();
  const int64_t begin = tables.weights_offsets[table];
  const auto next = std::ranges::upper_bound(tables.sorted_offsets, begin);
  const int64_t end = next != tables.sorted_offsets.end()
      ? *next
      : static_cast<int64_t>(buffer.size());
  return rows_in_span(
      buffer, begin, end, row_bytes, kernel_row_stride(weight_ty, row_bytes));
}

// Whether a table of [begin_table, end_table) is placed on DEVICE, as far as
// placements reaches. run_chunk rejects such a table before it reads its
// weights.
inline bool has_device_table(
    std::span<const int32_t> placements,
    int begin_table,
    int end_table) {
  const auto end =
      std::min<int64_t>(end_table, static_cast<int64_t>(placements.size()));
  for (int64_t t = std::max(begin_table, 0); t < end; ++t) {
    if (static_cast<PlacementType>(placements[static_cast<size_t>(t)]) ==
        PlacementType::DEVICE) {
      return true;
    }
  }
  return false;
}

// The flat index list of one pooled lookup: table t owns index positions
// [offsets[t * batch_size], offsets[(t + 1) * batch_size]).
template <typename index_t>
struct LookupIndices {
  std::span<const index_t> indices;
  std::span<const index_t> offsets;
  int64_t batch_size;
};

// The LookupIndices of one pooled lookup's tensors, or nullopt unless indices
// and offsets are both readable (readable_span).
template <typename index_t>
std::optional<LookupIndices<index_t>> readable_lookup_indices(
    const at::Tensor& indices,
    const at::Tensor& offsets,
    int64_t batch_size) {
  const auto indices_span = readable_span<index_t>(indices);
  const auto offsets_span = readable_span<index_t>(offsets);
  if (!indices_span || !offsets_span) {
    return std::nullopt;
  }
  return LookupIndices<index_t>{*indices_span, *offsets_span, batch_size};
}

// Prefetches, for the tables of [begin_table, end_table), the rows ahead of a
// serial table loop. Call prefetch_after(t) right before table t's kernel: it
// covers index positions up to rows_ahead past the end of table t (never past
// end_table), skipping positions it already covered, and passes each row
// table_rows_of accepts to hint_row. It does nothing unless rows_ahead > 0,
// the range has two or more tables, and the range's table boundaries are
// non-negative, non-decreasing and inside the index list. State is local to
// one loop, so each thread of a parallel loop needs its own instance.
template <typename index_t, typename TableRowsOf, typename HintRow>
class CrossTablePrefetcher {
 public:
  CrossTablePrefetcher(
      const LookupIndices<index_t>& lookup,
      int begin_table,
      int end_table,
      int rows_ahead,
      TableRowsOf table_rows_of,
      HintRow hint_row)
      : lookup_{lookup},
        begin_table_{begin_table},
        end_table_{end_table},
        rows_ahead_{rows_ahead},
        table_rows_of_{std::move(table_rows_of)},
        hint_row_{std::move(hint_row)},
        active_{
            rows_ahead > 0 && int64_t{end_table} - begin_table >= 2 &&
            boundaries_are_valid()},
        next_pos_{active_ ? table_begin(begin_table) : 0},
        limit_{active_ ? table_begin(end_table) : 0},
        next_table_{begin_table} {}

  bool active() const {
    return active_;
  }

  void prefetch_after(int t) {
    if (!active_ || t < begin_table_ || t >= end_table_) {
      return;
    }
    const int64_t end_of_t = table_begin(t + 1);
    const int64_t target =
        end_of_t + std::min<int64_t>(rows_ahead_, limit_ - end_of_t);
    next_pos_ = std::max(next_pos_, end_of_t);
    while (next_pos_ < target) {
      while (table_begin(next_table_ + 1) <= next_pos_) {
        ++next_table_;
      }
      prefetch_rows(std::min(target, table_begin(next_table_ + 1)));
    }
  }

 private:
  int64_t table_begin(int64_t t) const {
    return static_cast<int64_t>(
        lookup_.offsets[static_cast<size_t>(t * lookup_.batch_size)]);
  }

  bool boundaries_are_valid() const {
    const auto num_offsets = static_cast<int64_t>(lookup_.offsets.size());
    if (begin_table_ < 0 || lookup_.batch_size <= 0 || num_offsets == 0 ||
        end_table_ > (num_offsets - 1) / lookup_.batch_size) {
      return false;
    }
    int64_t previous = 0;
    for (int64_t t = begin_table_; t <= end_table_; ++t) {
      const int64_t boundary = table_begin(t);
      if (boundary < previous) {
        return false;
      }
      previous = boundary;
    }
    return previous <= static_cast<int64_t>(lookup_.indices.size());
  }

  // Hints the rows of next_table_ at index positions [next_pos_, segment_end).
  void prefetch_rows(int64_t segment_end) {
    if (rows_table_ != next_table_) {
      rows_ = table_rows_of_(next_table_);
      rows_table_ = next_table_;
    }
    if (rows_.num_rows <= 0) {
      next_pos_ = segment_end;
      return;
    }
    for (; next_pos_ < segment_end; ++next_pos_) {
      const auto idx =
          static_cast<int64_t>(lookup_.indices[static_cast<size_t>(next_pos_)]);
      if (idx >= 0 && idx < rows_.num_rows) {
        hint_row_(rows_.base + idx * rows_.row_bytes, rows_.row_bytes);
      }
    }
  }

  LookupIndices<index_t> lookup_;
  int begin_table_;
  int end_table_;
  int rows_ahead_;
  TableRowsOf table_rows_of_;
  HintRow hint_row_;
  bool active_;
  // First index position not yet covered, the table that owns it, and the end
  // of end_table's positions.
  int64_t next_pos_;
  int64_t limit_;
  int next_table_;
  // The rows of table rows_table_, so each table's span is computed once.
  int rows_table_ = -1;
  TableRows rows_;
};

// The profiler event a prefetch pass emits; its kwinput "hints" is the number
// of index positions whose rows the pass hinted.
inline constexpr std::string_view kCrossTablePrefetchEvent =
    "fbgemm::tbe_cpu_cross_table_prefetch";

// Runs run_table(t) for t in [begin_table, end_table), prefetching ahead of
// each table as CrossTablePrefetcher does, every cache line of each row hinted
// through hint_line (tests pass a recorder). Without both views (a tensor they
// cover is not readable: readable_lookup_indices, readable_lookup_tables) it
// is the plain loop and reads nothing else. A range with a DEVICE table gets
// no prefetch: run_chunk raises there before it reads the table's weights, so
// only the placement scan runs ahead of that error. With or without an active
// RecordFunction callback the pass hints through the same RowLineHints; with
// one it also counts the index positions whose rows it hints and, after the
// loop, emits kCrossTablePrefetchEvent with the count (the event's duration is
// not the pass's time).
template <typename index_t, typename RunTable, typename LineHint = PrefetchLine>
void run_tables_with_cross_table_prefetch(
    const std::optional<LookupIndices<index_t>>& lookup,
    const std::optional<LookupTables>& tables,
    int begin_table,
    int end_table,
    int rows_ahead,
    const RunTable& run_table,
    LineHint hint_line = {}) {
  if (!lookup.has_value() || !tables.has_value()) {
    for (int t = begin_table; t < end_table; ++t) {
      run_table(t);
    }
    return;
  }
  at::RecordFunction marker(at::RecordScope::USER_SCOPE);
  int64_t hints = 0;
  CrossTablePrefetcher prefetcher(
      *lookup,
      begin_table,
      end_table,
      has_device_table(tables->placements, begin_table, end_table) ? 0
                                                                   : rows_ahead,
      [&lookup_tables = *tables](int t) {
        return prefetchable_rows(lookup_tables, t);
      },
      RowLineHints<LineHint>{
          std::move(hint_line), marker.isActive() ? &hints : nullptr});
  for (int t = begin_table; t < end_table; ++t) {
    prefetcher.prefetch_after(t);
    run_table(t);
  }
  if (marker.isActive()) {
    const std::unordered_map<std::string, c10::IValue> fields{{"hints", hints}};
    marker.before(kCrossTablePrefetchEvent, &fields);
  }
}

} // namespace fbgemm_gpu
