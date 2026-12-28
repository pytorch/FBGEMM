/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once
#include <ATen/ATen.h>
#include <c10/macros/Macros.h>
#include <cstdint>
#ifdef USE_ROCM
#include <ATen/detail/CUDAHooksInterface.h>
#endif

namespace fbgemm_gpu {

// Keep in sync with split_embedding_configs.py:SparseType
enum class SparseType : uint8_t {
  FP32 = 0,
  FP16 = 1,
  INT8 = 2,
  INT4 = 3,
  INT2 = 4,
  BF16 = 5,
  FP8 = 6,
  INVALID = 7,
  MX4 = 8,
  NFP8 = 9,

};

enum class PoolingMode : uint8_t { SUM = 0, MEAN = 1, NONE = 2 };

// Keep in sync with EmbeddingLocation in split_table_batched_embeddings_ops.py
enum class PlacementType : uint8_t {
  DEVICE = 0,
  MANAGED = 1,
  MANAGED_CACHING = 2,
  HOST = 3,
};

enum class BoundsCheckMode : uint8_t {
  FATAL = 0,
  WARNING = 1,
  IGNORE = 2,
  WARNING_ALLOW_TRAILING_INDICES = 7,
};

// ---------------------------------------------------------------------------
// NFP8 (FP8 e4m3) dtype flow on ROCm -- read this first
//
//   1. Allocation     getNFP8ScalarType() (C++) and nfp8_dtype() (Python) label
//                     the weight buffer per-arch: fnuz on gfx94x/gfx90a, OCP fn
//                     on gfx950 and CUDA. This is the label Python sees, and it
//                     is never changed.
//   2. Host boundary  relabel_nfp8_for_dispatch() takes a *view* labeled fnuz
//                     immediately before the tensor enters a kernel, because
//                     only the fnuz emb_t variant is instantiated. Metadata
//                     only -- no copy, no conversion, no kernel launch.
//   3. Dispatch       dispatch_emb_cache_types() selects that single fnuz
//                     instantiation.
//   4. Device         loads/stores reinterpret through the __nv_fp8_e4m3 alias
//                     (utils/float.cuh), which is bound per device-compile pass
//                     to the encoding step 1 labels that arch with. The c10
//                     label is discarded here, so a gfx950 kernel does OCP fn
//                     math no matter which label step 2 applied.
//
// INVARIANT: every host entry point that hands NFP8 embedding weights to a TBE
// kernel must call relabel_nfp8_for_dispatch() first, and must not let the
// relabeled view escape back to Python. Forget the first half and the tensor is
// rejected by TensorAccessorBuilder or data_ptr<emb_t>(); forget the second and
// callers observe the wrong dtype.
// ---------------------------------------------------------------------------

// Resolves the native FP8 (e4m3) scalar type for the requested runtime device.
// A negative device index selects the current device.
//
// The FP8 encoding is hardware-specific: the gfx94x family (gfx940/941/942,
// MI300) and gfx90a use the "fnuz" encoding, while gfx950 and CUDA use the OCP
// "fn" encoding. Because a ROCm build can be a fat binary spanning multiple
// archs, this cannot be a compile-time decision on the host: it must query the
// device actually in use at runtime so the host-allocated tensor dtype matches
// what device kernels (whose format is selected per-arch at device-compile
// time) read and write.
inline at::ScalarType getNFP8ScalarType(
    [[maybe_unused]] const c10::DeviceIndex device_index = -1) {
#ifdef USE_ROCM
  // fnuz archs: the gfx94x family (gfx940/941/942, MI300) and gfx90a. The
  // substring match mirrors split_embedding_configs.py:nfp8_dtype and the
  // __nv_fp8_e4m3 alias in utils/float.cuh; keep the three in sync. Query goes
  // through the ATen-cpu CUDA hooks so this header is safe to compile into the
  // CPU/meta libraries (no ATen/cuda/CUDAContext.h).
  const auto& cuda_hooks = at::detail::getCUDAHooks();
  if (cuda_hooks.hasCUDA() &&
      cuda_hooks.isGPUArch({"gfx94", "gfx90a"}, device_index)) {
    return at::kFloat8_e4m3fnuz;
  }
#endif
  return at::kFloat8_e4m3fn;
}

// Relabels an NFP8 tensor's scalar type to fnuz for kernel dispatch.
// Step 2 of the flow documented above.
//
// IMPORTANT: this does NOT change the FP8 encoding and does NOT force fnuz
// numerics. It only rewrites the host tensor's dtype tag, on a view, so that it
// matches the emb_t template parameter of the single instantiated kernel. The
// physical encoding stays arch-bound in device code (step 4), so a gfx950
// kernel does OCP fn math regardless of the label applied here.
//
// It is needed because emb_t must EQUAL the tensor's scalar type:
// TensorAccessorBuilder::checkTensorConstraints and, un-patchably,
// at::TensorBase::data_ptr<T>() both enforce that. Without this the gfx950
// tensor (labeled fn by getNFP8ScalarType) cannot be passed to the fnuz kernel.
//
// Cost: metadata-only, ~400 ns and independent of tensor size.
//
// Exception worth knowing: the ROCm optimized backward converts emb_t through
// the c10 FP8 types instead of the alias, which IS label-bound (exponent bias 8
// vs 7), so step 4 does not apply there. FP8 is excluded from that path on the
// host, pinned by a static_assert in
// codegen/training/backward/embedding_backward_split_template.cu.
inline at::Tensor relabel_nfp8_for_dispatch(const at::Tensor& tensor) {
#ifdef USE_ROCM
  if (!tensor.defined()) {
    return tensor;
  }
  const auto scalar_type = tensor.scalar_type();
  if (scalar_type != at::kFloat8_e4m3fn &&
      scalar_type != at::kFloat8_e4m3fnuz) {
    return tensor;
  }
  if (tensor.is_cuda()) {
    const auto expected_type = getNFP8ScalarType(tensor.get_device());
    TORCH_CHECK(
        scalar_type == expected_type,
        "NFP8 tensor on ",
        tensor.device(),
        " has dtype ",
        toString(scalar_type),
        ", but this device requires ",
        toString(expected_type),
        ". Use getNFP8ScalarType() in C++ or nfp8_dtype() in Python.");
  }
  if (scalar_type == at::kFloat8_e4m3fn) {
    return tensor.view(at::kFloat8_e4m3fnuz);
  }
#endif
  return tensor;
}

inline at::ScalarType getScalarType(
    SparseType dtype,
    const c10::DeviceIndex device_index = -1) {
  switch (dtype) {
    case SparseType::FP32:
      return at::kFloat;
    case SparseType::FP16:
      return at::kHalf;
    case SparseType::INT8:
      return at::kByte;
    case SparseType::BF16:
      return at::kBFloat16;
    case SparseType::INT4:
      return at::kQUInt4x2;
    case SparseType::INT2:
      return at::kQUInt2x4;
    case SparseType::NFP8:
      return getNFP8ScalarType(device_index);
    default:
      return at::ScalarType::Undefined;
  }
};

inline SparseType getSparseType(at::ScalarType dtype) {
  switch (dtype) {
    case at::kFloat:
      return SparseType::FP32;
    case at::kHalf:
      return SparseType::FP16;
    case at::kByte:
    case at::kChar:
    case at::kQUInt8:
    case at::kQInt8:
      return SparseType::INT8;
    case at::kBFloat16:
      return SparseType::BF16;
    case at::kQUInt4x2:
      return SparseType::INT4;
    case at::kQUInt2x4:
      return SparseType::INT2;
    case at::kFloat8_e4m3fn:
      return SparseType::NFP8;
    case at::kFloat8_e4m3fnuz:
      return SparseType::NFP8;
    default:
      return SparseType::INVALID;
  }
};

// Values of the int32 host flag that fbgemm::kv_hbm_cache_wait_host_flag holds
// a stream on while an asynchronous KV HBM miss read runs: unset until the read
// publishes its rows, publishing while it writes them into the rows the stream
// reads after the wait, set once it is done, and timed out once the wait gave
// up on a flag still unset. A publishing flag does not time out, so the stream
// reads either every row of the read or none.
[[maybe_unused]] constexpr int32_t kKvHbmCacheHostFlagUnset = 0;
[[maybe_unused]] constexpr int32_t kKvHbmCacheHostFlagSet = 1;
[[maybe_unused]] constexpr int32_t kKvHbmCacheHostFlagTimedOut = 2;
[[maybe_unused]] constexpr int32_t kKvHbmCacheHostFlagPublishing = 3;

// The most keys of a KV HBM row cache direct-output lookup: the limit of
// fbgemm::kv_hbm_cache_lookup_direct, and the cap on the limit that
// KVHbmRowCache::lookup_direct applies before it falls back.
[[maybe_unused]] constexpr int64_t kKvHbmCacheDirectMaxKeys = 1 << 20;

// Words of the [sequence, hits, misses] header that
// fbgemm::kv_hbm_cache_lookup_direct_mapped writes before the miss keys in a
// mapped status buffer.
[[maybe_unused]] constexpr int64_t kKvHbmCacheMappedStatusHeaderWords = 3;
// Where fbgemm::kv_hbm_cache_lookup_direct_mapped took a lookup's status and
// miss keys from, as its last output: both from the mapped status buffer; the
// status from the buffer and the miss keys, which did not fit there, from the
// device; or both from the device, because the buffer held no valid status
// once the stream was idle.
[[maybe_unused]] constexpr int64_t kKvHbmCacheMappedFromBuffer = 0;
[[maybe_unused]] constexpr int64_t kKvHbmCacheMappedKeysCopied = 1;
[[maybe_unused]] constexpr int64_t kKvHbmCacheMappedStatusCopied = 2;

} // namespace fbgemm_gpu

namespace nbit {

C10_HOST_DEVICE C10_ALWAYS_INLINE uint64_t round_up(uint64_t a, uint64_t b) {
  return ((a + b - 1) / b) * b;
}

C10_HOST_DEVICE C10_ALWAYS_INLINE uint32_t
div_round_up(uint32_t a, uint32_t b) {
  return ((a + b - 1) / b);
}

C10_HOST_DEVICE C10_ALWAYS_INLINE int32_t unpadded_row_size_in_bytes(
    int32_t dim,
    fbgemm_gpu::SparseType weight_ty,
    const int32_t scale_bias_bytes = 4) {
  if (weight_ty == fbgemm_gpu::SparseType::FP32) {
    return dim * 4;
  }
  if (weight_ty == fbgemm_gpu::SparseType::FP16) {
    return dim * 2;
  }
  if (weight_ty == fbgemm_gpu::SparseType::FP8) {
    return dim;
  }
  if (weight_ty == fbgemm_gpu::SparseType::NFP8) {
    return dim;
  }
  if (weight_ty == fbgemm_gpu::SparseType::INT8) {
    return dim + scale_bias_bytes;
  }
  if (weight_ty == fbgemm_gpu::SparseType::INT4) {
    return dim / 2 + scale_bias_bytes;
  }
  if (weight_ty == fbgemm_gpu::SparseType::INT2) {
    return dim / 4 + scale_bias_bytes;
  }
  return 0;
}

// Opt-in hybrid Split-QParams + RowAlign4 encoding in `row_alignment` so
// already-published TorchScript TBE modules work without changing the op
// schema. Eligible INT4 tables (payload_bytes >= 128 && payload_bytes % 16 ==
// 0) store a 128B header at weights_offsets[t] followed by 128B-aligned payload
// and 128B-aligned half2 qparams; all other tables remain inline RowAlign4.
inline constexpr int64_t kSplitQParamsAlignmentFlag = 0x10000;
inline constexpr int64_t kRowAlignmentSplitQParamsHybrid =
    kSplitQParamsAlignmentFlag | 4;
inline constexpr uint64_t kSplitQParamsHeaderMagic = 0x5351503448445231ULL;
inline constexpr int64_t kSplitQParamsHeaderBytes = 128;

C10_HOST_DEVICE C10_ALWAYS_INLINE int64_t
make_split_qparams_row_alignment(const int32_t base_align) {
  return kSplitQParamsAlignmentFlag | static_cast<int64_t>(base_align);
}

struct alignas(128) SplitQParamsTableHeader {
  uint64_t magic;
  int64_t payload_rel_offset;
  int64_t qparams_rel_offset;
  int64_t num_rows;
  int32_t payload_bytes;
  int32_t dim;
  uint8_t reserved[88];
};
static_assert(sizeof(SplitQParamsTableHeader) == kSplitQParamsHeaderBytes);

C10_HOST_DEVICE C10_ALWAYS_INLINE bool is_split_qparams_row_alignment(
    const int64_t row_alignment) {
  return row_alignment > 0 && (row_alignment & kSplitQParamsAlignmentFlag) != 0;
}

C10_HOST_DEVICE C10_ALWAYS_INLINE int32_t
base_row_alignment(const int64_t row_alignment) {
  const int32_t base =
      static_cast<int32_t>(row_alignment & ~kSplitQParamsAlignmentFlag);
  return base > 0 ? base : 16;
}

C10_HOST_DEVICE C10_ALWAYS_INLINE bool is_split_qparams_eligible(
    const int32_t dim,
    const fbgemm_gpu::SparseType weight_ty) {
  if (weight_ty != fbgemm_gpu::SparseType::INT4) {
    return false;
  }
  const int32_t payload_bytes = dim / 2;
  return payload_bytes >= 128 && (payload_bytes % 16 == 0);
}

C10_HOST_DEVICE C10_ALWAYS_INLINE int32_t padded_row_size_in_bytes(
    int32_t dim,
    fbgemm_gpu::SparseType weight_ty,
    const int32_t row_alignment,
    const int32_t scale_bias_bytes = 4) {
  auto r = unpadded_row_size_in_bytes(dim, weight_ty, scale_bias_bytes);
  const auto align = static_cast<uint64_t>(base_row_alignment(row_alignment));
  return static_cast<int32_t>(round_up(static_cast<uint64_t>(r), align));
}

C10_HOST_DEVICE C10_ALWAYS_INLINE int32_t effective_row_load_bytes(
    const int32_t dim,
    const fbgemm_gpu::SparseType weight_ty,
    const int64_t row_alignment) {
  if (is_split_qparams_row_alignment(row_alignment) &&
      is_split_qparams_eligible(dim, weight_ty)) {
    return dim / 2;
  }
  return padded_row_size_in_bytes(
      dim, weight_ty, static_cast<int32_t>(row_alignment));
}

inline int64_t split_qparams_qparams_rel_offset(
    const int64_t rows,
    const int32_t payload_bytes) {
  return kSplitQParamsHeaderBytes +
      static_cast<int64_t>(
             round_up(static_cast<uint64_t>(rows) * payload_bytes, 128));
}

inline int64_t split_qparams_table_size_in_bytes(
    const int64_t rows,
    const int32_t payload_bytes) {
  const int64_t qp_rel = split_qparams_qparams_rel_offset(rows, payload_bytes);
  return qp_rel +
      static_cast<int64_t>(round_up(static_cast<uint64_t>(rows) * 4, 128));
}

C10_HOST_DEVICE C10_ALWAYS_INLINE bool is_valid_split_qparams_header(
    const SplitQParamsTableHeader* hdr,
    const int64_t weights_offset,
    const int64_t dev_weights_size,
    const int32_t dim) {
  if (hdr == nullptr || weights_offset < 0 || dev_weights_size < 0 ||
      dim <= 0 || (dim % 2) != 0) {
    return false;
  }
  if (weights_offset > dev_weights_size - kSplitQParamsHeaderBytes) {
    return false;
  }
  if ((weights_offset % 16) != 0 ||
      (reinterpret_cast<uintptr_t>(hdr) % alignof(uint64_t)) != 0) {
    return false;
  }
  if (hdr->magic != kSplitQParamsHeaderMagic) {
    return false;
  }
  if (hdr->dim != dim || hdr->payload_bytes != dim / 2 ||
      hdr->payload_bytes < 128 || (hdr->payload_bytes % 16) != 0 ||
      hdr->num_rows < 0) {
    return false;
  }
  if (hdr->payload_rel_offset < kSplitQParamsHeaderBytes ||
      (hdr->payload_rel_offset % 16) != 0) {
    return false;
  }
  if (hdr->qparams_rel_offset < hdr->payload_rel_offset ||
      (hdr->qparams_rel_offset % 4) != 0) {
    return false;
  }
  const int64_t table_avail = dev_weights_size - weights_offset;
  if (hdr->payload_rel_offset > table_avail ||
      hdr->qparams_rel_offset > table_avail) {
    return false;
  }
  const int64_t payload_bytes_i64 = static_cast<int64_t>(hdr->payload_bytes);
  const int64_t max_payload_span =
      hdr->qparams_rel_offset - hdr->payload_rel_offset;
  if (hdr->num_rows > max_payload_span / payload_bytes_i64) {
    return false;
  }
  const int64_t max_qp_span = table_avail - hdr->qparams_rel_offset;
  if (hdr->num_rows > max_qp_span / 4) {
    return false;
  }
  return true;
}

// A split table has no inline representation. Check the storage before
// forming a typed pointer, including when the tensor is a slice.
C10_HOST_DEVICE C10_ALWAYS_INLINE const SplitQParamsTableHeader*
get_valid_split_qparams_header(
    const uint8_t* dev_weights,
    int64_t weights_offset,
    int64_t dev_weights_size,
    int32_t dim) {
  if (dev_weights == nullptr || weights_offset < 0 ||
      dev_weights_size < kSplitQParamsHeaderBytes ||
      weights_offset > dev_weights_size - kSplitQParamsHeaderBytes) {
    return nullptr;
  }
  const auto* base = dev_weights + weights_offset;
  if (reinterpret_cast<uintptr_t>(base) % alignof(SplitQParamsTableHeader) !=
      0) {
    return nullptr;
  }
  const auto* hdr = reinterpret_cast<const SplitQParamsTableHeader*>(base);
  return is_valid_split_qparams_header(
             hdr, weights_offset, dev_weights_size, dim)
      ? hdr
      : nullptr;
}

} // namespace nbit
