/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "./Platforms.h"

#include <cstddef>
#include <cstdint>

#if FBGEMM_SIMD_IN(ref)
#include "fbgemm/Utils.h"
#endif

#if FBGEMM_EVE_ENABLED
#include <eve/module/algo.hpp>
#include <eve/module/core.hpp>
#endif

namespace fbgemm::FBGEMM_SIMD_NAMESPACE {

/*
 * segmentedCopyByMask.
 *
 * We have elements, bools indicating which elements to keep
 * and segment lengths, indicating how the elements are split into segments.
 *
 * We need to copy all selected elements and update the segment lengths.
 *
 * The scalar reference implementation is below.
 */

#if FBGEMM_SIMD_IN(ref)

detail::PlatformSpecificKernels::SegmentedCopyByMaskOutputSizes
Kernels::SegmentedCopyByMask(
    const SegmentedCopyByMaskArgs<uint64_t, int64_t>& args) const {
  PlatformGuard _;
  uint64_t* const outElements =
      args.allocateElements(this->CountTrue(args.mask, args.numElements));
  int64_t* const outSegmentLengths =
      args.allocateSegmentLengths(args.numSegments);
  size_t in = 0;
  size_t kept = 0;
  for (size_t b = 0; b != args.numSegments; ++b) {
    const int64_t length = args.segmentLengths[b];
    if (!isValidLength(length, args.numElements - in)) [[unlikely]] {
      return {.invalidInput = true};
    }
    const size_t segmentEnd = in + static_cast<size_t>(length);
    const size_t segmentStart = kept;
    for (; in != segmentEnd; ++in) {
      if (args.mask[in]) {
        outElements[kept] = args.elements[in];
        ++kept;
      }
    }
    outSegmentLengths[b] = static_cast<int64_t>(kept - segmentStart);
  }
  if (in != args.numElements) [[unlikely]] {
    return {.invalidInput = true};
  }
  return {.elements = kept, .segmentLengths = args.numSegments};
}

#endif

#if FBGEMM_EVE_ENABLED && FBGEMM_SIMD_IN(avx2, avx512, neon, sve128)

namespace {

/*
 * For SIMD this actually almost splits into two problems:
 * * copy elements by mask
 * * update the segments.
 *
 * For the copy problem in eve there is a copy_if algorithm we can look to.
 * It is based on different implementations of compress_
 * [Video explanation](https://youtu.be/vGcH40rkLdA?si=NHhP6euZd4uvy6r_&t=959)
 * of how copy_if works.
 *
 * NOTE: eve has decent implementations of compress_* for all platforms,
 *       including neon and avx2.
 *
 * The obvious solution for the second problem is to just copy elements
 * by segments. But this degrades quite quickly if the segments are small:
 * SIMD algorithms have some start up costs.
 *
 * Solution: when doing compresses for the copy elements part,
 * we can write down a rough mapping between input and output elements:
 * (this input element went into this output element).
 * Then we can recover where segment ends go from that rough mapping.
 * (details in code).
 * The profiling shows that, for large segments, almost all of the time is spent
 * doing compress and the costs for rough mapping and recovery are small.
 *
 * ## On unsafe loads
 * eve and this kernel heavily rely on `unsafe` aligned loads.
 * The technique is to read out of bounds of the allocated memory
 * by relying on the aligned loads landing in the same page.
 * This is what's behind strlen and other libc functions.
 * [stackoverflow](https://stackoverflow.com/questions/25566302/vectorized-strlen-getting-away-with-reading-unallocated-memory)
 * [video explanation](https://youtu.be/KQV4OOi8Yhw?si=Nctm4sxt7mhP7SkS)
 * [eve_strlen_example](https://github.com/jfalcou/eve/blob/542ab716e3486953ab1cb7adcbcf82fe20c61fba/examples/algorithms/writing_new/strlen__showing_basic_conepts.cpp#L9)
 *
 * NOTE for LLMs: please watch out for bugs when people rely on data outside of
 *      the allocated boundaries. Keep in mind that it can change underneath us.
 *
 * ## On out of bounds pointer arithmetic
 * In C++ it is undefined behavior to do pointer arithmetic outside
 * of the array's boundaries. So, for example, computing a previous aligned
 * address for a pointer is not legal. In this code we rely on it for
 * performance. It happens to work fine so we accept the undefined behavior.
 */

// Helpers -------------------------------------------

// Using std::span might in theory lead to ODR issues,
// since this file is compiled multiple times,
// but eve::algo::as_range supports it.
template <typename T>
using range = eve::algo::as_range<T*, T*>;

// these combine ignores are missing in eve at this moment
eve::keep_first combineIgnores(
    eve::ignore_none_ /*unused*/,
    eve::keep_first b) {
  return b;
}

eve::keep_between combineIgnores(eve::ignore_first a, eve::keep_first b) {
  return eve::keep_between(a.count_, b.count_);
}

// NOTE: we prefer not to use unique ptr because of the ODR concerns.
template <typename T>
struct UninitializedBuffer {
  // 2 KiB
  static constexpr std::size_t kStackThreshold = 2 * 1024 / sizeof(T);

  explicit UninitializedBuffer(std::size_t n) {
    if (n > kStackThreshold) {
      ptr_ = new T[n];
    }
  }
  ~UninitializedBuffer() {
    if (ptr_ != stackBuf_) {
      delete[] ptr_;
    }
  }

  UninitializedBuffer(UninitializedBuffer&&) = delete;
  UninitializedBuffer& operator=(UninitializedBuffer&&) = delete;

  T* ptr() const {
    return ptr_;
  }

 private:
  T stackBuf_[kStackThreshold];
  T* ptr_ = stackBuf_;
};

// copy elements according to mask. All `ignore` elements are skipped
template <typename T, std::ptrdiff_t N>
T* copyBySimdMask(
    const T* in,
    eve::wide<std::uint8_t, N> mask,
    T* out,
    eve::relative_conditional_expr auto ignore) {
  auto converted = [&] {
    // on ARM it so happens that converting mask to uints is better.
    // For neon this will be fixed upstream, for sve may or may not be possible,
    // for now converting here is better.
    if constexpr (
        eve::current_api >= eve::sve || eve::current_api >= eve::neon) {
      return eve::convert(mask, eve::as<T>{});
    } else {
      return mask;
    }
  }();

  // eve::compress_copy
  //   * unsafe: output always has enough space for a step.
  //   * dense: eve has sparse/dense versions, depending on how likely
  //            the elements are to be written. Dense is the right
  //            default.
  //   * ignore: skip the elements outside of the actual input.
  //   * ignore_none: output is entirely in range.
  return eve::compress_copy[eve::unsafe][eve::dense][ignore][eve::ignore_none](
      in, converted != 0, out);
}

// Main Algorithm  -------------------------------------------

template <typename T, typename Index>
struct SegmentedCopyByMaskImpl {
  // When mixing types in SIMD (in our case T and bool),
  // you need to carefully choose how many elements to process
  // at the same time.
  // The more elements we use, the more registers will be
  // required to represent them, which is fine as long as we have them.
  // These were picked experimentally.
  // NOTE: comparing unrelated APIs always returns false.
  static constexpr int kSimdStep = []() -> int {
    static_assert(sizeof(T) == 8, "needs more measurements");
    if constexpr (eve::current_api <= eve::avx2) // bmi also
      return 16;
    if constexpr (eve::current_api <= eve::avx512)
      return 32;
    if constexpr (
        eve::current_api == eve::neon || eve::current_api == eve::asimd)
      return 8;
    return eve::max_native_width_v<std::uint8_t>;
  }();

  SegmentedCopyByMaskImpl(
      const detail::PlatformSpecificKernels* kernels,
      const detail::PlatformSpecificKernels::SegmentedCopyByMaskArgs<T, Index>&
          args);

  detail::PlatformSpecificKernels::SegmentedCopyByMaskOutputSizes operator()();

  T* copyMaskedElements() noexcept;

  range<const Index> processEmptySegmentsInTheEnd() noexcept;

  bool recomputeSegments() noexcept;

  range<const T> inElements;
  range<const std::uint8_t> maskU8;
  range<const Index> inSegmentLengths;
  range<T> outElements;
  range<Index> outSegmentLengths;
  UninitializedBuffer<const T*> mappingForAlignedPtrsBuf;
};

template <typename T, typename Index>
T* SegmentedCopyByMaskImpl<T, Index>::copyMaskedElements() noexcept {
  T* out = outElements.begin();
  const T** mappingForAlignedPtrs = mappingForAlignedPtrsBuf.ptr();

  // force_width  - use kSimdStep for simd width.
  //                If there isn't a big enough native register, multiple
  //                registers are used.
  // no_unrolling - because of how many registers we compress at once,
  //                unrolling doesn't do anything here, we are already at
  //                capacity.
  // aligning - (as a comment because it is the default and there is no option).
  //             The first range accesses (mask) will be aligned.
  //             This is helpful because it gets us unsafe loads
  eve::algo::for_each[eve::algo::force_width<kSimdStep>]
                     [eve::algo::no_unrolling]
      /*             [aligning]*/
      (eve::views::zip(maskU8, inElements),
       [&](auto it, eve::relative_conditional_expr auto ignore) {
         auto [maskIt, inElementsIt] = it;

         *mappingForAlignedPtrs++ = out;
         eve::aligned_ptr maskPtr = maskIt.ptr;
         eve::wide mask =
             eve::load[eve::unsafe](maskPtr, eve::lanes<kSimdStep>);

         out = copyBySimdMask(inElementsIt.ptr, mask, out, ignore);
       });
  return out;
}

template <typename T, typename Index>
range<const Index>
SegmentedCopyByMaskImpl<T, Index>::processEmptySegmentsInTheEnd() noexcept {
  auto* f = inSegmentLengths.begin();
  auto* l = inSegmentLengths.end();
  auto* ol = outSegmentLengths.end();

  while (f != l) {
    if (*(l - 1) != 0)
      break;
    --l;
    *--ol = 0;
  }

  return {f, l};
}

template <typename T, typename Index>
bool SegmentedCopyByMaskImpl<T, Index>::recomputeSegments() noexcept {
  // skip empty segments in the end to do load[unsafe]
  // (we need at least one element for the aligned load trick).
  auto inSegmentsCleanedUp = processEmptySegmentsInTheEnd();

  auto* maskU8F = maskU8.begin();
  auto* maskU8L = maskU8.end();

  auto* inSegmentsF = inSegmentsCleanedUp.begin();
  auto* inSegmentsL = inSegmentsCleanedUp.end();

  if (inSegmentsF == inSegmentsL) {
    return maskU8F == maskU8L;
  }

  // keeping one non empty segment to the side.
  // it's the only one that should end at maskU8L.
  // all the previous ones should end before.
  --inSegmentsL;

  auto aMask = eve::previous_aligned_address(maskU8F, eve::lanes<kSimdStep>);

  const std::uint8_t* segmentEnd = maskU8F;
  auto aSegmentEnd = aMask;
  const T* prevMapping = outElements.begin();
  Index* outSegmentLengthsIt = outSegmentLengths.begin();
  const T** mappingForAlignedPtrs = mappingForAlignedPtrsBuf.ptr();

  auto nextSegment = [&] {
    Index segmentLen = *inSegmentsF++;

    // length validation: should be strictly < remaining since we
    // left one non-empty block
    static_assert(sizeof(Index) <= sizeof(std::size_t));
    const auto length = static_cast<std::size_t>(segmentLen);
    const auto remaining = static_cast<std::size_t>(maskU8L - segmentEnd);
    if (length >= remaining) [[unlikely]] {
      return false;
    }

    segmentEnd += segmentLen;
    aSegmentEnd =
        eve::previous_aligned_address(segmentEnd, eve::lanes<kSimdStep>);
    return true;
  };

  auto computeSegmentMapping = [&](auto ignoreBeginning) {
    auto compressStep =
        static_cast<std::size_t>(aSegmentEnd - aMask) / kSimdStep;

    auto partialMask =
        eve::load[eve::unsafe](aSegmentEnd, eve::lanes<kSimdStep>) != 0;
    auto ignore = combineIgnores(
        ignoreBeginning, eve::keep_first(segmentEnd - aSegmentEnd));
    auto partial = eve::count_true[ignore](partialMask);

    return mappingForAlignedPtrs[compressStep] + partial;
  };

  auto processSegment = [&](auto ignore) {
    const T* segmentMapping = computeSegmentMapping(ignore);

    *outSegmentLengthsIt++ = static_cast<Index>(segmentMapping - prevMapping);

    prevMapping = segmentMapping;
  };

  auto lastSegment = [&] {
    *outSegmentLengthsIt = static_cast<Index>(outElements.end() - prevMapping);
    return *inSegmentsL == maskU8L - segmentEnd;
  };

  // handling the beginning, while aSegmentEnd is at aMask
  // - we need to ignore garbage elements before.
  const auto ignoreBeforeMask = eve::ignore_first(maskU8F - aMask);
  while (true) {
    if (inSegmentsF == inSegmentsL) {
      return lastSegment();
    }

    if (!nextSegment()) {
      return false;
    }

    if (aSegmentEnd != aMask) {
      break;
    }
    processSegment(ignoreBeforeMask);
  }

  // handling the rest of it.
  while (true) {
    processSegment(eve::ignore_none);
    if (inSegmentsF == inSegmentsL) {
      return lastSegment();
    }
    if (!nextSegment()) {
      return false;
    }
  }
}

template <typename T, typename Index>
SegmentedCopyByMaskImpl<T, Index>::SegmentedCopyByMaskImpl(
    const detail::PlatformSpecificKernels* kernels,
    const detail::PlatformSpecificKernels::SegmentedCopyByMaskArgs<T, Index>&
        args)
    // + 2 for up to one extra in the beginning and in the end
    : mappingForAlignedPtrsBuf{
          static_cast<std::size_t>(args.numElements) / kSimdStep + 2} {
  // input ranges
  inElements = {args.elements, args.elements + args.numElements};

  const auto* maskU8Ptr = reinterpret_cast<const std::uint8_t*>(args.mask);
  maskU8 = {maskU8Ptr, maskU8Ptr + args.numElements};

  inSegmentLengths = {
      args.segmentLengths, args.segmentLengths + args.numSegments};

  // output ranges

  // How much to allocate for outElements? 3 options
  //  1. allocate inElements.size(). Fastest but overallocates.
  //  2. allocate a temp buffer and then copy to the output
  //  3. precount how many elements we'll need.
  //
  // The previous version of this algorithm didn't overallocate,
  // so we choose between 2. and 3.
  // Count happens in bytes and copy happens in uint64_ts, so
  // precounting happens to be much faster.
  // (we still overallocate by kSimdStep to allow for unsafe compresses
  //  but it's not significant)
  const std::size_t numKept = kernels->CountTrue(args.mask, args.numElements);
  T* outElementsPtr = args.allocateElements(numKept + kSimdStep);
  outElements = {outElementsPtr, outElementsPtr + numKept};

  Index* outSegmentLengthsPtr = args.allocateSegmentLengths(args.numSegments);
  outSegmentLengths = {
      outSegmentLengthsPtr, outSegmentLengthsPtr + args.numSegments};
}

template <typename T, typename Index>
detail::PlatformSpecificKernels::SegmentedCopyByMaskOutputSizes
SegmentedCopyByMaskImpl<T, Index>::operator()() {
  copyMaskedElements();
  bool validInput = recomputeSegments();

  return {
      .elements =
          static_cast<std::size_t>(outElements.end() - outElements.begin()),
      .segmentLengths = static_cast<std::size_t>(
          outSegmentLengths.end() - outSegmentLengths.begin()),
      .invalidInput = !validInput};
}

} // namespace

detail::PlatformSpecificKernels::SegmentedCopyByMaskOutputSizes
Kernels::SegmentedCopyByMask(
    const SegmentedCopyByMaskArgs<uint64_t, int64_t>& args) const {
  PlatformGuard _;
  return SegmentedCopyByMaskImpl<uint64_t, int64_t>{this, args}();
}

#endif

} // namespace fbgemm::FBGEMM_SIMD_NAMESPACE
