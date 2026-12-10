/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <vector>

#include "fbgemm/Assert.h"

namespace fbgemm {

// Version of the C++23 std::start_lifetime_as_array.
// This shouldn't produce any code but makes "objects appear out of bytes".
template <typename T>
T* startLifetimeAsArray(std::byte* p, size_t size) {
  if (size == 0) {
    return reinterpret_cast<T*>(p);
  }
  std::memmove(p, p, size * sizeof(T));
  return std::launder(reinterpret_cast<T*>(p));
}

class GuardedPage {
 public:
  static size_t size();

  GuardedPage();

  std::span<std::byte> bytes() const {
    return {page_.get(), size()};
  }

 private:
  struct Deleter {
    void operator()(std::byte* page) const;
  };

  std::unique_ptr<std::byte, Deleter> page_;
};

class TestAllocator {
 public:
  struct Deleter {
    TestAllocator* allocator;
    std::byte* heapBlock;
    void operator()(const void* p) const;
  };

  template <typename T>
  using Allocation = std::unique_ptr<T[], Deleter>;

  explicit TestAllocator(std::byte poison);
  TestAllocator(TestAllocator&&) = delete;
  TestAllocator& operator=(TestAllocator&&) = delete;

  template <typename T>
    requires(
        std::is_trivially_default_constructible_v<T> &&
        std::is_trivially_destructible_v<T>)
  Allocation<T> allocateOnThePage(size_t pageOffset, size_t size) {
    FBGEMM_CHECK(pageOffset <= page().size() / sizeof(T));
    FBGEMM_CHECK(size < kMaxAllocationSize);
    validateFreeRegions();
    return makeAllocation<T>(
        allocateOnThePageBytes(pageOffset * sizeof(T), size * sizeof(T)), size);
  }

  template <typename T>
    requires(
        std::is_trivially_default_constructible_v<T> &&
        std::is_trivially_destructible_v<T>)
  Allocation<T> allocateOnTheHeap(size_t offset, size_t size) {
    FBGEMM_CHECK(offset < 64);
    FBGEMM_CHECK(size < kMaxAllocationSize);
    validateFreeRegions();
    return makeAllocation<T>(
        allocateOnTheHeapBytes(offset * sizeof(T), size * sizeof(T)), size);
  }

  std::span<std::byte> page() const {
    return page_.bytes();
  }

  void poisonFreeRegions(std::byte poison);
  void validateFreeRegions() const;

 private:
  static constexpr size_t kMaxAllocationSize = size_t{1} << 25;

  struct PageAllocation {
    size_t start;
    size_t size;
  };

  struct HeapAllocation {
    std::byte* block;
    std::vector<std::byte> prefix;
  };

  struct RawAllocation {
    std::byte* data;
    std::byte* heapBlock;
  };

  template <typename T>
  Allocation<T> makeAllocation(RawAllocation raw, size_t size) {
    static_assert(alignof(T) <= alignof(std::max_align_t));
    return Allocation<T>(
        startLifetimeAsArray<T>(raw.data, size), Deleter{this, raw.heapBlock});
  }

  RawAllocation allocateOnThePageBytes(size_t pageOffset, size_t size);
  RawAllocation allocateOnTheHeapBytes(size_t offset, size_t size);
  void deallocate(const void* p, std::byte* heapBlock);
  std::vector<std::span<std::byte>> pageFreeRegions() const;
  void updateSnapshot();

  std::byte heapPrefixPoison_;
  GuardedPage page_;
  std::vector<PageAllocation> pageAllocations_;
  std::vector<HeapAllocation> heapAllocations_;
  std::vector<std::byte> snapshot_;
};

} // namespace fbgemm
