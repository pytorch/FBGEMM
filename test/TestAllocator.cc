/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "test/TestAllocator.h" // @manual

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <new>

#include "fbgemm/Assert.h"

#if __has_include(<sys/mman.h>)
#include <sys/mman.h>
#include <unistd.h>
#define FBGEMM_TEST_GUARD_PAGES
#endif

namespace fbgemm {

namespace {

void checkUnchanged(
    std::span<const std::byte> got,
    std::span<const std::byte> expected,
    const char* what,
    size_t offset) {
  const auto [changed, original] = std::ranges::mismatch(got, expected);
  if (changed == got.end()) {
    return;
  }
  std::fprintf(
      stderr,
      "%s byte at offset %zu is %d, expected %d\n",
      what,
      offset + static_cast<size_t>(changed - got.begin()),
      std::to_integer<int>(*changed),
      std::to_integer<int>(*original));
  std::abort();
}

} // namespace

#ifdef FBGEMM_TEST_GUARD_PAGES

size_t GuardedPage::size() {
  static const size_t pageSize = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  return pageSize;
}

GuardedPage::GuardedPage() {
  void* mapping =
      mmap(nullptr, 3 * size(), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  FBGEMM_CHECK(mapping != MAP_FAILED, "mmap failed");
  page_.reset(static_cast<std::byte*>(mapping) + size());
  FBGEMM_CHECK(
      mprotect(page_.get(), size(), PROT_READ | PROT_WRITE) == 0,
      "mprotect failed");
  page_.reset(startLifetimeAsArray<std::byte>(page_.release(), size()));
}

void GuardedPage::Deleter::operator()(std::byte* page) const {
  munmap(page - size(), 3 * size());
}

#else

size_t GuardedPage::size() {
  return 4096;
}

GuardedPage::GuardedPage()
    : page_(
          startLifetimeAsArray<std::byte>(
              static_cast<std::byte*>(
                  ::operator new(size(), std::align_val_t{size()})),
              size())) {}

void GuardedPage::Deleter::operator()(std::byte* page) const {
  ::operator delete(page, std::align_val_t{size()});
}

#endif

void TestAllocator::Deleter::operator()(const void* p) const {
  allocator->deallocate(p, heapBlock);
}

TestAllocator::TestAllocator(std::byte poison) : heapPrefixPoison_(poison) {
  std::ranges::fill(page_.bytes(), poison);
  updateSnapshot();
}

TestAllocator::RawAllocation TestAllocator::allocateOnThePageBytes(
    size_t pageOffset,
    size_t size) {
  const std::span<std::byte> page = page_.bytes();
  if (size == 0) {
    return allocateOnTheHeapBytes(0, size);
  }
  FBGEMM_CHECK(
      pageOffset < page.size(),
      "page offset ",
      pageOffset,
      " is outside of the page of ",
      page.size(),
      " bytes");
  if (size > page.size() - pageOffset) {
    return allocateOnTheHeapBytes(0, size);
  }
  const auto pos = std::ranges::lower_bound(
      pageAllocations_, pageOffset, {}, &PageAllocation::start);
  const bool fitsBefore = pos == pageAllocations_.begin() ||
      std::prev(pos)->start + std::prev(pos)->size <= pageOffset;
  const bool fitsAfter =
      pos == pageAllocations_.end() || pageOffset + size <= pos->start;
  if (!fitsBefore || !fitsAfter) {
    return allocateOnTheHeapBytes(0, size);
  }
  pageAllocations_.insert(pos, {.start = pageOffset, .size = size});
  return {.data = page.data() + pageOffset, .heapBlock = nullptr};
}

TestAllocator::RawAllocation TestAllocator::allocateOnTheHeapBytes(
    size_t offset,
    size_t size) {
  if (size == 0) {
    return {.data = nullptr, .heapBlock = nullptr};
  }
  auto* block = new std::byte[offset + size];
  std::fill_n(block, offset, heapPrefixPoison_);
  // dealing with uninitialized memory here to catch the bugs when the memory
  // had something interesting before.
  // This leads to undefined/erroneous behaviour that is fine in practice.
  heapAllocations_.push_back(
      {.block = block, .prefix = std::vector(block, block + offset)});
  return {.data = block + offset, .heapBlock = block};
}

void TestAllocator::deallocate(const void* p, std::byte* heapBlock) {
  validateFreeRegions();
  if (heapBlock != nullptr) {
    const auto pos =
        std::ranges::find(heapAllocations_, heapBlock, &HeapAllocation::block);
    if (pos == heapAllocations_.end()) {
      std::fprintf(stderr, "heap block is not allocated\n");
      std::abort();
    }
    heapAllocations_.erase(pos);
    delete[] heapBlock;
    return;
  }
  const std::span<std::byte> page = page_.bytes();
  const auto offset =
      static_cast<size_t>(static_cast<const std::byte*>(p) - page.data());
  const auto pos = std::ranges::lower_bound(
      pageAllocations_, offset, {}, &PageAllocation::start);
  if (pos == pageAllocations_.end() || pos->start != offset) {
    std::fprintf(stderr, "page offset %zu is not allocated\n", offset);
    std::abort();
  }
  pageAllocations_.erase(pos);
  updateSnapshot();
}

std::vector<std::span<std::byte>> TestAllocator::pageFreeRegions() const {
  const std::span<std::byte> page = page_.bytes();
  std::vector<std::span<std::byte>> res;
  size_t start = 0;
  for (const PageAllocation& allocation : pageAllocations_) {
    res.push_back(page.subspan(start, allocation.start - start));
    start = allocation.start + allocation.size;
  }
  res.push_back(page.subspan(start));
  return res;
}

void TestAllocator::updateSnapshot() {
  snapshot_.assign(page_.bytes().begin(), page_.bytes().end());
}

void TestAllocator::poisonFreeRegions(std::byte poison) {
  validateFreeRegions();
  for (const std::span<std::byte> region : pageFreeRegions()) {
    std::ranges::fill(region, poison);
  }
  updateSnapshot();
}

void TestAllocator::validateFreeRegions() const {
  const std::byte* const page = page_.bytes().data();
  for (const std::span<std::byte> region : pageFreeRegions()) {
    const auto offset = static_cast<size_t>(region.data() - page);
    checkUnchanged(
        region,
        std::span(snapshot_).subspan(offset, region.size()),
        "free page",
        offset);
  }
  for (const HeapAllocation& allocation : heapAllocations_) {
    checkUnchanged(
        std::span(allocation.block, allocation.prefix.size()),
        allocation.prefix,
        "heap prefix",
        0);
  }
}

} // namespace fbgemm
