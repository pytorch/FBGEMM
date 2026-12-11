/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "test/TestAllocator.h" // @manual

namespace fbgemm {
namespace {

bool onThePage(const TestAllocator& allocator, const void* p) {
  const std::span<std::byte> page = allocator.page();
  const auto address = reinterpret_cast<uintptr_t>(p);
  const auto begin = reinterpret_cast<uintptr_t>(page.data());
  return begin <= address && address < begin + page.size();
}

size_t pageElements(const TestAllocator& allocator) {
  return allocator.page().size() / sizeof(uint64_t);
}

constexpr std::byte kPoison{0xFF};

TEST(TestAllocatorTest, PageStartsPoisoned) {
  const TestAllocator allocator{std::byte{0xAB}};
  const std::span<std::byte> page = allocator.page();
  EXPECT_EQ(
      std::vector(page.begin(), page.end()),
      std::vector(page.size(), std::byte{0xAB}));
}

TEST(TestAllocatorTest, PageBlockIsAtTheRequestedOffset) {
  TestAllocator allocator{kPoison};
  const auto block = allocator.allocateOnThePage<uint64_t>(8, 4);
  EXPECT_EQ(
      reinterpret_cast<std::byte*>(block.get()),
      allocator.page().data() + 8 * sizeof(uint64_t));
}

TEST(TestAllocatorTest, FreedPageBlockIsReused) {
  TestAllocator allocator{kPoison};
  auto block = allocator.allocateOnThePage<uint64_t>(8, 4);
  const uint64_t* const first = block.get();
  ASSERT_TRUE(onThePage(allocator, first));
  block.reset();
  block = allocator.allocateOnThePage<uint64_t>(8, 4);
  EXPECT_EQ(block.get(), first);
  block.reset();
  EXPECT_EQ(allocator.allocateOnThePage<uint64_t>(10, 4).get(), first + 2);
}

TEST(TestAllocatorTest, OverlappingBlockGoesToTheHeap) {
  TestAllocator allocator{kPoison};
  const auto block = allocator.allocateOnThePage<uint64_t>(8, 4);
  ASSERT_TRUE(onThePage(allocator, block.get()));
  EXPECT_FALSE(
      onThePage(allocator, allocator.allocateOnThePage<uint64_t>(8, 4).get()));
  EXPECT_FALSE(
      onThePage(allocator, allocator.allocateOnThePage<uint64_t>(10, 4).get()));
  EXPECT_FALSE(
      onThePage(allocator, allocator.allocateOnThePage<uint64_t>(6, 4).get()));
  EXPECT_FALSE(
      onThePage(allocator, allocator.allocateOnThePage<uint64_t>(4, 12).get()));
}

TEST(TestAllocatorTest, TouchingBlocksStayOnThePage) {
  TestAllocator allocator{kPoison};
  const auto block = allocator.allocateOnThePage<uint64_t>(8, 4);
  const auto before = allocator.allocateOnThePage<uint64_t>(4, 4);
  const auto after = allocator.allocateOnThePage<uint64_t>(12, 4);
  ASSERT_TRUE(onThePage(allocator, block.get()));
  EXPECT_EQ(before.get() + 4, block.get());
  EXPECT_EQ(block.get() + 4, after.get());
}

TEST(TestAllocatorTest, PageBlockCanEndAtThePageEnd) {
  TestAllocator allocator{kPoison};
  const auto block =
      allocator.allocateOnThePage<uint64_t>(pageElements(allocator) - 3, 3);
  EXPECT_EQ(
      reinterpret_cast<std::byte*>(block.get() + 3),
      allocator.page().data() + allocator.page().size());
}

TEST(TestAllocatorTest, BlockPastThePageEndGoesToTheHeap) {
  TestAllocator allocator{kPoison};
  EXPECT_FALSE(onThePage(
      allocator,
      allocator.allocateOnThePage<uint64_t>(pageElements(allocator) - 2, 3)
          .get()));
}

TEST(TestAllocatorTest, PageOffsetOutsideThePageThrows) {
  TestAllocator allocator{kPoison};
  EXPECT_ANY_THROW(
      allocator.allocateOnThePage<uint64_t>(pageElements(allocator), 1));
  EXPECT_ANY_THROW(allocator.allocateOnThePage<uint64_t>(size_t{1} << 61, 1));
}

TEST(TestAllocatorTest, EmptyBlockIsNull) {
  TestAllocator allocator{kPoison};
  const auto empty = allocator.allocateOnThePage<uint64_t>(8, 0);
  EXPECT_EQ(empty.get(), nullptr);
  EXPECT_EQ(allocator.allocateOnTheHeap<uint64_t>(3, 0).get(), nullptr);
  EXPECT_TRUE(
      onThePage(allocator, allocator.allocateOnThePage<uint64_t>(8, 4).get()));
}

TEST(TestAllocatorTest, HeapBlockHasTheOffsetInFront) {
  TestAllocator allocator{kPoison};
  const auto block = allocator.allocateOnTheHeap<uint64_t>(3, 5);
  EXPECT_FALSE(onThePage(allocator, block.get()));
  std::fill_n(block.get(), 5, uint64_t{1});
  allocator.validateFreeRegions();
  EXPECT_DEATH(
      {
        std::byte* const prefixEnd = reinterpret_cast<std::byte*>(block.get());
        prefixEnd[-1] ^= std::byte{0xFF};
        allocator.validateFreeRegions();
      },
      "heap prefix byte at offset 23");
}

TEST(TestAllocatorTest, HeapPrefixHoldsThePoison) {
  TestAllocator allocator{std::byte{0xAB}};
  const auto block = allocator.allocateOnTheHeap<uint64_t>(3, 5);
  const std::byte* const prefixEnd =
      reinterpret_cast<const std::byte*>(block.get());
  EXPECT_EQ(
      std::vector(prefixEnd - 3 * sizeof(uint64_t), prefixEnd),
      std::vector(3 * sizeof(uint64_t), std::byte{0xAB}));
}

TEST(TestAllocatorTest, HeapOffsetOf64Throws) {
  TestAllocator allocator{kPoison};
  EXPECT_ANY_THROW(allocator.allocateOnTheHeap<uint8_t>(64, 1));
}

TEST(TestAllocatorTest, TooBigAllocationThrows) {
  TestAllocator allocator{kPoison};
  EXPECT_ANY_THROW(allocator.allocateOnTheHeap<uint64_t>(0, size_t{1} << 25));
  EXPECT_ANY_THROW(allocator.allocateOnTheHeap<uint64_t>(0, size_t{1} << 61));
}

TEST(TestAllocatorTest, PoisonAndValidateFreeRegions) {
  TestAllocator allocator{kPoison};
  const auto block = allocator.allocateOnThePage<uint8_t>(8, 4);
  allocator.poisonFreeRegions(std::byte{0xAB});
  const std::span<std::byte> page = allocator.page();
  EXPECT_EQ(
      std::vector(page.begin(), page.begin() + 8),
      std::vector(8, std::byte{0xAB}));
  EXPECT_EQ(
      std::vector(page.begin() + 12, page.end()),
      std::vector(page.size() - 12, std::byte{0xAB}));

  std::fill_n(block.get(), 4, uint8_t{1});
  allocator.validateFreeRegions();
  EXPECT_DEATH(
      {
        page[12] = std::byte{0};
        allocator.validateFreeRegions();
      },
      "free page byte at offset 12");
  EXPECT_DEATH(
      {
        page[12] = std::byte{0};
        static_cast<void>(allocator.allocateOnTheHeap<uint8_t>(0, 1));
      },
      "free page byte at offset 12");
}

TEST(TestAllocatorTest, FreedBlockKeepsItsData) {
  TestAllocator allocator{kPoison};
  allocator.poisonFreeRegions(std::byte{0xAB});
  auto block = allocator.allocateOnThePage<uint8_t>(8, 4);
  std::fill_n(block.get(), 4, uint8_t{1});
  block.reset();
  const std::span<std::byte> page = allocator.page();
  EXPECT_EQ(
      std::vector(page.begin() + 8, page.begin() + 12),
      std::vector(4, std::byte{1}));
  allocator.validateFreeRegions();
  EXPECT_DEATH(
      {
        page[8] = std::byte{2};
        allocator.validateFreeRegions();
      },
      "free page byte at offset 8");
}

#if __has_include(<sys/mman.h>)

TEST(TestAllocatorDeathTest, AccessOutsideThePageFaults) {
  const GuardedPage page;
  const std::span<std::byte> bytes = page.bytes();
  EXPECT_DEATH(
      static_cast<void>(
          *static_cast<volatile std::byte*>(bytes.data() + bytes.size())),
      "");
  EXPECT_DEATH(
      static_cast<void>(*static_cast<volatile std::byte*>(bytes.data() - 1)),
      "");
}

#endif

} // namespace
} // namespace fbgemm
