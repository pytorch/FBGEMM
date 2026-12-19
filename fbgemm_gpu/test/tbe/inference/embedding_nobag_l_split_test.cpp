/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <ostream>

#include "fbgemm_gpu/utils/embedding_nobag_l_split.h"

using fbgemm_gpu::NobagRowSplitsStatus;
using fbgemm_gpu::parse_nobag_row_splits;

namespace {

struct ParseCase {
  const char* raw;
  uint32_t value;
  NobagRowSplitsStatus status;
};

std::ostream& operator<<(std::ostream& os, const ParseCase& c) {
  return os << '"' << (c.raw ? c.raw : "<unset>") << '"';
}

class NobagRowSplitsParseTest : public ::testing::TestWithParam<ParseCase> {};

TEST_P(NobagRowSplitsParseTest, ResolvesToExpectedSplit) {
  const ParseCase& c = GetParam();
  const auto parsed = parse_nobag_row_splits(c.raw);
  EXPECT_EQ(parsed.value, c.value);
  EXPECT_EQ(parsed.status, c.status);
}

constexpr auto kDefault = NobagRowSplitsStatus::kDefault;
constexpr auto kOk = NobagRowSplitsStatus::kOk;
constexpr auto kClamped = NobagRowSplitsStatus::kClamped;
constexpr auto kMalformed = NobagRowSplitsStatus::kMalformed;

INSTANTIATE_TEST_SUITE_P(
    Unset,
    NobagRowSplitsParseTest,
    ::testing::Values(
        ParseCase{nullptr, 1, kDefault},
        ParseCase{"", 1, kDefault}));

INSTANTIATE_TEST_SUITE_P(
    InRange,
    NobagRowSplitsParseTest,
    ::testing::Values(
        ParseCase{"1", 1, kOk},
        ParseCase{"2", 2, kOk},
        ParseCase{"256", 256, kOk},
        ParseCase{"0256", 256, kOk},
        ParseCase{"65535", 65535, kOk}));

INSTANTIATE_TEST_SUITE_P(
    OutOfRange,
    NobagRowSplitsParseTest,
    ::testing::Values(
        ParseCase{"0", 1, kClamped},
        ParseCase{"-0", 1, kClamped},
        ParseCase{"-5", 1, kClamped},
        ParseCase{"65536", 65535, kClamped},
        ParseCase{"100000", 65535, kClamped},
        // atoi turned these into INT_MIN and 0 respectively, and so into 1.
        ParseCase{"2147483648", 65535, kClamped},
        ParseCase{"4294967296", 65535, kClamped},
        ParseCase{"9223372036854775807", 65535, kClamped},
        ParseCase{"9223372036854775808", 65535, kClamped},
        ParseCase{"99999999999999999999", 65535, kClamped},
        ParseCase{"-2147483649", 1, kClamped},
        ParseCase{"-99999999999999999999", 1, kClamped}));

INSTANTIATE_TEST_SUITE_P(
    Malformed,
    NobagRowSplitsParseTest,
    ::testing::Values(
        // atoi read this as 256.
        ParseCase{"256oops", 1, kMalformed},
        ParseCase{"99999999999999999999x", 1, kMalformed},
        ParseCase{"abc", 1, kMalformed},
        ParseCase{" 256", 1, kMalformed},
        ParseCase{"256 ", 1, kMalformed},
        ParseCase{"+256", 1, kMalformed},
        ParseCase{"-", 1, kMalformed},
        ParseCase{"2.5", 1, kMalformed},
        ParseCase{"0x10", 1, kMalformed}));

} // namespace
