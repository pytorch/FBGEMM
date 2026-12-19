/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <type_traits>
#include "tbe/eeg/eeg_utils.h" // @manual

using namespace fbgemm_gpu::tbe;

TEST(SpecFuncTest, TestZipfianNormalization) {
  static constexpr double atol = 1e-9;
  EXPECT_NEAR(
      getZipfianConstant(2.0, 1.0),
      std::numbers::pi * std::numbers::pi / 6.0,
      atol);
  EXPECT_NEAR(
      getZipfianConstant(0.5, 1.0, 100), 18.589603824784153422358163109, atol);
  EXPECT_NEAR(
      getZipfianConstant(0.75, 1.0, 1000),
      19.055178975831392013112531682843,
      atol);
  EXPECT_NEAR(
      getZipfianConstant(1.15, 5.5, 10000),
      3.560807540800668684934073384599772,
      atol);
  EXPECT_NEAR(
      getZipfianConstant(1.0, 1.0, 10000),
      9.787606036044382264178477904851605,
      atol);
  EXPECT_NEAR(
      getZipfianConstant(1.0, 2.2, 10000000),
      15.573802384217160717007977478400428,
      atol);
  EXPECT_NEAR(
      getZipfianConstant(1.0 + 1.0e-9, 1.0, 1000),
      7.4854708367611659306042150150989584,
      atol);
}

TEST(SpecFuncTest, TestRiemannZetaValues) {
  // With the default n = -1, getZipfianConstant(s, 1.0) is the Riemann zeta
  // function.
  static constexpr double rtol = 1e-13;
  static constexpr double pi = std::numbers::pi;
  const auto expectZeta = [](double s, double expected) {
    EXPECT_NEAR(getZipfianConstant(s, 1.0), expected, rtol * expected)
        << "s=" << s;
  };
  expectZeta(1.5, 2.6123753486854883433485675679240716305);
  expectZeta(2.0, pi * pi / 6.0);
  expectZeta(4.0, std::pow(pi, 4) / 90.0);
  expectZeta(6.0, std::pow(pi, 6) / 945.0);
}

TEST(SpecFuncTest, TestHurwitzZetaRecurrence) {
  // getZipfianConstant(s, q, 1) is zeta(s, q) - zeta(s, q + 1), which is q^-s.
  static constexpr double rtol = 1e-12;
  for (const double s : {0.3, 0.7, 1.3, 1.8}) {
    for (const double q : {1.0, 2.5, 10.0}) {
      const double expected = std::pow(q, -s);
      EXPECT_NEAR(getZipfianConstant(s, q, 1), expected, rtol * expected)
          << "s=" << s << ", q=" << q;
    }
  }
}

namespace {

double relativeError(double actual, double expected) {
  return std::abs(actual - expected) / std::abs(expected);
}

} // namespace

TEST(SpecFuncTest, TestZipfianConstantNearPoleSwitch) {
  // For finite n, getZipfianConstant() sums the series directly when
  // |s - 1| <= 1e-8 and otherwise returns zeta(s, q) - zeta(s, q + n). Each
  // pair of s values below sits immediately inside and outside that switch, on
  // either side of s = 1.
  struct Case {
    double s;
    bool directSum;
    // sum_{k=1}^{1000} k^-s for this exact double s, from mpmath at 60 digits.
    double sum1000;
  };
  static constexpr std::array<Case, 4> kCases{{
      {0x1.0000002af31dcp+0, true, 7.485470622658561482820196},
      {0x1.0000002af31ddp+0, false, 7.485470622658556200561579},
      {0x1.ffffffaa19c48p-1, true, 7.485471098442139331173641},
      {0x1.ffffffaa19c47p-1, false, 7.485471098442141972303193},
  }};
  // The direct sum is accurate to a few ulp. The zeta difference cancels two
  // values of about 1 / |s - 1| = 1e8, so its absolute error is a few ulp of
  // 1e8 (2.9e-8 at the switch below 1).
  static constexpr double kDirectSumRtol = 1e-15;
  static constexpr double kZetaDifferenceAtol = 1e-7;
  for (const auto& c : kCases) {
    ASSERT_EQ(std::abs(c.s - 1.0) <= 1e-8, c.directSum) << "s=" << c.s;
    // With q = 1 and n = 1 the sum is the single term 1^-s = 1.
    const double one = getZipfianConstant(c.s, 1.0, 1);
    const double sum1000 = getZipfianConstant(c.s, 1.0, 1000);
    if (c.directSum) {
      EXPECT_LE(relativeError(one, 1.0), kDirectSumRtol)
          << "s=" << c.s << " n=1 err=" << one - 1.0;
      EXPECT_LE(relativeError(sum1000, c.sum1000), kDirectSumRtol)
          << "s=" << c.s << " n=1000 err=" << sum1000 - c.sum1000;
    } else {
      EXPECT_LE(std::abs(one - 1.0), kZetaDifferenceAtol)
          << "s=" << c.s << " n=1 err=" << one - 1.0;
      EXPECT_LE(std::abs(sum1000 - c.sum1000), kZetaDifferenceAtol)
          << "s=" << c.s << " n=1000 err=" << sum1000 - c.sum1000;
    }
  }
}

TEST(SpecFuncTest, TestRiemannZetaNearPole) {
  // With n = -1, getZipfianConstant(s, 1.0) is zeta(s). Reference values are
  // from mpmath at 60 digits for each exact double s.
  struct Case {
    double s;
    double zeta;
  };
  static constexpr std::array<Case, 6> kCases{{
      // The next double above 1, 1 + 2^-52.
      {0x1.0000000000001p+0, 4503599627370496.577215665},
      // 1 + 2^-40
      {0x1.0000000001000p+0, 1099511627776.577215664902},
      // The first double above 1 + 1e-8 that is outside the direct-sum switch.
      {0x1.0000002af31ddp+0, 99999998.9645167394795719},
      // 1 + 1e-6, 1 + 1e-4, 1.01
      {0x1.000010c6f7a0bp+0, 1000000.577298004355326565},
      {0x1.00068db8bac71p+0, 10000.57722294753897030964},
      {0x1.028f5c28f5c29p+0, 100.5779433384967836730861},
  }};
  ASSERT_EQ(kCases[0].s, std::nextafter(1.0, 2.0));
  static constexpr double kRtol = 1e-15;
  for (const auto& c : kCases) {
    const double zeta = getZipfianConstant(c.s, 1.0);
    EXPECT_LE(relativeError(zeta, c.zeta), kRtol)
        << "s=" << c.s << " rel err=" << relativeError(zeta, c.zeta);
  }
}

TEST(SpecFuncTest, TestZipfianConstantEstimatorSweep) {
  // IndicesEstimator::zipfParams() calls getZipfianConstant() for s from
  // kMinS_ = 0.01 up to kMaxS_ = 2.0, built by repeatedly adding
  // kSStep_ = 0.01. Build s the same way so the test sees the same rounded
  // values: the sweep never reaches 1.0 exactly, but 1.0000000000000007, which
  // takes the direct-sum path. The estimator passes q + zipfStart with
  // 1 <= zipfStart <= 20 heavy hitters: q = 2 is the smallest such value and
  // q = 21.25 is the first fractional q of the q sweep with 20 heavy hitters.
  // q = 1 is the case the removed std::riemann_zeta shortcut handled.
  static constexpr double kMinS = 0.01;
  static constexpr double kMaxS = 2.0;
  static constexpr double kSStep = 0.01;
  static constexpr int64_t kN = 1000;
  static constexpr double kRtol = 1e-13;
  int numDirectSum = 0;
  for (const double q : {1.0, 2.0, 21.25}) {
    for (double s = kMinS; s < kMaxS;) {
      // Reference: the sum in long double, smallest terms first.
      long double expected = 0;
      for (int64_t k = kN - 1; k >= 0; --k) {
        expected += std::pow(
            static_cast<long double>(k) + q, -static_cast<long double>(s));
      }
      const double actual = getZipfianConstant(s, q, kN);
      const double err = relativeError(actual, static_cast<double>(expected));
      EXPECT_LE(err, kRtol) << "s=" << s << " q=" << q << " rel err=" << err;
      if (s != 1.0 && std::abs(s - 1.0) <= 1e-8) {
        ++numDirectSum;
      }
      s += kSStep;
    }
  }
  EXPECT_EQ(numDirectSum, 3);
}

// Helper function to compute KL divergence D(p||q) between two (not necessarily
// normalized) frequency distribution. This may be used to test if RNG is
// actually matching a desired distribution or not.
template <typename T, typename U>
static double klDivergence(const std::vector<T>& p, const std::vector<U>& q) {
  static_assert(std::is_arithmetic_v<T>, "Not an arithmetic type");
  static_assert(std::is_arithmetic_v<T>, "Not an arithmetic type");
  assert((p.size() == q.size()) && "Input vectors have unequal length!");

  std::vector<double> pDist(std::begin(p), std::end(p));
  std::vector<double> qDist(std::begin(q), std::end(q));

  double pNorm = std::reduce(std::begin(p), std::end(p));
  double qNorm = std::reduce(std::begin(q), std::end(q));
  std::ranges::for_each(pDist, [=](double& freq) { freq /= pNorm; });
  std::ranges::for_each(qDist, [=](double& freq) { freq /= qNorm; });

  double kl = 0.0;
  for (size_t i = 0; i < p.size(); ++i) {
    if (pDist[i] == 0.0) {
      continue;
    }
    kl += pDist[i] * std::log2(pDist[i] / qDist[i]);
  }
  return kl;
}

TEST(ZipfianDistTest, TestSamples) {
  static constexpr int kNumTrials = 100000;
  static const double sVals[] = {0.0, 0.5, 1.0, 1.0000000000000006661, 1.5};
  static const double qVals[] = {1.0, 1.5, 55.0};
  static const double nVals[] = {10, 100, 100000};
  auto rng = absl::BitGen();

  // The KL divergance declines as c * n * log(kNumTrials)/kNumTrials
  // asymptotically, where c should be a small constant. Ref: Sanov's theorem
  // (https://en.wikipedia.org/wiki/Sanov%27s_theorem)
  static constexpr double rtol = 2;

  for (auto n : nVals) {
    std::vector<double> freqs(n);
    std::vector<double> targetFreqs(n);

    for (auto q : qVals) {
      for (auto s : sVals) {
        // Setup target distribution
        std::ranges::fill(freqs, 0.0);
        for (int i = 0; i < n; ++i) {
          targetFreqs[i] = std::pow(i + q, -s);
        }

        // Generate samples and sanity check
        auto dist = ZipfianDistribution(s, q, n);
        for (int i = 0; i < kNumTrials; ++i) {
          auto sample = dist(rng);
          ASSERT_GE(sample, 0);
          ASSERT_LE(sample, n - 1);
          freqs[sample] += 1;
        }

        // Perform KL divergence test
        auto kl = klDivergence(freqs, targetFreqs);
        ASSERT_LE(kl, rtol * n * std::log(kNumTrials) / kNumTrials);
      }
    }
  }
}
