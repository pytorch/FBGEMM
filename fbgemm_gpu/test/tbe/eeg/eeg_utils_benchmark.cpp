/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <folly/Benchmark.h>
#include <folly/init/Init.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "tbe/eeg/eeg_utils.h" // @manual

using namespace fbgemm_gpu::tbe;

namespace {

// The s values IndicesEstimator::zipfParams() sweeps, minus those near the pole
// that getZipfianConstant() sends to the direct sum. With n < 0 it requires
// s > 1.
std::vector<double> sweepValues(int64_t n) {
  std::vector<double> values;
  for (int step = 1; step < 200; ++step) {
    const double s = 0.01 * step;
    if (std::abs(s - 1.0) >= 1e-8 && (n >= 1 || s > 1.0)) {
      values.push_back(s);
    }
  }
  return values;
}

// Reports the time per getZipfianConstant() call.
size_t zipfianConstantSweep(unsigned iters, double q, int64_t n) {
  std::vector<double> sValues;
  BENCHMARK_SUSPEND {
    sValues = sweepValues(n);
  }
  for (unsigned i = 0; i < iters; ++i) {
    for (const double s : sValues) {
      folly::doNotOptimizeAway(getZipfianConstant(s, q, n));
    }
  }
  return iters * sValues.size();
}

} // namespace

BENCHMARK_NAMED_PARAM_MULTI(zipfianConstantSweep, q1_infinite, 1.0, -1)
BENCHMARK_NAMED_PARAM_MULTI(zipfianConstantSweep, q10_5_infinite, 10.5, -1)
BENCHMARK_NAMED_PARAM_MULTI(zipfianConstantSweep, q1_n1000, 1.0, 1000)
BENCHMARK_NAMED_PARAM_MULTI(zipfianConstantSweep, q10_5_n1000, 10.5, 1000)

int main(int argc, char** argv) {
  folly::Init init(&argc, &argv);
  folly::runBenchmarks();
  return 0;
}
