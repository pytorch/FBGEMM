/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cmath>

#include <algorithm>
#include <bit>
#include <climits>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <type_traits>

#include "TestUtils.h"
#if CPUINFO_ARCH_X86 || CPUINFO_ARCH_X86_64
#include <xmmintrin.h>
#endif
#include "fbgemm/FloatConversion.h"
#include "fbgemm/QuantUtils.h"
#include "fbgemm/Types.h"
#include "fbgemm/Utils.h"
#include "src/RefImplementations.h"

using namespace std;
using namespace fbgemm;

namespace {

// These helpers must remain usable in constant expressions.
static_assert(fbgemm::clamp<int>(-1, 8) == 0);
static_assert(fbgemm::clamp<int>(128, 8) == 128);
static_assert(fbgemm::clamp<int>(256, 8) == 255);
static_assert(fbgemm::clamp<int, int8_t>(-129, 8, true) == -128);
static_assert(fbgemm::clamp<int, int8_t>(128, 8, true) == 127);

constexpr TensorQuantizationParams kConstexprQparams{0.5f, 4, 8};
static_assert(Dequantize<uint8_t>(4, kConstexprQparams) == 0.0f);
static_assert(Dequantize<uint8_t>(2, kConstexprQparams) == -1.0f);
static_assert(Dequantize<uint8_t>(8, kConstexprQparams) == 2.0f);

} // namespace

// tuple represents K, C, X, G, layout_t
// layout_t can be KCX or KXC
class QuantizeGroupwiseTest
    : public testing::TestWithParam<tuple<int, int, int, int, layout_t>> {};

class QuantizeTest : public testing::TestWithParam<int> {};
class FusedQuantizeDequantizeTest : public testing::TestWithParam<int> {};

// Parameter are bit_rate (i.e., the number of bits in quantized values),
// input rows, and input columns
class EmbeddingQuantizeTest
    : public testing::TestWithParam<tuple<int, int, int>> {};

// Parameter are input rows and input columns
// Scale and Bias are of type float (SBFloat)
class EmbeddingQuantizeSBFloatTest
    : public testing::TestWithParam<tuple<int, int>> {};

INSTANTIATE_TEST_SUITE_P(
    InstantiationName,
    QuantizeGroupwiseTest,
    ::testing::Combine(
        ::testing::ValuesIn({4, 12, 64}), // K
        ::testing::ValuesIn({12, 16, 32}), // C
        ::testing::ValuesIn({1, 10, 15, 30}), // X
        ::testing::ValuesIn({1, 4}), // G
        ::testing::ValuesIn({layout_t::KCX, layout_t::KXC})));

INSTANTIATE_TEST_SUITE_P(
    InstantiationName,
    QuantizeTest,
    ::testing::Values(1, 2, 5, 8, 9, 16, 20, 28, 32, 33));

INSTANTIATE_TEST_SUITE_P(
    InstantiationName,
    FusedQuantizeDequantizeTest,
    ::testing::Values(1, 2, 5, 8, 9, 16, 20, 28, 32, 33));

INSTANTIATE_TEST_SUITE_P(
    InstantiationName,
    EmbeddingQuantizeTest,
    ::testing::Combine(
        ::testing::ValuesIn({2, 4, 8}),
        ::testing::ValuesIn({1, 2, 3}),
        ::testing::ValuesIn({4, 8, 16, 20, 28, 32, 64, 84})));

INSTANTIATE_TEST_SUITE_P(
    InstantiationName,
    EmbeddingQuantizeSBFloatTest,
    ::testing::Combine(
        ::testing::ValuesIn({1, 2, 3}),
        ::testing::ValuesIn({1, 2, 5, 8, 9, 16, 20, 28, 32, 33, 64, 65})));

template <typename T, layout_t LT>
static void ref_impl(
    const vector<float>& src,
    int K,
    int C,
    int X,
    int G,
    const vector<float>& scales,
    const vector<int>& zero_points,
    vector<T>& dst) {
  int C_per_G = C / G;
  for (int i = 0; i < K; ++i) {
    for (int g = 0; g < G; ++g) {
      for (int c = 0; c < C / G; ++c) {
        for (int x = 0; x < X; ++x) {
          float num = NAN;
          if (LT == layout_t::KCX) {
            num = src[(i * C + g * C_per_G + c) * X + x];
          } else {
            num = src[(i * X + x) * C + g * C_per_G + c];
          }
          int res = nearbyint(zero_points[g] + num / scales[g]);
          T final_res = min<T>(
              max<T>(res, numeric_limits<T>::min()), numeric_limits<T>::max());
          if (LT == layout_t::KCX) {
            dst[(i * C + g * C_per_G + c) * X + x] = final_res;
          } else {
            dst[(i * X + x) * C + g * C_per_G + c] = final_res;
          }
        }
      }
    }
  }
}

template <typename T, layout_t LT>
static void runTests(
    const vector<float>& src,
    int K,
    int C,
    int X,
    int G,
    const vector<float>& scales,
    const vector<int>& zero_points,
    vector<T>& dst,
    vector<T>& dst_ref) {
  QuantizeGroupwise<T, LT>(
      src.data(), K, C, X, G, scales.data(), zero_points.data(), dst.data());

  ref_impl<T, LT>(src, K, C, X, G, scales, zero_points, dst_ref);
}

/**
 * There can be off-by-one error in quantized values due to how the mid-point
 * cases are rounded-off in vectorized vs scalar codes and due to adding of
 * zero_point before rounding vs after rounding. We ignore such differences
 * while comparing results.
 */
template <typename T>
static ::testing::AssertionResult isNear(
    const vector<T>& res,
    const vector<T>& res_ref) {
  bool match = true;
  if (res.size() == res_ref.size()) {
    for (size_t i = 0; i < res.size(); ++i) {
      if (!(res[i] == res_ref[i] || res[i] == res_ref[i] + 1 ||
            res[i] == res_ref[i] - 1)) {
        match = false;
        break;
      }
    }
  }
  if (match)
    return ::testing::AssertionSuccess();
  else
    return ::testing::AssertionFailure() << " Quantized results do not match";
}

template <typename T>
static ::testing::AssertionResult isQEmbeddingClose(
    const vector<uint8_t>& res_ref,
    const vector<uint8_t>& res,
    int out_rows,
    int out_emb_cols) {
  bool match = true;
  std::stringstream ss;
  int ld = out_emb_cols + 2 * sizeof(T);

  if (res.size() == res_ref.size()) {
    for (int i = 0; i < out_rows; ++i) {
      if (!match) {
        break;
      }
      // compare embedding values
      for (int j = 0; j < out_emb_cols; ++j) {
        if (res[i * ld + j] != res_ref[i * ld + j]) {
          match = false;
          ss << " mismatch at (" << i << ", " << j << ") ";
          ss << "ref: " << static_cast<uint32_t>(res_ref[i * ld + j])
             << ", test: " << static_cast<uint32_t>(res[i * ld + j]) << "\n";
          break;
        }
      }
      // compare scale/bias
      float scaleTest = NAN, scaleRef = NAN, biasTest = NAN, biasRef = NAN;
      if constexpr (is_same_v<T, float16>) {
        // half scale and bias
        scaleTest = cpu_half2float(
            reinterpret_cast<const float16*>(
                res.data() + i * ld + out_emb_cols)[0]);
        biasTest = cpu_half2float(
            reinterpret_cast<const float16*>(
                res.data() + i * ld + out_emb_cols)[1]);
        scaleRef = cpu_half2float(
            reinterpret_cast<const float16*>(
                res_ref.data() + i * ld + out_emb_cols)[0]);
        biasRef = cpu_half2float(
            reinterpret_cast<const float16*>(
                res_ref.data() + i * ld + out_emb_cols)[1]);
      } else {
        // float scale and bias
        scaleTest = reinterpret_cast<const float*>(
            res.data() + i * ld + out_emb_cols)[0];
        biasTest = reinterpret_cast<const float*>(
            res.data() + i * ld + out_emb_cols)[1];
        scaleRef = reinterpret_cast<const float*>(
            res_ref.data() + i * ld + out_emb_cols)[0];
        biasRef = reinterpret_cast<const float*>(
            res_ref.data() + i * ld + out_emb_cols)[1];
      }
      if (fabs(scaleTest - scaleRef) > std::numeric_limits<float>::epsilon()) {
        ss << " scale mismatch for row:" << i;
        ss << " ref: " << scaleRef << ", test: " << scaleTest << "\n";
        match = false;
      }
      if (fabs(biasTest - biasRef) > std::numeric_limits<float>::epsilon()) {
        ss << " bias mismatch for row:" << i;
        ss << " ref: " << biasRef << ", test: " << biasTest << "\n";
        match = false;
      }
    }
  } else {
    ss << " size mismatch ";
    match = false;
  }

  if (match)
    return ::testing::AssertionSuccess();
  else
    return ::testing::AssertionFailure()
        << " Quantized Embeddings do not match." << ss.str();
}

/**
 * Test for QuantizeGroupwise
 */
TEST_P(QuantizeGroupwiseTest, quantizeGTest) {
  auto [K, C, X, G, layout] = GetParam();

  random_device rd;
  mt19937 gen(rd());

  uniform_real_distribution<float> disFP(0.1, 1.1);

  vector<float> inp(K * C * X);
  std::ranges::generate(inp, [&, disFP]() mutable { return disFP(gen); });

  vector<float> scales(G);
  std::ranges::generate(scales, [&, disFP]() mutable { return disFP(gen); });

  uniform_int_distribution<> disUInt8(0, 8);
  vector<int> zero_points_uint8(G);
  std::ranges::generate(
      zero_points_uint8, [&, disUInt8]() mutable { return disUInt8(gen); });

  uniform_int_distribution<> disInt8(-64, 63);
  vector<int> zero_points_int8(G);
  std::ranges::generate(
      zero_points_int8, [&, disInt8]() mutable { return disInt8(gen); });

  uniform_int_distribution<> disInt32(-512, 512);
  vector<int> zero_points_int32(G);
  std::ranges::generate(
      zero_points_int32, [&, disInt32]() mutable { return disInt32(gen); });

  vector<uint8_t> dstuint8(K * C * X);
  vector<uint8_t> dstuint8_ref(K * C * X);

  vector<int8_t> dstint8(K * C * X);
  vector<int8_t> dstint8_ref(K * C * X);

  vector<int32_t> dstint32(K * C * X);
  vector<int32_t> dstint32_ref(K * C * X);

  if (layout == layout_t::KCX) {
    runTests<uint8_t, layout_t::KCX>(
        inp, K, C, X, G, scales, zero_points_uint8, dstuint8, dstuint8_ref);
    runTests<int8_t, layout_t::KCX>(
        inp, K, C, X, G, scales, zero_points_int8, dstint8, dstint8_ref);
    runTests<int32_t, layout_t::KCX>(
        inp, K, C, X, G, scales, zero_points_int32, dstint32, dstint32_ref);
  } else {
    runTests<uint8_t, layout_t::KXC>(
        inp, K, C, X, G, scales, zero_points_uint8, dstuint8, dstuint8_ref);
    runTests<int8_t, layout_t::KXC>(
        inp, K, C, X, G, scales, zero_points_int8, dstint8, dstint8_ref);
    runTests<int32_t, layout_t::KXC>(
        inp, K, C, X, G, scales, zero_points_int32, dstint32, dstint32_ref);
  }

  EXPECT_TRUE(isNear(dstuint8, dstuint8_ref));
  EXPECT_TRUE(isNear(dstint8, dstint8_ref));
  EXPECT_TRUE(isNear(dstint32, dstint32_ref));
}

template <typename T>
static void runQuantizeTests(
    const vector<float>& src,
    float scale,
    int zero_point,
    vector<T>& dst,
    vector<T>& dst_ref) {
  // reference
  for (size_t i = 0; i < src.size(); ++i) {
    dst_ref[i] = Quantize<T>(src[i], zero_point, scale, CHAR_BIT * sizeof(T));
  }

  TensorQuantizationParams qparams;
  qparams.scale = scale;
  qparams.zero_point = zero_point;
  qparams.precision = CHAR_BIT * sizeof(T);

  Quantize<T>(src.data(), dst.data(), src.size(), qparams);
}

/**
 * Test for QuantizeGroupwise
 */
TEST_P(QuantizeTest, quantizeTest) {
  int len = 0;
  len = GetParam();

  random_device rd;
  mt19937 gen(rd());

  uniform_real_distribution<float> disFP(-1.0e6, 1.0e6);

  vector<float> inp(len);
  std::ranges::generate(inp, [&, disFP]() mutable { return disFP(gen); });

  float scale = disFP(gen);

  // Generate a number between [0, 255] both inclusive
  uniform_int_distribution<> disUInt8(0, 255);
  int zero_point_uint8 = disUInt8(gen);

  uniform_int_distribution<> disInt8(-128, 127);
  int zero_point_int8 = disInt8(gen);

  vector<uint8_t> dstuint8(len);
  vector<uint8_t> dstuint8_ref(len);

  vector<int8_t> dstint8(len);
  vector<int8_t> dstint8_ref(len);

  runQuantizeTests<uint8_t>(
      inp, scale, zero_point_uint8, dstuint8, dstuint8_ref);
  runQuantizeTests<int8_t>(inp, scale, zero_point_int8, dstint8, dstint8_ref);

  EXPECT_TRUE(isNear(dstuint8, dstuint8_ref));
  EXPECT_TRUE(isNear(dstint8, dstint8_ref));
}

// vector and scalar code should have the same behavior
TEST(QuantizeTestSingle, vectorScalar) {
  // This length will exercise both the vector and scalar path
  int len = 33;
  vector<float> src(len);
  vector<uint8_t> dst(len);

  for (int i = 0; i < len; ++i) {
    src[i] = -2.9483526e-05;
  }
  float scale = 2.3124334356729307e-07;
  int zero_point = 128;

  TensorQuantizationParams qparams;
  qparams.scale = scale;
  qparams.zero_point = zero_point;
  qparams.precision = CHAR_BIT * sizeof(uint8_t);

  Quantize<uint8_t>(src.data(), dst.data(), len, qparams);

  // Check if all elements are equal
  EXPECT_TRUE(
      std::ranges::adjacent_find(dst, not_equal_to<int>()) == dst.end());
}

TEST(QuantizeTest, cornerCases) {
  TensorQuantizationParams qparams;
  qparams.scale = 1.19209e-07;
  qparams.zero_point = 0;
  qparams.precision = 8;
  std::vector<float> src1 = {3.40282e+38, -2.16845e+38};

  std::vector<int8_t> dst_int8(src1.size());
  Quantize<int8_t>(src1.data(), dst_int8.data(), dst_int8.size(), qparams);
  EXPECT_EQ(dst_int8[0], 127);
  EXPECT_EQ(dst_int8[1], -128);

  // Tests vectorized and remainder paths
  std::vector<float> src2 = {
      3.40282e+38,
      -2.16845e+38,
      3.40282e+38,
      -2.16845e+38,
      3.40282e+38,
      -2.16845e+38,
      3.40282e+38,
      -2.16845e+38,
      3.40282e+38};
  std::vector<uint8_t> dst_uint8(src2.size());
  Quantize<uint8_t>(src2.data(), dst_uint8.data(), dst_uint8.size(), qparams);
  EXPECT_EQ(dst_uint8[0], 255);
  EXPECT_EQ(dst_uint8[1], 0);
  EXPECT_EQ(dst_uint8[8], 255);

  qparams.precision = 16;
  std::vector<int16_t> dst_int16(src2.size());
  Quantize<int16_t>(src2.data(), dst_int16.data(), dst_int16.size(), qparams);
  EXPECT_EQ(dst_int16[0], 32767);
  EXPECT_EQ(dst_int16[1], -32768);
}

TEST(QuantizeTestQParams, chooseQParamsSymmetric) {
  // Test that symmetric quantization of weights set zero point exactly to 0.
  float min = -1.6165;
  float max = 0.5685;
  int32_t qmin = -128;
  int32_t qmax = 127;

  bool preserve_sparsity = true;

  TensorQuantizationParams result =
      ChooseQuantizationParams(min, max, qmin, qmax, preserve_sparsity);
  EXPECT_FLOAT_EQ(result.scale, 0.012628906);
  EXPECT_EQ(result.zero_point, 0);
}

template <typename T>
static void runFusedQuantizeDequantizeTests(
    const vector<float>& src,
    float scale,
    int zero_point,
    vector<float>& dst,
    vector<float>& dst_ref) {
  TensorQuantizationParams qparams;
  qparams.scale = scale;
  qparams.zero_point = zero_point;
  qparams.precision = CHAR_BIT * sizeof(T);
  // reference
  for (size_t i = 0; i < src.size(); ++i) {
    dst_ref[i] = FusedQuantizeDequantize<T>(src[i], qparams);
  }
  FusedQuantizeDequantize<T>(src.data(), dst.data(), src.size(), qparams);
}

TEST_P(FusedQuantizeDequantizeTest, fusedQuantizeDequantizeTest) {
  int len = 0;
  len = GetParam();

  random_device rd;
  mt19937 gen(rd());

  uniform_real_distribution<float> disFP(-1.0e6, 1.0e6);

  vector<float> inp(len);
  std::ranges::generate(inp, [&, disFP]() mutable { return disFP(gen); });

  float scale = disFP(gen);

  // Generate a number between [0, 255] both inclusive
  uniform_int_distribution<> disUInt8(0, 255);
  int zero_point_uint8 = disUInt8(gen);

  uniform_int_distribution<> disInt8(-128, 127);
  int zero_point_int8 = disInt8(gen);

  vector<float> dstfloat(len);
  vector<float> dstfloat_ref(len);

  runFusedQuantizeDequantizeTests<uint8_t>(
      inp, scale, zero_point_uint8, dstfloat, dstfloat_ref);
  EXPECT_EQ(dstfloat, dstfloat_ref);

  runFusedQuantizeDequantizeTests<int8_t>(
      inp, scale, zero_point_int8, dstfloat, dstfloat_ref);
  EXPECT_EQ(dstfloat, dstfloat_ref);
}

// vector and scalar code should have the same behavior
TEST(FusedQuantizeDequantizeTestSingle, vectorScalar) {
  // This length will exercise both the vector and scalar path
  int len = 33;
  vector<float> src(len);
  vector<float> dst(len);

  for (int i = 0; i < len; ++i) {
    src[i] = -2.9483526e-05;
  }
  float scale = 2.3124334356729307e-07;
  int zero_point = 128;

  TensorQuantizationParams qparams;
  qparams.scale = scale;
  qparams.zero_point = zero_point;
  qparams.precision = CHAR_BIT * sizeof(uint8_t);

  FusedQuantizeDequantize<uint8_t>(src.data(), dst.data(), src.size(), qparams);
  // Check if all elements are equal
  EXPECT_TRUE(
      std::ranges::adjacent_find(dst, not_equal_to<float>()) == dst.end());
}

TEST(FusedQuantizeDequantizeTest, cornerCases) {
  TensorQuantizationParams qparams;
  qparams.scale = 1.19209e-07;
  qparams.zero_point = 0;
  qparams.precision = 8;
  vector<float> src1 = {3.40282e+38, -2.16845e+38};
  vector<float> ref = {1.5139543e-05, -1.5258752e-05};

  vector<float> dst_int8(src1.size());

  FusedQuantizeDequantize<int8_t>(
      src1.data(), dst_int8.data(), src1.size(), qparams);
  EXPECT_TRUE(floatCloseAll(dst_int8, ref));

  // Tests vectorized and remainder paths
  vector<float> src2 = {
      3.40282e+38,
      -2.16845e+38,
      3.40282e+38,
      -2.16845e+38,
      3.40282e+38,
      -2.16845e+38,
      3.40282e+38,
      -2.16845e+38,
      3.40282e+38};

  vector<float> ref2 = {
      3.0398295e-05,
      0,
      3.0398295e-05,
      0,
      3.0398295e-05,
      0,
      3.0398295e-05,
      0,
      3.0398295e-05};

  std::vector<float> dst_uint8(src2.size(), 0);

  FusedQuantizeDequantize<uint8_t>(
      src2.data(), dst_uint8.data(), src2.size(), qparams);

  EXPECT_TRUE(floatCloseAll(dst_uint8, ref2));
}

// Parameter are bit_rate (i.e., the number of bits in quantized values).
class EmbeddingQuantizeFixedNumberTest : public testing::TestWithParam<int> {
 protected:
  // clang-format off
  EmbeddingQuantizeFixedNumberTest() {
    float_test_input = {
      1, 1, 1, 1,               // All the same. Range: 0, min: 1
      -64, -2.75, 61.625, 191,  // Range: 255, min: -64. Picking 61.625 because it differs under FP16 (will become 61.5).
    };
    assert(float_test_input.size() == static_cast<size_t>(row * col));

    float16_test_input.resize(float_test_input.size());
    std::ranges::transform(
        float_test_input,
        float16_test_input.begin(),
        [](float input) { return cpu_float2half_rn(input); });

    // Results are hand calculated.
    expected_output_half[8] = {
      0, 0, 0, 0,       0x00, 0x3c, 0x00, 0x3c,   // Scale: 1, bias: 1
      0, 61, 126, 255,  0x00, 0x3c, 0x00, 0xd4,   // Scale: 1, bias: -64
    };
    expected_output_half[4] = {
      0x00, 0x00, 0x00, 0x3c, 0x00, 0x3c,    // 0, 0, 0, 0, Scale: 1, bias: 1
      0x40, 0xf7, 0x40, 0x4c, 0x00, 0xd4,    // 0, 4, 7, 15, Scale: 17, bias: -64
      0, 0, 0, 0                             // Padding
    };
    expected_output_half[2] = {
      0b00000000, 0x00, 0x3c, 0x00, 0x3c,    // 0, 0, 0, 0, Scale: 1, bias: 1
      0b11010100, 0x50, 0x55, 0x00, 0xd4,    // 0, 1, 1, 3, Scale: 85, bias: -64
      0, 0, 0, 0, 0, 0                       // Padding
    };
    expected_output_float = {
      0, 0, 0, 0,       0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f,   // Scale: 0, bias: 1
      0, 61, 126, 255,  0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0xc2,   // Scale: 1, bias: -64
    };

    // Min and max values for each row in the input.
    float_test_input_rowwise_min_max = {
      1, 1,
      -64, 191,
    };

    float16_test_input_rowwise_min_max.resize(
        float_test_input_rowwise_min_max.size());
    std::ranges::transform(
        float_test_input_rowwise_min_max,
        float16_test_input_rowwise_min_max.begin(),
        [](float input) { return cpu_float2half_rn(input); });
  }
  // clang-format on

  const int row = 2;
  const int col = 4;
  const int out_cols_half = col + 2 * sizeof(float16);
  const int out_cols_float = col + 2 * sizeof(float);
  std::vector<float> float_test_input;
  std::vector<float16> float16_test_input;
  std::map</*bit_rate*/ int, /*output*/ std::vector<uint8_t>>
      expected_output_half;
  std::vector<uint8_t> expected_output_float;
  std::vector<float> float_test_input_rowwise_min_max;
  std::vector<float16> float16_test_input_rowwise_min_max;
};

INSTANTIATE_TEST_SUITE_P(
    InstantiationName,
    EmbeddingQuantizeFixedNumberTest,
    ::testing::ValuesIn({2, 4, 8}));

TEST_P(EmbeddingQuantizeFixedNumberTest, embeddingFloatToQuantizedSBHalfTest) {
  const int bit_rate = GetParam();
  vector<uint8_t> outVectHalfTest(row * out_cols_half);

  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalfRef<float>(
      bit_rate, float_test_input.data(), row, col, outVectHalfTest.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          expected_output_half[bit_rate], outVectHalfTest, row, col));
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf<float>(
      bit_rate, float_test_input.data(), row, col, outVectHalfTest.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          expected_output_half[bit_rate], outVectHalfTest, row, col));

  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalfRef<float16>(
      bit_rate, float16_test_input.data(), row, col, outVectHalfTest.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          expected_output_half[bit_rate], outVectHalfTest, row, col));
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf<float16>(
      bit_rate, float16_test_input.data(), row, col, outVectHalfTest.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          expected_output_half[bit_rate], outVectHalfTest, row, col));

  vector<uint8_t> outVecFloatTest(row * out_cols_float);
  FloatOrHalfToFused8BitRowwiseQuantizedSBFloatRef<float>(
      float_test_input.data(), row, col, outVecFloatTest.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float>(
          expected_output_float, outVecFloatTest, row, col));
  FloatOrHalfToFused8BitRowwiseQuantizedSBFloat<float>(
      float_test_input.data(), row, col, outVecFloatTest.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float>(
          expected_output_float, outVecFloatTest, row, col));

  FloatOrHalfToFused8BitRowwiseQuantizedSBFloatRef<float16>(
      float16_test_input.data(), row, col, outVecFloatTest.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float>(
          expected_output_float, outVecFloatTest, row, col));
  FloatOrHalfToFused8BitRowwiseQuantizedSBFloat<float16>(
      float16_test_input.data(), row, col, outVecFloatTest.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float>(
          expected_output_float, outVecFloatTest, row, col));
}

// Scale and bias are of type float16
TEST_P(EmbeddingQuantizeTest, embeddingHalfTest) {
  auto [bit_rate, rows, cols] = GetParam();

  random_device rd;
  mt19937 gen(rd());

  uniform_real_distribution<float> disFP(-10.0f, 10.0f);

  vector<float> inpVec(rows * cols);
  vector<float> dequantOutRef(rows * cols);
  vector<float> dequantOutTest(rows * cols);

  std::ranges::generate(inpVec, [&, disFP]() mutable { return disFP(gen); });

  int elements_per_byte = 8 / bit_rate;

  int out_emb_cols = (cols + elements_per_byte - 1) / elements_per_byte;
  int out_cols = out_emb_cols + 2 * sizeof(float16);
  int outVecSize = rows * out_cols;

  vector<uint8_t> outVecRef(outVecSize);
  vector<uint8_t> outVecTest(outVecSize);

  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalfRef<float>(
      bit_rate, inpVec.data(), rows, cols, outVecRef.data());
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf<float>(
      bit_rate, inpVec.data(), rows, cols, outVecTest.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(outVecRef, outVecTest, rows, out_emb_cols));

  FusedNBitRowwiseQuantizedSBHalfToFloatOrHalfRef<float>(
      bit_rate, outVecTest.data(), rows, out_cols, dequantOutRef.data());
  FusedNBitRowwiseQuantizedSBHalfToFloatOrHalf<float>(
      bit_rate, outVecTest.data(), rows, out_cols, dequantOutTest.data());
  EXPECT_EQ(dequantOutRef, dequantOutTest);

  std::ranges::generate(inpVec, [&, disFP]() mutable {
    return cpu_half2float(cpu_float2half_rn(disFP(gen)));
  });
  vector<float16> inpHalfVec(rows * cols);
  std::ranges::transform(inpVec, inpHalfVec.begin(), [](float input) {
    return cpu_float2half_rn(input);
  });
  vector<uint8_t> outVecRefFromHalf(outVecSize);
  vector<uint8_t> outVecTestFromHalf(outVecSize);
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalfRef<float>(
      bit_rate, inpVec.data(), rows, cols, outVecRef.data());
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalfRef<float16>(
      bit_rate, inpHalfVec.data(), rows, cols, outVecRefFromHalf.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          outVecRefFromHalf, outVecRef, rows, out_emb_cols));
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf<float16>(
      bit_rate, inpHalfVec.data(), rows, cols, outVecTestFromHalf.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          outVecRefFromHalf, outVecTestFromHalf, rows, out_emb_cols));

  vector<float16> dequantOutHalfRef(rows * cols);
  vector<float16> dequantOutHalfTest(rows * cols);
  FusedNBitRowwiseQuantizedSBHalfToFloatOrHalfRef<float>(
      bit_rate, outVecRef.data(), rows, out_cols, dequantOutRef.data());
  FusedNBitRowwiseQuantizedSBHalfToFloatOrHalfRef<float16>(
      bit_rate, outVecRef.data(), rows, out_cols, dequantOutHalfRef.data());
  constexpr int NumberOfFP16Matissa = 9;
  EXPECT_TRUE(floatCloseAll(
      dequantOutRef, dequantOutHalfRef, 1e-3, pow(2, NumberOfFP16Matissa)));
  FusedNBitRowwiseQuantizedSBHalfToFloatOrHalf<float16>(
      bit_rate, outVecRef.data(), rows, out_cols, dequantOutHalfTest.data());
  EXPECT_EQ(dequantOutHalfRef, dequantOutHalfTest);

  // ref (double) vs SIMD (fp32 FMA) can differ by ~1 fp32 ULP; allow ~2 bf16
  // ULPs.
  vector<bfloat16> dequantBf16Ref(rows * cols), dequantBf16Test(rows * cols);
  FusedNBitRowwiseQuantizedSBHalfToFloatOrHalfRef<bfloat16>(
      bit_rate, outVecRef.data(), rows, out_cols, dequantBf16Ref.data());
  FusedNBitRowwiseQuantizedSBHalfToFloatOrHalf<bfloat16>(
      bit_rate, outVecRef.data(), rows, out_cols, dequantBf16Test.data());
  for (int i = 0; i < rows * cols; ++i) {
    float r = cpu_bf162float(dequantBf16Ref[i]);
    float t = cpu_bf162float(dequantBf16Test[i]);
    EXPECT_NEAR(r, t, std::max(1e-3f, 1.6e-2f * std::abs(r)));
    // Independently verify the bf16 reference against cpu_float2bfloat16()
    // applied to the fp32 reference, rather than asserting bf16 != fp16 bit
    // patterns (which can spuriously fail when every value is representable
    // identically in both formats). double->fp32->bf16 vs double->bf16
    // double-rounding can differ by ~1 bf16 ULP, so use a tolerance.
    float expected = cpu_bf162float(cpu_float2bfloat16(dequantOutRef[i]));
    EXPECT_NEAR(r, expected, std::max(1e-3f, 1.6e-2f * std::abs(expected)));
  }
}

TEST(FusedNBitDequantizeTest, PackedTwoBitTail) {
  auto check = []<typename OutputType>() {
    auto convert = [](float value) -> OutputType {
      if constexpr (std::is_same_v<OutputType, float>) {
        return value;
      } else if constexpr (std::is_same_v<OutputType, float16>) {
        return cpu_float2half_rn(value);
      } else {
        return cpu_float2bfloat16(value);
      }
    };
    constexpr int rows = 2;
    const float16 scale_bias[] = {
        cpu_float2half_rn(2.0f), cpu_float2half_rn(-1.0f)};
    for (int cols : {4, 8, 12, 20}) {
      const int packed_cols = cols / 4;
      const int input_cols = packed_cols + sizeof(scale_bias);
      vector<uint8_t> input(rows * input_cols);
      vector<OutputType> expected(rows * cols + 2, convert(-7.0f));
      vector<OutputType> actual(expected);
      for (int row = 0; row < rows; ++row) {
        std::fill_n(
            input.data() + row * input_cols, packed_cols, row ? 0x1b : 0xe4);
        std::memcpy(
            input.data() + row * input_cols + packed_cols,
            scale_bias,
            sizeof(scale_bias));
        for (int col = 0; col < cols; ++col) {
          const int quantized = row ? 3 - col % 4 : col % 4;
          expected[1 + row * cols + col] = convert(2.0f * quantized - 1.0f);
        }
      }
      FusedNBitRowwiseQuantizedSBHalfToFloatOrHalf<OutputType>(
          2, input.data(), rows, input_cols, actual.data() + 1);
      EXPECT_EQ(actual, expected) << "cols=" << cols;
    }
  };
  check.template operator()<float>();
  check.template operator()<float16>();
  check.template operator()<bfloat16>();
}

// Check that the public entry point honours the front-layout flag rather than
// decoding the leading scale and bias as quantized data.
TEST_P(EmbeddingQuantizeTest, embeddingHalfScaleBiasFrontTest) {
  auto [bit_rate, rows, cols] = GetParam();

  random_device rd;
  mt19937 gen(rd());
  uniform_real_distribution<float> disFP(-10.0f, 10.0f);

  vector<float> inpVec(rows * cols);
  std::ranges::generate(inpVec, [&, disFP]() mutable { return disFP(gen); });

  const int elements_per_byte = 8 / bit_rate;
  const int out_emb_cols = (cols + elements_per_byte - 1) / elements_per_byte;
  const int out_cols = out_emb_cols + 2 * sizeof(float16);
  const int dequant_cols = out_emb_cols * elements_per_byte;

  vector<uint8_t> scaleBiasLast(rows * out_cols);
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalfRef<float>(
      bit_rate, inpVec.data(), rows, cols, scaleBiasLast.data());

  // Rotate every row so that scale and bias come first instead of last.
  vector<uint8_t> scaleBiasFront(rows * out_cols);
  for (int r = 0; r < rows; ++r) {
    const uint8_t* src = scaleBiasLast.data() + r * out_cols;
    uint8_t* dst = scaleBiasFront.data() + r * out_cols;
    std::copy(src + out_emb_cols, src + out_cols, dst);
    std::copy(src, src + out_emb_cols, dst + 2 * sizeof(float16));
  }

  vector<float> frontRef(rows * dequant_cols);
  vector<float> frontTest(rows * dequant_cols);
  FusedNBitRowwiseQuantizedSBHalfToFloatOrHalfRef<float>(
      bit_rate,
      scaleBiasFront.data(),
      rows,
      out_cols,
      frontRef.data(),
      /*scale_bias_last=*/false);
  FusedNBitRowwiseQuantizedSBHalfToFloatOrHalf<float>(
      bit_rate,
      scaleBiasFront.data(),
      rows,
      out_cols,
      frontTest.data(),
      /*scale_bias_last=*/false);
  EXPECT_EQ(frontRef, frontTest);

  // Rotating the row must not change what it decodes to.
  vector<float> lastTest(rows * dequant_cols);
  FusedNBitRowwiseQuantizedSBHalfToFloatOrHalf<float>(
      bit_rate, scaleBiasLast.data(), rows, out_cols, lastTest.data());
  EXPECT_EQ(lastTest, frontRef);
}

// Exact-sized allocations expose tail overreads under ASan. Exercise every
// even packed tail size, including multiple full SIMD blocks, for all outputs.
TEST(QuantUtilsTest, NBitScaleBiasFrontTails) {
  auto check = []<typename OutputType>() {
    for (int bit_rate : {2, 4, 8}) {
      for (int rows : {0, 1, 3}) {
        for (int packed_cols = 0; packed_cols <= 34; packed_cols += 2) {
          SCOPED_TRACE(
              testing::Message() << "bit_rate=" << bit_rate << " rows=" << rows
                                 << " packed_cols=" << packed_cols
                                 << " output_bytes=" << sizeof(OutputType));
          const int input_cols = packed_cols + 2 * sizeof(float16);
          const int output_cols = packed_cols * (8 / bit_rate);
          auto input = std::make_unique<uint8_t[]>(rows * input_cols);
          for (int row = 0; row < rows; ++row) {
            const float16 params[] = {
                cpu_float2half_rn(0.5f), cpu_float2half_rn(-1.0f - row)};
            auto* data = input.get() + row * input_cols;
            std::memcpy(data, params, sizeof(params));
            for (int col = 0; col < packed_cols; ++col) {
              data[sizeof(params) + col] = (col * 37 + row * 13) & 255;
            }
          }
          const auto sentinel = []() -> OutputType {
            if constexpr (std::is_same_v<OutputType, float>) {
              return -123.0f;
            } else {
              return from_float<OutputType>(-123.0f);
            }
          }();
          vector<OutputType> expected(rows * output_cols + 32, sentinel);
          vector<OutputType> actual(expected);
          FusedNBitRowwiseQuantizedSBHalfToFloatOrHalfRef<OutputType>(
              bit_rate, input.get(), rows, input_cols, expected.data(), false);
          FusedNBitRowwiseQuantizedSBHalfToFloatOrHalf<OutputType>(
              bit_rate, input.get(), rows, input_cols, actual.data(), false);
          // These scale/bias values are exactly representable in every dtype.
          EXPECT_EQ(expected, actual);
        }
      }
    }
  };
  check.template operator()<float>();
  check.template operator()<float16>();
  check.template operator()<bfloat16>();
}

// Scale and bias are of type float
TEST_P(EmbeddingQuantizeSBFloatTest, embeddingFloatTest) {
  auto [rows, cols] = GetParam();

  random_device rd;
  mt19937 gen(rd());

  uniform_real_distribution<float> disFP(-10.0f, 10.0f);

  vector<float> inpVec(rows * cols);
  vector<float> dequantOutTest(rows * cols);
  vector<float> dequantOutRef(rows * cols);

  std::ranges::generate(inpVec, [&, disFP]() mutable { return disFP(gen); });

  int out_cols = cols + 2 * sizeof(float);
  int outVecSize = rows * out_cols;

  vector<uint8_t> outVecRef(outVecSize);
  vector<uint8_t> outVecTest(outVecSize);

  FloatOrHalfToFused8BitRowwiseQuantizedSBFloatRef<float>(
      inpVec.data(), rows, cols, outVecRef.data());
  FloatOrHalfToFused8BitRowwiseQuantizedSBFloat<float>(
      inpVec.data(), rows, cols, outVecTest.data());

  // The number of input columns is the same as the number of output columns
  EXPECT_TRUE(isQEmbeddingClose<float>(outVecRef, outVecTest, rows, cols));

  Fused8BitRowwiseQuantizedSBFloatToFloatOrHalfRef<float>(
      outVecTest.data(), rows, out_cols, dequantOutRef.data());
  Fused8BitRowwiseQuantizedSBFloatToFloatOrHalf<float>(
      outVecTest.data(), rows, out_cols, dequantOutTest.data());
  EXPECT_EQ(dequantOutRef, dequantOutTest);

  std::ranges::generate(inpVec, [&, disFP]() mutable {
    return cpu_half2float(cpu_float2half_rn(disFP(gen)));
  });
  vector<float16> inpHalfVec(rows * cols);
  std::ranges::transform(inpVec, inpHalfVec.begin(), [](float input) {
    return cpu_float2half_rn(input);
  });
  vector<uint8_t> outVecRefFromHalf(outVecSize);
  vector<uint8_t> outVecTestFromHalf(outVecSize);
  FloatOrHalfToFused8BitRowwiseQuantizedSBFloatRef<float>(
      inpVec.data(), rows, cols, outVecRef.data());
  FloatOrHalfToFused8BitRowwiseQuantizedSBFloatRef<float16>(
      inpHalfVec.data(), rows, cols, outVecRefFromHalf.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(outVecRefFromHalf, outVecRef, rows, cols));
  FloatOrHalfToFused8BitRowwiseQuantizedSBFloat<float16>(
      inpHalfVec.data(), rows, cols, outVecTestFromHalf.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          outVecRefFromHalf, outVecTestFromHalf, rows, cols));

  vector<float16> dequantOutHalfRef(rows * cols);
  vector<float16> dequantOutHalfTest(rows * cols);
  Fused8BitRowwiseQuantizedSBFloatToFloatOrHalfRef<float>(
      outVecRef.data(), rows, out_cols, dequantOutRef.data());
  Fused8BitRowwiseQuantizedSBFloatToFloatOrHalfRef<float16>(
      outVecRef.data(), rows, out_cols, dequantOutHalfRef.data());
  constexpr int NumberOfFP16Matissa = 9;
  EXPECT_TRUE(floatCloseAll(
      dequantOutRef, dequantOutHalfRef, 1e-3, pow(2, NumberOfFP16Matissa)));
  Fused8BitRowwiseQuantizedSBFloatToFloatOrHalf<float16>(
      outVecRef.data(), rows, out_cols, dequantOutHalfTest.data());
  EXPECT_EQ(dequantOutHalfRef, dequantOutHalfTest);

  // ref (double) vs SIMD (fp32 FMA) can differ by ~1 fp32 ULP; allow ~2 bf16
  // ULPs.
  vector<bfloat16> dequantBf16Ref(rows * cols), dequantBf16Test(rows * cols);
  Fused8BitRowwiseQuantizedSBFloatToFloatOrHalfRef<bfloat16>(
      outVecRef.data(), rows, out_cols, dequantBf16Ref.data());
  Fused8BitRowwiseQuantizedSBFloatToFloatOrHalf<bfloat16>(
      outVecRef.data(), rows, out_cols, dequantBf16Test.data());
  for (int i = 0; i < rows * cols; ++i) {
    float r = cpu_bf162float(dequantBf16Ref[i]);
    float t = cpu_bf162float(dequantBf16Test[i]);
    EXPECT_NEAR(r, t, std::max(1e-3f, 1.6e-2f * std::abs(r)));
    // Independently verify the bf16 reference against cpu_float2bfloat16()
    // applied to the fp32 reference, rather than asserting bf16 != fp16 bit
    // patterns (which can spuriously fail when every value is representable
    // identically in both formats). double->fp32->bf16 vs double->bf16
    // double-rounding can differ by ~1 bf16 ULP, so use a tolerance.
    float expected = cpu_bf162float(cpu_float2bfloat16(dequantOutRef[i]));
    EXPECT_NEAR(r, expected, std::max(1e-3f, 1.6e-2f * std::abs(expected)));
  }
}

TEST_P(
    EmbeddingQuantizeFixedNumberTest,
    embeddingFloatWithRowwiseMinMaxToQuantizedSBHalfTest) {
  vector<uint8_t> outVecFloatTest(row * out_cols_float);

  // Confirm that quantization with rowwise_min_max produces expected results.
  FloatOrHalfToFused8BitRowwiseQuantizedSBFloat<float>(
      float_test_input.data(),
      row,
      col,
      outVecFloatTest.data(),
      float_test_input_rowwise_min_max.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float>(
          expected_output_float, outVecFloatTest, row, col));

  // Confirm that quantization with and without rowwise_min_max produces similar
  // results.
  vector<uint8_t> outVecFloatTestNoRowwiseMinMax(row * out_cols_float);
  FloatOrHalfToFused8BitRowwiseQuantizedSBFloat<float>(
      float_test_input.data(), row, col, outVecFloatTestNoRowwiseMinMax.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float>(
          expected_output_float, outVecFloatTestNoRowwiseMinMax, row, col));
  EXPECT_TRUE(
      isQEmbeddingClose<float>(
          outVecFloatTest, outVecFloatTestNoRowwiseMinMax, row, col));

#if CPUINFO_ARCH_X86 || CPUINFO_ARCH_X86_64
  // Confirm that incorrect min and max values for each row in the input
  // of rowwise_min_max produces different results.
  // Since Windows & ARM are not yet supported, only run this test on x86_64.
  float_test_input_rowwise_min_max = {
      10,
      15,
      -14,
      1,
  };
  vector<uint8_t> outVecFloatTestIncorrectRowwiseMinMax(row * out_cols_float);
  FloatOrHalfToFused8BitRowwiseQuantizedSBFloat<float>(
      float_test_input.data(),
      row,
      col,
      outVecFloatTestIncorrectRowwiseMinMax.data(),
      float_test_input_rowwise_min_max.data());
  EXPECT_FALSE(
      isQEmbeddingClose<float>(
          expected_output_float,
          outVecFloatTestIncorrectRowwiseMinMax,
          row,
          col));
  EXPECT_FALSE(
      isQEmbeddingClose<float>(
          outVecFloatTestIncorrectRowwiseMinMax,
          outVecFloatTestNoRowwiseMinMax,
          row,
          col));
#endif
}

TEST_P(
    EmbeddingQuantizeFixedNumberTest,
    embeddingFloatOrHalfToFusedNBitRowwiseQuantizedSBHalfTest) {
  const int bit_rate = GetParam();

  // Confirm that quantization with rowwise_min_max produces expected results.
  vector<uint8_t> outVectFloatTest(row * out_cols_half);
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf<float>(
      bit_rate,
      float_test_input.data(),
      row,
      col,
      outVectFloatTest.data(),
      float_test_input_rowwise_min_max.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          expected_output_half[bit_rate], outVectFloatTest, row, col));

  vector<uint8_t> outVectHalfTest(row * out_cols_half);
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf<float16>(
      bit_rate,
      float16_test_input.data(),
      row,
      col,
      outVectHalfTest.data(),
      float16_test_input_rowwise_min_max.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          expected_output_half[bit_rate], outVectHalfTest, row, col));

  // Confirm that quantization with and without rowwise_min_max produces
  // similar results.
  vector<uint8_t> outVecFloatTestNoRowwiseMinMax(row * out_cols_half);
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf<float>(
      bit_rate,
      float_test_input.data(),
      row,
      col,
      outVecFloatTestNoRowwiseMinMax.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          expected_output_half[bit_rate],
          outVecFloatTestNoRowwiseMinMax,
          row,
          col));
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          outVectFloatTest, outVecFloatTestNoRowwiseMinMax, row, col));

  vector<uint8_t> outVecHalfTestNoRowwiseMinMax(row * out_cols_half);
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf<float16>(
      bit_rate,
      float16_test_input.data(),
      row,
      col,
      outVecHalfTestNoRowwiseMinMax.data());
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          expected_output_half[bit_rate],
          outVecHalfTestNoRowwiseMinMax,
          row,
          col));
  EXPECT_TRUE(
      isQEmbeddingClose<float16>(
          outVectHalfTest, outVecHalfTestNoRowwiseMinMax, row, col));

#if CPUINFO_ARCH_X86 || CPUINFO_ARCH_X86_64
  // Confirm that incorrect min and max values for each row in the input
  // of rowwise_min_max produces different results.
  // Since Windows & ARM are not yet supported, only run this test on x86_64.
  std::vector<float> float_test_input_incorrect_rowwise_min_max = {
      10,
      15,
      -14,
      1,
  };
  std::vector<float16> float16_test_input_incorrect_rowwise_min_max;
  float16_test_input_incorrect_rowwise_min_max.resize(
      float_test_input_incorrect_rowwise_min_max.size());
  std::transform(
      float_test_input_incorrect_rowwise_min_max.begin(),
      float_test_input_incorrect_rowwise_min_max.end(),
      float16_test_input_incorrect_rowwise_min_max.begin(),
      [](float input) { return cpu_float2half_rn(input); });

  vector<uint8_t> outVecFloatTestIncorrectRowwiseMinMax(row * out_cols_half);
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf<float>(
      bit_rate,
      float_test_input.data(),
      row,
      col,
      outVecFloatTestIncorrectRowwiseMinMax.data(),
      float_test_input_incorrect_rowwise_min_max.data());
  EXPECT_FALSE(
      isQEmbeddingClose<float16>(
          expected_output_half[bit_rate],
          outVecFloatTestIncorrectRowwiseMinMax,
          row,
          col));
  EXPECT_FALSE(
      isQEmbeddingClose<float16>(
          outVecFloatTestIncorrectRowwiseMinMax,
          outVecFloatTestNoRowwiseMinMax,
          row,
          col));

  vector<uint8_t> outVecHalfTestIncorrectRowwiseMinMax(row * out_cols_half);
  FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf<float16>(
      bit_rate,
      float16_test_input.data(),
      row,
      col,
      outVecHalfTestIncorrectRowwiseMinMax.data(),
      float16_test_input_incorrect_rowwise_min_max.data());
  EXPECT_FALSE(
      isQEmbeddingClose<float16>(
          expected_output_half[bit_rate],
          outVecHalfTestIncorrectRowwiseMinMax,
          row,
          col));
  EXPECT_FALSE(
      isQEmbeddingClose<float16>(
          outVecHalfTestIncorrectRowwiseMinMax,
          outVecHalfTestNoRowwiseMinMax,
          row,
          col));
#endif
}

namespace {

template <typename InputType, typename OutputType>
concept HasHalfQuantize =
    requires(const InputType* source, OutputType* destination) {
      Quantize<OutputType>(source, destination, 0, TensorQuantizationParams{});
    };
static_assert(HasHalfQuantize<float16, int8_t>);
static_assert(HasHalfQuantize<bfloat16, int8_t>);
static_assert(HasHalfQuantize<float16, uint8_t>);
static_assert(HasHalfQuantize<bfloat16, uint8_t>);
static_assert(HasHalfQuantize<float16, int16_t>);
static_assert(HasHalfQuantize<bfloat16, int16_t>);
static_assert(HasHalfQuantize<float16, uint16_t>);
static_assert(HasHalfQuantize<bfloat16, uint16_t>);
static_assert(!HasHalfQuantize<float16, int32_t>);
static_assert(!HasHalfQuantize<bfloat16, int32_t>);

template <FbgemmHalfType InputType>
float widenHalfReference(InputType value) {
  if constexpr (std::is_same_v<InputType, float16>) {
    return cpu_half2float_ref(value);
  } else {
    return cpu_bf162float(value);
  }
}

template <typename T = int8_t, FbgemmHalfType InputType>
void expectHalfQuantizationMatchesFloat(
    const vector<InputType>& source,
    const TensorQuantizationParams& qparams,
    int num_threads) {
  vector<float> widened(source.size());
  const bool float_vector = sizeof(T) == 1 && cpuinfo_initialize() &&
      fbgemmHasAvx2Support() && cpuinfo_has_x86_fma3() &&
      qparams.precision == 8;
  transform(
      source.begin(), source.end(), widened.begin(), [&](InputType value) {
        const float widened_value = widenHalfReference(value);
        return !float_vector && std::isnan(widened_value)
            ? numeric_limits<float>::infinity()
            : widened_value;
      });
  vector<T> expected(source.size());
  vector<T> actual(source.size() + 16, 42);
  const vector<InputType> original(source.begin(), source.end());
  for (int thread_id = 0; thread_id < num_threads; ++thread_id) {
    Quantize<T>(
        widened.data(),
        expected.data(),
        source.size(),
        qparams,
        thread_id,
        num_threads);
  }
  // The guard value 42 is also a valid result, including at partition tails.
  for (size_t i = 0; i < expected.size(); ++i) {
    actual[i + 8] = expected[i] == 0 ? 1 : 0;
  }
  for (int thread_id = 0; thread_id < num_threads; ++thread_id) {
    Quantize<T>(
        source.data(),
        actual.data() + 8,
        source.size(),
        qparams,
        thread_id,
        num_threads);
  }
  EXPECT_TRUE(equal(expected.begin(), expected.end(), actual.begin() + 8));
  EXPECT_TRUE(all_of(
      actual.begin(), actual.begin() + 8, [](auto x) { return x == 42; }));
  EXPECT_TRUE(
      all_of(actual.end() - 8, actual.end(), [](auto x) { return x == 42; }));
  EXPECT_EQ(source, original);
}

template <FbgemmHalfType InputType>
void testHalfAllBitPatterns() {
  vector<InputType> source(65536);
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = InputType{static_cast<uint16_t>(i)};
  }
  for (const auto scale : {0.03125f, 0.00214854861f, 1.e-7f, 0.125f}) {
    for (const auto zero_point : {-127, -10, 0, 10, 127}) {
      const TensorQuantizationParams qparams{scale, zero_point, 8};
      for (const auto threads : {1, 8}) {
        expectHalfQuantizationMatchesFloat(source, qparams, threads);
      }
    }
  }
}

template <FbgemmHalfType InputType>
void testHalfLengthsAndPrecision() {
  vector<InputType> source;
  for (int i = -131; i <= 130; ++i) {
    const auto value = convert_ref<InputType>((i + 0.5f) * 0.125f);
    source.push_back(value);
    source.push_back(InputType{static_cast<uint16_t>(value.val - 1)});
    source.push_back(InputType{static_cast<uint16_t>(value.val + 1)});
  }
  for (const auto length :
       {0, 1, 2, 7, 8, 9, 15, 16, 17, 257, 16383, 16384, 16385}) {
    vector<InputType> values(length);
    for (int i = 0; i < length; ++i) {
      values[i] = source[i % source.size()];
    }
    for (const auto precision : {1, 4, 7, 8}) {
      for (const auto threads : {1, 8}) {
        expectHalfQuantizationMatchesFloat(
            values, {0.125f, -3, precision}, threads);
      }
    }
  }
}

template <FbgemmHalfType InputType>
void testHalfScalarNonfiniteFallback() {
  const vector<InputType> source{
      convert_ref<InputType>(numeric_limits<float>::quiet_NaN()),
      convert_ref<InputType>(numeric_limits<float>::infinity()),
      convert_ref<InputType>(-numeric_limits<float>::infinity()),
      convert_ref<InputType>(0.f)};
  for (const auto precision : {1, 4, 7}) {
    vector<int8_t> result(source.size());
    Quantize<int8_t>(
        source.data(), result.data(), source.size(), {0.125f, 0, precision});
    EXPECT_EQ(result[0], (1 << (precision - 1)) - 1);
    EXPECT_EQ(result[1], (1 << (precision - 1)) - 1);
    EXPECT_EQ(result[2], -(1 << (precision - 1)));
    EXPECT_EQ(result[3], 0);
  }
  int8_t sentinel = 42;
  Quantize<int8_t>(
      static_cast<const InputType*>(nullptr), &sentinel, 0, {0.125f, 0, 8});
  EXPECT_EQ(sentinel, 42);
}

} // namespace

template <FbgemmHalfType InputType>
static void testHalfBoundedVectorFallback() {
  const bool float_vector =
      cpuinfo_initialize() && fbgemmHasAvx2Support() && cpuinfo_has_x86_fma3();
  vector<InputType> source(65543);
  vector<float> widened(source.size());
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = InputType{static_cast<uint16_t>(i)};
    widened[i] = widenHalfReference(source[i]);
    if (!float_vector && std::isnan(widened[i])) {
      widened[i] = numeric_limits<float>::infinity();
    }
  }
  const vector<InputType> original(source.begin(), source.end());
  for (const auto zero_point : {-127, 0, 127}) {
    TensorQuantizationParams qparams{0.03125f, zero_point, 8};
    vector<int8_t> expected(source.size());
    vector<int8_t> actual(source.size());
    Quantize<int8_t>(widened.data(), expected.data(), source.size(), qparams);
    QuantizeHalfFallback(
        source.data(), actual.data(), source.size(), qparams, float_vector);
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(source, original);
  }
}

TEST(HalfQuantizeTest, FP16BoundedPortableFallback) {
  testHalfBoundedVectorFallback<float16>();
}
TEST(HalfQuantizeTest, BF16BoundedPortableFallback) {
  testHalfBoundedVectorFallback<bfloat16>();
}

template <FbgemmHalfType InputType>
static void testHalfNonfiniteTails() {
  vector<InputType> source{
      convert_ref<InputType>(numeric_limits<float>::quiet_NaN()),
      convert_ref<InputType>(numeric_limits<float>::infinity()),
      convert_ref<InputType>(-numeric_limits<float>::infinity()),
      InputType{0xffff},
      InputType{0x0001},
      InputType{0x8001},
      InputType{0x7fff}};
  for (int length = 1; length <= 7; ++length) {
    vector<InputType> values(source.begin(), source.begin() + length);
    for (const auto zero_point : {-127, 0, 127}) {
      expectHalfQuantizationMatchesFloat(values, {0.125f, zero_point, 8}, 1);
    }
  }
}
TEST(HalfQuantizeTest, FP16NonfiniteTails) {
  testHalfNonfiniteTails<float16>();
}
TEST(HalfQuantizeTest, BF16NonfiniteTails) {
  testHalfNonfiniteTails<bfloat16>();
}

template <FbgemmHalfType InputType>
static void testHalfNegativeOverflowSaturation() {
  constexpr uint16_t finite_minimum =
      std::is_same_v<InputType, float16> ? 0xfbff : 0xff7f;
  const vector<InputType> source{
      convert_ref<InputType>(-numeric_limits<float>::infinity()),
      InputType{finite_minimum},
      convert_ref<InputType>(-1.f),
      convert_ref<InputType>(0.f),
      convert_ref<InputType>(1.f),
      convert_ref<InputType>(16.f),
      convert_ref<InputType>(-16.f),
      InputType{0x0001}};
  vector<float> widened(source.size());
  transform(source.begin(), source.end(), widened.begin(), [](InputType value) {
    return widenHalfReference(value);
  });
  for (const auto zero_point : {-1, -10, -127}) {
    const TensorQuantizationParams qparams{1.e-7f, zero_point, 8};
    vector<int8_t> expected(source.size()), actual(source.size());
    Quantize<int8_t>(widened.data(), expected.data(), source.size(), qparams);
    Quantize<int8_t>(source.data(), actual.data(), source.size(), qparams);
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(actual[0], -128);
    EXPECT_EQ(actual[1], -128);
  }
}
TEST(HalfQuantizeTest, FP16NegativeOverflowSaturates) {
  testHalfNegativeOverflowSaturation<float16>();
}
TEST(HalfQuantizeTest, BF16NegativeOverflowSaturates) {
  testHalfNegativeOverflowSaturation<bfloat16>();
}

TEST(HalfQuantizeTest, FP16AllBitPatterns) {
  testHalfAllBitPatterns<float16>();
}
TEST(HalfQuantizeTest, BF16AllBitPatterns) {
  testHalfAllBitPatterns<bfloat16>();
}
TEST(HalfQuantizeTest, FP16LengthsRoundingAndPrecision) {
  testHalfLengthsAndPrecision<float16>();
}
TEST(HalfQuantizeTest, BF16LengthsRoundingAndPrecision) {
  testHalfLengthsAndPrecision<bfloat16>();
}
TEST(HalfQuantizeTest, FP16ScalarNonfiniteAndEmpty) {
  testHalfScalarNonfiniteFallback<float16>();
}
TEST(HalfQuantizeTest, BF16ScalarNonfiniteAndEmpty) {
  testHalfScalarNonfiniteFallback<bfloat16>();
}

template <typename T, FbgemmHalfType InputType>
static void testHalfOutputMatrix() {
  vector<InputType> source(65543);
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = InputType{static_cast<uint16_t>(i)};
  }
  constexpr int bits = sizeof(T) * 8;
  for (const int precision : {1, 4, 7, bits}) {
    const int32_t maximum =
        (int64_t{1} << (precision - std::is_signed_v<T>)) - 1;
    const int32_t minimum =
        std::is_signed_v<T> ? -(int64_t{1} << (precision - 1)) : -1;
    for (const int zero_point : {minimum, 0, maximum / 2, maximum}) {
      for (const float scale : {0.03125f, 0.00214854861f}) {
        for (const int threads : {1, 8}) {
          expectHalfQuantizationMatchesFloat<T>(
              source, {scale, zero_point, precision}, threads);
        }
      }
    }
  }
}

template <typename T, FbgemmHalfType InputType>
static void testHalfOutputScalarNaN() {
  const vector<InputType> source{
      convert_ref<InputType>(numeric_limits<float>::quiet_NaN()),
      convert_ref<InputType>(numeric_limits<float>::infinity()),
      convert_ref<InputType>(-numeric_limits<float>::infinity()),
      convert_ref<InputType>(0.f)};
  constexpr int bits = sizeof(T) * 8;
  for (const int precision : {1, 4, bits - 1}) {
    const int64_t maximum =
        (int64_t{1} << (precision - std::is_signed_v<T>)) - 1;
    const int64_t minimum =
        std::is_signed_v<T> ? -(int64_t{1} << (precision - 1)) : 0;
    vector<T> result(source.size());
    Quantize<T>(
        source.data(), result.data(), source.size(), {0.125f, 0, precision});
    EXPECT_EQ(result[0], maximum);
    EXPECT_EQ(result[1], maximum);
    EXPECT_EQ(result[2], minimum);
    EXPECT_EQ(result[3], 0);
  }
}

TEST(HalfQuantizeTest, Matrix_float16_int8_t) {
  testHalfOutputMatrix<int8_t, float16>();
}
TEST(HalfQuantizeTest, ScalarNaN_float16_int8_t) {
  testHalfOutputScalarNaN<int8_t, float16>();
}
TEST(HalfQuantizeTest, Matrix_bfloat16_int8_t) {
  testHalfOutputMatrix<int8_t, bfloat16>();
}
TEST(HalfQuantizeTest, ScalarNaN_bfloat16_int8_t) {
  testHalfOutputScalarNaN<int8_t, bfloat16>();
}
TEST(HalfQuantizeTest, Matrix_float16_uint8_t) {
  testHalfOutputMatrix<uint8_t, float16>();
}
TEST(HalfQuantizeTest, ScalarNaN_float16_uint8_t) {
  testHalfOutputScalarNaN<uint8_t, float16>();
}
TEST(HalfQuantizeTest, Matrix_bfloat16_uint8_t) {
  testHalfOutputMatrix<uint8_t, bfloat16>();
}
TEST(HalfQuantizeTest, ScalarNaN_bfloat16_uint8_t) {
  testHalfOutputScalarNaN<uint8_t, bfloat16>();
}
TEST(HalfQuantizeTest, Matrix_float16_int16_t) {
  testHalfOutputMatrix<int16_t, float16>();
}
TEST(HalfQuantizeTest, ScalarNaN_float16_int16_t) {
  testHalfOutputScalarNaN<int16_t, float16>();
}
TEST(HalfQuantizeTest, Matrix_bfloat16_int16_t) {
  testHalfOutputMatrix<int16_t, bfloat16>();
}
TEST(HalfQuantizeTest, ScalarNaN_bfloat16_int16_t) {
  testHalfOutputScalarNaN<int16_t, bfloat16>();
}
TEST(HalfQuantizeTest, Matrix_float16_uint16_t) {
  testHalfOutputMatrix<uint16_t, float16>();
}
TEST(HalfQuantizeTest, ScalarNaN_float16_uint16_t) {
  testHalfOutputScalarNaN<uint16_t, float16>();
}
TEST(HalfQuantizeTest, Matrix_bfloat16_uint16_t) {
  testHalfOutputMatrix<uint16_t, bfloat16>();
}
TEST(HalfQuantizeTest, ScalarNaN_bfloat16_uint16_t) {
  testHalfOutputScalarNaN<uint16_t, bfloat16>();
}

template <typename T, FbgemmHalfType InputType>
static void testTinyScaleZeros() {
  constexpr uint16_t signaling_nan =
      std::is_same_v<InputType, float16> ? 0x7c01 : 0x7f81;
  const vector<InputType> pattern{
      InputType{0x0000},
      InputType{0x8000},
      convert_ref<InputType>(1.f),
      convert_ref<InputType>(-1.f),
      convert_ref<InputType>(numeric_limits<float>::quiet_NaN()),
      InputType{signaling_nan},
      convert_ref<InputType>(numeric_limits<float>::infinity()),
      convert_ref<InputType>(-numeric_limits<float>::infinity()),
      InputType{0x0001},
      InputType{0x8001}};
  constexpr int bits = sizeof(T) * 8;
  for (const int length : {1, 2, 7, 8, 9, 10, 11, 17, 21, 257}) {
    vector<InputType> source(length);
    for (int i = 0; i < length; ++i)
      source[i] = pattern[i % pattern.size()];
    const vector<InputType> original(source.begin(), source.end());
    for (const int precision : {4, 8, bits}) {
      const int32_t maximum =
          (int64_t{1} << (precision - std::is_signed_v<T>)) - 1;
      const bool float_vector = sizeof(T) == 1 && precision == 8 &&
          cpuinfo_initialize() && fbgemmHasAvx2Support() &&
          cpuinfo_has_x86_fma3();
      for (const int zero_point : {-1, 0, maximum / 2, maximum}) {
        for (const float scale :
             {1.e-40f, numeric_limits<float>::denorm_min()}) {
          ASSERT_TRUE(isfinite(scale) && scale > 0);
          ASSERT_TRUE(isinf(1.f / scale));
          vector<float> reference(source.size());
          for (size_t i = 0; i < source.size(); ++i) {
            const auto value = widenHalfReference(source[i]);
            reference[i] = (source[i].val & 0x7fff) == 0
                ? 1.f
                : (!float_vector && isnan(value)
                       ? numeric_limits<float>::infinity()
                       : value);
          }
          const TensorQuantizationParams qparams{scale, zero_point, precision};
          for (const int threads : {1, 8}) {
            vector<T> expected(source.size()), actual(source.size() + 16, 42);
            for (int id = 0; id < threads; ++id) {
              Quantize<T>(
                  reference.data(),
                  expected.data(),
                  source.size(),
                  qparams,
                  id,
                  threads);
              Quantize<T>(
                  source.data(),
                  actual.data() + 8,
                  source.size(),
                  qparams,
                  id,
                  threads);
            }
            const T quantized_zero =
                clamp<double, T>(zero_point, precision, std::is_signed_v<T>);
            for (size_t i = 0; i < source.size(); ++i) {
              if ((source[i].val & 0x7fff) == 0)
                expected[i] = quantized_zero;
            }
            EXPECT_TRUE(
                equal(expected.begin(), expected.end(), actual.begin() + 8));
            EXPECT_TRUE(all_of(actual.begin(), actual.begin() + 8, [](auto x) {
              return x == 42;
            }));
            EXPECT_TRUE(all_of(actual.end() - 8, actual.end(), [](auto x) {
              return x == 42;
            }));
            vector<T> fallback(source.size() + 16, 42);
            QuantizeHalfFallback<T>(
                source.data(),
                fallback.data() + 8,
                source.size(),
                qparams,
                float_vector);
            EXPECT_TRUE(
                equal(expected.begin(), expected.end(), fallback.begin() + 8));
            EXPECT_TRUE(
                all_of(fallback.begin(), fallback.begin() + 8, [](auto x) {
                  return x == 42;
                }));
            EXPECT_TRUE(all_of(fallback.end() - 8, fallback.end(), [](auto x) {
              return x == 42;
            }));
            EXPECT_EQ(source, original);
          }
        }
      }
    }
  }
}
TEST(HalfQuantizeTest, TinyScaleZero_float16_int8_t) {
  testTinyScaleZeros<int8_t, float16>();
}
TEST(HalfQuantizeTest, TinyScaleZero_bfloat16_int8_t) {
  testTinyScaleZeros<int8_t, bfloat16>();
}
TEST(HalfQuantizeTest, TinyScaleZero_float16_uint8_t) {
  testTinyScaleZeros<uint8_t, float16>();
}
TEST(HalfQuantizeTest, TinyScaleZero_bfloat16_uint8_t) {
  testTinyScaleZeros<uint8_t, bfloat16>();
}
TEST(HalfQuantizeTest, TinyScaleZero_float16_int16_t) {
  testTinyScaleZeros<int16_t, float16>();
}
TEST(HalfQuantizeTest, TinyScaleZero_bfloat16_int16_t) {
  testTinyScaleZeros<int16_t, bfloat16>();
}
TEST(HalfQuantizeTest, TinyScaleZero_float16_uint16_t) {
  testTinyScaleZeros<uint16_t, float16>();
}
TEST(HalfQuantizeTest, TinyScaleZero_bfloat16_uint16_t) {
  testTinyScaleZeros<uint16_t, bfloat16>();
}

template <typename T, FbgemmHalfType InputType>
static void testExactZerosWithDaz() {
#if CPUINFO_ARCH_X86 || CPUINFO_ARCH_X86_64
  struct RestoreMxcsr {
    unsigned saved = _mm_getcsr();
    ~RestoreMxcsr() {
      _mm_setcsr(saved);
    }
  };
  const vector<InputType> pattern{
      InputType{0x0000},
      InputType{0x8000},
      InputType{0x0001},
      InputType{0x8001}};
  constexpr int precision = sizeof(T) * 8;
  constexpr int64_t maximum =
      (int64_t{1} << (precision - std::is_signed_v<T>)) - 1;
  constexpr int64_t minimum =
      std::is_signed_v<T> ? -(int64_t{1} << (precision - 1)) : 0;
  const bool float_vector = sizeof(T) == 1 && cpuinfo_initialize() &&
      fbgemmHasAvx2Support() && cpuinfo_has_x86_fma3();
  for (const unsigned mode : {0x0040u, 0x8040u}) {
    RestoreMxcsr restore;
    _mm_setcsr(restore.saved | mode);
    for (const int length : {4, 8, 9, 17}) {
      vector<InputType> source(length);
      for (int i = 0; i < length; ++i)
        source[i] = pattern[i % pattern.size()];
      const vector<InputType> original(source.begin(), source.end());
      const TensorQuantizationParams qparams{1.e-40f, 3, precision};
      vector<T> actual(length), fallback(length);
      Quantize<T>(source.data(), actual.data(), length, qparams);
      QuantizeHalfFallback<T>(
          source.data(), fallback.data(), length, qparams, float_vector);
      EXPECT_EQ(actual, fallback);
      for (int i = 0; i < length; ++i) {
        if ((source[i].val & 0x7fff) == 0) {
          EXPECT_EQ(actual[i], 3);
        } else if (
            std::is_same_v<InputType, bfloat16> ||
            (source[i].val & 0x8000) == 0) {
          EXPECT_EQ(actual[i], maximum);
        } else {
          EXPECT_EQ(actual[i], minimum);
        }
      }
      EXPECT_EQ(source, original);
    }
  }
#else
  GTEST_SKIP() << "MXCSR is unavailable on this architecture";
#endif
}
TEST(HalfQuantizeTest, ExactZeroDaz_float16_int8_t) {
  testExactZerosWithDaz<int8_t, float16>();
}
TEST(HalfQuantizeTest, ExactZeroDaz_bfloat16_int8_t) {
  testExactZerosWithDaz<int8_t, bfloat16>();
}
TEST(HalfQuantizeTest, ExactZeroDaz_float16_uint8_t) {
  testExactZerosWithDaz<uint8_t, float16>();
}
TEST(HalfQuantizeTest, ExactZeroDaz_bfloat16_uint8_t) {
  testExactZerosWithDaz<uint8_t, bfloat16>();
}
TEST(HalfQuantizeTest, ExactZeroDaz_float16_int16_t) {
  testExactZerosWithDaz<int16_t, float16>();
}
TEST(HalfQuantizeTest, ExactZeroDaz_bfloat16_int16_t) {
  testExactZerosWithDaz<int16_t, bfloat16>();
}
TEST(HalfQuantizeTest, ExactZeroDaz_float16_uint16_t) {
  testExactZerosWithDaz<uint16_t, float16>();
}
TEST(HalfQuantizeTest, ExactZeroDaz_bfloat16_uint16_t) {
  testExactZerosWithDaz<uint16_t, bfloat16>();
}

namespace {

template <typename T, typename InputType>
void testQuantizeNaNPolicy() {
  vector<InputType> source;
  if constexpr (std::is_same_v<InputType, float>) {
    for (const uint32_t sign : {0u, 0x80000000u}) {
      for (const uint32_t payload :
           {1u, 2u, 0x12345u, 0x3fffffu, 0x400000u, 0x654321u, 0x7fffffu}) {
        const uint32_t bits = sign | 0x7f800000u | payload;
        const float value = std::bit_cast<float>(bits);
        source.push_back(value);
      }
    }
  } else {
    constexpr uint16_t infinity =
        std::is_same_v<InputType, float16> ? 0x7c00 : 0x7f80;
    constexpr uint16_t payload_mask =
        std::is_same_v<InputType, float16> ? 0x03ff : 0x007f;
    for (const uint16_t sign : {0x0000, 0x8000}) {
      for (uint16_t payload = 1; payload <= payload_mask; ++payload) {
        source.push_back(
            InputType{static_cast<uint16_t>(sign | infinity | payload)});
      }
    }
  }
  vector<InputType> pattern(33);
  for (size_t i = 0; i < pattern.size(); ++i) {
    pattern[i] = source[i % source.size()];
  }
  const auto original = source;
  constexpr int width = sizeof(T) * 8;
  for (int precision = 1; precision <= width; ++precision) {
    const T upper =
        static_cast<T>((int64_t{1} << (precision - std::is_signed_v<T>)) - 1);
    for (const int32_t zero_point : {INT32_MIN, -1, 0, 1, 255, INT32_MAX}) {
      const TensorQuantizationParams qparams{0.125f, zero_point, precision};
      vector<T> actual(source.size() + 16, 42);
      Quantize<T>(source.data(), actual.data() + 8, source.size(), qparams);
      EXPECT_TRUE(all_of(actual.begin() + 8, actual.end() - 8, [=](T x) {
        return x == upper;
      }));
      EXPECT_TRUE(all_of(
          actual.begin(), actual.begin() + 8, [](T x) { return x == 42; }));
      EXPECT_TRUE(
          all_of(actual.end() - 8, actual.end(), [](T x) { return x == 42; }));
      if constexpr (std::is_same_v<InputType, float>) {
        for (const float value : source) {
          EXPECT_EQ(Quantize<T>(value, qparams), upper);
        }
      }
      for (const int length : {1, 7, 8, 9, 15, 16, 17, 33}) {
        vector<T> partitioned(length, 42);
        for (int id = 0; id < 8; ++id) {
          Quantize<T>(
              pattern.data(), partitioned.data(), length, qparams, id, 8);
        }
        EXPECT_EQ(partitioned, vector<T>(length, upper));
      }
    }
  }
  EXPECT_EQ(
      memcmp(source.data(), original.data(), source.size() * sizeof(InputType)),
      0);
}

template <typename T>
void testFloatTinyScaleZeroAndArithmeticNaN() {
#if CPUINFO_ARCH_X86 || CPUINFO_ARCH_X86_64
  struct RestoreMxcsr {
    unsigned saved = _mm_getcsr();
    ~RestoreMxcsr() {
      _mm_setcsr(saved);
    }
  } restore;
  const vector<uint32_t> bits{0, 0x80000000u, 1, 0x80000001u};
  vector<float> source(17);
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = std::bit_cast<float>(bits[i % bits.size()]);
  }
  for (const unsigned mode : {0x0040u, 0x8040u}) {
    _mm_setcsr(restore.saved | mode);
    for (const int precision : {1, 4, int(sizeof(T) * 8)}) {
      const int64_t upper =
          (int64_t{1} << (precision - std::is_signed_v<T>)) - 1;
      const int64_t lower =
          std::is_signed_v<T> ? -(int64_t{1} << (precision - 1)) : 0;
      for (const int zero_point : {INT32_MIN, -1, 3, INT32_MAX}) {
        const TensorQuantizationParams qparams{1.e-40f, zero_point, precision};
        vector<T> actual(source.size());
        Quantize<T>(source.data(), actual.data(), source.size(), qparams);
        for (size_t i = 0; i < source.size(); ++i) {
          const auto expected =
              i % 4 < 2 ? std::clamp<int64_t>(zero_point, lower, upper) : upper;
          EXPECT_EQ(actual[i], expected);
          EXPECT_EQ(Quantize<T>(source[i], qparams), expected);
        }
      }
    }
  }
#endif
}

} // namespace

TEST(QuantizeNaNTest, Int8) {
  testQuantizeNaNPolicy<int8_t, float>();
  testQuantizeNaNPolicy<int8_t, float16>();
  testQuantizeNaNPolicy<int8_t, bfloat16>();
  testFloatTinyScaleZeroAndArithmeticNaN<int8_t>();
}
TEST(QuantizeNaNTest, UInt8) {
  testQuantizeNaNPolicy<uint8_t, float>();
  testQuantizeNaNPolicy<uint8_t, float16>();
  testQuantizeNaNPolicy<uint8_t, bfloat16>();
  testFloatTinyScaleZeroAndArithmeticNaN<uint8_t>();
}
TEST(QuantizeNaNTest, Int16) {
  testQuantizeNaNPolicy<int16_t, float>();
  testQuantizeNaNPolicy<int16_t, float16>();
  testQuantizeNaNPolicy<int16_t, bfloat16>();
  testFloatTinyScaleZeroAndArithmeticNaN<int16_t>();
}
TEST(QuantizeNaNTest, UInt16) {
  testQuantizeNaNPolicy<uint16_t, float>();
  testQuantizeNaNPolicy<uint16_t, float16>();
  testQuantizeNaNPolicy<uint16_t, bfloat16>();
  testFloatTinyScaleZeroAndArithmeticNaN<uint16_t>();
}
TEST(QuantizeNaNTest, Int32) {
  testQuantizeNaNPolicy<int32_t, float>();
  testFloatTinyScaleZeroAndArithmeticNaN<int32_t>();
}

TEST(QuantizeNaNTest, DefinedFiniteParity) {
  mt19937 random(0x46424745);
  uniform_real_distribution<float> distribution(-512.f, 512.f);
  vector<float> source(1031);
  std::ranges::generate(source, [&] { return distribution(random); });
  for (const float scale : {0.00214854861f, 0.03125f, 0.125f, 1.f}) {
    for (const int zero_point : {-127, -3, 0, 127, 255}) {
      for (int precision = 1; precision <= 8; ++precision) {
        const TensorQuantizationParams qparams{scale, zero_point, precision};
        vector<int8_t> signed_result(source.size());
        vector<uint8_t> unsigned_result(source.size());
        Quantize<int8_t>(
            source.data(), signed_result.data(), source.size(), qparams);
        Quantize<uint8_t>(
            source.data(), unsigned_result.data(), source.size(), qparams);
        for (size_t i = 0; i < source.size(); ++i) {
          // Frozen foundation FP32 arithmetic, restricted to defined finite
          // casts.
          const float scaled = source[i] * (1.f / scale);
          const float affine = zero_point + std::nearbyint(scaled);
          const int64_t lower = -(int64_t{1} << (precision - 1));
          const int64_t upper = (int64_t{1} << (precision - 1)) - 1;
          const auto signed_expected =
              static_cast<int8_t>(std::clamp<double>(affine, lower, upper));
          const auto unsigned_expected = static_cast<uint8_t>(
              std::clamp<double>(affine, 0, (int64_t{1} << precision) - 1));
          EXPECT_EQ(signed_result[i], signed_expected);
          EXPECT_EQ(unsigned_result[i], unsigned_expected);
          EXPECT_EQ(Quantize<int8_t>(source[i], qparams), signed_expected);
          EXPECT_EQ(Quantize<uint8_t>(source[i], qparams), unsigned_expected);
        }
      }
    }
  }
}

namespace {

template <typename T>
T affineQuantizationReference(
    float value,
    const TensorQuantizationParams& qparams) {
  const int64_t maximum =
      (int64_t{1} << (qparams.precision - std::is_signed_v<T>)) - 1;
  const int64_t minimum =
      std::is_signed_v<T> ? -(int64_t{1} << (qparams.precision - 1)) : 0;
  const volatile float reciprocal = 1.f / qparams.scale;
  const volatile uint32_t magnitude =
      std::bit_cast<uint32_t>(value) & 0x7fffffff;
  if (std::isinf(reciprocal) && magnitude == 0) {
    return static_cast<T>(
        std::clamp<int64_t>(qparams.zero_point, minimum, maximum));
  }
  const volatile float scaled = value * reciprocal;
  if (std::isnan(scaled)) {
    return static_cast<T>(maximum);
  }
  long double affine = 0;
  if constexpr (sizeof(T) == 1) {
    affine =
        std::nearbyint(static_cast<long double>(scaled)) + qparams.zero_point;
  } else {
    // Wider scalar outputs preserve their defined FP32 affine addition.
    const float legacy_affine =
        qparams.zero_point + std::nearbyint(float(scaled));
    affine = legacy_affine;
  }
  return static_cast<T>(std::clamp<long double>(affine, minimum, maximum));
}

template <typename T, typename InputType>
void testAffineSaturation() {
#if CPUINFO_ARCH_X86 || CPUINFO_ARCH_X86_64
  struct RestoreMxcsr {
    unsigned saved = _mm_getcsr();
    ~RestoreMxcsr() {
      _mm_setcsr(saved);
    }
  } restore;
#endif
  const float infinity = numeric_limits<float>::infinity();
  const vector<float> pattern{
      -infinity,
      infinity,
      -numeric_limits<float>::max(),
      numeric_limits<float>::max(),
      -2147483648.f,
      2147483648.f,
      nextafter(-2147483648.f, -infinity),
      nextafter(-2147483648.f, infinity),
      nextafter(2147483648.f, -infinity),
      nextafter(2147483648.f, infinity),
      -16777216.f,
      16777216.f,
      -32768.f,
      65535.f,
      -1.5f,
      -0.5f,
      0.5f,
      1.5f,
      2.5f,
      -0.f,
      0.f,
      numeric_limits<float>::denorm_min(),
      -numeric_limits<float>::denorm_min(),
      numeric_limits<float>::quiet_NaN(),
      -numeric_limits<float>::quiet_NaN()};
  for (const unsigned mode : {0u, 0x0040u, 0x8040u}) {
#if CPUINFO_ARCH_X86 || CPUINFO_ARCH_X86_64
    _mm_setcsr((restore.saved & ~0xe040u) | mode);
#endif
    for (const float scale : {1.f, 0.00214854861f, 0.03125f, 1.e-40f}) {
      for (const int32_t zero_point :
           {INT32_MIN,
            INT32_MIN + 1,
            INT32_MIN + 127,
            -16777216,
            -65536,
            -32768,
            -255,
            -128,
            -127,
            -1,
            0,
            1,
            127,
            128,
            255,
            256,
            32767,
            65535,
            16777216,
            INT32_MAX - 255,
            INT32_MAX - 1,
            INT32_MAX}) {
        for (const int precision : {1, 8, int(sizeof(T) * 8)}) {
          const TensorQuantizationParams qparams{scale, zero_point, precision};
          const int64_t minimum =
              std::is_signed_v<T> ? -(int64_t{1} << (precision - 1)) : 0;
          const int64_t maximum =
              (int64_t{1} << (precision - std::is_signed_v<T>)) - 1;
          vector<float> values = pattern;
          for (const int64_t bound : {minimum, maximum}) {
            const float threshold = static_cast<float>(
                (static_cast<long double>(bound) - zero_point) * scale);
            values.push_back(nextafter(threshold, -infinity));
            values.push_back(threshold);
            values.push_back(nextafter(threshold, infinity));
          }
          vector<InputType> source(257);
          vector<T> expected(source.size());
          for (size_t i = 0; i < source.size(); ++i) {
            const float value = values[i % values.size()];
            float widened = 0;
            if constexpr (std::is_same_v<InputType, float>) {
              source[i] = value;
              widened = value;
            } else {
              source[i] = convert_ref<InputType>(value);
              widened = widenHalfReference(source[i]);
            }
            expected[i] = affineQuantizationReference<T>(widened, qparams);
            EXPECT_EQ(Quantize<T>(widened, qparams), expected[i]);
          }
          const auto original = source;
          for (const int length : {0, 1, 7, 8, 9, 17, 33, 257}) {
            for (const int threads : {1, 3, 8}) {
              vector<T> actual(length + 16, 42);
              for (int id = 0; id < threads; ++id) {
                Quantize<T>(
                    source.data(),
                    actual.data() + 8,
                    length,
                    qparams,
                    id,
                    threads);
              }
              EXPECT_TRUE(equal(
                  expected.begin(),
                  expected.begin() + length,
                  actual.begin() + 8));
              EXPECT_TRUE(all_of(actual.begin(), actual.begin() + 8, [](T x) {
                return x == 42;
              }));
              EXPECT_TRUE(all_of(
                  actual.end() - 8, actual.end(), [](T x) { return x == 42; }));
            }
            if constexpr (!std::is_same_v<InputType, float>) {
              for (const bool vector_support : {false, true}) {
                vector<T> fallback(length + 16, 42);
                QuantizeHalfFallback<T>(
                    source.data(),
                    fallback.data() + 8,
                    length,
                    qparams,
                    vector_support);
                EXPECT_TRUE(equal(
                    expected.begin(),
                    expected.begin() + length,
                    fallback.begin() + 8));
                EXPECT_TRUE(
                    all_of(fallback.begin(), fallback.begin() + 8, [](T x) {
                      return x == 42;
                    }));
                EXPECT_TRUE(all_of(fallback.end() - 8, fallback.end(), [](T x) {
                  return x == 42;
                }));
              }
            }
          }
          EXPECT_EQ(
              memcmp(
                  source.data(),
                  original.data(),
                  source.size() * sizeof(InputType)),
              0);
        }
      }
    }
  }
}

} // namespace

TEST(QuantizeOverflowTest, Int8) {
  testAffineSaturation<int8_t, float>();
  testAffineSaturation<int8_t, float16>();
  testAffineSaturation<int8_t, bfloat16>();
}
TEST(QuantizeOverflowTest, UInt8) {
  testAffineSaturation<uint8_t, float>();
  testAffineSaturation<uint8_t, float16>();
  testAffineSaturation<uint8_t, bfloat16>();
}
TEST(QuantizeOverflowTest, Int16) {
  testAffineSaturation<int16_t, float>();
  testAffineSaturation<int16_t, float16>();
  testAffineSaturation<int16_t, bfloat16>();
}
TEST(QuantizeOverflowTest, UInt16) {
  testAffineSaturation<uint16_t, float>();
  testAffineSaturation<uint16_t, float16>();
  testAffineSaturation<uint16_t, bfloat16>();
}
TEST(QuantizeOverflowTest, Int32) {
  testAffineSaturation<int32_t, float>();
}

TEST(QuantizeOverflowTest, WiderScalarFiniteCompatibility) {
  EXPECT_EQ(Quantize<int32_t>(16777216.f, 1, 1.f, 32), 16777216);
  EXPECT_EQ(Quantize<int16_t>(-2147483648.f, INT32_MAX, 1.f, 16), 0);
  EXPECT_EQ(Quantize<uint16_t>(2147483648.f, INT32_MIN + 1, 1.f, 16), 0);
  EXPECT_EQ(Quantize<int8_t>(-2147483648.f, INT32_MAX, 1.f, 8), -1);
  EXPECT_EQ(Quantize<uint8_t>(2147483648.f, INT32_MIN + 1, 1.f, 8), 1);
}
