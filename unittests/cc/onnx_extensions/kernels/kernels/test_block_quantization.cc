// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/kernels/cast_float8.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_extensions/kernels/kernels/quantization/include_quantization_kernels.h"
#include "onnx_proto/onnx_helper.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace ONNX_LIGHT_NAMESPACE {
namespace {

using namespace core::runtime;
using onnx_kernels::kernel::BlockQuantizationScales;
using onnx_kernels::kernel::PackMatMulNBits;

NodeProto MakeNode(const char *op, int64_t type, int64_t block, bool asym = false) {
  NodeProto node;
  node.set_domain("ai.rt");
  node.set_op_type(op);
  node.add_input("W");
  AddAttribute<int64_t>(node, "element_type", type);
  AddAttribute<int64_t>(node, "block_size", block);
  if (std::string_view(op) == "BlockQuantizationScales") {
    node.add_input("importance");
    node.add_output("scales");
    if (asym) {
      AddAttribute<int64_t>(node, "symmetric", 0);
      node.add_output("zp");
    }
  } else {
    node.add_input("scales");
    node.add_output("B");
    if (asym) {
      node.add_input("zp");
      node.add_output("packed_zp");
    }
  }
  return node;
}

float FloatCode(float value, int type) {
  switch (type) {
  case TensorProto::FLOAT4E2M1:
    return Float4E2M1NibbleToFloat(FloatRoundToFloat4E2M1Nibble(value));
  case TensorProto::FLOAT8E4M3FN:
    return Float8E4M3FNBitsToFloat(FloatToFloat8E4M3FNBits(value));
  case TensorProto::FLOAT8E4M3FNUZ:
    return Float8E4M3FNUZBitsToFloat(FloatToFloat8E4M3FNUZBits(value));
  case TensorProto::FLOAT8E5M2:
    return Float8E5M2BitsToFloat(FloatToFloat8E5M2Bits(value));
  default:
    return Float8E5M2FNUZBitsToFloat(FloatToFloat8E5M2FNUZBits(value));
  }
}

TEST(BlockQuantization, ExactMatchesOrImprovesEverySearchForAllElementTypes) {
  const KernelContext ctx{DefaultOpset(24)};
  const std::vector<float> row{-5.3f, -2.57f, 0.2f,   2.96f,  6.12f, -0.02f, -2.7f, 3.14f, 5.57f,
                               8.19f, -1.7f,  -0.55f, -1.42f, 2.37f, -3.1f,  4.65f, -0.97f};
  auto w = row;
  w.resize(2 * row.size(), 0);
  std::vector<float> importance(w.size(), 1);
  for (size_t i = 0; i < row.size(); ++i)
    importance[i] = w[i] * w[i] + 0.01f;
  const std::pair<int, int> cases[] = {
      {TensorProto::INT2, 2},           {TensorProto::UINT2, 2},
      {TensorProto::INT4, 4},           {TensorProto::UINT4, 4},
      {TensorProto::INT8, 8},           {TensorProto::UINT8, 8},
      {TensorProto::FLOAT4E2M1, 0},     {TensorProto::FLOAT8E4M3FN, 0},
      {TensorProto::FLOAT8E4M3FNUZ, 0}, {TensorProto::FLOAT8E5M2, 0},
      {TensorProto::FLOAT8E5M2FNUZ, 0},
  };
  for (const auto &[type, bits] : cases) {
    for (const bool asym : {false, true}) {
      if (asym && !bits)
        continue;
      SCOPED_TRACE(::testing::Message() << "type=" << type << ", asymmetric=" << asym);
      double best_approximation = std::numeric_limits<double>::infinity();
      for (int method = 0; method <= 5; ++method) {
        if (method == 1 && (!bits || asym))
          continue;
        auto node = MakeNode("BlockQuantizationScales", type, 16, asym);
        AddAttribute<int64_t>(node, "method", method);
        BlockQuantizationScales kernel(ctx);
        kernel.set_node(node);
        RuntimeContext rt(ctx);
        rt.Set("W", Tensor::FromFloat({2, 17}, w));
        rt.Set("importance", Tensor::FromFloat({2, 17}, importance));
        kernel.Run(rt);
        const auto &scales = rt.Get("scales");
        ASSERT_EQ(scales.shape, (Shape{2, 2}));
        EXPECT_EQ(scales.AsFloat()[2], 1);
        EXPECT_EQ(scales.AsFloat()[3], 1);
        double error = 0;
        for (size_t i = 0; i < row.size(); ++i) {
          const auto scale = scales.AsFloat()[i / 16];
          const double v = double(row[i]) / scale;
          double code;
          if (bits) {
            const int zero = asym ? rt.Get("zp").bytes()[i / 16] : 1 << (bits - 1);
            code = std::clamp(std::nearbyint(v + zero), 0.0, double((1 << bits) - 1)) - zero;
          } else {
            code = FloatCode(static_cast<float>(v), type);
          }
          const double residual = row[i] - code * scale;
          error += importance[i] * residual * residual;
        }
        if (method == 5)
          EXPECT_LE(error, best_approximation + 1e-8);
        else
          best_approximation = std::min(best_approximation, error);
      }
    }
  }
}

TEST(BlockQuantization, MatchesOrtPackingWithAsymmetricTailAndChecksInvalidInputs) {
  RuntimeContext rt;
  const auto node = MakeNode("PackMatMulNBits", TensorProto::INT2, 16, true);
  PackMatMulNBits pack(KernelContext{DefaultOpset(24)});
  pack.set_node(node);
  std::vector<float> w(17);
  w[0] = -1;
  w[1] = 0;
  w[2] = 1;
  w[3] = 2;
  w[16] = 1;
  rt.Set("W", Tensor::FromFloat({1, 17}, w));
  rt.Set("scales", Tensor::FromFloat({1, 2}, {1, 1}));
  rt.Set("zp", Tensor::FromUint8({1, 2}, {1, 2}));
  pack.Run(rt);
  const auto &b = rt.Get("B");
  ASSERT_EQ(b.shape, (Shape{1, 2, 4}));
  EXPECT_EQ(std::vector<uint8_t>(b.bytes(), b.bytes() + b.size_bytes()),
            (std::vector<uint8_t>{0xe4, 0x55, 0x55, 0x55, 3, 0, 0, 0}));
  EXPECT_EQ(rt.Get("packed_zp").bytes()[0], 9);
  rt.Put("zp", Tensor::FromUint8({1, 2}, {1, 4}));
  EXPECT_THROW(pack.Run(rt), std::invalid_argument);
}

TEST(BlockQuantization, RejectsInvalidImportanceInParallelBlock) {
  const KernelContext ctx{DefaultOpset(24)};
  const auto node = MakeNode("BlockQuantizationScales", TensorProto::INT4, 16);
  BlockQuantizationScales kernel(ctx);
  kernel.set_node(node);
  RuntimeContext rt(ctx);
  rt.Set("W", Tensor::FromFloat({2, 32}, std::vector<float>(64, 1)));
  std::vector<float> importance(64, 1);
  importance.back() = -1;
  rt.Set("importance", Tensor::FromFloat({2, 32}, importance));
  EXPECT_THROW(kernel.Run(rt), std::invalid_argument);
  EXPECT_FALSE(rt.Has("scales"));
}

TEST(BlockQuantization, ExactFindsTheScaleOnTheCorrectSideOfAnFp4RoundingTie) {
  const KernelContext ctx{DefaultOpset(24)};
  auto node = MakeNode("BlockQuantizationScales", TensorProto::FLOAT4E2M1, 16);
  AddAttribute<int64_t>(node, "method", 5);
  BlockQuantizationScales kernel(ctx);
  kernel.set_node(node);
  RuntimeContext rt(ctx);
  rt.Set("W", Tensor::FromDouble({1, 2}, {6., 0.25000001}));
  rt.Set("importance", Tensor::FromFloat({1, 2}, {1.f, 8e-6f}));
  kernel.Run(rt);
  EXPECT_EQ(rt.Get("scales").AsFloat()[0], std::nextafter(1.f, 0.f));
}

TEST(BlockQuantization, ExactMatchesExhaustiveNvfp4ScaleSearch) {
  const KernelContext ctx{DefaultOpset(24)};
  const std::vector<float> w{-7.7f, -1.25f, 0.031f, 2.6f, -4.5f, 13.8f,
                             0.3f,  -0.23f, 4.7f,   8.2f, -3.5f, 0.542f};
  auto node = MakeNode("BlockQuantizationScales", TensorProto::FLOAT4E2M1, 16);
  AddAttribute<int64_t>(node, "scale_type", TensorProto::FLOAT8E4M3FN);
  AddAttribute<int64_t>(node, "method", 5);
  BlockQuantizationScales kernel(ctx);
  RuntimeContext rt(ctx);
  rt.Set("W", Tensor::FromFloat({1, 12}, w));
  rt.Set("importance", Tensor::FromFloat({1, 12}, std::vector<float>(w.size(), 1)));
  const auto check = [&](bool global_scale) {
    kernel.set_node(node);
    kernel.Run(rt);
    const float divisor = global_scale ? 1.f / rt.Get("global_scale").AsFloat()[0] : 1.f;
    const auto error = [&](uint8_t code) {
      const float scale = Float8E4M3FNBitsToFloat(code) / divisor;
      double error = 0;
      for (float value : w) {
        const auto q = FloatCode(value / scale, TensorProto::FLOAT4E2M1);
        const double residual = value - double(q) * scale;
        error += residual * residual;
      }
      return error;
    };
    const double actual = error(rt.Get("scales").bytes()[0]);
    for (uint8_t code = 1; code <= 126; ++code)
      EXPECT_LE(actual, error(code) + 1e-10);
  };
  check(false);
  AddAttribute<int64_t>(node, "global_scale", 1);
  node.add_output("");
  node.add_output("global_scale");
  check(true);
}

} // namespace
} // namespace ONNX_LIGHT_NAMESPACE
