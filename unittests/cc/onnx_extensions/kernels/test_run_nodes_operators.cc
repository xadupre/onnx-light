// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_run_nodes_helpers.h"

#include "onnx_core/backend_test/test_case.h"
#include "onnx_extensions/kernels/kernels/math/include_math_kernels.h"
#include "onnx_extensions/kernels/kernels/nn/include_nn_kernels.h"
#include "onnx_extensions/kernels/kernels/tensor/include_tensor_kernels.h"
#include "onnx_extensions/kernels/kernels/training/include_training_kernels.h"
#include "onnx_proto/onnx_helper.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::DefaultOpset;
using core::runtime::DataType;
using core::runtime::KernelContext;
using core::runtime::RunNode;
using core::runtime::RuntimeContext;
using core::runtime::Tensor;

namespace Test {

using run_nodes_test::MakeNode;

TEST(RunNodes, RunNodeGemmWithoutBiasUsesSchemaDefaults) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.tensors()["a"] = Tensor::FromFloat("a", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  rt.tensors()["b"] = Tensor::FromFloat("b", {2, 2}, {5.0f, 6.0f, 7.0f, 8.0f});
  NodeProto node = MakeNode("Gemm", {"a", "b"}, {"y"});
  RunNode(node, rt);
  ASSERT_NE(rt.tensors().find("y"), rt.tensors().end());
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, std::vector<int64_t>({2, 2}));
  ASSERT_EQ(y.element_count(), 4);
  const float *got = y.AsFloat();
  EXPECT_FLOAT_EQ(got[0], 19.0f);
  EXPECT_FLOAT_EQ(got[1], 22.0f);
  EXPECT_FLOAT_EQ(got[2], 43.0f);
  EXPECT_FLOAT_EQ(got[3], 50.0f);
}

TEST(RunNodes, RunNodeNormalisesDefaultDomain) {
  // The default ONNX domain is the empty string. The dispatcher must
  // normalise it to ``ai.onnx`` before looking up the kernel.
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {2}, {-1.5f, 2.5f});
  NodeProto node = MakeNode("Abs", {"x"}, {"y"}); // empty domain
  EXPECT_TRUE(node.domain().empty());
  RunNode(node, rt);
  const float *got = rt.tensors()["y"].AsFloat();
  ASSERT_EQ(rt.tensors()["y"].element_count(), 2);
  EXPECT_FLOAT_EQ(got[0], 1.5f);
  EXPECT_FLOAT_EQ(got[1], 2.5f);
}

TEST(RunNodes, RunNodeCastFromDispatchTable) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {3}, {-1.5f, 0.0f, 2.75f});
  NodeProto node = MakeNode("Cast", {"x"}, {"y"});
  AttributeProto *to = node.add_attribute();
  to->set_name("to");
  to->set_type(AttributeProto::INT);
  to->set_i(static_cast<int64_t>(DataType::INT32));

  RunNode(node, rt);

  const Tensor &y = rt.tensors().at("y");
  EXPECT_EQ(y.data_type, static_cast<int32_t>(DataType::INT32));
  EXPECT_EQ(y.shape, std::vector<int64_t>({3}));
  const int32_t *got = y.AsInt32();
  EXPECT_EQ(got[0], -1);
  EXPECT_EQ(got[1], 0);
  EXPECT_EQ(got[2], 2);
}

TEST(RunNodes, RunNodeBitCastFromDispatchTable) {
  RuntimeContext rt(KernelContext(DefaultOpset(26)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {3}, {0.0f, 1.0f, -1.0f});
  NodeProto node = MakeNode("BitCast", {"x"}, {"y"});
  AttributeProto *to = node.add_attribute();
  to->set_name("to");
  to->set_type(AttributeProto::INT);
  to->set_i(static_cast<int64_t>(DataType::INT32));

  RunNode(node, rt);

  const Tensor &y = rt.tensors().at("y");
  EXPECT_EQ(y.data_type, static_cast<int32_t>(DataType::INT32));
  EXPECT_EQ(y.shape, std::vector<int64_t>({3}));
  const int32_t *got = y.AsInt32();
  EXPECT_EQ(got[0], 0);
  EXPECT_EQ(got[1], 1065353216);
  EXPECT_EQ(got[2], -1082130432);
}

TEST(RunNodes, RunNodeNonMaxSuppressionFromDispatchTable) {
  // NonMaxSuppression was introduced in ONNX opset 10; use opset 11 to match
  // the other NonMaxSuppression kernel tests in this repository.
  RuntimeContext rt(KernelContext(DefaultOpset(11)));
  rt.tensors()["boxes"] =
      Tensor::FromFloat("boxes", {1, 2, 4}, {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 10.0f, 1.0f, 11.0f});
  rt.tensors()["scores"] = Tensor::FromFloat("scores", {1, 1, 2}, {0.9f, 0.8f});
  rt.tensors()["max_output_boxes_per_class"] =
      Tensor::FromInt64("max_output_boxes_per_class", {1}, {10});
  rt.tensors()["iou_threshold"] = Tensor::FromFloat("iou_threshold", {1}, {0.5f});
  rt.tensors()["score_threshold"] = Tensor::FromFloat("score_threshold", {1}, {0.0f});

  NodeProto node = MakeNode(
      "NonMaxSuppression",
      {"boxes", "scores", "max_output_boxes_per_class", "iou_threshold", "score_threshold"},
      {"selected_indices"});
  RunNode(node, rt);

  const Tensor &selected = rt.tensors().at("selected_indices");
  EXPECT_EQ(selected.shape, (std::vector<int64_t>{2, 3}));
  const int64_t *py = selected.AsInt64();
  const std::vector<int64_t> expected = {0, 0, 0, 0, 0, 1};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(py[i], expected[i]);
  }
}

TEST(RunNodes, RunNodeNonZeroFromDispatchTable) {
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {2, 3}, {1.0f, 0.0f, 2.0f, 0.0f, 3.0f, 0.0f});

  NodeProto node = MakeNode("NonZero", {"x"}, {"y"});
  RunNode(node, rt);

  const Tensor &y = rt.tensors().at("y");
  EXPECT_EQ(y.shape, (std::vector<int64_t>{2, 3}));
  const int64_t *py = y.AsInt64();
  const std::vector<int64_t> expected = {0, 0, 1, 0, 2, 1};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(py[i], expected[i]);
  }
}

TEST(RunNodes, RunNodeQuantizeLinearFromDispatchTable) {
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {4}, {0.0f, 2.0f, 3.0f, 254.0f});
  rt.tensors()["y_scale"] = Tensor::FromFloat("y_scale", {}, {2.0f});

  NodeProto node = MakeNode("QuantizeLinear", {"x", "y_scale"}, {"y"});
  RunNode(node, rt);

  const Tensor &y = rt.tensors().at("y");
  EXPECT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::UINT8));
  EXPECT_EQ(y.shape, std::vector<int64_t>({4}));
  ASSERT_EQ(y.element_count(), 4);
  const std::uint8_t *py = reinterpret_cast<const std::uint8_t *>(y.bytes());
  EXPECT_EQ(py[0], 0);
  EXPECT_EQ(py[1], 1);
  EXPECT_EQ(py[2], 2);
  EXPECT_EQ(py[3], 127);
}

TEST(RunNodes, RunNodeDequantizeLinearFromDispatchTable) {
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["x"] = Tensor::FromUint8("x", {3}, {0, 3, 128});
  rt.tensors()["x_scale"] = Tensor::FromFloat("x_scale", {}, {2.0f});
  rt.tensors()["x_zero_point"] = Tensor::FromUint8("x_zero_point", {}, {128});

  NodeProto node = MakeNode("DequantizeLinear", {"x", "x_scale", "x_zero_point"}, {"y"});
  RunNode(node, rt);

  const Tensor &y = rt.tensors().at("y");
  EXPECT_EQ(y.shape, std::vector<int64_t>({3}));
  ASSERT_EQ(y.element_count(), 3);
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], -256.0f);
  EXPECT_FLOAT_EQ(py[1], -250.0f);
  EXPECT_FLOAT_EQ(py[2], 0.0f);
}

TEST(RunNodes, RunNodeDynamicQuantizeLinearFromDispatchTable) {
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {4}, {0.0f, 2.0f, -2.0f, 4.0f});

  NodeProto node = MakeNode("DynamicQuantizeLinear", {"x"}, {"y", "y_scale", "y_zero_point"});
  RunNode(node, rt);

  const Tensor &y = rt.tensors().at("y");
  const Tensor &y_scale = rt.tensors().at("y_scale");
  const Tensor &y_zp = rt.tensors().at("y_zero_point");
  EXPECT_EQ(y.shape, std::vector<int64_t>({4}));
  EXPECT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::UINT8));
  EXPECT_EQ(y_scale.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));
  EXPECT_EQ(y_zp.data_type, static_cast<int32_t>(core::runtime::DataType::UINT8));
  EXPECT_TRUE(y_scale.shape.empty());
  EXPECT_TRUE(y_zp.shape.empty());
}

TEST(RunNodes, RunNodeEyeLikeUsesAttributes) {
  // Verify the EyeLike trampoline forwards both the ``k`` and ``dtype``
  // attributes to ``kernel::EyeLike``. Input shape is copied (2x3) and
  // the output uses dtype=INT64 (=7) with ones on the super-diagonal.
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {2, 3}, {0, 0, 0, 0, 0, 0});
  NodeProto node = MakeNode("EyeLike", {"x"}, {"y"});
  AttributeProto *attr_k = node.add_attribute();
  attr_k->set_name("k");
  attr_k->set_type(AttributeProto::AttributeType::INT);
  attr_k->set_i(1);
  AttributeProto *attr_dtype = node.add_attribute();
  attr_dtype->set_name("dtype");
  attr_dtype->set_type(AttributeProto::AttributeType::INT);
  attr_dtype->set_i(7); // INT64
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, std::vector<int64_t>({2, 3}));
  EXPECT_EQ(y.data_type, 7);
  const int64_t *got = y.AsInt64();
  EXPECT_EQ(got[0], 0);
  EXPECT_EQ(got[1], 1);
  EXPECT_EQ(got[2], 0);
  EXPECT_EQ(got[3], 0);
  EXPECT_EQ(got[4], 0);
  EXPECT_EQ(got[5], 1);
}

TEST(RunNodes, RunNodeAffineGridUsesAttributes) {
  RuntimeContext rt(KernelContext(DefaultOpset(20)));
  rt.tensors()["theta"] =
      Tensor::FromFloat("theta", {1, 2, 3}, {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});
  rt.tensors()["size"] = Tensor::FromInt64("size", {4}, {1, 1, 2, 2});

  NodeProto node = MakeNode("AffineGrid", {"theta", "size"}, {"grid"});
  AttributeProto *align_corners_attr = node.add_attribute();
  align_corners_attr->set_name("align_corners");
  align_corners_attr->set_type(AttributeProto::AttributeType::INT);
  align_corners_attr->set_i(1);

  RunNode(node, rt);

  const Tensor &grid = rt.tensors()["grid"];
  EXPECT_EQ(grid.shape, (std::vector<int64_t>{1, 2, 2, 2}));
  const float *got = grid.AsFloat();
  EXPECT_FLOAT_EQ(got[0], -1.0f);
  EXPECT_FLOAT_EQ(got[1], -1.0f);
  EXPECT_FLOAT_EQ(got[2], 1.0f);
  EXPECT_FLOAT_EQ(got[3], -1.0f);
  EXPECT_FLOAT_EQ(got[4], -1.0f);
  EXPECT_FLOAT_EQ(got[5], 1.0f);
  EXPECT_FLOAT_EQ(got[6], 1.0f);
  EXPECT_FLOAT_EQ(got[7], 1.0f);
}

TEST(RunNodes, RunNodeBatchNormalizationFromDispatchTable) {
  // Verifies that the ``BatchNormalization`` trampoline routes through the
  // dispatch table, picks up the ``epsilon`` attribute, and produces the
  // inference-mode output ``Y = (X - mean) / sqrt(var + epsilon) * scale + B``
  // for a 1x2x1x3 input with per-channel parameters.
  RuntimeContext rt(KernelContext(DefaultOpset(15)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {1, 2, 1, 3}, {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f});
  rt.tensors()["scale"] = Tensor::FromFloat("scale", {2}, {1.0f, 1.5f});
  rt.tensors()["bias"] = Tensor::FromFloat("bias", {2}, {0.0f, 1.0f});
  rt.tensors()["mean"] = Tensor::FromFloat("mean", {2}, {0.0f, 3.0f});
  rt.tensors()["var"] = Tensor::FromFloat("var", {2}, {1.0f, 1.5f});

  NodeProto node = MakeNode("BatchNormalization", {"x", "scale", "bias", "mean", "var"}, {"y"});
  AttributeProto *epsilon_attr = node.add_attribute();
  epsilon_attr->set_name("epsilon");
  epsilon_attr->set_type(AttributeProto::AttributeType::FLOAT);
  epsilon_attr->set_f(1e-2f);

  RunNode(node, rt);

  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{1, 2, 1, 3}));
  ASSERT_EQ(y.element_count(), 6);
  const float *got = y.AsFloat();
  // Channel 0: (x - 0) / sqrt(1 + 1e-2) * 1 + 0
  const float inv0 = 1.0f / std::sqrt(1.0f + 1e-2f);
  EXPECT_FLOAT_EQ(got[0], -1.0f * inv0);
  EXPECT_FLOAT_EQ(got[1], 0.0f);
  EXPECT_FLOAT_EQ(got[2], 1.0f * inv0);
  // Channel 1: (x - 3) / sqrt(1.5 + 1e-2) * 1.5 + 1
  const float inv1 = 1.0f / std::sqrt(1.5f + 1e-2f);
  EXPECT_NEAR(got[3], (2.0f - 3.0f) * inv1 * 1.5f + 1.0f, 1e-6f);
  EXPECT_NEAR(got[4], (3.0f - 3.0f) * inv1 * 1.5f + 1.0f, 1e-6f);
  EXPECT_NEAR(got[5], (4.0f - 3.0f) * inv1 * 1.5f + 1.0f, 1e-6f);
}

TEST(RunNodes, RunNodeBatchNormalizationTrainingModeFromDispatchTable) {
  // Verifies that ``training_mode = 1`` routes through the dispatch table and
  // produces the three training-mode outputs (Y, running_mean, running_var).
  RuntimeContext rt(KernelContext(DefaultOpset(15)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {1, 2, 1, 3}, {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f});
  rt.tensors()["scale"] = Tensor::FromFloat("scale", {2}, {1.0f, 1.5f});
  rt.tensors()["bias"] = Tensor::FromFloat("bias", {2}, {0.0f, 1.0f});
  rt.tensors()["mean"] = Tensor::FromFloat("mean", {2}, {0.5f, 2.0f});
  rt.tensors()["var"] = Tensor::FromFloat("var", {2}, {1.0f, 2.0f});

  NodeProto node = MakeNode("BatchNormalization", {"x", "scale", "bias", "mean", "var"},
                            {"y", "running_mean", "running_var"});
  AttributeProto *training_attr = node.add_attribute();
  training_attr->set_name("training_mode");
  training_attr->set_type(AttributeProto::AttributeType::INT);
  training_attr->set_i(1);

  RunNode(node, rt);

  const float momentum = 0.9f;
  const float saved_mean0 = 0.0f, saved_mean1 = 3.0f;
  const float saved_var = 2.0f / 3.0f;

  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{1, 2, 1, 3}));
  const float *got = y.AsFloat();
  const float inv = 1.0f / std::sqrt(saved_var + 1e-5f);
  EXPECT_NEAR(got[0], (-1.0f - saved_mean0) * inv, 1e-4f);
  EXPECT_NEAR(got[3], (2.0f - saved_mean1) * inv * 1.5f + 1.0f, 1e-4f);

  const Tensor &rm = rt.tensors()["running_mean"];
  const Tensor &rv = rt.tensors()["running_var"];
  EXPECT_EQ(rm.shape, (std::vector<int64_t>{2}));
  EXPECT_EQ(rv.shape, (std::vector<int64_t>{2}));
  const float *prm = rm.AsFloat();
  const float *prv = rv.AsFloat();
  EXPECT_NEAR(prm[0], 0.5f * momentum + saved_mean0 * (1.0f - momentum), 1e-5f);
  EXPECT_NEAR(prm[1], 2.0f * momentum + saved_mean1 * (1.0f - momentum), 1e-5f);
  EXPECT_NEAR(prv[0], 1.0f * momentum + saved_var * (1.0f - momentum), 1e-5f);
  EXPECT_NEAR(prv[1], 2.0f * momentum + saved_var * (1.0f - momentum), 1e-5f);
}

TEST(RunNodes, RunNodeImageDecoderFromDispatchTable) {
  // ``ImageDecoder`` was introduced in ONNX opset 20. The reference kernel
  // does not link an image-decoding library and returns the empty
  // ``(0, 0, C)`` matrix mandated by the schema; ``pixel_format`` drives
  // the channel count.
  RuntimeContext rt(KernelContext(DefaultOpset(20)));
  rt.tensors()["encoded_stream"] =
      Tensor::FromUint8("encoded_stream", {4}, std::vector<uint8_t>{0x00, 0x01, 0x02, 0x03});

  NodeProto node = MakeNode("ImageDecoder", {"encoded_stream"}, {"image"});
  AttributeProto *pixel_format_attr = node.add_attribute();
  pixel_format_attr->set_name("pixel_format");
  pixel_format_attr->set_type(AttributeProto::AttributeType::STRING);
  pixel_format_attr->set_s("Grayscale");

  RunNode(node, rt);

  const Tensor &image = rt.tensors()["image"];
  EXPECT_EQ(image.data_type, static_cast<int32_t>(core::runtime::DataType::UINT8));
  EXPECT_EQ(image.shape, (std::vector<int64_t>{0, 0, 1}));
  EXPECT_EQ(image.element_count(), 0);
  EXPECT_TRUE(image.data.empty());
}

TEST(RunNodes, RunNodeImageDecoderDefaultsToRGB) {
  // Without ``pixel_format`` attribute, the default ``"RGB"`` produces a
  // 3-channel empty image.
  RuntimeContext rt(KernelContext(DefaultOpset(20)));
  rt.tensors()["encoded_stream"] =
      Tensor::FromUint8("encoded_stream", {2}, std::vector<uint8_t>{0xAA, 0xBB});

  NodeProto node = MakeNode("ImageDecoder", {"encoded_stream"}, {"image"});
  RunNode(node, rt);

  const Tensor &image = rt.tensors()["image"];
  EXPECT_EQ(image.shape, (std::vector<int64_t>{0, 0, 3}));
}

TEST(RunNodes, RunNodeExpandFromDispatchTable) {
  // Expand broadcasts a (3, 1) input to a (3, 4) shape.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {3, 1}, {1, 2, 3});
  rt.tensors()["shape"] = Tensor::FromInt64("shape", {2}, {3, 4});
  NodeProto node = MakeNode("Expand", {"x", "shape"}, {"y"});
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{3, 4}));
  const float *got = y.AsFloat();
  EXPECT_FLOAT_EQ(got[0], 1.0f);
  EXPECT_FLOAT_EQ(got[3], 1.0f);
  EXPECT_FLOAT_EQ(got[4], 2.0f);
  EXPECT_FLOAT_EQ(got[11], 3.0f);
}

TEST(RunNodes, RunNodeTileFromDispatchTable) {
  // Tile repeats a (2, 2) input by (2, 2) to produce a (4, 4) output.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {2, 2}, {0.0f, 1.0f, 2.0f, 3.0f});
  rt.tensors()["repeats"] = Tensor::FromInt64("repeats", {2}, {2, 2});
  NodeProto node = MakeNode("Tile", {"x", "repeats"}, {"y"});
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{4, 4}));
  const float *got = y.AsFloat();
  const std::vector<float> expected = {0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(got[i], expected[i]);
  }
}

TEST(RunNodes, RunNodeReshapeFromDispatchTable) {
  // Reshape with two inputs (data, shape) and the default ``allowzero`` (0).
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {2, 3}, {1, 2, 3, 4, 5, 6});
  rt.tensors()["shape"] = Tensor::FromInt64("shape", {2}, {3, 2});
  NodeProto node = MakeNode("Reshape", {"x", "shape"}, {"y"});
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{3, 2}));
  const float *got = y.AsFloat();
  EXPECT_FLOAT_EQ(got[0], 1.0f);
  EXPECT_FLOAT_EQ(got[5], 6.0f);
}

TEST(RunNodes, RunNodeResizeScalesFromDispatchTable) {
  // Resize via the (X, roi="", scales) input form. Upsamples a 1x1x2x2
  // NCHW tensor by [1, 1, 2, 3] using nearest mode and the asymmetric
  // coordinate transformation.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["X"] = Tensor::FromFloat("X", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  rt.tensors()["scales"] = Tensor::FromFloat("scales", {4}, {1.0f, 1.0f, 2.0f, 3.0f});
  NodeProto node = MakeNode("Resize", {"X", "", "scales"}, {"Y"});
  AttributeProto *coord = node.add_attribute();
  coord->set_name("coordinate_transformation_mode");
  coord->set_type(AttributeProto::AttributeType::STRING);
  coord->set_s("asymmetric");

  RunNode(node, rt);

  const Tensor &y = rt.tensors().at("Y");
  EXPECT_EQ(y.shape, (std::vector<int64_t>{1, 1, 4, 6}));
  EXPECT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));

  // Compare against the kernel's direct output to validate dispatch-time
  // wiring of inputs, attributes and outputs.
  onnx_kernels::kernel::Resize::Attributes attrs;
  attrs.coordinate_transformation_mode = "asymmetric";
  const onnx_kernels::kernel::Resize resize_kernel(rt.kernel_ctx());
  const Tensor y_ref = resize_kernel(rt.tensors().at("X"), rt.tensors().at("scales"), attrs);
  ASSERT_EQ(y.element_count(), y_ref.element_count());
  for (int64_t i = 0; i < y.element_count(); ++i) {
    EXPECT_FLOAT_EQ(y.AsFloat()[i], y_ref.AsFloat()[i]);
  }
}

TEST(RunNodes, ResizeAlignCornersUsesIntegerOutputSize) {
  RuntimeContext rt(KernelContext(DefaultOpset(19)));
  const onnx_kernels::kernel::Resize resize_kernel(rt.kernel_ctx());
  const Tensor x =
      Tensor::FromFloat("X", {1, 1, 2, 4}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});
  const Tensor scales = Tensor::FromFloat("scales", {4}, {1.0f, 1.0f, 0.6f, 0.6f});
  const Tensor sizes = Tensor::FromInt64("sizes", {4}, {1, 1, 1, 2});
  for (const char *mode : {"linear", "cubic"}) {
    SCOPED_TRACE(mode);
    onnx_kernels::kernel::Resize::Attributes attrs;
    attrs.mode = mode;
    attrs.coordinate_transformation_mode = "align_corners";
    const Tensor actual = resize_kernel(x, scales, attrs);
    const Tensor from_sizes = resize_kernel.ResizeSizes(x, sizes, attrs);
    ASSERT_EQ(actual.shape, (std::vector<int64_t>{1, 1, 1, 2}));
    ASSERT_EQ(from_sizes.shape, actual.shape);
    for (int64_t i = 0; i < actual.element_count(); ++i) {
      EXPECT_FLOAT_EQ(actual.AsFloat()[i], i == 0 ? 1.0f : 4.0f);
      EXPECT_FLOAT_EQ(from_sizes.AsFloat()[i], actual.AsFloat()[i]);
    }
  }
}

TEST(RunNodes, RunNodeResizeSizesFromDispatchTable) {
  // Resize via the (X, roi="", scales="", sizes) input form.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["X"] = Tensor::FromFloat("X", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  rt.tensors()["sizes"] = Tensor::FromInt64("sizes", {4}, {1, 1, 4, 6});
  NodeProto node = MakeNode("Resize", {"X", "", "", "sizes"}, {"Y"});
  AttributeProto *coord = node.add_attribute();
  coord->set_name("coordinate_transformation_mode");
  coord->set_type(AttributeProto::AttributeType::STRING);
  coord->set_s("asymmetric");

  RunNode(node, rt);

  const Tensor &y = rt.tensors().at("Y");
  EXPECT_EQ(y.shape, (std::vector<int64_t>{1, 1, 4, 6}));
  EXPECT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));
}

TEST(RunNodes, RunNodeResizeRejectsDuplicateNormalizedAxes) {
  RuntimeContext rt(KernelContext(DefaultOpset(19)));
  rt.tensors()["X"] = Tensor::FromFloat("X", {2, 3, 4}, std::vector<float>(24, 1.0f));
  rt.tensors()["sizes"] = Tensor::FromInt64("sizes", {2}, {5, 5});
  NodeProto node = MakeNode("Resize", {"X", "", "", "sizes"}, {"Y"});
  AttributeProto *axes = node.add_attribute();
  axes->set_name("axes");
  axes->set_type(AttributeProto::AttributeType::INTS);
  axes->add_ints(1);
  axes->add_ints(-2);

  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
}

TEST(RunNodes, RunNodeResizePreservesZeroSizedDimensions) {
  RuntimeContext rt(KernelContext(DefaultOpset(19)));
  rt.tensors()["X"] = Tensor::FromFloat("X", {0, 3, 4}, {});
  rt.tensors()["sizes"] = Tensor::FromInt64("sizes", {1}, {5});
  NodeProto node = MakeNode("Resize", {"X", "", "", "sizes"}, {"Y"});
  AttributeProto *axes = node.add_attribute();
  axes->set_name("axes");
  axes->set_type(AttributeProto::AttributeType::INTS);
  axes->add_ints(2);

  RunNode(node, rt);

  const Tensor &y = rt.tensors().at("Y");
  EXPECT_EQ(y.shape, (std::vector<int64_t>{0, 3, 5}));
  EXPECT_EQ(y.element_count(), 0);
}

TEST(RunNodes, RunNodeResizeAllowsZeroOutputSize) {
  RuntimeContext rt(KernelContext(DefaultOpset(19)));
  rt.tensors()["X"] = Tensor::FromFloat("X", {2, 3, 4}, std::vector<float>(24, 1.0f));
  rt.tensors()["sizes"] = Tensor::FromInt64("sizes", {1}, {0});
  NodeProto node = MakeNode("Resize", {"X", "", "", "sizes"}, {"Y"});
  AttributeProto *axes = node.add_attribute();
  axes->set_name("axes");
  axes->set_type(AttributeProto::AttributeType::INTS);
  axes->add_ints(1);

  RunNode(node, rt);

  const Tensor &y = rt.tensors().at("Y");
  EXPECT_EQ(y.shape, (std::vector<int64_t>{2, 0, 4}));
  EXPECT_EQ(y.element_count(), 0);
}

TEST(RunNodes, RunNodeRegexFullMatchFromDispatchTable) {
  RuntimeContext rt(KernelContext(DefaultOpset(20)));
  rt.tensors()["x"] = Tensor::FromStrings("x", {3}, {"abc", "abcdef", "xyz"});
  NodeProto node = MakeNode("RegexFullMatch", {"x"}, {"y"});
  AttributeProto *pattern = node.add_attribute();
  pattern->set_name("pattern");
  pattern->set_type(AttributeProto::AttributeType::STRING);
  pattern->set_s("abc");
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.data_type, DataType::BOOL);
  EXPECT_EQ(y.shape, (std::vector<int64_t>{3}));
  const uint8_t *got = y.AsBool();
  ASSERT_NE(got, nullptr);
  EXPECT_EQ(got[0], 1u);
  EXPECT_EQ(got[1], 0u);
  EXPECT_EQ(got[2], 0u);
}

TEST(RunNodes, RunNodeGatherFromDispatchTable) {
  // Gather along ``axis=0`` selects whole rows from ``data``.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["data"] = Tensor::FromFloat("data", {3, 2}, {1, 2, 3, 4, 5, 6});
  rt.tensors()["indices"] = Tensor::FromInt64("indices", {2}, {2, 0});
  NodeProto node = MakeNode("Gather", {"data", "indices"}, {"y"});
  AttributeProto *axis = node.add_attribute();
  axis->set_name("axis");
  axis->set_type(AttributeProto::AttributeType::INT);
  axis->set_i(0);
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{2, 2}));
  const float *got = y.AsFloat();
  EXPECT_FLOAT_EQ(got[0], 5.0f);
  EXPECT_FLOAT_EQ(got[1], 6.0f);
  EXPECT_FLOAT_EQ(got[2], 1.0f);
  EXPECT_FLOAT_EQ(got[3], 2.0f);
}

TEST(RunNodes, RunNodeGatherFromDispatchTableDefaultAxis) {
  // Default ``axis`` is 0; verify the dispatch entry handles a missing attribute.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["data"] = Tensor::FromFloat("data", {3}, {10, 20, 30});
  rt.tensors()["indices"] = Tensor::FromInt64("indices", {2}, {1, 2});
  NodeProto node = MakeNode("Gather", {"data", "indices"}, {"y"});
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{2}));
  const float *got = y.AsFloat();
  EXPECT_FLOAT_EQ(got[0], 20.0f);
  EXPECT_FLOAT_EQ(got[1], 30.0f);
}

TEST(RunNodes, RunNodeGatherNDFromDispatchTable) {
  // GatherND with ``batch_dims=0`` picks scalars from a 2-D ``data`` tensor.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["data"] = Tensor::FromFloat("data", {2, 2}, {1, 2, 3, 4});
  rt.tensors()["indices"] = Tensor::FromInt64("indices", {2, 2}, {0, 0, 1, 1});
  NodeProto node = MakeNode("GatherND", {"data", "indices"}, {"y"});
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{2}));
  const float *got = y.AsFloat();
  EXPECT_FLOAT_EQ(got[0], 1.0f);
  EXPECT_FLOAT_EQ(got[1], 4.0f);
}

TEST(RunNodes, RunNodeGatherNDWithBatchDimsFromDispatchTable) {
  // GatherND with ``batch_dims=1`` independently indexes each batch row.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["data"] =
      Tensor::FromFloat("data", {2, 3, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  rt.tensors()["indices"] = Tensor::FromInt64("indices", {2, 1}, {1, 0});
  NodeProto node = MakeNode("GatherND", {"data", "indices"}, {"y"});
  AttributeProto *attr = node.add_attribute();
  attr->set_name("batch_dims");
  attr->set_type(AttributeProto::AttributeType::INT);
  attr->set_i(1);
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{2, 2}));
  const float *got = y.AsFloat();
  EXPECT_FLOAT_EQ(got[0], 3.0f);
  EXPECT_FLOAT_EQ(got[1], 4.0f);
  EXPECT_FLOAT_EQ(got[2], 7.0f);
  EXPECT_FLOAT_EQ(got[3], 8.0f);
}

TEST(RunNodes, RunNodeSqueezeAxesAsInput) {
  // Opset 13+: ``axes`` is provided as the optional second INT64 input.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {1, 3, 1, 2}, {1, 2, 3, 4, 5, 6});
  rt.tensors()["axes"] = Tensor::FromInt64("axes", {2}, {0, 2});
  NodeProto node = MakeNode("Squeeze", {"x", "axes"}, {"y"});
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(y.element_count(), 6);
}

TEST(RunNodes, RunNodeSqueezeAxesAsAttribute) {
  // Opset <13: ``axes`` is an INTS attribute (also accepted by the trampoline
  // for backward compatibility).
  RuntimeContext rt(KernelContext(DefaultOpset(11)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {1, 3, 1, 2}, {1, 2, 3, 4, 5, 6});
  NodeProto node = MakeNode("Squeeze", {"x"}, {"y"});
  AttributeProto *attr = node.add_attribute();
  attr->set_name("axes");
  attr->set_type(AttributeProto::AttributeType::INTS);
  attr->add_ints(static_cast<int64_t>(0));
  attr->add_ints(static_cast<int64_t>(2));
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{3, 2}));
}

TEST(RunNodes, RunNodeSqueezeAxesMissingInput) {
  // Opset 13+: ``axes`` is an optional input. When the node is declared with
  // only the ``data`` input (the optional ``axes`` slot is omitted entirely),
  // the kernel squeezes every dimension equal to 1, matching the ONNX spec.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {1, 3, 1, 2}, {1, 2, 3, 4, 5, 6});
  NodeProto node = MakeNode("Squeeze", {"x"}, {"y"});
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(y.element_count(), 6);
}

TEST(RunNodes, RunNodeSqueezeAxesEmptyName) {
  // Opset 13+: a missing optional input is conventionally encoded as an empty
  // input name. The kernel must treat this the same as omitting the slot
  // entirely and squeeze all unit dimensions.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {1, 3, 1, 2}, {1, 2, 3, 4, 5, 6});
  NodeProto node = MakeNode("Squeeze", {"x", ""}, {"y"});
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(y.element_count(), 6);
}

TEST(RunNodes, RunNodeUnsqueezeAxesAsInput) {
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {3, 2}, {1, 2, 3, 4, 5, 6});
  rt.tensors()["axes"] = Tensor::FromInt64("axes", {2}, {0, 2});
  NodeProto node = MakeNode("Unsqueeze", {"x", "axes"}, {"y"});
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{1, 3, 1, 2}));
}

TEST(RunNodes, RunNodeUnsqueezeScalarAxesInput) {
  // Some upstream function bodies (e.g. ai.onnx::AffineGrid) feed the
  // Unsqueeze ``axes`` input with a 0-D INT64 scalar instead of the 1-D
  // tensor required by the schema. For compatibility with those models
  // (which the upstream reference evaluator also accepts) the trampoline
  // tolerates a rank-0 axes tensor.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {3, 2}, {1, 2, 3, 4, 5, 6});
  rt.tensors()["axes"] = Tensor::FromInt64("axes", {}, {-1});
  NodeProto node = MakeNode("Unsqueeze", {"x", "axes"}, {"y"});
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{3, 2, 1}));
}

TEST(RunNodes, RunNodeShapeNoAttributes) {
  // Default attributes: returns the full shape as an INT64 1-D tensor.
  RuntimeContext rt(KernelContext(DefaultOpset(15)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {2, 3, 4}, std::vector<float>(24, 0.0f));
  NodeProto node = MakeNode("Shape", {"x"}, {"y"});
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{3}));
  EXPECT_EQ(y.data_type, 7); // INT64
  const int64_t *got = y.AsInt64();
  EXPECT_EQ(got[0], 2);
  EXPECT_EQ(got[1], 3);
  EXPECT_EQ(got[2], 4);
}

TEST(RunNodes, RunNodeShapeUsesStartAndEndAttributes) {
  // Verify the Shape trampoline forwards the ``start`` and ``end``
  // attributes to ``kernel::Shape``: ``shape[1:-1]`` of a 4-D input.
  RuntimeContext rt(KernelContext(DefaultOpset(15)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {2, 3, 4, 5}, std::vector<float>(120, 0.0f));
  NodeProto node = MakeNode("Shape", {"x"}, {"y"});
  AttributeProto *attr_start = node.add_attribute();
  attr_start->set_name("start");
  attr_start->set_type(AttributeProto::AttributeType::INT);
  attr_start->set_i(1);
  AttributeProto *attr_end = node.add_attribute();
  attr_end->set_name("end");
  attr_end->set_type(AttributeProto::AttributeType::INT);
  attr_end->set_i(-1);
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{2}));
  EXPECT_EQ(y.data_type, 7); // INT64
  const int64_t *got = y.AsInt64();
  EXPECT_EQ(got[0], 3);
  EXPECT_EQ(got[1], 4);
}

TEST(RunNodes, RunNodeShapeEndBelowNegativeRankIsEmpty) {
  const std::array<std::optional<int64_t>, 3> starts = {std::nullopt, 1, -2};
  for (const std::optional<int64_t> start : starts) {
    RuntimeContext rt(KernelContext(DefaultOpset(15)));
    rt.tensors()["x"] = Tensor::FromFloat("x", {2, 3, 4}, std::vector<float>(24, 0.0f));
    NodeProto node = MakeNode("Shape", {"x"}, {"y"});
    if (start.has_value()) {
      AttributeProto *attr_start = node.add_attribute();
      attr_start->set_name("start");
      attr_start->set_type(AttributeProto::AttributeType::INT);
      attr_start->set_i(*start);
    }
    AttributeProto *attr_end = node.add_attribute();
    attr_end->set_name("end");
    attr_end->set_type(AttributeProto::AttributeType::INT);
    attr_end->set_i(-4);

    RunNode(node, rt);

    const Tensor &y = rt.tensors()["y"];
    EXPECT_EQ(y.shape, (std::vector<int64_t>{0}));
    EXPECT_EQ(y.data_type, 7); // INT64
  }
}

TEST(RunNodes, RunNodeEinsumUsesEquationAttribute) {
  // Verify the Einsum trampoline forwards the variadic inputs and the
  // ``equation`` STRING attribute to ``kernel::Einsum``. The equation
  // ``"ij,jk->ik"`` performs a 2x3 by 3x2 matrix product.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["a"] = Tensor::FromFloat("a", {2, 3}, {1, 2, 3, 4, 5, 6});
  rt.tensors()["b"] = Tensor::FromFloat("b", {3, 2}, {7, 8, 9, 10, 11, 12});
  NodeProto node = MakeNode("Einsum", {"a", "b"}, {"y"});
  AttributeProto *attr = node.add_attribute();
  attr->set_name("equation");
  attr->set_type(AttributeProto::AttributeType::STRING);
  attr->set_s("ij,jk->ik");
  RunNode(node, rt);
  const Tensor &y = rt.tensors()["y"];
  EXPECT_EQ(y.shape, (std::vector<int64_t>{2, 2}));
  const float *got = y.AsFloat();
  EXPECT_FLOAT_EQ(got[0], 58.0f);
  EXPECT_FLOAT_EQ(got[1], 64.0f);
  EXPECT_FLOAT_EQ(got[2], 139.0f);
  EXPECT_FLOAT_EQ(got[3], 154.0f);
}

TEST(RunNodes, RunNodeDFTOpset17UsesAxisAttribute) {
  // v17 DFT: ``axis`` / ``inverse`` / ``onesided`` are INT attributes.
  // Inputs are ``(input, dft_length?)``.
  RuntimeContext rt(KernelContext(DefaultOpset(17)));
  Tensor x = Tensor::FromFloat("x", {1, 4, 1}, {1.0f, 2.0f, 3.0f, 4.0f});
  rt.tensors()["x"] = x;

  NodeProto node = MakeNode("DFT", {"x"}, {"y"});
  AttributeProto *axis = node.add_attribute();
  axis->set_name("axis");
  axis->set_type(AttributeProto::AttributeType::INT);
  axis->set_i(1);

  RunNode(node, rt);

  onnx_kernels::kernel::DFT ref(rt.kernel_ctx());
  Tensor expected = ref(x, /*dft_length=*/nullptr, /*axis=*/1, /*onesided=*/false,
                        /*inverse=*/false);
  const Tensor &y = rt.tensors()["y"];
  ASSERT_EQ(y.shape, expected.shape);
  ASSERT_EQ(y.data.size(), expected.data.size());
  EXPECT_EQ(std::memcmp(y.data.data(), expected.data.data(), expected.data.size()), 0);
}

TEST(RunNodes, RunNodeDFTOpset20UsesAxisInput) {
  // v20 DFT: ``axis`` becomes the third (optional) input; only
  // ``inverse`` / ``onesided`` remain attributes.
  RuntimeContext rt(KernelContext(DefaultOpset(20)));
  Tensor x = Tensor::FromFloat("x", {1, 4, 1}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor axis = Tensor::FromInt64("axis", {}, {1});
  rt.tensors()["x"] = x;
  rt.tensors()["axis"] = axis;

  // ``dft_length`` is omitted by passing an empty input name.
  NodeProto node = MakeNode("DFT", {"x", "", "axis"}, {"y"});

  RunNode(node, rt);

  onnx_kernels::kernel::DFT ref(rt.kernel_ctx());
  Tensor expected = ref(x, /*dft_length=*/nullptr, /*axis=*/1, /*onesided=*/false,
                        /*inverse=*/false);
  const Tensor &y = rt.tensors()["y"];
  ASSERT_EQ(y.shape, expected.shape);
  ASSERT_EQ(y.data.size(), expected.data.size());
  EXPECT_EQ(std::memcmp(y.data.data(), expected.data.data(), expected.data.size()), 0);
}

TEST(RunNodes, RunNodeDFTOpset17InverseOnesidedAttributes) {
  // v17 DFT with ``inverse`` and ``onesided`` attributes set.
  RuntimeContext rt(KernelContext(DefaultOpset(17)));
  Tensor x = Tensor::FromFloat("x", {1, 4, 2}, {1.0f, 0.0f, 2.0f, 0.0f, 3.0f, 0.0f, 4.0f, 0.0f});
  rt.tensors()["x"] = x;

  NodeProto node = MakeNode("DFT", {"x"}, {"y"});
  AttributeProto *axis = node.add_attribute();
  axis->set_name("axis");
  axis->set_type(AttributeProto::AttributeType::INT);
  axis->set_i(1);
  AttributeProto *inverse = node.add_attribute();
  inverse->set_name("inverse");
  inverse->set_type(AttributeProto::AttributeType::INT);
  inverse->set_i(1);

  RunNode(node, rt);

  onnx_kernels::kernel::DFT ref(rt.kernel_ctx());
  Tensor expected = ref(x, /*dft_length=*/nullptr, /*axis=*/1, /*onesided=*/false,
                        /*inverse=*/true);
  const Tensor &y = rt.tensors()["y"];
  ASSERT_EQ(y.shape, expected.shape);
  ASSERT_EQ(y.data.size(), expected.data.size());
  EXPECT_EQ(std::memcmp(y.data.data(), expected.data.data(), expected.data.size()), 0);
}

TEST(RunNodes, RunNodeAdagradFromDispatchTable) {
  // Dispatches a single-tensor Adagrad node and checks the outputs
  // against ``kernel::Adagrad`` invoked directly.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["R"] = Tensor::FromFloat("R", {}, {0.1f});
  rt.tensors()["T"] = Tensor::FromInt64("T", {}, {0});
  rt.tensors()["X"] = Tensor::FromFloat("X", {2}, {1.0f, 2.0f});
  rt.tensors()["G"] = Tensor::FromFloat("G", {2}, {-0.5f, 0.25f});
  rt.tensors()["H"] = Tensor::FromFloat("H", {2}, {0.1f, 0.1f});

  NodeProto node = MakeNode("Adagrad", {"R", "T", "X", "G", "H"}, {"X_new", "H_new"},
                            "ai.onnx.preview.training");
  AttributeProto *eps = node.add_attribute();
  eps->set_name("epsilon");
  eps->set_type(AttributeProto::AttributeType::FLOAT);
  eps->set_f(1e-5f);
  AttributeProto *nc = node.add_attribute();
  nc->set_name("norm_coefficient");
  nc->set_type(AttributeProto::AttributeType::FLOAT);
  nc->set_f(0.001f);

  RunNode(node, rt);

  onnx_kernels::kernel::Adagrad ref(rt.kernel_ctx());
  std::vector<Tensor> expected = ref(rt.tensors()["R"], rt.tensors()["T"], {rt.tensors()["X"]},
                                     {rt.tensors()["G"]}, {rt.tensors()["H"]}, 1e-5f, 0.0f, 0.001f);

  const Tensor &x_new = rt.tensors()["X_new"];
  const Tensor &h_new = rt.tensors()["H_new"];
  ASSERT_EQ(x_new.shape, (std::vector<int64_t>{2}));
  ASSERT_EQ(h_new.shape, (std::vector<int64_t>{2}));
  EXPECT_FLOAT_EQ(x_new.AsFloat()[0], expected[0].AsFloat()[0]);
  EXPECT_FLOAT_EQ(x_new.AsFloat()[1], expected[0].AsFloat()[1]);
  EXPECT_FLOAT_EQ(h_new.AsFloat()[0], expected[1].AsFloat()[0]);
  EXPECT_FLOAT_EQ(h_new.AsFloat()[1], expected[1].AsFloat()[1]);
}

TEST(RunNodes, RunNodeMomentumNesterovFromDispatchTable) {
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["R"] = Tensor::FromFloat("R", {}, {0.1f});
  rt.tensors()["T"] = Tensor::FromInt64("T", {}, {0});
  rt.tensors()["X"] = Tensor::FromFloat("X", {2}, {1.2f, 2.8f});
  rt.tensors()["G"] = Tensor::FromFloat("G", {2}, {-0.94f, -2.5f});
  rt.tensors()["V"] = Tensor::FromFloat("V", {2}, {1.7f, 3.6f});

  NodeProto node = MakeNode("Momentum", {"R", "T", "X", "G", "V"}, {"X_new", "V_new"},
                            "ai.onnx.preview.training");
  AttributeProto *a = node.add_attribute();
  a->set_name("alpha");
  a->set_type(AttributeProto::AttributeType::FLOAT);
  a->set_f(0.95f);
  AttributeProto *b = node.add_attribute();
  b->set_name("beta");
  b->set_type(AttributeProto::AttributeType::FLOAT);
  b->set_f(1.0f);
  AttributeProto *nc = node.add_attribute();
  nc->set_name("norm_coefficient");
  nc->set_type(AttributeProto::AttributeType::FLOAT);
  nc->set_f(0.01f);
  AttributeProto *mode = node.add_attribute();
  mode->set_name("mode");
  mode->set_type(AttributeProto::AttributeType::STRING);
  mode->set_s("nesterov");

  RunNode(node, rt);

  onnx_kernels::kernel::Momentum ref(rt.kernel_ctx());
  std::vector<Tensor> expected =
      ref(rt.tensors()["R"], rt.tensors()["T"], {rt.tensors()["X"]}, {rt.tensors()["G"]},
          {rt.tensors()["V"]}, 0.95f, 1.0f, 0.01f, onnx_kernels::kernel::Momentum::Mode::kNesterov);

  const Tensor &x_new = rt.tensors()["X_new"];
  const Tensor &v_new = rt.tensors()["V_new"];
  EXPECT_FLOAT_EQ(x_new.AsFloat()[0], expected[0].AsFloat()[0]);
  EXPECT_FLOAT_EQ(x_new.AsFloat()[1], expected[0].AsFloat()[1]);
  EXPECT_FLOAT_EQ(v_new.AsFloat()[0], expected[1].AsFloat()[0]);
  EXPECT_FLOAT_EQ(v_new.AsFloat()[1], expected[1].AsFloat()[1]);
}

TEST(RunNodes, RunNodeAdamMultipleFromDispatchTable) {
  // Dispatches a two-tensor Adam node (N=2) and checks the 3*N=6
  // outputs against the direct kernel invocation.
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["R"] = Tensor::FromFloat("R", {}, {0.05f});
  rt.tensors()["T"] = Tensor::FromInt64("T", {}, {5});
  rt.tensors()["X1"] = Tensor::FromFloat("X1", {2}, {0.5f, -0.5f});
  rt.tensors()["X2"] = Tensor::FromFloat("X2", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  rt.tensors()["G1"] = Tensor::FromFloat("G1", {2}, {0.1f, -0.2f});
  rt.tensors()["G2"] = Tensor::FromFloat("G2", {2, 2}, {-0.5f, 0.25f, 0.75f, -1.0f});
  rt.tensors()["V1"] = Tensor::FromFloat("V1", {2}, {0.01f, 0.02f});
  rt.tensors()["V2"] = Tensor::FromFloat("V2", {2, 2}, {0.05f, 0.05f, -0.05f, 0.0f});
  rt.tensors()["H1"] = Tensor::FromFloat("H1", {2}, {0.001f, 0.002f});
  rt.tensors()["H2"] = Tensor::FromFloat("H2", {2, 2}, {0.01f, 0.02f, 0.03f, 0.04f});

  NodeProto node = MakeNode("Adam", {"R", "T", "X1", "X2", "G1", "G2", "V1", "V2", "H1", "H2"},
                            {"X1n", "X2n", "V1n", "V2n", "H1n", "H2n"}, "ai.onnx.preview.training");
  for (const auto &kv :
       std::vector<std::pair<std::string, float>>{{"alpha", 0.9f},
                                                  {"beta", 0.999f},
                                                  {"epsilon", 1e-6f},
                                                  {"norm_coefficient", 0.0f},
                                                  {"norm_coefficient_post", 0.0f}}) {
    AttributeProto *a = node.add_attribute();
    a->set_name(kv.first.c_str());
    a->set_type(AttributeProto::AttributeType::FLOAT);
    a->set_f(kv.second);
  }

  RunNode(node, rt);

  onnx_kernels::kernel::Adam ref(rt.kernel_ctx());
  std::vector<Tensor> expected =
      ref(rt.tensors()["R"], rt.tensors()["T"], {rt.tensors()["X1"], rt.tensors()["X2"]},
          {rt.tensors()["G1"], rt.tensors()["G2"]}, {rt.tensors()["V1"], rt.tensors()["V2"]},
          {rt.tensors()["H1"], rt.tensors()["H2"]}, 0.9f, 0.999f, 1e-6f, 0.0f, 0.0f);

  const std::vector<std::string> out_names = {"X1n", "X2n", "V1n", "V2n", "H1n", "H2n"};
  for (size_t i = 0; i < out_names.size(); ++i) {
    const Tensor &got = rt.tensors()[out_names[i]];
    ASSERT_EQ(got.shape, expected[i].shape);
    ASSERT_EQ(got.element_count(), expected[i].element_count());
    for (int64_t j = 0; j < got.element_count(); ++j) {
      EXPECT_FLOAT_EQ(got.AsFloat()[j], expected[i].AsFloat()[j])
          << " at out=" << out_names[i] << " idx=" << j;
    }
  }
}

TEST(RunNodes, RunNodeMomentumRejectsBadInputCount) {
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["R"] = Tensor::FromFloat("R", {}, {0.1f});
  rt.tensors()["T"] = Tensor::FromInt64("T", {}, {0});
  rt.tensors()["X"] = Tensor::FromFloat("X", {1}, {1.0f});
  rt.tensors()["G"] = Tensor::FromFloat("G", {1}, {1.0f});
  // 2 + 2 = 4 inputs, not 2 + 3*N: should throw.
  NodeProto node =
      MakeNode("Momentum", {"R", "T", "X", "G"}, {"X_new"}, "ai.onnx.preview.training");
  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
}

TEST(RunNodes, RunNodeLinearAttentionFromDispatchTable) {
  // Minimal test: B=1, T=1, q_num_heads=1, kv_num_heads=1, d_k=d_v=2.
  // query/key/value each have shape (1, 1, 2).
  RuntimeContext rt(KernelContext(DefaultOpset(27)));
  rt.tensors()["query"] = Tensor::FromFloat("query", {1, 1, 2}, {1.0f, 0.0f});
  rt.tensors()["key"] = Tensor::FromFloat("key", {1, 1, 2}, {1.0f, 0.0f});
  rt.tensors()["value"] = Tensor::FromFloat("value", {1, 1, 2}, {0.5f, 0.5f});

  NodeProto node =
      MakeNode("LinearAttention", {"query", "key", "value"}, {"output", "present_state"});
  AttributeProto *rule_attr = node.add_attribute();
  rule_attr->set_name("update_rule");
  rule_attr->set_type(AttributeProto::AttributeType::STRING);
  rule_attr->set_s("linear");
  AttributeProto *qh_attr = node.add_attribute();
  qh_attr->set_name("q_num_heads");
  qh_attr->set_type(AttributeProto::AttributeType::INT);
  qh_attr->set_i(1);
  AttributeProto *kvh_attr = node.add_attribute();
  kvh_attr->set_name("kv_num_heads");
  kvh_attr->set_type(AttributeProto::AttributeType::INT);
  kvh_attr->set_i(1);
  RunNode(node, rt);

  const Tensor &output = rt.tensors().at("output");
  EXPECT_EQ(output.shape, (std::vector<int64_t>{1, 1, 2}));
  const Tensor &present = rt.tensors().at("present_state");
  EXPECT_EQ(present.shape, (std::vector<int64_t>{1, 1, 2, 2}));
}

TEST(RunNodes, LinearAttention29PublishesTrajectoryInSlotTwo) {
  RuntimeContext rt(KernelContext(DefaultOpset(29)));
  rt.tensors()["q"] = Tensor::FromFloat("q", {1, 2, 1}, {1.0f, 1.0f});
  rt.tensors()["k"] = Tensor::FromFloat("k", {1, 2, 1}, {1.0f, 1.0f});
  rt.tensors()["v"] = Tensor::FromFloat("v", {1, 2, 2}, {1.0f, 3.0f, 2.0f, 4.0f});
  NodeProto node = MakeNode("LinearAttention", {"q", "k", "v"}, {"y", "", "states"});
  AddAttribute<std::string>(node, "update_rule", "linear");
  AddAttribute<int64_t>(node, "q_num_heads", 1);
  AddAttribute<int64_t>(node, "kv_num_heads", 1);
  AddAttribute<int64_t>(node, "v_num_heads", 2);

  RunNode(node, rt);
  ASSERT_EQ(rt.tensors().count("states"), 1u);
  EXPECT_EQ(rt.tensors().count(""), 0u);
  const Tensor &states = rt.tensors().at("states");
  EXPECT_EQ(states.shape, (std::vector<int64_t>{1, 2, 2, 1, 1}));
  ASSERT_EQ(states.element_count(), 4);
  EXPECT_EQ(std::vector<float>(states.AsFloat(), states.AsFloat() + 4),
            (std::vector<float>{1.0f, 3.0f, 3.0f, 7.0f}));
}

TEST(RunNodes, RunNodeFlexAttentionFromDispatchTable) {
  // Minimal test: B=1, q_num_heads=kv_num_heads=1, q_seq=kv_seq=2, head_size=2.
  // Q/K/V each have shape (1, 1, 2, 2).
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.tensors()["Q"] = Tensor::FromFloat("Q", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  rt.tensors()["K"] = Tensor::FromFloat("K", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  rt.tensors()["V"] = Tensor::FromFloat("V", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});

  NodeProto node = MakeNode("FlexAttention", {"Q", "K", "V"}, {"Y"}, "ai.onnx.preview");
  RunNode(node, rt);

  const Tensor &Y = rt.tensors().at("Y");
  EXPECT_EQ(Y.shape, (std::vector<int64_t>{1, 1, 2, 2}));
  EXPECT_EQ(Y.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));
}

TEST(RunNodes, RNNBidirectionalActivations) {
  RuntimeContext rt(KernelContext(DefaultOpset(14)));
  rt.tensors()["X"] = Tensor::FromFloat("X", {2, 1, 1}, {-2, 1});
  rt.tensors()["W"] = Tensor::FromFloat("W", {2, 1, 1}, {1, 1});
  rt.tensors()["R"] = Tensor::FromFloat("R", {2, 1, 1}, {1, 1});

  NodeProto node = MakeNode("RNN", {"X", "W", "R"}, {"Y", "Y_h"});
  AddAttribute(node, "direction", std::string("bidirectional"));
  AddAttribute(node, "activations", std::vector<std::string>{"Relu", "Affine"});
  AddAttribute(node, "activation_alpha", std::vector<float>{0.5f});
  AddAttribute(node, "activation_beta", std::vector<float>{1.0f});

  RunNode(node, rt);
  const Tensor &y = rt.tensors().at("Y");
  ASSERT_EQ(y.shape, (core::runtime::Shape{2, 2, 1, 1}));
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 0);
  EXPECT_FLOAT_EQ(y.AsFloat()[1], 0.75f);
  EXPECT_FLOAT_EQ(y.AsFloat()[2], 1);
  EXPECT_FLOAT_EQ(y.AsFloat()[3], 1.5f);
  const Tensor &y_h = rt.tensors().at("Y_h");
  ASSERT_EQ(y_h.shape, (core::runtime::Shape{2, 1, 1}));
  EXPECT_FLOAT_EQ(y_h.AsFloat()[0], 1);
  EXPECT_FLOAT_EQ(y_h.AsFloat()[1], 0.75f);
}

TEST(RunNodes, RNNActivationDefaultsAndValidation) {
  RuntimeContext rt(KernelContext(DefaultOpset(14)));
  rt.tensors()["X"] = Tensor::FromFloat("X", {1, 1, 1}, {1});
  rt.tensors()["W"] = Tensor::FromFloat("W", {1, 1, 1}, {1});
  rt.tensors()["R"] = Tensor::FromFloat("R", {1, 1, 1}, {0});
  NodeProto node = MakeNode("RNN", {"X", "W", "R"}, {"", "Y_h"});

  RunNode(node, rt);
  EXPECT_FLOAT_EQ(rt.tensors().at("Y_h").AsFloat()[0], std::tanh(1.0f));

  auto *activations = AddAttribute(node, "activations", std::vector<std::string>{"Tanh", "Tanh"});
  RunNode(node, rt);
  EXPECT_FLOAT_EQ(rt.tensors().at("Y_h").AsFloat()[0], std::tanh(1.0f));

  activations->strings().resize(1);
  activations->strings()[0] = "Unknown";
  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
  activations->strings()[0] = "Tanh";
  activations->add_strings("Tanh");
  activations->add_strings("Tanh");
  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
}

TEST(RunNodes, RNNActivationFunctionDefaults) {
  RuntimeContext rt(KernelContext(DefaultOpset(14)));
  rt.tensors()["X"] = Tensor::FromFloat("X", {2, 1, 1}, {-1, 1});
  rt.tensors()["W"] = Tensor::FromFloat("W", {1, 1, 1}, {1});
  rt.tensors()["R"] = Tensor::FromFloat("R", {1, 1, 1}, {0});
  NodeProto node = MakeNode("RNN", {"X", "W", "R"}, {"Y"});
  auto *activations = AddAttribute(node, "activations", std::vector<std::string>{""});
  struct Case {
    const char *name;
    float negative;
    float positive;
  };
  for (const auto &[name, negative, positive] :
       {Case{"SIGMOID", 0.26894142f, 0.73105858f}, Case{"ThresholdedRelu", 0, 1},
        Case{"ScaledTanh", -std::tanh(1.0f), std::tanh(1.0f)}, Case{"HardSigmoid", 0.3f, 0.7f},
        Case{"LeakyRelu", -0.01f, 1}, Case{"Elu", -0.63212056f, 1}, Case{"Softsign", -0.5f, 0.5f},
        Case{"Softplus", 0.31326169f, 1.31326169f}}) {
    SCOPED_TRACE(name);
    activations->strings()[0] = name;
    RunNode(node, rt);
    const Tensor &y = rt.tensors().at("Y");
    ASSERT_EQ(y.element_count(), 2);
    EXPECT_NEAR(y.AsFloat()[0], negative, 1e-6f);
    EXPECT_NEAR(y.AsFloat()[1], positive, 1e-6f);
  }
}

TEST(RunNodes, GRUCustomGateAndCandidateActivations) {
  RuntimeContext rt(KernelContext(DefaultOpset(14)));
  rt.tensors()["X"] = Tensor::FromFloat("X", {1, 1, 1}, {1});
  rt.tensors()["W"] = Tensor::FromFloat("W", {1, 3, 1}, {-1, 1, 1});
  rt.tensors()["R"] = Tensor::FromFloat("R", {1, 3, 1}, {0, 0, 2});
  rt.tensors()["H0"] = Tensor::FromFloat("H0", {1, 1, 1}, {2});
  NodeProto node = MakeNode("GRU", {"X", "W", "R", "", "", "H0"}, {"", "Y_h"});
  AddAttribute(node, "activations", std::vector<std::string>{"HardSigmoid", "Relu"});
  AddAttribute(node, "activation_alpha", std::vector<float>{0.25f});

  RunNode(node, rt);
  // z = 0.25, r = 0.75, candidate = Relu(1 + 2 * r * 2) = 4.
  EXPECT_FLOAT_EQ(rt.tensors().at("Y_h").AsFloat()[0], 3.5f);
}

TEST(RunNodes, LSTMCustomActivationsUseIndependentParameterLists) {
  RuntimeContext rt(KernelContext(DefaultOpset(14)));
  rt.tensors()["X"] = Tensor::FromFloat("X", {1, 1, 1}, {1});
  rt.tensors()["W"] = Tensor::FromFloat("W", {1, 4, 1}, {1, -1, 2, -2});
  rt.tensors()["R"] = Tensor::FromFloat("R", {1, 4, 1}, {0, 0, 0, 0});
  rt.tensors()["C0"] = Tensor::FromFloat("C0", {1, 1, 1}, {2});
  NodeProto node = MakeNode("LSTM", {"X", "W", "R", "", "", "", "C0"}, {"", "Y_h", "Y_c"});
  AddAttribute(node, "activations", std::vector<std::string>{"HardSigmoid", "LeakyRelu", "Affine"});
  AddAttribute(node, "activation_alpha", std::vector<float>{0.25f, 0.5f});
  AddAttribute(node, "activation_beta", std::vector<float>{0.5f, 0.25f});

  RunNode(node, rt);
  // i = 0.75, o = 0.25, f = 1, candidate = -1; Affine uses its default alpha of 1.
  EXPECT_FLOAT_EQ(rt.tensors().at("Y_c").AsFloat()[0], 1.25f);
  EXPECT_FLOAT_EQ(rt.tensors().at("Y_h").AsFloat()[0], 0.375f);
}

TEST(RunNodes, RunNodeGRUFromDispatchTable) {
  // Single-step (seq_length=1) GRU with X/W/R only: requests Y_h as the
  // only output via an empty Y output name, mirroring the ``gru_defaults``
  // backend test case (batch=3, input=2, hidden=5).
  RuntimeContext rt(KernelContext(DefaultOpset(14)));

  constexpr int64_t kSeqLength = 1;
  constexpr int64_t kBatch = 3;
  constexpr int64_t kInput = 2;
  constexpr int64_t kHidden = 5;
  constexpr int64_t kNumGates = 3;
  constexpr float kWeightScale = 0.1f;

  rt.tensors()["X"] = Tensor::FromFloat("X", {kSeqLength, kBatch, kInput}, {1, 2, 3, 4, 5, 6});
  std::vector<float> w_data(static_cast<size_t>(kNumGates * kHidden * kInput), kWeightScale);
  std::vector<float> r_data(static_cast<size_t>(kNumGates * kHidden * kHidden), kWeightScale);
  rt.tensors()["W"] = Tensor::FromFloat("W", {1, kNumGates * kHidden, kInput}, w_data);
  rt.tensors()["R"] = Tensor::FromFloat("R", {1, kNumGates * kHidden, kHidden}, r_data);

  NodeProto node = MakeNode("GRU", {"X", "W", "R"}, {"", "Y_h"});
  AttributeProto *hs = node.add_attribute();
  hs->set_name("hidden_size");
  hs->set_type(AttributeProto::AttributeType::INT);
  hs->set_i(kHidden);

  RunNode(node, rt);

  // Y is suppressed (empty output name) so it must not appear in the tensors map.
  EXPECT_EQ(rt.tensors().find("Y"), rt.tensors().end());

  const Tensor &y_h = rt.tensors().at("Y_h");
  EXPECT_EQ(y_h.shape, (std::vector<int64_t>{1, kBatch, kHidden}));
  EXPECT_EQ(y_h.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));

  // Compare against the kernel's direct output to validate dispatch-time
  // wiring of inputs, attributes and outputs.
  const onnx_kernels::kernel::GRU gru_kernel(rt.kernel_ctx());
  auto [y_ref, y_h_ref] =
      gru_kernel(rt.tensors().at("X"), rt.tensors().at("W"), rt.tensors().at("R"));
  (void)y_ref;
  ASSERT_EQ(y_h.element_count(), y_h_ref.element_count());
  for (int64_t i = 0; i < y_h.element_count(); ++i) {
    EXPECT_FLOAT_EQ(y_h.AsFloat()[i], y_h_ref.AsFloat()[i]);
  }
}

TEST(RunNodes, RunNodeLSTMFromDispatchTableUniformSequenceLens) {
  // ``sequence_lens`` is accepted when every entry equals ``seq_length``
  // (no-op masking); the dispatch must produce the same outputs as the
  // 3-input form above. This mirrors the ``test_cc_lstm_with_peepholes``
  // backend case (which passes a uniform ``sequence_lens``).
  RuntimeContext rt(KernelContext(DefaultOpset(14)));

  constexpr int64_t kSeqLength = 1;
  constexpr int64_t kBatch = 2;
  constexpr int64_t kInput = 4;
  constexpr int64_t kHidden = 3;
  constexpr int64_t kNumGates = 4;
  constexpr int64_t kNumPeepholes = 3;
  constexpr float kWeightScale = 0.1f;

  rt.tensors()["X"] =
      Tensor::FromFloat("X", {kSeqLength, kBatch, kInput}, {1, 2, 3, 4, 5, 6, 7, 8});
  std::vector<float> w_data(static_cast<size_t>(kNumGates * kHidden * kInput), kWeightScale);
  std::vector<float> r_data(static_cast<size_t>(kNumGates * kHidden * kHidden), kWeightScale);
  std::vector<float> b_data(static_cast<size_t>(2 * kNumGates * kHidden), 0.0f);
  std::vector<float> h0_data(static_cast<size_t>(kBatch * kHidden), 0.0f);
  std::vector<float> c0_data(static_cast<size_t>(kBatch * kHidden), 0.0f);
  std::vector<float> p_data(static_cast<size_t>(kNumPeepholes * kHidden), kWeightScale);
  rt.tensors()["W"] = Tensor::FromFloat("W", {1, kNumGates * kHidden, kInput}, w_data);
  rt.tensors()["R"] = Tensor::FromFloat("R", {1, kNumGates * kHidden, kHidden}, r_data);
  rt.tensors()["B"] = Tensor::FromFloat("B", {1, 2 * kNumGates * kHidden}, b_data);
  rt.tensors()["sequence_lens"] =
      Tensor::FromInt32("sequence_lens", {kBatch},
                        {static_cast<int32_t>(kSeqLength), static_cast<int32_t>(kSeqLength)});
  rt.tensors()["initial_h"] = Tensor::FromFloat("initial_h", {1, kBatch, kHidden}, h0_data);
  rt.tensors()["initial_c"] = Tensor::FromFloat("initial_c", {1, kBatch, kHidden}, c0_data);
  rt.tensors()["P"] = Tensor::FromFloat("P", {1, kNumPeepholes * kHidden}, p_data);

  NodeProto node = MakeNode(
      "LSTM", {"X", "W", "R", "B", "sequence_lens", "initial_h", "initial_c", "P"}, {"", "Y_h"});
  AttributeProto *hs = node.add_attribute();
  hs->set_name("hidden_size");
  hs->set_type(AttributeProto::AttributeType::INT);
  hs->set_i(kHidden);

  RunNode(node, rt);

  const Tensor &y_h = rt.tensors().at("Y_h");
  EXPECT_EQ(y_h.shape, (std::vector<int64_t>{1, kBatch, kHidden}));
  EXPECT_EQ(y_h.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));

  // Non-uniform ``sequence_lens`` is still rejected.
  rt.tensors()["sequence_lens"] =
      Tensor::FromInt32("sequence_lens", {kBatch}, {static_cast<int32_t>(kSeqLength), 0});
  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
}

TEST(RunNodes, RunNodeLSTMFromDispatchTable) {
  // Single-step (seq_length=1) LSTM with X/W/R only: requests Y_h as the
  // only output via an empty Y output name, mirroring the ``lstm_defaults``
  // backend test case (batch=3, input=2, hidden=3).
  RuntimeContext rt(KernelContext(DefaultOpset(14)));

  constexpr int64_t kSeqLength = 1;
  constexpr int64_t kBatch = 3;
  constexpr int64_t kInput = 2;
  constexpr int64_t kHidden = 3;
  constexpr int64_t kNumGates = 4;
  constexpr float kWeightScale = 0.1f;

  rt.tensors()["X"] = Tensor::FromFloat("X", {kSeqLength, kBatch, kInput}, {1, 2, 3, 4, 5, 6});
  std::vector<float> w_data(static_cast<size_t>(kNumGates * kHidden * kInput), kWeightScale);
  std::vector<float> r_data(static_cast<size_t>(kNumGates * kHidden * kHidden), kWeightScale);
  rt.tensors()["W"] = Tensor::FromFloat("W", {1, kNumGates * kHidden, kInput}, w_data);
  rt.tensors()["R"] = Tensor::FromFloat("R", {1, kNumGates * kHidden, kHidden}, r_data);

  NodeProto node = MakeNode("LSTM", {"X", "W", "R"}, {"", "Y_h"});
  AttributeProto *hs = node.add_attribute();
  hs->set_name("hidden_size");
  hs->set_type(AttributeProto::AttributeType::INT);
  hs->set_i(kHidden);

  RunNode(node, rt);

  // Y is suppressed (empty output name) so it must not appear in the tensors map.
  EXPECT_EQ(rt.tensors().find("Y"), rt.tensors().end());

  const Tensor &y_h = rt.tensors().at("Y_h");
  EXPECT_EQ(y_h.shape, (std::vector<int64_t>{1, kBatch, kHidden}));
  EXPECT_EQ(y_h.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));

  // Compare against the kernel's direct output to validate dispatch-time
  // wiring of inputs, attributes and outputs.
  const onnx_kernels::kernel::LSTM lstm_kernel(rt.kernel_ctx());
  auto [y_ref, y_h_ref, y_c_ref] =
      lstm_kernel(rt.tensors().at("X"), rt.tensors().at("W"), rt.tensors().at("R"));
  (void)y_ref;
  (void)y_c_ref;
  ASSERT_EQ(y_h.element_count(), y_h_ref.element_count());
  for (int64_t i = 0; i < y_h.element_count(); ++i) {
    EXPECT_FLOAT_EQ(y_h.AsFloat()[i], y_h_ref.AsFloat()[i]);
  }
}

TEST(RunNodes, RunNodeSequenceConstructAndQueriesFromDispatchTable) {
  // Build a sequence of three tensors with SequenceConstruct, then
  // dispatch SequenceLength, SequenceAt and ConcatFromSequence and
  // check that the sequence-typed edge flows through the runtime
  // context's sequence map.
  RuntimeContext rt(KernelContext(DefaultOpset(11)));
  rt.tensors()["a"] = Tensor::FromFloat("a", {2}, {1.0f, 2.0f});
  rt.tensors()["b"] = Tensor::FromFloat("b", {2}, {3.0f, 4.0f});
  rt.tensors()["c"] = Tensor::FromFloat("c", {2}, {5.0f, 6.0f});
  rt.tensors()["pos1"] = Tensor::FromInt64("pos1", {}, {1});

  RunNode(MakeNode("SequenceConstruct", {"a", "b", "c"}, {"seq"}), rt);
  ASSERT_TRUE(rt.HasSequence("seq"));
  EXPECT_EQ(rt.GetSequence("seq").size(), 3u);
  EXPECT_EQ(rt.GetSequence("seq").elem_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));

  RunNode(MakeNode("SequenceLength", {"seq"}, {"n"}), rt);
  const Tensor &n = rt.tensors().at("n");
  EXPECT_EQ(n.data_type, static_cast<int32_t>(core::runtime::DataType::INT64));
  ASSERT_EQ(n.element_count(), 1);
  EXPECT_EQ(n.AsInt64()[0], 3);

  RunNode(MakeNode("SequenceAt", {"seq", "pos1"}, {"middle"}), rt);
  const Tensor &middle = rt.tensors().at("middle");
  EXPECT_EQ(middle.shape, std::vector<int64_t>({2}));
  EXPECT_FLOAT_EQ(middle.AsFloat()[0], 3.0f);
  EXPECT_FLOAT_EQ(middle.AsFloat()[1], 4.0f);

  NodeProto concat = MakeNode("ConcatFromSequence", {"seq"}, {"flat"});
  AttributeProto *axis = concat.add_attribute();
  axis->set_name("axis");
  axis->set_type(AttributeProto::INT);
  axis->set_i(0);
  RunNode(concat, rt);
  const Tensor &flat = rt.tensors().at("flat");
  EXPECT_EQ(flat.shape, std::vector<int64_t>({6}));
  const float *p = flat.AsFloat();
  for (int i = 0; i < 6; ++i) {
    EXPECT_FLOAT_EQ(p[i], static_cast<float>(i + 1));
  }
}

TEST(RunNodes, RunNodeSequenceEmptyInsertEraseFromDispatchTable) {
  RuntimeContext rt(KernelContext(DefaultOpset(11)));
  rt.tensors()["a"] = Tensor::FromFloat("a", {1}, {7.0f});
  rt.tensors()["b"] = Tensor::FromFloat("b", {1}, {8.0f});

  NodeProto empty = MakeNode("SequenceEmpty", {}, {"seq0"});
  AttributeProto *dtype = empty.add_attribute();
  dtype->set_name("dtype");
  dtype->set_type(AttributeProto::INT);
  dtype->set_i(static_cast<int64_t>(core::runtime::DataType::FLOAT));
  RunNode(empty, rt);
  ASSERT_TRUE(rt.HasSequence("seq0"));
  EXPECT_TRUE(rt.GetSequence("seq0").empty());

  RunNode(MakeNode("SequenceInsert", {"seq0", "a"}, {"seq1"}), rt);
  EXPECT_EQ(rt.GetSequence("seq1").size(), 1u);
  RunNode(MakeNode("SequenceInsert", {"seq1", "b"}, {"seq2"}), rt);
  EXPECT_EQ(rt.GetSequence("seq2").size(), 2u);

  RunNode(MakeNode("SequenceErase", {"seq2"}, {"seq3"}), rt);
  EXPECT_EQ(rt.GetSequence("seq3").size(), 1u);
  EXPECT_FLOAT_EQ(rt.GetSequence("seq3").at(0).AsFloat()[0], 7.0f);
}

TEST(RunNodes, RunNodeSplitToSequenceFromDispatchTable) {
  RuntimeContext rt(KernelContext(DefaultOpset(11)));
  rt.tensors()["x"] = Tensor::FromFloat("x", {3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

  NodeProto split = MakeNode("SplitToSequence", {"x"}, {"out"});
  AttributeProto *keepdims = split.add_attribute();
  keepdims->set_name("keepdims");
  keepdims->set_type(AttributeProto::INT);
  keepdims->set_i(0);
  RunNode(split, rt);

  ASSERT_TRUE(rt.HasSequence("out"));
  const auto &seq = rt.GetSequence("out");
  EXPECT_EQ(seq.size(), 3u);
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(seq.at(i).shape, std::vector<int64_t>({2}));
    EXPECT_FLOAT_EQ(seq.at(i).AsFloat()[0], static_cast<float>(2 * i + 1));
    EXPECT_FLOAT_EQ(seq.at(i).AsFloat()[1], static_cast<float>(2 * i + 2));
  }
}

} // namespace Test
