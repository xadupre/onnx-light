// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_lib/checker.h"
#include "onnx_lib/version_converter/convert.h"
#include "onnx_lib/version_converter/errors.h"
#include "onnx_manipulations/parser.h"

#include <gtest/gtest.h>

#include <string>

using namespace ONNX_LIGHT_NAMESPACE;

namespace {

ModelProto ParseModel(int opset, const std::string &graph) {
  ModelProto model;
  std::string text = "<ir_version: 8, opset_import: [\"\" : ";
  text += std::to_string(opset);
  text += "]>\ng ";
  text += graph;
  const auto status = OnnxParser::Parse(model, text);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  checker::check_model(model, true);
  return model;
}

const AttributeProto *FindAttribute(const NodeProto &node, const std::string &name) {
  for (const auto &attribute : node.attribute()) {
    if (attribute.name() == name) {
      return &attribute;
    }
  }
  return nullptr;
}

TEST(onnx_version_converter_downgrade_adapters, GemmWithoutCGetsScalarZero) {
  const auto model =
      ParseModel(11, "(float[2, 3] a, float[3, 4] b) => (float[2, 4] y) { y = Gemm(a, b) }");
  const auto converted = version_conversion::ConvertVersion(model, 10);
  ASSERT_EQ(converted.graph().node_size(), 2);
  EXPECT_EQ(converted.graph().node(0).op_type(), "Constant");
  EXPECT_EQ(converted.graph().node(1).op_type(), "Gemm");
  EXPECT_EQ(converted.graph().node(1).input_size(), 3);
  EXPECT_NO_THROW(checker::check_model(converted, true));
}

TEST(onnx_version_converter_downgrade_adapters, NegativeAxesBecomeNonNegative) {
  const auto split = ParseModel(11, "(float[2, 4] x) => (float[2, 2] y1, float[2, 2] y2) "
                                    "{ y1, y2 = Split<axis = -1>(x) }");
  const auto converted_split = version_conversion::ConvertVersion(split, 10);
  const auto *axis = FindAttribute(converted_split.graph().node(0), "axis");
  ASSERT_NE(axis, nullptr);
  EXPECT_EQ(axis->i(), 1);

  const auto hardmax =
      ParseModel(11, "(float[2, 4] x) => (float[2, 4] y) { y = Hardmax<axis = -1>(x) }");
  const auto converted_hardmax = version_conversion::ConvertVersion(hardmax, 10);
  axis = FindAttribute(converted_hardmax.graph().node(0), "axis");
  ASSERT_NE(axis, nullptr);
  EXPECT_EQ(axis->i(), 1);
}

TEST(onnx_version_converter_downgrade_adapters, SqueezeNormalizesAndDeduplicatesAxes) {
  const auto model =
      ParseModel(11, "(float[2, 1, 3] x) => (float[2, 3] y) { y = Squeeze<axes = [-2, 1]>(x) }");
  const auto converted = version_conversion::ConvertVersion(model, 10);
  const auto *axes = FindAttribute(converted.graph().node(0), "axes");
  ASSERT_NE(axes, nullptr);
  ASSERT_EQ(axes->ints_size(), 1);
  EXPECT_EQ(axes->ints(0), 1);
}

TEST(onnx_version_converter_downgrade_adapters, TopKRemovesDefaultsAndRejectsOthers) {
  const auto model = ParseModel(11, "(float[2, 5] x, int64[1] k) => (float[2, 3] v, int64[2, 3] i) "
                                    "{ v, i = TopK<largest = 1, sorted = 1>(x, k) }");
  const auto converted = version_conversion::ConvertVersion(model, 10);
  EXPECT_EQ(converted.graph().node(0).attribute_size(), 0);

  const auto smallest =
      ParseModel(11, "(float[2, 5] x, int64[1] k) => (float[2, 3] v, int64[2, 3] i) "
                     "{ v, i = TopK<largest = 0>(x, k) }");
  EXPECT_THROW(version_conversion::ConvertVersion(smallest, 10), assert_error);
}

TEST(onnx_version_converter_downgrade_adapters, MaxPoolRemovesDefaultsAndRejectsCeilMode) {
  const auto model =
      ParseModel(10, "(float[1, 1, 4, 4] x) => (float[1, 1, 2, 2] y) "
                     "{ y = MaxPool<kernel_shape = [2, 2], strides = [2, 2], ceil_mode = 0, "
                     "dilations = [1, 1]>(x) }");
  const auto converted = version_conversion::ConvertVersion(model, 9);
  EXPECT_EQ(FindAttribute(converted.graph().node(0), "ceil_mode"), nullptr);
  EXPECT_EQ(FindAttribute(converted.graph().node(0), "dilations"), nullptr);

  const auto ceil =
      ParseModel(10, "(float[1, 1, 4, 4] x) => (float[1, 1, 2, 2] y) "
                     "{ y = MaxPool<kernel_shape = [2, 2], strides = [2, 2], ceil_mode = 1>(x) }");
  EXPECT_THROW(version_conversion::ConvertVersion(ceil, 9), assert_error);
}

TEST(onnx_version_converter_downgrade_adapters, GatherNDRemovesZeroBatchDims) {
  const auto model = ParseModel(12, "(float[2, 2] x, int64[2, 2] idx) => (float[2] y) "
                                    "{ y = GatherND<batch_dims = 0>(x, idx) }");
  const auto converted = version_conversion::ConvertVersion(model, 11);
  EXPECT_EQ(converted.graph().node(0).attribute_size(), 0);
}

TEST(onnx_version_converter_downgrade_adapters, GridSampleRenamesModes) {
  const auto model =
      ParseModel(20, "(float[1, 1, 4, 4] x, float[1, 2, 2, 2] grid) => (float[1, 1, 2, 2] y) "
                     "{ y = GridSample<mode = \"linear\">(x, grid) }");
  const auto converted = version_conversion::ConvertVersion(model, 19);
  const auto *mode = FindAttribute(converted.graph().node(0), "mode");
  ASSERT_NE(mode, nullptr);
  EXPECT_EQ(mode->s(), "bilinear");
}

TEST(onnx_version_converter_downgrade_adapters, SliceClipPadMoveConstantInputsToAttributes) {
  const auto slice = ParseModel(10, "(float[4] x) => (float[2] y) <int64[1] starts = {1}, "
                                    "int64[1] ends = {3}> { y = Slice(x, starts, ends) }");
  const auto converted_slice = version_conversion::ConvertVersion(slice, 9);
  const auto &slice_node = converted_slice.graph().node(0);
  EXPECT_EQ(slice_node.input_size(), 1);
  ASSERT_NE(FindAttribute(slice_node, "starts"), nullptr);
  EXPECT_EQ(FindAttribute(slice_node, "starts")->ints(0), 1);
  EXPECT_EQ(FindAttribute(slice_node, "ends")->ints(0), 3);

  const auto clip = ParseModel(11, "(float[4] x) => (float[4] y) <float lo = {0.0}, float hi = "
                                   "{6.0}> { y = Clip(x, lo, hi) }");
  const auto converted_clip = version_conversion::ConvertVersion(clip, 10);
  const auto &clip_node = converted_clip.graph().node(0);
  EXPECT_EQ(clip_node.input_size(), 1);
  EXPECT_FLOAT_EQ(FindAttribute(clip_node, "max")->f(), 6.0f);
  EXPECT_FLOAT_EQ(FindAttribute(clip_node, "min")->f(), 0.0f);

  const auto pad = ParseModel(11, "(float[2] x) => (float[4] y) <int64[2] pads = {1, 1}> "
                                  "{ y = Pad(x, pads) }");
  const auto converted_pad = version_conversion::ConvertVersion(pad, 10);
  const auto &pad_node = converted_pad.graph().node(0);
  EXPECT_EQ(pad_node.input_size(), 1);
  ASSERT_NE(FindAttribute(pad_node, "pads"), nullptr);
  EXPECT_EQ(FindAttribute(pad_node, "pads")->ints_size(), 2);
}

TEST(onnx_version_converter_downgrade_adapters, GatherRejectsNegativeConstantIndices) {
  const auto model = ParseModel(11, "(float[4] x) => (float[1] y) <int64[1] idx = {-1}> "
                                    "{ y = Gather(x, idx) }");
  EXPECT_THROW(version_conversion::ConvertVersion(model, 10), assert_error);
}

TEST(onnx_version_converter_downgrade_adapters, QuantizeLinearDropsAxisForScalarScale) {
  const auto model = ParseModel(13, "(float[4] x) => (int8[4] y) <float s = {0.5}, int8 zp = {0}> "
                                    "{ y = QuantizeLinear<axis = 0>(x, s, zp) }");
  const auto converted = version_conversion::ConvertVersion(model, 12);
  EXPECT_EQ(FindAttribute(converted.graph().node(0), "axis"), nullptr);
}

} // namespace
