// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_lib/checker.h"
#include "onnx_lib/defs/operator_sets.h"
#include "onnx_lib/version_converter/convert.h"
#include "onnx_manipulations/parser.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

using namespace ONNX_LIGHT_NAMESPACE;

namespace {

auto ParseModel(ModelProto &model, int opset, const std::string &graph) {
  return OnnxParser::Parse(model, "<ir_version: 8, opset_import: [\"\" : " + std::to_string(opset) +
                                      "]>\ng " + graph);
}

TEST(onnx_version_converter_downgrade, HammingWindowCoefficientsRoundTrip) {
  ModelProto model;
  const auto status =
      ParseModel(model, 28, "(int32 size) => (float[4] y) { y = HammingWindow(size) }");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  const auto upgraded = version_conversion::ConvertVersion(model, 29);
  ASSERT_EQ(upgraded.graph().node(0).attribute_size(), 2);
  EXPECT_NO_THROW(checker::check_model(upgraded));
  const auto restored = version_conversion::ConvertVersion(upgraded, 28);
  EXPECT_EQ(restored.graph().node(0).attribute_size(), 0);
  EXPECT_NO_THROW(checker::check_model(restored));

  ModelProto modern;
  const auto modern_status =
      ParseModel(modern, 29, "(int32 size) => (float[4] y) { y = HammingWindow(size) }");
  ASSERT_TRUE(modern_status.IsOK()) << modern_status.ErrorMessage();
  EXPECT_THROW(version_conversion::ConvertVersion(modern, 28), assert_error);
  auto *alpha = modern.mutable_graph()->mutable_node(0)->add_attribute();
  alpha->set_name("alpha");
  alpha->set_type(AttributeProto::FLOAT);
  alpha->set_f(static_cast<float>(25.0 / 46.0));
  EXPECT_THROW(version_conversion::ConvertVersion(modern, 28), assert_error);
}

TEST(onnx_version_converter_downgrade, HammingWindowSchemaVersions) {
  RegisterOnnxOperatorSetSchema(0, false);
  const auto *old = OpSchemaRegistry::Schema("HammingWindow", 28, ONNX_DOMAIN);
  const auto *current = OpSchemaRegistry::Schema("HammingWindow", 29, ONNX_DOMAIN);
  ASSERT_NE(old, nullptr);
  ASSERT_NE(current, nullptr);
  EXPECT_EQ(old->SinceVersion(), 17);
  EXPECT_EQ(old->attributes().count("alpha"), 0u);
  EXPECT_EQ(current->SinceVersion(), 29);
  EXPECT_FLOAT_EQ(current->attributes().at("alpha").default_value.f(), 0.54f);
  EXPECT_FLOAT_EQ(current->attributes().at("beta").default_value.f(), 0.46f);
  ASSERT_TRUE(current->HasFunction());
  ASSERT_NE(current->GetFunction(), nullptr);
}

TEST(onnx_version_converter_downgrade, ChecksWidenedTypes) {
  struct Case {
    std::string op;
    int opset;
    std::string inputs;
    std::string output;
    std::string arguments;
    std::string rejected_type;
  };
  const Case cases[] = {
      {"Add", 14, "[2, 3] x, TYPE[2, 3] z", "[2, 3]", "x, z", "uint8"},
      {"Div", 14, "[2, 3] x, TYPE[2, 3] z", "[2, 3]", "x, z", "int8"},
      {"Sub", 14, "[2, 3] x, TYPE[2, 3] z", "[2, 3]", "x, z", "uint16"},
      {"Mul", 14, "[2, 3] x, TYPE[2, 3] z", "[2, 3]", "x, z", "int16"},
      {"Relu", 14, "[2, 3] x", "[2, 3]", "x", "int32"},
      {"CumSum", 14, "[2, 3] x, int64 axis", "[2, 3]", "x, axis", "float16"},
      {"GlobalMaxPool", 22, "[1, 2, 3, 4] x", "[1, 2, 1, 1]", "x", "bfloat16"},
      {"Erf", 13, "[2, 3] x", "[2, 3]", "x", "bfloat16"},
      {"Gather", 13, "[2, 3] x, int64[1] indices", "[1, 3]", "x, indices", "bfloat16"},
      {"Add", 13, "[2, 3] x, TYPE[2, 3] z", "[2, 3]", "x, z", "bfloat16"},
      {"ReduceL2", 13, "[2, 3] x", "[1, 1]", "x", "bfloat16"},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.op + "-" + std::to_string(test.opset));
    for (const std::string &type : {std::string("float"), test.rejected_type}) {
      SCOPED_TRACE(type);
      auto inputs = test.inputs;
      if (const auto pos = inputs.find("TYPE"); pos != std::string::npos) {
        inputs.replace(pos, 4, type);
      }
      ModelProto model;
      const auto status = ParseModel(model, test.opset,
                                     "(" + type + inputs + ") => (" + type + test.output +
                                         " y) { y = " + test.op + "(" + test.arguments + ") }");
      ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
      ASSERT_NO_THROW(checker::check_model(model, true));
      if (type == "float") {
        const auto converted = version_conversion::ConvertVersion(model, test.opset - 1);
        EXPECT_EQ(converted.opset_import(0).version(), test.opset - 1);
        ASSERT_EQ(converted.graph().node_size(), 1);
        EXPECT_EQ(converted.graph().node(0).op_type(), test.op);
        EXPECT_NO_THROW(checker::check_model(converted, true));
      } else {
        EXPECT_THROW(version_conversion::ConvertVersion(model, test.opset - 1), assert_error);
      }
    }
  }
}

TEST(onnx_version_converter_downgrade, RemovesOnlyDefaultReshapeAllowzero) {
  for (const std::string attribute : {"", "<allowzero = 0>", "<allowzero = 1>"}) {
    SCOPED_TRACE(attribute);
    ModelProto model;
    const auto status = ParseModel(model, 14,
                                   "(float[2, 3] x) => (float[3, 2] y) <int64[2] s = {3, 2}> "
                                   "{ y = Reshape" +
                                       attribute + "(x, s) }");
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    if (attribute == "<allowzero = 1>") {
      EXPECT_THROW(version_conversion::ConvertVersion(model, 13), assert_error);
      continue;
    }
    for (const int target : {13, 12}) {
      const auto converted = version_conversion::ConvertVersion(model, target);
      EXPECT_EQ(converted.opset_import(0).version(), target);
      ASSERT_EQ(converted.graph().node_size(), 1);
      EXPECT_EQ(converted.graph().node(0).op_type(), "Reshape");
      EXPECT_EQ(converted.graph().node(0).attribute_size(), 0);
      EXPECT_NO_THROW(checker::check_model(converted, true));
    }
  }
}

TEST(onnx_version_converter_downgrade, PreservesNegativeLogLikelihoodLossAttributes) {
  ModelProto model;
  const auto status = ParseModel(
      model, 13,
      "(float[2, 3] x, int64[2] labels) => (float y) "
      "{ y = NegativeLogLikelihoodLoss<reduction = \"sum\", ignore_index = 1>(x, labels) }");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  const auto converted = version_conversion::ConvertVersion(model, 12);
  EXPECT_EQ(converted.opset_import(0).version(), 12);
  ASSERT_EQ(converted.graph().node_size(), 1);
  EXPECT_EQ(converted.graph().node(0).SerializeAsString(),
            model.graph().node(0).SerializeAsString());
  EXPECT_NO_THROW(checker::check_model(converted, true));
}

TEST(onnx_version_converter_downgrade, PreservesFlattenAndReshapeAroundSoftmax) {
  ModelProto model;
  const auto status = ParseModel(model, 14,
                                 "(float[2, 3] x) => (float[3, 2] y) <int64[2] s = {3, 2}> "
                                 "{ flat = Flatten<axis = 0>(x) z = Softmax<axis = 1>(flat) "
                                 "y = Reshape<allowzero = 0>(z, s) }");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  const auto converted = version_conversion::ConvertVersion(model, 12);
  ASSERT_EQ(converted.graph().node_size(), 3);
  EXPECT_EQ(converted.graph().node(0).op_type(), "Flatten");
  EXPECT_EQ(converted.graph().node(1).op_type(), "Softmax");
  EXPECT_EQ(converted.graph().node(1).input(0), converted.graph().node(0).output(0));
  EXPECT_EQ(converted.graph().node(2).op_type(), "Reshape");
  EXPECT_EQ(converted.graph().node(2).input(0), converted.graph().node(1).output(0));
  EXPECT_NO_THROW(checker::check_model(converted, true));
}

TEST(onnx_version_converter_downgrade, ValidatesAxisBeforeNarrowing) {
  struct Case {
    std::string op;
    int from;
    int to;
  };
  const Case cases[] = {{"Scatter", 10, 11}, {"Softmax", 12, 13}, {"LogSoftmax", 12, 13},
                        {"Hardmax", 12, 13}, {"Softmax", 13, 12}, {"LogSoftmax", 13, 12}};
  constexpr int64_t wrap = int64_t{1} << 32;
  for (const auto &test : cases) {
    SCOPED_TRACE(test.op + "-" + std::to_string(test.from));
    const bool scatter = test.op == "Scatter";
    for (const bool known_rank : {true, false}) {
      SCOPED_TRACE(known_rank);
      ModelProto model;
      const auto status = ParseModel(
          model, test.from,
          std::string(known_rank ? "(float[2, 3] x" : "(float[M, N] input") +
              (scatter ? ", int64[1, 2] i, float[1, 2] u" : "") + ") => (float[2, 3] y) { " +
              (known_rank ? "" : "x = Squeeze(input) ") + "y = " + test.op +
              (scatter ? "<axis = 1>(x, i, u) }" : "<axis = 1>(x) }"));
      ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
      auto *axis = model.mutable_graph()->mutable_node(known_rank ? 0 : 1)->mutable_attribute(0);
      for (const auto value : {1 - wrap, 1 + wrap, std::numeric_limits<int64_t>::min()}) {
        SCOPED_TRACE(value);
        axis->set_i(value);
        EXPECT_THROW(version_conversion::ConvertVersion(model, test.to), assert_error);
      }
      if (known_rank) {
        for (const int value : {-3, 2}) {
          axis->set_i(value);
          EXPECT_THROW(version_conversion::ConvertVersion(model, test.to), assert_error);
        }
      }
      axis->set_i(known_rank ? -1 : 1);
      const auto converted = version_conversion::ConvertVersion(model, test.to);
      EXPECT_EQ(converted.opset_import(0).version(), test.to);
      if (known_rank) {
        ASSERT_EQ(converted.graph().node_size(), 1);
        const auto &node = converted.graph().node(0);
        EXPECT_EQ(node.op_type(), scatter ? "ScatterElements" : test.op);
        ASSERT_EQ(node.attribute_size(), 1);
        EXPECT_EQ(node.attribute(0).i(), test.to == 12 ? 1 : -1);
      } else {
        const auto &graph = converted.graph();
        const bool flattened = test.to == 13;
        ASSERT_EQ(graph.node_size(), flattened ? 5 : 2);
        const auto &node = graph.node(flattened ? 3 : 1);
        EXPECT_EQ(node.op_type(), scatter ? "ScatterElements" : test.op);
        ASSERT_EQ(node.attribute_size(), 1);
        EXPECT_EQ(node.attribute(0).i(), flattened ? -1 : 1);
        if (flattened) {
          EXPECT_EQ(graph.node(2).op_type(), "Flatten");
          ASSERT_EQ(graph.node(2).attribute_size(), 1);
          EXPECT_EQ(graph.node(2).attribute(0).i(), 1);
        }
      }
    }
  }
}

TEST(onnx_version_converter_downgrade, RejectsMismatchedTypedAttributes) {
  ModelProto model;
  const auto status = ParseModel(model, 8,
                                 "(float[1, 1, 2, 2] x) => (float[1, 1, 4, 4] y) "
                                 "{ y = Upsample<scales = [1.0, 1.0, 2.0, 2.0]>(x) }");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  const auto converted = version_conversion::ConvertVersion(model, 9);
  ASSERT_EQ(converted.graph().node_size(), 2);
  EXPECT_EQ(converted.graph().node(0).op_type(), "Constant");
  EXPECT_EQ(converted.graph().node(1).op_type(), "Upsample");
  auto *scales = model.mutable_graph()->mutable_node(0)->mutable_attribute(0);
  scales->clear_floats();
  scales->set_type(AttributeProto::INTS);
  for (const int64_t value : {1, 1, 2, 2}) {
    scales->add_ints(value);
  }
  try {
    (void)version_conversion::ConvertVersion(model, 9);
    FAIL() << "Expected conversion to reject integer Upsample scales";
  } catch (const assert_error &error) {
    EXPECT_NE(std::string(error.what()).find("'scales' expected kind fs but found is"),
              std::string::npos)
        << error.what();
  }

  Graph graph;
  auto *node = graph.create(kNeg, 1);
  node->i_(kaxis, 1);
  EXPECT_EQ(node->i(kaxis), 1);
  EXPECT_THROW((void)node->s(kaxis), assert_error);
}

} // namespace
