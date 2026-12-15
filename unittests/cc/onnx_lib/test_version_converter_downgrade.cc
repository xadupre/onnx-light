// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/runtime_session.h"
#include "onnx_lib/checker.h"
#include "onnx_lib/defs/operator_sets.h"
#include "onnx_lib/version_converter/convert.h"
#include "onnx_lib/version_converter/errors.h"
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

TEST(onnx_version_converter_downgrade, NonMaxSuppressionPreservesNode) {
  ModelProto model;
  const auto status =
      ParseModel(model, 11,
                 "(float[1, 3, 4] boxes, float[1, 1, 3] scores, int64 max_output, "
                 "float iou_threshold, float score_threshold) => (int64[N, 3] selected) "
                 "{ selected = NonMaxSuppression<center_point_box = 1>"
                 "(boxes, scores, max_output, iou_threshold, score_threshold) }");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  ASSERT_NO_THROW(checker::check_model(model, true));

  const auto converted = version_conversion::ConvertVersion(model, 10);
  ASSERT_EQ(converted.opset_import_size(), 1);
  EXPECT_EQ(converted.opset_import(0).version(), 10);
  ASSERT_EQ(converted.graph().node_size(), 1);
  EXPECT_EQ(converted.graph().node(0).SerializeAsString(),
            model.graph().node(0).SerializeAsString());
  EXPECT_NO_THROW(checker::check_model(converted, true));
}

TEST(onnx_version_converter_downgrade, AveragePoolAndDepthToSpaceRemoveOnlyDefaults) {
  struct Case {
    int opset;
    std::string graph_prefix;
    std::string default_attribute;
    std::string unsupported_attribute;
  };
  const Case cases[] = {
      {10,
       "(float[1, 1, 5, 5] x) => (float[1, 1, H, W] y) "
       "{ y = AveragePool<kernel_shape = [2, 2], strides = [2, 2]",
       "ceil_mode = 0", "ceil_mode = 1"},
      {11,
       "(float[1, 8, 2, 2] x) => (float[1, 2, 4, 4] y) "
       "{ y = DepthToSpace<blocksize = 2",
       "mode = \"DCR\"", "mode = \"CRD\""},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.opset);
    ModelProto implicit_default;
    const auto status = ParseModel(implicit_default, test.opset, test.graph_prefix + ">(x) }");
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    for (const auto &attribute :
         {std::string{}, test.default_attribute, test.unsupported_attribute}) {
      SCOPED_TRACE(attribute);
      ModelProto model;
      const auto parse_status =
          ParseModel(model, test.opset,
                     test.graph_prefix + (attribute.empty() ? "" : ", " + attribute) + ">(x) }");
      ASSERT_TRUE(parse_status.IsOK()) << parse_status.ErrorMessage();
      ASSERT_NO_THROW(checker::check_model(model, true));
      if (attribute == test.unsupported_attribute) {
        EXPECT_THROW(version_conversion::ConvertVersion(model, test.opset - 1), assert_error);
        continue;
      }
      const auto converted = version_conversion::ConvertVersion(model, test.opset - 1);
      EXPECT_EQ(converted.opset_import(0).version(), test.opset - 1);
      ASSERT_EQ(converted.graph().node_size(), 1);
      EXPECT_EQ(converted.graph().node(0).SerializeAsString(),
                implicit_default.graph().node(0).SerializeAsString());
      EXPECT_NO_THROW(checker::check_model(converted, true));
    }
  }
}

TEST(onnx_version_converter, ReshapeUsesInt64InitializerAtOpset5) {
  for (const int ir : {3, 8}) {
    SCOPED_TRACE(ir);
    ModelProto model;
    const auto status = ParseModel(
        model, 4, "(float[2, 3] x) => (float[3, 2] y) { y = Reshape<shape = [3, -1]>(x) }");
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    model.set_ir_version(ir);
    ASSERT_NO_THROW(checker::check_model(model, true));
    const auto converted = version_conversion::ConvertVersion(model, 5);
    EXPECT_EQ(converted.ir_version(), ir);
    EXPECT_EQ(converted.opset_import(0).version(), 5);
    const auto &graph = converted.graph();
    ASSERT_EQ(graph.node_size(), 1);
    const auto &node = graph.node(0);
    EXPECT_EQ(node.op_type(), "Reshape");
    EXPECT_EQ(node.attribute_size(), 0);
    ASSERT_EQ(node.input_size(), 2);
    ASSERT_EQ(graph.initializer_size(), 1);
    const auto &shape = graph.initializer(0);
    EXPECT_EQ(node.input(1), shape.name());
    EXPECT_EQ(shape.data_type(), TensorProto::INT64);
    ASSERT_EQ(shape.dims_size(), 1);
    EXPECT_EQ(shape.dims(0), 2);
    ASSERT_EQ(shape.int64_data_size(), 2);
    EXPECT_EQ(shape.int64_data(0), 3);
    EXPECT_EQ(shape.int64_data(1), -1);
    ASSERT_EQ(graph.input_size(), ir == 3 ? 2 : 1);
    if (ir == 3) {
      EXPECT_EQ(graph.input(1).name(), shape.name());
      EXPECT_EQ(graph.input(1).type().tensor_type().elem_type(), TensorProto::INT64);
      EXPECT_EQ(graph.input(1).type().tensor_type().shape().dim(0).dim_value(), 2);
    }
    EXPECT_NO_THROW(checker::check_model(converted, true));
  }
}

TEST(onnx_version_converter, RejectsInvalidOutputForValidInput) {
  ModelProto model;
  const auto status =
      ParseModel(model, 19, "(float[2] x) => (int32[2] y) { y = Cast<to = 6, saturate = 0>(x) }");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  ASSERT_NO_THROW(checker::check_model(model, true));
  // The current Cast downgrade adapter does not remove the newer attribute.
  EXPECT_THROW(version_conversion::ConvertVersion(model, 18), version_conversion::ConvertError);

  // Validation remains conditional for partial models.
  model.mutable_graph()->mutable_output(0)->clear_type();
  ASSERT_THROW(checker::check_model(model, true), checker::ValidationError);
  EXPECT_NO_THROW(version_conversion::ConvertVersion(model, 18));
}

TEST(onnx_version_converter, ValidatesWithoutResolvingExternalFiles) {
  ModelProto model;
  const auto status = ParseModel(
      model, 19, "() => (int32[2] y) <float[2] x = {1, 2}> { y = Cast<to = 6, saturate = 0>(x) }");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  auto *tensor = model.mutable_graph()->mutable_initializer(0);
  tensor->clear_float_data();
  tensor->set_data_location(TensorProto::EXTERNAL);
  auto *location = tensor->add_external_data();
  location->set_key("location");
  location->set_value("weights.bin");
  ASSERT_THROW(checker::check_model(model, true), checker::ValidationError);
  ASSERT_NO_THROW(checker::check_model(model, true, false, false, false, false));
  EXPECT_THROW(version_conversion::ConvertVersion(model, 18), version_conversion::ConvertError);

  location->set_value("../weights.bin");
  EXPECT_THROW(checker::check_model(model, true, false, false, false, false),
               checker::ValidationError);
}

TEST(onnx_version_converter, RuntimeAndConverterRespectStandardDomainOpsetLimit) {
  const int maximum =
      OpSchemaRegistry::DomainToVersionRange::Instance().Map().at(ONNX_DOMAIN).second;
  ModelProto model;
  const auto status = ParseModel(model, maximum, "() => () {}");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_NO_THROW(core::runtime::RuntimeSession{model});
  EXPECT_NO_THROW(version_conversion::ConvertVersion(model, maximum));
  EXPECT_THROW(version_conversion::ConvertVersion(model, maximum + 1), assert_error);
  model.mutable_opset_import(0)->set_version(maximum + 1);
  EXPECT_THROW(core::runtime::RuntimeSession{model}, std::invalid_argument);
  EXPECT_THROW(version_conversion::ConvertVersion(model, maximum), assert_error);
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
