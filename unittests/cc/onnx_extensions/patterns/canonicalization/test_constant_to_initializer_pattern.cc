// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/builder/graph_graph.h"
#include "onnx_extensions/patterns/canonicalization/constant_pattern.h"
#include "onnx_op/operator_sets.h"
#include "onnx_proto/onnx_helper.h"

#include <memory>
#include <vector>

#include <gtest/gtest.h>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {
namespace {

core::builder::GraphBuilder::SchemaLookupFn SchemaLookup() {
  return [](const std::string &op_type) {
    return onnx_op::GetAllOnnxOpSchemasWithHistory(op_type, false);
  };
}

void AddConstant(core::builder::GraphBuilder &builder, const std::string &output) {
  utils::RepeatedProtoField<AttributeProto> attributes;
  AttributeProto &attribute = attributes.add();
  attribute.set_name("value");
  attribute.set_type(AttributeProto::AttributeType::TENSOR);
  *attribute.mutable_t() = MakeInitializer<float>("", {2}, {1.0f, 2.0f});
  builder.MakeNode("Constant", {}, {output}, "", "", attributes);
}

TEST(ConstantToInitializerPattern, MatchesMaterialisableConstant) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  AddConstant(builder, "cst");
  builder.MakeNode("Identity", {"cst"}, {"y"});
  builder.MakeOutput("y");

  core::builder::GraphGraph graph(builder);
  onnx_patterns::ConstantToInitializerPattern pattern;
  const core::builder::MatchResult match = pattern.Match(graph, builder.Nodes()[0]);
  EXPECT_EQ(match.pattern, &pattern);
  ASSERT_EQ(match.nodes.size(), 1u);

  const utils::RepeatedProtoField<NodeProto> replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 1u);
  EXPECT_EQ(replacements[0].op_type().value(), "Identity");
  EXPECT_EQ(replacements[0].output()[0].value(), "cst");
}

TEST(ConstantToInitializerPattern, ProducesInitializerAndIdentity) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  AddConstant(builder, "cst");
  builder.MakeNode("Identity", {"cst"}, {"y"});
  builder.MakeOutput("y");

  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  patterns.push_back(std::make_unique<onnx_patterns::ConstantToInitializerPattern>());
  core::builder::GraphGraph graph(builder, std::move(patterns));
  graph.Optimize();

  const auto &initializers = builder.Initializers();
  ASSERT_EQ(initializers.size(), 1u);
  EXPECT_EQ(initializers[0].data_type(), TensorProto::DataType::FLOAT);
  bool has_constant = false;
  for (const auto &node : builder.Nodes()) {
    if (node.op_type().value() == "Constant") {
      has_constant = true;
    }
  }
  EXPECT_FALSE(has_constant);
}

TEST(ConstantToInitializerPattern, ConvertsAttributeConstants) {
  struct Case {
    const char *name;
    AttributeProto::AttributeType type;
    TensorProto::DataType data_type;
    std::vector<int64_t> dims;
  };
  for (const Case &c : std::vector<Case>{
           {"value_int", AttributeProto::AttributeType::INT, TensorProto::DataType::INT64, {}},
           {"value_ints", AttributeProto::AttributeType::INTS, TensorProto::DataType::INT64, {2}},
           {"value_float", AttributeProto::AttributeType::FLOAT, TensorProto::DataType::FLOAT, {}},
           {"value_floats",
            AttributeProto::AttributeType::FLOATS,
            TensorProto::DataType::FLOAT,
            {2}},
           {"value_string",
            AttributeProto::AttributeType::STRING,
            TensorProto::DataType::STRING,
            {}},
           {"value_strings",
            AttributeProto::AttributeType::STRINGS,
            TensorProto::DataType::STRING,
            {2}}}) {
    SCOPED_TRACE(c.name);
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}});
    utils::RepeatedProtoField<AttributeProto> attributes;
    AttributeProto &attribute = attributes.add();
    attribute.set_name(c.name);
    attribute.set_type(c.type);
    switch (c.type) {
    case AttributeProto::AttributeType::INT:
      attribute.set_i(1);
      break;
    case AttributeProto::AttributeType::INTS:
      attribute.add_ints(1);
      attribute.add_ints(2);
      break;
    case AttributeProto::AttributeType::FLOAT:
      attribute.set_f(1.5f);
      break;
    case AttributeProto::AttributeType::FLOATS:
      attribute.add_floats(1.5f);
      attribute.add_floats(2.5f);
      break;
    case AttributeProto::AttributeType::STRING:
      attribute.set_s("a");
      break;
    default:
      attribute.add_strings("a");
      attribute.add_strings("b");
      break;
    }
    builder.MakeNode("Constant", {}, {"cst"}, "", "", attributes);
    builder.MakeOutput("cst");

    std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
    patterns.push_back(std::make_unique<onnx_patterns::ConstantToInitializerPattern>());
    core::builder::GraphGraph graph(builder, std::move(patterns));
    graph.Optimize();

    for (const auto &node : builder.Nodes()) {
      EXPECT_NE(node.op_type().value(), "Constant");
    }
    const auto &initializers = builder.Initializers();
    ASSERT_EQ(initializers.size(), 1u);
    EXPECT_EQ(initializers[0].data_type(), c.data_type);
    ASSERT_EQ(static_cast<std::size_t>(initializers[0].dims().size()), c.dims.size());
    for (std::size_t i = 0; i < c.dims.size(); ++i) {
      EXPECT_EQ(initializers[0].dims()[i], c.dims[i]);
    }
  }
}

TEST(ConstantToInitializerPattern, RejectsNonConstantNode) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, []() {
    core::symbolic::SymShape shape;
    shape.PushBack(core::symbolic::SymDim(2));
    return shape;
  }());
  builder.MakeNode("Identity", {"x"}, {"y"});
  builder.MakeOutput("y");

  core::builder::GraphGraph graph(builder);
  onnx_patterns::ConstantToInitializerPattern pattern;
  const core::builder::MatchResult match = pattern.Match(graph, builder.Nodes()[0]);
  EXPECT_EQ(match.pattern, nullptr);
  ASSERT_TRUE(match.no_match.has_value());
  EXPECT_EQ(match.no_match->reason, "candidate is not a default-domain Constant");
}

TEST(ConstantToInitializerPattern, RejectsUnloadedExternalConstant) {
  for (const bool loaded : {false, true}) {
    SCOPED_TRACE(loaded);
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    TensorProto value;
    value.set_data_type(TensorProto::DataType::FLOAT);
    value.add_dims(2);
    value.set_data_location(TensorProto::DataLocation::EXTERNAL);
    auto *location = value.add_external_data();
    location->set_key("location");
    location->set_value("unavailable.bin");
    if (loaded) {
      const float values[] = {1.0f, 2.0f};
      value.set_raw_data(values, sizeof(values));
    }
    utils::RepeatedProtoField<AttributeProto> attributes;
    auto &attribute = attributes.add();
    attribute.set_name("value");
    attribute.set_type(AttributeProto::AttributeType::TENSOR);
    *attribute.mutable_t() = value;
    builder.MakeNode("Constant", {}, {"y"}, "", "", attributes);
    builder.MakeOutput("y");

    core::builder::GraphGraph graph(builder);
    onnx_patterns::ConstantToInitializerPattern pattern;
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[0]).pattern != nullptr, loaded);
    if (!loaded) {
      EXPECT_THROW(pattern.Apply(graph, {&builder.Nodes()[0]}), core::builder::BuilderError);
      EXPECT_EQ(builder.Initializers().size(), 0u);
      EXPECT_EQ(builder.Nodes().size(), 1u);
    }
  }
}

TEST(ConstantToInitializerPattern, RejectsConstantsWithInputs) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 24}});
  core::builder::GraphGraph graph(builder);
  NodeProto node = MakeNode("Constant", {"unexpected"}, {"cst"});
  auto &value = *node.add_attribute();
  value.set_name("value_int");
  value.set_type(AttributeProto::INT);
  value.set_i(5);
  onnx_patterns::ConstantToInitializerPattern pattern;
  EXPECT_EQ(pattern.Match(graph, node).pattern, nullptr);
  EXPECT_THROW(pattern.Apply(graph, {&node}), core::builder::BuilderError);
  EXPECT_TRUE(builder.Initializers().empty());
}

TEST(ConstantToInitializerPattern, RejectsLegacyAndDeviceConfiguredConstants) {
  for (const bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    core::builder::GraphBuilder source("g", SchemaLookup(), {{"", legacy ? 8 : 24}});
    AddConstant(source, "Y");
    source.MakeOutput("Y");
    auto model = source.ToModel(legacy ? 3 : 0);
    if (!legacy) {
      model.mutable_graph()->mutable_node(0)->add_device_configurations()->set_configuration_id(
          "sharded");
    }

    core::builder::GraphBuilder builder(model, SchemaLookup());
    core::builder::GraphGraph graph(builder);
    onnx_patterns::ConstantToInitializerPattern pattern;
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[0]).pattern, nullptr);
    EXPECT_THROW(pattern.Apply(graph, {&builder.Nodes()[0]}), core::builder::BuilderError);
  }
}

TEST(ConstantToInitializerPattern, IgnoresIdentityFunctionRegistration) {
  for (const std::string domain : {"", "ai.onnx", "onnx.ai"}) {
    SCOPED_TRACE(domain);
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}});
    AddConstant(builder, "Y");
    builder.MakeOutput("Y");
    EXPECT_NO_THROW(builder.MakeLocalFunction("Identity", domain));
    EXPECT_TRUE(builder.HasLocalFunction("Identity"));
    core::builder::GraphGraph graph(builder);
    onnx_patterns::ConstantToInitializerPattern pattern;
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[0]).pattern, &pattern);
  }
}

} // namespace
} // namespace Test
