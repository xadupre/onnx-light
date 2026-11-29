// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "onnx_lib/defs/function.h"
#include "onnx_lib/defs/operator_sets.h"
#include "onnx_lib/inliner/inliner.h"
#include "onnx_lib/shape_inference/implementation.h"
#include "onnx_lib/version_converter/convert.h"
#include "onnx_op/operator_sets_nn.h"

using namespace ONNX_LIGHT_NAMESPACE;

namespace {

void AddTensor(GraphProto &graph, const char *name, int32_t dtype,
               std::initializer_list<int64_t> shape) {
  auto *input = graph.add_input();
  input->set_name(name);
  auto *tensor = input->mutable_type()->mutable_tensor_type();
  tensor->set_elem_type(dtype);
  for (int64_t dim : shape)
    tensor->mutable_shape()->add_dim()->set_dim_value(dim);
}

void AddIntAttr(NodeProto &node, const char *name, int64_t value) {
  auto *attr = node.add_attribute();
  attr->set_name(name);
  attr->set_type(AttributeProto::INT);
  attr->set_i(value);
}

ModelProto MakeModel(int version, int64_t v_heads = 0, bool with_states = false, int64_t time = 3,
                     int64_t key_width = 4) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  model.add_opset_import()->set_version(version);
  auto &graph = *model.mutable_graph();
  graph.set_name("linear_attention");
  const int64_t state_heads = v_heads == 0 ? 2 : v_heads;
  AddTensor(graph, "Q", TensorProto::FLOAT16, {2, time, 2 * key_width});
  AddTensor(graph, "K", TensorProto::FLOAT16, {2, time, 2 * key_width});
  AddTensor(graph, "V", TensorProto::FLOAT16, {2, time, state_heads * 5});
  AddTensor(graph, "P", TensorProto::FLOAT, {2, state_heads, key_width, 5});
  auto &node = *graph.add_node();
  node.set_op_type("LinearAttention");
  for (auto *input : {"Q", "K", "V", "P"})
    node.add_input(input);
  for (auto *output : {"Y", "Present", "States"}) {
    if (!with_states && node.output_size() == 2)
      break;
    node.add_output(output);
    graph.add_output()->set_name(output);
  }
  AddIntAttr(node, "q_num_heads", 2);
  AddIntAttr(node, "kv_num_heads", 2);
  if (v_heads != 0)
    AddIntAttr(node, "v_num_heads", v_heads);
  auto *rule = node.add_attribute();
  rule->set_name("update_rule");
  rule->set_type(AttributeProto::STRING);
  rule->set_s("linear");
  return model;
}

void Infer(ModelProto &model) {
  shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                               ShapeInferenceOptions(true, 1, false));
}

void ExpectOutput(const ModelProto &model, int index, int32_t dtype,
                  const std::vector<int64_t> &expected) {
  const auto &tensor = model.graph().output(index).type().tensor_type();
  EXPECT_EQ(tensor.elem_type(), dtype);
  std::vector<int64_t> actual;
  for (const auto &dim : tensor.shape().dim()) {
    EXPECT_TRUE(dim.has_dim_value());
    actual.push_back(dim.dim_value());
  }
  EXPECT_EQ(actual, expected);
}

class LinearAttentionSchemaTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() { RegisterOnnxOperatorSetSchema(0, false); }
};

TEST_F(LinearAttentionSchemaTest, KeepsHistoryAndMatchesLightMetadata) {
  const auto light = onnx_op::nn::GetAllOnnxOpNnSchemasWithHistory("LinearAttention");
  ASSERT_EQ(light.size(), 2u);
  for (const int version : {27, 28, 29}) {
    const auto *schema = OpSchemaRegistry::Schema("LinearAttention", version, ONNX_DOMAIN);
    ASSERT_NE(schema, nullptr);
    const auto &metadata = light[version == 29 ? 0 : 1];
    EXPECT_EQ(schema->SinceVersion(), version == 29 ? 29 : 27);
    EXPECT_EQ(metadata.since_version(), schema->SinceVersion());
    EXPECT_EQ(schema->outputs().size(), version == 29 ? 3u : 2u);
    EXPECT_EQ(schema->attributes().count("v_num_heads"), version == 29 ? 1u : 0u);
    if (version == 29) {
      EXPECT_EQ(metadata.doc(), schema->doc());
      EXPECT_EQ(schema->attributes().at("v_num_heads").default_value.i(), 0);
      EXPECT_EQ(schema->outputs()[2].GetName(), "states");
      EXPECT_EQ(schema->outputs()[2].GetOption(), OpSchema::Optional);
    }
  }
}

TEST_F(LinearAttentionSchemaTest, InfersExpandedHeadsAndEmptyTrajectory) {
  for (const int64_t time : {0, 3}) {
    auto model = MakeModel(29, 6, true, time);
    ASSERT_NO_THROW(Infer(model));
    ExpectOutput(model, 0, TensorProto::FLOAT16, {2, time, 30});
    ExpectOutput(model, 1, TensorProto::FLOAT, {2, 6, 4, 5});
    ExpectOutput(model, 2, TensorProto::FLOAT, {2, time, 6, 4, 5});
  }
  auto model = MakeModel(29, 6, true);
  model.mutable_graph()->mutable_node(0)->mutable_input()->resize(3);
  ASSERT_NO_THROW(Infer(model));
  ExpectOutput(model, 2, TensorProto::FLOAT16, {2, 3, 6, 4, 5});
}

TEST_F(LinearAttentionSchemaTest, RejectsInvalidHeadsAndNewZeroWidth) {
  auto incompatible_heads = MakeModel(29, 3, true);
  EXPECT_THROW(Infer(incompatible_heads), InferenceError);
  auto legacy = MakeModel(28, 0, false, 3, 0);
  EXPECT_NO_THROW(Infer(legacy));
  auto latest = MakeModel(29, 0, false, 3, 0);
  EXPECT_THROW(Infer(latest), InferenceError);
}

TEST_F(LinearAttentionSchemaTest, BuildsGuardedFunctionWithOptionalScanSnapshot) {
  for (const bool with_states : {false, true}) {
    const auto model = MakeModel(29, 6, with_states, 0);
    const auto *schema = OpSchemaRegistry::Schema("LinearAttention", 29, ONNX_DOMAIN);
    ASSERT_NE(schema, nullptr);
    std::vector<TypeProto> types;
    for (const auto &input : model.graph().input())
      types.push_back(input.type());
    const FunctionBodyBuildContextImpl ctx(model.graph().node(0), types);
    FunctionProto function;
    ASSERT_TRUE(schema->BuildContextDependentFunction(ctx, function, 29));
    EXPECT_EQ(function.output_size(), with_states ? 3 : 2);
    int expansion_count = 0;
    const NodeProto *guard = nullptr;
    for (const auto &node : function.node()) {
      if (node.op_type() == "Expand")
        ++expansion_count;
      if (node.op_type() == "If")
        guard = &node;
    }
    EXPECT_EQ(expansion_count, 2);
    ASSERT_NE(guard, nullptr);
    EXPECT_EQ(guard->output_size(), with_states ? 3 : 2);
    const NodeProto *scan = nullptr;
    for (const auto &attr : guard->attribute())
      if (attr.name() == "else_branch")
        for (const auto &node : attr.g().node())
          if (node.op_type() == "Scan")
            scan = &node;
    ASSERT_NE(scan, nullptr);
    EXPECT_EQ(scan->output_size(), with_states ? 3 : 2);
  }
}

TEST_F(LinearAttentionSchemaTest, ExpandsFunctionWithOmittedTrailingStateOutput) {
  auto model = MakeModel(29, 6);
  NodeProto *node = model.mutable_graph()->mutable_node(0);
  node->add_output("");
  std::vector<TypeProto> types;
  for (const auto &input : model.graph().input())
    types.push_back(input.type());

  const auto *schema = OpSchemaRegistry::Schema("LinearAttention", 29, ONNX_DOMAIN);
  ASSERT_NE(schema, nullptr);
  const FunctionBodyBuildContextImpl context(*node, types);
  FunctionProto function;
  ASSERT_TRUE(schema->BuildContextDependentFunction(context, function, 29));
  ASSERT_EQ(function.output_size(), 2);

  GraphProto expanded = model.graph();
  expanded.clear_node();
  EXPECT_NO_THROW(FunctionExpandHelper(*node, function, expanded));
  EXPECT_GT(expanded.node_size(), 0);

  node->set_domain("local");
  node->clear_attribute();
  model.add_opset_import()->set_domain("local");
  model.mutable_opset_import(model.opset_import_size() - 1)->set_version(1);
  auto *local_function = model.add_functions();
  local_function->set_domain("local");
  local_function->set_name("LinearAttention");
  local_function->add_opset_import()->set_version(29);
  for (const char *name : {"query", "key", "value", "past_state"})
    local_function->add_input(name);
  local_function->add_output("output");
  local_function->add_output("present_state");
  auto *output_node = local_function->add_node();
  output_node->set_op_type("Identity");
  output_node->add_input("query");
  output_node->add_output("output");
  auto *state_node = local_function->add_node();
  state_node->set_op_type("Identity");
  state_node->add_input("past_state");
  state_node->add_output("present_state");

  const auto selected = inliner::FunctionIdSet::Create({{"local", "LinearAttention"}});
  ASSERT_NE(selected, nullptr);
  EXPECT_NO_THROW(inliner::InlineSelectedLocalFunctions(model, *selected));
  EXPECT_GT(model.graph().node_size(), 1);
  EXPECT_TRUE(std::none_of(
      model.graph().node().begin(), model.graph().node().end(), [](const NodeProto &expanded_node) {
        return expanded_node.domain() == "local" && expanded_node.op_type() == "LinearAttention";
      }));
}

TEST_F(LinearAttentionSchemaTest, ConvertsOnlyRepresentableModels) {
  auto equivalent = MakeModel(29, 2);
  equivalent.mutable_graph()->mutable_node(0)->add_output("");
  const auto downgraded = version_conversion::ConvertVersion(equivalent, 28);
  ASSERT_EQ(downgraded.graph().node_size(), 1);
  EXPECT_EQ(downgraded.graph().node(0).output_size(), 2);
  for (const auto &attr : downgraded.graph().node(0).attribute())
    EXPECT_NE(attr.name(), "v_num_heads");

  EXPECT_THROW(version_conversion::ConvertVersion(MakeModel(29, 6), 28), std::runtime_error);
  EXPECT_THROW(version_conversion::ConvertVersion(MakeModel(29, 0, true), 28), std::runtime_error);
  EXPECT_THROW(version_conversion::ConvertVersion(MakeModel(28, 0, false, 3, 0), 29),
               std::runtime_error);
  const auto upgraded = version_conversion::ConvertVersion(MakeModel(28, 0, false, 0), 29);
  EXPECT_EQ(upgraded.opset_import(0).version(), 29);
}

} // namespace
