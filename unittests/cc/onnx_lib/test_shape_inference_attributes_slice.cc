// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx.h"
#include "onnx_lib/defs/function.h"
#include "onnx_lib/shape_inference/implementation.h"
#include "onnx_op/operator_sets.h"
#include "onnx_proto/onnx_helper.h"
#include <gtest/gtest.h>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;

namespace {

constexpr int64_t kHighBit = int64_t{1} << 32;

ModelProto MakeModel(int version) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  model.add_opset_import()->set_version(version);
  model.mutable_graph()->set_name("attribute_and_slice_regression");
  return model;
}

void AddInput(GraphProto &graph, const char *name, TensorProto::DataType dtype,
              std::initializer_list<int64_t> dims = {}) {
  auto *input = graph.add_input();
  input->set_name(name);
  auto *type = input->mutable_type()->mutable_tensor_type();
  type->set_elem_type(dtype);
  auto *shape = type->mutable_shape();
  for (const int64_t dim : dims) {
    shape->add_dim()->set_dim_value(dim);
  }
}

void AddInt64Vector(GraphProto &graph, const char *name, std::initializer_list<int64_t> values) {
  auto *tensor = graph.add_initializer();
  tensor->set_name(name);
  tensor->set_data_type(TensorProto::INT64);
  tensor->add_dims(static_cast<int64_t>(values.size()));
  for (const int64_t value : values) {
    tensor->add_int64_data(value);
  }
}

NodeProto &AddNode(GraphProto &graph, const char *op, std::initializer_list<const char *> inputs,
                   std::initializer_list<const char *> outputs) {
  auto *node = graph.add_node();
  node->set_op_type(op);
  for (const char *name : inputs) {
    node->add_input(name);
  }
  for (const char *name : outputs) {
    node->add_output(name);
  }
  return *node;
}

void Infer(ModelProto &model, bool data_prop = false) {
  RegisterAllOnnxOperatorSchemas();
  shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                               ShapeInferenceOptions(false, 1, data_prop));
}

void ExpectShape(const ValueInfoProto &value, const std::vector<int64_t> &expected) {
  const auto &type = value.type().tensor_type();
  ASSERT_TRUE(type.has_shape());
  ASSERT_EQ(type.shape().dim_size(), static_cast<int>(expected.size()));
  for (int i = 0; i < type.shape().dim_size(); ++i) {
    ASSERT_TRUE(type.shape().dim(i).has_dim_value());
    EXPECT_EQ(type.shape().dim(i).dim_value(), expected[i]);
  }
}

TEST(ShapeInferenceAttributesSlice, GemmTransposeUsesFullWidth) {
  for (const int version : {6, 7, 9, 11, 13}) {
    SCOPED_TRACE(version);
    auto model = MakeModel(version);
    auto &graph = *model.mutable_graph();
    AddInput(graph, "a", TensorProto::FLOAT, {2, 3});
    AddInput(graph, "b", TensorProto::FLOAT, {5, 2});
    AddInput(graph, "c", TensorProto::FLOAT, {3, 5});
    auto &node = AddNode(graph, "Gemm", {"a", "b", "c"}, {"y"});
    AddAttribute<int64_t>(node, "transA", kHighBit);
    AddAttribute<int64_t>(node, "transB", -kHighBit);
    graph.add_output()->set_name("y");

    ASSERT_NO_THROW(Infer(model));
    ExpectShape(graph.output(0), {3, 5});
  }
}

TEST(ShapeInferenceAttributesSlice, GemmBroadcastUsesFullWidth) {
  auto model = MakeModel(6);
  auto &graph = *model.mutable_graph();
  AddInput(graph, "a", TensorProto::FLOAT);
  graph.mutable_input(0)->mutable_type()->mutable_tensor_type()->clear_shape();
  AddInput(graph, "b", TensorProto::FLOAT, {2, 3});
  AddInput(graph, "c", TensorProto::FLOAT, {3});
  auto &node = AddNode(graph, "Gemm", {"a", "b", "c"}, {"y"});
  graph.add_output()->set_name("y");

  auto nonbroadcast = model;
  ASSERT_NO_THROW(Infer(nonbroadcast));
  ExpectShape(nonbroadcast.graph().output(0), {3});

  AddAttribute<int64_t>(node, "broadcast", kHighBit);
  ASSERT_NO_THROW(Infer(model));
  const auto &type = graph.output(0).type().tensor_type();
  EXPECT_EQ(type.elem_type(), TensorProto::FLOAT);
  EXPECT_FALSE(type.has_shape());
}

TEST(ShapeInferenceAttributesSlice, ReshapeAllowZeroUsesFullWidth) {
  for (const int version : {14, 19, 21, 23, 24, 25}) {
    SCOPED_TRACE(version);
    auto model = MakeModel(version);
    auto &graph = *model.mutable_graph();
    AddInput(graph, "x", TensorProto::FLOAT, {3, 0, 4});
    AddInt64Vector(graph, "shape", {0, 4});
    auto &node = AddNode(graph, "Reshape", {"x", "shape"}, {"y"});
    AddAttribute<int64_t>(node, "allowzero", kHighBit);
    graph.add_output()->set_name("y");

    ASSERT_NO_THROW(Infer(model));
    ExpectShape(graph.output(0), {0, 4});
  }
}

TEST(ShapeInferenceAttributesSlice, BatchNormalizationTrainingModeUsesFullWidth) {
  for (const int version : {14, 15}) {
    SCOPED_TRACE(version);
    auto model = MakeModel(version);
    auto &graph = *model.mutable_graph();
    AddInput(graph, "x", TensorProto::FLOAT, {2, 3, 4});
    for (const char *name : {"scale", "bias", "mean", "var"}) {
      AddInput(graph, name, TensorProto::FLOAT, {3});
    }
    auto &node = AddNode(graph, "BatchNormalization", {"x", "scale", "bias", "mean", "var"},
                         {"y", "out_mean", "out_var"});
    AddAttribute<int64_t>(node, "training_mode", kHighBit);
    for (const char *name : {"y", "out_mean", "out_var"}) {
      graph.add_output()->set_name(name);
    }

    ASSERT_NO_THROW(Infer(model));
    ExpectShape(graph.output(0), {2, 3, 4});
    ExpectShape(graph.output(1), {3});
    ExpectShape(graph.output(2), {3});
  }
}

TEST(ShapeInferenceAttributesSlice, DataTypeAttributesRejectHighBits) {
  struct Case {
    const char *op;
    const char *attr;
    TensorProto::DataType valid_dtype;
    TensorProto::DataType input_dtype;
    std::vector<int> versions;
  };
  const Case cases[] = {
      {"Cast", "to", TensorProto::FLOAT16, TensorProto::FLOAT, {13, 28}},
      {"BitCast", "to", TensorProto::INT32, TensorProto::FLOAT, {26}},
      {"Multinomial", "dtype", TensorProto::INT32, TensorProto::FLOAT, {7, 22}},
      {"Bernoulli", "dtype", TensorProto::DOUBLE, TensorProto::FLOAT, {15, 22}},
      {"QuantizeLinear",
       "output_dtype",
       TensorProto::UINT8,
       TensorProto::FLOAT,
       {21, 23, 24, 25, 28}},
      {"DequantizeLinear",
       "output_dtype",
       TensorProto::FLOAT,
       TensorProto::UINT8,
       {23, 24, 25, 28}},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.op);
    for (const int version : test.versions) {
      SCOPED_TRACE(version);
      auto model = MakeModel(version);
      auto &graph = *model.mutable_graph();
      AddInput(graph, "x", test.input_dtype, {2, 3});
      auto &node = AddNode(graph, test.op, {"x"}, {"y"});
      const std::string op = test.op;
      if (op == "QuantizeLinear" || op == "DequantizeLinear") {
        AddInput(graph, "scale", TensorProto::FLOAT);
        node.add_input("scale");
      }
      if (op == "QuantizeLinear") {
        AddInput(graph, "zero_point", TensorProto::UINT8);
        node.add_input("zero_point");
      }
      AddAttribute<int64_t>(node, test.attr, test.valid_dtype);
      graph.add_output()->set_name("y");

      for (const int64_t offset : {kHighBit, -kHighBit}) {
        auto invalid = model;
        invalid.mutable_graph()->mutable_node(0)->mutable_attribute(0)->set_i(test.valid_dtype +
                                                                              offset);
        EXPECT_THROW(Infer(invalid), InferenceError);
      }
      if (op == "DequantizeLinear") {
        auto invalid = model;
        // The low bits are UNDEFINED, which normally selects the scale's type.
        invalid.mutable_graph()->mutable_node(0)->mutable_attribute(0)->set_i(kHighBit);
        EXPECT_THROW(Infer(invalid), InferenceError);
      }
      ASSERT_NO_THROW(Infer(model));
      EXPECT_EQ(graph.output(0).type().tensor_type().elem_type(), test.valid_dtype);
    }
  }
}

TEST(ShapeInferenceAttributesSlice, BernoulliFunctionPreservesDtype) {
  RegisterAllOnnxOperatorSchemas();
  for (const int version : {15, 22}) {
    SCOPED_TRACE(version);
    const auto *schema = OpSchemaRegistry::Schema("Bernoulli", version, "");
    ASSERT_NE(schema, nullptr);
    auto model = MakeModel(version);
    auto &graph = *model.mutable_graph();
    AddInput(graph, "x", TensorProto::FLOAT, {2, 3});
    auto &node = AddNode(graph, "Bernoulli", {"x"}, {"y"});
    const int64_t dtype = TensorProto::DOUBLE + kHighBit;
    AddAttribute<int64_t>(node, "dtype", dtype);
    FunctionBodyBuildContextImpl context(node, std::vector<TypeProto>{graph.input(0).type()});
    FunctionProto function;

    ASSERT_TRUE(schema->BuildContextDependentFunction(context, function, version));
    const auto &cast = function.node(function.node_size() - 1);
    ASSERT_EQ(cast.op_type(), "Cast");
    ASSERT_EQ(cast.attribute_size(), 1);
    EXPECT_EQ(cast.attribute(0).name(), "to");
    EXPECT_EQ(cast.attribute(0).i(), dtype);
  }
}

TEST(ShapeInferenceAttributesSlice, FlexAttentionRejectsHighPrecisionBits) {
  auto model = MakeModel(29);
  auto *opset = model.add_opset_import();
  opset->set_domain("ai.onnx.preview");
  opset->set_version(1);
  auto &graph = *model.mutable_graph();
  AddInput(graph, "q", TensorProto::FLOAT, {1, 1, 2, 4});
  AddInput(graph, "k", TensorProto::FLOAT, {1, 1, 3, 4});
  AddInput(graph, "v", TensorProto::FLOAT, {1, 1, 3, 4});
  auto &node = AddNode(graph, "FlexAttention", {"q", "k", "v"}, {"y"});
  node.set_domain("ai.onnx.preview");
  AddAttribute<int64_t>(node, "softmax_precision", TensorProto::FLOAT + kHighBit);
  graph.add_output()->set_name("y");

  auto invalid = model;
  EXPECT_THROW(Infer(invalid), InferenceError);
  node.mutable_attribute(0)->set_i(TensorProto::FLOAT);
  ASSERT_NO_THROW(Infer(model));
  ExpectShape(graph.output(0), {1, 1, 2, 4});
}

TEST(ShapeInferenceAttributesSlice, SliceDataPropagationWithExtremeSteps) {
  struct Case {
    int64_t start, end, step;
    std::vector<int64_t> expected;
  };
  const Case cases[] = {
      {0, 3, 2, {2, 4}},
      {2, -4, -1, {4, 3, 2}},
      {2, -4, -2, {4, 2}},
      {2, 0, -kHighBit + 100, {4}},
      {0, 3, kHighBit - 1, {2}},
      {0, 3, kHighBit, {2}},
      {1, 3, std::numeric_limits<int64_t>::max(), {3}},
      {2, -4, std::numeric_limits<int64_t>::min(), {4}},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.step);
    auto model = MakeModel(13);
    auto &graph = *model.mutable_graph();
    AddInput(graph, "x", TensorProto::FLOAT, {2, 3, 4});
    AddInt64Vector(graph, "starts", {test.start});
    AddInt64Vector(graph, "ends", {test.end});
    AddInt64Vector(graph, "axes", {0});
    AddInt64Vector(graph, "steps", {test.step});
    AddNode(graph, "Shape", {"x"}, {"shape"});
    AddNode(graph, "Slice", {"shape", "starts", "ends", "axes", "steps"}, {"sliced"});
    AddNode(graph, "ConstantOfShape", {"sliced"}, {"out"});
    graph.add_output()->set_name("sliced");
    graph.add_output()->set_name("out");

    ASSERT_NO_THROW(Infer(model, true));
    ExpectShape(graph.output(0), {static_cast<int64_t>(test.expected.size())});
    ExpectShape(graph.output(1), test.expected);
  }
}

} // namespace
