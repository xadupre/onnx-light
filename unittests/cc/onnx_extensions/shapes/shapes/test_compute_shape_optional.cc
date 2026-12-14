// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/shapes/shapes/optional/shape_optional.h"

#include "onnx_core/shapes/shape_inference.h"
#include "onnx_core/shapes/shapes_context.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_lib/shape_inference/implementation.h"
#include "onnx_proto/onnx.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <string>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {

namespace {

NodeProto MakeOptionalNode(bool with_input, const std::string &out = "y") {
  NodeProto node;
  node.set_op_type("Optional");
  if (with_input) {
    node.add_input("x");
  }
  node.add_output(out);
  return node;
}

// Adds a ``type`` TypeProto attribute wrapping ``Optional<Tensor<dtype, shape>>``
// (or just ``Tensor<dtype, shape>`` when ``wrap_in_optional`` is false).
AttributeProto *AddTypeAttr(NodeProto &node, TensorProto::DataType dtype,
                            const std::vector<int64_t> &shape, bool wrap_in_optional = true) {
  AttributeProto *attr = node.add_attribute();
  attr->set_name("type");
  attr->set_type(AttributeProto::AttributeType::TYPE_PROTO);
  TypeProto *tp = attr->add_tp();
  TypeProto::Tensor *tt = nullptr;
  if (wrap_in_optional) {
    TypeProto::Optional *opt = tp->add_optional_type();
    TypeProto *elem = opt->add_elem_type();
    tt = elem->add_tensor_type();
  } else {
    tt = tp->add_tensor_type();
  }
  tt->set_elem_type(static_cast<int>(dtype));
  TensorShapeProto *sp = tt->add_shape();
  for (int64_t d : shape) {
    sp->add_dim()->set_dim_value(d);
  }
  return attr;
}

} // namespace

TEST(OnnxOptimShapeOptional, WithInputCopiesDtypeAndShape) {
  NodeProto node = MakeOptionalNode(/*with_input=*/true);
  core::shapes::ShapesContext ctx;
  core::symbolic::SymShape shape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)};
  ctx.Set("x", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat, shape));

  ctx.ComputeShapeNode(node);

  ASSERT_TRUE(ctx.Has("y"));
  EXPECT_EQ(ctx.Get("y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("y").Shape(), shape);
}

TEST(OnnxOptimShapeOptional, WithInputPreservesSymbolicDims) {
  NodeProto node = MakeOptionalNode(/*with_input=*/true);
  core::shapes::ShapesContext ctx;
  core::symbolic::SymShape shape{core::symbolic::SymDim(std::string("N")),
                                 core::symbolic::SymDim(4)};
  ctx.Set("x", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64, shape));

  ctx.ComputeShapeNode(node);

  ASSERT_TRUE(ctx.Has("y"));
  EXPECT_EQ(ctx.Get("y").Dtype(), core::symbolic::TensorType::kInt64);
  EXPECT_EQ(ctx.Get("y").Shape(), shape);
}

TEST(OnnxOptimShapeOptional, NoInputWithOptionalOfTensorTypeAttribute) {
  NodeProto node = MakeOptionalNode(/*with_input=*/false);
  AddTypeAttr(node, TensorProto::DataType::FLOAT, {2, 3}, /*wrap_in_optional=*/true);

  core::shapes::ShapesContext ctx;
  ctx.ComputeShapeNode(node);

  ASSERT_TRUE(ctx.Has("y"));
  EXPECT_EQ(ctx.Get("y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
}

TEST(OnnxOptimShapeOptional, NoInputWithBareTensorTypeAttribute) {
  NodeProto node = MakeOptionalNode(/*with_input=*/false);
  AddTypeAttr(node, TensorProto::DataType::INT32, {4}, /*wrap_in_optional=*/false);

  core::shapes::ShapesContext ctx;
  ctx.ComputeShapeNode(node);

  ASSERT_TRUE(ctx.Has("y"));
  EXPECT_EQ(ctx.Get("y").Dtype(), core::symbolic::TensorType::kInt32);
  EXPECT_EQ(ctx.Get("y").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(4)}));
}

TEST(OnnxOptimShapeOptional, NoInputNoTypeAttributeThrows) {
  NodeProto node = MakeOptionalNode(/*with_input=*/false);
  core::shapes::ShapesContext ctx;
  EXPECT_THROW(ctx.ComputeShapeNode(node), std::invalid_argument);
}

TEST(OnnxOptimShapeOptional, OmittedInputInfersSameTypeWithOrWithoutSlot) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  model.add_opset_import()->set_version(18);
  auto *local_opset = model.add_opset_import();
  local_opset->set_domain("local");
  local_opset->set_version(1);

  auto *graph = model.mutable_graph();
  graph->set_name("optional_omission");
  NodeProto optional = MakeOptionalNode(/*with_input=*/false, "no_slot");
  AddTypeAttr(optional, TensorProto::FLOAT, {2, 3}, /*wrap_in_optional=*/false);
  *graph->add_node() = optional;
  graph->add_output()->set_name("no_slot");

  auto *empty_slot = graph->add_node();
  *empty_slot = optional;
  empty_slot->add_input("");
  empty_slot->ref_output()[0] = "empty_slot";
  graph->add_output()->set_name("empty_slot");

  auto *function = model.add_functions();
  function->set_domain("local");
  function->set_name("MakeOptional");
  function->add_opset_import()->set_version(18);
  function->add_input("x");
  function->add_output("no_slot");
  optional.add_input("x");
  *function->add_node() = optional;

  auto *call = graph->add_node();
  call->set_domain("local");
  call->set_op_type("MakeOptional");
  call->add_input("");
  call->add_output("from_function");
  graph->add_output()->set_name("from_function");

  for (bool use_native : {false, true}) {
    SCOPED_TRACE(use_native ? "native" : "schema");
    ModelProto inferred = model;
    if (use_native) {
      core::shapes::InferShapesModel(inferred);
    } else {
      shape_inference::InferShapes(inferred, OpSchemaRegistry::Instance(),
                                   ShapeInferenceOptions(false, 1));
    }

    const auto &baseline = inferred.graph().output(0).type();
    ASSERT_TRUE(baseline.has_optional_type());
    EXPECT_EQ(inferred.graph().output(1).type().SerializeAsString(), baseline.SerializeAsString());
    EXPECT_EQ(inferred.graph().output(2).type().SerializeAsString(), baseline.SerializeAsString());
  }
}

TEST(OnnxOptimShapeOptional, OmittedFunctionInputCapturedByIfBranch) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  model.add_opset_import()->set_version(18);
  auto *local_opset = model.add_opset_import();
  local_opset->set_domain("local");
  local_opset->set_version(1);

  auto *graph = model.mutable_graph();
  auto *condition = graph->add_input();
  condition->set_name("cond");
  auto *condition_type = condition->mutable_type()->mutable_tensor_type();
  condition_type->set_elem_type(TensorProto::BOOL);
  condition_type->mutable_shape();

  auto *function = model.add_functions();
  function->set_domain("local");
  function->set_name("MakeOptionalFromIf");
  function->add_opset_import()->set_version(18);
  function->add_input("x");
  function->add_input("cond");
  function->add_output("result");
  auto *if_node = function->add_node();
  if_node->set_op_type("If");
  if_node->add_input("cond");
  if_node->add_output("result");
  auto add_branch = [&](const char *name, const char *output, bool captures_x) -> GraphProto & {
    auto *attribute = if_node->add_attribute();
    attribute->set_name(name);
    attribute->set_type(AttributeProto::GRAPH);
    auto &branch = *attribute->mutable_g();
    auto *optional = branch.add_node();
    *optional = MakeOptionalNode(captures_x, output);
    auto *type = optional->add_attribute();
    type->set_name("type");
    type->set_type(AttributeProto::TYPE_PROTO);
    type->add_tp()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
    branch.add_output()->set_name(output);
    return branch;
  };
  add_branch("then_branch", "then_result", /*captures_x=*/true);

  auto &else_branch = add_branch("else_branch", "else_result", /*captures_x=*/false);
  // This Optional needs the local x: it has no type attribute to fall back on.
  auto *initializer = else_branch.add_initializer();
  initializer->set_name("x");
  initializer->set_data_type(TensorProto::FLOAT);
  initializer->add_float_data(0.0f);
  *else_branch.add_node() = MakeOptionalNode(/*with_input=*/true, "local_optional");

  auto *call = graph->add_node();
  call->set_domain("local");
  call->set_op_type("MakeOptionalFromIf");
  call->add_input("");
  call->add_input("cond");
  call->add_output("y");
  graph->add_output()->set_name("y");

  ASSERT_NO_THROW(core::shapes::InferShapesModel(model));
  const TypeProto &inferred_type = model.graph().output(0).type();
  ASSERT_TRUE(inferred_type.has_optional_type());
  const auto &element_type = inferred_type.optional_type().elem_type();
  ASSERT_TRUE(element_type.has_tensor_type());
  EXPECT_EQ(element_type.tensor_type().elem_type(), TensorProto::FLOAT);
  EXPECT_FALSE(element_type.tensor_type().has_shape());
}

TEST(OnnxOptimShapeOptional, NamedUntypedInputDoesNotUseTypeAttribute) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  model.add_opset_import()->set_version(18);
  auto *graph = model.mutable_graph();
  graph->set_name("optional_unknown_input");
  graph->add_input()->set_name("x");
  graph->add_output()->set_name("y");
  auto *optional = graph->add_node();
  *optional = MakeOptionalNode(/*with_input=*/true);
  AddTypeAttr(*optional, TensorProto::FLOAT, {2, 3}, /*wrap_in_optional=*/false);

  ModelProto schema_model = model;
  EXPECT_THROW(shape_inference::InferShapes(schema_model, OpSchemaRegistry::Instance(),
                                            ShapeInferenceOptions(false, 1)),
               InferenceError);
  EXPECT_THROW(core::shapes::InferShapesModel(model), std::invalid_argument);
}

TEST(OnnxOptimShapeOptional, NoInputWithSequenceTypeAttribute) {
  NodeProto node = MakeOptionalNode(/*with_input=*/false);
  // type = Optional<Sequence<Tensor<FLOAT>>>.
  AttributeProto *attr = node.add_attribute();
  attr->set_name("type");
  attr->set_type(AttributeProto::AttributeType::TYPE_PROTO);
  TypeProto *tp = attr->add_tp();
  TypeProto::Optional *opt = tp->add_optional_type();
  TypeProto *elem = opt->add_elem_type();
  TypeProto::Sequence *seq = elem->add_sequence_type();
  TypeProto *inner = seq->add_elem_type();
  TypeProto::Tensor *tt = inner->add_tensor_type();
  tt->set_elem_type(static_cast<int>(TensorProto::DataType::FLOAT));

  core::shapes::ShapesContext ctx;
  ASSERT_NO_THROW(ctx.ComputeShapeNode(node));
  ASSERT_TRUE(ctx.HasSequence("y"));
  EXPECT_EQ(ctx.GetSequence("y").ElemDtype(), core::symbolic::TensorType::kFloat);
  EXPECT_FALSE(ctx.GetSequence("y").Length().IsInt());
  ModelProto model;
  model.mutable_graph()->add_output()->set_name("y");
  ctx.ApplyInferredShapesToModel(model);
  const auto &type = model.graph().output(0).type();
  ASSERT_TRUE(type.has_optional_type());
  EXPECT_TRUE(type.optional_type().elem_type().has_sequence_type());
}

TEST(OnnxOptimShapeOptional, WithSequenceInputPreservesElementShapes) {
  core::shapes::ShapesContext ctx;
  core::symbolic::SymSequence sequence(
      core::symbolic::TensorType::kFloat,
      std::vector<core::symbolic::SymShape>{{core::symbolic::SymDim(2)},
                                            {core::symbolic::SymDim(3)}});
  TypeProto sequence_type;
  sequence_type.mutable_sequence_type()->mutable_elem_type()->mutable_tensor_type()->set_elem_type(
      TensorProto::FLOAT);
  ctx.SetSequenceWithType("x", core::symbolic::SymSequence(sequence), sequence_type);

  ctx.ComputeShapeNode(MakeOptionalNode(/*with_input=*/true));

  ASSERT_TRUE(ctx.HasSequence("y"));
  EXPECT_EQ(ctx.GetSequence("y"), sequence);
  ASSERT_TRUE(ctx.HasType("y"));
  ASSERT_TRUE(ctx.GetType("y").has_optional_type());
  ASSERT_TRUE(ctx.GetType("y").optional_type().elem_type().has_sequence_type());

  NodeProto get_element;
  get_element.set_op_type("OptionalGetElement");
  get_element.add_input("y");
  get_element.add_output("z");
  ctx.ComputeShapeNode(get_element);

  ASSERT_TRUE(ctx.HasSequence("z"));
  EXPECT_EQ(ctx.GetSequence("z"), sequence);

  ModelProto model;
  model.mutable_graph()->add_output()->set_name("y");
  model.mutable_graph()->add_value_info()->set_name("z");
  ctx.ApplyInferredShapesToModel(model);
  const TypeProto &output_type = model.graph().output(0).type();
  ASSERT_TRUE(output_type.has_optional_type());
  ASSERT_TRUE(output_type.optional_type().elem_type().has_sequence_type());
  EXPECT_EQ(
      output_type.optional_type().elem_type().sequence_type().elem_type().tensor_type().elem_type(),
      TensorProto::FLOAT);
  const TypeProto &intermediate_type = model.graph().value_info(0).type();
  ASSERT_TRUE(intermediate_type.has_sequence_type());
  EXPECT_EQ(intermediate_type.sequence_type().elem_type().tensor_type().elem_type(),
            TensorProto::FLOAT);
}

TEST(OnnxOptimShapeOptional, RejectsSequenceDtypeMismatchBeforeReplacingValue) {
  core::shapes::ShapesContext ctx;
  TypeProto type;
  auto *tensor = type.mutable_optional_type()
                     ->mutable_elem_type()
                     ->mutable_sequence_type()
                     ->mutable_elem_type()
                     ->mutable_tensor_type();
  tensor->set_elem_type(TensorProto::FLOAT);
  const core::symbolic::SymSequence sequence(core::symbolic::TensorType::kFloat,
                                             core::symbolic::SymDim(2));
  ctx.SetSequenceWithType("x", core::symbolic::SymSequence(sequence), type);
  tensor->set_elem_type(TensorProto::INT64);

  EXPECT_THROW(ctx.SetSequenceWithType("x", core::symbolic::SymSequence(sequence), type),
               std::invalid_argument);

  EXPECT_EQ(ctx.GetSequence("x"), sequence);
  EXPECT_EQ(ctx.GetType("x")
                .optional_type()
                .elem_type()
                .sequence_type()
                .elem_type()
                .tensor_type()
                .elem_type(),
            TensorProto::FLOAT);
}

TEST(OnnxOptimShapeOptional, NoInputMapTypeAttributeThrows) {
  NodeProto node = MakeOptionalNode(/*with_input=*/false);
  auto *attr = node.add_attribute();
  attr->set_name("type");
  attr->set_type(AttributeProto::TYPE_PROTO);
  attr->mutable_tp()->mutable_map_type()->set_key_type(TensorProto::INT64);
  attr->mutable_tp()
      ->mutable_map_type()
      ->mutable_value_type()
      ->mutable_tensor_type()
      ->set_elem_type(TensorProto::FLOAT);
  core::shapes::ShapesContext ctx;
  EXPECT_THROW(ctx.ComputeShapeNode(node), std::invalid_argument);
}

TEST(OnnxOptimShapeOptional, GetElementPreservesUnknownRank) {
  core::shapes::ShapesContext ctx;
  TypeProto type;
  type.mutable_optional_type()->mutable_elem_type()->mutable_tensor_type()->set_elem_type(
      TensorProto::FLOAT);
  ctx.SetType("x", type);
  NodeProto node;
  node.set_op_type("OptionalGetElement");
  node.add_input("x");
  node.add_output("y");

  ASSERT_NO_THROW(ctx.ComputeShapeNode(node));

  EXPECT_FALSE(ctx.Has("y"));
  ASSERT_TRUE(ctx.HasType("y"));
  EXPECT_EQ(ctx.GetType("y").tensor_type().elem_type(), TensorProto::FLOAT);
  EXPECT_FALSE(ctx.GetType("y").tensor_type().has_shape());
}

TEST(OnnxOptimShapeOptional, RejectsBadOpType) {
  NodeProto node;
  node.set_op_type("NotOptional");
  node.add_output("y");
  core::shapes::ShapesContext ctx;
  EXPECT_THROW(onnx_shapes::shapes::optional::ComputeShapeOptional(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapeOptional, RejectsTooManyInputs) {
  NodeProto node;
  node.set_op_type("Optional");
  node.add_input("a");
  node.add_input("b");
  node.add_output("y");
  core::shapes::ShapesContext ctx;
  ctx.Set("a", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat, {}));
  ctx.Set("b", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat, {}));
  EXPECT_THROW(onnx_shapes::shapes::optional::ComputeShapeOptional(ctx, node),
               std::invalid_argument);
}

} // namespace Test
