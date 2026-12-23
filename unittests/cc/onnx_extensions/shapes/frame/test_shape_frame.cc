// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_extensions/shapes/shapes/frame/shape_frame.h"
#include "onnx_proto/onnx_helper.h"
#include <gtest/gtest.h>
#include <string>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using namespace ONNX_LIGHT_NAMESPACE::core::symbolic;
using ONNX_LIGHT_NAMESPACE::core::shapes::ShapesContext;
using ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::frame::ComputeShapeFrame;

namespace {

void AddBlock(ViewTypeProto &view, const std::vector<std::string> &names, int32_t dtype) {
  ViewBlockProto &block = *view.add_blocks();
  for (const auto &name : names)
    block.add_column_names(name);
  block.ref_type().ref_tensor_type().set_elem_type(dtype);
}

TypeProto ViewType(bool known_rows = true) {
  TypeProto type;
  ViewTypeProto &view = type.ref_view_type();
  if (known_rows)
    view.ref_num_rows().set_dim_value(3);
  else
    view.ref_num_rows().set_dim_param("N");
  AddBlock(view, {"a", "b"}, TensorProto::FLOAT);
  AddBlock(view, {"c"}, TensorProto::INT64);
  AddBlock(view, {"d"}, TensorProto::STRING);
  return type;
}

NodeProto Node(const std::string &op, const std::vector<std::string> &inputs, int64_t axis = -1) {
  NodeProto node;
  node.set_domain("frame.onnx");
  node.set_op_type(op);
  for (const auto &input : inputs)
    node.add_input(input);
  node.add_output("W");
  if (axis >= 0)
    AddAttribute<int64_t>(node, "axis", axis);
  return node;
}

void SetConstant(ShapesContext &ctx, const std::string &name, const std::vector<int64_t> &values,
                 bool scalar = false) {
  std::vector<SymDim> dims;
  for (const int64_t value : values)
    dims.emplace_back(value);
  SymTensor tensor(nullptr, TensorType::kInt64,
                   scalar ? SymShape() : SymShape({SymDim(static_cast<int64_t>(values.size()))}));
  tensor.SetValueAsShape(SymShape(dims));
  ctx.Set(name, std::move(tensor));
}

std::vector<std::string> Names(const ViewTypeProto &view) {
  std::vector<std::string> names;
  for (const auto &block : view.blocks())
    for (const auto &name : block.column_names())
      names.emplace_back(name);
  return names;
}

std::vector<std::string> Order(const ViewTypeProto &view) {
  std::vector<std::string> names;
  for (const auto &name : view.column_order())
    names.emplace_back(name);
  return names;
}

} // namespace

TEST(FrameShape, ShapeHoldsRowsColumnsBlocks) {
  ShapesContext ctx;
  ctx.SetType("V", ViewType(false));
  NodeProto node = Node("FrameShape", {"V"});
  ComputeShapeFrame(ctx, node);
  const SymTensor &out = ctx.Get("W");
  EXPECT_EQ(out.Dtype(), TensorType::kInt64);
  ASSERT_TRUE(out.HasValueAsShape());
  EXPECT_EQ(out.ValueAsShape(), SymShape({SymDim(std::string("N")), SymDim(4), SymDim(3)}));

  TypeProto unknown;
  unknown.ref_view_type();
  ctx.SetType("U", unknown);
  ComputeShapeFrame(ctx, Node("FrameShape", {"U"}));
  EXPECT_FALSE(ctx.Get("W").ValueAsShape()[1].IsInt());
  ctx.Set("T", SymTensor(nullptr, TensorType::kFloat, SymShape({SymDim(3)})));
  EXPECT_THROW(ComputeShapeFrame(ctx, Node("FrameShape", {"T"})), std::invalid_argument);
}

TEST(FrameShape, ConcatColumnsAddsTensorBlocks) {
  ShapesContext ctx;
  ctx.SetType("V", ViewType());
  ctx.Set("T", SymTensor(nullptr, TensorType::kDouble, SymShape({SymDim(3), SymDim(2)})));
  NodeProto node = Node("FrameConcat", {"T", "V"});
  AddAttribute(node, "names", std::vector<std::string>{"e", "f"});
  ComputeShapeFrame(ctx, node);
  const ViewTypeProto &out = ctx.GetType("W").view_type();
  EXPECT_EQ(out.num_rows().dim_value(), 3);
  ASSERT_EQ(out.blocks().size(), 4);
  EXPECT_EQ(out.blocks()[0].type().tensor_type().elem_type(), TensorProto::DOUBLE);
  EXPECT_EQ(Names(out), (std::vector<std::string>{"e", "f", "a", "b", "c", "d"}));
  EXPECT_TRUE(out.column_order().empty());

  ctx.Set("T", SymTensor(nullptr, TensorType::kDouble, SymShape({SymDim(2), SymDim(2)})));
  EXPECT_THROW(ComputeShapeFrame(ctx, node), std::invalid_argument);
  ctx.Set("T", SymTensor(nullptr, TensorType::kDouble, SymShape({SymDim(3), SymDim(2)})));
  NodeProto duplicate = Node("FrameConcat", {"T", "V"});
  AddAttribute(duplicate, "names", std::vector<std::string>{"e", "a"});
  EXPECT_THROW(ComputeShapeFrame(ctx, duplicate), std::invalid_argument);
}

TEST(FrameShape, ConcatRowsSumsRows) {
  ShapesContext ctx;
  ctx.SetType("V", ViewType());
  ComputeShapeFrame(ctx, Node("FrameConcat", {"V", "V"}, 0));
  EXPECT_EQ(ctx.GetType("W").view_type().num_rows().dim_value(), 6);
  ctx.SetType("U", ViewType(false));
  ComputeShapeFrame(ctx, Node("FrameConcat", {"V", "U"}, 0));
  EXPECT_TRUE(ctx.GetType("W").view_type().num_rows().has_dim_param());
  TypeProto other = ViewType();
  other.ref_view_type().mutable_blocks(1)->ref_type().ref_tensor_type().set_elem_type(
      TensorProto::INT32);
  ctx.SetType("O", other);
  EXPECT_THROW(ComputeShapeFrame(ctx, Node("FrameConcat", {"V", "O"}, 0)), std::invalid_argument);
}

TEST(FrameShape, SliceAndGatherSelectColumns) {
  ShapesContext ctx;
  ctx.SetType("V", ViewType());
  SetConstant(ctx, "starts", {-1});
  SetConstant(ctx, "ends", {-4});
  SetConstant(ctx, "steps", {-1});
  ComputeShapeFrame(ctx, Node("FrameSlice", {"V", "starts", "ends", "steps"}, 1));
  const ViewTypeProto &sliced = ctx.GetType("W").view_type();
  EXPECT_EQ(sliced.num_rows().dim_value(), 3);
  EXPECT_EQ(Names(sliced), (std::vector<std::string>{"b", "c", "d"}));
  EXPECT_EQ(Order(sliced), (std::vector<std::string>{"d", "c", "b"}));

  SetConstant(ctx, "indices", {0, -4});
  EXPECT_THROW(ComputeShapeFrame(ctx, Node("FrameGather", {"V", "indices"}, 1)),
               std::invalid_argument);
  ctx.Set("indices", SymTensor(nullptr, TensorType::kInt64, SymShape({SymDim(2)})));
  ComputeShapeFrame(ctx, Node("FrameGather", {"V", "indices"}, 1));
  EXPECT_TRUE(ctx.GetType("W").view_type().blocks().empty());
}

TEST(FrameShape, SliceAndGatherSelectRows) {
  ShapesContext ctx;
  ctx.SetType("V", ViewType());
  SetConstant(ctx, "starts", {1});
  SetConstant(ctx, "ends", {100});
  ComputeShapeFrame(ctx, Node("FrameSlice", {"V", "starts", "ends"}));
  EXPECT_EQ(ctx.GetType("W").view_type().num_rows().dim_value(), 2);
  EXPECT_EQ(ctx.GetType("W").view_type().blocks().size(), 3);

  SetConstant(ctx, "indices", {2}, true);
  ComputeShapeFrame(ctx, Node("FrameGather", {"V", "indices"}));
  EXPECT_EQ(ctx.GetType("W").view_type().num_rows().dim_value(), 1);
  ctx.Set("indices", SymTensor(nullptr, TensorType::kInt64, SymShape({SymDim(std::string("K"))})));
  ComputeShapeFrame(ctx, Node("FrameGather", {"V", "indices"}));
  EXPECT_EQ(ctx.GetType("W").view_type().num_rows().dim_param(), "K");
  SetConstant(ctx, "indices", {3});
  EXPECT_THROW(ComputeShapeFrame(ctx, Node("FrameGather", {"V", "indices"})),
               std::invalid_argument);
}
