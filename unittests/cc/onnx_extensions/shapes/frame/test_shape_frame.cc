// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/light_op_schema/frame_rules.h"
#include "onnx_core/shapes/shapes_context.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_extensions/shapes/shapes/frame/shape_frame.h"
#include "onnx_proto/onnx_helper.h"
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using namespace ONNX_LIGHT_NAMESPACE::core::symbolic;
using ONNX_LIGHT_NAMESPACE::core::shapes::CompatibleChartType;
using ONNX_LIGHT_NAMESPACE::core::shapes::CompatibleViewType;
using ONNX_LIGHT_NAMESPACE::core::shapes::ShapesContext;
using ONNX_LIGHT_NAMESPACE::core::shapes::ValidateChartAgainstType;
using ONNX_LIGHT_NAMESPACE::core::shapes::ValidateViewAgainstType;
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
  ASSERT_EQ(out.ValueAsShape().Rank(), 3U);
  EXPECT_EQ(out.ValueAsShape()[0], SymDim(std::string("N")));
  EXPECT_EQ(out.ValueAsShape()[1], SymDim(4));
  // The block grouping of a runtime view does not follow from its logical type.
  EXPECT_FALSE(out.ValueAsShape()[2].IsInt());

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

TEST(FrameShape, ConcatRowsMatchesColumnsAcrossBlockGroupings) {
  ShapesContext ctx;
  ctx.SetType("V", ViewType());
  TypeProto split;
  ViewTypeProto &view = split.ref_view_type();
  view.ref_num_rows().set_dim_value(2);
  AddBlock(view, {"a"}, TensorProto::FLOAT);
  AddBlock(view, {"b"}, TensorProto::FLOAT);
  AddBlock(view, {"c"}, TensorProto::INT64);
  AddBlock(view, {"d"}, TensorProto::STRING);
  ctx.SetType("U", split);
  ComputeShapeFrame(ctx, Node("FrameConcat", {"V", "U"}, 0));
  const ViewTypeProto &out = ctx.GetType("W").view_type();
  EXPECT_EQ(out.num_rows().dim_value(), 5);
  EXPECT_EQ(out.blocks().size(), 3);
  EXPECT_EQ(Names(out), (std::vector<std::string>{"a", "b", "c", "d"}));
}

TEST(FrameShape, ConcatRowsRejectsRowOverflow) {
  ShapesContext ctx;
  TypeProto huge = ViewType();
  huge.ref_view_type().ref_num_rows().set_dim_value(std::numeric_limits<int64_t>::max());
  ctx.SetType("H", huge);
  ctx.SetType("V", ViewType());
  EXPECT_THROW(ComputeShapeFrame(ctx, Node("FrameConcat", {"H", "V"}, 0)), std::invalid_argument);
}

TEST(FrameShape, UnknownRowsGetDistinctSymbols) {
  ShapesContext ctx;
  ctx.SetType("V", ViewType());
  // Unknown slice starts make the row count unknown.
  ctx.Set("S", SymTensor(nullptr, TensorType::kInt64, SymShape({SymDim(int64_t{1})})));
  SetConstant(ctx, "E", {3});
  NodeProto first = Node("FrameSlice", {"V", "S", "E"});
  first.clear_output();
  first.add_output("W1");
  NodeProto second = first;
  second.clear_output();
  second.add_output("W2");
  ComputeShapeFrame(ctx, first);
  ComputeShapeFrame(ctx, second);
  const auto &rows1 = ctx.GetType("W1").view_type().num_rows();
  const auto &rows2 = ctx.GetType("W2").view_type().num_rows();
  ASSERT_TRUE(rows1.has_dim_param());
  ASSERT_TRUE(rows2.has_dim_param());
  EXPECT_NE(std::string(rows1.dim_param()), std::string(rows2.dim_param()));

  // Names differing only by punctuation keep distinct symbols.
  NodeProto slash = first;
  slash.clear_output();
  slash.add_output("W/1");
  NodeProto underscore = first;
  underscore.clear_output();
  underscore.add_output("W_1");
  ComputeShapeFrame(ctx, slash);
  ComputeShapeFrame(ctx, underscore);
  EXPECT_NE(std::string(ctx.GetType("W/1").view_type().num_rows().dim_param()),
            std::string(ctx.GetType("W_1").view_type().num_rows().dim_param()));
}

TEST(FrameShape, SliceRowsDoesNotMaterializeIndices) {
  ShapesContext ctx;
  TypeProto huge = ViewType();
  huge.ref_view_type().ref_num_rows().set_dim_value(std::numeric_limits<int64_t>::max());
  ctx.SetType("V", huge);
  SetConstant(ctx, "S", {0});
  SetConstant(ctx, "E", {std::numeric_limits<int64_t>::max()});
  SetConstant(ctx, "T", {2});
  ComputeShapeFrame(ctx, Node("FrameSlice", {"V", "S", "E", "T"}));
  EXPECT_EQ(ctx.GetType("W").view_type().num_rows().dim_value(),
            std::numeric_limits<int64_t>::max() / 2 + 1);
}

TEST(FrameShape, SliceLengthMatchesSliceIndices) {
  namespace rules = ONNX_LIGHT_NAMESPACE::core::schema::frame;
  const int64_t big = std::numeric_limits<int64_t>::max();
  const int64_t small = std::numeric_limits<int64_t>::min();
  const std::vector<int64_t> bounds{small, -7, -1, 0, 2, 3, 4, 5, 9, big};
  for (const int64_t dim : std::vector<int64_t>{0, 1, 5})
    for (const int64_t start : bounds)
      for (const int64_t end : bounds)
        for (const int64_t step : std::vector<int64_t>{small, -3, -1, 1, 2, big})
          EXPECT_EQ(rules::SliceLength(dim, start, end, step),
                    static_cast<int64_t>(rules::SliceIndices(dim, start, end, step).size()))
              << dim << " " << start << " " << end << " " << step;
}

TEST(FrameShape, CompatibleViewTypeComparesLogicalColumns) {
  ViewTypeProto inferred = ViewType().view_type();
  // A block shape [columns, rows] and an order equal to the block order are only constraints.
  ViewTypeProto declared = inferred;
  declared.mutable_blocks(0)->ref_type().ref_tensor_type().ref_shape().add_dim()->set_dim_value(2);
  declared.mutable_blocks(0)->ref_type().ref_tensor_type().ref_shape().add_dim()->set_dim_value(3);
  for (const char *name : {"a", "b", "c", "d"})
    declared.add_column_order(name);
  std::string difference;
  EXPECT_TRUE(CompatibleViewType(declared, inferred, &difference)) << difference;

  ViewTypeProto wrong_rows = declared;
  wrong_rows.mutable_blocks(0)
      ->ref_type()
      .ref_tensor_type()
      .ref_shape()
      .mutable_dim(1)
      ->set_dim_value(4);
  EXPECT_FALSE(CompatibleViewType(wrong_rows, inferred));

  ViewTypeProto split;
  split.ref_num_rows().set_dim_value(3);
  AddBlock(split, {"a"}, TensorProto::FLOAT);
  AddBlock(split, {"b"}, TensorProto::FLOAT);
  AddBlock(split, {"c"}, TensorProto::INT64);
  AddBlock(split, {"d"}, TensorProto::STRING);
  EXPECT_TRUE(CompatibleViewType(split, inferred));
  split.mutable_blocks(1)->ref_type().ref_tensor_type().set_elem_type(TensorProto::DOUBLE);
  EXPECT_FALSE(CompatibleViewType(split, inferred));
}

TEST(FrameShape, ValidateViewAgainstTypeBindsRows) {
  ViewProto view;
  view.set_num_rows(2);
  ViewBlockProto &block = *view.add_blocks();
  block.add_column_names("a");
  block.ref_type().ref_tensor_type().set_elem_type(TensorProto::FLOAT);
  ViewTypeProto declared;
  declared.ref_num_rows().set_dim_param("N");
  std::unordered_map<std::string, int64_t> dimensions;
  ValidateViewAgainstType(view, declared, dimensions, "test");
  EXPECT_EQ(dimensions.at("N"), 2);
  view.set_num_rows(3);
  EXPECT_THROW(ValidateViewAgainstType(view, declared, dimensions, "test"), std::invalid_argument);
  ViewTypeProto typed;
  AddBlock(typed, {"a"}, TensorProto::INT64);
  dimensions.clear();
  EXPECT_THROW(ValidateViewAgainstType(view, typed, dimensions, "test"), std::invalid_argument);
}

TEST(FrameShape, ValidateViewAgainstTypeBindsBlockShapeSymbols) {
  const auto view = [](int64_t rows) {
    ViewProto value;
    value.set_num_rows(rows);
    ViewBlockProto &block = *value.add_blocks();
    block.add_column_names("a");
    block.ref_type().ref_tensor_type().set_elem_type(TensorProto::FLOAT);
    return value;
  };
  ViewTypeProto declared;
  AddBlock(declared, {"a"}, TensorProto::FLOAT);
  auto &shape = declared.mutable_blocks(0)->ref_type().ref_tensor_type().ref_shape();
  shape.add_dim()->set_dim_param("C");
  shape.add_dim()->set_dim_param("N");
  std::unordered_map<std::string, int64_t> dimensions;
  ValidateViewAgainstType(view(3), declared, dimensions, "test");
  EXPECT_EQ(dimensions.at("C"), 1);
  EXPECT_EQ(dimensions.at("N"), 3);
  EXPECT_THROW(ValidateViewAgainstType(view(5), declared, dimensions, "test"),
               std::invalid_argument);
  // The outer row symbol and the block row symbol must agree.
  declared.ref_num_rows().set_dim_param("M");
  dimensions = {{"M", 3}, {"N", 4}};
  EXPECT_THROW(ValidateViewAgainstType(view(3), declared, dimensions, "test"),
               std::invalid_argument);
}

TEST(FrameShape, ConcatColumnsDeducesSymbolicTensorWidth) {
  ShapesContext ctx;
  ctx.SetType("V", ViewType());
  ctx.Set("T",
          SymTensor(nullptr, TensorType::kDouble, SymShape({SymDim(3), SymDim(std::string("K"))})));
  NodeProto node = Node("FrameConcat", {"T", "V"});
  AddAttribute(node, "names", std::vector<std::string>{"e", "f"});
  ComputeShapeFrame(ctx, node);
  EXPECT_EQ(Names(ctx.GetType("W").view_type()),
            (std::vector<std::string>{"e", "f", "a", "b", "c", "d"}));

  // Two symbolic widths cannot be matched with the names: the columns stay unknown.
  ctx.Set("U",
          SymTensor(nullptr, TensorType::kDouble, SymShape({SymDim(3), SymDim(std::string("L"))})));
  NodeProto both = Node("FrameConcat", {"T", "U", "V"});
  AddAttribute(both, "names", std::vector<std::string>{"e", "f", "g"});
  ComputeShapeFrame(ctx, both);
  EXPECT_EQ(ctx.GetType("W").view_type().num_rows().dim_value(), 3);
  EXPECT_TRUE(ctx.GetType("W").view_type().blocks().empty());
}

TEST(FrameShape, ViewDefaultKeepsPublicInputDeclaration) {
  GraphProto graph;
  ValueInfoProto &input = *graph.add_input();
  input.set_name("V");
  input.ref_type().ref_view_type();
  ViewProto &view = *graph.add_extended_initializer()->mutable_view();
  view.set_name("V");
  view.set_num_rows(3);
  ViewBlockProto &block = *view.add_blocks();
  block.add_column_names("a");
  block.ref_type().ref_tensor_type().set_elem_type(TensorProto::FLOAT);
  TensorProto &data = block.ref_tensor();
  data.set_data_type(TensorProto::FLOAT);
  data.add_dims(1);
  data.add_dims(3);
  for (const float value : {1.f, 2.f, 3.f})
    data.add_float_data(value);
  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);
  ASSERT_TRUE(ctx.HasType("V"));
  EXPECT_FALSE(ctx.GetType("V").view_type().has_num_rows() &&
               ctx.GetType("V").view_type().num_rows().has_dim_value());

  graph.mutable_input(0)->ref_type().ref_view_type().ref_num_rows().set_dim_value(5);
  ShapesContext other;
  EXPECT_THROW(other.ComputeShapeGraph(graph), std::invalid_argument);
}

namespace {

NodeProto GraphNode(const std::string &type, const std::vector<std::string> &keys,
                    const std::vector<std::string> &values) {
  NodeProto node = Node("FrameGraph", {"V"});
  AddAttribute(node, "type", type);
  AddAttribute(node, "metadata_keys", keys);
  AddAttribute(node, "metadata_values", values);
  return node;
}

} // namespace

TEST(FrameShape, GraphTypesChartWithItsView) {
  ShapesContext ctx;
  ctx.SetType("V", ViewType(false));
  ComputeShapeFrame(ctx, GraphNode("hist", {"x", "bins"}, {"b", "5"}));
  const TypeProto &out = ctx.GetType("W");
  ASSERT_TRUE(out.has_chart_type());
  EXPECT_EQ(std::string(out.chart_type().type()), "hist");
  ASSERT_TRUE(out.chart_type().has_view());
  EXPECT_EQ(std::string(out.chart_type().view().num_rows().dim_param()), "N");
  EXPECT_EQ(Names(out.chart_type().view()), (std::vector<std::string>{"a", "b", "c", "d"}));

  EXPECT_THROW(ComputeShapeFrame(ctx, GraphNode("xy", {"x", "y"}, {"a", "z"})),
               std::invalid_argument);
  EXPECT_THROW(ComputeShapeFrame(ctx, GraphNode("xy", {"x"}, {"a"})), std::invalid_argument);
  // Columns of a view without blocks are unknown and cannot be checked.
  TypeProto unknown;
  unknown.ref_view_type();
  ctx.SetType("V", unknown);
  ComputeShapeFrame(ctx, GraphNode("xy", {"x", "y"}, {"a", "z"}));
  EXPECT_TRUE(ctx.GetType("W").has_chart_type());
}

TEST(FrameShape, GraphValidatesBinsWithRangeCheckedParser) {
  ShapesContext ctx;
  ctx.SetType("V", ViewType(false));
  for (const char *ok : {"9223372036854775807", "0000000000000000001", "5"})
    ComputeShapeFrame(ctx, GraphNode("hist", {"x", "bins"}, {"b", ok}));
  for (const char *bad :
       {"9223372036854775808", "99999999999999999999", "0", "-1", "+1", "", "1a", "1.5", " 1"})
    EXPECT_THROW(ComputeShapeFrame(ctx, GraphNode("hist", {"x", "bins"}, {"b", bad})),
                 std::invalid_argument)
        << bad;
}

TEST(FrameShape, CompatibleChartTypeComparesTypeAndView) {
  ChartTypeProto inferred;
  inferred.set_type("hist");
  inferred.ref_view() = ViewType().view_type();
  ChartTypeProto declared;
  EXPECT_TRUE(CompatibleChartType(declared, inferred));
  declared.set_type("xy");
  EXPECT_FALSE(CompatibleChartType(declared, inferred));
  declared.set_type("hist");
  declared.ref_view().ref_num_rows().set_dim_value(4);
  EXPECT_FALSE(CompatibleChartType(declared, inferred));
  declared.ref_view().ref_num_rows().set_dim_value(3);
  EXPECT_TRUE(CompatibleChartType(declared, inferred));

  ChartProto chart;
  chart.set_type("hist");
  chart.ref_view().set_num_rows(2);
  std::unordered_map<std::string, int64_t> dimensions;
  ChartTypeProto symbolic;
  symbolic.ref_view().ref_num_rows().set_dim_param("N");
  ValidateChartAgainstType(chart, symbolic, dimensions, "test");
  EXPECT_EQ(dimensions.at("N"), 2);
  symbolic.set_type("xy");
  EXPECT_THROW(ValidateChartAgainstType(chart, symbolic, dimensions, "test"),
               std::invalid_argument);
}

TEST(FrameShape, SqlSelectsColumnTypes) {
  ShapesContext ctx;
  ctx.SetType("V", ViewType());
  NodeProto node = Node("FrameSQL", {"V"});
  AddAttribute(node, "query", std::string("SELECT d, a FROM t"));
  AddAttribute(node, "table_names", std::vector<std::string>{"t"});
  ComputeShapeFrame(ctx, node);
  const ViewTypeProto &out = ctx.GetType("W").view_type();
  EXPECT_EQ(out.num_rows().dim_value(), 3);
  EXPECT_EQ(Names(out), (std::vector<std::string>{"a", "d"}));
  EXPECT_EQ(Order(out), (std::vector<std::string>{"d", "a"}));

  NodeProto unknown = Node("FrameSQL", {"V"});
  AddAttribute(unknown, "query", std::string("SELECT z FROM t"));
  AddAttribute(unknown, "table_names", std::vector<std::string>{"t"});
  EXPECT_THROW(ComputeShapeFrame(ctx, unknown), std::invalid_argument);
  NodeProto group = Node("FrameSQL", {"V"});
  AddAttribute(group, "query", std::string("SELECT a FROM t GROUP BY a"));
  AddAttribute(group, "table_names", std::vector<std::string>{"t"});
  EXPECT_THROW(ComputeShapeFrame(ctx, group), std::invalid_argument);
}

TEST(FrameShape, SqlRowClausesSetRows) {
  ShapesContext ctx;
  ctx.SetType("V", ViewType());
  ctx.SetType("N", ViewType(false));
  const auto infer = [&ctx](const std::string &query, const std::string &input = "V") {
    NodeProto node = Node("FrameSQL", {input});
    AddAttribute(node, "query", query);
    AddAttribute(node, "table_names", std::vector<std::string>{"t"});
    ComputeShapeFrame(ctx, node);
    return ctx.GetType("W").view_type();
  };
  ViewTypeProto out = infer("SELECT d FROM t ORDER BY c DESC, a");
  EXPECT_EQ(out.num_rows().dim_value(), 3);
  EXPECT_EQ(Names(out), (std::vector<std::string>{"d"}));
  EXPECT_EQ(infer("SELECT * FROM t LIMIT 2 OFFSET 2").num_rows().dim_value(), 1);
  EXPECT_EQ(infer("SELECT * FROM t OFFSET 4").num_rows().dim_value(), 0);
  EXPECT_EQ(infer("SELECT * FROM t WHERE c > 1 LIMIT 0").num_rows().dim_value(), 0);
  EXPECT_EQ(infer("SELECT * FROM t WHERE c > 1 OFFSET 3").num_rows().dim_value(), 0);
  EXPECT_FALSE(infer("SELECT * FROM t WHERE c > 1 OFFSET 2").num_rows().has_dim_value());
  out = infer("SELECT a FROM t WHERE d = 'x' AND c IS NOT NULL");
  EXPECT_FALSE(out.num_rows().has_dim_value());
  EXPECT_FALSE(std::string(out.num_rows().dim_param()).empty());
  EXPECT_EQ(infer("SELECT a FROM t ORDER BY a", "N").num_rows().dim_param(), "N");
  EXPECT_FALSE(infer("SELECT a FROM t LIMIT 2", "N").num_rows().has_dim_value());
  for (const char *query : {"SELECT a FROM t WHERE d > 1", "SELECT a FROM t WHERE a = 'x'",
                            "SELECT a FROM t ORDER BY z", "SELECT a FROM t WHERE z IS NULL"})
    EXPECT_THROW(infer(query), std::invalid_argument) << query;
}
