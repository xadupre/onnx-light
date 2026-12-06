// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/builder/graph_builder.h"
#include "onnx_core/compute/inplace_reuse.h"
#include "onnx_core/expressions/expressions.h"
#include "onnx_core/shapes/dispatch_table.h"
#include "onnx_extensions/shapes/shapes/ai_time/shape_time.h"
#include "onnx_op/operator_sets_time.h"
#include <gtest/gtest.h>

using namespace ONNX_LIGHT_NAMESPACE;
using namespace ONNX_LIGHT_NAMESPACE::core;

TEST(TimeGraph, IncrementalReuseAndMemory) {
  for (const char *op : {"Cast", "ReduceMean"}) {
    shapes::RegisterComputeShapeFn("ai.time", op, onnx_shapes::shapes::ai_time::ComputeShapeTime);
  }

  builder::GraphBuilder graph(
      "temporal",
      [](const std::string &op) { return onnx_op::time::GetAllOnnxOpTimeSchemasWithHistory(op); },
      {{"", 18}, {"ai.time", 1}});
  graph.MakeInput("input", symbolic::TensorType::kTimestamp, {symbolic::SymDim(4)});
  NodeProto cast;
  auto *to = cast.add_attribute();
  to->set_name("to");
  to->set_type(AttributeProto::INT);
  to->set_i(TensorProto::DURATION);
  graph.MakeNode("Cast", {"input"}, {"first"}, "ai.time", "", cast.attribute());
  ASSERT_TRUE(graph.Compute().NodeReuse(0).empty());
  graph.MakeNode("Cast", {"first"}, {"second"}, "ai.time", "", cast.attribute());
  ASSERT_EQ(graph.Compute().NodeReuse(1).size(), 1u);
  EXPECT_EQ(graph.Compute().NodeReuse(1)[0].kind, compute::InPlaceReuseKind::kEqual);
  graph.MakeNode("ReduceMean", {"second"}, {"mean"}, "ai.time");
  ASSERT_EQ(graph.Compute().NodeReuse(2).size(), 1u);
  EXPECT_EQ(graph.Compute().NodeReuse(2)[0].kind, compute::InPlaceReuseKind::kGreater);
  graph.MakeNode("Cast", {"second"}, {"later"}, "ai.time", "", cast.attribute());
  EXPECT_TRUE(graph.Compute().NodeReuse(2).empty());
  graph.MakeOutput("first");
  EXPECT_TRUE(graph.Compute().NodeReuse(1).empty());
  graph.MakeOutput("mean");
  graph.MakeOutput("later");

  const GraphProto proto = graph.BuildGraph();
  compute::ComputeContext expected;
  expected.ComputeInPlaceReuseGraph(proto, graph.Shapes(), false, graph.Compute().ValueTags());
  EXPECT_EQ(graph.Compute().Reuse(), expected.Reuse());
  auto &incremental = const_cast<compute::ComputeContext &>(graph.Compute());
  incremental.RefreshIncrementalMemory(proto.node(), graph.Shapes(), graph.device());
  EXPECT_EQ(incremental.Memory(), expected.Memory());
  const auto allocation = [&](size_t index) {
    return std::get<int64_t>(std::get<expressions::DimType>(
        incremental.NodeMemory(index).at(compute::kNodeMemoryOutputAllocationBytesKey)));
  };
  EXPECT_EQ(allocation(0), 32);
  EXPECT_EQ(allocation(1), 32);
  EXPECT_EQ(allocation(2), 8);
}

TEST(TimeGraph, SymbolicTemporalByteSizes) {
  shapes::ShapesContext context;
  std::unordered_map<std::string, std::optional<expressions::DimType>> cache;
  for (const auto type : {symbolic::TensorType::kTimestamp, symbolic::TensorType::kDuration}) {
    const std::string name = type == symbolic::TensorType::kTimestamp ? "timestamp" : "duration";
    context.Set(
        name, symbolic::SymTensor(nullptr, type, {symbolic::SymDim("batch"), symbolic::SymDim(4)}));
    const auto &bytes = compute::GetCachedByteSizeExpr(context, name, cache);
    ASSERT_TRUE(bytes.has_value());
    ASSERT_TRUE(std::holds_alternative<std::string>(*bytes));
    EXPECT_EQ(expressions::evaluate_expression(std::get<std::string>(*bytes), {{"batch", 3}}), 96);
  }
}

TEST(TimeGraph, RatioOutputTypesAndByteSizesAreImmediate) {
  shapes::RegisterComputeShapeFn("ai.time", "Div", onnx_shapes::shapes::ai_time::ComputeShapeTime);
  builder::GraphBuilder graph(
      "ratios",
      [](const std::string &op) { return onnx_op::time::GetAllOnnxOpTimeSchemasWithHistory(op); },
      {{"", 18}, {"ai.time", 1}});
  graph.MakeInput("a", symbolic::TensorType::kDuration, {symbolic::SymDim(2)});
  graph.MakeInput("b", symbolic::TensorType::kDuration, {});
  graph.MakeNode("Div", {"a", "b"}, {"ratio"}, "ai.time");
  EXPECT_EQ(graph.Shapes().Get("ratio").Dtype(), symbolic::TensorType::kFloat);
  EXPECT_EQ(graph.Shapes().Get("ratio").Shape(), symbolic::SymShape({symbolic::SymDim(2)}));
  EXPECT_TRUE(graph.Compute().NodeReuse(0).empty());
  NodeProto attributes;
  auto *to = attributes.add_attribute();
  to->set_name("to");
  to->set_type(AttributeProto::INT);
  to->set_i(TensorProto::DOUBLE);
  graph.MakeNode("Div", {"a", "b"}, {"precise_ratio"}, "ai.time", "", attributes.attribute());
  EXPECT_EQ(graph.Shapes().Get("precise_ratio").Dtype(), symbolic::TensorType::kDouble);
  EXPECT_TRUE(graph.Compute().NodeReuse(1).empty());
  std::unordered_map<std::string, std::optional<expressions::DimType>> cache;
  for (const std::string name : {"ratio", "precise_ratio"}) {
    const auto &bytes = compute::GetCachedByteSizeExpr(graph.Shapes(), name, cache);
    ASSERT_TRUE(bytes.has_value());
    EXPECT_EQ(std::get<int64_t>(*bytes), std::string(name) == "ratio" ? 8 : 16);
  }
}

TEST(TimeGraph, FloatingScaleOutputTypesAndByteSizesAreImmediate) {
  for (const char *op : {"Mul", "Div"})
    shapes::RegisterComputeShapeFn("ai.time", op, onnx_shapes::shapes::ai_time::ComputeShapeTime);
  builder::GraphBuilder graph(
      "floating_scales",
      [](const std::string &op) { return onnx_op::time::GetAllOnnxOpTimeSchemasWithHistory(op); },
      {{"", 18}, {"ai.time", 1}});
  graph.MakeInput("duration", symbolic::TensorType::kDuration, {symbolic::SymDim(2)});
  graph.MakeInput("float_scale", symbolic::TensorType::kFloat, {});
  graph.MakeInput("double_scale", symbolic::TensorType::kDouble, {symbolic::SymDim(2)});
  graph.MakeNode("Mul", {"float_scale", "duration"}, {"product"}, "ai.time");
  graph.MakeNode("Div", {"duration", "double_scale"}, {"quotient"}, "ai.time");
  std::unordered_map<std::string, std::optional<expressions::DimType>> cache;
  for (const std::string name : {"product", "quotient"}) {
    EXPECT_EQ(graph.Shapes().Get(name).Dtype(), symbolic::TensorType::kDuration);
    EXPECT_EQ(graph.Shapes().Get(name).Shape(), symbolic::SymShape({symbolic::SymDim(2)}));
    const auto &bytes = compute::GetCachedByteSizeExpr(graph.Shapes(), name, cache);
    ASSERT_TRUE(bytes.has_value());
    EXPECT_EQ(std::get<int64_t>(*bytes), 16);
  }
  EXPECT_TRUE(graph.Compute().NodeReuse(0).empty());
  EXPECT_TRUE(graph.Compute().NodeReuse(1).empty());
}
