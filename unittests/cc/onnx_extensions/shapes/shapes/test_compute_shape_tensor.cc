// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/builder/graph_builder.h"
#include "onnx_core/expressions/expressions.h"
#include "onnx_core/shapes/shape_broadcast.h"
#include "onnx_core/shapes/shapes_context.h"
#include "onnx_extensions/shapes/shapes/tensor/shape_tensor.h"
#include "onnx_proto/onnx_helper.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <variant>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {

namespace {

NodeProto MakeConcatNode(const std::vector<std::string> &inputs,
                         const std::optional<int64_t> &axis = std::nullopt,
                         const std::string &out = "Y") {
  NodeProto node;
  node.set_op_type("Concat");
  for (const auto &in : inputs) {
    node.add_input(in);
  }
  node.add_output(out);
  if (axis.has_value()) {
    AddAttribute<int64_t>(node, "axis", *axis);
  }
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorGatherND, RejectsInvalidDimensions) {
  for (const auto &[batch_dims, last_dim] :
       std::vector<std::pair<int64_t, int64_t>>{{-1, 1},
                                                {-5, 1},
                                                {0, -1},
                                                {1, -1},
                                                {0, -5},
                                                {0, 4},
                                                {4, 0},
                                                {1, std::numeric_limits<int64_t>::max()},
                                                {std::numeric_limits<int64_t>::max(), 1}}) {
    SCOPED_TRACE(batch_dims);
    SCOPED_TRACE(last_dim);
    NodeProto node;
    node.set_op_type("GatherND");
    node.add_input("X");
    node.add_input("indices");
    node.add_output("Y");
    AddAttribute<int64_t>(node, "batch_dims", batch_dims);
    core::shapes::ShapesContext ctx;
    ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat, {2, 2, 2}));
    ctx.Set("indices", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                                 {2, core::symbolic::SymDim(last_dim)}));
    EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeGatherND(ctx, node),
                 std::invalid_argument);
  }
}

TEST(OnnxOptimShapesTensorGatherND, ValidDimensions) {
  for (const int64_t batch_dims : {0, 1}) {
    for (const int64_t last_dim : {0, 1, 2}) {
      SCOPED_TRACE(batch_dims);
      SCOPED_TRACE(last_dim);
      NodeProto node;
      node.set_op_type("GatherND");
      node.add_input("X");
      node.add_input("indices");
      node.add_output("Y");
      AddAttribute<int64_t>(node, "batch_dims", batch_dims);
      core::shapes::ShapesContext ctx;
      ctx.Set("X",
              core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat, {2, 2, 2}));
      ctx.Set("indices", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                                   {2, core::symbolic::SymDim(last_dim)}));
      onnx_shapes::shapes::tensor::ComputeShapeGatherND(ctx, node);
      const auto &shape = ctx.Get("Y").Shape();
      ASSERT_EQ(shape.Rank(), static_cast<size_t>(4 - batch_dims - last_dim));
      for (size_t i = 0; i < shape.Rank(); ++i) {
        EXPECT_EQ(shape[i].AsInt(), 2);
      }
    }
  }
}

TEST(OnnxOptimShapesTensorGatherND, RejectsNegativeValuesWithUnknownShapes) {
  for (const auto &[batch_dims, indices_shape] :
       std::vector<std::pair<int64_t, core::symbolic::SymShape>>{
           {-1, {}}, {-1, {2, "k"}}, {0, {2, -1}}}) {
    SCOPED_TRACE(batch_dims);
    NodeProto node;
    node.set_op_type("GatherND");
    node.add_input("X");
    node.add_input("indices");
    node.add_output("Y");
    AddAttribute<int64_t>(node, "batch_dims", batch_dims);
    core::shapes::ShapesContext ctx;
    ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat, {}));
    ctx.Set("indices",
            core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64, indices_shape));
    EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeGatherND(ctx, node),
                 std::invalid_argument);
  }
}

TEST(OnnxOptimShapesTensorResize, UnknownParametersDoNotPreserveResizedInputDimensions) {
  for (bool use_sizes : {false, true}) {
    for (const std::vector<int64_t> &axes : {std::vector<int64_t>{2, 3}, {-1, -2}}) {
      NodeProto node;
      node.set_op_type("Resize");
      for (const char *name : {"X", "", use_sizes ? "" : "scales", use_sizes ? "sizes" : ""}) {
        node.add_input(name);
      }
      node.add_output("Y");
      AddAttribute<std::vector<int64_t>>(node, "axes", axes);
      core::shapes::ShapesContext ctx;
      ctx.Set("X",
              core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                        {core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                         core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
      core::symbolic::SymTensor parameter(nullptr,
                                          use_sizes ? core::symbolic::TensorType::kInt64
                                                    : core::symbolic::TensorType::kFloat,
                                          {core::symbolic::SymDim(2)});
      if (!use_sizes) {
        parameter.SetMinMax(2.0, 3.0);
      }
      ctx.Set(use_sizes ? "sizes" : "scales", std::move(parameter));

      onnx_shapes::shapes::tensor::ComputeShapeResize(ctx, node);

      const core::symbolic::SymShape &shape = ctx.Get("Y").Shape();
      ASSERT_EQ(shape.Rank(), 4u);
      EXPECT_EQ(shape[0].AsInt(), 1);
      EXPECT_EQ(shape[1].AsInt(), 1);
      EXPECT_FALSE(shape[2].IsInt());
      EXPECT_FALSE(shape[3].IsInt());
    }
  }
}

TEST(OnnxOptimShapesTensorResize, SizesRespectAspectRatioPolicyAndAxesOrder) {
  for (const char *policy : {"stretch", "not_larger", "not_smaller"}) {
    for (bool reverse_axes : {false, true}) {
      NodeProto node;
      node.set_op_type("Resize");
      for (const char *name : {"X", "", "", "sizes"}) {
        node.add_input(name);
      }
      node.add_output("Y");
      AddAttribute<std::vector<int64_t>>(
          node, "axes", reverse_axes ? std::vector<int64_t>{-1, -2} : std::vector<int64_t>{2, 3});
      AddAttribute<std::string>(node, "keep_aspect_ratio_policy", policy);
      core::shapes::ShapesContext ctx;
      ctx.Set("X",
              core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                        {core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                         core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
      core::symbolic::SymTensor sizes(nullptr, core::symbolic::TensorType::kInt64,
                                      {core::symbolic::SymDim(2)});
      sizes.SetValueAsShape({core::symbolic::SymDim(reverse_axes ? 8 : 4),
                             core::symbolic::SymDim(reverse_axes ? 4 : 8)});
      ctx.Set("sizes", std::move(sizes));

      onnx_shapes::shapes::tensor::ComputeShapeResize(ctx, node);

      const core::symbolic::SymShape &shape = ctx.Get("Y").Shape();
      const bool stretch = std::string(policy) == "stretch";
      const bool not_larger = std::string(policy) == "not_larger";
      ASSERT_EQ(shape.Rank(), 4u);
      EXPECT_EQ(shape[0].AsInt(), 1);
      EXPECT_EQ(shape[1].AsInt(), 1);
      EXPECT_EQ(shape[2].AsInt(), stretch || not_larger ? 4 : 5);
      EXPECT_EQ(shape[3].AsInt(), not_larger ? 6 : 8);

      if (!stretch) {
        ctx.Set("X", core::symbolic::SymTensor(
                         nullptr, core::symbolic::TensorType::kFloat,
                         {core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                          core::symbolic::SymDim("H"), core::symbolic::SymDim(3)}));
        onnx_shapes::shapes::tensor::ComputeShapeResize(ctx, node);
        EXPECT_FALSE(ctx.Get("Y").Shape()[2].IsInt());
        EXPECT_FALSE(ctx.Get("Y").Shape()[3].IsInt());
      }

      if (not_larger) {
        ctx.Set("X", core::symbolic::SymTensor(
                         nullptr, core::symbolic::TensorType::kFloat,
                         {core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                          core::symbolic::SymDim(1), core::symbolic::SymDim(100)}));
        core::symbolic::SymTensor small_sizes(nullptr, core::symbolic::TensorType::kInt64,
                                              {core::symbolic::SymDim(2)});
        small_sizes.SetValueAsShape({core::symbolic::SymDim(1), core::symbolic::SymDim(1)});
        ctx.Set("sizes", std::move(small_sizes));
        onnx_shapes::shapes::tensor::ComputeShapeResize(ctx, node);
        EXPECT_EQ(ctx.Get("Y").Shape()[2].AsInt(), 1);
        EXPECT_EQ(ctx.Get("Y").Shape()[3].AsInt(), 1);
      }
    }
  }
}

TEST(OnnxOptimShapesTensorResize, RejectsUnrepresentableAspectRatioOutputDimension) {
  NodeProto node;
  node.set_op_type("Resize");
  for (const char *name : {"X", "", "", "sizes"}) {
    node.add_input(name);
  }
  node.add_output("Y");
  AddAttribute<std::string>(node, "keep_aspect_ratio_policy", "not_smaller");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         {core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  core::symbolic::SymTensor sizes(nullptr, core::symbolic::TensorType::kInt64,
                                  {core::symbolic::SymDim(2)});
  sizes.SetValueAsShape(
      {core::symbolic::SymDim(std::numeric_limits<int64_t>::max()), core::symbolic::SymDim(1)});
  ctx.Set("sizes", std::move(sizes));

  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeResize(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorConcat, ConcatenatesTwoFullyKnownInputsOnAxis0) {
  NodeProto node = MakeConcatNode({"A", "B"}, /*axis=*/0);
  core::shapes::ShapesContext ctx;
  ctx.Set("A", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  ctx.Set("B", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(5), core::symbolic::SymDim(3)}));

  onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(7), core::symbolic::SymDim(3)}));
}

TEST(OnnxOptimShapesTensorConcat, ConcatenatesThreeInputsOnLastAxis) {
  NodeProto node = MakeConcatNode({"A", "B", "C"}, /*axis=*/1);
  core::shapes::ShapesContext ctx;
  ctx.Set("A", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kInt64,
                   core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(1)}));
  ctx.Set("B", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kInt64,
                   core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(2)}));
  ctx.Set("C", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kInt64,
                   core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(5)}));

  onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt64);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(8)}));
}

TEST(OnnxOptimShapesTensorConcat, NegativeAxisIsResolvedFromRank) {
  NodeProto node = MakeConcatNode({"A", "B"}, /*axis=*/-1);
  core::shapes::ShapesContext ctx;
  ctx.Set("A", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  ctx.Set("B", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(4)}));

  onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(7)}));
}

TEST(OnnxOptimShapesTensorConcat, SingleInputProducesCopyOfShape) {
  NodeProto node = MakeConcatNode({"A"}, /*axis=*/0);
  core::shapes::ShapesContext ctx;
  core::symbolic::SymShape shape{core::symbolic::SymDim(3), core::symbolic::SymDim(4)};
  ctx.Set("A", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat, shape));

  onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(), shape);
}

TEST(OnnxOptimShapesTensorConcat, SymbolicAxisDimProducesSymbolicOutput) {
  NodeProto node = MakeConcatNode({"A", "B"}, /*axis=*/0);
  core::shapes::ShapesContext ctx;
  ctx.Set("A", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim("N"),
                                                                  core::symbolic::SymDim(3)}));
  ctx.Set("B", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));

  onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 2u);
  EXPECT_TRUE(ctx.Get("Y").Shape()[0].IsExpr());
  EXPECT_EQ(ctx.Get("Y").Shape()[1], core::symbolic::SymDim(3));
}

TEST(OnnxOptimShapesTensorConcat, RepeatedSymbolicAxisDimProducesScaledExpression) {
  NodeProto node = MakeConcatNode({"A", "B"}, /*axis=*/2);
  core::shapes::ShapesContext ctx;
  ctx.Set("A",
          core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                    core::symbolic::SymShape{core::symbolic::SymDim("batch"),
                                                             core::symbolic::SymDim("seq"),
                                                             core::symbolic::SymDim("d_model")}));
  ctx.Set("B",
          core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                    core::symbolic::SymShape{core::symbolic::SymDim("batch"),
                                                             core::symbolic::SymDim("seq"),
                                                             core::symbolic::SymDim("d_model")}));

  onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim("batch"),
                                                            core::symbolic::SymDim("seq"),
                                                            core::symbolic::SymDim("2*d_model")}));
}

TEST(OnnxOptimShapesTensorConcat, MergesSymbolicNonConcatDimWithConcreteOne) {
  NodeProto node = MakeConcatNode({"A", "B"}, /*axis=*/1);
  core::shapes::ShapesContext ctx;
  // First input has a symbolic non-concat dim that should be replaced
  // by the concrete value coming from the second input.
  ctx.Set("A", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim("N"),
                                                                  core::symbolic::SymDim(2)}));
  ctx.Set("B", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(3)}));

  onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(5)}));
}

TEST(OnnxOptimShapesTensorConcat, ThrowsOnMismatchedRank) {
  NodeProto node = MakeConcatNode({"A", "B"}, /*axis=*/0);
  core::shapes::ShapesContext ctx;
  ctx.Set("A", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  ctx.Set("B", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorConcat, ThrowsOnMismatchedNonConcatDim) {
  NodeProto node = MakeConcatNode({"A", "B"}, /*axis=*/0);
  core::shapes::ShapesContext ctx;
  ctx.Set("A", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  ctx.Set("B", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(4)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorConcat, ThrowsOnDtypeMismatch) {
  NodeProto node = MakeConcatNode({"A", "B"}, /*axis=*/0);
  core::shapes::ShapesContext ctx;
  ctx.Set("A", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  ctx.Set("B", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                         core::symbolic::SymShape{core::symbolic::SymDim(3)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorConcat, ThrowsOnAxisOutOfRange) {
  NodeProto node = MakeConcatNode({"A", "B"}, /*axis=*/5);
  core::shapes::ShapesContext ctx;
  ctx.Set("A", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  ctx.Set("B", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorConcat, RejectsWrongOpType) {
  NodeProto node;
  node.set_op_type("Add");
  node.add_input("A");
  node.add_output("Y");
  core::shapes::ShapesContext ctx;
  ctx.Set("A", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorConcat, ThrowsWhenInputMissingFromContext) {
  NodeProto node = MakeConcatNode({"A", "B"}, /*axis=*/0);
  core::shapes::ShapesContext ctx;
  ctx.Set("A", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeConcat(ctx, node), std::out_of_range);
}

// ── Reshape ──────────────────────────────────────────────────────────────────

namespace {

NodeProto MakeReshapeNode(const std::string &data = "X", const std::string &shape = "S",
                          const std::optional<int64_t> &allowzero = std::nullopt,
                          const std::string &out = "Y") {
  NodeProto node;
  node.set_op_type("Reshape");
  node.add_input(data);
  node.add_input(shape);
  node.add_output(out);
  if (allowzero.has_value()) {
    AddAttribute<int64_t>(node, "allowzero", *allowzero);
  }
  return node;
}

core::symbolic::SymTensor MakeShapeInput(const std::vector<int64_t> &dims) {
  core::symbolic::SymShape static_shape{core::symbolic::SymDim(static_cast<int64_t>(dims.size()))};
  core::symbolic::SymTensor t(nullptr, core::symbolic::TensorType::kInt64, std::move(static_shape));
  core::symbolic::SymShape value;
  for (int64_t v : dims) {
    value.PushBack(core::symbolic::SymDim(v));
  }
  t.SetValueAsShape(std::move(value));
  return t;
}

} // namespace

TEST(OnnxOptimShapesTensorReshape, AllPositiveTargetDimsAreCopied) {
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                  core::symbolic::SymDim(3),
                                                                  core::symbolic::SymDim(4)}));
  ctx.Set("S", MakeShapeInput({6, 4}));

  onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(6), core::symbolic::SymDim(4)}));
}

TEST(OnnxOptimShapesTensorReshape, ZeroCopiesFromInputDataShape) {
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                  core::symbolic::SymDim(3),
                                                                  core::symbolic::SymDim(4)}));
  ctx.Set("S", MakeShapeInput({0, 0, 4}));

  onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3),
                                      core::symbolic::SymDim(4)}));
}

TEST(OnnxOptimShapesTensorReshape, AllowZeroHonoursLiteralZero) {
  NodeProto node = MakeReshapeNode("X", "S", /*allowzero=*/1);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(static_cast<int64_t>(0))}));
  ctx.Set("S", MakeShapeInput({0, 4}));

  onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(static_cast<int64_t>(0)),
                                      core::symbolic::SymDim(4)}));
}

TEST(OnnxOptimShapesTensorReshape, NegativeOneIsInferredFromInputProduct) {
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                  core::symbolic::SymDim(3),
                                                                  core::symbolic::SymDim(4)}));
  ctx.Set("S", MakeShapeInput({-1, 6}));

  onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(6)}));
}

TEST(OnnxOptimShapesTensorReshape, NegativeOneWithZeroResolvesAcrossInputDim) {
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                  core::symbolic::SymDim(3),
                                                                  core::symbolic::SymDim(4)}));
  // 0 copies input[0]=2, -1 is inferred from product(3*4)=12.
  ctx.Set("S", MakeShapeInput({0, -1}));

  onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(12)}));
}

TEST(OnnxOptimShapesTensorReshape, NegativeOneIsSymbolicWhenInputHasSymbolicDim) {
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim("N"),
                                                                  core::symbolic::SymDim(4)}));
  ctx.Set("S", MakeShapeInput({-1, 2}));

  onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node);

  ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 2u);
  EXPECT_TRUE(ctx.Get("Y").Shape()[0].IsExpr());
  EXPECT_EQ(ctx.Get("Y").Shape()[1], core::symbolic::SymDim(2));
}

TEST(OnnxOptimShapesTensorReshape, UnknownShapeValueProducesSymbolicRankFromShapeInput) {
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(6)}));
  // Shape input is 1-D of size 3 but its values are unknown.
  ctx.Set("S", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kInt64,
                   core::symbolic::SymShape{core::symbolic::SymDim(static_cast<int64_t>(3))}));

  onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node);

  ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 3u);
  EXPECT_TRUE(ctx.Get("Y").Shape()[0].IsExpr());
  EXPECT_TRUE(ctx.Get("Y").Shape()[1].IsExpr());
  EXPECT_TRUE(ctx.Get("Y").Shape()[2].IsExpr());
}

TEST(OnnxOptimShapesTensorReshape, ThrowsOnMultipleNegativeOnes) {
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(6)}));
  ctx.Set("S", MakeShapeInput({-1, -1}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorReshape, ThrowsOnInvalidNegativeValue) {
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(6)}));
  ctx.Set("S", MakeShapeInput({-2, 3}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorReshape, ThrowsOnZeroOutsideInputRank) {
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(6)}));
  ctx.Set("S", MakeShapeInput({3, 0}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorReshape, ThrowsOnIncompatibleNegativeOneInference) {
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  // 6 elements / 4 != integer.
  ctx.Set("S", MakeShapeInput({-1, 4}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorReshape, RejectsWrongOpType) {
  NodeProto node;
  node.set_op_type("Concat");
  node.add_input("X");
  node.add_input("S");
  node.add_output("Y");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  ctx.Set("S", MakeShapeInput({2}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorReshape, PropagatesValueAsShapeWhenOutputIs1D) {
  // Reshape of a 1-D shape tensor to ``[-1]`` (or to its own length) must
  // forward the ``ValueAsShape`` annotation so downstream consumers can
  // recover the per-element symbolic/concrete values.
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  core::symbolic::SymTensor data(
      nullptr, core::symbolic::TensorType::kInt64,
      core::symbolic::SymShape{core::symbolic::SymDim(static_cast<int64_t>(3))});
  data.SetValueAsShape(core::symbolic::SymShape{
      core::symbolic::SymDim("N"), core::symbolic::SymDim(4), core::symbolic::SymDim("M")});
  ctx.Set("X", std::move(data));
  ctx.Set("S", MakeShapeInput({-1}));

  onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node);

  ASSERT_TRUE(ctx.Get("Y").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y").ValueAsShape(),
            (core::symbolic::SymShape{core::symbolic::SymDim("N"), core::symbolic::SymDim(4),
                                      core::symbolic::SymDim("M")}));
  EXPECT_EQ(ctx.Get("Y").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(3)}));
}

TEST(OnnxOptimShapesTensorReshape, DoesNotPropagateValueAsShapeWhenOutputRankNot1) {
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  core::symbolic::SymTensor data(
      nullptr, core::symbolic::TensorType::kInt64,
      core::symbolic::SymShape{core::symbolic::SymDim(static_cast<int64_t>(4))});
  data.SetValueAsShape(
      core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3),
                               core::symbolic::SymDim(4), core::symbolic::SymDim(5)});
  ctx.Set("X", std::move(data));
  ctx.Set("S", MakeShapeInput({2, 2}));

  onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node);

  EXPECT_FALSE(ctx.Get("Y").HasValueAsShape());
}

TEST(OnnxOptimShapesTensorReshape, ThrowsWhenInputMissingFromContext) {
  NodeProto node = MakeReshapeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeReshape(ctx, node), std::out_of_range);
}

namespace {

NodeProto MakeSliceNode(const std::string &data = "X", const std::string &starts = "Starts",
                        const std::string &ends = "Ends", const std::string &axes = "",
                        const std::string &steps = "", const std::string &out = "Y") {
  NodeProto node;
  node.set_op_type("Slice");
  node.add_input(data);
  node.add_input(starts);
  node.add_input(ends);
  if (!axes.empty()) {
    node.add_input(axes);
  }
  if (!steps.empty()) {
    if (axes.empty()) {
      node.add_input("");
    }
    node.add_input(steps);
  }
  node.add_output(out);
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorSlice, ComputesKnownShapeWithAxesAndSteps) {
  NodeProto node = MakeSliceNode("X", "Starts", "Ends", "Axes", "Steps");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(4)}));
  ctx.Set("Starts", MakeShapeInput({1, 0}));
  ctx.Set("Ends", MakeShapeInput({2, 3}));
  ctx.Set("Axes", MakeShapeInput({0, 1}));
  ctx.Set("Steps", MakeShapeInput({1, 2}));

  onnx_shapes::shapes::tensor::ComputeShapeSlice(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(2)}));
}

TEST(OnnxOptimShapesTensorSlice, UsesDefaultAxesWhenOmitted) {
  NodeProto node = MakeSliceNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(4)}));
  ctx.Set("Starts", MakeShapeInput({0, 1}));
  ctx.Set("Ends", MakeShapeInput({-1, 1000}));

  onnx_shapes::shapes::tensor::ComputeShapeSlice(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(3)}));
}

TEST(OnnxOptimShapesTensorSlice, SlicesValueAsShapeWithNegativeIndicesAndSteps) {
  for (const auto &slice : {std::vector<int64_t>{-1, -4, -2}, std::vector<int64_t>{-3, 4, 2}}) {
    SCOPED_TRACE(::testing::PrintToString(slice));
    NodeProto node = MakeSliceNode("X", "Starts", "Ends", "Axes", "Steps");
    core::shapes::ShapesContext ctx;
    core::symbolic::SymTensor data(nullptr, core::symbolic::TensorType::kInt64,
                                   {core::symbolic::SymDim(4)});
    data.SetValueAsShape({core::symbolic::SymDim("batch"), core::symbolic::SymDim(15),
                          core::symbolic::SymDim("width"), core::symbolic::SymDim(5)});
    ctx.Set("X", std::move(data));
    ctx.Set("Starts", MakeShapeInput({slice[0]}));
    ctx.Set("Ends", MakeShapeInput({slice[1]}));
    ctx.Set("Axes", MakeShapeInput({-1}));
    ctx.Set("Steps", MakeShapeInput({slice[2]}));

    onnx_shapes::shapes::tensor::ComputeShapeSlice(ctx, node);

    ASSERT_TRUE(ctx.Get("Y").HasValueAsShape());
    EXPECT_EQ(ctx.Get("Y").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(2)}));
    EXPECT_EQ(
        ctx.Get("Y").ValueAsShape(),
        (slice[2] < 0
             ? core::symbolic::SymShape{core::symbolic::SymDim(5), core::symbolic::SymDim(15)}
             : core::symbolic::SymShape{core::symbolic::SymDim(15), core::symbolic::SymDim(5)}));
  }
}

TEST(OnnxOptimShapesTensorSlice, DoesNotPropagateValueAsShapeWithUnknownBounds) {
  NodeProto node = MakeSliceNode();
  core::shapes::ShapesContext ctx;
  core::symbolic::SymTensor data(nullptr, core::symbolic::TensorType::kInt64,
                                 {core::symbolic::SymDim(2)});
  data.SetValueAsShape({core::symbolic::SymDim("batch"), core::symbolic::SymDim(15)});
  ctx.Set("X", std::move(data));
  ctx.Set("Starts", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                              {core::symbolic::SymDim(1)}));
  ctx.Set("Ends", MakeShapeInput({1}));

  onnx_shapes::shapes::tensor::ComputeShapeSlice(ctx, node);

  EXPECT_FALSE(ctx.Get("Y").HasValueAsShape());
}

TEST(OnnxOptimShapesTensorSlice, UsesValueAsShapeLengthWhenInputDimensionIsSymbolic) {
  NodeProto node = MakeSliceNode();
  core::shapes::ShapesContext ctx;
  core::symbolic::SymTensor data(nullptr, core::symbolic::TensorType::kInt64,
                                 {core::symbolic::SymDim("length")});
  data.SetValueAsShape({core::symbolic::SymDim("batch"), core::symbolic::SymDim(15)});
  ctx.Set("X", std::move(data));
  ctx.Set("Starts", MakeShapeInput({0}));
  ctx.Set("Ends", MakeShapeInput({1}));

  onnx_shapes::shapes::tensor::ComputeShapeSlice(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(1)}));
  ASSERT_TRUE(ctx.Get("Y").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y").ValueAsShape(),
            (core::symbolic::SymShape{core::symbolic::SymDim("batch")}));
}

TEST(OnnxOptimShapesTensorSlice, SkipsInconsistentValueAsShapeLength) {
  NodeProto node = MakeSliceNode();
  core::shapes::ShapesContext ctx;
  core::symbolic::SymTensor data(nullptr, core::symbolic::TensorType::kInt64,
                                 {core::symbolic::SymDim(3)});
  data.SetValueAsShape({core::symbolic::SymDim("batch"), core::symbolic::SymDim(15)});
  ctx.Set("X", std::move(data));
  ctx.Set("Starts", MakeShapeInput({0}));
  ctx.Set("Ends", MakeShapeInput({1}));

  onnx_shapes::shapes::tensor::ComputeShapeSlice(ctx, node);

  EXPECT_FALSE(ctx.Get("Y").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(1)}));
}

TEST(OnnxOptimShapesTensorSlice, KeepsAnchorDimsAndBuildsSliceExpression) {
  NodeProto node = MakeSliceNode("X", "Starts", "Ends", "Axes");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim("a"),
                                                                  core::symbolic::SymDim("b"),
                                                                  core::symbolic::SymDim("c")}));
  ctx.Set("Starts", MakeShapeInput({0}));
  ctx.Set("Ends", MakeShapeInput({-1}));
  ctx.Set("Axes", MakeShapeInput({2}));

  onnx_shapes::shapes::tensor::ComputeShapeSlice(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim("a"), core::symbolic::SymDim("b"),
                                      core::symbolic::SymDim("c-1")}));
}

TEST(OnnxOptimShapesTensorSlice, OpenEndPreservesUnknownDimensionForBroadcast) {
  for (const auto &dim : {core::symbolic::SymDim(""), core::symbolic::SymDim("heads")}) {
    for (int64_t step : {1, 2}) {
      core::shapes::ShapesContext ctx;
      ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                             {core::symbolic::SymDim(2), dim}));
      ctx.Set("Starts", MakeShapeInput({0}));
      ctx.Set("Ends", MakeShapeInput({std::numeric_limits<int64_t>::max()}));
      ctx.Set("Axes", MakeShapeInput({1}));
      ctx.Set("Steps", MakeShapeInput({step}));

      onnx_shapes::shapes::tensor::ComputeShapeSlice(
          ctx, MakeSliceNode("X", "Starts", "Ends", "Axes", "Steps"));

      if (step == 1) {
        EXPECT_EQ(ctx.Get("Y").Shape()[1], dim);
      } else {
        EXPECT_TRUE(ctx.Get("Y").Shape()[1].IsExpr());
      }
      const core::symbolic::SymShape known{core::symbolic::SymDim(2), core::symbolic::SymDim(96)};
      EXPECT_EQ(core::shapes::BroadcastShapes(ctx.Get("Y").Shape(), known), known);
    }
  }
}

TEST(OnnxOptimShapesTensorSlice, OpenEndClampsNonzeroStarts) {
  for (const auto &dim : {core::symbolic::SymDim(""), core::symbolic::SymDim("heads"),
                          core::symbolic::SymDim(16), core::symbolic::SymDim(128)}) {
    for (int64_t start : {-96, 96}) {
      for (int64_t step : {1, 2}) {
        SCOPED_TRACE(dim.ToString());
        SCOPED_TRACE(start);
        SCOPED_TRACE(step);
        core::shapes::ShapesContext ctx;
        ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                               {core::symbolic::SymDim(2), dim}));
        ctx.Set("Starts", MakeShapeInput({start}));
        ctx.Set("Ends", MakeShapeInput({std::numeric_limits<int64_t>::max()}));
        ctx.Set("Axes", MakeShapeInput({1}));
        ctx.Set("Steps", MakeShapeInput({step}));

        onnx_shapes::shapes::tensor::ComputeShapeSlice(
            ctx, MakeSliceNode("X", "Starts", "Ends", "Axes", "Steps"));

        const auto &length = ctx.Get("Y").Shape()[1];
        if (dim.IsInt()) {
          const int64_t extent = dim.AsInt();
          const int64_t clipped_start =
              start < 0 ? std::max(int64_t{0}, extent + start) : std::min(start, extent);
          EXPECT_EQ(length, core::symbolic::SymDim((extent - clipped_start + step - 1) / step));
        } else {
          ASSERT_TRUE(length.IsExpr());
          EXPECT_TRUE(length.AsExpr().empty());
          const core::symbolic::SymShape known{core::symbolic::SymDim(2),
                                               core::symbolic::SymDim(16)};
          EXPECT_EQ(core::shapes::BroadcastShapes(ctx.Get("Y").Shape(), known), known);
        }
      }
    }
  }
}

TEST(OnnxOptimShapesTensorSlice, LocalFunctionOpenEndBroadcastsAgainstKnownHead) {
  auto function = std::make_shared<FunctionProto>();
  function->set_name("SliceAndAdd");
  function->set_domain("local");
  for (const char *input : {"data", "starts", "ends", "axes", "heads"}) {
    function->add_input(input);
  }
  function->add_output("sum");
  function->add_node(MakeSliceNode("data", "starts", "ends", "axes", "", "sliced"));
  NodeProto add;
  add.set_op_type("Add");
  add.add_input("sliced");
  add.add_input("heads");
  add.add_output("sum");
  function->add_node(add);

  core::shapes::ShapesContext ctx;
  ctx.SetLocalFunction(function);
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         {core::symbolic::SymDim(2), core::symbolic::SymDim("")}));
  ctx.Set("Starts", MakeShapeInput({0}));
  ctx.Set("Ends", MakeShapeInput({std::numeric_limits<int64_t>::max()}));
  ctx.Set("Axes", MakeShapeInput({1}));
  ctx.Set("Heads",
          core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                    {core::symbolic::SymDim(1), core::symbolic::SymDim(96)}));
  NodeProto call;
  call.set_domain("local");
  call.set_op_type("SliceAndAdd");
  for (const char *input : {"X", "Starts", "Ends", "Axes", "Heads"}) {
    call.add_input(input);
  }
  call.add_output("Y");

  ctx.ComputeShapeNode(call);

  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(96)}));
}

TEST(OnnxOptimShapesTensorSlice, ProvesOnlyFullSlicesWithSymbolicEnds) {
  for (int64_t start : {0, 1}) {
    for (int64_t step : {1, 2, -1}) {
      for (const char *end : {"a", "other"}) {
        for (int64_t axis : {0, -2}) {
          SCOPED_TRACE(start);
          SCOPED_TRACE(step);
          SCOPED_TRACE(end);
          SCOPED_TRACE(axis);
          NodeProto node = MakeSliceNode("X", "Starts", "Ends", "Axes", "Steps");
          core::shapes::ShapesContext ctx;
          ctx.Set("X", core::symbolic::SymTensor(
                           nullptr, core::symbolic::TensorType::kFloat,
                           {core::symbolic::SymDim("a"), core::symbolic::SymDim(4)}));
          ctx.Set("Starts", MakeShapeInput({start}));
          auto ends = MakeShapeInput({0});
          ends.SetValueAsShape({core::symbolic::SymDim(end)});
          ctx.Set("Ends", std::move(ends));
          ctx.Set("Axes", MakeShapeInput({axis}));
          ctx.Set("Steps", MakeShapeInput({step}));

          onnx_shapes::shapes::tensor::ComputeShapeSlice(ctx, node);

          const auto &shape = ctx.Get("Y").Shape();
          ASSERT_EQ(shape.Rank(), 2u);
          EXPECT_EQ(shape[1], core::symbolic::SymDim(4));
          EXPECT_EQ(shape == ctx.Get("X").Shape(),
                    start == 0 && step == 1 && std::string(end) == "a");
          EXPECT_FALSE(shape[0].IsInt());
        }
      }
    }
  }
}

TEST(OnnxOptimShapesTensorSlice, KeepsUnprovenMixedEndLengthsSymbolic) {
  NodeProto node = MakeSliceNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X",
          core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                    {core::symbolic::SymDim("a"), core::symbolic::SymDim("b")}));
  ctx.Set("Starts", MakeShapeInput({0, 0}));
  auto ends = MakeShapeInput({0, 10});
  ends.SetValueAsShape({core::symbolic::SymDim("a"), core::symbolic::SymDim(10)});
  ctx.Set("Ends", std::move(ends));

  onnx_shapes::shapes::tensor::ComputeShapeSlice(ctx, node);

  const auto &shape = ctx.Get("Y").Shape();
  ASSERT_EQ(shape.Rank(), 2u);
  EXPECT_EQ(shape[0], core::symbolic::SymDim("a"));
  EXPECT_FALSE(shape[1].IsInt());
  EXPECT_NE(shape[1], core::symbolic::SymDim("b"));
}

TEST(OnnxOptimShapesTensorSlice, FallsBackToSymbolicWhenBoundsUnknown) {
  for (const char *unknown : {"Starts", "Ends", "Axes", "Steps"}) {
    SCOPED_TRACE(unknown);
    NodeProto node = MakeSliceNode("X", "Starts", "Ends", "Axes", "Steps");
    core::shapes::ShapesContext ctx;
    ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                           core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                    core::symbolic::SymDim(4)}));
    ctx.Set("Starts", MakeShapeInput({0, 0}));
    ctx.Set("Ends", MakeShapeInput({2, 4}));
    ctx.Set("Axes", MakeShapeInput({0, 1}));
    ctx.Set("Steps", MakeShapeInput({1, 1}));
    ctx.Set(unknown,
            core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                      core::symbolic::SymShape{core::symbolic::SymDim(2)}));

    onnx_shapes::shapes::tensor::ComputeShapeSlice(ctx, node);

    EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
    ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 2u);
    EXPECT_FALSE(ctx.Get("Y").Shape()[0].IsInt());
    EXPECT_FALSE(ctx.Get("Y").Shape()[1].IsInt());
    EXPECT_NE(ctx.Get("Y").Shape(), ctx.Get("X").Shape());
  }
}

TEST(OnnxOptimShapesTensorSlice, RejectsWrongOpType) {
  NodeProto node = MakeSliceNode();
  node.set_op_type("Reshape");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  ctx.Set("Starts", MakeShapeInput({0}));
  ctx.Set("Ends", MakeShapeInput({1}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeSlice(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorSlice, ThrowsWhenInputMissingFromContext) {
  NodeProto node = MakeSliceNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  ctx.Set("Starts", MakeShapeInput({0}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeSlice(ctx, node), std::out_of_range);
}

namespace {

NodeProto MakeCastNode(int64_t to, bool with_to_attr = true) {
  NodeProto node;
  node.set_op_type("Cast");
  node.add_input("X");
  node.add_output("Y");
  if (with_to_attr) {
    AddAttribute<int64_t>(node, "to", to);
  }
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorCast, PreservesShapeAndUsesToAttributeDtype) {
  NodeProto node = MakeCastNode(static_cast<int64_t>(TensorProto::DataType::DOUBLE));
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));

  onnx_shapes::shapes::tensor::ComputeShapeCast(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kDouble);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
}

TEST(OnnxOptimShapesTensorCast, PreservesSymbolicDimensions) {
  NodeProto node = MakeCastNode(static_cast<int64_t>(TensorProto::DataType::INT64));
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim("N"),
                                                                  core::symbolic::SymDim(4)}));

  onnx_shapes::shapes::tensor::ComputeShapeCast(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt64);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim("N"), core::symbolic::SymDim(4)}));
}

TEST(OnnxOptimShapesTensorCast, ThrowsWhenToAttributeMissing) {
  NodeProto node = MakeCastNode(0, /*with_to_attr=*/false);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeCast(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorCast, ThrowsOnUnsupportedToValue) {
  NodeProto node = MakeCastNode(static_cast<int64_t>(TensorProto::DataType::UNDEFINED));
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeCast(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorCast, ThrowsWhenInputMissingFromContext) {
  NodeProto node = MakeCastNode(static_cast<int64_t>(TensorProto::DataType::FLOAT));
  core::shapes::ShapesContext ctx;
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeCast(ctx, node), std::out_of_range);
}

TEST(OnnxOptimShapesTensorCast, RejectsWrongOpType) {
  NodeProto node = MakeCastNode(static_cast<int64_t>(TensorProto::DataType::FLOAT));
  node.set_op_type("NotCast");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeCast(ctx, node), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// CastLike shape inference tests.
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeCastLikeNode(int input_count = 2) {
  NodeProto node;
  node.set_op_type("CastLike");
  if (input_count >= 1) {
    node.add_input("X");
  }
  if (input_count >= 2) {
    node.add_input("TT");
  }
  node.add_output("Y");
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorCastLike, PreservesShapeAndUsesTargetTypeDtype) {
  NodeProto node = MakeCastLikeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  ctx.Set("TT", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kDouble,
                                          core::symbolic::SymShape{core::symbolic::SymDim(1)}));

  onnx_shapes::shapes::tensor::ComputeShapeCastLike(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kDouble);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
}

TEST(OnnxOptimShapesTensorCastLike, PreservesSymbolicDimensions) {
  NodeProto node = MakeCastLikeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim("N"),
                                                                  core::symbolic::SymDim(4)}));
  ctx.Set("TT", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                          core::symbolic::SymShape{core::symbolic::SymDim(1)}));

  onnx_shapes::shapes::tensor::ComputeShapeCastLike(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt64);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim("N"), core::symbolic::SymDim(4)}));
}

TEST(OnnxOptimShapesTensorCastLike, IgnoresTargetTypeShape) {
  // Output shape must come from input(0), not from input(1).
  NodeProto node = MakeCastLikeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(5)}));
  ctx.Set("TT", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kBool,
                                          core::symbolic::SymShape{core::symbolic::SymDim(99),
                                                                   core::symbolic::SymDim(7)}));

  onnx_shapes::shapes::tensor::ComputeShapeCastLike(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kBool);
  EXPECT_EQ(ctx.Get("Y").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(5)}));
}

TEST(OnnxOptimShapesTensorCastLike, ThrowsOnUndefinedTargetTypeDtype) {
  NodeProto node = MakeCastLikeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  ctx.Set("TT", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kUndefined,
                                          core::symbolic::SymShape{core::symbolic::SymDim(1)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeCastLike(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorCastLike, ThrowsWhenSecondInputMissing) {
  NodeProto node = MakeCastLikeNode(/*input_count=*/1);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeCastLike(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorCastLike, ThrowsWhenInputMissingFromContext) {
  NodeProto node = MakeCastLikeNode();
  core::shapes::ShapesContext ctx;
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeCastLike(ctx, node), std::out_of_range);
}

TEST(OnnxOptimShapesTensorCastLike, RejectsWrongOpType) {
  NodeProto node = MakeCastLikeNode();
  node.set_op_type("NotCastLike");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  ctx.Set("TT", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                          core::symbolic::SymShape{core::symbolic::SymDim(1)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeCastLike(ctx, node), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// AffineGrid shape inference tests.
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeAffineGridNode(int64_t align_corners = 0) {
  NodeProto node;
  node.set_op_type("AffineGrid");
  node.add_input("theta");
  node.add_input("size");
  node.add_output("grid");
  if (align_corners != 0) {
    AddAttribute<int64_t>(node, "align_corners", align_corners);
  }
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorAffineGrid, FullyStatic2DFromConstantSize) {
  NodeProto node = MakeAffineGridNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("theta", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                             core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                      core::symbolic::SymDim(2),
                                                                      core::symbolic::SymDim(3)}));
  // size is a 1-D INT64 tensor of length 4 whose constant value is
  // (N=2, C=3, H=5, W=6).
  core::symbolic::SymTensor size_tensor(nullptr, core::symbolic::TensorType::kInt64,
                                        core::symbolic::SymShape{core::symbolic::SymDim(4)});
  size_tensor.SetValueAsShape(
      core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3),
                               core::symbolic::SymDim(5), core::symbolic::SymDim(6)});
  ctx.Set("size", std::move(size_tensor));

  onnx_shapes::shapes::tensor::ComputeShapeAffineGrid(ctx, node);

  ASSERT_TRUE(ctx.Has("grid"));
  const core::symbolic::SymShape &out = ctx.Get("grid").Shape();
  ASSERT_EQ(out.Rank(), 4u);
  EXPECT_EQ(out[0].AsInt(), 2);
  EXPECT_EQ(out[1].AsInt(), 5);
  EXPECT_EQ(out[2].AsInt(), 6);
  EXPECT_EQ(out[3].AsInt(), 2);
  EXPECT_EQ(ctx.Get("grid").Dtype(), core::symbolic::TensorType::kFloat);
}

TEST(OnnxOptimShapesTensorAffineGrid, FullyStatic3DFromConstantSize) {
  NodeProto node = MakeAffineGridNode(/*align_corners=*/1);
  core::shapes::ShapesContext ctx;
  ctx.Set("theta", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                             core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                      core::symbolic::SymDim(3),
                                                                      core::symbolic::SymDim(4)}));
  core::symbolic::SymTensor size_tensor(nullptr, core::symbolic::TensorType::kInt64,
                                        core::symbolic::SymShape{core::symbolic::SymDim(5)});
  size_tensor.SetValueAsShape(core::symbolic::SymShape{
      core::symbolic::SymDim(2), core::symbolic::SymDim(3), core::symbolic::SymDim(4),
      core::symbolic::SymDim(5), core::symbolic::SymDim(6)});
  ctx.Set("size", std::move(size_tensor));

  onnx_shapes::shapes::tensor::ComputeShapeAffineGrid(ctx, node);

  const core::symbolic::SymShape &out = ctx.Get("grid").Shape();
  ASSERT_EQ(out.Rank(), 5u);
  EXPECT_EQ(out[0].AsInt(), 2);
  EXPECT_EQ(out[1].AsInt(), 4);
  EXPECT_EQ(out[2].AsInt(), 5);
  EXPECT_EQ(out[3].AsInt(), 6);
  EXPECT_EQ(out[4].AsInt(), 3);
}

TEST(OnnxOptimShapesTensorAffineGrid, SymbolicSpatialDimsWhenSizeValueMissing) {
  // theta tells us it's a 2D AffineGrid, but ``size`` has no known value;
  // the output spatial dims should be left symbolic.
  NodeProto node = MakeAffineGridNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("theta", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                             core::symbolic::SymShape{core::symbolic::SymDim("N"),
                                                                      core::symbolic::SymDim(2),
                                                                      core::symbolic::SymDim(3)}));
  ctx.Set("size", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                            core::symbolic::SymShape{core::symbolic::SymDim(4)}));

  onnx_shapes::shapes::tensor::ComputeShapeAffineGrid(ctx, node);

  const core::symbolic::SymShape &out = ctx.Get("grid").Shape();
  ASSERT_EQ(out.Rank(), 4u);
  EXPECT_TRUE(out[0].IsExpr());
  EXPECT_EQ(out[0].AsExpr(), "N");
  EXPECT_TRUE(out[1].IsExpr()); // H
  EXPECT_TRUE(out[2].IsExpr()); // W
  EXPECT_EQ(out[3].AsInt(), 2);
}

TEST(OnnxOptimShapesTensorAffineGrid, ModeInferredFromSizeLengthWhenThetaSymbolic) {
  // theta has rank 3 but its inner dims are symbolic; the 3D vs 2D mode is
  // resolved from the static size length (here 5 → 3D).
  NodeProto node = MakeAffineGridNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("theta",
          core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                    core::symbolic::SymShape{core::symbolic::SymDim(7),
                                                             core::symbolic::SymDim("r"),
                                                             core::symbolic::SymDim("c")}));
  ctx.Set("size", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                            core::symbolic::SymShape{core::symbolic::SymDim(5)}));

  onnx_shapes::shapes::tensor::ComputeShapeAffineGrid(ctx, node);

  const core::symbolic::SymShape &out = ctx.Get("grid").Shape();
  ASSERT_EQ(out.Rank(), 5u);
  EXPECT_EQ(out[0].AsInt(), 7);
  EXPECT_TRUE(out[1].IsExpr());
  EXPECT_TRUE(out[2].IsExpr());
  EXPECT_TRUE(out[3].IsExpr());
  EXPECT_EQ(out[4].AsInt(), 3);
}

TEST(OnnxOptimShapesTensorAffineGrid, RejectsInvalidThetaInnerDims) {
  NodeProto node = MakeAffineGridNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("theta", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                             core::symbolic::SymShape{core::symbolic::SymDim(1),
                                                                      core::symbolic::SymDim(4),
                                                                      core::symbolic::SymDim(5)}));
  ctx.Set("size", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                            core::symbolic::SymShape{core::symbolic::SymDim(4)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeAffineGrid(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorAffineGrid, RejectsThetaSizeModeMismatch) {
  // theta is 2D ((N, 2, 3)) but size has length 5 (3D).
  NodeProto node = MakeAffineGridNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("theta", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                             core::symbolic::SymShape{core::symbolic::SymDim(1),
                                                                      core::symbolic::SymDim(2),
                                                                      core::symbolic::SymDim(3)}));
  ctx.Set("size", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                            core::symbolic::SymShape{core::symbolic::SymDim(5)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeAffineGrid(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorAffineGrid, RejectsBadSizeLength) {
  NodeProto node = MakeAffineGridNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("theta", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                             core::symbolic::SymShape{core::symbolic::SymDim(1),
                                                                      core::symbolic::SymDim(2),
                                                                      core::symbolic::SymDim(3)}));
  ctx.Set("size", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                            core::symbolic::SymShape{core::symbolic::SymDim(3)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeAffineGrid(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorAffineGrid, RejectsWrongOpType) {
  NodeProto node = MakeAffineGridNode();
  node.set_op_type("GridSample");
  core::shapes::ShapesContext ctx;
  ctx.Set("theta", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                             core::symbolic::SymShape{core::symbolic::SymDim(1),
                                                                      core::symbolic::SymDim(2),
                                                                      core::symbolic::SymDim(3)}));
  ctx.Set("size", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                            core::symbolic::SymShape{core::symbolic::SymDim(4)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeAffineGrid(ctx, node),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Expand shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeGridSampleNode() {
  NodeProto node;
  node.set_op_type("GridSample");
  node.add_input("X");
  node.add_input("grid");
  node.add_output("Y");
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorGridSample, Static2DPropagatesNCAndGridSpatial) {
  // X: (N=2, C=3, H=4, W=5), grid: (N=2, H_out=6, W_out=7, 2).
  // Expected Y shape: (2, 3, 6, 7).
  NodeProto node = MakeGridSampleNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3),
                                            core::symbolic::SymDim(4), core::symbolic::SymDim(5)}));
  ctx.Set("grid",
          core::symbolic::SymTensor(
              nullptr, core::symbolic::TensorType::kFloat,
              core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(6),
                                       core::symbolic::SymDim(7), core::symbolic::SymDim(2)}));

  onnx_shapes::shapes::tensor::ComputeShapeGridSample(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  const core::symbolic::SymShape &out = ctx.Get("Y").Shape();
  ASSERT_EQ(out.Rank(), 4u);
  EXPECT_EQ(out[0].AsInt(), 2);
  EXPECT_EQ(out[1].AsInt(), 3);
  EXPECT_EQ(out[2].AsInt(), 6);
  EXPECT_EQ(out[3].AsInt(), 7);
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
}

TEST(OnnxOptimShapesTensorGridSample, Static3DVolumetric) {
  // X: (1, 2, 3, 4, 5), grid: (1, 6, 7, 8, 3) → Y: (1, 2, 6, 7, 8).
  NodeProto node = MakeGridSampleNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kDouble,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(2),
                                            core::symbolic::SymDim(3), core::symbolic::SymDim(4),
                                            core::symbolic::SymDim(5)}));
  ctx.Set("grid", core::symbolic::SymTensor(
                      nullptr, core::symbolic::TensorType::kDouble,
                      core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(6),
                                               core::symbolic::SymDim(7), core::symbolic::SymDim(8),
                                               core::symbolic::SymDim(3)}));

  onnx_shapes::shapes::tensor::ComputeShapeGridSample(ctx, node);

  const core::symbolic::SymShape &out = ctx.Get("Y").Shape();
  ASSERT_EQ(out.Rank(), 5u);
  EXPECT_EQ(out[0].AsInt(), 1);
  EXPECT_EQ(out[1].AsInt(), 2);
  EXPECT_EQ(out[2].AsInt(), 6);
  EXPECT_EQ(out[3].AsInt(), 7);
  EXPECT_EQ(out[4].AsInt(), 8);
}

TEST(OnnxOptimShapesTensorGridSample, SymbolicBatchIsMerged) {
  // X has symbolic N, grid has concrete N=4 → output N=4.
  NodeProto node = MakeGridSampleNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim("N"), core::symbolic::SymDim(3),
                                            core::symbolic::SymDim(8), core::symbolic::SymDim(8)}));
  ctx.Set("grid",
          core::symbolic::SymTensor(
              nullptr, core::symbolic::TensorType::kFloat,
              core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim("H"),
                                       core::symbolic::SymDim("W"), core::symbolic::SymDim(2)}));

  onnx_shapes::shapes::tensor::ComputeShapeGridSample(ctx, node);

  const core::symbolic::SymShape &out = ctx.Get("Y").Shape();
  ASSERT_EQ(out.Rank(), 4u);
  EXPECT_EQ(out[0].AsInt(), 4);
  EXPECT_EQ(out[1].AsInt(), 3);
  EXPECT_TRUE(out[2].IsExpr());
  EXPECT_TRUE(out[3].IsExpr());
}

TEST(OnnxOptimShapesTensorGridSample, RejectsRankMismatch) {
  NodeProto node = MakeGridSampleNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                            core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));
  ctx.Set("grid", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                            core::symbolic::SymShape{core::symbolic::SymDim(1),
                                                                     core::symbolic::SymDim(2),
                                                                     core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeGridSample(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorGridSample, RejectsBadGridTrailingDim) {
  NodeProto node = MakeGridSampleNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                            core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));
  // 2D GridSample: last dim must be 2, not 3.
  ctx.Set("grid",
          core::symbolic::SymTensor(
              nullptr, core::symbolic::TensorType::kFloat,
              core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(2),
                                       core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeGridSample(ctx, node),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Expand shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeExpandNode(const std::string &input = "X", const std::string &shape = "S",
                         const std::string &out = "Y") {
  NodeProto node;
  node.set_op_type("Expand");
  node.add_input(input);
  node.add_input(shape);
  node.add_output(out);
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorExpand, BroadcastsKnownShapeInputToLargerShape) {
  // input: [3, 1] → expand to [2, 3, 6] → output shape [2, 3, 6]
  NodeProto node = MakeExpandNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(1)}));
  ctx.Set("S", MakeShapeInput({2, 3, 6}));

  onnx_shapes::shapes::tensor::ComputeShapeExpand(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3),
                                      core::symbolic::SymDim(6)}));
}

TEST(OnnxOptimShapesTensorExpand, BroadcastsDimUnchangedCase) {
  // input: [3, 1] → expand to [3, 4] → output shape [3, 4]
  NodeProto node = MakeExpandNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(1)}));
  ctx.Set("S", MakeShapeInput({3, 4}));

  onnx_shapes::shapes::tensor::ComputeShapeExpand(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(4)}));
}

TEST(OnnxOptimShapesTensorExpand, PreservesInputDtype) {
  NodeProto node = MakeExpandNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kInt64,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(4)}));
  ctx.Set("S", MakeShapeInput({2, 4}));

  onnx_shapes::shapes::tensor::ComputeShapeExpand(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt64);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(4)}));
}

TEST(OnnxOptimShapesTensorExpand, FallsBackToSymbolicWhenShapeUnknown) {
  // shape input has no value annotation; its static shape is [3] → output rank 3, symbolic dims.
  NodeProto node = MakeExpandNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  ctx.Set("S", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                         core::symbolic::SymShape{core::symbolic::SymDim(3)}));

  onnx_shapes::shapes::tensor::ComputeShapeExpand(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 3u);
  EXPECT_TRUE(ctx.Get("Y").Shape()[0].IsExpr());
  EXPECT_TRUE(ctx.Get("Y").Shape()[1].IsExpr());
  EXPECT_TRUE(ctx.Get("Y").Shape()[2].IsExpr());
}

TEST(OnnxOptimShapesTensorExpand, RejectsWrongOpType) {
  NodeProto node = MakeExpandNode();
  node.set_op_type("Reshape");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(3)}));
  ctx.Set("S", MakeShapeInput({3}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeExpand(ctx, node), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Tile shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeTileNode(const std::string &input = "X", const std::string &repeats = "R",
                       const std::string &out = "Y") {
  NodeProto node;
  node.set_op_type("Tile");
  node.add_input(input);
  node.add_input(repeats);
  node.add_output(out);
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorTile, MultipliesEachDimByRepeats) {
  // input: [2, 3] tiled by [2, 4] -> output [4, 12]
  NodeProto node = MakeTileNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  ctx.Set("R", MakeShapeInput({2, 4}));

  onnx_shapes::shapes::tensor::ComputeShapeTile(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(12)}));
}

TEST(OnnxOptimShapesTensorTile, RepeatsOneLeavesDimsUnchanged) {
  NodeProto node = MakeTileNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kInt64,
                   core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(5)}));
  ctx.Set("R", MakeShapeInput({1, 1}));

  onnx_shapes::shapes::tensor::ComputeShapeTile(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt64);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(5)}));
}

TEST(OnnxOptimShapesTensorTile, SymbolicInputDimYieldsSymbolicOutputDim) {
  NodeProto node = MakeTileNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim("N"),
                                                                  core::symbolic::SymDim(3)}));
  ctx.Set("R", MakeShapeInput({2, 4}));

  onnx_shapes::shapes::tensor::ComputeShapeTile(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 2u);
  EXPECT_TRUE(ctx.Get("Y").Shape()[0].IsExpr());
  EXPECT_EQ(ctx.Get("Y").Shape()[1], core::symbolic::SymDim(12));
}

TEST(OnnxOptimShapesTensorTile, FallsBackToSymbolicWhenRepeatsUnknown) {
  // repeats input has no value annotation; its static shape is [3] so the
  // output rank is 3 with every dim symbolic.
  NodeProto node = MakeTileNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                  core::symbolic::SymDim(3),
                                                                  core::symbolic::SymDim(4)}));
  ctx.Set("R", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                         core::symbolic::SymShape{core::symbolic::SymDim(3)}));

  onnx_shapes::shapes::tensor::ComputeShapeTile(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 3u);
  EXPECT_TRUE(ctx.Get("Y").Shape()[0].IsExpr());
  EXPECT_TRUE(ctx.Get("Y").Shape()[1].IsExpr());
  EXPECT_TRUE(ctx.Get("Y").Shape()[2].IsExpr());
}

TEST(OnnxOptimShapesTensorTile, RejectsRepeatsLengthMismatch) {
  NodeProto node = MakeTileNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  ctx.Set("R", MakeShapeInput({2, 3, 4}));

  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeTile(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorTile, RejectsWrongOpType) {
  NodeProto node = MakeTileNode();
  node.set_op_type("Expand");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(3)}));
  ctx.Set("R", MakeShapeInput({2}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeTile(ctx, node), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Upsample shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeUpsampleNodeV7(const std::vector<float> &scales) {
  NodeProto node;
  node.set_op_type("Upsample");
  node.add_input("X");
  node.add_output("Y");
  AddAttribute<std::vector<float>>(node, "scales", scales);
  return node;
}

NodeProto MakeUpsampleNodeV9() {
  NodeProto node;
  node.set_op_type("Upsample");
  node.add_input("X");
  node.add_input("scales");
  node.add_output("Y");
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorUpsample, AppliesV7ScalesAttributeFloorToConcreteDims) {
  // Input [1, 1, 2, 2], scales [1, 1, 2, 3] -> [1, 1, 4, 6].
  NodeProto node = MakeUpsampleNodeV7({1.0f, 1.0f, 2.0f, 3.0f});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                            core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));

  onnx_shapes::shapes::tensor::ComputeShapeUpsample(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                      core::symbolic::SymDim(4), core::symbolic::SymDim(6)}));
}

TEST(OnnxOptimShapesTensorUpsample, AppliesV1WidthHeightScalesOnNCHWInput) {
  // 4-D NCHW input with v1 attributes: width_scale=3, height_scale=2.
  NodeProto node;
  node.set_op_type("Upsample");
  node.add_input("X");
  node.add_output("Y");
  AddAttribute<float>(node, "width_scale", 3.0f);
  AddAttribute<float>(node, "height_scale", 2.0f);

  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                            core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));

  onnx_shapes::shapes::tensor::ComputeShapeUpsample(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                      core::symbolic::SymDim(4), core::symbolic::SymDim(6)}));
}

TEST(OnnxOptimShapesTensorUpsample, SymbolicInputDimYieldsSymbolicOutputDim) {
  NodeProto node = MakeUpsampleNodeV7({1.0f, 1.0f, 2.0f, 2.0f});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim("N"), core::symbolic::SymDim(1),
                                            core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));

  onnx_shapes::shapes::tensor::ComputeShapeUpsample(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 4u);
  EXPECT_TRUE(ctx.Get("Y").Shape()[0].IsExpr());
  EXPECT_EQ(ctx.Get("Y").Shape()[1], core::symbolic::SymDim(1));
  EXPECT_EQ(ctx.Get("Y").Shape()[2], core::symbolic::SymDim(4));
  EXPECT_EQ(ctx.Get("Y").Shape()[3], core::symbolic::SymDim(4));
}

TEST(OnnxOptimShapesTensorUpsample, V9FloatScalesInputLeavesDimsSymbolic) {
  // v9/v10 takes scales as a runtime input (1-D FLOAT). The shape-lattice
  // does not carry float values, so output dims are symbolic but the rank
  // is preserved and the dtype matches the input.
  NodeProto node = MakeUpsampleNodeV9();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt32,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                  core::symbolic::SymDim(3),
                                                                  core::symbolic::SymDim(4)}));
  ctx.Set("scales", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                              core::symbolic::SymShape{core::symbolic::SymDim(3)}));

  onnx_shapes::shapes::tensor::ComputeShapeUpsample(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt32);
  ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 3u);
  EXPECT_TRUE(ctx.Get("Y").Shape()[0].IsExpr());
  EXPECT_TRUE(ctx.Get("Y").Shape()[1].IsExpr());
  EXPECT_TRUE(ctx.Get("Y").Shape()[2].IsExpr());
}

TEST(OnnxOptimShapesTensorUpsample, RejectsWrongOpType) {
  NodeProto node = MakeUpsampleNodeV7({1.0f, 1.0f, 2.0f, 2.0f});
  node.set_op_type("Resize");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                            core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeUpsample(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorUpsample, RejectsScalesLengthMismatch) {
  NodeProto node = MakeUpsampleNodeV7({1.0f, 2.0f, 2.0f});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                            core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeUpsample(ctx, node), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Transpose shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeTransposeNode(const std::string &input = "X", const std::string &out = "Y",
                            const std::vector<int64_t> &perm = {}) {
  NodeProto node;
  node.set_op_type("Transpose");
  node.add_input(input);
  node.add_output(out);
  if (!perm.empty()) {
    AddAttribute<std::vector<int64_t>>(node, "perm", perm);
  }
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorTranspose, DefaultsToReversePermutation) {
  NodeProto node = MakeTransposeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                  core::symbolic::SymDim(3),
                                                                  core::symbolic::SymDim(4)}));

  onnx_shapes::shapes::tensor::ComputeShapeTranspose(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(3),
                                      core::symbolic::SymDim(2)}));
}

TEST(OnnxOptimShapesTensorTranspose, AppliesExplicitPermutation) {
  NodeProto node = MakeTransposeNode("X", "Y", {1, 0, 2});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                  core::symbolic::SymDim(3),
                                                                  core::symbolic::SymDim(4)}));

  onnx_shapes::shapes::tensor::ComputeShapeTranspose(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt64);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(2),
                                      core::symbolic::SymDim(4)}));
}

TEST(OnnxOptimShapesTensorTranspose, RejectsPermutationWithDuplicateAxis) {
  NodeProto node = MakeTransposeNode("X", "Y", {0, 0});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));

  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeTranspose(ctx, node),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// DepthToSpace shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeDepthToSpaceNode(const std::string &input = "X", const std::string &out = "Y",
                               int64_t blocksize = 2, bool with_blocksize = true,
                               const std::string &mode = "") {
  NodeProto node;
  node.set_op_type("DepthToSpace");
  node.add_input(input);
  node.add_output(out);
  if (with_blocksize) {
    AddAttribute<int64_t>(node, "blocksize", blocksize);
  }
  if (!mode.empty()) {
    AddAttribute<std::string>(node, "mode", mode);
  }
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorDepthToSpace, ComputesConcreteOutputShape) {
  NodeProto node = MakeDepthToSpaceNode("X", "Y", /*blocksize=*/3);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(18),
                                            core::symbolic::SymDim(4), core::symbolic::SymDim(5)}));

  onnx_shapes::shapes::tensor::ComputeShapeDepthToSpace(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(2),
                                      core::symbolic::SymDim(12), core::symbolic::SymDim(15)}));
}

TEST(OnnxOptimShapesTensorDepthToSpace, PreservesSymbolicBatchDim) {
  NodeProto node = MakeDepthToSpaceNode("X", "Y", /*blocksize=*/2);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kInt32,
                   core::symbolic::SymShape{core::symbolic::SymDim("N"), core::symbolic::SymDim(8),
                                            core::symbolic::SymDim(3), core::symbolic::SymDim(4)}));

  onnx_shapes::shapes::tensor::ComputeShapeDepthToSpace(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt32);
  EXPECT_TRUE(ctx.Get("Y").Shape()[0].IsExpr());
  EXPECT_EQ(ctx.Get("Y").Shape()[0].AsExpr(), "N");
  EXPECT_EQ(ctx.Get("Y").Shape()[1], core::symbolic::SymDim(2));
  EXPECT_EQ(ctx.Get("Y").Shape()[2], core::symbolic::SymDim(6));
  EXPECT_EQ(ctx.Get("Y").Shape()[3], core::symbolic::SymDim(8));
}

TEST(OnnxOptimShapesTensorDepthToSpace, RejectsMissingBlocksize) {
  NodeProto node = MakeDepthToSpaceNode("X", "Y", /*blocksize=*/0, /*with_blocksize=*/false);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(4),
                                            core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeDepthToSpace(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorDepthToSpace, RejectsNonPositiveBlocksize) {
  NodeProto node = MakeDepthToSpaceNode("X", "Y", /*blocksize=*/0);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(4),
                                            core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeDepthToSpace(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorDepthToSpace, RejectsNonRank4Input) {
  NodeProto node = MakeDepthToSpaceNode("X", "Y", /*blocksize=*/2);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(8)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeDepthToSpace(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorDepthToSpace, RejectsChannelNotDivisibleByBlocksizeSquared) {
  NodeProto node = MakeDepthToSpaceNode("X", "Y", /*blocksize=*/2);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(5),
                                            core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeDepthToSpace(ctx, node),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// SpaceToDepth shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeSpaceToDepthNode(const std::string &input = "X", const std::string &out = "Y",
                               int64_t blocksize = 2, bool with_blocksize = true) {
  NodeProto node;
  node.set_op_type("SpaceToDepth");
  node.add_input(input);
  node.add_output(out);
  if (with_blocksize) {
    AddAttribute<int64_t>(node, "blocksize", blocksize);
  }
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorSpaceToDepth, ComputesConcreteOutputShape) {
  NodeProto node = MakeSpaceToDepthNode("X", "Y", /*blocksize=*/3);
  core::shapes::ShapesContext ctx;
  ctx.Set("X",
          core::symbolic::SymTensor(
              nullptr, core::symbolic::TensorType::kFloat,
              core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(2),
                                       core::symbolic::SymDim(12), core::symbolic::SymDim(15)}));

  onnx_shapes::shapes::tensor::ComputeShapeSpaceToDepth(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(18),
                                      core::symbolic::SymDim(4), core::symbolic::SymDim(5)}));
}

TEST(OnnxOptimShapesTensorSpaceToDepth, PreservesSymbolicBatchDim) {
  NodeProto node = MakeSpaceToDepthNode("X", "Y", /*blocksize=*/2);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kInt32,
                   core::symbolic::SymShape{core::symbolic::SymDim("N"), core::symbolic::SymDim(2),
                                            core::symbolic::SymDim(6), core::symbolic::SymDim(8)}));

  onnx_shapes::shapes::tensor::ComputeShapeSpaceToDepth(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt32);
  EXPECT_TRUE(ctx.Get("Y").Shape()[0].IsExpr());
  EXPECT_EQ(ctx.Get("Y").Shape()[0].AsExpr(), "N");
  EXPECT_EQ(ctx.Get("Y").Shape()[1], core::symbolic::SymDim(8));
  EXPECT_EQ(ctx.Get("Y").Shape()[2], core::symbolic::SymDim(3));
  EXPECT_EQ(ctx.Get("Y").Shape()[3], core::symbolic::SymDim(4));
}

TEST(OnnxOptimShapesTensorSpaceToDepth, RejectsMissingBlocksize) {
  NodeProto node = MakeSpaceToDepthNode("X", "Y", /*blocksize=*/0, /*with_blocksize=*/false);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                            core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeSpaceToDepth(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorSpaceToDepth, RejectsNonPositiveBlocksize) {
  NodeProto node = MakeSpaceToDepthNode("X", "Y", /*blocksize=*/0);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                            core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeSpaceToDepth(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorSpaceToDepth, RejectsNonRank4Input) {
  NodeProto node = MakeSpaceToDepthNode("X", "Y", /*blocksize=*/2);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(8)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeSpaceToDepth(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorSpaceToDepth, RejectsSpatialDimNotDivisibleByBlocksize) {
  NodeProto node = MakeSpaceToDepthNode("X", "Y", /*blocksize=*/2);
  core::shapes::ShapesContext ctx;
  // H=3 is not divisible by blocksize=2.
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(1),
                                            core::symbolic::SymDim(3), core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeSpaceToDepth(ctx, node),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Squeeze / Unsqueeze shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeSqueezeNode(const std::string &data = "X", const std::string &axes = "A",
                          const std::string &out = "Y", bool with_axes = true) {
  NodeProto node;
  node.set_op_type("Squeeze");
  node.add_input(data);
  if (with_axes) {
    node.add_input(axes);
  }
  node.add_output(out);
  return node;
}

NodeProto MakeUnsqueezeNode(const std::string &data = "X", const std::string &axes = "A",
                            const std::string &out = "Y") {
  NodeProto node;
  node.set_op_type("Unsqueeze");
  node.add_input(data);
  node.add_input(axes);
  node.add_output(out);
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorSqueeze, RemovesExplicitAxes) {
  NodeProto node = MakeSqueezeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(1),
                                            core::symbolic::SymDim(3), core::symbolic::SymDim(1)}));
  ctx.Set("A", MakeShapeInput({1, 3}));

  onnx_shapes::shapes::tensor::ComputeShapeSqueeze(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
}

TEST(OnnxOptimShapesTensorSqueeze, WithoutAxesRemovesConcreteUnitDims) {
  NodeProto node = MakeSqueezeNode("X", "A", "Y", /*with_axes=*/false);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kInt64,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(2),
                                            core::symbolic::SymDim(1), core::symbolic::SymDim(3)}));

  onnx_shapes::shapes::tensor::ComputeShapeSqueeze(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt64);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
}

TEST(OnnxOptimShapesTensorSqueeze, EmptyKnownAxesRemovesConcreteUnitDims) {
  NodeProto node = MakeSqueezeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(2),
                                            core::symbolic::SymDim(1), core::symbolic::SymDim(3),
                                            core::symbolic::SymDim(1)}));
  ctx.Set("A", MakeShapeInput({}));

  onnx_shapes::shapes::tensor::ComputeShapeSqueeze(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
}

TEST(OnnxOptimShapesTensorSqueeze, EmptyShapeOnlyAxesRemovesConcreteUnitDims) {
  NodeProto node = MakeSqueezeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(2),
                                            core::symbolic::SymDim(1), core::symbolic::SymDim(3),
                                            core::symbolic::SymDim(1)}));
  ctx.Set("A",
          core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                    core::symbolic::SymShape{core::symbolic::SymDim(int64_t{0})}));

  onnx_shapes::shapes::tensor::ComputeShapeSqueeze(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
}

TEST(OnnxOptimShapesTensorUnsqueeze, InsertsDimsAtGivenAxes) {
  NodeProto node = MakeUnsqueezeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  ctx.Set("A", MakeShapeInput({0, 2}));

  onnx_shapes::shapes::tensor::ComputeShapeUnsqueeze(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(2),
                                      core::symbolic::SymDim(1), core::symbolic::SymDim(3)}));
}

TEST(OnnxOptimShapesTensorUnsqueeze, RejectsDuplicateAxes) {
  NodeProto node = MakeUnsqueezeNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)}));
  ctx.Set("A", MakeShapeInput({1, 1}));

  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeUnsqueeze(ctx, node),
               std::invalid_argument);
}

// Unsqueeze of a scalar INT64 tensor carrying a ValueAsShape annotation (e.g.
// after Gather(Shape(x), scalar_idx)) must forward the annotation unchanged.
// This is required for the pattern
//   Reshape(x, Concat(Unsqueeze(Gather(Shape(y),1),0), Unsqueeze(Gather(Shape(z),1),0)))
// to resolve the Reshape output shape without introducing undefined symbolic
// dimension names.
TEST(OnnxOptimShapesTensorUnsqueeze, PropagatesValueAsShapeFromScalarData) {
  NodeProto node = MakeUnsqueezeNode();
  core::shapes::ShapesContext ctx;

  // Scalar INT64 tensor representing a single symbolic dimension "D".
  core::symbolic::SymTensor scalar_data(nullptr, core::symbolic::TensorType::kInt64,
                                        core::symbolic::SymShape{});
  scalar_data.SetValueAsShape(core::symbolic::SymShape{core::symbolic::SymDim("D")});
  ctx.Set("X", std::move(scalar_data));
  // axes = [0]
  ctx.Set("A", MakeShapeInput({0}));

  onnx_shapes::shapes::tensor::ComputeShapeUnsqueeze(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt64);
  EXPECT_EQ(ctx.Get("Y").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(1)}));
  // ValueAsShape must be forwarded so downstream Concat can propagate it.
  ASSERT_TRUE(ctx.Get("Y").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y").ValueAsShape(), (core::symbolic::SymShape{core::symbolic::SymDim("D")}));
}

// Same as above but for the Squeeze direction: removing a size-1 axis from a
// 1-D INT64 tensor must not drop the ValueAsShape annotation.
TEST(OnnxOptimShapesTensorSqueeze, PropagatesValueAsShapeWhenRemovingUnitAxis) {
  NodeProto node = MakeSqueezeNode();
  core::shapes::ShapesContext ctx;

  // 1-D INT64 tensor of shape [1] with VAS = ["D"].
  core::symbolic::SymTensor vec_data(nullptr, core::symbolic::TensorType::kInt64,
                                     core::symbolic::SymShape{core::symbolic::SymDim(1)});
  vec_data.SetValueAsShape(core::symbolic::SymShape{core::symbolic::SymDim("D")});
  ctx.Set("X", std::move(vec_data));
  // axes = [0]
  ctx.Set("A", MakeShapeInput({0}));

  onnx_shapes::shapes::tensor::ComputeShapeSqueeze(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt64);
  // Shape after squeezing the single axis is scalar (rank 0).
  EXPECT_EQ(ctx.Get("Y").Shape().Rank(), 0u);
  // ValueAsShape must be forwarded unchanged.
  ASSERT_TRUE(ctx.Get("Y").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y").ValueAsShape(), (core::symbolic::SymShape{core::symbolic::SymDim("D")}));
}

// ---------------------------------------------------------------------------
// NonZero shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeNonZeroNode(const std::string &input = "X", const std::string &out = "Y") {
  NodeProto node;
  node.set_op_type("NonZero");
  node.add_input(input);
  node.add_output(out);
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorNonZero, ProducesRank2Int64WithRankAsFirstDim) {
  NodeProto node = MakeNonZeroNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                  core::symbolic::SymDim(3),
                                                                  core::symbolic::SymDim(4)}));

  onnx_shapes::shapes::tensor::ComputeShapeNonZero(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  const auto &y = ctx.Get("Y");
  EXPECT_EQ(y.Dtype(), core::symbolic::TensorType::kInt64);
  ASSERT_EQ(y.Shape().Rank(), 2u);
  ASSERT_TRUE(y.Shape()[0].IsInt());
  EXPECT_EQ(y.Shape()[0].AsInt(), 3);
  // The number of non-zero elements is a runtime value: must be symbolic.
  EXPECT_FALSE(y.Shape()[1].IsInt());
}

TEST(OnnxOptimShapesTensorNonZero, ScalarInputProducesShapeZeroByNnz) {
  NodeProto node = MakeNonZeroNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kBool,
                                         core::symbolic::SymShape{}));

  onnx_shapes::shapes::tensor::ComputeShapeNonZero(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  const auto &y = ctx.Get("Y");
  EXPECT_EQ(y.Dtype(), core::symbolic::TensorType::kInt64);
  ASSERT_EQ(y.Shape().Rank(), 2u);
  ASSERT_TRUE(y.Shape()[0].IsInt());
  EXPECT_EQ(y.Shape()[0].AsInt(), 0);
  EXPECT_FALSE(y.Shape()[1].IsInt());
}

TEST(OnnxOptimShapesTensorNonZero, RejectsWrongOpType) {
  NodeProto node = MakeNonZeroNode();
  node.set_op_type("Abs");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeNonZero(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorNonZero, RecordsNnzUpperBoundFromInputShape) {
  NodeProto node = MakeNonZeroNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim("N"),
                                                                  core::symbolic::SymDim(4)}));

  onnx_shapes::shapes::tensor::ComputeShapeNonZero(ctx, node);

  // The number of non-zero elements ``nnz`` is upper-bounded by the
  // product of the input dimensions, i.e. ``4*N``.
  EXPECT_EQ(ctx.LessEqualConstraintsSize(), 1u);
  EXPECT_TRUE(ctx.HasLessEqualConstraint("NonZero_Y_nnz", "4*N"));
}

TEST(OnnxOptimShapesTensorNonZero, ScalarInputRecordsNoConstraint) {
  NodeProto node = MakeNonZeroNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kBool,
                                         core::symbolic::SymShape{}));

  onnx_shapes::shapes::tensor::ComputeShapeNonZero(ctx, node);

  EXPECT_EQ(ctx.LessEqualConstraintsSize(), 0u);
}

// ---------------------------------------------------------------------------
// Compress shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeCompressNode(const std::optional<int64_t> &axis = std::nullopt,
                           const std::string &input = "X", const std::string &cond = "C",
                           const std::string &out = "Y") {
  NodeProto node;
  node.set_op_type("Compress");
  node.add_input(input);
  node.add_input(cond);
  node.add_output(out);
  if (axis.has_value()) {
    AddAttribute<int64_t>(node, "axis", *axis);
  }
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorCompress, NoAxisRecordsFlattenedUpperBound) {
  NodeProto node = MakeCompressNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(3),
                                                                  core::symbolic::SymDim("N")}));
  ctx.Set("C", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kBool,
                                         core::symbolic::SymShape{core::symbolic::SymDim("M")}));

  onnx_shapes::shapes::tensor::ComputeShapeCompress(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 1u);
  EXPECT_TRUE(ctx.Get("Y").Shape()[0].IsExpr());
  EXPECT_EQ(ctx.Get("Y").Shape()[0].AsExpr(), "Compress_Y_count");
  EXPECT_EQ(ctx.LessEqualConstraintsSize(), 1u);
  EXPECT_TRUE(ctx.HasLessEqualConstraint("Compress_Y_count", "3*N"));
}

TEST(OnnxOptimShapesTensorCompress, AxisRecordsInputDimUpperBound) {
  NodeProto node = MakeCompressNode(/*axis=*/1);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(3),
                                                                  core::symbolic::SymDim("N")}));
  ctx.Set("C", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kBool,
                                         core::symbolic::SymShape{core::symbolic::SymDim("M")}));

  onnx_shapes::shapes::tensor::ComputeShapeCompress(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 2u);
  EXPECT_EQ(ctx.Get("Y").Shape()[0], core::symbolic::SymDim(3));
  EXPECT_TRUE(ctx.Get("Y").Shape()[1].IsExpr());
  EXPECT_EQ(ctx.Get("Y").Shape()[1].AsExpr(), "Compress_Y_count");
  EXPECT_EQ(ctx.LessEqualConstraintsSize(), 1u);
  EXPECT_TRUE(ctx.HasLessEqualConstraint("Compress_Y_count", "N"));
}

TEST(OnnxOptimShapesTensorCompress, AxisIntegerInputDimRecordsIntegerUpperBound) {
  NodeProto node = MakeCompressNode(/*axis=*/0);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(7),
                                                                  core::symbolic::SymDim("N")}));
  ctx.Set("C", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kBool,
                                         core::symbolic::SymShape{core::symbolic::SymDim(7)}));

  onnx_shapes::shapes::tensor::ComputeShapeCompress(ctx, node);

  EXPECT_TRUE(ctx.HasLessEqualConstraint("Compress_Y_count", "7"));
}

// ---------------------------------------------------------------------------
// Trilu shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeTriluNode(bool with_k = false, const std::string &input = "X",
                        const std::string &k = "K", const std::string &out = "Y") {
  NodeProto node;
  node.set_op_type("Trilu");
  node.add_input(input);
  if (with_k) {
    node.add_input(k);
  }
  node.add_output(out);
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorTrilu, PreservesShapeAndDtypeForMatrix) {
  NodeProto node = MakeTriluNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(4)}));

  onnx_shapes::shapes::tensor::ComputeShapeTrilu(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(4)}));
}

TEST(OnnxOptimShapesTensorTrilu, PreservesBatchedShapeWithKInput) {
  NodeProto node = MakeTriluNode(/*with_k=*/true);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                         core::symbolic::SymShape{core::symbolic::SymDim("B"),
                                                                  core::symbolic::SymDim(5),
                                                                  core::symbolic::SymDim(5)}));
  ctx.Set("K", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                         core::symbolic::SymShape{}));

  onnx_shapes::shapes::tensor::ComputeShapeTrilu(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt64);
  ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 3u);
  EXPECT_TRUE(ctx.Get("Y").Shape()[0].IsExpr());
  EXPECT_EQ(ctx.Get("Y").Shape()[1], core::symbolic::SymDim(5));
  EXPECT_EQ(ctx.Get("Y").Shape()[2], core::symbolic::SymDim(5));
}

TEST(OnnxOptimShapesTensorTrilu, RejectsInputRankLessThanTwo) {
  NodeProto node = MakeTriluNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(3)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeTrilu(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorTrilu, RejectsWrongOpType) {
  NodeProto node = MakeTriluNode();
  node.set_op_type("Abs");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeTrilu(ctx, node), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// ReverseSequence shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeReverseSequenceNode(const std::string &input = "X", const std::string &seq = "S",
                                  const std::string &out = "Y") {
  NodeProto node;
  node.set_op_type("ReverseSequence");
  node.add_input(input);
  node.add_input(seq);
  node.add_output(out);
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorReverseSequence, PreservesShapeAndDtype) {
  NodeProto node = MakeReverseSequenceNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(4)}));
  ctx.Set("S", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                         core::symbolic::SymShape{core::symbolic::SymDim(4)}));

  onnx_shapes::shapes::tensor::ComputeShapeReverseSequence(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(4)}));
}

TEST(OnnxOptimShapesTensorReverseSequence, PreservesRank3Shape) {
  NodeProto node = MakeReverseSequenceNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                         core::symbolic::SymShape{core::symbolic::SymDim("T"),
                                                                  core::symbolic::SymDim("B"),
                                                                  core::symbolic::SymDim(8)}));
  ctx.Set("S", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                         core::symbolic::SymShape{core::symbolic::SymDim("B")}));

  onnx_shapes::shapes::tensor::ComputeShapeReverseSequence(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt64);
  ASSERT_EQ(ctx.Get("Y").Shape().Rank(), 3u);
  EXPECT_EQ(ctx.Get("Y").Shape()[2], core::symbolic::SymDim(8));
}

TEST(OnnxOptimShapesTensorReverseSequence, RejectsInputRankLessThanTwo) {
  NodeProto node = MakeReverseSequenceNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(4)}));
  ctx.Set("S", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                         core::symbolic::SymShape{core::symbolic::SymDim(4)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeReverseSequence(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorReverseSequence, RejectsSequenceLensRankNotOne) {
  NodeProto node = MakeReverseSequenceNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(4)}));
  ctx.Set("S", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kInt64,
                   core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(1)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeReverseSequence(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorReverseSequence, RejectsWrongOpType) {
  NodeProto node = MakeReverseSequenceNode();
  node.set_op_type("Abs");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(2)}));
  ctx.Set("S", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeReverseSequence(ctx, node),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Split — divides ``input`` along ``axis`` into per-output tensors.
// ---------------------------------------------------------------------------

TEST(OnnxOptimShapesTensorSplit, EqualPartsViaNumOutputsAttribute) {
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  node.add_output("Y2");
  AddAttribute<int64_t>(node, "axis", 0);
  AddAttribute<int64_t>(node, "num_outputs", 3);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(6), core::symbolic::SymDim(4)}));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  for (const char *name : {"Y0", "Y1", "Y2"}) {
    ASSERT_TRUE(ctx.Has(name));
    EXPECT_EQ(ctx.Get(name).Dtype(), core::symbolic::TensorType::kFloat);
    EXPECT_EQ(ctx.Get(name).Shape(),
              (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(4)}));
  }
}

TEST(OnnxOptimShapesTensorSplit, UnevenSplitLastChunkSmaller) {
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  node.add_output("Y2");
  node.add_output("Y3");
  AddAttribute<int64_t>(node, "num_outputs", 4);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(7)}));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  EXPECT_EQ(ctx.Get("Y0").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_EQ(ctx.Get("Y1").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_EQ(ctx.Get("Y2").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_EQ(ctx.Get("Y3").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(1)}));
}

TEST(OnnxOptimShapesTensorSplit, LargeDimensionsAndTruncatedOutputCounts) {
  using namespace core::symbolic;
  constexpr auto max_dim = std::numeric_limits<int64_t>::max();
  for (const auto &[dim, count, first, second] : {
           std::tuple{max_dim, int64_t{2}, max_dim / 2 + 1, max_dim / 2},
           std::tuple{max_dim, max_dim, int64_t{1}, int64_t{1}},
           std::tuple{int64_t{0}, max_dim, int64_t{0}, int64_t{0}},
           std::tuple{int64_t{10}, int64_t{3}, int64_t{4}, int64_t{4}},
       }) {
    SCOPED_TRACE(::testing::Message() << "dim=" << dim << ", num_outputs=" << count);
    NodeProto node;
    node.set_op_type("Split");
    node.add_input("X");
    node.add_output("Y0");
    node.add_output("Y1");
    AddAttribute<int64_t>(node, "num_outputs", count);
    core::shapes::ShapesContext ctx;
    ctx.Set("X", SymTensor(nullptr, TensorType::kFloat, SymShape{SymDim(dim)}));

    onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

    EXPECT_EQ(ctx.Get("Y0").Shape(), (SymShape{SymDim(first)}));
    EXPECT_EQ(ctx.Get("Y1").Shape(), (SymShape{SymDim(second)}));
  }
}

TEST(OnnxOptimShapesTensorSplit, NegativeLastChunkLeavesOnlySplitAxisUnknown) {
  using namespace core::symbolic;
  for (const auto &[dim, count] :
       {std::pair{int64_t{5}, int64_t{4}},
        std::pair{std::numeric_limits<int64_t>::max(), (int64_t{1} << 62) + 1}}) {
    SCOPED_TRACE(::testing::Message() << "dim=" << dim << ", num_outputs=" << count);
    NodeProto node;
    node.set_op_type("Split");
    node.add_input("X");
    node.add_output("Y0");
    node.add_output("Y1");
    AddAttribute<int64_t>(node, "axis", -1);
    AddAttribute<int64_t>(node, "num_outputs", count);
    core::shapes::ShapesContext ctx;
    ctx.Set("X", SymTensor(nullptr, TensorType::kFloat, SymShape{SymDim("batch"), SymDim(dim)}));

    onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

    for (const char *name : {"Y0", "Y1"}) {
      const SymTensor &out = ctx.Get(name);
      ASSERT_EQ(out.Shape().Rank(), 2u);
      EXPECT_EQ(out.Dtype(), TensorType::kFloat);
      EXPECT_EQ(out.Shape()[0], SymDim("batch"));
      EXPECT_FALSE(out.Shape()[1].IsInt());
    }
  }
}

TEST(OnnxOptimShapesTensorSplit, NegativeAxisIsResolvedFromRank) {
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  AddAttribute<int64_t>(node, "axis", -1);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(
                   nullptr, core::symbolic::TensorType::kFloat,
                   core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(6)}));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  EXPECT_EQ(ctx.Get("Y0").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(3)}));
  EXPECT_EQ(ctx.Get("Y1").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(3)}));
}

TEST(OnnxOptimShapesTensorSplit, VariablePartsViaSplitAttribute) {
  // Opset 1/2/11 carry ``split`` as an INTS attribute.
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  AddAttribute<int64_t>(node, "axis", 0);
  AddAttribute<std::vector<int64_t>>(node, "split", {2, 4});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(6)}));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  EXPECT_EQ(ctx.Get("Y0").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_EQ(ctx.Get("Y1").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(4)}));
}

TEST(OnnxOptimShapesTensorSplit, RejectsInvalidExplicitSizesForSymbolicAxis) {
  using namespace core::symbolic;
  for (const auto &sizes : {std::vector<int64_t>{-1, 2},
                            std::vector<int64_t>{std::numeric_limits<int64_t>::max(), 1}}) {
    NodeProto node;
    node.set_op_type("Split");
    node.add_input("X");
    node.add_output("Y0");
    node.add_output("Y1");
    AddAttribute<std::vector<int64_t>>(node, "split", sizes);
    core::shapes::ShapesContext ctx;
    ctx.Set("X", SymTensor(nullptr, TensorType::kFloat, SymShape{SymDim("d")}));

    EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node), std::invalid_argument);
  }
}

TEST(OnnxOptimShapesTensorSplit, RejectsAxisOutOfRange) {
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  AddAttribute<int64_t>(node, "axis", 5);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(6)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorSplit, RejectsWrongOpType) {
  NodeProto node;
  node.set_op_type("Abs");
  node.add_input("X");
  node.add_output("Y0");
  core::shapes::ShapesContext ctx;
  ctx.Set("X", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                         core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorSplit, PropagatesValueAsShapeViaSplitAttribute) {
  // ``X = [N, 1, B]`` (value-as-shape) split into ``[2, 1]`` along axis 0 must
  // yield per-output value-as-shape annotations ``[N, 1]`` and ``[B]``.
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  AddAttribute<int64_t>(node, "axis", 0);
  AddAttribute<std::vector<int64_t>>(node, "split", {2, 1});

  core::symbolic::SymTensor x(nullptr, core::symbolic::TensorType::kInt64,
                              core::symbolic::SymShape{core::symbolic::SymDim(3)});
  x.SetValueAsShape(core::symbolic::SymShape{core::symbolic::SymDim("N"), core::symbolic::SymDim(1),
                                             core::symbolic::SymDim("B")});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", std::move(x));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  ASSERT_TRUE(ctx.Has("Y0"));
  ASSERT_TRUE(ctx.Get("Y0").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y0").ValueAsShape(),
            (core::symbolic::SymShape{core::symbolic::SymDim("N"), core::symbolic::SymDim(1)}));

  ASSERT_TRUE(ctx.Has("Y1"));
  ASSERT_TRUE(ctx.Get("Y1").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y1").ValueAsShape(), (core::symbolic::SymShape{core::symbolic::SymDim("B")}));
}

TEST(OnnxOptimShapesTensorSplit, PropagatesValueAsShapeViaNumOutputs) {
  // ``X = [N, B, 1, 2]`` (value-as-shape) split into 2 even chunks along
  // axis 0 must yield value-as-shape ``[N, B]`` and ``[1, 2]``.
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  AddAttribute<int64_t>(node, "axis", 0);
  AddAttribute<int64_t>(node, "num_outputs", 2);

  core::symbolic::SymTensor x(nullptr, core::symbolic::TensorType::kInt64,
                              core::symbolic::SymShape{core::symbolic::SymDim(4)});
  x.SetValueAsShape(core::symbolic::SymShape{core::symbolic::SymDim("N"),
                                             core::symbolic::SymDim("B"), core::symbolic::SymDim(1),
                                             core::symbolic::SymDim(2)});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", std::move(x));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  ASSERT_TRUE(ctx.Get("Y0").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y0").ValueAsShape(),
            (core::symbolic::SymShape{core::symbolic::SymDim("N"), core::symbolic::SymDim("B")}));
  ASSERT_TRUE(ctx.Get("Y1").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y1").ValueAsShape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(2)}));
}

TEST(OnnxOptimShapesTensorSplit, PropagatesValueAsShapeViaNumOutputsWithSymbolicAxis) {
  // The declared input shape has a symbolic axis dim, but the
  // ``ValueAsShape`` is known (5 entries). ``num_outputs=2`` must derive
  // sizes ``[(d+1)/2, d/2] = [3, 2]`` from the VAS rank and slice it
  // accordingly.
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  AddAttribute<int64_t>(node, "axis", 0);
  AddAttribute<int64_t>(node, "num_outputs", 2);

  core::symbolic::SymTensor x(nullptr, core::symbolic::TensorType::kInt64,
                              core::symbolic::SymShape{core::symbolic::SymDim("D")});
  x.SetValueAsShape(core::symbolic::SymShape{
      core::symbolic::SymDim("a"), core::symbolic::SymDim("b"), core::symbolic::SymDim("c"),
      core::symbolic::SymDim(4), core::symbolic::SymDim(5)});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", std::move(x));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  // Y0 takes (5+1)/2 = 3 entries: a, b, c.
  ASSERT_TRUE(ctx.Get("Y0").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y0").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(3)}));
  EXPECT_EQ(ctx.Get("Y0").ValueAsShape(),
            (core::symbolic::SymShape{core::symbolic::SymDim("a"), core::symbolic::SymDim("b"),
                                      core::symbolic::SymDim("c")}));
  // Y1 takes 5/2 = 2 entries: 4, 5.
  ASSERT_TRUE(ctx.Get("Y1").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y1").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim(2)}));
  EXPECT_EQ(ctx.Get("Y1").ValueAsShape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(5)}));
}

TEST(OnnxOptimShapesTensorSplit, PropagatesValueAsShapeViaNumOutputsThreeWayUneven) {
  // ``num_outputs=3`` on a length-7 ``ValueAsShape`` must yield sizes
  // ``[3, 3, 1]`` (chunk = ceil(7/3) = 3; last absorbs the remainder).
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  node.add_output("Y2");
  AddAttribute<int64_t>(node, "axis", 0);
  AddAttribute<int64_t>(node, "num_outputs", 3);

  core::symbolic::SymTensor x(nullptr, core::symbolic::TensorType::kInt64,
                              core::symbolic::SymShape{core::symbolic::SymDim(7)});
  x.SetValueAsShape(core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(2),
                                             core::symbolic::SymDim(3), core::symbolic::SymDim(4),
                                             core::symbolic::SymDim(5), core::symbolic::SymDim(6),
                                             core::symbolic::SymDim(7)});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", std::move(x));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  ASSERT_TRUE(ctx.Get("Y0").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y0").ValueAsShape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(1), core::symbolic::SymDim(2),
                                      core::symbolic::SymDim(3)}));
  ASSERT_TRUE(ctx.Get("Y1").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y1").ValueAsShape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(4), core::symbolic::SymDim(5),
                                      core::symbolic::SymDim(6)}));
  ASSERT_TRUE(ctx.Get("Y2").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y2").ValueAsShape(), (core::symbolic::SymShape{core::symbolic::SymDim(7)}));
}

TEST(OnnxOptimShapesTensorSplit, PropagatesValueAsShapeAcrossUnnamedAndTruncatedOutputs) {
  using namespace core::symbolic;
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("");
  node.add_output("Y1");
  AddAttribute<int64_t>(node, "num_outputs", 3);
  SymTensor x(nullptr, TensorType::kInt64, SymShape{SymDim(5)});
  x.SetValueAsShape(SymShape{SymDim(1), SymDim(2), SymDim(3), SymDim(4), SymDim(5)});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", std::move(x));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  ASSERT_TRUE(ctx.Get("Y1").HasValueAsShape());
  EXPECT_EQ(ctx.Get("Y1").ValueAsShape(), (SymShape{SymDim(3), SymDim(4)}));
}

TEST(OnnxOptimShapesTensorSplit, DoesNotSliceMismatchedValueAsShape) {
  using namespace core::symbolic;
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  AddAttribute<std::vector<int64_t>>(node, "split", {2, 2});
  SymTensor x(nullptr, TensorType::kInt64, SymShape{SymDim(4)});
  x.SetValueAsShape(SymShape{SymDim(1), SymDim(2), SymDim(3)});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", std::move(x));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  for (const char *name : {"Y0", "Y1"}) {
    const SymTensor &out = ctx.Get(name);
    EXPECT_EQ(out.Shape(), (SymShape{SymDim(2)}));
    EXPECT_FALSE(out.HasValueAsShape());
  }
}

TEST(OnnxOptimShapesTensorSplit, DoesNotPropagateValueAsShapeAlongNonZeroAxis) {
  // ``X`` is rank 2 and ``axis != 0``; even when it carries a value-as-shape
  // we do not slice it (the annotation only makes sense along axis 0).
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  AddAttribute<int64_t>(node, "axis", 1);
  AddAttribute<std::vector<int64_t>>(node, "split", {2, 2});

  core::symbolic::SymTensor x(
      nullptr, core::symbolic::TensorType::kInt64,
      core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(4)});
  // A value-as-shape on a rank-2 tensor isn't meaningful but the propagation
  // must still refuse to slice it.
  x.SetValueAsShape(
      core::symbolic::SymShape{core::symbolic::SymDim("a"), core::symbolic::SymDim("b"),
                               core::symbolic::SymDim("c"), core::symbolic::SymDim("d")});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", std::move(x));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  EXPECT_FALSE(ctx.Get("Y0").HasValueAsShape());
  EXPECT_FALSE(ctx.Get("Y1").HasValueAsShape());
}

TEST(OnnxOptimShapesTensorSplit, SymbolicAxisDimViaNumOutputsTwo) {
  // ``X`` has a purely symbolic axis dim ``d`` and no ``ValueAsShape``.
  // ``num_outputs=2`` must derive symbolic sizes ``[(d+1)/2, d/2]``.
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  AddAttribute<int64_t>(node, "axis", 0);
  AddAttribute<int64_t>(node, "num_outputs", 2);

  core::symbolic::SymTensor x(nullptr, core::symbolic::TensorType::kFloat,
                              core::symbolic::SymShape{core::symbolic::SymDim("d")});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", std::move(x));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  EXPECT_EQ(ctx.Get("Y0").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim("(1+d)//2")}));
  EXPECT_EQ(ctx.Get("Y1").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim("d//2")}));
  EXPECT_FALSE(ctx.Get("Y0").HasValueAsShape());
  EXPECT_FALSE(ctx.Get("Y1").HasValueAsShape());
}

TEST(OnnxOptimShapesTensorSplit, SymbolicAxisDimViaNumOutputsThree) {
  // ``num_outputs=3`` with symbolic ``d`` yields ``[(d+2)//3, (d+2)//3,
  // d - 2*((d+2)//3)]`` for the per-output axis dims (after canonical
  // alphabetical reordering by ``simplify_expression``).
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  node.add_output("Y2");
  AddAttribute<int64_t>(node, "axis", 0);
  AddAttribute<int64_t>(node, "num_outputs", 3);

  core::symbolic::SymTensor x(nullptr, core::symbolic::TensorType::kFloat,
                              core::symbolic::SymShape{core::symbolic::SymDim("d")});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", std::move(x));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  EXPECT_EQ(ctx.Get("Y0").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim("(2+d)//3")}));
  EXPECT_EQ(ctx.Get("Y1").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim("(2+d)//3")}));
  EXPECT_EQ(ctx.Get("Y2").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim("d-2*((2+d)//3)")}));
}

TEST(OnnxOptimShapesTensorSplit, SymbolicAxisDimWithTruncatedOutputCount) {
  using namespace core::symbolic;
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  AddAttribute<int64_t>(node, "num_outputs", 3);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", SymTensor(nullptr, TensorType::kFloat, SymShape{SymDim("d")}));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  EXPECT_EQ(ctx.Get("Y0").Shape(), (SymShape{SymDim("(2+d)//3")}));
  EXPECT_EQ(ctx.Get("Y1").Shape(), (SymShape{SymDim("(2+d)//3")}));
}

TEST(OnnxOptimShapesTensorSplit, SymbolicAxisDimViaOutputCountNoNumOutputs) {
  // Older opsets: no ``split`` and no ``num_outputs`` — the per-output count
  // comes from the declared number of outputs. Symbolic ``d`` still yields
  // chunking expressions rather than fresh placeholders.
  NodeProto node;
  node.set_op_type("Split");
  node.add_input("X");
  node.add_output("Y0");
  node.add_output("Y1");
  AddAttribute<int64_t>(node, "axis", 0);

  core::symbolic::SymTensor x(nullptr, core::symbolic::TensorType::kFloat,
                              core::symbolic::SymShape{core::symbolic::SymDim("d")});
  core::shapes::ShapesContext ctx;
  ctx.Set("X", std::move(x));

  onnx_shapes::shapes::tensor::ComputeShapeSplit(ctx, node);

  EXPECT_EQ(ctx.Get("Y0").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim("(1+d)//2")}));
  EXPECT_EQ(ctx.Get("Y1").Shape(), (core::symbolic::SymShape{core::symbolic::SymDim("d//2")}));
}

// ---------------------------------------------------------------------------
// TensorScatter shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeTensorScatterNode(bool with_write_indices = true) {
  NodeProto node;
  node.set_op_type("TensorScatter");
  node.add_input("past_cache");
  node.add_input("update");
  if (with_write_indices) {
    node.add_input("write_indices");
  }
  node.add_output("present_cache");
  return node;
}

} // namespace

TEST(OnnxOptimShapesTensorTensorScatter, PreservesPastCacheShapeAndDtype) {
  NodeProto node = MakeTensorScatterNode();
  core::shapes::ShapesContext ctx;
  ctx.Set("past_cache",
          core::symbolic::SymTensor(
              nullptr, core::symbolic::TensorType::kFloat,
              core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(1),
                                       core::symbolic::SymDim(4), core::symbolic::SymDim(5)}));
  ctx.Set("update",
          core::symbolic::SymTensor(
              nullptr, core::symbolic::TensorType::kFloat,
              core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(1),
                                       core::symbolic::SymDim(1), core::symbolic::SymDim(5)}));
  ctx.Set("write_indices",
          core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64,
                                    core::symbolic::SymShape{core::symbolic::SymDim(2)}));

  onnx_shapes::shapes::tensor::ComputeShapeTensorScatter(ctx, node);

  ASSERT_TRUE(ctx.Has("present_cache"));
  EXPECT_EQ(ctx.Get("present_cache").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("present_cache").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(1),
                                      core::symbolic::SymDim(4), core::symbolic::SymDim(5)}));
}

TEST(OnnxOptimShapesTensorTensorScatter, AcceptsMissingWriteIndices) {
  NodeProto node = MakeTensorScatterNode(/*with_write_indices=*/false);
  core::shapes::ShapesContext ctx;
  ctx.Set("past_cache",
          core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt32,
                                    core::symbolic::SymShape{core::symbolic::SymDim(3),
                                                             core::symbolic::SymDim(4),
                                                             core::symbolic::SymDim(5)}));
  ctx.Set("update", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt32,
                                              core::symbolic::SymShape{core::symbolic::SymDim(3),
                                                                       core::symbolic::SymDim(2),
                                                                       core::symbolic::SymDim(5)}));

  onnx_shapes::shapes::tensor::ComputeShapeTensorScatter(ctx, node);

  ASSERT_TRUE(ctx.Has("present_cache"));
  EXPECT_EQ(ctx.Get("present_cache").Dtype(), core::symbolic::TensorType::kInt32);
  EXPECT_EQ(ctx.Get("present_cache").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(3), core::symbolic::SymDim(4),
                                      core::symbolic::SymDim(5)}));
}

TEST(OnnxOptimShapesTensorTensorScatter, RejectsRankMismatch) {
  NodeProto node = MakeTensorScatterNode(/*with_write_indices=*/false);
  core::shapes::ShapesContext ctx;
  ctx.Set("past_cache",
          core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                    core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                             core::symbolic::SymDim(4),
                                                             core::symbolic::SymDim(5)}));
  ctx.Set("update", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                              core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                       core::symbolic::SymDim(5)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeTensorScatter(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorTensorScatter, RejectsBatchAxis) {
  NodeProto node = MakeTensorScatterNode(/*with_write_indices=*/false);
  AttributeProto *attr = node.add_attribute();
  attr->set_name("axis");
  attr->set_type(AttributeProto::INT);
  attr->set_i(0);
  core::shapes::ShapesContext ctx;
  ctx.Set("past_cache",
          core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                    core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                             core::symbolic::SymDim(4),
                                                             core::symbolic::SymDim(5)}));
  ctx.Set("update", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                              core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                       core::symbolic::SymDim(4),
                                                                       core::symbolic::SymDim(5)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeTensorScatter(ctx, node),
               std::invalid_argument);
}

TEST(OnnxOptimShapesTensorTensorScatter, RejectsWrongOpType) {
  NodeProto node = MakeTensorScatterNode(/*with_write_indices=*/false);
  node.set_op_type("Abs");
  core::shapes::ShapesContext ctx;
  ctx.Set("past_cache",
          core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                    core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                             core::symbolic::SymDim(4),
                                                             core::symbolic::SymDim(5)}));
  ctx.Set("update", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                              core::symbolic::SymShape{core::symbolic::SymDim(2),
                                                                       core::symbolic::SymDim(4),
                                                                       core::symbolic::SymDim(5)}));
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeTensorScatter(ctx, node),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// OneHot shape-inference tests
// ---------------------------------------------------------------------------

namespace {

NodeProto MakeOneHotNode(bool set_axis = false, int64_t axis = -1) {
  NodeProto node;
  node.set_op_type("OneHot");
  node.add_input("indices");
  node.add_input("depth");
  node.add_input("values");
  node.add_output("Y");
  if (set_axis) {
    AttributeProto *attr = node.add_attribute();
    attr->set_name("axis");
    attr->set_type(AttributeProto::INT);
    attr->set_i(axis);
  }
  return node;
}

void SeedOneHotInputs(core::shapes::ShapesContext &ctx,
                      const core::symbolic::SymShape &indices_shape,
                      core::symbolic::TensorType values_dtype, std::optional<int64_t> depth_value) {
  ctx.Set("indices",
          core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kInt64, indices_shape));
  core::symbolic::SymTensor depth(nullptr, core::symbolic::TensorType::kInt64,
                                  core::symbolic::SymShape{});
  if (depth_value.has_value()) {
    depth.SetValueAsShape(core::symbolic::SymShape{core::symbolic::SymDim(*depth_value)});
  }
  ctx.Set("depth", std::move(depth));
  ctx.Set("values", core::symbolic::SymTensor(nullptr, values_dtype,
                                              core::symbolic::SymShape{core::symbolic::SymDim(2)}));
}

} // namespace

TEST(OnnxOptimShapesTensorOneHot, AppendsDepthDimWithDefaultAxis) {
  NodeProto node = MakeOneHotNode();
  core::shapes::ShapesContext ctx;
  SeedOneHotInputs(ctx,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3)},
                   core::symbolic::TensorType::kFloat, /*depth_value=*/5);

  onnx_shapes::shapes::tensor::ComputeShapeOneHot(ctx, node);

  ASSERT_TRUE(ctx.Has("Y"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(3),
                                      core::symbolic::SymDim(5)}));
}

TEST(OnnxOptimShapesTensorOneHot, InsertsDepthAtExplicitAxis) {
  NodeProto node = MakeOneHotNode(/*set_axis=*/true, /*axis=*/1);
  core::shapes::ShapesContext ctx;
  SeedOneHotInputs(ctx,
                   core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(2)},
                   core::symbolic::TensorType::kInt32, /*depth_value=*/10);

  onnx_shapes::shapes::tensor::ComputeShapeOneHot(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Dtype(), core::symbolic::TensorType::kInt32);
  EXPECT_EQ(ctx.Get("Y").Shape(),
            (core::symbolic::SymShape{core::symbolic::SymDim(2), core::symbolic::SymDim(10),
                                      core::symbolic::SymDim(2)}));
}

TEST(OnnxOptimShapesTensorOneHot, UsesSymbolicDimWhenDepthUnknown) {
  NodeProto node = MakeOneHotNode();
  core::shapes::ShapesContext ctx;
  SeedOneHotInputs(ctx, core::symbolic::SymShape{core::symbolic::SymDim(3)},
                   core::symbolic::TensorType::kFloat, /*depth_value=*/std::nullopt);

  onnx_shapes::shapes::tensor::ComputeShapeOneHot(ctx, node);

  const auto &out = ctx.Get("Y").Shape();
  ASSERT_EQ(out.Rank(), 2u);
  EXPECT_EQ(out[0], core::symbolic::SymDim(3));
  EXPECT_TRUE(out[1].IsExpr());
}

TEST(OnnxOptimShapesTensorOneHot, RejectsAxisOutOfRange) {
  NodeProto node = MakeOneHotNode(/*set_axis=*/true, /*axis=*/5);
  core::shapes::ShapesContext ctx;
  SeedOneHotInputs(ctx, core::symbolic::SymShape{core::symbolic::SymDim(2)},
                   core::symbolic::TensorType::kFloat, /*depth_value=*/3);
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeOneHot(ctx, node), std::invalid_argument);
}

TEST(OnnxOptimShapesTensorOneHot, RejectsWrongOpType) {
  NodeProto node = MakeOneHotNode();
  node.set_op_type("NotOneHot");
  core::shapes::ShapesContext ctx;
  SeedOneHotInputs(ctx, core::symbolic::SymShape{core::symbolic::SymDim(2)},
                   core::symbolic::TensorType::kFloat, /*depth_value=*/3);
  EXPECT_THROW(onnx_shapes::shapes::tensor::ComputeShapeOneHot(ctx, node), std::invalid_argument);
}

namespace {

NodeProto PackingNode(bool unpack, int64_t bits = 3) {
  NodeProto node;
  node.set_op_type(unpack ? "Unpack" : "Pack");
  node.add_input("X");
  if (unpack) {
    node.add_input("count");
  }
  node.add_output("Y");
  if (bits != 0) {
    AddAttribute<int64_t>(node, "bits", bits);
  }
  return node;
}

void SetPackingCount(core::shapes::ShapesContext &ctx, core::symbolic::SymDim value) {
  core::symbolic::SymTensor count(nullptr, core::symbolic::TensorType::kInt64, {});
  count.SetValueAsShape({std::move(value)});
  ctx.Set("count", std::move(count));
}

} // namespace

TEST(OnnxOptimShapesPackUnpack, BitsAxesStorageAndTrimming) {
  using core::symbolic::SymTensor;
  using core::symbolic::TensorType;
  for (int64_t bits = 1; bits <= 8; ++bits) {
    for (bool wide : {false, true}) {
      for (int64_t axis : {int64_t{0}, int64_t{-3}}) {
        auto pack = PackingNode(false, bits);
        AddAttribute<int64_t>(pack, "axis", axis);
        if (wide) {
          AddAttribute<int64_t>(pack, "output_type", TensorProto::UINT32);
        }
        core::shapes::ShapesContext ctx;
        ctx.Set("X", SymTensor(nullptr, TensorType::kUint8, {11, "batch", int64_t{0}}));
        ctx.ComputeShapeNode(pack);
        const auto &packed = ctx.Get("Y");
        const int64_t words = (11 * bits + (wide ? 31 : 7)) / (wide ? 32 : 8);
        ASSERT_EQ(packed.Shape()[0].AsInt(), words);
        EXPECT_EQ(packed.Shape()[1].AsExpr(), "batch");
        EXPECT_EQ(packed.Shape()[2].AsInt(), 0);
        EXPECT_EQ(packed.Dtype(), wide ? TensorType::kUint32 : TensorType::kUint8);

        auto unpack = PackingNode(true, bits);
        AddAttribute<int64_t>(unpack, "axis", axis);
        ctx.Set("X", SymTensor(packed));
        ctx.Remove("Y");
        SetPackingCount(ctx, 11);
        ctx.ComputeShapeNode(unpack);
        EXPECT_EQ(ctx.Get("Y").Shape()[0].AsInt(), 11);
        EXPECT_EQ(ctx.Get("Y").Dtype(), TensorType::kUint8);
        ctx.Remove("Y");
        SetPackingCount(ctx, int64_t{0});
        EXPECT_THROW(ctx.ComputeShapeNode(unpack), std::invalid_argument);
      }
    }
  }
}

TEST(OnnxOptimShapesPackUnpack, GroupedPackingAndOverflowBoundaries) {
  using core::symbolic::SymTensor;
  using core::symbolic::TensorType;
  for (const auto &[radix, group, width] : std::vector<std::tuple<int64_t, int64_t, int64_t>>{
           {3, 5, 8}, {10, 3, 10}, {256, 7, 56}, {2, 62, 62}}) {
    for (const int64_t count :
         {int64_t{0}, int64_t{1}, int64_t{11}, std::numeric_limits<int64_t>::max()}) {
      for (bool wide : {false, true}) {
        auto node = PackingNode(false, 0);
        AddAttribute<int64_t>(node, "radix", radix);
        AddAttribute<int64_t>(node, "group_size", group);
        AddAttribute<int64_t>(node, "output_type", wide ? TensorProto::UINT32 : TensorProto::UINT8);
        core::shapes::ShapesContext ctx;
        ctx.Set("X", SymTensor(nullptr, TensorType::kUint8, {int64_t{0}, count}));
        ctx.ComputeShapeNode(node);
        const int64_t groups = count / group + (count % group != 0);
        const int64_t word_bits = wide ? 32 : 8;
        const int64_t expected = (groups / word_bits) * width +
                                 ((groups % word_bits) * width + word_bits - 1) / word_bits;
        EXPECT_EQ(ctx.Get("Y").Shape()[1].AsInt(), expected);
        EXPECT_EQ(ctx.Get("Y").Shape()[0].AsInt(), 0);
        auto unpack = PackingNode(true, 0);
        AddAttribute<int64_t>(unpack, "radix", radix);
        AddAttribute<int64_t>(unpack, "group_size", group);
        ctx.Set("X", SymTensor(ctx.Get("Y")));
        ctx.Remove("Y");
        SetPackingCount(ctx, count);
        ctx.ComputeShapeNode(unpack);
        EXPECT_EQ(ctx.Get("Y").Shape()[1].AsInt(), count);
      }
    }
  }
  auto node = PackingNode(false, 8);
  core::shapes::ShapesContext ctx;
  ctx.Set("X", SymTensor(nullptr, TensorType::kUint8,
                         {int64_t{0}, std::numeric_limits<int64_t>::max()}));
  ctx.ComputeShapeNode(node);
  EXPECT_EQ(ctx.Get("Y").Shape()[1].AsInt(), std::numeric_limits<int64_t>::max());
  for (const int64_t group : {int64_t{2}, int64_t{6}}) {
    for (bool unpack : {false, true}) {
      auto overflow = PackingNode(unpack, 0);
      AddAttribute<int64_t>(overflow, "radix", 256);
      AddAttribute<int64_t>(overflow, "group_size", group);
      ctx.Remove("Y");
      SetPackingCount(ctx, std::numeric_limits<int64_t>::max());
      EXPECT_THROW(ctx.ComputeShapeNode(overflow), std::invalid_argument);
    }
  }
}

TEST(OnnxOptimShapesPackUnpack, SymbolicPackingPreservesExpressionsAndNonaxisDimensions) {
  using core::symbolic::SymTensor;
  using core::symbolic::TensorType;
  for (bool grouped : {false, true}) {
    auto node = PackingNode(false, grouped ? 0 : 3);
    if (grouped) {
      AddAttribute<int64_t>(node, "radix", 10);
      AddAttribute<int64_t>(node, "group_size", 3);
    }
    core::shapes::ShapesContext ctx;
    ctx.Set("X", SymTensor(nullptr, TensorType::kUint8, {"batch", int64_t{0}, "N"}));
    ctx.ComputeShapeNode(node);
    const auto &shape = ctx.Get("Y").Shape();
    EXPECT_EQ(shape[0].AsExpr(), "batch");
    EXPECT_EQ(shape[1].AsInt(), 0);
    ASSERT_TRUE(shape[2].IsExpr());
    for (const int64_t count :
         {int64_t{0}, int64_t{1}, int64_t{19}, std::numeric_limits<int64_t>::max()}) {
      const int64_t groups = grouped ? count / 3 + (count % 3 != 0) : count;
      const int64_t width = grouped ? 10 : 3;
      const int64_t expected = (groups / 8) * width + ((groups % 8) * width + 7) / 8;
      EXPECT_EQ(core::expressions::evaluate_expression(shape[2].AsExpr(), {{"N", count}}),
                expected);
    }
  }
  core::shapes::ShapesContext ctx;
  ctx.Set("X", SymTensor(nullptr, TensorType::kUint8, {"N"}));
  ctx.ComputeShapeNode(PackingNode(false, 8));
  EXPECT_EQ(ctx.Get("Y").Shape()[0].AsExpr(), "N");
}

TEST(OnnxOptimShapesPackUnpack, SymbolicUnknownAndDataBackedCount) {
  using core::symbolic::SymTensor;
  using core::symbolic::TensorType;
  core::shapes::ShapesContext ctx;
  ctx.Set("X", SymTensor(nullptr, TensorType::kUint32, {"batch", 2}));
  const auto node = PackingNode(true);
  SetPackingCount(ctx, "count_symbol");
  ctx.ComputeShapeNode(node);
  EXPECT_EQ(ctx.Get("Y").Shape()[1].AsExpr(), "count_symbol");
  ctx.Remove("Y");
  ctx.Set("count", SymTensor(nullptr, TensorType::kInt64, {}));
  ctx.ComputeShapeNode(node);
  EXPECT_TRUE(ctx.Get("Y").Shape()[1].IsExpr());
  ctx.Remove("Y");
  int64_t count = 11;
  ctx.Set("count", SymTensor(&count, TensorType::kInt64, {}));
  ctx.ComputeShapeNode(node);
  EXPECT_EQ(ctx.Get("Y").Shape()[1].AsInt(), 11);
  ctx.Remove("Y");
  count = -1;
  EXPECT_THROW(ctx.ComputeShapeNode(node), std::invalid_argument);
  ctx.Remove("Y");
  ctx.Set("X", SymTensor(nullptr, TensorType::kUint8, {"N"}));
  ctx.Set("count", SymTensor(nullptr, TensorType::kInt64, {}));
  ctx.ComputeShapeNode(PackingNode(true, 8));
  EXPECT_EQ(ctx.Get("Y").Shape()[0].AsExpr(), "N");
}

TEST(OnnxOptimShapesPackUnpack, DynamicCountUsesSafeExpressionIdentifier) {
  using core::symbolic::SymTensor;
  using core::symbolic::TensorType;
  for (const char *count_name : {"count", "x+y", "name.with.dot", "z//2"}) {
    core::shapes::ShapesContext ctx;
    ctx.Set("X", SymTensor(nullptr, TensorType::kUint8, {2}));
    ctx.Set(count_name, SymTensor(nullptr, TensorType::kInt64, {}));
    for (const char *output_name : {"0*", "second"}) {
      NodeProto unpack;
      unpack.set_op_type("Unpack");
      unpack.add_input("X");
      unpack.add_input(count_name);
      unpack.add_output(output_name);
      AddAttribute<int64_t>(unpack, "bits", 3);
      ctx.ComputeShapeNode(unpack);
    }
    const auto symbol = ctx.Get("0*").Shape()[0];
    ASSERT_TRUE(symbol.IsExpr());
    EXPECT_EQ(ctx.Get("second").Shape()[0], symbol);
    EXPECT_TRUE(std::holds_alternative<std::string>(
        core::expressions::simplify_expression(symbol.AsExpr())));
    EXPECT_EQ(core::expressions::evaluate_expression(symbol.AsExpr(), {{symbol.AsExpr(), 5}}), 5);
    for (const char *op : {"Identity", "Shape", "Size"}) {
      NodeProto consumer;
      consumer.set_op_type(op);
      consumer.add_input("0*");
      consumer.add_output(op);
      ctx.ComputeShapeNode(consumer);
    }
    EXPECT_EQ(ctx.Get("Identity").Shape()[0], symbol);
    ASSERT_TRUE(ctx.Get("Shape").HasValueAsShape());
    EXPECT_EQ(ctx.Get("Shape").ValueAsShape()[0], symbol);
    EXPECT_FALSE(ctx.Get("Size").HasValueAsShape());
  }
}

TEST(OnnxOptimShapesPackUnpack, ValidatesAllAttributesBeforeEmptyOutput) {
  using core::symbolic::SymTensor;
  using core::symbolic::TensorType;
  std::vector<NodeProto> invalid;
  for (int64_t bits : {int64_t{-1}, int64_t{0}, int64_t{9}}) {
    invalid.push_back(PackingNode(false, bits));
  }
  for (const auto &[radix, group] :
       std::vector<std::pair<int64_t, int64_t>>{{1, 1},
                                                {257, 1},
                                                {2, 0},
                                                {2, -1},
                                                {2, 63},
                                                {256, 8},
                                                {2, std::numeric_limits<int64_t>::max()}}) {
    auto node = PackingNode(false, 0);
    AddAttribute<int64_t>(node, "radix", radix);
    AddAttribute<int64_t>(node, "group_size", group);
    invalid.push_back(std::move(node));
  }
  auto mixed = PackingNode(false);
  AddAttribute<int64_t>(mixed, "radix", 3);
  AddAttribute<int64_t>(mixed, "group_size", 5);
  invalid.push_back(std::move(mixed));
  auto missing_group = PackingNode(false, 0);
  AddAttribute<int64_t>(missing_group, "radix", 3);
  invalid.push_back(std::move(missing_group));
  for (const char *name : {"axis", "output_type", "bits"}) {
    auto node = PackingNode(false, 0);
    if (std::string(name) != "bits") {
      AddAttribute<int64_t>(node, "bits", 3);
    }
    AddAttribute<std::string>(node, name, "invalid");
    invalid.push_back(std::move(node));
  }
  auto bad_axis = PackingNode(false);
  AddAttribute<int64_t>(bad_axis, "axis", std::numeric_limits<int64_t>::min());
  invalid.push_back(std::move(bad_axis));
  auto bad_type = PackingNode(false);
  AddAttribute<int64_t>(bad_type, "output_type", TensorProto::INT8);
  invalid.push_back(std::move(bad_type));
  for (const auto &node : invalid) {
    core::shapes::ShapesContext ctx;
    ctx.Set("X", SymTensor(nullptr, TensorType::kUint8, {int64_t{0}, int64_t{0}}));
    EXPECT_THROW(ctx.ComputeShapeNode(node), std::invalid_argument);
  }
}

TEST(OnnxOptimShapesPackUnpack, RejectsInvalidInputsEvenWithZeroDimensions) {
  using core::symbolic::SymDim;
  using core::symbolic::SymShape;
  using core::symbolic::SymTensor;
  using core::symbolic::TensorType;
  for (bool unpack : {false, true}) {
    const auto node = PackingNode(unpack);
    for (const SymShape &shape : {SymShape{}, SymShape{int64_t{0}, -1}}) {
      core::shapes::ShapesContext ctx;
      ctx.Set("X", SymTensor(nullptr, TensorType::kUint8, shape));
      SetPackingCount(ctx, int64_t{0});
      EXPECT_THROW(ctx.ComputeShapeNode(node), std::invalid_argument);
    }
    core::shapes::ShapesContext ctx;
    ctx.Set("X", SymTensor(nullptr, TensorType::kInt8, {int64_t{0}, int64_t{0}}));
    SetPackingCount(ctx, int64_t{0});
    EXPECT_THROW(ctx.ComputeShapeNode(node), std::invalid_argument);
  }
  const auto node = PackingNode(true);
  for (const SymTensor &count :
       {SymTensor(nullptr, TensorType::kInt64, {1}), SymTensor(nullptr, TensorType::kUint64, {})}) {
    core::shapes::ShapesContext ctx;
    ctx.Set("X", SymTensor(nullptr, TensorType::kUint8, {int64_t{0}, int64_t{0}}));
    ctx.Set("count", SymTensor(count));
    EXPECT_THROW(ctx.ComputeShapeNode(node), std::invalid_argument);
  }
  for (const SymShape &values : {SymShape{}, SymShape{1, 2}, SymShape{-1}, SymShape{1}}) {
    core::shapes::ShapesContext ctx;
    ctx.Set("X", SymTensor(nullptr, TensorType::kUint8, {int64_t{0}, int64_t{0}}));
    SymTensor count(nullptr, TensorType::kInt64, {});
    count.SetValueAsShape(values);
    ctx.Set("count", std::move(count));
    EXPECT_THROW(ctx.ComputeShapeNode(node), std::invalid_argument);
  }
}

TEST(OnnxOptimShapesPackUnpack, GraphBuilderPropagatesSymbolicCountAndIncrementalCleanup) {
  using core::symbolic::TensorType;
  core::builder::GraphBuilder builder("packing", {}, {{"", 29}});
  builder.MakeInput("X", TensorType::kUint8, {"batch", "N"});
  TensorProto index;
  index.set_name("index");
  index.set_data_type(TensorProto::INT64);
  index.add_int64_data(1);
  builder.MakeInitializer(index);
  builder.MakeNode("Shape", {"X"}, {"shape"});
  builder.MakeNode("Gather", {"shape", "index"}, {"count"});
  ASSERT_TRUE(builder.GetShape("count").HasValueAsShape());
  auto pack = PackingNode(false);
  builder.MakeNode("Pack", {"X"}, {"packed"}, "", "", pack.attribute());
  auto unpack = PackingNode(true);
  builder.MakeNode("Unpack", {"packed", "count"}, {"unpacked"}, "", "", unpack.attribute());
  builder.MakeNode("Identity", {"unpacked"}, {"forwarded"});
  builder.MakeNode("Identity", {"forwarded"}, {"Y"});
  builder.MakeOutput("Y");
  EXPECT_EQ(builder.GetShape("Y").Shape()[0].AsExpr(), "batch");
  EXPECT_EQ(builder.GetShape("Y").Shape()[1].AsExpr(), "N");
  EXPECT_EQ(builder.GetShape("packed").Dtype(), TensorType::kUint8);
  EXPECT_EQ(builder.RemoveIdentityNodes(), 1u);
  EXPECT_EQ(builder.GetShape("Y").Shape()[1].AsExpr(), "N");
  EXPECT_EQ(builder.GetShape("Y").Dtype(), TensorType::kUint8);
  EXPECT_EQ(builder.GetShape("X").Shape()[1].AsExpr(), "N");
}

} // namespace Test
