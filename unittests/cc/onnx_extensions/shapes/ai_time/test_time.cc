// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_extensions/shapes/shapes/ai_time/shape_time.h"
#include <gtest/gtest.h>
#include <limits>

using namespace ONNX_LIGHT_NAMESPACE;
using namespace ONNX_LIGHT_NAMESPACE::core::symbolic;
using ONNX_LIGHT_NAMESPACE::core::shapes::ShapesContext;
using ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::ai_time::ComputeShapeTime;

TEST(TimeShape, BroadcastAndTypeRules) {
  ShapesContext ctx;
  ctx.Set("a", SymTensor(nullptr, TensorType::kTimestamp, {SymDim(2), SymDim(1)}));
  ctx.Set("b", SymTensor(nullptr, TensorType::kDuration, {SymDim(3)}));
  NodeProto node;
  node.set_domain("ai.time");
  node.set_op_type("Sub");
  node.add_input("a");
  node.add_input("b");
  node.add_output("out");
  ComputeShapeTime(ctx, node);
  EXPECT_EQ(ctx.Get("out").Dtype(), TensorType::kTimestamp);
  EXPECT_EQ(ctx.Get("out").Shape(), SymShape({SymDim(2), SymDim(3)}));
  ctx.Set("b", SymTensor(nullptr, TensorType::kTimestamp, {SymDim(3)}));
  ComputeShapeTime(ctx, node);
  EXPECT_EQ(ctx.Get("out").Dtype(), TensorType::kDuration);
  ctx.Set("a", SymTensor(nullptr, TensorType::kDuration, {}));
  EXPECT_THROW(ComputeShapeTime(ctx, node), std::invalid_argument);
  ctx.Set("a", SymTensor(nullptr, TensorType::kTimestamp, {}));
  node.set_op_type("Add");
  EXPECT_THROW(ComputeShapeTime(ctx, node), std::invalid_argument);
}

TEST(TimeShape, CastRejectsOutOfRangeAttribute) {
  ShapesContext ctx;
  ctx.Set("a", SymTensor(nullptr, TensorType::kInt64, {}));
  NodeProto node;
  node.set_domain("ai.time");
  node.set_op_type("Cast");
  node.add_input("a");
  node.add_output("out");
  auto *to = node.add_attribute();
  to->set_name("to");
  to->set_type(AttributeProto::INT);
  to->set_i(TensorProto::TIMESTAMP);
  ComputeShapeTime(ctx, node);
  EXPECT_EQ(ctx.Get("out").Dtype(), TensorType::kTimestamp);
  ShapesContext unknown;
  for (const int64_t invalid :
       {std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max(),
        (int64_t{1} << 32) + TensorProto::INT64, (int64_t{1} << 32) + TensorProto::TIMESTAMP,
        (int64_t{1} << 32) + TensorProto::DURATION, -(int64_t{1} << 32) + TensorProto::INT64,
        -(int64_t{1} << 32) + TensorProto::TIMESTAMP,
        -(int64_t{1} << 32) + TensorProto::DURATION}) {
    to->set_i(invalid);
    EXPECT_THROW(ComputeShapeTime(ctx, node), std::invalid_argument) << invalid;
    EXPECT_THROW(ComputeShapeTime(unknown, node), std::invalid_argument) << invalid;
  }
  to->set_i(TensorProto::TIMESTAMP);
  to->set_type(AttributeProto::STRING);
  EXPECT_THROW(ComputeShapeTime(ctx, node), std::invalid_argument);
}

TEST(TimeShape, ReductionAxesAreNotSilentlyOmitted) {
  ShapesContext ctx;
  ctx.Set("a", SymTensor(nullptr, TensorType::kDuration, {SymDim(2)}));
  NodeProto node;
  node.set_domain("ai.time");
  node.set_op_type("ReduceSum");
  node.add_input("a");
  node.add_input("axes");
  node.add_output("out");
  EXPECT_THROW(ComputeShapeTime(ctx, node), std::out_of_range);
  ctx.Set("axes", SymTensor(nullptr, TensorType::kDuration, {SymDim(int64_t{0})}));
  EXPECT_THROW(ComputeShapeTime(ctx, node), std::invalid_argument);
  ctx.Set("axes", SymTensor(nullptr, TensorType::kInt64, {}));
  EXPECT_THROW(ComputeShapeTime(ctx, node), std::invalid_argument);
}
