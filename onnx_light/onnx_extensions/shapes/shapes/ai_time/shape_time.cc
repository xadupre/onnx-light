// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/shapes/shapes/ai_time/shape_time.h"

#include "onnx_core/light_op_schema/time_type_rules.h"
#include "onnx_core/shapes/shape_broadcast.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_extensions/shapes/shapes/reduction/shape_reduction.h"
#include "onnx_proto/onnx_helper.h"
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::ai_time {
using namespace core::shapes;
using namespace core::symbolic;
using onnx_proto::TensorType;

void ComputeShapeTime(ShapesContext &ctx, const NodeProto &node) {
  const std::string op = node.op_type();
  EXT_ENFORCE_INVALID(node.input_size() >= 1 && node.output_size() == 1, "ai.time:", op,
                      " requires an input and one output.");
  if (op == "Cast") {
    EXT_ENFORCE_INVALID(node.input_size() == 1, "ai.time:Cast requires one input.");
    const auto *attribute = FindAttribute(node, "to");
    EXT_ENFORCE_INVALID(attribute != nullptr && attribute->type() == AttributeProto::INT,
                        "ai.time:Cast requires an INT to attribute.");
    const int64_t to = GetAttributeOr<int64_t>(node, "to", 0);
    EXT_ENFORCE_INVALID(to == TensorProto::INT64 || to == TensorProto::TIMESTAMP ||
                            to == TensorProto::DURATION,
                        "ai.time:Cast: invalid target type.");
    const auto target = DataTypeToTensorType(static_cast<TensorProto::DataType>(to));
    const auto a = ctx.Get(node.input(0)).Dtype();
    const bool temporal = a == TensorType::kTimestamp || a == TensorType::kDuration;
    EXT_ENFORCE_INVALID((temporal || a == TensorType::kInt64) &&
                            (target == TensorType::kTimestamp || target == TensorType::kDuration ||
                             target == TensorType::kInt64),
                        "ai.time:Cast: invalid input or target type.");
    ctx.Set(node.output(0), SymTensor(nullptr, target, ctx.Get(node.input(0)).Shape()));
    return;
  }
  const auto a = ctx.Get(node.input(0)).Dtype();
  const bool temporal = a == TensorType::kTimestamp || a == TensorType::kDuration;
  if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
    EXT_ENFORCE_INVALID(node.input_size() == 2, "ai.time:", op, " requires two inputs.");
    const auto b = ctx.Get(node.input(1)).Dtype();
    using core::schema::time::BinaryOp;
    const auto operation = op == "Add"   ? BinaryOp::Add
                           : op == "Sub" ? BinaryOp::Sub
                           : op == "Mul" ? BinaryOp::Mul
                                         : BinaryOp::Div;
    const auto natural = core::schema::time::BinaryResultType(operation, TensorTypeToDataType(a),
                                                              TensorTypeToDataType(b));
    EXT_ENFORCE_INVALID(natural.has_value(), "ai.time:", op, ": invalid input types.");
    const auto *attribute = FindAttribute(node, "to");
    EXT_ENFORCE_INVALID(attribute == nullptr || attribute->type() == AttributeProto::INT,
                        "ai.time:", op, ": to must be an INT attribute.");
    const int64_t to = GetAttributeOr<int64_t>(node, "to", *natural);
    EXT_ENFORCE_INVALID(core::schema::time::IsValidTarget(*natural, to), "ai.time:", op,
                        ": invalid result type.");
    const auto result = DataTypeToTensorType(static_cast<TensorProto::DataType>(to));
    ComputeShapeBinaryBroadcast(ctx, node, node.input(0).c_str(), node.input(1).c_str(), op.c_str(),
                                result);
    return;
  }
  EXT_ENFORCE_INVALID(temporal && (op != "ReduceSum" || a == TensorType::kDuration), "ai.time:", op,
                      ": invalid input type.");
  for (const char *name : {"keepdims", "noop_with_empty_axes"}) {
    const auto *attribute = FindAttribute(node, name);
    if (attribute != nullptr) {
      EXT_ENFORCE_INVALID(attribute->type() == AttributeProto::INT &&
                              (attribute->i() == 0 || attribute->i() == 1),
                          "ai.time: invalid reduction attribute ", name, ".");
    }
  }
  const char *axes = node.input_size() > 1 ? node.input(1).c_str() : nullptr;
  EXT_ENFORCE_INVALID(node.input_size() <= 2, "ai.time:", op, ": too many inputs.");
  if (axes != nullptr && axes[0] != '\0') {
    const auto &axis_tensor = ctx.Get(axes);
    EXT_ENFORCE_INVALID(axis_tensor.Dtype() == TensorType::kInt64 &&
                            axis_tensor.Shape().Rank() == 1,
                        "ai.time:", op, ": axes must be a one-dimensional INT64 tensor.");
    if (axis_tensor.HasValueAsShape()) {
      const auto &values = axis_tensor.ValueAsShape();
      const int64_t rank = static_cast<int64_t>(ctx.Get(node.input(0)).Shape().Rank());
      std::vector<bool> seen(static_cast<size_t>(rank), false);
      for (size_t i = 0; i < values.Rank(); ++i) {
        if (!values[i].IsInt())
          continue;
        int64_t axis = values[i].AsInt();
        EXT_ENFORCE_INVALID(axis >= -rank && axis < rank, "ai.time: axis out of range.");
        if (axis < 0)
          axis += rank;
        EXT_ENFORCE_INVALID(!seen[static_cast<size_t>(axis)], "ai.time: duplicate axis.");
        seen[static_cast<size_t>(axis)] = true;
      }
    }
  }
  if (op == "ReduceSum") {
    reduction::ComputeShapeReduceSum(ctx, node, node.input(0).c_str(), axes);
  } else if (op == "ReduceMean") {
    reduction::ComputeShapeReduceMean(ctx, node, node.input(0).c_str(), axes);
  } else if (op == "ReduceMin") {
    reduction::ComputeShapeReduceMin(ctx, node, node.input(0).c_str(), axes);
  } else {
    reduction::ComputeShapeReduceMax(ctx, node, node.input(0).c_str(), axes);
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::ai_time
