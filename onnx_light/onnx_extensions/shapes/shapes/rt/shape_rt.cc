// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/shapes/shapes/rt/shape_rt.h"
#include "onnx_core/runtime/quantization.h"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "onnx_core/shapes/shape_check.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_proto/onnx_helper.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::rt {

namespace {

TensorType ResolveDtype(const NodeProto &node, const char *op_name) {
  const AttributeProto *dtype_attr = FindAttribute(node, "dtype");
  EXT_ENFORCE_INVALID(dtype_attr != nullptr, op_name, ": required attribute 'dtype' is missing.");
  const int64_t dtype_value = dtype_attr->i();
  EXT_ENFORCE_INVALID(dtype_value >= std::numeric_limits<int32_t>::min() &&
                          dtype_value <= std::numeric_limits<int32_t>::max(),
                      op_name, ": attribute 'dtype' is out of range: ", dtype_value, ".");
  TensorType out_dtype = DataTypeToTensorType(static_cast<TensorProto::DataType>(dtype_value));
  EXT_ENFORCE_INVALID(out_dtype != TensorType::kUndefined, op_name,
                      ": attribute 'dtype' has unsupported value ", dtype_value, ".");
  EXT_ENFORCE_INVALID(out_dtype != TensorType::kString, op_name,
                      ": attribute 'dtype' does not support STRING tensors.");
  return out_dtype;
}

SymShape ShapeFromAttribute(const NodeProto &node, const char *op_name) {
  std::vector<int64_t> dims;
  EXT_ENFORCE_INVALID(GetAttributeInts(node, "shape", dims), op_name,
                      ": required attribute 'shape' is missing.");
  SymShape out_shape;
  for (int64_t dim : dims) {
    EXT_ENFORCE_INVALID(dim >= 0, op_name,
                        ": attribute 'shape' must not contain negative dims, got ", dim, ".");
    out_shape.PushBack(SymDim(dim));
  }
  return out_shape;
}

std::string RequiredStringAttributeValue(const NodeProto &node, const char *name,
                                         const char *op_name) {
  const AttributeProto *attr = FindAttribute(node, name);
  EXT_ENFORCE_INVALID(attr != nullptr, op_name, ": required attribute '", name, "' is missing.");
  EXT_ENFORCE_INVALID(attr->type() == AttributeProto::AttributeType::STRING, op_name,
                      ": attribute '", name, "' must be STRING.");
  return attr->s();
}

int64_t RequiredIntAttributeValue(const NodeProto &node, const char *name, const char *op_name) {
  const AttributeProto *attr = FindAttribute(node, name);
  EXT_ENFORCE_INVALID(attr != nullptr, op_name, ": required attribute '", name, "' is missing.");
  EXT_ENFORCE_INVALID(attr->type() == AttributeProto::AttributeType::INT, op_name, ": attribute '",
                      name, "' must be INT.");
  return attr->i();
}

void ValidateDeviceAttributes(const NodeProto &node, const char *op_name) {
  const std::string load_device = RequiredStringAttributeValue(node, "load_device", op_name);
  EXT_ENFORCE_INVALID(load_device == "cpu" || load_device == "file", op_name,
                      ": attribute 'load_device' must be 'cpu' or 'file', got '", load_device,
                      "'.");
  const std::string runtime_device = RequiredStringAttributeValue(node, "runtime_device", op_name);
  EXT_ENFORCE_INVALID(runtime_device == "cpu", op_name,
                      ": attribute 'runtime_device' must be 'cpu', got '", runtime_device, "'.");
  const std::string filename = RequiredStringAttributeValue(node, "filename", op_name);
  EXT_ENFORCE_INVALID(!filename.empty(), op_name, ": attribute 'filename' must not be empty.");
  const int64_t offset = RequiredIntAttributeValue(node, "offset", op_name);
  EXT_ENFORCE_INVALID(offset >= 0, op_name, ": attribute 'offset' must be non-negative, got ",
                      offset, ".");
}

} // namespace

void ComputeShapeDelayedInitializer(ShapesContext &ctx, const NodeProto &node) {
  constexpr const char *kCaller = "ComputeShapeDelayedInitializer";
  CheckNodeOpAndOutput(node, "DelayedInitializer", kCaller);
  EXT_ENFORCE_INVALID(node.input_size() == 0, kCaller, ": DelayedInitializer requires no inputs.");
  TensorType out_dtype = ResolveDtype(node, kCaller);
  SymShape out_shape = ShapeFromAttribute(node, kCaller);
  ValidateDeviceAttributes(node, kCaller);
  ctx.Set(node.output(0), SymTensor(nullptr, out_dtype, std::move(out_shape)));
}

void ComputeShapeQuantize(ShapesContext &ctx, const NodeProto &node) {
  CheckNodeOpAndOutput(node, "Quantize", "ComputeShapeQuantize");
  EXT_ENFORCE_INVALID(node.input_size() >= 1 && node.input_size() <= 9 && node.output_size() == 1,
                      "Quantize requires 1 to 9 inputs and one output.");
  const auto *attribute = FindAttribute(node, "type");
  EXT_ENFORCE_INVALID(attribute && attribute->type() == AttributeProto::TYPE_PROTO &&
                          attribute->has_tp() && attribute->tp().has_struct_type(),
                      "Quantize requires a 'type' attribute containing StructTypeProto.");
  if (const auto *reference = FindAttribute(node, "parameter_ref")) {
    EXT_ENFORCE_INVALID(reference->type() == AttributeProto::STRING && !reference->s().empty(),
                        "Quantize parameter_ref must be a nonempty string.");
    for (size_t i = 1; i < node.input().size(); ++i)
      EXT_ENFORCE_INVALID(node.input(i).empty(),
                          "Quantize parameter_ref excludes optional parameters.");
    TypeProto compact;
    *compact.mutable_struct_type() = core::runtime::MakeSharedQuantizationType(
        ctx.ResolveStructType(attribute->tp().struct_type()));
    ctx.SetType(node.output(0), compact);
  } else {
    ctx.SetType(node.output(0), attribute->tp());
  }
}

void ComputeShapeBlockQuantization(ShapesContext &ctx, const NodeProto &node) {
  using core::runtime::BlockCount;
  const bool pack = node.op_type() == "PackMatMulNBits";
  CheckNodeOpAndOutput(node, pack ? "PackMatMulNBits" : "BlockQuantizationScales",
                       "ComputeShapeBlockQuantization");
  EXT_ENFORCE_INVALID(node.input_size() >= (pack ? 2 : 1) && node.input_size() <= (pack ? 3 : 2) &&
                          node.output_size() <= (pack ? 2 : 3) && !node.output(0).empty(),
                      "Invalid block quantization inputs or outputs.");
  const auto o = core::runtime::ParseBlockQuantizationOptions(node);
  const auto present = [&node](int i) { return node.output_size() > i && !node.output(i).empty(); };
  EXT_ENFORCE_INVALID(
      (!present(1) || (pack ? node.input_size() == 3 && !node.input(2).empty() : !o.symmetric)) &&
          (!present(2) || o.global_scale),
      "Invalid optional block quantization output.");
  const auto ceil_div = [](const SymDim &dim, int64_t divisor) -> SymDim {
    if (dim.IsInt())
      return SymDim(BlockCount(dim.AsInt(), divisor));
    if (dim.AsExpr().empty() || divisor == 1)
      return dim;
    return SymDim("(" + dim.AsExpr() + "+" + std::to_string(divisor - 1) + ")//" +
                  std::to_string(divisor));
  };
  SymDim n(""), k("");
  if (ctx.HasShape(node.input(0))) {
    const auto &shape = ctx.Get(node.input(0)).Shape();
    EXT_ENFORCE_INVALID(shape.Rank() == 2, "Block quantization requires rank-2 W.");
    n = shape[0];
    k = shape[1];
  }
  const SymDim groups = ceil_div(k, o.block_size);
  if (pack) {
    ctx.Set(node.output(0), SymTensor(nullptr, TensorType::kUint8,
                                      SymShape{n, groups, SymDim(o.block_size / (8 / o.bits))}));
    if (present(1))
      ctx.Set(node.output(1),
              SymTensor(nullptr, TensorType::kUint8, SymShape{n, ceil_div(groups, 8 / o.bits)}));
  } else {
    ctx.Set(node.output(0),
            SymTensor(nullptr,
                      DataTypeToTensorType(static_cast<TensorProto::DataType>(o.scale_type)),
                      SymShape{n, groups}));
    if (present(1))
      ctx.Set(node.output(1), SymTensor(nullptr, TensorType::kUint8, SymShape{n, groups}));
    if (present(2))
      ctx.Set(node.output(2), SymTensor(nullptr, TensorType::kFloat, SymShape{}));
  }
}

void ComputeShapeDequantize(ShapesContext &ctx, const NodeProto &node) {
  CheckNodeOpAndOutput(node, "Dequantize", "ComputeShapeDequantize");
  EXT_ENFORCE_INVALID(node.input_size() == 1 && node.output_size() == 1,
                      "Dequantize requires one input and one output.");
  const int64_t dtype = RequiredIntAttributeValue(node, "dtype", "Dequantize");
  EXT_ENFORCE_INVALID(dtype == TensorProto::FLOAT || dtype == TensorProto::DOUBLE ||
                          dtype == TensorProto::FLOAT16 || dtype == TensorProto::BFLOAT16,
                      "Dequantize dtype must be FLOAT, DOUBLE, FLOAT16 or BFLOAT16.");
  if (ctx.HasType(node.input(0)))
    EXT_ENFORCE_INVALID(ctx.GetType(node.input(0)).has_struct_type(),
                        "Dequantize requires a structured encoded input.");
  TypeProto output;
  if (ctx.HasEncodedValue(node.input(0))) {
    const auto &encoded = ctx.GetEncodedValue(node.input(0));
    EXT_ENFORCE_INVALID(encoded.has_logical_type() && encoded.logical_type().has_tensor_type(),
                        "Dequantize input requires a logical tensor type.");
    output = encoded.logical_type();
  }
  output.mutable_tensor_type()->set_elem_type(static_cast<int32_t>(dtype));
  ctx.SetType(node.output(0), output);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::rt
