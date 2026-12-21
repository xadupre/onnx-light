// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/tensor/include_tensor_kernels.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/runtime_context.h"
#include <cstdint>
#include <cstring>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

namespace {

template <typename Value>
RuntimeValue AliasIdentityValue(Value &value, RuntimeContext &rt, size_t depth = 0,
                                const std::shared_ptr<void> &owner = {}) {
  EXT_ENFORCE_INVALID(depth <= RuntimeValue::kMaxDepth,
                      "kernel::Identity: maximum structured value depth exceeded.");
  if (value.kind == RuntimeValue::Kind::kTensor) {
    if constexpr (std::is_const_v<Value>)
      return RuntimeValue(rt.AliasTensor(value.tensor, owner));
    else
      return RuntimeValue(rt.AliasTensor(value.tensor));
  }
  if (value.kind == RuntimeValue::Kind::kEncoded) {
    return value;
  }
  RuntimeValue result;
  result.kind = value.kind;
  if (value.kind == RuntimeValue::Kind::kSequence) {
    result.elements = value.elements.TransformWithOwner(
        [&](const RuntimeValue &element, std::shared_ptr<void> element_owner) {
          return AliasIdentityValue(element, rt, depth + 1, element_owner);
        });
    return result;
  }
  for (auto &[name, field] : value.fields) {
    result.fields.emplace(name, AliasIdentityValue(field, rt, depth + 1, owner));
  }
  return result;
}

} // namespace

Tensor Identity::operator()(Tensor &input, RuntimeContext *rt) const {
  return rt ? rt->AliasTensor(input) : input.AliasView();
}

Tensor Identity::operator()(const Tensor &input, RuntimeContext *) const {
  return input.BorrowView();
}

void Identity::operator()(const Tensor &input, Tensor &output) const {
  EXT_ENFORCE_INVALID(output.data_type == input.data_type,
                      "kernel::Identity: preallocated output dtype mismatch.");
  EXT_ENFORCE_INVALID(output.shape == input.shape,
                      "kernel::Identity: preallocated output shape mismatch.");
  if (input.data_type == static_cast<int32_t>(DataType::STRING)) {
    EXT_ENFORCE_INVALID(output.string_data.size() == input.AsStrings().size(),
                        "kernel::Identity: preallocated string output size mismatch.");
    output.string_data = input.AsStrings();
  } else {
    EXT_ENFORCE_INVALID(output.size_bytes() == input.size_bytes(),
                        "kernel::Identity: preallocated output byte-size mismatch.");
    if (input.size_bytes() != 0) {
      std::memcpy(output.mutable_bytes(), input.bytes(), input.size_bytes());
    }
  }
}

void Identity::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputCount(node, 1);
  RequireOutputCount(node, 1);
  const std::string &input_name = node.input(0);
  EXT_ENFORCE_INVALID(!input_name.empty(), "kernel::Identity: input is unset.");
  if (rt.HasSequence(input_name)) {
    auto &sequence = rt.GetSequence(input_name);
    Tensors views;
    views.reserve(sequence.values.size());
    for (auto &tensor : sequence.values)
      views.push_back(rt.AliasTensor(tensor));
    SetOutputSequence(node, 0, Sequence("", sequence.elem_type, std::move(views)), rt);
  } else if (auto value = rt.values().find(input_name); value != rt.values().end()) {
    rt.PutValue(node.output(0), AliasIdentityValue(value->second, rt));
  } else {
    auto &input = rt.current_input_slots() != nullptr ? rt.GetTensor(rt.CurrentInputSlot(0))
                                                      : rt.Get(input_name);
    SetOutput(node, 0, (*this)(input, &rt), rt);
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
