// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/kernels/node_helpers.h"

#include <cstdint>
#include <cstring>

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

const Tensor &GetInput(const NodeProto &node, int index, const TensorMap &tensors) {
  const std::string &name = node.input(index);
  EXT_ENFORCE_INVALID(!(name.empty()), "RunNode: op '", node.op_type(), "' input #", index,
                      " is unset (empty name).");
  auto it = tensors.find(name);
  EXT_ENFORCE_INVALID(it != tensors.end(), "RunNode: input '", name, "' of op '", node.op_type(),
                      "' is missing from the tensor map.");
  return it->second;
}

const Tensor &GetInput(const NodeProto &node, int index, const RuntimeContext &rt) {
  EXT_ENFORCE_INVALID(index >= 0 && index < node.input_size(), "RunNode: op '", node.op_type(),
                      "' input #", index, " is outside the declared input range.");
  const std::string &name = node.input(index);
  EXT_ENFORCE_INVALID(!name.empty(), "RunNode: op '", node.op_type(), "' input #", index,
                      " is unset (empty name).");
  if (rt.current_input_slots() == nullptr)
    return rt.Get(name);
  return rt.GetTensor(rt.CurrentInputSlot(index));
}

const Tensor *GetOptionalInput(const NodeProto &node, int index, const TensorMap &tensors) {
  if (index >= node.input_size()) {
    return nullptr;
  }
  const std::string &name = node.input(index);
  if (name.empty()) {
    return nullptr;
  }
  auto it = tensors.find(name);
  EXT_ENFORCE_INVALID(it != tensors.end(), "RunNode: input '", name, "' of op '", node.op_type(),
                      "' is missing from the tensor map.");
  return &it->second;
}

const Tensor *GetOptionalInput(const NodeProto &node, int index, const RuntimeContext &rt) {
  if (index >= node.input_size() || node.input(index).empty()) {
    return nullptr;
  }
  if (rt.current_input_slots() == nullptr)
    return &rt.Get(node.input(index));
  return &rt.GetTensor(rt.CurrentInputSlot(index));
}

void SetOutput(const NodeProto &node, int index, Tensor result, RuntimeContext &rt) {
  const std::string &name = node.output(index);
  EXT_ENFORCE_INVALID(!(name.empty()), "RunNode: op '", node.op_type(), "' output #", index,
                      " is unset (empty name).");
  result.name = name;
  if (rt.current_output_slots() == nullptr)
    rt.Put(name, std::move(result), RuntimeEventKind::kIntermediate);
  else
    rt.Put(rt.CurrentOutputSlot(index), std::move(result), RuntimeEventKind::kIntermediate);
}

namespace {

// Returns whether storing a view of ``input`` under ``name`` destroys the host
// storage ``input`` points to: the current value of ``name`` owns a buffer
// overlapping ``input`` (the same value, or an earlier owner of the bytes).
bool ReplacesViewSource(const std::string &name, const Tensor &input, const RuntimeContext &rt) {
  const auto &tensors = rt.tensors();
  const auto found = tensors.find(name);
  if (found == tensors.end())
    return false;
  const Tensor &current = found->second;
  if (current.is_device_resident() || current.is_borrowed() || current.size_bytes() == 0 ||
      input.size_bytes() == 0)
    return false;
  const auto begin = reinterpret_cast<std::uintptr_t>(current.bytes());
  const auto source = reinterpret_cast<std::uintptr_t>(input.bytes());
  return source - begin < current.size_bytes() || begin - source < input.size_bytes();
}

} // namespace

void SetViewOutput(const NodeProto &node, int index, const Tensor &input, Shape shape,
                   RuntimeContext &rt) {
  const std::string &name = node.output(index);
  EXT_ENFORCE_INVALID(!(name.empty()), "RunNode: op '", node.op_type(), "' output #", index,
                      " is unset (empty name).");
  // A STRING view only borrows the string vector while some kernels read
  // ``string_data`` directly, and a host view replacing the value that owns its
  // buffer would destroy the buffer it points to: both keep an owned output.
  const bool is_string = input.data_type == DataType::STRING;
  if (!is_string) {
    EXT_ENFORCE_INVALID(
        input.size_bytes() ==
            PackedByteSize(input.data_type, shape.product(0, shape.size(), "view output")),
        "RunNode: op '", node.op_type(), "' input byte size does not match output shape.");
  }
  if (is_string || (!input.is_device_resident() && ReplacesViewSource(name, input, rt))) {
    Tensor owned = is_string
                       ? Tensor::MakeString(name, shape, input.AsStrings())
                       : rt.MakeHostOutputTensor(index, input.data_type, shape, input.size_bytes());
    if (!is_string && input.size_bytes() != 0)
      std::memcpy(owned.mutable_bytes(), input.bytes(), input.size_bytes());
    owned.shape = std::move(shape);
    SetOutput(node, index, std::move(owned), rt);
    return;
  }
  Tensor view = input.BorrowView();
  view.shape = std::move(shape);
  view.name = name;
  if (rt.current_output_slots() == nullptr)
    rt.PutView(name, std::move(view));
  else
    rt.PutView(rt.CurrentOutputSlot(index), std::move(view));
}

void OwnViewOutput(const NodeProto &node, RuntimeContext &rt) {
  const std::string &name = node.output(0);
  if (name.empty() || !rt.Has(name))
    return;
  const Tensor &view = rt.Get(name);
  // A kernel registered for a view operator may still publish an owned tensor.
  if (view.is_device_resident() || !view.is_borrowed())
    return;
  if (view.borrowed_owner().use_count() != 0) {
    Tensor stored = view.BorrowView();
    stored.name = name;
    SetOutput(node, 0, std::move(stored), rt);
    return;
  }
  const bool is_string = view.data_type == DataType::STRING;
  Tensor owned =
      rt.MakeHostOutputTensor(0, view.data_type, view.shape, is_string ? 0 : view.size_bytes());
  owned.name = name;
  if (is_string)
    owned.string_data = view.AsStrings();
  else if (view.size_bytes() != 0)
    std::memcpy(owned.mutable_bytes(), view.bytes(), view.size_bytes());
  SetOutput(node, 0, std::move(owned), rt);
}

const Sequence &GetInputSequence(const NodeProto &node, int index, const RuntimeContext &rt) {
  const std::string &name = node.input(index);
  EXT_ENFORCE_INVALID(!(name.empty()), "RunNode: op '", node.op_type(), "' sequence input #", index,
                      " is unset (empty name).");
  EXT_ENFORCE_INVALID(rt.HasSequence(name), "RunNode: sequence input '", name, "' of op '",
                      node.op_type(), "' is missing from the sequence map.");
  return rt.GetSequence(name);
}

void SetOutputSequence(const NodeProto &node, int index, Sequence result, RuntimeContext &rt) {
  const std::string &name = node.output(index);
  EXT_ENFORCE_INVALID(!(name.empty()), "RunNode: op '", node.op_type(), "' sequence output #",
                      index, " is unset (empty name).");
  // A sequence produced by a kernel outlives the alias lifetimes the execution
  // plan tracks for tensors, so an ownerless host view stored in it (a view
  // operator output, see compute::IsInPlaceViewNode) gets its own buffer.
  // Initializer views stay borrowed: their storage outlives the run. Scoped
  // bindings (function or subgraph inputs) keep borrowing their caller's values.
  for (Tensor &element : result.values) {
    if (element.is_device_resident() || !element.is_borrowed() || element.is_initializer_view() ||
        element.borrowed_owner().use_count() != 0 || element.data_type == DataType::STRING)
      continue;
    std::string element_name = element.name;
    element = element.ToOwned();
    element.name = std::move(element_name);
  }
  rt.PutSequence(name, std::move(result));
}

void RequireInputCount(const NodeProto &node, int expected) {
  EXT_ENFORCE_INVALID(!(static_cast<int>(node.input_size()) != expected), "RunNode: op '",
                      node.op_type(), "' expects ", expected, " input(s), got ", node.input_size(),
                      ".");
}

void RequireMinInputCount(const NodeProto &node, int min_expected) {
  EXT_ENFORCE_INVALID(!(static_cast<int>(node.input_size()) < min_expected), "RunNode: op '",
                      node.op_type(), "' expects at least ", min_expected, " input(s), got ",
                      node.input_size(), ".");
}

void RequireOutputCount(const NodeProto &node, int expected) {
  EXT_ENFORCE_INVALID(!(static_cast<int>(node.output_size()) != expected), "RunNode: op '",
                      node.op_type(), "' expects ", expected, " output(s), got ",
                      node.output_size(), ".");
}

const AttributeProto *FindAttribute(const NodeProto &node, std::string_view name) {
  for (size_t i = 0; i < node.attribute().size(); ++i) {
    const AttributeProto &attr = node.attribute()[i];
    if (attr.name() == name) {
      return &attr;
    }
  }
  return nullptr;
}

const GraphProto &GetRequiredGraphAttribute(const NodeProto &node, std::string_view name) {
  const AttributeProto *attr = FindAttribute(node, name);
  EXT_ENFORCE_INVALID(attr != nullptr, "RunNode: op '", node.op_type(), "' is missing '",
                      std::string(name), "' graph attribute.");
  EXT_ENFORCE_INVALID(!(attr->type() != AttributeProto::AttributeType::GRAPH),
                      "RunNode: attribute '", std::string(name), "' of op '", node.op_type(),
                      "' must be a GRAPH.");
  return attr->ref_g();
}

int64_t GetAttributeIntOrDefault(const NodeProto &node, const std::string &name, int64_t fallback) {
  const AttributeProto *attr = FindAttribute(node, name);
  if (attr == nullptr) {
    return fallback;
  }
  EXT_ENFORCE_INVALID(!(attr->type() != AttributeProto::AttributeType::INT), "RunNode: attribute '",
                      name, "' of op '", node.op_type(), "' must be an INT.");
  return attr->i();
}

ParamInts GetAttributeIntsOrDefault(const NodeProto &node, const std::string &name,
                                    const std::vector<int64_t> &fallback) {
  const AttributeProto *attr = FindAttribute(node, name);
  if (attr == nullptr) {
    return fallback;
  }
  EXT_ENFORCE_INVALID(!(attr->type() != AttributeProto::AttributeType::INTS),
                      "RunNode: attribute '", name, "' of op '", node.op_type(), "' must be INTS.");
  ParamInts values;
  values.reserve(attr->ints().size());
  for (size_t i = 0; i < attr->ints().size(); ++i) {
    values.push_back(attr->ints()[i]);
  }
  return values;
}

Shape GetAttributeShapeOrDefault(const NodeProto &node, const std::string &name,
                                 const Shape &fallback) {
  const AttributeProto *attr = FindAttribute(node, name);
  if (attr == nullptr) {
    return fallback;
  }
  EXT_ENFORCE_INVALID(!(attr->type() != AttributeProto::AttributeType::INTS),
                      "RunNode: attribute '", name, "' of op '", node.op_type(), "' must be INTS.");
  Shape values;
  for (size_t i = 0; i < attr->ints().size(); ++i) {
    values.push_back(attr->ints()[i]);
  }
  return values;
}

ParamFloats GetAttributeFloatsOrDefault(const NodeProto &node, const std::string &name,
                                        const std::vector<float> &fallback) {
  const AttributeProto *attr = FindAttribute(node, name);
  if (attr == nullptr) {
    return fallback;
  }
  EXT_ENFORCE_INVALID(!(attr->type() != AttributeProto::AttributeType::FLOATS),
                      "RunNode: attribute '", name, "' of op '", node.op_type(),
                      "' must be FLOATS.");
  ParamFloats values;
  values.reserve(attr->floats().size());
  for (size_t i = 0; i < attr->floats().size(); ++i) {
    values.push_back(attr->floats()[i]);
  }
  return values;
}

ParamStrings GetAttributeStringsOrDefault(const NodeProto &node, const std::string &name,
                                          const std::vector<std::string> &fallback) {
  const AttributeProto *attr = FindAttribute(node, name);
  if (attr == nullptr) {
    return fallback;
  }
  EXT_ENFORCE_INVALID(!(attr->type() != AttributeProto::AttributeType::STRINGS),
                      "RunNode: attribute '", name, "' of op '", node.op_type(),
                      "' must be STRINGS.");
  ParamStrings values;
  values.reserve(attr->strings().size());
  for (size_t i = 0; i < attr->strings().size(); ++i) {
    values.push_back(attr->strings()[i]);
  }
  return values;
}

float GetAttributeFloatOrDefault(const NodeProto &node, const std::string &name, float fallback) {
  const AttributeProto *attr = FindAttribute(node, name);
  if (attr == nullptr) {
    return fallback;
  }
  EXT_ENFORCE_INVALID(!(attr->type() != AttributeProto::AttributeType::FLOAT),
                      "RunNode: attribute '", name, "' of op '", node.op_type(),
                      "' must be a FLOAT.");
  return attr->f();
}

std::string GetAttributeStringOrDefault(const NodeProto &node, const std::string &name,
                                        const std::string &fallback) {
  const AttributeProto *attr = FindAttribute(node, name);
  if (attr == nullptr) {
    return fallback;
  }
  EXT_ENFORCE_INVALID(!(attr->type() != AttributeProto::AttributeType::STRING),
                      "RunNode: attribute '", name, "' of op '", node.op_type(),
                      "' must be a STRING.");
  return attr->s();
}

std::string GetRequiredAttributeString(const NodeProto &node, const std::string &name) {
  const AttributeProto *attr = FindAttribute(node, name);
  EXT_ENFORCE_INVALID(attr != nullptr, "RunNode: op '", node.op_type(), "' is missing '", name,
                      "' STRING attribute.");
  EXT_ENFORCE_INVALID(!(attr->type() != AttributeProto::AttributeType::STRING),
                      "RunNode: attribute '", name, "' of op '", node.op_type(),
                      "' must be a STRING.");
  return attr->s();
}

int64_t GetRequiredAttributeInt(const NodeProto &node, const std::string &name) {
  const AttributeProto *attr = FindAttribute(node, name);
  EXT_ENFORCE_INVALID(attr != nullptr, "RunNode: op '", node.op_type(), "' is missing '", name,
                      "' INT attribute.");
  EXT_ENFORCE_INVALID(!(attr->type() != AttributeProto::AttributeType::INT), "RunNode: attribute '",
                      name, "' of op '", node.op_type(), "' must be an INT.");
  return attr->i();
}

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
