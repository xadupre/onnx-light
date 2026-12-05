// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/ai_time/kernel_time.h"

#include "onnx_core/runtime/kernels/elementwise_helpers.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/runtime_context.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {
using namespace core::runtime;
namespace {

bool IsTemporal(int32_t type) { return type == DataType::TIMESTAMP || type == DataType::DURATION; }

int64_t Add(int64_t a, int64_t b) {
  constexpr auto lo = std::numeric_limits<int64_t>::min();
  constexpr auto hi = std::numeric_limits<int64_t>::max();
  EXT_ENFORCE_INVALID(!(b > 0 && a > hi - b) && !(b < 0 && a < lo - b),
                      "ai.time: integer overflow.");
  return a + b;
}

int64_t Sub(int64_t a, int64_t b) {
  constexpr auto lo = std::numeric_limits<int64_t>::min();
  constexpr auto hi = std::numeric_limits<int64_t>::max();
  EXT_ENFORCE_INVALID(!(b < 0 && a > hi + b) && !(b > 0 && a < lo + b),
                      "ai.time: integer overflow.");
  return a - b;
}

int64_t Mul(int64_t a, int64_t b) {
  constexpr auto lo = std::numeric_limits<int64_t>::min();
  constexpr auto hi = std::numeric_limits<int64_t>::max();
  if (a > 0) {
    EXT_ENFORCE_INVALID((b >= 0 && b <= hi / a) || (b < 0 && b >= lo / a),
                        "ai.time: integer overflow.");
  } else if (a < 0) {
    EXT_ENFORCE_INVALID((b >= 0 && (a == -1 || b <= lo / a)) || (b < 0 && b >= hi / a),
                        "ai.time: integer overflow.");
  }
  return a * b;
}

int64_t Div(int64_t a, int64_t b) {
  EXT_ENFORCE_INVALID(b != 0 && !(a == std::numeric_limits<int64_t>::min() && b == -1),
                      "ai.time: division by zero or integer overflow.");
  return a / b;
}

int64_t ValidateShape(const Shape &shape) {
  const int64_t count = shape.product(0, shape.size(), "ai.time");
  for (int direction = 0; direction < 2; ++direction) {
    int64_t stride = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
      const auto dim = shape[direction ? shape.size() - i - 1 : i];
      EXT_ENFORCE_INVALID(dim == 0 || stride <= std::numeric_limits<int64_t>::max() / dim,
                          "ai.time: shape stride overflow.");
      stride *= dim;
    }
  }
  EXT_ENFORCE_INVALID(static_cast<uint64_t>(count) <=
                          std::numeric_limits<size_t>::max() / sizeof(int64_t),
                      "ai.time: tensor byte size overflow.");
  return count;
}

void Validate(const Tensor &t) {
  const int64_t n = ValidateShape(t.shape);
  EXT_ENFORCE_INVALID(
      n >= 0 && static_cast<uint64_t>(n) <= std::numeric_limits<size_t>::max() / sizeof(int64_t) &&
          t.size_bytes() == static_cast<size_t>(n) * sizeof(int64_t),
      "ai.time: invalid tensor buffer size.");
}

Tensor AsInt64(const Tensor &t) {
  return Tensor::Borrow("", DataType::INT64, t.shape, t.bytes(), t.size_bytes());
}

bool Overlaps(const Tensor &a, const Tensor &b) {
  if (a.size_bytes() == 0 || b.size_bytes() == 0)
    return false;
  const auto x = reinterpret_cast<uintptr_t>(a.bytes());
  const auto y = reinterpret_cast<uintptr_t>(b.bytes());
  return x <= y ? y - x < a.size_bytes() : x - y < b.size_bytes();
}

} // namespace

void Time::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireOutputCount(node, 1);
  RequireMinInputCount(node, 1);
  const Tensor &a = GetInput(node, 0, rt);
  Validate(a);
  const std::string op = node.op_type();
  if (op == "Cast") {
    RequireInputCount(node, 1);
    const auto to = GetRequiredAttributeInt(node, "to");
    EXT_ENFORCE_INVALID(
        (IsTemporal(a.data_type) || a.data_type == DataType::INT64) &&
            (to == DataType::INT64 || to == DataType::TIMESTAMP || to == DataType::DURATION),
        "ai.time:Cast: invalid input or target type.");
    Tensor out = rt.MakeOutputTensor(0, static_cast<int32_t>(to), a.shape, a.size_bytes());
    if (a.size_bytes()) {
      std::memmove(out.mutable_bytes(), a.bytes(), a.size_bytes());
    }
    SetOutput(node, 0, std::move(out), rt);
    return;
  }
  if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
    RequireInputCount(node, 2);
    const Tensor &b = GetInput(node, 1, rt);
    Validate(b);
    int32_t result = DataType::DURATION;
    if (op == "Add") {
      EXT_ENFORCE_INVALID(
          IsTemporal(a.data_type) && IsTemporal(b.data_type) &&
              !(a.data_type == DataType::TIMESTAMP && b.data_type == DataType::TIMESTAMP),
          "ai.time:Add: invalid input types.");
      if (a.data_type == DataType::TIMESTAMP || b.data_type == DataType::TIMESTAMP) {
        result = DataType::TIMESTAMP;
      }
    } else if (op == "Sub") {
      EXT_ENFORCE_INVALID(
          IsTemporal(a.data_type) && IsTemporal(b.data_type) &&
              !(a.data_type == DataType::DURATION && b.data_type == DataType::TIMESTAMP),
          "ai.time:Sub: invalid input types.");
      if (a.data_type == DataType::TIMESTAMP && b.data_type == DataType::DURATION) {
        result = DataType::TIMESTAMP;
      }
    } else {
      EXT_ENFORCE_INVALID(a.data_type == DataType::DURATION && b.data_type == DataType::INT64,
                          "ai.time:", op, ": invalid input types.");
    }
    const Tensor x = AsInt64(a);
    const Tensor y = AsInt64(b);
    const Shape output_shape = detail::BroadcastShape("ai.time", x.shape, y.shape);
    ValidateShape(output_shape);
    const auto info = detail::CheckBinaryBroadcast("ai.time", "INT64", DataType::INT64, x, y);
    Tensor out = rt.MakeOutputTensor(0, DataType::INT64, info.shape,
                                     static_cast<size_t>(info.element_count) * sizeof(int64_t));
    std::vector<int64_t> scratch;
    Tensor temporary;
    Tensor *destination = &out;
    if (Overlaps(out, a) || Overlaps(out, b)) {
      scratch.resize(static_cast<size_t>(info.element_count));
      temporary = Tensor::Borrow("", DataType::INT64, info.shape,
                                 reinterpret_cast<const uint8_t *>(scratch.data()),
                                 scratch.size() * sizeof(int64_t));
      destination = &temporary;
    }
    detail::BinaryElementwise<int64_t, int64_t>("ai.time", "INT64", DataType::INT64, x, y,
                                                *destination, [&](int64_t left, int64_t right) {
                                                  if (op == "Add")
                                                    return Add(left, right);
                                                  if (op == "Sub")
                                                    return Sub(left, right);
                                                  if (op == "Mul")
                                                    return Mul(left, right);
                                                  return Div(left, right);
                                                });
    if (!scratch.empty()) {
      std::memcpy(out.mutable_bytes(), scratch.data(), scratch.size() * sizeof(int64_t));
    }
    out.data_type = result;
    SetOutput(node, 0, std::move(out), rt);
    return;
  }
  EXT_ENFORCE_INVALID(op == "ReduceSum" || op == "ReduceMean" || op == "ReduceMin" ||
                          op == "ReduceMax",
                      "ai.time: unsupported operator ", op);
  EXT_ENFORCE_INVALID(IsTemporal(a.data_type) &&
                          (op != "ReduceSum" || a.data_type == DataType::DURATION) &&
                          node.input_size() <= 2,
                      "ai.time:", op, ": invalid inputs.");
  const int64_t keep = GetAttributeIntOrDefault(node, "keepdims", 1);
  const int64_t noop = GetAttributeIntOrDefault(node, "noop_with_empty_axes", 0);
  EXT_ENFORCE_INVALID((keep == 0 || keep == 1) && (noop == 0 || noop == 1),
                      "ai.time: invalid reduction attributes.");
  std::vector<bool> reduced(a.shape.size(), false);
  const Tensor *axes = GetOptionalInput(node, 1, rt);
  if (axes != nullptr) {
    EXT_ENFORCE_INVALID(axes->data_type == DataType::INT64 && axes->shape.size() == 1,
                        "ai.time: axes must be a one-dimensional INT64 tensor.");
    Validate(*axes);
    const int64_t *values = reinterpret_cast<const int64_t *>(axes->bytes());
    const int64_t rank = static_cast<int64_t>(a.shape.size());
    for (int64_t i = 0; i < axes->element_count(); ++i) {
      int64_t axis = values[i];
      EXT_ENFORCE_INVALID(axis >= -rank && axis < rank, "ai.time: axis out of range.");
      if (axis < 0)
        axis += rank;
      EXT_ENFORCE_INVALID(!reduced[static_cast<size_t>(axis)], "ai.time: duplicate axis.");
      reduced[static_cast<size_t>(axis)] = true;
    }
  }
  if ((axes == nullptr || axes->element_count() == 0) && !noop) {
    std::fill(reduced.begin(), reduced.end(), true);
  }
  Shape out_shape;
  for (size_t i = 0; i < a.shape.size(); ++i) {
    if (!reduced[i])
      out_shape.push_back(a.shape[i]);
    else if (keep)
      out_shape.push_back(1);
  }
  const int64_t out_count = ValidateShape(out_shape);
  EXT_ENFORCE_INVALID(out_count >= 0 && static_cast<uint64_t>(out_count) <=
                                            std::numeric_limits<size_t>::max() / sizeof(int64_t),
                      "ai.time: invalid output size.");
  Tensor out = rt.MakeOutputTensor(0, a.data_type, out_shape,
                                   static_cast<size_t>(out_count) * sizeof(int64_t));
  std::vector<int64_t> scratch;
  if (Overlaps(out, a))
    scratch.resize(static_cast<size_t>(out_count));
  int64_t *dest =
      scratch.empty() ? reinterpret_cast<int64_t *>(out.mutable_bytes()) : scratch.data();
  const int64_t *src = reinterpret_cast<const int64_t *>(a.bytes());
  const int64_t count = a.element_count();
  const int64_t factor = out_count == 0 ? 0 : count / out_count;
  EXT_ENFORCE_INVALID(op != "ReduceMean" || factor != 0 || out_count == 0,
                      "ai.time: mean of an empty reduction.");
  std::vector<int64_t> remainder(op == "ReduceMean" ? static_cast<size_t>(out_count) : 0, 0);
  for (int64_t i = 0; i < out_count; ++i) {
    dest[i] = op == "ReduceMin"   ? std::numeric_limits<int64_t>::max()
              : op == "ReduceMax" ? std::numeric_limits<int64_t>::min()
                                  : 0;
  }
  for (int64_t i = 0; i < count; ++i) {
    int64_t remaining = i;
    int64_t index = 0;
    int64_t stride = 1;
    for (size_t d = a.shape.size(); d-- > 0;) {
      const int64_t coordinate = remaining % a.shape[d];
      remaining /= a.shape[d];
      if (!reduced[d]) {
        index += coordinate * stride;
        stride *= a.shape[d];
      }
    }
    if (op == "ReduceMin")
      dest[index] = std::min(dest[index], src[i]);
    else if (op == "ReduceMax")
      dest[index] = std::max(dest[index], src[i]);
    else if (op == "ReduceSum")
      dest[index] = Add(dest[index], src[i]);
    else {
      dest[index] = Add(dest[index], src[i] / factor);
      auto &r = remainder[static_cast<size_t>(index)];
      r += src[i] % factor;
      dest[index] = Add(dest[index], r / factor);
      r %= factor;
    }
  }
  if (op == "ReduceMean") {
    for (int64_t i = 0; i < out_count; ++i) {
      if (dest[i] > 0 && remainder[static_cast<size_t>(i)] < 0)
        --dest[i];
      if (dest[i] < 0 && remainder[static_cast<size_t>(i)] > 0)
        ++dest[i];
    }
  }
  if (!scratch.empty()) {
    std::memcpy(out.mutable_bytes(), scratch.data(), scratch.size() * sizeof(int64_t));
  }
  SetOutput(node, 0, std::move(out), rt);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
