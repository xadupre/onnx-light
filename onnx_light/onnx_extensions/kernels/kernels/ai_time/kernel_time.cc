// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/ai_time/kernel_time.h"

#include "onnx_core/light_op_schema/time_type_rules.h"
#include "onnx_core/runtime/kernels/elementwise_helpers.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/shapes/shape_broadcast.h"
#include "onnx_extensions/kernels/kernel_peak_memory_helpers.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::ai_time {
using namespace core::runtime;
namespace {

using core::schema::time::BinaryOp;
enum class Reduction { Sum, Mean, Min, Max };

bool IsTemporal(int32_t type) { return type == DataType::TIMESTAMP || type == DataType::DURATION; }

int64_t CheckedAdd(int64_t a, int64_t b) {
  constexpr auto lo = std::numeric_limits<int64_t>::min();
  constexpr auto hi = std::numeric_limits<int64_t>::max();
  EXT_ENFORCE_INVALID(!(b > 0 && a > hi - b) && !(b < 0 && a < lo - b),
                      "ai.time: integer overflow.");
  return a + b;
}

int64_t CheckedSub(int64_t a, int64_t b) {
  constexpr auto lo = std::numeric_limits<int64_t>::min();
  constexpr auto hi = std::numeric_limits<int64_t>::max();
  EXT_ENFORCE_INVALID(!(b < 0 && a > hi + b) && !(b > 0 && a < lo + b),
                      "ai.time: integer overflow.");
  return a - b;
}

int64_t CheckedMul(int64_t a, int64_t b) {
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

int64_t CheckedDiv(int64_t a, int64_t b) {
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
  size_t element_size = sizeof(int64_t);
  if (t.data_type == DataType::FLOAT)
    element_size = sizeof(float);
  else if (t.data_type == DataType::DOUBLE)
    element_size = sizeof(double);
  const bool valid_size =
      n >= 0 && static_cast<uint64_t>(n) <= std::numeric_limits<size_t>::max() / element_size &&
      t.size_bytes() == static_cast<size_t>(n) * element_size;
  EXT_ENFORCE_INVALID(valid_size, "ai.time: invalid tensor buffer size.");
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

int64_t ScaleDuration(int64_t duration, double factor, BinaryOp op) {
  if (factor == 1)
    return duration;
  if (factor == -1)
    return CheckedSub(0, duration);
  const double result = op == BinaryOp::Mul ? static_cast<double>(duration) * factor
                                            : static_cast<double>(duration) / factor;
  constexpr double limit = 0x1p63;
  const bool in_range = std::isfinite(result) && result >= -limit && result < limit;
  EXT_ENFORCE_INVALID(in_range, "ai.time: floating-point scaling overflow.");
  return static_cast<int64_t>(result);
}

template <typename Scalar>
void FloatingScaleOutput(const NodeProto &node, RuntimeContext &rt, const Tensor &duration,
                         const Tensor &factor, BinaryOp op) {
  const Shape shape = detail::BroadcastShape("ai.time", duration.shape, factor.shape);
  const int64_t count = ValidateShape(shape);
  const int64_t factor_count = factor.element_count();
  for (int64_t i = 0; i < factor_count; ++i) {
    Scalar value;
    std::memcpy(&value, factor.bytes() + (i * sizeof(value)), sizeof(value));
    EXT_ENFORCE_INVALID(std::isfinite(value), "ai.time: scale factor must be finite.");
    EXT_ENFORCE_INVALID(op != BinaryOp::Div || value != 0, "ai.time: division by zero.");
  }
  const size_t bytes = static_cast<size_t>(count) * sizeof(int64_t);
  Tensor out = rt.MakeOutputTensor(0, DataType::DURATION, shape, bytes);
  detail::CheckPreallocatedOutput("ai.time", "DURATION", DataType::DURATION, shape, bytes, out);
  const bool overlaps = Overlaps(out, duration) || Overlaps(out, factor);
  Tensor scratch;
  if (overlaps)
    scratch = rt.MakeTemporaryTensor(DataType::DURATION, shape, bytes);
  uint8_t *destination = overlaps ? scratch.mutable_bytes() : out.mutable_bytes();
  const auto write = [&](int64_t output_index, int64_t duration_index, int64_t factor_index) {
    int64_t duration_value;
    Scalar factor_value;
    std::memcpy(&duration_value, duration.bytes() + (duration_index * sizeof(duration_value)),
                sizeof(duration_value));
    std::memcpy(&factor_value, factor.bytes() + (factor_index * sizeof(factor_value)),
                sizeof(factor_value));
    const int64_t value = ScaleDuration(duration_value, static_cast<double>(factor_value), op);
    std::memcpy(destination + (output_index * sizeof(value)), &value, sizeof(value));
  };
  const int64_t duration_count = duration.element_count();
  if (duration.shape == factor.shape) {
    for (int64_t i = 0; i < count; ++i)
      write(i, i, i);
  } else if (duration_count == 1 || factor_count == 1) {
    for (int64_t i = 0; i < count; ++i)
      write(i, duration_count == 1 ? 0 : i, factor_count == 1 ? 0 : i);
  } else {
    const size_t rank = shape.size();
    const auto strides = [rank](const Shape &input) {
      Shape result;
      result.assign(rank, 0);
      int64_t stride = 1;
      for (size_t i = input.size(); i-- > 0;) {
        result[rank - input.size() + i] = input[i] == 1 ? 0 : stride;
        stride *= input[i];
      }
      return result;
    };
    const Shape duration_strides = strides(duration.shape);
    const Shape factor_strides = strides(factor.shape);
    for (int64_t i = 0; i < count; ++i) {
      int64_t remaining = i;
      int64_t duration_index = 0;
      int64_t factor_index = 0;
      for (size_t d = rank; d-- > 0;) {
        const int64_t coordinate = remaining % shape[d];
        remaining /= shape[d];
        duration_index += coordinate * duration_strides[d];
        factor_index += coordinate * factor_strides[d];
      }
      write(i, duration_index, factor_index);
    }
  }
  if (overlaps && bytes)
    std::memcpy(out.mutable_bytes(), scratch.bytes(), bytes);
  SetOutput(node, 0, std::move(out), rt);
}

template <typename T, typename Op>
void BinaryOutput(const NodeProto &node, RuntimeContext &rt, const Tensor &a, const Tensor &b,
                  int32_t result, Op op) {
  const Tensor x = AsInt64(a);
  const Tensor y = AsInt64(b);
  const Shape shape = detail::BroadcastShape("ai.time", x.shape, y.shape);
  const auto count = ValidateShape(shape);
  Tensor out = rt.MakeOutputTensor(0, result, shape, static_cast<size_t>(count) * sizeof(T));
  Tensor temporary;
  Tensor *destination = &out;
  if (Overlaps(out, a) || Overlaps(out, b)) {
    temporary = rt.MakeTemporaryTensor(result, shape, static_cast<size_t>(count) * sizeof(T));
    destination = &temporary;
  }
  detail::BinaryElementwiseInOut<int64_t, T>("ai.time", "INT64", DataType::INT64, "result", result,
                                             x, y, *destination, op);
  if (destination == &temporary && count)
    std::memcpy(out.mutable_bytes(), temporary.bytes(), static_cast<size_t>(count) * sizeof(T));
  SetOutput(node, 0, std::move(out), rt);
}

void RunBinary(const NodeProto &node, RuntimeContext &rt, BinaryOp op) {
  RequireInputCount(node, 2);
  RequireOutputCount(node, 1);
  const Tensor &a = GetInput(node, 0, rt);
  const Tensor &b = GetInput(node, 1, rt);
  const auto natural = core::schema::time::BinaryResultType(op, a.data_type, b.data_type);
  EXT_ENFORCE_INVALID(natural.has_value(), "ai.time:", node.op_type(), ": invalid input types.");
  const int64_t to = GetAttributeIntOrDefault(node, "to", *natural);
  EXT_ENFORCE_INVALID(core::schema::time::IsValidTarget(*natural, to), "ai.time:", node.op_type(),
                      ": invalid result type.");
  Validate(a);
  Validate(b);
  if (a.data_type == DataType::FLOAT || b.data_type == DataType::FLOAT ||
      a.data_type == DataType::DOUBLE || b.data_type == DataType::DOUBLE) {
    const Tensor &duration = a.data_type == DataType::DURATION ? a : b;
    const Tensor &factor = a.data_type == DataType::DURATION ? b : a;
    if (factor.data_type == DataType::FLOAT)
      FloatingScaleOutput<float>(node, rt, duration, factor, op);
    else
      FloatingScaleOutput<double>(node, rt, duration, factor, op);
    return;
  }
  if (op == BinaryOp::Div) {
    for (int64_t i = 0; i < b.element_count(); ++i) {
      int64_t value;
      std::memcpy(&value, b.bytes() + i * sizeof(value), sizeof(value));
      EXT_ENFORCE_INVALID(value != 0, "ai.time: division by zero.");
    }
  }
  const auto result = static_cast<int32_t>(to);
  if (result == DataType::FLOAT) {
    BinaryOutput<float>(node, rt, a, b, result, [](int64_t left, int64_t right) {
      EXT_ENFORCE_INVALID(right != 0, "ai.time: division by zero.");
      return static_cast<float>(left) / static_cast<float>(right);
    });
    return;
  }
  if (result == DataType::DOUBLE) {
    BinaryOutput<double>(node, rt, a, b, result, [](int64_t left, int64_t right) {
      EXT_ENFORCE_INVALID(right != 0, "ai.time: division by zero.");
      return static_cast<double>(left) / static_cast<double>(right);
    });
    return;
  }
  const auto compute = op == BinaryOp::Add   ? CheckedAdd
                       : op == BinaryOp::Sub ? CheckedSub
                       : op == BinaryOp::Mul ? CheckedMul
                                             : CheckedDiv;
  BinaryOutput<int64_t>(node, rt, a, b, result, compute);
}

void RunReduction(const NodeProto &node, RuntimeContext &rt, Reduction op) {
  RequireMinInputCount(node, 1);
  RequireOutputCount(node, 1);
  const Tensor &a = GetInput(node, 0, rt);
  EXT_ENFORCE_INVALID(IsTemporal(a.data_type) &&
                          (op != Reduction::Sum || a.data_type == DataType::DURATION) &&
                          node.input_size() <= 2,
                      "ai.time:", node.op_type(), ": invalid inputs.");
  Validate(a);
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
  const bool overlaps = Overlaps(out, a);
  const size_t bytes = static_cast<size_t>(out_count) * sizeof(int64_t);
  Tensor scratch;
  if (overlaps)
    scratch = rt.MakeTemporaryTensor(a.data_type, out_shape, bytes);
  int64_t *dest =
      reinterpret_cast<int64_t *>(overlaps ? scratch.mutable_bytes() : out.mutable_bytes());
  const int64_t *src = reinterpret_cast<const int64_t *>(a.bytes());
  const int64_t count = a.element_count();
  const int64_t factor = out_count == 0 ? 0 : count / out_count;
  EXT_ENFORCE_INVALID(op != Reduction::Mean || factor != 0 || out_count == 0,
                      "ai.time: mean of an empty reduction.");
  Tensor remainder_buffer;
  int64_t *remainder = nullptr;
  if (op == Reduction::Mean && out_count) {
    remainder_buffer = rt.MakeTemporaryTensor(DataType::INT64, out_shape, bytes);
    remainder = reinterpret_cast<int64_t *>(remainder_buffer.mutable_bytes());
    std::fill_n(remainder, static_cast<size_t>(out_count), int64_t{0});
  }
  for (int64_t i = 0; i < out_count; ++i) {
    dest[i] = op == Reduction::Min   ? std::numeric_limits<int64_t>::max()
              : op == Reduction::Max ? std::numeric_limits<int64_t>::min()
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
    if (op == Reduction::Min)
      dest[index] = std::min(dest[index], src[i]);
    else if (op == Reduction::Max)
      dest[index] = std::max(dest[index], src[i]);
    else if (op == Reduction::Sum)
      dest[index] = CheckedAdd(dest[index], src[i]);
    else {
      dest[index] = CheckedAdd(dest[index], src[i] / factor);
      auto &r = remainder[static_cast<size_t>(index)];
      r += src[i] % factor;
      dest[index] = CheckedAdd(dest[index], r / factor);
      r %= factor;
    }
  }
  if (op == Reduction::Mean) {
    for (int64_t i = 0; i < out_count; ++i) {
      if (dest[i] > 0 && remainder[static_cast<size_t>(i)] < 0)
        --dest[i];
      if (dest[i] < 0 && remainder[static_cast<size_t>(i)] > 0)
        ++dest[i];
    }
  }
  if (overlaps && bytes) {
    std::memcpy(out.mutable_bytes(), scratch.bytes(), bytes);
  }
  SetOutput(node, 0, std::move(out), rt);
}

} // namespace

core::shapes::PeakMemoryEstimate
ComputePeakMemory(core::symbolic::Device, const NodeProto &node,
                  const std::vector<core::symbolic::SymShape> &inputs) {
  const bool reduction = node.op_type().sv().starts_with("Reduce");
  if (!peak_memory_detail::PeakMemoryShapesAvailable(inputs, reduction ? 1 : 2, 2))
    return core::shapes::UnknownPeakMemory(node.domain(), node.op_type());
  // For a nonempty input, the reduction output has at most as many elements.
  // Empty inputs cannot overlap the output; an empty mean is either empty or rejected.
  const auto shape = reduction ? inputs[0] : core::shapes::BroadcastShapes(inputs[0], inputs[1]);
  const int64_t bytes_per_element = node.op_type() == "ReduceMean" ? 16 : 8;
  return {peak_memory_detail::PeakMemoryMultiply(core::symbolic::SymDim(bytes_per_element),
                                                 peak_memory_detail::PeakMemoryElements(shape)),
          std::nullopt};
}

void Add::Run(RuntimeContext &rt) { RunBinary(*node_, rt, BinaryOp::Add); }
void Sub::Run(RuntimeContext &rt) { RunBinary(*node_, rt, BinaryOp::Sub); }
void Mul::Run(RuntimeContext &rt) { RunBinary(*node_, rt, BinaryOp::Mul); }
void Div::Run(RuntimeContext &rt) { RunBinary(*node_, rt, BinaryOp::Div); }
void ReduceSum::Run(RuntimeContext &rt) { RunReduction(*node_, rt, Reduction::Sum); }
void ReduceMean::Run(RuntimeContext &rt) { RunReduction(*node_, rt, Reduction::Mean); }
void ReduceMin::Run(RuntimeContext &rt) { RunReduction(*node_, rt, Reduction::Min); }
void ReduceMax::Run(RuntimeContext &rt) { RunReduction(*node_, rt, Reduction::Max); }

void Cast::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputCount(node, 1);
  RequireOutputCount(node, 1);
  const Tensor &a = GetInput(node, 0, rt);
  const auto to = GetRequiredAttributeInt(node, "to");
  EXT_ENFORCE_INVALID(
      (IsTemporal(a.data_type) || a.data_type == DataType::INT64) &&
          (to == DataType::INT64 || to == DataType::TIMESTAMP || to == DataType::DURATION),
      "ai.time:Cast: invalid input or target type.");
  Validate(a);
  Tensor out = rt.MakeOutputTensor(0, static_cast<int32_t>(to), a.shape, a.size_bytes());
  if (a.size_bytes())
    std::memmove(out.mutable_bytes(), a.bytes(), a.size_bytes());
  SetOutput(node, 0, std::move(out), rt);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::ai_time
