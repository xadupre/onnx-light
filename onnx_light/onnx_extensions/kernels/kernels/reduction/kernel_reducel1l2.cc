// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/reduction/include_reduction_kernels.h"

#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/float16_promote.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/runtime_context.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

namespace {

int64_t ResolveAxis(int64_t axis, int64_t rank) {
  const int64_t resolved = axis < 0 ? axis + rank : axis;
  EXT_ENFORCE_INVALID(resolved >= 0 && resolved < rank,
                      "kernel::ReduceL1L2: axis is out of range.");
  return resolved;
}

Shape ComputeOutputShape(const Shape &input_shape, const Shape &is_reduced, bool keepdims) {
  Shape out_shape;
  out_shape.reserve(input_shape.size());
  for (size_t d = 0; d < input_shape.size(); ++d) {
    if (is_reduced[d]) {
      if (keepdims) {
        out_shape.push_back(1);
      }
    } else {
      out_shape.push_back(input_shape[d]);
    }
  }
  return out_shape;
}

Shape RowMajorStrides(const Shape &shape) {
  Shape strides;
  strides.assign(shape.size(), 1);
  for (size_t i = shape.size(); i-- > 1;) {
    strides[i - 1] = strides[i] * shape[i];
  }
  return strides;
}

void ValidateType(const Tensor &t, ReduceL1L2::Mode mode, const char *name) {
  static_cast<void>(mode);
  EXT_ENFORCE_INVALID(t.data_type == DataType::FLOAT || t.data_type == DataType::DOUBLE ||
                          t.data_type == DataType::INT32 || t.data_type == DataType::INT64 ||
                          t.data_type == DataType::UINT32 || t.data_type == DataType::UINT64 ||
                          core::runtime::IsHalfPrecision(t.data_type),
                      "kernel::ReduceL1L2: ", name,
                      " must be a FLOAT, FLOAT16, BFLOAT16, DOUBLE, INT32, INT64, UINT32 or "
                      "UINT64 tensor.");
}

// Accumulator type: floating-point types accumulate in their own precision,
// integer types accumulate exactly in a 64-bit unsigned integer (wrapping).
template <typename T>
using AccumulatorType = std::conditional_t<std::is_floating_point_v<T>, T, uint64_t>;

// Returns |v| for L1 or v*v for L2 / SumSquare in the accumulator type.
template <typename T> AccumulatorType<T> Contribution(T v, bool absolute) {
  using Acc = AccumulatorType<T>;
  if constexpr (std::is_floating_point_v<T>) {
    return absolute ? std::fabs(v) : v * v;
  } else {
    Acc u = static_cast<Acc>(v);
    if (absolute) {
      if constexpr (std::is_signed_v<T>) {
        if (v < 0) {
          u = Acc(0) - u;
        }
      }
      return u;
    }
    return u * u;
  }
}

// Accumulates either |x| (L1) or x*x (L2 / SumSquare) per output element, then
// for L2 applies sqrt(.) to every element. The output layout used by the inner
// loop is the "no-keepdims" shape; callers that pass a ``keepdims`` output
// share the same byte buffer because element count and row-major layout match.
template <typename T>
void L1L2ReduceT(const Tensor &data, const Shape &is_reduced, const Shape &output_shape_noreduce,
                 ReduceL1L2::Mode mode, Tensor &output) {
  using Acc = AccumulatorType<T>;
  const Shape out_strides = RowMajorStrides(output_shape_noreduce);
  const int64_t out_count = output.element_count();
  std::vector<Acc> sums(static_cast<size_t>(out_count), Acc(0));

  const T *px = data.As<T>();
  const bool absolute = mode == ReduceL1L2::Mode::kL1;
  const int64_t rank = static_cast<int64_t>(data.shape.size());
  Shape idx;
  idx.assign(static_cast<size_t>(rank), 0);
  const int64_t total = data.element_count();
  for (int64_t i = 0; i < total; ++i) {
    int64_t out_offset = 0;
    size_t out_dim = 0;
    for (int64_t d = 0; d < rank; ++d) {
      if (!is_reduced[static_cast<size_t>(d)]) {
        out_offset += idx[static_cast<size_t>(d)] * out_strides[out_dim];
        ++out_dim;
      }
    }
    sums[static_cast<size_t>(out_offset)] += Contribution<T>(px[i], absolute);

    for (int64_t d = rank - 1; d >= 0; --d) {
      ++idx[static_cast<size_t>(d)];
      if (idx[static_cast<size_t>(d)] < data.shape[static_cast<size_t>(d)]) {
        break;
      }
      idx[static_cast<size_t>(d)] = 0;
    }
  }

  T *py = output.As<T>();
  for (int64_t i = 0; i < out_count; ++i) {
    const Acc sum = sums[static_cast<size_t>(i)];
    if (mode != ReduceL1L2::Mode::kL2) {
      py[i] = static_cast<T>(sum);
    } else if constexpr (std::is_floating_point_v<T>) {
      py[i] = std::sqrt(sum);
    } else {
      py[i] = static_cast<T>(std::sqrt(static_cast<double>(sum)));
    }
  }
}

void ReduceNorm(const Tensor &data, const Shape &is_reduced, const Shape &out_shape_noreduce,
                ReduceL1L2::Mode mode, Tensor &output) {
  if (core::runtime::IsHalfPrecision(data.data_type)) {
    const auto op = mode == ReduceL1L2::Mode::kL1   ? reduction_detail::HalfReduction::L1
                    : mode == ReduceL1L2::Mode::kL2 ? reduction_detail::HalfReduction::L2
                                                    : reduction_detail::HalfReduction::SumSquare;
    reduction_detail::ReduceHalf(data, is_reduced, op, output, std::numeric_limits<int64_t>::max());
    return;
  }
  switch (data.data_type) {
  case DataType::DOUBLE:
    L1L2ReduceT<double>(data, is_reduced, out_shape_noreduce, mode, output);
    break;
  case DataType::INT32:
    L1L2ReduceT<int32_t>(data, is_reduced, out_shape_noreduce, mode, output);
    break;
  case DataType::INT64:
    L1L2ReduceT<int64_t>(data, is_reduced, out_shape_noreduce, mode, output);
    break;
  case DataType::UINT32:
    L1L2ReduceT<uint32_t>(data, is_reduced, out_shape_noreduce, mode, output);
    break;
  case DataType::UINT64:
    L1L2ReduceT<uint64_t>(data, is_reduced, out_shape_noreduce, mode, output);
    break;
  default:
    L1L2ReduceT<float>(data, is_reduced, out_shape_noreduce, mode, output);
    break;
  }
}

template <typename T>
void L1L2NoopElementwiseT(const Tensor &data, ReduceL1L2::Mode mode, Tensor &output) {
  const T *px = data.As<T>();
  T *py = output.As<T>();
  const int64_t total = data.element_count();
  const bool absolute = mode != ReduceL1L2::Mode::kSumSquare;
  for (int64_t i = 0; i < total; ++i) {
    py[i] = static_cast<T>(Contribution<T>(px[i], absolute));
  }
}

// Applies the per-element transform implied by ``mode`` without performing any
// reduction. ONNX's ``noop_with_empty_axes`` semantics for these reductions
// still apply the element-wise function (``|x|`` for L1, ``x*x`` for
// SumSquare, ``sqrt(x*x) == |x|`` for L2); only the summation across axes is
// skipped. This matches the behaviour of the ONNX reference implementation
// and onnxruntime.
void L1L2NoopElementwise(const Tensor &data, ReduceL1L2::Mode mode, Tensor &output) {
  EXT_ENFORCE_INVALID(data.size_bytes() == output.size_bytes(),
                      "kernel::ReduceL1L2: input buffer size mismatch.");
  if (core::runtime::IsHalfPrecision(data.data_type)) {
    const auto *px = reinterpret_cast<const uint16_t *>(data.bytes());
    auto *py = reinterpret_cast<uint16_t *>(output.mutable_bytes());
    const int64_t count = data.element_count();
    if (mode == ReduceL1L2::Mode::kSumSquare) {
      const bool fp16 = data.data_type == DataType::FLOAT16;
      for (int64_t i = 0; i < count; ++i) {
        const float v = fp16 ? Float16BitsToFloat(px[i]) : Bfloat16BitsToFloat(px[i]);
        py[i] = fp16 ? FloatToFloat16Bits(v * v) : FloatToBfloat16Bits(v * v);
      }
      return;
    }
    // FLOAT16 and BFLOAT16 both store the sign in the high bit.
    for (int64_t i = 0; i < count; ++i) {
      py[i] = px[i] & 0x7fff;
    }
    return;
  }
  switch (data.data_type) {
  case DataType::DOUBLE:
    L1L2NoopElementwiseT<double>(data, mode, output);
    break;
  case DataType::INT32:
    L1L2NoopElementwiseT<int32_t>(data, mode, output);
    break;
  case DataType::INT64:
    L1L2NoopElementwiseT<int64_t>(data, mode, output);
    break;
  case DataType::UINT32:
    L1L2NoopElementwiseT<uint32_t>(data, mode, output);
    break;
  case DataType::UINT64:
    L1L2NoopElementwiseT<uint64_t>(data, mode, output);
    break;
  default:
    L1L2NoopElementwiseT<float>(data, mode, output);
    break;
  }
}

} // namespace

Tensor ReduceL1L2::operator()(const Tensor &data, bool keepdims, bool noop_with_empty_axes,
                              RuntimeContext *rt) const {
  ValidateType(data, mode_, "data");
  const int64_t rank = static_cast<int64_t>(data.shape.size());
  Shape is_reduced;
  is_reduced.assign(static_cast<size_t>(rank), 0);
  if (!noop_with_empty_axes) {
    std::fill(is_reduced.begin(), is_reduced.end(), 1);
  }
  const Shape out_shape = ComputeOutputShape(data.shape, is_reduced, keepdims);
  int64_t out_count = 1;
  for (int64_t d : out_shape) {
    out_count *= d;
  }
  const size_t out_n_bytes = static_cast<size_t>(out_count) * ElementSize(data.data_type);
  Tensor out = rt ? rt->MakeOutputTensor(0, data.data_type, out_shape, out_n_bytes)
                  : MakeOutputTensor(data.data_type, out_shape, out_n_bytes, nullptr);
  (*this)(data, keepdims, noop_with_empty_axes, out);
  return out;
}

void ReduceL1L2::operator()(const Tensor &data, bool keepdims, bool noop_with_empty_axes,
                            Tensor &output) const {
  ValidateType(data, mode_, "data");
  EXT_ENFORCE_INVALID(output.data_type == data.data_type,
                      "kernel::ReduceL1L2: output type must match data type.");
  const int64_t rank = static_cast<int64_t>(data.shape.size());
  Shape is_reduced;
  is_reduced.assign(static_cast<size_t>(rank), 0);
  if (!noop_with_empty_axes) {
    std::fill(is_reduced.begin(), is_reduced.end(), 1);
  }
  const Shape expected_out_shape = ComputeOutputShape(data.shape, is_reduced, keepdims);
  EXT_ENFORCE_INVALID(
      output.shape == expected_out_shape,
      "kernel::ReduceL1L2 preallocated output shape does not match expected shape.");
  const int64_t out_count = output.element_count();
  EXT_ENFORCE_INVALID(
      output.size_bytes() == static_cast<size_t>(out_count) * ElementSize(data.data_type),
      "kernel::ReduceL1L2 preallocated output buffer has unexpected size in bytes.");

  if (noop_with_empty_axes) {
    L1L2NoopElementwise(data, mode_, output);
    return;
  }
  const Shape out_shape_noreduce = ComputeOutputShape(data.shape, is_reduced, /*keepdims=*/false);
  ReduceNorm(data, is_reduced, out_shape_noreduce, mode_, output);
}

Tensor ReduceL1L2::operator()(const Tensor &data, const Tensor &axes, bool keepdims,
                              bool noop_with_empty_axes, RuntimeContext *rt) const {
  ValidateType(data, mode_, "data");
  EXT_ENFORCE_INVALID(axes.data_type == static_cast<int32_t>(DataType::INT64),
                      "kernel::ReduceL1L2: axes must be an INT64 tensor.");
  const int64_t rank = static_cast<int64_t>(data.shape.size());
  Shape is_reduced;
  is_reduced.assign(static_cast<size_t>(rank), 0);
  const int64_t naxes = axes.element_count();
  if (naxes == 0) {
    if (!noop_with_empty_axes) {
      std::fill(is_reduced.begin(), is_reduced.end(), 1);
    }
  } else {
    const int64_t *pa = axes.AsInt64();
    for (int64_t i = 0; i < naxes; ++i) {
      const int64_t a = ResolveAxis(pa[i], rank);
      is_reduced[static_cast<size_t>(a)] = 1;
    }
  }
  const Shape out_shape = ComputeOutputShape(data.shape, is_reduced, keepdims);
  int64_t out_count = 1;
  for (int64_t d : out_shape) {
    out_count *= d;
  }
  const size_t out_n_bytes = static_cast<size_t>(out_count) * ElementSize(data.data_type);
  Tensor out = rt ? rt->MakeOutputTensor(0, data.data_type, out_shape, out_n_bytes)
                  : MakeOutputTensor(data.data_type, out_shape, out_n_bytes, nullptr);
  (*this)(data, axes, keepdims, noop_with_empty_axes, out);
  return out;
}

void ReduceL1L2::operator()(const Tensor &data, const Tensor &axes, bool keepdims,
                            bool noop_with_empty_axes, Tensor &output) const {
  ValidateType(data, mode_, "data");
  EXT_ENFORCE_INVALID(output.data_type == data.data_type,
                      "kernel::ReduceL1L2: output type must match data type.");
  EXT_ENFORCE_INVALID(axes.data_type == static_cast<int32_t>(DataType::INT64),
                      "kernel::ReduceL1L2: axes must be an INT64 tensor.");
  const int64_t rank = static_cast<int64_t>(data.shape.size());

  Shape is_reduced;
  is_reduced.assign(static_cast<size_t>(rank), 0);
  const int64_t naxes = axes.element_count();
  if (naxes == 0) {
    if (!noop_with_empty_axes) {
      std::fill(is_reduced.begin(), is_reduced.end(), 1);
    }
  } else {
    const int64_t *pa = axes.AsInt64();
    for (int64_t i = 0; i < naxes; ++i) {
      const int64_t a = ResolveAxis(pa[i], rank);
      is_reduced[static_cast<size_t>(a)] = 1;
    }
  }
  const Shape expected_out_shape = ComputeOutputShape(data.shape, is_reduced, keepdims);
  EXT_ENFORCE_INVALID(
      output.shape == expected_out_shape,
      "kernel::ReduceL1L2 preallocated output shape does not match expected shape.");
  const int64_t out_count = output.element_count();
  EXT_ENFORCE_INVALID(
      output.size_bytes() == static_cast<size_t>(out_count) * ElementSize(data.data_type),
      "kernel::ReduceL1L2 preallocated output buffer has unexpected size in bytes.");

  if (naxes == 0 && noop_with_empty_axes) {
    L1L2NoopElementwise(data, mode_, output);
    return;
  }
  const Shape out_shape_noreduce = ComputeOutputShape(data.shape, is_reduced, /*keepdims=*/false);
  ReduceNorm(data, is_reduced, out_shape_noreduce, mode_, output);
}

void ReduceL1::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireMinInputCount(node, 1);
  EXT_ENFORCE_INVALID(!(node.input_size() > 2), "RunNode: op '", node.op_type(),
                      "' expects at most 2 inputs.");
  RequireOutputCount(node, 1);
  const bool keepdims = GetAttributeIntOrDefault(node, "keepdims", 1) != 0;
  const bool noop_with_empty_axes = GetAttributeIntOrDefault(node, "noop_with_empty_axes", 0) != 0;
  const std::vector<int64_t> axes_attr = GetAttributeIntsOrDefault(node, "axes", {});
  const bool has_axes_attr = !axes_attr.empty();
  const Tensor axes_attr_tensor =
      axes_attr.empty() ? Tensor()
                        : Tensor::FromInt64({static_cast<int64_t>(axes_attr.size())}, axes_attr);
  const Tensor &data = GetInput(node, 0, rt);
  const Tensor *axes_input = GetOptionalInput(node, 1, rt);
  if (axes_input != nullptr) {
    SetOutput(node, 0, (*this)(data, *axes_input, keepdims, noop_with_empty_axes, &rt), rt);
    return;
  }
  if (has_axes_attr) {
    SetOutput(node, 0, (*this)(data, axes_attr_tensor, keepdims, noop_with_empty_axes, &rt), rt);
    return;
  }
  SetOutput(node, 0, (*this)(data, keepdims, noop_with_empty_axes, &rt), rt);
}

void ReduceL2::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireMinInputCount(node, 1);
  EXT_ENFORCE_INVALID(!(node.input_size() > 2), "RunNode: op '", node.op_type(),
                      "' expects at most 2 inputs.");
  RequireOutputCount(node, 1);
  const bool keepdims = GetAttributeIntOrDefault(node, "keepdims", 1) != 0;
  const bool noop_with_empty_axes = GetAttributeIntOrDefault(node, "noop_with_empty_axes", 0) != 0;
  const std::vector<int64_t> axes_attr = GetAttributeIntsOrDefault(node, "axes", {});
  const bool has_axes_attr = !axes_attr.empty();
  const Tensor axes_attr_tensor =
      axes_attr.empty() ? Tensor()
                        : Tensor::FromInt64({static_cast<int64_t>(axes_attr.size())}, axes_attr);
  const Tensor &data = GetInput(node, 0, rt);
  const Tensor *axes_input = GetOptionalInput(node, 1, rt);
  if (axes_input != nullptr) {
    SetOutput(node, 0, (*this)(data, *axes_input, keepdims, noop_with_empty_axes, &rt), rt);
    return;
  }
  if (has_axes_attr) {
    SetOutput(node, 0, (*this)(data, axes_attr_tensor, keepdims, noop_with_empty_axes, &rt), rt);
    return;
  }
  SetOutput(node, 0, (*this)(data, keepdims, noop_with_empty_axes, &rt), rt);
}

void ReduceSumSquare::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireMinInputCount(node, 1);
  EXT_ENFORCE_INVALID(!(node.input_size() > 2), "RunNode: op '", node.op_type(),
                      "' expects at most 2 inputs.");
  RequireOutputCount(node, 1);
  const bool keepdims = GetAttributeIntOrDefault(node, "keepdims", 1) != 0;
  const bool noop_with_empty_axes = GetAttributeIntOrDefault(node, "noop_with_empty_axes", 0) != 0;
  const std::vector<int64_t> axes_attr = GetAttributeIntsOrDefault(node, "axes", {});
  const bool has_axes_attr = !axes_attr.empty();
  const Tensor axes_attr_tensor =
      axes_attr.empty() ? Tensor()
                        : Tensor::FromInt64({static_cast<int64_t>(axes_attr.size())}, axes_attr);
  const Tensor &data = GetInput(node, 0, rt);
  const Tensor *axes_input = GetOptionalInput(node, 1, rt);
  if (axes_input != nullptr) {
    SetOutput(node, 0, (*this)(data, *axes_input, keepdims, noop_with_empty_axes, &rt), rt);
    return;
  }
  if (has_axes_attr) {
    SetOutput(node, 0, (*this)(data, axes_attr_tensor, keepdims, noop_with_empty_axes, &rt), rt);
    return;
  }
  SetOutput(node, 0, (*this)(data, keepdims, noop_with_empty_axes, &rt), rt);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
