// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/reduction/include_reduction_kernels.h"

#include "onnx_core/runtime/kernels/float16_promote.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/runtime_context.h"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

namespace {

int64_t ResolveAxis(int64_t axis, int64_t rank) {
  const int64_t resolved = axis < 0 ? axis + rank : axis;
  EXT_ENFORCE_INVALID(resolved >= 0 && resolved < rank,
                      "kernel::ReduceProd: axis is out of range.");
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

void ValidateDataType(const Tensor &t, const char *name) {
  EXT_ENFORCE_INVALID(t.data_type == static_cast<int32_t>(DataType::FLOAT) ||
                          t.data_type == static_cast<int32_t>(DataType::DOUBLE) ||
                          t.data_type == static_cast<int32_t>(DataType::INT32) ||
                          t.data_type == static_cast<int32_t>(DataType::INT64) ||
                          t.data_type == static_cast<int32_t>(DataType::UINT32) ||
                          t.data_type == static_cast<int32_t>(DataType::UINT64) ||
                          core::runtime::IsHalfPrecision(t.data_type),
                      "kernel::ReduceProd: ", name,
                      " must be a FLOAT, FLOAT16, BFLOAT16, DOUBLE, INT32, INT64, UINT32 or UINT64 "
                      "tensor.");
}

// Multiplies elements of ``data`` into the output buffer. The empty-set
// identity for ``prod`` is ``1`` so the output buffer is initialized to
// ``1`` before the reduction loop.
template <typename T> T Multiply(T lhs, T rhs) {
  if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
    using U = std::make_unsigned_t<T>;
    return static_cast<T>(static_cast<U>(static_cast<U>(lhs) * static_cast<U>(rhs)));
  } else {
    return lhs * rhs;
  }
}

template <typename T>
void ProdReduce(const Tensor &data, const Shape &is_reduced, const Shape &output_shape_noreduce,
                Tensor &output) {
  const Shape out_strides = RowMajorStrides(output_shape_noreduce);
  T *py = output.As<T>();
  const int64_t out_count = output.element_count();
  for (int64_t i = 0; i < out_count; ++i) {
    py[i] = static_cast<T>(1);
  }

  const T *px = data.As<T>();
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
    py[out_offset] = Multiply(py[out_offset], px[i]);
    for (int64_t d = rank - 1; d >= 0; --d) {
      ++idx[static_cast<size_t>(d)];
      if (idx[static_cast<size_t>(d)] < data.shape[static_cast<size_t>(d)]) {
        break;
      }
      idx[static_cast<size_t>(d)] = 0;
    }
  }
}

void ReduceProduct(const Tensor &data, const Shape &is_reduced, const Shape &out_shape_noreduce,
                   Tensor &output) {
  if (core::runtime::IsHalfPrecision(data.data_type)) {
    reduction_detail::ReduceHalf(data, is_reduced, reduction_detail::HalfReduction::Product, output,
                                 std::numeric_limits<int64_t>::max());
  } else if (data.data_type == DataType::DOUBLE) {
    ProdReduce<double>(data, is_reduced, out_shape_noreduce, output);
  } else if (data.data_type == DataType::INT32) {
    ProdReduce<int32_t>(data, is_reduced, out_shape_noreduce, output);
  } else if (data.data_type == DataType::INT64) {
    ProdReduce<int64_t>(data, is_reduced, out_shape_noreduce, output);
  } else if (data.data_type == DataType::UINT32) {
    ProdReduce<uint32_t>(data, is_reduced, out_shape_noreduce, output);
  } else if (data.data_type == DataType::UINT64) {
    ProdReduce<uint64_t>(data, is_reduced, out_shape_noreduce, output);
  } else {
    ProdReduce<float>(data, is_reduced, out_shape_noreduce, output);
  }
}

} // namespace

Tensor ReduceProd::operator()(const Tensor &data, bool keepdims, bool noop_with_empty_axes,
                              RuntimeContext *rt) const {
  ValidateDataType(data, "data");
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

void ReduceProd::operator()(const Tensor &data, bool keepdims, bool noop_with_empty_axes,
                            Tensor &output) const {
  ValidateDataType(data, "data");
  ValidateDataType(output, "output");
  EXT_ENFORCE_INVALID(output.data_type == data.data_type,
                      "kernel::ReduceProd: output type must match data type.");
  const int64_t rank = static_cast<int64_t>(data.shape.size());
  Shape is_reduced;
  is_reduced.assign(static_cast<size_t>(rank), 0);
  if (!noop_with_empty_axes) {
    std::fill(is_reduced.begin(), is_reduced.end(), 1);
  }
  const Shape expected_out_shape = ComputeOutputShape(data.shape, is_reduced, keepdims);
  EXT_ENFORCE_INVALID(
      output.shape == expected_out_shape,
      "kernel::ReduceProd preallocated output shape does not match expected shape.");
  const int64_t out_count = output.element_count();
  EXT_ENFORCE_INVALID(
      output.size_bytes() == static_cast<size_t>(out_count) * ElementSize(data.data_type),
      "kernel::ReduceProd preallocated output buffer has unexpected size in bytes.");

  if (noop_with_empty_axes) {
    EXT_ENFORCE_INVALID(data.size_bytes() == output.size_bytes(),
                        "kernel::ReduceProd: input buffer size mismatch.");
    if (data.size_bytes() != 0) {
      std::memcpy(output.mutable_bytes(), data.bytes(), data.size_bytes());
    }
    return;
  }
  const Shape out_shape_noreduce = ComputeOutputShape(data.shape, is_reduced, /*keepdims=*/false);
  ReduceProduct(data, is_reduced, out_shape_noreduce, output);
}

Tensor ReduceProd::operator()(const Tensor &data, const Tensor &axes, bool keepdims,
                              bool noop_with_empty_axes, RuntimeContext *rt) const {
  ValidateDataType(data, "data");
  EXT_ENFORCE_INVALID(axes.data_type == static_cast<int32_t>(DataType::INT64),
                      "kernel::ReduceProd: axes must be an INT64 tensor.");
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

void ReduceProd::operator()(const Tensor &data, const Tensor &axes, bool keepdims,
                            bool noop_with_empty_axes, Tensor &output) const {
  ValidateDataType(data, "data");
  ValidateDataType(output, "output");
  EXT_ENFORCE_INVALID(output.data_type == data.data_type,
                      "kernel::ReduceProd: output type must match data type.");
  EXT_ENFORCE_INVALID(axes.data_type == static_cast<int32_t>(DataType::INT64),
                      "kernel::ReduceProd: axes must be an INT64 tensor.");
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
      "kernel::ReduceProd preallocated output shape does not match expected shape.");
  const int64_t out_count = output.element_count();
  EXT_ENFORCE_INVALID(
      output.size_bytes() == static_cast<size_t>(out_count) * ElementSize(data.data_type),
      "kernel::ReduceProd preallocated output buffer has unexpected size in bytes.");

  if (naxes == 0 && noop_with_empty_axes) {
    EXT_ENFORCE_INVALID(data.size_bytes() == output.size_bytes(),
                        "kernel::ReduceProd: input buffer size mismatch.");
    if (data.size_bytes() != 0) {
      std::memcpy(output.mutable_bytes(), data.bytes(), data.size_bytes());
    }
    return;
  }
  const Shape out_shape_noreduce = ComputeOutputShape(data.shape, is_reduced, /*keepdims=*/false);
  ReduceProduct(data, is_reduced, out_shape_noreduce, output);
}

void ReduceProd::Run(RuntimeContext &rt) {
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
