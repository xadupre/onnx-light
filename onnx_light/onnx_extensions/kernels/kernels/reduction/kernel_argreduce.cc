// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/reduction/include_reduction_kernels.h"

#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/runtime_context.h"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

namespace {

// Resolves a possibly-negative axis (ONNX semantics: ``axis`` in
// ``[-rank, rank - 1]``) to a non-negative axis. Throws on out-of-range.
int64_t ResolveAxis(int64_t axis, int64_t rank) {
  const int64_t resolved = axis < 0 ? axis + rank : axis;
  EXT_ENFORCE_INVALID(resolved >= 0 && resolved < rank, "kernel::ArgReduce: axis is out of range.");
  return resolved;
}

// Output shape of an argmax/argmin reduction along ``axis``: the reduced
// dimension is either dropped (``keepdims=false``) or replaced by 1.
Shape ArgReduceOutputShape(const Shape &in_shape, int64_t axis, bool keepdims) {
  Shape out;
  out.reserve(in_shape.size());
  for (int64_t d = 0; d < static_cast<int64_t>(in_shape.size()); ++d) {
    if (d == axis) {
      if (keepdims) {
        out.push_back(1);
      }
    } else {
      out.push_back(in_shape[static_cast<size_t>(d)]);
    }
  }
  return out;
}

void ValidateNumeric(const Tensor &t, const char *name) {
  switch (t.data_type) {
  case DataType::FLOAT:
  case DataType::FLOAT16:
  case DataType::BFLOAT16:
  case DataType::DOUBLE:
  case DataType::INT8:
  case DataType::INT16:
  case DataType::INT32:
  case DataType::INT64:
  case DataType::UINT8:
  case DataType::UINT16:
  case DataType::UINT32:
  case DataType::UINT64:
    return;
  default:
    EXT_THROW_INVALID("kernel::ArgReduce: ", name, " has unsupported data type ", t.data_type,
                      ", only supports FLOAT, FLOAT16, BFLOAT16, DOUBLE, INT8, INT16, INT32, "
                      "INT64, UINT8, UINT16, UINT32 and UINT64 tensors.");
  }
}

// Reduces one tensor of stored element type ``TStored``; values are compared
// after ``decode`` (identity for native types, widening to float for
// FLOAT16/BFLOAT16) so that no precision is lost for wide types.
template <typename TStored, typename Decode>
void ArgReduceImpl(const Tensor &data, int64_t *py, int64_t outer, int64_t axis_size, int64_t inner,
                   bool is_max, bool select_last_index, Decode decode) {
  const TStored *px = reinterpret_cast<const TStored *>(data.bytes());
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t i = 0; i < inner; ++i) {
      const TStored *base = px + o * axis_size * inner + i;
      auto best = decode(base[0]);
      int64_t best_idx = 0;
      for (int64_t k = 1; k < axis_size; ++k) {
        const auto v = decode(base[k * inner]);
        bool replace;
        if (select_last_index) {
          // Keep the index of the last occurrence of the extremum.
          replace = is_max ? (v >= best) : (v <= best);
        } else {
          replace = is_max ? (v > best) : (v < best);
        }
        if (replace) {
          best = v;
          best_idx = k;
        }
      }
      py[o * inner + i] = best_idx;
    }
  }
}

void ValidateInt64(const Tensor &t, const char *name) {
  EXT_ENFORCE_INVALID(t.data_type == static_cast<int32_t>(DataType::INT64),
                      "kernel::ArgReduce: ", name, " must be an INT64 tensor.");
}

} // namespace

Tensor ArgReduce::operator()(const Tensor &data, int64_t axis, bool keepdims,
                             bool select_last_index, RuntimeContext *rt) const {
  ValidateNumeric(data, "data");
  const int64_t rank = static_cast<int64_t>(data.shape.size());
  EXT_ENFORCE_INVALID(rank > 0, "kernel::ArgReduce: data must have at least one dimension.");
  const int64_t resolved_axis = ResolveAxis(axis, rank);

  const Shape out_shape = ArgReduceOutputShape(data.shape, resolved_axis, keepdims);
  int64_t out_count = 1;
  for (int64_t d : out_shape) {
    out_count *= d;
  }
  const size_t out_n_bytes = static_cast<size_t>(out_count) * sizeof(int64_t);
  Tensor out =
      rt ? rt->MakeOutputTensor(0, static_cast<int32_t>(DataType::INT64), out_shape, out_n_bytes)
         : MakeOutputTensor(static_cast<int32_t>(DataType::INT64), out_shape, out_n_bytes, nullptr);
  (*this)(data, axis, keepdims, select_last_index, out);
  return out;
}

void ArgReduce::operator()(const Tensor &data, int64_t axis, bool keepdims, bool select_last_index,
                           Tensor &output) const {
  ValidateNumeric(data, "data");
  ValidateInt64(output, "output");
  const int64_t rank = static_cast<int64_t>(data.shape.size());
  EXT_ENFORCE_INVALID(rank > 0, "kernel::ArgReduce: data must have at least one dimension.");
  const int64_t resolved_axis = ResolveAxis(axis, rank);

  const Shape expected_out_shape = ArgReduceOutputShape(data.shape, resolved_axis, keepdims);
  EXT_ENFORCE_INVALID(output.shape == expected_out_shape,
                      "kernel::ArgReduce preallocated output shape does not match expected.");
  const int64_t out_count = output.element_count();
  EXT_ENFORCE_INVALID(output.size_bytes() == static_cast<size_t>(out_count) * sizeof(int64_t),
                      "kernel::ArgReduce preallocated output buffer has unexpected size.");

  // Decompose the input layout into: outer (dims before axis), the reduced
  // ``axis_size`` dim, inner (dims after axis). The output is laid out as
  // ``outer * inner`` int64 values (same in either ``keepdims`` mode because
  // the byte buffer is identical; only the ``shape`` vector differs).
  int64_t outer = 1;
  for (int64_t d = 0; d < resolved_axis; ++d) {
    outer *= data.shape[static_cast<size_t>(d)];
  }
  const int64_t axis_size = data.shape[static_cast<size_t>(resolved_axis)];
  int64_t inner = 1;
  for (int64_t d = resolved_axis + 1; d < rank; ++d) {
    inner *= data.shape[static_cast<size_t>(d)];
  }
  EXT_ENFORCE_INVALID(axis_size > 0, "kernel::ArgReduce: cannot reduce along an axis of size 0.");

  int64_t *py = output.AsInt64();
  const bool is_max = (mode_ == Mode::kMax);
  const auto identity = [](auto v) { return v; };

#define ONNX_LIGHT_ARGREDUCE_CASE(ENUM, CTYPE)                                                     \
  case DataType::ENUM:                                                                             \
    ArgReduceImpl<CTYPE>(data, py, outer, axis_size, inner, is_max, select_last_index, identity);  \
    return
  switch (data.data_type) {
    ONNX_LIGHT_ARGREDUCE_CASE(FLOAT, float);
    ONNX_LIGHT_ARGREDUCE_CASE(DOUBLE, double);
    ONNX_LIGHT_ARGREDUCE_CASE(INT8, int8_t);
    ONNX_LIGHT_ARGREDUCE_CASE(INT16, int16_t);
    ONNX_LIGHT_ARGREDUCE_CASE(INT32, int32_t);
    ONNX_LIGHT_ARGREDUCE_CASE(INT64, int64_t);
    ONNX_LIGHT_ARGREDUCE_CASE(UINT8, uint8_t);
    ONNX_LIGHT_ARGREDUCE_CASE(UINT16, uint16_t);
    ONNX_LIGHT_ARGREDUCE_CASE(UINT32, uint32_t);
    ONNX_LIGHT_ARGREDUCE_CASE(UINT64, uint64_t);
  case DataType::FLOAT16:
    ArgReduceImpl<uint16_t>(data, py, outer, axis_size, inner, is_max, select_last_index,
                            Float16BitsToFloat);
    return;
  case DataType::BFLOAT16:
    ArgReduceImpl<uint16_t>(data, py, outer, axis_size, inner, is_max, select_last_index,
                            Bfloat16BitsToFloat);
    return;
  default:
    break;
  }
#undef ONNX_LIGHT_ARGREDUCE_CASE
}

void ArgMax::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputCount(node, 1);
  RequireOutputCount(node, 1);
  const int64_t axis = GetAttributeIntOrDefault(node, "axis", 0);
  const bool keepdims = GetAttributeIntOrDefault(node, "keepdims", 1) != 0;
  const bool select_last_index = GetAttributeIntOrDefault(node, "select_last_index", 0) != 0;
  const Tensor &data = GetInput(node, 0, rt);
  SetOutput(node, 0, (*this)(data, axis, keepdims, select_last_index, &rt), rt);
}

void ArgMin::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputCount(node, 1);
  RequireOutputCount(node, 1);
  const int64_t axis = GetAttributeIntOrDefault(node, "axis", 0);
  const bool keepdims = GetAttributeIntOrDefault(node, "keepdims", 1) != 0;
  const bool select_last_index = GetAttributeIntOrDefault(node, "select_last_index", 0) != 0;
  const Tensor &data = GetInput(node, 0, rt);
  SetOutput(node, 0, (*this)(data, axis, keepdims, select_last_index, &rt), rt);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
