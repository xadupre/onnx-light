// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/elementwise_helpers.h"
#include "onnx_extensions/kernels/kernels/math/include_math_kernels.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/runtime_context.h"
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

namespace {
constexpr const char *kMinName = "kernel::Min";

constexpr const char *kSupportedMinTypesMsg =
    " only supports FLOAT, DOUBLE, FLOAT16, BFLOAT16, INT8, INT16, INT32, INT64, UINT8, UINT16, "
    "UINT32 and UINT64 inputs.";

// Computes the broadcast shape of every tensor in ``inputs``. ``inputs`` must
// be non-empty and all tensors must share ``expected_dtype``.
Shape ValidateAndBroadcastShape(const Tensors &inputs, const char *dtype_name,
                                int32_t expected_dtype) {
  EXT_ENFORCE_INVALID(!inputs.empty(), kMinName, " requires at least one input.");
  for (size_t i = 0; i < inputs.size(); ++i) {
    EXT_ENFORCE_INVALID(inputs[i].data_type == expected_dtype, kMinName, " only supports ",
                        dtype_name, " tensors.");
  }
  Shape shape = inputs[0].shape;
  for (size_t i = 1; i < inputs.size(); ++i) {
    shape = detail::BroadcastShape(kMinName, shape, inputs[i].shape);
  }
  return shape;
}

// Folds ``inputs`` left to right with ``step``. Intermediate results use their
// own broadcast shape so that only the last step writes into ``output``.
template <typename Step>
void FoldInto(int32_t dtype, size_t element_size, const Tensors &inputs, Tensor &output,
              Step step) {
  const Tensor *lhs = &inputs[0];
  Tensor acc;
  for (size_t i = 1; i + 1 < inputs.size(); ++i) {
    const Shape shape = detail::BroadcastShape(kMinName, lhs->shape, inputs[i].shape);
    Tensor next = MakeOutputTensor(dtype, shape,
                                   static_cast<size_t>(shape.product()) * element_size, nullptr);
    step(*lhs, inputs[i], next);
    acc = std::move(next);
    lhs = &acc;
  }
  step(*lhs, inputs.back(), output);
}

template <typename T> T MinOf(T a, T b) {
  return (a != a || b != b) ? (a != a ? a : b) : (a < b ? a : b);
}

template <typename T>
Tensor MinAlloc(const char *dtype_name, int32_t dtype, const Tensors &inputs,
                RawBufferAllocator *allocator) {
  const Shape out_shape = ValidateAndBroadcastShape(inputs, dtype_name, dtype);
  int64_t out_count = 1;
  for (int64_t d : out_shape) {
    out_count *= d;
  }
  const size_t z_n_bytes = static_cast<size_t>(out_count) * sizeof(T);
  Tensor z = MakeOutputTensor(dtype, out_shape, z_n_bytes, allocator);
  if (inputs.size() == 1) {
    std::memcpy(z.mutable_bytes(), inputs[0].bytes(),
                static_cast<size_t>(inputs[0].element_count()) * sizeof(T));
    return z;
  }
  FoldInto(dtype, sizeof(T), inputs, z, [&](const Tensor &a, const Tensor &b, Tensor &out) {
    detail::BinaryElementwise<T, T>(kMinName, dtype_name, dtype, a, b, out, MinOf<T>);
  });
  return z;
}

template <typename T>
void MinInPlace(const char *dtype_name, int32_t dtype, const Tensors &inputs, Tensor &output) {
  const Shape out_shape = ValidateAndBroadcastShape(inputs, dtype_name, dtype);
  const size_t expected_bytes = [&]() {
    int64_t n = 1;
    for (int64_t d : out_shape) {
      n *= d;
    }
    return static_cast<size_t>(n) * sizeof(T);
  }();
  detail::CheckPreallocatedOutput(kMinName, dtype_name, dtype, out_shape, expected_bytes, output);
  if (inputs.size() == 1) {
    std::memcpy(output.mutable_bytes(), inputs[0].bytes(),
                static_cast<size_t>(inputs[0].element_count()) * sizeof(T));
    return;
  }
  FoldInto(dtype, sizeof(T), inputs, output, [&](const Tensor &a, const Tensor &b, Tensor &out) {
    detail::BinaryElementwise<T, T>(kMinName, dtype_name, dtype, a, b, out, MinOf<T>);
  });
}

#define ONNX_LIGHT_MIN_DISPATCH(MACRO)                                                             \
  MACRO(FLOAT, float, "FLOAT")                                                                     \
  MACRO(DOUBLE, double, "DOUBLE")                                                                  \
  MACRO(INT8, int8_t, "INT8")                                                                      \
  MACRO(INT16, int16_t, "INT16")                                                                   \
  MACRO(INT32, int32_t, "INT32")                                                                   \
  MACRO(INT64, int64_t, "INT64")                                                                   \
  MACRO(UINT8, uint8_t, "UINT8")                                                                   \
  MACRO(UINT16, uint16_t, "UINT16")                                                                \
  MACRO(UINT32, uint32_t, "UINT32")                                                                \
  MACRO(UINT64, uint64_t, "UINT64")

Tensor MinHalfAlloc(const Tensors &inputs, RawBufferAllocator *allocator = nullptr) {
  const int32_t dtype = inputs.empty() ? DataType::FLOAT16 : inputs[0].data_type;
  const bool is_bf16 = dtype == DataType::BFLOAT16;
  const char *dtype_name = is_bf16 ? "BFLOAT16" : "FLOAT16";
  const detail::HalfDecodeFunc decode = is_bf16 ? Bfloat16BitsToFloat : Float16BitsToFloat;
  const detail::HalfEncodeFunc encode = is_bf16 ? FloatToBfloat16Bits : FloatToFloat16Bits;
  EXT_ENFORCE_INVALID(!inputs.empty(), kMinName, " requires at least one input.");
  for (size_t i = 0; i < inputs.size(); ++i) {
    EXT_ENFORCE_INVALID(inputs[i].data_type == dtype, kMinName,
                        " requires all inputs to share the same FLOAT16 or BFLOAT16 dtype.");
  }
  if (inputs.size() == 1) {
    const size_t z_n_bytes = inputs[0].size_bytes();
    Tensor z = MakeOutputTensor(dtype, inputs[0].shape, z_n_bytes, allocator);
    if (z_n_bytes > 0) {
      std::memcpy(z.mutable_bytes(), inputs[0].bytes(), z_n_bytes);
    }
    return z;
  }
  Shape out_shape = inputs[0].shape;
  for (size_t i = 1; i < inputs.size(); ++i) {
    out_shape = detail::BroadcastShape(kMinName, out_shape, inputs[i].shape);
  }
  Tensor z = MakeOutputTensor(
      dtype, out_shape, static_cast<size_t>(out_shape.product()) * sizeof(uint16_t), allocator);
  FoldInto(dtype, sizeof(uint16_t), inputs, z, [&](const Tensor &a, const Tensor &b, Tensor &out) {
    detail::BinaryHalfElementwise(kMinName, dtype_name, dtype, a, b, out, decode, encode,
                                  MinOf<float>);
  });
  return z;
}

void MinHalfInPlace(const Tensors &inputs, Tensor &output) {
  const int32_t dtype = inputs.empty() ? DataType::FLOAT16 : inputs[0].data_type;
  const bool is_bf16 = dtype == DataType::BFLOAT16;
  const char *dtype_name = is_bf16 ? "BFLOAT16" : "FLOAT16";
  const detail::HalfDecodeFunc decode = is_bf16 ? Bfloat16BitsToFloat : Float16BitsToFloat;
  const detail::HalfEncodeFunc encode = is_bf16 ? FloatToBfloat16Bits : FloatToFloat16Bits;
  EXT_ENFORCE_INVALID(!inputs.empty(), kMinName, " requires at least one input.");
  for (size_t i = 0; i < inputs.size(); ++i) {
    EXT_ENFORCE_INVALID(inputs[i].data_type == dtype, kMinName,
                        " requires all inputs to share the same FLOAT16 or BFLOAT16 dtype.");
  }
  const Shape out_shape = ValidateAndBroadcastShape(inputs, dtype_name, dtype);
  detail::CheckPreallocatedOutput(kMinName, dtype_name, dtype, out_shape,
                                  static_cast<size_t>(out_shape.product()) * sizeof(uint16_t),
                                  output);
  if (inputs.size() == 1) {
    std::memcpy(output.mutable_bytes(), inputs[0].bytes(), inputs[0].size_bytes());
    return;
  }
  FoldInto(dtype, sizeof(uint16_t), inputs, output,
           [&](const Tensor &a, const Tensor &b, Tensor &out) {
             detail::BinaryHalfElementwise(kMinName, dtype_name, dtype, a, b, out, decode, encode,
                                           MinOf<float>);
           });
}

} // namespace

Tensor Min::operator()(const Tensors &inputs, RuntimeContext *rt) const {
  if (rt != nullptr) {
    const Shape out_shape = ValidateAndBroadcastShape(inputs, "", inputs[0].data_type);
    Tensor output = rt->MakeOutputTensor(0, inputs[0].data_type, out_shape,
                                         static_cast<size_t>(out_shape.product()) *
                                             ElementSize(inputs[0].data_type));
    (*this)(inputs, output);
    return output;
  }
  EXT_ENFORCE_INVALID(!inputs.empty(), kMinName, " requires at least one input.");
  RawBufferAllocator *allocator = nullptr;
  switch (inputs[0].data_type) {
#define ONNX_LIGHT_MIN_CASE_ALLOC(ENUM, CPP, NAME)                                                 \
  case DataType::ENUM:                                                                             \
    return MinAlloc<CPP>(NAME, DataType::ENUM, inputs, allocator);
    ONNX_LIGHT_MIN_DISPATCH(ONNX_LIGHT_MIN_CASE_ALLOC)
#undef ONNX_LIGHT_MIN_CASE_ALLOC
  case DataType::FLOAT16:
  case DataType::BFLOAT16:
    return MinHalfAlloc(inputs, nullptr);
  default:
    EXT_THROW_INVALID(kMinName, ": unsupported data type ", inputs[0].data_type,
                      kSupportedMinTypesMsg);
  }
}

void Min::operator()(const Tensors &inputs, Tensor &output) const {
  EXT_ENFORCE_INVALID(!inputs.empty(), kMinName, " requires at least one input.");
  switch (inputs[0].data_type) {
#define ONNX_LIGHT_MIN_CASE_INPLACE(ENUM, CPP, NAME)                                               \
  case DataType::ENUM:                                                                             \
    return MinInPlace<CPP>(NAME, DataType::ENUM, inputs, output);
    ONNX_LIGHT_MIN_DISPATCH(ONNX_LIGHT_MIN_CASE_INPLACE)
#undef ONNX_LIGHT_MIN_CASE_INPLACE
  case DataType::FLOAT16:
  case DataType::BFLOAT16:
    return MinHalfInPlace(inputs, output);
  default:
    EXT_THROW_INVALID(kMinName, ": unsupported data type ", inputs[0].data_type,
                      kSupportedMinTypesMsg);
  }
}

void Min::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireMinInputCount(node, 1);
  RequireOutputCount(node, 1);
  Tensors inputs;
  inputs.reserve(node.input_size());
  for (int i = 0; i < node.input_size(); ++i) {
    inputs.push_back(GetInput(node, i, rt));
  }
  SetOutput(node, 0, (*this)(inputs, &rt), rt);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
