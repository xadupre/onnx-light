// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_extensions/kernels/kernels/math/include_math_kernels.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/runtime_context.h"
#include <algorithm>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

Tensor HardSigmoid::operator()(const Tensor &x, float alpha, float beta, RuntimeContext *rt) const {
  const size_t y_n_bytes = static_cast<size_t>(x.element_count()) * x.element_size();
  Tensor y = rt ? rt->MakeOutputTensor(0, x.data_type, x.shape, y_n_bytes)
                : MakeOutputTensor(x.data_type, x.shape, y_n_bytes, nullptr);
  (*this)(x, alpha, beta, y);
  return y;
}

void HardSigmoid::operator()(const Tensor &x, float alpha, float beta, Tensor &output) const {
  EXT_ENFORCE_INVALID(x.data_type == DataType::FLOAT || x.data_type == DataType::DOUBLE ||
                          x.data_type == DataType::FLOAT16 || x.data_type == DataType::BFLOAT16,
                      "kernel::HardSigmoid only supports FLOAT, DOUBLE, FLOAT16 and BFLOAT16 "
                      "tensors.");
  EXT_ENFORCE_INVALID(output.data_type == x.data_type,
                      "kernel::HardSigmoid preallocated output dtype must match input dtype.");
  EXT_ENFORCE_INVALID(output.shape == x.shape,
                      "kernel::HardSigmoid preallocated output shape must match input shape.");
  const int64_t n = x.element_count();
  const size_t expected_bytes = static_cast<size_t>(n) * x.element_size();
  EXT_ENFORCE_INVALID(
      output.size_bytes() == expected_bytes,
      "kernel::HardSigmoid preallocated output buffer has unexpected size in bytes.");

  if (x.data_type == DataType::DOUBLE) {
    const double *px = x.AsDouble();
    double *py = output.AsDouble();
    const double a = static_cast<double>(alpha);
    const double b = static_cast<double>(beta);
    for (int64_t i = 0; i < n; ++i) {
      const size_t idx = static_cast<size_t>(i);
      py[idx] = std::max(0.0, std::min(1.0, a * px[idx] + b));
    }
    return;
  }
  if (x.data_type == DataType::FLOAT) {
    const float *px = x.AsFloat();
    float *py = output.AsFloat();
    for (int64_t i = 0; i < n; ++i) {
      const size_t idx = static_cast<size_t>(i);
      const float v = alpha * px[idx] + beta;
      py[idx] = std::max(0.0f, std::min(1.0f, v));
    }
    return;
  }
  const uint16_t *px = reinterpret_cast<const uint16_t *>(x.bytes());
  uint16_t *py = reinterpret_cast<uint16_t *>(output.mutable_bytes());
  const bool is_half = x.data_type == DataType::FLOAT16;
  for (int64_t i = 0; i < n; ++i) {
    const size_t idx = static_cast<size_t>(i);
    const float xv = is_half ? Float16BitsToFloat(px[idx]) : Bfloat16BitsToFloat(px[idx]);
    const float r = std::max(0.0f, std::min(1.0f, alpha * xv + beta));
    py[idx] = is_half ? FloatToFloat16Bits(r) : FloatToBfloat16Bits(r);
  }
}

void HardSigmoid::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputCount(node, 1);
  RequireOutputCount(node, 1);
  const Tensor &x = GetInput(node, 0, rt);
  const float alpha = GetAttributeFloatOrDefault(node, "alpha", 0.2f);
  const float beta = GetAttributeFloatOrDefault(node, "beta", 0.5f);
  onnx_kernels::kernel::HardSigmoid k(rt.kernel_ctx());
  SetOutput(node, 0, k(x, alpha, beta, &rt), rt);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
