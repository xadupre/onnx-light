// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/math/include_math_kernels.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_extensions/kernels/kernels/tensor/include_tensor_kernels.h"
#include <cmath>
#include <stdexcept>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

Tensor HammingWindow::operator()(const Tensor &size, bool periodic, RuntimeContext *rt) const {
  const bool modern = ctx_.opset.version >= 29;
  return (*this)(size, periodic, modern ? static_cast<double>(0.54f) : 25.0 / 46.0,
                 modern ? static_cast<double>(0.46f) : 21.0 / 46.0, rt);
}

Tensor HammingWindow::operator()(const Tensor &size, bool periodic, double alpha, double beta,
                                 RuntimeContext *rt) const {
  EXT_ENFORCE_INVALID(size.data_type == DataType::INT32,
                      "kernel::HammingWindow expects an INT32 size tensor.");
  EXT_ENFORCE_INVALID(size.element_count() == 1 && size.shape.empty(),
                      "kernel::HammingWindow expects a scalar size tensor.");
  const int32_t n = size.AsInt32()[0];
  EXT_ENFORCE_INVALID(n >= 0, "kernel::HammingWindow size must be non-negative.");
  const size_t y_n_bytes = static_cast<size_t>(n) * sizeof(float);
  Tensor y = rt ? rt->MakeOutputTensor(0, DataType::FLOAT, {n}, y_n_bytes)
                : MakeOutputTensor(DataType::FLOAT, {n}, y_n_bytes, nullptr);
  (*this)(size, periodic, alpha, beta, y);
  return y;
}

void HammingWindow::operator()(const Tensor &size, bool periodic, Tensor &output) const {
  const bool modern = ctx_.opset.version >= 29;
  (*this)(size, periodic, modern ? static_cast<double>(0.54f) : 25.0 / 46.0,
          modern ? static_cast<double>(0.46f) : 21.0 / 46.0, output);
}

void HammingWindow::operator()(const Tensor &size, bool periodic, double alpha, double beta,
                               Tensor &output) const {
  EXT_ENFORCE_INVALID(size.data_type == DataType::INT32,
                      "kernel::HammingWindow expects an INT32 size tensor.");
  EXT_ENFORCE_INVALID(size.element_count() == 1 && size.shape.empty(),
                      "kernel::HammingWindow expects a scalar size tensor.");
  EXT_ENFORCE_INVALID(output.data_type == DataType::FLOAT,
                      "kernel::HammingWindow preallocated output must be a FLOAT tensor.");

  const int32_t n = size.AsInt32()[0];
  EXT_ENFORCE_INVALID(n >= 0, "kernel::HammingWindow size must be non-negative.");
  EXT_ENFORCE_INVALID(periodic || n > 1,
                      "kernel::HammingWindow symmetric variant requires size > 1.");
  EXT_ENFORCE_INVALID(output.shape.size() == 1 && output.shape[0] == n,
                      "kernel::HammingWindow preallocated output shape must be {size}.");
  const size_t expected_bytes = static_cast<size_t>(n) * sizeof(float);
  EXT_ENFORCE_INVALID(
      output.size_bytes() == expected_bytes,
      "kernel::HammingWindow preallocated output buffer has unexpected size in bytes.");

  constexpr double kPi = 3.14159265358979323846;
  const double divisor = periodic ? static_cast<double>(n) : static_cast<double>(n - 1);

  float *py = output.AsFloat();
  for (int32_t i = 0; i < n; ++i) {
    const double k = static_cast<double>(i) / divisor;
    py[static_cast<size_t>(i)] = static_cast<float>(alpha - beta * std::cos(2.0 * kPi * k));
  }
}

void HammingWindow::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputCount(node, 1);
  RequireOutputCount(node, 1);
  const int64_t output_datatype =
      GetAttributeIntOrDefault(node, "output_datatype", static_cast<int64_t>(DataType::FLOAT));
  EXT_ENFORCE_INVALID(
      output_datatype == static_cast<int64_t>(DataType::FLOAT) ||
          output_datatype == static_cast<int64_t>(DataType::FLOAT16) ||
          output_datatype == static_cast<int64_t>(DataType::BFLOAT16) ||
          output_datatype == static_cast<int64_t>(DataType::INT8),
      "RunNode: op 'HammingWindow' supports FLOAT, FLOAT16, BFLOAT16, or INT8 output.");
  const bool periodic = GetAttributeIntOrDefault(node, "periodic", 1) != 0;
  const bool modern = ctx_.opset.version >= 29;
  const double alpha = modern ? GetAttributeFloatOrDefault(node, "alpha", 0.54f) : 25.0 / 46.0;
  const double beta = modern ? GetAttributeFloatOrDefault(node, "beta", 0.46f) : 21.0 / 46.0;
  const Tensor &size = GetInput(node, 0, rt);
  if (output_datatype == static_cast<int64_t>(DataType::FLOAT)) {
    SetOutput(node, 0, (*this)(size, periodic, alpha, beta, &rt), rt);
  } else {
    // Keep indices and arithmetic in wide precision; cast only the completed window.
    Tensor window = (*this)(size, periodic, alpha, beta);
    const Cast cast{rt.kernel_ctx()};
    SetOutput(node, 0, cast(window, static_cast<int32_t>(output_datatype), &rt), rt);
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
