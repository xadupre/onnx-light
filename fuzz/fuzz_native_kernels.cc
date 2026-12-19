// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/math/include_math_kernels.h"
#include "onnx_extensions/kernels/kernels/nn/include_nn_kernels.h"
#include "onnx_extensions/kernels/kernels/tensor/include_tensor_kernels.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numbers>
#include <numeric>
#include <span>
#include <vector>

namespace {

using ONNX_LIGHT_NAMESPACE::core::runtime::DataType;
using ONNX_LIGHT_NAMESPACE::core::runtime::DefaultOpset;
using ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext;
using ONNX_LIGHT_NAMESPACE::core::runtime::Shape;
using ONNX_LIGHT_NAMESPACE::core::runtime::Tensor;
using ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::DFT;
using ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::Gemm;
using ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::LayerNormalization;
using ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::ScatterElements;

struct Input {
  std::span<const uint8_t> bytes;

  uint8_t Byte() {
    if (bytes.empty()) {
      return 0;
    }
    const uint8_t value = bytes.front();
    bytes = bytes.subspan(1);
    return value;
  }

  int64_t Dim(int64_t max = 4) { return 1 + Byte() % max; }

  std::vector<float> Values(int64_t count) {
    std::vector<float> values(static_cast<size_t>(count));
    for (float &value : values) {
      const int byte = Byte();
      value = (byte < 128 ? byte : byte - 256) * 0.03125f;
    }
    return values;
  }
};

const float *CheckOutput(const Tensor &result, const Shape &shape) {
  size_t count = 1;
  for (const int64_t dim : shape) {
    count *= static_cast<size_t>(dim);
  }
  if (result.data_type != static_cast<int32_t>(DataType::FLOAT) || result.shape != shape ||
      result.size_bytes() != count * sizeof(float)) {
    std::abort();
  }
  return result.AsFloat();
}

void CheckNear(float actual, double expected) {
  if (!(std::abs(actual - expected) <= 1e-5 * std::max(1.0, std::abs(expected)))) {
    std::abort();
  }
}

void CheckGemm(Input &input) {
  const int64_t m = input.Dim();
  const int64_t n = input.Dim();
  const int64_t k = input.Dim();
  const uint8_t flags = input.Byte();
  const bool trans_a = flags & 1;
  const bool trans_b = flags & 2;
  const bool bias = flags & 4;
  const float alpha = flags & 8 ? -0.5f : 1.0f;
  const float beta = flags & 16 ? 0.5f : 1.0f;
  const auto a = input.Values(m * k);
  const auto b = input.Values(k * n);
  const auto c = input.Values(bias ? n : 0);
  const Tensor ta = Tensor::FromFloat("", trans_a ? Shape{k, m} : Shape{m, k}, a);
  const Tensor tb = Tensor::FromFloat("", trans_b ? Shape{n, k} : Shape{k, n}, b);
  const Tensor tc = bias ? Tensor::FromFloat("", {n}, c) : Tensor{};
  const Gemm kernel{KernelContext{DefaultOpset(18)}};
  const Tensor result = kernel(ta, tb, bias ? &tc : nullptr, alpha, beta, trans_a, trans_b);
  const float *out = CheckOutput(result, {m, n});
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      double sum = 0;
      for (int64_t p = 0; p < k; ++p) {
        sum += static_cast<double>(a[trans_a ? p * m + i : i * k + p]) *
               static_cast<double>(b[trans_b ? j * k + p : p * n + j]);
      }
      if (out[i * n + j] != alpha * sum +
                                (bias ? static_cast<double>(beta) * static_cast<double>(c[j]) : 0.0)) {
        std::abort();
      }
    }
  }
}

void CheckDft(Input &input) {
  const int64_t batch = input.Dim();
  const int64_t samples = input.Dim(8);
  const int64_t length = input.Dim(8);
  const uint8_t flags = input.Byte();
  const bool onesided = flags & 1;
  const bool inverse = !onesided && (flags & 2);
  const int64_t components = !onesided && (inverse || (flags & 4)) ? 2 : 1;
  const bool explicit_length = flags & 8;
  const int64_t axis = flags & 16 ? -2 : 1;
  const int64_t transform_length = explicit_length ? length : samples;
  const int64_t bins = onesided ? transform_length / 2 + 1 : transform_length;
  const auto values = input.Values(batch * samples * components);
  const Tensor data = Tensor::FromFloat("", {batch, samples, components}, values);
  const Tensor len = Tensor::FromInt64("", {}, {length});
  const DFT kernel{KernelContext{DefaultOpset(20)}};
  const Tensor result = kernel(data, explicit_length ? &len : nullptr, axis, onesided, inverse);
  const float *out = CheckOutput(result, {batch, bins, 2});
  for (int64_t row = 0; row < batch; ++row) {
    for (int64_t bin = 0; bin < bins; ++bin) {
      std::complex<double> sum{};
      for (int64_t j = 0; j < std::min(samples, transform_length); ++j) {
        const int64_t index = (row * samples + j) * components;
        const std::complex<double> sample{values[index], components == 2 ? values[index + 1] : 0};
        const double angle = (inverse ? 2.0 : -2.0) * std::numbers::pi * bin * j / transform_length;
        sum += sample * std::polar(1.0, angle);
      }
      if (inverse) {
        sum /= transform_length;
      }
      CheckNear(out[2 * (row * bins + bin)], sum.real());
      CheckNear(out[2 * (row * bins + bin) + 1], sum.imag());
    }
  }
}

void CheckLayerNormalization(Input &input) {
  const Shape shape{input.Dim(), input.Dim(), input.Dim()};
  const uint8_t flags = input.Byte();
  const int64_t axis = flags & 1 ? 1 : 2;
  const bool has_bias = flags & 2;
  const float epsilon = flags & 4 ? 1e-3f : 0.125f;
  const int64_t rows = axis == 1 ? shape[0] : shape[0] * shape[1];
  const int64_t width = axis == 1 ? shape[1] * shape[2] : shape[2];
  const Shape param_shape = axis == 1 ? Shape{shape[1], shape[2]} : Shape{shape[2]};
  const auto values = input.Values(rows * width);
  const auto scale = input.Values(width);
  const auto bias = input.Values(has_bias ? width : 0);
  const Tensor x = Tensor::FromFloat("", shape, values);
  const Tensor s = Tensor::FromFloat("", param_shape, scale);
  const Tensor b = has_bias ? Tensor::FromFloat("", param_shape, bias) : Tensor{};
  const LayerNormalization kernel{KernelContext{DefaultOpset(18)}};
  const auto [y, mean, inv_std] = kernel(x, s, b, flags & 8 ? axis - 3 : axis, epsilon);
  const Shape stats_shape{shape[0], axis == 1 ? 1 : shape[1], 1};
  const float *out = CheckOutput(y, shape);
  const float *means = CheckOutput(mean, stats_shape);
  const float *inv_stds = CheckOutput(inv_std, stats_shape);
  for (int64_t row = 0; row < rows; ++row) {
    const auto first = values.begin() + row * width;
    const double avg = std::accumulate(first, first + width, 0.0) / width;
    double variance = 0;
    for (int64_t i = 0; i < width; ++i) {
      const double centered = first[i] - avg;
      variance += centered * centered;
    }
    const double inv = 1.0 / std::sqrt(variance / width + epsilon);
    CheckNear(means[row], avg);
    CheckNear(inv_stds[row], inv);
    for (int64_t i = 0; i < width; ++i) {
      CheckNear(out[row * width + i], (first[i] - avg) * inv * scale[i] + (has_bias ? bias[i] : 0));
    }
  }
}

void CheckScatterElements(Input &input) {
  const Shape shape{input.Dim(), input.Dim()};
  const uint8_t flags = input.Byte();
  const int64_t axis = flags & 1;
  const bool add = flags & 2;
  const int64_t dim = shape[axis];
  Shape update_shape = shape;
  update_shape[axis] = input.Dim(dim);
  const int64_t shift = input.Byte() % dim;
  const int64_t count = update_shape[0] * update_shape[1];
  const auto data = input.Values(shape[0] * shape[1]);
  const auto updates = input.Values(count);
  auto expected = data;
  std::vector<int64_t> indices(static_cast<size_t>(count));
  for (int64_t i = 0; i < update_shape[0]; ++i) {
    for (int64_t j = 0; j < update_shape[1]; ++j) {
      const int64_t src = i * update_shape[1] + j;
      const uint8_t byte = input.Byte();
      // Replacement uses a rotation, so no two updates share a destination.
      const int64_t index = add ? byte % dim : ((axis == 0 ? i : j) + shift) % dim;
      indices[src] = byte & 128 ? index - dim : index;
      const int64_t dest = axis == 0 ? index * shape[1] + j : i * shape[1] + index;
      expected[dest] = add ? expected[dest] + updates[src] : updates[src];
    }
  }
  const ScatterElements kernel{KernelContext{DefaultOpset(18)}};
  const Tensor result =
      kernel(Tensor::FromFloat("", shape, data), Tensor::FromInt64("", update_shape, indices),
             Tensor::FromFloat("", update_shape, updates),
             {flags & 4 ? axis - 2 : axis, add ? "add" : "none"});
  if (!std::equal(expected.begin(), expected.end(), CheckOutput(result, shape))) {
    std::abort();
  }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *bytes, size_t size) {
  // Every byte sequence decodes to a compatible case; kernel validation failures are unexpected.
  Input input{{bytes, size}};
  switch (input.Byte() & 3) {
  case 0:
    CheckGemm(input);
    break;
  case 1:
    CheckDft(input);
    break;
  case 2:
    CheckLayerNormalization(input);
    break;
  case 3:
    CheckScatterElements(input);
    break;
  }
  return 0;
}
