// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/reduction/include_reduction_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using ONNX_LIGHT_NAMESPACE::core::runtime::DataType;
using ONNX_LIGHT_NAMESPACE::core::runtime::DefaultOpset;
using ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext;
using ONNX_LIGHT_NAMESPACE::core::runtime::Shape;
using ONNX_LIGHT_NAMESPACE::core::runtime::Tensor;
using ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::ReduceL1;
using ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::ReduceMax;
using ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::ReduceMean;
using ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::ReduceSum;

enum class Op { Sum, Mean, L1, Max };

template <typename Kernel>
Tensor Run(const Tensor &data, const std::vector<int64_t> &axes, bool omit_axes, bool keepdims,
           bool noop) {
  const Kernel kernel{KernelContext{DefaultOpset(18)}};
  if (omit_axes) {
    return kernel(data, keepdims, noop);
  }
  return kernel(data, Tensor::FromInt64("", {static_cast<int64_t>(axes.size())}, axes), keepdims,
                noop);
}

void Check(Op op, const Shape &shape, const std::vector<float> &values, unsigned reduction_mask,
           bool keepdims, const Tensor &result) {
  Shape expected_shape;
  size_t output_count = 1;
  size_t group_size = 1;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    if (reduction_mask & (1u << axis)) {
      group_size *= static_cast<size_t>(shape[axis]);
      if (keepdims) {
        expected_shape.push_back(1);
      }
    } else {
      expected_shape.push_back(shape[axis]);
      output_count *= static_cast<size_t>(shape[axis]);
    }
  }
  if (result.data_type != static_cast<int32_t>(DataType::FLOAT) || result.shape != expected_shape ||
      result.size_bytes() != output_count * sizeof(float)) {
    std::abort();
  }

  std::vector<double> expected(output_count,
                               op == Op::Max ? -std::numeric_limits<double>::infinity() : 0.0);
  // Scatter each input coordinate into its output bucket. Inserted size-one
  // dimensions do not change the output's flat index.
  for (size_t source = 0; source < values.size(); ++source) {
    size_t remaining = source;
    size_t destination = 0;
    size_t stride = 1;
    for (size_t axis = shape.size(); axis-- > 0;) {
      const size_t dim = static_cast<size_t>(shape[axis]);
      if (!(reduction_mask & (1u << axis))) {
        destination += (remaining % dim) * stride;
        stride *= dim;
      }
      remaining /= dim;
    }
    const double value = values[source];
    if (op == Op::Max) {
      expected[destination] = std::max(expected[destination], value);
    } else {
      // Empty-axes no-op skips the reduction, not L1's elementwise abs.
      expected[destination] += op == Op::L1 ? std::abs(value) : value;
    }
  }
  const float *actual = result.AsFloat();
  for (size_t i = 0; i < expected.size(); ++i) {
    if (op == Op::Mean) {
      const double mean = expected[i] / static_cast<double>(group_size);
      const double tolerance = 2 * std::numeric_limits<float>::epsilon() * std::abs(mean);
      if (!(std::abs(actual[i] - mean) <= tolerance)) {
        std::abort();
      }
    } else if (actual[i] != expected[i]) {
      std::abort();
    }
  }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *bytes, size_t size) {
  // Header: op/rank, flags, axes mask/sign bits, four dimension bytes.
  // Missing bytes are zero. Dimensions are in [1, 4] and each selected axis
  // appears once, either positive or negative.
  const auto byte = [&](size_t offset) { return offset < size ? bytes[offset] : uint8_t{0}; };
  const Op op = static_cast<Op>(byte(0) & 3);
  const size_t rank = 1 + ((byte(0) >> 2) & 3);
  const bool keepdims = (byte(1) & 1) != 0;
  const bool noop = (byte(1) & 2) != 0;
  const bool reverse_axes = (byte(1) & 4) != 0;
  const unsigned all_axes = (1u << rank) - 1u;
  const unsigned axes_mask = byte(2) & all_axes;
  const bool omit_axes = axes_mask == 0 && (byte(1) & 8) != 0;

  Shape shape;
  std::vector<int64_t> axes;
  size_t count = 1;
  for (size_t i = 0; i < rank; ++i) {
    const int64_t dim = 1 + (byte(3 + i) & 3);
    shape.push_back(dim);
    count *= static_cast<size_t>(dim);
    if (axes_mask & (1u << i)) {
      auto axis = static_cast<int64_t>(i);
      if (byte(2) & (1u << (4 + i))) {
        axis -= static_cast<int64_t>(rank);
      }
      axes.push_back(axis);
    }
  }
  if (reverse_axes) {
    std::reverse(axes.begin(), axes.end());
  }

  // Repeat short payloads; only inspect up to one byte per input element.
  // Quarter-integer values make even the largest sum exact in float32.
  constexpr size_t header_size = 7;
  const size_t payload_size = size > header_size ? std::min(size - header_size, count) : 0;
  std::vector<float> values(count, 0.0f);
  if (payload_size != 0) {
    for (size_t i = 0; i < count; ++i) {
      values[i] = (static_cast<int>(bytes[header_size + i % payload_size]) - 128) * 0.25f;
    }
  }
  const Tensor input = Tensor::FromFloat("", shape, values);
  const Tensor result = [&] {
    switch (op) {
    case Op::Sum:
      return Run<ReduceSum>(input, axes, omit_axes, keepdims, noop);
    case Op::Mean:
      return Run<ReduceMean>(input, axes, omit_axes, keepdims, noop);
    case Op::L1:
      return Run<ReduceL1>(input, axes, omit_axes, keepdims, noop);
    case Op::Max:
      return Run<ReduceMax>(input, axes, omit_axes, keepdims, noop);
    }
    std::abort();
  }();
  Check(op, shape, values, axes_mask == 0 && !noop ? all_axes : axes_mask, keepdims, result);
  return 0;
}
