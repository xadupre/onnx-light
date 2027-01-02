// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/reduction/include_reduction_kernels.h"

#include "onnx_core/runtime/kernels/float16_promote.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/kernels/parallel_for.h"
#include "onnx_core/runtime/runtime_context.h"
#include <algorithm>
#include <array>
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

constexpr uint32_t kTuningAbi = 1;
constexpr int64_t kPortableParallelMinimum = core::runtime::kParallelForGrainSize;
constexpr std::array<int32_t, 8> kSupportedTypes = {
    static_cast<int32_t>(DataType::FLOAT),   static_cast<int32_t>(DataType::DOUBLE),
    static_cast<int32_t>(DataType::INT32),   static_cast<int32_t>(DataType::INT64),
    static_cast<int32_t>(DataType::UINT32),  static_cast<int32_t>(DataType::UINT64),
    static_cast<int32_t>(DataType::FLOAT16), static_cast<int32_t>(DataType::BFLOAT16)};

int64_t ResolveAxis(int64_t axis, int64_t rank) {
  const int64_t resolved = axis < 0 ? axis + rank : axis;
  EXT_ENFORCE_INVALID(resolved >= 0 && resolved < rank,
                      "kernel::ReduceMean: axis is out of range.");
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

void ValidateFloat(const Tensor &t, const char *name) {
  EXT_ENFORCE_INVALID(t.data_type == DataType::FLOAT || t.data_type == DataType::DOUBLE ||
                          t.data_type == DataType::INT32 || t.data_type == DataType::INT64 ||
                          t.data_type == DataType::UINT32 || t.data_type == DataType::UINT64 ||
                          core::runtime::IsHalfPrecision(t.data_type),
                      "kernel::ReduceMean: ", name,
                      " must be a floating-point, INT32, INT64, UINT32 or UINT64 tensor.");
}

// Computes the mean of an integer tensor, truncating toward zero. Each output
// element keeps ``sum = quotient * n + remainder`` with ``0 <= remainder < n``
// so the exact mean is produced without overflow even when the raw sum does
// not fit in 64 bits (for example two INT64_MAX values average to INT64_MAX).
// Accumulation happens in local variables so no output-sized scratch buffer is
// needed. Empty reductions produce 0.
template <typename T>
void MeanReduceInteger(const Tensor &data, const Shape &is_reduced, Tensor &output) {
  using Acc = std::conditional_t<std::is_signed_v<T>, int64_t, uint64_t>;
  // Zero-sized dimensions are checked before multiplying: the other dimensions
  // of an empty tensor may be large enough for their product to overflow.
  static_cast<void>(data.shape.product(0, data.shape.size(), "kernel::ReduceMean"));
  T *py = output.As<T>();
  for (size_t d = 0; d < data.shape.size(); ++d) {
    if (data.shape[d] == 0) {
      const int64_t out_count = output.element_count();
      for (int64_t i = 0; i < out_count; ++i) {
        py[i] = static_cast<T>(0);
      }
      return;
    }
  }
  int64_t reduced_count = 1;
  for (size_t d = 0; d < data.shape.size(); ++d) {
    if (is_reduced[d]) {
      reduced_count *= data.shape[d];
    }
  }
  const T *px = data.As<T>();
  const Acc n = static_cast<Acc>(reduced_count);
  struct QuotientRemainder {
    Acc quotient;
    Acc remainder;
  };
  reduction_detail::ReduceByOutput(
      data.shape, is_reduced, [] { return QuotientRemainder{0, 0}; },
      [px, n](QuotientRemainder &acc, int64_t offset) {
        const Acc value = static_cast<Acc>(px[offset]);
        // Floor division so that the remainder is always in [0, n).
        Acc q = value / n;
        Acc r = value % n;
        if constexpr (std::is_signed_v<Acc>) {
          if (r < 0) {
            r += n;
            --q;
          }
        }
        // Both remainders are below n, so subtracting first avoids overflow.
        // The carry is folded into ``q`` before updating the quotient so the
        // running quotient never leaves the range of the final result.
        if (acc.remainder >= n - r) {
          acc.remainder -= n - r;
          ++q;
        } else {
          acc.remainder += r;
        }
        acc.quotient += q;
      },
      [py](int64_t out, const QuotientRemainder &acc) {
        Acc mean = acc.quotient;
        if constexpr (std::is_signed_v<Acc>) {
          // Converts the floor result into truncation toward zero.
          if (mean < 0 && acc.remainder != 0) {
            ++mean;
          }
        }
        py[out] = static_cast<T>(mean);
      });
}

// Computes the arithmetic mean of elements of ``data`` along the reduced
// dimensions. Empty reductions produce NaN rather than a spurious zero mean.
template <typename T>
void MeanReduceTyped(const Tensor &data, const Shape &is_reduced,
                     const Shape &output_shape_noreduce, Tensor &output, int64_t minimum_elements) {
  const Shape out_strides = RowMajorStrides(output_shape_noreduce);
  T *py = output.As<T>();
  const int64_t out_count = output.element_count();
  for (int64_t i = 0; i < out_count; ++i) {
    py[i] = 0.0f;
  }

  // Number of input elements aggregated into each output element: product of
  // the sizes of the reduced dimensions.
  int64_t reduced_count = 1;
  for (size_t d = 0; d < data.shape.size(); ++d) {
    if (is_reduced[d]) {
      reduced_count *= data.shape[d];
    }
  }

  const T *px = data.As<T>();
  const int64_t rank = static_cast<int64_t>(data.shape.size());
  const int64_t total = data.element_count();
  if (total > 0) {
    int64_t prefix_count = 1;
    size_t prefix_rank = 0;
    while (prefix_rank < data.shape.size() && !is_reduced[prefix_rank]) {
      prefix_count *= data.shape[prefix_rank++];
    }
    const int64_t block = total / prefix_count;
    const int64_t grain =
        std::max<int64_t>(1, minimum_elements / block + (minimum_elements % block != 0));
    const auto reduce_range = [&](int64_t begin, int64_t end) {
      Shape idx;
      idx.assign(static_cast<size_t>(rank), 0);
      int64_t prefix = begin;
      for (size_t d = prefix_rank; d-- > 0;) {
        idx[d] = prefix % data.shape[d];
        prefix /= data.shape[d];
      }
      for (int64_t i = begin * block; i < end * block; ++i) {
        int64_t out_offset = 0;
        size_t out_dim = 0;
        for (int64_t d = 0; d < rank; ++d) {
          if (!is_reduced[static_cast<size_t>(d)]) {
            out_offset += idx[static_cast<size_t>(d)] * out_strides[out_dim];
            ++out_dim;
          }
        }
        py[out_offset] += px[i];
        for (int64_t d = rank - 1; d >= 0; --d) {
          ++idx[static_cast<size_t>(d)];
          if (idx[static_cast<size_t>(d)] < data.shape[static_cast<size_t>(d)]) {
            break;
          }
          idx[static_cast<size_t>(d)] = 0;
        }
      }
    };
    const auto dst = reinterpret_cast<uintptr_t>(output.mutable_bytes());
    const auto src = reinterpret_cast<uintptr_t>(data.bytes());
    const bool overlaps =
        dst >= src ? dst - src < data.size_bytes() : src - dst < output.size_bytes();
    ParallelFor(prefix_count, overlaps ? std::numeric_limits<int64_t>::max() : grain, reduce_range,
                "ReduceMean");
  }

  bool needs_repair = false;
  for (int64_t i = 0; i < out_count; ++i) {
    py[i] = reduced_count > 0 ? py[i] / static_cast<T>(reduced_count)
                              : std::numeric_limits<T>::quiet_NaN();
    needs_repair |= !std::isfinite(py[i]);
  }
  if (!needs_repair || reduced_count == 0) {
    return;
  }

  const Shape input_strides = RowMajorStrides(data.shape);
  for (int64_t i = 0; i < out_count; ++i) {
    if (std::isfinite(py[i])) {
      continue;
    }
    int64_t remaining = i;
    int64_t base = 0;
    for (size_t d = data.shape.size(); d-- > 0;) {
      if (!is_reduced[d]) {
        base += (remaining % data.shape[d]) * input_strides[d];
        remaining /= data.shape[d];
      }
    }
    const auto input_offset = [&](int64_t index) {
      int64_t offset = base;
      for (size_t d = data.shape.size(); d-- > 0;) {
        if (is_reduced[d]) {
          offset += (index % data.shape[d]) * input_strides[d];
          index /= data.shape[d];
        }
      }
      return offset;
    };
    long double magnitude = 0;
    bool finite = true;
    for (int64_t j = 0; j < reduced_count; ++j) {
      const T value = px[input_offset(j)];
      if (!std::isfinite(value)) {
        finite = false;
        break;
      }
      magnitude = std::max(magnitude, std::abs(static_cast<long double>(value)));
    }
    if (!finite || magnitude == 0) {
      continue;
    }

    // Repair only intermediate overflow, preserving ordinary accumulation and
    // non-finite-input semantics. Power-of-two scaling bounds the sum without
    // discarding small terms when large positive and negative values cancel.
    int value_exponent = 0;
    int count_exponent = 0;
    static_cast<void>(std::frexp(magnitude, &value_exponent));
    static_cast<void>(std::frexp(static_cast<long double>(reduced_count), &count_exponent));
    const int shift = std::max(0, value_exponent + count_exponent -
                                      std::numeric_limits<long double>::max_exponent + 1);
    long double sum = 0;
    long double correction = 0;
    for (int64_t j = 0; j < reduced_count; ++j) {
      const long double value = std::scalbn(static_cast<long double>(px[input_offset(j)]), -shift);
      const long double next = sum + value;
      correction += std::abs(sum) >= std::abs(value) ? (sum - next) + value : (value - next) + sum;
      sum = next;
    }
    const long double mean =
        std::scalbn((sum + correction) / static_cast<long double>(reduced_count), shift);
    py[i] = static_cast<T>(std::clamp(mean, -magnitude, magnitude));
  }
}

void MeanReduce(const Tensor &data, const Shape &is_reduced, const Shape &output_shape_noreduce,
                Tensor &output, int64_t minimum_elements) {
  if (core::runtime::IsHalfPrecision(data.data_type)) {
    Tensor promoted = core::runtime::PromoteToFloat32(data, nullptr, minimum_elements);
    Tensor reduced = MakeOutputTensor(DataType::FLOAT, output.shape,
                                      output.element_count() * sizeof(float), nullptr);
    MeanReduceTyped<float>(promoted, is_reduced, output_shape_noreduce, reduced, minimum_elements);
    Tensor demoted =
        core::runtime::DemoteFromFloat32(reduced, data.data_type, nullptr, minimum_elements);
    if (output.size_bytes() > 0) {
      std::memcpy(output.mutable_bytes(), demoted.bytes(), output.size_bytes());
    }
  } else if (data.data_type == DataType::INT32) {
    MeanReduceInteger<int32_t>(data, is_reduced, output);
  } else if (data.data_type == DataType::INT64) {
    MeanReduceInteger<int64_t>(data, is_reduced, output);
  } else if (data.data_type == DataType::UINT32) {
    MeanReduceInteger<uint32_t>(data, is_reduced, output);
  } else if (data.data_type == DataType::UINT64) {
    MeanReduceInteger<uint64_t>(data, is_reduced, output);
  } else if (data.data_type == DataType::DOUBLE) {
    MeanReduceTyped<double>(data, is_reduced, output_shape_noreduce, output, minimum_elements);
  } else {
    MeanReduceTyped<float>(data, is_reduced, output_shape_noreduce, output, minimum_elements);
  }
}

} // namespace

ReduceMean::ReduceMean(const KernelContext &ctx)
    : tuning::ParallelTunableKernel(ctx, "ReduceMean", kSupportedTypes, kPortableParallelMinimum,
                                    kTuningAbi) {}

void ReduceMean::RegisterTuningSchemas() {
  tuning::RegisterParallelTuningSchemas("ReduceMean", kSupportedTypes, kPortableParallelMinimum,
                                        kTuningAbi);
}

Tensor ReduceMean::operator()(const Tensor &data, bool keepdims, bool noop_with_empty_axes,
                              RuntimeContext *rt) const {
  ValidateFloat(data, "data");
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

void ReduceMean::operator()(const Tensor &data, bool keepdims, bool noop_with_empty_axes,
                            Tensor &output) const {
  ValidateFloat(data, "data");
  ValidateFloat(output, "output");
  const int64_t rank = static_cast<int64_t>(data.shape.size());
  Shape is_reduced;
  is_reduced.assign(static_cast<size_t>(rank), 0);
  if (!noop_with_empty_axes) {
    std::fill(is_reduced.begin(), is_reduced.end(), 1);
  }
  const Shape expected_out_shape = ComputeOutputShape(data.shape, is_reduced, keepdims);
  EXT_ENFORCE_INVALID(
      output.shape == expected_out_shape,
      "kernel::ReduceMean preallocated output shape does not match expected shape.");
  const int64_t out_count = output.element_count();
  EXT_ENFORCE_INVALID(
      output.data_type == data.data_type &&
          output.size_bytes() == static_cast<size_t>(out_count) * ElementSize(data.data_type),
      "kernel::ReduceMean preallocated output buffer has unexpected size in bytes.");

  if (noop_with_empty_axes) {
    if (data.size_bytes() > 0) {
      std::memcpy(output.mutable_bytes(), data.bytes(), data.size_bytes());
    }
    return;
  }
  const Shape out_shape_noreduce = ComputeOutputShape(data.shape, is_reduced, /*keepdims=*/false);
  MeanReduce(data, is_reduced, out_shape_noreduce, output, tuning().parallel_minimum_elements);
}

Tensor ReduceMean::operator()(const Tensor &data, const Tensor &axes, bool keepdims,
                              bool noop_with_empty_axes, RuntimeContext *rt) const {
  ValidateFloat(data, "data");
  EXT_ENFORCE_INVALID(axes.data_type == static_cast<int32_t>(DataType::INT64),
                      "kernel::ReduceMean: axes must be an INT64 tensor.");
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

void ReduceMean::operator()(const Tensor &data, const Tensor &axes, bool keepdims,
                            bool noop_with_empty_axes, Tensor &output) const {
  ValidateFloat(data, "data");
  ValidateFloat(output, "output");
  EXT_ENFORCE_INVALID(axes.data_type == static_cast<int32_t>(DataType::INT64),
                      "kernel::ReduceMean: axes must be an INT64 tensor.");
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
      "kernel::ReduceMean preallocated output shape does not match expected shape.");
  const int64_t out_count = output.element_count();
  EXT_ENFORCE_INVALID(
      output.data_type == data.data_type &&
          output.size_bytes() == static_cast<size_t>(out_count) * ElementSize(data.data_type),
      "kernel::ReduceMean preallocated output buffer has unexpected size in bytes.");

  if (naxes == 0 && noop_with_empty_axes) {
    if (data.size_bytes() > 0) {
      std::memcpy(output.mutable_bytes(), data.bytes(), data.size_bytes());
    }
    return;
  }
  const Shape out_shape_noreduce = ComputeOutputShape(data.shape, is_reduced, /*keepdims=*/false);
  MeanReduce(data, is_reduced, out_shape_noreduce, output, tuning().parallel_minimum_elements);
}

void ReduceMean::Run(RuntimeContext &rt) {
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
