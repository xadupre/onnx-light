// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernel_peak_memory_helpers.h"
#include "onnx_extensions/kernels/kernels/nn/include_nn_kernels.h"

#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/float16_promote.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/kernels/parallel_for.h"
#include "onnx_core/runtime/memory/temporary_buffer.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_extensions/kernels/kernel_run_helpers.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

namespace {

constexpr uint32_t kTuningAbi = 1;
constexpr int64_t kPortableParallelMinimum = core::runtime::kParallelForGrainSize;
constexpr std::array<int32_t, 3> kSupportedElementTypes = {
    static_cast<int32_t>(DataType::FLOAT), static_cast<int32_t>(DataType::FLOAT16),
    static_cast<int32_t>(DataType::BFLOAT16)};

bool IsSupportedType(int32_t dtype) {
  return std::find(kSupportedElementTypes.begin(), kSupportedElementTypes.end(), dtype) !=
         kSupportedElementTypes.end();
}

// Returns ``axis`` normalized to the ``[0, rank)`` range.
int64_t NormalizeAxis(int64_t axis, int64_t rank) {
  if (axis < 0) {
    axis += rank;
  }
  EXT_ENFORCE_INVALID(axis >= 0 && axis < rank,
                      "kernel::RMSNormalization: axis out of range for X's rank.");
  return axis;
}

// Validates that ``scale``'s shape is unidirectionally broadcastable to the
// normalized shape ``X.shape[axis:]``.
void CheckScaleBroadcast(const onnx_kernels::Shape &x_shape, int64_t axis,
                         const onnx_kernels::Shape &scale_shape) {
  const int64_t normalized_rank = static_cast<int64_t>(x_shape.size()) - axis;
  EXT_ENFORCE_INVALID(static_cast<int64_t>(scale_shape.size()) <= normalized_rank,
                      "kernel::RMSNormalization: scale rank cannot exceed normalized rank.");
  const int64_t offset = normalized_rank - static_cast<int64_t>(scale_shape.size());
  for (size_t i = 0; i < scale_shape.size(); ++i) {
    const int64_t x_dim = x_shape[static_cast<size_t>(axis + offset) + i];
    const int64_t s_dim = scale_shape[i];
    EXT_ENFORCE_INVALID(s_dim == x_dim || s_dim == 1,
                        "kernel::RMSNormalization: scale shape is not broadcastable to "
                        "X's normalized shape.");
  }
}

} // namespace

RMSNormalization::RMSNormalization(const KernelContext &ctx)
    : ParallelTunableKernel(ctx, "RMSNormalization", kSupportedElementTypes,
                            kPortableParallelMinimum, kTuningAbi) {}

ONNX_LIGHT_REGISTER_PARALLEL_TUNING_SCHEMA(RMSNormalization)

Tensor RMSNormalization::operator()(const Tensor &x, const Tensor &scale, int64_t axis,
                                    float epsilon, RuntimeContext *rt) const {
  EXT_ENFORCE_INVALID(IsSupportedType(x.data_type),
                      "kernel::RMSNormalization: X must be FLOAT, FLOAT16 or BFLOAT16.");
  EXT_ENFORCE_INVALID(IsSupportedType(scale.data_type),
                      "kernel::RMSNormalization: scale must be FLOAT, FLOAT16 or BFLOAT16.");
  // Y has the type of scale and the shape of X.
  const size_t out_n_bytes = static_cast<size_t>(x.element_count()) * ElementSize(scale.data_type);
  Tensor out = rt ? rt->MakeOutputTensor(0, scale.data_type, x.shape, out_n_bytes)
                  : MakeOutputTensor(scale.data_type, x.shape, out_n_bytes, nullptr);
  (*this)(x, scale, out, axis, epsilon, rt);
  return out;
}

void RMSNormalization::operator()(const Tensor &x, const Tensor &scale, Tensor &output,
                                  int64_t axis, float epsilon, RuntimeContext *rt) const {
  EXT_ENFORCE_INVALID(IsSupportedType(x.data_type),
                      "kernel::RMSNormalization: X must be FLOAT, FLOAT16 or BFLOAT16.");
  EXT_ENFORCE_INVALID(IsSupportedType(scale.data_type),
                      "kernel::RMSNormalization: scale must be FLOAT, FLOAT16 or BFLOAT16.");
  EXT_ENFORCE_INVALID(output.data_type == scale.data_type,
                      "kernel::RMSNormalization: output must have the same dtype as scale.");
  EXT_ENFORCE_INVALID(output.shape == x.shape,
                      "kernel::RMSNormalization: output must have the same shape as X.");
  EXT_ENFORCE_INVALID(output.size_bytes() ==
                          static_cast<size_t>(x.element_count()) * ElementSize(scale.data_type),
                      "kernel::RMSNormalization: output buffer has an unexpected byte size.");
  const bool x_half = IsHalfPrecision(x.data_type);
  const bool half = IsHalfPrecision(scale.data_type);

  const int64_t rank = static_cast<int64_t>(x.shape.size());
  EXT_ENFORCE_INVALID(rank >= 1, "kernel::RMSNormalization: X must have rank >= 1.");
  axis = NormalizeAxis(axis, rank);

  CheckScaleBroadcast(x.shape, axis, scale.shape);

  // Compute the size of the outer block (axes [0, axis)) and the normalized
  // block (axes [axis, rank)).
  int64_t outer = 1;
  for (int64_t i = 0; i < axis; ++i) {
    outer *= x.shape[static_cast<size_t>(i)];
  }
  int64_t norm_size = 1;
  for (int64_t i = axis; i < rank; ++i) {
    norm_size *= x.shape[static_cast<size_t>(i)];
  }

  // Resolve the broadcast: a normalized-shape coordinate
  // ``(c_0, ..., c_{normalized_rank-1})`` maps to the last ``scale_rank``
  // coordinates in ``scale``, with any ``scale`` dim equal to 1 contributing 0.
  const int64_t normalized_rank = rank - axis;
  const int64_t scale_rank = static_cast<int64_t>(scale.shape.size());
  const int64_t offset = normalized_rank - scale_rank;

  // Scratch buffers are drawn from the runtime allocator backing ``output``
  // (when it is allocator-backed), mirroring kernel::QuantizeLinear; they fall
  // back to inline storage otherwise. ``TemporaryTypedBuffer`` leaves its
  // storage uninitialized, so any scratch that is read before being written is
  // cleared explicitly below.
  RawBufferAllocator *allocator = rt ? rt->execution_allocator() : nullptr;

  // Pre-compute the per-element index into ``scale`` for every position in the
  // normalized block. A scalar ``scale`` (scale_rank == 0) broadcasts to index
  // 0 everywhere, so the zeroed buffer is left untouched. The count is
  // clamped to at least 1 to avoid a zero-size allocation when ``norm_size`` is
  // 0 (the index buffer is then never read).
  const std::size_t scale_index_count = static_cast<std::size_t>(norm_size > 0 ? norm_size : 1);
  detail::TemporaryTypedBuffer<int64_t> scale_index_buf(scale_index_count, allocator,
                                                        "kernel::RMSNormalization scale_index");
  int64_t *scale_index = scale_index_buf.data();
  std::memset(scale_index, 0, scale_index_count * sizeof(int64_t));

  if (norm_size > 0 && scale_rank > 0) {
    detail::TemporaryTypedBuffer<int64_t> scale_strides_buf(
        static_cast<std::size_t>(scale_rank), allocator, "kernel::RMSNormalization scale_strides");
    int64_t *scale_strides = scale_strides_buf.data();
    int64_t stride = 1;
    for (int64_t i = scale_rank - 1; i >= 0; --i) {
      const int64_t dim = scale.shape[static_cast<size_t>(i)];
      scale_strides[static_cast<size_t>(i)] = dim == 1 ? 0 : stride;
      stride *= dim;
    }

    // Walk through the normalized block coordinates in row-major order
    // and accumulate the scale index using ``scale_strides``.
    detail::TemporaryTypedBuffer<int64_t> coord_buf(static_cast<std::size_t>(normalized_rank),
                                                    allocator, "kernel::RMSNormalization coord");
    int64_t *coord = coord_buf.data();
    std::memset(coord, 0, static_cast<std::size_t>(normalized_rank) * sizeof(int64_t));
    for (int64_t flat = 0; flat < norm_size; ++flat) {
      int64_t si = 0;
      for (int64_t i = offset; i < normalized_rank; ++i) {
        si += coord[static_cast<size_t>(i)] * scale_strides[static_cast<size_t>(i - offset)];
      }
      scale_index[static_cast<size_t>(flat)] = si;

      // Increment ``coord`` in row-major order (last dim varies fastest).
      for (int64_t i = normalized_rank - 1; i >= 0; --i) {
        ++coord[static_cast<size_t>(i)];
        if (coord[static_cast<size_t>(i)] < x.shape[static_cast<size_t>(axis + i)]) {
          break;
        }
        coord[static_cast<size_t>(i)] = 0;
      }
    }
  }

  const Tensor x_float = x_half ? PromoteToFloat32(x, rt) : Tensor{};
  const Tensor scale_float = half ? PromoteToFloat32(scale, rt) : Tensor{};
  // A FLOAT ``X`` written as a half-precision ``Y`` into the same buffer would
  // let a row overwrite the input of a row processed by another thread.
  const auto x_begin = reinterpret_cast<std::uintptr_t>(x.bytes());
  const auto out_begin = reinterpret_cast<std::uintptr_t>(output.bytes());
  const bool overlaps = x_begin <= out_begin ? out_begin - x_begin < x.size_bytes()
                                             : x_begin - out_begin < output.size_bytes();
  const bool copy_x = !x_half && x.data_type != output.data_type && x.size_bytes() > 0 && overlaps;
  detail::TemporaryTypedBuffer<float> x_copy_buf(
      copy_x ? static_cast<std::size_t>(x.element_count()) : 1, allocator,
      "kernel::RMSNormalization x_copy");
  if (copy_x) {
    std::memcpy(x_copy_buf.data(), x.AsFloat(), x.size_bytes());
  }
  const float *px = x_half ? x_float.AsFloat() : (copy_x ? x_copy_buf.data() : x.AsFloat());
  const float *ps = half ? scale_float.AsFloat() : scale.AsFloat();
  float *py = half ? nullptr : output.AsFloat();
  uint16_t *py_half = half ? reinterpret_cast<uint16_t *>(output.mutable_bytes()) : nullptr;
  // ``Normalized`` is cast to the type of scale before the multiplication.
  const auto encode = scale.data_type == static_cast<int32_t>(DataType::FLOAT16)
                          ? FloatToFloat16Bits
                          : FloatToBfloat16Bits;
  const auto decode = scale.data_type == static_cast<int32_t>(DataType::FLOAT16)
                          ? Float16BitsToFloat
                          : Bfloat16BitsToFloat;

  // For each outer position, compute the mean of squares over the normalized
  // axes, take the square root and divide ``X`` by it. Then multiply by the
  // broadcasted scale.
  const int64_t work_per_row = std::max<int64_t>(1, norm_size * 2);
  const int64_t grain =
      std::max<int64_t>(1, tuning().parallel_minimum_elements / work_per_row +
                               (tuning().parallel_minimum_elements % work_per_row != 0));
  ParallelFor(
      outer, grain,
      [&](int64_t begin, int64_t end) {
        for (int64_t o = begin; o < end; ++o) {
          const int64_t base = o * norm_size;
          double sqsum = 0.0;
          for (int64_t i = 0; i < norm_size; ++i) {
            const double v = static_cast<double>(px[base + i]);
            sqsum += v * v;
          }
          const double mean = norm_size > 0 ? sqsum / static_cast<double>(norm_size) : 0.0;
          const float rms = std::sqrt(static_cast<float>(mean) + epsilon);
          for (int64_t i = 0; i < norm_size; ++i) {
            const float normalized = px[base + i] / rms;
            const float s = ps[scale_index[static_cast<size_t>(i)]];
            if (half) {
              py_half[base + i] = encode(decode(encode(normalized)) * s);
            } else {
              py[base + i] = normalized * s;
            }
          }
        }
      },
      "RMSNormalization");
}

void RMSNormalization::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputCount(node, 2);
  RequireOutputCount(node, 1);
  const Tensor &x = GetInput(node, 0, rt);
  const Tensor &scale = GetInput(node, 1, rt);
  SetOutput(node, 0, (*this)(x, scale, GetNormAxis(node), GetEpsilon(node), &rt), rt);
}

PeakMemoryEstimate ComputePeakMemoryRMSNormalization(Device, const NodeProto &node,
                                                     const std::vector<SymShape> &inputs) {
  if (!peak_memory_detail::PeakMemoryShapesAvailable(inputs, 2, 2) || inputs[0].Empty())
    return core::shapes::UnknownPeakMemory(node.domain(), node.op_type());
  const auto &x = inputs[0];
  const auto &scale = inputs[1];
  std::optional<int64_t> axis = -1;
  for (const auto &attr : node.attribute()) {
    if (attr.name() != "axis")
      continue;
    if (!attr.ref_attr_name().empty()) {
      axis.reset();
    } else {
      if (attr.type() != AttributeProto::INT)
        return core::shapes::UnknownPeakMemory(node.domain(), node.op_type());
      axis = attr.i();
    }
  }

  size_t min_normalized_rank = std::max<size_t>(1, scale.Rank());
  size_t max_normalized_rank = x.Rank();
  if (axis) {
    const int64_t rank = static_cast<int64_t>(x.Rank());
    EXT_ENFORCE_INVALID(*axis >= -rank && *axis < rank,
                        "RMSNormalization peak memory: axis out of range.");
    const int64_t normalized_axis = *axis < 0 ? *axis + rank : *axis;
    min_normalized_rank = max_normalized_rank = x.Rank() - static_cast<size_t>(normalized_axis);
  }
  EXT_ENFORCE_INVALID(scale.Rank() <= max_normalized_rank,
                      "RMSNormalization peak memory: scale rank exceeds normalized rank.");

  using core::expressions::dim_add;
  using core::expressions::dim_max;
  using core::symbolic::ToDimType;
  // With a referenced axis, r is any normalized rank from max(1, rank(scale)) to rank(X).
  // If n(r) is the product of the last r dimensions of X, the bound in bytes is
  // 8*(rank(scale) + max_r(max(1, n(r)) + r)) + 4*(elements(X) + elements(scale)).
  const auto index_and_coordinates = [](const SymDim &elements, size_t rank) {
    return dim_add(dim_max(ToDimType(elements), int64_t{1}), static_cast<int64_t>(rank));
  };
  SymDim norm = peak_memory_detail::PeakMemoryElements(x, x.Rank() - min_normalized_rank);
  auto indices = index_and_coordinates(norm, min_normalized_rank);
  // Longer suffixes can contain a zero dimension, so axis 0 is not always
  // the largest workspace. Reuse each suffix product for the next candidate.
  for (size_t rank = min_normalized_rank + 1; rank <= max_normalized_rank; ++rank) {
    norm = peak_memory_detail::PeakMemoryMultiply(norm, x[x.Rank() - rank]);
    indices = dim_max(indices, index_and_coordinates(norm, rank));
  }

  // scale_index is at least one INT64. Coordinate/stride buffers and the
  // half-precision promotions have disjoint lifetimes. This conservative bound
  // also covers the FLOAT copy used for mixed-dtype in-place outputs.
  const SymDim indexing = peak_memory_detail::PeakMemoryMultiply(
      SymDim(int64_t{8}),
      core::symbolic::FromDimType(dim_add(indices, static_cast<int64_t>(scale.Rank()))));
  const SymDim promotion = peak_memory_detail::PeakMemoryMultiply(
      SymDim(int64_t{4}),
      peak_memory_detail::PeakMemoryAdd(peak_memory_detail::PeakMemoryElements(x),
                                        peak_memory_detail::PeakMemoryElements(scale)));
  return {peak_memory_detail::PeakMemoryAdd(indexing, promotion), std::nullopt};
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
