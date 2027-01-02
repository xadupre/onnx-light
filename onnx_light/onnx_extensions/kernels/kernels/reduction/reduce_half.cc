// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/reduction/include_reduction_kernels.h"

#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/parallel_for.h"
#include <algorithm>
#include <cmath>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::reduction_detail {

void ReduceHalf(const Tensor &data, const Shape &is_reduced, HalfReduction op, Tensor &output,
                int64_t minimum_elements) {
  const size_t rank = data.shape.size();
  const int64_t count = data.shape.product(0, rank, "half-precision reduction");
  EXT_ENFORCE_INVALID(data.size_bytes() % sizeof(uint16_t) == 0 &&
                          data.size_bytes() / sizeof(uint16_t) == static_cast<uint64_t>(count),
                      "Half-precision reduction: input buffer size mismatch.");
  const int64_t out_count = output.element_count();
  if (out_count == 0)
    return;
  const bool fp16 = data.data_type == DataType::FLOAT16;
  const auto decode = fp16 ? Float16BitsToFloat : Bfloat16BitsToFloat;
  const auto encode = fp16 ? FloatToFloat16Bits : FloatToBfloat16Bits;
  const auto *src = reinterpret_cast<const uint16_t *>(data.bytes());
  auto *dst = reinterpret_cast<uint16_t *>(output.mutable_bytes());
  const float identity = op == HalfReduction::Product ? 1.0f : 0.0f;
  if (count == 0) {
    std::fill_n(dst, out_count, encode(identity));
    return;
  }

  Shape strides;
  strides.assign(rank, 1);
  for (size_t d = rank; d-- > 1;)
    strides[d - 1] = strides[d] * data.shape[d];
  const int64_t group_size = count / out_count;
  const int64_t grain =
      std::max<int64_t>(1, minimum_elements / group_size + (minimum_elements % group_size != 0));

  // Walk each output's reduction in row-major order and keep only its float accumulator.
  ParallelFor(
      out_count, grain,
      [&](int64_t begin, int64_t end) {
        Shape pos;
        pos.assign(rank, 0);
        for (int64_t out = begin; out < end; ++out) {
          int64_t offset = 0;
          int64_t remaining = out;
          for (size_t d = rank; d-- > 0;) {
            if (!is_reduced[d]) {
              offset += (remaining % data.shape[d]) * strides[d];
              remaining /= data.shape[d];
            }
          }
          float acc = identity;
          for (int64_t i = 0; i < group_size; ++i) {
            const float value = decode(src[offset]);
            if (op == HalfReduction::Product)
              acc *= value;
            else if (op == HalfReduction::L1)
              acc += std::fabs(value);
            else if (op == HalfReduction::L2 || op == HalfReduction::SumSquare)
              acc += value * value;
            else
              acc += value;
            for (size_t d = rank; d-- > 0;) {
              if (!is_reduced[d])
                continue;
              if (++pos[d] < data.shape[d]) {
                offset += strides[d];
                break;
              }
              offset -= (pos[d] - 1) * strides[d];
              pos[d] = 0;
            }
          }
          dst[out] = encode(op == HalfReduction::L2 ? std::sqrt(acc) : acc);
        }
      },
      "ReduceHalf");
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::reduction_detail
