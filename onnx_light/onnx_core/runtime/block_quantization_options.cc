// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/quantization.h"

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

bool IsBlockQuantizationInput(int32_t dtype) {
  return dtype == TensorProto::FLOAT || dtype == TensorProto::FLOAT16 ||
         dtype == TensorProto::BFLOAT16 || dtype == TensorProto::DOUBLE;
}

int64_t BlockCount(int64_t length, int64_t block_size) {
  return length / block_size + (length % block_size != 0);
}

BlockQuantizationOptions ParseBlockQuantizationOptions(const NodeProto &node) {
  const bool pack = node.op_type() == "PackMatMulNBits";
  const auto type = GetRequiredAttributeInt(node, "element_type");
  int bits = 0;
  switch (type) {
  case TensorProto::INT2:
  case TensorProto::UINT2:
    bits = 2;
    break;
  case TensorProto::INT4:
  case TensorProto::UINT4:
    bits = 4;
    break;
  case TensorProto::INT8:
  case TensorProto::UINT8:
    bits = 8;
    break;
  case TensorProto::FLOAT4E2M1:
  case TensorProto::FLOAT8E4M3FN:
  case TensorProto::FLOAT8E4M3FNUZ:
  case TensorProto::FLOAT8E5M2:
  case TensorProto::FLOAT8E5M2FNUZ:
    EXT_ENFORCE_INVALID(!pack, "PackMatMulNBits requires an integer element_type.");
    break;
  default:
    EXT_THROW_INVALID("Unsupported block quantization element_type: ", type);
  }
  const auto block = GetRequiredAttributeInt(node, "block_size");
  const auto scale = GetAttributeIntOrDefault(node, "scale_type", TensorProto::FLOAT);
  const auto symmetric = GetAttributeIntOrDefault(node, "symmetric", 1);
  const auto global = GetAttributeIntOrDefault(node, "global_scale", 0);
  const auto method = GetAttributeIntOrDefault(node, "method", 0);
  const auto iterations = GetAttributeIntOrDefault(node, "iterations", 4);
  const auto grid = GetAttributeIntOrDefault(node, "grid_size", 16);
  const float ratio = GetAttributeFloatOrDefault(node, "grid_min_ratio", 0.5f);
  EXT_ENFORCE_INVALID(block >= (bits ? 16 : 1) && block <= UINT32_MAX && (block & (block - 1)) == 0,
                      "Invalid block quantization block_size.");
  EXT_ENFORCE_INVALID(
      scale == TensorProto::FLOAT || scale == TensorProto::FLOAT16 ||
          scale == TensorProto::BFLOAT16 ||
          (scale == TensorProto::FLOAT8E8M0 && !bits && block == 32) ||
          (scale == TensorProto::FLOAT8E4M3FN && type == TensorProto::FLOAT4E2M1 && block == 16),
      "Invalid scale_type or block_size for this quantization format.");
  EXT_ENFORCE_INVALID(symmetric == 1 || (symmetric == 0 && bits),
                      "Asymmetric block quantization requires an integer format.");
  EXT_ENFORCE_INVALID(global == 0 || (global == 1 && scale == TensorProto::FLOAT8E4M3FN),
                      "global_scale requires NVFP4 (FLOAT4E2M1 with E4M3FN scales).");
  EXT_ENFORCE_INVALID(method >= 0 && method <= 5 && (method != 1 || bits),
                      "Invalid block quantization method for this format.");
  EXT_ENFORCE_INVALID(iterations >= 1 && iterations <= 1024 && grid >= 2 && grid <= 1024 &&
                          ratio > 0 && ratio <= 1,
                      "Invalid block quantization search parameters.");
  return {static_cast<int32_t>(type),
          static_cast<int32_t>(scale),
          block,
          bits,
          symmetric == 1,
          global == 1,
          static_cast<BlockQuantizationScaleMethod>(method),
          iterations,
          grid,
          ratio};
}

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
