// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/backend_test/cases/quantization/include_quantization_cases.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test {

void CollectQuantizationTestCases(std::vector<TestCase> &registry, const std::string &op_type,
                                  TestMode mode) {
  static const OpRegisterModeMap kEntries = {
      {"Quantize", &RegisterQuantizeCases},
      {"BlockQuantizationScales", &RegisterBlockQuantizationScalesCases},
      {"PackMatMulNBits", &RegisterPackMatMulNBitsCases},
      {"Dequantize", &RegisterDequantizeCases},
      {"QuantizeLinear", &RegisterQuantizeLinearCases},
      {"DequantizeLinear", &RegisterDequantizeLinearCases},
      {"DequantizePacked", &RegisterDequantizePackedCases},
      {"DynamicQuantizeLinear", &RegisterDynamicQuantizeLinearCases},
      {"QLinearMatMul", &RegisterQLinearMatMulCases},
      {"QLinearConv", &RegisterQLinearConvCases},
  };
  DispatchRegisterByOpType(registry, op_type, kEntries, mode);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test
