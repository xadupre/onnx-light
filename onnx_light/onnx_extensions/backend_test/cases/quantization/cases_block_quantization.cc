// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/expect.h"
#include "onnx_extensions/backend_test/cases/quantization/include_quantization_cases.h"
#include "onnx_proto/onnx_helper.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test {
namespace {

NodeProto MakeBlockNode(const char *op, int64_t type) {
  NodeProto node;
  node.set_domain("ai.rt");
  node.set_op_type(op);
  node.add_input("W");
  AddAttribute<int64_t>(node, "element_type", type);
  AddAttribute<int64_t>(node, "block_size", 16);
  return node;
}

} // namespace

void RegisterBlockQuantizationScalesCases(std::vector<TestCase> &registry, TestMode mode) {
  if (mode == TestMode::BENCHMARK)
    return;
  const std::vector<OpsetId> opsets{DefaultOpset(24), {"ai.rt", 1}};
  {
    auto node = MakeBlockNode("BlockQuantizationScales", TensorProto::INT4);
    node.add_output("scales");
    node.add_output("zero_points");
    AddAttribute<int64_t>(node, "symmetric", 0);
    Expect(registry, std::move(node), "test_cc_blockquantizationscales_int4_asymmetric_tail",
           opsets, []() -> IoData {
             std::vector<float> weights(34, 0);
             weights[0] = -4;
             weights[1] = 11;
             weights[16] = 30;
             return {{Tensor::FromFloat({2, 17}, weights)},
                     {Tensor::FromFloat({2, 2}, {1, 2, 1, 1}),
                      Tensor::FromUint8({2, 2}, {4, 0, 8, 8})}};
           });
  }
  {
    auto node = MakeBlockNode("BlockQuantizationScales", TensorProto::FLOAT4E2M1);
    node.add_output("scales");
    node.add_output("");
    node.add_output("global_scale");
    AddAttribute<int64_t>(node, "scale_type", TensorProto::FLOAT8E4M3FN);
    AddAttribute<int64_t>(node, "global_scale", 1);
    Expect(registry, std::move(node), "test_cc_blockquantizationscales_nvfp4_global", opsets,
           []() -> IoData {
             std::vector<float> weights(17, 0);
             weights[0] = 5376;
             return {{Tensor::FromFloat({1, 17}, weights)},
                     {Tensor(TensorProto::FLOAT8E4M3FN, {1, 2}, {0x7e, 0x38}),
                      Tensor::FromFloat({}, {2})}};
           });
  }
}

void RegisterPackMatMulNBitsCases(std::vector<TestCase> &registry, TestMode mode) {
  if (mode == TestMode::BENCHMARK)
    return;
  auto node = MakeBlockNode("PackMatMulNBits", TensorProto::INT2);
  node.add_input("scales");
  node.add_input("zero_points");
  node.add_output("B");
  node.add_output("packed_zero_points");
  Expect(registry, std::move(node), "test_cc_packmatmulnbits_int2_asymmetric_tail",
         {DefaultOpset(18), {"ai.rt", 1}}, []() -> IoData {
           std::vector<float> weights(17, 0);
           weights[0] = -2;
           weights[2] = 2;
           weights[3] = 4;
           weights[16] = -0.5f;
           return {{Tensor::FromFloat({1, 17}, weights), Tensor::FromFloat({1, 2}, {2, 0.5f}),
                    Tensor::FromUint8({1, 2}, {1, 2})},
                   {Tensor::FromUint8({1, 2, 4}, {0xe4, 0x55, 0x55, 0x55, 1, 0, 0, 0}),
                    Tensor::FromUint8({1, 1}, {9})}};
         });
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test
