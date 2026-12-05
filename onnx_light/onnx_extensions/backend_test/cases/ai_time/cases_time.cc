// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/backend_test/cases/ai_time/cases_time.h"
#include "onnx_core/backend_test/expect.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test {
using namespace core::backend_test;
using namespace core::runtime;
namespace {
Tensor TimeTensor(int32_t type, Shape shape, std::vector<int64_t> values) {
  Tensor tensor = Tensor::FromInt64("", shape, values);
  tensor.data_type = type;
  return tensor;
}
} // namespace

void CollectTimeTestCases(std::vector<TestCase> &registry, const std::string &op_type,
                          TestMode mode) {
  if (mode == TestMode::BENCHMARK)
    return;
  for (const std::string op :
       {"Add", "Sub", "Mul", "Div", "Cast", "ReduceMin", "ReduceMax", "ReduceSum", "ReduceMean"}) {
    if (!op_type.empty() && op_type != op)
      continue;
    NodeProto node;
    node.set_domain("ai.time");
    node.set_op_type(op);
    node.add_input("x");
    node.add_output("y");
    Tensors inputs;
    Tensors outputs;
    if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
      node.add_input("z");
      inputs.push_back(TimeTensor(DataType::DURATION, {2}, {8, -4}));
      inputs.push_back(
          TimeTensor(op == "Mul" || op == "Div" ? DataType::INT64 : DataType::DURATION, {}, {2}));
      const std::vector<int64_t> values = op == "Add"   ? std::vector<int64_t>{10, -2}
                                          : op == "Sub" ? std::vector<int64_t>{6, -6}
                                          : op == "Mul" ? std::vector<int64_t>{16, -8}
                                                        : std::vector<int64_t>{4, -2};
      outputs.push_back(TimeTensor(DataType::DURATION, {2}, values));
    } else if (op == "Cast") {
      inputs.push_back(TimeTensor(DataType::INT64, {2}, {8, -4}));
      outputs.push_back(TimeTensor(DataType::TIMESTAMP, {2}, {8, -4}));
      auto *attr = node.add_attribute();
      attr->set_name("to");
      attr->set_type(AttributeProto::INT);
      attr->set_i(DataType::TIMESTAMP);
    } else {
      inputs.push_back(TimeTensor(DataType::DURATION, {2}, {8, -4}));
      const int64_t value = op == "ReduceMin"   ? -4
                            : op == "ReduceMax" ? 8
                            : op == "ReduceSum" ? 4
                                                : 2;
      outputs.push_back(TimeTensor(DataType::DURATION, {1}, {value}));
    }
    Expect(node, inputs, outputs, "test_ai_time_" + op, {{"ai.time", 1}}, "backend-test", registry);
  }
}
} // namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test
