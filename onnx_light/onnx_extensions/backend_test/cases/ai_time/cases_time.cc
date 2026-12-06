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

  struct MixedCase {
    const char *op;
    const char *suffix;
    int32_t left;
    int32_t right;
    int32_t result;
    std::vector<int64_t> expected;
  };
  for (const MixedCase &test : {MixedCase{"Add",
                                          "timestamp_duration",
                                          DataType::TIMESTAMP,
                                          DataType::DURATION,
                                          DataType::TIMESTAMP,
                                          {11, -7}},
                                MixedCase{"Add",
                                          "duration_timestamp",
                                          DataType::DURATION,
                                          DataType::TIMESTAMP,
                                          DataType::TIMESTAMP,
                                          {11, -7}},
                                MixedCase{"Sub",
                                          "timestamp_duration",
                                          DataType::TIMESTAMP,
                                          DataType::DURATION,
                                          DataType::TIMESTAMP,
                                          {7, -11}},
                                MixedCase{"Sub",
                                          "timestamp_timestamp",
                                          DataType::TIMESTAMP,
                                          DataType::TIMESTAMP,
                                          DataType::DURATION,
                                          {7, -11}},
                                MixedCase{"Mul",
                                          "integer_duration",
                                          DataType::INT64,
                                          DataType::DURATION,
                                          DataType::DURATION,
                                          {18, -18}}}) {
    if (!op_type.empty() && op_type != test.op)
      continue;
    NodeProto node;
    node.set_domain("ai.time");
    node.set_op_type(test.op);
    node.add_input("x");
    node.add_input("z");
    node.add_output("y");
    Expect(node, {TimeTensor(test.left, {2}, {9, -9}), TimeTensor(test.right, {}, {2})},
           {TimeTensor(test.result, {2}, test.expected)},
           std::string("test_ai_time_") + test.op + "_" + test.suffix, {{"ai.time", 1}},
           "backend-test", registry);
  }
  for (const int32_t type : {DataType::FLOAT, DataType::DOUBLE}) {
    for (const std::string op : {"Mul", "Div"}) {
      if (!op_type.empty() && op_type != op)
        continue;
      for (const bool reversed : {false, true}) {
        if (op == "Div" && reversed)
          continue;
        NodeProto node;
        node.set_domain("ai.time");
        node.set_op_type(op);
        node.add_input("x");
        node.add_input("z");
        node.add_output("y");
        Tensor factor = type == DataType::FLOAT ? Tensor::FromFloat("", {}, {0.5f})
                                                : Tensor::FromDouble("", {}, {0.5});
        Tensor duration = TimeTensor(DataType::DURATION, {2}, {9, -9});
        Tensors inputs = reversed ? Tensors{factor, duration} : Tensors{duration, factor};
        const std::vector<int64_t> expected =
            op == "Mul" ? std::vector<int64_t>{4, -4} : std::vector<int64_t>{18, -18};
        const std::string suffix = type == DataType::FLOAT ? "float" : "double";
        std::string name = "test_ai_time_";
        name += op;
        name += "_";
        name += suffix;
        name += reversed ? "_duration" : "_scale";
        Expect(node, inputs, {TimeTensor(DataType::DURATION, {2}, expected)}, name,
               {{"ai.time", 1}}, "backend-test", registry);
      }
    }
  }
  if (op_type.empty() || op_type == "Div") {
    for (const int32_t to :
         {DataType::UNDEFINED, DataType::FLOAT, DataType::DOUBLE, DataType::INT64}) {
      NodeProto node;
      node.set_domain("ai.time");
      node.set_op_type("Div");
      node.add_input("x");
      node.add_input("z");
      node.add_output("y");
      if (to != DataType::UNDEFINED) {
        auto *attribute = node.add_attribute();
        attribute->set_name("to");
        attribute->set_type(AttributeProto::INT);
        attribute->set_i(to);
      }
      Tensors outputs;
      if (to == DataType::DOUBLE)
        outputs.push_back(Tensor::FromDouble("", {2}, {4.5, -4.5}));
      else if (to == DataType::INT64)
        outputs.push_back(Tensor::FromInt64("", {2}, {4, -4}));
      else
        outputs.push_back(Tensor::FromFloat("", {2}, {4.5f, -4.5f}));
      Expect(
          node,
          {TimeTensor(DataType::DURATION, {2}, {9, -9}), TimeTensor(DataType::DURATION, {}, {2})},
          outputs, "test_ai_time_Div_ratio_" + std::to_string(to), {{"ai.time", 1}}, "backend-test",
          registry);
    }
  }
}
} // namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test
