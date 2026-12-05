// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_lib/defs/schema.h"
#include "onnx_op/operator_sets.h"
#include "onnx_op/operator_sets_time.h"

#include <gtest/gtest.h>

using namespace ONNX_LIGHT_NAMESPACE;
using namespace ONNX_LIGHT_NAMESPACE::onnx_op::time;

namespace Test {
namespace {

using core::schema::LightOpSchema;
using core::schema::SchemaError;
using core::schema::SchemaInputValue;
using Inputs = std::vector<std::optional<SchemaInputValue>>;

SchemaInputValue TimeInput(const char *denotation, int dtype = TensorProto::INT64) {
  ValueInfoProto info;
  auto *type = info.mutable_type();
  type->mutable_tensor_type()->set_elem_type(dtype);
  if (*denotation != '\0') {
    type->set_denotation(denotation);
  }
  return info;
}

NodeProto TimeNode(const LightOpSchema &schema) {
  NodeProto node;
  node.set_domain(schema.domain());
  node.set_op_type(schema.name());
  for (const auto &input : schema.inputs()) {
    node.add_input(input.name);
  }
  node.add_output("Y");
  return node;
}

} // namespace

TEST(TimeOpSchema, RegistersInLightSchemaOnly) {
  for (const auto *op :
       {"Add", "Sub", "Mul", "Div", "Cast", "ReduceMin", "ReduceMax", "ReduceSum", "ReduceMean"}) {
    SCOPED_TRACE(op);
    const auto schemas = onnx_op::GetAllOnnxOpSchemasWithHistory(op, false);
    EXPECT_EQ(std::count_if(schemas.begin(), schemas.end(),
                            [](const auto &schema) {
                              return schema.domain() == kDomain && schema.since_version() == 1 &&
                                     schema.doc().empty();
                            }),
              1);
    EXPECT_TRUE(std::any_of(schemas.begin(), schemas.end(), [](const auto &schema) {
      return schema.domain() == core::schema::kOnnxDomain;
    }));
    EXPECT_EQ(OpSchemaRegistry::Schema(op, 1, kDomain), nullptr);
  }
}

TEST(TimeOpSchema, VerifiesTemporalArithmetic) {
  const auto add = GetAllOnnxOpTimeSchemasWithHistory("Add").front();
  const auto sub = GetAllOnnxOpTimeSchemasWithHistory("Sub").front();
  const auto add_node = TimeNode(add);
  const auto sub_node = TimeNode(sub);
  const Inputs offset{TimeInput(kTimestamp), TimeInput(kDuration)};
  const Inputs reversed{TimeInput(kDuration), TimeInput(kTimestamp)};
  const Inputs timestamps{TimeInput(kTimestamp), TimeInput(kTimestamp)};
  const Inputs plain_int{TimeInput(""), TimeInput(kDuration)};
  const Inputs wrong_dtype{TimeInput(kTimestamp, TensorProto::FLOAT), TimeInput(kDuration)};
  const Inputs partial{std::nullopt, TimeInput(kTimestamp)};
  EXPECT_NO_THROW(add.Verify(add_node, &offset));
  EXPECT_NO_THROW(add.Verify(add_node, &reversed));
  EXPECT_NO_THROW(add.Verify(add_node, &partial));
  EXPECT_THROW(add.Verify(add_node, &timestamps), SchemaError);
  EXPECT_THROW(add.Verify(add_node, &plain_int), SchemaError);
  EXPECT_THROW(add.Verify(add_node, &wrong_dtype), SchemaError);
  EXPECT_NO_THROW(sub.Verify(sub_node, &offset));
  EXPECT_NO_THROW(sub.Verify(sub_node, &timestamps));
  EXPECT_THROW(sub.Verify(sub_node, &reversed), SchemaError);

  const Inputs scale{TimeInput(kDuration), TimeInput("")};
  const Inputs durations{TimeInput(kDuration), TimeInput(kDuration)};
  for (const auto *op : {"Mul", "Div"}) {
    SCOPED_TRACE(op);
    const auto schema = GetAllOnnxOpTimeSchemasWithHistory(op).front();
    const auto node = TimeNode(schema);
    EXPECT_NO_THROW(schema.Verify(node, &scale));
    EXPECT_THROW(schema.Verify(node, &durations), SchemaError);
  }
}

TEST(TimeOpSchema, VerifiesReductionsAndCast) {
  const Inputs duration{TimeInput(kDuration), TimeInput("")};
  const Inputs timestamp{TimeInput(kTimestamp), TimeInput("")};
  const Inputs temporal_axes{TimeInput(kDuration), TimeInput(kDuration)};
  for (const auto *op : {"ReduceMin", "ReduceMax", "ReduceSum", "ReduceMean"}) {
    SCOPED_TRACE(op);
    const auto schema = GetAllOnnxOpTimeSchemasWithHistory(op).front();
    const auto node = TimeNode(schema);
    EXPECT_NO_THROW(schema.Verify(node, &duration));
    EXPECT_THROW(schema.Verify(node, &temporal_axes), SchemaError);
    if (schema.name() == "ReduceSum") {
      EXPECT_THROW(schema.Verify(node, &timestamp), SchemaError);
    } else {
      EXPECT_NO_THROW(schema.Verify(node, &timestamp));
    }
  }

  const auto cast = GetAllOnnxOpTimeSchemasWithHistory("Cast").front();
  auto node = TimeNode(cast);
  const Inputs plain{TimeInput("")};
  EXPECT_THROW(cast.Verify(node, &plain), SchemaError);
  auto *to = node.add_attribute();
  to->set_name("to");
  to->set_type(AttributeProto::STRING);
  to->set_s(kTimestamp);
  EXPECT_NO_THROW(cast.Verify(node, &plain));
}

} // namespace Test
