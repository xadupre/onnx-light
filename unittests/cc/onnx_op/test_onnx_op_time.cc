// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_lib/defs/schema.h"
#include "onnx_op/operator_sets.h"
#include "onnx_op/operator_sets_time.h"

#include <algorithm>
#include <gtest/gtest.h>
#include <limits>
#include <set>

using namespace ONNX_LIGHT_NAMESPACE;
using namespace ONNX_LIGHT_NAMESPACE::onnx_op::time;

namespace Test {
namespace {

using core::schema::LightOpSchema;
using core::schema::SchemaError;
using core::schema::SchemaInputValue;
using Inputs = std::vector<std::optional<SchemaInputValue>>;

SchemaInputValue TimeInput(int dtype) {
  ValueInfoProto info;
  auto *type = info.mutable_type();
  type->mutable_tensor_type()->set_elem_type(dtype);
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
  const Inputs offset{TimeInput(TensorProto::TIMESTAMP), TimeInput(TensorProto::DURATION)};
  const Inputs reversed{TimeInput(TensorProto::DURATION), TimeInput(TensorProto::TIMESTAMP)};
  const Inputs timestamps{TimeInput(TensorProto::TIMESTAMP), TimeInput(TensorProto::TIMESTAMP)};
  const Inputs plain_int{TimeInput(TensorProto::INT64), TimeInput(TensorProto::DURATION)};
  const Inputs wrong_dtype{TimeInput(TensorProto::FLOAT), TimeInput(TensorProto::DURATION)};
  const Inputs partial{std::nullopt, TimeInput(TensorProto::TIMESTAMP)};
  EXPECT_NO_THROW(add.Verify(add_node, &offset));
  EXPECT_NO_THROW(add.Verify(add_node, &reversed));
  EXPECT_NO_THROW(add.Verify(add_node, &partial));
  EXPECT_THROW(add.Verify(add_node, &timestamps), SchemaError);
  EXPECT_THROW(add.Verify(add_node, &plain_int), SchemaError);
  EXPECT_THROW(add.Verify(add_node, &wrong_dtype), SchemaError);
  EXPECT_NO_THROW(sub.Verify(sub_node, &offset));
  EXPECT_NO_THROW(sub.Verify(sub_node, &timestamps));
  EXPECT_THROW(sub.Verify(sub_node, &reversed), SchemaError);

  const Inputs scale{TimeInput(TensorProto::DURATION), TimeInput(TensorProto::INT64)};
  const Inputs durations{TimeInput(TensorProto::DURATION), TimeInput(TensorProto::DURATION)};
  for (const auto *op : {"Mul", "Div"}) {
    SCOPED_TRACE(op);
    const auto schema = GetAllOnnxOpTimeSchemasWithHistory(op).front();
    const auto node = TimeNode(schema);
    EXPECT_NO_THROW(schema.Verify(node, &scale));
    if (std::string(op) == "Div") {
      EXPECT_NO_THROW(schema.Verify(node, &durations));
    } else {
      EXPECT_THROW(schema.Verify(node, &durations), SchemaError);
    }
  }
}

TEST(TimeOpSchema, TypeSignaturesSurviveDocStripping) {
  for (bool init_doc : {false, true}) {
    SCOPED_TRACE(init_doc);
    const auto add = GetAllOnnxOpTimeSchemasWithHistory("Add", init_doc).front();
    const auto sub = GetAllOnnxOpTimeSchemasWithHistory("Sub", init_doc).front();
    const Inputs timestamp_duration{TimeInput(TensorProto::TIMESTAMP),
                                    TimeInput(TensorProto::DURATION)};
    const Inputs duration_timestamp{TimeInput(TensorProto::DURATION),
                                    TimeInput(TensorProto::TIMESTAMP)};
    const Inputs timestamp_timestamp{TimeInput(TensorProto::TIMESTAMP),
                                     TimeInput(TensorProto::TIMESTAMP)};
    const Inputs duration_duration{TimeInput(TensorProto::DURATION),
                                   TimeInput(TensorProto::DURATION)};
    EXPECT_NO_THROW(add.Verify(TimeNode(add), &timestamp_duration));
    EXPECT_NO_THROW(add.Verify(TimeNode(add), &duration_timestamp));
    EXPECT_NO_THROW(add.Verify(TimeNode(add), &duration_duration));
    EXPECT_THROW(add.Verify(TimeNode(add), &timestamp_timestamp), SchemaError);
    EXPECT_NO_THROW(sub.Verify(TimeNode(sub), &timestamp_duration));
    EXPECT_NO_THROW(sub.Verify(TimeNode(sub), &timestamp_timestamp));
    EXPECT_NO_THROW(sub.Verify(TimeNode(sub), &duration_duration));
    EXPECT_THROW(sub.Verify(TimeNode(sub), &duration_timestamp), SchemaError);
  }
}

TEST(TimeOpSchema, MixedTypeFormalsUseIndependentParameters) {
  for (bool init_doc : {false, true}) {
    for (const auto *op : {"Add", "Sub", "Cast"}) {
      SCOPED_TRACE(op);
      SCOPED_TRACE(init_doc);
      const auto schema = GetAllOnnxOpTimeSchemasWithHistory(op, init_doc).front();
      std::vector<std::string> types;
      for (const auto &input : schema.inputs())
        types.push_back(input.type);
      for (const auto &output : schema.outputs())
        types.push_back(output.type);
      const std::set<std::string> unique(types.begin(), types.end());
      EXPECT_EQ(unique.size(), types.size());
      for (const auto &type : types) {
        const auto &constraints = schema.type_constraints();
        const auto constraint =
            std::find_if(constraints.begin(), constraints.end(),
                         [&](const auto &entry) { return entry.type_param_str == type; });
        ASSERT_NE(constraint, constraints.end());
        const auto &allowed = constraint->allowed_type_strs;
        EXPECT_NE(std::find(allowed.begin(), allowed.end(), core::schema::TensorType::kTimestamp),
                  allowed.end());
        EXPECT_NE(std::find(allowed.begin(), allowed.end(), core::schema::TensorType::kDuration),
                  allowed.end());
        if (std::string(op) == "Cast") {
          EXPECT_NE(std::find(allowed.begin(), allowed.end(), core::schema::TensorType::kInt64),
                    allowed.end());
        }
      }
    }
  }
}

TEST(TimeOpSchema, CastValidatesTargetWithoutInputMetadata) {
  for (bool init_doc : {false, true}) {
    SCOPED_TRACE(init_doc);
    const auto cast = GetAllOnnxOpTimeSchemasWithHistory("Cast", init_doc).front();
    auto node = TimeNode(cast);
    auto *to = node.add_attribute();
    to->set_name("to");
    to->set_type(AttributeProto::INT);
    const Inputs unknown{std::nullopt};
    EXPECT_THROW(cast.Verify(node), SchemaError);
    for (const int64_t value : {int64_t{TensorProto::INT64}, int64_t{TensorProto::TIMESTAMP},
                                int64_t{TensorProto::DURATION}}) {
      to->set_i(value);
      EXPECT_NO_THROW(cast.Verify(node));
      EXPECT_NO_THROW(cast.Verify(node, &unknown));
    }
    for (const int64_t value :
         {int64_t{TensorProto::FLOAT}, std::numeric_limits<int64_t>::min(),
          std::numeric_limits<int64_t>::max(), (int64_t{1} << 32) + TensorProto::TIMESTAMP,
          -(int64_t{1} << 32) + TensorProto::DURATION}) {
      to->set_i(value);
      EXPECT_THROW(cast.Verify(node), SchemaError) << value;
      EXPECT_THROW(cast.Verify(node, &unknown), SchemaError) << value;
    }
  }
}

TEST(TimeOpSchema, VerifiesReductionsAndCast) {
  const Inputs duration{TimeInput(TensorProto::DURATION), TimeInput(TensorProto::INT64)};
  const Inputs timestamp{TimeInput(TensorProto::TIMESTAMP), TimeInput(TensorProto::INT64)};
  const Inputs temporal_axes{TimeInput(TensorProto::DURATION), TimeInput(TensorProto::DURATION)};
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
  const Inputs plain{TimeInput(TensorProto::INT64)};
  EXPECT_THROW(cast.Verify(node, &plain), SchemaError);
  auto *to = node.add_attribute();
  to->set_name("to");
  to->set_type(AttributeProto::INT);
  to->set_i(TensorProto::TIMESTAMP);
  EXPECT_NO_THROW(cast.Verify(node, &plain));
}

TEST(TimeOpSchema, ReductionAttributesAreBoolean) {
  for (const auto *op : {"ReduceMin", "ReduceMax", "ReduceSum", "ReduceMean"}) {
    SCOPED_TRACE(op);
    const auto schema = GetAllOnnxOpTimeSchemasWithHistory(op).front();
    for (const auto *attribute_name : {"keepdims", "noop_with_empty_axes"}) {
      SCOPED_TRACE(attribute_name);
      auto node = TimeNode(schema);
      auto *attribute = node.add_attribute();
      attribute->set_name(attribute_name);
      attribute->set_type(AttributeProto::INT);
      for (const int64_t value : {int64_t{0}, int64_t{1}}) {
        attribute->set_i(value);
        EXPECT_NO_THROW(schema.Verify(node));
      }
      for (const int64_t value : {int64_t{-1}, int64_t{2}}) {
        attribute->set_i(value);
        EXPECT_THROW(schema.Verify(node), SchemaError);
      }
    }
  }
}

TEST(TimeOpSchema, ResultTargetTracksInputCombinations) {
  for (bool init_doc : {false, true}) {
    for (const char *op : {"Add", "Sub", "Mul", "Div"}) {
      SCOPED_TRACE(op);
      SCOPED_TRACE(init_doc);
      const auto schema = GetAllOnnxOpTimeSchemasWithHistory(op, init_doc).front();
      auto node = TimeNode(schema);
      auto *to = node.add_attribute();
      to->set_name("to");
      to->set_type(AttributeProto::INT);
      const Inputs durations{TimeInput(TensorProto::DURATION), TimeInput(TensorProto::DURATION)};
      const Inputs offset{TimeInput(TensorProto::TIMESTAMP), TimeInput(TensorProto::DURATION)};
      const Inputs scale{TimeInput(TensorProto::DURATION), TimeInput(TensorProto::INT64)};
      const Inputs partial{TimeInput(TensorProto::DURATION), std::nullopt};
      const Inputs unknown{std::nullopt, std::nullopt};
      const bool division = std::string(op) == "Div";
      const bool scale_op = division || std::string(op) == "Mul";
      to->set_i(TensorProto::DURATION);
      if (scale_op) {
        EXPECT_NO_THROW(schema.Verify(node, &scale));
        if (division) {
          EXPECT_THROW(schema.Verify(node, &durations), SchemaError);
        }
      } else {
        EXPECT_NO_THROW(schema.Verify(node, &durations));
        EXPECT_THROW(schema.Verify(node, &offset), SchemaError);
        to->set_i(TensorProto::TIMESTAMP);
        EXPECT_NO_THROW(schema.Verify(node, &offset));
        EXPECT_THROW(schema.Verify(node, &durations), SchemaError);
      }
      for (const int64_t numeric : {int64_t{TensorProto::FLOAT}, int64_t{TensorProto::DOUBLE},
                                    int64_t{TensorProto::INT64}}) {
        to->set_i(numeric);
        if (division) {
          EXPECT_NO_THROW(schema.Verify(node, &durations));
          EXPECT_NO_THROW(schema.Verify(node, &partial));
          EXPECT_NO_THROW(schema.Verify(node, &unknown));
          EXPECT_NO_THROW(schema.Verify(node));
          EXPECT_THROW(schema.Verify(node, &scale), SchemaError);
        } else {
          EXPECT_THROW(schema.Verify(node), SchemaError);
        }
      }
      for (const int64_t invalid :
           {int64_t{TensorProto::FLOAT16}, (int64_t{1} << 32) + TensorProto::DURATION,
            std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()}) {
        to->set_i(invalid);
        EXPECT_THROW(schema.Verify(node), SchemaError);
      }
    }
  }
}

} // namespace Test
