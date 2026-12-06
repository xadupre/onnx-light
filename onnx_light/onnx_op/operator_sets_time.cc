// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_op/operator_sets_time.h"
#include "onnx_core/light_op_schema/time_type_rules.h"
#include "onnx_proto/onnx_helper.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_op::time {
namespace {

using namespace core::schema;

TypeConstraintParam TemporalType(const std::string &name = "T") {
  return {name,
          {TensorType::kTimestamp, TensorType::kDuration},
          "Timestamp (nanoseconds since the Unix epoch, UTC) or duration (elapsed nanoseconds)."};
}

TypeConstraintParam DurationType() {
  return {"D", {TensorType::kDuration}, "Duration in nanoseconds."};
}

TypeConstraintParam IntegerType() { return {"I", {TensorType::kInt64}, "Plain INT64 tensor."}; }

AttributeParam ResultTypeAttribute(bool ratio = false) {
  return {"to",
          "Optional result TensorProto.DataType. Defaults to the natural temporal type, "
          "or FLOAT for duration ratios. Temporal results must retain their natural type; "
          "ratios accept FLOAT, DOUBLE, or INT64 (truncating toward zero).",
          AttributeType::INT,
          false,
          {},
          ratio ? std::vector<int64_t>{TensorProto::DURATION, TensorProto::FLOAT,
                                       TensorProto::DOUBLE, TensorProto::INT64}
                : std::vector<int64_t>{TensorProto::TIMESTAMP, TensorProto::DURATION}};
}

template <core::schema::time::BinaryOp op> LightOpSchema WithSignatures(LightOpSchema schema) {
  std::vector<std::vector<TensorType>> signatures;
  for (const auto &signature : core::schema::time::kBinarySignatures) {
    if (signature.op == op) {
      signatures.push_back(
          {core::symbolic::DataTypeToTensorType(static_cast<TensorProto::DataType>(signature.left)),
           core::symbolic::DataTypeToTensorType(
               static_cast<TensorProto::DataType>(signature.right))});
    }
  }
  schema.set_input_type_signatures(std::move(signatures));
  schema.set_input_type_validator(
      [](const NodeProto &node, const std::vector<std::optional<TensorType>> &types) {
        const auto *to = FindAttribute(node, "to");
        if (to == nullptr)
          return;
        for (const auto &signature : core::schema::time::kBinarySignatures) {
          if (signature.op != op)
            continue;
          if (!types.empty() && types[0] &&
              core::symbolic::TensorTypeToDataType(*types[0]) != signature.left)
            continue;
          if (types.size() > 1 && types[1] &&
              core::symbolic::TensorTypeToDataType(*types[1]) != signature.right)
            continue;
          if (core::schema::time::IsValidTarget(signature.result, to->i()))
            return;
        }
        throw SchemaError("ai.time: result type is incompatible with the input types.");
      });
  return schema;
}

LightOpSchema MakeAdd() {
  return WithSignatures<core::schema::time::BinaryOp::Add>(LightOpSchema(
      "Add", kDomain, 1,
      "Adds two durations, or shifts a timestamp by a duration in either operand order. "
      "The result is a timestamp if either input is a timestamp, otherwise a duration. "
      "Inputs use multidirectional broadcasting.",
      {{"A", "First operand.", "TA"}, {"B", "Second operand.", "TB"}}, {{"C", "Sum.", "TC"}},
      {TemporalType("TA"), TemporalType("TB"), TemporalType("TC")}, {ResultTypeAttribute()}));
}

LightOpSchema MakeSub() {
  return WithSignatures<core::schema::time::BinaryOp::Sub>(LightOpSchema(
      "Sub", kDomain, 1,
      "Subtracts B from A with multidirectional broadcasting. Timestamp minus duration "
      "is a timestamp; timestamp minus timestamp and duration minus duration are durations.",
      {{"A", "Minuend.", "TA"}, {"B", "Subtrahend.", "TB"}}, {{"C", "Difference.", "TC"}},
      {TemporalType("TA"), TemporalType("TB"), TemporalType("TC")}, {ResultTypeAttribute()}));
}

LightOpSchema MakeMul() {
  return WithSignatures<core::schema::time::BinaryOp::Mul>(LightOpSchema(
      "Mul", kDomain, 1,
      "Multiplies a duration by an INT64, FLOAT, or DOUBLE scale factor in either "
      "operand order with multidirectional broadcasting. Floating-point results "
      "are truncated toward zero to whole nanoseconds.",
      {{"A", "First operand.", "TA"}, {"B", "Second operand.", "TB"}},
      {{"C", "Scaled duration.", "D"}},
      {{"TA",
        {TensorType::kDuration, TensorType::kInt64, TensorType::kFloat, TensorType::kDouble},
        "Duration or numeric scale factor."},
       {"TB",
        {TensorType::kDuration, TensorType::kInt64, TensorType::kFloat, TensorType::kDouble},
        "Duration or numeric scale factor."},
       DurationType()},
      {{"to",
        "Optional result type; must be DURATION.",
        AttributeType::INT,
        false,
        {},
        {TensorProto::DURATION}}}));
}

LightOpSchema MakeDiv() {
  return WithSignatures<core::schema::time::BinaryOp::Div>(LightOpSchema(
      "Div", kDomain, 1,
      "Divides a duration by an INT64, FLOAT, or DOUBLE scale factor (duration, truncating "
      "toward zero) or another duration (dimensionless ratio, FLOAT by default). Uses "
      "multidirectional broadcasting. A zero divisor is invalid for every output type.",
      {{"A", "Duration dividend.", "D"}, {"B", "Scale factor or duration divisor.", "TB"}},
      {{"C", "Scaled duration or dimensionless ratio.", "TC"}},
      {DurationType(),
       {"TB",
        {TensorType::kDuration, TensorType::kInt64, TensorType::kFloat, TensorType::kDouble},
        "Duration or numeric scale factor."},
       {"TC",
        {TensorType::kDuration, TensorType::kFloat, TensorType::kDouble, TensorType::kInt64},
        "Duration or dimensionless ratio."}},
      {ResultTypeAttribute(true)}));
}

LightOpSchema MakeReduction(const std::string &name, const char *doc, bool duration_only) {
  const auto data = duration_only ? DurationType() : TemporalType();
  return LightOpSchema(
      name, kDomain, 1, doc,
      {{"data", "Input tensor.", data.type_param_str}, {"axes", "Optional 1-D axes tensor.", "I"}},
      {{"reduced", "Reduced tensor with the input type.", data.type_param_str}},
      {data, IntegerType()},
      {{"keepdims",
        "Keep reduced dimensions with length one when set to 1.",
        AttributeType::INT,
        false,
        int64_t{1},
        {0, 1}},
       {"noop_with_empty_axes",
        "When axes is absent or empty, 1 keeps the input and 0 reduces "
        "over all axes.",
        AttributeType::INT,
        false,
        int64_t{0},
        {0, 1}}});
}

LightOpSchema MakeCast() {
  return LightOpSchema(
      "Cast", kDomain, 1,
      "Reinterprets INT64, TIMESTAMP, or DURATION nanosecond counts without changing values "
      "or units.",
      {{"input", "Tensor to cast.", "TIn"}},
      {{"output", "Tensor with the requested type.", "TOut"}},
      {{"TIn",
        {TensorType::kInt64, TensorType::kTimestamp, TensorType::kDuration},
        "INT64, TIMESTAMP, or DURATION."},
       {"TOut",
        {TensorType::kInt64, TensorType::kTimestamp, TensorType::kDuration},
        "INT64, TIMESTAMP, or DURATION."}},
      {{"to",
        "Target TensorProto.DataType.",
        AttributeType::INT,
        true,
        {},
        {TensorProto::INT64, TensorProto::TIMESTAMP, TensorProto::DURATION}}});
}

} // namespace

std::vector<LightOpSchema> GetAllOnnxOpTimeSchemasWithHistory(const std::string &op_type,
                                                              bool init_doc) {
  static const std::map<std::string, core::schema::SchemaBuilder> builders{
      {"Add", [] { return std::vector{MakeAdd()}; }},
      {"Sub", [] { return std::vector{MakeSub()}; }},
      {"Mul", [] { return std::vector{MakeMul()}; }},
      {"Div", [] { return std::vector{MakeDiv()}; }},
      {"Cast", [] { return std::vector{MakeCast()}; }},
      {"ReduceMax",
       [] {
         return std::vector{MakeReduction(
             "ReduceMax", "Computes the latest timestamp or longest duration.", false)};
       }},
      {"ReduceMin",
       [] {
         return std::vector{MakeReduction(
             "ReduceMin", "Computes the earliest timestamp or shortest duration.", false)};
       }},
      {"ReduceSum",
       [] {
         return std::vector{
             MakeReduction("ReduceSum", "Sums durations along the specified axes.", true)};
       }},
      {"ReduceMean",
       [] {
         return std::vector{
             MakeReduction("ReduceMean",
                           "Averages timestamps or durations along the specified axes, "
                           "truncating toward zero to whole nanoseconds.",
                           false)};
       }},
  };
  return CollectSchemasFromBuilders(builders, op_type, init_doc);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_op::time
