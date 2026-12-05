// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_op/operator_sets_time.h"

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

LightOpSchema MakeAdd() {
  return LightOpSchema(
             "Add", kDomain, 1,
             "Adds two durations, or shifts a timestamp by a duration in either operand order. "
             "The result is a timestamp if either input is a timestamp, otherwise a duration. "
             "Inputs use multidirectional broadcasting.",
             {{"A", "First operand.", "TA"}, {"B", "Second operand.", "TB"}}, {{"C", "Sum.", "TC"}},
             {TemporalType("TA"), TemporalType("TB"), TemporalType("TC")})
      .set_input_type_signatures({{TensorType::kTimestamp, TensorType::kDuration},
                                  {TensorType::kDuration, TensorType::kTimestamp},
                                  {TensorType::kDuration, TensorType::kDuration}});
}

LightOpSchema MakeSub() {
  return LightOpSchema(
             "Sub", kDomain, 1,
             "Subtracts B from A with multidirectional broadcasting. Timestamp minus duration "
             "is a timestamp; timestamp minus timestamp and duration minus duration are durations.",
             {{"A", "Minuend.", "TA"}, {"B", "Subtrahend.", "TB"}}, {{"C", "Difference.", "TC"}},
             {TemporalType("TA"), TemporalType("TB"), TemporalType("TC")})
      .set_input_type_signatures({{TensorType::kTimestamp, TensorType::kTimestamp},
                                  {TensorType::kTimestamp, TensorType::kDuration},
                                  {TensorType::kDuration, TensorType::kDuration}});
}

LightOpSchema MakeScale(const std::string &name, const char *doc) {
  return LightOpSchema(name, kDomain, 1, doc,
                       {{"A", "Duration.", "D"}, {"B", "Integer scale factor.", "I"}},
                       {{"C", "Scaled duration.", "D"}}, {DurationType(), IntegerType()});
}

LightOpSchema MakeReduction(const std::string &name, const char *doc, bool duration_only) {
  const auto data = duration_only ? DurationType() : TemporalType();
  return LightOpSchema(
      name, kDomain, 1, doc,
      {{"data", "Input tensor.", data.type_param_str}, {"axes", "Optional 1-D axes tensor.", "I"}},
      {{"reduced", "Reduced tensor with the input type.", data.type_param_str}},
      {data, IntegerType()},
      {{"keepdims", "Keep reduced dimensions with length one when set to 1.", AttributeType::INT,
        false, int64_t{1}},
       {"noop_with_empty_axes",
        "When axes is absent or empty, 1 keeps the input and 0 reduces "
        "over all axes.",
        AttributeType::INT, false, int64_t{0}}});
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
      {"Mul",
       [] {
         return std::vector{MakeScale(
             "Mul", "Multiplies a duration by an integer with multidirectional broadcasting.")};
       }},
      {"Div",
       [] {
         return std::vector{
             MakeScale("Div", "Divides a duration by a nonzero integer with multidirectional "
                              "broadcasting, truncating toward zero to whole nanoseconds.")};
       }},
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
