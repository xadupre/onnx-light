// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_op/operator_sets_time.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_op::time {
namespace {

using namespace core::schema;

TypeConstraintParam TemporalType() {
  return {"T",
          {TensorType::kInt64},
          "Timestamp (nanoseconds since the Unix epoch, UTC) or duration (elapsed nanoseconds).",
          {kTimestamp, kDuration}};
}

TypeConstraintParam DurationType() {
  return {"D", {TensorType::kInt64}, "Duration in nanoseconds.", {kDuration}};
}

TypeConstraintParam IntegerType() {
  return {"I", {TensorType::kInt64}, "Plain INT64 tensor.", {""}};
}

LightOpSchema MakeAdd() {
  return LightOpSchema(
             "Add", kDomain, 1,
             "Adds two durations, or shifts a timestamp by a duration in either operand order. "
             "The result is a timestamp if either input is a timestamp, otherwise a duration. "
             "Inputs use multidirectional broadcasting.",
             {{"A", "First operand.", "T"}, {"B", "Second operand.", "T"}}, {{"C", "Sum.", "T"}},
             {TemporalType()})
      .set_input_denotation_signatures(
          {{kTimestamp, kDuration}, {kDuration, kTimestamp}, {kDuration, kDuration}});
}

LightOpSchema MakeSub() {
  return LightOpSchema(
             "Sub", kDomain, 1,
             "Subtracts B from A with multidirectional broadcasting. Timestamp minus duration "
             "is a timestamp; timestamp minus timestamp and duration minus duration are durations.",
             {{"A", "Minuend.", "T"}, {"B", "Subtrahend.", "T"}}, {{"C", "Difference.", "T"}},
             {TemporalType()})
      .set_input_denotation_signatures(
          {{kTimestamp, kTimestamp}, {kTimestamp, kDuration}, {kDuration, kDuration}});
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
      {{"reduced", "Reduced tensor with the input denotation.", data.type_param_str}},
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
      "Adds, removes, or preserves a temporal denotation on a plain INT64 tensor or an INT64 "
      "temporal tensor, without changing its shape or stored nanosecond counts. Does not "
      "convert time units.",
      {{"input", "Tensor to cast.", "T"}},
      {{"output", "Tensor with the requested denotation.", "T"}},
      {{"T",
        {TensorType::kInt64},
        "Plain INT64, timestamp, or duration.",
        {"", kTimestamp, kDuration}}},
      {{"to",
        "Target denotation: `ai.time.timestamp`, `ai.time.duration`, or an empty string "
        "for plain INT64.",
        AttributeType::STRING, true}});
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
