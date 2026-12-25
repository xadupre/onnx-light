// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/compute/constant_info.h"

#include <gtest/gtest.h>

using namespace ONNX_LIGHT_NAMESPACE;

namespace {

using core::compute::ConstantInfo;
using core::compute::InferConstants;

AttributeProto &AddRefAttribute(NodeProto &node, const std::string &name,
                                AttributeProto::AttributeType type) {
  AttributeProto &attr = *node.add_attribute();
  attr.set_name(name);
  attr.set_ref_attr_name("alpha");
  attr.set_type(type);
  return attr;
}

// Fills ``graph`` with ``Constant(value_float=@alpha) -> out``.
void MakeRefConstantGraph(GraphProto &graph, const std::string &out) {
  graph.set_name("body_" + out);
  NodeProto &node = *graph.add_node();
  node.set_op_type("Constant");
  node.add_output(out);
  AddRefAttribute(node, "value_float", AttributeProto::FLOAT);
  graph.add_output()->set_name(out);
}

// Adds a function node ``Neg(input) -> output``, which is foldable whenever its
// input is constant.
void AddNeg(FunctionProto &function, const std::string &input, const std::string &output) {
  NodeProto &neg = *function.add_node();
  neg.set_op_type("Neg");
  neg.add_input(input);
  neg.add_output(output);
}

TEST(ConstantInfo, AttributeReferencePropagatesNonConstant) {
  FunctionProto function;
  function.set_name("Scale");
  function.add_attribute("alpha");
  NodeProto &cst = *function.add_node();
  cst.set_op_type("Constant");
  cst.add_output("alpha");
  AddRefAttribute(cst, "value_float", AttributeProto::FLOAT);
  AddNeg(function, "alpha", "neg");

  const auto [constants, infos] = InferConstants(function);
  ASSERT_EQ(infos.size(), 2u);
  EXPECT_EQ(infos[0], ConstantInfo::kNotConstant);
  EXPECT_EQ(infos[1], ConstantInfo::kNotConstant);
  EXPECT_EQ(constants.count("alpha"), 0u);
  EXPECT_EQ(constants.count("neg"), 0u);
}

TEST(ConstantInfo, AttributeReferenceInGraphAttributeIsNonConstant) {
  FunctionProto function;
  function.set_name("Scale");
  function.add_attribute("alpha");
  NodeProto &cond = *function.add_node();
  cond.set_op_type("Constant");
  cond.add_output("cond");
  AttributeProto &value = *cond.add_attribute();
  value.set_name("value_int");
  value.set_type(AttributeProto::INT);
  value.set_i(1);
  NodeProto &if_node = *function.add_node();
  if_node.set_op_type("If");
  if_node.add_input("cond");
  if_node.add_output("branch");
  for (const char *name : {"then_branch", "else_branch"}) {
    AttributeProto &attr = *if_node.add_attribute();
    attr.set_name(name);
    attr.set_type(AttributeProto::GRAPH);
    MakeRefConstantGraph(*attr.mutable_g(), std::string(name) + "_out");
  }
  AddNeg(function, "branch", "neg");

  const auto [constants, infos] = InferConstants(function);
  ASSERT_EQ(infos.size(), 3u);
  EXPECT_EQ(infos[0], ConstantInfo::kConstant);
  EXPECT_EQ(infos[1], ConstantInfo::kNotConstant);
  EXPECT_EQ(infos[2], ConstantInfo::kNotConstant);
  EXPECT_EQ(constants.count("branch"), 0u);
  EXPECT_EQ(constants.count("neg"), 0u);
}

TEST(ConstantInfo, AttributeReferenceInGraphsAttributeIsNonConstant) {
  FunctionProto function;
  function.set_name("Scale");
  function.add_attribute("alpha");
  // Default domain: custom-domain ops are already never constant. The analysis
  // does not consult schemas, so a GRAPHS attribute on any default op is enough.
  NodeProto &node = *function.add_node();
  node.set_op_type("MultiBody");
  node.add_output("multi");
  AttributeProto &attr = *node.add_attribute();
  attr.set_name("bodies");
  attr.set_type(AttributeProto::GRAPHS);
  MakeRefConstantGraph(*attr.add_graphs(), "first");
  MakeRefConstantGraph(*attr.add_graphs(), "second");
  AddNeg(function, "multi", "neg");

  const auto [constants, infos] = InferConstants(function);
  ASSERT_EQ(infos.size(), 2u);
  EXPECT_EQ(infos[0], ConstantInfo::kNotConstant);
  EXPECT_EQ(infos[1], ConstantInfo::kNotConstant);
  EXPECT_EQ(constants.count("multi"), 0u);
  EXPECT_EQ(constants.count("neg"), 0u);
}

} // namespace
