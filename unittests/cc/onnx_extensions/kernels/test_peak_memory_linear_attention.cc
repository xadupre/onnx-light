// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/compute/compute_context.h"
#include "onnx_core/expressions/expressions.h"
#include "onnx_core/shapes/dispatch_table.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_extensions/kernels/kernels/nn/include_nn_kernels.h"

#include <gtest/gtest.h>

#include <array>
#include <stdexcept>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {
namespace {

using core::symbolic::Device;
using core::symbolic::SymDim;
using core::symbolic::SymShape;

NodeProto LinearAttentionNode(const char *rule = "gated_delta", bool state_output = true) {
  NodeProto node;
  node.set_op_type("LinearAttention");
  for (const auto *name : {"q", "k", "v"})
    node.add_input(name);
  node.add_output("y");
  if (state_output)
    node.add_output("state");
  for (const auto *name : {"q_num_heads", "kv_num_heads"}) {
    auto *attr = node.add_attribute();
    attr->set_name(name);
    attr->set_type(AttributeProto::INT);
    attr->set_i(1);
  }
  auto *attr = node.add_attribute();
  attr->set_name("update_rule");
  attr->set_type(AttributeProto::STRING);
  attr->set_s(rule);
  return node;
}

core::shapes::PeakMemoryEstimate Estimate(const NodeProto &node,
                                          const std::vector<SymShape> &inputs) {
  return onnx_kernels::kernel::ComputePeakMemoryLinearAttention(Device::kCPU, node, inputs);
}

} // namespace

TEST(ComputePeakMemoryLinearAttention, BoundsPromotionsResultsAndOneAuxiliaryBuffer) {
  const std::vector<SymShape> inputs(3, SymShape({1, 1, 1}));
  const auto estimate = Estimate(LinearAttentionNode(), inputs);
  // Three FLOAT32 input promotions; FLOAT32 and half staging for output/state;
  // one FLOAT32 auxiliary element, not a second decay buffer.
  EXPECT_EQ(estimate.worst_case.AsInt(), 28);
  EXPECT_FALSE(estimate.average_case);
  EXPECT_EQ(Estimate(LinearAttentionNode("linear"), inputs).worst_case.AsInt(), 24);
  EXPECT_EQ(Estimate(LinearAttentionNode("gated"), inputs).worst_case.AsInt(), 24);
  EXPECT_EQ(Estimate(LinearAttentionNode("delta", false), inputs).worst_case.AsInt(), 32);
}

TEST(ComputePeakMemoryLinearAttention, ReferencedHeadsProduceAnEvaluableBound) {
  auto node = LinearAttentionNode("linear");
  node.mutable_attribute(0)->set_ref_attr_name("q");
  node.mutable_attribute(0)->clear_i();
  node.mutable_attribute(1)->set_ref_attr_name("k/v");
  node.mutable_attribute(1)->clear_i();
  const std::vector<SymShape> inputs = {
      {SymDim("q"), 1, 8}, {SymDim("q"), 1, 4}, {SymDim("q"), 1, 8}};
  const auto estimate = Estimate(node, inputs);
  ASSERT_TRUE(estimate.worst_case.IsExpr());
  const auto &expr = estimate.worst_case.AsExpr();
  EXPECT_EQ(core::expressions::evaluate_expression(
                expr, {{"q", 1}, {"peak_memory_attr_71", 2}, {"peak_memory_attr_6b2f76", 1}}),
            368);
  EXPECT_EQ(core::expressions::evaluate_expression(
                expr, {{"q", 1}, {"peak_memory_attr_71", 4}, {"peak_memory_attr_6b2f76", 2}}),
            272);
  auto colliding_inputs = inputs;
  for (auto &shape : colliding_inputs)
    shape[0] = SymDim("peak_memory_attr_71");
  EXPECT_EQ(Estimate(node, colliding_inputs),
            core::shapes::UnknownPeakMemory("", "LinearAttention"));
}

TEST(ComputePeakMemoryLinearAttention, ReferencedHeadsDoNotAliasUnrelatedLiveDimensions) {
  onnx_kernels::RegisterPeakMemoryFunctions();
  for (const bool track_dimensions : {false, true}) {
    SCOPED_TRACE(track_dimensions);
    core::compute::ComputeContext ctx;
    if (track_dimensions)
      ctx.Shapes().EnableDimensionNameTracking();
    GraphProto graph;
    const auto set_shape = [&](const char *name, const SymShape &shape) {
      ctx.Shapes().Set(
          name, core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat, shape));
    };
    for (const auto *name : {"q", "k", "v", "live"})
      graph.add_input()->set_name(name);
    set_shape("q", {1, 1, 8});
    set_shape("k", {1, 1, 4});
    set_shape("v", {1, 1, 4});
    set_shape("live", {SymDim("2*peak_memory_attr_71")});
    set_shape("y", {1, 1, 8});
    graph.add_output()->set_name("y");
    graph.add_output()->set_name("live");

    auto node = LinearAttentionNode("linear", false);
    node.mutable_attribute(0)->set_ref_attr_name("q");
    node.mutable_attribute(0)->clear_i();
    *graph.add_node() = std::move(node);
    ctx.ComputeInPlaceReuseGraph(graph, ctx.Shapes());
    ctx.ComputePeakMemory(graph, Device::kCPU);
    const auto &scratch = ctx.NodePeakMemory(0).worst_case;
    ASSERT_TRUE(scratch.IsExpr());
    EXPECT_EQ(
        core::expressions::evaluate_expression(scratch.AsExpr(), {{"peak_memory_attr_71_1", 2}}),
        272);
    const auto &during = std::get<core::expressions::DimType>(
        ctx.NodeMemory(0).at(core::compute::kNodeMemoryDuringBytesKey));
    ASSERT_TRUE(std::holds_alternative<std::string>(during));
    EXPECT_EQ(core::expressions::evaluate_expression(
                  std::get<std::string>(during),
                  {{"peak_memory_attr_71", 5}, {"peak_memory_attr_71_1", 2}}),
              408);
  }
}

TEST(ComputePeakMemoryLinearAttention, ReferencedUpdateRuleUsesWorstCaseButScaleIsIrrelevant) {
  auto node = LinearAttentionNode("linear");
  const std::vector<SymShape> inputs(3, SymShape({1, 1, 1}));
  const auto linear = Estimate(node, inputs);
  auto *scale = node.add_attribute();
  scale->set_name("scale");
  scale->set_type(AttributeProto::FLOAT);
  scale->set_ref_attr_name("attention_scale");
  EXPECT_EQ(Estimate(node, inputs), linear);

  auto *rule = node.mutable_attribute(2);
  rule->set_ref_attr_name("rule");
  rule->clear_s();
  EXPECT_EQ(Estimate(node, inputs).worst_case.AsInt(), 28);
  node.mutable_attribute(0)->set_ref_attr_name("heads");
  node.mutable_attribute(0)->clear_i();
  node.mutable_attribute(1)->set_i(0);
  EXPECT_THROW(Estimate(node, inputs), std::invalid_argument);
}

TEST(ComputePeakMemoryLinearAttention, OmittedStateIncludesItsTemporaryFinalCopy) {
  auto node = LinearAttentionNode("delta");
  node.add_input("past_state");
  const std::vector<SymShape> inputs = {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1, 1}};
  EXPECT_EQ(Estimate(node, inputs).worst_case.AsInt(), 32);
  *node.mutable_output(1) = "";
  EXPECT_EQ(Estimate(node, inputs).worst_case.AsInt(), 36);
}

TEST(ComputePeakMemoryLinearAttention, UsesHeadAttributesWithoutSquaringKvHeads) {
  auto node = LinearAttentionNode("delta", false);
  node.mutable_attribute(0)->set_i(4);
  node.mutable_attribute(1)->set_i(2);
  const std::vector<SymShape> inputs = {{1, 1, 4}, {1, 1, 2}, {1, 1, 2}};
  // Eight promoted input elements, output of four, state of two, plus scratch of two.
  EXPECT_EQ(Estimate(node, inputs).worst_case.AsInt(), 84);
}

TEST(ComputePeakMemoryLinearAttention, SymbolicDimensionsAndOptionalPromotions) {
  auto node = LinearAttentionNode("delta", false);
  node.add_input("");
  node.add_input("");
  node.add_input("beta");
  const std::vector<SymShape> inputs = {{SymDim("B"), SymDim(2), SymDim(1)},
                                        {SymDim("B"), SymDim(2), SymDim(1)},
                                        {SymDim("B"), SymDim(2), SymDim(1)},
                                        {},
                                        {},
                                        {SymDim("B"), SymDim(2), SymDim(1)}};
  const auto estimate = Estimate(node, inputs);
  ASSERT_TRUE(estimate.worst_case.IsExpr());
  EXPECT_EQ(core::expressions::evaluate_expression(estimate.worst_case.AsExpr(), {{"B", 3}}), 174);
  EXPECT_FALSE(estimate.average_case);
}

TEST(ComputePeakMemoryLinearAttention, RejectsNegativeDimensionsAndOverflow) {
  for (size_t slot = 0; slot < 3; ++slot) {
    for (size_t axis = 0; axis < 3; ++axis) {
      std::vector<SymShape> inputs(3, SymShape({int64_t{0}, 1, 1}));
      inputs[slot][axis] = SymDim(-1);
      EXPECT_THROW(Estimate(LinearAttentionNode(), inputs), std::invalid_argument);
    }
  }
  const int64_t large = int64_t{1} << 31;
  EXPECT_THROW(Estimate(LinearAttentionNode(), std::vector<SymShape>(3, SymShape({1, 1, large}))),
               std::invalid_argument);
  EXPECT_EQ(Estimate(LinearAttentionNode(),
                     std::vector<SymShape>(3, SymShape({int64_t{0}, large, large}))),
            core::shapes::PeakMemoryEstimate::Exact(SymDim(int64_t{0})));
}

TEST(ComputePeakMemoryLinearAttention, MissingShapesAndInvalidAttributes) {
  EXPECT_EQ(Estimate(LinearAttentionNode(), {{1, 1, 1}}),
            core::shapes::UnknownPeakMemory("", "LinearAttention"));
  std::vector<SymShape> inputs(3, SymShape({1, 1, 1}));
  inputs[2][2] = SymDim("?");
  EXPECT_EQ(Estimate(LinearAttentionNode(), inputs),
            core::shapes::UnknownPeakMemory("", "LinearAttention"));
  inputs[2][2] = SymDim(1);
  auto node = LinearAttentionNode();
  node.mutable_attribute(1)->set_i(0);
  EXPECT_THROW(Estimate(node, inputs), std::invalid_argument);
  node = LinearAttentionNode("invalid");
  EXPECT_THROW(Estimate(node, inputs), std::invalid_argument);
}

TEST(ComputePeakMemoryLinearAttention, RegistrationPassesNodeMetadata) {
  onnx_kernels::RegisterPeakMemoryFunctions();
  const auto node = LinearAttentionNode("linear", false);
  const std::vector<SymShape> inputs(3, SymShape({1, 1, 1}));
  EXPECT_EQ(core::shapes::ComputePeakMemory(Device::kCPU, node, inputs).worst_case.AsInt(), 28);
  const auto shapes_only =
      onnx_kernels::kernel::ComputePeakMemoryLinearAttention(Device::kCPU, inputs);
  EXPECT_GE(shapes_only.worst_case.AsInt(), Estimate(node, inputs).worst_case.AsInt());
  EXPECT_FALSE(shapes_only.average_case);
}

TEST(ComputePeakMemoryLinearAttention, MissingHeadsNeedAProvenPositiveQueryWidth) {
  onnx_kernels::RegisterPeakMemoryFunctions();
  for (const auto &width : {SymDim(int64_t{0}), SymDim("query_hidden")}) {
    const std::vector<SymShape> inputs = {{1, 1, width}, {1, 1, width}, {1, 1, 1}};
    const auto unknown = core::shapes::UnknownPeakMemory("", "LinearAttention");
    EXPECT_EQ(onnx_kernels::kernel::ComputePeakMemoryLinearAttention(Device::kCPU, inputs),
              unknown);
    NodeProto node;
    node.set_op_type("LinearAttention");
    EXPECT_EQ(Estimate(node, inputs), unknown);
    EXPECT_EQ(core::shapes::ComputePeakMemory(Device::kCPU, node, inputs), unknown);
    auto *attr = node.add_attribute();
    attr->set_name("kv_num_heads");
    attr->set_type(AttributeProto::INT);
    attr->set_i(1);
    EXPECT_EQ(Estimate(node, inputs), unknown);
  }
  const std::vector<SymShape> positive = {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}};
  EXPECT_TRUE(onnx_kernels::kernel::ComputePeakMemoryLinearAttention(Device::kCPU, positive)
                  .worst_case.IsInt());
}

TEST(ComputePeakMemoryLinearAttention, ExplicitQueryHeadsBoundZeroWidthWithMissingKvHeads) {
  const std::vector<SymShape> inputs = {{1, 1, int64_t{0}}, {1, 1, int64_t{0}}, {1, 1, 1}};
  auto node = LinearAttentionNode("linear");
  node.mutable_attribute(0)->set_i(100);
  const auto explicit_heads = Estimate(node, inputs);
  node.clr_attribute();
  auto *attr = node.add_attribute();
  attr->set_name("q_num_heads");
  attr->set_type(AttributeProto::INT);
  attr->set_i(100);
  attr = node.add_attribute();
  attr->set_name("update_rule");
  attr->set_type(AttributeProto::STRING);
  attr->set_s("linear");
  const auto missing_kv_heads = Estimate(node, inputs);
  EXPECT_GE(missing_kv_heads.worst_case.AsInt(), explicit_heads.worst_case.AsInt());
  EXPECT_GE(missing_kv_heads.worst_case.AsInt(), 100 * 4);
}

TEST(ComputePeakMemoryLinearAttention, NamedOptionalInputsRequireNonemptyShapes) {
  onnx_kernels::RegisterPeakMemoryFunctions();
  const std::array<const char *, 3> names = {"past_state", "decay", "beta"};
  for (int slot = 3; slot < 6; ++slot) {
    SCOPED_TRACE(slot);
    auto node = LinearAttentionNode();
    while (node.input_size() <= slot)
      node.add_input("");
    *node.mutable_input(slot) = names[slot - 3];
    std::vector<SymShape> inputs(3, SymShape({1, 1, 1}));
    const auto unknown = core::shapes::UnknownPeakMemory("", "LinearAttention");
    EXPECT_EQ(Estimate(node, inputs), unknown);
    EXPECT_EQ(core::shapes::ComputePeakMemory(Device::kCPU, node, inputs), unknown);
    inputs.resize(slot + 1);
    EXPECT_EQ(Estimate(node, inputs), unknown);
    EXPECT_EQ(core::shapes::ComputePeakMemory(Device::kCPU, node, inputs), unknown);
    *node.mutable_input(slot) = "";
    EXPECT_EQ(Estimate(node, inputs).worst_case.AsInt(), 28);
  }
}

} // namespace Test
