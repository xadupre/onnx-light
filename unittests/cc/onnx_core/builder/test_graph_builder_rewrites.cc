// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_graph_builder_helpers.h"

#include "onnx_core/compute/value_tags.h"
#include "onnx_helper.h"

#include <gtest/gtest.h>
#include <string>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {

using graph_builder_test::MakeShape;
using graph_builder_test::ProfileBuilderMemory;
using graph_builder_test::SchemaLookup;

TEST(GraphBuilder, RemoveUnusedNodesDropsDeadEnds) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("y", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  const std::vector<std::string> used = builder.MakeNode("Add", {"x", "y"});
  // Two chained nodes that no graph output depends on: both are dead ends.
  const std::vector<std::string> dead = builder.MakeNode("Mul", {"x", "y"});
  builder.MakeNode("Neg", {dead[0]});
  builder.MakeOutput(used[0]);

  EXPECT_EQ(builder.Nodes().size(), 3u);
  EXPECT_EQ(builder.RemoveUnusedNodes(), 2u);
  ASSERT_EQ(builder.Nodes().size(), 1u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Add");
  // A second pass has nothing left to remove.
  EXPECT_EQ(builder.RemoveUnusedNodes(), 0u);
}

TEST(GraphBuilder, RemoveUnusedNodesKeepsSharedProducer) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  // A shared producer feeding one used and one unused consumer must be kept.
  const std::vector<std::string> shared = builder.MakeNode("Neg", {"x"});
  const std::vector<std::string> used = builder.MakeNode("Abs", {shared[0]});
  builder.MakeNode("Abs", {shared[0]}); // dead-end consumer of the shared value
  builder.MakeOutput(used[0]);

  EXPECT_EQ(builder.RemoveUnusedNodes(), 1u);
  ASSERT_EQ(builder.Nodes().size(), 2u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Neg");
  EXPECT_EQ(builder.Nodes()[1].op_type().value(), "Abs");
}

TEST(GraphBuilder, RewritingPreservesTagsWhenConsumerIsRemoved) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInitializer(MakeInitializer<int64_t>("dims", {2}, {3, 2}));
  builder.MakeNode("Reshape", {"X", "dims"}, {"unused"});
  builder.MakeNode("Neg", {"dims"}, {"neg_dims"});
  builder.MakeOutput("dims");
  builder.MakeOutput("neg_dims");

  EXPECT_EQ(builder.Compute().ValueTags().at("dims"), "shape");
  EXPECT_EQ(builder.Compute().ValueTags().at("neg_dims"), "shape");
  EXPECT_EQ(builder.Compute().NodeTag(1), "shape");

  RewritingProto plan;
  plan.add_rewrites()->add_matched_nodes(0);
  const auto rewritten = builder.ApplyRewritings(builder.CaptureRewritings(plan));
  ASSERT_EQ(rewritten.Nodes().size(), 1u);
  EXPECT_EQ(rewritten.Nodes()[0].op_type().value(), "Neg");
  ASSERT_EQ(rewritten.Initializers().size(), 1u);
  EXPECT_EQ(rewritten.Initializers()[0].name().value(), "dims");
  EXPECT_EQ(rewritten.Compute().ValueTags().at("dims"), "shape");
  EXPECT_EQ(rewritten.Compute().ValueTags().at("neg_dims"), "shape");
  EXPECT_EQ(rewritten.Compute().NodeTag(0), "shape");

  // Fresh inference on the untagged reduced graph is not the rewrite's tag contract.
  const auto fresh_tags = core::compute::InferValueAndNodeTags(rewritten.BuildGraph());
  EXPECT_EQ(fresh_tags.first.at("dims"), "weight");
  EXPECT_EQ(fresh_tags.first.at("neg_dims"), "weight");
}

TEST(GraphBuilder, RemoveUnusedNodesRecursesIntoSubgraphs) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  // A nested subgraph with one live and one dead-end node.
  core::builder::GraphBuilder &body = builder.MakeSubgraph("body");
  body.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> body_used = body.MakeNode("Neg", {"a"});
  body.MakeNode("Abs", {"a"}); // dead end inside the subgraph
  body.MakeOutput(body_used[0]);

  const std::vector<std::string> used = builder.MakeNode("Identity", {"x"});
  builder.MakeOutput(used[0]);

  // The removal descends into the subgraph and prunes its dead-end node.
  EXPECT_EQ(builder.RemoveUnusedNodes(), 1u);
  EXPECT_EQ(builder.Nodes().size(), 1u);
  ASSERT_EQ(builder.Subgraph("body").Nodes().size(), 1u);
  EXPECT_EQ(builder.Subgraph("body").Nodes()[0].op_type().value(), "Neg");
}

TEST(GraphBuilder, RemoveDuplicateInitializersCollapsesEqual) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 2}));

  // Two initializers with byte-for-byte identical content.
  builder.MakeInitializer(MakeInitializer<float>("w1", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}));
  builder.MakeInitializer(MakeInitializer<float>("w2", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}));

  const std::vector<std::string> a = builder.MakeNode("Add", {"x", "w1"});
  const std::vector<std::string> b = builder.MakeNode("Add", {"x", "w2"});
  builder.MakeOutput(a[0]);
  builder.MakeOutput(b[0]);

  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 1u);
  ASSERT_EQ(builder.Initializers().size(), 1u);
  EXPECT_EQ(builder.Initializers()[0].name().value(), "w1");
  // The reference to the dropped duplicate is rewritten to the surviving name.
  EXPECT_EQ(builder.Nodes()[1].input(1), "w1");
  // A second pass has nothing left to collapse.
  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 0u);
  const GraphProto graph = builder.ToGraph();
  EXPECT_EQ(builder.ToGraph().SerializeAsString(), graph.SerializeAsString());
  core::compute::ComputeContext expected;
  const auto tags = expected.ComputeValueAndNodeTags(graph);
  expected.ComputeInPlaceReuseGraph(graph, builder.Shapes(), false, tags.first);
  expected.ComputePeakMemory(graph, builder.device());
  EXPECT_EQ(builder.Compute().Reuse(), expected.Reuse());
  EXPECT_EQ(ProfileBuilderMemory(builder, graph).Memory(), expected.Memory());
  EXPECT_EQ(builder.Compute().PeakMemory(), expected.PeakMemory());
}

TEST(GraphBuilder, RemoveDuplicateInitializersKeepsDistinctContent) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 2}));

  // Same shape and type but different data: not duplicates.
  builder.MakeInitializer(MakeInitializer<float>("w1", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}));
  builder.MakeInitializer(MakeInitializer<float>("w2", {2, 2}, {5.0f, 6.0f, 7.0f, 8.0f}));

  const std::vector<std::string> a = builder.MakeNode("Add", {"x", "w1"});
  const std::vector<std::string> b = builder.MakeNode("Add", {"x", "w2"});
  builder.MakeOutput(a[0]);
  builder.MakeOutput(b[0]);

  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 0u);
  EXPECT_EQ(builder.Initializers().size(), 2u);
}

TEST(GraphBuilder, RemoveDuplicateInitializersUsesUnloadedExternalIdentity) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  constexpr std::size_t count = 256;
  for (std::size_t i = 0; i < count; ++i) {
    builder.MakeExternalInitializer("w" + std::to_string(i), core::symbolic::TensorType::kFloat,
                                    {4}, "missing-weights.bin", i * 16, 16);
  }
  builder.MakeExternalInitializer("duplicate", core::symbolic::TensorType::kFloat, {4},
                                  "missing-weights.bin", 16, 16);
  builder.MakeExternalInitializer("other_file", core::symbolic::TensorType::kFloat, {4},
                                  "other-missing-weights.bin", 16, 16);
  const auto output = builder.MakeNode("Add", {"duplicate", "other_file"});
  builder.MakeOutput(output[0]);

  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 1u);
  ASSERT_EQ(builder.Initializers().size(), count + 1);
  EXPECT_EQ(builder.Nodes()[0].input(0), "w1");
  EXPECT_EQ(builder.Nodes()[0].input(1), "other_file");
  for (const auto &initializer : builder.Initializers()) {
    EXPECT_FALSE(initializer.has_raw_data());
    EXPECT_EQ(initializer.external_data().size(), 3u);
  }
  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 0u);
}

TEST(GraphBuilder, RemoveDuplicateInitializersKeepsUnavailablePayloads) {
  for (int64_t width : {0, 2}) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    for (const auto *name : {"w1", "w2"}) {
      TensorProto tensor;
      tensor.set_name(name);
      tensor.set_data_type(TensorProto::FLOAT);
      tensor.add_dims(2);
      tensor.add_dims(width);
      builder.MakeInitializer(tensor);
    }
    EXPECT_EQ(builder.RemoveDuplicateInitializers(), width == 0 ? 1u : 0u);
    EXPECT_EQ(builder.Initializers().size(), width == 0 ? 1u : 2u);
  }
}

TEST(GraphBuilder, RemoveDuplicateInitializersRecursesIntoSubgraphs) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 2}));

  core::builder::GraphBuilder &body = builder.MakeSubgraph("body");
  body.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 2}));
  body.MakeInitializer(MakeInitializer<float>("c1", {2, 2}, {1.0f, 1.0f, 1.0f, 1.0f}));
  body.MakeInitializer(MakeInitializer<float>("c2", {2, 2}, {1.0f, 1.0f, 1.0f, 1.0f}));
  const std::vector<std::string> s = body.MakeNode("Add", {"a", "c2"});
  body.MakeOutput(s[0]);

  // The dedup descends into the subgraph and collapses its duplicate.
  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 1u);
  ASSERT_EQ(builder.Subgraph("body").Initializers().size(), 1u);
  EXPECT_EQ(builder.Subgraph("body").Initializers()[0].name().value(), "c1");
  EXPECT_EQ(builder.Subgraph("body").Nodes()[0].input(1), "c1");
}

TEST(GraphBuilder, RemoveDuplicateInitializersCollapsesAcrossScopes) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 2}));

  // An initializer in the enclosing graph.
  builder.MakeInitializer(MakeInitializer<float>("w", {2, 2}, {1.0f, 1.0f, 1.0f, 1.0f}));
  const std::vector<std::string> a = builder.MakeNode("Add", {"x", "w"});
  builder.MakeOutput(a[0]);

  // The subgraph declares its own initializer with the same content. Because a
  // subgraph body sees the enclosing scope, the duplicate is collapsed onto the
  // enclosing initializer and its reference is rewritten to "w".
  core::builder::GraphBuilder &body = builder.MakeSubgraph("body");
  body.MakeInput("b", core::symbolic::TensorType::kFloat, MakeShape({2, 2}));
  body.MakeInitializer(MakeInitializer<float>("c", {2, 2}, {1.0f, 1.0f, 1.0f, 1.0f}));
  const std::vector<std::string> s = body.MakeNode("Add", {"b", "c"});
  body.MakeOutput(s[0]);

  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 1u);
  ASSERT_EQ(builder.Initializers().size(), 1u);
  EXPECT_EQ(builder.Initializers()[0].name().value(), "w");
  EXPECT_EQ(builder.Subgraph("body").Initializers().size(), 0u);
  EXPECT_EQ(builder.Subgraph("body").Nodes()[0].input(1), "w");
}

TEST(GraphBuilder, RemoveIdentityNodesRewiresConsumers) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  // Identity forwards x; a downstream node consumes the forwarded value.
  const std::vector<std::string> ident = builder.MakeNode("Identity", {"x"});
  const std::vector<std::string> used = builder.MakeNode("Neg", {ident[0]});
  builder.MakeOutput(used[0]);

  EXPECT_EQ(builder.RemoveIdentityNodes(), 1u);
  ASSERT_EQ(builder.Nodes().size(), 1u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Neg");
  // The consumer now reads directly from the identity's input.
  EXPECT_EQ(builder.Nodes()[0].input(0), "x");
  // A second pass has nothing left to remove.
  EXPECT_EQ(builder.RemoveIdentityNodes(), 0u);
}

TEST(GraphBuilder, RemoveIdentityNodesCollapsesChains) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  // A chain of two identities feeding a live consumer must collapse onto x.
  const std::vector<std::string> i1 = builder.MakeNode("Identity", {"x"});
  const std::vector<std::string> i2 = builder.MakeNode("Identity", {i1[0]});
  const std::vector<std::string> used = builder.MakeNode("Neg", {i2[0]});
  builder.MakeOutput(used[0]);

  EXPECT_EQ(builder.RemoveIdentityNodes(), 2u);
  ASSERT_EQ(builder.Nodes().size(), 1u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Neg");
  EXPECT_EQ(builder.Nodes()[0].input(0), "x");
}

TEST(GraphBuilder, RemoveIdentityNodesKeepsGraphOutputIdentity) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  // The identity output is a declared graph output, so the node is kept.
  const std::vector<std::string> ident = builder.MakeNode("Identity", {"x"});
  builder.MakeOutput(ident[0]);

  EXPECT_EQ(builder.RemoveIdentityNodes(), 0u);
  ASSERT_EQ(builder.Nodes().size(), 1u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Identity");
}

TEST(GraphBuilder, RemoveIdentityNodesRecursesIntoSubgraphs) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  // A nested subgraph with an interior identity to collapse.
  core::builder::GraphBuilder &body = builder.MakeSubgraph("body");
  body.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> inner = body.MakeNode("Identity", {"a"});
  const std::vector<std::string> body_used = body.MakeNode("Neg", {inner[0]});
  body.MakeOutput(body_used[0]);

  const std::vector<std::string> top = builder.MakeNode("Neg", {"x"});
  builder.MakeOutput(top[0]);

  EXPECT_EQ(builder.RemoveIdentityNodes(), 1u);
  ASSERT_EQ(builder.Subgraph("body").Nodes().size(), 1u);
  EXPECT_EQ(builder.Subgraph("body").Nodes()[0].op_type().value(), "Neg");
  EXPECT_EQ(builder.Subgraph("body").Nodes()[0].input(0), "a");
}

TEST(GraphBuilder, RemoveDuplicateNodesCollapsesEqual) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  // Two Neg nodes computing the same value feed a shared consumer.
  const std::vector<std::string> a = builder.MakeNode("Neg", {"x"});
  const std::vector<std::string> b = builder.MakeNode("Neg", {"x"});
  const std::vector<std::string> sum = builder.MakeNode("Add", {a[0], b[0]});
  builder.MakeOutput(sum[0]);

  EXPECT_EQ(builder.RemoveDuplicateNodes(), 1u);
  ASSERT_EQ(builder.Nodes().size(), 2u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Neg");
  EXPECT_EQ(builder.Nodes()[1].op_type().value(), "Add");
  // Both Add inputs now read from the surviving Neg.
  EXPECT_EQ(builder.Nodes()[1].input(0), a[0]);
  EXPECT_EQ(builder.Nodes()[1].input(1), a[0]);
  // A second pass has nothing left to collapse.
  EXPECT_EQ(builder.RemoveDuplicateNodes(), 0u);
}

TEST(GraphBuilder, RemoveDuplicateNodesCollapsesBranches) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  // Two identical branches: once the first level collapses, the second level
  // becomes duplicated too and collapses in the same pass.
  const std::vector<std::string> a1 = builder.MakeNode("Mul", {"x", "x"});
  const std::vector<std::string> b1 = builder.MakeNode("Mul", {"x", "x"});
  const std::vector<std::string> a2 = builder.MakeNode("Relu", {a1[0]});
  const std::vector<std::string> b2 = builder.MakeNode("Relu", {b1[0]});
  const std::vector<std::string> sum = builder.MakeNode("Add", {a2[0], b2[0]});
  builder.MakeOutput(sum[0]);

  EXPECT_EQ(builder.RemoveDuplicateNodes(), 2u);
  ASSERT_EQ(builder.Nodes().size(), 3u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Mul");
  EXPECT_EQ(builder.Nodes()[1].op_type().value(), "Relu");
  EXPECT_EQ(builder.Nodes()[2].op_type().value(), "Add");
  EXPECT_EQ(builder.Nodes()[2].input(0), a2[0]);
  EXPECT_EQ(builder.Nodes()[2].input(1), a2[0]);
}

TEST(GraphBuilder, RemoveDuplicateNodesKeepsDistinctAttributes) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  const auto leaky = [&](float alpha) {
    utils::RepeatedProtoField<AttributeProto> attributes;
    AttributeProto &attr = attributes.add();
    attr.set_name("alpha");
    attr.set_type(AttributeProto::AttributeType::FLOAT);
    attr.set_f(alpha);
    return builder.MakeNode("LeakyRelu", {"x"}, {}, "", "", attributes);
  };
  const std::vector<std::string> a = leaky(0.1f);
  const std::vector<std::string> b = leaky(0.2f);
  const std::vector<std::string> sum = builder.MakeNode("Add", {a[0], b[0]});
  builder.MakeOutput(sum[0]);

  // Different attribute values mean different computations: nothing collapses.
  EXPECT_EQ(builder.RemoveDuplicateNodes(), 0u);
  ASSERT_EQ(builder.Nodes().size(), 3u);
}

TEST(GraphBuilder, RemoveDuplicateNodesChecksNativeInputsOnSignatureCollision) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  const std::string joined = "a\x1e"
                             "b";
  for (const auto &name : {std::string("a"), std::string("b"), joined})
    builder.MakeInput(name, core::symbolic::TensorType::kFloat, MakeShape({2}));
  const auto first = builder.MakeNode("Sum", {joined});
  const auto second = builder.MakeNode("Sum", {"a", "b"});
  const auto sum = builder.MakeNode("Add", {first[0], second[0]});
  builder.MakeOutput(sum[0]);
  ASSERT_EQ(builder.Nodes()[0].Signature({joined}), builder.Nodes()[1].Signature({"a", "b"}));
  EXPECT_EQ(builder.RemoveDuplicateNodes(), 0u);
  ASSERT_EQ(builder.Nodes().size(), 3u);
}

TEST(GraphBuilder, RemoveDuplicateNodesIgnoresAttributeOrderButChecksEveryValue) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const auto make = [&](bool reverse, float maximum) {
    utils::RepeatedProtoField<AttributeProto> attributes;
    for (bool high : {reverse, !reverse}) {
      auto &attribute = attributes.add();
      attribute.set_name(high ? "beta" : "alpha");
      attribute.set_type(AttributeProto::FLOAT);
      attribute.set_f(high ? maximum : 0.0f);
    }
    return builder.MakeNode("HardSigmoid", {"x"}, {}, "", "", attributes);
  };
  const auto first = make(false, 1.0f);
  const auto second = make(true, 1.0f);
  const auto third = make(false, 2.0f);
  const auto sum = builder.MakeNode("Sum", {first[0], second[0], third[0]});
  builder.MakeOutput(sum[0]);
  EXPECT_EQ(builder.RemoveDuplicateNodes(), 1u);
  ASSERT_EQ(builder.Nodes().size(), 3u);
  EXPECT_EQ(builder.Nodes()[2].input(0), builder.Nodes()[2].input(1));
  EXPECT_NE(builder.Nodes()[2].input(0), builder.Nodes()[2].input(2));
}

TEST(GraphBuilder, RemoveDuplicateNodesKeepsGraphOutputs) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  // Both duplicates are declared graph outputs, so neither can be dropped.
  const std::vector<std::string> a = builder.MakeNode("Neg", {"x"});
  const std::vector<std::string> b = builder.MakeNode("Neg", {"x"});
  builder.MakeOutput(a[0]);
  builder.MakeOutput(b[0]);

  EXPECT_EQ(builder.RemoveDuplicateNodes(), 0u);
  ASSERT_EQ(builder.Nodes().size(), 2u);
}

TEST(GraphBuilder, RemoveDuplicateNodesRecursesIntoSubgraphs) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  core::builder::GraphBuilder &body = builder.MakeSubgraph("body");
  body.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> n1 = body.MakeNode("Neg", {"a"});
  const std::vector<std::string> n2 = body.MakeNode("Neg", {"a"});
  const std::vector<std::string> s = body.MakeNode("Add", {n1[0], n2[0]});
  body.MakeOutput(s[0]);

  const std::vector<std::string> top = builder.MakeNode("Neg", {"x"});
  builder.MakeOutput(top[0]);

  EXPECT_EQ(builder.RemoveDuplicateNodes(), 1u);
  ASSERT_EQ(builder.Subgraph("body").Nodes().size(), 2u);
  EXPECT_EQ(builder.Subgraph("body").Nodes()[1].op_type().value(), "Add");
  EXPECT_EQ(builder.Subgraph("body").Nodes()[1].input(0), n1[0]);
  EXPECT_EQ(builder.Subgraph("body").Nodes()[1].input(1), n1[0]);
}

TEST(GraphBuilder, MoveShapeAndSizeNodesHoistsToProducer) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  const std::vector<std::string> p = builder.MakeNode("Neg", {"x"});
  const std::vector<std::string> a = builder.MakeNode("Add", {p[0], p[0]});
  // Shape reads p but is inserted after an unrelated node; the chained Size
  // reads the Shape output, so both must move right after Neg in one pass.
  const std::vector<std::string> sh = builder.MakeNode("Shape", {p[0]});
  const std::vector<std::string> sz = builder.MakeNode("Size", {sh[0]});
  builder.MakeOutput(a[0]);
  builder.MakeOutput(sz[0]);

  EXPECT_EQ(builder.MoveShapeAndSizeNodes(), 2u);
  ASSERT_EQ(builder.Nodes().size(), 4u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Neg");
  EXPECT_EQ(builder.Nodes()[1].op_type().value(), "Shape");
  EXPECT_EQ(builder.Nodes()[2].op_type().value(), "Size");
  EXPECT_EQ(builder.Nodes()[3].op_type().value(), "Add");
  // A second pass leaves the already-tightened graph untouched.
  EXPECT_EQ(builder.MoveShapeAndSizeNodes(), 0u);
}

// Builds the whole-graph analysis of ``builder`` and checks the incremental
// reuse decisions and memory profile match it.
void ExpectIncrementalAnalysisMatches(core::builder::GraphBuilder &builder) {
  const GraphProto graph = builder.ToGraph();
  core::compute::ComputeContext expected;
  const auto tags = expected.ComputeValueAndNodeTags(graph);
  expected.ComputeInPlaceReuseGraph(graph, builder.Shapes(), false, tags.first);
  expected.ComputePeakMemory(graph, builder.device());
  EXPECT_EQ(builder.Compute().Reuse(), expected.Reuse());
  EXPECT_EQ(ProfileBuilderMemory(builder, graph).Memory(), expected.Memory());
}

TEST(GraphBuilder, MoveShapeAndSizeNodesHoistsAliasGroupReaders) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  // v aliases t, and Abs(v) runs after Neg(t): Neg cannot overwrite t until
  // Abs(v) moves before it.
  const std::vector<std::string> t = builder.MakeNode("Abs", {"x"});
  const std::vector<std::string> v = builder.MakeNode("Identity", {t[0]});
  const std::vector<std::string> n = builder.MakeNode("Neg", {t[0]});
  const std::vector<std::string> w = builder.MakeNode("Abs", {v[0]});
  const std::vector<std::string> y = builder.MakeNode("Add", {n[0], w[0]});
  builder.MakeOutput(y[0]);
  EXPECT_TRUE(builder.Compute().NodeReuse(2).empty());

  EXPECT_EQ(builder.MoveShapeAndSizeNodes(), 1u);
  ASSERT_EQ(builder.Nodes().size(), 5u);
  EXPECT_EQ(builder.Nodes()[2].output(0), w[0]);
  EXPECT_EQ(builder.Nodes()[3].output(0), n[0]);
  ASSERT_EQ(builder.Compute().NodeReuse(3).size(), 1u);
  EXPECT_EQ(builder.Compute().NodeReuse(3)[0].input_index, 0);
  ExpectIncrementalAnalysisMatches(builder);
  EXPECT_EQ(builder.MoveShapeAndSizeNodes(), 0u);
}

TEST(GraphBuilder, MoveShapeAndSizeNodesKeepsAliasReaderDependingOnTarget) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> t = builder.MakeNode("Abs", {"x"});
  const std::vector<std::string> v = builder.MakeNode("Identity", {t[0]});
  const std::vector<std::string> n = builder.MakeNode("Neg", {t[0]});
  // Mul reads the output of Neg, so it cannot move before Neg.
  const std::vector<std::string> y = builder.MakeNode("Mul", {v[0], n[0]});
  builder.MakeOutput(y[0]);
  EXPECT_EQ(builder.MoveShapeAndSizeNodes(), 0u);
  EXPECT_TRUE(builder.Compute().NodeReuse(2).empty());
  ExpectIncrementalAnalysisMatches(builder);
}

TEST(GraphBuilder, MoveShapeAndSizeNodesKeepsAliasReadersAllocatingMoreThanSaved) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> t = builder.MakeNode("Abs", {"x"});
  const std::vector<std::string> v = builder.MakeNode("Identity", {t[0]});
  const std::vector<std::string> n = builder.MakeNode("Neg", {t[0]});
  // Hoisting both readers would keep two buffers alive to save one.
  const std::vector<std::string> w1 = builder.MakeNode("Abs", {v[0]});
  const std::vector<std::string> w2 = builder.MakeNode("Neg", {v[0]});
  const std::vector<std::string> s = builder.MakeNode("Add", {w1[0], w2[0]});
  const std::vector<std::string> y = builder.MakeNode("Add", {n[0], s[0]});
  builder.MakeOutput(y[0]);
  EXPECT_EQ(builder.MoveShapeAndSizeNodes(), 0u);
  EXPECT_EQ(builder.Nodes()[2].output(0), n[0]);
  ExpectIncrementalAnalysisMatches(builder);
}

TEST(GraphBuilder, ViewDeclaredAsOutputGetsItsOwnBuffer) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> t = builder.MakeNode("Abs", {"x"});
  const std::vector<std::string> v = builder.MakeNode("Identity", {t[0]});
  const std::vector<std::string> n = builder.MakeNode("Neg", {t[0]});
  const std::vector<std::string> y = builder.MakeNode("Mul", {v[0], n[0]});
  builder.MakeOutput(y[0]);
  EXPECT_EQ(builder.Compute().AliasParents().count(v[0]), 1u);
  ExpectIncrementalAnalysisMatches(builder);
  // A kept view owns a copy: t dies at Neg, which may then overwrite it.
  builder.MakeOutput(v[0]);
  EXPECT_EQ(builder.Compute().AliasParents().count(v[0]), 0u);
  ASSERT_EQ(builder.Compute().NodeReuse(2).size(), 1u);
  ExpectIncrementalAnalysisMatches(builder);
}

TEST(GraphBuilder, MoveShapeAndSizeNodesKeepsGraphInputReader) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  // Shape reads a graph input (no producing node), so it stays in place.
  const std::vector<std::string> n = builder.MakeNode("Neg", {"x"});
  const std::vector<std::string> sh = builder.MakeNode("Shape", {"x"});
  builder.MakeOutput(n[0]);
  builder.MakeOutput(sh[0]);

  EXPECT_EQ(builder.MoveShapeAndSizeNodes(), 0u);
  ASSERT_EQ(builder.Nodes().size(), 2u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Neg");
  EXPECT_EQ(builder.Nodes()[1].op_type().value(), "Shape");
}

TEST(GraphBuilder, MoveShapeAndSizeNodesRecursesIntoSubgraphs) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  core::builder::GraphBuilder &body = builder.MakeSubgraph("body");
  body.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> p = body.MakeNode("Neg", {"a"});
  const std::vector<std::string> u = body.MakeNode("Add", {p[0], p[0]});
  const std::vector<std::string> sh = body.MakeNode("Shape", {p[0]});
  body.MakeOutput(u[0]);
  body.MakeOutput(sh[0]);

  const std::vector<std::string> top = builder.MakeNode("Neg", {"x"});
  builder.MakeOutput(top[0]);

  EXPECT_EQ(builder.MoveShapeAndSizeNodes(), 1u);
  ASSERT_EQ(builder.Subgraph("body").Nodes().size(), 3u);
  EXPECT_EQ(builder.Subgraph("body").Nodes()[0].op_type().value(), "Neg");
  EXPECT_EQ(builder.Subgraph("body").Nodes()[1].op_type().value(), "Shape");
  EXPECT_EQ(builder.Subgraph("body").Nodes()[2].op_type().value(), "Add");
}

} // namespace Test
