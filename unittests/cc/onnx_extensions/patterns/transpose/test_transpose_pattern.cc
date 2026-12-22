// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/builder/pattern_registry.h"
#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_extensions/patterns/dispatch_table.h"
#include "onnx_extensions/patterns/transpose/transpose_pattern.h"
#include "onnx_op/operator_sets.h"
#include "onnx_proto/onnx_helper.h"
#include "onnx_proto/onnx_verify.h"

#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {
namespace {

core::builder::GraphBuilder::SchemaLookupFn SchemaLookup() {
  return [](const std::string &op_type) {
    return onnx_op::GetAllOnnxOpSchemasWithHistory(op_type, false);
  };
}

core::symbolic::SymShape Shape(const std::vector<int64_t> &dims) {
  core::symbolic::SymShape shape;
  for (int64_t d : dims) {
    shape.PushBack(core::symbolic::SymDim(d));
  }
  return shape;
}

utils::RepeatedProtoField<AttributeProto> PermAttr(const std::vector<int64_t> &perm) {
  utils::RepeatedProtoField<AttributeProto> attributes;
  AttributeProto &attribute = attributes.add();
  attribute.set_name("perm");
  attribute.set_type(AttributeProto::AttributeType::INTS);
  for (int64_t v : perm) {
    attribute.ints().push_back(v);
  }
  return attributes;
}

utils::RepeatedProtoField<AttributeProto> AxisAttr(int64_t axis) {
  utils::RepeatedProtoField<AttributeProto> attributes;
  AttributeProto &attribute = attributes.add();
  attribute.set_name("axis");
  attribute.set_type(AttributeProto::AttributeType::INT);
  attribute.set_i(axis);
  return attributes;
}

std::vector<int64_t> AttributeInts(const NodeProto &node, const char *name) {
  std::vector<int64_t> values;
  GetAttributeInts(node, name, values);
  return values;
}

class ScopedTransposeKernel {
public:
  ScopedTransposeKernel() {
    const auto existing =
        core::runtime::GlobalCustomKernels().find(kDefaultOnnxDomain + ":Transpose");
    if (existing != core::runtime::GlobalCustomKernels().end()) {
      previous_ = existing->second;
    }
    core::runtime::RegisterGlobalCustomKernel(
        "", "Transpose", [](const NodeProto &node, core::runtime::RuntimeContext &runtime) {
          const core::runtime::Tensor &input = runtime.Get(node.input()[0].value());
          std::vector<int64_t> perm = AttributeInts(node, "perm");
          if (perm.empty()) {
            perm.resize(input.shape.size());
            std::iota(perm.rbegin(), perm.rend(), 0);
          }
          core::runtime::Shape shape;
          for (int64_t axis : perm) {
            shape.push_back(input.shape[axis]);
          }
          std::vector<int64_t> strides(input.shape.size(), 1);
          for (std::size_t axis = input.shape.size(); axis > 1; --axis) {
            strides[axis - 2] = strides[axis - 1] * input.shape[axis - 1];
          }
          const auto transpose = [&](const auto *values) {
            using Value = std::remove_cv_t<std::remove_pointer_t<decltype(values)>>;
            std::vector<Value> result(input.element_count());
            for (std::size_t i = 0; i < result.size(); ++i) {
              std::size_t index = i;
              std::size_t source = 0;
              for (std::size_t axis = perm.size(); axis > 0; --axis) {
                const auto coordinate = index % shape[axis - 1];
                index /= shape[axis - 1];
                source += coordinate * strides[perm[axis - 1]];
              }
              result[i] = values[source];
            }
            return core::runtime::Tensor::From<Value>(node.output()[0].value(), shape, result);
          };
          runtime.Put(node.output()[0].value(), input.data_type == TensorProto::DataType::FLOAT
                                                    ? transpose(input.AsFloat())
                                                    : transpose(input.AsInt64()));
        });
  }

  ~ScopedTransposeKernel() {
    if (previous_) {
      core::runtime::RegisterGlobalCustomKernelFactory("", "Transpose", std::move(previous_));
    } else {
      core::runtime::UnregisterGlobalCustomKernel("", "Transpose");
    }
  }

private:
  core::runtime::NodeKernelFn previous_;
};

TEST(TransposeTransposePattern, ReplaysOriginalGraphWithoutCanonicalization) {
  onnx_patterns::RegisterPatterns();
  for (bool nested : {false, true}) {
    SCOPED_TRACE(nested);
    core::builder::GraphBuilder source("g", SchemaLookup(), {{"", 28}});
    source.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
    auto *scope = &source;
    if (nested) {
      source.MakeInput("condition", core::symbolic::TensorType::kBool, Shape({}));
      scope = &source.MakeSubgraph("then_branch");
    }
    scope->MakeInitializer(MakeInitializer<float>("weight", {2, 3}, {1, 2, 3, 4, 5, 6}));
    scope->MakeInitializer(MakeInitializer<float>("duplicate", {2, 3}, {1, 2, 3, 4, 5, 6}));
    scope->MakeNode("Identity", {"x"}, {"a"});
    scope->MakeNode("Transpose", {"a"}, {"t"}, "", "", PermAttr({1, 0}));
    scope->MakeNode("Transpose", {"t"}, {"b"}, "", "", PermAttr({1, 0}));
    scope->MakeNode("Add", {"b", "weight"}, {"first"});
    scope->MakeNode("Add", {"b", "weight"}, {"second"});
    scope->MakeNode("Add", {"first", "second"}, {"sum"});
    scope->MakeNode("Add", {"sum", "duplicate"}, {"result"});
    scope->MakeOutput("result");
    if (nested) {
      auto &other = source.MakeSubgraph("else_branch");
      other.MakeNode("Neg", {"x"}, {"result"});
      other.MakeOutput("result");
      utils::RepeatedProtoField<AttributeProto> references;
      for (const auto &name : {"then_branch", "else_branch"}) {
        auto &reference = references.add();
        reference.set_name(std::string(name) + "_ref");
        reference.set_type(AttributeProto::STRING);
        reference.set_s(name);
      }
      source.MakeNode("If", {"condition"}, {"selected"}, "", "", references);
      source.MakeOutput("selected");
    }
    ModelProto original;
    original.set_ir_version(10);
    original.add_opset("", 28);
    *original.mutable_graph() = source.BuildGraph();
    core::builder::GraphBuilder builder(original, SchemaLookup());
    std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
    patterns.push_back(core::builder::CreateRegisteredPattern("TransposeTranspose"));
    core::builder::GraphGraph graph(builder, std::move(patterns));
    const auto plan = graph.Optimize();
    ASSERT_EQ(plan.rewrites().size(), 1u);
    EXPECT_EQ(plan.rewrites(0).pattern_name(), "TransposeTranspose");
    RewritingProto loaded;
    ASSERT_TRUE(loaded.ParseFromString(plan.SerializeAsString()));
    const auto optimized = builder.ToModel(original.ir_version());
    EXPECT_NO_THROW(VerifyModel(optimized));
    auto replayed = core::builder::GraphBuilder(original, SchemaLookup()).ApplyRewritings(loaded);
    const auto saved = replayed.ToModel(original.ir_version());
    EXPECT_NO_THROW(VerifyModel(saved));
    EXPECT_EQ(saved.graph().SerializeAsString(), optimized.graph().SerializeAsString());
    EXPECT_EQ(core::builder::GraphBuilder(original, SchemaLookup())
                  .ApplyRewritings(plan)
                  .ToModel(original.ir_version())
                  .graph()
                  .SerializeAsString(),
              optimized.graph().SerializeAsString());
    auto restored = builder.UndoRewritings(loaded);
    EXPECT_EQ(restored.BuildGraph().SerializeAsString(), original.graph().SerializeAsString());
    EXPECT_EQ(restored.ApplyRewritings(loaded).ToModel().graph().SerializeAsString(),
              optimized.graph().SerializeAsString());
  }
}

TEST(TransposeConstantFolding, FoldsRewrittenFloatInitializer) {
  ScopedTransposeKernel kernel;
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInitializer(
      MakeInitializer<float>("weight", {2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}));
  builder.MakeNode("Transpose", {"weight"}, {"weight_identity"}, "", "", PermAttr({0, 1}));
  builder.MakeNode("Transpose", {"weight_identity"}, {"weight_t"}, "", "transpose_weight",
                   PermAttr({1, 0}));
  builder.MakeOutput("weight_t");
  ModelProto original;
  original.add_opset("", 28);
  *original.mutable_graph() = builder.BuildGraph();

  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  patterns.push_back(std::make_unique<onnx_patterns::TransposeTransposePattern>());
  core::builder::GraphGraph graph(builder, std::move(patterns));
  const auto plan = graph.Optimize();
  ASSERT_EQ(plan.added_functions().size(), 1u);
  EXPECT_EQ(plan.added_functions(0).node(0).op_type(), "Transpose");
  ASSERT_FALSE(plan.rewrites().empty());
  EXPECT_EQ(plan.rewrites(0).pattern_name(), "TransposeTranspose");
  ASSERT_EQ(plan.rewrites(0).initializer_calls().size(), 1u);
  EXPECT_EQ(plan.rewrites(0).initializer_calls(0).input(0), "weight");
  for (const auto &edit : plan.rewrites())
    EXPECT_TRUE(edit.added_initializers().empty());
  RewritingProto loaded;
  ASSERT_TRUE(loaded.ParseFromString(plan.SerializeAsString()));
  EXPECT_EQ(builder.UndoRewritings(loaded).BuildGraph().SerializeAsString(),
            original.graph().SerializeAsString());
  ModelProto mismatch;
  mismatch.add_opset("", 28);
  *mismatch.mutable_graph() = builder.BuildGraph();
  mismatch.mutable_graph()->ref_initializer()[0] =
      MakeInitializer<float>("weight_t", {3, 2}, {1, 4, 2, 5, 3, 999});
  core::builder::GraphBuilder changed(mismatch, SchemaLookup());
  const auto changed_graph = changed.BuildGraph().SerializeAsString();
  EXPECT_THROW(changed.UndoRewritings(loaded), core::builder::BuilderError);
  EXPECT_EQ(changed.BuildGraph().SerializeAsString(), changed_graph);
  EXPECT_EQ(core::builder::GraphBuilder(original, SchemaLookup())
                .ApplyRewritings(loaded)
                .BuildGraph()
                .SerializeAsString(),
            builder.BuildGraph().SerializeAsString());
  EXPECT_EQ(core::builder::GraphBuilder(original, SchemaLookup())
                .ApplyRewritings(plan)
                .ToModel()
                .graph()
                .SerializeAsString(),
            builder.ToGraph().SerializeAsString());

  EXPECT_TRUE(builder.Nodes().empty());
  ASSERT_EQ(builder.Initializers().size(), 1u);
  const TensorProto &folded = builder.Initializers()[0];
  EXPECT_EQ(folded.name().value(), "weight_t");
  EXPECT_EQ(folded.data_type(), TensorProto::DataType::FLOAT);
  ASSERT_EQ(folded.dims().size(), 2u);
  EXPECT_EQ(folded.dims()[0], 3);
  EXPECT_EQ(folded.dims()[1], 2);
  const core::runtime::Tensor tensor = core::runtime::TensorFromProto(folded);
  ASSERT_EQ(tensor.element_count(), 6);
  const float *values = tensor.AsFloat();
  EXPECT_EQ(std::vector<float>(values, values + 6),
            (std::vector<float>{1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f}));
}

TEST(TransposeConstantFolding, ReplaysNestedRecipesWithoutWeightPayloads) {
  ScopedTransposeKernel kernel;
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  auto &branch = builder.MakeSubgraph("branch");
  branch.MakeInitializer(MakeInitializer<float>("weight", {2, 3}, {1, 2, 3, 4, 5, 6}));
  branch.MakeNode("Transpose", {"weight"}, {"weight_identity"}, "", "", PermAttr({0, 1}));
  branch.MakeNode("Transpose", {"weight_identity"}, {"first"}, "", "", PermAttr({1, 0}));
  branch.MakeNode("Transpose", {"first"}, {"first_identity"}, "", "", PermAttr({0, 1}));
  branch.MakeNode("Transpose", {"first_identity"}, {"second"}, "", "", PermAttr({1, 0}));
  branch.MakeOutput("second");
  utils::RepeatedProtoField<AttributeProto> references;
  auto &reference = references.add();
  reference.set_name("body_ref");
  reference.set_type(AttributeProto::STRING);
  reference.set_s("branch");
  builder.MakeNode("SubgraphCarrier", {}, {"result"}, "", "", references);
  builder.MakeOutput("result");
  ModelProto original;
  original.add_opset("", 28);
  *original.mutable_graph() = builder.BuildGraph();
  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  patterns.push_back(std::make_unique<onnx_patterns::TransposeTransposePattern>());
  core::builder::GraphGraph graph(builder, std::move(patterns));
  const auto plan = graph.Optimize();
  ASSERT_EQ(plan.added_functions().size(), 1u);
  std::size_t calls = 0;
  for (const auto &edit : plan.rewrites()) {
    calls += edit.initializer_calls().size();
    EXPECT_TRUE(edit.added_initializers().empty());
    ASSERT_EQ(edit.graph_path().size(), 1u);
    EXPECT_EQ(edit.graph_path(0), "branch");
  }
  EXPECT_EQ(calls, 2u);
  RewritingProto loaded;
  ASSERT_TRUE(loaded.ParseFromString(plan.SerializeAsString()));
  EXPECT_EQ(builder.UndoRewritings(loaded).BuildGraph().SerializeAsString(),
            original.graph().SerializeAsString());
  auto replay_builder =
      core::builder::GraphBuilder(original, SchemaLookup()).ApplyRewritings(loaded);
  EXPECT_THROW(replay_builder.UndoRewritings(loaded), core::builder::BuilderError);
  const auto replayed =
      core::builder::GraphBuilder(original, SchemaLookup()).ApplyRewritings(loaded).ToModel();
  EXPECT_EQ(replayed.graph().SerializeAsString(), builder.ToGraph().SerializeAsString());
  const auto &body = replayed.graph().node(0).attribute(0).g();
  ASSERT_EQ(body.initializer().size(), 1u);
  EXPECT_EQ(body.initializer(0).name(), "second");
  const auto output = core::runtime::TensorFromProto(body.initializer(0));
  EXPECT_EQ(std::vector<float>(output.AsFloat(), output.AsFloat() + 6),
            (std::vector<float>{1, 2, 3, 4, 5, 6}));
}

TEST(TransposeConstantFolding, RecipeFunctionNamesDoNotConflictWithSourceGraphNames) {
  ScopedTransposeKernel kernel;
  for (int kind = 0; kind < 3; ++kind) {
    SCOPED_TRACE(kind);
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    const std::string name = "PrepareInitializer_0";
    if (kind == 0) {
      builder.MakeInput(name, core::symbolic::TensorType::kFloat, Shape({1}));
    } else if (kind == 1) {
      builder.MakeInitializer(MakeInitializer<float>(name.c_str(), {1}, {99}));
    } else {
      auto &body = builder.MakeSubgraph(name);
      body.MakeInitializer(MakeInitializer<float>("value", {1}, {99}));
      body.MakeOutput("value");
      utils::RepeatedProtoField<AttributeProto> references;
      auto &reference = references.add();
      reference.set_name("body_ref");
      reference.set_type(AttributeProto::STRING);
      reference.set_s(name);
      builder.MakeNode("SubgraphCarrier", {}, {"result"}, "", "", references);
      builder.MakeOutput("result");
    }
    builder.MakeInitializer(MakeInitializer<float>("weight", {2, 3}, {1, 2, 3, 4, 5, 6}));
    builder.MakeNode("Transpose", {"weight"}, {"weight_identity"}, "", "", PermAttr({0, 1}));
    builder.MakeNode("Transpose", {"weight_identity"}, {"weight_t"}, "", "", PermAttr({1, 0}));
    builder.MakeOutput("weight_t");
    ModelProto original;
    original.add_opset("", 28);
    *original.mutable_graph() = builder.BuildGraph();
    std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
    patterns.push_back(std::make_unique<onnx_patterns::TransposeTransposePattern>());
    core::builder::GraphGraph optimizer(builder, std::move(patterns));
    const auto plan = optimizer.Optimize();
    ASSERT_EQ(plan.added_functions().size(), 1u);
    EXPECT_EQ(plan.added_functions(0).name(), name);
    RewritingProto loaded;
    ASSERT_TRUE(loaded.ParseFromString(plan.SerializeAsString()));
    EXPECT_EQ(core::builder::GraphBuilder(original, SchemaLookup())
                  .ApplyRewritings(loaded)
                  .ToModel()
                  .graph()
                  .SerializeAsString(),
              builder.ToGraph().SerializeAsString());
  }
}

TEST(TransposeConstantFolding, UsesDefaultReversePermutation) {
  ScopedTransposeKernel kernel;
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInitializer(MakeInitializer<int64_t>("weight", {2, 1, 3}, {1, 2, 3, 4, 5, 6}));
  builder.MakeNode("Transpose", {"weight"}, {"weight_t"});
  builder.MakeOutput("weight_t");

  EXPECT_EQ(builder.ConstantFold(), 1u);

  EXPECT_TRUE(builder.Nodes().empty());
  ASSERT_EQ(builder.Initializers().size(), 2u);
  const TensorProto &folded = builder.Initializers()[1];
  EXPECT_EQ(folded.name().value(), "weight_t");
  EXPECT_EQ(folded.data_type(), TensorProto::DataType::INT64);
  ASSERT_EQ(folded.dims().size(), 3u);
  EXPECT_EQ(folded.dims()[0], 3);
  EXPECT_EQ(folded.dims()[1], 1);
  EXPECT_EQ(folded.dims()[2], 2);
  const auto tensor = core::runtime::TensorFromProto(folded);
  EXPECT_EQ(std::vector<int64_t>(tensor.AsInt64(), tensor.AsInt64() + 6),
            (std::vector<int64_t>{1, 4, 2, 5, 3, 6}));
}

TEST(TransposeConstantFolding, RespectsFoldingOptions) {
  ScopedTransposeKernel kernel;
  for (int setting = 0; setting < 4; ++setting) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    builder.MakeInitializer(MakeInitializer<float>("weight", {2, 3}, {1, 2, 3, 4, 5, 6}));
    builder.MakeNode("Transpose", {"weight"}, {"weight_identity"}, "", "", PermAttr({0, 1}));
    builder.MakeNode("Transpose", {"weight_identity"}, {"weight_t"}, "", "", PermAttr({1, 0}));
    builder.MakeOutput("weight_t");

    core::builder::ConstantFoldingOptions options;
    if (setting == 0) {
      options.enabled = false;
    } else if (setting == 1) {
      options.excluded_ops.insert({"", "Transpose"});
    } else if (setting == 2) {
      options.fold_weights = false;
    } else {
      options.max_element_count = 5;
    }
    std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
    patterns.push_back(std::make_unique<onnx_patterns::TransposeTransposePattern>());
    core::builder::GraphGraph graph(builder, std::move(patterns));
    graph.Optimize(-1, nullptr, options);

    ASSERT_EQ(builder.Nodes().size(), 1u) << setting;
    EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Transpose");
    EXPECT_EQ(builder.Initializers().size(), 1u);
  }
}

TEST(TransposeConstantFolding, DoesNotRewriteOriginalTranspose) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInitializer(MakeInitializer<float>("weight", {2, 3}, {1, 2, 3, 4, 5, 6}));
  builder.MakeNode("Transpose", {"weight"}, {"y"}, "", "transpose_weight", PermAttr({1, 0}));
  builder.MakeOutput("y");
  const std::string original = builder.BuildGraph().SerializeAsString();

  ScopedTransposeKernel kernel;
  onnx_patterns::RegisterPatterns();
  core::builder::GraphGraph graph(builder, core::builder::CreateRegisteredPatterns());
  const auto plan = graph.Optimize();
  EXPECT_TRUE(plan.rewrites().empty());
  EXPECT_TRUE(plan.added_functions().empty());
  EXPECT_EQ(builder.BuildGraph().SerializeAsString(), original);
}

TEST(TransposeConstantFolding, RejectsRuntimeInput) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  builder.MakeNode("Transpose", {"x"}, {"y"}, "", "", PermAttr({1, 0}));
  builder.MakeOutput("y");

  ScopedTransposeKernel kernel;
  EXPECT_EQ(builder.ConstantFold(), 0u);
  EXPECT_EQ(builder.Nodes().size(), 1u);
  EXPECT_TRUE(builder.Initializers().empty());
}

TEST(TransposeTransposePattern, CancelsOppositeTransposes) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  builder.MakeNode("Transpose", {"x"}, {"t0"}, "", "", PermAttr({1, 0}));
  builder.MakeNode("Transpose", {"t0"}, {"out"}, "", "", PermAttr({1, 0}));
  builder.MakeOutput("out");

  core::builder::GraphGraph graph(builder);
  onnx_patterns::TransposeTransposePattern pattern;
  const core::builder::MatchResult match = pattern.Match(graph, builder.Nodes()[0]);
  ASSERT_EQ(match.pattern, &pattern);

  const utils::RepeatedProtoField<NodeProto> replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 1u);
  EXPECT_EQ(replacements[0].op_type().value(), "Identity");
  EXPECT_EQ(replacements[0].input()[0].value(), "x");
  EXPECT_EQ(replacements[0].output()[0].value(), "out");
}

TEST(TransposeTransposePattern, MergesIntoSingleTranspose) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3, 4}));
  builder.MakeNode("Transpose", {"x"}, {"t0"}, "", "", PermAttr({1, 0, 2}));
  builder.MakeNode("Transpose", {"t0"}, {"out"}, "", "", PermAttr({0, 2, 1}));
  builder.MakeOutput("out");

  core::builder::GraphGraph graph(builder);
  onnx_patterns::TransposeTransposePattern pattern;
  const core::builder::MatchResult match = pattern.Match(graph, builder.Nodes()[0]);
  ASSERT_EQ(match.pattern, &pattern);

  const utils::RepeatedProtoField<NodeProto> replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 1u);
  EXPECT_EQ(replacements[0].op_type().value(), "Transpose");
  EXPECT_EQ(replacements[0].input()[0].value(), "x");
  EXPECT_EQ(replacements[0].output()[0].value(), "out");
  EXPECT_EQ(AttributeInts(replacements[0], "perm"), (std::vector<int64_t>{1, 2, 0}));
}

TEST(TransposeTransposePattern, MatchesThroughIdentityChain) {
  for (bool inverse : {false, true}) {
    SCOPED_TRACE(inverse);
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 13}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3, 4}));
    builder.MakeNode("Transpose", {"x"}, {"t0"}, "", "", PermAttr({1, 0, 2}));
    builder.MakeNode("Identity", {"t0"}, {"t1"});
    builder.MakeNode("Identity", {"t1"}, {"t2"});
    builder.MakeNode(
        "Transpose", {"t2"}, {"out"}, "", "",
        PermAttr(inverse ? std::vector<int64_t>{1, 0, 2} : std::vector<int64_t>{0, 2, 1}));
    builder.MakeOutput("out");

    core::builder::GraphGraph graph(builder);
    onnx_patterns::TransposeTransposePattern pattern;
    const auto match = pattern.Match(graph, builder.Nodes()[0]);
    ASSERT_EQ(match.pattern, &pattern);
    ASSERT_EQ(match.nodes.size(), 4u);
    const auto replacements = pattern.Apply(graph, match.nodes);
    ASSERT_EQ(replacements.size(), 1u);
    EXPECT_EQ(replacements[0].op_type(), inverse ? "Identity" : "Transpose");
    EXPECT_EQ(replacements[0].input(0), "x");
    EXPECT_EQ(replacements[0].output(0), "out");
    if (!inverse) {
      EXPECT_EQ(AttributeInts(replacements[0], "perm"), (std::vector<int64_t>{1, 2, 0}));
    }
    EXPECT_THROW(pattern.Apply(graph, {match.nodes.front(), match.nodes.back()}),
                 core::builder::BuilderError);
  }
}

TEST(TransposeTransposePattern, PreservesSharedIdentityPrefix) {
  for (bool inverse : {false, true}) {
    for (int usage : {0, 1, 2}) {
      SCOPED_TRACE(inverse);
      SCOPED_TRACE(usage);
      core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 13}});
      builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3, 4}));
      builder.MakeNode("Transpose", {"x"}, {"t0"}, "", "", PermAttr({1, 0, 2}));
      builder.MakeNode("Identity", {"t0"}, {"t1"});
      builder.MakeNode("Identity", {"t1"}, {"t2"});
      builder.MakeNode(
          "Transpose", {"t2"}, {"out"}, "", "",
          PermAttr(inverse ? std::vector<int64_t>{1, 0, 2} : std::vector<int64_t>{0, 2, 1}));
      builder.MakeOutput("out");
      if (usage == 0) {
        builder.MakeOutput("t1");
      } else if (usage == 1) {
        builder.MakeNode("Identity", {"t1"}, {"other"});
        builder.MakeOutput("other");
      } else {
        auto &branch = builder.MakeSubgraph("branch");
        branch.MakeNode("Identity", {"t1"}, {"other"});
        branch.MakeOutput("other");
        utils::RepeatedProtoField<AttributeProto> references;
        auto &reference = references.add();
        reference.set_name("body_ref");
        reference.set_type(AttributeProto::STRING);
        reference.set_s("branch");
        builder.MakeNode("SubgraphCarrier", {}, {"result"}, "", "", references);
        builder.MakeOutput("result");
      }

      core::builder::GraphGraph graph(builder);
      onnx_patterns::TransposeTransposePattern pattern;
      const auto match = pattern.Match(graph, builder.Nodes()[0]);
      if (!inverse) {
        EXPECT_EQ(match.pattern, nullptr);
        continue;
      }
      ASSERT_EQ(match.pattern, &pattern);
      const auto replacements = pattern.Apply(graph, match.nodes);
      ASSERT_EQ(replacements.size(), 3u);
      EXPECT_EQ(replacements[0].SerializeAsString(), builder.Nodes()[0].SerializeAsString());
      EXPECT_EQ(replacements[1].SerializeAsString(), builder.Nodes()[1].SerializeAsString());
      EXPECT_EQ(replacements[2].op_type(), "Identity");
      EXPECT_EQ(replacements[2].input(0), "x");
      EXPECT_EQ(replacements[2].output(0), "out");
    }
  }
}

TEST(TransposeTransposePattern, ContinuesAfterRejectedBranch) {
  for (bool inverse_first : {false, true}) {
    for (int identity_count : {0, 1, 2}) {
      SCOPED_TRACE(inverse_first);
      SCOPED_TRACE(identity_count);
      core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 13}});
      builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3, 4}));
      builder.MakeNode("Transpose", {"x"}, {"t0"}, "", "", PermAttr({1, 0, 2}));
      std::string shared = "t0";
      for (int i = 0; i < identity_count; ++i) {
        const std::string next = "t" + std::to_string(i + 1);
        builder.MakeNode("Identity", {shared}, {next});
        shared = next;
      }
      for (bool inverse : {inverse_first, !inverse_first}) {
        builder.MakeNode(
            "Transpose", {shared}, {inverse ? "cancelled" : "noninverse"}, "", "",
            PermAttr(inverse ? std::vector<int64_t>{1, 0, 2} : std::vector<int64_t>{0, 2, 1}));
      }
      builder.MakeOutput(shared);
      builder.MakeOutput("noninverse");
      builder.MakeOutput("cancelled");

      std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
      patterns.push_back(std::make_unique<onnx_patterns::TransposeTransposePattern>());
      core::builder::GraphGraph graph(builder, std::move(patterns));
      onnx_patterns::TransposeTransposePattern pattern;
      const auto match = pattern.Match(graph, builder.Nodes()[0]);
      ASSERT_EQ(match.pattern, &pattern);
      ASSERT_EQ(match.nodes.size(), static_cast<std::size_t>(identity_count + 2));
      EXPECT_EQ(match.nodes.back()->output(0), "cancelled");
      const auto replacements = pattern.Apply(graph, match.nodes);
      ASSERT_EQ(replacements.size(), static_cast<std::size_t>(identity_count + 2));
      for (std::size_t i = 0; i + 1 < replacements.size(); ++i) {
        EXPECT_EQ(replacements[i].SerializeAsString(), builder.Nodes()[i].SerializeAsString());
      }
      const auto &replacement = replacements[replacements.size() - 1];
      EXPECT_EQ(replacement.op_type(), "Identity");
      EXPECT_EQ(replacement.input(0), "x");
      EXPECT_EQ(replacement.output(0), "cancelled");

      const auto plan = graph.Optimize();
      ASSERT_FALSE(plan.rewrites().empty());
      EXPECT_NO_THROW(VerifyModel(builder.ToModel()));
      std::size_t transposes = 0;
      bool cancelled = false;
      bool noninverse = false;
      for (const auto &node : builder.Nodes()) {
        transposes += node.op_type() == "Transpose";
        if (node.output(0) == "cancelled") {
          cancelled = true;
          EXPECT_EQ(node.op_type(), "Identity");
          EXPECT_EQ(node.input(0), "x");
        } else if (node.output(0) == "noninverse") {
          noninverse = true;
          EXPECT_EQ(node.op_type(), "Transpose");
          EXPECT_EQ(AttributeInts(node, "perm"), (std::vector<int64_t>{0, 2, 1}));
        }
      }
      EXPECT_TRUE(cancelled);
      EXPECT_TRUE(noninverse);
      EXPECT_EQ(transposes, 2u);
      EXPECT_TRUE(graph.Optimize().rewrites().empty());
    }
  }
}

TEST(TransposeTransposePattern, RejectsCustomDomainIdentity) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 13}, {"custom", 1}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  builder.MakeNode("Transpose", {"x"}, {"t0"}, "", "", PermAttr({1, 0}));
  builder.MakeNode("Identity", {"t0"}, {"t1"}, "custom");
  builder.MakeNode("Transpose", {"t1"}, {"out"}, "", "", PermAttr({1, 0}));
  builder.MakeOutput("out");
  core::builder::GraphGraph graph(builder);
  onnx_patterns::TransposeTransposePattern pattern;
  EXPECT_EQ(pattern.Match(graph, builder.Nodes()[0]).pattern, nullptr);
}

TEST(TransposeTransposePattern, KeepsSharedTransposeWhenCancelling) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  builder.MakeNode("Transpose", {"x"}, {"t0"}, "", "", PermAttr({1, 0}));
  builder.MakeNode("Transpose", {"t0"}, {"out"}, "", "", PermAttr({1, 0}));
  builder.MakeNode("Identity", {"t0"}, {"other"});
  builder.MakeOutput("out");
  builder.MakeOutput("other");

  core::builder::GraphGraph graph(builder);
  onnx_patterns::TransposeTransposePattern pattern;
  const core::builder::MatchResult match = pattern.Match(graph, builder.Nodes()[0]);
  ASSERT_EQ(match.pattern, &pattern);

  const utils::RepeatedProtoField<NodeProto> replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 2u);
  EXPECT_EQ(replacements[0].op_type().value(), "Transpose");
  EXPECT_EQ(replacements[0].output()[0].value(), "t0");
  EXPECT_EQ(replacements[1].op_type().value(), "Identity");
  EXPECT_EQ(replacements[1].output()[0].value(), "out");
}

TEST(TransposeTransposePattern, RejectsSharedTransposeWhenMerging) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3, 4}));
  builder.MakeNode("Transpose", {"x"}, {"t0"}, "", "", PermAttr({1, 0, 2}));
  builder.MakeNode("Transpose", {"t0"}, {"out"}, "", "", PermAttr({0, 2, 1}));
  builder.MakeNode("Identity", {"t0"}, {"other"});
  builder.MakeOutput("out");
  builder.MakeOutput("other");

  core::builder::GraphGraph graph(builder);
  onnx_patterns::TransposeTransposePattern pattern;
  const core::builder::MatchResult match = pattern.Match(graph, builder.Nodes()[0]);
  EXPECT_EQ(match.pattern, nullptr);
}

TEST(TransposeGatherPattern, DropsTransposeWhenOrderKept) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({3, 4, 5, 6}));
  builder.MakeInput("ind", core::symbolic::TensorType::kInt64, Shape({}));
  builder.MakeNode("Transpose", {"x"}, {"t"}, "", "", PermAttr({1, 0, 2, 3}));
  builder.MakeNode("Gather", {"t", "ind"}, {"out"}, "", "", AxisAttr(0));
  builder.MakeOutput("out");

  core::builder::GraphGraph graph(builder);
  onnx_patterns::TransposeGatherPattern pattern;
  const core::builder::MatchResult match = pattern.Match(graph, builder.Nodes()[1]);
  ASSERT_EQ(match.pattern, &pattern);

  const utils::RepeatedProtoField<NodeProto> replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 1u);
  EXPECT_EQ(replacements[0].op_type().value(), "Gather");
  EXPECT_EQ(replacements[0].input()[0].value(), "x");
  EXPECT_EQ(replacements[0].input()[1].value(), "ind");
  EXPECT_EQ(replacements[0].output()[0].value(), "out");
  EXPECT_EQ(GetAttributeOr<int64_t>(replacements[0], "axis", 0), 1);
}

TEST(TransposeGatherPattern, SwapsTransposePastGather) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({3, 4, 5}));
  builder.MakeInput("ind", core::symbolic::TensorType::kInt64, Shape({}));
  builder.MakeNode("Transpose", {"x"}, {"t"}, "", "", PermAttr({2, 1, 0}));
  builder.MakeNode("Gather", {"t", "ind"}, {"out"}, "", "", AxisAttr(1));
  builder.MakeOutput("out");

  core::builder::GraphGraph graph(builder);
  onnx_patterns::TransposeGatherPattern pattern;
  const core::builder::MatchResult match = pattern.Match(graph, builder.Nodes()[1]);
  ASSERT_EQ(match.pattern, &pattern);

  const utils::RepeatedProtoField<NodeProto> replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 2u);
  EXPECT_EQ(replacements[0].op_type().value(), "Gather");
  EXPECT_EQ(replacements[0].input()[0].value(), "x");
  EXPECT_EQ(GetAttributeOr<int64_t>(replacements[0], "axis", 0), 1);
  EXPECT_EQ(replacements[1].op_type().value(), "Transpose");
  EXPECT_EQ(replacements[1].input()[0].value(), replacements[0].output()[0].value());
  EXPECT_EQ(replacements[1].output()[0].value(), "out");
  EXPECT_EQ(AttributeInts(replacements[1], "perm"), (std::vector<int64_t>{1, 0}));
}

TEST(TransposeGatherPattern, RejectsNonScalarIndex) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({3, 4, 5, 6}));
  builder.MakeInput("ind", core::symbolic::TensorType::kInt64, Shape({2}));
  builder.MakeNode("Transpose", {"x"}, {"t"}, "", "", PermAttr({1, 0, 2, 3}));
  builder.MakeNode("Gather", {"t", "ind"}, {"out"}, "", "", AxisAttr(0));
  builder.MakeOutput("out");

  core::builder::GraphGraph graph(builder);
  onnx_patterns::TransposeGatherPattern pattern;
  const core::builder::MatchResult match = pattern.Match(graph, builder.Nodes()[1]);
  EXPECT_EQ(match.pattern, nullptr);
}

} // namespace
} // namespace Test
