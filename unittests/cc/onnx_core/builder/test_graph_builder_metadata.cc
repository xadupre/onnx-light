// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_graph_builder_helpers.h"

#include "onnx_core/compute/value_tags.h"
#include "onnx_core/shapes/dispatch_table.h"
#include "onnx_extensions/shapes/dispatch_table.h"
#include "onnx_helper.h"

#include <algorithm>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {

using graph_builder_test::ComputeReferenceMemory;
using graph_builder_test::MakeShape;
using graph_builder_test::ProfileBuilderMemory;
using graph_builder_test::SchemaLookup;

TEST(GraphBuilder, LocalFunctionMemoryIncludesBodyActivationsAndWorkspace) {
  constexpr char domain[] = "function_memory_test";
  core::shapes::RegisterComputeShapeFn(
      domain, "Expand", [](core::shapes::ShapesContext &ctx, const NodeProto &node) {
        ctx.Set(node.output(0),
                core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                          MakeShape({2, 1024})));
      });
  core::shapes::RegisterComputeShapeFn(
      domain, "Project", [](core::shapes::ShapesContext &ctx, const NodeProto &node) {
        ctx.Set(node.output(0),
                core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                          MakeShape({2, 3})));
      });
  core::shapes::RegisterComputePeakMemoryFn(
      domain, "Expand", core::symbolic::Device::kCPU,
      [](core::symbolic::Device, const NodeProto &, const std::vector<core::symbolic::SymShape> &) {
        return int64_t{1234};
      });
  core::shapes::RegisterComputePeakMemoryFn(domain, "Project", core::symbolic::Device::kCPU,
                                            [](core::symbolic::Device, const NodeProto &node,
                                               const std::vector<core::symbolic::SymShape> &) {
                                              return core::shapes::UnknownPeakMemory(
                                                  node.domain(), node.op_type());
                                            });

  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}, {"ai.rt", 1}});
  builder.set_device(core::symbolic::Device::kCPU);
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  auto &function = builder.MakeLocalFunction("Layer", "ai.rt");
  function.SetOpsetVersion(domain, 1);
  function.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  function.MakeNode("Expand", {"x"}, {"hidden"}, domain);
  function.MakeNode("Project", {"hidden"}, {"result"}, domain);
  function.MakeOutput("result");
  builder.MakeNode("Layer", {"X"}, {"Y"}, "ai.rt");
  builder.MakeOutput("Y");
  EXPECT_TRUE(builder.Compute().Memory().empty());
  EXPECT_TRUE(builder.Compute().PeakMemory().empty());
  const ModelProto model = builder.ToModel();

  const auto total_bytes = [](const core::compute::ComputeContext &context) {
    return std::get<int64_t>(std::get<core::expressions::DimType>(
        context.NodeMemory(0).at(core::compute::kNodeMemoryTotalBytesKey)));
  };
  const auto evaluate_workspace = [&](const std::string &expression) {
    return core::expressions::evaluate_expression(
        expression,
        {{core::shapes::UnknownPeakMemory(domain, "Project").worst_case.AsExpr(), 128}});
  };
  EXPECT_TRUE(builder.Compute().Memory().empty());
  ProfileBuilderMemory(builder, model.graph());
  EXPECT_EQ(total_bytes(builder.Compute()), 8240);
  EXPECT_EQ(evaluate_workspace(builder.Compute().PeakMemory().at(0).worst_case.AsExpr()), 1234);
  EXPECT_EQ(std::get<int64_t>(
                std::get<core::compute::TaggedMemory>(
                    builder.Compute().NodeMemory(0).at(core::compute::kNodeMemoryIntermediatesKey))
                    .at("")),
            8192);

  core::compute::ComputeContext context;
  context.ComputeShapes(model);
  context.ComputeInPlaceReuseGraph(model.graph(), context.Shapes());
  EXPECT_EQ(total_bytes(context), 8240);
  EXPECT_EQ(
      evaluate_workspace(context.ComputePeakMemory(model.graph(), core::symbolic::Device::kCPU)
                             .at(0)
                             .worst_case.AsExpr()),
      1234);
  const core::compute::ComputeContext *contexts[] = {&builder.Compute(), &context};
  for (const auto *computed : contexts) {
    const auto scalar = [&](const char *key) {
      const auto &value = std::get<core::expressions::DimType>(computed->NodeMemory(0).at(key));
      return std::holds_alternative<int64_t>(value)
                 ? std::get<int64_t>(value)
                 : evaluate_workspace(std::get<std::string>(value));
    };
    EXPECT_EQ(scalar(core::compute::kNodeMemoryBeforeBytesKey), 24);
    EXPECT_EQ(scalar(core::compute::kNodeMemoryDuringBytesKey), 9474);
    EXPECT_EQ(scalar(core::compute::kNodeMemoryAfterBytesKey), 48);
    EXPECT_EQ(scalar(core::compute::kNodeMemoryReleasedBytesKey), 9426);
  }
}

TEST(GraphBuilder, ExtractedLayerMemoryRequiresInferredBodyShapes) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}, {"ai.rt", 1}});
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2}));
  auto &function = builder.MakeLocalFunction("Layer_missing_shape", "ai.rt");
  function.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
  ValueInfoProto weight;
  weight.set_name("w");
  weight.mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  function.MakeInput(weight);
  function.MakeNode("MatMul", {"x", "w"}, {"hidden"});
  function.MakeOutput("hidden");
  builder.MakeInput(weight);
  builder.MakeNode("Layer_missing_shape", {"X", "w"}, {"Y"}, "ai.rt");
  builder.MakeOutput("Y");

  EXPECT_THROW(builder.ToModel(), std::invalid_argument);
}

TEST(GraphBuilder, LocalFunctionMemoryKeepsConstantsLiveUntilTheirLastUse) {
  constexpr char domain[] = "function_memory_lifetime_test";
  onnx_shapes::RegisterShapeFunctions();
  core::shapes::RegisterComputeShapeFn(domain, "Copy",
                                       [](core::shapes::ShapesContext &ctx, const NodeProto &node) {
                                         ctx.CopyValueFrom(node.output(0), ctx, node.input(0));
                                       });

  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}, {"ai.rt", 1}});
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({16}));
  auto &function = builder.MakeLocalFunction("ConstantBody", "ai.rt");
  function.SetOpsetVersion(domain, 1);
  function.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({16}));
  utils::RepeatedProtoField<AttributeProto> constant_attributes;
  auto &value = constant_attributes.add();
  value.set_name("value");
  value.set_type(AttributeProto::TENSOR);
  *value.mutable_t() = MakeInitializer<float>("", {8}, std::vector<float>(8, 1.0f));
  function.MakeNode("Constant", {}, {"weight"}, "", "", constant_attributes);
  function.MakeNode("Copy", {"x"}, {"hidden"}, domain);
  function.MakeNode("Copy", {"hidden"}, {"middle"}, domain);
  function.MakeNode("Copy", {"middle", "weight"}, {"result"}, domain);
  function.MakeOutput("result");
  builder.MakeNode("ConstantBody", {"X"}, {"Y"}, "ai.rt");
  builder.MakeOutput("Y");
  EXPECT_TRUE(builder.Compute().Memory().empty());
  const ModelProto model = builder.ToModel();

  const auto total_bytes = [](const core::compute::ComputeContext &context) {
    return std::get<int64_t>(std::get<core::expressions::DimType>(
        context.NodeMemory(0).at(core::compute::kNodeMemoryTotalBytesKey)));
  };
  EXPECT_EQ(total_bytes(ProfileBuilderMemory(builder, model.graph())), 288);
  EXPECT_EQ(std::get<int64_t>(
                std::get<core::compute::TaggedMemory>(
                    builder.Compute().NodeMemory(0).at(core::compute::kNodeMemoryIntermediatesKey))
                    .at("")),
            160);

  core::compute::ComputeContext context;
  context.ComputeShapes(model);
  context.ComputeInPlaceReuseGraph(model.graph(), context.Shapes());
  EXPECT_EQ(total_bytes(context), 288);
}

TEST(GraphBuilder, LocalFunctionMemoryDefersRankUnknownTensorInputs) {
  onnx_shapes::RegisterShapeFunctions();
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}, {"custom", 1}});
  auto &function = builder.MakeLocalFunction("Product", "custom");
  for (const char *name : {"A", "B"}) {
    ValueInfoProto input;
    input.set_name(name);
    input.mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
    builder.MakeInput(input);
    function.MakeInput(input);
  }
  function.MakeNode("MatMul", {"A", "B"}, {"result"});
  ValueInfoProto output;
  output.set_name("result");
  output.mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  function.MakeOutput(output);
  EXPECT_NO_THROW(builder.MakeNode("Product", {"A", "B"}, {"Y"}, "custom"));
  EXPECT_FALSE(builder.Shapes().Has("Y"));

  auto &outer = builder.MakeLocalFunction("Outer", "custom");
  for (const char *name : {"A", "B"}) {
    ValueInfoProto input;
    input.set_name(name);
    input.mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
    outer.MakeInput(input);
  }
  outer.MakeNode("Product", {"A", "B"}, {"result"}, "custom");
  outer.MakeOutput(output);

  ValueInfoProto sequence;
  sequence.set_name("sequence");
  sequence.mutable_type()
      ->mutable_sequence_type()
      ->mutable_elem_type()
      ->mutable_tensor_type()
      ->set_elem_type(TensorProto::FLOAT);
  builder.MakeInput(sequence);
  builder.MakeInput("position", core::symbolic::TensorType::kInt64, MakeShape({}));
  builder.MakeNode("SequenceAt", {"sequence", "position"}, {"typed_unknown"});
  ASSERT_TRUE(builder.Shapes().HasType("typed_unknown"));
  EXPECT_EQ(builder.Shapes().GetType("typed_unknown").tensor_type().elem_type(),
            TensorProto::FLOAT);
  ASSERT_FALSE(builder.Shapes().Has("typed_unknown"));
  ASSERT_NO_THROW(
      builder.MakeNode("Outer", {"typed_unknown", "typed_unknown"}, {"nested"}, "custom"));
  EXPECT_FALSE(builder.Shapes().Has("nested"));
  output.set_name("nested");
  builder.MakeOutput(output);

  core::builder::GraphBuilder imported(builder.ToModel(), SchemaLookup());
  ASSERT_TRUE(imported.Shapes().HasType("typed_unknown"));
  EXPECT_EQ(imported.Shapes().GetType("typed_unknown").tensor_type().elem_type(),
            TensorProto::FLOAT);
  EXPECT_FALSE(imported.Shapes().Has("typed_unknown"));
  EXPECT_FALSE(imported.Shapes().Has("nested"));

  builder.MakeInput("scalar", core::symbolic::TensorType::kFloat, MakeShape({}));
  EXPECT_THROW(builder.MakeNode("Outer", {"scalar", "scalar"}, {"invalid"}, "custom"),
               std::invalid_argument);
}

TEST(GraphBuilder, LocalFunctionMemoryMaterializesGraphArgumentsAfterMutations) {
  onnx_shapes::RegisterShapeFunctions();
  constexpr char domain[] = "graph_argument_memory";
  core::shapes::RegisterComputeShapeFn(domain, "Copy",
                                       [](core::shapes::ShapesContext &ctx, const NodeProto &node) {
                                         ctx.CopyValueFrom(node.output(0), ctx, node.input(0));
                                       });
  core::shapes::RegisterComputePeakMemoryFn(
      domain, "Copy", core::symbolic::Device::kCPU,
      [](core::symbolic::Device, const NodeProto &, const std::vector<core::symbolic::SymShape> &) {
        return int64_t{37};
      });
  core::builder::GraphBuilder body("WithGraph", SchemaLookup(), {{"", 28}, {domain, 1}});
  body.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  body.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
  utils::RepeatedProtoField<AttributeProto> references;
  for (const char *name : {"then_branch", "else_branch"}) {
    auto &attribute = references.add();
    attribute.set_name(name);
    attribute.set_ref_attr_name(name);
    attribute.set_type(AttributeProto::GRAPH);
  }
  body.MakeNode("If", {"condition"}, {"selected"}, "", "", references);
  body.MakeNode("Copy", {"selected"}, {"result"}, domain);
  body.MakeOutput("result", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  FunctionProto function = body.ToFunction(domain);
  function.add_attribute("then_branch");
  function.add_attribute("else_branch");

  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}, {domain, 1}});
  builder.set_device(core::symbolic::Device::kCPU);
  builder.MakeLocalFunction(function);
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
  utils::RepeatedProtoField<AttributeProto> arguments;
  for (const char *name : {"then_branch", "else_branch"}) {
    auto &attribute = arguments.add();
    attribute.set_name(name);
    attribute.set_type(AttributeProto::GRAPH);
    auto &graph = *attribute.mutable_g();
    graph.set_name(name);
    graph.add_node(MakeNode("Identity", {"X"}, {"branch_result"}));
    graph.add_output()->set_name("branch_result");
  }
  builder.MakeNode("WithGraph", {"X", "condition"}, {"Y"}, domain, "", arguments);
  builder.MakeNode("Identity", {"Y"}, {"Z"});
  builder.MakeOutput("Z");
  EXPECT_TRUE(builder.Compute().PeakMemory().empty());
  const ModelProto model = builder.ToModel();
  EXPECT_EQ(builder.Compute().PeakMemory().at(0).worst_case.AsInt(), 37);
  ProfileBuilderMemory(builder, model.graph());
  const auto &intermediates = std::get<core::compute::TaggedMemory>(
      builder.Compute().NodeMemory(0).at(core::compute::kNodeMemoryIntermediatesKey));
  ASSERT_NE(intermediates.find(""), intermediates.end());
  EXPECT_EQ(std::get<int64_t>(intermediates.at("")), 24);
  core::compute::ComputeContext context;
  context.ComputeShapes(model);
  context.ComputeInPlaceReuseGraph(model.graph(), context.Shapes(), false,
                                   context.ComputeValueAndNodeTags(model.graph()).first);
  EXPECT_EQ(context.ComputePeakMemory(model.graph(), core::symbolic::Device::kCPU)
                .at(0)
                .worst_case.AsInt(),
            37);
  EXPECT_EQ(builder.Compute().NodeMemory(0), context.NodeMemory(0));
}

TEST(GraphBuilder, SetOpsetVersionRebuildsMetadataImmediately) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  builder.SetOpsetVersion("", 18);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Abs", {"x"}, {"result"});
  builder.MakeOutput("result");

  builder.SetOpsetVersion("", 17);

  EXPECT_EQ(builder.OpsetVersion(""), 17);
  EXPECT_TRUE(builder.Compute().Memory().empty());
  const GraphProto graph = builder.ToGraph();
  core::compute::ComputeContext expected;
  const auto tags = expected.ComputeValueAndNodeTags(graph);
  ComputeReferenceMemory(expected, graph, builder, tags.first);
  EXPECT_EQ(builder.Compute().Reuse(), expected.Reuse());
  EXPECT_EQ(ProfileBuilderMemory(builder, graph).Memory(), expected.Memory());
}

TEST(GraphBuilder, SetOpsetVersionUpdatesExistingNestedBuildersWithoutChangingFunctions) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  auto &body = builder.MakeSubgraph("body");
  body.MakeNode("Abs", {"x"}, {"body_result"});
  body.MakeOutput("body_result");
  auto &nested = body.MakeSubgraph("nested");
  nested.MakeNode("Identity", {"body_result"}, {"nested_result"});
  nested.MakeOutput("nested_result");
  auto &function = builder.MakeLocalFunction("F", "local");
  auto &function_body = function.MakeSubgraph("function_body");
  auto &nested_function = body.MakeLocalFunction("NestedF", "local");

  for (auto *scope : {&body, &nested}) {
    auto &shapes = const_cast<core::shapes::ShapesContext &>(scope->Shapes());
    shapes.set_events_enabled(true);
    shapes.ClearEvents();
  }
  builder.SetOpsetVersion("ai.onnx", 17);

  for (auto *scope : {&builder, &body, &nested}) {
    EXPECT_EQ(scope->OpsetVersion(""), 17);
    EXPECT_EQ(scope->Shapes().OpsetVersion("ai.onnx"), 17);
  }
  for (auto *scope : {&function, &function_body, &nested_function}) {
    EXPECT_EQ(scope->OpsetVersion(""), 18);
    EXPECT_EQ(scope->Shapes().OpsetVersion(""), 18);
  }
  for (auto *scope : {&body, &nested}) {
    EXPECT_EQ(std::count_if(scope->Shapes().Events().begin(), scope->Shapes().Events().end(),
                            [](const auto &event) {
                              return event.action == core::shapes::ShapeEventAction::kComputeNode;
                            }),
              1);
    EXPECT_EQ(scope->GetShape(scope->Outputs()[0].name().value()).Shape(), MakeShape({2, 3}));
    core::compute::ComputeContext expected;
    EXPECT_TRUE(scope->Compute().Memory().empty());
    const GraphProto graph = scope->ToGraph();
    const auto tags = expected.ComputeValueAndNodeTags(graph);
    ComputeReferenceMemory(expected, graph, *scope, tags.first);
    EXPECT_EQ(scope->Compute().Reuse(), expected.Reuse());
    EXPECT_EQ(ProfileBuilderMemory(*scope, graph).Memory(), expected.Memory());
    const_cast<core::shapes::ShapesContext &>(scope->Shapes()).ClearEvents();
  }

  builder.SetOpsetVersion("", 17);
  EXPECT_TRUE(body.Shapes().Events().empty());
  EXPECT_TRUE(nested.Shapes().Events().empty());
  builder.SetOpsetVersion("custom", 2);
  for (auto *scope : {&builder, &body, &nested}) {
    EXPECT_EQ(scope->OpsetVersion("custom"), 2);
    EXPECT_EQ(scope->Shapes().OpsetVersion("custom"), 2);
    EXPECT_TRUE(scope->Shapes().Events().empty());
  }
  for (auto *scope : {&function, &function_body, &nested_function}) {
    EXPECT_EQ(scope->OpsetVersion("custom"), core::shapes::kUnknownOpsetVersion);
  }
  EXPECT_THROW(builder.SetOpsetVersion("", 0), core::builder::BuilderError);
  EXPECT_EQ(nested.OpsetVersion(""), 17);
  function.SetOpsetVersion("", 16);
  EXPECT_EQ(function_body.OpsetVersion(""), 16);
  EXPECT_EQ(function_body.Shapes().OpsetVersion(""), 16);
  EXPECT_EQ(builder.OpsetVersion(""), 17);
  EXPECT_EQ(nested_function.OpsetVersion(""), 18);

  nested.SetOpsetVersion("nested.new", 1);
  for (auto *scope : {&builder, &body, &nested})
    EXPECT_EQ(scope->OpsetVersion("nested.new"), 1);
  for (auto *scope : {&function, &function_body, &nested_function})
    EXPECT_EQ(scope->OpsetVersion("nested.new"), core::shapes::kUnknownOpsetVersion);
  function_body.SetOpsetVersion("nested.new", 2);
  EXPECT_EQ(function.OpsetVersion("nested.new"), 2);
  EXPECT_EQ(function_body.OpsetVersion("nested.new"), 2);
  EXPECT_EQ(builder.OpsetVersion("nested.new"), 1);
  EXPECT_EQ(nested_function.OpsetVersion("nested.new"), core::shapes::kUnknownOpsetVersion);
}

TEST(GraphBuilder, SetOpsetVersionRefreshesOnlyAffectedNestedConsumers) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}, {"local", 1}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("cond", core::symbolic::TensorType::kBool, MakeShape({}));
  auto &function = builder.MakeLocalFunction("F", "local");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  function.MakeNode("Identity", {"a"}, {"r"});
  function.MakeOutput("r");

  auto &body = builder.MakeSubgraph("body");
  auto &nested = body.MakeSubgraph("nested");
  nested.MakeNode("F", {"x"}, {"nested_result"}, "local");
  nested.MakeOutput("nested_result");
  const auto make_if = [](core::builder::GraphBuilder &scope, const std::string &branch,
                          const std::string &output) {
    utils::RepeatedProtoField<AttributeProto> attributes;
    for (const char *name : {"then_branch_ref", "else_branch_ref"}) {
      auto &attribute = attributes.add();
      attribute.set_name(name);
      attribute.set_type(AttributeProto::STRING);
      attribute.set_s(branch);
    }
    scope.MakeNode("If", {"cond"}, {output}, "", "", attributes);
  };
  make_if(body, "nested", "body_result");
  body.MakeOutput("body_result");
  make_if(builder, "body", "result");
  make_if(builder, "body", "other_result");
  builder.MakeNode("Identity", {"result"}, {"dependent"});
  builder.MakeNode("Abs", {"x"}, {"independent"});
  builder.MakeOutput("dependent");

  for (auto *scope : {&builder, &body, &nested, &function}) {
    auto &shapes = const_cast<core::shapes::ShapesContext &>(scope->Shapes());
    shapes.set_events_enabled(true);
    shapes.ClearEvents();
  }
  builder.SetOpsetVersion("local", 2);

  const auto computations = [](const core::builder::GraphBuilder &scope) {
    std::vector<std::string> result;
    for (const auto &event : scope.Shapes().Events()) {
      if (event.action == core::shapes::ShapeEventAction::kComputeNode &&
          event.subgraph_node_index == -1) {
        result.push_back(event.op_type);
      }
    }
    return result;
  };
  EXPECT_EQ(computations(nested), (std::vector<std::string>{"F"}));
  EXPECT_EQ(computations(body), (std::vector<std::string>{"If"}));
  EXPECT_EQ(computations(builder), (std::vector<std::string>{"If", "If", "Identity"}));
  EXPECT_TRUE(computations(function).empty());
  EXPECT_EQ(function.OpsetVersion("local"), 1);
  EXPECT_EQ(builder.GetShape("dependent").Shape(), MakeShape({2, 3}));
  for (auto *scope : {&builder, &body, &nested}) {
    EXPECT_EQ(scope->OpsetVersion("local"), 2);
    EXPECT_EQ(scope->Shapes().OpsetVersion("local"), 2);
    const_cast<core::shapes::ShapesContext &>(scope->Shapes()).ClearEvents();
  }
  builder.SetOpsetVersion("unused", 1);
  for (auto *scope : {&builder, &body, &nested}) {
    EXPECT_TRUE(computations(*scope).empty());
    EXPECT_EQ(scope->OpsetVersion("unused"), 1);
  }
}

TEST(GraphBuilder, SetOpsetVersionInvalidatesChangedAndCapturedByteSizes) {
  for (bool symbolic : {false, true}) {
    core::builder::GraphBuilder builder("g", {}, {{"", 18}, {"versioned", 1}});
    const core::symbolic::SymDim extent =
        symbolic ? core::symbolic::SymDim("N") : core::symbolic::SymDim(4);
    const core::symbolic::SymShape fixed_shape{extent, core::symbolic::SymDim(1)};
    core::shapes::RegisterComputeShapeFn(
        "versioned", "Resize", [extent](core::shapes::ShapesContext &ctx, const NodeProto &node) {
          const int version = ctx.OpsetVersion("versioned");
          ctx.Set(node.output(0),
                  core::symbolic::SymTensor(nullptr,
                                            version == 3 ? core::symbolic::TensorType::kDouble
                                                         : core::symbolic::TensorType::kFloat,
                                            {extent, core::symbolic::SymDim(version)}));
        });
    core::shapes::RegisterComputeShapeFn(
        "versioned", "Fixed",
        [fixed_shape](core::shapes::ShapesContext &ctx, const NodeProto &node) {
          ctx.Set(node.output(0), core::symbolic::SymTensor(
                                      nullptr, core::symbolic::TensorType::kFloat, fixed_shape));
        });
    // Unlike Identity (a view sharing its input buffer), Pass allocates its output.
    core::shapes::RegisterComputeShapeFn(
        "versioned", "Pass", [](core::shapes::ShapesContext &ctx, const NodeProto &node) {
          ctx.Set(node.output(0), core::symbolic::SymTensor(ctx.Get(node.input(0))));
        });
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, fixed_shape);
    builder.MakeNode("Resize", {"x"}, {"changing"}, "versioned");
    auto &body = builder.MakeSubgraph("body");
    body.MakeNode("Pass", {"changing"}, {"captured"}, "versioned");
    body.MakeNode("Fixed", {"captured"}, {"body_result"}, "versioned");
    body.MakeOutput("body_result");
    builder.MakeNode("Fixed", {"changing"}, {"result"}, "versioned");
    builder.MakeOutput("result");
    ASSERT_EQ(builder.Compute().NodeReuse(1).size(), 1u);
    ASSERT_EQ(body.Compute().NodeReuse(1).size(), 1u);
    builder.ToGraph();
    const auto previous_memory = builder.Compute().Memory();

    for (int version : {2, 3, 1}) {
      builder.SetOpsetVersion("versioned", version);
      EXPECT_TRUE(builder.Compute().Memory().empty());
      EXPECT_TRUE(body.Compute().Memory().empty());
      EXPECT_EQ(body.GetShape("changing"), builder.GetShape("changing"));
      EXPECT_EQ(body.GetShape("captured").Shape(), builder.GetShape("changing").Shape());
      for (auto *scope : {&builder, &body}) {
        core::compute::ComputeContext expected;
        const GraphProto graph = scope->ToGraph();
        const auto tags = expected.ComputeValueAndNodeTags(graph);
        ComputeReferenceMemory(expected, graph, *scope, tags.first);
        EXPECT_EQ(scope->Compute().Reuse(), expected.Reuse());
        EXPECT_EQ(ProfileBuilderMemory(*scope, graph).Memory(), expected.Memory());
        if (symbolic && version != 1) {
          EXPECT_TRUE(scope->Compute().NodeReuse(1).empty());
        }
      }
      if (version == 2) {
        EXPECT_NE(builder.Compute().Memory(), previous_memory);
      }
    }
  }
}

TEST(GraphBuilder, SetOpsetVersionRefreshesShapesWithoutComputingScratch) {
  const auto peak_calls = std::make_shared<std::size_t>(0);
  core::shapes::RegisterComputePeakMemoryFn(
      "opset_batch_test", "Probe", core::symbolic::Device::kCPU,
      [peak_calls](core::symbolic::Device, const NodeProto &,
                   const std::vector<core::symbolic::SymShape> &) {
        ++*peak_calls;
        return 0;
      });
  core::builder::GraphBuilder builder("g", {}, {{"opset_batch_test", 1}});
  core::shapes::RegisterComputeShapeFn(
      "opset_batch_test", "Probe", [](core::shapes::ShapesContext &ctx, const NodeProto &node) {
        ctx.Set(node.output(0), core::symbolic::SymTensor(ctx.Get(node.input(0))));
      });
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({4}));
  std::string previous = "x";
  for (int i = 0; i < 64; ++i) {
    previous = builder.MakeNode("Probe", {previous}, {}, "opset_batch_test")[0];
  }
  builder.MakeOutput(previous);
  ModelProto model;
  model.add_opset("opset_batch_test", 1);
  *model.mutable_graph() = builder.BuildGraph();
  for (const auto &node : model.graph().node()) {
    auto *value = model.mutable_graph()->add_value_info();
    *value = model.graph().input(0);
    value->set_name(node.output(0));
  }
  builder = core::builder::GraphBuilder(model, {});
  *peak_calls = 0;

  builder.SetOpsetVersion("opset_batch_test", 2);

  EXPECT_EQ(*peak_calls, 0u);
  core::compute::ComputeContext expected;
  const GraphProto graph = builder.BuildGraph();
  const auto tags = expected.ComputeValueAndNodeTags(graph);
  expected.ComputeInPlaceReuseGraph(graph, builder.Shapes(), false, tags.first);
  EXPECT_EQ(builder.Compute().Reuse(), expected.Reuse());
  EXPECT_TRUE(builder.Compute().Memory().empty());
  builder.SetOpsetVersion("opset_batch_test", 2);
  EXPECT_EQ(*peak_calls, 0u);
  expected.RefreshNodes(graph.node(), {{0, {"x"}}}, builder.Shapes(), {},
                        core::symbolic::Device::kCPU);
  EXPECT_EQ(*peak_calls, 0u);
  builder.ToGraph();
  EXPECT_EQ(*peak_calls, builder.Nodes().size());
  EXPECT_EQ(ProfileBuilderMemory(builder, graph).Memory(), expected.Memory());
}

TEST(GraphBuilder, SetOpsetVersionReplacesOnlyAffectedShapeConstraints) {
  core::shapes::RegisterComputeShapeFn(
      "opset_constraint_test", "Grow", [](core::shapes::ShapesContext &ctx, const NodeProto &node) {
        const int version = ctx.OpsetVersion("opset_constraint_test");
        ctx.Set(node.output(0),
                core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                          MakeShape({4, version})));
        ctx.AddConstraint("version_axis", std::to_string(version));
      });
  core::builder::GraphBuilder builder("g", SchemaLookup(),
                                      {{"", 18}, {"opset_constraint_test", 1}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({4, 1}));
  builder.MakeInput("stable", core::symbolic::TensorType::kFloat, MakeShape({5}));
  builder.MakeInput("cond", core::symbolic::TensorType::kBool, MakeShape({}));
  builder.MakeNode("NonZero", {"stable"}, {"unrelated"});
  builder.MakeNode("Grow", {"x"}, {"changing"}, "opset_constraint_test");
  builder.MakeNode("NonZero", {"changing"}, {"nonzero"});
  auto &body = builder.MakeSubgraph("body");
  body.MakeNode("Identity", {"changing"}, {"body_result"});
  body.MakeNode("NonZero", {"changing"}, {"body_nonzero"});
  body.MakeOutput("body_result");
  auto &otherwise = builder.MakeSubgraph("otherwise");
  otherwise.MakeNode("Identity", {"x"}, {"else_result"});
  otherwise.MakeOutput("else_result");
  utils::RepeatedProtoField<AttributeProto> attributes;
  for (const auto &[name, branch] :
       {std::pair{"then_branch_ref", "body"}, std::pair{"else_branch_ref", "otherwise"}}) {
    auto &attribute = attributes.add();
    attribute.set_name(name);
    attribute.set_type(AttributeProto::STRING);
    attribute.set_s(branch);
  }
  builder.MakeNode("If", {"cond"}, {"result"}, "", "", attributes);
  builder.MakeOutput("result");
  ASSERT_TRUE(builder.Shapes().HasLessEqualConstraint("NonZero_nonzero_nnz", "4"));

  for (int version : {2, 3, 1}) {
    builder.SetOpsetVersion("opset_constraint_test", version);
    core::shapes::ShapesContext fresh;
    fresh.SetOpsetVersion("", 18);
    fresh.SetOpsetVersion("opset_constraint_test", version);
    fresh.ComputeShapeGraph(builder.BuildGraph());
    EXPECT_EQ(builder.Shapes().Constraints(), fresh.Constraints());
    EXPECT_EQ(builder.Shapes().LessEqualConstraints(), fresh.LessEqualConstraints());
    EXPECT_TRUE(builder.Shapes().HasLessEqualConstraint("NonZero_unrelated_nnz", "5"));
    EXPECT_TRUE(builder.Shapes().HasLessEqualConstraint("NonZero_nonzero_nnz",
                                                        std::to_string(4 * version)));
    EXPECT_TRUE(body.Shapes().HasLessEqualConstraint("NonZero_body_nonzero_nnz",
                                                     std::to_string(4 * version)));
    EXPECT_EQ(body.Shapes().LessEqualConstraintsSize(), 1u);
    if (version == 1) {
      EXPECT_FALSE(builder.Shapes().HasLessEqualConstraint("If_result_d1", "3"));
    } else {
      EXPECT_FALSE(builder.Shapes().HasLessEqualConstraint("NonZero_nonzero_nnz", "4"));
      EXPECT_TRUE(builder.Shapes().HasLessEqualConstraint("If_result_d1", std::to_string(version)));
    }
  }
}

TEST(GraphBuilder, MakeNodeMaintainsTagsAndReuseIncrementally) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  const std::vector<std::string> shape_out = builder.MakeNode("Shape", {"x"});
  ASSERT_EQ(shape_out.size(), 1u);

  // The value / node tags ("shape_tag") are kept up to date as nodes are added:
  // the output of Shape carries the "shape" tag right after MakeNode.
  const auto &value_tags = builder.Compute().ValueTags();
  auto it = value_tags.find(shape_out[0]);
  ASSERT_NE(it, value_tags.end());
  EXPECT_EQ(it->second, "shape");

  // In-place reuse is also computed incrementally: one entry per node so far.
  EXPECT_EQ(builder.Compute().Size(), builder.Nodes().size());

  const std::vector<std::string> abs_out = builder.MakeNode("Abs", {"x"});
  ASSERT_EQ(abs_out.size(), 1u);
  EXPECT_EQ(builder.Compute().Size(), builder.Nodes().size());
}

TEST(GraphBuilder, LaterConsumerRevokesEarlierIncrementalReuse) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Abs", {"x"}, {"intermediate"});
  builder.MakeNode("Abs", {"intermediate"}, {"first"});
  ASSERT_EQ(builder.Compute().NodeReuse(1).size(), 1u);

  builder.MakeNode("Abs", {"intermediate"}, {"second"});
  EXPECT_TRUE(builder.Compute().NodeReuse(1).empty());
  builder.MakeOutput("first");
  builder.MakeOutput("second");
  core::compute::ComputeContext expected;
  expected.ComputeInPlaceReuseGraph(builder.BuildGraph(), builder.Shapes());
  EXPECT_EQ(builder.Compute().Reuse().size(), expected.Reuse().size());
  EXPECT_EQ(builder.Compute().NodeReuse(1).size(), expected.NodeReuse(1).size());
  const auto graph = builder.ToGraph();
  EXPECT_EQ(builder.Compute().Reuse().size(), graph.node().size());
  EXPECT_TRUE(builder.Compute().NodeReuse(1).empty());
}

TEST(GraphBuilder, UnusedShapeOutputReleaseMovesToConsumerAndRespectsGraphOutput) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Abs", {"x"}, {"data"});
  builder.MakeNode("Shape", {"data"}, {"dimensions"});
  EXPECT_EQ(builder.Compute().NodeReleaseAfterShapeTagged(1),
            (std::vector<std::string>{"dimensions"}));

  builder.MakeNode("Reshape", {"data", "dimensions"}, {"result"});
  EXPECT_TRUE(builder.Compute().NodeReleaseAfterShapeTagged(1).empty());
  EXPECT_EQ(builder.Compute().NodeReleaseAfterShapeTagged(2),
            (std::vector<std::string>{"dimensions"}));
  core::compute::ComputeContext before_output;
  before_output.ComputeInPlaceReuseGraph(builder.BuildGraph(), builder.Shapes(), false,
                                         builder.Compute().ValueTags());
  EXPECT_TRUE(builder.Compute().Memory().empty());
  EXPECT_EQ(builder.Compute().Reuse(), before_output.Reuse());
  EXPECT_EQ(builder.Compute().ReleaseAfterShapeTagged(), before_output.ReleaseAfterShapeTagged());
  builder.MakeOutput("dimensions");
  EXPECT_TRUE(builder.Compute().NodeReleaseAfterShapeTagged(1).empty());
  EXPECT_TRUE(builder.Compute().NodeReleaseAfterShapeTagged(2).empty());

  core::compute::ComputeContext expected;
  const GraphProto graph = builder.ToGraph();
  const auto tags = expected.ComputeValueAndNodeTags(graph);
  ComputeReferenceMemory(expected, graph, builder, tags.first);
  EXPECT_EQ(builder.Compute().ReleaseAfterShapeTagged(), expected.ReleaseAfterShapeTagged());
  EXPECT_EQ(ProfileBuilderMemory(builder, graph).Memory(), expected.Memory());
}

TEST(GraphBuilder, RemovingLastConsumerMovesReleaseBackToProducer) {
  for (const bool reindex : {false, true}) {
    SCOPED_TRACE(reindex);
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({1}));
    builder.MakeInput("D", core::symbolic::TensorType::kInt64, MakeShape({1}));
    builder.MakeNode("Shape", {"X"}, {"S"});
    builder.MakeNode("Identity", {"S"}, {"Y"});
    builder.MakeOutput("Y");
    auto &ctx = const_cast<core::compute::ComputeContext &>(builder.Compute());
    EXPECT_EQ(ctx.NodeReleaseAfterShapeTagged(1), (std::vector<std::string>{"S"}));

    GraphProto graph = builder.BuildGraph();
    *graph.mutable_node(1)->mutable_input(0) = "D";
    if (reindex) {
      ctx.UpdateNodes(graph.node(), {0, 1}, {{"X"}, {"D"}}, {}, core::symbolic::Device::kCPU);
    } else {
      ctx.RefreshNodes(graph.node(), {{1, {"D"}}}, ctx.Shapes(), {}, core::symbolic::Device::kCPU);
    }
    EXPECT_TRUE(ctx.Memory().empty());
    ctx.RefreshIncrementalMemory(graph.node(), ctx.Shapes(), core::symbolic::Device::kCPU);
    EXPECT_EQ(ctx.NodeReleaseAfterShapeTagged(0), (std::vector<std::string>{"S"}));
    EXPECT_TRUE(ctx.NodeReleaseAfterShapeTagged(1).empty());

    core::compute::ComputeContext expected;
    expected.ComputeInPlaceReuseGraph(graph, ctx.Shapes(), false, ctx.ValueTags());
    EXPECT_EQ(ctx.Memory(), expected.Memory());
    EXPECT_EQ(ctx.Reuse(), expected.Reuse());
  }
}

TEST(GraphBuilder, RepeatedInputsHaveOneReleaseAnnotation) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Abs", {"x"}, {"intermediate"});
  builder.MakeNode("Add", {"intermediate", "intermediate"}, {"result"});
  builder.MakeOutput("result");
  const GraphProto graph = builder.ToGraph();
  const auto release = std::find_if(
      graph.node(1).metadata_props().begin(), graph.node(1).metadata_props().end(),
      [](const auto &entry) { return entry.key() == core::compute::kReleaseAfterMetadataKey; });
  ASSERT_NE(release, graph.node(1).metadata_props().end());
  EXPECT_EQ(release->value(), "intermediate");
}

TEST(GraphBuilder, ExportClearsStaleLifetimeNameEncoding) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Abs", {"x"}, {"result"});
  builder.MakeOutput("result");
  ModelProto model = builder.ToModel();
  model.mutable_graph()->mutable_node(0)->add_metadata(
      core::compute::kLifetimeNamesEncodingMetadataKey, "unknown");

  core::builder::GraphBuilder copy(model, SchemaLookup());
  const GraphProto graph = copy.ToGraph();
  for (const auto &entry : graph.node(0).metadata_props()) {
    EXPECT_NE(entry.key(), core::compute::kLifetimeNamesEncodingMetadataKey);
  }
}

TEST(GraphBuilder, OutputDeclaredAfterNodesRevokesIncrementalReuse) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Abs", {"x"}, {"intermediate"});
  builder.MakeNode("Abs", {"intermediate"}, {"result"});
  ASSERT_EQ(builder.Compute().NodeReuse(1).size(), 1u);

  builder.MakeOutput("intermediate");
  EXPECT_TRUE(builder.Compute().NodeReuse(1).empty());
  builder.MakeOutput("result");
  core::compute::ComputeContext expected;
  expected.ComputeInPlaceReuseGraph(builder.BuildGraph(), builder.Shapes());
  EXPECT_EQ(builder.Compute().NodeReuse(1).size(), expected.NodeReuse(1).size());
}

TEST(GraphBuilder, DeclaredOutputShapeUpdatesMetadataImmediately) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("custom", 1);
  builder.MakeNode("Unknown", {}, {"intermediate"}, "custom");
  builder.MakeNode("Abs", {"intermediate"}, {"result"});
  EXPECT_FALSE(builder.HasShape("intermediate"));
  EXPECT_FALSE(builder.HasShape("result"));

  ValueInfoProto output;
  output.set_name("intermediate");
  auto *tensor = output.mutable_type()->mutable_tensor_type();
  tensor->set_elem_type(TensorProto::DataType::FLOAT);
  tensor->mutable_shape()->add_dim()->set_dim_value(2);
  tensor->mutable_shape()->add_dim()->set_dim_value(3);
  builder.MakeOutput(output);

  ASSERT_TRUE(builder.HasShape("intermediate"));
  EXPECT_EQ(builder.GetShape("intermediate").Shape(), MakeShape({2, 3}));
  ASSERT_TRUE(builder.HasShape("result"));
  EXPECT_EQ(builder.GetShape("result").Shape(), MakeShape({2, 3}));
  EXPECT_TRUE(builder.Compute().Memory().empty());
  builder.ToGraph();
  EXPECT_TRUE(builder.Compute().Memory().empty());
  EXPECT_EQ(builder.Compute().PeakMemory().size(), 2u);
}

TEST(GraphBuilder, ConflictingTypedOutputAfterInferenceIsRejectedBeforeMutation) {
  for (int conflict = 0; conflict < 6; ++conflict) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
    builder.MakeNode("Abs", {"x"}, {"z"});

    ValueInfoProto output;
    output.set_name("z");
    auto *tensor = output.mutable_type()->mutable_tensor_type();
    tensor->set_elem_type(conflict < 2 ? TensorProto::INT64 : TensorProto::FLOAT);
    if (conflict == 5) {
      tensor->mutable_shape();
    } else if (conflict != 1) {
      tensor->mutable_shape()->add_dim()->set_dim_value(conflict == 2 ? 4 : 2);
      if (conflict != 3) {
        tensor->mutable_shape()->add_dim()->set_dim_value(conflict == 4 ? 5 : 3);
      }
    }
    EXPECT_THROW(builder.MakeOutput(output), core::builder::BuilderError) << conflict;
    EXPECT_TRUE(builder.Outputs().empty());
    EXPECT_TRUE(builder.BuildGraph().output().empty());
    EXPECT_EQ(builder.GetShape("z").Dtype(), core::symbolic::TensorType::kFloat);
    EXPECT_EQ(builder.GetShape("z").Shape(), MakeShape({2, 3}));

    builder.MakeOutput("z", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
    const auto expected = builder.Outputs()[0];
    EXPECT_THROW(builder.MakeOutput(output), core::builder::BuilderError) << conflict;
    ASSERT_EQ(builder.Outputs().size(), 1u);
    EXPECT_TRUE(builder.Outputs()[0].Equals(expected));
    EXPECT_TRUE(builder.BuildGraph().output(0).type().Equals(expected.type()));
    EXPECT_TRUE(builder.ToModel().graph().output(0).type().Equals(expected.type()));
  }
}

TEST(GraphBuilder, CompatibleTypedOutputAfterInferenceKeepsPublicViewsCoherent) {
  for (int inference = 0; inference < 3; ++inference) {
    for (int declaration = 0; declaration < 5; ++declaration) {
      core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
      core::symbolic::SymShape shape = MakeShape({2, 3});
      if (inference != 0) {
        shape[0] = core::symbolic::SymDim(inference == 1 ? "batch" : "");
      }
      builder.MakeInput("x", core::symbolic::TensorType::kFloat, shape);
      builder.MakeNode("Abs", {"x"}, {"z"});

      ValueInfoProto output;
      output.set_name("z");
      output.set_doc_string("declared output");
      auto *tensor = output.mutable_type()->mutable_tensor_type();
      tensor->set_elem_type(declaration == 4 ? TensorProto::UNDEFINED : TensorProto::FLOAT);
      if (declaration != 3) {
        auto *dim = tensor->mutable_shape()->add_dim();
        if (declaration == 1) {
          dim->set_dim_param("declared_batch");
        } else if (declaration != 2) {
          dim->set_dim_value(2);
        }
        tensor->mutable_shape()->add_dim()->set_dim_value(3);
      }
      builder.MakeOutput(output);

      EXPECT_EQ(builder.GetShape("z").Dtype(), core::symbolic::TensorType::kFloat);
      EXPECT_EQ(builder.GetShape("z").Shape(), shape);
      ValueInfoProto inferred;
      ASSERT_TRUE(core::symbolic::SymTensorToValueInfo(builder.GetShape("z"), inferred));
      ASSERT_EQ(builder.Outputs().size(), 1u);
      EXPECT_EQ(builder.Outputs()[0].doc_string().value(), "declared output");
      EXPECT_TRUE(builder.Outputs()[0].type().Equals(inferred.type()));
      EXPECT_TRUE(builder.BuildGraph().output(0).type().Equals(inferred.type()));
      EXPECT_TRUE(builder.ToModel().graph().output(0).type().Equals(inferred.type()));
    }
  }
}

TEST(GraphBuilder, TypedOutputRefinesUndefinedDtypeAndOnlyAffectedConsumers) {
  for (bool declare_shape : {false, true}) {
    for (auto dtype : {TensorProto::FLOAT, TensorProto::DOUBLE}) {
      core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
      ValueInfoProto input;
      input.set_name("x");
      auto *input_shape = input.mutable_type()->mutable_tensor_type()->mutable_shape();
      input_shape->add_dim()->set_dim_value(2);
      input_shape->add_dim()->set_dim_value(3);
      builder.MakeInput(input);
      builder.MakeInput("other", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
      builder.MakeNode("Abs", {"x"}, {"z"});
      builder.MakeNode("Identity", {"z"}, {"result"});
      builder.MakeNode("Abs", {"other"}, {"independent"});
      ASSERT_EQ(builder.GetShape("z").Dtype(), core::symbolic::TensorType::kUndefined);
      ValueInfoProto result = input;
      result.set_name("result");
      builder.MakeOutput(result);

      ValueInfoProto output;
      output.set_name("z");
      output.set_doc_string("declared output");
      output.mutable_type()->mutable_tensor_type()->set_elem_type(dtype);
      if (declare_shape) {
        *output.mutable_type()->mutable_tensor_type()->mutable_shape() = *input_shape;
      }
      auto &shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
      shapes.set_events_enabled(true);
      shapes.ClearEvents();
      ValueInfoProto incompatible = output;
      auto *incompatible_shape =
          incompatible.mutable_type()->mutable_tensor_type()->mutable_shape();
      *incompatible_shape = *input_shape;
      incompatible_shape->mutable_dim(0)->set_dim_value(4);
      const auto memory = builder.Compute().Memory();
      EXPECT_THROW(builder.MakeOutput(incompatible), core::builder::BuilderError);
      incompatible = output;
      incompatible.mutable_type()->mutable_tensor_type()->set_elem_type(
          static_cast<TensorProto::DataType>(999));
      EXPECT_THROW(builder.MakeOutput(incompatible), core::builder::BuilderError);
      EXPECT_TRUE(shapes.Events().empty());
      EXPECT_EQ(builder.Outputs().size(), 1u);
      EXPECT_EQ(builder.GetShape("z").Dtype(), core::symbolic::TensorType::kUndefined);
      EXPECT_EQ(builder.Compute().Memory(), memory);
      builder.MakeOutput(output);

      std::vector<std::string> computed;
      for (const auto &event : shapes.Events()) {
        if (event.action == core::shapes::ShapeEventAction::kComputeNode) {
          computed.push_back(event.op_type);
        }
      }
      EXPECT_EQ(computed, (std::vector<std::string>{"Identity"}));
      EXPECT_EQ(builder.GetShape("x").Dtype(), core::symbolic::TensorType::kUndefined);
      for (int refresh : {0, 1, 2}) {
        SCOPED_TRACE(refresh);
        if (refresh == 1) {
          builder.SetOpsetVersion("", 27);
        } else if (refresh == 2) {
          builder.RemoveUnusedNodes();
          EXPECT_EQ(builder.RemoveUnusedNodes(), 0u);
        }
        const GraphProto graph = builder.ToGraph();
        const ModelProto model = builder.ToModel();
        ASSERT_EQ(builder.Outputs().size(), 2u);
        EXPECT_EQ(builder.Outputs()[1].doc_string().value(), "declared output");
        for (std::size_t i = 0; i < builder.Outputs().size(); ++i) {
          const auto &name = builder.Outputs()[i].name().value();
          EXPECT_EQ(builder.GetShape(name).Dtype(), core::symbolic::DataTypeToTensorType(dtype));
          EXPECT_EQ(builder.GetShape(name).Shape(), MakeShape({2, 3}));
          ValueInfoProto inferred;
          ASSERT_TRUE(core::symbolic::SymTensorToValueInfo(builder.GetShape(name), inferred));
          EXPECT_TRUE(builder.Outputs()[i].type().Equals(inferred.type()));
          EXPECT_TRUE(graph.output(i).type().Equals(inferred.type()));
          EXPECT_TRUE(model.graph().output(i).type().Equals(inferred.type()));
        }
        core::compute::ComputeContext expected;
        const auto tags = expected.ComputeValueAndNodeTags(graph);
        ComputeReferenceMemory(expected, graph, builder, tags.first);
        EXPECT_EQ(builder.Compute().Reuse(), expected.Reuse());
        EXPECT_EQ(ProfileBuilderMemory(builder, graph).Memory(), expected.Memory());
      }
    }
  }
}

TEST(GraphBuilder, InputOutputDtypeRefinementPrecedesRebuiltConsumers) {
  for (auto dtype : {core::symbolic::TensorType::kFloat, core::symbolic::TensorType::kDouble}) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    ValueInfoProto input;
    input.set_name("x");
    auto *shape = input.mutable_type()->mutable_tensor_type()->mutable_shape();
    shape->add_dim()->set_dim_value(2);
    shape->add_dim()->set_dim_value(3);
    builder.MakeInput(input);
    builder.MakeNode("Abs", {"x"}, {"z"});
    builder.MakeOutput("z");
    builder.MakeOutput("x", dtype, MakeShape({2, 3}));

    for (bool rebuild : {false, true}) {
      if (rebuild) {
        EXPECT_EQ(builder.RemoveUnusedNodes(), 0u);
      }
      EXPECT_FALSE(builder.Outputs()[0].has_type());
      EXPECT_EQ(builder.GetShape("x").Dtype(), dtype);
      EXPECT_EQ(builder.GetShape("z").Dtype(), dtype);
      EXPECT_EQ(builder.GetShape("z").Shape(), MakeShape({2, 3}));
      const GraphProto graph = builder.ToGraph();
      core::compute::ComputeContext expected;
      const auto tags = expected.ComputeValueAndNodeTags(graph);
      core::shapes::ShapesContext expected_shapes;
      expected_shapes.Set("x", core::symbolic::SymTensor(nullptr, dtype, MakeShape({2, 3})));
      expected_shapes.Set("z", core::symbolic::SymTensor(nullptr, dtype, MakeShape({2, 3})));
      expected.ComputeInPlaceReuseGraph(graph, expected_shapes, false, tags.first);
      expected.ComputePeakMemory(graph, builder.device());
      EXPECT_EQ(builder.Compute().Reuse(), expected.Reuse());
      EXPECT_EQ(ProfileBuilderMemory(builder, graph).Memory(), expected.Memory());
      EXPECT_EQ(builder.Compute().PeakMemory(), expected.PeakMemory());
    }
  }
}

TEST(GraphBuilder, ImportsSequenceAtOutputWithUnknownElementRank) {
  ModelProto model;
  model.set_ir_version(10);
  model.add_opset("", 18);
  GraphProto *graph = model.mutable_graph();
  graph->set_name("sequence_at");
  auto *sequence = graph->add_input();
  sequence->set_name("s");
  sequence->mutable_type()
      ->mutable_sequence_type()
      ->mutable_elem_type()
      ->mutable_tensor_type()
      ->set_elem_type(TensorProto::FLOAT);
  auto *position = graph->add_input();
  position->set_name("p");
  auto *position_type = position->mutable_type()->mutable_tensor_type();
  position_type->set_elem_type(TensorProto::INT64);
  position_type->mutable_shape();
  graph->add_node(MakeNode("SequenceAt", {"s", "p"}, {"z"}));
  graph->add_node(MakeNode("Identity", {"z"}, {"result"}));
  for (const char *name : {"z", "result"}) {
    auto *output = graph->add_output();
    output->set_name(name);
    auto *tensor = output->mutable_type()->mutable_tensor_type();
    tensor->set_elem_type(TensorProto::FLOAT);
    tensor->mutable_shape()->add_dim()->set_dim_value(2);
    tensor->mutable_shape()->add_dim()->set_dim_value(3);
  }

  core::builder::GraphBuilder builder(model, SchemaLookup());
  for (bool refresh : {false, true}) {
    if (refresh) {
      builder.SetOpsetVersion("", 17);
      EXPECT_EQ(builder.RemoveUnusedNodes(), 0u);
    }
    for (std::size_t i = 0; i < builder.Outputs().size(); ++i) {
      const auto &name = builder.Outputs()[i].name().value();
      EXPECT_EQ(builder.GetShape(name).Dtype(), core::symbolic::TensorType::kFloat);
      EXPECT_EQ(builder.GetShape(name).Shape(), MakeShape({2, 3}));
      EXPECT_TRUE(builder.Outputs()[i].type().Equals(graph->output(i).type()));
      EXPECT_TRUE(builder.BuildGraph().output(i).type().Equals(graph->output(i).type()));
      EXPECT_TRUE(builder.ToModel().graph().output(i).type().Equals(graph->output(i).type()));
    }
  }
}

TEST(GraphBuilder, SequenceAtUnknownRankStillValidatesDtypeAndKnownScalars) {
  core::builder::GraphBuilder builder("sequence_at", SchemaLookup(), {{"", 18}});
  ValueInfoProto sequence;
  sequence.set_name("s");
  sequence.mutable_type()
      ->mutable_sequence_type()
      ->mutable_elem_type()
      ->mutable_tensor_type()
      ->set_elem_type(TensorProto::FLOAT);
  builder.MakeInput(sequence);
  builder.MakeInput("p", core::symbolic::TensorType::kInt64, MakeShape({}));
  builder.MakeNode("SequenceAt", {"s", "p"}, {"z"});
  EXPECT_THROW(builder.MakeOutput("z", core::symbolic::TensorType::kDouble, MakeShape({2, 3})),
               core::builder::BuilderError);
  EXPECT_TRUE(builder.Outputs().empty());
  builder.MakeInput("scalar", core::symbolic::TensorType::kFloat, MakeShape({}));
  builder.MakeNode("SequenceConstruct", {"scalar"}, {"scalar_sequence"});
  builder.MakeNode("SequenceAt", {"scalar_sequence", "p"}, {"scalar_result"});
  EXPECT_THROW(
      builder.MakeOutput("scalar_result", core::symbolic::TensorType::kFloat, MakeShape({2, 3})),
      core::builder::BuilderError);
  EXPECT_TRUE(builder.Outputs().empty());

  sequence.set_name("scalar_input_sequence");
  sequence.mutable_type()
      ->mutable_sequence_type()
      ->mutable_elem_type()
      ->mutable_tensor_type()
      ->mutable_shape();
  builder.MakeInput(sequence);
  builder.MakeNode("SequenceAt", {"scalar_input_sequence", "p"}, {"input_scalar_result"});
  EXPECT_EQ(builder.GetShape("input_scalar_result").Shape().Rank(), 0u);
  EXPECT_THROW(builder.MakeOutput("input_scalar_result", core::symbolic::TensorType::kFloat,
                                  MakeShape({2, 3})),
               core::builder::BuilderError);
  EXPECT_TRUE(builder.Outputs().empty());
  builder.MakeOutput("input_scalar_result", core::symbolic::TensorType::kFloat, MakeShape({}));
  builder.RemoveUnusedNodes();
  EXPECT_EQ(builder.GetShape("input_scalar_result").Shape().Rank(), 0u);
  core::builder::GraphBuilder imported(builder.ToModel(), SchemaLookup());
  EXPECT_EQ(imported.GetShape("input_scalar_result").Shape().Rank(), 0u);
}

TEST(GraphBuilder, SequenceAtAnonymousOutputDimensionsSurviveImportAndRebuilding) {
  for (bool import_output : {false, true}) {
    ModelProto model;
    model.set_ir_version(10);
    model.add_opset("", 18);
    auto *graph = model.mutable_graph();
    graph->set_name("anonymous_output");
    auto *sequence = graph->add_input();
    sequence->set_name("s");
    sequence->mutable_type()
        ->mutable_sequence_type()
        ->mutable_elem_type()
        ->mutable_tensor_type()
        ->set_elem_type(TensorProto::FLOAT);
    auto *position = graph->add_input();
    position->set_name("p");
    auto *position_type = position->mutable_type()->mutable_tensor_type();
    position_type->set_elem_type(TensorProto::INT64);
    position_type->mutable_shape();
    graph->add_node(MakeNode("SequenceAt", {"s", "p"}, {"z"}));
    graph->add_node(MakeNode("Identity", {"z"}, {"result"}));
    ValueInfoProto output;
    output.set_name("z");
    auto *tensor = output.mutable_type()->mutable_tensor_type();
    tensor->set_elem_type(TensorProto::FLOAT);
    tensor->mutable_shape()->add_dim();
    tensor->mutable_shape()->add_dim()->set_dim_value(3);
    if (import_output) {
      *graph->add_output() = output;
    }
    core::builder::GraphBuilder builder(model, SchemaLookup());
    if (!import_output) {
      builder.MakeOutput(output);
    }
    builder.MakeOutput("result");
    for (bool rebuild : {false, true}) {
      if (rebuild) {
        EXPECT_EQ(builder.RemoveUnusedNodes(), 0u);
      }
      for (const char *name : {"z", "result"}) {
        const auto &actual = builder.GetShape(name);
        EXPECT_EQ(actual.Dtype(), core::symbolic::TensorType::kFloat);
        ASSERT_EQ(actual.Shape().Rank(), 2u);
        EXPECT_EQ(actual.Shape()[0], core::symbolic::SymDim(""));
        EXPECT_EQ(actual.Shape()[1], core::symbolic::SymDim(3));
      }
      const auto exported = builder.ToModel();
      const auto &dimension = exported.graph().output(0).type().tensor_type().shape().dim(0);
      EXPECT_FALSE(dimension.has_dim_value());
      EXPECT_TRUE(dimension.has_dim_param());
      EXPECT_TRUE(dimension.dim_param().empty());
    }
  }
}

TEST(GraphBuilder, UnknownRankTensorConsumersKeepDtypeWithoutAnIntermediateDeclaration) {
  for (const std::string consumer : {"Identity", "Abs"}) {
    SCOPED_TRACE(consumer);
    core::builder::GraphBuilder builder("unknown_rank_consumer", SchemaLookup(), {{"", 18}});
    ValueInfoProto sequence;
    sequence.set_name("s");
    sequence.mutable_type()
        ->mutable_sequence_type()
        ->mutable_elem_type()
        ->mutable_tensor_type()
        ->set_elem_type(TensorProto::FLOAT);
    builder.MakeInput(sequence);
    builder.MakeInput("p", core::symbolic::TensorType::kInt64, MakeShape({}));
    builder.MakeNode("SequenceAt", {"s", "p"}, {"z"});
    builder.MakeNode(consumer, {"z"}, {"middle"});
    builder.MakeNode("Identity", {"middle"}, {"result"});
    const auto check = [&](const core::builder::GraphBuilder &actual) {
      for (const char *name : {"z", "middle", "result"}) {
        EXPECT_FALSE(actual.HasShape(name));
        ASSERT_TRUE(actual.Compute().Shapes().HasType(name));
        const auto &type = actual.Compute().Shapes().GetType(name);
        ASSERT_TRUE(type.has_tensor_type());
        EXPECT_EQ(type.tensor_type().elem_type(), TensorProto::FLOAT);
        EXPECT_FALSE(type.tensor_type().has_shape());
      }
    };
    const auto reject_conflict = [&] {
      const auto count = builder.Outputs().size();
      EXPECT_THROW(
          builder.MakeOutput("result", core::symbolic::TensorType::kDouble, MakeShape({2, 3})),
          core::builder::BuilderError);
      EXPECT_EQ(builder.Outputs().size(), count);
      check(builder);
    };
    check(builder);
    reject_conflict();
    builder.MakeOutput("result");
    builder.SetOpsetVersion("", 17);
    reject_conflict();
    EXPECT_EQ(builder.RemoveUnusedNodes(), 0u);
    reject_conflict();
    ModelProto exported = builder.ToModel();
    EXPECT_EQ(exported.graph().output(0).type().tensor_type().elem_type(), TensorProto::FLOAT);
    EXPECT_FALSE(exported.graph().output(0).type().tensor_type().has_shape());
    core::builder::GraphBuilder imported(exported, SchemaLookup());
    check(imported);
  }
}

TEST(GraphBuilder, TypedOutputRebuildDefersPersistentBindingValidationDuringImport) {
  ModelProto model;
  model.set_ir_version(10);
  model.add_opset("", 23);
  model.add_opset("custom", 1);
  GraphProto *graph = model.mutable_graph();
  graph->set_name("g");

  ValueInfoProto *past = graph->add_input();
  past->set_name("past");
  auto *past_tensor = past->mutable_type()->mutable_tensor_type();
  past_tensor->set_elem_type(TensorProto::DataType::FLOAT);
  past_tensor->mutable_shape()->add_dim()->set_dim_value(2);
  past_tensor->mutable_shape()->add_dim()->set_dim_value(3);

  graph->add_node(MakeNode("Unknown", {}, {"intermediate"}, "custom"));
  graph->add_node(MakeNode("Identity", {"past"}, {"present"}));

  ValueInfoProto *intermediate = graph->add_output();
  intermediate->set_name("intermediate");
  auto *intermediate_tensor = intermediate->mutable_type()->mutable_tensor_type();
  intermediate_tensor->set_elem_type(TensorProto::DataType::FLOAT);
  intermediate_tensor->mutable_shape()->add_dim()->set_dim_value(2);
  intermediate_tensor->mutable_shape()->add_dim()->set_dim_value(3);
  ValueInfoProto *present = graph->add_output();
  present->set_name("present");
  *present->mutable_type() = past->type();

  auto *binding = graph->add_persistent_bindings();
  binding->set_input_name("past");
  binding->set_output_name("present");

  core::builder::GraphBuilder builder(model, SchemaLookup());
  EXPECT_EQ(builder.BuildGraph().output().size(), 2u);
}

TEST(GraphBuilder, DeclaredOutputTagPropagatesToEarlierNodes) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Abs", {"x"}, {"intermediate"});
  builder.MakeNode("Abs", {"intermediate"}, {"result"});

  ValueInfoProto output;
  output.set_name("intermediate");
  auto *tag = output.add_metadata_props();
  tag->set_key(core::compute::kValueTagMetadataKey);
  tag->set_value("shape");
  builder.MakeOutput(output);
  EXPECT_EQ(builder.Compute().ValueTags().at("intermediate"), "shape");
  EXPECT_EQ(builder.Compute().NodeTag(1), "shape");
  EXPECT_EQ(builder.Compute().ValueTags().at("result"), "shape");
  core::compute::ComputeContext expected;
  const auto whole_graph = expected.ComputeValueAndNodeTags(builder.BuildGraph());
  EXPECT_EQ(builder.Compute().ValueTags(), whole_graph.first);
  EXPECT_EQ(builder.Compute().NodeTags(), whole_graph.second);
}

TEST(GraphBuilder, LateTagRefreshesReleaseWithoutDownstreamConsumers) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Abs", {"x"}, {"intermediate"});
  builder.MakeNode("Abs", {"intermediate"}, {"result"});
  EXPECT_TRUE(builder.Compute().NodeReleaseAfterShapeTagged(1).empty());

  auto &incremental = const_cast<core::compute::ComputeContext &>(builder.Compute());
  incremental.SeedValueTag("intermediate", "shape", builder.Nodes());
  EXPECT_EQ(incremental.NodeReleaseAfterShapeTagged(1),
            (std::vector<std::string>{"intermediate", "result"}));
}

TEST(GraphBuilder, RepeatedGraphExportPreservesMetadataAfterAppending) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Abs", {"x"}, {"intermediate"});
  builder.MakeNode("Abs", {"intermediate"}, {"first"});
  builder.MakeOutput("first");

  const GraphProto initial = builder.ToGraph();
  EXPECT_EQ(builder.ToGraph().SerializeAsString(), initial.SerializeAsString());

  builder.MakeNode("Abs", {"intermediate"}, {"second"});
  builder.MakeOutput("second");
  core::compute::ComputeContext expected;
  expected.ComputeInPlaceReuseGraph(builder.BuildGraph(), builder.Shapes());
  ASSERT_EQ(builder.Compute().Reuse().size(), expected.Reuse().size());
  EXPECT_EQ(builder.Compute().NodeReuse(1).size(), expected.NodeReuse(1).size());
  const GraphProto extended = builder.ToGraph();
  EXPECT_EQ(builder.ToGraph().SerializeAsString(), extended.SerializeAsString());
}

TEST(GraphBuilder, ExportComputesPeaksWithoutRefreshingDetailedMemory) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Abs", {"x"}, {"result"});
  builder.MakeOutput("result");

  const auto expect_exported_profiles = [&]() {
    EXPECT_TRUE(builder.Compute().Memory().empty());
    EXPECT_TRUE(builder.Compute().PeakMemory().empty());
    EXPECT_THROW(builder.Compute().NodeMemory(0), std::out_of_range);
    const GraphProto graph = builder.ToGraph();
    core::compute::ComputeContext expected;
    const auto tags = expected.ComputeValueAndNodeTags(graph);
    expected.ComputeInPlaceReuseGraph(graph, builder.Shapes(), false, tags.first);
    expected.ComputePeakMemory(graph, builder.device());
    EXPECT_TRUE(builder.Compute().Memory().empty());
    EXPECT_EQ(builder.Compute().PeakMemory(), expected.PeakMemory());
    EXPECT_EQ(ProfileBuilderMemory(builder, graph).Memory(), expected.Memory());
    EXPECT_EQ(builder.ToGraph().SerializeAsString(), graph.SerializeAsString());
    EXPECT_EQ(builder.Compute().Memory(), expected.Memory());
  };
  expect_exported_profiles();
  builder.MakeNode("Abs", {"result"}, {"extended"});
  builder.MakeOutput("extended");
  EXPECT_TRUE(builder.Compute().NodeReuse(1).empty());
  expect_exported_profiles();
  builder.set_device(core::symbolic::Device::kCPU);
  expect_exported_profiles();
}

TEST(GraphBuilder, IncrementalMetadataRejectsGraphInputOverwrite) {
  core::compute::ComputeContext compute;
  EXPECT_THROW(compute.SeedReuseInput("x", true, false, true), std::invalid_argument);
}

TEST(GraphBuilder, MemoryProfileOverflowIsReportedDuringExplicitAnalysis) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  const int64_t extent = std::numeric_limits<int64_t>::max() / 4 + 1;
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({extent}));
  builder.MakeNode("Abs", {"x"}, {"result"});
  builder.MakeOutput("result");
  EXPECT_TRUE(builder.Compute().Memory().empty());
  const GraphProto graph = builder.ToGraph();
  EXPECT_THROW(ProfileBuilderMemory(builder, graph), std::invalid_argument);
}

TEST(GraphBuilder, MaintainsLifetimesWithoutProfilingDuringMutations) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  const auto expect_whole_graph_metadata = [&]() {
    EXPECT_TRUE(builder.Compute().Memory().empty());
    EXPECT_TRUE(builder.Compute().PeakMemory().empty());
    const GraphProto graph = builder.ToGraph();
    core::compute::ComputeContext expected;
    const auto tags = expected.ComputeValueAndNodeTags(graph);
    ComputeReferenceMemory(expected, graph, builder, tags.first);
    EXPECT_EQ(builder.Compute().Reuse(), expected.Reuse());
    EXPECT_EQ(ProfileBuilderMemory(builder, graph).Memory(), expected.Memory());
  };

  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Abs", {"x"}, {"intermediate"});
  expect_whole_graph_metadata();
  builder.MakeNode("Abs", {"intermediate"}, {"first"});
  expect_whole_graph_metadata();
  builder.MakeNode("Abs", {"intermediate"}, {"second"});
  expect_whole_graph_metadata();
  builder.MakeOutput("intermediate");
  expect_whole_graph_metadata();
  builder.MakeInitializer(
      MakeInitializer<float>("late_weight", {2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}));
  expect_whole_graph_metadata();

  ValueInfoProto output;
  output.set_name("second");
  auto *tag = output.add_metadata_props();
  tag->set_key(core::compute::kValueTagMetadataKey);
  tag->set_value("shape");
  builder.MakeOutput(output);
  expect_whole_graph_metadata();
}

TEST(GraphBuilder, AdvancingKeptInitializerUpdatesOnlyItsLastUse) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInitializer(
      MakeInitializer<float>("weight", {2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}));
  builder.MakeNode("Add", {"x", "weight"}, {"first"});
  builder.MakeNode("Abs", {"first"}, {"middle"});
  builder.MakeNode("Add", {"middle", "weight"}, {"result"});
  builder.MakeOutput("result");

  const GraphProto graph = builder.ToGraph();
  core::compute::ComputeContext expected;
  const auto tags = expected.ComputeValueAndNodeTags(graph);
  ComputeReferenceMemory(expected, graph, builder, tags.first);
  EXPECT_EQ(builder.Compute().Reuse(), expected.Reuse());
  EXPECT_EQ(ProfileBuilderMemory(builder, graph).Memory(), expected.Memory());

  GraphProto annotated = graph;
  builder.Compute().WriteToGraph(annotated);
  const auto first_last_use = std::find_if(
      annotated.node()[0].metadata_props().begin(), annotated.node()[0].metadata_props().end(),
      [](const auto &entry) { return entry.key() == core::compute::kNotUsedAfterMetadataKey; });
  ASSERT_NE(first_last_use, annotated.node()[0].metadata_props().end());
  EXPECT_EQ(first_last_use->value(), "x");
  const auto final_last_use = std::find_if(
      annotated.node()[2].metadata_props().begin(), annotated.node()[2].metadata_props().end(),
      [](const auto &entry) { return entry.key() == core::compute::kNotUsedAfterMetadataKey; });
  ASSERT_NE(final_last_use, annotated.node()[2].metadata_props().end());
  EXPECT_EQ(final_last_use->value(), "weight");
}

TEST(GraphBuilder, DeferredExternalWeightsAndLateOutputsProfileOnlyAtExport) {
  onnx_shapes::RegisterShapeFunctions();
  for (const bool dependency_first : {false, true}) {
    for (const int64_t sequence : {-1, 0}) {
      SCOPED_TRACE(dependency_first);
      SCOPED_TRACE(sequence);
      core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 23}, {"custom", 1}});
      core::symbolic::SymShape shape;
      shape.PushBack(core::symbolic::SymDim("batch"));
      shape.PushBack(sequence < 0 ? core::symbolic::SymDim("sequence")
                                  : core::symbolic::SymDim(sequence));
      shape.PushBack(core::symbolic::SymDim(int64_t{8}));
      builder.MakeInput("x", core::symbolic::TensorType::kFloat, shape);
      const auto expect_reference = [&]() {
        const GraphProto graph = builder.BuildGraph();
        core::compute::ComputeContext expected;
        const auto tags = expected.ComputeValueAndNodeTags(graph);
        expected.ComputeInPlaceReuseGraph(graph, builder.Shapes(), false, tags.first);
        EXPECT_EQ(builder.Compute().Reuse(), expected.Reuse());
        EXPECT_EQ(builder.Compute().ReleaseAfterShapeTagged(), expected.ReleaseAfterShapeTagged());
        EXPECT_TRUE(builder.Compute().Memory().empty());
        EXPECT_TRUE(builder.Compute().PeakMemory().empty());
        GraphProto incremental = graph;
        GraphProto reference = graph;
        builder.Compute().WriteToMetadata(incremental);
        expected.WriteToMetadata(reference);
        EXPECT_EQ(incremental.SerializeAsString(), reference.SerializeAsString());
      };
      const auto append = [&](const NodeProto &node) {
        builder.ImportNode(node);
        expect_reference();
      };
      const auto transform = [&](const std::string &name) {
        builder.MakeExternalInitializer(name, core::symbolic::TensorType::kBfloat16, {8, 8},
                                        "#metadata-only", 0, 128);
        expect_reference();
        NodeProto cast = MakeNode("Cast", {name}, {name + "_float"});
        auto *to = cast.add_attribute();
        to->set_name("to");
        to->set_type(AttributeProto::INT);
        to->set_i(TensorProto::FLOAT);
        append(cast);
        append(MakeNode("Transpose", {name + "_float"}, {name + "_transposed"}));
      };
      transform("tied");
      if (!dependency_first)
        for (int layer = 0; layer < 8; ++layer)
          transform("w" + std::to_string(layer));
      append(MakeNode("MatMul", {"x", "tied_transposed"}, {"embedding"}));
      std::string activation = "embedding";
      for (int layer = 0; layer < 8; ++layer) {
        const std::string weight = "w" + std::to_string(layer);
        if (dependency_first)
          transform(weight);
        append(MakeNode("MatMul", {activation, weight + "_transposed"}, {weight + "_product"}));
        activation = weight + "_activation";
        append(MakeNode("Abs", {weight + "_product"}, {activation}));
        builder.MakeNode("Unknown", {activation}, {weight + "_cache"}, "custom");
        append(MakeNode("Abs", {weight + "_cache"}, {weight + "_cache_copy"}));
      }
      append(MakeNode("MatMul", {activation, "tied_transposed"}, {"logits"}));
      for (int layer = 0; layer < 8; ++layer) {
        builder.MakeOutput("w" + std::to_string(layer) + "_cache",
                           core::symbolic::TensorType::kFloat, shape);
        expect_reference();
        builder.MakeOutput("w" + std::to_string(layer) + "_product");
        expect_reference();
      }
      builder.MakeOutput("logits");
      expect_reference();
      const ModelProto model = builder.ToModel();
      const auto memory = ProfileBuilderMemory(builder, model.graph()).Memory();
      core::compute::ComputeContext expected;
      const auto tags = expected.ComputeValueAndNodeTags(model.graph());
      ComputeReferenceMemory(expected, model.graph(), builder, tags.first);
      EXPECT_EQ(memory, expected.Memory());
      core::builder::GraphBuilder imported(model, SchemaLookup());
      EXPECT_TRUE(imported.Compute().Memory().empty());
      EXPECT_EQ(imported.ToModel().graph().SerializeAsString(), model.graph().SerializeAsString());
      EXPECT_EQ(ProfileBuilderMemory(imported, model.graph()).Memory(), memory);
    }
  }
}

TEST(GraphBuilder, ScratchIsComputedOncePerNodeAtExportNotDuringConstruction) {
  const auto peak_calls = std::make_shared<std::size_t>(0);
  core::shapes::RegisterComputePeakMemoryFn(
      "late_output_memory_test", "Probe", core::symbolic::Device::kCPU,
      [peak_calls](core::symbolic::Device, const NodeProto &,
                   const std::vector<core::symbolic::SymShape> &inputs) {
        ++*peak_calls;
        return inputs[0].Rank() == 1 ? inputs[0][0].AsInt() : int64_t{0};
      });
  core::builder::OperatorRegistry registry;
  registry.RegisterShapeInference("late_output_memory_test", "Probe",
                                  [](core::shapes::ShapesContext &ctx, const NodeProto &node) {
                                    ctx.CopyValueFrom(node.output(0), ctx, node.input(0));
                                  });
  core::builder::GraphBuilder builder("g", {}, {{"late_output_memory_test", 1}}, registry);
  builder.set_device(core::symbolic::Device::kCPU);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
  builder.MakeNode("Unknown", {}, {"late"}, "late_output_memory_test");
  builder.MakeNode("Probe", {"late"}, {"dependent"}, "late_output_memory_test");
  std::string previous = "x";
  for (int i = 0; i < 32; ++i)
    previous = builder.MakeNode("Probe", {previous}, {}, "late_output_memory_test")[0];
  EXPECT_EQ(*peak_calls, 0u);
  builder.MakeOutput("late", core::symbolic::TensorType::kFloat, MakeShape({7}));
  EXPECT_EQ(*peak_calls, 0u);
  EXPECT_TRUE(builder.Compute().Memory().empty());
  EXPECT_TRUE(builder.Compute().PeakMemory().empty());
  EXPECT_EQ(builder.GetShape("dependent").Shape(), MakeShape({7}));
  builder.ToGraph();
  EXPECT_EQ(*peak_calls, 33u);
  EXPECT_EQ(builder.Compute().PeakMemory()[1], 7);
  EXPECT_EQ(builder.Compute().PeakMemory().back(), 2);
  builder.MakeNode("Probe", {previous}, {"extended"}, "late_output_memory_test");
  EXPECT_EQ(*peak_calls, 33u);
  EXPECT_TRUE(builder.Compute().Memory().empty());
  EXPECT_TRUE(builder.Compute().PeakMemory().empty());
  builder.ToGraph();
  EXPECT_EQ(*peak_calls, 67u);
}

TEST(GraphBuilder, ChildMutationUpdatesParentLifetimeMetadataImmediately) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("custom", 1);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Abs", {"x"}, {"intermediate"});
  builder.MakeNode("Abs", {"intermediate"}, {"result"});
  auto &child = builder.MakeSubgraph("body");
  child.MakeNode("Identity", {"x"}, {"child_x"});
  child.MakeOutput("child_x");
  utils::RepeatedProtoField<AttributeProto> attributes;
  auto &body = attributes.add();
  body.set_name("body_ref");
  body.set_type(AttributeProto::STRING);
  body.set_s("body");
  builder.MakeNode("Capture", {}, {"captured"}, "custom", "", attributes);
  builder.MakeOutput("result");
  builder.MakeOutput("captured");

  const GraphProto before = builder.ToGraph();
  EXPECT_EQ(ProfileBuilderMemory(builder, before).Memory().size(), builder.Nodes().size());
  EXPECT_EQ(ProfileBuilderMemory(child, child.BuildGraph()).Memory().size(), child.Nodes().size());
  child.MakeNode("Identity", {"intermediate"}, {"child_intermediate"});
  child.MakeOutput("child_intermediate");
  EXPECT_TRUE(builder.Compute().Memory().empty());
  EXPECT_TRUE(builder.Compute().PeakMemory().empty());
  EXPECT_TRUE(child.Compute().Memory().empty());
  EXPECT_TRUE(child.Compute().PeakMemory().empty());
  GraphProto after = builder.BuildGraph();
  builder.Compute().WriteToGraph(after);
  const auto released_before = std::find_if(
      before.node()[1].metadata_props().begin(), before.node()[1].metadata_props().end(),
      [](const auto &entry) { return entry.key() == core::compute::kReleaseAfterMetadataKey; });
  ASSERT_NE(released_before, before.node()[1].metadata_props().end());
  EXPECT_EQ(released_before->value(), "intermediate");
  const auto released_after = std::find_if(
      after.node()[1].metadata_props().begin(), after.node()[1].metadata_props().end(),
      [](const auto &entry) { return entry.key() == core::compute::kReleaseAfterMetadataKey; });
  EXPECT_EQ(released_after, after.node()[1].metadata_props().end());
  builder.ToGraph();
  EXPECT_TRUE(builder.Compute().Memory().empty());
  EXPECT_TRUE(child.Compute().Memory().empty());
  EXPECT_EQ(builder.Compute().PeakMemory().size(), builder.Nodes().size());
  EXPECT_EQ(child.Compute().PeakMemory().size(), child.Nodes().size());
}

TEST(GraphBuilder, ChildMutationUpdatesParentShapeMetadataImmediately) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("local", 1);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("F", {"x"}, {"result"}, "local");
  builder.MakeOutput("result");
  EXPECT_FALSE(builder.HasShape("result"));

  auto &function = builder.MakeLocalFunction("F", "local");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  function.MakeNode("Identity", {"a"}, {"r"});
  function.MakeOutput("r");

  EXPECT_EQ(builder.GetShape("result").Shape(), MakeShape({2, 3}));
  GraphProto graph = builder.BuildGraph();
  builder.Compute().WriteToGraph(graph);
  ASSERT_EQ(graph.output().size(), 1u);
  ASSERT_TRUE(graph.output()[0].has_type());
  ASSERT_TRUE(graph.output()[0].type().has_tensor_type());
  EXPECT_EQ(graph.output()[0].type().tensor_type().shape().dim().size(), 2u);
}

TEST(GraphBuilder, ChildMutationRefreshesOnlyDependentParentNodes) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("local", 1);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("unrelated", core::symbolic::TensorType::kFloat, MakeShape({4, 5}));
  auto &function = builder.MakeLocalFunction("F", "local");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  function.MakeNode("Identity", {"a"}, {"r"});
  function.MakeOutput("r");
  builder.MakeNode("F", {"x"}, {"call"}, "local");
  builder.MakeNode("Identity", {"call"}, {"dependent"});
  builder.MakeNode("Abs", {"unrelated"}, {"independent"});

  auto &shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
  shapes.set_events_enabled(true);
  shapes.ClearEvents();
  function.MakeNode("Neg", {"a"}, {"dead"});

  std::vector<std::string> refreshed;
  for (const auto &event : shapes.Events()) {
    if (event.action == core::shapes::ShapeEventAction::kComputeNode) {
      refreshed.push_back(event.op_type);
    }
  }
  EXPECT_EQ(refreshed, (std::vector<std::string>{"F", "Identity"}));
  EXPECT_EQ(builder.GetShape("dependent").Shape(), MakeShape({2, 3}));
  EXPECT_EQ(builder.GetShape("independent").Shape(), MakeShape({4, 5}));
}

TEST(GraphBuilder, LocalFunctionMutationRefreshesTransitiveCallers) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("local", 1);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  auto &inner = builder.MakeLocalFunction("Inner", "local");
  inner.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  inner.MakeNode("Identity", {"a"}, {"r"});
  inner.MakeOutput("r");
  auto &outer = builder.MakeLocalFunction("Outer", "local");
  outer.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  outer.MakeNode("Inner", {"a"}, {"r"}, "local");
  outer.MakeOutput("r");
  builder.MakeNode("Outer", {"x"}, {"result"}, "local");

  auto &root_shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
  auto &outer_shapes = const_cast<core::shapes::ShapesContext &>(outer.Shapes());
  root_shapes.set_events_enabled(true);
  outer_shapes.set_events_enabled(true);
  root_shapes.ClearEvents();
  outer_shapes.ClearEvents();
  inner.MakeNode("Neg", {"a"}, {"dead"});

  EXPECT_TRUE(
      std::any_of(root_shapes.Events().begin(), root_shapes.Events().end(), [](const auto &event) {
        return event.action == core::shapes::ShapeEventAction::kComputeNode &&
               event.op_type == "Outer";
      }));
  EXPECT_TRUE(std::any_of(outer_shapes.Events().begin(), outer_shapes.Events().end(),
                          [](const auto &event) {
                            return event.action == core::shapes::ShapeEventAction::kComputeNode &&
                                   event.op_type == "Inner";
                          }));
  EXPECT_EQ(outer.GetShape("r").Shape(), MakeShape({2, 3}));
  EXPECT_EQ(builder.GetShape("result").Shape(), MakeShape({2, 3}));
}

TEST(GraphBuilder, DefaultDomainFunctionMutationRefreshesTransitiveCallers) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  builder.SetOpsetVersion("", 18);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  auto &inner = builder.MakeLocalFunction("Inner");
  inner.SetOpsetVersion("", 18);
  inner.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  inner.MakeNode("Identity", {"a"}, {"r"});
  inner.MakeOutput("r");
  auto &outer = builder.MakeLocalFunction("Outer");
  outer.SetOpsetVersion("", 18);
  outer.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  outer.MakeNode("Inner", {"a"}, {"r"});
  outer.MakeOutput("r");
  builder.MakeNode("Outer", {"x"}, {"result"});

  auto &root_shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
  auto &outer_shapes = const_cast<core::shapes::ShapesContext &>(outer.Shapes());
  root_shapes.set_events_enabled(true);
  outer_shapes.set_events_enabled(true);
  root_shapes.ClearEvents();
  outer_shapes.ClearEvents();
  inner.MakeNode("Neg", {"a"}, {"dead"});

  EXPECT_TRUE(
      std::any_of(root_shapes.Events().begin(), root_shapes.Events().end(), [](const auto &event) {
        return event.action == core::shapes::ShapeEventAction::kComputeNode &&
               event.op_type == "Outer";
      }));
  EXPECT_TRUE(std::any_of(outer_shapes.Events().begin(), outer_shapes.Events().end(),
                          [](const auto &event) {
                            return event.action == core::shapes::ShapeEventAction::kComputeNode &&
                                   event.op_type == "Inner";
                          }));
  EXPECT_EQ(outer.GetShape("r").Shape(), MakeShape({2, 3}));
  EXPECT_EQ(builder.GetShape("result").Shape(), MakeShape({2, 3}));
}

TEST(GraphBuilder, FunctionMutationRefreshesNestedSubgraphOwnerOnce) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("local", 1);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("cond", core::symbolic::TensorType::kBool, MakeShape({}));

  auto &function = builder.MakeLocalFunction("F", "local");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  function.MakeNode("Identity", {"a"}, {"r"});
  function.MakeOutput("r");

  auto &body = builder.MakeSubgraph("body");
  body.SetOpsetVersion("local", 1);
  body.MakeNode("F", {"x"}, {"body_result"}, "local");
  body.MakeOutput("body_result");
  auto &else_body = builder.MakeSubgraph("else_body");
  else_body.MakeNode("Identity", {"x"}, {"else_result"});
  else_body.MakeOutput("else_result");
  utils::RepeatedProtoField<AttributeProto> attributes;
  auto &then_ref = attributes.add();
  then_ref.set_name("then_branch_ref");
  then_ref.set_type(AttributeProto::STRING);
  then_ref.set_s("body");
  auto &else_ref = attributes.add();
  else_ref.set_name("else_branch_ref");
  else_ref.set_type(AttributeProto::STRING);
  else_ref.set_s("else_body");
  builder.MakeNode("If", {"cond"}, {"result"}, "", "", attributes);

  auto &root_shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
  auto &body_shapes = const_cast<core::shapes::ShapesContext &>(body.Shapes());
  root_shapes.set_events_enabled(true);
  body_shapes.set_events_enabled(true);
  root_shapes.ClearEvents();
  body_shapes.ClearEvents();
  function.MakeNode("Neg", {"a"}, {"dead"});

  const auto count_computations = [](const core::shapes::ShapesContext &shapes,
                                     const std::string &op_type) {
    return std::count_if(shapes.Events().begin(), shapes.Events().end(), [&](const auto &event) {
      return event.action == core::shapes::ShapeEventAction::kComputeNode &&
             event.op_type == op_type;
    });
  };
  EXPECT_EQ(count_computations(body_shapes, "F"), 1);
  EXPECT_EQ(count_computations(root_shapes, "If"), 1);
}

} // namespace Test
