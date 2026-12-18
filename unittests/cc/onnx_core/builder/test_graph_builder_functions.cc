// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_graph_builder_helpers.h"

#include "onnx_core/builder/graph_graph.h"
#include "onnx_extensions/shapes/dispatch_table.h"
#include "onnx_helper.h"
#include "onnx_lib/checker.h"
#include "onnx_proto/onnx_verify.h"

#include <algorithm>
#include <gtest/gtest.h>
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

TEST(GraphBuilder, LocalSchemasOverrideApplicableGlobalVersionsWithoutLeaking) {
  onnx_shapes::RegisterShapeFunctions();
  core::builder::OperatorRegistry registry;
  core::schema::LightOpSchema local("Identity", "", 1, "local", {{"x", "", "tensor(float)"}},
                                    {{"left", "", "tensor(float)"}, {"right", "", "tensor(float)"}},
                                    {});
  registry.RegisterSchema(local);
  registry.RegisterShapeInference("", "Identity",
                                  [](core::shapes::ShapesContext &ctx, const NodeProto &node) {
                                    for (const auto &output : node.output())
                                      ctx.CopyValueFrom(output, ctx, node.input(0));
                                  });
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}}, registry);
  ASSERT_NE(builder.FindSchema("Identity"), nullptr);
  EXPECT_EQ(builder.FindSchema("Identity")->doc(), "local");
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  EXPECT_THROW(builder.MakeNode("Identity", {"x"}, {"invalid"}), core::builder::BuilderError);
  EXPECT_FALSE(builder.HasName("invalid"));
  builder.MakeNode("Identity", {"x"}, {"left", "right"});
  EXPECT_EQ(builder.GetShape("right").Shape(), MakeShape({2, 3}));
  builder.MakeNode("Abs", {"right"}, {"fallback"});
  EXPECT_EQ(builder.GetShape("fallback").Shape(), MakeShape({2, 3}));

  core::builder::GraphBuilder independent("other", SchemaLookup(), {{"", 18}});
  EXPECT_EQ(independent.FindSchema("Identity")->max_output(), 1);
  independent.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  independent.MakeNode("Identity", {"x"}, {"y"});
  EXPECT_EQ(independent.GetShape("y").Shape(), MakeShape({2, 3}));

  core::builder::OperatorRegistry future;
  future.RegisterSchema(core::schema::LightOpSchema("Identity", "ai.onnx", 30, "future",
                                                    {{"x", "", "tensor(float)"}},
                                                    {{"y", "", "tensor(float)"}}, {}));
  core::builder::GraphBuilder older("older", SchemaLookup(), {{"", 18}}, future);
  EXPECT_LE(older.FindSchema("Identity")->since_version(), 18);
  EXPECT_NE(older.FindSchema("Identity")->doc(), "future");
  future.RegisterSchema(core::schema::LightOpSchema(
      "Future", "custom", 2, "", {{"x", "", "tensor(float)"}}, {{"y", "", "tensor(float)"}}, {}));
  core::builder::GraphBuilder unavailable("unavailable", SchemaLookup(), {{"custom", 1}}, future);
  unavailable.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  EXPECT_THROW(unavailable.MakeNode("Future", {"x"}, {"y"}, "custom"), core::builder::BuilderError);
  EXPECT_FALSE(unavailable.HasName("y"));
  EXPECT_THROW(future.RegisterShapeInference("", "Identity", {}), core::builder::BuilderError);
}

TEST(GraphBuilder, LocalShapeSnapshotsReachNestedBuildersAndMemoryInference) {
  onnx_shapes::RegisterShapeFunctions();
  core::builder::OperatorRegistry registry;
  registry.RegisterShapeInference("local.registry", "Project",
                                  [](core::shapes::ShapesContext &ctx, const NodeProto &node) {
                                    ctx.CopyValueFrom(node.output(0), ctx, node.input(0));
                                  });
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}, {"local.registry", 1}},
                                      registry);
  registry.RegisterShapeInference("local.registry", "Project",
                                  [](core::shapes::ShapesContext &, const NodeProto &) {
                                    throw std::invalid_argument("local registry failure");
                                  });
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Project", {"x"}, {"projected"}, "local.registry");
  auto &body = builder.MakeSubgraph("body");
  body.MakeNode("Project", {"projected"}, {"captured"}, "local.registry");
  EXPECT_EQ(body.GetShape("captured").Shape(), MakeShape({2, 3}));
  auto &function = builder.MakeLocalFunction("F", "local.registry");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  function.MakeNode("Project", {"a"}, {"b"}, "local.registry");
  function.MakeOutput("b");
  builder.MakeNode("F", {"projected"}, {"y"}, "local.registry");
  builder.MakeOutput("y");
  EXPECT_EQ(builder.GetShape("y").Shape(), MakeShape({2, 3}));
  EXPECT_TRUE(builder.Compute().Memory().empty());
  const GraphProto graph = builder.ToGraph();
  core::compute::ComputeContext expected;
  const auto tags = expected.ComputeValueAndNodeTags(graph);
  ComputeReferenceMemory(expected, graph, builder, tags.first);
  EXPECT_EQ(ProfileBuilderMemory(builder, graph).Memory(), expected.Memory());
  builder.SetOpsetVersion("local.registry", 2);
  EXPECT_EQ(builder.GetShape("y").Shape(), MakeShape({2, 3}));

  core::builder::GraphBuilder imported(builder.ToModel(), SchemaLookup(), builder.LocalRegistry());
  EXPECT_EQ(imported.GetShape("y").Shape(), MakeShape({2, 3}));
  core::builder::GraphBuilder failing("failing", SchemaLookup(), {{"local.registry", 1}}, registry);
  failing.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  EXPECT_THROW(failing.MakeNode("Project", {"x"}, {"y"}, "local.registry"), std::invalid_argument);
  core::builder::GraphBuilder isolated("isolated", SchemaLookup(), {{"local.registry", 1}});
  isolated.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  isolated.MakeNode("Project", {"x"}, {"y"}, "local.registry");
  EXPECT_FALSE(isolated.HasShape("y"));
}

TEST(GraphBuilder, LocalSchemasAndShapeCallbacksPrecedeModelFunctions) {
  onnx_shapes::RegisterShapeFunctions();
  core::builder::OperatorRegistry registry;
  registry.RegisterSchema(core::schema::LightOpSchema(
      "F", "local.registry", 1, "", {{"x", "", "tensor(float)"}},
      {{"left", "", "tensor(float)"}, {"right", "", "tensor(float)"}}, {}));
  registry.RegisterShapeInference("local.registry", "F",
                                  [](core::shapes::ShapesContext &ctx, const NodeProto &node) {
                                    ctx.CopyValueFrom(node.output(0), ctx, node.input(0));
                                    ctx.CopyValueFrom(node.output(1), ctx, node.input(0));
                                  });
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}, {"local.registry", 1}},
                                      registry);
  auto &function = builder.MakeLocalFunction("F", "local.registry");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  function.MakeNode("Abs", {"a"}, {"b"});
  function.MakeOutput("b");
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("F", {"x"}, {"y", "right"}, "local.registry");
  builder.MakeOutput("y");
  EXPECT_EQ(builder.GetShape("y").Shape(), MakeShape({2, 3}));
  EXPECT_EQ(builder.GetShape("right").Shape(), MakeShape({2, 3}));
  core::builder::GraphBuilder imported(builder.ToModel(), SchemaLookup(), registry);
  EXPECT_EQ(imported.GetShape("y").Shape(), MakeShape({2, 3}));
  ModelProto overloaded = builder.ToModel();
  overloaded.ref_functions()[0].set_overload("special");
  overloaded.mutable_graph()->ref_node()[0].set_overload("special");
  core::builder::GraphBuilder imported_overload(overloaded, SchemaLookup(), registry);
  EXPECT_EQ(imported_overload.GetShape("y").Shape(), MakeShape({2, 3}));
}

TEST(GraphBuilder, PreservesImportedOptionalOutputsWithoutChangingGeneratedNames) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}, {"custom", 1}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 4}));
  const auto generated =
      builder.MakeNode("OptionalOutputs", {"x"}, {"y", "", "", "side"}, "custom");
  ASSERT_EQ(generated.size(), 4u);
  EXPECT_FALSE(generated[1].empty());
  EXPECT_FALSE(generated[2].empty());
  builder.MakeOutput("y", core::symbolic::TensorType::kFloat, MakeShape({2, 4}));
  builder.MakeOutput("side", core::symbolic::TensorType::kFloat, MakeShape({2, 4}));
  ModelProto model = builder.ToModel();
  model.mutable_graph()->ref_node()[0].ref_output()[1] = "";
  model.mutable_graph()->ref_node()[0].ref_output()[2] = "";

  core::builder::GraphBuilder imported(model, SchemaLookup());
  const auto &node = imported.Nodes()[0];
  ASSERT_EQ(node.output_size(), 4);
  EXPECT_EQ(node.output(0), "y");
  EXPECT_TRUE(node.output(1).empty());
  EXPECT_TRUE(node.output(2).empty());
  EXPECT_EQ(node.output(3), "side");
  EXPECT_TRUE(imported.ToModel().graph().node(0).output(1).empty());
  EXPECT_FALSE(imported.MakeNode("Identity", {"y"}, {""})[0].empty());
}

TEST(GraphBuilder, SchemaOnlyOperatorsDoNotInferThroughCollidingFunctions) {
  onnx_shapes::RegisterShapeFunctions();
  for (bool local_schema : {false, true}) {
    core::schema::LightOpSchema schema(
        "F", "local.registry", 1, "", {{"x", "", "tensor(float)"}},
        {{"left", "", "tensor(float)"}, {"right", "", "tensor(float)"}}, {});
    core::builder::OperatorRegistry registry;
    auto lookup = SchemaLookup();
    if (local_schema)
      registry.RegisterSchema(schema);
    else
      lookup = [schema](const std::string &name) {
        return name == "F" ? std::vector<core::schema::LightOpSchema>{schema}
                           : onnx_op::GetAllOnnxOpSchemasWithHistory(name, false);
      };
    core::builder::GraphBuilder builder("g", lookup, {{"", 18}, {"local.registry", 1}}, registry);
    auto &function = builder.MakeLocalFunction("F", "local.registry");
    function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2}));
    function.MakeNode("Identity", {"a"}, {"b"});
    function.MakeOutput("b");
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
    EXPECT_NO_THROW(builder.MakeNode("F", {"x"}, {"left", "right"}, "local.registry"));
    EXPECT_FALSE(builder.HasShape("left"));
    EXPECT_FALSE(builder.HasShape("right"));
    auto &child = builder.MakeSubgraph("body");
    EXPECT_NO_THROW(child.MakeNode("F", {"x"}, {"nested", "side"}, "local.registry"));
    EXPECT_EQ(builder.InlineLocalFunctions(), 0u);
    builder.MakeOutput("left", core::symbolic::TensorType::kFloat, MakeShape({2}));
    EXPECT_NO_THROW(core::builder::GraphBuilder(builder.ToModel(), lookup, registry));
  }
}

TEST(GraphBuilder, FutureSchemasPreserveApplicableLocalFunctions) {
  for (bool local_schema : {false, true}) {
    for (const std::string overload : {"", "special"}) {
      core::schema::LightOpSchema schema(
          "FutureF", "custom", 2, "", {{"x", "", "tensor(float)"}},
          {{"left", "", "tensor(float)"}, {"right", "", "tensor(float)"}}, {});
      core::builder::OperatorRegistry registry;
      auto lookup = SchemaLookup();
      if (local_schema)
        registry.RegisterSchema(schema);
      else
        lookup = [schema](const std::string &name) {
          return name == "FutureF" ? std::vector<core::schema::LightOpSchema>{schema}
                                   : onnx_op::GetAllOnnxOpSchemasWithHistory(name, false);
        };
      core::builder::GraphBuilder builder("g", lookup, {{"", 18}, {"custom", 1}}, registry);
      builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
      EXPECT_THROW(builder.MakeNode("FutureF", {"x"}, {"unavailable"}, "custom"),
                   core::builder::BuilderError);
      EXPECT_FALSE(builder.HasName("unavailable"));
      FunctionProto function;
      function.set_name("FutureF");
      function.set_domain("custom");
      function.set_overload(overload);
      function.add_opset("", 18);
      function.add_input("a");
      function.add_output("b");
      function.add_node(MakeNode("Identity", {"a"}, {"b"}));
      builder.MakeLocalFunction(function);
      EXPECT_EQ(builder.FindSchema("FutureF", "custom", overload), nullptr);
      if (!overload.empty()) {
        EXPECT_THROW(builder.FindSchema("FutureF", "custom"), core::builder::BuilderError);
      }
      builder.MakeNode("FutureF", {"x"}, {"y"}, "custom", "",
                       utils::RepeatedProtoField<AttributeProto>(), overload);
      EXPECT_EQ(builder.GetShape("y").Shape(), MakeShape({2}));
      builder.MakeOutput("y");
      EXPECT_NO_THROW(core::builder::GraphBuilder(builder.ToModel(), lookup, registry));
      EXPECT_EQ(builder.InlineLocalFunctions(), 1u);
      ASSERT_EQ(builder.Nodes().size(), 1u);
      EXPECT_EQ(builder.Nodes()[0].op_type(), "Identity");
    }
  }
}

TEST(GraphBuilder, FunctionExpansionInheritsGlobalSchemasAtItsOwnOpset) {
  core::schema::LightOpSchema schema(
      "F", "custom", 2, "", {{"x", "", "tensor(float)"}},
      {{"left", "", "tensor(float)"}, {"right", "", "tensor(float)"}}, {});
  const auto lookup = [schema](const std::string &name) {
    return name == "F" ? std::vector<core::schema::LightOpSchema>{schema}
                       : onnx_op::GetAllOnnxOpSchemasWithHistory(name, false);
  };
  for (int version : {1, 2}) {
    core::builder::GraphBuilder builder("g", lookup, {{"", 18}, {"custom", 1}, {"local", 1}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
    auto &nested = builder.MakeSubgraph("nested");
    auto &ignored = builder.MakeLocalFunction("F", "custom");
    ignored.SetOpsetVersion("custom", 2);
    ignored.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2}));
    ignored.MakeNode("Identity", {"a"}, {"b"});
    ignored.MakeOutput("b");
    auto &wrapper = builder.MakeLocalFunction("Wrapper", "local");
    wrapper.SetOpsetVersion("custom", version);
    wrapper.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2}));
    const std::vector<std::string> formals =
        version == 1 ? std::vector<std::string>{"left"} : std::vector<std::string>{"left", "right"};
    wrapper.MakeNode("F", {"a"}, formals, "custom");
    EXPECT_EQ(ignored.Shapes().GetLocalFunction(
                  core::shapes::ShapesContext::LocalFunctionKey("custom", "F")),
              nullptr);
    const auto expected = MakeShape({version == 1 ? 2 : 3});
    for (const auto &output : formals)
      wrapper.MakeOutput(output, core::symbolic::TensorType::kFloat, expected);
    builder.MakeNode("Wrapper", {"x"}, formals, "local");
    EXPECT_EQ(builder.GetShape("left").Shape(), expected);
    EXPECT_NE(builder.Shapes().GetLocalFunction(
                  core::shapes::ShapesContext::LocalFunctionKey("custom", "F")),
              nullptr);
    nested.MakeNode("Wrapper", {"x"}, formals, "local");
    EXPECT_EQ(nested.GetShape("left").Shape(), expected);
    auto &later = builder.MakeLocalFunction("Later", "local");
    later.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2}));
    later.MakeNode("Wrapper", {"a"}, formals, "local");
    EXPECT_EQ(later.GetShape("left").Shape(), expected);
    for (const auto &output : formals)
      later.MakeOutput(output);
    builder.MakeOutput("left");
    core::builder::GraphBuilder imported(builder.ToModel(), lookup);
    EXPECT_EQ(imported.GetShape("left").Shape(), expected);
  }
}

TEST(GraphBuilder, NativeCallsDoNotCreateFunctionImportOrExportDependencies) {
  onnx_shapes::RegisterShapeFunctions();
  for (const std::string domain : {"", "ai.onnx", "onnx.ai"}) {
    ModelProto model;
    model.add_opset("", 18);
    model.add_opset("local", 1);
    auto &wrapper = *model.add_functions();
    wrapper.set_name("Wrapper");
    wrapper.set_domain("local");
    wrapper.add_opset("", 18);
    wrapper.add_input("x");
    wrapper.add_output("y");
    wrapper.add_node(MakeNode("Add", {"x", "x"}, {"y"}, domain.c_str()));
    auto &ignored = *model.add_functions();
    ignored.set_name("Add");
    ignored.set_domain(domain);
    ignored.add_opset("", 18);
    ignored.add_input("x");
    ignored.add_output("y");
    ignored.add_node(MakeNode("Add", {"x", "x"}, {"y"}, domain.c_str()));
    model.mutable_graph()->set_name("g");
    ValueInfoProto input;
    input.set_name("x");
    auto &type = *input.mutable_type()->mutable_tensor_type();
    type.set_elem_type(TensorProto::FLOAT);
    type.mutable_shape()->add_dim()->set_dim_value(2);
    model.mutable_graph()->ref_input().push_back(input);
    auto output = input;
    output.set_name("y");
    model.mutable_graph()->ref_output().push_back(output);
    model.mutable_graph()->add_node(MakeNode("Wrapper", {"x"}, {"y"}, "local"));
    core::builder::GraphBuilder builder(model, SchemaLookup());
    EXPECT_EQ(builder.GetShape("y").Shape(), MakeShape({2}));
    const auto exported = builder.ToModel();
    EXPECT_EQ(exported.functions_size(), 2);
    EXPECT_NO_THROW(core::builder::GraphBuilder(exported, SchemaLookup()));
    EXPECT_NO_THROW(checker::check_model(exported));
    for (bool repeated : {false, true}) {
      auto nested = model;
      auto &function = nested.ref_functions()[0];
      AttributeProto attribute;
      attribute.set_name("body");
      attribute.set_type(repeated ? AttributeProto::GRAPHS : AttributeProto::GRAPH);
      auto &body = *(repeated ? attribute.add_graphs() : attribute.mutable_g());
      body.set_name("body");
      body.add_node(function.node(0));
      body.ref_output().push_back(output);
      function.ref_node()[0] = MakeNode("Identity", {"x"}, {"y"});
      function.ref_node()[0].add_attribute(attribute);
      EXPECT_NO_THROW(core::builder::GraphBuilder(nested, SchemaLookup()).ToModel());
    }
  }
}

TEST(GraphBuilder, AcceptsOperatorFunctionDefinitionsRegardlessOfOverload) {
  onnx_shapes::RegisterShapeFunctions();
  for (const std::string domain : {"", "ai.onnx", "onnx.ai"}) {
    for (const std::string name : {"Add", "Constant", "Cast", "Identity", "Attention"}) {
      for (const std::string overload : {"", "custom"}) {
        SCOPED_TRACE(domain + "/" + name + "/" + overload);
        core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}});
        const ModelProto original = builder.ToModel();
        FunctionProto function;
        function.set_name(name);
        function.set_domain(domain);
        function.set_overload(overload);
        EXPECT_NO_THROW(builder.MakeLocalFunction(function));
        EXPECT_TRUE(builder.HasLocalFunction(name));
        EXPECT_TRUE(builder.HasName(name));
        ModelProto model = original;
        model.add_function(function);
        EXPECT_NO_THROW(core::builder::GraphBuilder(model, SchemaLookup()));
        core::shapes::ShapesContext shapes;
        EXPECT_NO_THROW(shapes.SetLocalFunction(&function));
        EXPECT_NO_THROW(shapes.SetLocalFunction(std::make_shared<FunctionProto>(function)));
        EXPECT_EQ(shapes.LocalFunctions().size(), 1u);
        EXPECT_EQ(shapes.GetLocalFunction(
                      core::shapes::ShapesContext::LocalFunctionKey(domain, name, overload)),
                  nullptr);
      }
    }
  }
}

TEST(GraphBuilder, RegisteredOperatorPreventsLocalFunctionExpansion) {
  for (const std::string domain : {"", "ai.onnx", "onnx.ai"}) {
    for (const std::string overload : {"", "custom"}) {
      core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}});
      FunctionProto function;
      function.set_domain(domain);
      function.set_name("Identity");
      function.set_overload(overload);
      function.add_input("x");
      function.add_output("y");
      function.add_opset("", 18);
      function.add_node(MakeNode("Neg", {"x"}, {"y"}));
      builder.MakeLocalFunction(function);
      builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2}));
      builder.MakeNode("Identity", {"X"}, {"Y"}, domain, "",
                       utils::RepeatedProtoField<AttributeProto>(), overload);
      builder.MakeOutput("Y");
      EXPECT_EQ(builder.GetShape("Y").Shape(), MakeShape({2}));
      EXPECT_EQ(builder.InlineLocalFunctions(), 0u);
      const auto model = builder.ToModel();
      EXPECT_EQ(model.graph().node(0).op_type(), "Identity");
      EXPECT_NO_THROW(checker::check_model(model));
      EXPECT_NO_THROW(core::builder::GraphBuilder(model, SchemaLookup()));
    }
  }
}

TEST(GraphBuilder, PreservesNonCollidingFunctionNamesAndOverloads) {
  for (const std::string domain : {"", "local"}) {
    for (const std::string overload : {"", "custom"}) {
      FunctionProto function;
      function.set_name(domain.empty() ? "LocalAdd" : "Add");
      function.set_domain(domain);
      function.set_overload(overload);
      function.add_input("X");
      function.add_output("Y");
      function.add_opset("", 18);
      function.add_node(MakeNode("Identity", {"X"}, {"Y"}));
      core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}, {"local", 1}});
      builder.MakeLocalFunction(function);
      builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2}));
      builder.MakeNode(function.name(), {"X"}, {"Y"}, domain, "",
                       utils::RepeatedProtoField<AttributeProto>(), overload);
      builder.MakeOutput("Y");
      const auto model = builder.ToModel();
      EXPECT_NO_THROW(core::builder::GraphBuilder(model, SchemaLookup()));
      EXPECT_NO_THROW(checker::check_model(model));
      EXPECT_EQ(model.graph().node(0).overload().value(), overload);
    }
  }
}

TEST(GraphBuilder, RejectsOperatorNodeOverloadsBeforeMutation) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}});
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2}));
  const auto original = builder.ToModel();
  EXPECT_THROW(builder.MakeNode("Identity", {"X"}, {"Y"}, "", "",
                                utils::RepeatedProtoField<AttributeProto>(), "custom"),
               core::builder::BuilderError);
  EXPECT_FALSE(builder.HasName("Y"));
  EXPECT_TRUE(builder.ToModel().Equals(original));
  builder.MakeNode("Identity", {"X"}, {"Y"});
  builder.MakeOutput("Y");
  auto model = builder.ToModel();
  model.mutable_graph()->mutable_node(0)->set_overload("custom");
  EXPECT_THROW(core::builder::GraphBuilder(model, SchemaLookup()), core::builder::BuilderError);
  EXPECT_THROW(checker::check_model(model), checker::ValidationError);
}

TEST(GraphBuilder, ToFunctionNormalizesAiOnnxDomainsInNestedGraphAttributes) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}, {"custom", 1}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
  builder.MakeNode("Identity", {"x"}, {"outer"}, "ai.onnx");

  GraphProto nested;
  nested.set_name("nested");
  nested.add_input()->set_name("nested_x");
  nested.add_node(MakeNode("Identity", {"nested_x"}, {"nested_y"}, "ai.onnx"));
  nested.add_output()->set_name("nested_y");
  utils::RepeatedProtoField<AttributeProto> attributes;
  auto &body = attributes.add();
  body.set_name("body");
  body.set_type(AttributeProto::GRAPH);
  *body.mutable_g() = nested;
  builder.MakeNode("Custom", {"outer"}, {"y"}, "custom", "", attributes);
  builder.MakeOutput("y");

  const FunctionProto function = builder.ToFunction("custom");
  ASSERT_EQ(function.node().size(), 2u);
  EXPECT_EQ(function.node(0).domain(), "");
  EXPECT_EQ(function.node(1).attribute(0).g().node(0).domain(), "");
  for (const auto &opset : function.opset_import())
    EXPECT_NE(opset.domain(), "ai.onnx");
}

TEST(GraphBuilder, GraphReferenceNameCollisionsUseInternalAliases) {
  for (const bool declared_default : {false, true}) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}, {"custom", 1}});
    if (declared_default) {
      FunctionProto function;
      function.set_name("Custom");
      function.set_domain("custom");
      function.add_input("x");
      function.add_output("y");
      function.add_opset("", 18);
      function.add_node(MakeNode("Identity", {"x"}, {"y"}));
      AttributeProto default_attribute;
      default_attribute.set_name("body_ref");
      default_attribute.set_type(AttributeProto::INT);
      default_attribute.set_i(1);
      function.add_attribute_proto(default_attribute);
      builder.MakeLocalFunction(function);
    }
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
    utils::RepeatedProtoField<AttributeProto> attributes;
    auto &body = attributes.add();
    body.set_name("body");
    body.set_type(AttributeProto::GRAPH);
    auto &graph = *body.mutable_g();
    graph.set_name("body_graph");
    graph.add_node(MakeNode("Identity", {"x"}, {"branch_result"}));
    graph.add_output()->set_name("branch_result");
    if (!declared_default) {
      auto &semantic_attribute = attributes.add();
      semantic_attribute.set_name("body_ref");
      semantic_attribute.set_type(AttributeProto::STRING);
      semantic_attribute.set_s("semantic");
    }
    builder.MakeNode("Custom", {"x"}, {"y"}, "custom", "", attributes);

    const GraphProto imported = builder.BuildGraph();
    ASSERT_EQ(imported.node().size(), 1u);
    ASSERT_EQ(imported.node()[0].attribute().size(), declared_default ? 1u : 2u);
    EXPECT_EQ(imported.node()[0].attribute()[0].name(), "body");
    ASSERT_TRUE(imported.node()[0].attribute()[0].has_g());
    EXPECT_EQ(imported.node()[0].attribute()[0].g().name(), "body_graph");
    if (!declared_default) {
      EXPECT_EQ(imported.node()[0].attribute()[1].name(), "body_ref");
      EXPECT_EQ(imported.node()[0].attribute()[1].s(), "semantic");
    }
  }
}

TEST(GraphBuilder, LiteralGraphReferenceAliasMarkerPreservesAttributeName) {
  const std::string attribute_name = "body_ref__onnx_light_graph_reference_0";
  ModelProto model;
  model.add_opset("", 18);
  model.add_opset("custom", 1);
  auto &function = *model.add_functions();
  function.set_name("Custom");
  function.set_domain("custom");
  function.add_input("x");
  function.add_output("y");
  function.add_opset("", 18);
  function.add_attribute(attribute_name);
  function.add_node(MakeNode("Identity", {"x"}, {"y"}));

  auto &graph = *model.mutable_graph();
  graph.set_name("g");
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  auto &node = *graph.add_node();
  node.set_op_type("Custom");
  node.set_domain("custom");
  node.add_input("x");
  node.add_output("y");
  auto &body = *node.add_attribute();
  body.set_name(attribute_name);
  body.set_type(AttributeProto::GRAPH);
  body.mutable_g()->set_name("body_graph");
  body.mutable_g()->add_node(MakeNode("Identity", {"x"}, {"z"}));
  body.mutable_g()->add_output()->set_name("z");

  const auto exported = core::builder::GraphBuilder(model, SchemaLookup()).ToModel();
  ASSERT_EQ(exported.graph().node().size(), 1u);
  ASSERT_EQ(exported.graph().node()[0].attribute().size(), 1u);
  EXPECT_EQ(exported.graph().node()[0].attribute()[0].name(), attribute_name);
  EXPECT_EQ(exported.graph().node()[0].attribute()[0].type(), AttributeProto::GRAPH);

  const auto reimported = core::builder::GraphBuilder(exported, SchemaLookup()).ToModel();
  ASSERT_EQ(reimported.graph().node().size(), 1u);
  ASSERT_EQ(reimported.graph().node()[0].attribute().size(), 1u);
  EXPECT_EQ(reimported.graph().node()[0].attribute()[0].name(), attribute_name);
}

TEST(GraphBuilder, FunctionExportsIgnoreOpsetInsertionOrder) {
  std::vector<FunctionProto> functions;
  for (const bool reversed : {false, true}) {
    core::builder::GraphBuilder builder("Body", SchemaLookup());
    const std::vector<std::pair<std::string, int>> imports = {
        {"", 18}, {"local", 1}, {"vendor", 2}};
    for (std::size_t index = 0; index < imports.size(); ++index) {
      const auto &[domain, version] = imports[reversed ? imports.size() - index - 1 : index];
      builder.SetOpsetVersion(domain, version);
    }
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
    builder.MakeNode("Relu", {"x"}, {"y"});
    builder.MakeOutput("y");
    functions.push_back(builder.ToFunction("local"));
  }
  std::string difference;
  EXPECT_TRUE(functions[0].Equals(functions[1], &difference)) << difference;

  ModelProto model;
  model.add_opset("", 18);
  model.mutable_graph()->set_name("root");
  *model.add_functions() = functions[0];
  core::builder::GraphBuilder imported(model, SchemaLookup());
  EXPECT_TRUE(imported.ToModel().functions(0).Equals(functions[0], &difference)) << difference;
}

TEST(GraphBuilder, CopyDeviceTargetsPreservesReferencedScopesAndFunctions) {
  using core::builder::GraphBuilder;
  using core::symbolic::Device;
  using core::symbolic::TensorType;
  GraphBuilder source("root", SchemaLookup(), {{"", 18}});
  source.MakeInput("x", TensorType::kFloat, MakeShape({2}));
  source.MakeInput("condition", TensorType::kBool, MakeShape({}));
  auto &body = source.MakeSubgraph("body");
  body.MakeNode("Identity", {"x"}, {"result"});
  body.MakeOutput("result");
  body.set_device(Device::kGPU0);
  auto &function = source.MakeLocalFunction("F", "local");
  function.MakeInput("a", TensorType::kFloat, MakeShape({2}));
  function.MakeNode("Neg", {"a"}, {"b"});
  function.MakeOutput("b");
  function.set_device(Device::kCPU);
  body.MakeLocalFunction("Unused", "local");
  utils::RepeatedProtoField<AttributeProto> attributes;
  for (const auto &name : {"then_branch_ref", "else_branch_ref"}) {
    auto &attribute = attributes.add();
    attribute.set_name(name);
    attribute.set_type(AttributeProto::STRING);
    attribute.set_s("body");
  }
  source.MakeNode("If", {"condition"}, {"y"}, "", "", attributes);
  source.MakeOutput("y");
  GraphBuilder target(source.ToModel(), SchemaLookup());
  target.CopyDeviceTargetsFrom(source);
  EXPECT_EQ(target.device(), Device::kUndefined);
  ASSERT_EQ(target.Subgraphs().size(), 2);
  for (const auto &child : target.Subgraphs())
    EXPECT_EQ(child->device(), Device::kGPU0);
  EXPECT_EQ(target.LocalFunction("F").device(), Device::kCPU);
  EXPECT_EQ(source.device(), Device::kUndefined);
  EXPECT_EQ(body.device(), Device::kGPU0);

  GraphBuilder incompatible("other", SchemaLookup(), {{"", 18}});
  incompatible.set_device(Device::kCPU);
  EXPECT_THROW(incompatible.CopyDeviceTargetsFrom(source), core::builder::BuilderError);
  EXPECT_EQ(incompatible.device(), Device::kCPU);

  target.MakeLocalFunction("Extra", "local");
  target.set_device(Device::kCPU);
  for (const auto &child : target.Subgraphs())
    child->set_device(Device::kCPU);
  EXPECT_THROW(target.CopyDeviceTargetsFrom(source), core::builder::BuilderError);
  EXPECT_EQ(target.device(), Device::kCPU);
  for (const auto &child : target.Subgraphs())
    EXPECT_EQ(child->device(), Device::kCPU);
}

TEST(GraphBuilder, CopyDeviceTargetsAcceptsCompatibleDuplicateFunctionIdentities) {
  using core::builder::GraphBuilder;
  using core::symbolic::Device;
  using core::symbolic::TensorType;
  const auto make_source = [](Device second_function_device) {
    GraphBuilder source("root", SchemaLookup(), {{"", 18}});
    source.MakeInput("condition", TensorType::kBool, MakeShape({}));
    source.MakeInput("x", TensorType::kFloat, MakeShape({2}));
    for (const auto &[scope_name, device] : {std::pair<const char *, Device>{"then", Device::kCPU},
                                             {"else", second_function_device}}) {
      auto &scope = source.MakeSubgraph(scope_name);
      scope.MakeNode("Identity", {"x"}, {"result"});
      scope.MakeOutput("result");
      auto &function = scope.MakeLocalFunction("F", "local");
      function.MakeInput("a", TensorType::kFloat, MakeShape({2}));
      function.MakeNode("Identity", {"a"}, {"b"});
      function.MakeOutput("b");
      function.set_device(device);
    }
    utils::RepeatedProtoField<AttributeProto> attributes;
    for (const auto &[name, scope] :
         {std::pair<const char *, const char *>("then_branch_ref", "then"),
          {"else_branch_ref", "else"}}) {
      auto &attribute = attributes.add();
      attribute.set_name(name);
      attribute.set_type(AttributeProto::STRING);
      attribute.set_s(scope);
    }
    source.MakeNode("If", {"condition"}, {"y"}, "", "", attributes);
    source.MakeOutput("y");
    return source;
  };

  GraphBuilder source = make_source(Device::kCPU);
  GraphBuilder target(source.ToModel(), SchemaLookup());
  ASSERT_NO_THROW(target.CopyDeviceTargetsFrom(source));
  EXPECT_EQ(target.LocalFunction("F").device(), Device::kCPU);

  GraphBuilder incompatible_source = make_source(Device::kGPU0);
  GraphBuilder incompatible_target(incompatible_source.ToModel(), SchemaLookup());
  EXPECT_THROW(incompatible_target.CopyDeviceTargetsFrom(incompatible_source),
               core::builder::BuilderError);
  EXPECT_EQ(incompatible_target.LocalFunction("F").device(), Device::kUndefined);
}

TEST(GraphBuilder, ExportAndDeviceTargetsUseCanonicalFunctionIdentities) {
  using core::builder::GraphBuilder;
  using core::symbolic::Device;
  using core::symbolic::TensorType;
  for (const std::string source_domain : {"", "ai.onnx", "onnx.ai"}) {
    for (const std::string target_domain : {"", "ai.onnx", "onnx.ai"}) {
      for (const std::string overload : {"", "variant:one%"}) {
        SCOPED_TRACE(source_domain + "/" + target_domain + "/" + overload);
        GraphBuilder source("root", SchemaLookup(), {{"", 18}, {"onnx.ai", 18}});
        FunctionProto definition;
        definition.set_name("F");
        definition.set_domain(source_domain);
        definition.set_overload(overload);
        definition.add_opset("", 18);
        definition.add_input("a");
        definition.add_output("b");
        definition.add_node(MakeNode("Neg", {"a"}, {"b"}));
        source.MakeLocalFunction(definition).set_device(Device::kCPU);
        source.MakeInput("x", TensorType::kFloat, MakeShape({2}));
        source.MakeNode("F", {"x"}, {"y"}, source_domain, "",
                        utils::RepeatedProtoField<AttributeProto>(), overload);
        source.MakeOutput("y");

        auto model = source.ToModel();
        ASSERT_EQ(model.functions().size(), 1u);
        model.ref_functions()[0].set_domain(target_domain);
        GraphBuilder target(model, SchemaLookup());
        ASSERT_NO_THROW(target.CopyDeviceTargetsFrom(source));
        EXPECT_EQ(target.LocalFunction("F").device(), Device::kCPU);
        EXPECT_EQ(target.InlineLocalFunctions(), 1u);
        ASSERT_EQ(target.Nodes().size(), 1u);
        EXPECT_EQ(target.Nodes()[0].op_type(), "Neg");

        auto duplicate = model.functions(0);
        duplicate.set_domain(source_domain);
        model.ref_functions().push_back(std::move(duplicate));
        EXPECT_THROW((GraphBuilder(model, SchemaLookup())), core::builder::BuilderError);
        model.ref_functions()[1].set_overload(overload + "different");
        EXPECT_NO_THROW((GraphBuilder(model, SchemaLookup())));
      }
    }
  }
}

TEST(GraphBuilder, CopyDeviceTargetsAlignsDuplicateFunctionBranchesByReference) {
  using core::builder::GraphBuilder;
  using core::symbolic::Device;
  using core::symbolic::TensorType;
  for (const bool compatible : {false, true}) {
    SCOPED_TRACE(compatible);
    GraphBuilder source("root", SchemaLookup(), {{"", 18}});
    source.MakeInput("condition", TensorType::kBool, MakeShape({}));
    source.MakeInput("x", TensorType::kFloat, MakeShape({2}));
    for (const bool reverse : {false, true}) {
      GraphBuilder isolated("isolated", SchemaLookup(), {{"", 18}});
      isolated.MakeInput("x", TensorType::kFloat, MakeShape({2}));
      auto &scope = isolated.MakeSubgraph(reverse ? "right" : "left");
      scope.MakeNode("Identity", {"x"}, {"result"});
      scope.MakeOutput("result");
      auto &function = scope.MakeLocalFunction("F", "local");
      function.MakeInput("flag", TensorType::kBool, MakeShape({}));
      function.MakeInput("a", TensorType::kFloat, MakeShape({2}));
      function.set_device(Device::kCPU);
      for (int index = 0; index < 2; ++index) {
        const bool then_branch = reverse ? index == 1 : index == 0;
        auto &branch = function.MakeSubgraph(then_branch ? "then" : "else");
        branch.MakeNode("Identity", {"a"}, {"out"});
        branch.MakeOutput("out");
        const bool cpu = reverse && !compatible ? !then_branch : then_branch;
        branch.set_device(cpu ? Device::kCPU : Device::kGPU0);
      }
      utils::RepeatedProtoField<AttributeProto> attributes;
      for (const auto &[name, branch] :
           {std::pair<const char *, const char *>{"then_branch_ref", "then"},
            {"else_branch_ref", "else"}}) {
        auto &attribute = attributes.add();
        attribute.set_name(name);
        attribute.set_type(AttributeProto::STRING);
        attribute.set_s(branch);
      }
      function.MakeNode("If", {"flag"}, {"b"}, "", "", attributes);
      function.MakeOutput("b");
      source.MakeSubgraph(scope.name()) = std::move(scope);
    }
    utils::RepeatedProtoField<AttributeProto> attributes;
    for (const auto &[name, branch] :
         {std::pair<const char *, const char *>{"then_branch_ref", "left"},
          {"else_branch_ref", "right"}}) {
      auto &attribute = attributes.add();
      attribute.set_name(name);
      attribute.set_type(AttributeProto::STRING);
      attribute.set_s(branch);
    }
    source.MakeNode("If", {"condition"}, {"y"}, "", "", attributes);
    source.MakeOutput("y");
    GraphBuilder target(source.ToModel(), SchemaLookup());
    if (compatible) {
      ASSERT_NO_THROW(target.CopyDeviceTargetsFrom(source));
      EXPECT_EQ(target.LocalFunction("F").Subgraph("then").device(), Device::kCPU);
      EXPECT_EQ(target.LocalFunction("F").Subgraph("else").device(), Device::kGPU0);
    } else {
      EXPECT_THROW(target.CopyDeviceTargetsFrom(source), core::builder::BuilderError);
      EXPECT_EQ(target.LocalFunction("F").device(), Device::kUndefined);
      for (const auto &branch : target.LocalFunction("F").Subgraphs())
        EXPECT_EQ(branch->device(), Device::kUndefined);
    }
  }
}

TEST(GraphBuilder, ToFunctionMaterializesInitializersWithoutMutatingBuilder) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
  builder.MakeInitializer(MakeInitializer<float>("w", {2}, {1.0f, 2.0f}));
  builder.MakeExternalInitializer("external", core::symbolic::TensorType::kFloat, {2}, "w.bin", 0,
                                  8);
  builder.MakeNode("Add", {"x", "w"}, {"middle"});
  builder.MakeNode("Add", {"middle", "external"}, {"y"});
  builder.MakeOutput("y");
  const auto before = builder.ToGraph();
  const auto function = builder.ToFunction("custom");
  ASSERT_EQ(function.node().size(), 4u);
  for (size_t index = 0; index < 2; ++index) {
    const auto &node = function.node(index);
    EXPECT_EQ(node.op_type(), "Constant");
    ASSERT_EQ(node.attribute().size(), 1u);
    EXPECT_EQ(node.attribute(0).name(), "value");
    EXPECT_EQ(node.attribute(0).t().SerializeAsString(),
              builder.Initializers()[index].SerializeAsString());
    EXPECT_EQ(node.output(0), builder.Initializers()[index].name().value());
    EXPECT_EQ(function.node(index + 2).SerializeAsString(), before.node(index).SerializeAsString());
  }
  EXPECT_EQ(builder.ToGraph().SerializeAsString(), before.SerializeAsString());
  EXPECT_EQ(builder.ToFunction("custom").SerializeAsString(), function.SerializeAsString());
}

TEST(GraphBuilder, ToFunctionRejectsOverridableInitializersAndMissingOpset) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}});
  builder.MakeInput("w", core::symbolic::TensorType::kFloat, MakeShape({2}));
  builder.MakeInitializer(MakeInitializer<float>("w", {2}, {1.0f, 2.0f}));
  builder.MakeOutput("w");
  const auto before = builder.ToGraph().SerializeAsString();
  EXPECT_THROW(builder.ToFunction("custom"), core::builder::BuilderError);
  EXPECT_EQ(builder.ToGraph().SerializeAsString(), before);

  core::builder::GraphBuilder missing_opset("constant", SchemaLookup());
  missing_opset.MakeInitializer(MakeInitializer<float>("w", {2}, {1.0f, 2.0f}));
  missing_opset.MakeOutput("w");
  EXPECT_THROW(missing_opset.ToFunction("custom"), core::builder::BuilderError);
}

TEST(GraphBuilder, ToFunctionValidatesInitializerTypesAtSelectedOpset) {
  for (int opset : {8, 9}) {
    for (bool optimize : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "opset=" << opset << ", optimize=" << optimize);
      core::builder::GraphBuilder builder("reshape", SchemaLookup(), {{"", opset}, {"custom", 1}});
      builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
      const auto dims = MakeInitializer<int64_t>("dims", {2}, {3, 2});
      builder.MakeInitializer(dims);
      builder.MakeNode("Reshape", {"x", "dims"}, {"y"});
      builder.MakeOutput("y");
      if (optimize) {
        core::builder::GraphGraph graph(builder);
        graph.Optimize();
      }
      const auto before = builder.BuildGraph().SerializeAsString();
      const auto opsets = builder.OpsetVersions();
      const auto shape = builder.GetShape("y").Shape();
      if (opset == 8) {
        try {
          builder.ToFunction("custom");
          FAIL() << "INT64 initializer must not become Constant-1";
        } catch (const core::builder::BuilderError &error) {
          const std::string message = error.what();
          EXPECT_NE(message.find("dims"), std::string::npos);
          EXPECT_NE(message.find("INT64"), std::string::npos);
          EXPECT_NE(message.find("opset 8"), std::string::npos);
        }
      } else {
        const auto function = builder.ToFunction("custom");
        ASSERT_EQ(function.node().size(), 2u);
        EXPECT_EQ(function.node(0).op_type(), "Constant");
        EXPECT_EQ(function.node(0).output(0), "dims");
        EXPECT_EQ(function.node(0).attribute(0).t().SerializeAsString(), dims.SerializeAsString());
        ASSERT_EQ(function.opset_import().size(), opsets.size());
        for (const auto &entry : function.opset_import())
          EXPECT_EQ(entry.version(), builder.OpsetVersion(entry.domain().value()));
      }
      EXPECT_EQ(builder.BuildGraph().SerializeAsString(), before);
      EXPECT_EQ(builder.OpsetVersions(), opsets);
      EXPECT_EQ(builder.GetShape("y").Shape(), shape);
    }
  }
}

TEST(GraphBuilder, ToFunctionAllowsFloatingInitializerAtOpset8) {
  core::builder::GraphBuilder builder("add", SchemaLookup(), {{"", 8}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
  const auto weight = MakeInitializer<float>("w", {2}, {1.f, 2.f});
  builder.MakeInitializer(weight);
  builder.MakeNode("Add", {"x", "w"}, {"y"});
  builder.MakeOutput("y");
  const auto function = builder.ToFunction("custom");
  ASSERT_EQ(function.node().size(), 2u);
  EXPECT_EQ(function.node(0).op_type(), "Constant");
  EXPECT_EQ(function.node(0).attribute(0).t().SerializeAsString(), weight.SerializeAsString());
  ASSERT_EQ(function.opset_import().size(), 1u);
  EXPECT_EQ(function.opset_import(0).version(), 8);
  EXPECT_EQ(builder.OpsetVersion(""), 8);
}

TEST(GraphBuilder, LocalFunctionDefinitionValidatesInitializerConstantTypes) {
  for (int opset : {8, 9}) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", opset}, {"custom", 1}});
    auto &function = builder.MakeLocalFunction("F", "custom");
    function.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
    const auto dims = MakeInitializer<int64_t>("dims", {2}, {3, 2});
    function.MakeInitializer(dims);
    function.MakeNode("Reshape", {"x", "dims"}, {"y"});
    const auto opsets = function.OpsetVersions();
    if (opset == 8) {
      EXPECT_THROW(function.MakeOutput("y"), core::builder::BuilderError);
      EXPECT_THROW(builder.ToModel(), core::builder::BuilderError);
    } else {
      function.MakeOutput("y");
      const auto model = builder.ToModel();
      ASSERT_EQ(model.functions().size(), 1u);
      const auto &exported = model.functions(0);
      ASSERT_EQ(exported.node().size(), 2u);
      EXPECT_EQ(exported.node(0).op_type(), "Constant");
      EXPECT_EQ(exported.node(0).attribute(0).t().SerializeAsString(), dims.SerializeAsString());
      for (const auto &entry : exported.opset_import())
        EXPECT_EQ(entry.version(), function.OpsetVersion(entry.domain().value()));
    }
    EXPECT_EQ(function.OpsetVersions(), opsets);
    EXPECT_EQ(builder.OpsetVersions(), opsets);
    ASSERT_EQ(function.Initializers().size(), 1u);
    EXPECT_EQ(function.Initializers()[0].SerializeAsString(), dims.SerializeAsString());
  }
}

TEST(GraphBuilder, LocalFunctionWithInitializerPreservesShapeInferenceAndModelExport) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}, {"custom", 1}});
  auto &function = builder.MakeLocalFunction("F", "custom");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2}));
  function.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
  function.MakeInitializer(MakeInitializer<float>("w", {2}, {1.0f, 2.0f}));
  utils::RepeatedProtoField<AttributeProto> attributes;
  for (const auto &name : {"then_branch", "else_branch"}) {
    auto &branch = function.MakeSubgraph(name);
    branch.MakeNode("Add", {"a", "w"}, {"result"});
    branch.MakeOutput("result");
    branch.set_device(core::symbolic::Device::kGPU0);
    auto &reference = attributes.add();
    reference.set_name(std::string(name) + "_ref");
    reference.set_type(AttributeProto::STRING);
    reference.set_s(name);
  }
  function.MakeNode("If", {"condition"}, {"b"}, "", "", attributes);
  function.MakeOutput("b");
  function.set_device(core::symbolic::Device::kCPU);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
  builder.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
  builder.MakeNode("F", {"x", "condition"}, {"y"}, "custom");
  builder.MakeOutput("y");
  EXPECT_EQ(builder.GetShape("y").Shape(), MakeShape({2}));
  const auto model = builder.ToModel();
  ASSERT_EQ(model.functions().size(), 1u);
  ASSERT_EQ(model.functions(0).node().size(), 2u);
  EXPECT_EQ(model.functions(0).node(0).op_type(), "Constant");
  EXPECT_EQ(model.functions(0).node(1).op_type(), "If");
  EXPECT_NO_THROW(VerifyModel(model));
  core::builder::GraphBuilder copy(model, SchemaLookup());
  copy.CopyDeviceTargetsFrom(builder);
  EXPECT_EQ(copy.LocalFunction("F").device(), core::symbolic::Device::kCPU);
  for (const auto &branch : copy.LocalFunction("F").Subgraphs())
    EXPECT_EQ(branch->device(), core::symbolic::Device::kGPU0);
}

TEST(GraphBuilder, ToFunctionPreservesFinalizedShapesAndMetadata) {
  core::builder::GraphBuilder builder("F", SchemaLookup(), {{"", 28}});
  ValueInfoProto input;
  input.set_name("X");
  input.set_doc_string("Input declaration");
  auto *input_type = input.mutable_type()->mutable_tensor_type();
  input_type->set_elem_type(TensorProto::DataType::FLOAT);
  input_type->mutable_shape()->add_dim()->set_dim_param("");
  input_type->mutable_shape()->add_dim()->set_dim_value(3);
  builder.MakeInput(input);
  builder.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
  builder.MakeNode("Neg", {"X"}, {"intermediate"});
  builder.MakeNode("Abs", {"intermediate"}, {"out"});
  builder.MakeNode("Shape", {"intermediate"}, {"shape"});
  utils::RepeatedProtoField<AttributeProto> attributes;
  for (const std::string name : {"then_branch", "else_branch"}) {
    auto &branch = builder.MakeSubgraph(name);
    branch.MakeNode("Identity", {"intermediate"}, {name + "_result"});
    branch.MakeOutput(name + "_result");
    AttributeProto reference;
    reference.set_name(name + "_ref");
    reference.set_type(AttributeProto::AttributeType::STRING);
    reference.set_s(name);
    attributes.push_back(reference);
  }
  builder.MakeNode("If", {"condition"}, {"selected"}, "", "", attributes);
  for (const std::string name : {"out", "shape", "selected"}) {
    builder.MakeOutput(name);
  }

  const FunctionProto function = builder.ToFunction("custom");
  const GraphProto graph = builder.ToGraph();
  EXPECT_EQ(function.name(), "F");
  EXPECT_EQ(function.domain(), "custom");
  ASSERT_EQ(function.node().size(), graph.node().size());
  for (std::size_t i = 0; i < graph.node().size(); ++i) {
    EXPECT_EQ(function.node(i).SerializeAsString(), graph.node(i).SerializeAsString());
  }
  EXPECT_EQ(function.node(1).op_type(), "Abs");
  EXPECT_EQ(function.node(2).op_type(), "Shape");
  ASSERT_EQ(function.value_info().size(),
            graph.input().size() + graph.output().size() + graph.value_info().size());
  const auto check_value_info = [&](const auto &values) {
    for (const ValueInfoProto &expected : values) {
      bool found = false;
      for (const ValueInfoProto &actual : function.value_info()) {
        if (actual.name() == expected.name()) {
          EXPECT_EQ(actual.SerializeAsString(), expected.SerializeAsString());
          found = true;
          break;
        }
      }
      EXPECT_TRUE(found) << expected.name();
    }
  };
  check_value_info(graph.input());
  check_value_info(graph.output());
  check_value_info(graph.value_info());
  EXPECT_EQ(builder.ToFunction("custom").SerializeAsString(), function.SerializeAsString());
}

TEST(GraphBuilder, ExportFunctionNormalizesDefaultNodeDomainsRecursively) {
  ModelProto model;
  model.add_opset("ai.onnx", 18);
  model.add_opset("local", 1);
  FunctionProto &function = *model.add_functions();
  function.set_name("F");
  function.set_domain("local");
  function.add_opset("ai.onnx", 18);
  function.add_input("x");
  function.add_input("condition");
  function.add_output("y");
  auto *if_node = function.add_node();
  if_node->set_domain("ai.onnx");
  if_node->set_op_type("If");
  if_node->add_input("condition");
  if_node->add_output("y");
  for (const std::string branch_name : {"then_branch", "else_branch"}) {
    auto *attribute = if_node->add_attribute();
    attribute->set_name(branch_name);
    attribute->set_type(AttributeProto::GRAPH);
    auto *branch = attribute->mutable_g();
    auto *identity = branch->add_node();
    identity->set_domain("ai.onnx");
    identity->set_op_type("Identity");
    identity->add_input("x");
    identity->add_output("branch_output");
    auto *output = branch->add_output();
    output->set_name("branch_output");
    auto *type = output->mutable_type()->mutable_tensor_type();
    type->set_elem_type(TensorProto::FLOAT);
    type->mutable_shape()->add_dim()->set_dim_value(2);
  }
  const auto add_input = [&](const std::string &name, TensorProto::DataType dtype, bool scalar) {
    auto *input = function.add_value_info();
    input->set_name(name);
    auto *type = input->mutable_type()->mutable_tensor_type();
    type->set_elem_type(dtype);
    if (scalar)
      type->mutable_shape();
    else
      type->mutable_shape()->add_dim()->set_dim_value(2);
  };
  add_input("x", TensorProto::FLOAT, false);
  add_input("condition", TensorProto::BOOL, true);
  auto *output_info = function.add_value_info();
  output_info->set_name("y");
  auto *output_type = output_info->mutable_type()->mutable_tensor_type();
  output_type->set_elem_type(TensorProto::FLOAT);
  output_type->mutable_shape()->add_dim()->set_dim_value(2);

  GraphProto &graph = *model.mutable_graph();
  auto *x = graph.add_input();
  x->set_name("x");
  *x->mutable_type() = function.value_info(0).type();
  auto *condition = graph.add_input();
  condition->set_name("condition");
  *condition->mutable_type() = function.value_info(1).type();
  auto *call = graph.add_node();
  call->set_domain("local");
  call->set_op_type("F");
  call->add_input("x");
  call->add_input("condition");
  call->add_output("y");
  auto *output = graph.add_output();
  output->set_name("y");
  *output->mutable_type() = function.value_info(2).type();

  core::builder::GraphBuilder builder(model, SchemaLookup());
  const ModelProto exported = builder.ToModel();
  ASSERT_EQ(exported.functions().size(), 1u);
  const FunctionProto &exported_function = exported.functions(0);
  EXPECT_TRUE(std::any_of(
      exported_function.opset_import().begin(), exported_function.opset_import().end(),
      [](const auto &opset) { return opset.domain().empty() && opset.version() == 18; }));
  EXPECT_FALSE(std::any_of(exported_function.opset_import().begin(),
                           exported_function.opset_import().end(),
                           [](const auto &opset) { return opset.domain() == "ai.onnx"; }));
  ASSERT_EQ(exported_function.node().size(), 1u);
  EXPECT_TRUE(exported_function.node(0).domain().empty());
  for (const auto &attribute : exported_function.node(0).attribute()) {
    ASSERT_TRUE(attribute.has_g());
    ASSERT_EQ(attribute.g().node().size(), 1u);
    EXPECT_TRUE(attribute.g().node(0).domain().empty());
  }
  EXPECT_NO_THROW(VerifyModel(exported));
}

} // namespace Test
