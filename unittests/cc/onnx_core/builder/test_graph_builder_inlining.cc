// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_graph_builder_helpers.h"

#include "onnx_core/runtime/runtime_session.h"
#include "onnx_helper.h"

#include <gtest/gtest.h>
#include <string>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {

using graph_builder_test::MakeShape;
using graph_builder_test::SchemaLookup;

TEST(GraphBuilder, InlineLocalFunctionsExpandsCallSite) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});

  // A local function computing Neg(Add(a, b)).
  builder.SetOpsetVersion("custom", 1);
  core::builder::GraphBuilder &fct = builder.MakeLocalFunction("MyFct", "custom");
  fct.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  fct.MakeInput("b", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> sum = fct.MakeNode("Add", {"a", "b"});
  const std::vector<std::string> neg = fct.MakeNode("Neg", {sum[0]});
  fct.MakeOutput(neg[0]);

  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("z", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> call = builder.MakeNode("MyFct", {"x", "z"}, {}, "custom");
  builder.MakeOutput(call[0]);

  EXPECT_EQ(builder.InlineLocalFunctions(), 1u);
  // The call node is replaced by the two body nodes, and the fully inlined
  // function definition is dropped.
  ASSERT_EQ(builder.Nodes().size(), 2u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Add");
  EXPECT_EQ(builder.Nodes()[1].op_type().value(), "Neg");
  // Formal inputs are rewired to the call inputs.
  EXPECT_EQ(builder.Nodes()[0].input(0), "x");
  EXPECT_EQ(builder.Nodes()[0].input(1), "z");
  // The formal output is rewired to the call output.
  EXPECT_EQ(builder.Nodes()[1].output(0), call[0]);
  EXPECT_FALSE(builder.HasLocalFunction("MyFct"));
  // A second pass has nothing left to inline.
  EXPECT_EQ(builder.InlineLocalFunctions(), 0u);
}

TEST(GraphBuilder, InlineLocalFunctionsRetainsRangedFunctions) {
  for (const bool hint_only : {false, true}) {
    for (const bool wrapped : {false, true}) {
      SCOPED_TRACE(hint_only);
      SCOPED_TRACE(wrapped);
      ModelProto model;
      model.set_ir_version(10);
      model.add_opset("", 18);
      model.add_opset("custom", 1);
      auto *graph = model.mutable_graph();
      graph->set_name("g");
      const auto declare = [](ValueInfoProto &value, const char *name, const char *symbol) {
        value.set_name(name);
        auto *type = value.mutable_type()->mutable_tensor_type();
        type->set_elem_type(TensorProto::FLOAT);
        type->mutable_shape()->add_dim()->set_dim_param(symbol);
      };
      declare(*graph->add_input(), "X", "M");
      declare(*graph->add_output(), "Y", "M");
      graph->add_node(MakeNode(wrapped ? "Wrapper" : "Copy", {"X"}, {"Y"}, "custom"));

      FunctionProto copy;
      copy.set_name("Copy");
      copy.set_domain("custom");
      copy.add_opset("", 18);
      copy.add_input("a");
      copy.add_output("b");
      declare(*copy.add_value_info(), "a", "N");
      declare(*copy.add_value_info(), "b", "N");
      copy.add_node(MakeNode("Identity", {"a"}, {"b"}));
      SetDimRange(copy, "N", {}, hint_only ? std::optional<int64_t>{} : std::optional<int64_t>{4},
                  hint_only ? std::optional<int64_t>{4} : std::optional<int64_t>{});
      model.add_function(std::move(copy));
      if (wrapped) {
        FunctionProto wrapper;
        wrapper.set_name("Wrapper");
        wrapper.set_domain("custom");
        wrapper.add_opset("custom", 1);
        wrapper.add_input("a");
        wrapper.add_output("b");
        wrapper.add_node(MakeNode("Copy", {"a"}, {"b"}, "custom"));
        model.add_function(std::move(wrapper));
      }

      core::builder::GraphBuilder builder(model, SchemaLookup());
      EXPECT_EQ(builder.InlineLocalFunctions(), wrapped ? 1u : 0u);
      EXPECT_EQ(builder.InlineLocalFunctions({{"custom", "Copy"}}), 0u);
      ASSERT_EQ(builder.Nodes().size(), 1u);
      EXPECT_EQ(builder.Nodes()[0].op_type(), "Copy");
      EXPECT_TRUE(builder.HasLocalFunction("Copy"));
      EXPECT_FALSE(builder.HasLocalFunction("Wrapper"));
      const ModelProto exported = builder.ToModel();
      ASSERT_EQ(exported.functions().size(), 1u);
      const auto range = ReadDimRanges(exported.functions(0)).at("N");
      EXPECT_EQ(range.max, hint_only ? std::optional<int64_t>{} : std::optional<int64_t>{4});
      EXPECT_EQ(range.hint_max, hint_only ? std::optional<int64_t>{4} : std::optional<int64_t>{});

      core::runtime::RuntimeSession session(exported);
      core::runtime::RuntimeContext context;
      context.RegisterCustomKernel("", "Identity", [](const NodeProto &node, auto &ctx) {
        ctx.Put(node.output(0), ctx.Get(node.input(0)));
      });
      for (const int64_t n : {4, 5}) {
        context.Put("X", core::runtime::Tensor::FromFloat("X", {n}, std::vector<float>(n, 1)));
        if (n == 5 && !hint_only) {
          EXPECT_THROW(session.Run(context), std::invalid_argument);
        } else {
          EXPECT_NO_THROW(session.Run(context));
          EXPECT_EQ(context.Get("Y").shape, core::runtime::Shape({n}));
          EXPECT_TRUE(context.Remove("Y"));
        }
      }
    }
  }
}

TEST(GraphBuilder, InlineLocalFunctionsMovesUnchangedNodes) {
  for (bool with_call : {false, true}) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    builder.SetOpsetVersion("custom", 1);
    auto &function = builder.MakeLocalFunction("Local", "custom");
    function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
    function.MakeNode("Identity", {"a"}, {"result"});
    function.MakeOutput("result");

    builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
    std::string previous = "x";
    std::vector<const char *> unchanged_outputs;
    for (int i = 0; i < 256; ++i) {
      if (with_call && i == 128) {
        previous = builder.MakeNode("Local", {previous}, {}, "custom")[0];
      }
      const std::string output =
          "long_output_name_to_detect_node_copies_" + std::string(128, 'a') + std::to_string(i);
      builder.MakeNode("Identity", {previous}, {output});
      previous = output;
      unchanged_outputs.push_back(builder.Nodes()[builder.Nodes().size() - 1].output(0).data());
    }
    builder.MakeOutput(previous);

    EXPECT_EQ(builder.InlineLocalFunctions(), with_call ? 1u : 0u);
    ASSERT_EQ(builder.Nodes().size(), 256u + (with_call ? 1u : 0u));
    for (std::size_t i = 0; i < unchanged_outputs.size(); ++i) {
      const std::size_t index = i + (with_call && i >= 128 ? 1u : 0u);
      EXPECT_EQ(builder.Nodes()[index].output(0).data(), unchanged_outputs[i]) << i;
    }
    EXPECT_EQ(builder.BuildGraph().node().size(), builder.Nodes().size());
  }
}

TEST(GraphBuilder, InlineLocalFunctionsRewiresIntermediates) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});

  builder.SetOpsetVersion("custom", 1);
  core::builder::GraphBuilder &fct = builder.MakeLocalFunction("MyFct", "custom");
  fct.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> inner = fct.MakeNode("Neg", {"a"});
  const std::vector<std::string> outer = fct.MakeNode("Neg", {inner[0]});
  fct.MakeOutput(outer[0]);

  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> call = builder.MakeNode("MyFct", {"x"}, {}, "custom");
  builder.MakeOutput(call[0]);

  EXPECT_EQ(builder.InlineLocalFunctions(), 1u);
  ASSERT_EQ(builder.Nodes().size(), 2u);
  // The intermediate value is renamed to a fresh, unused name that chains the
  // two body nodes together.
  const std::string intermediate = builder.Nodes()[0].output(0);
  EXPECT_EQ(builder.Nodes()[0].input(0), "x");
  EXPECT_EQ(builder.Nodes()[1].input(0), intermediate);
  EXPECT_NE(intermediate, "x");
  EXPECT_EQ(builder.Nodes()[1].output(0), call[0]);
}

TEST(GraphBuilder, InlineLocalFunctionsExpandsNestedCalls) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});

  // Inner function Neg(a).
  builder.SetOpsetVersion("custom", 1);
  core::builder::GraphBuilder &inner = builder.MakeLocalFunction("Inner", "custom");
  inner.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> inner_out = inner.MakeNode("Neg", {"a"});
  inner.MakeOutput(inner_out[0]);

  // Outer function calls Inner and forwards its result.
  core::builder::GraphBuilder &outer = builder.MakeLocalFunction("Outer", "custom");
  outer.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> nested = outer.MakeNode("Inner", {"a"}, {}, "custom");
  outer.MakeOutput(nested[0]);

  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> call = builder.MakeNode("Outer", {"x"}, {}, "custom");
  builder.MakeOutput(call[0]);

  // Both the outer call and the nested inner call are expanded.
  EXPECT_EQ(builder.InlineLocalFunctions(), 2u);
  ASSERT_EQ(builder.Nodes().size(), 1u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Neg");
  EXPECT_EQ(builder.Nodes()[0].input(0), "x");
  EXPECT_EQ(builder.Nodes()[0].output(0), call[0]);
  EXPECT_FALSE(builder.HasLocalFunction("Outer"));
  EXPECT_FALSE(builder.HasLocalFunction("Inner"));
}

TEST(GraphBuilder, ExportsNestedFunctionsInDependencyOrder) {
  for (const bool nested_call : {false, true}) {
    SCOPED_TRACE(nested_call);
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}, {"custom", 1}});
    auto &base = builder.MakeLocalFunction("Base", "custom");
    base.MakeInput("value", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
    base.MakeNode("Neg", {"value"}, {"result"});
    base.MakeOutput("result");

    auto &wrapper = builder.MakeSubgraph("scope").MakeLocalFunction("Wrapper", "custom");
    wrapper.MakeInput("value", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
    if (nested_call) {
      wrapper.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
      utils::RepeatedProtoField<AttributeProto> attributes;
      for (const std::string name : {"then_branch", "else_branch"}) {
        auto &branch = wrapper.MakeSubgraph(name);
        branch.MakeNode("Base", {"value"}, {"Y"}, "custom");
        branch.MakeOutput("Y");
        auto &reference = attributes.add();
        reference.set_name(name + "_ref");
        reference.set_type(AttributeProto::AttributeType::STRING);
        reference.set_s(name);
      }
      wrapper.MakeNode("If", {"condition"}, {"result"}, "", "", attributes);
    } else {
      wrapper.MakeNode("Base", {"value"}, {"result"}, "custom");
    }
    wrapper.MakeOutput("result");
    const auto model = builder.ToModel();
    ASSERT_EQ(model.functions().size(), 2u);
    EXPECT_EQ(model.functions(0).name(), "Base");
    EXPECT_EQ(model.functions(1).name(), "Wrapper");
    EXPECT_NO_THROW(core::builder::GraphBuilder(model, SchemaLookup()));
  }
}

TEST(GraphBuilder, InlineLocalFunctionsClonesControlFlowSubgraphs) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("custom", 1);
  core::builder::GraphBuilder &function = builder.MakeLocalFunction("Choose", "custom");
  function.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
  function.MakeInput("value", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  utils::RepeatedProtoField<AttributeProto> attributes;
  for (const std::string name : {"then_branch", "else_branch"}) {
    auto &branch = function.MakeSubgraph(name);
    AttributeProto type_reference;
    type_reference.set_name("to");
    type_reference.set_ref_attr_name("dtype");
    type_reference.set_type(AttributeProto::AttributeType::INT);
    utils::RepeatedProtoField<AttributeProto> branch_attributes;
    branch_attributes.push_back(type_reference);
    branch.MakeNode("Cast", {"value"}, {"Y"}, "", "", branch_attributes);
    branch.MakeOutput("Y");
    AttributeProto reference;
    reference.set_name(name + "_ref");
    reference.set_type(AttributeProto::AttributeType::STRING);
    reference.set_s(name);
    attributes.push_back(reference);
  }
  function.MakeNode("If", {"condition"}, {"result"}, "", "", attributes);
  function.MakeOutput("result");

  builder.MakeInput("predicate", core::symbolic::TensorType::kBool, MakeShape({}));
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  AttributeProto dtype;
  dtype.set_name("dtype");
  dtype.set_type(AttributeProto::AttributeType::INT);
  dtype.set_i(TensorProto::DataType::FLOAT);
  utils::RepeatedProtoField<AttributeProto> call_attributes;
  call_attributes.push_back(dtype);
  builder.MakeNode("Choose", {"predicate", "X"}, {"Y"}, "custom", "", call_attributes);
  builder.MakeOutput("Y");

  EXPECT_EQ(builder.InlineLocalFunctions(), 1u);
  ASSERT_EQ(builder.Nodes().size(), 1u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "If");
  EXPECT_FALSE(builder.HasLocalFunction("Choose"));
  ASSERT_EQ(builder.Subgraphs().size(), 2u);
  const GraphProto graph = builder.BuildGraph();
  ASSERT_EQ(graph.node()[0].attribute().size(), 2u);
  for (const auto &attribute : graph.node()[0].attribute()) {
    ASSERT_TRUE(attribute.has_g());
    ASSERT_EQ(attribute.g().node().size(), 1u);
    EXPECT_EQ(attribute.g().node()[0].input()[0], "X");
    EXPECT_EQ(attribute.g().node()[0].output()[0], "Y");
    ASSERT_EQ(attribute.g().node()[0].attribute().size(), 1u);
    EXPECT_TRUE(attribute.g().node()[0].attribute()[0].ref_attr_name().empty());
    EXPECT_EQ(attribute.g().node()[0].attribute()[0].i(), TensorProto::DataType::FLOAT);
  }
}

TEST(GraphBuilder, InlineLocalFunctionsExpandsCallsInClonedSubgraphs) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("custom", 1);
  auto &inner = builder.MakeLocalFunction("Inner", "custom");
  inner.MakeInput("value", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  inner.MakeNode("Identity", {"value"}, {"result"});
  inner.MakeOutput("result");

  auto &outer = builder.MakeLocalFunction("Outer", "custom");
  outer.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
  outer.MakeInput("value", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  utils::RepeatedProtoField<AttributeProto> attributes;
  for (const std::string name : {"then_branch", "else_branch"}) {
    auto &branch = outer.MakeSubgraph(name);
    branch.MakeNode("Inner", {"value"}, {name + "_result"}, "custom");
    branch.MakeOutput(name + "_result");
    AttributeProto reference;
    reference.set_name(name + "_ref");
    reference.set_type(AttributeProto::AttributeType::STRING);
    reference.set_s(name);
    attributes.push_back(reference);
  }
  outer.MakeNode("If", {"condition"}, {"result"}, "", "", attributes);
  outer.MakeOutput("result");

  builder.MakeInput("predicate", core::symbolic::TensorType::kBool, MakeShape({}));
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Outer", {"predicate", "X"}, {"Y"}, "custom");
  builder.MakeOutput("Y");

  EXPECT_EQ(builder.InlineLocalFunctions(), 3u);
  EXPECT_FALSE(builder.HasLocalFunction("Outer"));
  EXPECT_FALSE(builder.HasLocalFunction("Inner"));
  const GraphProto graph = builder.BuildGraph();
  for (const auto &attribute : graph.node()[0].attribute()) {
    ASSERT_TRUE(attribute.has_g());
    ASSERT_EQ(attribute.g().node().size(), 1u);
    EXPECT_EQ(attribute.g().node()[0].op_type(), "Identity");
  }
}

TEST(GraphBuilder, InlineLocalFunctionsMaterializesGraphCallAttributes) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("custom", 1);
  auto &inner = builder.MakeLocalFunction("Inner", "custom");
  inner.MakeInput("value", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  inner.MakeNode("Identity", {"value"}, {"result"});
  inner.MakeOutput("result");

  auto &function = builder.MakeLocalFunction("WithGraph", "custom");
  function.MakeInput("value", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  AttributeProto body_reference;
  body_reference.set_name("body");
  body_reference.set_ref_attr_name("body");
  body_reference.set_type(AttributeProto::AttributeType::GRAPH);
  NodeProto wrapper_node = MakeNode("Identity", {"value"}, {"wrapper_result"});
  wrapper_node.add_attribute(std::move(body_reference));
  AttributeProto wrapper;
  wrapper.set_name("wrapper");
  wrapper.set_type(AttributeProto::AttributeType::GRAPH);
  wrapper.mutable_g()->set_name("wrapper");
  wrapper.mutable_g()->add_node(std::move(wrapper_node));
  wrapper.mutable_g()->add_output()->set_name("wrapper_result");
  utils::RepeatedProtoField<AttributeProto> function_attributes;
  function_attributes.push_back(std::move(wrapper));
  function.MakeNode("Identity", {"value"}, {"result"}, "", "", function_attributes);
  function.MakeOutput("result");

  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("value", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  AttributeProto body;
  body.set_name("body");
  body.set_type(AttributeProto::AttributeType::GRAPH);
  body.mutable_g()->set_name("call_body");
  body.mutable_g()->add_node(MakeNode("Inner", {"value"}, {"branch_result"}, "custom"));
  body.mutable_g()->add_output()->set_name("branch_result");
  utils::RepeatedProtoField<AttributeProto> call_attributes;
  call_attributes.push_back(body);
  builder.MakeNode("WithGraph", {"X"}, {"Y"}, "custom", "", call_attributes);
  builder.MakeOutput("Y");
  builder.Subgraph("call_body").SetDevice("branch_result", core::symbolic::Device::kGPU0);
  builder.Subgraph("call_body").SetDevice("value", core::symbolic::Device::kCPU);

  EXPECT_EQ(builder.InlineLocalFunctions(), 2u);
  ASSERT_EQ(builder.Subgraphs().size(), 1u);
  ASSERT_EQ(builder.Subgraphs()[0]->Subgraphs().size(), 1u);
  EXPECT_EQ(builder.Subgraphs()[0]->Subgraphs()[0]->GetDevice("branch_result"),
            core::symbolic::Device::kGPU0);
  EXPECT_EQ(builder.Subgraphs()[0]->Subgraphs()[0]->GetDevice("value"),
            core::symbolic::Device::kCPU);
  const GraphProto graph = builder.BuildGraph();
  ASSERT_EQ(graph.node().size(), 1u);
  ASSERT_EQ(graph.node()[0].attribute().size(), 1u);
  const auto &inlined_wrapper = graph.node()[0].attribute()[0];
  EXPECT_EQ(inlined_wrapper.name(), "wrapper");
  ASSERT_TRUE(inlined_wrapper.has_g());
  ASSERT_EQ(inlined_wrapper.g().node().size(), 1u);
  const auto &wrapper_body = inlined_wrapper.g().node()[0];
  EXPECT_EQ(wrapper_body.input()[0], "X");
  ASSERT_EQ(wrapper_body.attribute().size(), 1u);
  ASSERT_TRUE(wrapper_body.attribute()[0].has_g());
  ASSERT_EQ(wrapper_body.attribute()[0].g().node().size(), 1u);
  EXPECT_EQ(wrapper_body.attribute()[0].g().node()[0].op_type(), "Identity");
  EXPECT_EQ(wrapper_body.attribute()[0].g().node()[0].input()[0], "value");
}

TEST(GraphBuilder, InlineLocalFunctionsDistinguishesGraphAttributeOwners) {
  for (bool extra_node : {false, true}) {
    for (bool placements : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "extra_node=" << extra_node << ", placements=" << placements);
      core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}, {"custom", 1}});
      builder.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
      builder.MakeInput("value", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
      auto &function = builder.MakeLocalFunction("Choose", "custom");
      function.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
      function.MakeInput("value", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
      auto &owned = function.MakeSubgraph("branch");
      owned.MakeNode("Identity", {"value"}, {"owned_output"});
      owned.MakeOutput("owned_output");
      if (placements)
        owned.SetDevice("owned_output", core::symbolic::Device::kGPU0);
      AttributeProto owned_ref;
      owned_ref.set_name("then_branch_ref");
      owned_ref.set_type(AttributeProto::STRING);
      owned_ref.set_s("branch");
      AttributeProto supplied_ref;
      supplied_ref.set_name("else_branch");
      supplied_ref.set_ref_attr_name("supplied");
      supplied_ref.set_type(AttributeProto::GRAPH);
      utils::RepeatedProtoField<AttributeProto> function_attributes;
      function_attributes.push_back(owned_ref);
      function_attributes.push_back(supplied_ref);
      function.MakeNode("If", {"condition"}, {"result"}, "", "", function_attributes);
      function.MakeOutput("result");

      auto &supplied = builder.MakeSubgraph("branch");
      supplied.MakeNode("Identity", {"value"}, {"supplied_output"});
      if (extra_node)
        supplied.MakeNode("Neg", {"supplied_output"}, {"final_output"});
      supplied.MakeOutput(extra_node ? "final_output" : "supplied_output");
      if (placements)
        supplied.SetDevice("supplied_output", core::symbolic::Device::kCPU);
      AttributeProto call_ref;
      call_ref.set_name("supplied_ref");
      call_ref.set_type(AttributeProto::STRING);
      call_ref.set_s("branch");
      utils::RepeatedProtoField<AttributeProto> call_attributes;
      call_attributes.push_back(call_ref);
      builder.MakeNode("Choose", {"condition", "value"}, {"Y"}, "custom", "", call_attributes);
      builder.MakeOutput("Y");

      EXPECT_EQ(builder.InlineLocalFunctions(), 1u);
      ASSERT_EQ(builder.Nodes().size(), 1u);
      const auto &attributes = builder.Nodes()[0].attribute();
      ASSERT_EQ(attributes.size(), 2u);
      const auto &then_graph = builder.Subgraph(attributes[0].s().value());
      const auto &else_graph = builder.Subgraph(attributes[1].s().value());
      EXPECT_EQ(then_graph.Nodes().size(), 1u);
      EXPECT_EQ(else_graph.Nodes().size(), extra_node ? 2u : 1u);
      if (placements) {
        EXPECT_EQ(then_graph.GetDevice("owned_output"), core::symbolic::Device::kGPU0);
        EXPECT_EQ(else_graph.GetDevice("supplied_output"), core::symbolic::Device::kCPU);
      }
    }
  }
}

TEST(GraphBuilder, InlineLocalFunctionsPrunesOnlyUnreferencedReplacedCallSubgraphs) {
  for (bool retain_original : {false, true}) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    builder.SetOpsetVersion("custom", 1);
    auto &function = builder.MakeLocalFunction("F", "custom");
    function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
    function.MakeNode("Identity", {"a"}, {"result"});
    function.MakeOutput("result");
    builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

    auto &original = builder.MakeSubgraph("original");
    original.MakeNode("Identity", {"X"}, {"branch_result"});
    original.MakeOutput("branch_result");
    AttributeProto reference;
    reference.set_name("body_ref");
    reference.set_type(AttributeProto::AttributeType::STRING);
    reference.set_s("original");
    utils::RepeatedProtoField<AttributeProto> attributes;
    attributes.push_back(std::move(reference));
    builder.MakeNode("F", {"X"}, {"Y"}, "custom", "", attributes);
    if (retain_original) {
      builder.MakeNode("Identity", {"Y"}, {"Z"}, "", "", attributes);
    }
    builder.MakeOutput(retain_original ? "Z" : "Y");
    auto &pending = builder.MakeSubgraph("pending");
    pending.MakeSubgraph("nested_pending");

    EXPECT_EQ(builder.InlineLocalFunctions(), 1u);
    EXPECT_EQ(builder.HasSubgraph("original"), retain_original);
    ASSERT_TRUE(builder.HasSubgraph("pending"));
    EXPECT_EQ(&builder.Subgraph("pending"), &pending);
    EXPECT_TRUE(pending.HasSubgraph("nested_pending"));
    EXPECT_EQ(builder.Subgraphs().size(), retain_original ? 2u : 1u);
    pending.MakeNode("Identity", {"X"}, {"pending_result"});
    pending.MakeOutput("pending_result");
    AttributeProto pending_reference;
    pending_reference.set_name("body_ref");
    pending_reference.set_type(AttributeProto::AttributeType::STRING);
    pending_reference.set_s("pending");
    utils::RepeatedProtoField<AttributeProto> pending_attributes;
    pending_attributes.push_back(std::move(pending_reference));
    builder.MakeNode("Identity", {"Y"}, {"attached"}, "", "", pending_attributes);
    const GraphProto graph = builder.BuildGraph();
    ASSERT_FALSE(graph.node().empty());
    const auto &attached_attributes = graph.node()[graph.node().size() - 1].attribute();
    ASSERT_EQ(attached_attributes.size(), 1u);
    ASSERT_TRUE(attached_attributes[0].has_g());
    ASSERT_EQ(attached_attributes[0].g().output().size(), 1u);
    EXPECT_EQ(attached_attributes[0].g().output()[0].name(), "pending_result");
  }
}

TEST(GraphBuilder, InlineLocalFunctionsPreservesSubgraphSparseInitializerNames) {
  ModelProto model;
  model.set_ir_version(10);
  model.add_opset("", 23);
  model.add_opset("custom", 1);
  GraphProto *graph = model.mutable_graph();
  graph->set_name("g");
  auto *predicate = graph->add_input();
  predicate->set_name("predicate");
  predicate->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::DataType::BOOL);
  auto *value = graph->add_input();
  value->set_name("X");
  value->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::DataType::FLOAT);
  graph->add_initializer(MakeInitializer<float>("replacement", {2}, {2.0f, 3.0f}));
  graph->add_initializer(MakeInitializer<float>("Inner_tmp_0", {2}, {2.0f, 3.0f}));
  graph->add_node(MakeNode("Choose", {"predicate", "X"}, {"Y"}, "custom"));
  graph->add_output()->set_name("Y");

  FunctionProto inner;
  inner.set_name("Inner");
  inner.set_domain("custom");
  inner.add_input("a");
  inner.add_output("r");
  inner.add_opset("", 23);
  inner.add_node(MakeNode("Identity", {"a"}, {"tmp"}));
  inner.add_node(MakeNode("Identity", {"tmp"}, {"r"}));
  model.add_function(std::move(inner));

  FunctionProto function;
  function.set_name("Choose");
  function.set_domain("custom");
  function.add_input("condition");
  function.add_input("value");
  function.add_output("result");
  function.add_opset("", 23);
  function.add_opset("custom", 1);
  NodeProto conditional = MakeNode("If", {"condition"}, {"result"});
  for (const std::string name : {"then_branch", "else_branch"}) {
    AttributeProto branch;
    branch.set_name(name);
    branch.set_type(AttributeProto::AttributeType::GRAPH);
    branch.mutable_g()->set_name(name);
    auto *sparse = branch.mutable_g()->add_sparse_initializer();
    sparse->add_dims(1);
    sparse->mutable_values()->set_name("value");
    sparse->mutable_values()->set_data_type(TensorProto::DataType::FLOAT);
    sparse->mutable_values()->add_dims(1);
    sparse->mutable_values()->add_float_data(1.0f);
    sparse->mutable_indices()->set_data_type(TensorProto::DataType::INT64);
    sparse->mutable_indices()->add_dims(1);
    sparse->mutable_indices()->add_int64_data(0);
    auto *collision = branch.mutable_g()->add_sparse_initializer();
    collision->add_dims(1);
    collision->mutable_values()->set_data_type(TensorProto::DataType::FLOAT);
    collision->mutable_values()->add_dims(1);
    collision->mutable_values()->add_float_data(1.0f);
    collision->mutable_indices()->set_data_type(TensorProto::DataType::INT64);
    collision->mutable_indices()->add_dims(1);
    collision->mutable_indices()->add_int64_data(0);
    collision->mutable_values()->set_name("Inner_tmp_0");
    branch.mutable_g()->add_node(MakeNode("Inner", {"Inner_tmp_0"}, {"inner_result"}, "custom"));
    branch.mutable_g()->add_output()->set_name("value");
    NodeProto nested = MakeNode("Identity", {"condition"}, {"ignored"});
    AttributeProto nested_body;
    nested_body.set_name("body");
    nested_body.set_type(AttributeProto::AttributeType::GRAPH);
    nested_body.mutable_g()->set_name("nested");
    nested_body.mutable_g()->add_node(MakeNode("Identity", {"value"}, {"nested_value"}));
    nested_body.mutable_g()->add_output()->set_name("nested_value");
    nested.add_attribute(std::move(nested_body));
    branch.mutable_g()->add_node(std::move(nested));
    auto *annotation = branch.mutable_g()->add_quantization_annotation();
    annotation->set_tensor_name("condition");
    auto *parameter = annotation->add_quant_parameter_tensor_names();
    parameter->set_key("SCALE_TENSOR");
    parameter->set_value("value");
    conditional.add_attribute(std::move(branch));
  }
  function.add_node(std::move(conditional));
  model.add_function(std::move(function));

  core::builder::GraphBuilder builder(model, SchemaLookup());
  EXPECT_EQ(builder.InlineLocalFunctions(), 3u);
  for (const auto &subgraph : builder.Subgraphs()) {
    EXPECT_FALSE(subgraph->HasShape("Inner_tmp_0"));
  }
  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 1u);
  const GraphProto inlined = builder.ToGraph();
  for (const auto &attribute : inlined.node()[0].attribute()) {
    ASSERT_TRUE(attribute.has_g());
    ASSERT_EQ(attribute.g().sparse_initializer().size(), 2u);
    EXPECT_EQ(attribute.g().sparse_initializer()[0].values().name(), "value");
    EXPECT_EQ(attribute.g().sparse_initializer()[1].values().name(), "Inner_tmp_0");
    ASSERT_EQ(attribute.g().output().size(), 1u);
    EXPECT_EQ(attribute.g().output()[0].name(), "value");
    ASSERT_EQ(attribute.g().node().size(), 3u);
    EXPECT_EQ(attribute.g().node()[0].input()[0], "Inner_tmp_0");
    EXPECT_EQ(attribute.g().node()[0].output()[0], "Inner_tmp_1");
    EXPECT_EQ(attribute.g().node()[1].output()[0], "inner_result");
    ASSERT_EQ(attribute.g().node()[2].attribute().size(), 1u);
    ASSERT_TRUE(attribute.g().node()[2].attribute()[0].has_g());
    ASSERT_EQ(attribute.g().node()[2].attribute()[0].g().output().size(), 1u);
    EXPECT_EQ(attribute.g().node()[2].attribute()[0].g().node()[0].input()[0], "value");
    EXPECT_EQ(attribute.g().node()[2].attribute()[0].g().output()[0].name(), "nested_value");
    ASSERT_EQ(attribute.g().quantization_annotation().size(), 1u);
    const auto &annotation = attribute.g().quantization_annotation()[0];
    EXPECT_EQ(annotation.tensor_name(), "predicate");
    ASSERT_EQ(annotation.quant_parameter_tensor_names().size(), 1u);
    EXPECT_EQ(annotation.quant_parameter_tensor_names()[0].value(), "value");
  }
}

TEST(GraphBuilder, InlineLocalFunctionsCleansCallsFromGraphDefaults) {
  ModelProto model;
  model.set_ir_version(10);
  model.add_opset("", 23);
  model.add_opset("custom", 1);
  GraphProto *graph = model.mutable_graph();
  graph->set_name("g");
  auto *input = graph->add_input();
  input->set_name("X");
  input->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::DataType::FLOAT);
  graph->add_node(MakeNode("Outer", {"X"}, {"Y"}, "custom"));
  graph->add_output()->set_name("Y");

  FunctionProto inner;
  inner.set_name("Inner");
  inner.set_domain("custom");
  inner.add_input("value");
  inner.add_output("result");
  inner.add_opset("", 23);
  inner.add_opset("custom", 1);
  inner.add_node(MakeNode("Identity", {"value"}, {"result"}));
  model.add_function(inner);

  FunctionProto outer;
  outer.set_name("Outer");
  outer.set_domain("custom");
  outer.add_input("value");
  outer.add_output("result");
  outer.add_opset("", 23);
  outer.add_opset("custom", 1);
  outer.add_attribute("body");
  auto *default_body = outer.add_attribute_proto();
  default_body->set_name("body");
  default_body->set_type(AttributeProto::AttributeType::GRAPH);
  default_body->mutable_g()->set_name("default_body");
  default_body->mutable_g()->add_node(MakeNode("Inner", {"value"}, {"nested"}, "custom"));
  default_body->mutable_g()->add_output()->set_name("nested");
  NodeProto body = MakeNode("Identity", {"value"}, {"result"});
  AttributeProto body_reference;
  body_reference.set_name("body");
  body_reference.set_ref_attr_name("body");
  body_reference.set_type(AttributeProto::AttributeType::GRAPH);
  body.add_attribute(body_reference);
  outer.add_node(body);
  model.add_function(outer);

  core::builder::GraphBuilder builder(model, SchemaLookup());
  EXPECT_EQ(builder.InlineLocalFunctions(), 2u);
  EXPECT_FALSE(builder.HasLocalFunction("Outer"));
  EXPECT_FALSE(builder.HasLocalFunction("Inner"));
  EXPECT_TRUE(builder.ToModel().functions().empty());
}

TEST(GraphBuilder, InlineLocalFunctionsRetainsDefinitionsCalledByExportedDefaults) {
  ModelProto model;
  model.set_ir_version(10);
  model.add_opset("", 23);
  model.add_opset("custom", 1);
  GraphProto *graph = model.mutable_graph();
  graph->set_name("g");
  graph->add_input()->set_name("X");
  graph->add_node(MakeNode("Inner", {"X"}, {"Y"}, "custom"));
  graph->add_output()->set_name("Y");

  FunctionProto inner;
  inner.set_name("Inner");
  inner.set_domain("custom");
  inner.add_input("value");
  inner.add_output("result");
  inner.add_opset("", 23);
  inner.add_opset("custom", 1);
  inner.add_node(MakeNode("Identity", {"value"}, {"result"}));
  model.add_function(inner);

  FunctionProto exported;
  exported.set_name("Exported");
  exported.set_domain("custom");
  exported.add_input("value");
  exported.add_output("result");
  exported.add_opset("", 23);
  exported.add_opset("custom", 1);
  exported.add_attribute("body");
  auto *default_body = exported.add_attribute_proto();
  default_body->set_name("body");
  default_body->set_type(AttributeProto::AttributeType::GRAPH);
  default_body->mutable_g()->set_name("default_body");
  default_body->mutable_g()->add_node(MakeNode("Inner", {"value"}, {"nested"}, "custom"));
  default_body->mutable_g()->add_output()->set_name("nested");
  NodeProto body = MakeNode("Identity", {"value"}, {"result"});
  AttributeProto body_reference;
  body_reference.set_name("body");
  body_reference.set_ref_attr_name("body");
  body_reference.set_type(AttributeProto::AttributeType::GRAPH);
  body.add_attribute(body_reference);
  exported.add_node(body);
  model.add_function(exported);

  core::builder::GraphBuilder builder(model, SchemaLookup());
  EXPECT_EQ(builder.InlineLocalFunctions(), 1u);
  EXPECT_TRUE(builder.HasLocalFunction("Inner"));
  EXPECT_TRUE(builder.HasLocalFunction("Exported"));
  EXPECT_EQ(builder.ToModel().functions().size(), 2u);
}

TEST(GraphBuilder, InlineLocalFunctionsKeepsUncalledFunction) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});

  builder.SetOpsetVersion("custom", 1);
  core::builder::GraphBuilder &fct = builder.MakeLocalFunction("MyFct", "custom");
  fct.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> out = fct.MakeNode("Neg", {"a"});
  fct.MakeOutput(out[0]);

  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> top = builder.MakeNode("Neg", {"x"});
  builder.MakeOutput(top[0]);

  // No call site, so nothing is inlined and the definition is left in place.
  EXPECT_EQ(builder.InlineLocalFunctions(), 0u);
  EXPECT_TRUE(builder.HasLocalFunction("MyFct"));
}

TEST(GraphBuilder, InlineLocalFunctionsPreservesAndMatchesOverloads) {
  ModelProto model;
  model.set_ir_version(10);
  model.add_opset("", 23);
  model.add_opset("custom", 1);
  GraphProto *graph = model.mutable_graph();
  graph->set_name("g");
  graph->add_input()->set_name("X");
  graph->add_node(MakeNode("Outer", {"X"}, {"Y"}, "custom"));
  graph->add_node(MakeNode("Inner", {"X"}, {"Z"}, "custom"));
  graph->add_output()->set_name("Y");
  graph->add_output()->set_name("Z");

  FunctionProto inner;
  inner.set_name("Inner");
  inner.set_domain("custom");
  inner.set_overload("typed");
  inner.add_input("a");
  inner.add_output("r");
  inner.add_opset("", 23);
  inner.add_node(MakeNode("Identity", {"a"}, {"r"}));
  model.add_function(std::move(inner));

  FunctionProto outer;
  outer.set_name("Outer");
  outer.set_domain("custom");
  outer.add_input("a");
  outer.add_output("r");
  outer.add_opset("", 23);
  NodeProto inner_call = MakeNode("Inner", {"a"}, {"r"}, "custom");
  inner_call.set_overload("typed");
  inner_call.set_doc_string("preserved documentation");
  inner_call.add_metadata("purpose", "preserve-node-fields");
  outer.add_node(std::move(inner_call));
  model.add_function(std::move(outer));

  core::builder::GraphBuilder builder(model, SchemaLookup());
  EXPECT_EQ(builder.InlineLocalFunctions({{"custom", "Outer"}}), 1u);
  ASSERT_EQ(builder.Nodes().size(), 2u);
  EXPECT_EQ(builder.Nodes()[0].op_type(), "Inner");
  EXPECT_EQ(builder.Nodes()[0].overload(), "typed");
  EXPECT_EQ(builder.Nodes()[0].doc_string(), "preserved documentation");
  ASSERT_EQ(builder.Nodes()[0].metadata_props().size(), 1u);
  EXPECT_EQ(builder.Nodes()[0].metadata_props()[0].value(), "preserve-node-fields");
  EXPECT_TRUE(builder.Nodes()[1].overload().empty());

  EXPECT_EQ(builder.InlineLocalFunctions({{"custom", "Inner"}}), 1u);
  ASSERT_EQ(builder.Nodes().size(), 2u);
  EXPECT_EQ(builder.Nodes()[0].op_type(), "Identity");
  EXPECT_EQ(builder.Nodes()[1].op_type(), "Inner");
  EXPECT_TRUE(builder.Nodes()[1].overload().empty());
  EXPECT_FALSE(builder.HasLocalFunction("Inner"));
}

TEST(GraphBuilder, InlineLocalFunctionsResolvesAttributeReferences) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});

  // A local function whose body forwards a function attribute to a body node.
  builder.SetOpsetVersion("custom", 1);
  core::builder::GraphBuilder &fct = builder.MakeLocalFunction("Scaled", "custom");
  fct.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  AttributeProto ref;
  ref.set_name("alpha");
  ref.set_ref_attr_name("alpha");
  ref.set_type(AttributeProto::AttributeType::FLOAT);
  utils::RepeatedProtoField<AttributeProto> body_attrs;
  body_attrs.push_back(ref);
  const std::vector<std::string> scaled = fct.MakeNode("LeakyRelu", {"a"}, {}, "", "", body_attrs);
  fct.MakeOutput(scaled[0]);

  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  AttributeProto alpha;
  alpha.set_name("alpha");
  alpha.set_ref_attr_name("dangling");
  alpha.set_type(AttributeProto::AttributeType::FLOAT);
  alpha.set_f(0.25f);
  utils::RepeatedProtoField<AttributeProto> call_attrs;
  call_attrs.push_back(alpha);
  const std::vector<std::string> call =
      builder.MakeNode("Scaled", {"x"}, {}, "custom", "", call_attrs);
  builder.MakeOutput(call[0]);

  EXPECT_EQ(builder.InlineLocalFunctions(), 1u);
  ASSERT_EQ(builder.Nodes().size(), 1u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "LeakyRelu");
  ASSERT_EQ(builder.Nodes()[0].attribute().size(), 1);
  const AttributeProto &resolved = builder.Nodes()[0].attribute()[0];
  EXPECT_EQ(resolved.name().value(), "alpha");
  EXPECT_TRUE(resolved.ref_attr_name().empty());
  EXPECT_FLOAT_EQ(resolved.f(), 0.25f);
}

TEST(GraphBuilder, LocalFunctionIdentityNormalizesAllDefaultDomainAliases) {
  for (const std::string domain : {"", "ai.onnx", "onnx.ai"}) {
    SCOPED_TRACE(domain);
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    FunctionProto definition;
    definition.set_name("Alias");
    definition.set_domain(domain);
    definition.set_overload("typed");
    definition.add_opset("", 28);
    definition.add_input("X");
    definition.add_output("Y");
    definition.add_node("Neg", {"X"}, {"Y"});
    auto &function = builder.MakeLocalFunction(definition);
    auto &branch = function.MakeSubgraph("branch");
    auto &nested = branch.MakeSubgraph("nested");
    for (const std::string query_domain : {"", "ai.onnx", "onnx.ai"}) {
      EXPECT_TRUE(builder.Shapes().HasLocalFunction(
          core::shapes::ShapesContext::LocalFunctionKey(query_domain, "Alias", "typed")));
      EXPECT_TRUE(function.IsLocalFunction("Alias", query_domain, "typed"));
      EXPECT_TRUE(nested.IsInsideLocalFunction("Alias", query_domain, "typed"));
      EXPECT_FALSE(function.IsLocalFunction("Alias", query_domain));
      EXPECT_FALSE(nested.IsInsideLocalFunction("Alias", query_domain, "other"));
      EXPECT_FALSE(branch.IsLocalFunction("Alias", query_domain, "typed"));
    }
    EXPECT_FALSE(function.IsLocalFunction("Alias", "custom", "typed"));
    EXPECT_FALSE(nested.IsInsideLocalFunction("Other", domain, "typed"));
    EXPECT_FALSE(builder.IsInsideLocalFunction("Alias", domain, "typed"));
  }
}

TEST(GraphBuilder, InlineLocalFunctionsRejectsMissingAttributeReferences) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});

  builder.SetOpsetVersion("custom", 1);
  core::builder::GraphBuilder &fct = builder.MakeLocalFunction("Scaled", "custom");
  fct.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  fct.MakeInitializer(MakeInitializer<float>("weight", {1}, {1.0f}));
  fct.MakeNode("Identity", {"a"}, {"weighted"});
  auto &branch = fct.MakeSubgraph("body");
  branch.MakeNode("Identity", {"a"}, {"branch_result"});
  branch.MakeOutput("branch_result");
  AttributeProto graph_ref;
  graph_ref.set_name("body_ref");
  graph_ref.set_type(AttributeProto::AttributeType::STRING);
  graph_ref.set_s("body");
  utils::RepeatedProtoField<AttributeProto> graph_attrs;
  graph_attrs.push_back(std::move(graph_ref));
  fct.MakeNode("Identity", {"weighted"}, {"intermediate"}, "", "", graph_attrs);
  AttributeProto ref;
  ref.set_name("alpha");
  ref.set_ref_attr_name("alpha");
  ref.set_type(AttributeProto::AttributeType::FLOAT);
  utils::RepeatedProtoField<AttributeProto> body_attrs;
  body_attrs.push_back(ref);
  const std::vector<std::string> scaled =
      fct.MakeNode("LeakyRelu", {"intermediate"}, {}, "", "", body_attrs);
  fct.MakeOutput(scaled[0]);

  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Neg", {"x"}, {"negated"});
  const std::vector<std::string> call = builder.MakeNode("Scaled", {"negated"}, {}, "custom");
  builder.MakeOutput(call[0]);

  EXPECT_THROW(builder.InlineLocalFunctions(), core::builder::BuilderError);
}

TEST(GraphBuilder, InlineLocalFunctionsIncludeSelectsFunctions) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});

  builder.SetOpsetVersion("custom", 1);
  core::builder::GraphBuilder &keep = builder.MakeLocalFunction("Keep", "custom");
  keep.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> keep_out = keep.MakeNode("Neg", {"a"});
  keep.MakeOutput(keep_out[0]);

  core::builder::GraphBuilder &drop = builder.MakeLocalFunction("Drop", "custom");
  drop.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> drop_out = drop.MakeNode("Neg", {"a"});
  drop.MakeOutput(drop_out[0]);

  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> keep_call = builder.MakeNode("Keep", {"x"}, {}, "custom");
  const std::vector<std::string> drop_call = builder.MakeNode("Drop", {keep_call[0]}, {}, "custom");
  builder.MakeOutput(drop_call[0]);

  // Only "Drop" is inlined; the "Keep" call and its definition are untouched.
  EXPECT_EQ(builder.InlineLocalFunctions({{"custom", "Drop"}}), 1u);
  EXPECT_TRUE(builder.HasLocalFunction("Keep"));
  EXPECT_FALSE(builder.HasLocalFunction("Drop"));
  bool has_keep_call = false;
  for (const auto &node : builder.Nodes()) {
    if (node.op_type().value() == "Keep") {
      has_keep_call = true;
    }
  }
  EXPECT_TRUE(has_keep_call);
}

TEST(GraphBuilder, InlineLocalFunctionsExcludeSkipsFunctions) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});

  builder.SetOpsetVersion("custom", 1);
  core::builder::GraphBuilder &keep = builder.MakeLocalFunction("Keep", "custom");
  keep.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> keep_out = keep.MakeNode("Neg", {"a"});
  keep.MakeOutput(keep_out[0]);

  core::builder::GraphBuilder &drop = builder.MakeLocalFunction("Drop", "custom");
  drop.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> drop_out = drop.MakeNode("Neg", {"a"});
  drop.MakeOutput(drop_out[0]);

  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> keep_call = builder.MakeNode("Keep", {"x"}, {}, "custom");
  const std::vector<std::string> drop_call = builder.MakeNode("Drop", {keep_call[0]}, {}, "custom");
  builder.MakeOutput(drop_call[0]);

  // Everything except "Keep" is inlined.
  EXPECT_EQ(builder.InlineLocalFunctions({}, {{"custom", "Keep"}}), 1u);
  EXPECT_TRUE(builder.HasLocalFunction("Keep"));
  EXPECT_FALSE(builder.HasLocalFunction("Drop"));
}

TEST(GraphBuilder, InlineLocalFunctionsIncludeWildcardsDomainByName) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});

  builder.SetOpsetVersion("custom", 1);
  core::builder::GraphBuilder &keep = builder.MakeLocalFunction("Keep", "custom");
  keep.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> keep_out = keep.MakeNode("Neg", {"a"});
  keep.MakeOutput(keep_out[0]);

  core::builder::GraphBuilder &drop = builder.MakeLocalFunction("Drop", "custom");
  drop.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> drop_out = drop.MakeNode("Neg", {"a"});
  drop.MakeOutput(drop_out[0]);

  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> keep_call = builder.MakeNode("Keep", {"x"}, {}, "custom");
  const std::vector<std::string> drop_call = builder.MakeNode("Drop", {keep_call[0]}, {}, "custom");
  builder.MakeOutput(drop_call[0]);

  // An empty domain matches the function by name regardless of its domain.
  EXPECT_EQ(builder.InlineLocalFunctions({{"", "Drop"}}), 1u);
  EXPECT_TRUE(builder.HasLocalFunction("Keep"));
  EXPECT_FALSE(builder.HasLocalFunction("Drop"));
}

TEST(GraphBuilder, InlineLocalFunctionsIncludeWildcardsNameByDomain) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});

  builder.SetOpsetVersion("custom", 1);
  core::builder::GraphBuilder &fa = builder.MakeLocalFunction("First", "custom");
  fa.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> fa_out = fa.MakeNode("Neg", {"a"});
  fa.MakeOutput(fa_out[0]);

  builder.SetOpsetVersion("other", 1);
  core::builder::GraphBuilder &fb = builder.MakeLocalFunction("Second", "other");
  fb.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> fb_out = fb.MakeNode("Neg", {"a"});
  fb.MakeOutput(fb_out[0]);

  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> ca = builder.MakeNode("First", {"x"}, {}, "custom");
  const std::vector<std::string> cb = builder.MakeNode("Second", {ca[0]}, {}, "other");
  builder.MakeOutput(cb[0]);

  // An empty name matches every function in the given domain only.
  EXPECT_EQ(builder.InlineLocalFunctions({{"custom", ""}}), 1u);
  EXPECT_FALSE(builder.HasLocalFunction("First"));
  EXPECT_TRUE(builder.HasLocalFunction("Second"));
}

TEST(GraphBuilder, InlineLocalFunctionsRejectsIncludeAndExclude) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  EXPECT_THROW(builder.InlineLocalFunctions({{"", "A"}}, {{"", "B"}}), core::builder::BuilderError);
}

} // namespace Test
