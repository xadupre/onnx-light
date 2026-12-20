// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_graph_builder_helpers.h"

#include "onnx_core/compute/value_tags.h"
#include "onnx_helper.h"

#include <algorithm>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {

using graph_builder_test::MakeShape;
using graph_builder_test::SchemaLookup;

TEST(GraphBuilder, NativeLocalFunctionInfersBeforeFollowingNode) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  builder.SetOpsetVersion("", 18);
  builder.SetOpsetVersion("local", 1);
  auto &function = builder.MakeLocalFunction("F", "local");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  function.MakeNode("Identity", {"a"}, {"r"});
  function.MakeOutput("r");
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("F", {"X"}, {"result"}, "local");
  ASSERT_TRUE(builder.HasShape("result"));
  EXPECT_EQ(builder.GetShape("result").Shape(), MakeShape({2, 3}));
  builder.MakeNode("Add", {"result", "X"}, {"Y"});
  builder.MakeOutput("Y");
  const ModelProto model = builder.ToModel();
  ASSERT_EQ(model.functions().size(), 1u);
  ASSERT_GE(model.functions(0).value_info().size(), 2u);
  EXPECT_EQ(model.functions(0).value_info(0).name(), "a");
  EXPECT_TRUE(model.functions(0).value_info(0).has_type());
  EXPECT_EQ(model.graph().output(0).type().tensor_type().shape().dim_size(), 2);
  core::builder::GraphBuilder imported(model, SchemaLookup());
  EXPECT_EQ(imported.LocalFunction("F").GetShape("a").Shape(), MakeShape({2, 3}));
  EXPECT_EQ(imported.GetShape("Y").Shape(), MakeShape({2, 3}));
}

TEST(GraphBuilder, NativeLocalFunctionDefinitionsSurviveMovesAndEdits) {
  core::builder::GraphBuilder original("g", SchemaLookup(), {{"", 28}});
  original.SetOpsetVersion("local", 1);
  auto &function = original.MakeLocalFunction("F", "local");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  function.MakeNode("Identity", {"a"}, {"r"});
  function.MakeNode("Shape", {"a"}, {"shape"});
  function.MakeOutput("r");
  function.MakeOutput("shape");
  original.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  original.MakeNode("F", {"X"}, {"first", "first_shape"}, "local");
  core::shapes::ShapesContext retained;
  for (const auto &[domain, version] : original.Shapes().Opsets()) {
    retained.SetOpsetVersion(domain, version);
  }
  retained.CopyLocalFunctions(original.Shapes());
  retained.CopyValueFrom("X", original.Shapes(), "X");
  core::builder::GraphBuilder moved(std::move(original));
  moved.LocalFunction("F").MakeNode("Neg", {"a"}, {"dead"});
  EXPECT_EQ(moved.LocalFunction("F").RemoveUnusedNodes(), 1u);
  const auto outputs = moved.MakeNode("F", {"X"}, {}, "local");
  ASSERT_EQ(outputs.size(), 2u);
  EXPECT_EQ(moved.GetShape(outputs[0]).Shape(), MakeShape({2, 3}));
  EXPECT_EQ(moved.GetShape(outputs[1]).Shape(), MakeShape({2}));
  // The selectively retained context still owns the definition captured before the move.
  retained.ComputeShapeNode(MakeNode("F", {"X"}, {"old", "old_shape"}, "local"));
  EXPECT_EQ(retained.Get("old").Shape(), MakeShape({2, 3}));
  EXPECT_EQ(retained.Get("old_shape").Shape(), MakeShape({2}));
}

TEST(GraphBuilder, NativeGenericFunctionImportsAndSpecializesNestedMatMul) {
  core::builder::GraphBuilder seed("g", SchemaLookup());
  seed.SetOpsetVersion("", 18);
  seed.SetOpsetVersion("local", 1);
  seed.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  seed.MakeInput("W", core::symbolic::TensorType::kFloat, MakeShape({3, 4}));
  ModelProto model = seed.ToModel();
  FunctionProto outer;
  outer.set_name("Outer");
  outer.set_domain("local");
  outer.add_input("a");
  outer.add_input("b");
  outer.add_output("r");
  outer.add_opset("", 18);
  outer.add_opset("local", 1);
  outer.add_node(MakeNode("Inner", {"a", "b"}, {"r"}, "local"));
  FunctionProto inner = outer;
  inner.set_name("Inner");
  inner.ref_node().clear();
  inner.add_node(MakeNode("MatMul", {"a", "b"}, {"r"}));
  model.add_function(inner);
  model.add_function(outer);
  model.mutable_graph()->add_node(MakeNode("Outer", {"X", "W"}, {"Y"}, "local"));
  core::builder::GraphBuilder builder(model, SchemaLookup());
  EXPECT_FALSE(builder.LocalFunction("Inner").HasShape("a"));
  ASSERT_TRUE(builder.HasShape("Y"));
  EXPECT_EQ(builder.GetShape("Y").Shape(), MakeShape({2, 4}));
  builder.MakeNode("Add", {"Y", "Y"}, {"Z"});
  EXPECT_EQ(builder.GetShape("Z").Shape(), MakeShape({2, 4}));
  for (auto &function : model.ref_functions()) {
    for (std::size_t i = 0; i < model.graph().input().size(); ++i) {
      ValueInfoProto input = model.graph().input(i);
      input.set_name(function.input(i));
      function.add_value_info(input);
    }
  }
  core::builder::GraphBuilder typed(model, SchemaLookup());
  ASSERT_TRUE(typed.LocalFunction("Inner").HasShape("r"));
  EXPECT_EQ(typed.LocalFunction("Inner").GetShape("r").Shape(), MakeShape({2, 4}));
  EXPECT_EQ(typed.GetShape("Y").Shape(), MakeShape({2, 4}));
}

TEST(GraphBuilder, RejectsForwardLocalFunctionInsteadOfNativeFallback) {
  for (const std::string domain : {"", "ai.onnx", "local"}) {
    for (const bool callee_first : {false, true}) {
      SCOPED_TRACE(domain);
      SCOPED_TRACE(callee_first);
      core::builder::GraphBuilder seed("g", SchemaLookup(), {{"", 18}, {"local", 1}});
      seed.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
      ModelProto model = seed.ToModel();
      FunctionProto callee;
      callee.set_name("LocalNeg");
      callee.set_domain(domain);
      callee.set_overload("custom");
      callee.add_input("a");
      callee.add_output("r");
      callee.add_opset("", 18);
      ValueInfoProto input = model.graph().input(0);
      input.set_name("a");
      callee.add_value_info(input);
      callee.add_node(MakeNode("Identity", {"a"}, {"r"}));
      FunctionProto wrapper = callee;
      wrapper.set_name("Wrapper");
      wrapper.set_domain("local");
      wrapper.set_overload("");
      wrapper.add_opset("local", 1);
      wrapper.ref_node().clear();
      NodeProto call =
          MakeNode("LocalNeg", {"a"}, {"r"}, domain == "ai.onnx" ? "" : domain.c_str());
      call.set_overload("custom");
      wrapper.add_node(call);
      FunctionProto other_overload = callee;
      other_overload.set_overload("other");
      model.add_function(other_overload);
      model.add_function(callee_first ? callee : wrapper);
      model.add_function(callee_first ? wrapper : callee);
      model.mutable_graph()->add_node(MakeNode("Wrapper", {"X"}, {"Y"}, "local"));
      if (callee_first) {
        core::builder::GraphBuilder imported(model, SchemaLookup());
        EXPECT_EQ(imported.GetShape("Y").Shape(), MakeShape({2, 3}));
      } else {
        try {
          core::builder::GraphBuilder imported(model, SchemaLookup());
          FAIL() << "Expected an explicit forward-call error";
        } catch (const core::builder::BuilderError &error) {
          EXPECT_NE(std::string(error.what()).find("not yet imported"), std::string::npos);
          EXPECT_NE(std::string(error.what()).find("LocalNeg"), std::string::npos);
          EXPECT_NE(std::string(error.what()).find("custom"), std::string::npos);
        }
      }
    }
  }
}

TEST(GraphBuilder, RejectsUnresolvedFunctionIdentitiesWithoutFalseForwardErrors) {
  for (const int different_field : {0, 1, 2}) {
    SCOPED_TRACE(different_field);
    core::builder::GraphBuilder seed("g", SchemaLookup(), {{"", 18}, {"local", 1}});
    seed.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
    ModelProto model = seed.ToModel();
    FunctionProto wrapper;
    wrapper.set_name("Wrapper");
    wrapper.set_domain("local");
    wrapper.add_input("a");
    wrapper.add_output("r");
    wrapper.add_opset("", 18);
    NodeProto call = MakeNode("LocalNeg", {"a"}, {"r"});
    call.set_overload("custom");
    wrapper.add_node(call);
    model.add_function(wrapper);
    FunctionProto callee = wrapper;
    callee.set_domain(different_field == 0 ? "local" : "");
    callee.set_name(different_field == 1 ? "LocalAbs" : "LocalNeg");
    callee.set_overload(different_field == 2 ? "other" : "custom");
    callee.ref_node().clear();
    callee.add_node(MakeNode("Identity", {"a"}, {"r"}));
    model.add_function(callee);
    model.mutable_graph()->add_node(MakeNode("Wrapper", {"X"}, {"Y"}, "local"));
    try {
      core::builder::GraphBuilder imported(model, SchemaLookup());
      FAIL() << "Expected an unsupported operator for the unresolved function identity";
    } catch (const std::invalid_argument &error) {
      EXPECT_NE(std::string(error.what()).find("unsupported op_type 'LocalNeg'"),
                std::string::npos);
    }
  }
}

TEST(GraphBuilder, RejectsForwardLocalFunctionInsideNestedGraphAttributes) {
  for (const bool repeated_graphs : {false, true}) {
    SCOPED_TRACE(repeated_graphs);
    ModelProto model;
    model.mutable_graph()->set_name("g");
    model.add_opset("", 18);
    FunctionProto wrapper;
    wrapper.set_name("Wrapper");
    wrapper.set_domain("local");
    wrapper.add_input("a");
    wrapper.add_input("condition");
    wrapper.add_output("r");
    wrapper.add_opset("", 18);
    NodeProto call = MakeNode("LocalNeg", {"a"}, {"r"});
    call.set_overload("custom");
    for (int depth = 0; depth < 2; ++depth) {
      AttributeProto attribute;
      attribute.set_name(repeated_graphs ? "body" : "then_branch");
      attribute.set_type(repeated_graphs ? AttributeProto::GRAPHS : AttributeProto::GRAPH);
      if (repeated_graphs) {
        GraphProto *first = attribute.add_graphs();
        first->set_name("first");
        first->add_node(MakeNode("Identity", {"a"}, {"first_result"}));
        first->add_output()->set_name("first_result");
      }
      GraphProto *graph = repeated_graphs ? attribute.add_graphs() : attribute.mutable_g();
      graph->set_name("nested");
      graph->add_node(call);
      graph->add_output()->set_name("r");
      call = repeated_graphs ? MakeNode("Identity", {"a"}, {"r"})
                             : MakeNode("If", {"condition"}, {"r"});
      call.add_attribute(attribute);
      if (!repeated_graphs) {
        attribute.set_name("else_branch");
        call.add_attribute(attribute);
      }
    }
    wrapper.add_node(call);
    model.add_function(wrapper);
    FunctionProto callee = wrapper;
    callee.set_name("LocalNeg");
    callee.set_domain("");
    callee.set_overload("custom");
    callee.ref_input().clear();
    callee.add_input("a");
    callee.ref_node().clear();
    callee.add_node(MakeNode("Identity", {"a"}, {"r"}));
    model.add_function(callee);
    try {
      core::builder::GraphBuilder imported(model, SchemaLookup());
      FAIL() << "Expected an explicit nested forward-call error";
    } catch (const core::builder::BuilderError &error) {
      EXPECT_NE(std::string(error.what()).find("not yet imported"), std::string::npos);
    }
    if (!repeated_graphs) {
      model.ref_functions().clear();
      model.add_function(callee);
      model.add_function(wrapper);
      EXPECT_NO_THROW(core::builder::GraphBuilder imported(model, SchemaLookup()));
    }
  }
}

TEST(GraphBuilder, RejectsForwardLocalFunctionInsideDefaultGraphAttributes) {
  for (const bool repeated_graphs : {false, true}) {
    SCOPED_TRACE(repeated_graphs);
    ModelProto model;
    model.mutable_graph()->set_name("g");
    model.add_opset("", 18);
    FunctionProto wrapper;
    wrapper.set_name("Wrapper");
    wrapper.set_domain("local");
    wrapper.add_input("a");
    wrapper.add_output("r");
    wrapper.add_opset("", 18);
    wrapper.add_node(MakeNode("Identity", {"a"}, {"r"}));
    AttributeProto attribute;
    attribute.set_name("body");
    attribute.set_type(repeated_graphs ? AttributeProto::GRAPHS : AttributeProto::GRAPH);
    GraphProto *graph = repeated_graphs ? attribute.add_graphs() : attribute.mutable_g();
    graph->set_name("default_body");
    NodeProto call = MakeNode("LocalNeg", {"a"}, {"branch_result"});
    call.set_overload("custom");
    graph->add_node(call);
    graph->add_output()->set_name("branch_result");
    wrapper.add_attribute_proto(attribute);
    model.add_function(wrapper);
    FunctionProto callee = wrapper;
    callee.set_name("LocalNeg");
    callee.set_domain("");
    callee.set_overload("custom");
    callee.ref_attribute_proto().clear();
    model.add_function(callee);
    EXPECT_THROW(core::builder::GraphBuilder imported(model, SchemaLookup()),
                 core::builder::BuilderError);
    model.ref_functions().clear();
    model.add_function(callee);
    model.add_function(wrapper);
    EXPECT_NO_THROW(core::builder::GraphBuilder imported(model, SchemaLookup()));
  }
}

TEST(GraphBuilder, NativeTypedFunctionInfersOnImportAndPreservesDeclarationsAfterMove) {
  core::builder::GraphBuilder seed("g", SchemaLookup());
  seed.SetOpsetVersion("", 18);
  seed.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  ModelProto model = seed.ToModel();
  FunctionProto function;
  function.set_name("F");
  function.set_domain("local");
  function.set_doc_string("Function documentation");
  function.set_overload("typed");
  function.add_metadata("purpose", "roundtrip");
  function.add_input("a");
  function.add_output("r");
  function.add_opset("", 18);
  function.add_attribute("required");
  AttributeProto default_attribute;
  default_attribute.set_name("optional");
  default_attribute.set_type(AttributeProto::AttributeType::INT);
  default_attribute.set_i(7);
  function.add_attribute_proto(default_attribute);
  for (const std::string name : {"a", "middle", "r"}) {
    ValueInfoProto value_info = model.graph().input(0);
    value_info.set_name(name);
    value_info.set_doc_string(name + " documentation");
    auto *metadata = value_info.add_metadata_props();
    metadata->set_key("purpose");
    metadata->set_value(name);
    function.add_value_info(value_info);
  }
  function.add_node(MakeNode("Neg", {"a"}, {"middle"}));
  function.add_node(MakeNode("Abs", {"middle"}, {"r"}));
  model.add_function(function);
  core::builder::GraphBuilder builder(model, SchemaLookup());
  auto &local = builder.LocalFunction("F");
  ASSERT_TRUE(local.HasShape("middle"));
  EXPECT_EQ(local.GetShape("middle").Shape(), MakeShape({2, 3}));
  ASSERT_TRUE(local.HasShape("r"));
  local.MakeNode("Identity", {"r"}, {"extra"});
  local.MakeOutput("extra");
  core::builder::GraphBuilder moved(std::move(builder));
  const ModelProto exported = moved.ToModel();
  ASSERT_EQ(exported.functions().size(), 1u);
  const FunctionProto &actual = exported.functions(0);
  EXPECT_EQ(actual.name(), function.name());
  EXPECT_EQ(actual.domain(), function.domain());
  EXPECT_EQ(actual.doc_string(), function.doc_string());
  EXPECT_EQ(actual.overload(), function.overload());
  EXPECT_TRUE(std::any_of(
      actual.opset_import().begin(), actual.opset_import().end(),
      [&](const auto &opset) { return opset.version() == function.opset_import(0).version(); }));
  ASSERT_EQ(actual.attribute().size(), 1u);
  EXPECT_EQ(actual.attribute(0), "required");
  ASSERT_EQ(actual.attribute_proto().size(), 1u);
  EXPECT_EQ(actual.attribute_proto(0).SerializeAsString(), default_attribute.SerializeAsString());
  bool found_metadata = false;
  for (const auto &metadata : actual.metadata_props()) {
    if (metadata.key() == "purpose") {
      EXPECT_EQ(metadata.value(), "roundtrip");
      found_metadata = true;
    }
  }
  EXPECT_TRUE(found_metadata);
  for (const auto &expected : function.value_info()) {
    std::size_t matches = 0;
    for (const auto &value_info : actual.value_info()) {
      if (value_info.name() == expected.name()) {
        ++matches;
        EXPECT_EQ(value_info.doc_string(), expected.doc_string());
        bool found_value_metadata = false;
        for (const auto &metadata : value_info.metadata_props()) {
          if (metadata.key() == "purpose") {
            EXPECT_EQ(metadata.value(), expected.name());
            found_value_metadata = true;
          }
        }
        EXPECT_TRUE(found_value_metadata);
      }
    }
    EXPECT_EQ(matches, 1u) << expected.name();
  }
  ASSERT_EQ(actual.node().size(), 3u);
  ASSERT_EQ(actual.output().size(), 2u);
  EXPECT_EQ(actual.output(1), "extra");
}

TEST(GraphBuilder, NativeFunctionImportsIfWithUnboundAttributesOrUnknownCaptures) {
  for (const bool referenced_attribute : {false, true}) {
    SCOPED_TRACE(referenced_attribute);
    core::builder::GraphBuilder seed("g", SchemaLookup());
    seed.SetOpsetVersion("", 18);
    seed.SetOpsetVersion("local", 1);
    seed.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
    seed.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
    ModelProto model = seed.ToModel();
    FunctionProto function;
    function.set_name("Select");
    function.set_domain("local");
    function.add_input("a");
    function.add_input("condition");
    function.add_output("r");
    function.add_opset("", 18);
    function.add_value_info(model.graph().input(1));
    if (referenced_attribute) {
      ValueInfoProto input = model.graph().input(0);
      input.set_name("a");
      function.add_value_info(input);
      AttributeProto default_type;
      default_type.set_name("dtype");
      default_type.set_type(AttributeProto::AttributeType::INT);
      default_type.set_i(TensorProto::DataType::DOUBLE);
      function.add_attribute_proto(default_type);
    }
    NodeProto select = MakeNode("If", {"condition"}, {"r"});
    for (const std::string name : {"then_branch", "else_branch"}) {
      AttributeProto branch;
      branch.set_name(name);
      branch.set_type(AttributeProto::AttributeType::GRAPH);
      GraphProto *graph = branch.mutable_g();
      graph->set_name(name);
      NodeProto node =
          MakeNode(referenced_attribute ? "Cast" : "Identity", {"a"}, {"branch_result"});
      if (referenced_attribute) {
        AttributeProto reference;
        reference.set_name("to");
        reference.set_type(AttributeProto::AttributeType::INT);
        reference.set_ref_attr_name("dtype");
        node.add_attribute(reference);
      }
      graph->add_node(node);
      graph->add_output()->set_name("branch_result");
      select.add_attribute(branch);
    }
    function.add_node(select);
    model.add_function(function);
    core::builder::GraphBuilder builder(model, SchemaLookup());
    EXPECT_FALSE(builder.LocalFunction("Select").HasShape("r"));
    builder.MakeNode("Select", {"X", "condition"}, {"Y"}, "local");
    ASSERT_TRUE(builder.HasShape("Y"));
    EXPECT_EQ(builder.GetShape("Y").Shape(), MakeShape({2, 3}));
    EXPECT_EQ(builder.GetShape("Y").Dtype(), referenced_attribute
                                                 ? core::symbolic::TensorType::kDouble
                                                 : core::symbolic::TensorType::kFloat);
  }
}

TEST(GraphBuilder, NativeFunctionBindsRequiredAndDefaultAttributes) {
  core::builder::GraphBuilder seed("g", SchemaLookup());
  seed.SetOpsetVersion("", 18);
  seed.SetOpsetVersion("local", 1);
  seed.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  ModelProto model = seed.ToModel();
  FunctionProto function;
  function.set_name("Convert");
  function.set_domain("local");
  function.add_input("a");
  ValueInfoProto input = model.graph().input(0);
  input.set_name("a");
  function.add_value_info(input);
  function.add_output("r");
  function.add_opset("", 18);
  AttributeProto default_type;
  default_type.set_name("dtype");
  default_type.set_type(AttributeProto::AttributeType::INT);
  default_type.set_i(TensorProto::DataType::DOUBLE);
  function.add_attribute_proto(default_type);
  NodeProto cast = MakeNode("Cast", {"a"}, {"r"});
  AttributeProto reference;
  reference.set_name("to");
  reference.set_type(AttributeProto::AttributeType::INT);
  reference.set_ref_attr_name("dtype");
  cast.add_attribute(reference);
  function.add_node(cast);
  model.add_function(function);
  FunctionProto required = function;
  required.set_name("Required");
  required.ref_attribute_proto().clear();
  required.add_attribute("dtype");
  model.add_function(required);
  core::builder::GraphBuilder builder(model, SchemaLookup());
  EXPECT_TRUE(builder.LocalFunction("Convert").HasShape("a"));
  EXPECT_FALSE(builder.LocalFunction("Convert").HasShape("r"));
  builder.MakeNode("Convert", {"X"}, {"default"}, "local");
  EXPECT_EQ(builder.GetShape("default").Dtype(), core::symbolic::TensorType::kDouble);
  utils::RepeatedProtoField<AttributeProto> attributes;
  default_type.set_i(TensorProto::DataType::INT64);
  attributes.push_back(default_type);
  builder.MakeNode("Convert", {"X"}, {"explicit"}, "local", "", attributes);
  EXPECT_EQ(builder.GetShape("explicit").Dtype(), core::symbolic::TensorType::kInt64);
  EXPECT_THROW(builder.MakeNode("Required", {"X"}, {"missing"}, "local"), std::invalid_argument);
  EXPECT_EQ(builder.Compute().Size(), builder.Nodes().size());
  builder.MakeNode("Required", {"X"}, {"provided"}, "local", "", attributes);
  EXPECT_EQ(builder.GetShape("provided").Dtype(), core::symbolic::TensorType::kInt64);
  const ModelProto exported = builder.ToModel();
  ASSERT_EQ(exported.functions(0).attribute_proto().size(), 1u);
  EXPECT_EQ(exported.functions(0).node(0).attribute(0).ref_attr_name(), "dtype");
}

TEST(GraphBuilder, NativeFunctionSeedsLateIntermediateTags) {
  core::builder::GraphBuilder seed("g", SchemaLookup());
  seed.SetOpsetVersion("", 18);
  ModelProto model = seed.ToModel();
  FunctionProto function;
  function.set_name("Tagged");
  function.set_domain("local");
  function.add_input("a");
  function.add_output("r");
  function.add_opset("", 18);
  function.add_node(MakeNode("Abs", {"a"}, {"intermediate"}));
  function.add_node(MakeNode("Abs", {"intermediate"}, {"r"}));
  auto *declared = function.add_value_info();
  declared->set_name("intermediate");
  auto *tag = declared->add_metadata_props();
  tag->set_key(core::compute::kValueTagMetadataKey);
  tag->set_value("shape");
  model.add_function(function);

  core::builder::GraphBuilder builder(model, SchemaLookup());
  auto &local = builder.LocalFunction("Tagged");
  EXPECT_EQ(local.Compute().ValueTags().at("intermediate"), "shape");
  const FunctionProto exported = local.ToFunction("local");
  const auto release =
      std::find_if(exported.node()[1].metadata_props().begin(),
                   exported.node()[1].metadata_props().end(), [](const auto &entry) {
                     return entry.key() == core::compute::kReleaseAfterShapeTagMetadataKey;
                   });
  ASSERT_NE(release, exported.node()[1].metadata_props().end());
  EXPECT_EQ(release->value(), "intermediate");
}

TEST(GraphBuilder, NativeImportRetainsRangedStaleAnnotationWithoutSeedingTags) {
  core::builder::GraphBuilder seed("g", SchemaLookup(), {{"", 18}});
  seed.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2}));
  seed.MakeNode("Identity", {"X"}, {"Y"});
  seed.MakeOutput("Y");
  ModelProto model = seed.ToModel();
  auto *stale = model.mutable_graph()->add_value_info();
  stale->set_name("T");
  auto *type = stale->mutable_type()->mutable_tensor_type();
  type->set_elem_type(TensorProto::FLOAT);
  type->mutable_shape()->add_dim()->set_dim_param("N_0");
  auto *tag = stale->add_metadata_props();
  tag->set_key(core::compute::kValueTagMetadataKey);
  tag->set_value("shape");
  auto *range = model.mutable_graph()->add_metadata_props();
  range->set_key("onnx_light.dim.max.N_0");
  range->set_value("64");

  core::builder::GraphBuilder builder(model, SchemaLookup());
  EXPECT_FALSE(builder.HasName("T"));
  EXPECT_FALSE(builder.HasShape("T"));
  EXPECT_NE(builder.UniqueDimensionName("N"), "N_0");
  EXPECT_EQ(builder.Compute().ValueTags().count("T"), 0u);
  EXPECT_EQ(builder.RemoveUnusedNodes(), 0u);
  EXPECT_EQ(builder.Compute().ValueTags().count("T"), 0u);
  const GraphProto graph = builder.ToGraph();
  ASSERT_EQ(graph.value_info().size(), 1u);
  EXPECT_EQ(graph.value_info(0).name(), "T");
  EXPECT_EQ(graph.value_info(0).type().tensor_type().shape().dim(0).dim_param(), "N_0");
}

TEST(GraphBuilder, NativeFunctionRejectsRecursionAndWrongArity) {
  core::builder::GraphBuilder seed("g", SchemaLookup());
  seed.SetOpsetVersion("", 18);
  seed.SetOpsetVersion("local", 1);
  seed.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  ModelProto model = seed.ToModel();
  FunctionProto function;
  function.set_name("Recursive");
  function.set_domain("local");
  function.add_opset("local", 1);
  function.add_input("a");
  function.add_output("r");
  function.add_node(MakeNode("Recursive", {"a"}, {"r"}, "local"));
  model.add_function(function);
  EXPECT_THROW(core::builder::GraphBuilder imported(model, SchemaLookup()),
               core::builder::BuilderError);
  function.add_opset("", 18);
  function.ref_node().clear();
  function.add_node(MakeNode("Identity", {"a"}, {"r"}));
  model.ref_functions().clear();
  model.add_function(function);
  core::builder::GraphBuilder builder(model, SchemaLookup());
  EXPECT_THROW(builder.MakeNode("Recursive", {"X", "X"}, {"arity"}, "local"),
               std::invalid_argument);
}

TEST(GraphBuilder, NativeUnknownRankIsNotScalar) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  ValueInfoProto unknown;
  unknown.set_name("unknown");
  unknown.mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::DataType::FLOAT);
  builder.MakeInput(unknown);
  EXPECT_FALSE(builder.HasShape("unknown"));
  builder.MakeInput("scalar", core::symbolic::TensorType::kFloat, MakeShape({}));
  ASSERT_TRUE(builder.HasShape("scalar"));
  EXPECT_EQ(builder.GetShape("scalar").Shape().Rank(), 0u);
  builder.MakeNode("MatMul", {"unknown", "unknown"}, {"deferred"});
  EXPECT_FALSE(builder.HasShape("deferred"));
  EXPECT_THROW(builder.MakeNode("MatMul", {"scalar", "scalar"}, {"invalid"}),
               std::invalid_argument);
}

TEST(GraphBuilder, NativeIfInfersCapturedOutputsBeforeCastLike) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  builder.SetOpsetVersion("", 18);
  builder.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  utils::RepeatedProtoField<AttributeProto> attributes;
  for (const std::string name : {"then_branch", "else_branch"}) {
    auto &branch = builder.MakeSubgraph(name);
    branch.MakeNode("Identity", {"X"}, {"branch_result"});
    branch.MakeOutput("branch_result");
    AttributeProto reference;
    reference.set_name(name + "_ref");
    reference.set_type(AttributeProto::AttributeType::STRING);
    reference.set_s(name);
    attributes.push_back(reference);
  }
  builder.MakeNode("If", {"condition"}, {"selected"}, "", "", attributes);
  ASSERT_TRUE(builder.HasShape("selected"));
  builder.MakeNode("CastLike", {"selected", "X"}, {"Y"});
  EXPECT_EQ(builder.GetShape("Y").Shape(), MakeShape({2, 3}));
  builder.MakeOutput("Y");
  core::builder::GraphBuilder imported(builder.ToModel(), SchemaLookup());
  EXPECT_EQ(imported.GetShape("selected").Shape(), MakeShape({2, 3}));
}

TEST(GraphBuilder, NativeSubgraphRejectsAncestorShadowing) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  auto &branch = builder.MakeSubgraph("branch");
  EXPECT_THROW(branch.MakeNode("Identity", {"X"}, {"X"}), core::builder::BuilderError);
  EXPECT_THROW(branch.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3})),
               core::builder::BuilderError);
  branch.MakeNode("Identity", {"X"}, {"Y"});
  EXPECT_EQ(branch.GetShape("Y").Shape(), MakeShape({2, 3}));
}

TEST(GraphBuilder, NativeCleanupPrunesInitializersWithoutNodes) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  builder.MakeInput("public", core::symbolic::TensorType::kFloat, MakeShape({1}));
  builder.MakeInitializer(MakeInitializer<float>("public", {1}, {1.0f}));
  builder.MakeInitializer(MakeInitializer<float>("output", {1}, {2.0f}));
  builder.MakeInitializer(MakeInitializer<float>("orphan", {1}, {3.0f}));
  builder.MakeOutput("output");
  EXPECT_EQ(builder.RemoveUnusedNodes(), 0u);
  ASSERT_EQ(builder.Initializers().size(), 2u);
  EXPECT_EQ(builder.Initializers()[0].name(), "public");
  EXPECT_EQ(builder.Initializers()[1].name(), "output");
  const GraphProto graph = builder.ToGraph();
  EXPECT_EQ(graph.value_info().size(), 0u);
  EXPECT_EQ(graph.input().size(), 1u);
}

TEST(GraphBuilder, NativeCleanupRetainsInitializerCapturedByLiveBranch) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
  builder.MakeInitializer(MakeInitializer<float>("captured", {1}, {1.0f}));
  builder.MakeInitializer(MakeInitializer<float>("orphan", {1}, {2.0f}));
  builder.MakeNode("Neg", {"orphan"}, {"dead"});
  utils::RepeatedProtoField<AttributeProto> attributes;
  for (const std::string name : {"then_branch", "else_branch"}) {
    auto &branch = builder.MakeSubgraph(name);
    branch.MakeNode("Identity", {"captured"}, {"branch_result"});
    branch.MakeOutput("branch_result");
    AttributeProto reference;
    reference.set_name(name + "_ref");
    reference.set_type(AttributeProto::AttributeType::STRING);
    reference.set_s(name);
    attributes.push_back(reference);
  }
  builder.MakeNode("If", {"condition"}, {"Y"}, "", "", attributes);
  builder.MakeOutput("Y");
  EXPECT_EQ(builder.RemoveUnusedNodes(), 1u);
  ASSERT_EQ(builder.Initializers().size(), 1u);
  EXPECT_EQ(builder.Initializers()[0].name(), "captured");
  EXPECT_EQ(builder.ToGraph().value_info().size(), 0u);
}

TEST(GraphBuilder, NativeFunctionSnapshotsRefreshAfterMutations) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("local", 1);
  auto &function = builder.MakeLocalFunction("F", "local");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  function.MakeNode("Identity", {"a"}, {"r"});
  function.MakeNode("Neg", {"a"}, {"dead"});
  function.MakeOutput("r");
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("F", {"X"}, {"result"}, "local");
  const FunctionProto definition = *builder.Shapes().GetLocalFunction("local:F");
  ASSERT_EQ(definition.node().size(), 2u);

  auto &growing_function = builder.MakeLocalFunction("Identity", "local");
  growing_function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  std::string previous = "a";
  for (int i = 0; i < 16; ++i) {
    const std::string output = "inner_" + std::to_string(i);
    growing_function.MakeNode("Identity", {previous}, {output});
    previous = output;
    builder.MakeNode("Identity", {"X"}, {"ordinary_" + std::to_string(i)});
    EXPECT_EQ(builder.Shapes().GetLocalFunction("local:F")->node().size(), 2u);
    EXPECT_TRUE(builder.Shapes().HasLocalFunction("local:Identity"));
  }
  growing_function.MakeOutput(previous);
  EXPECT_TRUE(builder.Shapes().HasLocalFunction("local:Identity"));
  builder.MakeNode("Identity", {"X"}, {"from_growing"}, "local");
  EXPECT_EQ(builder.GetShape("from_growing").Shape(), MakeShape({2, 3}));
  ASSERT_NE(builder.Shapes().GetLocalFunction("local:Identity"), nullptr);
  EXPECT_EQ(builder.Shapes().GetLocalFunction("local:Identity")->node().size(), 16u);

  EXPECT_EQ(function.RemoveUnusedNodes(), 1u);
  EXPECT_EQ(builder.Shapes().GetLocalFunction("local:F")->node().size(), 1u);
  builder.MakeNode("Add", {"result", "X"}, {"ordinary_after_edit"});
  EXPECT_EQ(builder.Shapes().GetLocalFunction("local:F")->node().size(), 1u);
  builder.MakeNode("F", {"X"}, {"after_edit"}, "local");
  ASSERT_NE(builder.Shapes().GetLocalFunction("local:F"), nullptr);
  EXPECT_EQ(builder.Shapes().GetLocalFunction("local:F")->node().size(), 1u);
  EXPECT_EQ(builder.GetShape("after_edit").Shape(), MakeShape({2, 3}));
  EXPECT_EQ(definition.node().size(), 2u);
}

TEST(GraphBuilder, NativeDemandRefreshDiscardsRemovedFunctions) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("local", 1);
  auto &function = builder.MakeLocalFunction("F", "local");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  function.MakeNode("Identity", {"a"}, {"r"});
  function.MakeOutput("r");
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("F", {"X"}, {"result"}, "local");
  builder.MakeOutput("result");
  const FunctionProto snapshot = *builder.Shapes().GetLocalFunction("local:F");
  EXPECT_EQ(builder.InlineLocalFunctions(), 1u);
  EXPECT_FALSE(builder.HasLocalFunction("F"));
  builder.MakeNode("F", {"X"}, {"unregistered"}, "local");
  EXPECT_FALSE(builder.HasShape("unregistered"));
  EXPECT_FALSE(builder.Shapes().HasLocalFunction("local:F"));
  EXPECT_EQ(snapshot.name(), "F");
}

TEST(GraphBuilder, NativeGraphReferencesRefreshLateFunctionDefinitions) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("local", 1);
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("condition", core::symbolic::TensorType::kBool, MakeShape({}));
  utils::RepeatedProtoField<AttributeProto> attributes;
  for (const std::string name : {"then_branch", "else_branch"}) {
    auto &branch = builder.MakeSubgraph(name);
    branch.MakeNode("F", {"X"}, {"branch_result"}, "local");
    branch.MakeOutput("branch_result");
    EXPECT_FALSE(branch.HasShape("branch_result"));
    AttributeProto reference;
    reference.set_name(name + "_ref");
    reference.set_type(AttributeProto::AttributeType::STRING);
    reference.set_s(name);
    attributes.push_back(reference);
  }
  auto &function = builder.MakeLocalFunction("F", "local");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  function.MakeNode("Identity", {"a"}, {"r"});
  function.MakeOutput("r");
  EXPECT_TRUE(builder.Shapes().HasLocalFunction("local:F"));
  EXPECT_EQ(builder.Subgraph("then_branch").GetShape("branch_result").Shape(), MakeShape({2, 3}));
  builder.MakeNode("If", {"condition"}, {"selected"}, "", "", attributes);
  EXPECT_EQ(builder.GetShape("selected").Shape(), MakeShape({2, 3}));
  EXPECT_EQ(builder.Subgraph("then_branch").GetShape("branch_result").Shape(), MakeShape({2, 3}));
  const std::string snapshot = builder.Shapes().GetLocalFunction("local:F")->SerializeAsString();
  builder.MakeNode("CastLike", {"selected", "X"}, {"Y"});
  EXPECT_EQ(builder.GetShape("Y").Shape(), MakeShape({2, 3}));
  EXPECT_EQ(builder.Shapes().GetLocalFunction("local:F")->SerializeAsString(), snapshot);
}

TEST(GraphBuilder, NativeDefaultInitializerValidatesDeclaredTensor) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
  const std::vector<TensorProto> incompatible = {
      MakeInitializer<int64_t>("x", {2}, {1, 2}), MakeInitializer<float>("x", {1, 2}, {1.0f, 2.0f}),
      MakeInitializer<float>("x", {3}, {1.0f, 2.0f, 3.0f})};
  for (const TensorProto &tensor : incompatible) {
    EXPECT_THROW(builder.MakeInitializer(tensor), core::builder::BuilderError);
    EXPECT_TRUE(builder.Initializers().empty());
    EXPECT_EQ(builder.GetShape("x").Dtype(), core::symbolic::TensorType::kFloat);
    EXPECT_EQ(builder.GetShape("x").Shape(), MakeShape({2}));
  }
  const TensorProto compatible = MakeInitializer<float>("x", {2}, {1.0f, 2.0f});
  EXPECT_EQ(builder.MakeInitializer(compatible), "x");
  ASSERT_EQ(builder.Initializers().size(), 1u);
  EXPECT_THROW(builder.MakeInitializer(compatible), core::builder::BuilderError);
}

TEST(GraphBuilder, NativeDefaultInitializerAllowsSymbolicAndUnknownDimensions) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  ValueInfoProto input;
  input.set_name("x");
  auto *type = input.mutable_type()->mutable_tensor_type();
  type->set_elem_type(TensorProto::DataType::FLOAT);
  type->mutable_shape()->add_dim()->set_dim_param("batch");
  type->mutable_shape()->add_dim()->set_dim_param("");
  type->mutable_shape()->add_dim()->set_dim_value(3);
  builder.MakeInput(input);
  const auto expected_shape = builder.GetShape("x").Shape();
  EXPECT_EQ(
      builder.MakeInitializer(MakeInitializer<float>("x", {2, 4, 3}, std::vector<float>(24, 1.0f))),
      "x");
  EXPECT_EQ(builder.GetShape("x").Shape(), expected_shape);
  const auto &declared = builder.Inputs()[0].type().tensor_type().shape();
  EXPECT_EQ(declared.dim(0).dim_param(), "batch");
  EXPECT_FALSE(declared.dim(1).has_dim_value());
  EXPECT_TRUE(declared.dim(1).has_dim_param());
  EXPECT_TRUE(declared.dim(1).dim_param().empty());
  EXPECT_EQ(declared.dim(2).dim_value(), 3);
}

TEST(GraphBuilder, NativeDefaultInitializerAllowsUnknownRankAndType) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  ValueInfoProto input;
  input.set_name("unknown_rank");
  input.mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::DataType::FLOAT);
  builder.MakeInput(input);
  EXPECT_EQ(builder.MakeInitializer(MakeInitializer<float>("unknown_rank", {2}, {1.0f, 2.0f})),
            "unknown_rank");
  EXPECT_FALSE(builder.Inputs()[0].type().tensor_type().has_shape());
  EXPECT_FALSE(builder.Compute().Shapes().Has("unknown_rank"));
  ValueInfoProto untyped;
  untyped.set_name("untyped");
  builder.MakeInput(untyped);
  EXPECT_EQ(builder.MakeInitializer(MakeInitializer<int64_t>("untyped", {1}, {1})), "untyped");
  builder.MakeInput("scalar", core::symbolic::TensorType::kFloat, MakeShape({}));
  EXPECT_THROW(builder.MakeInitializer(MakeInitializer<float>("scalar", {1}, {1.0f})),
               core::builder::BuilderError);
  EXPECT_EQ(builder.MakeInitializer(MakeInitializer<float>("scalar", {}, {1.0f})), "scalar");
}

TEST(GraphBuilder, NativeDefaultInitializerRejectsNonTensorInput) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  ValueInfoProto input;
  input.set_name("sequence");
  input.mutable_type()
      ->mutable_sequence_type()
      ->mutable_elem_type()
      ->mutable_tensor_type()
      ->set_elem_type(TensorProto::DataType::FLOAT);
  builder.MakeInput(input);
  EXPECT_THROW(builder.MakeInitializer(MakeInitializer<float>("sequence", {1}, {1.0f})),
               core::builder::BuilderError);
  EXPECT_TRUE(builder.Initializers().empty());
}

} // namespace Test
