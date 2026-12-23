// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_graph_builder_helpers.h"

#include "onnx_helper.h"
#include "onnx_proto/onnx_ort_flatbuffers.h"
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

using graph_builder_test::MakeShape;
using graph_builder_test::SchemaLookup;

namespace {

StructTypeProto BuilderRecord(uint64_t id = 1) {
  StructTypeProto type;
  type.set_type_id(id);
  type.set_name("record");
  auto *field = type.mutable_structure()->add_field();
  field->set_name("scale");
  auto *tensor = field->mutable_type()->mutable_tensor_type();
  tensor->set_elem_type(TensorProto::FLOAT);
  tensor->mutable_shape();
  field = type.mutable_structure()->add_field();
  field->set_name("codes");
  auto *packing = field->mutable_type()->mutable_struct_type()->mutable_bit_packing();
  packing->set_dimension(uint64_t{2});
  auto *component = packing->add_component();
  component->set_name("nibble");
  component->set_bit_width(uint32_t{4});
  field = type.mutable_structure()->add_field();
  field->set_name("offsets");
  auto *array = field->mutable_type()->mutable_struct_type()->mutable_array();
  array->set_dimension(uint64_t{3});
  tensor = array->mutable_element_type()->mutable_tensor_type();
  tensor->set_elem_type(TensorProto::UINT8);
  tensor->mutable_shape();
  field = type.mutable_structure()->add_field();
  field->set_name("constant");
  *field->mutable_constant() = MakeInitializer<float>("", {}, {2.f});
  return type;
}

EncodedValueProto BuilderEncoded(const std::string &name, uint64_t id = 1, std::size_t bytes = 16) {
  EncodedValueProto value;
  value.set_name(name);
  value.mutable_struct_type()->set_type_ref(id);
  value.set_raw_data(std::string(bytes, '\x2a'));
  return value;
}

ValueInfoProto BuilderStructuredInfo(const std::string &name, uint64_t id = 1) {
  ValueInfoProto info;
  info.set_name(name);
  info.mutable_type()->mutable_struct_type()->set_type_ref(id);
  return info;
}

// Returns a view with one FLOAT column of two rows stored in `initializer`.
ViewProto BuilderView(const std::string &name, const std::string &initializer) {
  ViewProto view;
  view.set_name(name);
  auto *block = view.add_blocks();
  block->add_column_names("a");
  block->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  block->set_initializer(initializer);
  return view;
}

} // namespace

TEST(GraphBuilder, AdoptedSubgraphSharesDimensionReservations) {
  core::builder::GraphBuilder root("root");
  EXPECT_EQ(root.UniqueDimensionName(), "dim_0");
  auto &body = root.MakeSubgraph("body");
  EXPECT_EQ(body.UniqueDimensionName(), "dim_1");

  core::builder::GraphBuilder donor("body");
  donor.MakeInput("x", core::symbolic::TensorType::kFloat, {core::symbolic::SymDim("dim_2")});
  auto &leaf = donor.MakeSubgraph("leaf");
  leaf.MakeInput("y", core::symbolic::TensorType::kFloat, {core::symbolic::SymDim("dim_3")});
  EXPECT_EQ(leaf.UniqueDimensionName("nested"), "nested_0");
  body = std::move(donor);

  EXPECT_EQ(root.UniqueDimensionName(), "dim_4");
  EXPECT_EQ(body.UniqueDimensionName(), "dim_5");
  EXPECT_EQ(leaf.UniqueDimensionName(), "dim_6");
  EXPECT_EQ(root.UniqueDimensionName("nested"), "nested_1");
}

TEST(GraphBuilderStructured, ReservesDimensionsInReferencedRecordAndArrayFields) {
  core::builder::GraphBuilder builder("graph");
  auto type = BuilderRecord();
  auto &fields = type.mutable_structure()->ref_field();
  fields[0].mutable_type()->mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_param(
      "batch_0");
  fields[2]
      .mutable_type()
      ->mutable_struct_type()
      ->mutable_array()
      ->mutable_element_type()
      ->mutable_tensor_type()
      ->mutable_shape()
      ->add_dim()
      ->set_dim_param("batch_1");
  builder.MakeStructType(type);
  builder.MakeInput(BuilderStructuredInfo("record"));
  EXPECT_EQ(builder.UniqueDimensionName("batch"), "batch_2");
}

TEST(GraphBuilder, AdoptedHomonymousSubgraphsKeepIndependentInferredNames) {
  core::builder::GraphBuilder root("root");
  core::builder::GraphBuilder left("left");
  core::builder::GraphBuilder right("right");
  auto &left_leaf = left.MakeSubgraph("leaf");
  auto &right_leaf = right.MakeSubgraph("leaf");
  EXPECT_EQ(left_leaf.UniqueDimensionName("axis"), "axis_0");
  EXPECT_EQ(right_leaf.UniqueDimensionName("axis"), "axis_0");
  auto left_before = left_leaf.Shapes().MakeChildContext("inference");
  auto right_before = right_leaf.Shapes().MakeChildContext("inference");
  const std::string first_topk = left_before.TopKKDimName("k");
  EXPECT_EQ(right_before.TopKKDimName("k"), first_topk);
  root.MakeSubgraph("left") = std::move(left);
  root.MakeSubgraph("right") = std::move(right);
  auto left_shapes = left_leaf.Shapes().MakeChildContext("inference");
  auto right_shapes = right_leaf.Shapes().MakeChildContext("inference");
  EXPECT_EQ(left_shapes.TopKKDimName("k"), first_topk);
  EXPECT_NE(left_shapes.TopKKDimName("k"), right_shapes.TopKKDimName("k"));
  EXPECT_NE(left_shapes.InferredDimensionName("axis_0"),
            right_shapes.InferredDimensionName("axis_0"));
}

TEST(GraphBuilderStructured, NativeRoundtripPreservesDeclarationsAndMetadata) {
  ModelProto model;
  model.set_ir_version(10);
  model.set_producer_name("original");
  model.set_doc_string("model documentation");
  model.add_opset("", 23);
  model.ref_struct_types().push_back(BuilderRecord());
  auto *graph = model.mutable_graph();
  graph->set_name("native");
  graph->set_doc_string("graph documentation");
  *graph->add_extended_initializer()->mutable_encoded_value() = BuilderEncoded("weight");
  graph->add_value_info(BuilderStructuredInfo("weight"))->set_doc_string("encoded descriptor");
  graph->add_value_info(BuilderStructuredInfo("result"));
  graph->add_initializer(MakeInitializer<float>("scale", {}, {2.f}));
  auto *annotation = graph->add_quantization_annotation();
  annotation->set_tensor_name("weight");
  auto *parameter = annotation->add_quant_parameter_tensor_names();
  parameter->set_key("SCALE_TENSOR");
  parameter->set_value("scale");
  auto *node = graph->add_node();
  node->set_op_type("Identity");
  node->add_input("weight");
  node->add_output("result");
  node->set_doc_string("node documentation");
  auto *metadata = node->add_metadata_props();
  metadata->set_key("application");
  metadata->set_value("retained");
  graph->add_output(BuilderStructuredInfo("result"));
  graph->ref_output()[0].mutable_type()->set_denotation("DECLARED_RECORD");
  core::builder::GraphBuilder builder(model, SchemaLookup());
  EXPECT_EQ(builder.Shapes().GetEncodedLayout("weight").element_bits, 64u);
  EXPECT_EQ(builder.Shapes().GetEncodedLayout("weight").record_count, 2u);
  auto exported = builder.ToModel();
  EXPECT_EQ(exported.ir_version(), 10);
  EXPECT_EQ(exported.producer_name(), "original");
  EXPECT_EQ(exported.doc_string(), model.doc_string());
  EXPECT_EQ(exported.graph().doc_string(), graph->doc_string());
  ASSERT_EQ(exported.graph().quantization_annotation().size(), 1u);
  EXPECT_EQ(exported.graph().quantization_annotation()[0].SerializeAsString(),
            annotation->SerializeAsString());
  EXPECT_TRUE(std::any_of(exported.graph().value_info().begin(),
                          exported.graph().value_info().end(), [](const auto &value) {
                            return value.name() == "weight" &&
                                   value.doc_string() == "encoded descriptor";
                          }));
  EXPECT_EQ(exported.graph().node()[0].doc_string(), node->doc_string());
  EXPECT_TRUE(std::any_of(exported.graph().node()[0].metadata_props().begin(),
                          exported.graph().node()[0].metadata_props().end(), [](const auto &entry) {
                            return entry.key() == "application" && entry.value() == "retained";
                          }));
  ASSERT_EQ(exported.struct_types().size(), 1u);
  EXPECT_EQ(exported.struct_types()[0].SerializeAsString(),
            model.struct_types()[0].SerializeAsString());
  ASSERT_EQ(exported.graph().extended_initializer().size(), 1u);
  EXPECT_EQ(exported.graph().extended_initializer()[0].encoded_value().SerializeAsString(),
            graph->extended_initializer()[0].encoded_value().SerializeAsString());
  EXPECT_EQ(exported.graph().output()[0].type().SerializeAsString(),
            graph->output()[0].type().SerializeAsString());
  core::shapes::ShapesContext context;
  context.ComputeShapeModel(exported);
  context.ApplyInferredShapesToModel(exported);
  EXPECT_EQ(exported.graph().output()[0].type().denotation(), "DECLARED_RECORD");
  EXPECT_NO_THROW(VerifyModel(exported));
  EXPECT_THROW(SerializeModelToOrtFlatbuffers(exported, {}), std::invalid_argument);
  EXPECT_THROW(builder.ToStandardModel(), core::builder::BuilderError);
  EXPECT_THROW(builder.ToFunction(), core::builder::BuilderError);
}

TEST(GraphBuilderStructured, NativeFunctionReplaysLateStructuredDeclarations) {
  ModelProto model;
  model.set_ir_version(10);
  model.add_opset("", 23);
  model.add_opset("custom", 1);
  model.ref_struct_types().push_back(BuilderRecord());
  model.mutable_graph()->set_name("g");
  FunctionProto function;
  function.set_name("Structured");
  function.set_domain("local");
  function.add_output("result");
  function.add_opset("", 23);
  function.add_opset("custom", 1);
  function.add_node(MakeNode("Unknown", {}, {"intermediate"}, "custom"));
  function.add_node(MakeNode("Identity", {"intermediate"}, {"result"}));
  function.add_value_info(BuilderStructuredInfo("intermediate"));
  model.add_function(function);

  core::builder::GraphBuilder builder(model, SchemaLookup());
  const auto &local = builder.LocalFunction("Structured");
  ASSERT_TRUE(local.Shapes().HasType("intermediate"));
  ASSERT_TRUE(local.Shapes().HasType("result"));
  EXPECT_TRUE(local.Shapes().GetType("result").has_struct_type());
  EXPECT_EQ(local.Shapes().GetType("result").struct_type().type_ref(), 1u);
}

TEST(GraphBuilderStructured, RetainsStructuredInputAndIdentityOutput) {
  core::builder::GraphBuilder builder("typed", SchemaLookup(), {{"", 28}});
  builder.MakeStructType(BuilderRecord());
  builder.MakeInput(BuilderStructuredInfo("x"));
  builder.MakeNode("Identity", {"x"}, {"y"});
  builder.MakeOutput("y");
  EXPECT_TRUE(builder.Shapes().HasType("y"));
  const auto model = builder.ToModel();
  EXPECT_TRUE(model.graph().input()[0].type().has_struct_type());
  ASSERT_TRUE(model.graph().output()[0].type().has_struct_type());
  EXPECT_EQ(model.graph().output()[0].type().struct_type().type_ref(), 1u);
}

TEST(GraphBuilderStructured, InfersConstructionMetadataExactlyOnce) {
  core::builder::GraphBuilder builder("typed", SchemaLookup(), {{"", 28}});
  builder.MakeStructType(BuilderRecord());
  builder.MakeInput(BuilderStructuredInfo("x"));
  auto &compute = const_cast<core::compute::ComputeContext &>(builder.Compute());
  compute.Shapes().set_events_enabled(true);
  compute.set_events_enabled(true);

  builder.MakeNode("Identity", {"x"}, {"y"});
  builder.MakeOutput("y");
  const auto count_shape_inference = [&]() {
    return std::count_if(compute.Shapes().Events().begin(), compute.Shapes().Events().end(),
                         [](const auto &event) {
                           return event.action == core::shapes::ShapeEventAction::kComputeNode;
                         });
  };
  EXPECT_EQ(count_shape_inference(), 1);
  EXPECT_TRUE(compute.Events().empty());

  const auto first = builder.ToModel();
  EXPECT_EQ(count_shape_inference(), 1);
  EXPECT_TRUE(compute.Events().empty());
  EXPECT_TRUE(first.graph().output()[0].type().has_struct_type());

  const auto second = builder.ToModel();
  EXPECT_EQ(count_shape_inference(), 1);
  EXPECT_TRUE(compute.Events().empty());
  EXPECT_EQ(second.SerializeAsString(), first.SerializeAsString());
}

TEST(GraphBuilderStructured, RejectsBadPayloadAndNamesWithoutMutation) {
  core::builder::GraphBuilder builder("invalid", SchemaLookup(), {{"", 28}});
  builder.MakeStructType(BuilderRecord());
  EXPECT_THROW(builder.MakeEncodedInitializer(BuilderEncoded("bad", 1, 7)), std::invalid_argument);
  EXPECT_FALSE(builder.HasName("bad"));
  EXPECT_TRUE(builder.ExtendedInitializers().empty());
  EXPECT_THROW(builder.MakeEncodedInitializer(BuilderEncoded("missing", 999)),
               std::invalid_argument);
  EXPECT_FALSE(builder.HasName("missing"));
  builder.MakeEncodedInitializer(BuilderEncoded("weight"));
  EXPECT_THROW(builder.MakeEncodedInitializer(BuilderEncoded("weight")),
               core::builder::BuilderError);
  EXPECT_THROW(builder.MakeInitializer(MakeInitializer<float>("weight", {}, {1.f})),
               core::builder::BuilderError);
  EXPECT_THROW(builder.MakeNode("Identity", {"weight"}, {"weight"}), core::builder::BuilderError);
  EXPECT_THROW(builder.MakeStructType(BuilderRecord()), std::invalid_argument);
  EXPECT_EQ(builder.Shapes().StructTypes().size(), 1u);
  builder.MakeStructType(BuilderRecord(2));
  EXPECT_THROW(builder.MakeOutput(BuilderStructuredInfo("weight", 2)), core::builder::BuilderError);
  EXPECT_THROW(builder.MakeOutput(BuilderStructuredInfo("weight", 999)), std::invalid_argument);
  EXPECT_THROW(builder.MakeOutput("weight", core::symbolic::TensorType::kFloat, MakeShape({4})),
               core::builder::BuilderError);
  EXPECT_TRUE(builder.Outputs().empty());
  EXPECT_EQ(builder.Shapes().GetEncodedLayout("weight").record_count, 2u);
}

TEST(GraphBuilderStructured, DeduplicatesOnlyCompleteSemanticIdentity) {
  core::builder::GraphBuilder builder("dedup", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("custom", 1);
  builder.MakeStructType(BuilderRecord(1));
  auto distinct = BuilderRecord(2);
  *distinct.mutable_structure()->ref_field()[3].mutable_constant() =
      MakeInitializer<float>("", {}, {3.f});
  builder.MakeStructType(distinct);
  builder.MakeEncodedInitializer(BuilderEncoded("first"));
  builder.MakeEncodedInitializer(BuilderEncoded("duplicate"));
  builder.MakeEncodedInitializer(BuilderEncoded("different_type", 2));
  builder.MakeEncodedInitializer(BuilderEncoded("short", 1, 8));
  builder.MakeEncodedInitializer(BuilderEncoded("public_output"));
  builder.MakeNode("Consume", {"duplicate", "different_type"}, {"result"}, "custom");
  builder.MakeOutput("result");
  builder.MakeOutput(BuilderStructuredInfo("public_output"));
  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 1u);
  ASSERT_EQ(builder.ExtendedInitializers().size(), 4u);
  EXPECT_EQ(builder.Shapes().GetEncodedLayout("first").record_count, 2u);
  EXPECT_EQ(builder.Shapes().GetEncodedLayout("short").record_count, 1u);
  EXPECT_EQ(builder.Nodes()[0].input(0), "first");
  EXPECT_EQ(builder.Nodes()[0].input(1), "different_type");
  EXPECT_FALSE(builder.Shapes().HasEncodedValue("duplicate"));
  EXPECT_EQ(builder.ToModel().graph().extended_initializer().size(), 4u);
}

TEST(GraphBuilderStructured, PrunesEncodedInitializersAndKeepsCapturedValues) {
  core::builder::GraphBuilder builder("captures", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("custom", 1);
  builder.MakeStructType(BuilderRecord());
  builder.MakeEncodedInitializer(BuilderEncoded("live"));
  builder.MakeEncodedInitializer(BuilderEncoded("dead"));
  auto &child = builder.MakeSubgraph("body");
  child.MakeNode("Identity", {"live"}, {"local_live"});
  child.MakeOutput(BuilderStructuredInfo("local_live"));
  AttributeProto attr;
  attr.set_name("body_ref");
  attr.set_type(AttributeProto::STRING);
  attr.set_s("body");
  utils::RepeatedProtoField<AttributeProto> attrs;
  attrs.push_back(attr);
  builder.MakeNode("Capture", {}, {"result"}, "custom", "", attrs);
  builder.MakeOutput("result");
  EXPECT_EQ(builder.RemoveUnusedNodes(), 0u);
  ASSERT_EQ(builder.ExtendedInitializers().size(), 1u);
  EXPECT_EQ(builder.ExtendedInitializers()[0].name(), "live");
  EXPECT_FALSE(builder.Shapes().HasEncodedValue("dead"));
  const auto model = builder.ToModel();
  EXPECT_EQ(model.graph().node()[0].attribute()[0].g().output()[0].name(), "local_live");
}

TEST(GraphBuilderStructured, ViewsAndTheirInitializersSurviveCleanup) {
  core::builder::GraphBuilder builder("views", SchemaLookup(), {{"", 28}});
  EXPECT_THROW(builder.MakeViewInitializer(BuilderView("table", "values")), std::invalid_argument);
  EXPECT_FALSE(builder.HasName("table"));
  builder.MakeInitializer(MakeInitializer<float>("first", {1, 2}, {1.f, 2.f}));
  builder.MakeInitializer(MakeInitializer<float>("values", {1, 2}, {1.f, 2.f}));
  builder.MakeInitializer(MakeInitializer<float>("dead", {1, 2}, {3.f, 4.f}));
  EXPECT_EQ(builder.MakeViewInitializer(BuilderView("table", "values")), "table");
  // The view type is available immediately for incremental inference.
  ASSERT_TRUE(builder.Shapes().HasType("table"));
  EXPECT_TRUE(builder.Shapes().GetType("table").has_view_type());
  EXPECT_THROW(builder.MakeViewInitializer(BuilderView("table", "values")),
               core::builder::BuilderError);
  ChartProto chart;
  chart.set_name("plot");
  *chart.mutable_view() = BuilderView("", "values");
  EXPECT_THROW(builder.MakeChartInitializer(chart), std::invalid_argument);
  chart.set_type("line");
  EXPECT_EQ(builder.MakeChartInitializer(chart), "plot");
  EXPECT_FALSE(builder.HasShape("table"));
  builder.MakeNode("Add", {"first", "values"}, {"result"});
  builder.MakeOutput("result");

  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 0u);
  builder.RemoveUnusedNodes();
  ASSERT_EQ(builder.Initializers().size(), 2u);
  EXPECT_EQ(builder.Initializers()[1].name(), "values");
  ASSERT_EQ(builder.ExtendedInitializers().size(), 2u);
  const auto model = builder.ToModel();
  EXPECT_NO_THROW(VerifyModel(model));

  // Imports keep the declaration order, even when a view precedes an encoded initializer.
  core::builder::GraphBuilder imported(model, SchemaLookup());
  ASSERT_EQ(imported.ExtendedInitializers().size(), 2u);
  EXPECT_TRUE(imported.ExtendedInitializers()[0].has_view());
  ASSERT_TRUE(imported.Shapes().HasType("table"));
  EXPECT_TRUE(imported.Shapes().GetType("table").has_view_type());
  EXPECT_TRUE(imported.ExtendedInitializers()[1].has_chart());
  auto broken = model;
  broken.mutable_graph()
      ->mutable_extended_initializer(0)
      ->mutable_view()
      ->mutable_blocks(0)
      ->set_initializer("missing");
  EXPECT_THROW(core::builder::GraphBuilder(broken, SchemaLookup()), std::invalid_argument);
}

TEST(GraphBuilderStructured, InliningRenamesTheInitializersOfViews) {
  core::builder::GraphBuilder builder("inline", SchemaLookup(), {{"", 28}, {"local", 1}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({1, 2}));
  builder.MakeInitializer(MakeInitializer<float>("values", {1, 2}, {5.f, 6.f}));
  auto &function = builder.MakeLocalFunction("F", "local");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({1, 2}));
  function.MakeInitializer(MakeInitializer<float>("values", {1, 2}, {1.f, 2.f}));
  function.MakeViewInitializer(BuilderView("table", "values"));
  function.MakeNode("Add", {"a", "values"}, {"b"});
  function.MakeOutput("b");
  builder.MakeNode("F", {"x"}, {"y"}, "local");
  builder.MakeNode("Add", {"y", "values"}, {"z"});
  builder.MakeOutput("z");
  EXPECT_EQ(builder.InlineLocalFunctions(), 1u);
  ASSERT_EQ(builder.Initializers().size(), 2u);
  ASSERT_EQ(builder.ExtendedInitializers().size(), 1u);
  EXPECT_NE(builder.Initializers()[1].name(), "values");
  EXPECT_EQ(builder.ExtendedInitializers()[0].view().blocks(0).initializer(),
            builder.Initializers()[1].name());
}

TEST(GraphBuilderStructured, InliningReservesViewNamesAfterTheOtherInitializers) {
  core::builder::GraphBuilder builder("inline", SchemaLookup(), {{"", 28}, {"local", 1}});
  builder.MakeStructType(BuilderRecord());
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({1, 2}));
  builder.MakeInitializer(MakeInitializer<float>("F_table", {1, 2}, {5.f, 6.f}));
  auto &function = builder.MakeLocalFunction("F", "local");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({1, 2}));
  function.MakeInitializer(MakeInitializer<float>("values", {1, 2}, {1.f, 2.f}));
  function.MakeViewInitializer(BuilderView("table", "values"));
  function.MakeEncodedInitializer(BuilderEncoded("table_0"));
  function.MakeNode("Add", {"a", "values"}, {"b"});
  function.MakeOutput("b");
  builder.MakeNode("F", {"x"}, {"y"}, "local");
  builder.MakeNode("Add", {"y", "F_table"}, {"z"});
  builder.MakeOutput("z");
  EXPECT_EQ(builder.InlineLocalFunctions(), 1u);
  std::size_t views = 0;
  for (const auto &initializer : builder.ExtendedInitializers()) {
    if (initializer.has_view()) {
      ++views;
      EXPECT_EQ(initializer.name(), "F_table_1");
    }
  }
  EXPECT_EQ(views, 1u);
}

TEST(GraphBuilderStructured, RewritingValidatesTheViewsOfReplacedInitializers) {
  const auto replace = [](const TensorProto &replacement, bool remove_view) {
    core::builder::GraphBuilder builder("rewrite", SchemaLookup(), {{"", 28}});
    builder.MakeInitializer(MakeInitializer<float>("values", {1, 2}, {1.f, 2.f}));
    builder.MakeViewInitializer(BuilderView("table", "values"));
    builder.MakeNode("Shape", {"values"}, {"y"});
    builder.MakeOutput("y");
    RewritingProto plan;
    auto &edit = *plan.add_rewrites();
    edit.add_removed_initializers(0);
    if (remove_view)
      edit.add_removed_extended_initializers(0);
    *edit.add_added_initializers() = replacement;
    edit.add_added_initializer_positions(0);
    builder.ApplyRewritings(builder.CaptureRewritings(plan));
    ASSERT_EQ(builder.ExtendedInitializers().size(), 1u);
    EXPECT_NO_THROW(VerifyModel(builder.ToModel()));
  };
  const auto same_type = MakeInitializer<float>("values", {1, 2}, {3.f, 4.f});
  EXPECT_NO_THROW(replace(same_type, false));
  EXPECT_THROW(replace(same_type, true), core::builder::BuilderError);
  EXPECT_THROW(replace(MakeInitializer<int32_t>("values", {1, 2}, {3, 4}), false),
               std::invalid_argument);
}

TEST(GraphBuilderStructured, RewritingKeepsTheInitializersOfViews) {
  core::builder::GraphBuilder builder("rewrite", SchemaLookup(), {{"", 28}});
  builder.MakeInitializer(MakeInitializer<float>("values", {1, 2}, {1.f, 2.f}));
  builder.MakeViewInitializer(BuilderView("table", "values"));
  builder.MakeNode("Neg", {"values"}, {"y"});
  builder.MakeOutput("y");
  RewritingProto plan;
  auto &edit = *plan.add_rewrites();
  edit.add_matched_nodes(0);
  edit.add_removed_initializers(0);
  *edit.add_added_initializers() = MakeInitializer<float>("y", {1, 2}, {-1.f, -2.f});
  edit.add_added_initializer_positions(0);
  try {
    builder.ApplyRewritings(builder.CaptureRewritings(plan));
    FAIL() << "The initializer of a view was removed.";
  } catch (const core::builder::BuilderError &error) {
    EXPECT_NE(std::string(error.what()).find("used by a view"), std::string::npos) << error.what();
  }
}

TEST(GraphBuilderStructured, NestedDedupRewritesCapturesAndOwnsCatalogue) {
  core::builder::GraphBuilder builder("nested", SchemaLookup(), {{"", 28}});
  builder.MakeStructType(BuilderRecord());
  builder.MakeEncodedInitializer(BuilderEncoded("outer"));
  auto &child = builder.MakeSubgraph("body");
  child.MakeEncodedInitializer(BuilderEncoded("inner"));
  child.MakeNode("Identity", {"inner"}, {"result"});
  child.MakeOutput("result");
  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 1u);
  EXPECT_TRUE(child.ExtendedInitializers().empty());
  EXPECT_EQ(child.Nodes()[0].input(0), "outer");
  EXPECT_FALSE(child.Shapes().HasEncodedValue("inner"));
  EXPECT_EQ(child.Shapes().GetEncodedLayout("outer").element_bits, 64u);
  core::shapes::ShapesContext snapshot;
  snapshot.SetStructTypes(child.Shapes().StructTypes());
  snapshot.CopyValueFrom("outer", child.Shapes(), "outer");
  builder.MakeStructType(BuilderRecord(2));
  EXPECT_EQ(snapshot.StructTypes().size(), 1u);
  EXPECT_EQ(child.Shapes().StructTypes().size(), 2u);
  EXPECT_EQ(snapshot.GetEncodedLayout("outer").root->type_id(), 1u);
  EXPECT_NO_THROW(child.ToGraph());
}

TEST(GraphBuilderStructured, RetainsPayloadOwnerAcrossImportMoveAndExport) {
  bool released = false;
  ModelProto exported;
  {
    ModelProto model;
    model.add_opset("", 23);
    model.ref_struct_types().push_back(BuilderRecord());
    auto value = BuilderEncoded("weight");
    auto bytes = std::make_shared<std::vector<uint8_t>>(16, 42);
    value.set_raw_data_with_deleter(bytes->data(), bytes->size(),
                                    [bytes, &released]() { released = true; });
    model.mutable_graph()->set_name("owner");
    *model.mutable_graph()->add_extended_initializer()->mutable_encoded_value() = value;
    model.mutable_graph()->add_output(BuilderStructuredInfo("weight"));
    core::builder::GraphBuilder imported(model, SchemaLookup());
    model.Clear();
    value.Clear();
    bytes.reset();
    core::builder::GraphBuilder moved(std::move(imported));
    EXPECT_FALSE(released);
    exported = moved.ToModel();
    EXPECT_EQ(exported.graph().extended_initializer()[0].encoded_value().raw_data().size(), 16u);
    EXPECT_FALSE(released);
  }
  EXPECT_FALSE(released);
  exported.Clear();
  EXPECT_TRUE(released);
}

TEST(GraphBuilderStructured, ExternalPayloadLengthIsValidatedAndRetained) {
  core::builder::GraphBuilder builder("external", SchemaLookup());
  builder.MakeStructType(BuilderRecord());
  auto value = BuilderEncoded("external");
  value.clear_raw_data();
  value.set_data_location(TensorProto::EXTERNAL);
  auto *entry = value.add_external_data();
  entry->set_key("location");
  entry->set_value("records.bin");
  entry = value.add_external_data();
  entry->set_key("length");
  entry->set_value("15");
  EXPECT_THROW(builder.MakeEncodedInitializer(value), std::invalid_argument);
  entry->set_value("16");
  builder.MakeEncodedInitializer(value);
  builder.MakeOutput(BuilderStructuredInfo("external"));
  EXPECT_EQ(builder.Shapes().GetEncodedLayout("external").record_count, 2u);
  EXPECT_FALSE(builder.Shapes().GetEncodedLayout("external").content_verified);
  const auto graph = builder.ToGraph();
  EXPECT_EQ(graph.extended_initializer()[0].encoded_value().SerializeAsString(),
            value.SerializeAsString());
}

TEST(GraphBuilderStructured, NestedGraphExportRetainsPayloadOwner) {
  bool released = false;
  GraphProto exported;
  {
    core::builder::GraphBuilder builder("nested_owner", SchemaLookup(), {{"", 28}});
    builder.SetOpsetVersion("custom", 1);
    builder.MakeStructType(BuilderRecord());
    auto &child = builder.MakeSubgraph("body");
    auto value = BuilderEncoded("weight");
    auto bytes = std::make_shared<std::vector<uint8_t>>(16, 42);
    value.set_raw_data_with_deleter(bytes->data(), bytes->size(),
                                    [bytes, &released]() { released = true; });
    child.MakeEncodedInitializer(value);
    child.MakeOutput(BuilderStructuredInfo("weight"));
    utils::RepeatedProtoField<AttributeProto> attributes;
    auto &attribute = attributes.add();
    attribute.set_name("body_ref");
    attribute.set_type(AttributeProto::STRING);
    attribute.set_s("body");
    builder.MakeNode("Capture", {}, {"result"}, "custom", "", attributes);
    builder.MakeOutput(BuilderStructuredInfo("result"));
    exported = builder.ToGraph();
  }
  EXPECT_FALSE(released);
  ASSERT_EQ(exported.node()[0].attribute()[0].g().extended_initializer().size(), 1u);
  exported.Clear();
  EXPECT_TRUE(released);
}

TEST(GraphBuilderStructured, StandardExportRejectsInlineAndNestedTypes) {
  core::builder::GraphBuilder standard("standard", SchemaLookup());
  standard.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
  standard.MakeOutput("x");
  EXPECT_NO_THROW(standard.ToStandardModel());
  core::builder::GraphBuilder structured("inline", SchemaLookup());
  auto info = BuilderStructuredInfo("x");
  auto inline_type = BuilderRecord();
  inline_type.clear_type_id();
  *info.mutable_type()->mutable_sequence_type()->mutable_elem_type()->mutable_struct_type() =
      inline_type;
  structured.MakeInput(info);
  structured.MakeOutput(info);
  EXPECT_THROW(structured.ToStandardModel(), core::builder::BuilderError);
}

TEST(GraphBuilderStructured, RejectsInvalidExportOrderAndRebuildsAfterIdentityRemoval) {
  core::builder::GraphBuilder builder("sort", SchemaLookup(), {{"", 28}});
  builder.MakeStructType(BuilderRecord());
  builder.MakeEncodedInitializer(BuilderEncoded("weight"));
  builder.MakeNode("Identity", {"weight"}, {"middle"});
  builder.MakeNode("Identity", {"middle"}, {"last"});
  builder.MakeOutput("last");
  auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
  std::swap(nodes[0], nodes[1]);
  EXPECT_THROW(builder.ToGraph(), core::builder::BuilderError);
  EXPECT_EQ(nodes[0].input(0), "middle");
  std::swap(nodes[0], nodes[1]);
  auto graph = builder.ToGraph();
  ASSERT_EQ(graph.node().size(), 2u);
  EXPECT_EQ(graph.node()[0].input(0), "weight");
  ASSERT_TRUE(graph.output()[0].type().has_struct_type());
  EXPECT_EQ(builder.RemoveIdentityNodes(), 1u);
  EXPECT_FALSE(builder.Shapes().HasType("middle"));
  ASSERT_TRUE(builder.Shapes().HasEncodedValue("last"));
  EXPECT_EQ(builder.Shapes().GetEncodedLayout("last").record_count, 2u);
  graph = builder.ToGraph();
  ASSERT_EQ(graph.node().size(), 1u);
  EXPECT_EQ(graph.node()[0].input(0), "weight");
  EXPECT_EQ(builder.Compute().ValueTags().at("weight"), "weight");
  EXPECT_TRUE(builder.Compute().IsConstantValue("weight"));
  const auto not_used = std::find_if(
      graph.node()[0].metadata_props().begin(), graph.node()[0].metadata_props().end(),
      [](const auto &entry) { return entry.key() == core::compute::kNotUsedAfterMetadataKey; });
  ASSERT_NE(not_used, graph.node()[0].metadata_props().end());
  EXPECT_EQ(not_used->value(), "weight");
}

TEST(GraphBuilderStructured, DoesNotDeduplicateDifferentInlineConstantsOrLogicalTypes) {
  core::builder::GraphBuilder builder("semantics", SchemaLookup());
  auto first = BuilderEncoded("first");
  auto declaration = BuilderRecord();
  declaration.clear_type_id();
  *first.mutable_struct_type() = declaration;
  auto different_constant = first;
  different_constant.set_name("constant");
  *different_constant.mutable_struct_type()
       ->mutable_structure()
       ->ref_field()[3]
       .mutable_constant() = MakeInitializer<float>("", {}, {3.f});
  auto logical = first;
  logical.set_name("logical");
  auto *tensor = logical.mutable_logical_type()->mutable_tensor_type();
  tensor->set_elem_type(TensorProto::FLOAT);
  tensor->mutable_shape()->add_dim()->set_dim_value(int64_t{4});
  builder.MakeEncodedInitializer(first);
  builder.MakeEncodedInitializer(different_constant);
  builder.MakeEncodedInitializer(logical);
  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 0u);
  EXPECT_EQ(builder.ExtendedInitializers().size(), 3u);
}

TEST(GraphBuilderStructured, DefaultsRemainOverridableAndProtectedFromDeduplication) {
  core::builder::GraphBuilder builder("defaults", SchemaLookup(), {{"", 28}});
  builder.MakeStructType(BuilderRecord());
  builder.MakeStructType(BuilderRecord(2));
  builder.MakeInput(BuilderStructuredInfo("input"));
  EXPECT_THROW(builder.MakeEncodedInitializer(BuilderEncoded("input", 2)),
               core::builder::BuilderError);
  EXPECT_TRUE(builder.ExtendedInitializers().empty());
  builder.MakeEncodedInitializer(BuilderEncoded("input"));
  builder.MakeEncodedInitializer(BuilderEncoded("constant"));
  builder.MakeNode("Identity", {"input"}, {"output"});
  builder.MakeOutput("output");
  EXPECT_FALSE(builder.Shapes().HasEncodedValue("input"));
  EXPECT_FALSE(builder.Shapes().HasEncodedValue("output"));
  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 0u);
  const auto model = builder.ToModel();
  EXPECT_FALSE(builder.Shapes().HasEncodedValue("input"));
  EXPECT_EQ(model.graph().extended_initializer().size(), 2u);
  core::shapes::ShapesContext context;
  context.ComputeShapeModel(model);
  EXPECT_FALSE(context.HasEncodedValue("input"));
  EXPECT_FALSE(context.HasEncodedValue("output"));
  EXPECT_TRUE(context.HasEncodedValue("constant"));
}

TEST(GraphBuilderStructured, LocalFunctionUsesModelCatalogueButCannotExportItAlone) {
  core::builder::GraphBuilder builder("functions", SchemaLookup(), {{"", 28}});
  builder.MakeStructType(BuilderRecord());
  builder.SetOpsetVersion("custom", 1);
  auto &function = builder.MakeLocalFunction("Forward", "custom");
  function.SetOpsetVersion("", 23);
  function.MakeInput(BuilderStructuredInfo("arg"));
  function.MakeNode("Identity", {"arg"}, {"result"});
  function.MakeOutput("result");
  builder.MakeInput(BuilderStructuredInfo("input"));
  builder.MakeNode("Forward", {"input"}, {"output"}, "custom");
  builder.MakeOutput("output");
  EXPECT_THROW(function.ToFunction("custom"), core::builder::BuilderError);
  const auto model = builder.ToModel();
  ASSERT_EQ(model.functions().size(), 1u);
  EXPECT_EQ(model.struct_types().size(), 1u);
  EXPECT_TRUE(model.graph().output()[0].type().has_struct_type());
  EXPECT_NO_THROW(VerifyModel(model));
}

TEST(GraphBuilderStructured, RejectsNonByteAlignedRootAndUnresolvedInput) {
  core::builder::GraphBuilder builder("invalid_inline", SchemaLookup());
  auto value = BuilderEncoded("nibble");
  value.mutable_struct_type()->clear_type_ref();
  auto *packing = value.mutable_struct_type()->mutable_bit_packing();
  packing->set_dimension(uint64_t{1});
  auto *component = packing->add_component();
  component->set_name("bits");
  component->set_bit_width(uint32_t{4});
  EXPECT_THROW(builder.MakeEncodedInitializer(value), std::invalid_argument);
  EXPECT_FALSE(builder.HasName("nibble"));
  EXPECT_THROW(builder.MakeInput(BuilderStructuredInfo("unknown", 999)), std::invalid_argument);
  EXPECT_FALSE(builder.HasName("unknown"));
}

TEST(GraphBuilderStructured, DoesNotConstantFoldEncodedBytesAsLogicalTensor) {
  core::builder::GraphBuilder builder("no_dense_fold", SchemaLookup(), {{"", 28}});
  builder.MakeStructType(BuilderRecord());
  auto value = BuilderEncoded("weight");
  auto *logical = value.mutable_logical_type()->mutable_tensor_type();
  logical->set_elem_type(TensorProto::FLOAT);
  logical->mutable_shape()->add_dim()->set_dim_value(int64_t{4});
  builder.MakeEncodedInitializer(value);
  builder.MakeNode("Identity", {"weight"}, {"output"});
  builder.MakeOutput("output");
  EXPECT_EQ(builder.ConstantFold(), 0u);
  EXPECT_EQ(builder.Nodes().size(), 1u);
  EXPECT_EQ(builder.ExtendedInitializers().size(), 1u);
  EXPECT_TRUE(builder.Initializers().empty());
  EXPECT_TRUE(builder.Shapes().HasEncodedValue("output"));
}

TEST(GraphBuilderStructured, AffineDeduplicationIncludesScaleNotOnlyCodes) {
  core::builder::GraphBuilder builder("affine", SchemaLookup());
  builder.SetOpsetVersion("", 23);
  EncodedValueProto first;
  first.set_name("half_scale");
  first.mutable_affine()->set_storage_type(TensorProto::INT8);
  *first.mutable_affine()->mutable_scale() = MakeInitializer<float>("", {}, {0.5f});
  auto *logical = first.mutable_logical_type()->mutable_tensor_type();
  logical->set_elem_type(TensorProto::FLOAT);
  logical->mutable_shape()->add_dim()->set_dim_value(int64_t{4});
  first.set_raw_data(std::string(4, '\x2a'));
  auto second = first;
  second.set_name("unit_scale");
  *second.mutable_affine()->mutable_scale() = MakeInitializer<float>("", {}, {1.f});
  auto duplicate = first;
  duplicate.set_name("duplicate");
  builder.MakeEncodedInitializer(first);
  builder.MakeEncodedInitializer(second);
  builder.MakeEncodedInitializer(duplicate);
  EXPECT_EQ(builder.RemoveDuplicateInitializers(), 1u);
  ASSERT_EQ(builder.ExtendedInitializers().size(), 2u);
  EXPECT_FALSE(builder.Shapes().HasEncodedValue("duplicate"));
  EXPECT_EQ(builder.GetShape("half_scale").Dtype(), core::symbolic::TensorType::kFloat);
  EXPECT_EQ(builder.Shapes().GetEncodedLayout("half_scale").element_bits, 8u);
  EXPECT_EQ(builder.Shapes().GetEncodedLayout("half_scale").record_count, 4u);
  builder.MakeOutput("half_scale");
  builder.MakeOutput("unit_scale");
  const auto exported = builder.ToModel();
  ASSERT_EQ(exported.graph().extended_initializer().size(), 2u);
  EXPECT_EQ(exported.graph().extended_initializer()[0].encoded_value().SerializeAsString(),
            first.SerializeAsString());
  EXPECT_EQ(exported.graph().extended_initializer()[1].encoded_value().SerializeAsString(),
            second.SerializeAsString());
  EXPECT_THROW(builder.ToStandardModel(), core::builder::BuilderError);
  SerializeOptions options;
  options.format = SerializeFormat::kOrtFlatbuffers;
  std::string bytes;
  EXPECT_THROW(exported.SerializeToString(bytes, options), std::invalid_argument);
}

} // namespace Test
