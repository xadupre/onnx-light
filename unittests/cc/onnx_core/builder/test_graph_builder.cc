// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_graph_builder_helpers.h"

#include "onnx_helper.h"
#include "onnx_lib/checker.h"
#include "onnx_manipulations/parser.h"

#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {

using graph_builder_test::MakeShape;
using graph_builder_test::SchemaLookup;

TEST(GraphBuilder, StartsEmpty) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  EXPECT_EQ(builder.Nodes().size(), 0u);
  EXPECT_EQ(builder.Inputs().size(), 0u);
  EXPECT_FALSE(builder.HasName("x"));
}

TEST(GraphBuilder, ConstructorOpsets) {
  for (const std::string domain : {"", "ai.onnx"}) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{domain, 10}, {"com.example", 7}});
    EXPECT_EQ(builder.OpsetVersion(""), 10);
    EXPECT_EQ(builder.OpsetVersion("ai.onnx"), 10);
    EXPECT_EQ(builder.OpsetVersion("com.example"), 7);
    EXPECT_EQ(builder.Shapes().OpsetVersion(""), 10);
    EXPECT_EQ(builder.Shapes().OpsetVersion("com.example"), 7);
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
    AttributeProto min;
    min.set_name("min");
    min.set_type(AttributeProto_AttributeType_FLOAT);
    min.set_f(0.0f);
    builder.MakeNode("Clip", {"x"}, {"y"}, "", "", std::vector<AttributeProto>{min});
    builder.MakeOutput("y");
    const ModelProto model = builder.ToModel();
    bool found_default = false;
    bool found_custom = false;
    for (const auto &opset : model.opset_import()) {
      if (opset.domain().empty() || opset.domain() == "ai.onnx") {
        EXPECT_EQ(opset.version(), 10);
        found_default = true;
      } else if (opset.domain() == "com.example") {
        EXPECT_EQ(opset.version(), 7);
        found_custom = true;
      }
    }
    EXPECT_TRUE(found_default);
    EXPECT_TRUE(found_custom);
  }
}

TEST(GraphBuilder, ConstructorDefaultOpset) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 17}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
  builder.MakeNode("Relu", {"x"}, {"y"});
  EXPECT_EQ(builder.OpsetVersion(""), 17);
  builder.SetOpsetVersion("", 18);
  EXPECT_EQ(builder.OpsetVersion(""), 18);

  core::builder::GraphBuilder without_schema("g", {}, {{"", 18}});
  EXPECT_EQ(without_schema.OpsetVersion(""), 18);
}

TEST(GraphBuilder, MissingOpsetRejectsNodeBeforeMutation) {
  for (bool with_schema : {false, true}) {
    core::builder::GraphBuilder builder(
        "g", with_schema ? SchemaLookup() : core::builder::GraphBuilder::SchemaLookupFn{}, {});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
    EXPECT_THROW(builder.MakeNode("Relu", {"x"}, {"y"}), core::builder::BuilderError);
    EXPECT_TRUE(builder.Nodes().empty());
    EXPECT_TRUE(builder.OpsetVersions().empty());
    EXPECT_FALSE(builder.HasName("y"));
    builder.SetOpsetVersion("", 18);
    builder.MakeNode("Relu", {"x"}, {"y"});
    EXPECT_THROW(builder.MakeNode("Custom", {"y"}, {"z"}, "custom"), core::builder::BuilderError);
    EXPECT_FALSE(builder.HasName("z"));
    builder.SetOpsetVersion("custom", 1);
    builder.MakeNode("Custom", {"y"}, {"z"}, "custom");
    EXPECT_EQ(builder.Nodes().size(), 2u);
  }
}

TEST(GraphBuilder, RejectsNonpositiveOpsetsBeforeChangingImports) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}});
  for (int version : {0, -1}) {
    EXPECT_THROW(builder.SetOpsetVersion("", version), core::builder::BuilderError);
    EXPECT_EQ(builder.OpsetVersion(""), 18);
    EXPECT_EQ(builder.Shapes().OpsetVersion(""), 18);
  }
}

TEST(GraphBuilder, LocalFunctionsInheritExplicitOpsetsWithoutInventingImports) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}});
  auto &function = builder.MakeLocalFunction("F", "local");
  EXPECT_EQ(function.OpsetVersion(""), 18);
  EXPECT_EQ(builder.OpsetVersion("local"), core::shapes::kUnknownOpsetVersion);
  function.MakeInput("arg", core::symbolic::TensorType::kFloat, MakeShape({2}));
  function.MakeNode("Relu", {"arg"}, {"result"});
  function.MakeOutput("result");
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
  EXPECT_THROW(builder.MakeNode("F", {"x"}, {"y"}, "local"), core::builder::BuilderError);
  EXPECT_FALSE(builder.HasName("y"));
  builder.SetOpsetVersion("local", 7);
  builder.MakeNode("F", {"x"}, {"y"}, "local");
}

TEST(GraphBuilder, NamesAreNeverReused) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  EXPECT_TRUE(builder.HasName("x"));
  EXPECT_THROW(builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3})),
               core::builder::BuilderError);
}

TEST(GraphBuilder, UniqueNameNeverCollides) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  const std::string a = builder.UniqueName("t");
  const std::string b = builder.UniqueName("t");
  EXPECT_NE(a, b);
  EXPECT_TRUE(builder.HasName(a));
  EXPECT_TRUE(builder.HasName(b));
}

TEST(GraphBuilder, MakeNodeUsesExplicitOpsetAndInfersShape) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("y", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  const std::vector<std::string> outputs = builder.MakeNode("Add", {"x", "y"});
  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_TRUE(builder.HasName(outputs[0]));

  EXPECT_EQ(builder.OpsetVersion(""), 28);

  // The output shape was inferred incrementally.
  ASSERT_TRUE(builder.HasShape(outputs[0]));
  const core::symbolic::SymTensor &z = builder.GetShape(outputs[0]);
  EXPECT_EQ(z.Shape().Rank(), 2u);
}

TEST(GraphBuilder, MaintainsConstantInfoIncrementally) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  TensorProto initializer;
  initializer.set_name("weight");
  initializer.set_data_type(TensorProto::DataType::FLOAT);
  initializer.add_dims(1);
  initializer.add_float_data(1.0f);
  builder.MakeInitializer(initializer);
  EXPECT_TRUE(builder.Compute().IsConstantValue("weight"));

  utils::RepeatedProtoField<AttributeProto> attributes;
  AttributeProto &value = attributes.add();
  value.set_name("value_float");
  value.set_type(AttributeProto::AttributeType::FLOAT);
  value.set_f(1.0f);
  const std::vector<std::string> outputs =
      builder.MakeNode("Constant", {}, {"constant"}, "", "", attributes);
  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_TRUE(builder.Compute().IsConstantValue(outputs[0]));
  EXPECT_TRUE(builder.Compute().NodeConstant(0));
  EXPECT_EQ(builder.Compute().NodeConstant().at(0), core::compute::ConstantInfo::kConstant);
}

TEST(GraphBuilder, MakeInitializerMovePreservesOwnedAllocation) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  TensorProto tensor;
  tensor.set_name("weight");
  tensor.set_data_type(TensorProto::DataType::FLOAT);
  tensor.add_dims(1024);
  tensor.set_raw_data(std::string(1024 * sizeof(float), '\0'));
  const auto *data = tensor.raw_data().data();
  const auto serialized = tensor.SerializeAsString();

  core::builder::GraphBuilder copying("copy", SchemaLookup());
  EXPECT_EQ(copying.MakeInitializer(tensor), "weight");
  EXPECT_EQ(copying.Initializers()[0].raw_data().data(), data);
  EXPECT_EQ(tensor.SerializeAsString(), serialized);

  EXPECT_EQ(builder.MakeInitializerMove(std::move(tensor)), "weight");
  ASSERT_EQ(builder.Initializers().size(), 1u);
  EXPECT_EQ(builder.Initializers()[0].raw_data().data(), data);
  EXPECT_EQ(builder.Initializers()[0].SerializeAsString(), serialized);
  EXPECT_EQ(tensor.SerializeAsString(), TensorProto().SerializeAsString());
  EXPECT_EQ(builder.GetShape("weight").Shape(), MakeShape({1024}));
  EXPECT_EQ(builder.Compute().ValueTags().at("weight"), "weight");
  EXPECT_TRUE(builder.Compute().IsConstantValue("weight"));

  tensor.set_name("reused");
  tensor.set_data_type(TensorProto::DataType::INT64);
  tensor.add_dims(2);
  tensor.add_int64_data(2);
  tensor.add_int64_data(3);
  EXPECT_EQ(builder.MakeInitializerMove(std::move(tensor)), "reused");
  EXPECT_TRUE(builder.GetShape("reused").HasValueAsShape());
  EXPECT_EQ(builder.Initializers()[0].raw_data().data(), data);
}

TEST(GraphBuilder, MakeInitializerMovePreservesExternalData) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  TensorProto tensor;
  tensor.set_name("external");
  tensor.set_data_type(TensorProto::DataType::FLOAT);
  tensor.add_dims(4);
  tensor.set_data_location(TensorProto::DataLocation::EXTERNAL);
  auto *entry = tensor.add_external_data();
  entry->set_key("location");
  entry->set_value("missing-weights.bin");
  entry = tensor.add_external_data();
  entry->set_key("offset");
  entry->set_value("16");
  entry = tensor.add_external_data();
  entry->set_key("length");
  entry->set_value("16");
  tensor.set_doc_string("External initializer");
  const auto serialized = tensor.SerializeAsString();
  EXPECT_EQ(builder.MakeInitializerMove(std::move(tensor)), "external");
  EXPECT_EQ(builder.Initializers()[0].SerializeAsString(), serialized);
  EXPECT_FALSE(builder.Initializers()[0].has_raw_data());
  EXPECT_EQ(builder.GetShape("external").Shape(), MakeShape({4}));
  EXPECT_EQ(tensor.SerializeAsString(), TensorProto().SerializeAsString());
}

TEST(GraphBuilder, MakeInitializerMoveRetainsBorrowedOwner) {
  for (bool is_default : {false, true}) {
    int released = 0;
    std::weak_ptr<void> owner;
    {
      core::builder::GraphBuilder builder("g", SchemaLookup());
      TensorProto tensor;
      tensor.set_name(builder.UniqueName("reserved"));
      tensor.set_data_type(TensorProto::DataType::FLOAT);
      tensor.add_dims(32);
      auto bytes = std::make_shared<std::vector<uint8_t>>(32 * sizeof(float), 0);
      const auto *data = bytes->data();
      tensor.set_raw_data_with_deleter(data, bytes->size(), [bytes, &released]() { ++released; });
      owner = tensor.raw_data().owner();
      bytes.reset();
      const auto serialized = tensor.SerializeAsString();
      EXPECT_THROW(builder.MakeInitializerMove(std::move(tensor)), core::builder::BuilderError);
      EXPECT_EQ(tensor.SerializeAsString(), serialized);
      const auto &unchanged = tensor.raw_data();
      EXPECT_EQ(unchanged.data(), data);
      EXPECT_TRUE(unchanged.is_borrowed());
      EXPECT_EQ(released, 0);
      EXPECT_TRUE(builder.Initializers().empty());

      tensor.set_name("weight");
      if (is_default) {
        builder.MakeInput("weight", core::symbolic::TensorType::kFloat, MakeShape({32}));
      }
      builder.MakeInitializerMove(std::move(tensor));
      const auto &payload = builder.Initializers()[0].raw_data();
      EXPECT_EQ(payload.data(), data);
      EXPECT_TRUE(payload.is_borrowed());
      EXPECT_FALSE(owner.owner_before(payload.owner()));
      EXPECT_FALSE(payload.owner().owner_before(owner));
      EXPECT_FALSE(owner.expired());
      EXPECT_EQ(released, 0);
      EXPECT_EQ(tensor.SerializeAsString(), TensorProto().SerializeAsString());
      EXPECT_FALSE(tensor.raw_data().owner());
      EXPECT_EQ(builder.Compute().IsConstantValue("weight"), !is_default);
    }
    EXPECT_EQ(released, 1);
    EXPECT_TRUE(owner.expired());
  }
}

TEST(GraphBuilder, MakeInitializerMovePreservesOverridableDefault) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  ValueInfoProto input;
  input.set_name("x");
  auto *type = input.mutable_type()->mutable_tensor_type();
  type->set_elem_type(TensorProto::DataType::FLOAT);
  type->mutable_shape()->add_dim()->set_dim_param("batch");
  builder.MakeInput(input);
  const auto shape = builder.GetShape("x").Shape();
  const auto tags = builder.Compute().ValueTags();
  TensorProto tensor = MakeInitializer<float>("x", {2}, {1.f, 2.f});
  EXPECT_EQ(builder.MakeInitializerMove(std::move(tensor)), "x");
  EXPECT_EQ(builder.GetShape("x").Shape(), shape);
  EXPECT_EQ(builder.Compute().ValueTags(), tags);
  EXPECT_FALSE(builder.Compute().IsConstantValue("x"));
  EXPECT_EQ(builder.Inputs()[0].SerializeAsString(), input.SerializeAsString());
  EXPECT_EQ(tensor.SerializeAsString(), TensorProto().SerializeAsString());
}

TEST(GraphBuilder, MakeInitializerMoveValidationDoesNotConsumeSource) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
  std::vector<TensorProto> invalid = {MakeInitializer<int64_t>("x", {2}, {1, 2}),
                                      MakeInitializer<float>("x", {1, 2}, {1.f, 2.f}),
                                      MakeInitializer<float>("x", {3}, {1.f, 2.f, 3.f}),
                                      MakeInitializer<float>("", {2}, {1.f, 2.f})};
  for (auto &tensor : invalid) {
    const auto serialized = tensor.SerializeAsString();
    EXPECT_THROW(builder.MakeInitializerMove(std::move(tensor)), core::builder::BuilderError);
    EXPECT_EQ(tensor.SerializeAsString(), serialized);
    EXPECT_TRUE(builder.Initializers().empty());
  }

  for (const auto &name : {"x", "weight"}) {
    TensorProto tensor;
    tensor.set_name(name);
    tensor.set_data_type(TensorProto::DataType::FLOAT);
    tensor.add_dims(2);
    tensor.set_raw_data(std::string(2 * sizeof(float), '\0'));
    builder.MakeInitializer(tensor);
    const auto serialized = tensor.SerializeAsString();
    const auto *data = tensor.raw_data().data();
    EXPECT_THROW(builder.MakeInitializerMove(std::move(tensor)), core::builder::BuilderError);
    EXPECT_EQ(tensor.SerializeAsString(), serialized);
    EXPECT_EQ(tensor.raw_data().data(), data);
  }
  EXPECT_EQ(builder.Initializers().size(), 2u);
}

TEST(GraphBuilder, MakeNodeUsesProvidedOutputName) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("y", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> outputs = builder.MakeNode("Add", {"x", "y"}, {"z"});
  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_EQ(outputs[0], "z");
}

TEST(GraphBuilder, OmittedOptionalOutputs) {
  const std::vector<std::string> models = {
      R"(
<ir_version: 10, opset_import: ["": 21]>
pool (float[1,1,4,4] X) => (float[1,1,3,3] Y) {
  Y = MaxPool <kernel_shape: ints = [2,2]> (X)
})",
      R"(
<ir_version: 10, opset_import: ["": 21]>
batchnorm (float[1,2,4,4] X, float[2] scale, float[2] B,
           float[2] mean, float[2] var) => (float[1,2,4,4] Y) {
  Y = BatchNormalization (X, scale, B, mean, var)
})",
      R"(
<ir_version: 10, opset_import: ["": 24]>
attention (float[1,2,3,4] Q, float[1,2,3,4] K,
           float[1,2,3,4] V) => (float[1,2,3,4] Y) {
  Y = Attention (Q, K, V)
})",
      R"(
<ir_version: 10, opset_import: ["": 21]>
loss (float[2,3] scores, int64[2] labels) => (float Y) {
  Y = SoftmaxCrossEntropyLoss (scores, labels)
})",
  };
  for (const auto &text : models) {
    ModelProto model;
    ASSERT_TRUE(OnnxParser::Parse(model, text.c_str()).IsOK());
    const auto &node = model.graph().node(0);
    SCOPED_TRACE(node.op_type().value());
    ASSERT_NO_THROW(checker::check_model(model));

    core::builder::GraphBuilder imported(model, SchemaLookup());
    EXPECT_EQ(imported.Nodes()[0].output().size(), 1u);
    EXPECT_NO_THROW(checker::check_model(imported.ToModel()));

    const auto schemas = SchemaLookup()(node.op_type().value());
    const core::schema::LightOpSchema *schema = nullptr;
    for (const auto &candidate : schemas) {
      if (candidate.since_version() <= model.opset_import(0).version() &&
          (schema == nullptr || candidate.since_version() > schema->since_version())) {
        schema = &candidate;
      }
    }
    ASSERT_NE(schema, nullptr);
    EXPECT_EQ(schema->min_output(), 1);
    NodeProto missing_output = node;
    missing_output.clear_output();
    EXPECT_THROW(schema->Verify(missing_output), core::schema::SchemaError);

    ModelProto too_many_outputs = model;
    auto *invalid_node = too_many_outputs.mutable_graph()->mutable_node(0);
    std::vector<std::string> invalid_outputs = {"Y"};
    for (int i = 0; i < schema->max_output(); ++i) {
      invalid_outputs.push_back("extra" + std::to_string(i));
      invalid_node->add_output(invalid_outputs.back());
    }
    EXPECT_THROW(schema->Verify(*invalid_node), core::schema::SchemaError);
    EXPECT_THROW(core::builder::GraphBuilder(too_many_outputs, SchemaLookup()),
                 core::builder::BuilderError);

    for (bool automatic_outputs : {false, true}) {
      core::builder::GraphBuilder builder("optional_outputs", SchemaLookup());
      builder.SetOpsetVersion("", model.opset_import(0).version());
      for (const auto &input : model.graph().input()) {
        builder.MakeInput(input);
      }
      std::vector<std::string> inputs;
      for (const auto &input : node.input()) {
        inputs.push_back(input.value());
      }
      EXPECT_THROW(builder.MakeNode(node.op_type().value(), inputs, invalid_outputs, "", "",
                                    node.attribute()),
                   core::builder::BuilderError);
      const auto outputs = builder.MakeNode(node.op_type().value(), inputs,
                                            automatic_outputs ? std::vector<std::string>{}
                                                              : std::vector<std::string>{"Y"},
                                            "", "", node.attribute());
      ASSERT_EQ(outputs.size(), 1u);
      builder.MakeOutput(outputs[0]);
      EXPECT_NO_THROW(checker::check_model(builder.ToModel()));
    }
  }
}

TEST(GraphBuilder, MakeNodeRejectsUnknownInput) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  EXPECT_THROW(builder.MakeNode("Add", {"missing", "y"}), core::builder::BuilderError);
}

TEST(GraphBuilder, MakeNodeAcceptsRepeatedProtoFieldAttributes) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  utils::RepeatedProtoField<AttributeProto> attributes;
  AttributeProto &alpha = attributes.add();
  alpha.set_name("alpha");
  alpha.set_type(AttributeProto::AttributeType::FLOAT);
  alpha.set_f(0.25f);

  const std::vector<std::string> outputs =
      builder.MakeNode("LeakyRelu", {"x"}, {}, "", "", attributes);
  ASSERT_EQ(outputs.size(), 1u);
  ASSERT_EQ(builder.Nodes().size(), 1u);
  const NodeProto &node = builder.Nodes()[0];
  ASSERT_EQ(node.attribute().size(), 1);
  EXPECT_EQ(node.attribute()[0].name().value(), "alpha");
  EXPECT_FLOAT_EQ(node.attribute()[0].f(), 0.25f);
}

TEST(GraphBuilder, ExternalInitializerIsRecorded) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  builder.MakeExternalInitializer("w", core::symbolic::TensorType::kFloat, {4, 4}, "weights.bin", 0,
                                  64);
  EXPECT_TRUE(builder.HasName("w"));
  ASSERT_EQ(builder.Initializers().size(), 1u);
  const TensorProto &init = builder.Initializers()[0];
  EXPECT_EQ(init.name().value(), "w");
  EXPECT_EQ(init.data_location(), TensorProto::DataLocation::EXTERNAL);
}

TEST(GraphBuilder, ToModelProducesGraphWithOpset) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("y", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> outputs = builder.MakeNode("Add", {"x", "y"});
  builder.MakeOutput(outputs[0]);

  const ModelProto model = builder.ToModel();
  EXPECT_GT(model.ir_version(), 0);
  EXPECT_EQ(model.producer_name(), "onnx-light");
  EXPECT_EQ(model.graph().name(), "g");
  EXPECT_EQ(model.graph().node().size(), 1);
  ASSERT_GT(model.opset_import().size(), 0);
}

TEST(GraphBuilder, ImportsModelAndRootGraphMetadata) {
  core::builder::GraphBuilder source("source", SchemaLookup(), {{"", 18}});
  source.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2}));
  source.MakeOutput(source.MakeNode("Identity", {"x"})[0]);
  ModelProto model = source.ToModel(10);
  model.set_producer_name("original");
  model.set_producer_version("2.0");
  model.set_domain("com.example");
  model.set_model_version(42);
  model.set_doc_string("Model documentation");
  model.add_metadata("description", "model property");
  auto *graph = model.mutable_graph();
  graph->set_doc_string("Graph documentation");
  graph->add_metadata("description", "graph property");

  core::builder::GraphBuilder imported(model, SchemaLookup());
  const ModelProto exported = imported.ToModel();
  EXPECT_EQ(exported.ir_version(), 10);
  EXPECT_EQ(exported.producer_name(), model.producer_name());
  EXPECT_EQ(exported.producer_version(), model.producer_version());
  EXPECT_EQ(exported.domain(), model.domain());
  EXPECT_EQ(exported.model_version(), model.model_version());
  EXPECT_EQ(exported.doc_string(), model.doc_string());
  ASSERT_EQ(exported.metadata_props().size(), 1u);
  EXPECT_TRUE(exported.metadata_props()[0].Equals(model.metadata_props()[0]));
  EXPECT_EQ(exported.graph().name(), graph->name());
  EXPECT_EQ(exported.graph().doc_string(), graph->doc_string());
  ASSERT_EQ(exported.graph().metadata_props().size(), 1u);
  EXPECT_TRUE(exported.graph().metadata_props()[0].Equals(graph->metadata_props()[0]));
  EXPECT_EQ(imported.ToModel(11).ir_version(), 11);

  model.clear_producer_name();
  graph->clear_name();
  core::builder::GraphBuilder unnamed(model, SchemaLookup());
  const ModelProto unnamed_export = unnamed.ToModel();
  EXPECT_FALSE(unnamed_export.has_producer_name());
  EXPECT_FALSE(unnamed_export.graph().has_name());
  EXPECT_FALSE(unnamed.ToGraph().has_name());

  model.set_producer_name("");
  graph->set_name("");
  core::builder::GraphBuilder empty_names(model, SchemaLookup());
  const ModelProto empty_export = empty_names.ToModel();
  EXPECT_TRUE(empty_export.has_producer_name());
  EXPECT_TRUE(empty_export.producer_name().empty());
  EXPECT_TRUE(empty_export.graph().has_name());
  EXPECT_TRUE(empty_export.graph().name().empty());
}

TEST(GraphBuilder, PreservesImportedTopKDimensionNames) {
  core::builder::GraphBuilder source("topk", SchemaLookup(), {{"", 18}});
  core::symbolic::SymShape input_shape;
  input_shape.PushBack(core::symbolic::SymDim("N"));
  input_shape.PushBack(core::symbolic::SymDim("D"));
  source.MakeInput("X", core::symbolic::TensorType::kFloat, input_shape);
  source.MakeInput("K", core::symbolic::TensorType::kInt64, MakeShape({1}));
  const auto outputs = source.MakeNode("TopK", {"X", "K"}, {"values", "indices"});
  source.MakeNode("Identity", {outputs[0]}, {"Y"});
  source.MakeOutput("Y");
  ModelProto original = source.ToModel();
  ValueInfoProto value_info = original.graph().output()[0];
  value_info.set_name(outputs[0]);
  original.mutable_graph()->add_value_info(value_info);

  core::builder::GraphBuilder imported(original, SchemaLookup());
  const ModelProto rebuilt = imported.ToModel();
  core::builder::GraphBuilder imported_again(rebuilt, SchemaLookup());
  const ModelProto rebuilt_again = imported_again.ToModel();

  const auto output_dimension = [](const ModelProto &model) {
    return model.graph().output()[0].type().tensor_type().shape().dim()[1].dim_param().value();
  };
  EXPECT_EQ(output_dimension(original), "TopK_k");
  EXPECT_EQ(output_dimension(rebuilt), output_dimension(original));
  EXPECT_EQ(output_dimension(rebuilt_again), output_dimension(original));
}

TEST(GraphBuilder, BuildsTranslatedLinearModel) {
  core::builder::GraphBuilder builder("linear", SchemaLookup());
  builder.SetOpsetVersion("", 18);
  builder.MakeInput("X", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  TensorProto weight;
  weight.set_name("W");
  weight.set_data_type(TensorProto::DataType::FLOAT);
  weight.add_dims(3);
  weight.add_float_data(1.0f);
  weight.add_float_data(2.0f);
  weight.add_float_data(3.0f);
  builder.MakeInitializer(weight);

  TensorProto bias;
  bias.set_name("B");
  bias.set_data_type(TensorProto::DataType::FLOAT);
  bias.add_dims(3);
  bias.add_float_data(0.5f);
  bias.add_float_data(0.5f);
  bias.add_float_data(0.5f);
  builder.MakeInitializer(bias);

  const std::vector<std::string> multiplied = builder.MakeNode("Mul", {"X", "W"}, {"XW"});
  const std::vector<std::string> added = builder.MakeNode("Add", {multiplied[0], "B"}, {"Y"});
  builder.MakeOutput(added[0], core::symbolic::TensorType::kFloat, MakeShape({2, 3}));

  const ModelProto model = builder.ToModel();
  ASSERT_EQ(model.graph().node().size(), 2);
  EXPECT_EQ(model.graph().node()[0].op_type().value(), "Mul");
  EXPECT_EQ(model.graph().node()[1].op_type().value(), "Add");
  EXPECT_EQ(model.graph().initializer().size(), 2);
  EXPECT_EQ(model.graph().output()[0].name().value(), "Y");
}

TEST(GraphBuilder, ExplicitOpsetIsPreserved) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  builder.SetOpsetVersion("", 17);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("y", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeNode("Add", {"x", "y"});
  EXPECT_EQ(builder.OpsetVersion(""), 17);
}

TEST(GraphBuilder, InputOutputFromProto) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  ValueInfoProto vi;
  vi.set_name("x");
  core::symbolic::SymTensorToValueInfo(
      core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat, MakeShape({2, 3})),
      vi);
  builder.MakeInput(vi);
  EXPECT_TRUE(builder.HasName("x"));
  ASSERT_EQ(builder.Inputs().size(), 1u);
  EXPECT_EQ(builder.Inputs()[0].name().value(), "x");
  EXPECT_TRUE(builder.HasShape("x"));

  ValueInfoProto out;
  out.set_name("x");
  builder.MakeOutput(out);
  ASSERT_EQ(builder.Outputs().size(), 1u);
  EXPECT_EQ(builder.Outputs()[0].name().value(), "x");
}

TEST(GraphBuilder, ToStringDescribesContent) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("y", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> outputs = builder.MakeNode("Add", {"x", "y"});
  builder.MakeOutput(outputs[0]);

  const std::string text = builder.ToString();
  EXPECT_NE(text.find("GraphBuilder(name=g)"), std::string::npos);
  EXPECT_NE(text.find("inputs (2)"), std::string::npos);
  EXPECT_NE(text.find("nodes (1)"), std::string::npos);
  EXPECT_NE(text.find("Add("), std::string::npos);
}

TEST(GraphBuilder, LocalFunctionIsANestedBuilder) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.SetOpsetVersion("custom", 1);
  core::builder::GraphBuilder &fct = builder.MakeLocalFunction("MyFct", "custom");
  fct.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  fct.MakeInput("b", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> outputs = fct.MakeNode("Add", {"a", "b"});
  fct.MakeOutput(outputs[0]);

  EXPECT_TRUE(builder.HasLocalFunction("MyFct"));
  EXPECT_EQ(builder.LocalFunction("MyFct").Nodes().size(), 1u);
  EXPECT_THROW(builder.MakeLocalFunction("MyFct"), core::builder::BuilderError);

  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  builder.MakeInput("z", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const std::vector<std::string> top = builder.MakeNode("MyFct", {"x", "z"}, {}, "custom");
  builder.MakeOutput(top[0]);

  const ModelProto model = builder.ToModel();
  ASSERT_EQ(model.functions().size(), 1);
  EXPECT_EQ(model.functions(0).name().value(), "MyFct");
}

TEST(GraphBuilder, RegisterLocalFunctionComparesDeclarationsAfterRefresh) {
  FunctionProto function;
  function.set_name("F");
  function.set_domain("custom");
  function.add_opset("", 18);
  function.add_input("x");
  function.add_output("y");
  function.add_node(MakeNode("Neg", {"x"}, {"y"}));

  for (bool make_first : {false, true}) {
    SCOPED_TRACE(make_first);
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 18}, {"custom", 1}});
    if (make_first)
      builder.MakeLocalFunction(function);
    ASSERT_NO_THROW(builder.RegisterLocalFunction(function));
    auto &local = builder.LocalFunction("F");
    EXPECT_EQ(local.RemoveUnusedNodes(), 0u);
    EXPECT_NO_THROW(builder.RegisterLocalFunction(function));

    ValueInfoProto annotation;
    annotation.set_name("x");
    auto *type = annotation.mutable_type()->mutable_tensor_type();
    type->set_elem_type(TensorProto::FLOAT);
    type->mutable_shape()->add_dim()->set_dim_value(2);
    local.UpdateInput(annotation);
    EXPECT_THROW(builder.RegisterLocalFunction(function), core::builder::BuilderError);
  }
}

TEST(GraphBuilder, MoveAssignmentTransfersLocalFunctionRegistration) {
  FunctionProto original;
  original.set_name("F");
  original.set_domain("custom");
  original.add_opset("", 18);
  original.add_input("x");
  original.add_output("y");
  original.add_node(MakeNode("Neg", {"x"}, {"y"}));
  FunctionProto replacement = original;
  replacement.ref_node()[0].set_op_type("Abs");

  core::builder::GraphBuilder target("target", SchemaLookup(), {{"", 18}, {"custom", 1}});
  core::builder::GraphBuilder source("source", SchemaLookup(), {{"", 18}, {"custom", 1}});
  target.RegisterLocalFunction(original);
  source.RegisterLocalFunction(replacement);
  target.LocalFunction("F") = std::move(source.LocalFunction("F"));

  EXPECT_NO_THROW(target.RegisterLocalFunction(replacement));
  EXPECT_THROW(target.RegisterLocalFunction(original), core::builder::BuilderError);
}

TEST(GraphBuilder, SubgraphIsANestedBuilder) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  core::builder::GraphBuilder &body = builder.MakeSubgraph("body");
  body.MakeInput("a", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  EXPECT_TRUE(builder.HasSubgraph("body"));
  EXPECT_EQ(builder.Subgraph("body").Inputs().size(), 1u);
  EXPECT_THROW(builder.MakeSubgraph("body"), core::builder::BuilderError);
}

} // namespace Test
