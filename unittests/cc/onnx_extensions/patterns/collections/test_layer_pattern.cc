// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/builder/pattern_registry.h"
#include "onnx_core/graph/operator_groups.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_core/shapes/dispatch_table.h"
#include "onnx_extensions/patterns/collections/layer_pattern.h"
#include "onnx_extensions/patterns/collections/partition_group_pattern.h"
#include "onnx_extensions/patterns/dispatch_table.h"
#include "onnx_extensions/shapes/dispatch_table.h"
#include "onnx_lib/checker.h"
#include "onnx_op/operator_sets.h"
#include "onnx_proto/onnx_helper.h"
#include "onnx_proto/onnx_verify.h"
#include "onnx_proto/stream.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {
namespace {

core::builder::GraphBuilder::SchemaLookupFn LayerSchemaLookup() {
  onnx_shapes::RegisterShapeFunctions();
  return [](const std::string &op_type) {
    return onnx_op::GetAllOnnxOpSchemasWithHistory(op_type, false);
  };
}

core::symbolic::SymShape LayerShape(std::initializer_list<int64_t> dimensions) {
  core::symbolic::SymShape shape;
  for (int64_t dimension : dimensions)
    shape.PushBack(core::symbolic::SymDim(dimension));
  return shape;
}

core::symbolic::SymShape DynamicLayerShape(int64_t width) {
  core::symbolic::SymShape shape;
  shape.PushBack(core::symbolic::SymDim("batch"));
  shape.PushBack(core::symbolic::SymDim(width));
  return shape;
}

std::map<std::string, GraphProto> &LayerBodies() {
  static std::map<std::string, GraphProto> layer_bodies;
  return layer_bodies;
}

void CacheLayerBodies(core::builder::GraphBuilder &builder) {
  auto &layer_bodies = LayerBodies();
  layer_bodies.clear();
  const auto collect = [&](const auto &self, core::builder::GraphBuilder &scope) -> void {
    for (const auto &function_builder : scope.LocalFunctions()) {
      if (function_builder->name() == "Layer" || function_builder->name().find("Layer_") == 0) {
        FunctionProto function = function_builder->ToFunction("ai.rt");
        GraphProto body;
        std::unordered_map<std::string, ValueInfoProto> value_info;
        for (const auto &value : function.value_info())
          value_info.emplace(value.name(), value);
        for (const auto &name : function.input()) {
          ValueInfoProto value;
          value.set_name(name);
          if (const auto found = value_info.find(name); found != value_info.end())
            value = found->second;
          *body.add_input() = std::move(value);
        }
        for (const auto &name : function.output()) {
          ValueInfoProto value;
          value.set_name(name);
          if (const auto found = value_info.find(name); found != value_info.end())
            value = found->second;
          *body.add_output() = std::move(value);
        }
        for (const auto &value : function.value_info())
          if (std::none_of(function.input().begin(), function.input().end(),
                           [&](const std::string &name) { return name == value.name(); }) &&
              std::none_of(function.output().begin(), function.output().end(),
                           [&](const std::string &name) { return name == value.name(); }))
            *body.add_value_info() = value;
        for (const auto &node : function.node())
          *body.add_node() = node;
        layer_bodies[function.name()] = std::move(body);
      }
      self(self, *function_builder);
    }
    for (const auto &subgraph : scope.Subgraphs())
      self(self, *subgraph);
  };
  collect(collect, builder);
}

utils::RepeatedProtoField<AttributeProto> LayerIntAttribute(const std::string &name,
                                                            int64_t value) {
  utils::RepeatedProtoField<AttributeProto> attributes;
  auto &attribute = attributes.add();
  attribute.set_name(name);
  attribute.set_type(AttributeProto::INT);
  attribute.set_i(value);
  return attributes;
}

RewritingProto OptimizeLayers(core::builder::GraphBuilder &builder) {
  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  patterns.push_back(onnx_patterns::CreatePattern("RepeatedLayer"));
  core::builder::GraphGraph graph(builder, std::move(patterns));
  RewritingProto rewrites = graph.Optimize();
  CacheLayerBodies(builder);
  return rewrites;
}

bool IsLayer(const NodeProto &node) {
  return node.domain().value() == "ai.rt" &&
         (node.op_type() == "Layer" || node.op_type().find("Layer_") == 0);
}

const GraphProto *LayerBody(const NodeProto &node) {
  auto &layer_bodies = LayerBodies();
  const auto found = layer_bodies.find(node.op_type());
  return found == layer_bodies.end() ? nullptr : &found->second;
}

void ExpectClosedGraph(const GraphProto &graph, std::set<std::string> available = {}) {
  std::set<std::string> formal_inputs;
  for (const auto &input : graph.input())
    EXPECT_TRUE(formal_inputs.insert(input.name().value()).second);
  available.insert(formal_inputs.begin(), formal_inputs.end());
  for (const auto &initializer : graph.initializer())
    available.insert(initializer.name().value());
  for (const auto &node : graph.node()) {
    for (const auto &input : node.input()) {
      if (!input.value().empty()) {
        EXPECT_TRUE(available.count(input.value()))
            << node.op_type().value() << ": " << input.value();
      }
    }
    for (const auto &attribute : node.attribute()) {
      if (attribute.has_g())
        ExpectClosedGraph(attribute.g(), available);
      for (const auto &nested : attribute.graphs())
        ExpectClosedGraph(nested, available);
    }
    for (const auto &output : node.output()) {
      if (!output.value().empty()) {
        EXPECT_TRUE(available.insert(output.value()).second) << output.value();
      }
    }
  }
  for (const auto &output : graph.output())
    EXPECT_TRUE(available.count(output.name().value())) << output.name().value();
}

std::size_t ExpectLayerContracts(const GraphProto &graph, std::set<std::string> available = {}) {
  std::size_t count = 0;
  for (const auto &node : graph.node()) {
    if (!IsLayer(node))
      continue;
    ++count;
    const GraphProto *body = LayerBody(node);
    EXPECT_NE(body, nullptr);
    if (!body)
      continue;
    EXPECT_EQ(body->input().size(), node.input().size());
    EXPECT_EQ(body->output().size(), node.output().size());
    EXPECT_TRUE(body->initializer().empty());
    std::set<std::string> inputs;
    std::set<std::string> outputs;
    for (const auto &input : body->input()) {
      EXPECT_TRUE(input.has_type());
      EXPECT_TRUE(inputs.insert(input.name().value()).second);
    }
    for (const auto &output : body->output()) {
      EXPECT_TRUE(output.has_type());
      EXPECT_TRUE(outputs.insert(output.name().value()).second);
    }
    for (const auto &inner : body->node())
      EXPECT_FALSE(IsLayer(inner));
    ExpectClosedGraph(*body);
  }
  ExpectClosedGraph(graph, std::move(available));
  return count;
}

std::string ConstantKey(const TensorProto &tensor) {
  std::string key = "constant:" + std::to_string(tensor.data_type());
  for (const auto dim : tensor.dims())
    key += ":" + std::to_string(dim);
  key += "|";
  if (tensor.data_type() == TensorProto::STRING) {
    for (const auto &value : tensor.string_data())
      key += std::to_string(value.size()) + ":" + value.value();
  } else {
    const auto value = core::runtime::TensorFromProto(tensor);
    if (value.size_bytes())
      key.append(reinterpret_cast<const char *>(value.bytes()), value.size_bytes());
  }
  return key;
}

// Names every inlined operator output by the structure of its producers, so the
// comparison checks dataflow equivalence independently of the topological order.
void CollectOriginalOperators(const GraphProto &graph, std::multiset<std::string> &operators,
                              std::map<std::string, std::string> &bindings) {
  auto resolve = [&](const std::string &name) {
    const auto found = bindings.find(name);
    return found == bindings.end() ? name : found->second;
  };
  for (const auto &initializer : graph.initializer())
    bindings[initializer.name().value()] = ConstantKey(initializer);
  for (const auto &node : graph.node()) {
    if (NormaliseDomain(node.domain()) == "ai.onnx" && node.op_type() == "Constant") {
      TensorProto tensor;
      if (const auto *value = FindAttribute(node, "value"); value != nullptr && value->has_t())
        tensor = utils::CopyWithSharedTensorStorage(value->t());
      else if (const auto *value = FindAttribute(node, "value_float"); value != nullptr) {
        tensor.set_data_type(TensorProto::FLOAT);
        tensor.add_float_data(value->f());
      } else if (const auto *value = FindAttribute(node, "value_int"); value != nullptr) {
        tensor.set_data_type(TensorProto::INT64);
        tensor.add_int64_data(value->i());
      }
      ASSERT_NE(tensor.data_type(), TensorProto::UNDEFINED);
      bindings[node.output(0).value()] = ConstantKey(tensor);
    } else if (IsLayer(node)) {
      const GraphProto *body = LayerBody(node);
      ASSERT_NE(body, nullptr);
      ASSERT_EQ(body->input().size(), node.input().size());
      ASSERT_EQ(body->output().size(), node.output().size());
      std::map<std::string, std::string> arguments;
      for (std::size_t index = 0; index < body->input().size(); ++index)
        arguments[body->input()[index].name().value()] = resolve(node.input()[index].value());
      CollectOriginalOperators(*body, operators, arguments);
      for (std::size_t index = 0; index < body->output().size(); ++index)
        bindings[node.output()[index].value()] = arguments.at(body->output()[index].name().value());
    } else {
      ASSERT_FALSE(node.name().value().empty());
      std::string signature =
          node.domain().value() + ":" + node.op_type().value() + ":" + node.overload().value();
      for (const auto &input : node.input())
        signature += "|in:" + resolve(input.value());
      const std::string producer = "node" + std::to_string(std::hash<std::string>{}(signature));
      for (std::size_t port = 0; port < node.output().size(); ++port) {
        const auto &output = node.output()[port].value();
        if (!output.empty())
          bindings[output] = producer + ":" + std::to_string(port);
      }
      operators.insert(std::move(signature));
    }
  }
}

void ExpectOriginalOperators(const GraphProto &before, const GraphProto &after) {
  std::multiset<std::string> expected, actual;
  std::map<std::string, std::string> expected_bindings, actual_bindings;
  CollectOriginalOperators(before, expected, expected_bindings);
  CollectOriginalOperators(after, actual, actual_bindings);
  EXPECT_EQ(actual, expected);
  for (const auto &output : before.output())
    EXPECT_EQ(actual_bindings.at(output.name().value()),
              expected_bindings.at(output.name().value()));
}

void ExpectCoherentLayerMetadata(const core::builder::GraphBuilder &builder) {
  const GraphProto graph = builder.BuildGraph();
  core::compute::ComputeContext expected;
  const auto tags = expected.ComputeValueAndNodeTags(graph);
  expected.ComputeInPlaceReuseGraph(graph, builder.Shapes(), false, tags.first);
  EXPECT_EQ(builder.Compute().ValueTags(), expected.ValueTags());
  EXPECT_EQ(builder.Compute().NodeTags(), expected.NodeTags());
  EXPECT_EQ(builder.Compute().Reuse(), expected.Reuse());
  EXPECT_TRUE(builder.Compute().Memory().empty());
  EXPECT_TRUE(builder.Compute().PeakMemory().empty());
  ASSERT_EQ(builder.Compute().Size(), builder.Nodes().size());

  std::set<std::string> inputs;
  for (const auto &input : builder.Inputs()) {
    inputs.insert(input.name().value());
    EXPECT_TRUE(builder.Shapes().Has(input.name().value()));
  }
  for (std::size_t index = 0; index < builder.Nodes().size(); ++index) {
    const auto &node = builder.Nodes()[index];
    for (const auto &reuse : builder.Compute().NodeReuse(index)) {
      ASSERT_GE(reuse.input_index, 0);
      ASSERT_LT(reuse.input_index, node.input_size());
      EXPECT_FALSE(inputs.count(node.input()[reuse.input_index].value()));
    }
  }
  GraphProto annotated = graph;
  builder.Compute().WriteToGraph(annotated);
  for (const auto &node : annotated.node())
    for (const auto &metadata : node.metadata_props())
      if (metadata.key().value() == core::compute::kReleaseAfterMetadataKey) {
        const std::string released = ";" + metadata.value().value() + ";";
        for (const auto &input : inputs)
          EXPECT_EQ(released.find(";" + input + ";"), std::string::npos);
      }
}

void AddLayerWeight(core::builder::GraphBuilder &builder, const std::string &name, int64_t input,
                    int64_t output, float value = 1.0f) {
  builder.MakeInitializer(
      MakeInitializer<float>(name.c_str(), {input, output},
                             std::vector<float>(static_cast<std::size_t>(input * output), value)));
}

void AddMatMulLayer(core::builder::GraphBuilder &builder, const std::string &input,
                    const std::string &weight, const std::string &prefix) {
  builder.MakeNode("MatMul", {input, weight}, {prefix + "_mm"}, "", prefix + "_matmul");
  builder.MakeNode("Relu", {prefix + "_mm"}, {prefix}, "", prefix + "_relu");
}

void BuildResidualLayersWithInputMask(core::builder::GraphBuilder &builder,
                                      bool interleave_opaque = false) {
  const auto shape = LayerShape({2, 4});
  auto &attention = builder.MakeLocalFunction("LinearAttention", "local.test");
  attention.MakeInput("x", core::symbolic::TensorType::kFloat, shape);
  attention.MakeInput("mask", core::symbolic::TensorType::kFloat, shape);
  attention.MakeNode("Add", {"x", "mask"}, {"y"});
  attention.MakeOutput("y");
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, shape);
  builder.MakeInput("mask", core::symbolic::TensorType::kInt32, shape);
  std::string input = "x";
  for (int layer = 0; layer < 3; ++layer) {
    const std::string prefix = "layer" + std::to_string(layer);
    for (int weight = 0; weight < 3; ++weight)
      AddLayerWeight(builder, prefix + "_w" + std::to_string(weight), 4, 4,
                     static_cast<float>(layer * 3 + weight + 1) / 32);
    builder.MakeNode("MatMul", {input, prefix + "_w0"}, {prefix + "_q"}, "", prefix + "_q_node");
    if (layer == 0 && interleave_opaque) {
      builder.MakeNode("Opaque", {"x"}, {"side"}, "other", "opaque_side");
      builder.MakeOutput("side", core::symbolic::TensorType::kFloat, shape);
    }
    if (layer == 0)
      builder.MakeNode("Cast", {"mask"}, {"float_mask"}, "", "prepare_mask",
                       LayerIntAttribute("to", TensorProto::FLOAT));
    builder.MakeNode("LinearAttention", {prefix + "_q", "float_mask"}, {prefix + "_attention"},
                     "local.test", prefix + "_attention_node");
    builder.MakeNode("MatMul", {prefix + "_attention", prefix + "_w1"}, {prefix + "_projection"},
                     "", prefix + "_projection_node");
    builder.MakeNode("Add", {input, prefix + "_projection"}, {prefix + "_residual"}, "",
                     prefix + "_residual_node");
    builder.MakeNode("MatMul", {prefix + "_residual", prefix + "_w2"}, {prefix + "_mlp"}, "",
                     prefix + "_mlp_node");
    builder.MakeNode("Add", {prefix + "_residual", prefix + "_mlp"}, {prefix}, "",
                     prefix + "_output_node");
    input = prefix;
  }
  builder.MakeOutput(input);
}

bool SameModelForReplay(ModelProto left, ModelProto right) {
  const auto nodes_use_layer_domain = [](const auto &self, const auto &nodes) -> bool {
    for (const NodeProto &node : nodes) {
      if (node.domain() == "ai.rt")
        return true;
      for (const auto &attribute : node.attribute()) {
        if (attribute.has_g() && self(self, attribute.g().node()))
          return true;
        for (const auto &graph : attribute.graphs())
          if (self(self, graph.node()))
            return true;
      }
    }
    return false;
  };
  const auto sort_opsets = [](auto &scope, bool drop_unused_layer_import) {
    std::vector<std::pair<std::string, int64_t>> imports;
    for (const auto &opset : scope.opset_import()) {
      if (!drop_unused_layer_import || opset.domain() != "ai.rt")
        imports.emplace_back(opset.domain(), opset.version());
    }
    std::sort(imports.begin(), imports.end());
    scope.clear_opset_import();
    for (const auto &[domain, version] : imports)
      scope.add_opset(domain, version);
  };
  for (auto *model : {&left, &right}) {
    sort_opsets(*model, false);
    for (auto &function : model->ref_functions()) {
      bool uses_layer = nodes_use_layer_domain(nodes_use_layer_domain, function.node());
      for (const auto &attribute : function.attribute_proto()) {
        if (attribute.has_g())
          uses_layer |= nodes_use_layer_domain(nodes_use_layer_domain, attribute.g().node());
        for (const auto &graph : attribute.graphs())
          uses_layer |= nodes_use_layer_domain(nodes_use_layer_domain, graph.node());
      }
      sort_opsets(function, !uses_layer);
    }
  }
  return left.Equals(right);
}

TEST(RepeatedLayerPattern, DynamicMatMulLayersKeepDistinctWeightsExternalAndAreIdempotent) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, DynamicLayerShape(4));
  AddLayerWeight(builder, "w0", 4, 4, 0.5f);
  AddLayerWeight(builder, "w1", 4, 4, 1.5f);
  AddLayerWeight(builder, "w2", 4, 4, 2.5f);
  AddMatMulLayer(builder, "x", "w0", "h0");
  AddMatMulLayer(builder, "h0", "w1", "h1");
  AddMatMulLayer(builder, "h1", "w2", "h2");
  builder.MakeOutput("h2");
  const GraphProto before = builder.BuildGraph();
  ASSERT_TRUE(builder.Shapes().Has("h2"));
  const auto shape = builder.GetShape("h2");

  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  ASSERT_TRUE(builder.Shapes().Has("h2"));
  const GraphProto after = builder.BuildGraph();
  EXPECT_GE(ExpectLayerContracts(after), 2u);
  ExpectOriginalOperators(before, after);
  ExpectCoherentLayerMetadata(builder);
  EXPECT_EQ(builder.GetShape("h2"), shape);
  EXPECT_EQ(builder.Initializers().size(), 3u);
  EXPECT_EQ(builder.OpsetVersion("ai.rt"), 1);
  const ModelProto model = builder.ToModel();
  EXPECT_EQ(model.functions().size(), 1u);
  for (const auto &info : model.functions()[0].value_info())
    for (const auto &metadata : info.metadata_props()) {
      EXPECT_NE(metadata.key(), core::symbolic::kValueInfoMinMetadataKey);
      EXPECT_NE(metadata.key(), core::symbolic::kValueInfoMaxMetadataKey);
    }
  for (std::size_t index = 0; index < before.initializer().size(); ++index)
    EXPECT_TRUE(after.initializer(index).Equals(before.initializer(index)));
  for (const auto &node : after.node())
    if (IsLayer(node)) {
      EXPECT_EQ(node.op_type(), "Layer_MatMul_0");
    }
  for (const auto &function : model.functions())
    EXPECT_TRUE(function.name() == "Layer" || function.name().value().starts_with("Layer_"));
  std::set<std::string> external_weights;
  for (const auto &node : after.node())
    if (IsLayer(node))
      for (const auto &input : node.input())
        if (input.value().starts_with("w"))
          external_weights.insert(input.value());
  EXPECT_EQ(external_weights, (std::set<std::string>{"w0", "w1", "w2"}));
  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_TRUE(after.Equals(builder.BuildGraph()));
}

TEST(RepeatedLayerPattern, TagsRepeatedRegionsWithoutChangingNodesOrOpsets) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"ai.rt", 2}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, DynamicLayerShape(4));
  AddLayerWeight(builder, "w0", 4, 4);
  AddLayerWeight(builder, "w1", 4, 4);
  AddLayerWeight(builder, "w2", 4, 4);
  AddMatMulLayer(builder, "x", "w0", "h0");
  AddMatMulLayer(builder, "h0", "w1", "h1");
  AddMatMulLayer(builder, "h1", "w2", "h2");
  builder.MakeOutput("h2");
  const GraphProto before = builder.BuildGraph();

  std::vector<std::shared_ptr<core::builder::PatternOptimization>> patterns{
      std::make_shared<onnx_patterns::RepeatedLayerPattern>(0, 4096, true)};
  core::builder::GraphGraph graph(builder, patterns);
  EXPECT_FALSE(graph.Optimize().rewrites().empty());
  ASSERT_EQ(builder.Nodes().size(), before.node().size());
  EXPECT_TRUE(builder.LocalFunctions().empty());
  EXPECT_EQ(builder.OpsetVersion("ai.rt"), 2);
  for (std::size_t index = 0; index < builder.Nodes().size(); ++index) {
    EXPECT_EQ(builder.Nodes()[index].op_type(), before.node(index).op_type());
    EXPECT_EQ(builder.Nodes()[index].domain(), before.node(index).domain());
    EXPECT_EQ(builder.Nodes()[index].name(), before.node(index).name());
    EXPECT_EQ(builder.Nodes()[index].input_size(), before.node(index).input_size());
    EXPECT_EQ(builder.Nodes()[index].output_size(), before.node(index).output_size());
    for (int input = 0; input < builder.Nodes()[index].input_size(); ++input)
      EXPECT_EQ(builder.Nodes()[index].input(input), before.node(index).input(input));
    for (int output = 0; output < builder.Nodes()[index].output_size(); ++output)
      EXPECT_EQ(builder.Nodes()[index].output(output), before.node(index).output(output));
    EXPECT_EQ(builder.Nodes()[index].attribute_size(), before.node(index).attribute_size());
  }
  const auto tagged =
      std::count_if(builder.Nodes().begin(), builder.Nodes().end(), [](const NodeProto &node) {
        return std::any_of(node.metadata_props().begin(), node.metadata_props().end(),
                           [](const StringStringEntryProto &entry) {
                             return entry.key() == core::graph::kRepeatedLayerNodeTagMetadataKey;
                           });
      });
  EXPECT_GE(tagged, 4);
  const ModelProto exported = builder.ToModel();
  EXPECT_GT(std::count_if(exported.graph().node().begin(), exported.graph().node().end(),
                          [](const NodeProto &node) {
                            return std::any_of(
                                node.metadata_props().begin(), node.metadata_props().end(),
                                [](const StringStringEntryProto &entry) {
                                  return entry.key() ==
                                         core::graph::kRepeatedLayerNodeTagMetadataKey;
                                });
                          }),
            0);
  EXPECT_TRUE(graph.Optimize().rewrites().empty());
  EXPECT_TRUE(builder.LocalFunctions().empty());
}

TEST(RepeatedLayerPattern, OverlappingTagPatternsConverge) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"ai.rt", 2}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, DynamicLayerShape(4));
  AddLayerWeight(builder, "w0", 4, 4);
  AddLayerWeight(builder, "w1", 4, 4);
  AddLayerWeight(builder, "w2", 4, 4);
  AddMatMulLayer(builder, "x", "w0", "h0");
  AddMatMulLayer(builder, "h0", "w1", "h1");
  AddMatMulLayer(builder, "h1", "w2", "h2");
  builder.MakeOutput("h2");
  std::vector<std::shared_ptr<core::builder::PatternOptimization>> patterns{
      std::make_shared<onnx_patterns::RepeatedLayerPattern>(0, 4096, true),
      std::make_shared<onnx_patterns::PartitionGroupPattern>(0, std::nullopt, 2, 128, std::nullopt,
                                                             true)};
  core::builder::GraphGraph graph(builder, patterns);
  core::builder::OptimizationReport report;
  EXPECT_FALSE(graph.Optimize(-1, &report).rewrites().empty());
  EXPECT_LT(report.iterations, 8u);
  EXPECT_TRUE(builder.LocalFunctions().empty());

  bool overlapping_tags = false;
  for (const auto &node : builder.Nodes()) {
    bool repeated = false, partition = false;
    for (const auto &entry : node.metadata_props()) {
      repeated = repeated || entry.key() == core::graph::kRepeatedLayerNodeTagMetadataKey;
      partition = partition || entry.key() == core::graph::kPartitionGroupNodeTagMetadataKey;
    }
    overlapping_tags = overlapping_tags || (repeated && partition);
  }
  EXPECT_TRUE(overlapping_tags);
  EXPECT_TRUE(graph.Optimize().rewrites().empty());
  EXPECT_TRUE(builder.LocalFunctions().empty());
}

TEST(RepeatedLayerPattern, NestedExtractionExportsRequiredImportAndPreservesReplayUndo) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  builder.MakeInput("condition", core::symbolic::TensorType::kBool, LayerShape({}));
  AddLayerWeight(builder, "w0", 4, 4, 0.5f);
  AddLayerWeight(builder, "w1", 4, 4, 1.5f);
  utils::RepeatedProtoField<AttributeProto> attributes;
  for (const auto &name : {"then_branch", "else_branch"}) {
    auto &branch = builder.MakeSubgraph(name);
    if (std::string(name) == "then_branch") {
      AddMatMulLayer(branch, "x", "w0", "h0");
      AddMatMulLayer(branch, "h0", "w1", "h1");
      branch.MakeOutput("h1");
    } else {
      branch.MakeNode("Relu", {"x"}, {"other"});
      branch.MakeOutput("other");
    }
    auto &reference = attributes.add();
    reference.set_name(std::string(name) + "_ref");
    reference.set_type(AttributeProto::STRING);
    reference.set_s(name);
  }
  builder.MakeNode("If", {"condition"}, {"selected"}, "", "", attributes);
  builder.MakeOutput("selected");
  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  patterns.push_back(onnx_patterns::CreatePattern("RepeatedLayer"));
  core::builder::GraphGraph optimizer(builder, std::move(patterns));
  optimizer.Canonicalize();
  const auto original = builder.BuildGraph();
  const auto original_version = builder.OpsetVersion("ai.rt");
  const auto plan = optimizer.Optimize();
  CacheLayerBodies(builder);
  EXPECT_GE(ExpectLayerContracts(builder.Subgraph("then_branch").BuildGraph(), {"x", "w0", "w1"}),
            2u);
  EXPECT_EQ(builder.OpsetVersion("ai.rt"), 1);
  const auto optimized = builder.ToModel();
  const auto optimized_graph = builder.BuildGraph();
  EXPECT_NO_THROW(VerifyModel(optimized));
  EXPECT_NO_THROW(checker::check_model(optimized));
  bool recorded = false;
  for (const auto &opset : plan.required_opset_imports())
    recorded |= opset.domain() == "ai.rt";
  EXPECT_TRUE(recorded);
  auto restored = builder.UndoRewritings(plan);
  EXPECT_EQ(restored.OpsetVersion("ai.rt"), original_version);
  std::string difference;
  EXPECT_TRUE(restored.BuildGraph().Equals(original, &difference)) << difference;
  auto replayed = restored.ApplyRewritings(plan);
  EXPECT_TRUE(replayed.BuildGraph().Equals(optimized_graph, &difference)) << difference;
  EXPECT_EQ(replayed.OpsetVersion("ai.rt"), 1);
  EXPECT_NO_THROW(VerifyModel(replayed.ToModel()));
  EXPECT_NO_THROW(checker::check_model(replayed.ToModel()));
}

TEST(RepeatedLayerPattern, ReusesBodiesWithDistinctExporterProvenance) {
  core::builder::GraphBuilder source("g", LayerSchemaLookup(), {{"", 28}});
  source.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  for (int index = 0; index < 3; ++index) {
    const std::string suffix = std::to_string(index);
    AddLayerWeight(source, "w" + suffix, 4, 4, static_cast<float>(index + 1));
    AddMatMulLayer(source, "x", "w" + suffix, "h" + suffix);
    source.MakeOutput("h" + suffix);
  }
  ModelProto model = source.ToModel();
  for (auto &node : model.ref_graph().ref_node()) {
    node.set_doc_string("Documentation for " + node.name().value());
    for (const auto *key :
         {"namespace", "pkg.onnxscript.class_hierarchy", "pkg.onnxscript.name_scopes",
          "pkg.onnxscript.stack_trace", "pkg.onnxscript.shape_inference_error"}) {
      auto *metadata = node.add_metadata_props();
      metadata->set_key(key);
      metadata->set_value(node.name().value());
    }
  }
  core::builder::GraphBuilder builder(model, LayerSchemaLookup());
  ASSERT_FALSE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 3u);
  ASSERT_EQ(builder.LocalFunctions().size(), 1u);
  ExpectCoherentLayerMetadata(builder);
  const ModelProto extracted = builder.ToModel();
  EXPECT_EQ(extracted.functions(0).node(0).doc_string(), model.graph().node(0).doc_string());
  for (const auto &metadata : model.graph().node(0).metadata_props()) {
    if (metadata.key() == "namespace" || metadata.key().value().rfind("pkg.onnxscript.", 0) == 0) {
      EXPECT_TRUE(std::any_of(extracted.functions(0).node(0).metadata_props().begin(),
                              extracted.functions(0).node(0).metadata_props().end(),
                              [&](const auto &entry) { return entry.Equals(metadata); }));
    }
  }
  ExpectOriginalOperators(model.graph(), builder.BuildGraph());
}

TEST(RepeatedLayerPattern, ReusesBodiesWithoutComparingInferredSymbolNames) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, DynamicLayerShape(4));
  for (int index = 0; index < 3; ++index) {
    const std::string suffix = std::to_string(index);
    AddLayerWeight(builder, "w" + suffix, 4, 4, static_cast<float>(index + 1));
    builder.MakeNode("MatMul", {"x", "w" + suffix}, {"m" + suffix}, "", "matmul" + suffix);
    builder.MakeOutput("m" + suffix);
    builder.MakeNode("NonZero", {"m" + suffix}, {"y" + suffix}, "", "nonzero" + suffix);
    builder.MakeOutput("y" + suffix);
    builder.MakeNode("Shape", {"y" + suffix}, {"s" + suffix}, "", "shape" + suffix);
    builder.MakeOutput("s" + suffix);
  }
  const GraphProto before = builder.BuildGraph();
  ASSERT_FALSE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 3u);
  EXPECT_EQ(builder.LocalFunctions().size(), 1u);
  std::set<std::string> counts;
  for (int index = 0; index < 3; ++index) {
    const std::string suffix = std::to_string(index);
    EXPECT_EQ(builder.GetShape("m" + suffix).Shape(), DynamicLayerShape(4));
    const auto &shape = builder.GetShape("y" + suffix).Shape();
    ASSERT_EQ(shape.Rank(), 2u);
    EXPECT_EQ(shape[0], core::symbolic::SymDim(2));
    ASSERT_TRUE(shape[1].IsExpr());
    EXPECT_TRUE(counts.insert(shape[1].AsExpr()).second);
    ASSERT_TRUE(builder.GetShape("s" + suffix).HasValueAsShape());
    EXPECT_EQ(builder.GetShape("s" + suffix).ValueAsShape(), shape);
  }
  ExpectOriginalOperators(before, builder.BuildGraph());
  ExpectCoherentLayerMetadata(builder);
  EXPECT_NO_THROW(VerifyModel(builder.ToModel()));
}

TEST(RepeatedLayerPattern, LiteralConstantsDoNotSplitRepeatedLayers) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  std::string input = "x";
  for (int index = 0; index < 3; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddLayerWeight(builder, "w" + std::to_string(index), 4, 4, static_cast<float>(index + 1));
    builder.MakeNode("MatMul", {input, "w" + std::to_string(index)}, {prefix + "_mm"}, "",
                     prefix + "_matmul");
    if (index == 0) {
      utils::RepeatedProtoField<AttributeProto> attributes;
      auto &value = attributes.add();
      value.set_name("value_float");
      value.set_type(AttributeProto::FLOAT);
      value.set_f(0.25f);
      builder.MakeNode("Constant", {}, {"bias"}, "", "literal_bias", attributes);
    }
    builder.MakeNode("Add", {prefix + "_mm", "bias"}, {prefix + "_biased"}, "", prefix + "_add");
    builder.MakeNode("Relu", {prefix + "_biased"}, {prefix}, "", prefix + "_relu");
    input = prefix;
  }
  builder.MakeOutput(input);
  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  patterns.push_back(onnx_patterns::CreatePattern("RepeatedLayer"));
  core::builder::GraphGraph optimizer(builder, std::move(patterns));
  optimizer.Canonicalize();
  const ModelProto original = builder.ToModel();
  core::builder::ConstantFoldingOptions folding;
  folding.enabled = false;
  const auto plan = optimizer.Optimize(-1, nullptr, folding);
  ASSERT_FALSE(plan.rewrites().empty());
  CacheLayerBodies(builder);
  EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 3u);
  ASSERT_EQ(builder.Nodes().size(), 3u);
  ASSERT_EQ(builder.LocalFunctions().size(), 1u);
  EXPECT_EQ(builder.LocalFunctions()[0]->Nodes().size(), 4u);
  EXPECT_EQ(builder.LocalFunctions()[0]->Nodes()[0].op_type(), "Constant");
  ExpectCoherentLayerMetadata(builder);
  const ModelProto extracted = builder.ToModel();
  EXPECT_NO_THROW(VerifyModel(extracted));
  auto restored = builder.UndoRewritings(plan);
  EXPECT_TRUE(restored.ToModel().Equals(original));
  auto replayed = restored.ApplyRewritings(plan);
  EXPECT_TRUE(replayed.ToModel().Equals(extracted));
}

TEST(RepeatedLayerPattern, ExtractsWholeHybridMotifsAcrossSharedWeightConversions) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  const auto shape = LayerShape({1, 2, 3, 4});
  for (const auto *name : {"x", "k", "v"})
    builder.MakeInput(name, core::symbolic::TensorType::kFloat, shape);
  builder.MakeInitializer(MakeInitializer<int64_t>("bias", {}, {1}));
  std::string input = "x";
  for (int block = 0; block < 12; ++block) {
    const std::string prefix = "block" + std::to_string(block);
    AddLayerWeight(builder, prefix + "_weight", 4, 4, static_cast<float>(block + 1) / 16);
    builder.MakeNode("MatMul", {input, prefix + "_weight"}, {prefix + "_mm"}, "", prefix + "_mm");
    if (block == 0)
      builder.MakeNode("Cast", {"bias"}, {"converted_bias"}, "", "prepare_bias",
                       LayerIntAttribute("to", TensorProto::FLOAT));
    builder.MakeNode("Add", {prefix + "_mm", "converted_bias"}, {prefix + "_biased"}, "",
                     prefix + "_add");
    input = prefix + "_biased";
    for (int activation = 0; activation < 17; ++activation) {
      const std::string output = prefix + "_relu" + std::to_string(activation);
      builder.MakeNode("Relu", {input}, {output}, "", output);
      input = output;
    }
    if (block % 4 == 3) {
      builder.MakeNode("Attention", {input, "k", "v"}, {prefix + "_attention"}, "",
                       prefix + "_attention");
      input = prefix + "_attention";
    }
  }
  builder.MakeOutput(input);
  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  patterns.push_back(onnx_patterns::CreatePattern("RepeatedLayer"));
  core::builder::GraphGraph optimizer(builder, std::move(patterns));
  optimizer.Canonicalize();
  const ModelProto original = builder.ToModel();
  core::builder::ConstantFoldingOptions folding;
  folding.enabled = false;
  const auto plan = optimizer.Optimize(-1, nullptr, folding);
  ASSERT_FALSE(plan.rewrites().empty());
  CacheLayerBodies(builder);
  CacheLayerBodies(builder);
  EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 3u);
  ASSERT_EQ(builder.LocalFunctions().size(), 1u);
  EXPECT_EQ(builder.LocalFunctions()[0]->Nodes().size(), 77u);
  ASSERT_EQ(builder.Nodes().size(), 4u);
  EXPECT_EQ(builder.Nodes()[0].name(), "prepare_bias");
  ExpectCoherentLayerMetadata(builder);
  const ModelProto extracted = builder.ToModel();
  EXPECT_NO_THROW(VerifyModel(extracted));
  EXPECT_NO_THROW(checker::check_model(extracted));
  auto restored = builder.UndoRewritings(plan);
  EXPECT_TRUE(restored.ToModel().Equals(original));
  EXPECT_TRUE(restored.ApplyRewritings(plan).ToModel().Equals(extracted));
}

TEST(RepeatedLayerPattern, ExtractsRepeatedMotifsFromHybridLayers) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"local.test", 1}});
  const auto shape = LayerShape({2, 4});
  for (const std::string op : {"LinearAttention", "FullAttention"}) {
    auto &function = builder.MakeLocalFunction(op, "local.test");
    function.MakeInput("x", core::symbolic::TensorType::kFloat, shape);
    function.MakeNode(op == "LinearAttention" ? "Relu" : "Sigmoid", {"x"}, {"y"});
    function.MakeOutput("y");
  }
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, shape);
  std::string input = "x";
  for (int layer = 0; layer < 24; ++layer) {
    const std::string prefix = "layer" + std::to_string(layer);
    for (int weight = 0; weight < 4; ++weight)
      AddLayerWeight(builder, prefix + "_w" + std::to_string(weight), 4, 4,
                     static_cast<float>(layer * 4 + weight + 1) / 512);
    builder.MakeNode("MatMul", {input, prefix + "_w0"}, {prefix + "_q"}, "", prefix + "_q");
    builder.MakeNode(layer % 4 == 3 ? "FullAttention" : "LinearAttention", {prefix + "_q"},
                     {prefix + "_attention"}, "local.test", prefix + "_attention_node");
    builder.MakeNode("MatMul", {prefix + "_attention", prefix + "_w1"}, {prefix + "_projection"},
                     "", prefix + "_projection_node");
    builder.MakeNode("Add", {input, prefix + "_projection"}, {prefix + "_residual"}, "",
                     prefix + "_residual_node");
    builder.MakeNode("MatMul", {prefix + "_residual", prefix + "_w2"}, {prefix + "_up"}, "",
                     prefix + "_up_node");
    builder.MakeNode(layer >= 4 && layer < 20 ? "Tanh" : "Relu", {prefix + "_up"},
                     {prefix + "_activation"}, "", prefix + "_activation_node");
    builder.MakeNode("MatMul", {prefix + "_activation", prefix + "_w3"}, {prefix + "_down"}, "",
                     prefix + "_down_node");
    builder.MakeNode("Add", {prefix + "_residual", prefix + "_down"}, {prefix}, "",
                     prefix + "_output_node");
    builder.MakeOutput(prefix + "_residual");
    input = prefix;
  }
  builder.MakeOutput(input);
  const GraphProto before = builder.BuildGraph();
  const ModelProto original = builder.ToModel();

  const RewritingProto rewrites = OptimizeLayers(builder);
  EXPECT_FALSE(rewrites.rewrites().empty());
  const GraphProto after = builder.BuildGraph();
  ExpectLayerContracts(after);
  ExpectOriginalOperators(before, after);
  std::map<std::string, std::size_t> calls;
  std::size_t uncovered = 0;
  for (const auto &node : after.node()) {
    if (IsLayer(node))
      ++calls[node.op_type()];
    else
      ++uncovered;
  }
  EXPECT_LT(uncovered, 24u);
  for (const auto &[name, count] : calls)
    EXPECT_GE(count, 2u) << name;
  ExpectCoherentLayerMetadata(builder);
  const ModelProto extracted = builder.ToModel();
  EXPECT_NO_THROW(VerifyModel(extracted));
  auto restored = builder.UndoRewritings(rewrites);
  EXPECT_TRUE(SameModelForReplay(restored.ToModel(), original));
  EXPECT_TRUE(SameModelForReplay(restored.ApplyRewritings(rewrites).ToModel(), extracted));
  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
}

TEST(RepeatedLayerPattern, MovesIndependentInputPreparationAcrossFirstResidualLayer) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"local.test", 1}});
  BuildResidualLayersWithInputMask(builder);
  const ModelProto original = builder.ToModel();
  const RewritingProto rewrites = OptimizeLayers(builder);
  ASSERT_FALSE(rewrites.rewrites().empty());
  ASSERT_EQ(ExpectLayerContracts(builder.BuildGraph()), 3u);
  ASSERT_EQ(builder.Nodes().size(), 4u);
  EXPECT_EQ(builder.Nodes()[0].name(), "prepare_mask");
  EXPECT_TRUE(IsLayer(builder.Nodes()[1]));
  ExpectCoherentLayerMetadata(builder);
  const ModelProto extracted = builder.ToModel();
  EXPECT_NO_THROW(VerifyModel(extracted));
  EXPECT_NO_THROW(checker::check_model(extracted));
  auto restored = builder.UndoRewritings(rewrites);
  EXPECT_TRUE(SameModelForReplay(restored.ToModel(), original));
  EXPECT_TRUE(SameModelForReplay(restored.ApplyRewritings(rewrites).ToModel(), extracted));
}

TEST(RepeatedLayerPattern, KeepsDeviceAnnotatedInputPreparationInOrder) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"local.test", 1}});
  BuildResidualLayersWithInputMask(builder);
  auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
  const auto preparation = std::find_if(nodes.begin(), nodes.end(), [](const NodeProto &node) {
    return node.name() == "prepare_mask";
  });
  ASSERT_NE(preparation, nodes.end());
  preparation->add_device_configurations()->set_configuration_id("pinned");
  const GraphProto original = builder.BuildGraph();

  OptimizeLayers(builder);
  ExpectOriginalOperators(original, builder.BuildGraph());
  ExpectCoherentLayerMetadata(builder);
}

TEST(RepeatedLayerPattern, InputPreparationDoesNotCrossOpaqueCalls) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(),
                                      {{"", 28}, {"local.test", 1}, {"other", 1}});
  BuildResidualLayersWithInputMask(builder, true);
  const GraphProto original = builder.BuildGraph();

  OptimizeLayers(builder);
  ExpectOriginalOperators(original, builder.BuildGraph());
  ExpectCoherentLayerMetadata(builder);
}

TEST(RepeatedLayerPattern, ResidualLayersDoNotReorderOpaqueInterleavedCalls) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(),
                                      {{"", 28}, {"local.test", 1}, {"other", 1}});
  const auto shape = LayerShape({2, 4});
  auto &attention = builder.MakeLocalFunction("LinearAttention", "local.test");
  attention.MakeInput("x", core::symbolic::TensorType::kFloat, shape);
  attention.MakeNode("Relu", {"x"}, {"y"});
  attention.MakeOutput("y");
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, shape);
  std::string input = "x";
  for (int layer = 0; layer < 3; ++layer) {
    const std::string prefix = "layer" + std::to_string(layer);
    for (int weight = 0; weight < 3; ++weight)
      AddLayerWeight(builder, prefix + "_w" + std::to_string(weight), 4, 4,
                     static_cast<float>(layer * 3 + weight + 1) / 32);
    builder.MakeNode("MatMul", {input, prefix + "_w0"}, {prefix + "_q"}, "", prefix + "_q_node");
    builder.MakeNode("Opaque", {input}, {prefix + "_side"}, "other", prefix + "_side_node");
    builder.MakeOutput(prefix + "_side", core::symbolic::TensorType::kFloat, shape);
    builder.MakeNode("LinearAttention", {prefix + "_q"}, {prefix + "_attention"}, "local.test",
                     prefix + "_attention_node");
    builder.MakeNode("MatMul", {prefix + "_attention", prefix + "_w1"}, {prefix + "_projection"},
                     "", prefix + "_projection_node");
    builder.MakeNode("Add", {input, prefix + "_projection"}, {prefix + "_residual"}, "",
                     prefix + "_residual_node");
    builder.MakeNode("MatMul", {prefix + "_residual", prefix + "_w2"}, {prefix + "_mlp"}, "",
                     prefix + "_mlp_node");
    builder.MakeNode("Add", {prefix + "_residual", prefix + "_mlp"}, {prefix}, "",
                     prefix + "_output_node");
    input = prefix;
  }
  builder.MakeOutput(input);
  const GraphProto original = builder.BuildGraph();
  OptimizeLayers(builder);
  ExpectOriginalOperators(original, builder.BuildGraph());
  ExpectCoherentLayerMetadata(builder);
}

TEST(RepeatedLayerPattern, WeightPreparationChainsJoinBodiesWhateverTheirPosition) {
  constexpr int kLayers = 4;
  std::vector<std::multiset<std::string>> bodies;
  for (bool hoisted : {true, false}) {
    SCOPED_TRACE(hoisted);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    auto prepare = [&](int layer) {
      const std::string prefix = "layer" + std::to_string(layer);
      AddLayerWeight(builder, prefix + "_q", 2, 4, static_cast<float>(layer + 1) / 8);
      AddLayerWeight(builder, prefix + "_k", 2, 4, static_cast<float>(layer + 2) / 8);
      AddLayerWeight(builder, prefix + "_o", 4, 4, static_cast<float>(layer + 3) / 8);
      builder.MakeNode("Concat", {prefix + "_q", prefix + "_k"}, {prefix + "_qk"}, "",
                       prefix + "_concat", LayerIntAttribute("axis", 0));
      builder.MakeNode("Transpose", {prefix + "_qk"}, {prefix + "_qk_t"}, "",
                       prefix + "_transpose");
      builder.MakeNode("Cast", {prefix + "_qk_t"}, {prefix + "_qk_w"}, "", prefix + "_cast",
                       LayerIntAttribute("to", TensorProto::FLOAT));
      builder.MakeNode("Transpose", {prefix + "_o"}, {prefix + "_o_w"}, "",
                       prefix + "_transpose_o");
    };
    if (hoisted)
      for (int layer = 0; layer < kLayers; ++layer)
        prepare(layer);
    std::string input = "x";
    for (int layer = 0; layer < kLayers; ++layer) {
      const std::string prefix = "layer" + std::to_string(layer);
      if (!hoisted)
        prepare(layer);
      builder.MakeNode("MatMul", {input, prefix + "_qk_w"}, {prefix + "_mm"}, "", prefix + "_mm");
      builder.MakeNode("Relu", {prefix + "_mm"}, {prefix + "_relu"}, "", prefix + "_relu");
      builder.MakeNode("MatMul", {prefix + "_relu", prefix + "_o_w"}, {prefix + "_out"}, "",
                       prefix + "_mm_o");
      builder.MakeNode("Add", {prefix + "_out", input}, {prefix + "_residual"}, "",
                       prefix + "_add");
      input = prefix + "_residual";
    }
    builder.MakeOutput(input);
    std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
    patterns.push_back(onnx_patterns::CreatePattern("RepeatedLayer"));
    core::builder::GraphGraph optimizer(builder, std::move(patterns));
    optimizer.Canonicalize();
    const ModelProto original = builder.ToModel();
    core::builder::ConstantFoldingOptions folding;
    folding.enabled = false;
    const auto plan = optimizer.Optimize(-1, nullptr, folding);
    ASSERT_FALSE(plan.rewrites().empty());
    CacheLayerBodies(builder);
    const std::size_t calls = ExpectLayerContracts(builder.BuildGraph());
    ASSERT_EQ(builder.LocalFunctions().size(), 1u);
    std::multiset<std::string> body;
    for (const auto &node : builder.LocalFunctions()[0]->Nodes())
      body.insert(node.op_type().value());
    const std::multiset<std::string> layer{"Concat", "Transpose", "Cast",   "Transpose",
                                           "MatMul", "Relu",      "MatMul", "Add"};
    ASSERT_FALSE(body.empty());
    for (const auto &op : body)
      EXPECT_EQ(body.count(op) * layer.size(), layer.count(op) * body.size()) << op;
    EXPECT_EQ(calls * body.size(), layer.size() * kLayers);
    for (const auto &node : builder.Nodes())
      EXPECT_TRUE(IsLayer(node)) << node.name();
    bodies.push_back(body);
    const ModelProto extracted = builder.ToModel();
    EXPECT_NO_THROW(VerifyModel(extracted));
    EXPECT_NO_THROW(checker::check_model(extracted));
    auto restored = builder.UndoRewritings(plan);
    EXPECT_TRUE(restored.ToModel().Equals(original));
  }
  ASSERT_EQ(bodies.size(), 2u);
  EXPECT_EQ(bodies[0], bodies[1]);
}

TEST(RepeatedLayerPattern, NamesInputsFromStrictMajorityPrefixesWithoutCollisions) {
  for (bool majority : {true, false}) {
    SCOPED_TRACE(majority);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
    const std::vector<std::string> inputs = majority
                                                ? std::vector<std::string>{"A1", "A2", "B0"}
                                                : std::vector<std::string>{"A1", "A2", "B0", "B1"};
    for (std::size_t index = 0; index < inputs.size(); ++index) {
      const std::string suffix = std::to_string(index);
      const std::string bias =
          index < 2 ? "A" + std::to_string(index + 3) : "B" + std::to_string(index + 3);
      builder.MakeInput(inputs[index], core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
      builder.MakeInput(bias, core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
      AddLayerWeight(builder, "W" + suffix, 4, 4, static_cast<float>(index + 1));
      builder.MakeNode("MatMul", {inputs[index], "W" + suffix}, {"m" + suffix}, "",
                       "matmul" + suffix);
      builder.MakeNode("Add", {"m" + suffix, bias}, {"y" + suffix}, "", "add" + suffix);
      builder.MakeOutput("y" + suffix);
    }
    const GraphProto before = builder.BuildGraph();
    ASSERT_FALSE(OptimizeLayers(builder).rewrites().empty());
    EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), inputs.size());
    ExpectCoherentLayerMetadata(builder);
    const ModelProto extracted = builder.ToModel();
    ASSERT_EQ(extracted.functions().size(), 1u);
    const auto &function = extracted.functions(0);
    ASSERT_EQ(function.input().size(), 3u);
    EXPECT_EQ(function.input(0), majority ? "A" : "input_0");
    EXPECT_EQ(function.input(1), "W");
    EXPECT_EQ(function.input(2), majority ? "A_2" : "input_2");
    ExpectOriginalOperators(before, builder.BuildGraph());
    EXPECT_NO_THROW(VerifyModel(extracted));
    EXPECT_NO_THROW(checker::check_model(extracted));
  }
}

TEST(RepeatedLayerPattern, InputPrefixesKeepCompleteUtf8CodePoints) {
  // Explicit UTF-8 bytes avoid dependence on the compiler's execution character set.
  const std::vector<std::pair<std::vector<std::string>, std::string>> cases = {
      {{"\xC3\xA9x", "\xC3\xAAy", "X"}, "input_0"},
      {{"weight.\xC3\xA9x", "weight.\xC3\xAAy", "X"}, "weight."},
      {{"\xC3\xA9x", "\xC3\xA9y", "X"}, "\xC3\xA9"},
      {{"\xE2\x82\xACx", "\xE2\x82\xADy", "X"}, "input_0"},
      {{"\xF0\x9F\x98\x80x", "\xF0\x9F\x98\x81y", "X"}, "input_0"},
      {{"\xC3\xA9", "\xC3\xA9x", "X"}, "\xC3\xA9_0"}};
  for (const auto &[inputs, expected] : cases) {
    SCOPED_TRACE(inputs.front());
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
    for (std::size_t index = 0; index < inputs.size(); ++index) {
      const std::string suffix = std::to_string(index);
      builder.MakeInput(inputs[index], core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
      AddLayerWeight(builder, "W" + suffix, 4, 4, static_cast<float>(index + 1));
      AddMatMulLayer(builder, inputs[index], "W" + suffix, "y" + suffix);
      builder.MakeOutput("y" + suffix);
    }
    const GraphProto before = builder.BuildGraph();
    ASSERT_FALSE(OptimizeLayers(builder).rewrites().empty());
    const ModelProto extracted = builder.ToModel();
    ASSERT_EQ(extracted.functions().size(), 1u);
    ASSERT_EQ(extracted.functions(0).input().size(), 2u);
    EXPECT_EQ(extracted.functions(0).input(0), expected);
    EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), inputs.size());
    ExpectOriginalOperators(before, builder.BuildGraph());
    EXPECT_NO_THROW(VerifyModel(extracted));
    EXPECT_NO_THROW(checker::check_model(extracted));
  }
}

TEST(RepeatedLayerPattern, DoesNotHoistConversionsOfGraphInputs) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  builder.MakeInput("bias", core::symbolic::TensorType::kInt64, LayerShape({}));
  std::string input = "x";
  for (int index = 0; index < 3; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddLayerWeight(builder, prefix + "_weight", 4, 4, static_cast<float>(index + 1));
    builder.MakeNode("MatMul", {input, prefix + "_weight"}, {prefix + "_mm"}, "", prefix + "_mm");
    if (index == 0)
      builder.MakeNode("Cast", {"bias"}, {"converted_bias"}, "", "prepare_bias",
                       LayerIntAttribute("to", TensorProto::FLOAT));
    builder.MakeNode("Add", {prefix + "_mm", "converted_bias"}, {prefix}, "", prefix + "_add");
    input = prefix;
  }
  builder.MakeOutput(input);
  const GraphProto before = builder.BuildGraph();
  OptimizeLayers(builder);
  ExpectOriginalOperators(before, builder.BuildGraph());
  ExpectCoherentLayerMetadata(builder);
}

TEST(RepeatedLayerPattern, KeepsUninferredCustomOutputAnnotationsInFunctionIdentity) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(),
                                      {{"", 28}, {"test.custom", 1}, {"ai.rt", 1}});
  std::vector<std::string> layer_names;
  for (int variant = 0; variant < 2; ++variant) {
    auto &source = builder.MakeLocalFunction("Source" + std::to_string(variant), "test.source");
    source.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    const auto output_shape = LayerShape({2, variant == 0 ? 4 : 8});
    for (int index = 0; index < 2; ++index) {
      const std::string prefix = "h" + std::to_string(index);
      source.MakeInput(prefix + "_w", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
      source.MakeNode("MatMul", {"x", prefix + "_w"}, {prefix + "_mm"}, "", prefix + "_matmul");
      source.MakeNode("Opaque", {prefix + "_mm"}, {prefix}, "test.custom", prefix + "_opaque");
      source.MakeOutput(prefix, core::symbolic::TensorType::kFloat, output_shape);
    }
    ASSERT_FALSE(OptimizeLayers(source).rewrites().empty());
    ASSERT_EQ(source.Nodes().size(), 2u);
    layer_names.push_back(source.Nodes()[0].op_type().value());
    EXPECT_EQ(source.GetShape("h0").Shape(), output_shape);
    EXPECT_EQ(source.GetShape("h1").Shape(), output_shape);
  }
  EXPECT_NE(layer_names[0], layer_names[1]);
  EXPECT_NO_THROW(VerifyModel(builder.ToModel()));
}

TEST(RepeatedLayerPattern, ReusesOnlyMatchingBodiesInterfacesAndSourceOpsets) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"ai.rt", 1}});
  std::vector<std::string> layer_names;
  for (int variant = 0; variant < 5; ++variant) {
    auto &source = builder.MakeLocalFunction("Source" + std::to_string(variant), "source.local");
    const int64_t width = variant == 3 ? 8 : 4;
    source.SetOpsetVersion("", variant == 4 ? 23 : 28);
    source.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, width}));
    source.MakeInput("w", core::symbolic::TensorType::kFloat, LayerShape({width, width}));
    utils::RepeatedProtoField<AttributeProto> attributes;
    auto &alpha = attributes.add();
    alpha.set_name("alpha");
    alpha.set_type(AttributeProto::FLOAT);
    alpha.set_f(variant == 1 ? 0.2f : 0.1f);
    std::string input = "x";
    for (int layer = 0; layer < 3; ++layer) {
      const std::string prefix = "v" + std::to_string(variant) + "_h" + std::to_string(layer);
      source.MakeNode("MatMul", {input, "w"}, {prefix + "_mm"});
      source.MakeNode("LeakyRelu", {prefix + "_mm"}, {prefix}, "", "", attributes);
      input = prefix;
    }
    source.MakeOutput(input);
    EXPECT_FALSE(OptimizeLayers(source).rewrites().empty());
    ASSERT_EQ(source.Nodes().size(), 3u);
    layer_names.push_back(source.Nodes()[0].op_type().value());
    for (const auto &node : source.Nodes()) {
      EXPECT_EQ(node.op_type(), layer_names.back());
      ASSERT_TRUE(source.HasShape(node.output(0).value()));
      EXPECT_EQ(source.GetShape(node.output(0).value()).Shape(), LayerShape({2, width}));
    }
  }
  EXPECT_EQ(layer_names[0], layer_names[2]);
  EXPECT_NE(layer_names[0], layer_names[1]);
  EXPECT_NE(layer_names[0], layer_names[3]);
  EXPECT_NE(layer_names[0], layer_names[4]);
  EXPECT_EQ(builder.LocalFunctions().size(), 9u);
  EXPECT_NO_THROW(VerifyModel(builder.ToModel()));
}

TEST(RepeatedLayerPattern, ReusesBodiesWithSourceOpsetsNarrowerThanModel) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(),
                                      {{"", 28}, {"ai.rt", 1}, {"unused.domain", 7}});
  std::vector<std::string> layer_names;
  for (int variant = 0; variant < 2; ++variant) {
    auto &source = builder.MakeLocalFunction("Source" + std::to_string(variant), "source.local",
                                             {{"", 28}, {"ai.rt", 1}});
    source.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    for (int index = 0; index < 3; ++index) {
      const std::string suffix = std::to_string(index);
      source.MakeInput("w" + suffix, core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
      AddMatMulLayer(source, index == 0 ? "x" : "h" + std::to_string(index - 1), "w" + suffix,
                     "h" + suffix);
    }
    source.MakeOutput("h2");
    EXPECT_FALSE(OptimizeLayers(source).rewrites().empty());
    ASSERT_EQ(source.Nodes().size(), 3u);
    layer_names.push_back(source.Nodes()[0].op_type().value());
    for (const auto &node : source.Nodes())
      EXPECT_EQ(node.op_type(), layer_names.back());
  }
  EXPECT_EQ(layer_names[0], layer_names[1]);
  EXPECT_EQ(builder.LocalFunctions().size(), 3u);
}

TEST(RepeatedLayerPattern, DoesNotReuseSpecialLayerOverloadAsDefault) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"ai.rt", 1}});
  auto &source = builder.MakeLocalFunction("Source", "source.local");
  source.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  for (int index = 0; index < 3; ++index) {
    const std::string suffix = std::to_string(index);
    source.MakeInput("w" + suffix, core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
    AddMatMulLayer(source, index == 0 ? "x" : "h" + std::to_string(index - 1), "w" + suffix,
                   "h" + suffix);
  }
  source.MakeOutput("h2");

  FunctionProto special;
  special.set_name("Layer_MatMul_0");
  special.set_domain("ai.rt");
  special.set_overload("special");
  special.add_input("x");
  special.add_input("w");
  special.add_output("y");
  special.add_opset("", 28);
  special.add_node(MakeNode("MatMul", {"x", "w"}, {"mm"}));
  special.add_node(MakeNode("Relu", {"mm"}, {"y"}));
  FunctionProto ordinary = special;
  ordinary.clear_overload();
  ordinary.mutable_node(1)->set_op_type("Sigmoid");

  ModelProto model = builder.ToModel();
  *model.add_functions() = special;
  *model.add_functions() = ordinary;
  core::builder::GraphBuilder imported(model, LayerSchemaLookup());
  auto &imported_source = imported.LocalFunction("Source");
  ASSERT_FALSE(OptimizeLayers(imported_source).rewrites().empty());
  ASSERT_EQ(imported_source.Nodes().size(), 3u);
  EXPECT_EQ(imported_source.Nodes()[0].op_type(), "Layer_MatMul_1");
  EXPECT_TRUE(imported_source.Nodes()[0].overload().empty());
}

TEST(RepeatedLayerPattern, LocalFunctionExtractionUsesSourceOpsetsAndPreservesNodeMetadata) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  auto &source = builder.MakeLocalFunction("Source", "source.local");
  source.SetOpsetVersion("", 23);
  source.SetOpsetVersion("ai.rt", 1);
  source.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  for (int index = 0; index < 3; ++index) {
    const std::string suffix = std::to_string(index);
    source.MakeInput("w" + suffix, core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
    AddMatMulLayer(source, index == 0 ? "x" : "h" + std::to_string(index - 1), "w" + suffix,
                   "h" + suffix);
  }
  source.MakeOutput("h2");
  builder.SetOpsetVersion("source.local", 1);
  builder.SetOpsetVersion("ai.rt", 1);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  for (int index = 0; index < 3; ++index)
    builder.MakeInput("w" + std::to_string(index), core::symbolic::TensorType::kFloat,
                      LayerShape({4, 4}));
  builder.MakeNode("Source", {"x", "w0", "w1", "w2"}, {"y"}, "source.local");
  builder.MakeOutput("y");

  ModelProto model = builder.ToModel();
  ASSERT_EQ(model.functions().size(), 1u);
  auto *source_matmul = model.mutable_functions(0)->mutable_node(0);
  source_matmul->set_doc_string("source node documentation");
  auto *metadata = source_matmul->add_metadata_props();
  metadata->set_key("source");
  metadata->set_value("preserved");
  auto *device = source_matmul->add_device_configurations();
  device->set_configuration_id("sharded");
  device->set_pipeline_stage(2);

  core::builder::GraphBuilder imported(model, LayerSchemaLookup());
  auto &imported_source = imported.LocalFunction("Source");
  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  patterns.push_back(onnx_patterns::CreatePattern("RepeatedLayer"));
  core::builder::GraphGraph optimizer(imported_source, std::move(patterns));
  ASSERT_FALSE(imported_source.Nodes().empty());
  const auto match = optimizer.Patterns().front()->Match(optimizer, imported_source.Nodes()[0]);
  ASSERT_NE(match.pattern, nullptr) << match.ToString();
  ASSERT_FALSE(optimizer.Optimize(1).rewrites().empty());
  const ModelProto extracted = imported.ToModel();
  EXPECT_NO_THROW(VerifyModel(extracted));
  EXPECT_NO_THROW({
    core::builder::GraphBuilder reimported(extracted, LayerSchemaLookup());
    EXPECT_TRUE(reimported.GetShape("y").Shape() == LayerShape({2, 4}));
  });
  const auto source_function =
      std::find_if(extracted.functions().begin(), extracted.functions().end(),
                   [](const FunctionProto &function) { return function.name() == "Source"; });
  ASSERT_NE(source_function, extracted.functions().end());
  EXPECT_EQ(extracted.functions().size(), 3u);
  EXPECT_TRUE(std::any_of(
      source_function->opset_import().begin(), source_function->opset_import().end(),
      [](const auto &opset) { return opset.domain().empty() && opset.version() == 23; }));
  EXPECT_TRUE(std::any_of(
      source_function->opset_import().begin(), source_function->opset_import().end(),
      [](const auto &opset) { return opset.domain() == "ai.rt" && opset.version() == 1; }));
  EXPECT_FALSE(std::any_of(source_function->opset_import().begin(),
                           source_function->opset_import().end(),
                           [](const auto &opset) { return opset.domain() == "ai.onnx"; }));
  const auto layer_function = std::find_if(
      extracted.functions().begin(), extracted.functions().end(),
      [](const FunctionProto &function) { return function.name() == "Layer_MatMul_0"; });
  ASSERT_NE(layer_function, extracted.functions().end());
  EXPECT_TRUE(std::any_of(
      layer_function->opset_import().begin(), layer_function->opset_import().end(),
      [](const auto &opset) { return opset.domain().empty() && opset.version() == 23; }));
  EXPECT_TRUE(std::any_of(
      layer_function->opset_import().begin(), layer_function->opset_import().end(),
      [](const auto &opset) { return opset.domain() == "ai.rt" && opset.version() == 1; }));
  for (const auto &source_opset : source_function->opset_import()) {
    EXPECT_TRUE(std::any_of(layer_function->opset_import().begin(),
                            layer_function->opset_import().end(), [&](const auto &layer_opset) {
                              return layer_opset.domain() == source_opset.domain() &&
                                     layer_opset.version() == source_opset.version();
                            }));
  }
  ASSERT_FALSE(layer_function->node().empty());
  EXPECT_EQ(layer_function->node(0).doc_string(), "source node documentation");
  EXPECT_TRUE(std::any_of(layer_function->node(0).metadata_props().begin(),
                          layer_function->node(0).metadata_props().end(), [](const auto &entry) {
                            return entry.key() == "source" && entry.value() == "preserved";
                          }));
  ASSERT_EQ(layer_function->node(0).device_configurations().size(), 1u);
  EXPECT_EQ(layer_function->node(0).device_configurations(0).configuration_id(), "sharded");
  EXPECT_EQ(layer_function->node(0).device_configurations(0).pipeline_stage(), 2);

  core::builder::GraphGraph root_optimizer(
      imported, std::vector<std::shared_ptr<core::builder::PatternOptimization>>{});
  root_optimizer.Canonicalize();
  ModelProto before_root_optimization = imported.ToModel();
  core::builder::ConstantFoldingOptions folding;
  folding.enabled = false;
  const auto root_plan = root_optimizer.Optimize(1, nullptr, folding);
  auto restored = imported.UndoRewritings(root_plan);
  ModelProto restored_model = restored.ToModel();
  const auto order_opsets = [](auto &proto) {
    std::map<std::string, int64_t> imports;
    for (const auto &opset : proto.opset_import())
      imports.emplace(opset.domain().value(), opset.version());
    proto.clear_opset_import();
    for (const auto &[domain, version] : imports)
      proto.add_opset(domain, version);
  };
  for (ModelProto *snapshot : {&before_root_optimization, &restored_model}) {
    order_opsets(*snapshot);
    for (auto &function : snapshot->ref_functions())
      order_opsets(function);
  }
  std::string difference;
  EXPECT_TRUE(restored_model.Equals(before_root_optimization, &difference)) << difference;
  EXPECT_NO_THROW(VerifyModel(restored_model));
  EXPECT_TRUE(restored.GetShape("y").Shape() == LayerShape({2, 4}));
}

TEST(RepeatedLayerPattern, PreservesMapBoundaryDescriptorsWithTensorPlaceholders) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"local", 1}});
  ValueInfoProto map;
  map.set_name("map");
  auto *map_type = map.mutable_type()->mutable_map_type();
  map_type->set_key_type(TensorProto::INT64);
  map_type->mutable_value_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  map_type->mutable_value_type()->mutable_tensor_type()->mutable_shape();
  builder.MakeInput(map);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  auto &function = builder.MakeLocalFunction("WithMap", "local");
  function.MakeInput(map);
  function.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  function.MakeInput("w", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
  function.MakeNode("MatMul", {"x", "w"}, {"mm"});
  function.MakeOutput("mm");
  function.MakeOutput(map);
  for (int i = 0; i < 2; ++i) {
    const std::string prefix = "h" + std::to_string(i);
    AddLayerWeight(builder, prefix + "_w", 4, 4, static_cast<float>(i + 1));
    builder.MakeNode("WithMap", {"map", "x", prefix + "_w"}, {prefix + "_mm", prefix + "_map"},
                     "local", prefix + "_call");
    builder.MakeNode("Relu", {prefix + "_mm"}, {prefix}, "", prefix + "_relu");
    builder.MakeOutput(prefix);
    ValueInfoProto output = map;
    output.set_name(prefix + "_map");
    builder.MakeOutput(output);
  }
  OptimizeLayers(builder);
  const auto graph = builder.BuildGraph();
  ASSERT_GE(ExpectLayerContracts(graph), 2u);
  size_t maps = 0;
  for (const auto &node : graph.node()) {
    if (!IsLayer(node))
      continue;
    const auto *body = LayerBody(node);
    for (std::size_t i = 0; i < body->input().size(); ++i)
      if (node.input(i) == "map") {
        EXPECT_TRUE(body->input(i).type().has_map_type());
        ++maps;
      }
    for (const auto &output : body->output())
      if (output.name().value().ends_with("_map")) {
        EXPECT_TRUE(output.type().has_map_type());
        ++maps;
      }
  }
  EXPECT_EQ(maps, 4u);
}

TEST(RepeatedLayerPattern, KeepsUnsupportedOptionalBoundariesOutsideLayers) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  for (int i = 0; i < 2; ++i) {
    const std::string prefix = "h" + std::to_string(i);
    AddLayerWeight(builder, prefix + "_w", 4, 4, static_cast<float>(i + 1));
    AddMatMulLayer(builder, "x", prefix + "_w", prefix);
    builder.MakeNode("Optional", {prefix}, {prefix + "_optional"}, "", prefix + "_optional");
    ValueInfoProto output;
    output.set_name(prefix + "_optional");
    auto *tensor =
        output.mutable_type()->mutable_optional_type()->mutable_elem_type()->mutable_tensor_type();
    tensor->set_elem_type(TensorProto::FLOAT);
    tensor->mutable_shape()->add_dim()->set_dim_value(2);
    tensor->mutable_shape()->add_dim()->set_dim_value(4);
    builder.MakeOutput(output);
  }
  OptimizeLayers(builder);
  const auto graph = builder.BuildGraph();
  EXPECT_GE(ExpectLayerContracts(graph), 2u);
  size_t optional = 0;
  for (const auto &node : graph.node()) {
    optional += node.op_type() == "Optional" ? 1 : 0;
    if (!IsLayer(node))
      continue;
    const auto *body = LayerBody(node);
    for (const auto &formal : body->input())
      EXPECT_FALSE(formal.type().has_optional_type());
    for (const auto &formal : body->output())
      EXPECT_FALSE(formal.type().has_optional_type());
  }
  EXPECT_EQ(optional, 2u);
  for (const auto &output : graph.output())
    EXPECT_TRUE(output.type().has_optional_type());
}

TEST(RepeatedLayerPattern, ParallelOccurrencesDoNotLeaveSingletonRemainders) {
  for (int count : {33, 65, 100}) {
    SCOPED_TRACE(count);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({1, 4}));
    AddLayerWeight(builder, "shared_weight", 4, 4);
    std::string input = "x";
    for (int index = 0; index < count; ++index) {
      const std::string prefix = "h" + std::to_string(index);
      AddMatMulLayer(builder, input, "shared_weight", prefix);
      input = prefix;
    }
    builder.MakeOutput(input);
    const GraphProto before = builder.BuildGraph();
    const auto shape = builder.GetShape(input);

    EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
    ASSERT_TRUE(builder.Shapes().Has(input));
    EXPECT_EQ(builder.GetShape(input), shape);
    const GraphProto after = builder.BuildGraph();
    const std::size_t layers = ExpectLayerContracts(after);
    EXPECT_GE(layers, 2u);
    EXPECT_LE(layers, static_cast<std::size_t>(count));
    ExpectOriginalOperators(before, after);
    EXPECT_EQ(builder.Nodes().size(), layers);
    std::size_t wrapped_nodes = 0;
    for (const auto &node : after.node()) {
      ASSERT_TRUE(IsLayer(node));
      const GraphProto *body = LayerBody(node);
      ASSERT_NE(body, nullptr);
      wrapped_nodes +=
          std::count_if(body->node().begin(), body->node().end(),
                        [](const auto &inner) { return inner.op_type() != "Constant"; });
    }
    EXPECT_EQ(wrapped_nodes, static_cast<std::size_t>(count * 2));
    EXPECT_TRUE(builder.Initializers().empty());
    ExpectCoherentLayerMetadata(builder);
    EXPECT_LE(builder.ToModel().functions().size(), 3u);
    EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
    EXPECT_TRUE(after.Equals(builder.BuildGraph()));
  }
}

TEST(ComputeContext, IncludesLocalFunctionActivationsInExportedAndFullProfiles) {
  constexpr int64_t width = 16;
  constexpr int64_t expanded_width = 1024;
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"ai.rt", 1}});
  auto &function = builder.MakeLocalFunction("Projection", "ai.rt", builder.OpsetVersions());
  function.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({1, width}));
  function.MakeInput("w1", core::symbolic::TensorType::kFloat, LayerShape({width, expanded_width}));
  function.MakeInput("w2", core::symbolic::TensorType::kFloat, LayerShape({expanded_width, width}));
  function.MakeNode("MatMul", {"x", "w1"}, {"hidden"});
  function.MakeNode("MatMul", {"hidden", "w2"}, {"function_result"});
  function.MakeOutput("function_result");
  builder.MakeInput("caller_x", core::symbolic::TensorType::kFloat, LayerShape({1, width}));
  builder.MakeInput("caller_w1", core::symbolic::TensorType::kFloat,
                    LayerShape({width, expanded_width}));
  builder.MakeInput("caller_w2", core::symbolic::TensorType::kFloat,
                    LayerShape({expanded_width, width}));
  builder.MakeNode("Projection", {"caller_x", "caller_w1", "caller_w2"}, {"result"}, "ai.rt");
  builder.MakeOutput("result");
  EXPECT_TRUE(builder.Compute().Memory().empty());
  const ModelProto model = builder.ToModel();

  const auto internal_bytes = [](const core::compute::ComputeContext &context) {
    return std::get<int64_t>(std::get<core::expressions::DimType>(
        context.NodeMemory(0).at(core::compute::kNodeMemoryAlreadyAllocatedBytesKey)));
  };
  EXPECT_TRUE(builder.Compute().Memory().empty());

  core::compute::ComputeContext context;
  context.ComputeShapes(model);
  const auto tags = context.ComputeValueAndNodeTags(model.graph());
  context.ComputeInPlaceReuseGraph(model.graph(), context.Shapes(), false, tags.first);
  EXPECT_EQ(internal_bytes(context), 135232);
}

TEST(ComputeContext, KeepsFunctionActivationsLiveThroughNestedBranches) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"ai.rt", 1}});
  auto &function = builder.MakeLocalFunction("BranchFunction", "ai.rt", builder.OpsetVersions());
  function.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({1024}));
  function.MakeInput("condition", core::symbolic::TensorType::kBool, LayerShape({}));
  function.MakeNode("Neg", {"x"}, {"a"});
  function.MakeNode("Abs", {"x"}, {"b"});
  utils::RepeatedProtoField<AttributeProto> branches;
  for (const std::string name : {"then_branch", "else_branch"}) {
    auto &attribute = branches.add();
    attribute.set_name(name);
    attribute.set_type(AttributeProto::GRAPH);
    auto *graph = attribute.mutable_g();
    auto *add = graph->add_node();
    add->set_op_type("Add");
    add->add_input("a");
    add->add_input("b");
    add->add_output(name + "_result");
    auto *output = graph->add_output();
    output->set_name(name + "_result");
    auto *type = output->mutable_type()->mutable_tensor_type();
    type->set_elem_type(TensorProto::FLOAT);
    type->mutable_shape()->add_dim()->set_dim_value(1024);
  }
  function.MakeNode("If", {"condition"}, {"function_result"}, "", "", branches);
  function.MakeOutput("function_result");
  builder.MakeInput("caller_x", core::symbolic::TensorType::kFloat, LayerShape({1024}));
  builder.MakeInput("caller_condition", core::symbolic::TensorType::kBool, LayerShape({}));
  builder.MakeNode("BranchFunction", {"caller_x", "caller_condition"}, {"result"}, "ai.rt");
  builder.MakeOutput("result");
  EXPECT_TRUE(builder.Compute().Memory().empty());
  const ModelProto model = builder.ToModel();

  const auto internal_bytes = [](const core::compute::ComputeContext &context) {
    return std::get<int64_t>(
        std::get<core::compute::TaggedMemory>(
            context.NodeMemory(0).at(core::compute::kNodeMemoryIntermediatesKey))
            .at(""));
  };
  EXPECT_TRUE(builder.Compute().Memory().empty());

  core::compute::ComputeContext context;
  context.ComputeShapes(model);
  const auto tags = context.ComputeValueAndNodeTags(model.graph());
  context.ComputeInPlaceReuseGraph(model.graph(), context.Shapes(), false, tags.first);
  EXPECT_EQ(internal_bytes(context), 8192);
}

TEST(RepeatedLayerPattern, IndexesIncompatibleAnchorShapesWithinDefaultBudget) {
  for (const std::size_t budget : {4096u, 32768u}) {
    SCOPED_TRACE(budget);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
    constexpr int count = 128;
    for (int index = 1; index <= count; ++index) {
      const int width = index == count ? count - 1 : index;
      const std::string suffix = std::to_string(index);
      const std::string input = "x" + suffix;
      const std::string weight = "w" + suffix;
      const std::string output = "h" + suffix;
      builder.MakeInput(input, core::symbolic::TensorType::kFloat, LayerShape({1, width}));
      AddLayerWeight(builder, weight, width, 0);
      builder.MakeNode("MatMul", {input, weight}, {output + "_mm"}, "", output + "_matmul");
      builder.MakeNode("Relu", {output + "_mm"}, {output}, "", output + "_relu");
      builder.MakeOutput(output);
    }
    std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
    patterns.push_back(std::make_unique<onnx_patterns::RepeatedLayerPattern>(0, budget));
    core::builder::GraphGraph graph(builder, std::move(patterns));
    const auto rewrites = graph.Optimize();
    CacheLayerBodies(builder);
    EXPECT_FALSE(rewrites.rewrites().empty());
    EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 2u);
  }
}

TEST(RepeatedLayerPattern, SplitsRepeatedFrontierVariantsAfterSharedPrefix) {
  for (const bool singleton_first : {false, true}) {
    SCOPED_TRACE(singleton_first);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    for (int index = singleton_first ? -1 : 0; index < 6; ++index) {
      const std::string prefix = "h" + std::to_string(index);
      AddLayerWeight(builder, prefix + "_w", 4, 4, static_cast<float>(index + 1));
      AddMatMulLayer(builder, "x", prefix + "_w", prefix);
      builder.MakeNode(index < 0        ? "Sigmoid"
                       : index % 2 == 0 ? "Neg"
                                        : "Abs",
                       {prefix}, {prefix + "_variant"});
      builder.MakeNode("Tanh", {prefix + "_variant"}, {prefix + "_out"});
      builder.MakeOutput(prefix + "_out");
    }
    const ModelProto original = builder.ToModel();
    const auto rewrites = OptimizeLayers(builder);
    ASSERT_FALSE(rewrites.rewrites().empty());
    ASSERT_EQ(ExpectLayerContracts(builder.BuildGraph()), 6u);
    ASSERT_EQ(builder.LocalFunctions().size(), 2u);
    std::map<std::string, int> variants;
    for (const auto &node : builder.Nodes()) {
      if (!IsLayer(node))
        continue;
      const GraphProto *body = LayerBody(node);
      ASSERT_NE(body, nullptr);
      ASSERT_EQ(body->node().size(), 4u);
      EXPECT_EQ(body->node(0).op_type(), "MatMul");
      EXPECT_EQ(body->node(1).op_type(), "Relu");
      ++variants[body->node(2).op_type().value()];
      EXPECT_EQ(body->node(3).op_type(), "Tanh");
    }
    EXPECT_EQ(variants["Neg"], 3);
    EXPECT_EQ(variants["Abs"], 3);
    ExpectCoherentLayerMetadata(builder);
    EXPECT_NO_THROW(VerifyModel(builder.ToModel()));
    EXPECT_TRUE(builder.UndoRewritings(rewrites).ToModel().Equals(original));
    EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  }
}

TEST(RepeatedLayerPattern, PreservesResidualFanoutSharedWeightsAndIntermediateGraphOutputs) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  AddLayerWeight(builder, "shared", 4, 4);
  std::string input = "x";
  for (int index = 0; index < 3; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddMatMulLayer(builder, input, "shared", prefix);
    builder.MakeNode("Add", {prefix, input}, {prefix + "_residual"}, "", prefix + "_add");
    input = prefix + "_residual";
  }
  builder.MakeNode("Neg", {"h1_mm"}, {"side"}, "", "side_neg");
  builder.MakeOutput("h0_mm");
  builder.MakeOutput("side");
  builder.MakeOutput(input);
  const GraphProto before = builder.BuildGraph();
  ASSERT_TRUE(builder.Shapes().Has("h0_mm"));
  const auto intermediate_shape = builder.GetShape("h0_mm");

  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  ASSERT_TRUE(builder.Shapes().Has("h0_mm"));
  const GraphProto after = builder.BuildGraph();
  EXPECT_GE(ExpectLayerContracts(after), 2u);
  ExpectOriginalOperators(before, after);
  ExpectCoherentLayerMetadata(builder);
  ASSERT_EQ(after.output().size(), before.output().size());
  for (std::size_t index = 0; index < before.output().size(); ++index)
    EXPECT_EQ(after.output()[index].name().value(), before.output()[index].name().value());
  EXPECT_EQ(builder.GetShape("h0_mm"), intermediate_shape);
  EXPECT_TRUE(builder.Initializers().empty());
}

TEST(RepeatedLayerPattern, AttentionLayersKeepOptionalInputsAndAttributes) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("q", core::symbolic::TensorType::kFloat, LayerShape({1, 2, 3, 4}));
  builder.MakeInput("k", core::symbolic::TensorType::kFloat, LayerShape({1, 2, 3, 4}));
  builder.MakeInput("v", core::symbolic::TensorType::kFloat, LayerShape({1, 2, 3, 4}));
  std::string input = "q";
  for (int index = 0; index < 3; ++index) {
    const std::string prefix = "a" + std::to_string(index);
    builder.MakeNode("Attention", {input, "k", "v", ""}, {prefix + "_attention"}, "",
                     prefix + "_attention_node", LayerIntAttribute("is_causal", 1));
    builder.MakeNode("Relu", {prefix + "_attention"}, {prefix}, "", prefix + "_relu");
    input = prefix;
  }
  builder.MakeOutput(input);
  const GraphProto before = builder.BuildGraph();

  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  const GraphProto after = builder.BuildGraph();
  EXPECT_GE(ExpectLayerContracts(after), 2u);
  ExpectOriginalOperators(before, after);
  std::size_t attention_count = 0;
  for (const auto &node : after.node()) {
    const GraphProto *body = LayerBody(node);
    if (!body)
      continue;
    for (const auto &inner : body->node()) {
      if (inner.op_type().value() != "Attention")
        continue;
      ++attention_count;
      ASSERT_EQ(inner.input_size(), 4);
      EXPECT_TRUE(inner.input()[3].value().empty());
      EXPECT_EQ(GetAttributeOr<int64_t>(inner, "is_causal", 0), 1);
    }
  }
  EXPECT_EQ(attention_count, 3u);
}

TEST(RepeatedLayerPattern, ParallelProjectionAnchorsDoNotCreateOverlappingBodies) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, DynamicLayerShape(4));
  AddLayerWeight(builder, "left_weight", 4, 4, 0.5f);
  AddLayerWeight(builder, "right_weight", 4, 4, 1.5f);
  std::string input = "x";
  for (int index = 0; index < 3; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    builder.MakeNode("MatMul", {input, "left_weight"}, {prefix + "_left"}, "", prefix + "_left_mm");
    builder.MakeNode("MatMul", {input, "right_weight"}, {prefix + "_right"}, "",
                     prefix + "_right_mm");
    builder.MakeNode("Add", {prefix + "_left", prefix + "_right"}, {prefix + "_sum"}, "",
                     prefix + "_add");
    builder.MakeNode("Relu", {prefix + "_sum"}, {prefix}, "", prefix + "_relu");
    input = prefix;
  }
  builder.MakeOutput(input);
  const GraphProto before = builder.BuildGraph();

  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  const GraphProto after = builder.BuildGraph();
  EXPECT_GE(ExpectLayerContracts(after), 2u);
  ExpectOriginalOperators(before, after);
  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_TRUE(after.Equals(builder.BuildGraph()));
}

TEST(RepeatedLayerPattern, SameShapedSequentialProjectionRolesFormWholeLayers) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, DynamicLayerShape(4));
  std::string input = "x";
  for (int index = 0; index < 3; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddLayerWeight(builder, prefix + "_w", 4, 4, static_cast<float>(index + 1));
    AddLayerWeight(builder, prefix + "_v", 4, 4, static_cast<float>(index + 4));
    AddMatMulLayer(builder, input, prefix + "_w", prefix + "_activated");
    builder.MakeNode("MatMul", {prefix + "_activated", prefix + "_v"}, {prefix + "_projection"}, "",
                     prefix + "_second_matmul");
    builder.MakeNode("Add", {prefix + "_projection", input}, {prefix}, "", prefix + "_residual");
    input = prefix;
  }
  builder.MakeOutput(input);
  const GraphProto before = builder.BuildGraph();

  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  const GraphProto after = builder.BuildGraph();
  ASSERT_EQ(ExpectLayerContracts(after), 3u);
  ExpectOriginalOperators(before, after);
  for (const auto &node : after.node()) {
    const GraphProto *body = LayerBody(node);
    if (!body)
      continue;
    EXPECT_EQ(node.op_type(), "Layer_MatMul_0");
    EXPECT_EQ(std::count_if(body->node().begin(), body->node().end(),
                            [](const NodeProto &inner) { return inner.op_type() == "MatMul"; }),
              2);
  }
  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_TRUE(after.Equals(builder.BuildGraph()));
}

TEST(RepeatedLayerPattern, AttentionAndOutputProjectionStayInTheSameLayer) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  const auto shape = LayerShape({1, 2, 3, 4});
  for (const char *name : {"q", "k", "v"})
    builder.MakeInput(name, core::symbolic::TensorType::kFloat, shape);
  std::string input = "q";
  for (int index = 0; index < 3; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddLayerWeight(builder, prefix + "_w", 4, 4, static_cast<float>(index + 1));
    builder.MakeNode("Attention", {input, "k", "v"}, {prefix + "_attention"}, "",
                     prefix + "_attention_node");
    builder.MakeNode("MatMul", {prefix + "_attention", prefix + "_w"}, {prefix + "_projection"}, "",
                     prefix + "_projection_node");
    builder.MakeNode("Add", {prefix + "_projection", input}, {prefix}, "", prefix + "_residual");
    input = prefix;
  }
  builder.MakeOutput(input);
  const GraphProto before = builder.BuildGraph();

  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  const GraphProto after = builder.BuildGraph();
  ASSERT_EQ(ExpectLayerContracts(after), 3u);
  ExpectOriginalOperators(before, after);
  for (const auto &node : after.node()) {
    const GraphProto *body = LayerBody(node);
    if (!body)
      continue;
    EXPECT_EQ(node.op_type(), "Layer_Attention_0");
    EXPECT_EQ(std::count_if(body->node().begin(), body->node().end(),
                            [](const NodeProto &inner) { return inner.op_type() == "Attention"; }),
              1);
    EXPECT_EQ(std::count_if(body->node().begin(), body->node().end(),
                            [](const NodeProto &inner) { return inner.op_type() == "MatMul"; }),
              1);
  }
  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_TRUE(after.Equals(builder.BuildGraph()));
}

TEST(RepeatedLayerPattern, LocalCompositeCallsRetainTheirDefinitions) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"local.test", 1}});
  auto &function = builder.MakeLocalFunction("Projection", "local.test");
  function.MakeInput("a", core::symbolic::TensorType::kFloat, DynamicLayerShape(4));
  function.MakeInput("w", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
  function.MakeNode("MatMul", {"a", "w"}, {"m"});
  function.MakeNode("Relu", {"m"}, {"b"});
  function.MakeOutput("b");
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, DynamicLayerShape(4));
  AddLayerWeight(builder, "shared", 4, 4);
  std::string input = "x";
  for (int index = 0; index < 3; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    builder.MakeNode("Projection", {input, "shared"}, {prefix + "_projected"}, "local.test",
                     prefix + "_call");
    builder.MakeNode("Add", {prefix + "_projected", input}, {prefix}, "", prefix + "_add");
    input = prefix;
  }
  builder.MakeOutput(input);
  const GraphProto before = builder.BuildGraph();
  ASSERT_TRUE(builder.Shapes().Has(input));
  const auto shape = builder.GetShape(input);

  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  ASSERT_TRUE(builder.Shapes().Has(input));
  const GraphProto after = builder.BuildGraph();
  EXPECT_GE(ExpectLayerContracts(after), 2u);
  ExpectOriginalOperators(before, after);
  EXPECT_TRUE(builder.HasLocalFunction("Projection"));
  EXPECT_EQ(builder.LocalFunction("Projection").Nodes().size(), 2u);
  EXPECT_EQ(builder.GetShape(input), shape);
  const ModelProto model = builder.ToModel();
  EXPECT_EQ(model.functions().size(), 2u);
  EXPECT_TRUE(builder.HasLocalFunction("Layer_Projection_0"));
}

TEST(RepeatedLayerPattern, RootTraversalSurvivesHelpersAppendedByMultipleFunctions) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"local.test", 1}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  builder.MakeInput("w", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
  constexpr std::size_t count = 8;
  for (std::size_t index = 0; index < count; ++index) {
    const std::string name = "Source" + std::to_string(index);
    auto &source = builder.MakeLocalFunction(name, "local.test");
    source.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    source.MakeInput("w", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
    std::string input = "x";
    for (int layer = 0; layer < 3; ++layer) {
      const std::string output = "h" + std::to_string(layer);
      AddMatMulLayer(source, input, "w", output);
      input = output;
    }
    source.MakeOutput(input);
    const std::string output = "y" + std::to_string(index);
    builder.MakeNode(name, {"x", "w"}, {output}, "local.test");
    builder.MakeOutput(output);
  }
  const auto original = builder.ToModel();
  const auto plan = OptimizeLayers(builder);
  EXPECT_EQ(plan.replaced_function_ids().size(), count);
  EXPECT_GT(builder.LocalFunctions().size(), count);
  EXPECT_LE(builder.LocalFunctions().size(), count + 3);
  for (std::size_t index = 0; index < count; ++index) {
    const auto &source = builder.LocalFunction("Source" + std::to_string(index));
    ASSERT_EQ(source.Nodes().size(), 3u);
    for (const auto &node : source.Nodes())
      EXPECT_EQ(node.domain(), "ai.rt");
  }
  const auto optimized = builder.ToModel();
  EXPECT_NO_THROW(VerifyModel(optimized));
  auto replayed = core::builder::GraphBuilder(original, LayerSchemaLookup()).ApplyRewritings(plan);
  EXPECT_TRUE(replayed.ToModel().Equals(optimized));
  const auto restored = builder.UndoRewritings(plan);
  for (std::size_t index = 0; index < count; ++index)
    EXPECT_EQ(restored.LocalFunction("Source" + std::to_string(index)).Nodes().size(), 6u);
}

TEST(RepeatedLayerPattern, ExtractedFunctionInheritsSourceFunctionOpsets) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"local.test", 1}});
  auto &source = builder.MakeLocalFunction("Source", "local.test");
  source.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  source.MakeInput("w", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
  std::string input = "x";
  for (int index = 0; index < 3; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddMatMulLayer(source, input, "w", prefix);
    input = prefix;
  }
  source.MakeOutput(input);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  builder.MakeInput("w", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
  builder.MakeNode("Source", {"x", "w"}, {"y"}, "local.test");
  builder.MakeOutput("y");

  EXPECT_FALSE(OptimizeLayers(source).rewrites().empty());
  const ModelProto model = builder.ToModel();
  const FunctionProto *source_function = nullptr;
  const FunctionProto *extracted_function = nullptr;
  for (const FunctionProto &function : model.functions()) {
    if (function.name() == "Source")
      source_function = &function;
    if (function.domain() == "ai.rt")
      extracted_function = &function;
  }
  ASSERT_NE(source_function, nullptr);
  ASSERT_NE(extracted_function, nullptr);
  bool source_imports_call_domain = false;
  bool source_calls_extracted_function = false;
  for (const auto &opset : source_function->opset_import())
    source_imports_call_domain |= opset.domain() == "ai.rt" && opset.version() == 1;
  for (const NodeProto &node : source_function->node())
    source_calls_extracted_function |= node.domain() == "ai.rt";
  EXPECT_TRUE(source_imports_call_domain);
  EXPECT_TRUE(source_calls_extracted_function);
  for (const auto &[domain, version] : source.OpsetVersions()) {
    const std::string exported_domain = domain == "ai.onnx" ? "" : domain;
    const auto found =
        std::find_if(extracted_function->opset_import().begin(),
                     extracted_function->opset_import().end(), [&](const auto &opset) {
                       return opset.domain() == exported_domain && opset.version() == version;
                     });
    EXPECT_NE(found, extracted_function->opset_import().end()) << domain;
  }
  EXPECT_NO_THROW(VerifyModel(model));
}

TEST(RepeatedLayerPattern, DefaultPatternsDoNotWrapButExplicitSelectionDoes) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  AddLayerWeight(builder, "w", 4, 4);
  AddMatMulLayer(builder, "x", "w", "h0");
  AddMatMulLayer(builder, "h0", "w", "h1");
  auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
  nodes[0].set_doc_string("preserve node documentation");
  nodes[0].add_metadata("annotation", "preserve node metadata");
  nodes[0].add_device_configurations()->set_configuration_id("preserve device config");
  builder.MakeOutput("h1");
  onnx_patterns::RegisterPatterns();
  core::builder::GraphGraph defaults(builder, core::builder::CreateRegisteredPatterns());
  defaults.Optimize();
  EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 0u);
  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_GE(ExpectLayerContracts(builder.BuildGraph()), 2u);
  const ModelProto model = builder.ToModel();
  bool preserved = false;
  for (const FunctionProto &function : model.functions()) {
    if (function.domain() != "ai.rt")
      continue;
    for (const NodeProto &node : function.node()) {
      if (node.name() == "h0_matmul") {
        const auto annotation =
            std::find_if(node.metadata_props().begin(), node.metadata_props().end(),
                         [](const auto &entry) { return entry.key() == "annotation"; });
        preserved = node.doc_string() == "preserve node documentation" &&
                    annotation != node.metadata_props().end() &&
                    annotation->value() == "preserve node metadata" &&
                    node.device_configurations().size() == 1u &&
                    node.device_configurations()[0].configuration_id() == "preserve device config";
      }
    }
  }
  EXPECT_TRUE(preserved);
}

TEST(RepeatedLayerPattern, RejectsDifferentAttributesAndDomains) {
  for (bool different_domain : {false, true}) {
    SCOPED_TRACE(different_domain);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"other", 1}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
    AddLayerWeight(builder, "w", 4, 4);
    builder.MakeNode("MatMul", {"x", "w"}, {"m0"}, "", "matmul0");
    utils::RepeatedProtoField<AttributeProto> attributes;
    auto &alpha = attributes.add();
    alpha.set_name("alpha");
    alpha.set_type(AttributeProto::FLOAT);
    alpha.set_f(0.1f);
    builder.MakeNode("LeakyRelu", {"m0"}, {"h0"}, "", "activation0", attributes);
    builder.MakeNode("MatMul", {"h0", "w"}, {"m1"}, "", "matmul1");
    if (!different_domain)
      attributes[0].set_f(0.2f);
    builder.MakeNode("LeakyRelu", {"m1"}, {"h1"}, different_domain ? "other" : "", "activation1",
                     attributes);
    builder.MakeOutput("h1", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
    EXPECT_EQ(builder.GetShape("h0"), builder.GetShape("h1"));
    const GraphProto before = builder.BuildGraph();
    EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
    EXPECT_TRUE(before.Equals(builder.BuildGraph()));
  }
}

TEST(RepeatedLayerPattern, ExtractsStandardAndMicrosoftGeluWithoutMixingDomains) {
  for (const std::string domain : {"", "com.microsoft", "mixed"}) {
    SCOPED_TRACE(domain);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 24}, {"com.microsoft", 1}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    for (int index = 0; index < 2; ++index) {
      const std::string suffix = std::to_string(index);
      AddLayerWeight(builder, "w" + suffix, 4, 4, static_cast<float>(index + 1));
      builder.MakeNode("MatMul", {"x", "w" + suffix}, {"m" + suffix}, "", "matmul" + suffix);
      const std::string node_domain =
          domain == "mixed" ? (index == 0 ? "" : "com.microsoft") : domain;
      builder.MakeNode("Gelu", {"m" + suffix}, {"y" + suffix}, node_domain, "gelu" + suffix);
      builder.MakeOutput("y" + suffix, core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    }
    const GraphProto before = builder.BuildGraph();
    const auto plan = OptimizeLayers(builder);
    if (domain == "mixed") {
      EXPECT_TRUE(plan.rewrites().empty());
      EXPECT_TRUE(before.Equals(builder.BuildGraph()));
      continue;
    }
    EXPECT_FALSE(plan.rewrites().empty());
    EXPECT_EQ(builder.Nodes().size(), 2u);
    EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 2u);
    ExpectOriginalOperators(before, builder.BuildGraph());
    ExpectCoherentLayerMetadata(builder);
    EXPECT_NO_THROW(VerifyModel(builder.ToModel()));
    EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  }
}

TEST(RepeatedLayerPattern, ExtractsMicrosoftActivationsAndNormalizationsWithSideOutputs) {
  for (const std::string op :
       {"BiasGelu", "FastGelu", "SkipLayerNormalization", "SkipSimplifiedLayerNormalization"}) {
    SCOPED_TRACE(op);
    const bool normalization =
        op == "SkipLayerNormalization" || op == "SkipSimplifiedLayerNormalization";
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 24}, {"com.microsoft", 1}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    builder.MakeInput("scale", core::symbolic::TensorType::kFloat, LayerShape({4}));
    for (int index = 0; index < 2; ++index) {
      const std::string suffix = std::to_string(index);
      AddLayerWeight(builder, "w" + suffix, 4, 4, static_cast<float>(index + 1));
      builder.MakeNode("MatMul", {"x", "w" + suffix}, {"m" + suffix}, "", "matmul" + suffix);
      const std::vector<std::string> inputs =
          normalization ? std::vector<std::string>{"m" + suffix, "x", "scale"}
                        : std::vector<std::string>{"m" + suffix, "scale"};
      const std::vector<std::string> outputs =
          normalization ? std::vector<std::string>{"y" + suffix, "", "", "sum" + suffix}
                        : std::vector<std::string>{"y" + suffix};
      builder.MakeNode(op, inputs, outputs, "com.microsoft", "contrib" + suffix);
      builder.MakeOutput("y" + suffix, core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
      if (normalization)
        builder.MakeOutput("sum" + suffix, core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    }
    ModelProto original = builder.ToModel();
    if (normalization) {
      for (auto &node : original.mutable_graph()->ref_node()) {
        if (node.domain() == "com.microsoft") {
          node.ref_output()[1] = "";
          node.ref_output()[2] = "";
        }
      }
    }
    core::builder::GraphBuilder imported(original, LayerSchemaLookup());
    const GraphProto before = imported.BuildGraph();
    EXPECT_FALSE(OptimizeLayers(imported).rewrites().empty());
    EXPECT_EQ(ExpectLayerContracts(imported.BuildGraph()), 2u);
    ExpectOriginalOperators(before, imported.BuildGraph());
    ExpectCoherentLayerMetadata(imported);
    const auto model = imported.ToModel();
    for (const auto &function : model.functions()) {
      if (function.domain() != "ai.rt")
        continue;
      ASSERT_EQ(function.node().size(), 2u);
      const auto &contrib = function.node(1);
      EXPECT_EQ(contrib.domain(), "com.microsoft");
      EXPECT_EQ(contrib.op_type(), op);
      if (normalization) {
        EXPECT_EQ(contrib.output_size(), 4);
        EXPECT_TRUE(contrib.output(1).empty());
        EXPECT_TRUE(contrib.output(2).empty());
      }
      EXPECT_TRUE(std::any_of(function.opset_import().begin(), function.opset_import().end(),
                              [](const auto &opset) {
                                return opset.domain() == "com.microsoft" && opset.version() == 1;
                              }));
    }
    EXPECT_NO_THROW(VerifyModel(model));
    EXPECT_NO_THROW({
      core::builder::GraphBuilder reimported(model, LayerSchemaLookup());
      EXPECT_EQ(reimported.GetShape("y0").Shape(), LayerShape({2, 4}));
    });
  }
}

TEST(RepeatedLayerPattern, ExtractsMicrosoftAttentionHelpersWithExplicitState) {
  for (const std::string op : {"CausalConvWithState", "LinearAttention", "RotaryEmbedding"}) {
    SCOPED_TRACE(op);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 24}, {"com.microsoft", 1}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({1, 2, 4}));
    if (op == "CausalConvWithState") {
      builder.MakeInput("conv_weight", core::symbolic::TensorType::kFloat, LayerShape({2, 1, 3}));
      builder.MakeInput("past", core::symbolic::TensorType::kFloat, LayerShape({1, 2, 2}));
    } else if (op == "LinearAttention") {
      builder.MakeInput("past", core::symbolic::TensorType::kFloat, LayerShape({1, 1, 4, 4}));
    } else {
      builder.MakeInput("positions", core::symbolic::TensorType::kInt64, LayerShape({1, 2}));
      builder.MakeInput("cos", core::symbolic::TensorType::kFloat, LayerShape({2, 2}));
      builder.MakeInput("sin", core::symbolic::TensorType::kFloat, LayerShape({2, 2}));
    }
    for (int index = 0; index < 2; ++index) {
      const std::string suffix = std::to_string(index);
      AddLayerWeight(builder, "w" + suffix, 4, 4, static_cast<float>(index + 1));
      builder.MakeNode("MatMul", {"x", "w" + suffix}, {"m" + suffix}, "", "matmul" + suffix);
      std::vector<std::string> inputs;
      std::vector<std::string> outputs = {"y" + suffix};
      utils::RepeatedProtoField<AttributeProto> attributes;
      if (op == "CausalConvWithState") {
        inputs = {"m" + suffix, "conv_weight", "", "past"};
      } else if (op == "LinearAttention") {
        inputs = {"m" + suffix, "m" + suffix, "m" + suffix, "past"};
        attributes = LayerIntAttribute("q_num_heads", 1);
        attributes.push_back(LayerIntAttribute("kv_num_heads", 1)[0]);
      } else {
        inputs = {"m" + suffix, "positions", "cos", "sin"};
        attributes = LayerIntAttribute("num_heads", 1);
      }
      if (op != "RotaryEmbedding")
        outputs.push_back("state" + suffix);
      builder.MakeNode(op, inputs, outputs, "com.microsoft", "contrib" + suffix, attributes);
      builder.MakeOutput("y" + suffix, core::symbolic::TensorType::kFloat, LayerShape({1, 2, 4}));
      if (op != "RotaryEmbedding")
        builder.MakeOutput("state" + suffix, core::symbolic::TensorType::kFloat,
                           op == "CausalConvWithState" ? LayerShape({1, 2, 2})
                                                       : LayerShape({1, 1, 4, 4}));
    }
    const GraphProto before = builder.BuildGraph();
    EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
    EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 2u);
    ExpectOriginalOperators(before, builder.BuildGraph());
    ExpectCoherentLayerMetadata(builder);
    EXPECT_NO_THROW(VerifyModel(builder.ToModel()));
  }
}

TEST(RepeatedLayerPattern, ExtractsArbitraryDomainsAndStochasticOperatorsWithoutReordering) {
  for (const auto &[domain, op] :
       std::vector<std::pair<std::string, std::string>>{{"other", "Gelu"},
                                                        {"com.microsoft", "Opaque"},
                                                        {"com.microsoft", "Dropout"},
                                                        {"", "Dropout"},
                                                        {"", "RandomNormalLike"}}) {
    SCOPED_TRACE(domain + "/" + op);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(),
                                        {{"", 24}, {"com.microsoft", 1}, {"other", 1}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    for (int index = 0; index < 2; ++index) {
      const std::string suffix = std::to_string(index);
      AddLayerWeight(builder, "w" + suffix, 4, 4, static_cast<float>(index + 1));
      builder.MakeNode("MatMul", {"x", "w" + suffix}, {"m" + suffix}, "", "matmul" + suffix);
      builder.MakeNode(op, {"m" + suffix}, {"y" + suffix}, domain, "custom" + suffix);
      builder.MakeOutput("y" + suffix, core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    }
    const GraphProto before = builder.BuildGraph();
    EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
    EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 2u);
    ExpectOriginalOperators(before, builder.BuildGraph());
    ExpectCoherentLayerMetadata(builder);
    EXPECT_NO_THROW(VerifyModel(builder.ToModel()));
    EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  }
}

TEST(RepeatedLayerPattern, AttentionSubstringAnchorsSpanDomainsAndExcludeExistingLayers) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  for (const std::string domain : {"", "com.microsoft", "custom", "ai.rt"}) {
    for (const std::string op : {"Attention", "LinearAttention", "FlashAttentionV2"}) {
      SCOPED_TRACE(domain + "::" + op);
      std::size_t work = 0;
      EXPECT_TRUE(core::graph::IsOperatorGroupAnchor(
          MakeNode(op.c_str(), {"x"}, {"y"}, domain.c_str()), builder, work));
    }
  }
  for (const auto &[domain, op] :
       std::vector<std::pair<std::string, std::string>>{{"Attention", "Relu"},
                                                        {"custom", "attention"},
                                                        {"custom", "MatMul"},
                                                        {"ai.rt", "Layer_Attention_0"}}) {
    SCOPED_TRACE(domain + "::" + op);
    std::size_t work = 0;
    EXPECT_FALSE(core::graph::IsOperatorGroupAnchor(
        MakeNode(op.c_str(), {"x"}, {"y"}, domain.c_str()), builder, work));
  }
}

TEST(RepeatedLayerPattern, ExtractsAttentionSubstringsWithLocalShapeInference) {
  for (const auto &[domain, op] :
       std::vector<std::pair<std::string, std::string>>{{"com.microsoft", "LinearAttention"},
                                                        {"custom", "FlashAttentionV2"},
                                                        {"custom", "AttentionHelper"}}) {
    SCOPED_TRACE(domain + "::" + op);
    core::builder::OperatorRegistry registry;
    registry.RegisterShapeInference(domain, op,
                                    [](core::shapes::ShapesContext &ctx, const NodeProto &node) {
                                      ctx.CopyValueFrom(node.output(0), ctx, node.input(0));
                                    });
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {domain, 1}},
                                        registry);
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    std::string input = "x";
    for (int i = 0; i < 3; ++i) {
      const std::string prefix = "h" + std::to_string(i);
      builder.MakeNode(op, {input}, {prefix + "_attention"}, domain, prefix + "_attention_node");
      builder.MakeNode("Relu", {prefix + "_attention"}, {prefix}, "", prefix + "_relu");
      input = prefix;
    }
    builder.MakeOutput(input);
    const GraphProto before = builder.BuildGraph();

    ASSERT_FALSE(OptimizeLayers(builder).rewrites().empty());
    const GraphProto after = builder.BuildGraph();
    ASSERT_EQ(ExpectLayerContracts(after), 3u);
    for (const auto &node : after.node()) {
      const auto *body = LayerBody(node);
      ASSERT_NE(body, nullptr);
      ASSERT_EQ(body->node_size(), 2);
      EXPECT_EQ(body->node(0).domain(), domain);
      EXPECT_EQ(body->node(0).op_type(), op);
      EXPECT_EQ(body->node(1).op_type(), "Relu");
    }
    EXPECT_EQ(after.output(0).name(), input);
    ExpectOriginalOperators(before, after);
    ExpectCoherentLayerMetadata(builder);
    EXPECT_EQ(builder.ToModel().functions().size(), 1u);
    EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  }
}

TEST(RepeatedLayerPattern, AttentionSubstringDoesNotBypassMissingOutputShapes) {
  const std::string domain = "test.layer.attention";
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {domain, 1}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  for (int i = 0; i < 2; ++i) {
    const std::string prefix = "h" + std::to_string(i);
    builder.MakeNode("CustomAttention", {"x"}, {prefix + "_attention"}, domain);
    builder.MakeNode("Relu", {prefix + "_attention"}, {prefix});
    builder.MakeOutput(prefix, core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  }
  const GraphProto before = builder.BuildGraph();
  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_TRUE(before.Equals(builder.BuildGraph()));
}

TEST(RepeatedLayerPattern, UsesBuilderLocalShapeInferenceRegardlessOfDomain) {
  const std::string domain = "test.layer.custom";
  int calls = 0;
  core::builder::OperatorRegistry registry;
  registry.RegisterShapeInference(
      domain, "CustomProjection",
      [&calls](core::shapes::ShapesContext &ctx, const NodeProto &node) {
        ++calls;
        ctx.CopyValueFrom(node.output(0), ctx, node.input(0));
      });
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 24}, {domain, 1}}, registry);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  for (int index = 0; index < 2; ++index) {
    const std::string suffix = std::to_string(index);
    AddLayerWeight(builder, "w" + suffix, 4, 4, static_cast<float>(index + 1));
    builder.MakeNode("MatMul", {"x", "w" + suffix}, {"m" + suffix}, "", "matmul" + suffix);
    builder.MakeNode("CustomProjection", {"m" + suffix}, {"custom" + suffix}, domain,
                     "custom_node" + suffix);
    ASSERT_TRUE(builder.HasShape("custom" + suffix));
    builder.MakeNode("Relu", {"custom" + suffix}, {"y" + suffix}, "", "relu" + suffix);
    builder.MakeOutput("y" + suffix);
  }
  const GraphProto before = builder.BuildGraph();
  const auto rewrites = OptimizeLayers(builder);
  ASSERT_FALSE(rewrites.rewrites().empty());
  EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 2u);
  ExpectOriginalOperators(before, builder.BuildGraph());
  ExpectCoherentLayerMetadata(builder);
  EXPECT_NO_THROW(VerifyModel(builder.ToModel()));
  core::builder::GraphBuilder reimported(builder.ToModel(), LayerSchemaLookup(), registry);
  EXPECT_EQ(reimported.GetShape("y0").Shape(), LayerShape({2, 4}));
  const int before_undo = calls;
  auto restored = builder.UndoRewritings(rewrites);
  EXPECT_GT(calls, before_undo);
  EXPECT_EQ(restored.GetShape("custom0").Shape(), LayerShape({2, 4}));
  const int before_replay = calls;
  auto replayed = restored.ApplyRewritings(rewrites);
  EXPECT_GT(calls, before_replay);
  EXPECT_EQ(replayed.GetShape("y0").Shape(), LayerShape({2, 4}));
  ExpectCoherentLayerMetadata(replayed);
  core::builder::GraphBuilder isolated("isolated", LayerSchemaLookup(), {{domain, 1}});
  isolated.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  isolated.MakeNode("CustomProjection", {"x"}, {"y"}, domain);
  EXPECT_FALSE(isolated.HasShape("y"));
}

TEST(RepeatedLayerPattern, RejectsAnnotationsUnsupportedByInferenceFallback) {
  for (bool map_output : {false, true}) {
    SCOPED_TRACE(map_output);
    const std::string domain = map_output ? "test.layer.opaque" : "ai.rt";
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 24}, {domain, 1}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    for (int index = 0; index < 2; ++index) {
      const std::string suffix = std::to_string(index);
      AddLayerWeight(builder, "w" + suffix, 4, 4, static_cast<float>(index + 1));
      builder.MakeNode("MatMul", {"x", "w" + suffix}, {"m" + suffix}, "", "matmul" + suffix);
      builder.MakeNode("Opaque", {"m" + suffix}, {"y" + suffix}, domain, "opaque" + suffix);
      if (map_output) {
        ValueInfoProto output;
        output.set_name("y" + suffix);
        auto *type = output.mutable_type()->mutable_map_type();
        type->set_key_type(TensorProto::INT64);
        *type->mutable_value_type() = builder.Inputs()[0].type();
        builder.MakeOutput(output);
      } else {
        builder.MakeOutput("y" + suffix, core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
      }
    }
    core::builder::GraphGraph graph(builder);
    if (map_output) {
      ASSERT_TRUE(builder.Shapes().HasType("y0"));
      EXPECT_TRUE(builder.Shapes().GetType("y0").has_map_type());
      EXPECT_FALSE(graph.HasShape("y0"));
    } else {
      ASSERT_TRUE(graph.HasType("y0"));
    }
    const GraphProto before = builder.BuildGraph();
    EXPECT_NO_THROW({
      EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
      EXPECT_TRUE(before.Equals(builder.BuildGraph()));
      EXPECT_TRUE(builder.LocalFunctions().empty());
    });
  }
}

TEST(RepeatedLayerPattern, RejectsContribWithoutInternalOutputShapes) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 24}, {"com.microsoft", 1}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  for (int index = 0; index < 2; ++index) {
    const std::string suffix = std::to_string(index);
    AddLayerWeight(builder, "w" + suffix, 4, 4, static_cast<float>(index + 1));
    builder.MakeNode("MatMul", {"x", "w" + suffix}, {"m" + suffix}, "", "matmul" + suffix);
    builder.MakeNode("Gelu", {"m" + suffix}, {"g" + suffix}, "com.microsoft", "gelu" + suffix);
    builder.MakeNode("Relu", {"g" + suffix}, {"y" + suffix}, "", "relu" + suffix);
    builder.MakeOutput("y" + suffix, core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  }
  const GraphProto before = builder.BuildGraph();
  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_TRUE(before.Equals(builder.BuildGraph()));
}

TEST(RepeatedLayerPattern, ExtractsOpaqueSideCallsWithoutChangingExecutionOrder) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(),
                                      {{"", 24}, {"com.microsoft", 1}, {"other", 1}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  for (int index = 0; index < 2; ++index) {
    const std::string suffix = std::to_string(index);
    AddLayerWeight(builder, "w" + suffix, 4, 4, static_cast<float>(index + 1));
    builder.MakeNode("MatMul", {"x", "w" + suffix}, {"m" + suffix}, "", "matmul" + suffix);
    builder.MakeNode("Opaque", {"m" + suffix}, {"side" + suffix}, "other", "opaque" + suffix);
    builder.MakeNode("Gelu", {"m" + suffix}, {"y" + suffix}, "com.microsoft", "gelu" + suffix);
    builder.MakeOutput("y" + suffix, core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    builder.MakeOutput("side" + suffix, core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  }
  const GraphProto before = builder.BuildGraph();
  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 2u);
  ExpectOriginalOperators(before, builder.BuildGraph());
  EXPECT_EQ(builder.Nodes().size(), 2u);
}

TEST(RepeatedLayerPattern, ExtractsMotifsAroundIndependentInterleavedNodes) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 24}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  for (int index = 0; index < 2; ++index) {
    const std::string suffix = std::to_string(index);
    AddLayerWeight(builder, "w" + suffix, 4, 4, static_cast<float>(index + 1));
    builder.MakeNode("MatMul", {"x", "w" + suffix}, {"m" + suffix}, "", "matmul" + suffix);
    builder.MakeNode(index == 0 ? "Neg" : "Abs", {"x"}, {"side" + suffix}, "", "side" + suffix);
    builder.MakeNode("Relu", {"m" + suffix}, {"y" + suffix}, "", "relu" + suffix);
    builder.MakeOutput("y" + suffix);
    builder.MakeOutput("side" + suffix);
  }
  const GraphProto before = builder.BuildGraph();
  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 2u);
  ExpectOriginalOperators(before, builder.BuildGraph());
  ExpectCoherentLayerMetadata(builder);
}

GraphProto CapturingLayerBranch(const std::string &capture) {
  GraphProto branch;
  branch.set_name("capturing_branch");
  branch.add_node(MakeNode("Identity", {capture}, {"branch_result"}, "", "capture_identity"));
  auto *output = branch.add_output();
  output->set_name("branch_result");
  auto *tensor = output->mutable_type()->mutable_tensor_type();
  tensor->set_elem_type(TensorProto::FLOAT);
  tensor->mutable_shape()->add_dim()->set_dim_value(2);
  tensor->mutable_shape()->add_dim()->set_dim_value(4);
  return branch;
}

utils::RepeatedProtoField<AttributeProto> LayerBranches(const GraphProto &branch) {
  utils::RepeatedProtoField<AttributeProto> attributes;
  for (const char *name : {"then_branch", "else_branch"}) {
    auto &attribute = attributes.add();
    attribute.set_name(name);
    attribute.set_type(AttributeProto::GRAPH);
    *attribute.mutable_g() = branch;
  }
  return attributes;
}

TEST(RepeatedLayerPattern, ExportsValuesCapturedOnlyByDoublyNestedBranches) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  builder.MakeInput("condition", core::symbolic::TensorType::kBool, LayerShape({}));
  AddLayerWeight(builder, "w", 4, 4);
  AddMatMulLayer(builder, "x", "w", "h0");
  AddMatMulLayer(builder, "h0", "w", "h1");
  AddMatMulLayer(builder, "h1", "w", "h2");
  GraphProto outer = CapturingLayerBranch("h0_mm");
  outer.clear_node();
  auto nested_if = MakeNode("If", {"condition"}, {"branch_result"}, "", "nested_if");
  for (const auto &attribute : LayerBranches(CapturingLayerBranch("h0_mm")))
    *nested_if.add_attribute() = attribute;
  outer.add_node(nested_if);
  builder.MakeNode("If", {"condition"}, {"side"}, "", "outer_if", LayerBranches(outer));
  builder.MakeOutput("h2");
  builder.MakeOutput("side");
  const GraphProto before = builder.BuildGraph();

  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  const GraphProto after = builder.BuildGraph();
  EXPECT_GE(ExpectLayerContracts(after), 2u);
  ExpectOriginalOperators(before, after);
  bool exposes_capture = false;
  for (const auto &node : after.node())
    if (IsLayer(node))
      for (const auto &output : node.output())
        exposes_capture |= output.value() == "h0_mm";
  EXPECT_TRUE(exposes_capture);
}

TEST(RepeatedLayerPattern, ExtractsRenamedIfBranchesWithExplicitNestedCaptureInputs) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  builder.MakeInput("bias", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  builder.MakeInput("condition", core::symbolic::TensorType::kBool, LayerShape({}));
  std::string input = "x";
  for (int index = 0; index < 2; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddLayerWeight(builder, prefix + "_w", 4, 4, static_cast<float>(index + 1));
    builder.MakeNode("MatMul", {input, prefix + "_w"}, {prefix + "_mm"}, "", prefix + "_matmul");
    GraphProto branch;
    branch.set_name(prefix + "_renamed_branch");
    branch.add_node(
        MakeNode("Identity", {prefix + "_mm"}, {prefix + "_captured"}, "", prefix.c_str()));
    branch.add_node(MakeNode("Add", {prefix + "_captured", "bias"}, {prefix + "_branch_result"}, "",
                             (prefix + "_branch_add").c_str()));
    auto *output = branch.add_output();
    output->set_name(prefix + "_branch_result");
    auto *tensor = output->mutable_type()->mutable_tensor_type();
    tensor->set_elem_type(TensorProto::FLOAT);
    tensor->mutable_shape()->add_dim()->set_dim_value(2);
    tensor->mutable_shape()->add_dim()->set_dim_value(4);
    builder.MakeNode("If", {"condition"}, {prefix}, "", prefix + "_if", LayerBranches(branch));
    input = prefix;
  }
  builder.MakeOutput(input);
  const GraphProto before = builder.BuildGraph();
  const auto shape = builder.GetShape(input);

  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  ASSERT_TRUE(builder.Shapes().Has(input));
  EXPECT_EQ(builder.GetShape(input), shape);
  const GraphProto after = builder.BuildGraph();
  ASSERT_EQ(ExpectLayerContracts(after), 2u);
  ExpectCoherentLayerMetadata(builder);
  EXPECT_EQ(builder.ToModel().functions().size(), 1u);
  ExpectOriginalOperators(before, after);
  for (const auto &node : after.node()) {
    ASSERT_TRUE(IsLayer(node));
    const GraphProto *body = LayerBody(node);
    ASSERT_NE(body, nullptr);
    ASSERT_EQ(body->node().size(), 2u);
    EXPECT_EQ(body->node()[0].op_type(), "MatMul");
    EXPECT_EQ(body->node()[1].op_type(), "If");
    EXPECT_EQ(node.input_size(), 4);
    for (const std::string &capture : {std::string("condition"), std::string("bias")}) {
      bool found = false;
      for (std::size_t index = 0; index < node.input().size(); ++index) {
        if (node.input()[index].value() == capture) {
          found = true;
          const std::string &formal = body->input()[index].name().value();
          if (capture == "condition") {
            EXPECT_EQ(body->node()[1].input()[0].value(), formal);
          } else {
            for (const auto &attribute : body->node()[1].attribute())
              if (attribute.has_g()) {
                const auto &branch_nodes = attribute.g().node();
                ASSERT_FALSE(branch_nodes.empty());
                const auto &addition = branch_nodes[branch_nodes.size() - 1];
                ASSERT_EQ(addition.op_type(), "Add");
                EXPECT_EQ(addition.input()[1].value(), formal);
              }
          }
        }
      }
      EXPECT_TRUE(found) << "Missing explicit captured input " << capture;
    }
  }
  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_TRUE(after.Equals(builder.BuildGraph()));
}

TEST(RepeatedLayerPattern, ReusePreservesNestedInitializerValues) {
  for (bool different : {false, true}) {
    SCOPED_TRACE(different);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    builder.MakeInput("condition", core::symbolic::TensorType::kBool, LayerShape({}));
    AddLayerWeight(builder, "w", 4, 4);
    std::string input = "x";
    for (int layer = 0; layer < 2; ++layer) {
      const std::string prefix = "h" + std::to_string(layer);
      builder.MakeNode("MatMul", {input, "w"}, {prefix + "_mm"});
      GraphProto branch;
      branch.set_name(prefix + "_branch");
      *branch.add_initializer() = MakeInitializer<float>(
          (prefix + "_bias").c_str(), {}, {different ? static_cast<float>(layer) : 1.0f});
      branch.add_node(MakeNode("Add", {prefix + "_mm", prefix + "_bias"}, {prefix + "_result"}));
      auto *output = branch.add_output();
      output->set_name(prefix + "_result");
      auto *tensor = output->mutable_type()->mutable_tensor_type();
      tensor->set_elem_type(TensorProto::FLOAT);
      tensor->mutable_shape()->add_dim()->set_dim_value(2);
      tensor->mutable_shape()->add_dim()->set_dim_value(4);
      builder.MakeNode("If", {"condition"}, {prefix}, "", "", LayerBranches(branch));
      input = prefix;
    }
    builder.MakeOutput(input);
    EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
    EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 2u);
    const ModelProto model = builder.ToModel();
    EXPECT_EQ(model.functions().size(), different ? 2u : 1u);
    EXPECT_NO_THROW(VerifyModel(model));
    EXPECT_NO_THROW(checker::check_model(model));
  }
}

TEST(RepeatedLayerPattern, ReusesBodiesRegardlessOfAttributeOrder) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  builder.MakeInput("w", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
  std::string input = "x";
  for (int layer = 0; layer < 3; ++layer) {
    const std::string prefix = "h" + std::to_string(layer);
    builder.MakeNode("MatMul", {input, "w"}, {prefix + "_mm"});
    utils::RepeatedProtoField<AttributeProto> attributes;
    for (const auto *name : layer == 1 ? std::vector<const char *>{"beta", "alpha"}
                                       : std::vector<const char *>{"alpha", "beta"}) {
      auto &attribute = attributes.add();
      attribute.set_name(name);
      attribute.set_type(AttributeProto::FLOAT);
      attribute.set_f(std::string(name) == "alpha" ? 0.2f : 0.5f);
    }
    builder.MakeNode("HardSigmoid", {prefix + "_mm"}, {prefix}, "", "", attributes);
    input = prefix;
  }
  builder.MakeOutput(input);
  ASSERT_FALSE(OptimizeLayers(builder).rewrites().empty());
  ASSERT_EQ(builder.Nodes().size(), 3u);
  EXPECT_EQ(builder.LocalFunctions().size(), 1u);
  for (const auto &node : builder.Nodes())
    EXPECT_EQ(node.op_type(), "Layer_MatMul_0");
  EXPECT_NO_THROW(VerifyModel(builder.ToModel()));
}

TEST(RepeatedLayerPattern, DoesNotReuseImportedHelpersWithCallerSpecificRanges) {
  for (int location = 0; location < 4; ++location) {
    SCOPED_TRACE(location);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"ai.rt", 1}});
    for (int variant = 0; variant < 2; ++variant) {
      auto &source = builder.MakeLocalFunction("Source" + std::to_string(variant), "source.local");
      source.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
      source.MakeInput("w", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
      if (location == 3)
        source.MakeInput("condition", core::symbolic::TensorType::kBool, LayerShape({}));
      std::string input = "x";
      for (int layer = 0; layer < 3; ++layer) {
        const std::string prefix = "h" + std::to_string(layer);
        if (location != 3) {
          AddMatMulLayer(source, input, "w", prefix);
        } else {
          source.MakeNode("MatMul", {input, "w"}, {prefix + "_mm"});
          GraphProto branch;
          branch.set_name(prefix + "_branch");
          branch.add_node(MakeNode("Relu", {prefix + "_mm"}, {prefix + "_result"}));
          auto *output = branch.add_output();
          output->set_name(prefix + "_result");
          auto *tensor = output->mutable_type()->mutable_tensor_type();
          tensor->set_elem_type(TensorProto::FLOAT);
          tensor->mutable_shape()->add_dim()->set_dim_value(2);
          tensor->mutable_shape()->add_dim()->set_dim_value(4);
          source.MakeNode("If", {"condition"}, {prefix}, "", "", LayerBranches(branch));
        }
        input = prefix;
      }
      source.MakeOutput(input);
      if (variant == 0) {
        ASSERT_FALSE(OptimizeLayers(source).rewrites().empty());
      }
    }
    ModelProto model = builder.ToModel();
    auto function =
        std::find_if(model.ref_functions().begin(), model.ref_functions().end(),
                     [](const auto &value) { return value.name() == "Layer_MatMul_0"; });
    ASSERT_NE(function, model.ref_functions().end());
    ValueInfoProto *annotated = nullptr;
    if (location == 3) {
      auto *conditional = function->mutable_node(1);
      ASSERT_EQ(conditional->op_type(), "If");
      annotated = conditional->mutable_attribute(0)->mutable_g()->mutable_output(0);
    } else {
      for (auto &value : function->ref_value_info()) {
        const bool input = std::find(function->input().begin(), function->input().end(),
                                     value.name()) != function->input().end();
        const bool output = std::find(function->output().begin(), function->output().end(),
                                      value.name()) != function->output().end();
        if ((location == 0 && input) || (location == 1 && output) ||
            (location == 2 && !input && !output)) {
          annotated = &value;
          break;
        }
      }
    }
    ASSERT_NE(annotated, nullptr);
    auto *bound = annotated->add_metadata_props();
    bound->set_key(location == 1 ? core::symbolic::kValueInfoMaxMetadataKey
                                 : core::symbolic::kValueInfoMinMetadataKey);
    bound->set_value("123");
    core::builder::GraphBuilder imported(model, LayerSchemaLookup());
    const GraphProto original_helper = imported.LocalFunction("Layer_MatMul_0").BuildGraph();
    auto &source = imported.LocalFunction("Source1");
    ASSERT_FALSE(OptimizeLayers(source).rewrites().empty());
    ASSERT_EQ(source.Nodes().size(), 3u);
    for (const auto &node : source.Nodes())
      EXPECT_EQ(node.op_type(), "Layer_MatMul_1");
    EXPECT_EQ(imported.LocalFunctions().size(), 4u);
    EXPECT_TRUE(original_helper.Equals(imported.LocalFunction("Layer_MatMul_0").BuildGraph()));
    EXPECT_NO_THROW(VerifyModel(imported.ToModel()));
  }
}

TEST(RepeatedLayerPattern, DoesNotReuseBodiesWithUnavailableTensors) {
  for (const bool constant_attribute : {false, true}) {
    SCOPED_TRACE(constant_attribute);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    builder.MakeInput("condition", core::symbolic::TensorType::kBool, LayerShape({}));
    builder.MakeInput("w", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
    std::string input = "x";
    for (int layer = 0; layer < 2; ++layer) {
      const std::string prefix = "h" + std::to_string(layer);
      builder.MakeNode("MatMul", {input, "w"}, {prefix + "_mm"});
      GraphProto branch;
      branch.set_name(prefix + "_branch");
      TensorProto bias;
      bias.set_name(prefix + "_bias");
      bias.set_data_type(TensorProto::FLOAT);
      const float value = static_cast<float>(layer + 1);
      std::vector<uint8_t> raw_data(sizeof(value));
      std::memcpy(raw_data.data(), &value, sizeof(value));
      bias.set_raw_data(raw_data.data(), raw_data.size());
      if (constant_attribute) {
        NodeProto constant = MakeNode("Constant", {}, {prefix + "_bias"});
        auto *attribute = constant.add_attribute();
        attribute->set_name("value");
        attribute->set_type(AttributeProto::TENSOR);
        *attribute->mutable_t() = std::move(bias);
        *branch.add_node() = std::move(constant);
      } else {
        *branch.add_initializer() = std::move(bias);
      }
      branch.add_node(MakeNode("Add", {prefix + "_mm", prefix + "_bias"}, {prefix + "_result"}));
      auto *output = branch.add_output();
      output->set_name(prefix + "_result");
      auto *tensor = output->mutable_type()->mutable_tensor_type();
      tensor->set_elem_type(TensorProto::FLOAT);
      tensor->mutable_shape()->add_dim()->set_dim_value(2);
      tensor->mutable_shape()->add_dim()->set_dim_value(4);
      builder.MakeNode("If", {"condition"}, {prefix}, "", "", LayerBranches(branch));
      input = prefix;
    }
    builder.MakeOutput(input);

    const auto model_path =
        std::filesystem::temp_directory_path() /
        ("onnx_light_layer_deferred_" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".onnx");
    ASSERT_TRUE(builder.ToModel().SerializeToFile(model_path.string()));
    for (const bool skip_raw_data : {false, true}) {
      SCOPED_TRACE(skip_raw_data);
      ParseOptions options;
      options.defer_weights = !skip_raw_data;
      options.skip_raw_data = skip_raw_data;
      options.raw_data_threshold = 0;
      options.num_threads = 1;
      ModelProto unloaded_model;
      {
        utils::FileStream stream(model_path.string());
        ASSERT_TRUE(unloaded_model.ParseFromStream(stream, options));
      }
      std::size_t unloaded_branch_weights = 0;
      const auto count_unloaded = [&](const TensorProto &tensor) {
        EXPECT_EQ(tensor.HasDeferredWeight(), !skip_raw_data);
        unloaded_branch_weights += !tensor.is_raw_data();
      };
      for (const auto &node : unloaded_model.graph().node())
        for (const auto &attribute : node.attribute())
          if (attribute.has_g()) {
            for (const auto &initializer : attribute.g().initializer())
              count_unloaded(initializer);
            for (const auto &nested : attribute.g().node())
              for (const auto &value : nested.attribute())
                if (value.has_t())
                  count_unloaded(value.t());
          }
      ASSERT_EQ(unloaded_branch_weights, 4u);

      core::builder::GraphBuilder imported(unloaded_model, LayerSchemaLookup());
      std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
      patterns.push_back(onnx_patterns::CreatePattern("RepeatedLayer"));
      core::builder::GraphGraph optimizer(imported, std::move(patterns));
      const auto match = optimizer.Patterns().front()->Match(optimizer, imported.Nodes()[0]);
      if (constant_attribute) {
        for (const auto *node : match.nodes)
          EXPECT_NE(node->op_type(), "If");
        continue;
      }
      ASSERT_NE(match.pattern, nullptr) << match.ToString();
      const auto replacement = optimizer.Patterns().front()->Apply(optimizer, match.nodes);
      EXPECT_EQ(replacement.size(), 2u);
      EXPECT_EQ(imported.LocalFunctions().size(), 2u);
    }
    std::error_code remove_error;
    std::filesystem::remove(model_path, remove_error);
  }
}

TEST(RepeatedLayerPattern, BoundaryTensorSizesDoNotShrinkRepeatedRegions) {
  for (bool widen : {false, true}) {
    SCOPED_TRACE(widen);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    for (int index = 0; index < 2; ++index) {
      const std::string prefix = "h" + std::to_string(index);
      AddLayerWeight(builder, prefix + "_w", 4, 4, static_cast<float>(index + 1));
      AddMatMulLayer(builder, "x", prefix + "_w", prefix);
      builder.MakeNode("Cast", {prefix}, {prefix + "_cast"}, "", prefix + "_cast_node",
                       LayerIntAttribute("to", widen ? TensorProto::DOUBLE : TensorProto::FLOAT16));
      builder.MakeOutput(prefix + "_cast");
    }
    const GraphProto before = builder.BuildGraph();

    EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
    const GraphProto after = builder.BuildGraph();
    ASSERT_EQ(ExpectLayerContracts(after), 2u);
    ExpectOriginalOperators(before, after);
    std::size_t wrapped_casts = 0;
    for (const auto &node : after.node()) {
      const GraphProto *body = LayerBody(node);
      if (body)
        for (const auto &inner : body->node())
          wrapped_casts += inner.op_type().value() == "Cast";
    }
    EXPECT_EQ(wrapped_casts, 2u);
  }
}

TEST(RepeatedLayerPattern, LargerRepeatedRegionsTakePrecedenceOverFewerCrossingEdges) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  builder.MakeInput("bias", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  AddLayerWeight(builder, "w", 4, 4);
  std::string input = "x";
  for (int index = 0; index < 3; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddMatMulLayer(builder, input, "w", prefix);
    builder.MakeNode("Add", {prefix, "bias"}, {prefix + "_biased"}, "", prefix + "_add");
    input = prefix + "_biased";
  }
  builder.MakeOutput(input);
  const GraphProto before = builder.BuildGraph();

  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  const GraphProto after = builder.BuildGraph();
  EXPECT_EQ(ExpectLayerContracts(after), 3u);
  ExpectOriginalOperators(before, after);
  for (const auto &node : after.node()) {
    const GraphProto *body = LayerBody(node);
    ASSERT_NE(body, nullptr);
    std::size_t adds = 0;
    for (const auto &inner : body->node())
      adds += inner.op_type().value() == "Add";
    EXPECT_EQ(adds, 1u);
  }
}

TEST(RepeatedLayerPattern, RejectsContractionThatReentersThroughAnUnmatchedSideBranch) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  std::string input = "x";
  for (int index = 0; index < 2; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddLayerWeight(builder, prefix + "_w", 4, 4, static_cast<float>(index + 1));
    builder.MakeNode("MatMul", {input, prefix + "_w"}, {prefix + "_mm"}, "", prefix + "_matmul");
    builder.MakeNode(index == 0 ? "Neg" : "Abs", {prefix + "_mm"}, {prefix + "_side"}, "",
                     prefix + "_unmatched_branch");
    builder.MakeNode("Add", {prefix + "_mm", prefix + "_side"}, {prefix}, "", prefix + "_reentry");
    input = prefix;
  }
  builder.MakeOutput(input);
  const GraphProto before = builder.BuildGraph();

  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_TRUE(before.Equals(builder.BuildGraph()));
  EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 0u);
  ExpectCoherentLayerMetadata(builder);
}

TEST(RepeatedLayerPattern, UnknownSizeCutsRemainValidAndDeterministic) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, DynamicLayerShape(4));
  for (int index = 0; index < 2; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddLayerWeight(builder, prefix + "_w", 4, 4, static_cast<float>(index + 1));
    AddMatMulLayer(builder, "x", prefix + "_w", prefix);
    builder.MakeNode("Cast", {prefix}, {prefix + "_cast"}, "", prefix + "_cast_node",
                     LayerIntAttribute("to", TensorProto::DOUBLE));
    builder.MakeOutput(prefix + "_cast");
  }
  const GraphProto before = builder.BuildGraph();
  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  const GraphProto after = builder.BuildGraph();
  ASSERT_EQ(ExpectLayerContracts(after), 2u);
  ExpectOriginalOperators(before, after);
  for (const auto &node : after.node()) {
    const GraphProto *body = LayerBody(node);
    ASSERT_NE(body, nullptr);
    EXPECT_EQ(body->node().size(), 3u);
  }
  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_TRUE(after.Equals(builder.BuildGraph()));
}

TEST(RepeatedLayerPattern, UnknownSizeBoundariesDoNotShrinkRepeatedRegions) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  for (int index = 0; index < 2; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddLayerWeight(builder, prefix + "_w", 4, 4, static_cast<float>(index + 1));
    AddMatMulLayer(builder, "x", prefix + "_w", prefix);
    builder.MakeNode("NonZero", {prefix}, {prefix + "_nonzero"}, "", prefix + "_nonzero_node");
    builder.MakeOutput(prefix + "_nonzero");
    ASSERT_TRUE(builder.Shapes().Has(prefix + "_nonzero"));
    ASSERT_EQ(builder.GetShape(prefix + "_nonzero").Shape().Rank(), 2u);
    EXPECT_FALSE(builder.GetShape(prefix + "_nonzero").Shape()[1].IsInt());
  }
  const GraphProto before = builder.BuildGraph();

  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  const GraphProto after = builder.BuildGraph();
  ASSERT_EQ(ExpectLayerContracts(after), 2u);
  ExpectOriginalOperators(before, after);
  for (const auto &node : after.node()) {
    const GraphProto *body = LayerBody(node);
    ASSERT_NE(body, nullptr);
    ASSERT_EQ(body->node().size(), 3u);
    EXPECT_EQ(body->node()[2].op_type(), "NonZero");
  }
}

TEST(RepeatedLayerPattern, PreservesAttributesBoundByRetainedFunctionCalls) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(),
                                      {{"", 28}, {"activation.local", 1}});
  FunctionProto activation;
  activation.set_name("Activation");
  activation.set_domain("activation.local");
  activation.add_opset("", 28);
  activation.add_input("value");
  activation.add_output("result");
  activation.add_attribute("alpha");
  auto leaky_relu = MakeNode("LeakyRelu", {"value"}, {"result"});
  auto &reference = *leaky_relu.add_attribute();
  reference.set_name("alpha");
  reference.set_ref_attr_name("alpha");
  reference.set_type(AttributeProto::FLOAT);
  activation.add_node(std::move(leaky_relu));
  builder.MakeLocalFunction(activation);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  for (int index = 0; index < 2; ++index) {
    const std::string suffix = std::to_string(index);
    AddLayerWeight(builder, "w" + suffix, 4, 4, static_cast<float>(index + 1));
    builder.MakeNode("MatMul", {index == 0 ? "x" : "h0", "w" + suffix}, {"m" + suffix});
    utils::RepeatedProtoField<AttributeProto> arguments;
    auto &alpha = arguments.add();
    alpha.set_name("alpha");
    alpha.set_type(AttributeProto::FLOAT);
    alpha.set_f(0.3f);
    builder.MakeNode("Activation", {"m" + suffix}, {"h" + suffix}, "activation.local", "",
                     arguments);
  }
  builder.MakeOutput("h1");
  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 2u);
  EXPECT_NO_THROW(VerifyModel(builder.ToModel()));
}

TEST(RepeatedLayerPattern, FindsLayersAfterUnresolvedFirstNode) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"source.local", 1}});
  auto &source = builder.MakeLocalFunction("Source", "source.local");
  source.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  utils::RepeatedProtoField<AttributeProto> attributes;
  auto &alpha = attributes.add();
  alpha.set_name("alpha");
  alpha.set_type(AttributeProto::FLOAT);
  alpha.set_f(0.3f);
  source.MakeNode("LeakyRelu", {"x"}, {"activation"}, "", "", attributes);
  for (int index = 0; index < 2; ++index) {
    const std::string suffix = std::to_string(index);
    source.MakeInput("w" + suffix, core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
    builder.MakeInput("w" + suffix, core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
    source.MakeNode("MatMul", {index == 0 ? "activation" : "h0", "w" + suffix}, {"m" + suffix});
    source.MakeNode("Relu", {"m" + suffix}, {"h" + suffix});
  }
  source.MakeOutput("h1");
  source.MakeOutput("activation");
  builder.MakeNode("Source", {"x", "w0", "w1"}, {"y", "activation_out"}, "source.local", "",
                   attributes);
  builder.MakeOutput("y");
  builder.MakeOutput("activation_out");
  ModelProto model = builder.ToModel();
  auto &function = model.ref_functions()[0];
  function.add_attribute("alpha");
  auto &reference = function.ref_node()[0].ref_attribute()[0];
  reference.clear_f();
  reference.set_ref_attr_name("alpha");
  core::builder::GraphBuilder imported(model, LayerSchemaLookup());
  auto &imported_source = imported.LocalFunction("Source");
  const NodeProto first = imported_source.Nodes()[0];
  ASSERT_TRUE(imported_source.Shapes().Has("activation"));

  ASSERT_FALSE(OptimizeLayers(imported_source).rewrites().empty());
  CacheLayerBodies(imported);
  const GraphProto after = imported_source.BuildGraph();
  ASSERT_EQ(after.node().size(), 3u);
  EXPECT_TRUE(first.Equals(after.node()[0]));
  EXPECT_EQ(ExpectLayerContracts(after), 2u);
  EXPECT_EQ(after.node()[1].op_type(), after.node()[2].op_type());
  for (std::size_t index = 1; index < after.node().size(); ++index) {
    const GraphProto *body = LayerBody(after.node()[index]);
    ASSERT_NE(body, nullptr);
    ASSERT_EQ(body->node().size(), 2u);
    EXPECT_EQ(body->node()[0].op_type(), "MatMul");
    EXPECT_EQ(body->node()[1].op_type(), "Relu");
  }
  EXPECT_EQ(after.node()[1].input()[0], "activation");
  EXPECT_EQ(after.node()[2].output()[0], "h1");
  EXPECT_NO_THROW(VerifyModel(imported.ToModel()));
  EXPECT_TRUE(OptimizeLayers(imported_source).rewrites().empty());
  EXPECT_TRUE(after.Equals(imported_source.BuildGraph()));
}

TEST(RepeatedLayerPattern, RejectsEnclosingAttributeReferencesIncludingNestedGraphs) {
  for (bool nested : {false, true}) {
    SCOPED_TRACE(nested);
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}, {"source.local", 1}});
    auto &source = builder.MakeLocalFunction("Source", "source.local");
    source.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    source.MakeInput("condition", core::symbolic::TensorType::kBool, LayerShape({}));
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
    builder.MakeInput("condition", core::symbolic::TensorType::kBool, LayerShape({}));
    for (int index = 0; index < 2; ++index) {
      const std::string suffix = std::to_string(index);
      source.MakeInput("w" + suffix, core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
      builder.MakeInput("w" + suffix, core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
      const std::string input = index == 0 ? "x" : "h0";
      source.MakeNode("MatMul", {input, "w" + suffix}, {"m" + suffix});
      utils::RepeatedProtoField<AttributeProto> attributes;
      auto &alpha = attributes.add();
      alpha.set_name("alpha");
      alpha.set_type(AttributeProto::FLOAT);
      alpha.set_f(0.3f);
      if (nested) {
        GraphProto branch;
        branch.set_name("branch");
        NodeProto activation = MakeNode("LeakyRelu", {"m" + suffix}, {"result"});
        activation.ref_attribute() = attributes;
        branch.add_node(std::move(activation));
        branch.add_output()->set_name("result");
        source.MakeNode("If", {"condition"}, {"h" + suffix}, "", "", LayerBranches(branch));
      } else {
        source.MakeNode("LeakyRelu", {"m" + suffix}, {"h" + suffix}, "", "", attributes);
      }
    }
    source.MakeOutput("h1");
    utils::RepeatedProtoField<AttributeProto> arguments;
    auto &slope = arguments.add();
    slope.set_name("slope");
    slope.set_type(AttributeProto::FLOAT);
    slope.set_f(0.3f);
    builder.MakeNode("Source", {"x", "condition", "w0", "w1"}, {"y"}, "source.local");
    builder.MakeOutput("y");
    ModelProto model = builder.ToModel();
    auto &function = model.ref_functions()[0];
    function.add_attribute("slope");
    const auto reference_alpha = [&](const auto &self, NodeProto &node) -> void {
      for (auto &attribute : node.ref_attribute()) {
        if (node.op_type() == "LeakyRelu" && attribute.name() == "alpha") {
          attribute.clear_f();
          attribute.set_ref_attr_name("slope");
        }
        if (attribute.has_g())
          for (auto &child : attribute.mutable_g()->ref_node())
            self(self, child);
        for (auto &graph : attribute.ref_graphs())
          for (auto &child : graph.ref_node())
            self(self, child);
      }
    };
    for (auto &node : function.ref_node())
      reference_alpha(reference_alpha, node);
    model.mutable_graph()->mutable_node(0)->ref_attribute() = arguments;
    core::builder::GraphBuilder imported(model, LayerSchemaLookup());
    auto &imported_source = imported.LocalFunction("Source");
    const GraphProto before = imported_source.BuildGraph();
    EXPECT_TRUE(OptimizeLayers(imported_source).rewrites().empty());
    EXPECT_TRUE(before.Equals(imported_source.BuildGraph()));
  }
}

TEST(RepeatedLayerPattern, TypedUnknownRankBoundariesRemainUnshaped) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  ValueInfoProto input;
  input.set_name("x");
  input.mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  builder.MakeInput(input);
  for (int index = 0; index < 2; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddLayerWeight(builder, prefix + "_w", 4, 4, static_cast<float>(index + 1));
    AddMatMulLayer(builder, "x", prefix + "_w", prefix);
    builder.MakeNode("Cast", {prefix}, {prefix + "_cast"}, "", prefix + "_cast_node",
                     LayerIntAttribute("to", TensorProto::DOUBLE));
    ValueInfoProto output;
    output.set_name(prefix + "_cast");
    output.mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::DOUBLE);
    builder.MakeOutput(output);
  }
  const GraphProto before = builder.BuildGraph();

  EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
  const GraphProto after = builder.BuildGraph();
  ASSERT_EQ(ExpectLayerContracts(after), 2u);
  ExpectOriginalOperators(before, after);
  for (const auto &node : after.node()) {
    const GraphProto *body = LayerBody(node);
    ASSERT_NE(body, nullptr);
    ASSERT_EQ(body->node().size(), 3u);
    bool found_unknown_rank = false;
    for (std::size_t index = 0; index < node.input().size(); ++index) {
      if (node.input()[index].value() == "x") {
        found_unknown_rank = true;
        const auto &formal = body->input()[index].type().tensor_type();
        EXPECT_EQ(formal.elem_type(), TensorProto::FLOAT);
        EXPECT_FALSE(formal.has_shape());
      }
    }
    EXPECT_TRUE(found_unknown_rank);
    ASSERT_EQ(body->output().size(), 1u);
    EXPECT_EQ(body->output()[0].type().tensor_type().elem_type(), TensorProto::DOUBLE);
    EXPECT_FALSE(body->output()[0].type().tensor_type().has_shape());
  }
  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_TRUE(after.Equals(builder.BuildGraph()));
}

TEST(RepeatedLayerPattern, RejectsExtractionWithAnEntirelyUnknownBoundaryType) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  ValueInfoProto input;
  input.set_name("x");
  builder.MakeInput(input);
  for (int index = 0; index < 2; ++index) {
    const std::string prefix = "h" + std::to_string(index);
    AddLayerWeight(builder, prefix + "_w", 4, 4, static_cast<float>(index + 1));
    AddMatMulLayer(builder, "x", prefix + "_w", prefix);
    builder.MakeNode("Cast", {prefix}, {prefix + "_cast"}, "", prefix + "_cast_node",
                     LayerIntAttribute("to", TensorProto::DOUBLE));
    ValueInfoProto output;
    output.set_name(prefix + "_cast");
    output.mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::DOUBLE);
    builder.MakeOutput(output);
  }
  const GraphProto before = builder.BuildGraph();

  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_TRUE(before.Equals(builder.BuildGraph()));
  EXPECT_EQ(ExpectLayerContracts(builder.BuildGraph()), 0u);
}

TEST(RepeatedLayerPattern, LeavesPreexistingLayerFunctionCallsUnwrapped) {
  core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  AddLayerWeight(builder, "w", 4, 4);
  builder.SetOpsetVersion("ai.rt", 1);
  auto &function = builder.MakeLocalFunction("Layer", "ai.rt");
  function.MakeInput("activation", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  function.MakeInput("weight", core::symbolic::TensorType::kFloat, LayerShape({4, 4}));
  AddMatMulLayer(function, "activation", "weight", "h0");
  AddMatMulLayer(function, "h0", "weight", "h1");
  AddMatMulLayer(function, "h1", "weight", "h2");
  function.MakeOutput("h2", core::symbolic::TensorType::kFloat, LayerShape({2, 4}));
  builder.MakeNode("Layer", {"x", "w"}, {"result"}, "ai.rt");
  builder.MakeOutput("result");
  const GraphProto before = builder.BuildGraph();

  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  const GraphProto after = builder.BuildGraph();
  EXPECT_EQ(ExpectLayerContracts(after), 1u);
  EXPECT_TRUE(before.Equals(after));
  EXPECT_TRUE(OptimizeLayers(builder).rewrites().empty());
  EXPECT_TRUE(after.Equals(builder.BuildGraph()));
}

TEST(RepeatedLayerPattern, ExtractedLayersExecuteLikeTheOriginalGraphAcrossRepeatedRuns) {
  for (const bool common_weight : {false, true}) {
    core::builder::GraphBuilder builder("g", LayerSchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, LayerShape({1, 2}));
    builder.MakeInitializer(MakeInitializer<float>("w0", {2, 2}, {1, -1, 2, 1}));
    builder.MakeInitializer(MakeInitializer<float>(
        "w1", {2, 2},
        common_weight ? std::vector<float>{1, -1, 2, 1} : std::vector<float>{0.5f, 1, -2, 1}));
    builder.MakeInitializer(MakeInitializer<float>("w2", {2, 2}, {1, -1, 2, 1}));
    AddMatMulLayer(builder, "x", "w0", "h0");
    AddMatMulLayer(builder, "h0", "w1", "h1");
    AddMatMulLayer(builder, "h1", "w2", "h2");
    builder.MakeOutput("h0_mm");
    builder.MakeOutput("h2");
    const ModelProto original = builder.ToModel();
    EXPECT_FALSE(OptimizeLayers(builder).rewrites().empty());
    const ModelProto extracted = builder.ToModel();
    EXPECT_EQ(ExpectLayerContracts(extracted.graph()), 3u);
    EXPECT_EQ(extracted.functions().size(), 2u);

    auto execute = [common_weight](const ModelProto &model) {
      core::runtime::RuntimeSession session(model);
      core::runtime::RuntimeContext context;
      int matmul_calls = 0;
      int relu_calls = 0;
      int constant_calls = 0;
      context.RegisterCustomKernel(
          "", "Constant", [&](const NodeProto &node, core::runtime::RuntimeContext &runtime) {
            ++constant_calls;
            runtime.Put(node.output(0), core::runtime::TensorFromProto(node.attribute(0).t()));
          });
      context.RegisterCustomKernel(
          "", "MatMul", [&](const NodeProto &node, core::runtime::RuntimeContext &runtime) {
            ++matmul_calls;
            const auto &left = runtime.Get(node.input(0));
            const auto &right = runtime.Get(node.input(1));
            ASSERT_EQ(left.shape.size(), 2u);
            ASSERT_EQ(right.shape.size(), 2u);
            ASSERT_EQ(left.shape[1], right.shape[0]);
            const int64_t rows = left.shape[0];
            const int64_t inner = left.shape[1];
            const int64_t columns = right.shape[1];
            std::vector<float> values(static_cast<std::size_t>(rows * columns), 0.0f);
            for (int64_t row = 0; row < rows; ++row)
              for (int64_t column = 0; column < columns; ++column)
                for (int64_t index = 0; index < inner; ++index)
                  values[static_cast<std::size_t>(row * columns + column)] +=
                      left.AsFloat()[row * inner + index] *
                      right.AsFloat()[index * columns + column];
            runtime.Put(node.output(0),
                        core::runtime::Tensor::FromFloat(node.output(0), {rows, columns}, values));
          });
      context.RegisterCustomKernel(
          "", "Relu", [&](const NodeProto &node, core::runtime::RuntimeContext &runtime) {
            ++relu_calls;
            const auto &input = runtime.Get(node.input(0));
            std::vector<float> values(input.AsFloat(), input.AsFloat() + input.element_count());
            for (auto &value : values)
              value = std::max(value, 0.0f);
            runtime.Put(node.output(0),
                        core::runtime::Tensor::FromFloat(node.output(0), input.shape, values));
          });
      std::vector<std::vector<float>> results;
      for (const std::vector<float> &feed : {std::vector<float>{-2, 3}, std::vector<float>{1, 2}}) {
        context.Put("x", core::runtime::Tensor::FromFloat("x", {1, 2}, feed));
        session.Run(context);
        std::vector<float> values;
        for (const char *name : {"h0_mm", "h2"}) {
          const auto &output = context.Get(name);
          values.insert(values.end(), output.AsFloat(), output.AsFloat() + output.element_count());
        }
        results.push_back(std::move(values));
        EXPECT_EQ(context.Get("x").AsFloat()[0], feed[0]);
        EXPECT_EQ(context.Get("x").AsFloat()[1], feed[1]);
      }
      EXPECT_EQ(matmul_calls, 6);
      EXPECT_EQ(relu_calls, 6);
      EXPECT_EQ(constant_calls, model.functions().empty() || !common_weight ? 0 : 6);
      return results;
    };
    const auto baseline = execute(original);
    EXPECT_EQ(baseline,
              common_weight
                  ? (std::vector<std::vector<float>>{{4, 5, 16, 0}, {5, 1, 7, 0}})
                  : (std::vector<std::vector<float>>{{4, 5, 18, 9}, {5, 1, 12.5f, 5.5f}}));
    EXPECT_EQ(execute(extracted), baseline);
  }
}

} // namespace
} // namespace Test
