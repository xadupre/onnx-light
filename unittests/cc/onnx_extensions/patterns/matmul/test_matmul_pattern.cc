// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/builder/pattern_registry.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_extensions/patterns/dispatch_table.h"
#include "onnx_extensions/patterns/matmul/matmul_pattern.h"
#include "onnx_extensions/shapes/dispatch_table.h"
#include "onnx_op/operator_sets.h"
#include "onnx_proto/onnx_helper.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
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
  for (int64_t dim : dims) {
    shape.PushBack(core::symbolic::SymDim(dim));
  }
  return shape;
}

core::symbolic::SymShape SymbolicShape(const std::vector<core::symbolic::SymDim> &dims) {
  return core::symbolic::SymShape(dims);
}

void AddShape(core::builder::GraphBuilder &builder, const std::string &name,
              const std::vector<int64_t> &values) {
  builder.MakeInitializer(MakeInitializerShape(name.c_str(), values));
}

void AddFloat(core::builder::GraphBuilder &builder, const std::string &name,
              const std::vector<int64_t> &dims, const std::vector<float> &values) {
  builder.MakeInitializer(MakeInitializer<float>(name.c_str(), dims, values));
}

using BatchNormLayout = std::vector<std::pair<std::string, std::vector<int64_t>>>;

void AddBatchNormConstant(core::builder::GraphBuilder &builder, const std::string &name,
                          const std::vector<int64_t> &dims, const std::vector<float> &values,
                          core::symbolic::TensorType type) {
  auto tensor = MakeInitializer<float>(name.c_str(), dims, values);
  tensor.set_data_type(core::symbolic::TensorTypeToDataType(type));
  if (type != core::symbolic::TensorType::kFloat) {
    tensor.clear_float_data();
    for (float value : values) {
      if (type == core::symbolic::TensorType::kDouble) {
        tensor.add_double_data(value);
      } else {
        tensor.add_int32_data(type == core::symbolic::TensorType::kFloat16
                                  ? core::runtime::FloatToFloat16Bits(value)
                                  : core::runtime::FloatToBfloat16Bits(value));
      }
    }
  }
  builder.MakeInitializer(tensor);
}

void MakeBatchNormChain(core::builder::GraphBuilder &builder, const BatchNormLayout &layout,
                        int64_t rows = 2, int64_t channels = 4,
                        core::symbolic::TensorType type = core::symbolic::TensorType::kFloat) {
  builder.MakeInput("x", type, Shape({rows, 3}));
  std::vector<float> weights(static_cast<std::size_t>(3 * channels));
  for (std::size_t index = 0; index < weights.size(); ++index) {
    weights[index] = static_cast<float>(index + 1);
  }
  AddBatchNormConstant(builder, "w", {3, channels}, weights, type);
  for (const auto &name : {"scale", "bias", "mean", "variance"}) {
    std::vector<float> values(static_cast<std::size_t>(channels), 1.0F);
    if (std::string(name) == "scale") {
      for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = static_cast<float>(index + 1);
      }
    }
    AddBatchNormConstant(builder, name, {channels}, values, type);
  }
  builder.MakeNode("MatMul", {"x", "w"}, {"mm"}, "", "matrix");
  std::string input = "mm";
  for (std::size_t index = 0; index < layout.size(); ++index) {
    const auto &[op, dimensions] = layout[index];
    const std::string output = "layout_" + std::to_string(index);
    if (op == "Reshape") {
      const std::string target = "shape_" + std::to_string(index);
      AddShape(builder, target, dimensions);
      builder.MakeNode(op, {input, target}, {output}, "", "reshape");
    } else {
      NodeProto node = MakeNode(op.c_str(), {input}, {output}, "", "transpose");
      if (!dimensions.empty()) {
        AddAttribute<std::vector<int64_t>>(node, "perm", dimensions);
      }
      builder.MakeNode(op, {input}, {output}, "", "transpose", node.attribute());
    }
    input = output;
  }
  builder.MakeNode("BatchNormalization", {input, "scale", "bias", "mean", "variance"}, {"out"});
  builder.MakeOutput("out");
}

utils::RepeatedProtoField<AttributeProto> PermAttr(const std::vector<int64_t> &perm) {
  utils::RepeatedProtoField<AttributeProto> attributes;
  AttributeProto &attribute = attributes.add();
  attribute.set_name("perm");
  attribute.set_type(AttributeProto::AttributeType::INTS);
  for (int64_t value : perm) {
    attribute.ints().push_back(value);
  }
  return attributes;
}

utils::RepeatedProtoField<AttributeProto> IntAttr(const char *name, int64_t value) {
  utils::RepeatedProtoField<AttributeProto> attributes;
  AttributeProto &attribute = attributes.add();
  attribute.set_name(name);
  attribute.set_type(AttributeProto::AttributeType::INT);
  attribute.set_i(value);
  return attributes;
}

utils::RepeatedProtoField<AttributeProto> FloatAttr(const char *name, float value) {
  utils::RepeatedProtoField<AttributeProto> attributes;
  AttributeProto &attribute = attributes.add();
  attribute.set_name(name);
  attribute.set_type(AttributeProto::AttributeType::FLOAT);
  attribute.set_f(value);
  return attributes;
}

std::vector<int64_t> AttributeInts(const NodeProto &node, const char *name) {
  std::vector<int64_t> values;
  GetAttributeInts(node, name, values);
  return values;
}

const TensorProto *FindInitializer(const core::builder::GraphBuilder &builder,
                                   const std::string &name) {
  for (const TensorProto &initializer : builder.Initializers()) {
    if (initializer.name().value() == name) {
      return &initializer;
    }
  }
  return nullptr;
}

void SeedShape(core::builder::GraphBuilder &builder, const std::string &name,
               const std::vector<int64_t> &dims) {
  auto &shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
  shapes.Set(name,
             core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat, Shape(dims)));
}

void SetNodeDomain(core::builder::GraphBuilder &builder, std::size_t index,
                   const std::string &domain) {
  auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
  nodes[index].set_domain(domain);
}

void SetAttributeReference(NodeProto &node, const char *name, const char *reference) {
  AttributeProto &attribute = *node.add_attribute();
  attribute.set_name(name);
  attribute.set_type(AttributeProto::AttributeType::INT);
  attribute.set_ref_attr_name(reference);
}

void AddSubgraphReference(core::builder::GraphBuilder &builder, const std::string &attribute_name,
                          const std::string &subgraph_name, const std::string &output) {
  utils::RepeatedProtoField<AttributeProto> attributes;
  AttributeProto &attribute = attributes.add();
  attribute.set_name(attribute_name + "_ref");
  attribute.set_type(AttributeProto::AttributeType::STRING);
  attribute.set_s(subgraph_name);
  builder.MakeNode("SubgraphCarrier", {}, {output}, "", "", attributes);
}

void MakeGroupedMatMul(core::builder::GraphBuilder &builder, bool bias = false,
                       bool reverse_add = false,
                       core::symbolic::TensorType dtype = core::symbolic::TensorType::kFloat,
                       core::symbolic::TensorType itype = core::symbolic::TensorType::kInt64) {
  builder.MakeInput("x", dtype, Shape({2, 3}));
  builder.MakeInput("w", dtype, Shape({4, 3, 5}));
  builder.MakeInput("indices", itype, Shape({2, 2}));
  AddShape(builder, "unsqueeze_axes", {1, 2});
  AddShape(builder, "squeeze_axes", {2});
  builder.MakeNode("Unsqueeze", {"x", "unsqueeze_axes"}, {"xu"});
  builder.MakeNode("Gather", {"w", "indices"}, {"selected"});
  builder.MakeNode("MatMul", {"xu", "selected"}, {"mm"});
  builder.MakeNode("Squeeze", {"mm", "squeeze_axes"}, {"result"}, "", "squeeze");
  if (bias) {
    builder.MakeInput("bias", dtype, Shape({4, 5}));
    builder.MakeNode("Gather", {"bias", "indices"}, {"selected_bias"});
    builder.MakeNode("Add",
                     reverse_add ? std::vector<std::string>{"selected_bias", "result"}
                                 : std::vector<std::string>{"result", "selected_bias"},
                     {"out"}, "", "sum");
  }
  builder.MakeOutput(bias ? "out" : "result");
}

TEST(GroupedMatMulPattern, FusesSupportedTypesAndBothBiasOrders) {
  using core::symbolic::TensorType;
  for (const auto dtype :
       {TensorType::kFloat, TensorType::kDouble, TensorType::kFloat16, TensorType::kBfloat16}) {
    for (const auto itype : {TensorType::kInt32, TensorType::kInt64}) {
      for (int form = 0; form < 3; ++form) {
        core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 29}});
        MakeGroupedMatMul(builder, form != 0, form == 2, dtype, itype);
        if (form != 0) {
          auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
          nodes[5].set_doc_string("expert result");
        }
        core::builder::GraphGraph graph(builder);
        onnx_patterns::GroupedMatMulPattern pattern;
        EXPECT_EQ(pattern.Name(), "GroupedMatMul");
        EXPECT_EQ(pattern.FastOpType(), (std::set<std::string>{"Squeeze", "Concat", "Loop"}));
        const auto match = pattern.Match(graph, builder.Nodes()[3]);
        ASSERT_EQ(match.pattern, &pattern);
        EXPECT_EQ(match.insert_at, &builder.Nodes()[form == 0 ? 3 : 5]);
        const auto replacements = pattern.Apply(graph, match.nodes);
        ASSERT_EQ(replacements.size(), 4u);
        EXPECT_EQ(replacements[0].op_type().value(), "Less");
        EXPECT_EQ(replacements[1].op_type().value(), "Where");
        EXPECT_EQ(replacements[2].op_type().value(), "Add");
        const auto &fused = replacements[3];
        EXPECT_EQ(fused.op_type().value(), "GroupedMatMul");
        EXPECT_TRUE(fused.domain().value().empty());
        ASSERT_EQ(fused.input_size(), form == 0 ? 3 : 4);
        EXPECT_EQ(fused.input()[0].value(), "x");
        EXPECT_EQ(fused.input()[1].value(), "w");
        EXPECT_EQ(fused.input()[2], replacements[2].output()[0]);
        EXPECT_EQ(fused.output()[0].value(), form == 0 ? "result" : "out");
        if (form != 0) {
          EXPECT_EQ(fused.input()[3].value(), "bias");
          EXPECT_EQ(fused.doc_string().value(), "expert result");
        }
        const auto *zero = FindInitializer(builder, replacements[0].input()[1].value());
        const auto *groups = FindInitializer(builder, replacements[1].input()[1].value());
        ASSERT_NE(zero, nullptr);
        ASSERT_NE(groups, nullptr);
        EXPECT_EQ(zero->data_type(), core::symbolic::TensorTypeToDataType(itype));
        std::vector<int64_t> values;
        ASSERT_TRUE(ReadIntegerValues(*groups, values));
        EXPECT_EQ(values, (std::vector<int64_t>{4}));
        EXPECT_EQ(replacements[1].input()[2], replacements[0].input()[1]);
        EXPECT_EQ(replacements[2].input()[0].value(), "indices");
        EXPECT_EQ(replacements[2].input()[1], replacements[1].output()[0]);
      }
    }
  }
}

TEST(GroupedMatMulPattern, OptimizerRegistrationCleanupAndConvergence) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 29}});
  MakeGroupedMatMul(builder, true);
  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  patterns.push_back(onnx_patterns::CreatePattern("GroupedMatMul"));
  core::builder::GraphGraph graph(builder, std::move(patterns));
  EXPECT_FALSE(graph.Optimize().rewrites().empty());
  ASSERT_EQ(builder.Nodes().size(), 4u);
  const auto &fused = builder.Nodes()[3];
  EXPECT_EQ(fused.op_type().value(), "GroupedMatMul");
  EXPECT_EQ(fused.input_size(), 4);
  EXPECT_EQ(fused.output()[0].value(), "out");
  ASSERT_TRUE(builder.HasShape("out"));
  EXPECT_EQ(builder.GetShape("out").Shape(), Shape({2, 2, 5}));
  EXPECT_TRUE(graph.Optimize().rewrites().empty());
}

TEST(GroupedMatMulPattern, RejectsSharedExportedAndCapturedIntermediates) {
  for (const auto &value : {"xu", "selected", "mm"}) {
    for (int usage = 0; usage < 3; ++usage) {
      core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 29}});
      MakeGroupedMatMul(builder);
      if (usage == 0) {
        builder.MakeNode("Identity", {value}, {"other"});
      } else if (usage == 1) {
        builder.MakeOutput(value);
      } else {
        auto &subgraph = builder.MakeSubgraph("body");
        subgraph.MakeNode("Identity", {value}, {"captured"});
        subgraph.MakeOutput("captured");
        AddSubgraphReference(builder, "body", "body", "carrier");
      }
      core::builder::GraphGraph graph(builder);
      onnx_patterns::GroupedMatMulPattern pattern;
      EXPECT_EQ(pattern.Match(graph, builder.Nodes()[3]).pattern, nullptr) << value << usage;
    }
  }
}

TEST(GroupedMatMulPattern, KeepsSharedBiasAndResult) {
  for (const auto &value : {"selected_bias", "result"}) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 29}});
    MakeGroupedMatMul(builder, true);
    builder.MakeNode("Identity", {value}, {"other"});
    core::builder::GraphGraph graph(builder);
    onnx_patterns::GroupedMatMulPattern pattern;
    const auto match = pattern.Match(graph, builder.Nodes()[3]);
    ASSERT_EQ(match.pattern, &pattern);
    EXPECT_EQ(match.nodes[4], nullptr);
    EXPECT_EQ(match.nodes[5], nullptr);
    const auto replacements = pattern.Apply(graph, match.nodes);
    EXPECT_EQ(replacements[replacements.size() - 1].output()[0].value(), "result");
  }
}

TEST(GroupedMatMulPattern, RejectsOldOpsetsAndForeignDomains) {
  onnx_patterns::GroupedMatMulPattern pattern;
  core::builder::GraphBuilder old("old", SchemaLookup(), {{"", 28}});
  MakeGroupedMatMul(old);
  core::builder::GraphGraph old_graph(old);
  EXPECT_EQ(pattern.Match(old_graph, old.Nodes()[3]).pattern, nullptr);
  for (std::size_t index = 0; index < 4; ++index) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 29}});
    MakeGroupedMatMul(builder);
    SetNodeDomain(builder, index, "custom");
    core::builder::GraphGraph graph(builder);
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[3]).pattern, nullptr);
  }
}

TEST(GroupedMatMulPattern, RejectsIncompatibleMetadataAndAxes) {
  onnx_patterns::GroupedMatMulPattern pattern;
  for (int guard = 0; guard < 12; ++guard) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 29}});
    MakeGroupedMatMul(builder);
    auto &shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
    using core::symbolic::SymTensor;
    using core::symbolic::TensorType;
    if (guard == 0) {
      shapes.Set("x", SymTensor(nullptr, TensorType::kFloat, Shape({1, 3})));
    } else if (guard == 1) {
      shapes.Set("w", SymTensor(nullptr, TensorType::kFloat, Shape({4, 7, 5})));
    } else if (guard == 2) {
      shapes.Set("w", SymTensor(nullptr, TensorType::kFloat, Shape({0, 3, 5})));
    } else if (guard == 3) {
      shapes.Set("w",
                 SymTensor(nullptr, TensorType::kFloat,
                           SymbolicShape({core::symbolic::SymDim("G"), core::symbolic::SymDim(3),
                                          core::symbolic::SymDim(5)})));
    } else if (guard == 4) {
      shapes.Set("indices", SymTensor(nullptr, TensorType::kFloat, Shape({2, 2})));
    } else if (guard == 5) {
      shapes.Set("w", SymTensor(nullptr, TensorType::kDouble, Shape({4, 3, 5})));
    } else if (guard == 6) {
      shapes.Set("x", SymTensor(nullptr, TensorType::kUndefined, Shape({2, 3})));
    } else if (guard == 7) {
      AddShape(builder, "bad_axes", {1});
      auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
      *nodes[3].mutable_input(1) = utils::String("bad_axes");
    } else if (guard == 8) {
      shapes.Set("indices", SymTensor(nullptr, TensorType::kInt32, Shape({2, 2})));
      shapes.Set("w", SymTensor(nullptr, TensorType::kFloat, Shape({int64_t{1} << 32, 3, 5})));
    } else if (guard == 9) {
      const auto unknown = core::symbolic::SymDim("");
      shapes.Set("x", SymTensor(nullptr, TensorType::kFloat,
                                SymbolicShape({unknown, core::symbolic::SymDim(3)})));
      shapes.Set("indices", SymTensor(nullptr, TensorType::kInt64,
                                      SymbolicShape({unknown, core::symbolic::SymDim(2)})));
    } else {
      if (guard == 10) {
        builder.MakeInitializer(MakeInitializer<int64_t>("bad_axes", {}, {2}));
      } else {
        builder.MakeInput("bad_axes", TensorType::kInt64, Shape({1}));
      }
      auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
      *nodes[3].mutable_input(1) = utils::String("bad_axes");
    }
    core::builder::GraphGraph graph(builder);
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[3]).pattern, nullptr) << guard;
  }
}

TEST(GroupedMatMulPattern, RejectsParameterizedGatherAxes) {
  onnx_patterns::GroupedMatMulPattern pattern;
  for (bool bias : {false, true}) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 29}});
    MakeGroupedMatMul(builder, bias);
    auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
    SetAttributeReference(nodes[bias ? 4 : 1], "axis", "axis");
    core::builder::GraphGraph graph(builder);
    const auto match = pattern.Match(graph, builder.Nodes()[3]);
    if (bias) {
      ASSERT_EQ(match.pattern, &pattern);
      EXPECT_EQ(match.nodes[4], nullptr);
      EXPECT_EQ(match.nodes[5], nullptr);
    } else {
      EXPECT_EQ(match.pattern, nullptr);
    }
  }
}

TEST(GroupedMatMulPattern, RejectsOverloadedBatchedOperators) {
  onnx_patterns::GroupedMatMulPattern pattern;
  for (std::size_t index = 0; index < 4; ++index) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 29}});
    MakeGroupedMatMul(builder);
    auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
    nodes[index].set_overload("model_local");
    core::builder::GraphGraph graph(builder);
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[3]).pattern, nullptr) << index;
  }
  for (std::size_t index : {4u, 5u}) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 29}});
    MakeGroupedMatMul(builder, true);
    auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
    nodes[index].set_overload("model_local");
    core::builder::GraphGraph graph(builder);
    const auto match = pattern.Match(graph, builder.Nodes()[3]);
    ASSERT_EQ(match.pattern, &pattern);
    EXPECT_EQ(match.nodes[4], nullptr);
    EXPECT_EQ(match.nodes[5], nullptr);
  }
}

TEST(GroupedMatMulPattern, ValidatesDirectApplyCalls) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 29}});
  MakeGroupedMatMul(builder);
  core::builder::GraphGraph graph(builder);
  onnx_patterns::GroupedMatMulPattern pattern;
  EXPECT_THROW(pattern.Apply(graph, {}), core::builder::BuilderError);
  auto match = pattern.Match(graph, builder.Nodes()[3]);
  ASSERT_EQ(match.pattern, &pattern);
  std::swap(match.nodes[1], match.nodes[2]);
  EXPECT_THROW(pattern.Apply(graph, match.nodes), core::builder::BuilderError);
}

TEST(GroupedMatMulPattern, SupportsSymbolicTokensAndNegativeAxes) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 29}});
  MakeGroupedMatMul(builder);
  auto &shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
  using core::symbolic::SymDim;
  using core::symbolic::SymTensor;
  using core::symbolic::TensorType;
  shapes.Set("x",
             SymTensor(nullptr, TensorType::kFloat, SymbolicShape({SymDim("M"), SymDim("K")})));
  shapes.Set("w", SymTensor(nullptr, TensorType::kFloat,
                            SymbolicShape({SymDim(4), SymDim("K"), SymDim("N")})));
  shapes.Set("indices",
             SymTensor(nullptr, TensorType::kInt64, SymbolicShape({SymDim("M"), SymDim("S")})));
  AddShape(builder, "negative_unsqueeze", {-2, -3});
  AddShape(builder, "negative_squeeze", {-2});
  auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
  *nodes[0].mutable_input(1) = utils::String("negative_unsqueeze");
  *nodes[3].mutable_input(1) = utils::String("negative_squeeze");
  core::builder::GraphGraph graph(builder);
  onnx_patterns::GroupedMatMulPattern pattern;
  EXPECT_EQ(pattern.Match(graph, builder.Nodes()[3]).pattern, &pattern);
}

TEST(GroupedMatMulPattern, DoesNotAbsorbIncompatibleBias) {
  for (int guard = 0; guard < 5; ++guard) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 29}});
    MakeGroupedMatMul(builder, true);
    auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
    auto &shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
    using core::symbolic::SymTensor;
    using core::symbolic::TensorType;
    if (guard == 0) {
      nodes[4].set_domain("custom");
    } else if (guard == 1) {
      nodes[5].set_domain("custom");
    } else if (guard == 2) {
      shapes.Set("bias", SymTensor(nullptr, TensorType::kFloat, Shape({1, 5})));
    } else if (guard == 3) {
      shapes.Set("bias", SymTensor(nullptr, TensorType::kDouble, Shape({4, 5})));
    } else {
      builder.MakeInput("other_indices", TensorType::kInt64, Shape({2, 2}));
      *nodes[4].mutable_input(1) = utils::String("other_indices");
    }
    core::builder::GraphGraph graph(builder);
    onnx_patterns::GroupedMatMulPattern pattern;
    const auto match = pattern.Match(graph, builder.Nodes()[3]);
    ASSERT_EQ(match.pattern, &pattern);
    EXPECT_EQ(match.nodes[4], nullptr) << guard;
    EXPECT_EQ(match.nodes[5], nullptr) << guard;
  }
}

TEST(MatMulAddPattern, FusesMatMulAddAndRejectsSharedMatMulOutput) {
  core::builder::GraphBuilder builder("positive", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  builder.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 4}));
  builder.MakeInput("bias", core::symbolic::TensorType::kFloat, Shape({4}));
  builder.MakeNode("MatMul", {"x", "w"}, {"mm"}, "", "mm");
  builder.MakeNode("Add", {"mm", "bias"}, {"out"}, "", "add");
  core::builder::GraphGraph graph(builder);
  onnx_patterns::MatMulAddPattern pattern;
  const core::builder::MatchResult match = pattern.Match(graph, builder.Nodes()[0]);
  ASSERT_EQ(match.pattern, &pattern);
  EXPECT_EQ(match.insert_at, &builder.Nodes()[1]);
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 1u);
  EXPECT_EQ(replacements[0].op_type().value(), "Gemm");
  EXPECT_EQ(replacements[0].name().value(), "MatMulAddPattern--mm");
  EXPECT_EQ(replacements[0].input()[0].value(), "x");
  EXPECT_EQ(replacements[0].input()[1].value(), "w");
  EXPECT_EQ(replacements[0].input()[2].value(), "bias");
  EXPECT_EQ(replacements[0].output()[0].value(), "out");

  core::builder::GraphBuilder rejected("rejected", SchemaLookup(), {{"", 28}});
  rejected.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  rejected.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 4}));
  rejected.MakeInput("bias", core::symbolic::TensorType::kFloat, Shape({4}));
  rejected.MakeNode("MatMul", {"x", "w"}, {"mm"});
  rejected.MakeNode("Add", {"mm", "bias"}, {"out"});
  rejected.MakeNode("Identity", {"mm"}, {"other"});
  core::builder::GraphGraph rejected_graph(rejected);
  EXPECT_EQ(pattern.Match(rejected_graph, rejected.Nodes()[0]).pattern, nullptr);
}

TEST(MatMulAddPattern, HigherRanksRemainOptInAcrossTypesAndBiasLayouts) {
  for (const auto type :
       {core::symbolic::TensorType::kFloat, core::symbolic::TensorType::kDouble,
        core::symbolic::TensorType::kFloat16, core::symbolic::TensorType::kBfloat16}) {
    for (const auto &dimensions :
         {std::vector<int64_t>{2, 3, 4}, std::vector<int64_t>{2, 2, 3, 4}}) {
      for (bool full_bias : {false, true}) {
        SCOPED_TRACE(static_cast<int>(type));
        SCOPED_TRACE(dimensions.size());
        SCOPED_TRACE(full_bias);
        core::builder::GraphBuilder builder("higher_rank", SchemaLookup(), {{"", 28}});
        auto output_shape = dimensions;
        output_shape.at(output_shape.size() - 1) = 5;
        builder.MakeInput("x", type, Shape(dimensions));
        builder.MakeInput("w", type, Shape({4, 5}));
        builder.MakeInput("bias", type, Shape(full_bias ? output_shape : std::vector<int64_t>{5}));
        builder.MakeNode("MatMul", {"x", "w"}, {"mm"});
        builder.MakeNode("Add", {"bias", "mm"}, {"out"});
        builder.MakeOutput("out");
        const auto before = builder.ToModel().SerializeAsString();
        core::builder::GraphGraph graph(builder);
        auto standard = onnx_patterns::CreatePattern("MatMulAdd");
        EXPECT_EQ(standard->Match(graph, builder.Nodes()[0]).pattern, nullptr);
        EXPECT_EQ(builder.ToModel().SerializeAsString(), before);
        onnx_patterns::MatMulAddPattern opt_in(2, true);
        const auto match = opt_in.Match(graph, builder.Nodes()[0]);
        ASSERT_EQ(match.pattern, &opt_in);
        const auto replacements = opt_in.Apply(graph, match.nodes);
        ASSERT_EQ(replacements.size(), full_bias ? 4u : 3u);
        EXPECT_EQ(replacements[0].op_type(), "Reshape");
        const auto &gemm = replacements[replacements.size() - 2];
        EXPECT_EQ(gemm.op_type(), "Gemm");
        EXPECT_EQ(gemm.input()[1], "w");
        EXPECT_EQ(gemm.input()[2] == "bias", !full_bias);
        EXPECT_EQ(replacements[replacements.size() - 1].op_type(), "Reshape");
        EXPECT_EQ(replacements[replacements.size() - 1].output()[0], "out");
      }
    }
  }
}

TEST(MatMulAddPattern, OptInRejectsPartialBroadcastsAndBatchedWeightsWithoutMutation) {
  const std::vector<std::vector<int64_t>> biases = {{1, 1, 5}, {3, 5}, {2, 1, 5}, {}, {1}};
  for (std::size_t layout = 0; layout <= biases.size(); ++layout) {
    SCOPED_TRACE(layout);
    core::builder::GraphBuilder builder("unsupported", SchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3, 4}));
    builder.MakeInput("w", core::symbolic::TensorType::kFloat,
                      Shape(layout == biases.size() ? std::vector<int64_t>{2, 4, 5}
                                                    : std::vector<int64_t>{4, 5}));
    builder.MakeInput("bias", core::symbolic::TensorType::kFloat,
                      Shape(layout == biases.size() ? std::vector<int64_t>{5} : biases[layout]));
    builder.MakeNode("MatMul", {"x", "w"}, {"mm"});
    builder.MakeNode("Add", {"mm", "bias"}, {"out"});
    builder.MakeOutput("out");
    const auto before = builder.ToModel().SerializeAsString();
    core::builder::GraphGraph graph(builder);
    onnx_patterns::MatMulAddPattern opt_in(2, true);
    EXPECT_EQ(opt_in.Match(graph, builder.Nodes()[0]).pattern, nullptr);
    EXPECT_THROW(opt_in.Apply(graph, {&builder.Nodes()[0], &builder.Nodes()[1]}),
                 core::builder::BuilderError);
    EXPECT_EQ(builder.ToModel().SerializeAsString(), before);
  }
}

TEST(MatMulAddPattern, StandardFactoryLeavesDynamicOldOpsetsAndEmptyShapesUnchanged) {
  for (int layout = 0; layout < 4; ++layout) {
    SCOPED_TRACE(layout);
    core::builder::GraphBuilder builder("default_safety", SchemaLookup(), {{"", 13}});
    const auto input_shape =
        layout == 0 ? SymbolicShape({core::symbolic::SymDim("batch"), core::symbolic::SymDim(3),
                                     core::symbolic::SymDim(4)})
                    : Shape(layout == 1   ? std::vector<int64_t>{2, 0, 4}
                            : layout == 2 ? std::vector<int64_t>{2, 3, 0}
                                          : std::vector<int64_t>{2, 3, 4});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, input_shape);
    builder.MakeInput("w", core::symbolic::TensorType::kFloat,
                      Shape({layout == 2 ? 0 : 4, layout == 3 ? 0 : 5}));
    builder.MakeInput("bias", core::symbolic::TensorType::kFloat, Shape({layout == 3 ? 0 : 5}));
    builder.MakeNode("MatMul", {"x", "w"}, {"mm"});
    builder.MakeNode("Add", {"mm", "bias"}, {"out"});
    builder.MakeOutput("out");
    const auto before = builder.ToModel().SerializeAsString();
    std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
    patterns.push_back(onnx_patterns::CreatePattern("MatMulAdd"));
    core::builder::GraphGraph graph(builder, std::move(patterns));
    core::builder::ConstantFoldingOptions folding;
    folding.enabled = false;
    EXPECT_TRUE(graph.Optimize(4, nullptr, folding).rewrites().empty());
    EXPECT_EQ(builder.ToModel().SerializeAsString(), before);
  }
}

TEST(MatMulAddPattern, OptInPreservesSharedExportedAndCapturedHigherRankResults) {
  for (int use = 0; use < 3; ++use) {
    SCOPED_TRACE(use);
    core::builder::GraphBuilder builder("private_result", SchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3, 4}));
    builder.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({4, 5}));
    builder.MakeInput("bias", core::symbolic::TensorType::kFloat, Shape({5}));
    builder.MakeNode("MatMul", {"x", "w"}, {"mm"});
    builder.MakeNode("Add", {"mm", "bias"}, {"out"});
    builder.MakeOutput("out");
    if (use == 0) {
      builder.MakeNode("Identity", {"mm"}, {"other"});
      builder.MakeOutput("other");
    } else if (use == 1) {
      builder.MakeOutput("mm");
    } else {
      auto &body = builder.MakeSubgraph("body");
      body.MakeNode("Identity", {"mm"}, {"body_out"});
      body.MakeOutput("body_out");
      AddSubgraphReference(builder, "body", "body", "body_result");
      builder.MakeOutput("body_result", core::symbolic::TensorType::kFloat, Shape({2, 3, 5}));
    }
    const auto before = builder.ToModel().SerializeAsString();
    std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
    patterns.push_back(std::make_unique<onnx_patterns::MatMulAddPattern>(2, true));
    core::builder::GraphGraph graph(builder, std::move(patterns));
    core::builder::ConstantFoldingOptions folding;
    folding.enabled = false;
    EXPECT_TRUE(graph.Optimize(4, nullptr, folding).rewrites().empty());
    EXPECT_EQ(builder.ToModel().SerializeAsString(), before);
  }
}

TEST(MatMulAddPattern, RejectsHigherRankTransposedGemmFusion) {
  onnx_shapes::RegisterShapeFunctions();
  core::builder::GraphBuilder builder("gemm29", SchemaLookup(), {{"", 29}});
  builder.MakeInput("A", core::symbolic::TensorType::kFloat, Shape({2, 5, 3}));
  builder.MakeInput("B", core::symbolic::TensorType::kFloat, Shape({5, 7}));
  builder.MakeInput("bias", core::symbolic::TensorType::kFloat, Shape({7}));
  builder.MakeNode("Gemm", {"A", "B"}, {"gemm"}, "", "", IntAttr("transA", 1));
  builder.MakeNode("Add", {"gemm", "bias"}, {"out"});
  builder.MakeOutput("out");
  ASSERT_EQ(builder.GetShape("gemm").Shape(), Shape({2, 3, 7}));
  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  patterns.push_back(std::make_unique<onnx_patterns::MatMulAddPattern>(2, true));
  core::builder::GraphGraph graph(builder, std::move(patterns));
  core::builder::ConstantFoldingOptions folding;
  folding.enabled = false;
  EXPECT_TRUE(graph.Optimize(4, nullptr, folding).rewrites().empty());
  ASSERT_EQ(builder.Nodes().size(), 2u);
  EXPECT_EQ(builder.Nodes()[0].op_type(), "Gemm");
  EXPECT_EQ(builder.Nodes()[0].input(0), "A");
  EXPECT_EQ(GetAttributeOr<int64_t>(builder.Nodes()[0], "transA", 0), 1);
  EXPECT_EQ(builder.Nodes()[1].op_type(), "Add");
}

TEST(GemmSumFusionPattern, UsesStandardBiasAndRejectsExistingBias) {
  core::builder::GraphBuilder builder("positive", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  builder.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 4}));
  builder.MakeInput("sum", core::symbolic::TensorType::kFloat, Shape({4}));
  builder.MakeNode("Gemm", {"x", "w"}, {"gemm"}, "", "gemm", FloatAttr("beta", 0.5F));
  builder.MakeNode("Sum", {"sum", "gemm"}, {"out"});
  SeedShape(builder, "gemm", {2, 4});
  core::builder::GraphGraph graph(builder);
  onnx_patterns::GemmSumFusionPattern pattern;
  const auto match = pattern.Match(graph, builder.Nodes()[1]);
  ASSERT_EQ(match.pattern, &pattern);
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 1u);
  EXPECT_EQ(replacements[0].op_type().value(), "Gemm");
  EXPECT_EQ(replacements[0].input()[2].value(), "sum");
  EXPECT_EQ(GetAttributeOr<float>(replacements[0], "beta", 1.0F), 1.0F);

  core::builder::GraphBuilder rejected("rejected", SchemaLookup(), {{"", 28}});
  rejected.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  rejected.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 4}));
  rejected.MakeInput("bias", core::symbolic::TensorType::kFloat, Shape({4}));
  rejected.MakeInput("sum", core::symbolic::TensorType::kFloat, Shape({4}));
  rejected.MakeNode("Gemm", {"x", "w", "bias"}, {"gemm"});
  rejected.MakeNode("Sum", {"gemm", "sum"}, {"out"});
  SeedShape(rejected, "gemm", {2, 4});
  core::builder::GraphGraph rejected_graph(rejected);
  EXPECT_EQ(pattern.Match(rejected_graph, rejected.Nodes()[1]).pattern, nullptr);
}

TEST(GemmTransposePattern, AbsorbsEitherOrBothInputsAndTogglesFlags) {
  onnx_patterns::GemmTransposePattern pattern;
  for (int sides = 1; sides <= 3; ++sides) {
    for (int flags = 0; flags < 4; ++flags) {
      for (bool constant : {false, true}) {
        SCOPED_TRACE(std::to_string(sides) + ":" + std::to_string(flags) + ":" +
                     std::to_string(constant));
        core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
        const int64_t trans_a = flags & 1;
        const int64_t trans_b = (flags >> 1) & 1;
        const std::vector<int64_t> left_shape = ((sides & 1) != 0) != (trans_a != 0)
                                                    ? std::vector<int64_t>{3, 2}
                                                    : std::vector<int64_t>{2, 3};
        const std::vector<int64_t> right_shape = ((sides & 2) != 0) != (trans_b != 0)
                                                     ? std::vector<int64_t>{4, 3}
                                                     : std::vector<int64_t>{3, 4};
        if (constant) {
          AddFloat(builder, "x", left_shape, std::vector<float>(6, 1.0F));
          AddFloat(builder, "w", right_shape, std::vector<float>(12, 1.0F));
        } else {
          builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape(left_shape));
          builder.MakeInput("w", core::symbolic::TensorType::kFloat, Shape(right_shape));
        }
        builder.MakeInput("bias", core::symbolic::TensorType::kFloat, Shape({4}));
        if (sides & 1)
          builder.MakeNode("Transpose", {"x"}, {"xt"}, "", "", PermAttr({1, 0}));
        if (sides & 2)
          builder.MakeNode("Transpose", {"w"}, {"wt"}, "", "", PermAttr({1, 0}));
        auto attributes = FloatAttr("alpha", 2.0F);
        attributes.add() = FloatAttr("beta", 0.5F)[0];
        attributes.add() = IntAttr("transA", trans_a)[0];
        attributes.add() = IntAttr("transB", trans_b)[0];
        builder.MakeNode("Gemm", {sides & 1 ? "xt" : "x", sides & 2 ? "wt" : "w", "bias"}, {"out"},
                         "", "gemm", attributes);
        core::builder::GraphGraph graph(builder);
        const auto &candidate = builder.Nodes()[builder.Nodes().size() - 1];
        const auto match = pattern.Match(graph, candidate);
        ASSERT_EQ(match.pattern, &pattern) << match.ToString();
        onnx_patterns::TransposeMatMulPattern transpose_matmul;
        EXPECT_EQ(transpose_matmul.Match(graph, candidate).pattern, &transpose_matmul);
        const auto replacements = pattern.Apply(graph, match.nodes);
        ASSERT_EQ(replacements.size(), 1u);
        const auto &gemm = replacements[0];
        EXPECT_EQ(gemm.op_type().value(), "Gemm");
        EXPECT_EQ(gemm.input()[0].value(), "x");
        EXPECT_EQ(gemm.input()[1].value(), "w");
        EXPECT_EQ(gemm.input()[2].value(), "bias");
        EXPECT_EQ(gemm.output()[0].value(), "out");
        EXPECT_EQ(GetAttributeOr<int64_t>(gemm, "transA", -1), trans_a ^ (sides & 1));
        EXPECT_EQ(GetAttributeOr<int64_t>(gemm, "transB", -1), trans_b ^ ((sides >> 1) & 1));
        EXPECT_FLOAT_EQ(GetAttributeOr<float>(gemm, "alpha", 1.0F), 2.0F);
        EXPECT_FLOAT_EQ(GetAttributeOr<float>(gemm, "beta", 1.0F), 0.5F);
      }
    }
  }
}

TEST(GemmTransposePattern, RejectsMissingTransposeAndUnsafeApply) {
  onnx_patterns::GemmTransposePattern pattern;
  core::builder::GraphBuilder rejected("rejected", SchemaLookup(), {{"", 28}});
  rejected.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  AddFloat(rejected, "w", {3, 4}, std::vector<float>(12, 1.0F));
  rejected.MakeNode("Gemm", {"x", "w"}, {"out"});
  core::builder::GraphGraph rejected_graph(rejected);
  EXPECT_EQ(pattern.Match(rejected_graph, rejected.Nodes()[0]).pattern, nullptr);
  EXPECT_THROW(pattern.Apply(rejected_graph, {&rejected.Nodes()[0]}), core::builder::BuilderError);
}

TEST(GemmTransposePattern, TogglesNonzeroFlagsWithoutIntegerOverflow) {
  for (int64_t flag :
       {int64_t{2}, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()}) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
    builder.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 4}));
    builder.MakeNode("Transpose", {"x"}, {"xt"}, "", "", PermAttr({1, 0}));
    builder.MakeNode("Transpose", {"w"}, {"wt"}, "", "", PermAttr({1, 0}));
    auto attributes = IntAttr("transA", flag);
    attributes.add() = IntAttr("transB", flag)[0];
    builder.MakeNode("Gemm", {"xt", "wt"}, {"out"}, "", "", attributes);
    core::builder::GraphGraph graph(builder);
    onnx_patterns::GemmTransposePattern pattern;
    const auto match = pattern.Match(graph, builder.Nodes()[2]);
    ASSERT_EQ(match.pattern, &pattern);
    const auto replacements = pattern.Apply(graph, match.nodes);
    ASSERT_EQ(replacements.size(), 1u);
    EXPECT_EQ(GetAttributeOr<int64_t>(replacements[0], "transA", -1), 0);
    EXPECT_EQ(GetAttributeOr<int64_t>(replacements[0], "transB", -1), 0);
  }
}

TEST(GemmTransposePattern, ConvergesWithTransposeMatMulWithoutConstantFolding) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  builder.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({4, 3}));
  builder.MakeNode("Transpose", {"w"}, {"wt"});
  builder.MakeNode("Gemm", {"x", "wt"}, {"out"}, "", "gemm");
  builder.MakeOutput("out", core::symbolic::TensorType::kFloat, Shape({2, 4}));
  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  patterns.push_back(onnx_patterns::CreatePattern("GemmTranspose"));
  patterns.push_back(onnx_patterns::CreatePattern("TransposeMatMul"));
  core::builder::GraphGraph graph(builder, std::move(patterns));
  core::builder::ConstantFoldingOptions folding;
  folding.enabled = false;
  EXPECT_EQ(graph.Optimize(4, nullptr, folding).rewrites().size(), 1u);
  ASSERT_EQ(builder.Nodes().size(), 1u);
  EXPECT_EQ(builder.Nodes()[0].op_type().value(), "Gemm");
  EXPECT_EQ(GetAttributeOr<int64_t>(builder.Nodes()[0], "transB", -1), 1);
  EXPECT_EQ(builder.Nodes()[0].input()[1].value(), "w");
  EXPECT_EQ(builder.Nodes()[0].output()[0].value(), "out");
  EXPECT_TRUE(graph.Optimize(4, nullptr, folding).rewrites().empty());
}

TEST(GemmTransposePattern, PreservesSharedExportedAndCapturedTransposes) {
  for (int usage = 0; usage < 3; ++usage) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
    builder.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({4, 3}));
    builder.MakeNode("Transpose", {"w"}, {"wt"}, "", "", PermAttr({1, 0}));
    builder.MakeNode("Gemm", {"x", "wt"}, {"out"});
    if (usage == 0) {
      builder.MakeNode("Identity", {"wt"}, {"other"});
    } else if (usage == 1) {
      builder.MakeOutput("wt");
    } else {
      auto &subgraph = builder.MakeSubgraph("body");
      subgraph.MakeNode("Identity", {"wt"}, {"captured"});
      subgraph.MakeOutput("captured");
      AddSubgraphReference(builder, "body", "body", "carrier");
    }
    core::builder::GraphGraph graph(builder);
    onnx_patterns::GemmTransposePattern pattern;
    const auto match = pattern.Match(graph, builder.Nodes()[1]);
    ASSERT_EQ(match.pattern, &pattern);
    const auto replacements = pattern.Apply(graph, match.nodes);
    ASSERT_EQ(replacements.size(), 2u);
    EXPECT_EQ(replacements[0].op_type().value(), "Gemm");
    EXPECT_EQ(replacements[0].input()[1].value(), "w");
    EXPECT_TRUE(replacements[1].Equals(builder.Nodes()[0]));
  }
}

TEST(GemmTransposePattern, RetainsAliasedTransposeProducerOnlyOnce) {
  for (const auto *name : {"GemmTranspose", "TransposeMatMul"}) {
    SCOPED_TRACE(name);
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 2}));
    builder.MakeNode("Transpose", {"x"}, {"xt"}, "", "", PermAttr({1, 0}));
    builder.MakeNode("Gemm", {"xt", "xt"}, {"out"});
    builder.MakeOutput("xt");
    builder.MakeOutput("out");
    std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
    patterns.push_back(onnx_patterns::CreatePattern(name));
    core::builder::GraphGraph graph(builder, std::move(patterns));
    ASSERT_FALSE(graph.Optimize().rewrites().empty());
    ASSERT_EQ(builder.Nodes().size(), 2u);
    for (const auto &node : builder.Nodes()) {
      if (node.op_type() == "Transpose") {
        EXPECT_EQ(node.output(0), "xt");
      } else {
        EXPECT_EQ(node.op_type(), "Gemm");
        EXPECT_EQ(node.input(0), "x");
        EXPECT_EQ(node.input(1), "x");
        EXPECT_EQ(node.output(0), "out");
        EXPECT_EQ(GetAttributeOr<int64_t>(node, "transA", 0), 1);
        EXPECT_EQ(GetAttributeOr<int64_t>(node, "transB", 0), 1);
      }
    }
    EXPECT_EQ(builder.Outputs()[0].name(), "xt");
    EXPECT_EQ(builder.Outputs()[1].name(), "out");
    EXPECT_TRUE(graph.Optimize().rewrites().empty());
  }
}

TEST(GemmTransposePattern, PreservesLegacyBroadcastWithDynamicInputs) {
  for (const auto *name : {"GemmTranspose", "TransposeMatMul"}) {
    for (const int broadcast : {0, 1}) {
      SCOPED_TRACE(std::string(name) + ":" + std::to_string(broadcast));
      core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 6}});
      builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({3, 2}));
      builder.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({4, 3}));
      builder.MakeInput("bias", core::symbolic::TensorType::kFloat,
                        broadcast ? Shape({4}) : Shape({2, 4}));
      builder.MakeNode("Transpose", {"x"}, {"xt"}, "", "", PermAttr({1, 0}));
      builder.MakeNode("Transpose", {"w"}, {"wt"}, "", "", PermAttr({1, 0}));
      auto attributes = IntAttr("broadcast", broadcast);
      attributes.add() = FloatAttr("alpha", 2.0F)[0];
      attributes.add() = FloatAttr("beta", 0.5F)[0];
      builder.MakeNode("Gemm", {"xt", "wt", "bias"}, {"out"}, "", "", attributes);
      builder.MakeOutput("out");
      std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
      patterns.push_back(onnx_patterns::CreatePattern(name));
      core::builder::GraphGraph graph(builder, std::move(patterns));
      ASSERT_FALSE(graph.Optimize().rewrites().empty());
      ASSERT_EQ(builder.Nodes().size(), 1u);
      const auto &gemm = builder.Nodes()[0];
      EXPECT_EQ(gemm.op_type(), "Gemm");
      EXPECT_EQ(gemm.input(0), "x");
      EXPECT_EQ(gemm.input(1), "w");
      EXPECT_EQ(gemm.input(2), "bias");
      EXPECT_EQ(gemm.output(0), "out");
      EXPECT_EQ(GetAttributeOr<int64_t>(gemm, "broadcast", -1), broadcast);
      EXPECT_EQ(GetAttributeOr<int64_t>(gemm, "transA", 0), 1);
      EXPECT_EQ(GetAttributeOr<int64_t>(gemm, "transB", 0), 1);
      EXPECT_FLOAT_EQ(GetAttributeOr<float>(gemm, "alpha", 1.0F), 2.0F);
      EXPECT_FLOAT_EQ(GetAttributeOr<float>(gemm, "beta", 1.0F), 0.5F);
      EXPECT_EQ(builder.OpsetVersion(""), 6);
      EXPECT_TRUE(graph.Optimize().rewrites().empty());
    }
  }
}

TEST(GemmTransposePattern, RejectsInvalidPermutationAndForeignDomains) {
  for (int variant = 0; variant < 4; ++variant) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
    builder.MakeInput("w", core::symbolic::TensorType::kFloat,
                      variant == 0 ? Shape({3, 4}) : Shape({4, 3}));
    builder.MakeNode(
        "Transpose", {"w"}, {"wt"}, "", "",
        PermAttr(variant == 0 ? std::vector<int64_t>{0, 1} : std::vector<int64_t>{1, 0}));
    builder.MakeNode(variant == 3 ? "MatMul" : "Gemm", {"x", "wt"}, {"out"});
    if (variant == 1)
      SetNodeDomain(builder, 0, "custom.domain");
    else if (variant == 2)
      SetNodeDomain(builder, 1, "custom.domain");
    core::builder::GraphGraph graph(builder);
    onnx_patterns::GemmTransposePattern pattern;
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[1]).pattern, nullptr);
    EXPECT_THROW(pattern.Apply(graph, {nullptr, &builder.Nodes()[0], &builder.Nodes()[1]}),
                 core::builder::BuilderError);
  }
}

AttributeProto &MutableAttribute(NodeProto &node, const char *name) {
  for (auto &attribute : node.ref_attribute()) {
    if (attribute.name() == name)
      return attribute;
  }
  throw std::out_of_range("Missing test attribute: " + std::string(name));
}

void MakeGemmOutputTranspose(core::builder::GraphBuilder &builder, int flags = 0,
                             bool constant = false, bool default_perm = false) {
  const std::vector<int64_t> left_shape =
      flags & 1 ? std::vector<int64_t>{3, 2} : std::vector<int64_t>{2, 3};
  const std::vector<int64_t> right_shape =
      flags & 2 ? std::vector<int64_t>{4, 3} : std::vector<int64_t>{3, 4};
  if (constant) {
    AddFloat(builder, "x", left_shape, std::vector<float>(6, 1));
    AddFloat(builder, "w", right_shape, std::vector<float>(12, 1));
  } else {
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape(left_shape));
    builder.MakeInput("w", core::symbolic::TensorType::kFloat, Shape(right_shape));
  }
  auto attributes = FloatAttr("alpha", 2.5F);
  attributes.add() = FloatAttr("beta", 0.75F)[0];
  attributes.add() = IntAttr("transA", flags & 1)[0];
  attributes.add() = IntAttr("transB", (flags >> 1) & 1)[0];
  builder.MakeNode("Gemm", {"x", "w"}, {"gemm"}, "", "product", attributes);
  builder.MakeNode("Transpose", {"gemm"}, {"out"}, "", "final",
                   default_perm ? utils::RepeatedProtoField<AttributeProto>{} : PermAttr({1, 0}));
  builder.MakeOutput("out");
}

TEST(GemmOutputTransposePattern, SwapsOperandsFlagsAndPreservesCoefficients) {
  onnx_patterns::GemmOutputTransposePattern pattern;
  for (int flags = 0; flags < 4; ++flags) {
    for (bool constant : {false, true}) {
      for (bool default_perm : {false, true}) {
        SCOPED_TRACE(std::to_string(flags) + ":" + std::to_string(constant) + ":" +
                     std::to_string(default_perm));
        core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 11}});
        MakeGemmOutputTranspose(builder, flags, constant, default_perm);
        core::builder::GraphGraph graph(builder);
        const auto match = pattern.Match(graph, builder.Nodes()[1]);
        ASSERT_EQ(match.pattern, &pattern) << match.ToString();
        EXPECT_EQ(match.insert_at, &builder.Nodes()[1]);
        const auto replacements = pattern.Apply(graph, match.nodes);
        ASSERT_EQ(replacements.size(), 1u);
        const auto &gemm = replacements[0];
        EXPECT_EQ(gemm.op_type(), "Gemm");
        EXPECT_TRUE(gemm.domain().empty());
        ASSERT_EQ(gemm.input_size(), 2);
        EXPECT_EQ(gemm.input(0), "w");
        EXPECT_EQ(gemm.input(1), "x");
        ASSERT_EQ(gemm.output_size(), 1);
        EXPECT_EQ(gemm.output(0), "out");
        EXPECT_EQ(GetAttributeOr<int64_t>(gemm, "transA", -1), 1 - ((flags >> 1) & 1));
        EXPECT_EQ(GetAttributeOr<int64_t>(gemm, "transB", -1), 1 - (flags & 1));
        EXPECT_FLOAT_EQ(GetAttributeOr<float>(gemm, "alpha", 1), 2.5F);
        EXPECT_FLOAT_EQ(GetAttributeOr<float>(gemm, "beta", 1), 0.75F);
      }
    }
  }
}

TEST(GemmOutputTransposePattern, SupportsSymbolicShapesAndDefaultAttributes) {
  using core::symbolic::SymDim;
  for (bool empty_bias : {false, true}) {
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 13}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat,
                      SymbolicShape({SymDim("M"), SymDim("K")}));
    builder.MakeInput("w", core::symbolic::TensorType::kFloat,
                      SymbolicShape({SymDim("K"), SymDim("N")}));
    builder.MakeNode("Gemm",
                     empty_bias ? std::vector<std::string>{"x", "w", ""}
                                : std::vector<std::string>{"x", "w"},
                     {"gemm"});
    builder.MakeNode("Transpose", {"gemm"}, {"out"});
    builder.MakeOutput("out");
    onnx_patterns::RegisterPatterns();
    const auto names = core::builder::RegisteredPatternSets().at("L2");
    EXPECT_NE(std::find(names.begin(), names.end(), "GemmOutputTranspose"), names.end());
    std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
    patterns.push_back(onnx_patterns::CreatePattern("GemmOutputTranspose"));
    core::builder::GraphGraph graph(builder, std::move(patterns));
    core::builder::ConstantFoldingOptions folding;
    folding.enabled = false;
    EXPECT_EQ(graph.Optimize(4, nullptr, folding).rewrites().size(), 1u);
    ASSERT_EQ(builder.Nodes().size(), 1u);
    const auto &gemm = builder.Nodes()[0];
    EXPECT_EQ(gemm.input_size(), 2);
    EXPECT_EQ(gemm.input(0), "w");
    EXPECT_EQ(gemm.input(1), "x");
    EXPECT_EQ(gemm.output(0), "out");
    EXPECT_EQ(GetAttributeOr<int64_t>(gemm, "transA", 0), 1);
    EXPECT_EQ(GetAttributeOr<int64_t>(gemm, "transB", 0), 1);
    EXPECT_EQ(GetAttributeOr<float>(gemm, "alpha", 1), 1);
    EXPECT_EQ(GetAttributeOr<float>(gemm, "beta", 1), 1);
    EXPECT_EQ(builder.GetShape("out").Shape(), SymbolicShape({SymDim("N"), SymDim("M")}));
    EXPECT_TRUE(graph.Optimize(4, nullptr, folding).rewrites().empty());
  }
}

TEST(GemmOutputTransposePattern, PreservesAbsentNamesAcrossMultipleRewrites) {
  for (bool named : {false, true}) {
    SCOPED_TRACE(named);
    core::builder::GraphBuilder source("g", SchemaLookup(), {{"", 13}});
    source.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
    source.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 4}));
    for (int index = 0; index < 2; ++index) {
      const std::string intermediate = "gemm" + std::to_string(index);
      const std::string output = "out" + std::to_string(index);
      source.MakeNode("Gemm", {"x", "w"}, {intermediate}, "", output,
                      FloatAttr("alpha", static_cast<float>(index + 1)));
      source.MakeNode("Transpose", {intermediate}, {output});
      source.MakeOutput(output);
    }
    ModelProto original = source.ToModel();
    if (!named) {
      for (auto &node : original.mutable_graph()->ref_node())
        node.clear_name();
    }
    core::builder::GraphBuilder builder(original, SchemaLookup());
    std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
    patterns.push_back(onnx_patterns::CreatePattern("GemmOutputTranspose"));
    core::builder::GraphGraph graph(builder, std::move(patterns));
    core::builder::ConstantFoldingOptions folding;
    folding.enabled = false;
    const auto plan = graph.Optimize(4, nullptr, folding);
    ASSERT_EQ(plan.rewrites().size(), 2u);
    ASSERT_EQ(builder.Nodes().size(), 2u);
    for (const auto &node : builder.Nodes()) {
      EXPECT_EQ(node.op_type(), "Gemm");
      EXPECT_EQ(node.has_name(), named);
      EXPECT_EQ(node.name().value(),
                named ? "GemmOutputTransposePattern--" + node.output(0).value() : "");
    }
    auto replayed = core::builder::GraphBuilder(original, SchemaLookup()).ApplyRewritings(plan);
    EXPECT_EQ(replayed.ToGraph().SerializeAsString(), builder.ToGraph().SerializeAsString());
  }
}

TEST(GemmOutputTransposePattern, RejectsNonBooleanTransposeFlagsWithoutMutation) {
  onnx_patterns::GemmOutputTransposePattern pattern;
  for (const char *name : {"transA", "transB"}) {
    for (int64_t value : {int64_t{-1}, int64_t{2}, std::numeric_limits<int64_t>::min(),
                          std::numeric_limits<int64_t>::max()}) {
      SCOPED_TRACE(name);
      SCOPED_TRACE(value);
      core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 13}});
      MakeGemmOutputTranspose(builder);
      auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
      MutableAttribute(nodes[0], name).set_i(value);
      const auto before = builder.ToModel();
      core::builder::GraphGraph graph(builder);
      EXPECT_EQ(pattern.Match(graph, nodes[1]).pattern, nullptr);
      EXPECT_THROW(pattern.Apply(graph, {&nodes[0], &nodes[1]}), core::builder::BuilderError);
      EXPECT_TRUE(builder.ToModel().Equals(before));
    }
  }
}

TEST(GemmOutputTransposePattern, ConvergesWithInputTransposePatterns) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 13}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({3, 2}));
  builder.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({4, 3}));
  builder.MakeNode("Transpose", {"x"}, {"xt"}, "", "", PermAttr({1, 0}));
  builder.MakeNode("Transpose", {"w"}, {"wt"});
  builder.MakeNode("Gemm", {"xt", "wt"}, {"gemm"}, "", "", FloatAttr("alpha", 2.5F));
  builder.MakeNode("Transpose", {"gemm"}, {"out"}, "", "", PermAttr({1, 0}));
  builder.MakeOutput("out");
  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  for (const char *name : {"GemmTranspose", "GemmOutputTranspose", "TransposeMatMul"})
    patterns.push_back(onnx_patterns::CreatePattern(name));
  core::builder::GraphGraph graph(builder, std::move(patterns));
  core::builder::ConstantFoldingOptions folding;
  folding.enabled = false;
  EXPECT_EQ(graph.Optimize(6, nullptr, folding).rewrites().size(), 2u);
  ASSERT_EQ(builder.Nodes().size(), 1u);
  const auto &gemm = builder.Nodes()[0];
  EXPECT_EQ(gemm.op_type(), "Gemm");
  EXPECT_EQ(gemm.input(0), "w");
  EXPECT_EQ(gemm.input(1), "x");
  EXPECT_EQ(GetAttributeOr<int64_t>(gemm, "transA", -1), 0);
  EXPECT_EQ(GetAttributeOr<int64_t>(gemm, "transB", -1), 0);
  EXPECT_FLOAT_EQ(GetAttributeOr<float>(gemm, "alpha", 1), 2.5F);
  EXPECT_EQ(gemm.output(0), "out");
  EXPECT_EQ(builder.GetShape("out").Shape(), Shape({4, 2}));
  EXPECT_TRUE(graph.Optimize(6, nullptr, folding).rewrites().empty());
}

TEST(GemmOutputTransposePattern, RejectsObservableIntermediatesWithoutMutation) {
  for (int usage = 0; usage < 3; ++usage) {
    SCOPED_TRACE(usage);
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 13}});
    MakeGemmOutputTranspose(builder);
    if (usage == 0) {
      builder.MakeNode("Identity", {"gemm"}, {"other"});
      builder.MakeOutput("other");
    } else if (usage == 1) {
      builder.MakeOutput("gemm");
    } else {
      auto &subgraph = builder.MakeSubgraph("body");
      subgraph.MakeNode("Identity", {"gemm"}, {"captured"});
      subgraph.MakeOutput("captured");
      AddSubgraphReference(builder, "body", "body", "carrier");
    }
    const auto before = builder.ToModel();
    core::builder::GraphGraph graph(builder);
    onnx_patterns::GemmOutputTransposePattern pattern;
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[1]).pattern, nullptr);
    EXPECT_THROW(pattern.Apply(graph, {&builder.Nodes()[0], &builder.Nodes()[1]}),
                 core::builder::BuilderError);
    EXPECT_TRUE(builder.ToModel().Equals(before));
  }
}

TEST(GemmOutputTransposePattern, RejectsUnsafeFormsAndDirectCalls) {
  onnx_patterns::GemmOutputTransposePattern pattern;
  for (const std::string variant :
       {"bias", "identity_perm", "old_opset", "gemm_domain", "transpose_domain", "gemm_overload",
        "transpose_overload", "gemm_reference", "perm_reference", "duplicate_flag",
        "duplicate_perm", "unknown_attribute", "wrong_flag_type", "wrong_perm_type", "gemm_device",
        "transpose_device", "wrong_rank", "missing_rank", "not_gemm"}) {
    SCOPED_TRACE(variant);
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 13}});
    MakeGemmOutputTranspose(builder);
    auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
    if (variant == "bias") {
      builder.MakeInput("bias", core::symbolic::TensorType::kFloat, Shape({4}));
      nodes[0].add_input("bias");
    } else if (variant == "identity_perm") {
      nodes[1].ref_attribute() = PermAttr({0, 1});
    } else if (variant == "old_opset") {
      builder.SetOpsetVersion("", 10);
    } else if (variant == "gemm_domain" || variant == "transpose_domain") {
      nodes[variant == "gemm_domain" ? 0 : 1].set_domain("custom");
    } else if (variant == "gemm_overload" || variant == "transpose_overload") {
      nodes[variant == "gemm_overload" ? 0 : 1].set_overload("custom");
    } else if (variant == "gemm_reference") {
      MutableAttribute(nodes[0], "transA").set_ref_attr_name("flag");
    } else if (variant == "perm_reference") {
      MutableAttribute(nodes[1], "perm").set_ref_attr_name("axes");
    } else if (variant == "duplicate_flag") {
      *nodes[0].add_attribute() = IntAttr("transA", 1)[0];
    } else if (variant == "duplicate_perm") {
      *nodes[1].add_attribute() = PermAttr({1, 0})[0];
    } else if (variant == "unknown_attribute") {
      *nodes[0].add_attribute() = IntAttr("unsupported", 1)[0];
    } else if (variant == "wrong_flag_type") {
      MutableAttribute(nodes[0], "transA").set_type(AttributeProto::FLOAT);
    } else if (variant == "wrong_perm_type") {
      MutableAttribute(nodes[1], "perm").set_type(AttributeProto::INT);
    } else if (variant == "gemm_device" || variant == "transpose_device") {
      nodes[variant == "gemm_device" ? 0 : 1].add_device_configurations();
    } else if (variant == "wrong_rank") {
      SeedShape(builder, "x", {1, 2, 3});
    } else if (variant == "missing_rank") {
      auto &shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
      shapes.Remove("x");
    } else {
      nodes[0].set_op_type("MatMul");
    }
    const auto before = builder.ToModel();
    core::builder::GraphGraph graph(builder);
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[1]).pattern, nullptr);
    EXPECT_THROW(pattern.Apply(graph, {&builder.Nodes()[0], &builder.Nodes()[1]}),
                 core::builder::BuilderError);
    EXPECT_TRUE(builder.ToModel().Equals(before));
  }
  core::builder::GraphBuilder builder("valid", SchemaLookup(), {{"", 13}});
  MakeGemmOutputTranspose(builder);
  core::builder::GraphGraph graph(builder);
  EXPECT_THROW(pattern.Apply(graph, {}), core::builder::BuilderError);
  EXPECT_THROW(pattern.Apply(graph, {nullptr, &builder.Nodes()[1]}), core::builder::BuilderError);
  EXPECT_THROW(pattern.Apply(graph, {&builder.Nodes()[1], &builder.Nodes()[0]}),
               core::builder::BuilderError);
}

TEST(GemmOutputTransposePattern, PreservesCompatibleMetadataAndRejectsConflicts) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 13}});
  MakeGemmOutputTranspose(builder);
  auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
  nodes[0].set_doc_string("original product");
  nodes[1].set_doc_string("final result");
  for (size_t index = 0; index < 2; ++index) {
    auto *entry = nodes[index].add_metadata_props();
    entry->set_key(index == 0 ? "gemm" : "transpose");
    entry->set_value("retained");
  }
  core::builder::GraphGraph graph(builder);
  onnx_patterns::GemmOutputTransposePattern pattern;
  const auto match = pattern.Match(graph, nodes[1]);
  ASSERT_EQ(match.pattern, &pattern);
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 1u);
  EXPECT_EQ(replacements[0].doc_string(), "final result");
  ASSERT_EQ(replacements[0].metadata_props().size(), 2u);
  EXPECT_EQ(replacements[0].metadata_props()[0].key(), "gemm");
  EXPECT_EQ(replacements[0].metadata_props()[1].key(), "transpose");
  nodes[1].ref_metadata_props()[0].set_key("gemm");
  EXPECT_EQ(pattern.Match(graph, nodes[1]).pattern, &pattern);
  nodes[1].ref_metadata_props()[0].set_value("conflicting");
  EXPECT_EQ(pattern.Match(graph, nodes[1]).pattern, nullptr);
}

TEST(MatMulReshape2Of3Pattern, MovesBatchReshapeAndRejectsOnlyOneReshape) {
  core::builder::GraphBuilder seed("positive", SchemaLookup(), {{"", 28}});
  seed.MakeInput("left", core::symbolic::TensorType::kFloat, Shape({13, 4, 7, 7}));
  seed.MakeInput("right", core::symbolic::TensorType::kFloat, Shape({52, 7, 8}));
  AddShape(seed, "left_shape", {52, 7, 7});
  AddShape(seed, "out_shape", {13, 4, 7, 8});
  seed.MakeNode("Reshape", {"left", "left_shape"}, {"left3"});
  seed.MakeNode("MatMul", {"left3", "right"}, {"mm"}, "", "mm");
  seed.MakeNode("Reshape", {"mm", "out_shape"}, {"out"});
  seed.MakeOutput("out", core::symbolic::TensorType::kFloat, Shape({13, 4, 7, 8}));
  core::builder::GraphBuilder builder = std::move(seed);
  SeedShape(builder, "left3", {52, 7, 7});
  SeedShape(builder, "mm", {52, 7, 8});
  SeedShape(builder, "out", {13, 4, 7, 8});
  core::builder::GraphGraph graph(builder);
  onnx_patterns::MatMulReshape2Of3Pattern pattern;
  const auto match = pattern.Match(graph, builder.Nodes()[1]);
  ASSERT_EQ(match.pattern, &pattern) << match.ToString();
  EXPECT_EQ(match.insert_at, nullptr);
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 2u);
  EXPECT_EQ(replacements[0].op_type().value(), "Reshape");
  EXPECT_EQ(replacements[0].input()[0].value(), "right");
  EXPECT_EQ(replacements[1].op_type().value(), "MatMul");
  EXPECT_EQ(replacements[1].input()[0].value(), "left");
  EXPECT_EQ(replacements[1].input()[1].value(), replacements[0].output()[0].value());
  EXPECT_EQ(replacements[1].output()[0].value(), "out");

  core::builder::GraphBuilder rejected_seed("rejected", SchemaLookup(), {{"", 28}});
  rejected_seed.MakeInput("left", core::symbolic::TensorType::kFloat, Shape({13, 4, 7, 7}));
  rejected_seed.MakeInput("right", core::symbolic::TensorType::kFloat, Shape({52, 7, 8}));
  AddShape(rejected_seed, "left_shape", {52, 7, 7});
  rejected_seed.MakeNode("Reshape", {"left", "left_shape"}, {"left3"});
  rejected_seed.MakeNode("MatMul", {"left3", "right"}, {"out"});
  rejected_seed.MakeOutput("out", core::symbolic::TensorType::kFloat, Shape({52, 7, 8}));
  core::builder::GraphBuilder rejected = std::move(rejected_seed);
  SeedShape(rejected, "left3", {52, 7, 7});
  SeedShape(rejected, "out", {52, 7, 8});
  core::builder::GraphGraph rejected_graph(rejected);
  EXPECT_EQ(pattern.Match(rejected_graph, rejected.Nodes()[1]).pattern, nullptr);
}

TEST(MatMulReshape2Of3Pattern, RejectsLowRankFinalOutputs) {
  for (const std::vector<int64_t> &final_shape :
       {std::vector<int64_t>{}, std::vector<int64_t>{1}, std::vector<int64_t>{1, 1}}) {
    SCOPED_TRACE(final_shape.size());
    core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
    builder.MakeInput("left", core::symbolic::TensorType::kFloat, Shape({1, 1}));
    builder.MakeInput("right", core::symbolic::TensorType::kFloat, Shape({1, 1}));
    AddShape(builder, "left_shape", {1, 1});
    AddShape(builder, "out_shape", final_shape);
    builder.MakeNode("Reshape", {"left", "left_shape"}, {"left2"});
    builder.MakeNode("MatMul", {"left2", "right"}, {"mm"});
    builder.MakeNode("Reshape", {"mm", "out_shape"}, {"out"});
    builder.MakeOutput("out", core::symbolic::TensorType::kFloat, Shape(final_shape));
    SeedShape(builder, "left2", {1, 1});
    SeedShape(builder, "mm", {1, 1});
    SeedShape(builder, "out", final_shape);
    core::builder::GraphGraph graph(builder);
    onnx_patterns::MatMulReshape2Of3Pattern pattern;
    const auto match = pattern.Match(graph, builder.Nodes()[1]);
    EXPECT_EQ(match.pattern, final_shape.size() < 2 ? nullptr : &pattern);
  }
}

TEST(MulMulMatMulPattern, MovesScalarProductAfterMatMulAndRejectsBroadcastScalar) {
  core::builder::GraphBuilder builder("positive", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({32, 16}));
  builder.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({16, 64}));
  AddFloat(builder, "c1", {}, {0.4F});
  AddFloat(builder, "c2", {1}, {0.6F});
  builder.MakeNode("Mul", {"x", "c1"}, {"left"});
  builder.MakeNode("Mul", {"c2", "y"}, {"right"});
  builder.MakeNode("MatMul", {"left", "right"}, {"out"}, "", "mm");
  core::builder::GraphGraph graph(builder);
  onnx_patterns::MulMulMatMulPattern pattern;
  const auto match = pattern.Match(graph, builder.Nodes()[2]);
  ASSERT_EQ(match.pattern, &pattern);
  EXPECT_EQ(match.insert_at, nullptr);
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 2u);
  EXPECT_EQ(replacements[0].op_type().value(), "MatMul");
  EXPECT_EQ(replacements[0].input()[0].value(), "x");
  EXPECT_EQ(replacements[0].input()[1].value(), "y");
  EXPECT_EQ(replacements[1].op_type().value(), "Mul");
  EXPECT_EQ(replacements[1].output()[0].value(), "out");
  const TensorProto *product = FindInitializer(builder, replacements[1].input()[1].value());
  ASSERT_NE(product, nullptr);
  EXPECT_TRUE(product->is_raw_data());
  ASSERT_EQ(product->dims_size(), 1u);
  EXPECT_EQ(product->dims(0), 1);
  std::vector<double> product_values;
  ASSERT_TRUE(ReadFloatingValues(*product, product_values));
  ASSERT_EQ(product_values.size(), 1u);
  EXPECT_FLOAT_EQ(static_cast<float>(product_values[0]), 0.24F);

  core::builder::GraphBuilder rejected("rejected", SchemaLookup(), {{"", 28}});
  rejected.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({32, 16}));
  rejected.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({16, 64}));
  AddFloat(rejected, "c1", {}, {0.4F});
  AddFloat(rejected, "c2", {1, 1}, {0.6F});
  rejected.MakeNode("Mul", {"x", "c1"}, {"left"});
  rejected.MakeNode("Mul", {"c2", "y"}, {"right"});
  rejected.MakeNode("MatMul", {"left", "right"}, {"out"});
  core::builder::GraphGraph rejected_graph(rejected);
  EXPECT_EQ(pattern.Match(rejected_graph, rejected.Nodes()[2]).pattern, nullptr);
}

TEST(MulMulMatMulPattern, PreservesLargeIntegerProductsInRawData) {
  for (const auto &values : {std::make_pair((int64_t(1) << 53) + 1, int64_t(-3)),
                             std::make_pair(std::numeric_limits<int64_t>::max(), int64_t(2))}) {
    core::builder::GraphBuilder builder("integers", SchemaLookup(), {{"", 28}});
    builder.MakeInput("x", core::symbolic::TensorType::kInt64, Shape({2, 3}));
    builder.MakeInput("y", core::symbolic::TensorType::kInt64, Shape({3, 4}));
    builder.MakeInitializer(MakeInitializer<int64_t>("c1", {}, {values.first}));
    builder.MakeInitializer(MakeInitializer<int64_t>("c2", {}, {values.second}));
    builder.MakeNode("Mul", {"x", "c1"}, {"left"});
    builder.MakeNode("Mul", {"y", "c2"}, {"right"});
    builder.MakeNode("MatMul", {"left", "right"}, {"out"});
    core::builder::GraphGraph graph(builder);
    onnx_patterns::MulMulMatMulPattern pattern;
    const auto match = pattern.Match(graph, builder.Nodes()[2]);
    ASSERT_EQ(match.pattern, &pattern);
    const auto replacements = pattern.Apply(graph, match.nodes);
    ASSERT_EQ(replacements.size(), 2u);
    const TensorProto *product = FindInitializer(builder, replacements[1].input()[1].value());
    ASSERT_NE(product, nullptr);
    EXPECT_TRUE(product->is_raw_data());
    EXPECT_EQ(product->dims_size(), 0u);
    std::vector<int64_t> actual;
    ASSERT_TRUE(ReadIntegerValues(*product, actual));
    ASSERT_EQ(actual.size(), 1u);
    EXPECT_EQ(actual[0], static_cast<int64_t>(static_cast<uint64_t>(values.first) *
                                              static_cast<uint64_t>(values.second)));
  }
}

TEST(MatMulBatchNormalizationFusionPattern, FoldsConstantsAndRejectsDynamicWeight) {
  core::builder::GraphBuilder builder("positive", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  AddFloat(builder, "w", {3, 2}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
  AddFloat(builder, "scale", {2}, {2.0F, 3.0F});
  AddFloat(builder, "bias", {2}, {0.5F, -0.5F});
  AddFloat(builder, "mean", {2}, {1.0F, 2.0F});
  AddFloat(builder, "variance", {2}, {4.0F, 9.0F});
  builder.MakeNode("MatMul", {"x", "w"}, {"mm"}, "", "mm");
  builder.MakeNode("BatchNormalization", {"mm", "scale", "bias", "mean", "variance"},
                   {"out", "", ""});
  core::builder::GraphGraph graph(builder);
  onnx_patterns::MatMulBatchNormalizationFusionPattern pattern;
  const auto match = pattern.Match(graph, builder.Nodes()[1]);
  ASSERT_EQ(match.pattern, &pattern);
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 1u);
  EXPECT_EQ(replacements[0].op_type().value(), "Gemm");
  ASSERT_EQ(replacements[0].input_size(), 3);
  EXPECT_NE(FindInitializer(builder, replacements[0].input()[1].value()), nullptr);
  EXPECT_NE(FindInitializer(builder, replacements[0].input()[2].value()), nullptr);

  core::builder::GraphBuilder rejected("rejected", SchemaLookup(), {{"", 28}});
  rejected.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  rejected.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 2}));
  AddFloat(rejected, "scale", {2}, {1.0F, 1.0F});
  AddFloat(rejected, "bias", {2}, {0.0F, 0.0F});
  AddFloat(rejected, "mean", {2}, {0.0F, 0.0F});
  AddFloat(rejected, "variance", {2}, {1.0F, 1.0F});
  rejected.MakeNode("MatMul", {"x", "w"}, {"mm"});
  rejected.MakeNode("BatchNormalization", {"mm", "scale", "bias", "mean", "variance"},
                    {"out", "", ""});
  core::builder::GraphGraph rejected_graph(rejected);
  EXPECT_EQ(pattern.Match(rejected_graph, rejected.Nodes()[1]).pattern, nullptr);
}

TEST(MatMulBatchNormalizationFusionPattern, RejectsTrainingOutputsBeforeOpset14) {
  core::builder::GraphBuilder builder("training", SchemaLookup());
  builder.SetOpsetVersion("", 13);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  AddFloat(builder, "w", {3, 2}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
  AddFloat(builder, "scale", {2}, {1.0F, 1.0F});
  AddFloat(builder, "bias", {2}, {0.0F, 0.0F});
  AddFloat(builder, "mean", {2}, {0.0F, 0.0F});
  AddFloat(builder, "variance", {2}, {1.0F, 1.0F});
  builder.MakeNode("MatMul", {"x", "w"}, {"mm"});
  builder.MakeNode("BatchNormalization", {"mm", "scale", "bias", "mean", "variance"},
                   {"out", "running_mean", "running_var", "saved_mean", "saved_var"});

  core::builder::GraphGraph graph(builder);
  onnx_patterns::MatMulBatchNormalizationFusionPattern pattern;
  EXPECT_EQ(pattern.Match(graph, builder.Nodes()[1]).pattern, nullptr);
}

TEST(MatMulBatchNormalizationFusionPattern, PreservesChannelAlignedShapeChains) {
  const std::vector<BatchNormLayout> layouts{
      {{"Reshape", {2, 4, 1, 1}}},
      {{"Reshape", {2, 1, 4}}, {"Transpose", {0, 2, 1}}},
      {{"Reshape", {1, 2, 4}}, {"Transpose", {1, 2, 0}}, {"Reshape", {2, 4, 1, 1}}},
      {{"Transpose", {1, 0}}, {"Transpose", {1, 0}}},
      {{"Transpose", {}}, {"Transpose", {}}},
      {{"Reshape", {0, -1, 1}}},
  };
  for (const auto type :
       {core::symbolic::TensorType::kFloat, core::symbolic::TensorType::kDouble,
        core::symbolic::TensorType::kFloat16, core::symbolic::TensorType::kBfloat16}) {
    for (const auto &layout : layouts) {
      core::builder::GraphBuilder builder("chain", SchemaLookup(), {{"", 28}});
      MakeBatchNormChain(builder, layout, 2, 4, type);
      const auto expected_shape = builder.GetShape("out").Shape();
      std::vector<NodeProto> original_layout;
      for (std::size_t index = 1; index <= layout.size(); ++index) {
        original_layout.push_back(builder.Nodes()[index]);
      }
      std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
      patterns.push_back(onnx_patterns::CreatePattern("MatMulBatchNormalizationFusion"));
      core::builder::GraphGraph graph(builder, std::move(patterns));
      core::builder::ConstantFoldingOptions folding;
      folding.enabled = false;
      ASSERT_FALSE(graph.Optimize(4, nullptr, folding).rewrites().empty());
      ASSERT_EQ(builder.Nodes().size(), layout.size() + 1);
      EXPECT_EQ(builder.Nodes()[0].op_type(), "Gemm");
      EXPECT_EQ(builder.Nodes()[0].input()[0], "x");
      EXPECT_EQ(builder.Nodes()[0].output()[0], "mm");
      for (std::size_t index = 0; index < layout.size(); ++index) {
        auto expected = original_layout[index];
        if (index + 1 == layout.size()) {
          (*expected.mutable_output())[0] = "out";
        }
        EXPECT_EQ(builder.Nodes()[index + 1].SerializeAsString(), expected.SerializeAsString());
      }
      EXPECT_EQ(builder.GetShape("out").Shape(), expected_shape);
      EXPECT_EQ(graph.GetType("out"), type);
      EXPECT_TRUE(graph.Optimize(4, nullptr, folding).rewrites().empty());
    }
  }
}

TEST(MatMulBatchNormalizationFusionPattern, RejectsEqualSizeButWrongChannelMapping) {
  for (const auto &layout : std::vector<BatchNormLayout>{
           {{"Reshape", {1, 4, 2, 1}}},
           {{"Transpose", {1, 0}}, {"Reshape", {1, 4, 2}}},
           {{"Transpose", {1, 0}}},
       }) {
    core::builder::GraphBuilder builder("wrong_channels", SchemaLookup(), {{"", 28}});
    MakeBatchNormChain(builder, layout,
                       layout.size() == 1 && layout[0].first == "Transpose" ? 4 : 2);
    const auto before = builder.ToModel().SerializeAsString();
    std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
    patterns.push_back(onnx_patterns::CreatePattern("MatMulBatchNormalizationFusion"));
    core::builder::GraphGraph graph(builder, std::move(patterns));
    EXPECT_TRUE(graph.Optimize().rewrites().empty());
    EXPECT_EQ(builder.ToModel().SerializeAsString(), before);
  }
}

TEST(MatMulBatchNormalizationFusionPattern, KeepsSharedResultsAndSingletonChannelsFromOpset9) {
  for (int opset : {9, 28}) {
    for (int64_t channels : {1, 4}) {
      core::builder::GraphBuilder builder("shared_result", SchemaLookup(), {{"", opset}});
      MakeBatchNormChain(builder, {{"Reshape", {1, 2, channels}}, {"Transpose", {1, 2, 0}}}, 2,
                         channels);
      builder.MakeNode("Identity", {"out"}, {"shared"});
      builder.MakeOutput("shared");
      std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
      patterns.push_back(onnx_patterns::CreatePattern("MatMulBatchNormalizationFusion"));
      core::builder::GraphGraph graph(builder, std::move(patterns));
      core::builder::ConstantFoldingOptions folding;
      folding.enabled = false;
      ASSERT_FALSE(graph.Optimize(4, nullptr, folding).rewrites().empty());
      ASSERT_EQ(builder.Nodes().size(), 4u);
      EXPECT_EQ(builder.Nodes()[0].op_type(), "Gemm");
      EXPECT_EQ(builder.Nodes()[2].output()[0], "out");
      EXPECT_EQ(builder.Nodes()[3].input()[0], "out");
      EXPECT_EQ(builder.GetShape("shared").Shape(), Shape({2, channels, 1}));
    }
  }
}

TEST(MatMulBatchNormalizationFusionPattern, RejectsSharedExportedAndCapturedChainValues) {
  for (const auto &value : {"mm", "layout_0", "layout_1"}) {
    for (int usage = 0; usage < 3; ++usage) {
      core::builder::GraphBuilder builder("private_chain", SchemaLookup(), {{"", 28}});
      MakeBatchNormChain(builder, {{"Reshape", {2, 1, 4}}, {"Transpose", {0, 2, 1}}});
      if (usage == 0) {
        builder.MakeNode("Identity", {value}, {"shared"});
        builder.MakeOutput("shared");
      } else if (usage == 1) {
        builder.MakeOutput(value);
      } else {
        auto &subgraph = builder.MakeSubgraph("captured");
        subgraph.MakeNode("Identity", {value}, {"captured_out"});
        subgraph.MakeOutput("captured_out");
        AddSubgraphReference(builder, "body", "captured", "carrier");
      }
      const auto before = builder.ToModel().SerializeAsString();
      core::builder::GraphGraph graph(builder);
      onnx_patterns::MatMulBatchNormalizationFusionPattern pattern;
      EXPECT_EQ(pattern.Match(graph, builder.Nodes()[3]).pattern, nullptr);
      EXPECT_EQ(builder.ToModel().SerializeAsString(), before);
    }
  }
}

TEST(MatMulBatchNormalizationFusionPattern, RejectsUnprovenLayoutsAndRevalidatesApply) {
  for (int guard = 0; guard < 12; ++guard) {
    SCOPED_TRACE(guard);
    core::builder::GraphBuilder builder("unproven", SchemaLookup(), {{"", 28}});
    MakeBatchNormChain(builder, {{"Reshape", {2, 1, 4}}, {"Transpose", {0, 2, 1}}});
    if (guard == 0) {
      builder.MakeInput("dynamic_shape", core::symbolic::TensorType::kInt64, Shape({3}));
      auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
      (*nodes[1].mutable_input())[1] = "dynamic_shape";
    } else if (guard == 1) {
      auto &shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
      shapes.Set("mm", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                                 SymbolicShape({core::symbolic::SymDim("rows"),
                                                                core::symbolic::SymDim(4)})));
    } else if (guard == 2) {
      SetNodeDomain(builder, 1, "custom");
    } else if (guard == 3) {
      auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
      nodes[2].set_overload("other");
    } else if (guard == 4) {
      auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
      nodes[2].mutable_attribute(0)->set_ref_attr_name("permutation");
    } else if (guard == 5) {
      builder.SetOpsetVersion("", 8);
    } else if (guard == 6) {
      auto &shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
      shapes.Set("mm", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kFloat,
                                                 Shape({3, 4})));
    } else if (guard == 7 || guard == 8) {
      auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
      *nodes[2].mutable_attribute() =
          PermAttr(guard == 7 ? std::vector<int64_t>{0, 2, 2} : std::vector<int64_t>{0, 3, 1});
    } else if (guard == 9) {
      auto &nodes = const_cast<utils::RepeatedProtoField<NodeProto> &>(builder.Nodes());
      *nodes[1].mutable_attribute() = IntAttr("allowzero", 2);
    } else if (guard == 10) {
      SeedShape(builder, "layout_0", {2, 0, 4});
    } else {
      auto &shapes = const_cast<core::shapes::ShapesContext &>(builder.Shapes());
      shapes.Set("x", core::symbolic::SymTensor(nullptr, core::symbolic::TensorType::kDouble,
                                                Shape({2, 3})));
    }
    const auto before = builder.ToModel().SerializeAsString();
    core::builder::GraphGraph graph(builder);
    onnx_patterns::MatMulBatchNormalizationFusionPattern pattern;
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[3]).pattern, nullptr) << guard;
    EXPECT_THROW(pattern.Apply(graph, {&builder.Nodes()[0], &builder.Nodes()[1],
                                       &builder.Nodes()[2], &builder.Nodes()[3]}),
                 core::builder::BuilderError);
    EXPECT_EQ(builder.ToModel().SerializeAsString(), before);
  }
}

TEST(MatMulScaleFusionPattern, FoldsWeightAndRejectsUnsafeDivision) {
  core::builder::GraphBuilder builder("positive", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  AddFloat(builder, "w", {3, 2}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
  AddFloat(builder, "scale", {}, {0.5F});
  builder.MakeNode("MatMul", {"x", "w"}, {"mm"}, "", "mm");
  builder.MakeNode("Mul", {"mm", "scale"}, {"out"});
  core::builder::GraphGraph graph(builder);
  onnx_patterns::MatMulScaleFusionPattern pattern;
  const auto match = pattern.Match(graph, builder.Nodes()[0]);
  ASSERT_EQ(match.pattern, &pattern);
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 1u);
  EXPECT_EQ(replacements[0].op_type().value(), "MatMul");
  EXPECT_NE(replacements[0].input()[1].value(), "w");
  EXPECT_NE(FindInitializer(builder, replacements[0].input()[1].value()), nullptr);

  core::builder::GraphBuilder rejected("rejected", SchemaLookup(), {{"", 28}});
  rejected.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  rejected.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 2}));
  AddFloat(rejected, "scale", {}, {2.0F});
  rejected.MakeNode("MatMul", {"x", "w"}, {"mm"});
  rejected.MakeNode("Div", {"scale", "mm"}, {"out"});
  core::builder::GraphGraph rejected_graph(rejected);
  EXPECT_EQ(pattern.Match(rejected_graph, rejected.Nodes()[0]).pattern, nullptr);
}

TEST(ReshapeMatMulReshapePattern, RemovesThreeReshapesAndRejectsSharedMatMulOutput) {
  core::builder::GraphBuilder builder("positive", SchemaLookup(), {{"", 28}});
  builder.MakeInput("left", core::symbolic::TensorType::kFloat, Shape({1, 1, 32, 128}));
  builder.MakeInput("right", core::symbolic::TensorType::kFloat, Shape({3, 5, 128, 64}));
  AddShape(builder, "left_shape", {1, 32, 128});
  AddShape(builder, "right_shape", {15, 128, 64});
  AddShape(builder, "out_shape", {3, 5, 32, 64});
  builder.MakeNode("Reshape", {"left", "left_shape"}, {"left3"});
  builder.MakeNode("Reshape", {"right", "right_shape"}, {"right3"});
  builder.MakeNode("MatMul", {"left3", "right3"}, {"mm"}, "", "mm");
  builder.MakeNode("Reshape", {"mm", "out_shape"}, {"out"});
  SeedShape(builder, "left3", {1, 32, 128});
  SeedShape(builder, "right3", {15, 128, 64});
  SeedShape(builder, "mm", {15, 32, 64});
  SeedShape(builder, "out", {3, 5, 32, 64});
  core::builder::GraphGraph graph(builder);
  onnx_patterns::ReshapeMatMulReshapePattern pattern;
  const auto match = pattern.Match(graph, builder.Nodes()[2]);
  ASSERT_EQ(match.pattern, &pattern);
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 1u);
  EXPECT_EQ(replacements[0].op_type().value(), "MatMul");
  EXPECT_EQ(replacements[0].input()[0].value(), "left");
  EXPECT_EQ(replacements[0].input()[1].value(), "right");
  EXPECT_EQ(replacements[0].output()[0].value(), "out");
  EXPECT_EQ(replacements[0].name().value(), "ReshapeMatMulReshapePattern--mm");

  core::builder::GraphBuilder rejected("rejected", SchemaLookup(), {{"", 28}});
  rejected.MakeInput("left", core::symbolic::TensorType::kFloat, Shape({1, 1, 32, 128}));
  rejected.MakeInput("right", core::symbolic::TensorType::kFloat, Shape({3, 5, 128, 64}));
  AddShape(rejected, "left_shape", {1, 32, 128});
  AddShape(rejected, "right_shape", {15, 128, 64});
  AddShape(rejected, "out_shape", {3, 5, 32, 64});
  rejected.MakeNode("Reshape", {"left", "left_shape"}, {"left3"});
  rejected.MakeNode("Reshape", {"right", "right_shape"}, {"right3"});
  rejected.MakeNode("MatMul", {"left3", "right3"}, {"mm"});
  rejected.MakeNode("Reshape", {"mm", "out_shape"}, {"out"});
  rejected.MakeNode("Identity", {"mm"}, {"other"});
  SeedShape(rejected, "left3", {1, 32, 128});
  SeedShape(rejected, "right3", {15, 128, 64});
  SeedShape(rejected, "mm", {15, 32, 64});
  SeedShape(rejected, "out", {3, 5, 32, 64});
  core::builder::GraphGraph rejected_graph(rejected);
  EXPECT_EQ(pattern.Match(rejected_graph, rejected.Nodes()[2]).pattern, nullptr);
}

TEST(TransposeMatMulPattern, ConvertsSharedTransposeMatMulAndRejectsUnexpectedPerm) {
  core::builder::GraphBuilder seed("positive", SchemaLookup(), {{"", 28}});
  seed.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({128, 32}));
  seed.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({128, 64}));
  seed.MakeNode("Transpose", {"x"}, {"xt"}, "", "transpose", PermAttr({1, 0}));
  seed.MakeNode("MatMul", {"xt", "y"}, {"out"}, "", "mm");
  seed.MakeNode("Identity", {"xt"}, {"other"});
  seed.MakeOutput("out", core::symbolic::TensorType::kFloat, Shape({32, 64}));
  seed.MakeOutput("other", core::symbolic::TensorType::kFloat, Shape({32, 128}));
  core::builder::GraphBuilder builder = std::move(seed);
  SeedShape(builder, "xt", {32, 128});
  core::builder::GraphGraph graph(builder);
  onnx_patterns::TransposeMatMulPattern pattern;
  const auto match = pattern.Match(graph, builder.Nodes()[1]);
  ASSERT_EQ(match.pattern, &pattern) << match.ToString();
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 2u);
  EXPECT_EQ(replacements[0].op_type().value(), "Gemm");
  EXPECT_EQ(replacements[0].input()[0].value(), "x");
  EXPECT_EQ(replacements[0].input()[1].value(), "y");
  EXPECT_EQ(GetAttributeOr<int64_t>(replacements[0], "transA", 0), 1);
  EXPECT_EQ(GetAttributeOr<int64_t>(replacements[0], "transB", 0), 0);
  EXPECT_EQ(replacements[1].op_type().value(), "Transpose");
  EXPECT_EQ(replacements[1].output()[0].value(), "xt");

  core::builder::GraphBuilder rejected_seed("rejected", SchemaLookup(), {{"", 28}});
  rejected_seed.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({32, 128}));
  rejected_seed.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({128, 64}));
  rejected_seed.MakeNode("Transpose", {"x"}, {"xt"}, "", "", PermAttr({0, 1}));
  rejected_seed.MakeNode("MatMul", {"xt", "y"}, {"out"});
  rejected_seed.MakeOutput("out", core::symbolic::TensorType::kFloat, Shape({32, 64}));
  core::builder::GraphBuilder rejected = std::move(rejected_seed);
  SeedShape(rejected, "xt", {32, 128});
  core::builder::GraphGraph rejected_graph(rejected);
  EXPECT_EQ(pattern.Match(rejected_graph, rejected.Nodes()[1]).pattern, nullptr);
}

TEST(TransposeReshapeMatMulPattern, MovesRightTransposeAfterReshapeAndRejectsSharedInput) {
  core::builder::GraphBuilder seed("positive", SchemaLookup(), {{"", 28}});
  seed.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 2, 5, 7}));
  seed.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({4, 3, 7}));
  AddShape(seed, "shape", {2, 2, 7, 3});
  seed.MakeNode("Transpose", {"y"}, {"yt"}, "", "transpose", PermAttr({0, 2, 1}));
  seed.MakeNode("Reshape", {"yt", "shape"}, {"right"});
  seed.MakeNode("MatMul", {"x", "right"}, {"out"}, "", "mm");
  seed.MakeOutput("out", core::symbolic::TensorType::kFloat, Shape({2, 2, 5, 3}));
  core::builder::GraphBuilder builder = std::move(seed);
  SeedShape(builder, "yt", {4, 7, 3});
  SeedShape(builder, "right", {2, 2, 7, 3});
  core::builder::GraphGraph graph(builder);
  onnx_patterns::TransposeReshapeMatMulPattern pattern;
  const auto match = pattern.Match(graph, builder.Nodes()[2]);
  ASSERT_EQ(match.pattern, &pattern) << match.ToString();
  EXPECT_EQ(match.insert_at, &builder.Nodes()[2]);
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 3u);
  EXPECT_EQ(replacements[0].op_type().value(), "Reshape");
  EXPECT_EQ(replacements[0].input()[0].value(), "y");
  const TensorProto *shape = FindInitializer(builder, replacements[0].input()[1].value());
  ASSERT_NE(shape, nullptr);
  std::vector<int64_t> shape_values;
  ASSERT_TRUE(ReadIntegerValues(*shape, shape_values));
  EXPECT_EQ(shape_values, (std::vector<int64_t>{2, 2, 3, 7}));
  EXPECT_EQ(replacements[1].op_type().value(), "Transpose");
  EXPECT_EQ(AttributeInts(replacements[1], "perm"), (std::vector<int64_t>{0, 1, 3, 2}));
  EXPECT_EQ(replacements[1].output()[0].value(), "right");
  EXPECT_EQ(replacements[2].op_type().value(), "MatMul");
  EXPECT_EQ(replacements[2].input()[1].value(), "right");

  core::builder::GraphBuilder rejected_seed("rejected", SchemaLookup(), {{"", 28}});
  rejected_seed.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 2, 5, 7}));
  rejected_seed.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({4, 3, 7}));
  AddShape(rejected_seed, "shape", {2, 2, 7, 3});
  rejected_seed.MakeNode("Transpose", {"y"}, {"yt"}, "", "", PermAttr({0, 2, 1}));
  rejected_seed.MakeNode("Reshape", {"yt", "shape"}, {"right"});
  rejected_seed.MakeNode("MatMul", {"x", "right"}, {"out"});
  rejected_seed.MakeNode("Identity", {"right"}, {"other"});
  rejected_seed.MakeOutput("out", core::symbolic::TensorType::kFloat, Shape({2, 2, 5, 3}));
  rejected_seed.MakeOutput("other", core::symbolic::TensorType::kFloat, Shape({2, 2, 7, 3}));
  core::builder::GraphBuilder rejected = std::move(rejected_seed);
  SeedShape(rejected, "yt", {4, 7, 3});
  SeedShape(rejected, "right", {2, 2, 7, 3});
  core::builder::GraphGraph rejected_graph(rejected);
  EXPECT_EQ(pattern.Match(rejected_graph, rejected.Nodes()[2]).pattern, nullptr);
}

TEST(SwitchReshapeActivationPattern, MovesReluBeforeTransposeAndRejectsSharedMatMulOutput) {
  core::builder::GraphBuilder builder("positive", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({3, 2, 6, 5}));
  builder.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({3, 2, 5, 6}));
  builder.MakeNode("MatMul", {"x", "y"}, {"mm"}, "", "mm");
  builder.MakeNode("Transpose", {"mm"}, {"transposed"}, "", "transpose", PermAttr({0, 2, 1, 3}));
  builder.MakeNode("Relu", {"transposed"}, {"out"}, "", "relu");
  core::builder::GraphGraph graph(builder);
  onnx_patterns::SwitchReshapeActivationPattern pattern;
  const auto match = pattern.Match(graph, builder.Nodes()[2]);
  ASSERT_EQ(match.pattern, &pattern);
  EXPECT_EQ(match.insert_at, &builder.Nodes()[0]);
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 3u);
  EXPECT_EQ(replacements[0].op_type().value(), "MatMul");
  EXPECT_EQ(replacements[0].name().value(), "SwitchReshapeActivationPattern--mm");
  EXPECT_EQ(replacements[1].op_type().value(), "Relu");
  EXPECT_EQ(replacements[1].input()[0].value(), replacements[0].output()[0].value());
  EXPECT_EQ(replacements[2].op_type().value(), "Transpose");
  EXPECT_EQ(replacements[2].input()[0].value(), replacements[1].output()[0].value());
  EXPECT_EQ(replacements[2].output()[0].value(), "out");
  EXPECT_EQ(AttributeInts(replacements[2], "perm"), (std::vector<int64_t>{0, 2, 1, 3}));

  core::builder::GraphBuilder rejected("rejected", SchemaLookup(), {{"", 28}});
  rejected.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({3, 2, 6, 5}));
  rejected.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({3, 2, 5, 6}));
  rejected.MakeNode("MatMul", {"x", "y"}, {"mm"});
  rejected.MakeNode("Transpose", {"mm"}, {"transposed"}, "", "", PermAttr({0, 2, 1, 3}));
  rejected.MakeNode("Relu", {"transposed"}, {"out"});
  rejected.MakeNode("Identity", {"mm"}, {"other"});
  core::builder::GraphGraph rejected_graph(rejected);
  EXPECT_EQ(pattern.Match(rejected_graph, rejected.Nodes()[2]).pattern, nullptr);
}

TEST(ShapeBasedMatMulToMulPattern, ReplacesSymbolicOuterProductAndRejectsNonUnitReduction) {
  core::builder::GraphBuilder builder("positive", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat,
                    SymbolicShape({core::symbolic::SymDim("a"), core::symbolic::SymDim("b"),
                                   core::symbolic::SymDim(1)}));
  builder.MakeInput("y", core::symbolic::TensorType::kFloat,
                    SymbolicShape({core::symbolic::SymDim("a"), core::symbolic::SymDim(1),
                                   core::symbolic::SymDim("c")}));
  builder.MakeNode("MatMul", {"x", "y"}, {"mm"}, "", "mm");
  builder.MakeNode("Transpose", {"mm"}, {"out"}, "", "transpose", PermAttr({0, 2, 1}));
  core::builder::GraphGraph graph(builder);
  onnx_patterns::ShapeBasedMatMulToMulPattern pattern;
  const auto match = pattern.Match(graph, builder.Nodes()[0]);
  ASSERT_EQ(match.pattern, &pattern);
  EXPECT_EQ(match.insert_at, &builder.Nodes()[0]);
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 3u);
  EXPECT_EQ(replacements[0].op_type().value(), "Reshape");
  EXPECT_EQ(replacements[1].op_type().value(), "Reshape");
  EXPECT_EQ(replacements[2].op_type().value(), "Mul");
  EXPECT_EQ(replacements[2].output()[0].value(), "out");
  const TensorProto *left_shape = FindInitializer(builder, replacements[0].input()[1].value());
  const TensorProto *right_shape = FindInitializer(builder, replacements[1].input()[1].value());
  ASSERT_NE(left_shape, nullptr);
  ASSERT_NE(right_shape, nullptr);
  std::vector<int64_t> left_values;
  std::vector<int64_t> right_values;
  ASSERT_TRUE(ReadIntegerValues(*left_shape, left_values));
  ASSERT_TRUE(ReadIntegerValues(*right_shape, right_values));
  EXPECT_EQ(left_values, (std::vector<int64_t>{0, 1, -1}));
  EXPECT_EQ(right_values, (std::vector<int64_t>{0, -1, 1}));

  core::builder::GraphBuilder rejected("rejected", SchemaLookup(), {{"", 28}});
  rejected.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3, 2}));
  rejected.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({2, 2, 4}));
  rejected.MakeNode("MatMul", {"x", "y"}, {"out"});
  core::builder::GraphGraph rejected_graph(rejected);
  EXPECT_EQ(pattern.Match(rejected_graph, rejected.Nodes()[0]).pattern, nullptr);
}

TEST(MatMulAddPattern, RejectsNonUnitGemmBetaAndSubgraphCapture) {
  onnx_patterns::MatMulAddPattern pattern;

  core::builder::GraphBuilder beta("beta", SchemaLookup(), {{"", 28}});
  beta.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  beta.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 4}));
  beta.MakeInput("bias", core::symbolic::TensorType::kFloat, Shape({4}));
  beta.MakeNode("Gemm", {"x", "w"}, {"mm"}, "", "", FloatAttr("beta", 2.0F));
  beta.MakeNode("Add", {"mm", "bias"}, {"out"});
  core::builder::GraphGraph beta_graph(beta);
  EXPECT_EQ(pattern.Match(beta_graph, beta.Nodes()[0]).pattern, nullptr);

  core::builder::GraphBuilder captured("captured", SchemaLookup(), {{"", 28}});
  captured.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  captured.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 4}));
  captured.MakeInput("bias", core::symbolic::TensorType::kFloat, Shape({4}));
  captured.MakeNode("MatMul", {"x", "w"}, {"mm"});
  captured.MakeNode("Add", {"mm", "bias"}, {"out"});
  core::builder::GraphBuilder &body = captured.MakeSubgraph("body");
  body.MakeNode("Identity", {"mm"}, {"body_out"});
  body.MakeOutput("body_out");
  AddSubgraphReference(captured, "body", "body", "body_result");
  core::builder::GraphGraph captured_graph(captured);
  EXPECT_TRUE(captured_graph.IsUsedBySubgraph("mm"));
  EXPECT_EQ(pattern.Match(captured_graph, captured.Nodes()[0]).pattern, nullptr);
}

TEST(MatMulReshape2Of3Pattern, RejectsMatrixResultAndBatchShapeChanges) {
  onnx_patterns::MatMulReshape2Of3Pattern pattern;

  core::builder::GraphBuilder matrix("matrix", SchemaLookup(), {{"", 28}});
  matrix.MakeInput("left", core::symbolic::TensorType::kFloat, Shape({13, 4, 1, 49}));
  matrix.MakeInput("right", core::symbolic::TensorType::kFloat, Shape({52, 7, 8}));
  AddShape(matrix, "left_shape", {52, 7, 7});
  AddShape(matrix, "out_shape", {13, 4, 7, 8});
  matrix.MakeNode("Reshape", {"left", "left_shape"}, {"left3"});
  matrix.MakeNode("MatMul", {"left3", "right"}, {"mm"});
  matrix.MakeNode("Reshape", {"mm", "out_shape"}, {"out"});
  SeedShape(matrix, "left3", {52, 7, 7});
  SeedShape(matrix, "mm", {52, 7, 8});
  SeedShape(matrix, "out", {13, 4, 7, 8});
  core::builder::GraphGraph matrix_graph(matrix);
  EXPECT_EQ(pattern.Match(matrix_graph, matrix.Nodes()[1]).pattern, nullptr);

  core::builder::GraphBuilder result("result", SchemaLookup(), {{"", 28}});
  result.MakeInput("left", core::symbolic::TensorType::kFloat, Shape({13, 4, 7, 7}));
  result.MakeInput("right", core::symbolic::TensorType::kFloat, Shape({52, 7, 8}));
  AddShape(result, "left_shape", {52, 7, 7});
  AddShape(result, "out_shape", {13, 4, 7, 8});
  result.MakeNode("Reshape", {"left", "left_shape"}, {"left3"});
  result.MakeNode("MatMul", {"left3", "right"}, {"mm"});
  result.MakeNode("Reshape", {"mm", "out_shape"}, {"out"});
  SeedShape(result, "left3", {52, 7, 7});
  SeedShape(result, "mm", {52, 7, 9});
  SeedShape(result, "out", {13, 4, 7, 8});
  core::builder::GraphGraph result_graph(result);
  EXPECT_EQ(pattern.Match(result_graph, result.Nodes()[1]).pattern, nullptr);

  core::builder::GraphBuilder batch("batch", SchemaLookup(), {{"", 28}});
  batch.MakeInput("left", core::symbolic::TensorType::kFloat, Shape({1, 1, 7, 7}));
  batch.MakeInput("right", core::symbolic::TensorType::kFloat, Shape({3, 4, 7, 8}));
  AddShape(batch, "left_shape", {1, 7, 7});
  AddShape(batch, "right_shape", {12, 7, 8});
  batch.MakeNode("Reshape", {"left", "left_shape"}, {"left3"});
  batch.MakeNode("Reshape", {"right", "right_shape"}, {"right3"});
  batch.MakeNode("MatMul", {"left3", "right3"}, {"out"});
  batch.MakeOutput("out", core::symbolic::TensorType::kFloat, Shape({12, 7, 8}));
  SeedShape(batch, "left3", {1, 7, 7});
  SeedShape(batch, "right3", {12, 7, 8});
  SeedShape(batch, "out", {12, 7, 8});
  core::builder::GraphGraph batch_graph(batch);
  EXPECT_EQ(pattern.Match(batch_graph, batch.Nodes()[2]).pattern, nullptr);
}

TEST(ReshapeMatMulReshapePattern, RejectsIncompatibleOriginalBatchBroadcast) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("left", core::symbolic::TensorType::kFloat, Shape({2, 6, 32, 128}));
  builder.MakeInput("right", core::symbolic::TensorType::kFloat, Shape({3, 4, 128, 64}));
  AddShape(builder, "left_shape", {12, 32, 128});
  AddShape(builder, "right_shape", {12, 128, 64});
  AddShape(builder, "out_shape", {2, 6, 32, 64});
  builder.MakeNode("Reshape", {"left", "left_shape"}, {"left3"});
  builder.MakeNode("Reshape", {"right", "right_shape"}, {"right3"});
  builder.MakeNode("MatMul", {"left3", "right3"}, {"mm"});
  builder.MakeNode("Reshape", {"mm", "out_shape"}, {"out"});
  SeedShape(builder, "left3", {12, 32, 128});
  SeedShape(builder, "right3", {12, 128, 64});
  SeedShape(builder, "mm", {12, 32, 64});
  SeedShape(builder, "out", {2, 6, 32, 64});
  core::builder::GraphGraph graph(builder);
  onnx_patterns::ReshapeMatMulReshapePattern pattern;
  EXPECT_EQ(pattern.Match(graph, builder.Nodes()[2]).pattern, nullptr);
}

TEST(MulMulMatMulPattern, RejectsGraphOutputIntermediate) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({32, 16}));
  builder.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({16, 64}));
  AddFloat(builder, "c1", {}, {0.4F});
  AddFloat(builder, "c2", {}, {0.6F});
  builder.MakeNode("Mul", {"x", "c1"}, {"left"});
  builder.MakeNode("Mul", {"y", "c2"}, {"right"});
  builder.MakeNode("MatMul", {"left", "right"}, {"out"});
  builder.MakeOutput("left", core::symbolic::TensorType::kFloat, Shape({32, 16}));
  core::builder::GraphGraph graph(builder);
  onnx_patterns::MulMulMatMulPattern pattern;
  EXPECT_TRUE(graph.IsOutput("left"));
  EXPECT_EQ(pattern.Match(graph, builder.Nodes()[2]).pattern, nullptr);
}

TEST(SwitchReshapeActivationPattern, RejectsPReluAndSoftmax) {
  onnx_patterns::SwitchReshapeActivationPattern pattern;

  core::builder::GraphBuilder prelu("prelu", SchemaLookup(), {{"", 28}});
  prelu.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  prelu.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 4}));
  prelu.MakeInput("slope", core::symbolic::TensorType::kFloat, Shape({2}));
  prelu.MakeNode("MatMul", {"x", "w"}, {"mm"});
  prelu.MakeNode("Transpose", {"mm"}, {"layout"}, "", "", PermAttr({1, 0}));
  prelu.MakeNode("PRelu", {"layout", "slope"}, {"out"});
  core::builder::GraphGraph prelu_graph(prelu);
  EXPECT_EQ(pattern.Match(prelu_graph, prelu.Nodes()[2]).pattern, nullptr);

  core::builder::GraphBuilder softmax("softmax", SchemaLookup(), {{"", 28}});
  softmax.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  softmax.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 4}));
  softmax.MakeNode("MatMul", {"x", "w"}, {"mm"});
  softmax.MakeNode("Transpose", {"mm"}, {"layout"}, "", "", PermAttr({1, 0}));
  softmax.MakeNode("Softmax", {"layout"}, {"out"}, "", "", IntAttr("axis", 0));
  core::builder::GraphGraph softmax_graph(softmax);
  EXPECT_EQ(pattern.Match(softmax_graph, softmax.Nodes()[2]).pattern, nullptr);
}

TEST(ShapeBasedMatMulToMulPattern, RejectsRankTwoTransposeRewrite) {
  core::builder::GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({3, 1}));
  builder.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({1, 4}));
  builder.MakeNode("MatMul", {"x", "y"}, {"mm"});
  builder.MakeNode("Transpose", {"mm"}, {"out"}, "", "", PermAttr({1, 0}));
  core::builder::GraphGraph graph(builder);
  onnx_patterns::ShapeBasedMatMulToMulPattern pattern;
  EXPECT_EQ(pattern.Match(graph, builder.Nodes()[0]).pattern, nullptr);
}

TEST(TransposeMatMulPattern, RejectsTwoInputGemmBeforeOpset11) {
  core::builder::GraphBuilder builder("g", SchemaLookup());
  builder.SetOpsetVersion("", 10);
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({128, 32}));
  builder.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({128, 64}));
  builder.MakeNode("Transpose", {"x"}, {"xt"}, "", "", PermAttr({1, 0}));
  builder.MakeNode("MatMul", {"xt", "y"}, {"out"});
  SeedShape(builder, "xt", {32, 128});
  core::builder::GraphGraph graph(builder);
  onnx_patterns::TransposeMatMulPattern pattern;
  EXPECT_EQ(pattern.Match(graph, builder.Nodes()[1]).pattern, nullptr);
}

TEST(MatMulPatterns, RejectsForeignDomainAdjacentNodes) {
  core::builder::GraphBuilder add("add", SchemaLookup(), {{"", 28}});
  add.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  add.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 4}));
  add.MakeInput("bias", core::symbolic::TensorType::kFloat, Shape({4}));
  add.MakeNode("MatMul", {"x", "w"}, {"mm"});
  add.MakeNode("Add", {"mm", "bias"}, {"out"});
  SetNodeDomain(add, 1, "custom.domain");
  core::builder::GraphGraph add_graph(add);
  onnx_patterns::MatMulAddPattern add_pattern;
  EXPECT_EQ(add_pattern.Match(add_graph, add.Nodes()[0]).pattern, nullptr);

  core::builder::GraphBuilder mul("mul", SchemaLookup(), {{"", 28}});
  mul.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  mul.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({3, 4}));
  AddFloat(mul, "c1", {}, {2.0F});
  AddFloat(mul, "c2", {}, {3.0F});
  mul.MakeNode("Mul", {"x", "c1"}, {"left"});
  mul.MakeNode("Mul", {"y", "c2"}, {"right"});
  mul.MakeNode("MatMul", {"left", "right"}, {"out"});
  SetNodeDomain(mul, 0, "custom.domain");
  core::builder::GraphGraph mul_graph(mul);
  onnx_patterns::MulMulMatMulPattern mul_pattern;
  EXPECT_EQ(mul_pattern.Match(mul_graph, mul.Nodes()[2]).pattern, nullptr);

  core::builder::GraphBuilder layout("layout", SchemaLookup(), {{"", 28}});
  layout.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3}));
  layout.MakeInput("w", core::symbolic::TensorType::kFloat, Shape({3, 4}));
  layout.MakeNode("MatMul", {"x", "w"}, {"mm"});
  layout.MakeNode("Transpose", {"mm"}, {"transposed"}, "", "", PermAttr({1, 0}));
  layout.MakeNode("Relu", {"transposed"}, {"out"});
  SetNodeDomain(layout, 1, "custom.domain");
  core::builder::GraphGraph layout_graph(layout);
  onnx_patterns::SwitchReshapeActivationPattern layout_pattern;
  EXPECT_EQ(layout_pattern.Match(layout_graph, layout.Nodes()[2]).pattern, nullptr);

  core::builder::GraphBuilder shape("shape", SchemaLookup(), {{"", 28}});
  shape.MakeInput("x", core::symbolic::TensorType::kFloat, Shape({2, 3, 1}));
  shape.MakeInput("y", core::symbolic::TensorType::kFloat, Shape({2, 1, 4}));
  shape.MakeNode("MatMul", {"x", "y"}, {"mm"});
  shape.MakeNode("Transpose", {"mm"}, {"out"}, "", "", PermAttr({0, 2, 1}));
  SetNodeDomain(shape, 1, "custom.domain");
  core::builder::GraphGraph shape_graph(shape);
  onnx_patterns::ShapeBasedMatMulToMulPattern shape_pattern;
  const auto shape_match = shape_pattern.Match(shape_graph, shape.Nodes()[0]);
  ASSERT_EQ(shape_match.pattern, &shape_pattern);
  ASSERT_EQ(shape_match.nodes.size(), 2u);
  EXPECT_EQ(shape_match.nodes[1], nullptr);
}

} // namespace
} // namespace Test
