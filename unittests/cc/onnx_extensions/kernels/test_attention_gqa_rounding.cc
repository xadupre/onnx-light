// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/float16_promote.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_extensions/patterns/attention/attention_pattern.h"
#include "onnx_op/operator_sets.h"
#include "onnx_proto/onnx_helper.h"

#include <memory>
#include <vector>

#include <gtest/gtest.h>

using namespace ONNX_LIGHT_NAMESPACE;

TEST(AttentionGQAPattern, PreservesFloat16FullyBlockedRows) {
  using core::symbolic::SymShape;
  using core::symbolic::TensorType;
  onnx_kernels::RegisterKernelFunctions();
  core::builder::GraphBuilder builder(
      "gqa",
      [](const std::string &op) { return onnx_op::GetAllOnnxOpSchemasWithHistory(op, false); },
      {{"", 23}});
  builder.MakeInput("query", TensorType::kFloat16, SymShape({1, 2, 1, 1}));
  for (const char *name : {"key", "value", "past_key", "past_value"})
    builder.MakeInput(name, TensorType::kFloat16, SymShape({1, 1, 1, 1}));
  builder.MakeInput("visible", TensorType::kBool, SymShape({1, 1, 1, 2}));
  builder.MakeInitializer(MakeInitializer<int64_t>("axis", {1}, {2}));
  builder.MakeInitializer(MakeInitializer<int64_t>("repeats", {5}, {1, 1, 2, 1, 1}));
  builder.MakeInitializer(MakeInitializer<int64_t>("shape", {4}, {0, 2, -1, 1}));
  builder.MakeInitializer(MakeInitializer<float>("zero", {}, {0}));
  builder.MakeInitializer(MakeInitializer<float>("blocked", {}, {-65504}));
  TensorProto scale;
  scale.set_name("scale");
  scale.set_data_type(TensorProto::FLOAT16);
  scale.int32_data().push_back(0x3c00);
  builder.MakeInitializer(std::move(scale));
  builder.MakeNode("Where", {"visible", "zero", "blocked"}, {"mask32"});
  NodeProto cast16 = MakeNode("Cast", {}, {});
  AddAttribute<int64_t>(cast16, "to", TensorProto::FLOAT16);
  NodeProto cast32 = MakeNode("Cast", {}, {});
  AddAttribute<int64_t>(cast32, "to", TensorProto::FLOAT);
  NodeProto concat = MakeNode("Concat", {}, {});
  AddAttribute<int64_t>(concat, "axis", 2);
  NodeProto transpose = MakeNode("Transpose", {}, {});
  AddAttribute<std::vector<int64_t>>(transpose, "perm", {0, 1, 3, 2});
  builder.MakeNode("Cast", {"mask32"}, {"mask"}, "", "", cast16.attribute());
  for (const std::string kv : {"key", "value"}) {
    builder.MakeNode("Concat", {"past_" + kv, kv}, {"present_" + kv}, "", "", concat.attribute());
    builder.MakeNode("Unsqueeze", {"present_" + kv, "axis"}, {kv + "_u"});
    builder.MakeNode("Tile", {kv + "_u", "repeats"}, {kv + "_t"});
    builder.MakeNode("Reshape", {kv + "_t", "shape"}, {kv + "_r"});
  }
  builder.MakeNode("Transpose", {"key_r"}, {"key_transposed"}, "", "", transpose.attribute());
  builder.MakeNode("MatMul", {"query", "key_transposed"}, {"scores"});
  builder.MakeNode("Mul", {"scores", "scale"}, {"scaled"});
  builder.MakeNode("Add", {"scaled", "mask"}, {"masked"});
  builder.MakeNode("Cast", {"masked"}, {"masked32"}, "", "", cast32.attribute());
  builder.MakeNode("Softmax", {"masked32"}, {"probs"});
  builder.MakeNode("Cast", {"probs"}, {"probs16"}, "", "", cast16.attribute());
  builder.MakeNode("MatMul", {"probs16", "value_r"}, {"Y"});
  builder.MakeOutput("Y");
  const core::runtime::NamedTensors feeds = {
      {"query", core::runtime::MakeFloat16Tensor({1, 2, 1, 1}, {2, 2})},
      {"key", core::runtime::MakeFloat16Tensor({1, 1, 1, 1}, {1})},
      {"past_key", core::runtime::MakeFloat16Tensor({1, 1, 1, 1}, {0})},
      {"value", core::runtime::MakeFloat16Tensor({1, 1, 1, 1}, {1})},
      {"past_value", core::runtime::MakeFloat16Tensor({1, 1, 1, 1}, {0})},
      {"visible", core::runtime::Tensor::FromBool({1, 1, 1, 2}, {false, false})}};
  const auto before = core::runtime::RunModel(builder.ToModel(), feeds);
  std::vector<std::unique_ptr<core::builder::PatternOptimization>> patterns;
  patterns.push_back(std::make_unique<onnx_patterns::AttentionGQAPattern>());
  core::builder::GraphGraph graph(builder, std::move(patterns));
  core::builder::ConstantFoldingOptions folding;
  folding.enabled = false;
  EXPECT_TRUE(graph.Optimize(-1, nullptr, folding).rewrites().empty());
  const auto after = core::runtime::RunModel(builder.ToModel(), feeds);
  ASSERT_EQ(before.size(), 1u);
  ASSERT_EQ(after.size(), 1u);
  ASSERT_EQ(before[0].element_count(), 2);
  ASSERT_EQ(after[0].element_count(), 2);
  const auto before_float = core::runtime::PromoteToFloat32(before[0]);
  const auto after_float = core::runtime::PromoteToFloat32(after[0]);
  for (int i = 0; i < 2; ++i) {
    EXPECT_FLOAT_EQ(before_float.AsFloat()[i], 0.5F);
    EXPECT_FLOAT_EQ(after_float.AsFloat()[i], before_float.AsFloat()[i]);
  }
}
