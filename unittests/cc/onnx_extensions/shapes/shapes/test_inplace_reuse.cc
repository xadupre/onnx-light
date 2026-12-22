// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0
//
// Tests for the structural in-place reuse guess
// (:cpp:func:`core::compute::ComputeInPlaceReuse`). The analysis is
// driven entirely by the shapes inferred into a ``ShapesContext`` and by
// value lifetimes, so each test runs shape inference on a small graph and
// then checks which (output, input) reuse opportunities are reported.

#include "onnx_core/compute/inplace_reuse.h"

#include "onnx_core/compute/compute_context.h"
#include "onnx_core/compute/execution_plan.h"
#include "onnx_core/compute/result_lifetime.h"
#include "onnx_core/shapes/dispatch_table.h"
#include "onnx_core/shapes/shape_inference.h"
#include "onnx_core/shapes/shapes_context.h"
#include "onnx_proto/onnx.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::compute::ComputeContext;
using core::compute::ComputeInPlaceReuse;
using core::compute::ComputeResultLifetimeInfo;
using core::compute::InPlaceReuse;
using core::compute::InPlaceReuseKind;
using core::compute::WriteInPlaceReuseToMetadata;
using core::shapes::ShapesContext;
using core::symbolic::SymDim;
using core::symbolic::SymShape;
using core::symbolic::SymTensor;
using core::symbolic::TensorType;

namespace Test {

namespace {

NodeProto MakeNode(const std::string &op_type, const std::vector<std::string> &inputs,
                   const std::vector<std::string> &outputs) {
  NodeProto node;
  node.set_op_type(op_type);
  for (const auto &in : inputs) {
    node.add_input(in);
  }
  for (const auto &out : outputs) {
    node.add_output(out);
  }
  return node;
}

void SetTensorType(ValueInfoProto &vi, TensorProto::DataType elem_type,
                   const std::vector<int64_t> &shape) {
  TypeProto *tp = vi.add_type();
  TypeProto::Tensor *tt = tp->add_tensor_type();
  tt->set_elem_type(static_cast<int>(elem_type));
  TensorShapeProto *sp = tt->add_shape();
  for (int64_t d : shape) {
    sp->add_dim()->set_dim_value(d);
  }
}

void SetFloatTensorType(ValueInfoProto &vi, const std::vector<int64_t> &shape) {
  SetTensorType(vi, TensorProto::DataType::FLOAT, shape);
}

NodeProto MakeCastNode(const std::string &input, const std::string &output,
                       TensorProto::DataType to) {
  NodeProto node = MakeNode("Cast", {input}, {output});
  AttributeProto *attr = node.add_attribute();
  attr->set_name("to");
  attr->set_i(static_cast<int64_t>(to));
  return node;
}

ValueInfoProto *AddInput(GraphProto &graph, const std::string &name,
                         const std::vector<int64_t> &shape) {
  ValueInfoProto *vi = graph.add_input();
  vi->set_name(name);
  SetFloatTensorType(*vi, shape);
  return vi;
}

ValueInfoProto *AddOutput(GraphProto &graph, const std::string &name,
                          const std::vector<int64_t> &shape) {
  ValueInfoProto *vi = graph.add_output();
  vi->set_name(name);
  SetFloatTensorType(*vi, shape);
  return vi;
}

ValueInfoProto *AddTypedOutput(GraphProto &graph, const std::string &name,
                               TensorProto::DataType elem_type, const std::vector<int64_t> &shape) {
  ValueInfoProto *vi = graph.add_output();
  vi->set_name(name);
  SetTensorType(*vi, elem_type, shape);
  return vi;
}

} // namespace

TEST(OnnxOptimInPlaceReuse, ResultLifetimeInfoGroupsPerNodeData) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  auto *init = graph.add_initializer();
  init->set_name("W");
  init->set_data_type(TensorProto::DataType::FLOAT);
  init->add_dims(1);
  init->add_float_data(1.0f);
  *graph.add_node() = MakeNode("Add", {"X", "W"}, {"T"});
  *graph.add_node() = MakeNode("Abs", {"T"}, {"Y"});

  const core::compute::ResultLifetimeInfo lifetime =
      ComputeResultLifetimeInfo(graph, /*allow_input_overwrite=*/false);

  ASSERT_EQ(lifetime.size(), 2u);
  EXPECT_TRUE(lifetime[0].release_after.empty());
  const std::set<std::string> not_used_after(lifetime[0].not_used_after.begin(),
                                             lifetime[0].not_used_after.end());
  EXPECT_EQ(not_used_after, (std::set<std::string>{"W", "X"}));
  EXPECT_EQ(lifetime[1].release_after, (std::vector<std::string>{"T"}));
  EXPECT_TRUE(lifetime[1].not_used_after.empty());
  EXPECT_EQ(lifetime.producer.at("T"), 0);
  EXPECT_EQ(lifetime.last_use.at("T"), 1);
}

TEST(OnnxOptimInPlaceReuse, UnusedOutputLifetimeProtectsDeclarationsAndSkipsEmptyNames) {
  GraphProto graph;
  AddInput(graph, "X", {1});
  AddOutput(graph, "Y", {1});
  *graph.add_node() = MakeNode("Custom", {"X"}, {"unused", "Y", ""});
  const auto graph_lifetime = ComputeResultLifetimeInfo(graph, false);
  EXPECT_EQ(graph_lifetime[0].release_after, (std::vector<std::string>{"unused"}));
  EXPECT_EQ(graph_lifetime[0].not_used_after, (std::vector<std::string>{"X"}));
  EXPECT_EQ(graph_lifetime.producer.count(""), 0u);
  EXPECT_EQ(graph_lifetime.last_use.count(""), 0u);

  FunctionProto function;
  function.add_input("X");
  function.add_output("Y");
  *function.add_node() = graph.node(0);
  const auto function_lifetime = ComputeResultLifetimeInfo(function, false);
  EXPECT_EQ(function_lifetime[0].release_after, graph_lifetime[0].release_after);
  EXPECT_EQ(function_lifetime[0].not_used_after, graph_lifetime[0].not_used_after);
}

// A linear chain of element-wise Abs nodes: every node but the first (whose
// input is the declared graph input) may reuse its input buffer in place.
TEST(OnnxOptimInPlaceReuse, AbsChainReusesIntermediates) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"B"});
  *graph.add_node() = MakeNode("Abs", {"B"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  std::vector<std::vector<InPlaceReuse>> reuse = ComputeInPlaceReuse(graph, ctx);
  ASSERT_EQ(reuse.size(), 3u);
  // Node 0 reads the declared graph input X, which must not be overwritten.
  EXPECT_TRUE(reuse[0].empty());
  // Nodes 1 and 2 may reuse their (intermediate) input buffer.
  ASSERT_EQ(reuse[1].size(), 1u);
  EXPECT_EQ(reuse[1][0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
  ASSERT_EQ(reuse[2].size(), 1u);
  EXPECT_EQ(reuse[2][0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
}

TEST(OnnxOptimInPlaceReuse, OversizedSymbolicDimensionSkipsByteSizeAnalysis) {
  ShapesContext ctx;
  ctx.Set("large",
          SymTensor(nullptr, TensorType::kFloat, SymShape{SymDim(std::string(5000, 'x'))}));
  ctx.Set("small", SymTensor(nullptr, TensorType::kFloat, SymShape{SymDim("batch")}));
  std::unordered_map<std::string, std::optional<core::expressions::DimType>> cache;
  EXPECT_FALSE(core::compute::GetCachedByteSizeExpr(ctx, "large", cache).has_value());
  EXPECT_TRUE(core::compute::GetCachedByteSizeExpr(ctx, "small", cache).has_value());

  ctx.Set("other",
          SymTensor(nullptr, TensorType::kFloat, SymShape{SymDim(std::string(5000, 'y'))}));
  core::expressions::SimplifiedExpressionCache simplified;
  const NodeProto node = MakeNode("Add", {"large", "small"}, {"other"});
  EXPECT_TRUE(core::compute::ComputeSingleNodeReuse(node, 1, ctx, {}, {{"large", 0}, {"small", 0}},
                                                    {{"large", 1}, {"small", 1}}, cache, simplified)
                  .empty());
  ctx.Set("same", SymTensor(nullptr, TensorType::kFloat, ctx.Get("large").Shape()));
  const NodeProto same = MakeNode("Abs", {"large"}, {"same"});
  const auto reuse = core::compute::ComputeSingleNodeReuse(same, 1, ctx, {}, {{"large", 0}},
                                                           {{"large", 1}}, cache, simplified);
  ASSERT_EQ(reuse.size(), 1u);
  EXPECT_EQ(reuse[0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
}

// An intermediate that is read by more than one later node cannot be reused
// before its last use.
TEST(OnnxOptimInPlaceReuse, ValueReadTwiceIsReusedOnlyAtLastUse) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"B"});
  *graph.add_node() = MakeNode("Add", {"A", "B"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  std::vector<std::vector<InPlaceReuse>> reuse = ComputeInPlaceReuse(graph, ctx);
  ASSERT_EQ(reuse.size(), 3u);
  EXPECT_TRUE(reuse[0].empty());
  // A is still alive (read by node 2), so node 1 must not reuse it.
  EXPECT_TRUE(reuse[1].empty());
  // node 2 is the last use of both A and B; the first compatible input wins.
  ASSERT_EQ(reuse[2].size(), 1u);
  EXPECT_EQ(reuse[2][0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
}

// A Transpose may still reuse its input buffer when the byte size matches even
// though the shape layout differs.
TEST(OnnxOptimInPlaceReuse, TransposeWithSameByteSizeIsReportedAsEqual) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  // Abs keeps the shape; each Transpose changes the layout but keeps the same
  // element count and dtype, so both opportunities are reported as kEqual.
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  NodeProto transpose = MakeNode("Transpose", {"A"}, {"B"});
  *graph.add_node() = transpose;
  *graph.add_node() = MakeNode("Transpose", {"B"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  std::vector<std::vector<InPlaceReuse>> reuse = ComputeInPlaceReuse(graph, ctx);
  ASSERT_EQ(reuse.size(), 3u);
  EXPECT_TRUE(reuse[0].empty());
  ASSERT_EQ(reuse[1].size(), 1u);
  EXPECT_EQ(reuse[1][0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
  ASSERT_EQ(reuse[2].size(), 1u);
  EXPECT_EQ(reuse[2][0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
}

// A Transpose whose input has a symbolic batch dimension is reported as
// kEqual: the byte-size expressions for [batch,4,4] and [4,batch,4] are
// both "64*batch" after simplification, so the buffer sizes are equal.
TEST(OnnxOptimInPlaceReuse, TransposeWithSymbolicDimIsReportedAsEqual) {
  GraphProto graph;
  graph.set_name("g");

  // Declare minimal input/output so the graph proto is valid; the actual
  // shapes are supplied to the ShapesContext manually below.
  graph.add_input()->set_name("X");
  graph.add_output()->set_name("Y");

  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Transpose", {"A"}, {"Y"});

  // Provide symbolic shapes directly — X and A share [batch, 4, 4]; the
  // Transpose output Y has the same elements rearranged as [4, batch, 4].
  ShapesContext ctx;
  ctx.Set("X",
          SymTensor(nullptr, TensorType::kFloat, SymShape{SymDim("batch"), SymDim(4), SymDim(4)}));
  ctx.Set("A",
          SymTensor(nullptr, TensorType::kFloat, SymShape{SymDim("batch"), SymDim(4), SymDim(4)}));
  ctx.Set("Y",
          SymTensor(nullptr, TensorType::kFloat, SymShape{SymDim(4), SymDim("batch"), SymDim(4)}));

  std::vector<std::vector<InPlaceReuse>> reuse = ComputeInPlaceReuse(graph, ctx);
  ASSERT_EQ(reuse.size(), 2u);
  // Node 0: Abs(X) → A — X is a declared graph input, must not be overwritten.
  EXPECT_TRUE(reuse[0].empty());
  // Node 1: Transpose(A) → Y — A's buffer equals Y's byte size, so kEqual.
  ASSERT_EQ(reuse[1].size(), 1u);
  EXPECT_EQ(reuse[1][0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
}

// A square-matrix Transpose ([4,4] -> [4,4]) has identical input and output
// shapes, so SameStorage returns true and the reuse is classified as kEqual.
TEST(OnnxOptimInPlaceReuse, TransposeSquareShapeIsReportedAsEqual) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {4, 4});
  AddOutput(graph, "Y", {4, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Transpose", {"A"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  std::vector<std::vector<InPlaceReuse>> reuse = ComputeInPlaceReuse(graph, ctx);
  ASSERT_EQ(reuse.size(), 2u);
  EXPECT_TRUE(reuse[0].empty());
  ASSERT_EQ(reuse[1].size(), 1u);
  EXPECT_EQ(reuse[1][0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
}

// The buffer of a declared graph output must survive, so it is never offered
// as a reusable input to a later node.
TEST(OnnxOptimInPlaceReuse, GraphOutputInputIsNotReused) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {2, 2});
  AddOutput(graph, "A", {2, 2});
  AddOutput(graph, "Y", {2, 2});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  std::vector<std::vector<InPlaceReuse>> reuse = ComputeInPlaceReuse(graph, ctx);
  ASSERT_EQ(reuse.size(), 2u);
  EXPECT_TRUE(reuse[0].empty());
  // A is a declared graph output; node 1 must not overwrite it in place.
  EXPECT_TRUE(reuse[1].empty());
}

// When the only compatible input buffer is strictly larger than the output,
// the opportunity is still reported but flagged as ``kGreater``.
TEST(OnnxOptimInPlaceReuse, LargerInputBufferIsReportedAsGreater) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {4});
  AddTypedOutput(graph, "Y", TensorProto::DataType::INT32, {4});
  // A is INT64 (32 bytes); Y is INT32 (16 bytes). A's buffer is strictly
  // larger than Y, so Y may still reuse it in place.
  *graph.add_node() = MakeCastNode("X", "A", TensorProto::DataType::INT64);
  *graph.add_node() = MakeCastNode("A", "Y", TensorProto::DataType::INT32);

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  std::vector<std::vector<InPlaceReuse>> reuse = ComputeInPlaceReuse(graph, ctx);
  ASSERT_EQ(reuse.size(), 2u);
  // Node 0 reads the declared graph input X.
  EXPECT_TRUE(reuse[0].empty());
  // Node 1 reuses the larger intermediate A buffer for its smaller output.
  ASSERT_EQ(reuse[1].size(), 1u);
  EXPECT_EQ(reuse[1][0], (InPlaceReuse{0, 0, InPlaceReuseKind::kGreater}));

  ComputeContext compute;
  compute.ComputeInPlaceReuseGraph(graph, ctx);
  EXPECT_EQ(std::get<int64_t>(std::get<core::expressions::DimType>(
                compute.NodeMemory(1).at(core::compute::kNodeMemoryAfterBytesKey))),
            48);
  EXPECT_EQ(std::get<int64_t>(std::get<core::expressions::DimType>(
                compute.NodeMemory(1).at(core::compute::kNodeMemoryReleasedBytesKey))),
            0);
}

// When both a same-sized and a strictly larger input are available for the
// same output, the same-sized (kEqual) input is preferred even when the
// larger one appears first in the input list.
TEST(OnnxOptimInPlaceReuse, EqualSizedInputIsPreferredOverLarger) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {4});
  AddTypedOutput(graph, "Y", TensorProto::DataType::INT32, {4});
  // BIG (INT64, 32 bytes) is produced first and listed first; EQ (INT32,
  // 16 bytes) matches Y exactly. Both are last used by the consumer node.
  *graph.add_node() = MakeNode("P", {"X"}, {"BIG"});
  *graph.add_node() = MakeNode("Q", {"X"}, {"EQ"});
  *graph.add_node() = MakeNode("Consume", {"BIG", "EQ"}, {"Y"});

  // Populate the descriptors directly: the structural reuse guess depends only
  // on the inferred shapes/types, not on the op semantics.
  ShapesContext ctx;
  ctx.Set("X", SymTensor(nullptr, TensorType::kInt32, SymShape{4}));
  ctx.Set("BIG", SymTensor(nullptr, TensorType::kInt64, SymShape{4}));
  ctx.Set("EQ", SymTensor(nullptr, TensorType::kInt32, SymShape{4}));
  ctx.Set("Y", SymTensor(nullptr, TensorType::kInt32, SymShape{4}));

  std::vector<std::vector<InPlaceReuse>> reuse = ComputeInPlaceReuse(graph, ctx);
  ASSERT_EQ(reuse.size(), 3u);
  // The consumer (node 2) reuses EQ (input index 1), the same-sized buffer,
  // rather than the larger BIG buffer at the lower input index 0.
  ASSERT_EQ(reuse[2].size(), 1u);
  EXPECT_EQ(reuse[2][0], (InPlaceReuse{0, 1, InPlaceReuseKind::kEqual}));
}

// WriteInPlaceReuseToMetadata records the opportunities of each node into its
// ``metadata_props``, leaving nodes without any opportunity untouched.
TEST(OnnxOptimInPlaceReuse, WriteInPlaceReuseToMetadata) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"B"});
  *graph.add_node() = MakeNode("Abs", {"B"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  WriteInPlaceReuseToMetadata(graph, ctx);
  ASSERT_EQ(graph.node().size(), 3);
  // Node 0 reads the declared graph input X for the last time.
  ASSERT_EQ(graph.node()[0].metadata_props().size(), 1);
  EXPECT_EQ(std::string(graph.node()[0].metadata_props()[0].key()),
            std::string(core::compute::kNotUsedAfterMetadataKey));
  EXPECT_EQ(std::string(graph.node()[0].metadata_props()[0].value()), std::string("X"));
  ASSERT_EQ(graph.node()[1].metadata_props().size(), 2);
  EXPECT_EQ(std::string(graph.node()[1].metadata_props()[0].key()),
            std::string(core::compute::kInPlaceReuseMetadataKey));
  EXPECT_EQ(std::string(graph.node()[1].metadata_props()[0].value()), std::string("0:0:equal"));
  EXPECT_EQ(std::string(graph.node()[1].metadata_props()[1].key()),
            std::string(core::compute::kReleaseAfterMetadataKey));
  EXPECT_EQ(std::string(graph.node()[1].metadata_props()[1].value()), std::string("A"));
  ASSERT_EQ(graph.node()[2].metadata_props().size(), 2);
  EXPECT_EQ(std::string(graph.node()[2].metadata_props()[0].value()), std::string("0:0:equal"));
  EXPECT_EQ(std::string(graph.node()[2].metadata_props()[1].key()),
            std::string(core::compute::kReleaseAfterMetadataKey));
  EXPECT_EQ(std::string(graph.node()[2].metadata_props()[1].value()), std::string("B"));
}

// A strictly larger reused buffer is recorded with the ``greater`` kind, and an
// existing entry under the same key is replaced in place.
TEST(OnnxOptimInPlaceReuse, WriteInPlaceReuseToMetadataGreaterAndUpdate) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {4});
  AddTypedOutput(graph, "Y", TensorProto::DataType::INT32, {4});
  *graph.add_node() = MakeCastNode("X", "A", TensorProto::DataType::INT64);
  *graph.add_node() = MakeCastNode("A", "Y", TensorProto::DataType::INT32);
  // Pre-existing entry under the same key must be replaced, not duplicated.
  (*graph.mutable_node())[1].add_metadata(core::compute::kInPlaceReuseMetadataKey, "stale");

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  WriteInPlaceReuseToMetadata(graph, ctx);
  ASSERT_EQ(graph.node()[0].metadata_props().size(), 1);
  EXPECT_EQ(std::string(graph.node()[0].metadata_props()[0].key()),
            std::string(core::compute::kNotUsedAfterMetadataKey));
  EXPECT_EQ(std::string(graph.node()[0].metadata_props()[0].value()), std::string("X"));
  ASSERT_EQ(graph.node()[1].metadata_props().size(), 2);
  EXPECT_EQ(std::string(graph.node()[1].metadata_props()[0].value()), std::string("0:0:greater"));
  EXPECT_EQ(std::string(graph.node()[1].metadata_props()[1].key()),
            std::string(core::compute::kReleaseAfterMetadataKey));
  EXPECT_EQ(std::string(graph.node()[1].metadata_props()[1].value()), std::string("A"));
}

// By default a declared graph input is never overwritten in place, but when
// ``allow_input_overwrite`` is set the first node may reuse the input buffer
// once it reaches its last use.
TEST(OnnxOptimInPlaceReuse, AllowInputOverwriteReusesGraphInput) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  // Default: the graph input X must not be overwritten.
  std::vector<std::vector<InPlaceReuse>> reuse = ComputeInPlaceReuse(graph, ctx);
  ASSERT_EQ(reuse.size(), 2u);
  EXPECT_TRUE(reuse[0].empty());

  // Opt-in: node 0 is the last (and only) use of X, so it may reuse it.
  std::vector<std::vector<InPlaceReuse>> reuse_ovw =
      ComputeInPlaceReuse(graph, ctx, /*allow_input_overwrite=*/true);
  ASSERT_EQ(reuse_ovw.size(), 2u);
  ASSERT_EQ(reuse_ovw[0].size(), 1u);
  EXPECT_EQ(reuse_ovw[0][0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
  ASSERT_EQ(reuse_ovw[1].size(), 1u);
  EXPECT_EQ(reuse_ovw[1][0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
}

// Even with ``allow_input_overwrite`` set, an input that is read by more than
// one node is only reused at its last use, and an input that is also a graph
// output is still protected.
TEST(OnnxOptimInPlaceReuse, AllowInputOverwriteRespectsLifetimes) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  // X feeds two nodes, so node 0 must not overwrite it; node 1 is the last use.
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Add", {"X", "A"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  std::vector<std::vector<InPlaceReuse>> reuse =
      ComputeInPlaceReuse(graph, ctx, /*allow_input_overwrite=*/true);
  ASSERT_EQ(reuse.size(), 2u);
  // X is still alive (read by node 1), so node 0 must not reuse it.
  EXPECT_TRUE(reuse[0].empty());
  // Node 1 is the last use of X; the first compatible input wins.
  ASSERT_EQ(reuse[1].size(), 1u);
  EXPECT_EQ(reuse[1][0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
}

// A graph input that is also a declared graph output must never be reused,
// even when ``allow_input_overwrite`` is set, since it must outlive the run.
TEST(OnnxOptimInPlaceReuse, AllowInputOverwriteKeepsInputThatIsAlsoOutput) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {2, 2});
  AddOutput(graph, "X", {2, 2});
  AddOutput(graph, "Y", {2, 2});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  std::vector<std::vector<InPlaceReuse>> reuse =
      ComputeInPlaceReuse(graph, ctx, /*allow_input_overwrite=*/true);
  ASSERT_EQ(reuse.size(), 1u);
  // X is also a declared output, so it is protected regardless of the option.
  EXPECT_TRUE(reuse[0].empty());
}

// The ComputeContext class stores the per-node reuse result and exposes it
// through Size()/Reuse()/NodeReuse(), matching the free-function output.
TEST(OnnxOptimInPlaceReuse, ComputeContextStoresResult) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"B"});
  *graph.add_node() = MakeNode("Abs", {"B"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  ComputeContext inplace;
  EXPECT_TRUE(inplace.Empty());
  EXPECT_EQ(inplace.Size(), 0u);
  inplace.ComputeInPlaceReuseGraph(graph, ctx);

  EXPECT_FALSE(inplace.Empty());
  ASSERT_EQ(inplace.Size(), 3u);
  // The stored result matches the free-function wrapper.
  EXPECT_EQ(inplace.Reuse(), ComputeInPlaceReuse(graph, ctx));
  EXPECT_TRUE(inplace.NodeReuse(0).empty());
  ASSERT_EQ(inplace.NodeReuse(1).size(), 1u);
  EXPECT_EQ(inplace.NodeReuse(1)[0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
  ASSERT_EQ(inplace.NodeReuse(2).size(), 1u);
  EXPECT_EQ(inplace.NodeReuse(2)[0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));

  // NodeReuse rejects an out-of-bounds index.
  EXPECT_THROW(inplace.NodeReuse(3), std::out_of_range);

  // Clear empties the stored result, recomputation refills it.
  inplace.Clear();
  EXPECT_TRUE(inplace.Empty());
}

// ComputeContext honours allow_input_overwrite just like the free function.
TEST(OnnxOptimInPlaceReuse, ComputeContextAllowInputOverwrite) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  ComputeContext inplace;
  inplace.ComputeInPlaceReuseGraph(graph, ctx, /*allow_input_overwrite=*/true);
  ASSERT_EQ(inplace.Size(), 2u);
  ASSERT_EQ(inplace.NodeReuse(0).size(), 1u);
  EXPECT_EQ(inplace.NodeReuse(0)[0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
}

// ComputeContext::WriteToMetadata records the same triplets as the free
// function and rejects a graph whose node count no longer matches the result.
TEST(OnnxOptimInPlaceReuse, ComputeContextWriteToMetadata) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"B"});
  *graph.add_node() = MakeNode("Abs", {"B"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  ComputeContext inplace;
  inplace.ComputeInPlaceReuseGraph(graph, ctx);
  inplace.WriteToMetadata(graph);
  ASSERT_EQ(graph.node().size(), 3);
  ASSERT_EQ(graph.node()[0].metadata_props().size(), 1);
  EXPECT_EQ(std::string(graph.node()[0].metadata_props()[0].key()),
            std::string(core::compute::kNotUsedAfterMetadataKey));
  EXPECT_EQ(std::string(graph.node()[0].metadata_props()[0].value()), std::string("X"));
  ASSERT_EQ(graph.node()[1].metadata_props().size(), 2);
  EXPECT_EQ(std::string(graph.node()[1].metadata_props()[0].value()), std::string("0:0:equal"));
  EXPECT_EQ(std::string(graph.node()[1].metadata_props()[1].key()),
            std::string(core::compute::kReleaseAfterMetadataKey));
  EXPECT_EQ(std::string(graph.node()[1].metadata_props()[1].value()), std::string("A"));
  ASSERT_EQ(graph.node()[2].metadata_props().size(), 2);
  EXPECT_EQ(std::string(graph.node()[2].metadata_props()[0].value()), std::string("0:0:equal"));
  EXPECT_EQ(std::string(graph.node()[2].metadata_props()[1].key()),
            std::string(core::compute::kReleaseAfterMetadataKey));
  EXPECT_EQ(std::string(graph.node()[2].metadata_props()[1].value()), std::string("B"));

  // Writing into a graph with a different node count is rejected.
  GraphProto smaller;
  smaller.set_name("g");
  *smaller.add_node() = MakeNode("Abs", {"X"}, {"A"});
  EXPECT_THROW(inplace.WriteToMetadata(smaller), std::invalid_argument);
}

// When value_tags are passed, released values with the "shape" tag are stored
// in ReleaseAfterShapeTagged and written to kReleaseAfterShapeTagMetadataKey.
TEST(OnnxOptimInPlaceReuse, ComputeContextShapeTagReleaseInfo) {
  // Graph: Shape(X) -> S, Reshape(X, S) -> Y
  // S is the output of Shape, so it should be tagged "shape".
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {2, 3});
  AddOutput(graph, "Y", {2, 3});
  auto *shape_node = graph.add_node();
  shape_node->set_op_type("Shape");
  shape_node->add_input("X");
  shape_node->add_output("S");
  auto *reshape_node = graph.add_node();
  reshape_node->set_op_type("Reshape");
  reshape_node->add_input("X");
  reshape_node->add_input("S");
  reshape_node->add_output("Y");

  ShapesContext ctx;
  ctx.SetOpsetVersion("", 18);
  ctx.ComputeShapeGraph(graph);

  // Build value_tags: mark "S" as shape-tagged (as InferValueAndNodeTags would).
  const std::unordered_map<std::string, std::string> value_tags = {{"S", "shape"}};

  ComputeContext inplace;
  inplace.ComputeInPlaceReuseGraph(graph, ctx, false, value_tags);

  ASSERT_EQ(inplace.Size(), 2u);
  // S is released after the Reshape node (node 1).
  EXPECT_TRUE(inplace.NodeReleaseAfterShapeTagged(0).empty());
  EXPECT_EQ(inplace.NodeReleaseAfterShapeTagged(1), (std::vector<std::string>{"S"}));

  // ReleaseAfterShapeTagged matches the per-node accessors.
  ASSERT_EQ(inplace.ReleaseAfterShapeTagged().size(), 2u);
  EXPECT_TRUE(inplace.ReleaseAfterShapeTagged()[0].empty());
  EXPECT_EQ(inplace.ReleaseAfterShapeTagged()[1], (std::vector<std::string>{"S"}));
}

// WriteToMetadata writes kReleaseAfterShapeTagMetadataKey when shape-tagged
// values exist in the release list.
TEST(OnnxOptimInPlaceReuse, ComputeContextWriteToMetadataShapeTag) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {2, 3});
  AddOutput(graph, "Y", {2, 3});
  auto *shape_node = graph.add_node();
  shape_node->set_op_type("Shape");
  shape_node->add_input("X");
  shape_node->add_output("S");
  auto *reshape_node = graph.add_node();
  reshape_node->set_op_type("Reshape");
  reshape_node->add_input("X");
  reshape_node->add_input("S");
  reshape_node->add_output("Y");

  ShapesContext ctx;
  ctx.SetOpsetVersion("", 18);
  ctx.ComputeShapeGraph(graph);

  const std::unordered_map<std::string, std::string> value_tags = {{"S", "shape"}};
  ComputeContext inplace;
  inplace.ComputeInPlaceReuseGraph(graph, ctx, false, value_tags);
  inplace.WriteToMetadata(graph);

  // Node 0 (Shape) has no release and no in-place reuse, and X is still used
  // by the following node, so no metadata is written.
  EXPECT_EQ(graph.node()[0].metadata_props().size(), 0);

  // Node 1 (Reshape): releases S which is shape-tagged, and this is the last
  // use of declared graph input X.
  bool found_release_after = false;
  bool found_shape_tag = false;
  bool found_not_used_after = false;
  for (int i = 0; i < static_cast<int>(graph.node()[1].metadata_props().size()); ++i) {
    const auto &prop = graph.node()[1].metadata_props()[i];
    if (prop.key() == std::string(core::compute::kReleaseAfterMetadataKey)) {
      EXPECT_EQ(prop.value(), std::string("S"));
      found_release_after = true;
    }
    if (prop.key() == std::string(core::compute::kReleaseAfterShapeTagMetadataKey)) {
      EXPECT_EQ(prop.value(), std::string("S"));
      found_shape_tag = true;
    }
    if (prop.key() == std::string(core::compute::kNotUsedAfterMetadataKey)) {
      EXPECT_EQ(prop.value(), std::string("X"));
      found_not_used_after = true;
    }
  }
  EXPECT_TRUE(found_release_after);
  EXPECT_TRUE(found_shape_tag);
  EXPECT_TRUE(found_not_used_after);
}

// Without value_tags, ReleaseAfterShapeTagged is all-empty and
// kReleaseAfterShapeTagMetadataKey is not written.
TEST(OnnxOptimInPlaceReuse, ComputeContextNoValueTagsYieldsEmptyShapeTagged) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"Y"});

  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  ComputeContext inplace;
  inplace.ComputeInPlaceReuseGraph(graph, ctx);
  inplace.WriteToMetadata(graph);

  ASSERT_EQ(inplace.Size(), 2u);
  // Without value_tags the shape-tagged vector is itself empty.
  EXPECT_TRUE(inplace.ReleaseAfterShapeTagged().empty());

  // kReleaseAfterShapeTagMetadataKey must not appear in metadata.
  for (int n = 0; n < static_cast<int>(graph.node().size()); ++n) {
    for (int i = 0; i < static_cast<int>(graph.node()[n].metadata_props().size()); ++i) {
      EXPECT_NE(std::string(graph.node()[n].metadata_props()[i].key()),
                std::string(core::compute::kReleaseAfterShapeTagMetadataKey));
    }
  }
}

TEST(OnnxOptimInPlaceReuse, ComputeEventActionNames) {
  using core::compute::ComputeEventAction;
  using core::compute::ComputeEventActionName;
  EXPECT_STREQ(ComputeEventActionName(ComputeEventAction::kInPlace), "inplace");
  EXPECT_STREQ(ComputeEventActionName(ComputeEventAction::kRelease), "release");
  EXPECT_STREQ(ComputeEventActionName(ComputeEventAction::kReleaseShapeTag), "release_shape_tag");
}

TEST(OnnxOptimInPlaceReuse, ComputeContextDecisionEvents) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {2, 3});
  AddOutput(graph, "Y", {2, 3});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Shape", {"X"}, {"S"});
  *graph.add_node() = MakeNode("Reshape", {"A", "S"}, {"Y"});

  ShapesContext ctx;
  ctx.SetOpsetVersion("", 18);
  ctx.ComputeShapeGraph(graph);

  ComputeContext inplace;
  EXPECT_FALSE(inplace.events_enabled());
  EXPECT_TRUE(inplace.Events().empty());
  inplace.ComputeInPlaceReuseGraph(graph, ctx, false, {{"S", "shape"}});
  EXPECT_TRUE(inplace.Events().empty());

  inplace.set_events_enabled(true);
  inplace.ClearEvents();
  inplace.ComputeInPlaceReuseGraph(graph, ctx, false, {{"S", "shape"}});

  using core::compute::ComputeEventAction;
  int inplace_count = 0;
  int release_count = 0;
  int shape_release_count = 0;
  bool found_expected_inplace = false;
  for (const auto &ev : inplace.Events()) {
    if (ev.action == ComputeEventAction::kInPlace) {
      ++inplace_count;
      if (ev.node_index == 2 && ev.output_index == 0 && ev.input_index == 0 &&
          ev.kind == InPlaceReuseKind::kEqual) {
        found_expected_inplace = true;
      }
    } else if (ev.action == ComputeEventAction::kRelease) {
      ++release_count;
    } else if (ev.action == ComputeEventAction::kReleaseShapeTag) {
      ++shape_release_count;
      EXPECT_EQ(ev.name, "S");
      EXPECT_EQ(ev.node_index, 2);
    }
  }
  EXPECT_EQ(inplace_count, 1);
  EXPECT_EQ(release_count, 2);
  EXPECT_EQ(shape_release_count, 1);
  EXPECT_TRUE(found_expected_inplace);

  inplace.ClearEvents();
  EXPECT_TRUE(inplace.Events().empty());
}

TEST(OnnxOptimInPlaceReuse, UnusedOutputsReleaseAtProducer) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {1});
  AddOutput(graph, "Y", {1});
  *graph.add_node() = MakeNode("Shape", {"X"}, {"dimensions"});
  *graph.add_node() = MakeNode("Neg", {"X"}, {"unused"});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"Y"});

  ComputeContext ctx;
  ctx.ComputeShapes(graph);
  ctx.ComputeValueAndNodeTags(graph);
  ctx.set_events_enabled(true);
  ctx.ComputeInPlaceReuseGraph(graph, ctx.Shapes(), false, ctx.ValueTags());
  ctx.ComputePeakMemory(graph, core::symbolic::Device::kCPU);

  using core::compute::ComputeEventAction;
  using core::runtime::ExecuteActionKind;
  const auto lifetime = ComputeResultLifetimeInfo(graph, false);
  const auto plan = ctx.BuildExecutionPlan(graph);
  const std::vector<std::string> names{"dimensions", "unused"};
  for (std::size_t i = 0; i < names.size(); ++i) {
    SCOPED_TRACE(names[i]);
    EXPECT_EQ(lifetime[i].release_after, (std::vector<std::string>{names[i]}));
    EXPECT_EQ(ctx.ReleaseAfterShapeTagged()[i],
              (i == 0 ? std::vector<std::string>{names[i]} : std::vector<std::string>{}));
    int releases = 0;
    int shape_releases = 0;
    for (const auto &event : ctx.Events()) {
      if (event.name != names[i]) {
        continue;
      }
      EXPECT_EQ(event.node_index, static_cast<int>(i));
      releases += event.action == ComputeEventAction::kRelease;
      shape_releases += event.action == ComputeEventAction::kReleaseShapeTag;
    }
    EXPECT_EQ(releases, 1);
    EXPECT_EQ(shape_releases, i == 0 ? 1 : 0);

    const auto total = std::get<int64_t>(std::get<core::expressions::DimType>(
        ctx.NodeMemory(i).at(core::compute::kNodeMemoryTotalBytesKey)));
    const auto retained = std::get<int64_t>(std::get<core::expressions::DimType>(
        ctx.NodeMemory(i + 1).at(core::compute::kNodeMemoryAlreadyAllocatedBytesKey)));
    EXPECT_EQ(total - retained, i == 0 ? 8 : 4);
    int deletes = 0;
    std::size_t executed_node = graph.node().size();
    for (const auto &action : plan.actions()) {
      if (action.kind() == ExecuteActionKind::kExecuteNode) {
        executed_node = action.node_index();
      }
      if (action.name() == names[i] && (action.kind() == ExecuteActionKind::kRemoveBuffer ||
                                        action.kind() == ExecuteActionKind::kRemoveShape)) {
        ++deletes;
        EXPECT_EQ(action.node_index(), i);
        EXPECT_EQ(executed_node, i);
        EXPECT_EQ(action.kind(),
                  i == 0 ? ExecuteActionKind::kRemoveShape : ExecuteActionKind::kRemoveBuffer);
      }
    }
    EXPECT_EQ(deletes, 1);
  }
  EXPECT_TRUE(lifetime[2].release_after.empty());
}

// WriteInPlaceReuseToMetadata free function also accepts value_tags and writes
// kReleaseAfterShapeTagMetadataKey accordingly.
TEST(OnnxOptimInPlaceReuse, WriteInPlaceReuseToMetadataWithShapeTags) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {2, 3});
  AddOutput(graph, "Y", {2, 3});
  auto *shape_node = graph.add_node();
  shape_node->set_op_type("Shape");
  shape_node->add_input("X");
  shape_node->add_output("S");
  auto *reshape_node = graph.add_node();
  reshape_node->set_op_type("Reshape");
  reshape_node->add_input("X");
  reshape_node->add_input("S");
  reshape_node->add_output("Y");

  ShapesContext ctx;
  ctx.SetOpsetVersion("", 18);
  ctx.ComputeShapeGraph(graph);

  const std::unordered_map<std::string, std::string> value_tags = {{"S", "shape"}};
  WriteInPlaceReuseToMetadata(graph, ctx, value_tags);

  bool found_shape_tag = false;
  for (int i = 0; i < static_cast<int>(graph.node()[1].metadata_props().size()); ++i) {
    if (std::string(graph.node()[1].metadata_props()[i].key()) ==
        std::string(core::compute::kReleaseAfterShapeTagMetadataKey)) {
      EXPECT_EQ(std::string(graph.node()[1].metadata_props()[i].value()), std::string("S"));
      found_shape_tag = true;
    }
  }
  EXPECT_TRUE(found_shape_tag);
}

TEST(OnnxOptimInPlaceReuse, WriteInPlaceReuseEncodesRetainedLegacyShapeNames) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {2, 3});
  AddOutput(graph, "Y", {2, 3});
  *graph.add_node() = MakeNode("Shape", {"X"}, {"S%raw"});
  *graph.add_node() = MakeNode("Reshape", {"X", "S%raw"}, {"Y"});
  graph.node()[1].add_metadata(core::compute::kReleaseAfterShapeTagMetadataKey, "S%raw");

  ShapesContext ctx;
  ctx.SetOpsetVersion("", 18);
  ctx.ComputeShapeGraph(graph);

  WriteInPlaceReuseToMetadata(graph, ctx);

  const NodeProto &reshape = graph.node()[1];
  std::string encoding;
  std::string release_after;
  std::string release_after_shape_tag;
  for (const auto &entry : reshape.metadata_props()) {
    if (entry.key() == core::compute::kLifetimeNamesEncodingMetadataKey) {
      encoding = entry.value();
    } else if (entry.key() == core::compute::kReleaseAfterMetadataKey) {
      release_after = entry.value();
    } else if (entry.key() == core::compute::kReleaseAfterShapeTagMetadataKey) {
      release_after_shape_tag = entry.value();
    }
  }
  EXPECT_EQ(encoding, "percent");
  EXPECT_EQ(release_after, "S%25raw");
  EXPECT_EQ(release_after_shape_tag, "S%25raw");
  EXPECT_NO_THROW(core::runtime::ExecutionPlan{graph});
}

// ComputeContext::Compute runs shape inference, value tagging, in-place reuse
// and peak memory in one call, holding every result alive in the context.
TEST(OnnxOptimInPlaceReuse, ComputeContextComputeOrchestration) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"B"});
  *graph.add_node() = MakeNode("Abs", {"B"}, {"Y"});

  ComputeContext ctx;
  ctx.Compute(graph);

  // Shapes were inferred and are held alive by the context.
  EXPECT_TRUE(ctx.Shapes().Has("A"));
  EXPECT_TRUE(ctx.Shapes().Has("Y"));
  // In-place reuse / release info was computed for every node.
  EXPECT_EQ(ctx.Size(), 3u);
  // Abs has no registered estimator, so its additional peak memory is zero.
  ASSERT_EQ(ctx.PeakMemory().size(), 3u);
  EXPECT_EQ(ctx.NodePeakMemory(0).worst_case.AsInt(), 0);
}

TEST(OnnxOptimInPlaceReuse, MemoryBoundariesRetainReusedBuffers) {
  GraphProto graph;
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"Y"});
  ComputeContext ctx;
  ctx.Compute(graph);

  ASSERT_EQ(ctx.NodeReuse(1).size(), 1u);
  EXPECT_EQ(ComputeResultLifetimeInfo(graph, false)[1].release_after,
            (std::vector<std::string>{"A"}));
  const auto scalar = [&](std::size_t i, const char *key) {
    return std::get<int64_t>(std::get<core::expressions::DimType>(ctx.NodeMemory(i).at(key)));
  };
  EXPECT_EQ(scalar(0, core::compute::kNodeMemoryBeforeBytesKey), 48);
  EXPECT_EQ(scalar(0, core::compute::kNodeMemoryDuringBytesKey), 96);
  EXPECT_EQ(scalar(0, core::compute::kNodeMemoryAfterBytesKey), 96);
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryBeforeBytesKey), 96);
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryDuringBytesKey), 96);
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryAfterBytesKey), 96);
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryReleasedBytesKey), 0);
}

TEST(OnnxOptimInPlaceReuse, MemoryBoundariesIncludeFinalReleasesAndScratch) {
  core::shapes::RegisterComputePeakMemoryFn(
      "test.memory_boundaries", "Scratch", core::symbolic::Device::kCPU,
      [](core::symbolic::Device, const NodeProto &, const std::vector<SymShape> &) {
        return int64_t{128};
      });
  GraphProto graph;
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 8});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Scratch", {"A"}, {"Y", "unused"});
  graph.mutable_node()->at(1).set_domain("test.memory_boundaries");
  ComputeContext ctx;
  for (const char *name : {"X", "A"}) {
    ctx.Shapes().Set(name, SymTensor(nullptr, TensorType::kFloat, SymShape{3, 4}));
  }
  for (const char *name : {"Y", "unused"}) {
    ctx.Shapes().Set(name, SymTensor(nullptr, TensorType::kFloat, SymShape{3, 8}));
  }
  ctx.ComputeInPlaceReuseGraph(graph, ctx.Shapes());
  ASSERT_TRUE(ctx.NodeReuse(1).empty());
  const auto scalar = [&](std::size_t i, const char *key) {
    return std::get<int64_t>(std::get<core::expressions::DimType>(ctx.NodeMemory(i).at(key)));
  };
  EXPECT_EQ(scalar(0, core::compute::kNodeMemoryAfterBytesKey),
            scalar(1, core::compute::kNodeMemoryBeforeBytesKey));
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryBeforeBytesKey), 96);
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryDuringBytesKey), 288);
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryAfterBytesKey), 144);
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryReleasedBytesKey), 144);
  for (int repeat = 0; repeat < 2; ++repeat) {
    ctx.ComputePeakMemory(graph, core::symbolic::Device::kCPU);
    EXPECT_EQ(scalar(1, core::compute::kNodeMemoryDuringBytesKey), 416);
    EXPECT_EQ(scalar(1, core::compute::kNodeMemoryAfterBytesKey), 144);
    EXPECT_EQ(scalar(1, core::compute::kNodeMemoryReleasedBytesKey), 272);
    EXPECT_EQ(scalar(1, core::compute::kNodeMemoryTotalBytesKey), 288);
  }
  ctx.ComputePeakMemory(graph, core::symbolic::Device::kGPU0);
  const auto &maximum = ctx.NodePeakMemory(1).worst_case;
  EXPECT_EQ(maximum.AsInt(), 0);
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryDuringBytesKey), 288);
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryReleasedBytesKey), 144);
}

TEST(OnnxOptimInPlaceReuse, MemoryBoundariesPreserveSymbolicSizes) {
  GraphProto graph;
  graph.add_input()->set_name("X");
  graph.add_output()->set_name("Y");
  *graph.add_node() = MakeCastNode("X", "A", TensorProto::DataType::DOUBLE);
  *graph.add_node() = MakeNode("Copy", {"A"}, {"Y"});
  graph.mutable_node()->at(1).set_domain("test.memory_boundaries");
  ComputeContext ctx;
  const SymShape shape{SymDim("N"), SymDim(4)};
  ctx.Shapes().Set("X", SymTensor(nullptr, TensorType::kFloat, shape));
  ctx.Shapes().Set("A", SymTensor(nullptr, TensorType::kDouble, shape));
  ctx.Shapes().Set("Y", SymTensor(nullptr, TensorType::kFloat, shape));
  ctx.ComputeInPlaceReuseGraph(graph, ctx.Shapes());
  const auto scalar = [&](std::size_t i, const char *key) {
    return std::get<core::expressions::DimType>(ctx.NodeMemory(i).at(key));
  };
  EXPECT_EQ(scalar(0, core::compute::kNodeMemoryAfterBytesKey),
            scalar(1, core::compute::kNodeMemoryBeforeBytesKey));
  const auto expected = [](const char *expression) {
    return core::expressions::simplify_dim_type(
        core::expressions::DimType{std::string(expression)});
  };
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryBeforeBytesKey), expected("48*N"));
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryDuringBytesKey), expected("64*N"));
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryAfterBytesKey), expected("32*N"));
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryReleasedBytesKey), expected("32*N"));
}

// ComputeContext::WriteToGraph pushes inferred shapes into value_info and the
// reuse / release info into node metadata.
TEST(OnnxOptimInPlaceReuse, ComputeContextWriteToGraph) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"B"});
  *graph.add_node() = MakeNode("Abs", {"B"}, {"Y"});

  ComputeContext ctx;
  ctx.Compute(graph);
  ctx.WriteToGraph(graph);

  // Inferred shape for the intermediate "A" is now recorded in value_info.
  bool found_value_info = false;
  for (const ValueInfoProto &vi : graph.value_info()) {
    if (std::string(vi.name()) == std::string("A")) {
      found_value_info = true;
    }
  }
  EXPECT_TRUE(found_value_info);

  // The release-after metadata is present on the node freeing "A".
  bool found_release = false;
  for (int i = 0; i < static_cast<int>(graph.node()[1].metadata_props().size()); ++i) {
    if (std::string(graph.node()[1].metadata_props()[i].key()) ==
        std::string(core::compute::kReleaseAfterMetadataKey)) {
      found_release = true;
    }
  }
  EXPECT_TRUE(found_release);
}

TEST(OnnxOptimInPlaceReuse, FunctionLifetimeProtectsDeclarations) {
  FunctionProto function;
  function.add_input("X");
  function.add_output("Y");
  function.add_output("Z");
  *function.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *function.add_node() = MakeNode("Abs", {"A"}, {"Y"});
  *function.add_node() = MakeNode("Abs", {"Y"}, {"Z"});

  ComputeContext ctx;
  ctx.ComputeShapes(function, {{"X", SymTensor(nullptr, TensorType::kFloat, SymShape{3, 4})}});
  const auto lifetime = ComputeResultLifetimeInfo(function, false);
  EXPECT_EQ(lifetime.graph_inputs, (std::unordered_set<std::string>{"X"}));
  EXPECT_EQ(lifetime.graph_outputs, (std::unordered_set<std::string>{"Y", "Z"}));
  EXPECT_TRUE(lifetime.graph_initializers.empty());
  ASSERT_EQ(lifetime.size(), 3u);
  EXPECT_EQ(lifetime[0].not_used_after, (std::vector<std::string>{"X"}));
  EXPECT_EQ(lifetime[1].release_after, (std::vector<std::string>{"A"}));
  EXPECT_TRUE(lifetime[2].release_after.empty());

  ctx.ComputeInPlaceReuseGraph(function, ctx.Shapes());
  EXPECT_EQ(ctx.Reuse(),
            core::compute::ComputeInPlaceReuseMatches(function, ctx.Shapes(), lifetime));
  EXPECT_TRUE(ctx.NodeReuse(0).empty());
  EXPECT_EQ(ctx.NodeReuse(1), (std::vector<InPlaceReuse>{{0, 0, InPlaceReuseKind::kEqual}}));
  EXPECT_TRUE(ctx.NodeReuse(2).empty());

  const auto overwrite_lifetime = ComputeResultLifetimeInfo(function, true);
  EXPECT_EQ(overwrite_lifetime.producer.at("X"), -1);
  EXPECT_EQ(overwrite_lifetime.keep.count("X"), 0u);
  ctx.ComputeInPlaceReuseGraph(function, ctx.Shapes(), true);
  EXPECT_EQ(ctx.NodeReuse(0), (std::vector<InPlaceReuse>{{0, 0, InPlaceReuseKind::kEqual}}));
  EXPECT_TRUE(ctx.NodeReuse(2).empty());
}

TEST(OnnxOptimInPlaceReuse, ComputeContextWriteToFunction) {
  FunctionProto function;
  function.add_input("X");
  function.add_output("Y");
  for (const std::string name : {"X", "Y"}) {
    auto *vi = function.add_value_info();
    vi->set_name(name);
    SetFloatTensorType(*vi, {1});
  }
  *function.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *function.add_node() = MakeNode("Abs", {"A"}, {"Y"});

  ComputeContext ctx;
  ctx.ComputeShapes(function, {{"X", SymTensor(nullptr, TensorType::kFloat, SymShape{3, 4})}});
  ctx.ComputeInPlaceReuseGraph(function, ctx.Shapes(), false, {{"A", "shape"}});
  const auto &peaks = ctx.ComputePeakMemory(function);
  ASSERT_EQ(peaks.size(), 2u);
  EXPECT_EQ(peaks[0].worst_case.AsInt(), 0);
  EXPECT_EQ(peaks[1].worst_case.AsInt(), 0);
  ctx.WriteToFunction(function);
  ctx.WriteToFunction(function);

  ASSERT_EQ(function.value_info_size(), 3u);
  std::set<std::string> names;
  for (const auto &vi : function.value_info()) {
    names.insert(vi.name());
    ASSERT_TRUE(vi.has_type() && vi.type().has_tensor_type());
    const auto &tensor_type = vi.type().tensor_type();
    EXPECT_EQ(tensor_type.elem_type(), static_cast<int>(TensorProto::DataType::FLOAT));
    ASSERT_EQ(tensor_type.shape().dim_size(), 2u);
    EXPECT_EQ(tensor_type.shape().dim()[0].dim_value(), 3);
    EXPECT_EQ(tensor_type.shape().dim()[1].dim_value(), 4);
  }
  EXPECT_EQ(names, (std::set<std::string>{"A", "X", "Y"}));
  std::unordered_map<std::string, std::string> metadata;
  for (const auto &entry : function.node()[1].metadata_props()) {
    metadata[entry.key()] = entry.value();
  }
  EXPECT_EQ(metadata.at(core::compute::kInPlaceReuseMetadataKey), "0:0:equal");
  EXPECT_EQ(metadata.at(core::compute::kReleaseAfterMetadataKey), "A");
  EXPECT_EQ(metadata.at(core::compute::kReleaseAfterShapeTagMetadataKey), "A");
  EXPECT_EQ(function.node()[0].metadata_props()[0].key(), core::compute::kNotUsedAfterMetadataKey);
  EXPECT_EQ(function.node()[0].metadata_props()[0].value(), "X");
  ASSERT_EQ(ctx.Memory().size(), 2u);
  EXPECT_EQ(std::get<int64_t>(std::get<core::expressions::DimType>(
                ctx.NodeMemory(0).at(core::compute::kNodeMemoryTotalBytesKey))),
            96);
  EXPECT_EQ(std::get<int64_t>(std::get<core::expressions::DimType>(
                ctx.NodeMemory(1).at(core::compute::kNodeMemoryOutputAllocationBytesKey))),
            0);

  function.add_node();
  EXPECT_THROW(ctx.WriteToFunction(function), std::invalid_argument);
}

TEST(OnnxOptimInPlaceReuse, FunctionPeakMemoryWritesMetadata) {
  core::shapes::RegisterComputePeakMemoryFn(
      "test.function", "Scratch", core::symbolic::Device::kCPU,
      [](core::symbolic::Device device, const NodeProto &,
         const std::vector<SymShape> &input_shapes) -> int64_t {
        EXPECT_EQ(device, core::symbolic::Device::kCPU);
        EXPECT_EQ(input_shapes.size(), 2u);
        EXPECT_EQ(input_shapes[0], (SymShape{3, 4}));
        EXPECT_EQ(input_shapes[1], SymShape{});
        return 128;
      });
  FunctionProto function;
  function.add_input("X");
  function.add_output("Y");
  auto *node = function.add_node();
  *node = MakeNode("Scratch", {"X", ""}, {"Y"});
  node->set_domain("test.function");
  ComputeContext ctx;
  ctx.Shapes().Set("X", SymTensor(nullptr, TensorType::kFloat, SymShape{3, 4}));
  ctx.Shapes().Set("Y", SymTensor(nullptr, TensorType::kFloat, SymShape{3, 4}));
  ctx.ComputeInPlaceReuseGraph(function, ctx.Shapes());
  EXPECT_EQ(ctx.ComputePeakMemory(function, core::symbolic::Device::kCPU),
            (std::vector<core::shapes::PeakMemoryEstimate>{128}));
  ctx.WriteToFunction(function);
  bool found_peak = false;
  for (const auto &entry : function.node()[0].metadata_props()) {
    if (entry.key() == core::compute::kNodePeakMemoryMetadataKey) {
      EXPECT_EQ(entry.value(), "128");
      found_peak = true;
    }
  }
  EXPECT_TRUE(found_peak);
}

// ComputeContext::BuildExecutionPlan derives the execution plan from the
// results held by the context.
TEST(OnnxOptimInPlaceReuse, ComputeContextBuildExecutionPlan) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"A"});
  *graph.add_node() = MakeNode("Abs", {"A"}, {"B"});
  *graph.add_node() = MakeNode("Abs", {"B"}, {"Y"});

  ComputeContext ctx;
  ctx.Compute(graph);
  core::runtime::ExecutionPlan plan = ctx.BuildExecutionPlan(graph);

  EXPECT_EQ(plan.num_nodes(), 3u);
  EXPECT_FALSE(plan.actions().empty());
  // Declared input / output are kept and never released.
  EXPECT_EQ(plan.keep().count("X"), 1u);
  EXPECT_EQ(plan.keep().count("Y"), 1u);
}

TEST(OnnxOptimInPlaceReuse, ComputeContextBuildExecutionPlanPreservesLiteralNames) {
  using core::runtime::ExecuteActionKind;
  for (const std::string &name :
       std::vector<std::string>{"shared;activation", ";shared;;activation;", "shared%3Bactivation",
                                "shared%25;activation", std::string(1024, 'a') + ";activation"}) {
    SCOPED_TRACE(name);
    GraphProto graph;
    graph.set_name("g");
    const std::string input = "input;value%3B";
    AddInput(graph, input, {3, 4});
    AddOutput(graph, "Y", {3, 4});
    *graph.add_node() = MakeNode("Abs", {input}, {name});
    *graph.add_node() = MakeNode("Neg", {input}, {"other"});
    *graph.add_node() = MakeNode("Add", {name, "other"}, {"Y"});

    ComputeContext ctx;
    ctx.set_events_enabled(true);
    ctx.Compute(graph);
    std::set<std::string> event_releases;
    for (const auto &event : ctx.Events()) {
      if (event.action == core::compute::ComputeEventAction::kRelease) {
        EXPECT_EQ(event.node_index, 2);
        event_releases.insert(event.name);
      }
    }
    EXPECT_EQ(event_releases, (std::set<std::string>{name, "other"}));

    // Repeated writes and standalone plans must use the same exact identities.
    for (int pass = 0; pass < 2; ++pass) {
      const auto computed_plan = ctx.BuildExecutionPlan(graph);
      const core::runtime::ExecutionPlan standalone_plan(graph);
      for (const auto *plan : {&computed_plan, &standalone_plan}) {
        std::set<std::string> releases;
        size_t release_count = 0;
        size_t unlock_count = 0;
        for (const auto &action : plan->actions()) {
          if (action.kind() == ExecuteActionKind::kRemoveBuffer) {
            EXPECT_EQ(action.node_index(), 2u);
            releases.insert(action.name());
            ++release_count;
          } else if (action.kind() == ExecuteActionKind::kUnlockInput) {
            EXPECT_EQ(action.name(), input);
            ++unlock_count;
          }
        }
        EXPECT_EQ(releases, event_releases);
        EXPECT_EQ(release_count, 2u);
        EXPECT_EQ(unlock_count, 1u);
      }
    }
  }
}

TEST(OnnxOptimInPlaceReuse, ComputeContextBuildExecutionPlanPreservesShapeNames) {
  using core::runtime::ExecuteActionKind;
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {2, 3});
  AddOutput(graph, "Y", {2, 3});
  const std::string name = "shared;activation%3B";
  *graph.add_node() = MakeNode("Shape", {"X"}, {name});
  *graph.add_node() = MakeNode("Reshape", {"X", name}, {"Y"});

  ShapesContext shapes;
  shapes.SetOpsetVersion("", 18);
  shapes.ComputeShapeGraph(graph);
  ComputeContext ctx;
  ctx.ComputeInPlaceReuseGraph(graph, shapes, false, {{name, "shape"}});
  const auto plan = ctx.BuildExecutionPlan(graph);
  size_t created = 0;
  size_t deleted = 0;
  for (const auto &action : plan.actions()) {
    if (action.kind() == ExecuteActionKind::kCreateShape) {
      EXPECT_EQ(action.name(), name);
      ++created;
    } else if (action.kind() == ExecuteActionKind::kRemoveShape) {
      EXPECT_EQ(action.name(), name);
      EXPECT_EQ(action.node_index(), 1u);
      ++deleted;
    }
    EXPECT_NE(action.kind(), ExecuteActionKind::kRemoveBuffer);
  }
  EXPECT_EQ(created, 1u);
  EXPECT_EQ(deleted, 1u);
}

TEST(OnnxOptimInPlaceReuse, ExecutionPlanLifetimeEncodingCompatibilityAndValidation) {
  GraphProto graph;
  graph.set_name("g");
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"literal%3Bname"});
  *graph.add_node() = MakeNode("Abs", {"literal%3Bname"}, {"Y"});
  auto &node = (*graph.mutable_node())[1];
  node.add_metadata(core::compute::kReleaseAfterMetadataKey, "literal%3Bname");
  const core::runtime::ExecutionPlan legacy_plan(graph);
  size_t releases = 0;
  for (const auto &action : legacy_plan.actions()) {
    if (action.kind() == core::runtime::ExecuteActionKind::kRemoveBuffer) {
      EXPECT_EQ(action.name(), "literal%3Bname");
      ++releases;
    }
  }
  EXPECT_EQ(releases, 1u);

  node.add_metadata(core::compute::kLifetimeNamesEncodingMetadataKey, "percent");
  for (const char *invalid : {"%", "%3", "%00", "%XY"}) {
    node.add_metadata(core::compute::kReleaseAfterMetadataKey, invalid);
    EXPECT_THROW(core::runtime::ExecutionPlan{graph}, std::invalid_argument);
  }
  node.add_metadata(core::compute::kLifetimeNamesEncodingMetadataKey, "unknown");
  EXPECT_THROW(core::runtime::ExecutionPlan{graph}, std::invalid_argument);
}

// A view (Identity) shares the buffer of its input: T stays alive until the
// last read of V, so Neg cannot overwrite T and Mul cannot overwrite V.
TEST(OnnxOptimInPlaceReuse, ViewKeepsAliasedValueAliveUntilLastRead) {
  GraphProto graph;
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"T"});
  *graph.add_node() = MakeNode("Identity", {"T"}, {"V"});
  *graph.add_node() = MakeNode("Neg", {"T"}, {"N"});
  *graph.add_node() = MakeNode("Mul", {"V", "N"}, {"Y"});
  ShapesContext ctx;
  ctx.ComputeShapeGraph(graph);

  const auto lifetime = ComputeResultLifetimeInfo(graph, false);
  EXPECT_EQ(lifetime.alias_parent, (core::compute::AliasParentMap{{"V", "T"}}));
  EXPECT_EQ(lifetime.last_use.at("T"), 3);
  const auto reuse = ComputeInPlaceReuse(graph, ctx);
  ASSERT_EQ(reuse.size(), 4u);
  EXPECT_TRUE(reuse[1].empty());
  EXPECT_TRUE(reuse[2].empty());
  ASSERT_EQ(reuse[3].size(), 1u);
  EXPECT_EQ(reuse[3][0], (InPlaceReuse{0, 1, InPlaceReuseKind::kEqual}));
}

// Once no view is read anymore, the last reader of the root may overwrite it,
// but not a node also reading one of its views.
TEST(OnnxOptimInPlaceReuse, AliasRootIsReusedAtTheEndOfItsGroup) {
  for (const bool reads_view : {false, true}) {
    SCOPED_TRACE(reads_view);
    GraphProto graph;
    AddInput(graph, "X", {3, 4});
    AddOutput(graph, "Y", {3, 4});
    *graph.add_node() = MakeNode("Abs", {"X"}, {"T"});
    *graph.add_node() = MakeNode("Identity", {"T"}, {"V"});
    *graph.add_node() = MakeNode("Abs", {"V"}, {"W"});
    *graph.add_node() =
        reads_view ? MakeNode("Mul", {"T", "V"}, {"N"}) : MakeNode("Neg", {"T"}, {"N"});
    *graph.add_node() = MakeNode("Add", {"N", "W"}, {"Y"});
    ShapesContext ctx;
    ctx.ComputeShapeGraph(graph);
    const auto reuse = ComputeInPlaceReuse(graph, ctx);
    ASSERT_EQ(reuse.size(), 5u);
    EXPECT_TRUE(reuse[2].empty());
    if (reads_view) {
      EXPECT_TRUE(reuse[3].empty());
    } else {
      ASSERT_EQ(reuse[3].size(), 1u);
      EXPECT_EQ(reuse[3][0], (InPlaceReuse{0, 0, InPlaceReuseKind::kEqual}));
    }

    ComputeContext compute;
    compute.Compute(graph);
    const auto plan = compute.BuildExecutionPlan(graph);
    std::string target = "none";
    for (const auto &action : plan.actions())
      if (action.kind() == core::runtime::ExecuteActionKind::kAllocateBuffer &&
          action.name() == "N")
        target = action.target();
    EXPECT_EQ(target, reads_view ? "" : "T");
  }
}

// A chain of views allocates a single buffer, released after the last view read.
TEST(OnnxOptimInPlaceReuse, ViewChainAllocatesOneBuffer) {
  GraphProto graph;
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"T"});
  *graph.add_node() = MakeNode("Identity", {"T"}, {"V"});
  *graph.add_node() = MakeNode("Identity", {"V"}, {"W"});
  *graph.add_node() = MakeNode("Neg", {"W"}, {"Y"});
  ComputeContext ctx;
  ctx.Compute(graph);
  const auto scalar = [&](std::size_t i, const char *key) {
    return std::get<int64_t>(std::get<core::expressions::DimType>(ctx.NodeMemory(i).at(key)));
  };
  EXPECT_EQ(scalar(1, core::compute::kNodeMemoryAfterBytesKey), 96);
  EXPECT_EQ(scalar(2, core::compute::kNodeMemoryAfterBytesKey), 96);
  EXPECT_EQ(scalar(3, core::compute::kNodeMemoryDuringBytesKey), 144);
  EXPECT_EQ(scalar(3, core::compute::kNodeMemoryReleasedBytesKey), 48);
}

// A planner cannot move the in-place reuse of an alias root before a read of
// one of its views.
TEST(OnnxOptimInPlaceReuse, ExecutionPlannerRejectsReuseBeforeViewRead) {
  GraphProto graph;
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Abs", {"X"}, {"T"});
  *graph.add_node() = MakeNode("Identity", {"T"}, {"V"});
  *graph.add_node() = MakeNode("Abs", {"V"}, {"W"});
  *graph.add_node() = MakeNode("Neg", {"T"}, {"N"});
  graph.mutable_node()->at(3).add_metadata(core::compute::kInPlaceReuseMetadataKey, "0:0:equal");
  *graph.add_node() = MakeNode("Add", {"N", "W"}, {"Y"});
  const auto planner = [](std::vector<size_t> order) { return [order](auto) { return order; }; };
  EXPECT_NO_THROW((core::runtime::ExecutionPlan{graph, planner({0, 1, 2, 3, 4})}));
  try {
    core::runtime::ExecutionPlan plan(graph, planner({0, 1, 3, 2, 4}));
    ADD_FAILURE() << "Invalid order was accepted.";
  } catch (const std::invalid_argument &error) {
    EXPECT_NE(std::string(error.what()).find("in-place reuse of 'T' precedes its last"),
              std::string::npos)
        << error.what();
  }
}

// A root read again by a subgraph capture of one of its views is not reused.
TEST(OnnxOptimInPlaceReuse, RootCapturedThroughViewIsNotReused) {
  ShapesContext ctx;
  for (const char *name : {"T", "V", "Y"})
    ctx.Set(name, SymTensor(nullptr, TensorType::kFloat, SymShape{3}));
  NodeProto node = MakeNode("Abs", {"T"}, {"Y"});
  AttributeProto *body = node.add_attribute();
  body->set_name("body");
  body->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *graph = body->add_g();
  *graph->add_node() = MakeNode("Neg", {"V"}, {"inner"});
  graph->add_output()->set_name("inner");
  std::unordered_map<std::string, std::optional<core::expressions::DimType>> cache;
  core::expressions::SimplifiedExpressionCache simplified;
  const auto reuse = [&](const core::compute::AliasParentMap &alias_parent) {
    return core::compute::ComputeSingleNodeReuse(node, 2, ctx, {}, {{"T", 0}}, {{"T", 2}}, cache,
                                                 simplified, alias_parent);
  };
  EXPECT_EQ(reuse({}).size(), 1u);
  EXPECT_TRUE(reuse({{"V", "T"}}).empty());
}

// A cyclic alias chain is rejected by the planner instead of looping forever.
TEST(OnnxOptimInPlaceReuse, ExecutionPlannerRejectsCyclicViews) {
  GraphProto graph;
  AddInput(graph, "X", {3, 4});
  AddOutput(graph, "Y", {3, 4});
  *graph.add_node() = MakeNode("Identity", {"A"}, {"B"});
  *graph.add_node() = MakeNode("Identity", {"B"}, {"A"});
  *graph.add_node() = MakeNode("Neg", {"A"}, {"Y"});
  const core::runtime::ExecutionPlanner planner = [](auto nodes) {
    std::vector<size_t> order(nodes.size());
    std::iota(order.begin(), order.end(), size_t{0});
    return order;
  };
  EXPECT_THROW((core::runtime::ExecutionPlan{graph, planner}), std::invalid_argument);
}

} // namespace Test
