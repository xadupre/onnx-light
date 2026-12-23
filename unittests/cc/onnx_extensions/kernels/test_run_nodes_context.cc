// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_run_nodes_helpers.h"

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/compute/compute_context.h"
#include "onnx_core/compute/execute_action.h"
#include "onnx_core/compute/inplace_reuse.h"
#include "onnx_core/compute/peak_memory.h"
#include "onnx_proto/onnx_helper.h"

#include <gtest/gtest.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::DefaultOpset;
using core::runtime::DataType;
using core::runtime::ExecutionPlan;
using core::runtime::KernelContext;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeSession;
using core::runtime::Sequence;
using core::runtime::SliceTensorAlongAxis;
using core::runtime::Tensor;
using core::runtime::TensorFromProto;

static_assert(std::string_view(core::runtime::RuntimeEventActionName(
                  core::runtime::RuntimeEventAction::kRunNode)) == "run_node");
static_assert(std::string_view(core::runtime::RuntimeEventKindName(
                  core::runtime::RuntimeEventKind::kOutput)) == "output");

namespace Test {

using run_nodes_test::MakeNode;
using run_nodes_test::RunGraphViaSession;

TEST(RunNodes, RuntimeContextSetGetHas) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  EXPECT_FALSE(rt.Has("x"));
  rt.Set("x", Tensor::FromFloat("x", {1}, {7.0f}));
  EXPECT_TRUE(rt.Has("x"));
  EXPECT_FLOAT_EQ(rt.Get("x").AsFloat()[0], 7.0f);
  EXPECT_THROW(rt.Get("missing"), std::out_of_range);
}

TEST(RunNodes, RuntimeContextRemove) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat("x", {1}, {7.0f}));
  EXPECT_TRUE(rt.Remove("x"));
  EXPECT_FALSE(rt.Has("x"));
  EXPECT_THROW(rt.Get("x"), std::out_of_range);
  EXPECT_FALSE(rt.Remove("x"));
}

TEST(RunNodes, RuntimeContextEventLogSetReplaceRemove) {
  using core::runtime::RuntimeEventAction;
  using core::runtime::RuntimeEventKind;
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.events_enabled = true});
  EXPECT_TRUE(rt.events().empty());

  // Set -> add event with values populated (element_count <= 8). Default
  // kind for Set is "input".
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, -2.0f, 3.5f}));
  ASSERT_EQ(rt.events().size(), 1u);
  const auto &add_ev = rt.events()[0];
  EXPECT_EQ(add_ev.action, RuntimeEventAction::kAdd);
  EXPECT_EQ(add_ev.kind, RuntimeEventKind::kInput);
  EXPECT_EQ(add_ev.name, "x");
  // Inputs report node_index = -1 and the CPU device (-1).
  EXPECT_EQ(add_ev.node_index, -1);
  EXPECT_EQ(add_ev.device, -1);
  EXPECT_EQ(add_ev.data_type, static_cast<int32_t>(DataType::FLOAT));
  EXPECT_EQ(add_ev.shape, (std::vector<int64_t>{3}));
  EXPECT_EQ(add_ev.value_count, 3);
  EXPECT_FLOAT_EQ(static_cast<float>(add_ev.values[0]), 1.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(add_ev.values[1]), -2.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(add_ev.values[2]), 3.5f);
  // Unused slots of the fixed-size buffer stay zero-initialised.
  EXPECT_DOUBLE_EQ(add_ev.values[3], 0.0);
  EXPECT_DOUBLE_EQ(add_ev.values[7], 0.0);
  EXPECT_GT(add_ev.timestamp_ns, 0);

  // Put on the same name -> replace event. Default kind for Put is
  // "intermediate".
  rt.Put("x", Tensor::FromInt32("x", {2}, {7, 8}));
  ASSERT_EQ(rt.events().size(), 2u);
  EXPECT_EQ(rt.events()[1].action, RuntimeEventAction::kReplace);
  EXPECT_EQ(rt.events()[1].kind, RuntimeEventKind::kIntermediate);
  EXPECT_EQ(rt.events()[1].data_type, static_cast<int32_t>(DataType::INT32));
  EXPECT_EQ(rt.events()[1].value_count, 2);
  EXPECT_DOUBLE_EQ(rt.events()[1].values[0], 7.0);
  EXPECT_DOUBLE_EQ(rt.events()[1].values[1], 8.0);

  // Remove -> remove event with empty shape and value_count = 0.
  EXPECT_TRUE(rt.Remove("x"));
  ASSERT_EQ(rt.events().size(), 3u);
  EXPECT_EQ(rt.events()[2].action, RuntimeEventAction::kRemove);
  EXPECT_EQ(rt.events()[2].name, "x");
  EXPECT_TRUE(rt.events()[2].shape.empty());
  EXPECT_EQ(rt.events()[2].value_count, 0);

  // No-op remove -> no extra event.
  EXPECT_FALSE(rt.Remove("x"));
  EXPECT_EQ(rt.events().size(), 3u);

  // Large tensor (> kRuntimeEventValueLimit) -> data_type = -1, empty shape,
  // values truncated to the first kRuntimeEventValueLimit entries.
  rt.Put("big", Tensor::FromInt32("big", {9}, {0, 1, 2, 3, 4, 5, 6, 7, 8}));
  ASSERT_EQ(rt.events().size(), 4u);
  EXPECT_EQ(rt.events()[3].action, RuntimeEventAction::kAdd);
  EXPECT_EQ(rt.events()[3].data_type, -1);
  EXPECT_TRUE(rt.events()[3].shape.empty());
  EXPECT_EQ(rt.events()[3].value_count, 8);
  for (int32_t i = 0; i < 8; ++i) {
    EXPECT_DOUBLE_EQ(rt.events()[3].values[i], static_cast<double>(i));
  }

  // String tensor values land in string_values (numeric values buffer stays
  // zero-initialised).
  rt.Put("s", Tensor::FromStrings("s", {2}, {"a", "bc"}));
  ASSERT_EQ(rt.events().size(), 5u);
  EXPECT_EQ(rt.events()[4].data_type, static_cast<int32_t>(DataType::STRING));
  EXPECT_EQ(rt.events()[4].value_count, 2);
  EXPECT_EQ(rt.events()[4].string_values[0], "a");
  EXPECT_EQ(rt.events()[4].string_values[1], "bc");
  EXPECT_DOUBLE_EQ(rt.events()[4].values[0], 0.0);

  rt.ClearEvents();
  EXPECT_TRUE(rt.events().empty());
}

TEST(RunNodes, RuntimeContextEventLogCapturesRunGraphMutations) {
  // Smoke test: running a small chain of nodes through the dispatcher
  // populates the event log via SetOutput / Put on every produced tensor
  // and also appends one ``kRunNode`` event per dispatched node.
  using core::runtime::RuntimeEventAction;
  using core::runtime::RuntimeEventKind;
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.events_enabled = true});
  rt.Set("x", Tensor::FromFloat("x", {2}, {-1.0f, 2.0f}));
  rt.Set("z", Tensor::FromFloat("z", {2}, {10.0f, 20.0f}));
  rt.ClearEvents();

  std::vector<NodeProto> nodes;
  nodes.push_back(MakeNode("Abs", {"x"}, {"t"}));
  nodes.push_back(MakeNode("Add", {"t", "z"}, {"y"}));
  utils::RepeatedProtoField<NodeProto> node_field(nodes);
  core::runtime::ExecutionPlan plan(node_field, {});
  core::runtime::RuntimeSession session(plan);
  session.Run(rt);

  // Each node produces one tensor ``add`` event tagged as an
  // intermediate plus one ``run_node`` event summarising the dispatch.
  ASSERT_EQ(rt.events().size(), 4u);
  EXPECT_EQ(rt.events()[0].name, "t");
  EXPECT_EQ(rt.events()[0].action, RuntimeEventAction::kAdd);
  EXPECT_EQ(rt.events()[0].kind, RuntimeEventKind::kIntermediate);
  EXPECT_EQ(rt.events()[0].node_index, 0);
  EXPECT_EQ(rt.events()[0].device, -1);
  EXPECT_EQ(rt.events()[1].action, RuntimeEventAction::kRunNode);
  EXPECT_EQ(rt.events()[1].op_domain, "ai.onnx");
  EXPECT_EQ(rt.events()[1].op_type, "Abs");
  EXPECT_EQ(rt.events()[1].inputs, (std::vector<std::string>{"x"}));
  EXPECT_GE(rt.events()[1].duration_ns, 0);
  EXPECT_EQ(rt.events()[1].node_index, 0);
  EXPECT_EQ(rt.events()[2].name, "y");
  EXPECT_EQ(rt.events()[2].action, RuntimeEventAction::kAdd);
  EXPECT_EQ(rt.events()[2].kind, RuntimeEventKind::kIntermediate);
  EXPECT_EQ(rt.events()[2].node_index, 1);
  EXPECT_EQ(rt.events()[3].action, RuntimeEventAction::kRunNode);
  EXPECT_EQ(rt.events()[3].op_domain, "ai.onnx");
  EXPECT_EQ(rt.events()[3].op_type, "Add");
  EXPECT_EQ(rt.events()[3].inputs, (std::vector<std::string>{"t", "z"}));
  EXPECT_GE(rt.events()[3].duration_ns, 0);
  EXPECT_EQ(rt.events()[3].node_index, 1);
}

TEST(RunNodes, RuntimeContextEventLogCapturesAllocatorMemory) {
  // With an allocator attached and event logging on, every recorded event
  // carries the allocator's live and peak memory, and the ``run_node`` events
  // summarise the per-node dispatch (duration + memory) through summary().
  using core::runtime::RuntimeEventAction;
  core::runtime::SimpleRawBufferAllocator alloc(/*capacity=*/16);
  RuntimeContext rt(
      KernelContext(DefaultOpset(18)),
      core::runtime::RuntimeContextOptions{.allocator = &alloc, .events_enabled = true});
  rt.Set("x", Tensor::FromFloat("x", {2}, {-1.0f, 2.0f}));
  rt.Set("z", Tensor::FromFloat("z", {2}, {10.0f, 20.0f}));
  rt.ClearEvents();

  std::vector<NodeProto> nodes;
  nodes.push_back(MakeNode("Abs", {"x"}, {"t"}));
  nodes.push_back(MakeNode("Add", {"t", "z"}, {"y"}));
  utils::RepeatedProtoField<NodeProto> node_field(nodes);
  core::runtime::ExecutionPlan plan(node_field, {});
  core::runtime::RuntimeSession session(plan);
  session.Run(rt);

  ASSERT_FALSE(rt.events().empty());
  // The two inputs already consume two allocator buffers, so every event
  // recorded while running the graph reports a non-zero live footprint whose
  // peak never falls below the live value.
  bool saw_run_node = false;
  for (const auto &ev : rt.events()) {
    EXPECT_GT(ev.allocated_bytes, 0);
    EXPECT_GE(ev.peak_bytes, ev.allocated_bytes);
    const std::string text = ev.summary();
    EXPECT_NE(text.find("mem="), std::string::npos);
    EXPECT_NE(text.find("peak="), std::string::npos);
    if (ev.action == RuntimeEventAction::kRunNode) {
      saw_run_node = true;
      EXPECT_NE(text.find("took"), std::string::npos);
    }
  }
  EXPECT_TRUE(saw_run_node);
}

// ---------------------------------------------------------------------------
// Shape::product() tests
// ---------------------------------------------------------------------------
TEST(ShapeProduct, EmptyShapeIsScalarWithProduct1) {
  const core::runtime::Shape s{};
  EXPECT_EQ(s.product(), 1);
}

TEST(ShapeProduct, SingleDimensionEqualsItself) {
  const core::runtime::Shape s{7};
  EXPECT_EQ(s.product(), 7);
}

TEST(ShapeProduct, MultipleDimensionsMultipliedTogether) {
  const core::runtime::Shape s{2, 3, 4};
  EXPECT_EQ(s.product(), 24);
}

TEST(ShapeProduct, ZeroDimensionProducesZero) {
  const core::runtime::Shape s{4, 0, 3};
  EXPECT_EQ(s.product(), 0);
}

// ---------------------------------------------------------------------------
// TensorFromProto tests
// ---------------------------------------------------------------------------

TEST(TensorFromProto, FloatTypedField) {
  TensorProto tp;
  tp.set_name("w");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::FLOAT);
  tp.add_float_data(1.0f);
  tp.add_float_data(2.0f);

  Tensor t = TensorFromProto(tp);
  EXPECT_EQ(t.name, "w");
  EXPECT_EQ(t.shape, (std::vector<int64_t>{2}));
  EXPECT_EQ(t.data_type, static_cast<int32_t>(TensorProto::DataType::FLOAT));
  ASSERT_EQ(t.element_count(), 2);
  EXPECT_FLOAT_EQ(t.AsFloat()[0], 1.0f);
  EXPECT_FLOAT_EQ(t.AsFloat()[1], 2.0f);
}

TEST(TensorFromProto, FloatRawData) {
  TensorProto tp;
  tp.set_name("r");
  tp.ref_dims().push_back(3);
  tp.set_data_type(TensorProto::DataType::FLOAT);
  const float vals[] = {3.0f, 4.0f, 5.0f};
  const auto *raw_ptr = reinterpret_cast<const uint8_t *>(vals);
  tp.ref_raw_data() = std::vector<uint8_t>(raw_ptr, raw_ptr + sizeof(vals));

  Tensor t = TensorFromProto(tp);
  EXPECT_EQ(t.name, "r");
  ASSERT_EQ(t.element_count(), 3);
  EXPECT_FLOAT_EQ(t.AsFloat()[0], 3.0f);
  EXPECT_FLOAT_EQ(t.AsFloat()[1], 4.0f);
  EXPECT_FLOAT_EQ(t.AsFloat()[2], 5.0f);
}

TEST(TensorFromProto, Int64TypedField) {
  TensorProto tp;
  tp.set_name("i64");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::INT64);
  tp.add_int64_data(100);
  tp.add_int64_data(-200);

  Tensor t = TensorFromProto(tp);
  EXPECT_EQ(t.data_type, static_cast<int32_t>(TensorProto::DataType::INT64));
  ASSERT_EQ(t.element_count(), 2);
  EXPECT_EQ(t.AsInt64()[0], 100);
  EXPECT_EQ(t.AsInt64()[1], -200);
}

TEST(TensorFromProto, Int32TypedField) {
  TensorProto tp;
  tp.set_name("i32");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::INT32);
  tp.add_int32_data(7);
  tp.add_int32_data(-3);

  Tensor t = TensorFromProto(tp);
  EXPECT_EQ(t.data_type, static_cast<int32_t>(TensorProto::DataType::INT32));
  ASSERT_EQ(t.element_count(), 2);
  EXPECT_EQ(t.AsInt32()[0], 7);
  EXPECT_EQ(t.AsInt32()[1], -3);
}

TEST(TensorFromProto, ScalarNoShape) {
  // Scalar TensorProto has no dims entry.
  TensorProto tp;
  tp.set_name("s");
  tp.set_data_type(TensorProto::DataType::FLOAT);
  tp.add_float_data(42.0f);

  Tensor t = TensorFromProto(tp);
  EXPECT_TRUE(t.shape.empty());
  EXPECT_EQ(t.element_count(), 1);
  EXPECT_FLOAT_EQ(t.AsFloat()[0], 42.0f);
}

TEST(RunNodes, SliceTensorAlongAxisKeepsInputAllocator) {
  core::runtime::SimpleRawBufferAllocator alloc(2);
  const Tensor input = Tensor::FromFloat("x", {2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, &alloc);

  ASSERT_TRUE(input.has_allocation());
  EXPECT_EQ(alloc.allocated_count(), 1u);

  const Tensor slice = SliceTensorAlongAxis(input, 0, 1, "slice_row");

  EXPECT_TRUE(slice.has_allocation());
  EXPECT_EQ(slice.allocation_owner(), input.allocation_owner());
  EXPECT_EQ(alloc.allocated_count(), 2u);
  ASSERT_EQ(slice.shape, (std::vector<int64_t>{3}));
  const float *values = slice.AsFloat();
  EXPECT_FLOAT_EQ(values[0], 4.0f);
  EXPECT_FLOAT_EQ(values[1], 5.0f);
  EXPECT_FLOAT_EQ(values[2], 6.0f);
}

TEST(RunNodes, SliceTensorAlongAxisUsesInlineStorageWithoutAllocator) {
  const Tensor input = Tensor::FromFloat("x", {2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

  ASSERT_FALSE(input.has_allocation());

  const Tensor slice = SliceTensorAlongAxis(input, 0, 0, "slice_row");

  EXPECT_FALSE(slice.has_allocation());
  EXPECT_EQ(slice.name, "x_slice");
  ASSERT_EQ(slice.shape, (std::vector<int64_t>{3}));
  EXPECT_EQ(slice.data.size(), 3u * sizeof(float));
  const float *values = slice.AsFloat();
  EXPECT_FLOAT_EQ(values[0], 1.0f);
  EXPECT_FLOAT_EQ(values[1], 2.0f);
  EXPECT_FLOAT_EQ(values[2], 3.0f);
}

TEST(RuntimeContextCollectExternalInputs, FlatNodes) {
  std::vector<NodeProto> nodes;
  nodes.push_back(MakeNode("Mul", {"x", "y"}, {"t"}));
  nodes.push_back(MakeNode("Sub", {"t", "z"}, {"out"}));
  nodes.push_back(MakeNode("Add", {"out", "x"}, {"final"}));

  auto inputs = core::runtime::RuntimeSession::CollectExternalInputs(nodes);
  EXPECT_EQ(inputs, std::vector<std::string>({"x", "y", "z"}));
}

TEST(RuntimeContextCollectExternalInputs, EmptyNodes) {
  std::vector<NodeProto> nodes;
  EXPECT_TRUE(core::runtime::RuntimeSession::CollectExternalInputs(nodes).empty());
}

TEST(RuntimeContextCollectExternalInputs, SkipsEmptyAndProducedNames) {
  std::vector<NodeProto> nodes;
  // Optional input "" must be ignored; output "t" produced internally
  // must not be reported as external.
  nodes.push_back(MakeNode("Resize", {"X", "", "scales"}, {"t"}));
  nodes.push_back(MakeNode("Abs", {"t"}, {"Y"}));

  auto inputs = core::runtime::RuntimeSession::CollectExternalInputs(nodes);
  EXPECT_EQ(inputs, std::vector<std::string>({"X", "scales"}));
}

TEST(RuntimeContextCollectExternalInputs, SubgraphCapturesOuterValues) {
  // Build an If node whose then_branch reads "cap1" from the outer
  // scope and whose else_branch reads "cap2"; "cond" feeds the If
  // input and "produced" is produced by an earlier node in the set.
  GraphProto then_branch;
  *then_branch.add_node() = MakeNode("Add", {"cap1", "produced"}, {"then_out"});
  then_branch.add_output()->set_name("then_out");

  GraphProto else_branch;
  *else_branch.add_node() = MakeNode("Add", {"cap2", "produced"}, {"else_out"});
  else_branch.add_output()->set_name("else_out");

  NodeProto if_node = MakeNode("If", {"cond"}, {"y"});
  AttributeProto *attr_then = if_node.add_attribute();
  attr_then->set_name("then_branch");
  attr_then->set_type(AttributeProto::AttributeType::GRAPH);
  *attr_then->mutable_g() = then_branch;
  AttributeProto *attr_else = if_node.add_attribute();
  attr_else->set_name("else_branch");
  attr_else->set_type(AttributeProto::AttributeType::GRAPH);
  *attr_else->mutable_g() = else_branch;

  std::vector<NodeProto> nodes;
  nodes.push_back(MakeNode("Identity", {"x"}, {"produced"}));
  nodes.push_back(if_node);

  auto inputs = core::runtime::RuntimeSession::CollectExternalInputs(nodes);
  // "produced" is produced by the outer set and must not be reported.
  // Order is first-seen.
  EXPECT_EQ(inputs, std::vector<std::string>({"x", "cond", "cap1", "cap2"}));
}

TEST(RuntimeContextCollectExternalInputs, SubgraphLocalNamesShadowOuter) {
  // Subgraph defines its own formal input "x", an initializer "k",
  // and produces "tmp" internally — none of these should be reported.
  // It additionally reads "outer_only" from the outer scope.
  GraphProto body;
  body.add_input()->set_name("x");
  TensorProto *init = body.add_initializer();
  init->set_name("k");
  init->set_data_type(static_cast<int32_t>(DataType::FLOAT));
  *body.add_node() = MakeNode("Add", {"x", "k"}, {"tmp"});
  *body.add_node() = MakeNode("Mul", {"tmp", "outer_only"}, {"body_out"});
  body.add_output()->set_name("body_out");

  NodeProto loop = MakeNode("Loop", {"M", "cond"}, {"y"});
  AttributeProto *attr = loop.add_attribute();
  attr->set_name("body");
  attr->set_type(AttributeProto::AttributeType::GRAPH);
  *attr->mutable_g() = body;

  std::vector<NodeProto> nodes = {loop};
  auto inputs = core::runtime::RuntimeSession::CollectExternalInputs(nodes);
  EXPECT_EQ(inputs, std::vector<std::string>({"M", "cond", "outer_only"}));
}

TEST(RuntimeContextCollectExternalInputs, NestedSubgraphCaptures) {
  // Outer If holds an inner If whose then_branch reads "deep".
  GraphProto inner_then;
  *inner_then.add_node() = MakeNode("Identity", {"deep"}, {"inner_out"});
  inner_then.add_output()->set_name("inner_out");
  GraphProto inner_else;
  *inner_else.add_node() = MakeNode("Identity", {"deep"}, {"inner_out"});
  inner_else.add_output()->set_name("inner_out");

  NodeProto inner_if = MakeNode("If", {"inner_cond"}, {"middle"});
  AttributeProto *a1 = inner_if.add_attribute();
  a1->set_name("then_branch");
  a1->set_type(AttributeProto::AttributeType::GRAPH);
  *a1->mutable_g() = inner_then;
  AttributeProto *a2 = inner_if.add_attribute();
  a2->set_name("else_branch");
  a2->set_type(AttributeProto::AttributeType::GRAPH);
  *a2->mutable_g() = inner_else;

  GraphProto outer_then;
  *outer_then.add_node() = inner_if;
  *outer_then.add_node() = MakeNode("Identity", {"middle"}, {"outer_out"});
  outer_then.add_output()->set_name("outer_out");
  GraphProto outer_else;
  *outer_else.add_node() = MakeNode("Identity", {"middle"}, {"outer_out"});
  outer_else.add_output()->set_name("outer_out");

  NodeProto outer_if = MakeNode("If", {"outer_cond"}, {"y"});
  AttributeProto *b1 = outer_if.add_attribute();
  b1->set_name("then_branch");
  b1->set_type(AttributeProto::AttributeType::GRAPH);
  *b1->mutable_g() = outer_then;
  AttributeProto *b2 = outer_if.add_attribute();
  b2->set_name("else_branch");
  b2->set_type(AttributeProto::AttributeType::GRAPH);
  *b2->mutable_g() = outer_else;

  std::vector<NodeProto> nodes = {outer_if};
  auto inputs = core::runtime::RuntimeSession::CollectExternalInputs(nodes);
  // outer_cond is read by the outer If node itself.
  // Inside outer_then: inner_if introduces inner_cond, and its branches
  // capture "deep" from above.
  // Inside outer_else: the lone Identity reads "middle", which is not
  // produced anywhere in outer_else (only in outer_then via inner_if),
  // so it is captured from the outer scope.
  EXPECT_EQ(inputs, std::vector<std::string>({"outer_cond", "inner_cond", "deep", "middle"}));
}

TEST(RuntimeContextCollectExternalInputs, DeduplicatesOrdering) {
  std::vector<NodeProto> nodes;
  nodes.push_back(MakeNode("Add", {"a", "b"}, {"u"}));
  nodes.push_back(MakeNode("Mul", {"a", "u"}, {"v"})); // re-references "a"
  nodes.push_back(MakeNode("Sub", {"b", "v"}, {"w"})); // re-references "b"

  auto inputs = core::runtime::RuntimeSession::CollectExternalInputs(nodes);
  EXPECT_EQ(inputs, std::vector<std::string>({"a", "b"}));
}

// ---------------------------------------------------------------------------
// Release-unused-intermediates tests
// ---------------------------------------------------------------------------

TEST(RunNodes, CollectNodeInputsPlainNode) {
  NodeProto node = MakeNode("Add", {"x", "y"}, {"z"});
  auto inputs = core::runtime::RuntimeSession::CollectNodeInputs(node);
  EXPECT_EQ(inputs, (std::vector<std::string>{"x", "y"}));
}

TEST(RunNodes, CollectNodeInputsSkipsEmptyAndDedups) {
  NodeProto node = MakeNode("Add", {"x", "", "x"}, {"z"});
  auto inputs = core::runtime::RuntimeSession::CollectNodeInputs(node);
  EXPECT_EQ(inputs, (std::vector<std::string>{"x"}));
}

TEST(RunNodes, CollectNodeInputsIncludesSubgraphCaptures) {
  // ``If`` node with then/else subgraphs each capturing an outer name.
  NodeProto node;
  node.set_op_type("If");
  node.add_input("cond");

  auto add_subgraph = [](NodeProto &n, const std::string &attr_name,
                         const std::string &captured_name, const std::string &out_name) {
    AttributeProto attr;
    attr.set_name(attr_name);
    attr.set_type(AttributeProto::AttributeType::GRAPH);
    GraphProto &g = attr.ref_g();
    // Body: out_name = Identity(captured_name)
    NodeProto inner;
    inner.set_op_type("Identity");
    inner.add_input(captured_name);
    inner.add_output(out_name);
    g.ref_node().push_back(inner);
    ValueInfoProto vi;
    vi.set_name(out_name);
    g.ref_output().push_back(vi);
    n.ref_attribute().push_back(attr);
  };
  add_subgraph(node, "then_branch", "a", "y");
  add_subgraph(node, "else_branch", "b", "y");

  auto inputs = core::runtime::RuntimeSession::CollectNodeInputs(node);
  EXPECT_EQ(inputs, (std::vector<std::string>{"cond", "a", "b"}));
}

TEST(RunNodes, CollectNodeInputsIncludesDirectSubgraphOutputCaptures) {
  for (bool multiple_graphs : {false, true}) {
    SCOPED_TRACE(multiple_graphs);
    GraphProto branch;
    ValueInfoProto input;
    input.set_name("formal");
    branch.add_input(input);
    TensorProto *initializer = branch.add_initializer();
    initializer->set_name("weight");
    initializer->set_data_type(TensorProto::DataType::FLOAT);
    initializer->add_dims(1);
    initializer->add_float_data(1.0f);
    branch.add_node(MakeNode("Identity", {"formal"}, {"local"}));
    for (const std::string name : {"captured", "formal", "weight", "local"}) {
      ValueInfoProto output;
      output.set_name(name);
      branch.add_output(output);
    }
    NodeProto node = MakeNode("If", {"condition"}, {"result"});
    AttributeProto attribute;
    attribute.set_name("body");
    if (multiple_graphs) {
      attribute.set_type(AttributeProto::AttributeType::GRAPHS);
      attribute.ref_graphs().push_back(branch);
    } else {
      attribute.set_type(AttributeProto::AttributeType::GRAPH);
      attribute.ref_g() = branch;
    }
    node.ref_attribute().push_back(attribute);
    EXPECT_EQ(core::runtime::RuntimeSession::CollectNodeInputs(node),
              (std::vector<std::string>{"condition", "captured"}));
  }
}

TEST(RunNodes, RunGraphReleaseIntermediatesRemovesUnusedAndEmitsEvent) {
  // y = Add(Abs(x), z) — after running, "t" (the intermediate) must be gone
  // from the context, "y" (declared output) must remain, and "x" / "z"
  // (graph inputs already in the context) must also remain.
  using core::runtime::RuntimeEventAction;

  GraphProto graph;
  ValueInfoProto vi_x;
  vi_x.set_name("x");
  ValueInfoProto vi_z;
  vi_z.set_name("z");
  ValueInfoProto vi_y;
  vi_y.set_name("y");
  graph.ref_input().push_back(vi_x);
  graph.ref_input().push_back(vi_z);
  graph.ref_output().push_back(vi_y);
  graph.ref_node().push_back(MakeNode("Abs", {"x"}, {"t"}));
  graph.ref_node().push_back(MakeNode("Add", {"t", "z"}, {"y"}));

  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.events_enabled = true});
  rt.set_release_intermediates(true);
  rt.Set("x", Tensor::FromFloat("x", {2}, {-1.0f, 2.0f}));
  rt.Set("z", Tensor::FromFloat("z", {2}, {10.0f, 20.0f}));

  RunGraphViaSession(graph, rt);

  // "t" was released, "y" / "x" / "z" survived.
  EXPECT_FALSE(rt.Has("t"));
  EXPECT_TRUE(rt.Has("y"));
  EXPECT_TRUE(rt.Has("x"));
  EXPECT_TRUE(rt.Has("z"));

  // At least one kRemove event was emitted for "t".
  bool saw_remove_t = false;
  for (const auto &ev : rt.events()) {
    if (ev.action == RuntimeEventAction::kRemove && ev.name == "t") {
      saw_remove_t = true;
      break;
    }
  }
  EXPECT_TRUE(saw_remove_t);

  // Default behaviour (release disabled) keeps the intermediate around so
  // callers can still fetch it after run.
  RuntimeContext rt2(KernelContext(DefaultOpset(18)));
  rt2.Set("x", Tensor::FromFloat("x", {2}, {-1.0f, 2.0f}));
  rt2.Set("z", Tensor::FromFloat("z", {2}, {10.0f, 20.0f}));
  RunGraphViaSession(graph, rt2);
  EXPECT_TRUE(rt2.Has("t"));
  EXPECT_TRUE(rt2.Has("y"));
}

TEST(RunNodes, ExecutionPlanIsCachedAcrossRunGraphInvocations) {
  // GetExecutionPlan returns the same instance on subsequent calls for
  // the same GraphProto, so the release analysis is paid only once.
  GraphProto graph;
  ValueInfoProto vi_x;
  vi_x.set_name("x");
  ValueInfoProto vi_y;
  vi_y.set_name("y");
  graph.ref_input().push_back(vi_x);
  graph.ref_output().push_back(vi_y);
  graph.ref_node().push_back(MakeNode("Abs", {"x"}, {"t"}));
  graph.ref_node().push_back(MakeNode("Neg", {"t"}, {"y"}));

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.set_release_intermediates(true);
  const core::runtime::ExecutionPlan &plan1 = rt.GetExecutionPlan(graph);
  const core::runtime::ExecutionPlan &plan2 = rt.GetExecutionPlan(graph);
  EXPECT_EQ(&plan1, &plan2);
  EXPECT_EQ(plan1.num_nodes(), 2u);
  // "x" / "y" are kept (declared input / output); "t" is an intermediate.
  EXPECT_TRUE(plan1.keep().count("x"));
  EXPECT_TRUE(plan1.keep().count("y"));

  // Two successive RunGraph calls both reuse the cached plan.
  rt.Set("x", Tensor::FromFloat("x", {2}, {-1.0f, 2.0f}));
  RunGraphViaSession(graph, rt);
  EXPECT_FALSE(rt.Has("t"));
  EXPECT_TRUE(rt.Has("y"));
  rt.Remove("y");
  rt.Put("x", Tensor::FromFloat("x", {2}, {-3.0f, 4.0f}));
  RunGraphViaSession(graph, rt);
  EXPECT_FALSE(rt.Has("t"));
  EXPECT_TRUE(rt.Has("y"));
  // Cached plan still the same instance after both runs.
  EXPECT_EQ(&rt.GetExecutionPlan(graph), &plan1);
}

TEST(RunNodes, ExecutionPlanBuildsActions) {
  // BuildActions is metadata-driven: it locks the input on first use, allocates
  // a result (or reuses one in place) per output, executes each node, then frees
  // intermediates and unlocks inputs based on the in-place / lifetime
  // annotations carried by each node's metadata_props.
  GraphProto graph;
  ValueInfoProto vi_x;
  vi_x.set_name("x");
  ValueInfoProto vi_y;
  vi_y.set_name("y");
  graph.ref_input().push_back(vi_x);
  graph.ref_output().push_back(vi_y);
  graph.ref_node().push_back(MakeNode("Abs", {"x"}, {"t"}));
  graph.ref_node().push_back(MakeNode("Neg", {"t"}, {"y"}));

  // Node 0 (Abs) reuses input "x" in place for its output "t"; node 1 (Neg)
  // releases the intermediate "t" (its last use) and marks "x" as not used
  // after it.
  (*graph.mutable_node())[0].add_metadata(core::compute::kInPlaceReuseMetadataKey, "0:0:equal");
  (*graph.mutable_node())[1].add_metadata(core::compute::kReleaseAfterMetadataKey, "t");
  (*graph.mutable_node())[1].add_metadata(core::compute::kNotUsedAfterMetadataKey, "x");

  core::runtime::ExecutionPlan plan(graph);

  const std::vector<core::runtime::ExecuteAction> &actions = plan.actions();
  ASSERT_FALSE(actions.empty());
  using core::runtime::ExecuteActionKind;
  // The input is locked on first use (before the Abs node) and unlocked on last
  // use (after the Neg node).
  EXPECT_EQ(actions.front().kind(), ExecuteActionKind::kLockInput);
  EXPECT_EQ(actions.front().name(), "x");
  EXPECT_EQ(actions.back().kind(), ExecuteActionKind::kUnlockInput);
  EXPECT_EQ(actions.back().name(), "x");

  // Exactly one ExecuteNode action per node, in order.
  std::vector<size_t> execute_indices;
  bool t_removed = false;
  bool t_inplace = false;
  bool y_allocated = false;
  for (const auto &action : actions) {
    if (action.kind() == ExecuteActionKind::kExecuteNode) {
      execute_indices.push_back(action.node_index());
    }
    if (action.kind() == ExecuteActionKind::kAllocateBuffer && action.name() == "t") {
      // "t" is produced in place from input "x": no fresh allocation.
      t_inplace = action.is_inplace();
      EXPECT_EQ(action.target(), "x");
      EXPECT_EQ(action.inplace().output_index, 0);
      EXPECT_EQ(action.inplace().input_index, 0);
    }
    if (action.kind() == ExecuteActionKind::kAllocateBuffer && action.name() == "y") {
      // "y" has no reuse opportunity: it is freshly allocated.
      y_allocated = true;
      EXPECT_FALSE(action.is_inplace());
    }
    if (action.kind() == ExecuteActionKind::kRemoveBuffer && action.name() == "t") {
      t_removed = true;
    }
  }
  ASSERT_EQ(execute_indices.size(), 2u);
  EXPECT_EQ(execute_indices[0], 0u);
  EXPECT_EQ(execute_indices[1], 1u);
  EXPECT_TRUE(t_inplace);
  EXPECT_TRUE(y_allocated);
  EXPECT_TRUE(t_removed);
}

TEST(RunNodes, ExecuteActionSummary) {
  using core::runtime::ExecuteAction;
  using core::runtime::ExecuteActionKind;

  // Node execution mentions the node index only.
  ExecuteAction execute(ExecuteActionKind::kExecuteNode, "", /*node_index=*/3);
  EXPECT_EQ(execute.summary(), "ExecuteNode node_index=3");

  // Lock / unlock and shape actions mention only the name.
  ExecuteAction lock(ExecuteActionKind::kLockInput, "x");
  EXPECT_EQ(lock.summary(), "LockInput name='x'");
  ExecuteAction create_shape(ExecuteActionKind::kCreateShape, "s");
  EXPECT_EQ(create_shape.summary(), "CreateShape name='s'");

  // A fresh buffer allocation mentions name and size.
  ExecuteAction alloc(ExecuteActionKind::kAllocateBuffer, "y", /*node_index=*/0,
                      /*size=*/16);
  EXPECT_EQ(alloc.summary(), "AllocateBuffer name='y' size=16");

  // An in-place allocation mentions the reuse decision and reused buffer.
  ExecuteAction inplace(ExecuteActionKind::kAllocateBuffer, "t", /*node_index=*/0,
                        /*size=*/8, /*target=*/"x", core::compute::InPlaceReuse{0, 0});
  EXPECT_EQ(inplace.summary(),
            "AllocateBuffer name='t' size=8 inplace(output=0, input=0) reuses='x'");

  // A transfer mentions both endpoints.
  ExecuteAction transfer(ExecuteActionKind::kTransfer, "a", /*node_index=*/0,
                         /*size=*/0, /*target=*/"b");
  EXPECT_EQ(transfer.summary(), "Transfer name='a' -> target='b'");

  // Sequence / map deletions mention only the name and expose stable names.
  ExecuteAction remove_sequence(ExecuteActionKind::kRemoveSequence, "seq");
  EXPECT_EQ(remove_sequence.kind_name(), std::string("RemoveSequence"));
  EXPECT_EQ(remove_sequence.summary(), "RemoveSequence name='seq'");
  ExecuteAction remove_map(ExecuteActionKind::kRemoveMap, "m");
  EXPECT_EQ(remove_map.kind_name(), std::string("RemoveMap"));
  EXPECT_EQ(remove_map.summary(), "RemoveMap name='m'");
}

TEST(RunNodes, ExecutionPlanSeedsStableSlotsAcrossNestedGraphs) {
  GraphProto branch;
  branch.set_name("branch");
  branch.add_input()->set_name("branch_input");
  branch.add_output()->set_name("branch_output");
  *branch.add_node() = MakeNode("Identity", {"branch_input"}, {"branch_output"});

  GraphProto graph;
  graph.set_name("root");
  graph.add_input()->set_name("cond");
  graph.add_input()->set_name("captured");
  graph.add_output()->set_name("result");
  NodeProto if_node = MakeNode("If", {"cond"}, {"result"});
  AttributeProto *then_branch = if_node.add_attribute();
  then_branch->set_name("then_branch");
  then_branch->set_type(AttributeProto::GRAPH);
  *then_branch->mutable_g() = branch;
  AttributeProto *else_branch = if_node.add_attribute();
  else_branch->set_name("else_branch");
  else_branch->set_type(AttributeProto::GRAPH);
  *else_branch->mutable_g() = branch;
  *graph.add_node() = std::move(if_node);

  ExecutionPlan plan(graph);
  EXPECT_EQ(plan.value_slot_count(), 5u);
  EXPECT_EQ(plan.arena_capacity(), 14u);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  core::runtime::ValueSlotResolver resolver(rt, plan.value_names().size());
  for (const auto &name : plan.value_names())
    resolver.Bind(name);
  const uint32_t captured_slot = resolver.Bind("captured");
  EXPECT_EQ(captured_slot, resolver.Bind("captured"));
  EXPECT_EQ(rt.ValueName(captured_slot), "captured");
  EXPECT_EQ(rt.value_slot_count(), plan.value_slot_count());
}

TEST(RunNodes, ReusesPreparedSlotsForThousandNodeAbsChain) {
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("v1000");
  for (int i = 1; i <= 1000; ++i) {
    const std::string input = i == 1 ? "x" : "v" + std::to_string(i - 1);
    *graph.add_node() = MakeNode("Abs", {input}, {"v" + std::to_string(i)});
  }
  RuntimeSession session(graph, core::runtime::RuntimeSessionOptions{});
  RuntimeContext first(KernelContext(DefaultOpset(18)));
  RuntimeContext second(KernelContext(DefaultOpset(18)));
  second.Set("unrelated", Tensor::FromFloat("", {1}, {99}));

  for (RuntimeContext *context : {&first, &first, &second, &first}) {
    auto &rt = *context;
    rt.ResetInvocation();
    rt.set_release_intermediates(true);
    const auto input = session.FindInvocationSlot(rt, "x");
    const auto middle = session.FindInvocationSlot(rt, "v500");
    const auto output = session.FindInvocationSlot(rt, "v1000");
    rt.Set(input, Tensor::FromFloat("", {2}, {-3, 5}));
    session.Run(rt);
    ASSERT_TRUE(rt.Has(output));
    EXPECT_EQ(rt.GetTensor(output).AsFloat()[0], 3);
    EXPECT_EQ(rt.GetTensor(output).AsFloat()[1], 5);
    EXPECT_GT(rt.GetTensor(output).borrowed_owner().use_count(), 0);
    EXPECT_FALSE(rt.HasValue(middle));
    EXPECT_EQ(rt.GetTensor(input).AsFloat()[0], -3);
  }
  EXPECT_NE(core::runtime::FindValueSlot(first, "x"), core::runtime::FindValueSlot(second, "x"));
}

TEST(RunNodes, IfPassThroughOutputDoesNotConsumeCapturedSlot) {
  GraphProto branch;
  branch.add_output()->set_name("captured");
  NodeProto node = MakeNode("If", {"cond"}, {"result"});
  for (const char *name : {"then_branch", "else_branch"}) {
    auto *attr = node.add_attribute();
    attr->set_name(name);
    attr->set_type(AttributeProto::GRAPH);
    *attr->mutable_g() = branch;
  }
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("cond", Tensor::FromBool("", {}, {true}));
  const auto captured = core::runtime::BindValueSlot(rt, "captured");
  rt.Set(captured, Tensor::FromFloat("", {1}, {7}));

  RunNode(node, rt);
  EXPECT_EQ(rt.GetTensor(captured).AsFloat()[0], 7);
  EXPECT_EQ(rt.Get("result").AsFloat()[0], 7);
}

TEST(RunNodes, ExecutionPlanShapeTagActions) {
  // A value tagged "shape" gets its shape created / destroyed (no data buffer),
  // while a regular result gets its buffer allocated / freed.
  GraphProto graph;
  ValueInfoProto vi_x;
  vi_x.set_name("x");
  ValueInfoProto vi_y;
  vi_y.set_name("y");
  graph.ref_input().push_back(vi_x);
  graph.ref_output().push_back(vi_y);
  graph.ref_node().push_back(MakeNode("Shape", {"x"}, {"s"}));
  graph.ref_node().push_back(MakeNode("Reshape", {"x", "s"}, {"y"}));

  // "s" is released at node 1 and is value-tagged as a shape; the input "x"
  // reaches its last use at node 1 and is unlocked there.
  (*graph.mutable_node())[1].add_metadata(core::compute::kReleaseAfterMetadataKey, "s");
  (*graph.mutable_node())[1].add_metadata(core::compute::kReleaseAfterShapeTagMetadataKey, "s");
  (*graph.mutable_node())[1].add_metadata(core::compute::kNotUsedAfterMetadataKey, "x");

  core::runtime::ExecutionPlan plan(graph);

  using core::runtime::ExecuteActionKind;
  bool s_shape_created = false;
  bool s_shape_removed = false;
  bool s_buffer_touched = false;
  for (const auto &action : plan.actions()) {
    if (action.name() != "s") {
      continue;
    }
    if (action.kind() == ExecuteActionKind::kCreateShape) {
      s_shape_created = true;
    }
    if (action.kind() == ExecuteActionKind::kRemoveShape) {
      s_shape_removed = true;
    }
    if (action.kind() == ExecuteActionKind::kAllocateBuffer ||
        action.kind() == ExecuteActionKind::kRemoveBuffer) {
      s_buffer_touched = true;
    }
  }
  EXPECT_TRUE(s_shape_created);
  EXPECT_TRUE(s_shape_removed);
  EXPECT_FALSE(s_buffer_touched);
}

TEST(RunNodes, ExecutionPlanPeakMemoryActions) {
  // A node carrying a peak-memory estimate gets a temporary/scratch buffer
  // allocated right before it runs and deleted right after, sized from the
  // peak-memory metadata written by WritePeakMemoryToMetadata.
  GraphProto graph;
  ValueInfoProto vi_x;
  vi_x.set_name("x");
  ValueInfoProto vi_y;
  vi_y.set_name("y");
  graph.ref_input().push_back(vi_x);
  graph.ref_output().push_back(vi_y);
  graph.ref_node().push_back(MakeNode("Abs", {"x"}, {"t"}));
  graph.ref_node().push_back(MakeNode("Neg", {"t"}, {"y"}));

  (*graph.mutable_node())[1].add_metadata(core::compute::kReleaseAfterMetadataKey, "t");
  // Only node 0 needs a scratch buffer of 256 bytes.
  (*graph.mutable_node())[0].add_metadata(core::compute::kNodePeakMemoryMetadataKey, "256");

  core::runtime::ExecutionPlan plan(graph);

  using core::runtime::ExecuteActionKind;
  const std::vector<core::runtime::ExecuteAction> &actions = plan.actions();

  // Locate the temporary-buffer actions and the executions they wrap.
  std::optional<size_t> alloc_temp_index;
  std::optional<size_t> remove_temp_index;
  std::optional<size_t> execute_node0_index;
  size_t temp_action_count = 0;
  for (size_t i = 0; i < actions.size(); ++i) {
    const core::runtime::ExecuteAction &action = actions[i];
    if (action.kind() == ExecuteActionKind::kAllocateTemporaryBuffer) {
      ++temp_action_count;
      alloc_temp_index = i;
      EXPECT_EQ(action.node_index(), 0u);
      EXPECT_EQ(action.size(), 256u);
    }
    if (action.kind() == ExecuteActionKind::kRemoveTemporaryBuffer) {
      ++temp_action_count;
      remove_temp_index = i;
      EXPECT_EQ(action.node_index(), 0u);
      EXPECT_EQ(action.size(), 256u);
    }
    if (action.kind() == ExecuteActionKind::kExecuteNode && action.node_index() == 0u) {
      execute_node0_index = i;
    }
  }
  // Exactly one allocate + one delete, and only for the annotated node.
  EXPECT_EQ(temp_action_count, 2u);
  ASSERT_TRUE(alloc_temp_index.has_value());
  ASSERT_TRUE(remove_temp_index.has_value());
  ASSERT_TRUE(execute_node0_index.has_value());
  // The scratch buffer wraps the node execution: allocate before, delete after.
  EXPECT_LT(*alloc_temp_index, *execute_node0_index);
  EXPECT_LT(*execute_node0_index, *remove_temp_index);
}

namespace {

// Counts the buffers requested from a plain allocator.
class CountingAllocator : public core::runtime::SimpleRawBufferAllocator {
public:
  using SimpleRawBufferAllocator::SimpleRawBufferAllocator;
  core::runtime::RawBuffer *Allocate(size_t n_bytes) override {
    ++allocations;
    return SimpleRawBufferAllocator::Allocate(n_bytes);
  }
  size_t allocations = 0;
};

// Builds ``x -> Abs -> a -> Neg -> b -> second_op(b, ...) -> y`` where Neg
// is annotated to reuse ``a`` in place and ``release_a_at`` releases ``a``.
GraphProto MakeInPlaceChain(const NodeProto &last, int release_a_at, bool neg_on_input) {
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  *graph.add_node() = MakeNode("Abs", {"x"}, {"a"});
  *graph.add_node() = MakeNode("Neg", {neg_on_input ? "x" : "a"}, {"b"});
  *graph.add_node() = last;
  (*graph.mutable_node())[1].add_metadata(core::compute::kInPlaceReuseMetadataKey, "0:0:equal");
  (*graph.mutable_node())[release_a_at].add_metadata(core::compute::kReleaseAfterMetadataKey, "a");
  (*graph.mutable_node())[2].add_metadata(core::compute::kReleaseAfterMetadataKey, "b");
  return graph;
}

std::vector<float> RunInPlaceChain(const GraphProto &graph, CountingAllocator &alloc,
                                   bool release_intermediates, bool allocator_input = false) {
  RuntimeSession session(graph, core::runtime::RuntimeSessionOptions{});
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{
                        .allocator = &alloc, .release_intermediates = release_intermediates});
  rt.Set("x", allocator_input ? Tensor::From<float>("x", {3}, {-1.0f, 2.0f, -3.0f}, &alloc)
                              : Tensor::FromFloat("x", {3}, {-1.0f, 2.0f, -3.0f}));
  alloc.allocations = 0;
  session.Run(rt);
  const Tensor &x = rt.Get("x");
  EXPECT_EQ(std::vector<float>(x.AsFloat(), x.AsFloat() + 3),
            (std::vector<float>{-1.0f, 2.0f, -3.0f}));
  const Tensor &y = rt.Get("y");
  return std::vector<float>(y.AsFloat(), y.AsFloat() + y.element_count());
}

} // namespace

TEST(RunNodes, InPlaceReuseWritesOutputIntoReleasedInput) {
  CountingAllocator alloc(8);
  const GraphProto graph = MakeInPlaceChain(MakeNode("Neg", {"b"}, {"y"}), 1, false);
  EXPECT_EQ(RunInPlaceChain(graph, alloc, true), (std::vector<float>{1.0f, 2.0f, 3.0f}));
  // ``b`` takes the buffer of ``a``; the graph output ``y`` is session-owned.
  EXPECT_EQ(alloc.allocations, 1u);
}

TEST(RunNodes, InPlaceReuseNeedsReleasedIntermediates) {
  CountingAllocator alloc(8);
  const GraphProto graph = MakeInPlaceChain(MakeNode("Neg", {"b"}, {"y"}), 1, false);
  EXPECT_EQ(RunInPlaceChain(graph, alloc, false), (std::vector<float>{1.0f, 2.0f, 3.0f}));
  EXPECT_EQ(alloc.allocations, 2u);
}

TEST(RunNodes, InPlaceReuseSkipsDonorReadLater) {
  // The stale annotation would overwrite ``a`` although ``Add`` still reads it.
  CountingAllocator alloc(8);
  const GraphProto graph = MakeInPlaceChain(MakeNode("Add", {"b", "a"}, {"y"}), 2, false);
  EXPECT_EQ(RunInPlaceChain(graph, alloc, true), (std::vector<float>{0.0f, 0.0f, 0.0f}));
  EXPECT_EQ(alloc.allocations, 2u);
}

TEST(RunNodes, InPlaceReuseKeepsGraphInputs) {
  CountingAllocator alloc(8);
  const GraphProto graph = MakeInPlaceChain(MakeNode("Add", {"b", "a"}, {"y"}), 2, true);
  EXPECT_EQ(RunInPlaceChain(graph, alloc, true, true), (std::vector<float>{2.0f, 0.0f, 6.0f}));
  EXPECT_EQ(alloc.allocations, 2u);
  ModelProto MakeAddInitializerModel(float weight) {
    ModelProto model;
    model.set_ir_version(10);
    run_nodes_test::AddOpsetImport(model, "", 18);
    GraphProto &graph = *model.mutable_graph();
    graph.add_input()->set_name("x");
    graph.add_output()->set_name("y");
    TensorProto &initializer = *graph.add_initializer();
    initializer.set_name("w");
    initializer.set_data_type(TensorProto::DataType::FLOAT);
    initializer.add_dims(1);
    initializer.add_float_data(weight);
    *graph.add_node() = MakeNode("Add", {"x", "w"}, {"y"});
    return model;
  }

  float RunAddInitializer(RuntimeSession & session, RuntimeContext & rt,
                          std::optional<float> weight = std::nullopt) {
    rt.ResetInvocation();
    rt.Set("x", Tensor::FromFloat("x", {1}, {1.0f}));
    if (weight)
      rt.Set("w", Tensor::FromFloat("w", {1}, {*weight}));
    session.Run(rt);
    return rt.Get("y").AsFloat()[0];
  }
} // namespace

TEST(RunNodes, InitializerViewsSurviveInvocationReset) {
  const ModelProto model = MakeAddInitializerModel(2.0f);
  RuntimeSession session(model);
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  EXPECT_FLOAT_EQ(RunAddInitializer(session, rt), 3.0f);
  EXPECT_FLOAT_EQ(RunAddInitializer(session, rt), 3.0f);
  rt.ResetInvocation();
  EXPECT_TRUE(rt.Has("w"));
  EXPECT_FALSE(rt.Has("x"));
  EXPECT_FALSE(rt.Has("y"));
  // A caller-supplied value replaces the kept view for one invocation only.
  EXPECT_FLOAT_EQ(RunAddInitializer(session, rt, 5.0f), 6.0f);
  EXPECT_FLOAT_EQ(RunAddInitializer(session, rt), 3.0f);
  rt.Clear();
  EXPECT_FALSE(rt.Has("w"));
  EXPECT_FLOAT_EQ(RunAddInitializer(session, rt), 3.0f);
}

TEST(RunNodes, InitializerViewsAreNotSharedBetweenSessions) {
  const ModelProto first_model = MakeAddInitializerModel(2.0f);
  const ModelProto second_model = MakeAddInitializerModel(10.0f);
  RuntimeSession first(first_model);
  RuntimeSession second(second_model);
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  EXPECT_FLOAT_EQ(RunAddInitializer(first, rt), 3.0f);
  EXPECT_FLOAT_EQ(RunAddInitializer(first, rt), 3.0f);
  EXPECT_FLOAT_EQ(RunAddInitializer(second, rt), 11.0f);
  EXPECT_FLOAT_EQ(RunAddInitializer(second, rt), 11.0f);
  EXPECT_FLOAT_EQ(RunAddInitializer(first, rt), 3.0f);
}

} // namespace Test
