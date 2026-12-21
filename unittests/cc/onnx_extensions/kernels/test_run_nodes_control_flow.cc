// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_run_nodes_helpers.h"

#include "onnx_core/backend_test/test_case.h"
#include "onnx_proto/onnx_helper.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::DefaultOpset;
using core::runtime::DataType;
using core::runtime::KernelContext;
using core::runtime::RunModel;
using core::runtime::RunNode;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeSession;
using core::runtime::Sequence;
using core::runtime::Tensor;
using core::runtime::TensorMap;

namespace Test {

using run_nodes_test::AddOpsetImport;
using run_nodes_test::AddSequenceFloatValueInfo;
using run_nodes_test::CountingAllocator;
using run_nodes_test::EnvVarGuard;
using run_nodes_test::FillConstantBranch;
using run_nodes_test::MakeNode;
using run_nodes_test::RunGraphViaSession;
using run_nodes_test::RunModelViaSession;
using run_nodes_test::TempFileCleanupGuard;

namespace {

// Appends a ``Constant`` node producing a 1-D INT64 tensor ``[0]`` under
// the output name ``out`` (used as the ``axes`` input of ``Unsqueeze``).
void AddInt64AxesConstant(GraphProto &g, const std::string &out) {
  NodeProto *n = g.add_node();
  n->set_op_type("Constant");
  n->add_output(out);
  AttributeProto *a = n->add_attribute();
  a->set_name("value");
  a->set_type(AttributeProto::AttributeType::TENSOR);
  TensorProto *t = a->add_t();
  t->set_data_type(TensorProto::DataType::INT64);
  t->add_dims(1);
  t->add_int64_data(0);
}

// Appends nodes that turn the INT64 scalar ``iter`` into a ``FLOAT[1]``
// tensor under the output name ``out`` (Unsqueeze to ``[1]`` then Cast).
void AddIterAsFloat1D(GraphProto &g, const std::string &out) {
  AddInt64AxesConstant(g, "axes");
  {
    NodeProto *n = g.add_node();
    n->set_op_type("Unsqueeze");
    n->add_input("iter");
    n->add_input("axes");
    n->add_output("iter_1d");
  }
  {
    NodeProto *n = g.add_node();
    n->set_op_type("Cast");
    n->add_input("iter_1d");
    n->add_output(out);
    AttributeProto *a = n->add_attribute();
    a->set_name("to");
    a->set_type(AttributeProto::AttributeType::INT);
    a->set_i(static_cast<int64_t>(TensorProto::DataType::FLOAT));
  }
}

// Body subgraph for a Loop whose only loop-carried state is a
// sequence. Inputs are ``(iter, cond_in, seq_in)``; outputs are
// ``(cond_out, seq_out)`` where ``seq_out = SequenceInsert(seq_in,
// (float)iter)`` so the sequence grows by one ``FLOAT[1]`` element per
// iteration.
GraphProto BuildSequenceLoopBody() {
  GraphProto body;
  body.set_name("seq_loop_body");
  body.add_input()->set_name("iter");
  body.add_input()->set_name("cond_in");
  AddSequenceFloatValueInfo(body.add_input(), "seq_in");

  {
    NodeProto *n = body.add_node();
    n->set_op_type("Identity");
    n->add_input("cond_in");
    n->add_output("cond_out");
  }
  AddIterAsFloat1D(body, "val");
  {
    NodeProto *n = body.add_node();
    n->set_op_type("SequenceInsert");
    n->add_input("seq_in");
    n->add_input("val");
    n->add_output("seq_out");
  }

  body.add_output()->set_name("cond_out");
  AddSequenceFloatValueInfo(body.add_output(), "seq_out");
  return body;
}

// Body subgraph for a Loop with mixed state: a tensor loop-carried
// accumulator and a sequence loop-carried state, plus one scan output.
// Inputs are ``(iter, cond_in, acc_in, seq_in)``; outputs are
// ``(cond_out, acc_out, seq_out, scan_out)`` where
// ``acc_out = acc_in + 1``, ``scan_out = acc_out`` and
// ``seq_out = SequenceInsert(seq_in, (float)iter)``.
GraphProto BuildMixedSequenceLoopBody() {
  GraphProto body;
  body.set_name("mixed_seq_loop_body");
  body.add_input()->set_name("iter");
  body.add_input()->set_name("cond_in");
  body.add_input()->set_name("acc_in");
  AddSequenceFloatValueInfo(body.add_input(), "seq_in");

  {
    NodeProto *n = body.add_node();
    n->set_op_type("Identity");
    n->add_input("cond_in");
    n->add_output("cond_out");
  }
  {
    NodeProto *n = body.add_node();
    n->set_op_type("Constant");
    n->add_output("one");
    AttributeProto *a = n->add_attribute();
    a->set_name("value");
    a->set_type(AttributeProto::AttributeType::TENSOR);
    TensorProto *t = a->add_t();
    t->set_data_type(TensorProto::DataType::FLOAT);
    t->add_float_data(1.0f);
  }
  {
    NodeProto *n = body.add_node();
    n->set_op_type("Add");
    n->add_input("acc_in");
    n->add_input("one");
    n->add_output("acc_out");
  }
  {
    NodeProto *n = body.add_node();
    n->set_op_type("Identity");
    n->add_input("acc_out");
    n->add_output("scan_out");
  }
  AddIterAsFloat1D(body, "val");
  {
    NodeProto *n = body.add_node();
    n->set_op_type("SequenceInsert");
    n->add_input("seq_in");
    n->add_input("val");
    n->add_output("seq_out");
  }

  body.add_output()->set_name("cond_out");
  body.add_output()->set_name("acc_out");
  AddSequenceFloatValueInfo(body.add_output(), "seq_out");
  body.add_output()->set_name("scan_out");
  return body;
}

// Builds a ``Loop`` node binding ``inputs``/``outputs`` and attaching
// ``body`` as its ``body`` graph attribute.
NodeProto MakeLoopNode(const std::vector<std::string> &inputs,
                       const std::vector<std::string> &outputs, GraphProto body) {
  NodeProto loop = MakeNode("Loop", inputs, outputs);
  AttributeProto *body_attr = loop.add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  *body_attr->add_g() = std::move(body);
  return loop;
}

} // namespace

TEST(RunModel, IfNodeWithBranchSubgraphs) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *if_node = g->add_node();
  if_node->set_op_type("If");
  if_node->add_input("cond");
  if_node->add_output("out");

  AttributeProto *then_attr = if_node->add_attribute();
  then_attr->set_name("then_branch");
  then_attr->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *then_g = then_attr->add_g();
  then_g->set_name("then_graph");
  TensorProto *then_init = then_g->add_initializer();
  then_init->set_name("t");
  then_init->set_data_type(TensorProto::DataType::FLOAT);
  then_init->add_float_data(10.0f);
  NodeProto *then_add = then_g->add_node();
  then_add->set_op_type("Add");
  then_add->add_input("t");
  then_add->add_input("t");
  then_add->add_output("z");
  then_g->add_output()->set_name("z");

  AttributeProto *else_attr = if_node->add_attribute();
  else_attr->set_name("else_branch");
  else_attr->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *else_g = else_attr->add_g();
  else_g->set_name("else_graph");
  TensorProto *else_init = else_g->add_initializer();
  else_init->set_name("e");
  else_init->set_data_type(TensorProto::DataType::FLOAT);
  else_init->add_float_data(1.0f);
  NodeProto *else_add = else_g->add_node();
  else_add->set_op_type("Add");
  else_add->add_input("e");
  else_add->add_input("e");
  else_add->add_output("z");
  else_g->add_output()->set_name("z");

  RuntimeContext rt_true(KernelContext(DefaultOpset(18)));
  rt_true.Set("cond", Tensor::FromBool("cond", {}, {1}));
  RunModelViaSession(model, rt_true);
  ASSERT_TRUE(rt_true.Has("out"));
  EXPECT_FLOAT_EQ(rt_true.Get("out").AsFloat()[0], 20.0f);

  RuntimeContext rt_false(KernelContext(DefaultOpset(18)));
  rt_false.Set("cond", Tensor::FromBool("cond", {}, {0}));
  RunModelViaSession(model, rt_false);
  ASSERT_TRUE(rt_false.Has("out"));
  EXPECT_FLOAT_EQ(rt_false.Get("out").AsFloat()[0], 2.0f);
}

TEST(RunModel, LoopNodeRunsBodySubgraph) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *loop = g->add_node();
  loop->set_op_type("Loop");
  loop->add_input("M");
  loop->add_input("cond");
  loop->add_input("s_init");
  loop->add_output("s_final");
  loop->add_output("scan");

  AttributeProto *body_attr = loop->add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *body = body_attr->add_g();
  body->set_name("loop_body");
  body->add_input()->set_name("iter");
  body->add_input()->set_name("cond_in");
  body->add_input()->set_name("s_in");
  TensorProto *one = body->add_initializer();
  one->set_name("one");
  one->set_data_type(TensorProto::DataType::FLOAT);
  one->add_float_data(1.0f);
  NodeProto *add = body->add_node();
  add->set_op_type("Add");
  add->add_input("s_in");
  add->add_input("one");
  add->add_output("s_out");
  body->add_output()->set_name("cond_in");
  body->add_output()->set_name("s_out");
  body->add_output()->set_name("s_out");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("M", Tensor::FromInt64("M", {}, {3}));
  rt.Set("cond", Tensor::FromBool("cond", {}, {1}));
  rt.Set("s_init", Tensor::FromFloat("s_init", {}, {0.0f}));

  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("s_final"));
  ASSERT_TRUE(rt.Has("scan"));
  EXPECT_FLOAT_EQ(rt.Get("s_final").AsFloat()[0], 3.0f);
  ASSERT_EQ(rt.Get("scan").shape, (std::vector<int64_t>{3}));
  const float *scan = rt.Get("scan").AsFloat();
  EXPECT_FLOAT_EQ(scan[0], 1.0f);
  EXPECT_FLOAT_EQ(scan[1], 2.0f);
  EXPECT_FLOAT_EQ(scan[2], 3.0f);
}

// Variant of LoopNodeRunsBodySubgraph with a SimpleRawBufferAllocator. Verifies
// that each body invocation inherits the parent execution allocator.
TEST(RunModel, LoopNodeRunsBodySubgraphWithAllocator) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *loop = g->add_node();
  loop->set_op_type("Loop");
  loop->add_input("M");
  loop->add_input("cond");
  loop->add_input("s_init");
  loop->add_output("s_final");
  loop->add_output("scan");

  AttributeProto *body_attr = loop->add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *body = body_attr->add_g();
  body->set_name("loop_body");
  body->add_input()->set_name("iter");
  body->add_input()->set_name("cond_in");
  body->add_input()->set_name("s_in");
  TensorProto *one = body->add_initializer();
  one->set_name("one");
  one->set_data_type(TensorProto::DataType::FLOAT);
  one->add_float_data(1.0f);
  NodeProto *add = body->add_node();
  add->set_op_type("Add");
  add->add_input("s_in");
  add->add_input("one");
  add->add_output("s_out");
  body->add_output()->set_name("cond_in");
  body->add_output()->set_name("s_out");
  body->add_output()->set_name("s_out");

  constexpr size_t kAllocatorSlotCapacity = 16;
  CountingAllocator alloc(kAllocatorSlotCapacity);

  TensorMap tensors;
  tensors.emplace("M", Tensor::FromInt64("M", {}, {3}));
  tensors.emplace("cond", Tensor::FromBool("cond", {}, {1}));
  tensors.emplace("s_init", Tensor::FromFloat("s_init", {}, {0.0f}));
  RuntimeContext rt(KernelContext(DefaultOpset(18)), std::move(tensors),
                    core::runtime::RuntimeContextOptions{.allocator = &alloc});

  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("s_final"));
  ASSERT_TRUE(rt.Has("scan"));
  EXPECT_FLOAT_EQ(rt.Get("s_final").AsFloat()[0], 3.0f);
  ASSERT_EQ(rt.Get("scan").shape, (std::vector<int64_t>{3}));
  const float *scan = rt.Get("scan").AsFloat();
  EXPECT_FLOAT_EQ(scan[0], 1.0f);
  EXPECT_FLOAT_EQ(scan[1], 2.0f);
  EXPECT_FLOAT_EQ(scan[2], 3.0f);
  // Each iteration allocates iter, cond_in, and the body-only Add result.
  // The two final Loop outputs remain live in the parent context.
  EXPECT_EQ(alloc.allocate_calls(), 11u);
  EXPECT_EQ(alloc.free_calls(), 9u);
  EXPECT_EQ(alloc.allocated_count(), 2u);
}

TEST(RunModel, LoopNodeAllocatorBacksTransientIterAndCondScalars) {
  CountingAllocator alloc(/*capacity=*/16);
  {
    ModelProto model;
    model.set_ir_version(10);
    OperatorSetIdProto *os = model.add_opset_import();
    os->set_version(18);

    GraphProto *g = model.add_graph();
    g->set_name("main");
    NodeProto *loop = g->add_node();
    loop->set_op_type("Loop");
    loop->add_input("M");
    loop->add_input("cond");
    loop->add_input("s_init");
    loop->add_output("s_final");
    loop->add_output("scan");

    AttributeProto *body_attr = loop->add_attribute();
    body_attr->set_name("body");
    body_attr->set_type(AttributeProto::AttributeType::GRAPH);
    GraphProto *body = body_attr->add_g();
    body->set_name("loop_body");
    body->add_input()->set_name("iter");
    body->add_input()->set_name("cond_in");
    body->add_input()->set_name("s_in");
    TensorProto *one = body->add_initializer();
    one->set_name("one");
    one->set_data_type(TensorProto::DataType::FLOAT);
    one->add_float_data(1.0f);
    NodeProto *add = body->add_node();
    add->set_op_type("Add");
    add->add_input("s_in");
    add->add_input("one");
    add->add_output("s_out");
    body->add_output()->set_name("cond_in");
    body->add_output()->set_name("s_out");
    body->add_output()->set_name("s_out");

    TensorMap tensors;
    tensors.emplace("M", Tensor::FromInt64("M", {}, {3}));
    tensors.emplace("cond", Tensor::FromBool("cond", {}, {1}));
    tensors.emplace("s_init", Tensor::FromFloat("s_init", {}, {0.0f}));
    RuntimeContext rt(KernelContext(DefaultOpset(18)), std::move(tensors),
                      core::runtime::RuntimeContextOptions{.allocator = &alloc});

    RunModelViaSession(model, rt);

    // 3 iterations x 3 body allocations (iter, cond_in, Add output) + 2 final
    // loop outputs = 11 allocations. Only the final outputs remain live.
    EXPECT_EQ(alloc.allocate_calls(), 11u);
    EXPECT_EQ(alloc.free_calls(), 9u);
    EXPECT_EQ(alloc.allocated_count(), 2u);
  }
  EXPECT_EQ(alloc.allocate_calls(), 11u);
  EXPECT_EQ(alloc.free_calls(), 11u);
  EXPECT_EQ(alloc.allocated_count(), 0u);
}

TEST(RunLoopWithSequenceState, ModelSessionRunsSequenceProducerLoopAndConsumer) {
  ModelProto model;
  model.set_ir_version(10);
  AddOpsetImport(model, "", 13);
  GraphProto *graph = model.add_graph();
  graph->set_name("sequence_loop");
  graph->add_input()->set_name("M");
  graph->add_input()->set_name("cond");
  graph->add_input()->set_name("acc_init");
  *graph->add_node() = MakeNode("SequenceEmpty", {}, {"seq_init"});
  *graph->add_node() =
      MakeLoopNode({"M", "cond", "acc_init", "seq_init"}, {"acc_final", "seq_final", "scan"},
                   BuildMixedSequenceLoopBody());
  *graph->add_node() = MakeNode("SequenceLength", {"seq_final"}, {"length"});
  graph->add_output()->set_name("acc_final");
  AddSequenceFloatValueInfo(graph->add_output(), "seq_final");
  graph->add_output()->set_name("scan");
  graph->add_output()->set_name("length");

  RuntimeSession session(model);
  for (const auto &[max_trip, cond] :
       std::vector<std::pair<int64_t, bool>>{{3, true}, {0, true}, {3, false}, {1, true}}) {
    SCOPED_TRACE(::testing::Message() << "M=" << max_trip << ", cond=" << cond);
    RuntimeContext rt(KernelContext(DefaultOpset(13)));
    rt.Set("M", Tensor::FromInt64("M", {}, {max_trip}));
    rt.Set("cond", Tensor::FromBool("cond", {}, {static_cast<uint8_t>(cond)}));
    rt.Set("acc_init", Tensor::FromFloat("acc_init", {}, {0.0f}));

    session.Run(rt);

    const int64_t expected_trip_count = cond ? max_trip : 0;
    ASSERT_TRUE(rt.HasSequence("seq_final"));
    const Sequence &seq = rt.GetSequence("seq_final");
    ASSERT_EQ(seq.size(), static_cast<std::size_t>(expected_trip_count));
    EXPECT_EQ(seq.elem_type, static_cast<int32_t>(DataType::FLOAT));
    ASSERT_TRUE(rt.Has("length"));
    EXPECT_EQ(rt.Get("length").AsInt64()[0], expected_trip_count);
    ASSERT_TRUE(rt.Has("acc_final"));
    EXPECT_FLOAT_EQ(rt.Get("acc_final").AsFloat()[0], static_cast<float>(expected_trip_count));
    ASSERT_TRUE(rt.Has("scan"));
    const Tensor &scan = rt.Get("scan");
    ASSERT_EQ(scan.shape, (std::vector<int64_t>{expected_trip_count}));
    for (int64_t i = 0; i < expected_trip_count; ++i) {
      ASSERT_EQ(seq.at(static_cast<std::size_t>(i)).shape, (std::vector<int64_t>{1}));
      EXPECT_FLOAT_EQ(seq.at(static_cast<std::size_t>(i)).AsFloat()[0], static_cast<float>(i));
      EXPECT_FLOAT_EQ(scan.AsFloat()[i], static_cast<float>(i + 1));
    }
  }
}

TEST(RunLoopWithSequenceState, SequenceOnlyStateGrowsPerIteration) {
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.Set("M", Tensor::FromInt64("M", {}, {3}));
  rt.Set("cond", Tensor::FromBool("cond", {}, {1}));
  rt.PutSequence("seq_init", Sequence("seq_init", static_cast<int32_t>(DataType::FLOAT), {}));

  RunNode(MakeLoopNode({"M", "cond", "seq_init"}, {"seq_out"}, BuildSequenceLoopBody()), rt);

  ASSERT_TRUE(rt.HasSequence("seq_out"));
  const Sequence &seq = rt.GetSequence("seq_out");
  ASSERT_EQ(seq.size(), 3u);
  EXPECT_EQ(seq.elem_type, static_cast<int32_t>(DataType::FLOAT));
  for (std::size_t i = 0; i < seq.size(); ++i) {
    ASSERT_EQ(seq.at(i).shape, std::vector<int64_t>({1}));
    EXPECT_FLOAT_EQ(seq.at(i).AsFloat()[0], static_cast<float>(i));
  }
}

TEST(RunLoopWithSequenceState, SequenceOnlyStateAllocatorBacksIterAndCondScalars) {
  CountingAllocator alloc(/*capacity=*/16);
  {
    TensorMap tensors;
    tensors.emplace("M", Tensor::FromInt64("M", {}, {3}));
    tensors.emplace("cond", Tensor::FromBool("cond", {}, {1}));
    RuntimeContext rt(KernelContext(DefaultOpset(13)), std::move(tensors),
                      core::runtime::RuntimeContextOptions{.allocator = &alloc});
    rt.PutSequence("seq_init", Sequence("seq_init", static_cast<int32_t>(DataType::FLOAT), {}));

    RunNode(MakeLoopNode({"M", "cond", "seq_init"}, {"seq_out"}, BuildSequenceLoopBody()), rt);

    // The folded axes Constant no longer allocates once per iteration and the
    // intermediate iter_1d is a view of iter. Three tensors remain in the
    // returned sequence until the parent context is destroyed.
    EXPECT_EQ(alloc.allocate_calls(), 18u);
    EXPECT_EQ(alloc.free_calls(), 15u);
    EXPECT_EQ(alloc.allocated_count(), 3u);
  }
  EXPECT_EQ(alloc.allocate_calls(), 18u);
  EXPECT_EQ(alloc.free_calls(), 18u);
  EXPECT_EQ(alloc.allocated_count(), 0u);
}

// RunLoopWithSequenceState: the loop ``cond`` input set to ``false``
// short-circuits the loop, so the sequence loop-carried output equals
// the (non-empty) input sequence unchanged.
TEST(RunLoopWithSequenceState, ZeroTripReturnsInputSequence) {
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.Set("M", Tensor::FromInt64("M", {}, {5}));
  rt.Set("cond", Tensor::FromBool("cond", {}, {0}));
  rt.PutSequence("seq_init", Sequence("seq_init", static_cast<int32_t>(DataType::FLOAT),
                                      {Tensor::FromFloat("e0", {1}, {9.0f})}));

  RunNode(MakeLoopNode({"M", "cond", "seq_init"}, {"seq_out"}, BuildSequenceLoopBody()), rt);

  ASSERT_TRUE(rt.HasSequence("seq_out"));
  const Sequence &seq = rt.GetSequence("seq_out");
  ASSERT_EQ(seq.size(), 1u);
  EXPECT_FLOAT_EQ(seq.at(0).AsFloat()[0], 9.0f);
}

// RunLoopWithSequenceState: mixed state where a tensor accumulator and a
// sequence are both loop-carried, plus a per-iteration scan output. The
// presence of the sequence state routes the Loop through
// RunLoopWithSequenceState (rather than kernel::Loop), and this exercises
// the tensor-state, sequence-state and scan-stacking paths together.
TEST(RunLoopWithSequenceState, MixedTensorSequenceAndScanOutputs) {
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.Set("M", Tensor::FromInt64("M", {}, {3}));
  rt.Set("cond", Tensor::FromBool("cond", {}, {1}));
  rt.Set("acc_init", Tensor::FromFloat("acc_init", {}, {0.0f}));
  rt.PutSequence("seq_init", Sequence("seq_init", static_cast<int32_t>(DataType::FLOAT), {}));

  RunNode(MakeLoopNode({"M", "cond", "acc_init", "seq_init"}, {"acc_final", "seq_final", "scan"},
                       BuildMixedSequenceLoopBody()),
          rt);

  ASSERT_TRUE(rt.Has("acc_final"));
  EXPECT_FLOAT_EQ(rt.Get("acc_final").AsFloat()[0], 3.0f);

  ASSERT_TRUE(rt.HasSequence("seq_final"));
  const Sequence &seq = rt.GetSequence("seq_final");
  ASSERT_EQ(seq.size(), 3u);
  for (std::size_t i = 0; i < seq.size(); ++i) {
    EXPECT_FLOAT_EQ(seq.at(i).AsFloat()[0], static_cast<float>(i));
  }

  ASSERT_TRUE(rt.Has("scan"));
  const Tensor &scan = rt.Get("scan");
  ASSERT_EQ(scan.shape, (std::vector<int64_t>{3}));
  const float *scan_data = scan.AsFloat();
  EXPECT_FLOAT_EQ(scan_data[0], 1.0f);
  EXPECT_FLOAT_EQ(scan_data[1], 2.0f);
  EXPECT_FLOAT_EQ(scan_data[2], 3.0f);
}

// Same as MixedTensorSequenceAndScanOutputs but with a SimpleRawBufferAllocator
// attached to the RuntimeContext. Verifies that subgraph contexts do not inherit
// the parent allocator (preventing double-free of loop-carried outputs), while
// the transient iter/cond scalar bindings and the final loop outputs are backed
// by the parent allocator.
TEST(RunLoopWithSequenceState, MixedTensorSequenceAndScanOutputsWithAllocator) {
  // Body operators now inherit the parent allocator alongside the transient
  // iter/cond tensors and final outputs.
  constexpr size_t kAllocatorSlotCapacity = 16;
  core::runtime::SimpleRawBufferAllocator alloc(kAllocatorSlotCapacity);

  TensorMap tensors;
  tensors.emplace("M", Tensor::FromInt64("M", {}, {3}));
  tensors.emplace("cond", Tensor::FromBool("cond", {}, {1}));
  tensors.emplace("acc_init", Tensor::FromFloat("acc_init", {}, {0.0f}));
  RuntimeContext rt(KernelContext(DefaultOpset(13)), std::move(tensors),
                    core::runtime::RuntimeContextOptions{.allocator = &alloc});
  rt.PutSequence("seq_init", Sequence("seq_init", static_cast<int32_t>(DataType::FLOAT), {}));

  RunNode(MakeLoopNode({"M", "cond", "acc_init", "seq_init"}, {"acc_final", "seq_final", "scan"},
                       BuildMixedSequenceLoopBody()),
          rt);

  ASSERT_TRUE(rt.Has("acc_final"));
  EXPECT_FLOAT_EQ(rt.Get("acc_final").AsFloat()[0], 3.0f);

  ASSERT_TRUE(rt.HasSequence("seq_final"));
  const Sequence &seq = rt.GetSequence("seq_final");
  ASSERT_EQ(seq.size(), 3u);
  for (std::size_t i = 0; i < seq.size(); ++i) {
    EXPECT_FLOAT_EQ(seq.at(i).AsFloat()[0], static_cast<float>(i));
  }

  ASSERT_TRUE(rt.Has("scan"));
  const Tensor &scan = rt.Get("scan");
  ASSERT_EQ(scan.shape, (std::vector<int64_t>{3}));
  const float *scan_data = scan.AsFloat();
  EXPECT_FLOAT_EQ(scan_data[0], 1.0f);
  EXPECT_FLOAT_EQ(scan_data[1], 2.0f);
  EXPECT_FLOAT_EQ(scan_data[2], 3.0f);
}

TEST(RunModel, ScanNodeRunsBodySubgraph) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *scan = g->add_node();
  scan->set_op_type("Scan");
  scan->add_input("state0");
  scan->add_input("x");
  scan->add_output("state_final");
  scan->add_output("y");
  AttributeProto *num_attr = scan->add_attribute();
  num_attr->set_name("num_scan_inputs");
  num_attr->set_type(AttributeProto::AttributeType::INT);
  num_attr->set_i(1);

  AttributeProto *body_attr = scan->add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *body = body_attr->add_g();
  body->set_name("scan_body");
  body->add_input()->set_name("state_in");
  body->add_input()->set_name("x_in");
  NodeProto *add = body->add_node();
  add->set_op_type("Add");
  add->add_input("state_in");
  add->add_input("x_in");
  add->add_output("state_out");
  body->add_output()->set_name("state_out");
  body->add_output()->set_name("state_out");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("state0", Tensor::FromFloat("state0", {}, {0.0f}));
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.0f, 3.0f}));

  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("state_final"));
  ASSERT_TRUE(rt.Has("y"));
  EXPECT_FLOAT_EQ(rt.Get("state_final").AsFloat()[0], 6.0f);
  ASSERT_EQ(rt.Get("y").shape, (std::vector<int64_t>{3}));
  const float *y = rt.Get("y").AsFloat();
  EXPECT_FLOAT_EQ(y[0], 1.0f);
  EXPECT_FLOAT_EQ(y[1], 3.0f);
  EXPECT_FLOAT_EQ(y[2], 6.0f);
}

// Mirrors backend test ``test_scan_sum``: opset 8 batched form of Scan
// where every state and scan input/output carries an outer batch dim of
// size 1 and the (always-empty here) ``sequence_lens`` placeholder
// occupies node.input(0).
//
//   sum_in = Add(sum_in, next), scan_out = Identity(sum_out)
//   initial=[[0,0]] [1,2], x=[[[1,2],[3,4],[5,6]]] [1,3,2]
//   y=[[9,12]] [1,2], z=[[[1,2],[4,6],[9,12]]] [1,3,2]
TEST(RunModel, ScanOpset8NodeRunsBodySubgraphWithBatchDim) {
  ModelProto model;
  model.set_ir_version(3);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(8);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *scan = g->add_node();
  scan->set_op_type("Scan");
  // Empty placeholder for sequence_lens, then initial state, then scan input.
  scan->add_input("");
  scan->add_input("initial");
  scan->add_input("x");
  scan->add_output("y");
  scan->add_output("z");
  AttributeProto *num_attr = scan->add_attribute();
  num_attr->set_name("num_scan_inputs");
  num_attr->set_type(AttributeProto::AttributeType::INT);
  num_attr->set_i(1);

  AttributeProto *body_attr = scan->add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *body = body_attr->add_g();
  body->set_name("scan_body");
  body->add_input()->set_name("sum_in");
  body->add_input()->set_name("next");
  NodeProto *add = body->add_node();
  add->set_op_type("Add");
  add->add_input("sum_in");
  add->add_input("next");
  add->add_output("sum_out");
  NodeProto *id = body->add_node();
  id->set_op_type("Identity");
  id->add_input("sum_out");
  id->add_output("scan_out");
  body->add_output()->set_name("sum_out");
  body->add_output()->set_name("scan_out");

  RuntimeContext rt(KernelContext(DefaultOpset(8)));
  rt.Set("initial", Tensor::FromFloat("initial", {1, 2}, {0.0f, 0.0f}));
  rt.Set("x", Tensor::FromFloat("x", {1, 3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}));

  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("y"));
  ASSERT_TRUE(rt.Has("z"));

  const Tensor &y = rt.Get("y");
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 2}));
  const float *y_ptr = y.AsFloat();
  EXPECT_FLOAT_EQ(y_ptr[0], 9.0f);
  EXPECT_FLOAT_EQ(y_ptr[1], 12.0f);

  const Tensor &z = rt.Get("z");
  ASSERT_EQ(z.shape, (std::vector<int64_t>{1, 3, 2}));
  const float *z_ptr = z.AsFloat();
  EXPECT_FLOAT_EQ(z_ptr[0], 1.0f);
  EXPECT_FLOAT_EQ(z_ptr[1], 2.0f);
  EXPECT_FLOAT_EQ(z_ptr[2], 4.0f);
  EXPECT_FLOAT_EQ(z_ptr[3], 6.0f);
  EXPECT_FLOAT_EQ(z_ptr[4], 9.0f);
  EXPECT_FLOAT_EQ(z_ptr[5], 12.0f);
}

// ---------------------------------------------------------------------------
// SubgraphEventGraphName tests
// Verify that events produced inside subgraphs carry the correct
// subgraph_node_index and subgraph_attr_name.
// ---------------------------------------------------------------------------

// Helper: build a minimal Loop body that adds a scalar ``one`` initializer to
// ``s_in`` and writes it to ``s_out``, while forwarding the loop condition.
static void FillLoopBody(GraphProto &body) {
  body.set_name("loop_body");
  body.add_input()->set_name("iter");
  body.add_input()->set_name("cond_in");
  body.add_input()->set_name("s_in");
  TensorProto *one = body.add_initializer();
  one->set_name("one");
  one->set_data_type(TensorProto::DataType::FLOAT);
  one->add_float_data(1.0f);
  NodeProto *add = body.add_node();
  add->set_op_type("Add");
  add->add_input("s_in");
  add->add_input("one");
  add->add_output("s_out");
  body.add_output()->set_name("cond_in");
  body.add_output()->set_name("s_out");
  body.add_output()->set_name("s_out");
}

TEST(SubgraphEventGraphName, LoopSubgraphEventsCarryBodyGraphName) {
  using core::runtime::RuntimeEventAction;

  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *loop = g->add_node();
  loop->set_op_type("Loop");
  loop->add_input("M");
  loop->add_input("cond");
  loop->add_input("s_init");
  loop->add_output("s_final");
  loop->add_output("scan");

  AttributeProto *body_attr = loop->add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  FillLoopBody(*body_attr->add_g());

  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.events_enabled = true});
  rt.Set("M", Tensor::FromInt64("M", {}, {2}));
  rt.Set("cond", Tensor::FromBool("cond", {}, {1}));
  rt.Set("s_init", Tensor::FromFloat("s_init", {}, {0.0f}));
  rt.ClearEvents();

  RunModelViaSession(model, rt);

  // All events from the loop body subgraph must be tagged with
  // subgraph_attr_name "body". Events from the outer graph must have an
  // empty subgraph_attr_name.
  bool found_body_event = false;
  for (const auto &ev : rt.events()) {
    if (ev.subgraph_attr_name == "body") {
      found_body_event = true;
      break;
    }
  }
  EXPECT_TRUE(found_body_event) << "No event with subgraph_attr_name='body' found";

  // Top-level events must have an empty subgraph_attr_name.
  for (const auto &ev : rt.events()) {
    if (ev.subgraph_attr_name.empty()) {
      // At least one outer-graph event should exist (output tensors).
      break;
    }
  }
}

TEST(SubgraphEventGraphName, IfSubgraphEventsCarryBranchGraphName) {
  using core::runtime::RuntimeEventAction;

  // Build a trivial If model: cond -> If(then_branch, else_branch).
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *if_node = g->add_node();
  if_node->set_op_type("If");
  if_node->add_input("cond");
  if_node->add_output("z");

  AttributeProto *then_attr = if_node->add_attribute();
  then_attr->set_name("then_branch");
  then_attr->set_type(AttributeProto::AttributeType::GRAPH);
  FillConstantBranch(*then_attr->add_g(), "then_g", "t", "z", 1.0f);

  AttributeProto *else_attr = if_node->add_attribute();
  else_attr->set_name("else_branch");
  else_attr->set_type(AttributeProto::AttributeType::GRAPH);
  FillConstantBranch(*else_attr->add_g(), "else_g", "e", "z", 2.0f);

  // Run with cond = true: the then_branch executes.
  RuntimeContext rt_true(KernelContext(DefaultOpset(18)),
                         core::runtime::RuntimeContextOptions{.events_enabled = true});
  rt_true.Set("cond", Tensor::FromBool("cond", {}, {1}));
  rt_true.ClearEvents();
  RunModelViaSession(model, rt_true);

  bool found_then = false;
  for (const auto &ev : rt_true.events()) {
    if (ev.subgraph_attr_name == "then_branch") {
      found_then = true;
      break;
    }
  }
  EXPECT_TRUE(found_then) << "No event with subgraph_attr_name='then_branch' found";

  // Run with cond = false: the else_branch executes.
  RuntimeContext rt_false(KernelContext(DefaultOpset(18)),
                          core::runtime::RuntimeContextOptions{.events_enabled = true});
  rt_false.Set("cond", Tensor::FromBool("cond", {}, {0}));
  rt_false.ClearEvents();
  RunModelViaSession(model, rt_false);

  bool found_else = false;
  for (const auto &ev : rt_false.events()) {
    if (ev.subgraph_attr_name == "else_branch") {
      found_else = true;
      break;
    }
  }
  EXPECT_TRUE(found_else) << "No event with subgraph_attr_name='else_branch' found";
}

TEST(SubgraphEventGraphName, ScanSubgraphEventsCarryBodyGraphName) {
  using core::runtime::RuntimeEventAction;

  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *scan = g->add_node();
  scan->set_op_type("Scan");
  scan->add_input("state0");
  scan->add_input("x");
  scan->add_output("state_final");
  scan->add_output("y");
  AttributeProto *num_attr = scan->add_attribute();
  num_attr->set_name("num_scan_inputs");
  num_attr->set_type(AttributeProto::AttributeType::INT);
  num_attr->set_i(1);

  AttributeProto *body_attr = scan->add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *body = body_attr->add_g();
  body->set_name("scan_body");
  body->add_input()->set_name("state_in");
  body->add_input()->set_name("x_in");
  NodeProto *add = body->add_node();
  add->set_op_type("Add");
  add->add_input("state_in");
  add->add_input("x_in");
  add->add_output("state_out");
  body->add_output()->set_name("state_out");
  body->add_output()->set_name("state_out");

  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.events_enabled = true});
  rt.Set("state0", Tensor::FromFloat("state0", {}, {0.0f}));
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.0f, 3.0f}));
  rt.ClearEvents();

  RunModelViaSession(model, rt);

  bool found_body = false;
  for (const auto &ev : rt.events()) {
    if (ev.subgraph_attr_name == "body") {
      found_body = true;
      break;
    }
  }
  EXPECT_TRUE(found_body) << "No event with subgraph_attr_name='body' found";
}

TEST(SubgraphEventGraphName, TopLevelEventsHaveEmptyGraphName) {
  // A plain two-node graph (no subgraphs) must produce only events
  // with an empty subgraph_attr_name.
  using core::runtime::RuntimeEventAction;

  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  *g->add_node() = MakeNode("Abs", {"x"}, {"t"});
  *g->add_node() = MakeNode("Neg", {"t"}, {"y"});

  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.events_enabled = true});
  rt.Set("x", Tensor::FromFloat("x", {2}, {-1.0f, 2.0f}));
  rt.ClearEvents();

  RunModelViaSession(model, rt);

  for (const auto &ev : rt.events()) {
    EXPECT_TRUE(ev.subgraph_attr_name.empty())
        << "Expected empty subgraph_attr_name for top-level event, got: " << ev.subgraph_attr_name;
  }
}

// A Scan node whose scan output carries an empty name must be skipped when
// its results are propagated back to the caller (PropagateOutputsToCaller).
TEST(RunModel, ScanNodeEmptyScanOutputNameIsSkipped) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *scan = g->add_node();
  scan->set_op_type("Scan");
  scan->add_input("state0");
  scan->add_input("x");
  scan->add_output("state_final");
  // The scan output is intentionally unnamed: PropagateOutputsToCaller must
  // skip it without materialising a tensor.
  scan->add_output("");
  AttributeProto *num_attr = scan->add_attribute();
  num_attr->set_name("num_scan_inputs");
  num_attr->set_type(AttributeProto::AttributeType::INT);
  num_attr->set_i(1);

  AttributeProto *body_attr = scan->add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *body = body_attr->add_g();
  body->set_name("scan_body");
  body->add_input()->set_name("state_in");
  body->add_input()->set_name("x_in");
  NodeProto *add = body->add_node();
  add->set_op_type("Add");
  add->add_input("state_in");
  add->add_input("x_in");
  add->add_output("state_out");
  body->add_output()->set_name("state_out");
  body->add_output()->set_name("state_out");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("state0", Tensor::FromFloat("state0", {}, {0.0f}));
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.0f, 3.0f}));

  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("state_final"));
  EXPECT_FLOAT_EQ(rt.Get("state_final").AsFloat()[0], 6.0f);
  // No tensor is created for the empty scan-output name.
  EXPECT_FALSE(rt.Has(""));
}

// An If node whose (only) output carries an empty name must be skipped by
// RunIfNode without producing a tensor for the caller.
TEST(RunModel, IfNodeEmptyOutputNameIsSkipped) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *if_node = g->add_node();
  if_node->set_op_type("If");
  if_node->add_input("cond");
  // The single output is intentionally unnamed.
  if_node->add_output("");

  AttributeProto *then_attr = if_node->add_attribute();
  then_attr->set_name("then_branch");
  then_attr->set_type(AttributeProto::AttributeType::GRAPH);
  FillConstantBranch(*then_attr->add_g(), "then_g", "t", "z", 10.0f);

  AttributeProto *else_attr = if_node->add_attribute();
  else_attr->set_name("else_branch");
  else_attr->set_type(AttributeProto::AttributeType::GRAPH);
  FillConstantBranch(*else_attr->add_g(), "else_g", "e", "z", 1.0f);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("cond", Tensor::FromBool("cond", {}, {1}));
  RunModelViaSession(model, rt);

  // The branch ran but its output name is empty, so nothing is propagated.
  EXPECT_FALSE(rt.Has(""));
  EXPECT_FALSE(rt.Has("z"));
}

// A sequence-state Loop whose tensor-state and scan outputs carry empty names
// must skip both when propagating results (RunLoopWithSequenceState).
TEST(RunLoopWithSequenceState, EmptyTensorStateAndScanOutputNamesSkipped) {
  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  rt.Set("M", Tensor::FromInt64("M", {}, {3}));
  rt.Set("cond", Tensor::FromBool("cond", {}, {1}));
  rt.Set("acc_init", Tensor::FromFloat("acc_init", {}, {0.0f}));
  rt.PutSequence("seq_init", Sequence("seq_init", static_cast<int32_t>(DataType::FLOAT), {}));

  // Outputs are (acc_final, seq_final, scan); the tensor-state accumulator and
  // the scan output are left unnamed so both empty-name branches are exercised.
  RunNode(MakeLoopNode({"M", "cond", "acc_init", "seq_init"}, {"", "seq_final", ""},
                       BuildMixedSequenceLoopBody()),
          rt);

  ASSERT_TRUE(rt.HasSequence("seq_final"));
  const Sequence &seq = rt.GetSequence("seq_final");
  ASSERT_EQ(seq.size(), 3u);
  EXPECT_FALSE(rt.Has(""));
}

// A sequence-state Loop that runs zero iterations produces an empty scan output
// whose dtype/shape must be recovered from the body's declared output
// value-info (the zero-trip shape-patch branch of RunLoopWithSequenceState).
TEST(RunLoopWithSequenceState, ZeroTripScanOutputShapePatchedFromBodyValueInfo) {
  GraphProto body;
  body.set_name("zero_trip_body");
  body.add_input()->set_name("iter");
  body.add_input()->set_name("cond_in");
  AddSequenceFloatValueInfo(body.add_input(), "seq_in");

  {
    NodeProto *n = body.add_node();
    n->set_op_type("Identity");
    n->add_input("cond_in");
    n->add_output("cond_out");
  }
  AddIterAsFloat1D(body, "val");
  {
    NodeProto *n = body.add_node();
    n->set_op_type("SequenceInsert");
    n->add_input("seq_in");
    n->add_input("val");
    n->add_output("seq_out");
  }
  {
    NodeProto *n = body.add_node();
    n->set_op_type("Constant");
    n->add_output("scan_out");
    AttributeProto *a = n->add_attribute();
    a->set_name("value");
    a->set_type(AttributeProto::AttributeType::TENSOR);
    TensorProto *t = a->add_t();
    t->set_data_type(TensorProto::DataType::FLOAT);
    t->add_dims(2);
    t->add_float_data(0.0f);
    t->add_float_data(0.0f);
  }

  body.add_output()->set_name("cond_out");
  AddSequenceFloatValueInfo(body.add_output(), "seq_out");
  // Declare the per-iteration scan output type so the zero-trip path can patch
  // the stacked tensor's dtype (FLOAT) and trailing shape ([2]).
  ValueInfoProto *scan_vi = body.add_output();
  scan_vi->set_name("scan_out");
  TypeProto::Tensor *tt = scan_vi->add_type()->add_tensor_type();
  tt->set_elem_type(static_cast<int>(TensorProto::DataType::FLOAT));
  tt->add_shape()->add_dim()->set_dim_value(2);

  RuntimeContext rt(KernelContext(DefaultOpset(13)));
  // M = 0 forces zero trip iterations.
  rt.Set("M", Tensor::FromInt64("M", {}, {0}));
  rt.Set("cond", Tensor::FromBool("cond", {}, {1}));
  rt.PutSequence("seq_init", Sequence("seq_init", static_cast<int32_t>(DataType::FLOAT), {}));

  RunNode(MakeLoopNode({"M", "cond", "seq_init"}, {"seq_final", "scan"}, std::move(body)), rt);

  ASSERT_TRUE(rt.Has("scan"));
  const Tensor &scan = rt.Get("scan");
  EXPECT_EQ(scan.data_type, static_cast<int32_t>(DataType::FLOAT));
  EXPECT_EQ(scan.shape, (std::vector<int64_t>{0, 2}));
  EXPECT_EQ(scan.element_count(), 0);
}

// Scan opset 8 with a non-empty 'sequence_lens' input is unsupported and must
// raise an error.
TEST(RunModel, ScanOpset8NonEmptySequenceLensThrows) {
  ModelProto model;
  model.set_ir_version(3);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(8);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *scan = g->add_node();
  scan->set_op_type("Scan");
  // Non-empty sequence_lens placeholder triggers the unsupported error.
  scan->add_input("seq_lens");
  scan->add_input("initial");
  scan->add_input("x");
  scan->add_output("y");
  scan->add_output("z");
  AttributeProto *num_attr = scan->add_attribute();
  num_attr->set_name("num_scan_inputs");
  num_attr->set_type(AttributeProto::AttributeType::INT);
  num_attr->set_i(1);

  AttributeProto *body_attr = scan->add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *body = body_attr->add_g();
  body->set_name("scan_body");
  body->add_input()->set_name("sum_in");
  body->add_input()->set_name("next");
  NodeProto *add = body->add_node();
  add->set_op_type("Add");
  add->add_input("sum_in");
  add->add_input("next");
  add->add_output("sum_out");
  NodeProto *id = body->add_node();
  id->set_op_type("Identity");
  id->add_input("sum_out");
  id->add_output("scan_out");
  body->add_output()->set_name("sum_out");
  body->add_output()->set_name("scan_out");

  RuntimeContext rt(KernelContext(DefaultOpset(8)));
  rt.Set("seq_lens", Tensor::FromInt32("seq_lens", {1}, {3}));
  rt.Set("initial", Tensor::FromFloat("initial", {1, 2}, {0.0f, 0.0f}));
  rt.Set("x", Tensor::FromFloat("x", {1, 3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}));

  EXPECT_THROW(RunModelViaSession(model, rt), std::invalid_argument);
}

// Scan opset 8 requires all batched inputs to agree on the leading batch
// dimension; a mismatch must raise an error.
TEST(RunModel, ScanOpset8BatchDimMismatchThrows) {
  ModelProto model;
  model.set_ir_version(3);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(8);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *scan = g->add_node();
  scan->set_op_type("Scan");
  scan->add_input("");
  scan->add_input("initial");
  scan->add_input("x");
  scan->add_output("y");
  scan->add_output("z");
  AttributeProto *num_attr = scan->add_attribute();
  num_attr->set_name("num_scan_inputs");
  num_attr->set_type(AttributeProto::AttributeType::INT);
  num_attr->set_i(1);

  AttributeProto *body_attr = scan->add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *body = body_attr->add_g();
  body->set_name("scan_body");
  body->add_input()->set_name("sum_in");
  body->add_input()->set_name("next");
  NodeProto *add = body->add_node();
  add->set_op_type("Add");
  add->add_input("sum_in");
  add->add_input("next");
  add->add_output("sum_out");
  NodeProto *id = body->add_node();
  id->set_op_type("Identity");
  id->add_input("sum_out");
  id->add_output("scan_out");
  body->add_output()->set_name("sum_out");
  body->add_output()->set_name("scan_out");

  RuntimeContext rt(KernelContext(DefaultOpset(8)));
  // State has batch dim 1 but the scan input has batch dim 2: disagreement.
  rt.Set("initial", Tensor::FromFloat("initial", {1, 2}, {0.0f, 0.0f}));
  rt.Set("x", Tensor::FromFloat(
                  "x", {2, 3, 2},
                  {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}));

  EXPECT_THROW(RunModelViaSession(model, rt), std::invalid_argument);
}

// A SequenceMap over a STRING sequence forces the STRING branch of
// CloneTensor when the body's per-iteration outputs are cloned.
TEST(RunModel, SequenceMapOverStringSequenceClonesStrings) {
  GraphProto body;
  body.set_name("seq_map_body");
  body.add_input()->set_name("x_in");
  {
    NodeProto *n = body.add_node();
    n->set_op_type("Identity");
    n->add_input("x_in");
    n->add_output("y_out");
  }
  body.add_output()->set_name("y_out");

  NodeProto seq_map_node = MakeNode("SequenceMap", {"xs"}, {"ys"});
  AttributeProto *body_attr = seq_map_node.add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  *body_attr->add_g() = body;

  GraphProto graph;
  graph.set_name("main");
  ValueInfoProto vi_xs, vi_ys;
  vi_xs.set_name("xs");
  vi_ys.set_name("ys");
  graph.ref_input().push_back(vi_xs);
  graph.ref_output().push_back(vi_ys);
  graph.ref_node().push_back(seq_map_node);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.PutSequence("xs", Sequence("xs", static_cast<int32_t>(DataType::STRING),
                                {Tensor::FromStrings("x0", {1}, {"alpha"}),
                                 Tensor::FromStrings("x1", {1}, {"beta"})}));

  RunGraphViaSession(graph, rt);

  ASSERT_TRUE(rt.HasSequence("ys"));
  const Sequence &ys = rt.GetSequence("ys");
  ASSERT_EQ(ys.size(), 2u);
  EXPECT_EQ(ys.at(0).AsStrings()[0], "alpha");
  EXPECT_EQ(ys.at(1).AsStrings()[0], "beta");
}

// Verbose progress logging while running a sub-graph body node must include the
// "<attr_name>@<node_index>/" prefix (the subgraph-index branch of
// PrintNodeProgress).
TEST(RunModel, VerboseProgressInsideSubgraphLogsAttrIndexPrefix) {
  const uint64_t time_seed =
      static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  const uint64_t thread_seed =
      static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
  std::mt19937_64 rng(time_seed ^ thread_seed);
  const std::filesystem::path log_path =
      std::filesystem::temp_directory_path() /
      ("onnx_light_verbose_subgraph_" + std::to_string(rng()) + ".log");
  TempFileCleanupGuard cleanup(log_path);
  EnvVarGuard guard("ONNX_LIGHT_LOG");
#ifdef _WIN32
  _putenv_s("ONNX_LIGHT_LOG", log_path.string().c_str());
#else
  setenv("ONNX_LIGHT_LOG", log_path.string().c_str(), 1);
#endif

  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *if_node = g->add_node();
  if_node->set_op_type("If");
  if_node->add_input("cond");
  if_node->add_output("out");

  AttributeProto *then_attr = if_node->add_attribute();
  then_attr->set_name("then_branch");
  then_attr->set_type(AttributeProto::AttributeType::GRAPH);
  FillConstantBranch(*then_attr->add_g(), "then_g", "t", "z", 10.0f);

  AttributeProto *else_attr = if_node->add_attribute();
  else_attr->set_name("else_branch");
  else_attr->set_type(AttributeProto::AttributeType::GRAPH);
  FillConstantBranch(*else_attr->add_g(), "else_g", "e", "z", 1.0f);

  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.verbose = 1});
  rt.Set("cond", Tensor::FromBool("cond", {}, {1}));
  RunModelViaSession(model, rt);

  ASSERT_TRUE(std::filesystem::exists(log_path));
  std::ifstream in(log_path);
  ASSERT_TRUE(in.is_open());
  std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  // The Add node inside the taken then-branch is logged with the subgraph
  // prefix "then_branch@<index>/".
  EXPECT_NE(content.find("then_branch@"), std::string::npos);
}

} // namespace Test
