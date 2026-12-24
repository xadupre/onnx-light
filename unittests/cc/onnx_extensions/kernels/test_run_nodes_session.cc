// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_run_nodes_helpers.h"

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/builder/graph_builder.h"
#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/tuning/kernel_tuning.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_op/operator_sets.h"
#include "onnx_proto/onnx_helper.h"

#include <gtest/gtest.h>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::DefaultOpset;
using core::runtime::DataType;
using core::runtime::ExecutionPlan;
using core::runtime::KernelContext;
using core::runtime::RegisterModelFunctions;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeParameters;
using core::runtime::RuntimeSession;
using core::runtime::RuntimeSessionOptions;
using core::runtime::Sequence;
using core::runtime::Tensor;
using core::runtime::Tensors;

namespace Test {

using run_nodes_test::CountingAllocator;
using run_nodes_test::MakeNode;
using run_nodes_test::TestLambdaKernel;

namespace {

class TestTunableKernel : public core::runtime::KernelBase {
public:
  TestTunableKernel(const NodeProto &node, core::runtime::KernelTuningKey key)
      : core::runtime::KernelBase(core::runtime::KernelContext{}), key_(std::move(key)) {
    set_node(node);
  }

  core::runtime::KernelTuningKey TuningKey(int32_t element_type) const override {
    core::runtime::KernelTuningKey key = key_;
    key.element_type = element_type;
    return key;
  }

  void Configure(const core::runtime::KernelTuningParameters &parameters) override {
    configured_value_ = parameters.Get<int64_t>("algorithm.threshold");
  }

  void Run(RuntimeContext &rt) override {
    rt.Set(node_->output(0), Tensor::FromInt64({1}, std::vector<int64_t>{configured_value_}));
  }

private:
  core::runtime::KernelTuningKey key_;
  int64_t configured_value_ = -1;
};

} // namespace

TEST(RuntimeSession, OwnsAndExecutesNamedRewriting) {
  const auto lookup = [](const std::string &op_type) {
    return onnx_op::GetAllOnnxOpSchemasWithHistory(op_type, false);
  };
  const auto make = [&](const char *op_type) {
    core::builder::GraphBuilder builder("g", lookup, {{"", 18}});
    builder.MakeInput("x", core::symbolic::TensorType::kFloat, core::symbolic::SymShape());
    builder.MakeNode(op_type, {"x"}, {"y"});
    builder.MakeOutput("y");
    return builder;
  };
  const auto run = [](RuntimeSession &session) {
    RuntimeContext rt(KernelContext(DefaultOpset(18)));
    rt.Set("x", Tensor::FromFloat({}, {2.0f}));
    session.Run(rt);
    return rt.Get("y").AsFloat()[0];
  };

  const auto selected = [&]() {
    auto source = make("Abs");
    auto model = source.ToModel();
    model.add_rewritings("alternate", source.DiffRewritings(make("Neg").ToModel()));
    RuntimeSession base(model);
    EXPECT_FLOAT_EQ(run(base), 2.0f);
    EXPECT_THROW((RuntimeSession(model, "missing", RuntimeSessionOptions{}, lookup)),
                 std::invalid_argument);
    return std::make_unique<RuntimeSession>(model, "alternate", RuntimeSessionOptions{}, lookup);
  }();
  EXPECT_FLOAT_EQ(run(*selected), -2.0f);
}

TEST(RuntimeSession, InitializesKernelsThenRunsAndReleases) {
  // A RuntimeSession is constructed with a precomputed ExecutionPlan; its
  // kernels are resolved on the first Run against the supplied RuntimeContext
  // and only then is it run. Running it must produce the graph outputs and
  // release the scheduled intermediates, exactly like running a model's
  // graph or `SubgraphSession` (which build and run through a RuntimeSession
  // internally).
  using core::runtime::ExecutionPlan;
  using core::runtime::RuntimeSession;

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

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.set_release_intermediates(true);
  rt.Set("x", Tensor::FromFloat({2}, {-1.0f, 2.0f}));
  rt.Set("z", Tensor::FromFloat({2}, {10.0f, 20.0f}));

  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  RuntimeSession session(plan);
  session.Run(rt);

  // "t" was released, "y" (output) survived with the expected values.
  EXPECT_FALSE(rt.Has("t"));
  ASSERT_TRUE(rt.Has("y"));
  const float *y = rt.Get("y").AsFloat();
  ASSERT_EQ(rt.Get("y").element_count(), 2);
  EXPECT_FLOAT_EQ(y[0], 1.0f + 10.0f);
  EXPECT_FLOAT_EQ(y[1], 2.0f + 20.0f);
}

GraphProto MakeViewChainGraph() {
  // t = Abs(x) is viewed by Identity, Reshape, Unsqueeze, Squeeze and Flatten,
  // then read again by y2 after the last view.
  GraphProto graph;
  for (const char *name : {"x", "shape", "axes"}) {
    ValueInfoProto vi;
    vi.set_name(name);
    graph.ref_input().push_back(vi);
  }
  for (const char *name : {"y", "y2"}) {
    ValueInfoProto vi;
    vi.set_name(name);
    graph.ref_output().push_back(vi);
  }
  graph.ref_node().push_back(MakeNode("Abs", {"x"}, {"t"}));
  graph.ref_node().push_back(MakeNode("Identity", {"t"}, {"a"}));
  graph.ref_node().push_back(MakeNode("Reshape", {"a", "shape"}, {"r"}));
  graph.ref_node().push_back(MakeNode("Unsqueeze", {"r", "axes"}, {"u"}));
  graph.ref_node().push_back(MakeNode("Squeeze", {"u", "axes"}, {"s"}));
  graph.ref_node().push_back(MakeNode("Flatten", {"s"}, {"f"}));
  graph.ref_node().push_back(MakeNode("Neg", {"f"}, {"y"}));
  graph.ref_node().push_back(MakeNode("Abs", {"t"}, {"y2"}));
  return graph;
}

void SetViewChainInputs(RuntimeContext &rt) {
  rt.Set("x", Tensor::FromFloat({2, 3}, {-1, -2, -3, -4, -5, -6}));
  rt.Set("shape", Tensor::FromInt64({1}, {6}));
  rt.Set("axes", Tensor::FromInt64({1}, {0}));
}

TEST(RuntimeSession, ViewOperatorsShareTheBufferOfTheirInput) {
  const GraphProto graph = MakeViewChainGraph();
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  SetViewChainInputs(rt);
  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  for (const char *name : {"t", "a", "r", "u", "s", "f"})
    EXPECT_EQ(plan.aliased().count(name), 1u) << name;
  RuntimeSession session(plan);
  session.Run(rt);

  const void *t = rt.Get("t").bytes();
  for (const char *name : {"a", "r", "u", "s", "f"})
    EXPECT_EQ(rt.Get(name).bytes(), t) << name;
  EXPECT_EQ(rt.Get("r").shape, (std::vector<int64_t>{6}));
  EXPECT_EQ(rt.Get("u").shape, (std::vector<int64_t>{1, 6}));
  EXPECT_EQ(rt.Get("s").shape, (std::vector<int64_t>{6}));
  EXPECT_EQ(rt.Get("f").shape, (std::vector<int64_t>{6, 1}));
}

TEST(RuntimeSession, ViewOperatorsKeepTheirInputAliveWhenReleasingIntermediates) {
  const GraphProto graph = MakeViewChainGraph();
  CountingAllocator alloc(/*capacity=*/16);
  {
    RuntimeContext rt(KernelContext(DefaultOpset(18)),
                      core::runtime::RuntimeContextOptions{.allocator = &alloc});
    rt.set_release_intermediates(true);
    SetViewChainInputs(rt);
    const size_t before = alloc.allocate_calls();
    RuntimeSession session(rt.GetExecutionPlan(graph));
    session.Run(rt);

    // Only t, y and y2 are allocated: every view shares the buffer of t.
    EXPECT_EQ(alloc.allocate_calls() - before, 3u);
    for (const char *name : {"t", "a", "r", "u", "s", "f"})
      EXPECT_FALSE(rt.Has(name)) << name;
    const Tensor &y = rt.Get("y");
    const Tensor &y2 = rt.Get("y2");
    ASSERT_EQ(y.shape, (std::vector<int64_t>{6, 1}));
    ASSERT_EQ(y2.shape, (std::vector<int64_t>{2, 3}));
    for (int i = 0; i < 6; ++i) {
      EXPECT_FLOAT_EQ(y.AsFloat()[i], -static_cast<float>(i + 1));
      EXPECT_FLOAT_EQ(y2.AsFloat()[i], static_cast<float>(i + 1));
    }
  }
  EXPECT_EQ(alloc.allocated_count(), 0u);
}

TEST(RuntimeSession, ViewOperatorProducingAGraphOutputOwnsItsBuffer) {
  GraphProto graph;
  ValueInfoProto vi_x;
  vi_x.set_name("x");
  graph.ref_input().push_back(vi_x);
  ValueInfoProto vi_y;
  vi_y.set_name("y");
  graph.ref_output().push_back(vi_y);
  graph.ref_node().push_back(MakeNode("Abs", {"x"}, {"t"}));
  graph.ref_node().push_back(MakeNode("Identity", {"t"}, {"y"}));

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.set_release_intermediates(true);
  rt.Set("x", Tensor::FromFloat({2}, {-1.0f, 2.0f}));
  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  EXPECT_EQ(plan.aliased().count("y"), 0u);
  RuntimeSession session(plan);
  session.Run(rt);

  EXPECT_FALSE(rt.Has("t"));
  const Tensor &y = rt.Get("y");
  ASSERT_EQ(y.element_count(), 2);
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 1.0f);
  EXPECT_FLOAT_EQ(y.AsFloat()[1], 2.0f);
}

TEST(RunNode, ViewOperatorOutsideASessionOwnsItsBuffer) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}));
  rt.Set("shape", Tensor::FromInt64({1}, {4}));
  core::runtime::RunNode(MakeNode("Reshape", {"x", "shape"}, {"y"}), rt);
  EXPECT_NE(rt.Get("y").bytes(), rt.Get("x").bytes());
  rt.Remove("x");
  const Tensor &y = rt.Get("y");
  ASSERT_EQ(y.shape, (std::vector<int64_t>{4}));
  for (int i = 0; i < 4; ++i)
    EXPECT_FLOAT_EQ(y.AsFloat()[i], static_cast<float>(i + 1));
}

GraphProto MakeGraph(const std::vector<std::string> &inputs,
                     const std::vector<std::string> &outputs, const std::vector<NodeProto> &nodes) {
  GraphProto graph;
  for (const std::string &name : inputs) {
    ValueInfoProto vi;
    vi.set_name(name);
    graph.ref_input().push_back(vi);
  }
  for (const std::string &name : outputs) {
    ValueInfoProto vi;
    vi.set_name(name);
    graph.ref_output().push_back(vi);
  }
  for (const NodeProto &node : nodes)
    graph.ref_node().push_back(node);
  return graph;
}

bool OwnsItsBuffer(const Tensor &tensor) {
  return !tensor.is_borrowed() || tensor.borrowed_owner().use_count() != 0;
}

TEST(RuntimeSession, ViewStoredInASequenceOwnsItsBuffer) {
  const GraphProto graph = MakeGraph(
      {"x", "pos"}, {"s", "y"},
      {MakeNode("Abs", {"x"}, {"t"}), MakeNode("Identity", {"t"}, {"v"}),
       MakeNode("SequenceConstruct", {"v"}, {"s"}), MakeNode("SequenceAt", {"s", "pos"}, {"y"})});
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.set_release_intermediates(true);
  rt.Set("x", Tensor::FromFloat({2}, {-1.0f, -2.0f}));
  rt.Set("pos", Tensor::FromInt64({}, {0}));
  RuntimeSession session(rt.GetExecutionPlan(graph));
  session.Run(rt);

  EXPECT_FALSE(rt.Has("t"));
  const Tensor &element = rt.GetSequence("s").at(0);
  EXPECT_TRUE(OwnsItsBuffer(element));
  EXPECT_FLOAT_EQ(element.AsFloat()[1], 2.0f);
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], 1.0f);
}

TEST(RuntimeSession, KeptOutputViewedByAnotherViewOwnsItsBuffer) {
  const GraphProto graph =
      MakeGraph({"x"}, {"y", "z"},
                {MakeNode("Abs", {"x"}, {"t"}), MakeNode("Identity", {"t"}, {"y"}),
                 MakeNode("Identity", {"y"}, {"v"}), MakeNode("Neg", {"v"}, {"z"})});
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.set_release_intermediates(true);
  rt.Set("x", Tensor::FromFloat({2}, {-1.0f, -2.0f}));
  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  EXPECT_EQ(plan.alias_views(), (std::unordered_set<std::string>{"v"}));
  RuntimeSession session(plan);
  session.Run(rt);

  EXPECT_FALSE(rt.Has("t"));
  EXPECT_TRUE(OwnsItsBuffer(rt.Get("y")));
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[1], 2.0f);
  EXPECT_FLOAT_EQ(rt.Get("z").AsFloat()[1], -2.0f);
}

TEST(RuntimeSession, StringViewsKeepTheirStringData) {
  const GraphProto graph =
      MakeGraph({"x", "shape", "b"}, {"y"},
                {MakeNode("Identity", {"x"}, {"a"}), MakeNode("Reshape", {"a", "shape"}, {"r"}),
                 MakeNode("Equal", {"r", "b"}, {"y"})});
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::MakeString({2}, {"a", "b"}));
  rt.Set("shape", Tensor::FromInt64({2}, {1, 2}));
  rt.Set("b", Tensor::MakeString({1, 2}, {"a", "c"}));
  RuntimeSession session(rt.GetExecutionPlan(graph));
  session.Run(rt);

  const Tensor &y = rt.Get("y");
  ASSERT_EQ(y.element_count(), 2);
  EXPECT_TRUE(y.AsBool()[0]);
  EXPECT_FALSE(y.AsBool()[1]);
}

TEST(RuntimeSession, ViewOfACopyingViewKernelKeepsItsOwnerAlive) {
  struct RestoreReshape {
    core::runtime::NodeKernelFn original =
        core::runtime::KernelDispatchTable().at("ai.onnx:Reshape");
    ~RestoreReshape() {
      core::runtime::RegisterKernelFn("", "Reshape", core::symbolic::Device::kCPU,
                                      std::move(original));
    }
  } restore;
  // A registered Reshape that copies: its output owns a buffer Identity views.
  auto factory =
      core::runtime::MakeCustomKernelFactory([](const NodeProto &node, RuntimeContext &rt) {
        const Tensor &input = rt.Get(node.input(0));
        std::vector<float> values(input.AsFloat(), input.AsFloat() + input.element_count());
        rt.Put(node.output(0), Tensor::FromFloat({input.element_count()}, std::move(values)));
      });
  core::runtime::RegisterKernelFn("", "Reshape", core::symbolic::Device::kCPU, factory);

  const GraphProto graph =
      MakeGraph({"x", "shape"}, {"y"},
                {MakeNode("Abs", {"x"}, {"t"}), MakeNode("Reshape", {"t", "shape"}, {"r"}),
                 MakeNode("Identity", {"r"}, {"v"}), MakeNode("Neg", {"v"}, {"y"})});
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.set_release_intermediates(true);
  rt.Set("x", Tensor::FromFloat({2, 2}, {-1.0f, -2.0f, -3.0f, -4.0f}));
  rt.Set("shape", Tensor::FromInt64({1}, {4}));
  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  for (const auto &action : plan.actions()) {
    if (action.kind() == core::runtime::ExecuteActionKind::kRemoveBuffer && action.name() == "r") {
      EXPECT_EQ(action.node_index(), 3u);
    }
  }
  RuntimeSession session(plan);
  session.Run(rt);

  const Tensor &y = rt.Get("y");
  ASSERT_EQ(y.element_count(), 4);
  for (int i = 0; i < 4; ++i)
    EXPECT_FLOAT_EQ(y.AsFloat()[i], -static_cast<float>(i + 1));
}

TEST(RunNode, ViewReplacingTheOwnerOfItsBufferKeepsItsData) {
  const GraphProto graph =
      MakeGraph({"x"}, {"y"},
                {MakeNode("Abs", {"x"}, {"t"}), MakeNode("Identity", {"t"}, {"a"}),
                 MakeNode("Neg", {"a"}, {"y"})});
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({2}, {-1.0f, -2.0f}));
  RuntimeSession session(rt.GetExecutionPlan(graph));
  session.Run(rt);
  ASSERT_EQ(rt.Get("a").bytes(), rt.Get("t").bytes());
  // ``a`` views ``t``: storing its view under ``t`` would free ``t``'s buffer.
  core::runtime::RunNode(MakeNode("Identity", {"a"}, {"t"}), rt);
  const Tensor &t = rt.Get("t");
  EXPECT_TRUE(OwnsItsBuffer(t));
  EXPECT_FLOAT_EQ(t.AsFloat()[0], 1.0f);
  EXPECT_FLOAT_EQ(t.AsFloat()[1], 2.0f);
}

TEST(RunNode, ViewOperatorWritingItsInputNameKeepsItsData) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}));
  rt.Set("shape", Tensor::FromInt64({1}, {4}));
  core::runtime::RunNode(MakeNode("Reshape", {"x", "shape"}, {"x"}), rt);
  const Tensor &x = rt.Get("x");
  EXPECT_TRUE(OwnsItsBuffer(x));
  ASSERT_EQ(x.shape, (std::vector<int64_t>{4}));
  for (int i = 0; i < 4; ++i)
    EXPECT_FLOAT_EQ(x.AsFloat()[i], static_cast<float>(i + 1));
}

TEST(RuntimeSession, IsReusableAcrossMultipleRuns) {
  // The same session, built once (kernels initialized once), can be run again
  // with fresh inputs without re-resolving the kernels.
  using core::runtime::ExecutionPlan;
  using core::runtime::RuntimeSession;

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
  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  RuntimeSession session(plan);

  rt.Set("x", Tensor::FromFloat({2}, {-1.0f, 2.0f}));
  session.Run(rt);
  EXPECT_FALSE(rt.Has("t"));
  ASSERT_TRUE(rt.Has("y"));
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], -1.0f);
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[1], -2.0f);

  rt.Remove("y");
  rt.Put("x", Tensor::FromFloat({2}, {-3.0f, 4.0f}));
  session.Run(rt);
  EXPECT_FALSE(rt.Has("t"));
  ASSERT_TRUE(rt.Has("y"));
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], -3.0f);
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[1], -4.0f);
}

TEST(RuntimeSession, BorrowsRawAndTypedInitializersAcrossContextClear) {
  ModelProto model;
  OperatorSetIdProto *custom_import = model.add_opset_import();
  custom_import->set_domain("test.initializers");
  custom_import->set_version(1);
  GraphProto *graph = model.add_graph();
  TensorProto *raw = graph->add_initializer();
  raw->set_name("raw");
  raw->set_data_type(TensorProto::DataType::FLOAT);
  raw->add_dims(2);
  const std::vector<float> raw_values{1.0f, 2.0f};
  const auto *raw_bytes = reinterpret_cast<const uint8_t *>(raw_values.data());
  raw->ref_raw_data() =
      std::vector<uint8_t>(raw_bytes, raw_bytes + raw_values.size() * sizeof(float));
  TensorProto *typed = graph->add_initializer();
  typed->set_name("typed");
  typed->set_data_type(TensorProto::DataType::FLOAT);
  typed->add_dims(2);
  typed->add_float_data(3.0f);
  typed->add_float_data(4.0f);
  NodeProto *node = graph->add_node();
  node->set_domain("test.initializers");
  node->set_op_type("Observe");
  node->add_input("raw");
  node->add_input("typed");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  std::vector<const uint8_t *> raw_addresses;
  std::vector<const uint8_t *> typed_addresses;
  rt.RegisterCustomKernel(
      "test.initializers", "Observe",
      [&raw_addresses, &typed_addresses](const NodeProto &, RuntimeContext &ctx) {
        raw_addresses.push_back(ctx.Get("raw").bytes());
        typed_addresses.push_back(ctx.Get("typed").bytes());
        EXPECT_FLOAT_EQ(ctx.Get("raw").AsFloat()[1], 2.0f);
        EXPECT_FLOAT_EQ(ctx.Get("typed").AsFloat()[1], 4.0f);
      });
  RuntimeSession session(model);

  session.Run(rt);
  EXPECT_TRUE(rt.Get("raw").is_borrowed());
  EXPECT_TRUE(rt.Get("typed").is_borrowed());
  rt.Clear();
  session.Run(rt);

  ASSERT_EQ(raw_addresses.size(), 2u);
  ASSERT_EQ(typed_addresses.size(), 2u);
  EXPECT_EQ(raw_addresses[0], raw_addresses[1]);
  EXPECT_EQ(typed_addresses[0], typed_addresses[1]);
  EXPECT_EQ(raw_addresses[0], graph->initializer(0).raw_data().data());
  EXPECT_EQ(typed_addresses[0],
            reinterpret_cast<const uint8_t *>(graph->initializer(1).float_data().values().data()));
}

TEST(RuntimeSession, InputOverridesCachedInitializerForOneRun) {
  ModelProto model;
  OperatorSetIdProto *custom_import = model.add_opset_import();
  custom_import->set_domain("test.initializers");
  custom_import->set_version(1);
  GraphProto *graph = model.add_graph();
  TensorProto *initializer = graph->add_initializer();
  initializer->set_name("value");
  initializer->set_data_type(TensorProto::DataType::FLOAT);
  initializer->add_dims(1);
  initializer->add_float_data(1.0f);
  NodeProto *node = graph->add_node();
  node->set_domain("test.initializers");
  node->set_op_type("ObserveOverride");
  node->add_input("value");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  std::vector<float> observed;
  rt.RegisterCustomKernel("test.initializers", "ObserveOverride",
                          [&observed](const NodeProto &, RuntimeContext &ctx) {
                            observed.push_back(ctx.Get("value").AsFloat()[0]);
                          });
  RuntimeSession session(model);

  rt.Set("value", Tensor::FromFloat({1}, {9.0f}), core::runtime::RuntimeEventKind::kInput);
  session.Run(rt);
  rt.Clear();
  session.Run(rt);

  EXPECT_EQ(observed, (std::vector<float>{9.0f, 1.0f}));
}

TEST(RuntimeSession, ConstructsExactlyOneKernelPerNodeAcrossMultipleRuns) {
  // Registers a synthetic op whose NodeKernelFn factory (kernel construction)
  // and the returned kernel's Run (per-run execution) each bump their own
  // counter, so this test can assert directly: the factory — i.e. kernel
  // construction — runs exactly once per node no matter how many times the
  // session is run, while the invoke path runs once per node per Run() call.
  using core::runtime::NodeKernelFn;
  using core::runtime::RegisterKernelFn;

  int construct_count = 0;
  int invoke_count = 0;

  const std::string domain = "test.onnxlight.counting_kernel";
  RegisterKernelFn(domain, "CountingOp", core::symbolic::Device::kCPU,
                   [&construct_count, &invoke_count](
                       const NodeProto &node, RuntimeContext &,
                       const KernelContext &) -> std::unique_ptr<core::runtime::KernelBase> {
                     ++construct_count;
                     return std::make_unique<TestLambdaKernel>(
                         node, [&invoke_count](const NodeProto &node, RuntimeContext &rt) {
                           ++invoke_count;
                           rt.Set(node.output(0), rt.Get(node.input(0)));
                         });
                   });

  GraphProto graph;
  ValueInfoProto vi_x;
  vi_x.set_name("x");
  ValueInfoProto vi_y;
  vi_y.set_name("y");
  graph.ref_input().push_back(vi_x);
  graph.ref_output().push_back(vi_y);
  graph.ref_node().push_back(MakeNode("CountingOp", {"x"}, {"y"}, domain));

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  RuntimeSession session(plan);

  rt.Set("x", Tensor::FromFloat({2}, {1.0f, 2.0f}));
  session.Run(rt);
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 1);

  rt.Remove("y");
  rt.Put("x", Tensor::FromFloat({2}, {3.0f, 4.0f}));
  session.Run(rt);
  // The kernel is still constructed only once even on this second Run(), but
  // it is invoked again.
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 2);

  rt.Remove("y");
  rt.Put("x", Tensor::FromFloat({2}, {5.0f, 6.0f}));
  session.Run(rt);
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 3);
}

TEST(RuntimeSession, ExplicitPreparationDefersUnknownTuningAndKeepsItsSnapshot) {
  onnx_kernels::RegisterKernelFunctions();
  using core::runtime::KernelTuningKey;
  using core::runtime::KernelTuningParameters;
  const std::string domain = "test.onnxlight.deferred_tuning";
  const KernelTuningKey key{"runtime_session_test",
                            "DeferredTunableOp",
                            "test",
                            static_cast<int32_t>(DataType::FLOAT),
                            core::symbolic::Device::kCPU,
                            1};
  KernelTuningParameters profile{key, {{"algorithm.threshold", int64_t{20}}}};
  core::runtime::RegisterKernelTuningSchema(core::runtime::KernelTuningSchema(profile));
  auto &registry = core::runtime::GetKernelTuningRegistry();
  registry.PublishProfiles(std::span<const KernelTuningParameters>(&profile, 1));
  GraphProto graph;
  graph.add_input()->set_name("source");
  graph.add_output()->set_name("y");
  graph.add_node(MakeNode("Identity", {"source"}, {"x"}));
  graph.add_node(MakeNode("TunableOp", {"x"}, {"y"}, domain));
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  ASSERT_TRUE(
      rt.RegisterKernelFn(domain, "TunableOp", core::symbolic::Device::kCPU,
                          [key](const NodeProto &node, RuntimeContext &, const KernelContext &) {
                            return std::make_unique<TestTunableKernel>(node, key);
                          }));
  rt.Set("x", Tensor::FromInt32({1}, {99}));
  RuntimeSession session(rt.GetExecutionPlan(graph));
  session.Prepare(rt);
  const auto prepared_generation = session.tuning_generation();
  const auto before_run = registry.AccessCounts();
  EXPECT_EQ(session.tuning_resolution_statistics().resolved_profiles, 0u);
  profile.values["algorithm.threshold"] = int64_t{30};
  registry.PublishProfiles(std::span<const KernelTuningParameters>(&profile, 1));
  rt.Set("source", Tensor::FromFloat({1}, {1}));
  session.Run(rt);
  EXPECT_EQ(rt.Get("y").AsInt64()[0], 20);
  EXPECT_EQ(session.tuning_generation(), prepared_generation);
  EXPECT_EQ(session.tuning_resolution_statistics().resolved_profiles, 1u);
  const auto after_run = registry.AccessCounts();
  EXPECT_EQ(after_run.snapshots, before_run.snapshots);
  EXPECT_EQ(after_run.resolutions - before_run.resolutions, 1u);
  rt.Remove("y");
  session.Run(rt);
  EXPECT_EQ(registry.AccessCounts(), after_run);
  EXPECT_EQ(rt.Get("y").AsInt64()[0], 20);
  registry.PublishProfiles({}, std::span<const KernelTuningKey>(&key, 1));
}

TEST(RuntimeSession, KeepsResolvedKernelTuningImmutable) {
  using core::runtime::KernelTuningKey;
  using core::runtime::KernelTuningParameters;
  using core::runtime::KernelTuningSchema;
  using core::runtime::RegisterKernelFn;

  const std::string domain = "test.onnxlight.tunable_kernel";
  const KernelTuningKey key{
      "runtime_session_test", "TunableOp", "test", 0, core::symbolic::Device::kCPU, 1};
  KernelTuningParameters defaults{
      KernelTuningKey{key.library, key.kernel, key.implementation,
                      static_cast<int32_t>(TensorProto::DataType::FLOAT), key.device,
                      key.tuning_abi},
      {{"algorithm.threshold", int64_t{10}}}};
  core::runtime::RegisterKernelTuningSchema(KernelTuningSchema(defaults));
  RegisterKernelFn(domain, "TunableOp", core::symbolic::Device::kCPU,
                   [key](const NodeProto &node, RuntimeContext &,
                         const KernelContext &) -> std::unique_ptr<core::runtime::KernelBase> {
                     return std::make_unique<TestTunableKernel>(node, key);
                   });

  KernelTuningParameters first = defaults;
  first.values["algorithm.threshold"] = int64_t{20};
  core::runtime::GetKernelTuningRegistry().PublishProfiles(
      std::span<const KernelTuningParameters>(&first, 1));

  GraphProto graph;
  ValueInfoProto vi_x;
  vi_x.set_name("x");
  ValueInfoProto vi_y;
  vi_y.set_name("y");
  graph.ref_input().push_back(vi_x);
  graph.ref_output().push_back(vi_y);
  graph.ref_node().push_back(MakeNode("TunableOp", {"x"}, {"y"}, domain));

  RuntimeContext first_rt(KernelContext(DefaultOpset(18)));
  first_rt.Set("x", Tensor::FromFloat({1}, {1.0f}));
  RuntimeSession first_session(first_rt.GetExecutionPlan(graph));
  core::runtime::KernelTuningRegistry &registry = core::runtime::GetKernelTuningRegistry();
  const core::runtime::KernelTuningRegistryAccessCounts before_first_run = registry.AccessCounts();
  first_session.Run(first_rt);
  const core::runtime::KernelTuningRegistryAccessCounts after_first_run = registry.AccessCounts();
  const uint64_t first_generation = first_session.tuning_generation();
  EXPECT_GT(first_generation, 0);
  EXPECT_EQ(first_rt.Get("y").AsInt64()[0], 20);
  EXPECT_EQ(after_first_run.snapshots - before_first_run.snapshots, 1u);
  EXPECT_EQ(after_first_run.lookups - before_first_run.lookups, 1u);
  EXPECT_EQ(after_first_run.resolutions - before_first_run.resolutions, 1u);
  const core::runtime::KernelTuningResolutionStatistics statistics =
      first_session.tuning_resolution_statistics();
  EXPECT_EQ(statistics.tunable_kernels, 1u);
  EXPECT_EQ(statistics.resolved_profiles, 1u);
  EXPECT_EQ(statistics.TotalDurationNs(),
            statistics.snapshot_duration_ns + statistics.resolution_duration_ns);

  KernelTuningParameters second = defaults;
  second.values["algorithm.threshold"] = int64_t{30};
  core::runtime::GetKernelTuningRegistry().PublishProfiles(
      std::span<const KernelTuningParameters>(&second, 1));

  first_rt.Remove("y");
  const core::runtime::KernelTuningRegistryAccessCounts before_hot_run = registry.AccessCounts();
  first_session.Run(first_rt);
  const core::runtime::KernelTuningRegistryAccessCounts after_hot_run = registry.AccessCounts();
  EXPECT_EQ(first_session.tuning_generation(), first_generation);
  EXPECT_EQ(first_rt.Get("y").AsInt64()[0], 20);
  EXPECT_EQ(after_hot_run, before_hot_run);
  EXPECT_EQ(first_session.tuning_resolution_statistics(), statistics);

  RuntimeContext second_rt(KernelContext(DefaultOpset(18)));
  second_rt.Set("x", Tensor::FromFloat({1}, {1.0f}));
  RuntimeSession second_session(second_rt.GetExecutionPlan(graph));
  second_session.Run(second_rt);
  EXPECT_GT(second_session.tuning_generation(), first_generation);
  EXPECT_EQ(second_rt.Get("y").AsInt64()[0], 30);
}

TEST(RuntimeSession, ConstructsIfBranchKernelOnceAcrossMultipleRuns) {
  // Same guarantee as ConstructsExactlyOneKernelPerNodeAcrossMultipleRuns but
  // for a node nested inside an ``If`` branch: the branch's kernel must be
  // constructed once and reused across repeated Run() calls of the *outer*
  // session, not re-resolved every time the ``If`` node executes.
  using core::runtime::NodeKernelFn;
  using core::runtime::RegisterKernelFn;

  static int construct_count = 0;
  static int invoke_count = 0;
  construct_count = 0;
  invoke_count = 0;

  const std::string domain = "test.onnxlight.counting_kernel_if";
  RegisterKernelFn(domain, "CountingOp", core::symbolic::Device::kCPU,
                   [](const NodeProto &node, RuntimeContext &,
                      const KernelContext &) -> std::unique_ptr<core::runtime::KernelBase> {
                     ++construct_count;
                     return std::make_unique<TestLambdaKernel>(
                         node, [](const NodeProto &node, RuntimeContext &rt) {
                           ++invoke_count;
                           rt.Set(node.output(0), rt.Get(node.input(0)));
                         });
                   });

  GraphProto then_branch;
  ValueInfoProto then_y;
  then_y.set_name("y");
  then_branch.ref_output().push_back(then_y);
  then_branch.ref_node().push_back(MakeNode("CountingOp", {"x"}, {"y"}, domain));

  GraphProto else_branch;
  ValueInfoProto else_y;
  else_y.set_name("y");
  else_branch.ref_output().push_back(else_y);
  else_branch.ref_node().push_back(MakeNode("Identity", {"x"}, {"y"}));

  NodeProto if_node = MakeNode("If", {"cond"}, {"y"});
  AttributeProto *then_attr = if_node.add_attribute();
  then_attr->set_name("then_branch");
  then_attr->set_type(AttributeProto::AttributeType::GRAPH);
  *then_attr->add_g() = then_branch;
  AttributeProto *else_attr = if_node.add_attribute();
  else_attr->set_name("else_branch");
  else_attr->set_type(AttributeProto::AttributeType::GRAPH);
  *else_attr->add_g() = else_branch;

  GraphProto graph;
  ValueInfoProto vi_cond;
  vi_cond.set_name("cond");
  ValueInfoProto vi_y;
  vi_y.set_name("y");
  graph.ref_input().push_back(vi_cond);
  graph.ref_output().push_back(vi_y);
  graph.ref_node().push_back(if_node);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({2}, {1.0f, 2.0f}));
  rt.Set("cond", Tensor::FromBool({}, {true}));

  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  RuntimeSession session(plan);

  session.Run(rt);
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 1);

  rt.Remove("y");
  session.Run(rt);
  // The If branch's kernel must still be constructed only once even though
  // the outer session (and hence the If node) has run a second time.
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 2);
}

TEST(RuntimeSession, ConstructsLoopBodyKernelOnceAcrossMultipleRuns) {
  // Same guarantee as ConstructsIfBranchKernelOnceAcrossMultipleRuns but for a
  // node nested inside a ``Loop`` body: the body's kernel must be constructed
  // once and reused both across iterations of a single Loop execution and
  // across repeated Run() calls of the *outer* session.
  using core::runtime::NodeKernelFn;
  using core::runtime::RegisterKernelFn;

  static int construct_count = 0;
  static int invoke_count = 0;
  construct_count = 0;
  invoke_count = 0;

  const std::string domain = "test.onnxlight.counting_kernel_loop";
  RegisterKernelFn(domain, "CountingOp", core::symbolic::Device::kCPU,
                   [](const NodeProto &node, RuntimeContext &,
                      const KernelContext &) -> std::unique_ptr<core::runtime::KernelBase> {
                     ++construct_count;
                     return std::make_unique<TestLambdaKernel>(
                         node, [](const NodeProto &node, RuntimeContext &rt) {
                           ++invoke_count;
                           rt.Set(node.output(0), rt.Get(node.input(0)));
                         });
                   });

  GraphProto body;
  body.set_name("loop_body");
  body.add_input()->set_name("iter");
  body.add_input()->set_name("cond_in");
  body.add_input()->set_name("s_in");
  body.ref_node().push_back(MakeNode("CountingOp", {"s_in"}, {"s_out"}, domain));
  body.add_output()->set_name("cond_in");
  body.add_output()->set_name("s_out");

  NodeProto loop_node = MakeNode("Loop", {"M", "cond", "s_init"}, {"s_final"});
  AttributeProto *body_attr = loop_node.add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  *body_attr->add_g() = body;

  GraphProto graph;
  ValueInfoProto vi_m, vi_cond, vi_s_init, vi_s_final;
  vi_m.set_name("M");
  vi_cond.set_name("cond");
  vi_s_init.set_name("s_init");
  vi_s_final.set_name("s_final");
  graph.ref_input().push_back(vi_m);
  graph.ref_input().push_back(vi_cond);
  graph.ref_input().push_back(vi_s_init);
  graph.ref_output().push_back(vi_s_final);
  graph.ref_node().push_back(loop_node);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("M", Tensor::FromInt64({}, {3}));
  rt.Set("cond", Tensor::FromBool({}, {true}));
  rt.Set("s_init", Tensor::FromFloat({}, {0.0f}));

  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  RuntimeSession session(plan);

  session.Run(rt);
  // Constructed once for the whole first Run() (all 3 iterations reuse it),
  // but invoked once per iteration.
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 3);

  rt.Remove("s_final");
  rt.Put("s_init", Tensor::FromFloat({}, {0.0f}));
  session.Run(rt);
  // Still constructed only once even though the outer session (and hence the
  // Loop node) has run a second time.
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 6);
}

TEST(RuntimeSession, ConstructsScanBodyKernelOnceAcrossMultipleRuns) {
  // Same guarantee as ConstructsLoopBodyKernelOnceAcrossMultipleRuns but for a
  // node nested inside a ``Scan`` body.
  using core::runtime::NodeKernelFn;
  using core::runtime::RegisterKernelFn;

  static int construct_count = 0;
  static int invoke_count = 0;
  construct_count = 0;
  invoke_count = 0;

  const std::string domain = "test.onnxlight.counting_kernel_scan";
  RegisterKernelFn(domain, "CountingOp", core::symbolic::Device::kCPU,
                   [](const NodeProto &node, RuntimeContext &,
                      const KernelContext &) -> std::unique_ptr<core::runtime::KernelBase> {
                     ++construct_count;
                     return std::make_unique<TestLambdaKernel>(
                         node, [](const NodeProto &node, RuntimeContext &rt) {
                           ++invoke_count;
                           rt.Set(node.output(0), rt.Get(node.input(0)));
                         });
                   });

  GraphProto body;
  body.set_name("scan_body");
  body.add_input()->set_name("s_in");
  body.add_input()->set_name("x_in");
  body.ref_node().push_back(MakeNode("CountingOp", {"s_in"}, {"s_out"}, domain));
  body.add_output()->set_name("s_out");

  NodeProto scan_node = MakeNode("Scan", {"s_init", "x"}, {"s_final"});
  AttributeProto *body_attr = scan_node.add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  *body_attr->add_g() = body;
  AttributeProto *num_scan_inputs_attr = scan_node.add_attribute();
  num_scan_inputs_attr->set_name("num_scan_inputs");
  num_scan_inputs_attr->set_type(AttributeProto::AttributeType::INT);
  num_scan_inputs_attr->set_i(1);

  GraphProto graph;
  ValueInfoProto vi_s_init, vi_x, vi_s_final;
  vi_s_init.set_name("s_init");
  vi_x.set_name("x");
  vi_s_final.set_name("s_final");
  graph.ref_input().push_back(vi_s_init);
  graph.ref_input().push_back(vi_x);
  graph.ref_output().push_back(vi_s_final);
  graph.ref_node().push_back(scan_node);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("s_init", Tensor::FromFloat({}, {0.0f}));
  rt.Set("x", Tensor::FromFloat({3}, {1.0f, 2.0f, 3.0f}));

  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  RuntimeSession session(plan);

  session.Run(rt);
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 3);

  rt.Remove("s_final");
  rt.Put("s_init", Tensor::FromFloat({}, {0.0f}));
  session.Run(rt);
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 6);
}

TEST(RuntimeSession, ConstructsSequenceMapBodyKernelOnceAcrossMultipleRuns) {
  // Same guarantee as ConstructsLoopBodyKernelOnceAcrossMultipleRuns but for a
  // node nested inside a ``SequenceMap`` body.
  using core::runtime::NodeKernelFn;
  using core::runtime::RegisterKernelFn;

  static int construct_count = 0;
  static int invoke_count = 0;
  construct_count = 0;
  invoke_count = 0;

  const std::string domain = "test.onnxlight.counting_kernel_seqmap";
  RegisterKernelFn(domain, "CountingOp", core::symbolic::Device::kCPU,
                   [](const NodeProto &node, RuntimeContext &,
                      const KernelContext &) -> std::unique_ptr<core::runtime::KernelBase> {
                     ++construct_count;
                     return std::make_unique<TestLambdaKernel>(
                         node, [](const NodeProto &node, RuntimeContext &rt) {
                           ++invoke_count;
                           rt.Set(node.output(0), rt.Get(node.input(0)));
                         });
                   });

  GraphProto body;
  body.set_name("seq_map_body");
  body.add_input()->set_name("x_in");
  body.ref_node().push_back(MakeNode("CountingOp", {"x_in"}, {"y_out"}, domain));
  body.add_output()->set_name("y_out");

  NodeProto seq_map_node = MakeNode("SequenceMap", {"xs"}, {"ys"});
  AttributeProto *body_attr = seq_map_node.add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::AttributeType::GRAPH);
  *body_attr->add_g() = body;

  GraphProto graph;
  ValueInfoProto vi_xs, vi_ys;
  vi_xs.set_name("xs");
  vi_ys.set_name("ys");
  graph.ref_input().push_back(vi_xs);
  graph.ref_output().push_back(vi_ys);
  graph.ref_node().push_back(seq_map_node);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.PutSequence("xs", Sequence(static_cast<int32_t>(DataType::FLOAT),
                                {Tensor::FromFloat({}, {1.0f}), Tensor::FromFloat({}, {2.0f}),
                                 Tensor::FromFloat({}, {3.0f})}));

  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  RuntimeSession session(plan);

  session.Run(rt);
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 3);

  rt.Remove("ys");
  session.Run(rt);
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 6);
}

TEST(SubgraphSession, OwnsOutputsThatAliasTemporaryBindings) {
  for (bool use_allocator : {false, true}) {
    for (bool duplicate_output : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "use_allocator=" << use_allocator
                                        << ", duplicate_output=" << duplicate_output);
      CountingAllocator alloc(/*capacity=*/4);
      RuntimeContext rt(KernelContext(DefaultOpset(18)));
      rt.Set("cond", Tensor::FromBool({}, {0}));

      GraphProto graph;
      graph.set_name("passthrough");
      graph.add_input()->set_name("cond");
      graph.add_output()->set_name("cond");
      if (duplicate_output)
        graph.add_output()->set_name("cond");
      core::runtime::SubgraphSession session(graph);

      Tensors inputs;
      inputs.push_back(Tensor::FromBool({}, {1}, use_allocator ? &alloc : nullptr));
      Tensors outputs = session.Run(std::move(inputs), rt, "body");
      ASSERT_EQ(outputs.size(), duplicate_output ? 2u : 1u);
      for (const Tensor &output : outputs) {
        // Checks ownership before reading: the old borrowed output already dangles here.
        ASSERT_FALSE(output.is_borrowed());
        EXPECT_EQ(output.data_type, DataType::BOOL);
        EXPECT_TRUE(output.shape.empty());
        ASSERT_EQ(output.size_bytes(), 1u);
        EXPECT_EQ(output.AsBool()[0], 1);
      }
      EXPECT_EQ(alloc.allocated_count(), 0u);
      ASSERT_TRUE(rt.Has("cond"));
      EXPECT_EQ(rt.Get("cond").AsBool()[0], 0);
    }
  }
}

TEST(SubgraphSession, ReusesInheritedKernelInitializationAcrossMultipleRuns) {
  using core::runtime::RegisterKernelFn;

  static int construct_count = 0;
  static int invoke_count = 0;
  construct_count = 0;
  invoke_count = 0;

  const std::string domain = "test.onnxlight.counting_kernel_subgraph";
  RegisterKernelFn(domain, "CountingOp", core::symbolic::Device::kCPU,
                   [](const NodeProto &node, RuntimeContext &,
                      const KernelContext &) -> std::unique_ptr<core::runtime::KernelBase> {
                     ++construct_count;
                     return std::make_unique<TestLambdaKernel>(
                         node, [](const NodeProto &node, RuntimeContext &rt) {
                           ++invoke_count;
                           rt.Set(node.output(0), rt.Get(node.input(0)));
                         });
                   });

  GraphProto graph;
  graph.set_name("subgraph");
  graph.add_input()->set_name("x");
  graph.ref_node().push_back(MakeNode("CountingOp", {"x"}, {"y"}, domain));
  graph.add_output()->set_name("y");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  core::runtime::SubgraphSession session(graph);

  core::runtime::Tensors outputs =
      session.Run(Tensors{Tensor::FromFloat({2}, {1.0f, 2.0f})}, rt, "body");
  ASSERT_EQ(outputs.size(), 1U);
  EXPECT_EQ(session.required_inputs(), (std::vector<std::string>{"x"}));
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 1);

  outputs = session.Run(Tensors{Tensor::FromFloat({2}, {3.0f, 4.0f})}, rt, "body");
  ASSERT_EQ(outputs.size(), 1U);
  EXPECT_EQ(construct_count, 1);
  EXPECT_EQ(invoke_count, 2);
}

TEST(SubgraphSession, BindsInputsByFormalPosition) {
  GraphProto graph;
  graph.set_name("swap");
  graph.add_input()->set_name("a");
  graph.add_input()->set_name("b");
  graph.add_output()->set_name("b");
  graph.add_output()->set_name("a");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("a", Tensor::FromFloat({1}, {-1.0f}));
  core::runtime::SubgraphSession session(graph);

  const Tensors outputs = session.Run(
      Tensors{Tensor::FromFloat({1}, {1.0f}), Tensor::FromFloat({1}, {2.0f})}, rt, "body");
  ASSERT_EQ(outputs.size(), 2U);
  EXPECT_EQ(outputs[0].As<float>()[0], 2.0f);
  EXPECT_EQ(outputs[1].As<float>()[0], 1.0f);
  EXPECT_EQ(rt.Get("a").As<float>()[0], -1.0f);

  EXPECT_THROW(session.Run(Tensors{Tensor::FromFloat({1}, {1.0f}), Tensor::FromFloat({1}, {2.0f}),
                                   Tensor::FromFloat({1}, {3.0f})},
                           rt, "body"),
               std::invalid_argument);
}

TEST(RuntimeSession, RejectsUnsupportedOpDuringKernelInitialization) {
  // Kernel resolution happens on the first Run (kernel initialization), so an
  // unsupported operator is rejected the first time the session is run.
  using core::runtime::ExecutionPlan;
  using core::runtime::RuntimeSession;

  GraphProto graph;
  ValueInfoProto vi_x;
  vi_x.set_name("x");
  ValueInfoProto vi_y;
  vi_y.set_name("y");
  graph.ref_input().push_back(vi_x);
  graph.ref_output().push_back(vi_y);
  graph.ref_node().push_back(MakeNode("ThisOpDoesNotExist", {"x"}, {"y"}));

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.set_release_intermediates(true);
  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  RuntimeSession session(plan);
  EXPECT_THROW(session.Run(rt), std::invalid_argument);
}

TEST(RuntimeSession, RecordsRequiredInputsAndRejectsMissingOne) {
  // Kernel initialization records the external inputs the scheduled nodes read
  // (required_inputs), and Run verifies the RuntimeContext supplies every one
  // of them before executing any kernel.
  using core::runtime::ExecutionPlan;
  using core::runtime::RuntimeSession;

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

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.set_release_intermediates(true);
  // Only "x" is provided; the plan also requires "z", so Run must reject it
  // before running the kernels.
  rt.Set("x", Tensor::FromFloat({2}, {-1.0f, 2.0f}));

  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  RuntimeSession session(plan);
  EXPECT_THROW(session.Run(rt), std::invalid_argument);

  // After the first (failed) Run the required inputs are known: "x" and "z"
  // (the intermediate "t" is produced by a node and is not required).
  const std::vector<std::string> &required = session.required_inputs();
  ASSERT_EQ(required.size(), 2u);
  EXPECT_EQ(required[0], "x");
  EXPECT_EQ(required[1], "z");

  // Supplying the missing input lets the session run to completion.
  rt.Set("z", Tensor::FromFloat({2}, {10.0f, 20.0f}));
  session.Run(rt);
  ASSERT_TRUE(rt.Has("y"));
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], 1.0f + 10.0f);
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[1], 2.0f + 20.0f);
}

// ---------------------------------------------------------------------------
// RuntimeSession concrete-vs-symbolic shape validation (constructor option)
// ---------------------------------------------------------------------------

namespace {

// Adds a FLOAT tensor-typed value_info named ``name`` to ``vi`` with one
// ``Dimension`` per entry in ``dims``: a symbolic dimension when the string is
// non-empty, a concrete ``dim_value`` when the string is empty and the integer
// is ``>= 0``, and an unset (unknown) dimension when the integer is negative.
void AddFloatTensorValueInfo(ValueInfoProto *vi, const std::string &name,
                             const std::vector<std::pair<int64_t, std::string>> &dims) {
  vi->set_name(name);
  TypeProto::Tensor *tt = vi->ref_type().add_tensor_type();
  tt->set_elem_type(static_cast<int>(TensorProto::DataType::FLOAT));
  TensorShapeProto *shape = tt->add_shape();
  for (const auto &d : dims) {
    TensorShapeProto::Dimension *dim = shape->add_dim();
    if (!d.second.empty()) {
      dim->set_dim_param(d.second);
    } else if (d.first >= 0) {
      dim->set_dim_value(d.first);
    }
  }
}

// Builds a single-node ``Add`` model whose inputs (``x``, ``y``) and output
// (``z``) carry the supplied declared shapes.
ModelProto MakeAddModelWithShapes(const std::vector<std::pair<int64_t, std::string>> &x_shape,
                                  const std::vector<std::pair<int64_t, std::string>> &y_shape,
                                  const std::vector<std::pair<int64_t, std::string>> &z_shape) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  GraphProto *g = model.add_graph();
  g->set_name("check_shapes");
  NodeProto *node = g->add_node();
  node->set_op_type("Add");
  node->add_input("x");
  node->add_input("y");
  node->add_output("z");
  AddFloatTensorValueInfo(g->add_input(), "x", x_shape);
  AddFloatTensorValueInfo(g->add_input(), "y", y_shape);
  AddFloatTensorValueInfo(g->add_output(), "z", z_shape);
  return model;
}

} // namespace

TEST(RuntimeSessionOpsets, ModelImportsDetermineKernelConstructionByDomain) {
  const std::string domain = "test.onnxlight.opset";
  std::vector<core::runtime::OpsetId> constructed;
  auto observe = [&constructed](const NodeProto &node, RuntimeContext &,
                                const KernelContext &kernel_context) {
    constructed.push_back(kernel_context.opset);
    return std::make_unique<TestLambdaKernel>(node, [](const NodeProto &node, RuntimeContext &rt) {
      rt.Set(node.output(0), rt.Get(node.input(0)));
    });
  };
  core::runtime::RegisterKernelFn("ai.onnx", "ObserveDefault", core::symbolic::Device::kCPU,
                                  observe);
  core::runtime::RegisterKernelFn(domain, "Observe", core::symbolic::Device::kCPU, observe);
  ModelProto model = MakeAddModelWithShapes({{1, ""}}, {{1, ""}}, {{1, ""}});
  model.ref_opset_import()[0].set_version(23);
  NodeProto *default_node = model.ref_graph().add_node();
  default_node->set_op_type("ObserveDefault");
  default_node->add_input("z");
  default_node->add_output("observed");
  NodeProto *custom = model.ref_graph().add_node();
  custom->set_domain(domain);
  custom->set_op_type("Observe");
  custom->add_input("observed");
  custom->add_output("result");
  model.add_opset_import()->set_domain(domain);
  model.ref_opset_import()[1].set_version(2);

  RuntimeContext rt;
  rt.Set("x", Tensor::FromFloat({1}, {1}));
  rt.Set("y", Tensor::FromFloat({1}, {2}));
  RuntimeSession session(model);
  session.Run(rt);
  ASSERT_EQ(constructed.size(), 2);
  EXPECT_EQ(constructed[0].domain, "ai.onnx");
  EXPECT_EQ(constructed[0].version, 23);
  EXPECT_EQ(constructed[1].domain, domain);
  EXPECT_EQ(constructed[1].version, 2);
  EXPECT_EQ(rt.Get("result").AsFloat()[0], 3);
  EXPECT_EQ(rt.kernel_ctx().opset.version, 0);

  for (const std::string import_domain : {"", "ai.onnx", "onnx.ai"}) {
    SCOPED_TRACE(import_domain);
    model.ref_opset_import()[0].set_domain(import_domain);
    RuntimeSession explicit_session(model);
    for (const std::string &context_domain :
         std::vector<std::string>{"", "ai.onnx", "onnx.ai", domain}) {
      SCOPED_TRACE(context_domain);
      const bool custom_domain = context_domain == domain;
      RuntimeContext mismatch(KernelContext(core::runtime::OpsetId(context_domain, 18)));
      mismatch.Set("x", Tensor::FromFloat({1}, {1}));
      mismatch.Set("y", Tensor::FromFloat({1}, {2}));
      EXPECT_THROW(explicit_session.Run(mismatch), std::invalid_argument);

      RuntimeContext matching(
          KernelContext(core::runtime::OpsetId(context_domain, custom_domain ? 2 : 23)));
      matching.Set("x", Tensor::FromFloat({1}, {1}));
      matching.Set("y", Tensor::FromFloat({1}, {2}));
      EXPECT_NO_THROW(explicit_session.Run(matching));
      EXPECT_EQ(matching.Get("result").AsFloat()[0], 3);
    }
  }
  ModelProto missing_model;
  missing_model.CopyFrom(model);
  missing_model.ref_opset_import().resize(1);
  RuntimeSession missing(missing_model);
  EXPECT_THROW(missing.Run(rt), std::invalid_argument);
}

TEST(RuntimeSessionOpsets, RejectsDuplicateAndInvalidImports) {
  for (const std::string domain : {"ai.onnx", "onnx.ai"}) {
    ModelProto model = MakeAddModelWithShapes({{1, ""}}, {{1, ""}}, {{1, ""}});
    OperatorSetIdProto *alias = model.add_opset_import();
    alias->set_domain(domain);
    alias->set_version(19);
    EXPECT_THROW(RuntimeSession session(model), std::invalid_argument);
    model.ref_opset_import().resize(1);
    model.ref_opset_import()[0].set_domain(domain);
    model.ref_opset_import()[0].set_version(0);
    EXPECT_THROW(RuntimeSession session(model), std::invalid_argument);
    model.ref_opset_import()[0].set_version(1000);
    EXPECT_THROW(RuntimeSession session(model), std::invalid_argument);
    model.ref_opset_import().clear();
    RuntimeContext rt;
    RuntimeSession missing(model);
    EXPECT_THROW(missing.Run(rt), std::invalid_argument);
  }
}

TEST(RuntimeSessionOpsets, LegacyPlanUsesExplicitContextVersion) {
  ModelProto model = MakeAddModelWithShapes({{1, ""}}, {{1, ""}}, {{1, ""}});
  ExecutionPlan plan(model.graph());
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({1}, {1}));
  rt.Set("y", Tensor::FromFloat({1}, {2}));
  RuntimeSession session(plan);
  session.Run(rt);
  EXPECT_EQ(rt.Get("z").AsFloat()[0], 3);
  EXPECT_EQ(rt.kernel_ctx().opset.version, 18);
}

TEST(RuntimeSessionOpsets, FunctionBodyUsesItsOwnImports) {
  int64_t observed_version = 0;
  core::runtime::RegisterKernelFn("ai.onnx", "ObserveInFunction", core::symbolic::Device::kCPU,
                                  [&observed_version](const NodeProto &node, RuntimeContext &,
                                                      const KernelContext &kernel_context) {
                                    observed_version = kernel_context.opset.version;
                                    return std::make_unique<TestLambdaKernel>(
                                        node, [](const NodeProto &node, RuntimeContext &rt) {
                                          rt.Set(node.output(0), rt.Get(node.input(0)));
                                        });
                                  });
  ModelProto model;
  model.add_opset_import()->set_version(23);
  OperatorSetIdProto *local = model.add_opset_import();
  local->set_domain("test.function.opset");
  local->set_version(1);
  FunctionProto *function = model.add_functions();
  function->set_domain("test.function.opset");
  function->set_name("Call");
  function->add_input("a");
  function->add_output("b");
  function->add_opset_import()->set_version(18);
  NodeProto *body = function->add_node();
  body->set_op_type("ObserveInFunction");
  body->add_input("a");
  body->add_output("b");
  GraphProto *graph = model.add_graph();
  NodeProto *call = graph->add_node();
  call->set_domain("test.function.opset");
  call->set_op_type("Call");
  call->add_input("x");
  call->add_output("y");
  graph->add_output()->set_name("y");
  RuntimeContext rt;
  rt.Set("x", Tensor::FromFloat({1}, {5}));
  RegisterModelFunctions(model, rt);
  RuntimeSession session(model);
  session.Run(rt);
  EXPECT_EQ(observed_version, 18);
  EXPECT_EQ(rt.Get("y").AsFloat()[0], 5);
}

TEST(RuntimeSessionOpsets, ControlFlowBodyInheritsModelImports) {
  int64_t observed_version = 0;
  const std::string domain = "test.subgraph.opset";
  core::runtime::RegisterKernelFn(domain, "ObserveInBranch", core::symbolic::Device::kCPU,
                                  [&observed_version](const NodeProto &node, RuntimeContext &,
                                                      const KernelContext &kernel_context) {
                                    observed_version = kernel_context.opset.version;
                                    return std::make_unique<TestLambdaKernel>(
                                        node, [](const NodeProto &node, RuntimeContext &rt) {
                                          rt.Set(node.output(0), rt.Get(node.input(0)));
                                        });
                                  });
  ModelProto model;
  model.add_opset_import()->set_version(23);
  OperatorSetIdProto *custom = model.add_opset_import();
  custom->set_domain(domain);
  custom->set_version(4);
  GraphProto *graph = model.add_graph();
  NodeProto *branch = graph->add_node();
  branch->set_op_type("If");
  branch->add_input("cond");
  branch->add_output("y");
  for (const char *name : {"then_branch", "else_branch"}) {
    AttributeProto *attr = branch->add_attribute();
    attr->set_name(name);
    attr->set_type(AttributeProto::AttributeType::GRAPH);
    GraphProto *body = attr->add_g();
    NodeProto *probe = body->add_node();
    probe->set_domain(domain);
    probe->set_op_type("ObserveInBranch");
    probe->add_input("x");
    probe->add_output("out");
    body->add_output()->set_name("out");
  }
  graph->add_output()->set_name("y");
  RuntimeContext rt;
  rt.Set("cond", Tensor::FromBool({}, {1}));
  rt.Set("x", Tensor::FromFloat({1}, {5}));
  RuntimeSession session(model);
  session.Run(rt);
  EXPECT_EQ(observed_version, 4);
  EXPECT_EQ(rt.Get("y").AsFloat()[0], 5);
}

TEST(RuntimeSessionCheckShapes, DefaultsToDisabled) {
  ModelProto model = MakeAddModelWithShapes({{2, ""}}, {{2, ""}}, {{2, ""}});
  RuntimeSession session(model);
  EXPECT_FALSE(session.check_shapes());
  RuntimeSession enabled(model, RuntimeSessionOptions{
                                    .parameters = RuntimeParameters(),
                                    .verbose = 0,
                                    .check_shapes = true,
                                });
  EXPECT_TRUE(enabled.check_shapes());
}

TEST(RuntimeSessionCheckShapes, PassesWhenConcreteMatchesSymbolic) {
  // x: [N, 3], y: [N, 3], z: [N, 3]; running with N == 2 keeps the symbolic
  // dimension consistent across inputs and output.
  ModelProto model =
      MakeAddModelWithShapes({{-1, "N"}, {3, ""}}, {{-1, "N"}, {3, ""}}, {{-1, "N"}, {3, ""}});
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({2, 3}, {1, 2, 3, 4, 5, 6}));
  rt.Set("y", Tensor::FromFloat({2, 3}, {6, 5, 4, 3, 2, 1}));
  RuntimeSession session(model, RuntimeSessionOptions{
                                    .parameters = RuntimeParameters(),
                                    .verbose = 0,
                                    .check_shapes = true,
                                });
  EXPECT_NO_THROW(session.Run(rt));
  ASSERT_TRUE(rt.Has("z"));
  EXPECT_EQ(rt.Get("z").shape, std::vector<int64_t>({2, 3}));
}

TEST(RuntimeSessionCheckShapes, RejectsConcreteDimMismatchOnOutput) {
  // z is declared FLOAT[N, 4] but the produced tensor is [2, 3]; the concrete
  // dimension 4 mismatch must be reported.
  ModelProto model =
      MakeAddModelWithShapes({{-1, "N"}, {3, ""}}, {{-1, "N"}, {3, ""}}, {{-1, "N"}, {4, ""}});
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({2, 3}, {1, 2, 3, 4, 5, 6}));
  rt.Set("y", Tensor::FromFloat({2, 3}, {6, 5, 4, 3, 2, 1}));
  RuntimeSession session(model, RuntimeSessionOptions{
                                    .parameters = RuntimeParameters(),
                                    .verbose = 0,
                                    .check_shapes = true,
                                });
  EXPECT_THROW(session.Run(rt), std::invalid_argument);
}

TEST(RuntimeSessionCheckShapes, RejectsInconsistentSymbolicBinding) {
  // Both inputs share the symbolic dimension ``N`` but are seeded with
  // different concrete values ([2] vs [3]); the inconsistency is caught during
  // the up-front input validation, before the Add kernel runs.
  ModelProto model = MakeAddModelWithShapes({{-1, "N"}}, {{-1, "N"}}, {{-1, "N"}});
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({2}, {1, 2}));
  rt.Set("y", Tensor::FromFloat({3}, {1, 2, 3}));
  RuntimeSession session(model, RuntimeSessionOptions{
                                    .parameters = RuntimeParameters(),
                                    .verbose = 0,
                                    .check_shapes = true,
                                });
  EXPECT_THROW(session.Run(rt), std::invalid_argument);
}

TEST(RuntimeSessionCheckShapes, DisabledFlagSkipsValidation) {
  // z declared FLOAT[N, 4] but produced as [2, 3]; with checking disabled the
  // mismatch is ignored and Run succeeds.
  ModelProto model =
      MakeAddModelWithShapes({{-1, "N"}, {3, ""}}, {{-1, "N"}, {3, ""}}, {{-1, "N"}, {4, ""}});
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({2, 3}, {1, 2, 3, 4, 5, 6}));
  rt.Set("y", Tensor::FromFloat({2, 3}, {6, 5, 4, 3, 2, 1}));
  RuntimeSession session(model);
  ASSERT_FALSE(session.check_shapes());
  EXPECT_NO_THROW(session.Run(rt));
}

TEST(RuntimeSessionCheckShapes, RejectsRankMismatch) {
  // z declared rank 1 (FLOAT[N]) but produced rank 2 ([2, 3]).
  ModelProto model =
      MakeAddModelWithShapes({{-1, "N"}, {3, ""}}, {{-1, "N"}, {3, ""}}, {{-1, "N"}});
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({2, 3}, {1, 2, 3, 4, 5, 6}));
  rt.Set("y", Tensor::FromFloat({2, 3}, {6, 5, 4, 3, 2, 1}));
  RuntimeSession session(model, RuntimeSessionOptions{
                                    .parameters = RuntimeParameters(),
                                    .verbose = 0,
                                    .check_shapes = true,
                                });
  EXPECT_THROW(session.Run(rt), std::invalid_argument);
}

TEST(RuntimeSessionCheckShapes, SetDeclaredShapesOnPlanBuiltSession) {
  // A session built from an ExecutionPlan alone carries no declared shapes
  // until SetDeclaredShapes is called; afterwards the check applies.
  ModelProto model =
      MakeAddModelWithShapes({{-1, "N"}, {3, ""}}, {{-1, "N"}, {3, ""}}, {{-1, "N"}, {4, ""}});
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({2, 3}, {1, 2, 3, 4, 5, 6}));
  rt.Set("y", Tensor::FromFloat({2, 3}, {6, 5, 4, 3, 2, 1}));
  const ExecutionPlan &plan = rt.GetExecutionPlan(model.ref_graph());
  RuntimeSession session(plan, RuntimeSessionOptions{
                                   .parameters = RuntimeParameters(),
                                   .verbose = 0,
                                   .check_shapes = true,
                               });
  // No declared shapes yet: nothing to validate, so the [2,3] output passes.
  EXPECT_NO_THROW(session.Run(rt));

  RuntimeContext rt2(KernelContext(DefaultOpset(18)));
  rt2.Set("x", Tensor::FromFloat({2, 3}, {1, 2, 3, 4, 5, 6}));
  rt2.Set("y", Tensor::FromFloat({2, 3}, {6, 5, 4, 3, 2, 1}));
  RuntimeSession session2(plan, RuntimeSessionOptions{
                                    .parameters = RuntimeParameters(),
                                    .verbose = 0,
                                    .check_shapes = true,
                                });
  session2.SetDeclaredShapes(model.ref_graph());
  EXPECT_THROW(session2.Run(rt2), std::invalid_argument);
}

} // namespace Test
