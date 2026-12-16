// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_proto/onnx_helper.h"

#include <gtest/gtest.h>

#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::runtime::KernelBase;
using core::runtime::KernelContext;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeSession;
using core::runtime::Tensor;

namespace {

class PreparedConstantConsumer : public KernelBase {
public:
  PreparedConstantConsumer(const NodeProto &node, const KernelContext &ctx, int64_t &prepared)
      : KernelBase(ctx), prepared_(prepared) {
    set_node(node);
  }

  bool HasPreparations(const std::unordered_set<std::string> &immutable) const override {
    return immutable.contains(node_->input(0));
  }

  int32_t TuningInputIndex() const noexcept override { return node_->input_size() - 1; }

  void DeclarePreparations(const std::unordered_set<std::string> &,
                           std::vector<core::runtime::KernelPreparation> &preparations) override {
    auto &preparation = preparations.emplace_back();
    preparation.info.source_inputs = {node_->input(0)};
    preparation.estimate_memory = [](const RuntimeContext &) {
      return core::runtime::KernelPreparationMemory{};
    };
    preparation.execute = [this](RuntimeContext &rt) {
      prepared_ = rt.Get(node_->input(0)).AsInt64()[0];
    };
  }

  void Run(RuntimeContext &rt) override {
    rt.Put(node_->output(0), Tensor::FromInt64(node_->output(0), {}, {prepared_}));
  }

private:
  int64_t &prepared_;
};

} // namespace

TEST(RuntimeSessionConstants, SuppliesImmutableSourcesDuringPreparation) {
  GraphProto graph;
  graph.add_output()->set_name("value");
  auto &constant = graph.add_node("Constant", {}, {"weight"});
  AddAttribute<int64_t>(constant, "value_int", 7);
  graph.add_node("Consumer", {"weight"}, {"value"}, "test.constants");

  int64_t prepared = 0;
  RuntimeContext rt;
  ASSERT_TRUE(
      rt.RegisterKernelFn("test.constants", "Consumer", rt.device(),
                          [&](const NodeProto &node, RuntimeContext &, const KernelContext &ctx) {
                            return std::make_unique<PreparedConstantConsumer>(node, ctx, prepared);
                          }));
  RuntimeSession session(graph, core::runtime::RuntimeSessionOptions{});
  rt.set_release_intermediates(true);
  session.Prepare(rt);
  EXPECT_EQ(prepared, 7);
  EXPECT_FALSE(rt.Has("value"));
  session.Run(rt);
  EXPECT_EQ(rt.Get("value").AsInt64()[0], 7);
  EXPECT_FALSE(rt.Has("weight"));
}

TEST(RuntimeSessionConstants, ResumesPreparationWhenTuningInputArrives) {
  GraphProto graph;
  graph.add_input()->set_name("input");
  graph.add_output()->set_name("value");
  auto &constant = graph.add_node("Constant", {}, {"weight"});
  AddAttribute<int64_t>(constant, "value_int", 7);
  graph.add_node("Consumer", {"weight", "input"}, {"value"}, "test.constants");

  for (const bool incremental : {false, true}) {
    SCOPED_TRACE(incremental);
    int64_t prepared = 0;
    RuntimeContext rt;
    ASSERT_TRUE(rt.RegisterKernelFn(
        "test.constants", "Consumer", rt.device(),
        [&](const NodeProto &node, RuntimeContext &, const KernelContext &ctx) {
          return std::make_unique<PreparedConstantConsumer>(node, ctx, prepared);
        }));
    RuntimeSession session(graph, core::runtime::RuntimeSessionOptions{});
    session.Prepare(rt);
    ASSERT_EQ(session.pending_preparations().size(), 1u);
    EXPECT_EQ(prepared, 0);

    ASSERT_TRUE(rt.Has("weight"));
    rt.Put("weight", Tensor::FromInt64("weight", {}, {-1}));
    rt.Set("input", Tensor::FromFloat("input", {}, {1}));
    if (incremental) {
      const std::string changed[] = {"input"};
      session.ExecutePreparations(rt, 0, changed);
    } else {
      session.ExecutePreparations(rt, 0);
    }
    EXPECT_TRUE(session.pending_preparations().empty());
    EXPECT_EQ(prepared, 7);
    EXPECT_EQ(rt.Get("weight").AsInt64()[0], -1);
  }
}

TEST(RuntimeSessionConstants, PreparesAndReseedsLiteralsWithoutDispatch) {
  ModelProto model;
  model.add_opset("", 18);
  auto &graph = *model.add_graph();
  graph.add_output()->set_name("value");
  graph.add_output()->set_name("scalar");
  auto *value = graph.add_node("Constant", {}, {"value"}, "ai.onnx").add_attribute();
  value->set_name("value");
  value->set_type(AttributeProto::TENSOR);
  *value->mutable_t() = MakeInitializer<float>("payload", {2}, {1, 2});
  auto &scalar = graph.add_node("Constant", {}, {"scalar"});
  AddAttribute<int64_t>(scalar, "value_int", 7);

  RuntimeSession session(model);
  RuntimeContext first(core::runtime::RuntimeContextOptions{.events_enabled = true});
  session.Prepare(first);
  ASSERT_TRUE(first.Has("value"));
  ASSERT_TRUE(first.Has("scalar"));
  EXPECT_EQ(first.Get("value").shape, (core::runtime::Shape{2}));
  EXPECT_EQ(first.Get("value").AsFloat()[1], 2.0f);
  EXPECT_EQ(first.Get("scalar").AsInt64()[0], 7);
  EXPECT_TRUE(session.used_kernels().empty());
  EXPECT_EQ(first.events().size(), 2u);
  for (const auto &event : first.events())
    EXPECT_EQ(event.kind, core::runtime::RuntimeEventKind::kInitializer);
  EXPECT_EQ(model.graph().node_size(), 2);
  EXPECT_EQ(model.graph().initializer_size(), 0);

  RuntimeContext second;
  second.Set("scalar", Tensor::FromInt64("scalar", {}, {-1}));
  session.Run(second);
  EXPECT_EQ(second.Get("scalar").AsInt64()[0], 7);
  EXPECT_TRUE(second.Get("value").is_borrowed());
  EXPECT_NE(second.Get("value").borrowed_owner().use_count(), 0);
}

TEST(RuntimeSessionConstants, PreservesCustomConstantDispatch) {
  GraphProto graph;
  graph.add_output()->set_name("value");
  auto &constant = graph.add_node("Constant", {}, {"value"});
  AddAttribute<int64_t>(constant, "value_int", 7);

  RuntimeContext rt;
  rt.RegisterCustomKernel("", "Constant", [](const NodeProto &node, RuntimeContext &ctx) {
    ctx.Set(node.output(0), Tensor::FromInt64(node.output(0), {}, {9}));
  });
  RuntimeSession session(graph, core::runtime::RuntimeSessionOptions{});
  session.Prepare(rt);
  EXPECT_FALSE(rt.Has("value"));
  session.Run(rt);
  EXPECT_EQ(rt.Get("value").AsInt64()[0], 9);
  EXPECT_EQ(session.used_kernels(), (std::vector<std::string>{"ai.onnx:Constant"}));
}

TEST(RuntimeSessionConstants, PreservesConstantFunctionFallback) {
  for (const bool model_scope : {false, true}) {
    SCOPED_TRACE(model_scope);
    RuntimeContext rt;
    if (core::runtime::FindKernelFn("ai.onnx:Constant", rt.device()))
      GTEST_SKIP() << "The function fallback requires an unregistered Constant kernel.";
    ModelProto model;
    model.add_opset("", 18);
    model.add_opset("test.constants", 1);
    auto &graph = *model.add_graph();
    graph.add_output()->set_name("value");
    auto &call = graph.add_node("Constant", {}, {"value"});
    AddAttribute<int64_t>(call, "value_int", 7);

    FunctionProto context_function;
    auto &function = model_scope ? *model.add_functions() : context_function;
    function.set_name("Constant");
    function.add_attribute("value_int");
    function.add_output("result");
    auto *node = function.add_node();
    node->set_domain("test.constants");
    node->set_op_type("FunctionResult");
    node->add_output("result");
    if (!model_scope)
      rt.functions().emplace("ai.onnx:Constant:", &context_function);
    rt.RegisterCustomKernel("test.constants", "FunctionResult",
                            [](const NodeProto &node, RuntimeContext &ctx) {
                              ctx.Put(node.output(0), Tensor::FromInt64(node.output(0), {}, {9}));
                            });

    RuntimeSession session(model);
    session.Prepare(rt);
    EXPECT_FALSE(rt.Has("value"));
    session.Run(rt);
    EXPECT_EQ(rt.Get("value").AsInt64()[0], 9);
  }
}

TEST(RuntimeSessionConstants, RetainsRawStorageWithoutCopyingOwnedBytes) {
  for (const bool borrowed : {false, true}) {
    SCOPED_TRACE(borrowed);
    const float payload = 3.0f;
    RuntimeContext rt;
    {
      GraphProto graph;
      graph.add_output()->set_name("value");
      auto *attribute = graph.add_node("Constant", {}, {"value"}).add_attribute();
      attribute->set_name("value");
      attribute->set_type(AttributeProto::TENSOR);
      auto *tensor = attribute->mutable_t();
      tensor->set_data_type(TensorProto::FLOAT);
      const auto *bytes = reinterpret_cast<const uint8_t *>(&payload);
      if (borrowed)
        tensor->ref_raw_data().assign_borrowed(bytes, sizeof(payload));
      else
        tensor->set_raw_data(bytes, sizeof(payload));
      const auto *source = std::as_const(*tensor).raw_data().data();

      RuntimeSession session(graph, core::runtime::RuntimeSessionOptions{});
      session.Prepare(rt);
      ASSERT_TRUE(rt.Has("value"));
      if (borrowed) {
        EXPECT_NE(rt.Get("value").bytes(), source);
      } else {
        EXPECT_EQ(rt.Get("value").bytes(), source);
        tensor->ref_raw_data()[0] ^= 1;
        EXPECT_NE(std::as_const(*tensor).raw_data().data(), source);
      }
    }
    EXPECT_FLOAT_EQ(rt.Get("value").AsFloat()[0], 3.0f);
  }
}

TEST(RuntimeSessionConstants, RetainsOwnedRawStorageWithCleanupToken) {
  bool cleaned = false;
  RuntimeContext rt;
  {
    GraphProto graph;
    graph.add_output()->set_name("value");
    auto *attribute = graph.add_node("Constant", {}, {"value"}).add_attribute();
    attribute->set_name("value");
    attribute->set_type(AttributeProto::TENSOR);
    auto *tensor = attribute->mutable_t();
    tensor->set_data_type(TensorProto::FLOAT);
    const float payload = 3.0f;
    tensor->set_raw_data(reinterpret_cast<const uint8_t *>(&payload), sizeof(payload));
    tensor->attach_raw_data_deleter([&cleaned] { cleaned = true; });
    const auto *source = std::as_const(*tensor).raw_data().data();

    RuntimeSession session(graph, core::runtime::RuntimeSessionOptions{});
    session.Run(rt);
    ASSERT_TRUE(rt.Has("value"));
    EXPECT_EQ(rt.Get("value").bytes(), source);
    tensor->ref_raw_data()[0] ^= 1;
    ASSERT_NE(std::as_const(*tensor).raw_data().data(), source);
  }
  EXPECT_FALSE(cleaned);
  EXPECT_FLOAT_EQ(rt.Get("value").AsFloat()[0], 3.0f);
  rt.Clear();
  EXPECT_TRUE(cleaned);
}

TEST(RuntimeSessionConstants, DetachesInitializerOutputsWithCleanupToken) {
  using core::runtime::RuntimeValue;
  bool cleaned = false;
  RuntimeContext rt;
  rt.RegisterCustomKernel("test.constants", "Wrap", [](const NodeProto &node, RuntimeContext &ctx) {
    RuntimeValue value;
    value.fields.emplace("field", RuntimeValue(ctx.Get(node.input(0)).BorrowView()));
    ctx.PutValue(node.output(0), std::move(value));
  });
  {
    GraphProto graph;
    graph.add_output()->set_name("value");
    graph.add_output()->set_name("wrapped");
    graph.add_node("Wrap", {"value"}, {"wrapped"}, "test.constants");
    auto *tensor = graph.add_initializer();
    tensor->set_name("value");
    tensor->set_data_type(TensorProto::FLOAT);
    const float payload = 3.0f;
    tensor->set_raw_data(reinterpret_cast<const uint8_t *>(&payload), sizeof(payload));
    tensor->attach_raw_data_deleter([&cleaned] { cleaned = true; });

    RuntimeSession session(graph, core::runtime::RuntimeSessionOptions{});
    session.Run(rt);
    EXPECT_FALSE(rt.Get("value").is_borrowed());
    EXPECT_FALSE(rt.values().at("wrapped").fields.at("field").tensor.is_borrowed());
  }
  ASSERT_TRUE(cleaned);
  EXPECT_FLOAT_EQ(rt.Get("value").AsFloat()[0], 3.0f);
  EXPECT_FLOAT_EQ(rt.values().at("wrapped").fields.at("field").tensor.AsFloat()[0], 3.0f);
}

TEST(RuntimeSessionConstants, RejectsMalformedTensorPayload) {
  GraphProto graph;
  graph.add_output()->set_name("value");
  auto &constant = graph.add_node("Constant", {}, {"value"});
  auto *attribute = constant.add_attribute();
  attribute->set_name("value");
  attribute->set_type(AttributeProto::TENSOR);
  auto *tensor = attribute->mutable_t();
  tensor->set_data_type(TensorProto::FLOAT);
  tensor->add_dims(2);
  tensor->add_float_data(1.0f);

  RuntimeContext rt;
  RuntimeSession session(graph, core::runtime::RuntimeSessionOptions{});
  EXPECT_THROW(session.Prepare(rt), std::invalid_argument);
  EXPECT_FALSE(rt.Has("value"));
}

TEST(KernelUsage, DisabledByDefaultAndIndependentContexts) {
  RuntimeContext first;
  RuntimeContext second;
  EXPECT_FALSE(first.kernel_usage_enabled());
  first.RecordKernelUsage("ignored");
  EXPECT_TRUE(first.GetKernelUsage().empty());

  first.set_kernel_usage_enabled(true);
  second.set_kernel_usage_enabled(true);
  first.RecordKernelUsage("first");
  second.RecordKernelUsage("second");
  auto snapshot = first.GetKernelUsage();
  snapshot.push_back("snapshot-only");
  EXPECT_EQ(first.GetKernelUsage(), (std::vector<std::string>{"first"}));

  first.set_kernel_usage_enabled(false);
  first.RecordKernelUsage("ignored");
  EXPECT_EQ(first.GetKernelUsage(), (std::vector<std::string>{"first"}));
  first.ClearKernelUsage();
  EXPECT_TRUE(first.GetKernelUsage().empty());
  EXPECT_TRUE(second.kernel_usage_enabled());
  EXPECT_EQ(second.GetKernelUsage(), (std::vector<std::string>{"second"}));
  EXPECT_TRUE(first.custom_kernels().empty());
  EXPECT_TRUE(second.custom_kernels().empty());
}

TEST(KernelUsage, BoundedLogOwnsNamesAndCanBeReused) {
  RuntimeContext rt;
  rt.set_kernel_usage_enabled(true);
  std::string name = "owned";
  rt.RecordKernelUsage(name);
  name[0] = 'X';
  for (size_t i = 1; i <= RuntimeContext::kKernelUsageLimit; ++i) {
    rt.RecordKernelUsage("repeated");
  }
  const auto snapshot = rt.GetKernelUsage();
  ASSERT_EQ(snapshot.size(), RuntimeContext::kKernelUsageLimit);
  EXPECT_EQ(snapshot.front(), "owned");
  EXPECT_EQ(snapshot.back(), "repeated");
  rt.ClearKernelUsage();
  EXPECT_TRUE(rt.kernel_usage_enabled());
  rt.RecordKernelUsage("new");
  EXPECT_EQ(rt.GetKernelUsage(), (std::vector<std::string>{"new"}));
  EXPECT_EQ(snapshot.size(), RuntimeContext::kKernelUsageLimit);
}

TEST(KernelUsage, ChildrenShareStateEvenWhenCreatedBeforeEnabling) {
  RuntimeContext parent;
  RuntimeContext subgraph = parent.MakeSubgraphContext("body");
  RuntimeContext function = subgraph.MakeFunctionContext();
  RuntimeContext nested = function.MakeSubgraphContext("then_branch");
  parent.set_kernel_usage_enabled(true);
  subgraph.RecordKernelUsage("subgraph");
  function.RecordKernelUsage("function");
  nested.RecordKernelUsage("nested");
  EXPECT_EQ(parent.GetKernelUsage(), (std::vector<std::string>{"subgraph", "function", "nested"}));
  function.ClearKernelUsage();
  EXPECT_TRUE(parent.GetKernelUsage().empty());
  nested.set_kernel_usage_enabled(false);
  parent.RecordKernelUsage("ignored");
  EXPECT_FALSE(subgraph.kernel_usage_enabled());
  EXPECT_TRUE(parent.GetKernelUsage().empty());
  EXPECT_TRUE(function.custom_kernels().empty());
}

TEST(KernelUsage, ChildKeepsStateAliveAfterParentDestruction) {
  RuntimeContext child = [] {
    RuntimeContext parent;
    parent.set_kernel_usage_enabled(true);
    parent.RecordKernelUsage("parent");
    return parent.MakeFunctionContext();
  }();
  child.RecordKernelUsage("child");
  child.Clear();
  EXPECT_TRUE(child.kernel_usage_enabled());
  EXPECT_EQ(child.GetKernelUsage(), (std::vector<std::string>{"parent", "child"}));
}

TEST(KernelUsage, ConcurrentContextsDoNotMixNamesOrLoseAppends) {
  RuntimeContext first;
  RuntimeContext second;
  first.set_kernel_usage_enabled(true);
  second.set_kernel_usage_enabled(true);
  std::vector<std::thread> workers;
  for (int i = 0; i < 4; ++i) {
    workers.emplace_back([&] {
      for (int j = 0; j < 100; ++j) {
        first.RecordKernelUsage("first");
        second.RecordKernelUsage("second");
      }
    });
  }
  for (auto &worker : workers) {
    worker.join();
  }
  EXPECT_EQ(first.GetKernelUsage(), std::vector<std::string>(400, "first"));
  EXPECT_EQ(second.GetKernelUsage(), std::vector<std::string>(400, "second"));
}

TEST(KernelUsage, ConcurrentRecordingSnapshotClearAndDisable) {
  RuntimeContext rt;
  RuntimeContext child = rt.MakeFunctionContext();
  rt.set_kernel_usage_enabled(true);
  std::atomic<bool> start{false};
  std::thread writer([&] {
    while (!start.load()) {
      std::this_thread::yield();
    }
    for (int i = 0; i < 10000; ++i) {
      child.RecordKernelUsage("kernel");
    }
  });
  std::thread reader([&] {
    start.store(true);
    for (int i = 0; i < 1000; ++i) {
      const auto snapshot = rt.GetKernelUsage();
      EXPECT_LE(snapshot.size(), RuntimeContext::kKernelUsageLimit);
      for (const auto &name : snapshot) {
        EXPECT_EQ(name, "kernel");
      }
      rt.ClearKernelUsage();
    }
  });
  for (int i = 0; i < 1000; ++i) {
    rt.set_kernel_usage_enabled(false);
    const auto size = rt.GetKernelUsage().size();
    EXPECT_LE(child.GetKernelUsage().size(), size);
    rt.set_kernel_usage_enabled(true);
  }
  writer.join();
  reader.join();
  rt.set_kernel_usage_enabled(false);
  rt.ClearKernelUsage();
  child.RecordKernelUsage("ignored");
  EXPECT_TRUE(rt.GetKernelUsage().empty());
}

namespace {

class UsageRecordingKernel : public KernelBase {
public:
  explicit UsageRecordingKernel(const KernelContext &ctx) : KernelBase(ctx) {}

  void Run(RuntimeContext &rt) override {
    rt.RecordKernelUsage(node_->name());
    rt.Set(node_->output(0), rt.Get(node_->input(0)));
  }
};

} // namespace

TEST(KernelUsage, NestedFunctionAndSubgraphDispatchBelongsToSession) {
  const std::string domain = "test.kernel_usage";
  core::runtime::RegisterKernelFn(
      domain, "Record", core::symbolic::Device::kCPU,
      [](const NodeProto &node, RuntimeContext &,
         const KernelContext &kernel_context) -> std::unique_ptr<KernelBase> {
        auto kernel = std::make_unique<UsageRecordingKernel>(kernel_context);
        kernel->set_node(node);
        return kernel;
      });

  ModelProto model;
  FunctionProto *function = model.add_functions();
  function->set_domain(domain);
  function->set_name("Nested");
  function->add_input("condition");
  function->add_input("value");
  function->add_output("result");
  auto *record = function->add_node();
  record->set_domain(domain);
  record->set_op_type("Record");
  record->set_name("function");
  record->add_input("value");
  record->add_output("intermediate");
  auto *branch = function->add_node();
  branch->set_op_type("If");
  branch->add_input("condition");
  branch->add_output("result");
  for (const std::string name : {"then_branch", "else_branch"}) {
    auto *attribute = branch->add_attribute();
    attribute->set_name(name);
    attribute->set_type(AttributeProto::AttributeType::GRAPH);
    auto *body = attribute->add_g();
    body->add_output()->set_name("branch_result");
    auto *node = body->add_node();
    node->set_domain(domain);
    node->set_op_type("Record");
    node->set_name(name);
    node->add_input("intermediate");
    node->add_output("branch_result");
  }
  auto *graph = model.add_graph();
  graph->add_input()->set_name("condition");
  graph->add_input()->set_name("x");
  graph->add_output()->set_name("y");
  auto *call = graph->add_node();
  call->set_domain(domain);
  call->set_op_type("Nested");
  call->add_input("condition");
  call->add_input("x");
  call->add_output("y");

  RuntimeContext first(KernelContext(core::runtime::DefaultOpset(18)));
  RuntimeContext second(KernelContext(core::runtime::DefaultOpset(18)));
  core::runtime::RegisterModelFunctions(model, first);
  core::runtime::RegisterModelFunctions(model, second);
  first.set_kernel_usage_enabled(true);
  second.set_kernel_usage_enabled(true);
  first.Set("condition", Tensor::FromBool("condition", {}, {true}));
  second.Set("condition", Tensor::FromBool("condition", {}, {false}));
  first.Set("x", Tensor::FromFloat("x", {1}, {1.0f}));
  second.Set("x", Tensor::FromFloat("x", {1}, {2.0f}));
  RuntimeSession first_session(first.GetExecutionPlan(*graph));
  RuntimeSession second_session(second.GetExecutionPlan(*graph));
  first_session.Run(first);
  second_session.Run(second);
  EXPECT_EQ(first.GetKernelUsage(), (std::vector<std::string>{"function", "then_branch"}));
  EXPECT_EQ(second.GetKernelUsage(), (std::vector<std::string>{"function", "else_branch"}));
  EXPECT_FLOAT_EQ(first.Get("y").AsFloat()[0], 1.0f);
  EXPECT_FLOAT_EQ(second.Get("y").AsFloat()[0], 2.0f);
  EXPECT_TRUE(first.custom_kernels().empty());
  EXPECT_TRUE(second.custom_kernels().empty());
}
