// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/runtime_session.h"

#include <gtest/gtest.h>

#include <future>
#include <latch>
#include <stdexcept>

using namespace ONNX_LIGHT_NAMESPACE;
using namespace ONNX_LIGHT_NAMESPACE::core::runtime;

namespace {

class CountingKernel final : public KernelBase {
public:
  CountingKernel(const KernelContext &context, int &calls) : KernelBase(context), calls_(calls) {}

  void Run(RuntimeContext &rt) override {
    ++calls_;
    rt.Put(node_->output(0), rt.Get(node_->input(0)));
  }

private:
  int &calls_;
};

class DelayedCompletion final : public RuntimeCompletion {
public:
  explicit DelayedCompletion(std::function<void()> work)
      : task_(std::async(std::launch::async, [this, work = std::move(work)] {
          started_.count_down();
          release_.wait();
          work();
        })) {
    started_.wait();
  }

  ~DelayedCompletion() override { Wait(); }

  std::exception_ptr Wait() noexcept override {
    if (task_.valid()) {
      release_.count_down();
      try {
        task_.get();
      } catch (...) {
        error_ = std::current_exception();
      }
    }
    return error_;
  }

private:
  std::latch started_{1};
  std::latch release_{1};
  std::future<void> task_;
  std::exception_ptr error_;
};

void RunBranches(bool fail_dispatch, bool fail_completion) {
  const std::string domain = "test.runtime_executor";
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  graph.add_node("Branch", {"x"}, {"left"}, domain);
  graph.add_node("Branch", {"x"}, {"right"}, domain);
  graph.add_node("Join", {"left", "right"}, {"y"}, domain);

  RuntimeContext rt(RuntimeContextOptions{.events_enabled = true});
  rt.set_release_intermediates(true);
  rt.Set("x", Tensor::FromFloat("x", {1}, {5}));
  bool asynchronous = false;
  size_t workspaces_per_branch = 1;
  std::function<void()> pending;
  const uint8_t *first_workspace = nullptr;
  size_t completed = 0;
  size_t joins = 0;
  rt.RegisterCustomKernel(domain, "Branch", [&](const NodeProto &node, RuntimeContext &ctx) {
    Tensor scratch = ctx.MakeTemporaryTensor(DataType::FLOAT, {1}, sizeof(float));
    Tensor output = asynchronous ? Tensor::FromFloat("", {1}, {0})
                                 : ctx.MakeOutputTensor(0, DataType::FLOAT, {1}, sizeof(float));
    const bool left = node.output(0) == "left";
    if (asynchronous) {
      for (size_t i = 1; i < workspaces_per_branch; ++i)
        ctx.MakeTemporaryTensor(DataType::FLOAT, {1}, sizeof(float));
      if (first_workspace == nullptr)
        first_workspace = scratch.bytes();
      else
        EXPECT_NE(first_workspace, scratch.bytes());
      if (fail_dispatch && left)
        throw std::runtime_error("original dispatch failure");
    }
    const float *input = ctx.Get("x").AsFloat();
    float *result = output.AsFloat();
    float *workspace = scratch.AsFloat();
    *workspace = left ? 2 : 3;
    ctx.Put(node.output(0), std::move(output));
    const auto work = [&, input, result, workspace] {
      *result = *workspace * *input;
      if (asynchronous)
        ++completed;
      if (asynchronous && fail_completion)
        throw std::logic_error("original completion failure");
    };
    if (asynchronous)
      pending = work;
    else
      work();
  });
  rt.RegisterCustomKernel(domain, "Join", [&](const NodeProto &, RuntimeContext &ctx) {
    ++joins;
    if (asynchronous) {
      EXPECT_EQ(completed, 2u);
    }
    ctx.Put("y", Tensor::FromFloat("y", {1},
                                   {ctx.Get("left").AsFloat()[0] + ctx.Get("right").AsFloat()[0]}));
  });

  RuntimeSession sequential(graph, RuntimeSessionOptions{});
  sequential.Run(rt);
  const float expected = rt.Get("y").AsFloat()[0];
  rt.Remove("y");
  rt.ClearEvents();
  asynchronous = true;
  RuntimeSession custom(
      graph, {.execution_executor = [&](const ExecutionPlan &plan, RuntimeDispatch &dispatch) {
        ASSERT_EQ(plan.num_nodes(), 3u);
        workspaces_per_branch = plan.arena_capacity() / 2 + 1;
        EXPECT_FALSE(dispatch.CanDispatch(2));
        const RuntimeDispatch::Submit submit = [&](auto dependencies, const auto &kernel) {
          EXPECT_TRUE(dependencies.empty());
          kernel();
          return std::make_unique<DelayedCompletion>(std::exchange(pending, {}));
        };
        dispatch.Dispatch(1, submit);
        EXPECT_FALSE(dispatch.CanDispatch(2));
        dispatch.Dispatch(0, submit);
        EXPECT_EQ(completed, 0u);
        EXPECT_TRUE(dispatch.CanDispatch(2));
        dispatch.Dispatch(2);
      }});
  if (fail_dispatch || fail_completion) {
    try {
      custom.Run(rt);
      ADD_FAILURE() << "Expected the original execution error.";
    } catch (const std::runtime_error &error) {
      EXPECT_TRUE(fail_dispatch);
      EXPECT_STREQ(error.what(), "original dispatch failure");
    } catch (const std::logic_error &error) {
      EXPECT_FALSE(fail_dispatch);
      EXPECT_TRUE(fail_completion);
      EXPECT_STREQ(error.what(), "original completion failure");
    }
    EXPECT_EQ(completed, fail_dispatch ? 1u : 2u);
    EXPECT_EQ(joins, 1u);
    EXPECT_FALSE(rt.Has("y"));
    EXPECT_FLOAT_EQ(rt.Get("right").AsFloat()[0], 15);
  } else {
    custom.Run(rt);
    EXPECT_EQ(joins, 2u);
    EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], expected);
    EXPECT_FALSE(rt.Has("left"));
    EXPECT_FALSE(rt.Has("right"));
    int publications = 0;
    for (const auto &event : rt.events()) {
      if (event.action == RuntimeEventAction::kAdd &&
          (event.name == "left" || event.name == "right")) {
        EXPECT_EQ(event.value_count, 0);
        ++publications;
      }
    }
    EXPECT_EQ(publications, 2);
  }
}

} // namespace

TEST(RuntimeExecutor, OverlapsIndependentBranchesAndWaitsForJoin) { RunBranches(false, false); }

TEST(RuntimeExecutor, DrainsPendingWorkAfterDispatchFailure) { RunBranches(true, true); }

TEST(RuntimeExecutor, PropagatesTheCompletionFailureAndSkipsConsumers) { RunBranches(false, true); }

TEST(RuntimeExecutor, CopiesAndPublishesAnOwningWorkspace) {
  const std::string domain = "test.runtime_executor";
  GraphProto graph;
  graph.add_output()->set_name("y");
  graph.add_node("Workspace", {}, {"y"}, domain);
  Tensor output;
  {
    RuntimeContext rt;
    rt.RegisterCustomKernel(domain, "Workspace", [](const NodeProto &, RuntimeContext &ctx) {
      Tensor workspace = ctx.MakeTemporaryTensor(DataType::FLOAT, {1}, sizeof(float));
      workspace.AsFloat()[0] = 3;
      Tensor copy = workspace;
      copy.AsFloat()[0] = 7;
      EXPECT_FLOAT_EQ(workspace.AsFloat()[0], 3);
      ctx.Put("y", copy);
    });
    RuntimeSession session(
        graph, {.execution_executor = [](const auto &, RuntimeDispatch &dispatch) {
          dispatch.Dispatch(0, [](auto, const auto &kernel) -> std::unique_ptr<RuntimeCompletion> {
            kernel();
            return nullptr;
          });
        }});
    session.Run(rt);
    ASSERT_TRUE(rt.Get("y").borrowed_owner());
    output = std::move(rt.Get("y"));
  }
  EXPECT_FLOAT_EQ(output.AsFloat()[0], 7);
}

TEST(RuntimeExecutor, RetainsPublishedWorkspaceViewWithoutAllocatorVerification) {
  const std::string domain = "test.runtime_executor";
  GraphProto graph;
  graph.add_output()->set_name("y");
  graph.add_node("PublishWorkspace", {}, {"x"}, domain);
  graph.add_node("ReadWorkspace", {"x"}, {"y"}, domain);
  RuntimeContext rt;
  rt.RegisterCustomKernel(domain, "PublishWorkspace", [](const NodeProto &, RuntimeContext &ctx) {
    Tensor scratch = ctx.MakeTemporaryTensor(DataType::FLOAT, {1}, sizeof(float));
    scratch.AsFloat()[0] = 3;
    ctx.Put("x", scratch.BorrowView());
  });
  rt.RegisterCustomKernel(domain, "ReadWorkspace", [](const NodeProto &, RuntimeContext &ctx) {
    Tensor scratch = ctx.MakeTemporaryTensor(DataType::FLOAT, {1}, sizeof(float));
    scratch.AsFloat()[0] = 9;
    EXPECT_NE(ctx.Get("x").bytes(), scratch.bytes());
    ctx.Put("y", Tensor::FromFloat("y", {1}, {ctx.Get("x").AsFloat()[0]}));
  });
  RuntimeSession session(graph,
                         {.allow_external_output_allocators = true,
                          .execution_executor = [](const auto &plan, RuntimeDispatch &dispatch) {
                            const RuntimeDispatch::Submit submit =
                                [](auto, const auto &kernel) -> std::unique_ptr<RuntimeCompletion> {
                              kernel();
                              return nullptr;
                            };
                            for (size_t i = 0; i < plan.num_nodes(); ++i)
                              dispatch.Dispatch(i, submit);
                          }});
  session.Run(rt);
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], 3);
}

TEST(RuntimeExecutor, ShrinksSubmittedWorkspacesWithAnExternalExecutionAllocator) {
  SimpleRawBufferAllocator external(4);
  RuntimeContext rt(RuntimeContextOptions{.allocator = &external,
                                          .arena_retention = ArenaRetention::kShrinkAfterRun});
  const std::string domain = "test.runtime_executor";
  GraphProto graph;
  graph.add_output()->set_name("y");
  graph.add_node("UseWorkspace", {}, {"y"}, domain);
  rt.RegisterCustomKernel(domain, "UseWorkspace", [](const NodeProto &, RuntimeContext &ctx) {
    Tensor scratch = ctx.MakeTemporaryTensor(DataType::FLOAT, {256}, 256 * sizeof(float));
    scratch.AsFloat()[0] = 5;
    ctx.Put("y", Tensor::FromFloat("y", {1}, {scratch.AsFloat()[0]}));
  });
  RuntimeSession session(graph,
                         {.allow_external_output_allocators = true,
                          .execution_executor = [](const auto &plan, RuntimeDispatch &dispatch) {
                            const RuntimeDispatch::Submit submit =
                                [](auto, const auto &kernel) -> std::unique_ptr<RuntimeCompletion> {
                              kernel();
                              return nullptr;
                            };
                            for (size_t i = 0; i < plan.num_nodes(); ++i)
                              dispatch.Dispatch(i, submit);
                          }});
  session.Run(rt);
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], 5);
  ASSERT_NE(rt.scheduled_arena(), nullptr);
  EXPECT_EQ(rt.scheduled_arena()->retention_policy(), ArenaRetention::kShrinkAfterRun);
  // The run scope brackets the scheduled arena, so its retained buffers are trimmed.
  EXPECT_EQ(rt.scheduled_arena()->RetainedSize(), 0u);
}

TEST(RuntimeExecutor, MaterializesBorrowedOutputBeforeReleasingIntermediate) {
  class ObservedArena final : public ExecutionArena {
  public:
    using ExecutionArena::ExecutionArena;

    void Free(RawBuffer *buffer) override {
      if (const auto rt = context.lock(); rt && output != nullptr)
        released_after_materialization = !output->is_borrowed();
      ExecutionArena::Free(buffer);
    }

    std::weak_ptr<RuntimeContext> context;
    const Tensor *output = nullptr;
    bool released_after_materialization = false;
  } arena(1);
  auto rt = std::make_shared<RuntimeContext>(
      RuntimeContextOptions{.allocator = &arena, .release_intermediates = true});
  arena.context = rt;

  const std::string domain = "test.runtime_executor";
  GraphProto graph;
  graph.add_output()->set_name("y");
  graph.add_node("Produce", {}, {"x"}, domain);
  graph.add_node("PublishView", {"x"}, {"y"}, domain);
  rt->RegisterCustomKernel(domain, "Produce", [](const NodeProto &, RuntimeContext &ctx) {
    Tensor intermediate = ctx.MakeOutputTensor(0, DataType::FLOAT, {1}, sizeof(float));
    intermediate.AsFloat()[0] = 3;
    ctx.Put("x", std::move(intermediate));
  });
  rt->RegisterCustomKernel(domain, "PublishView", [&](const NodeProto &, RuntimeContext &ctx) {
    Tensor view = ctx.Get("x").BorrowView();
    ASSERT_TRUE(view.is_borrowed());
    ASSERT_FALSE(view.borrowed_owner());
    ctx.Put("y", std::move(view));
    arena.output = &ctx.Get("y");
  });
  RuntimeSession session(graph,
                         {.allow_external_output_allocators = true,
                          .execution_executor = [](const auto &plan, RuntimeDispatch &dispatch) {
                            const RuntimeDispatch::Submit submit =
                                [](auto, const auto &kernel) -> std::unique_ptr<RuntimeCompletion> {
                              kernel();
                              return nullptr;
                            };
                            for (size_t i = 0; i < plan.num_nodes(); ++i)
                              dispatch.Dispatch(i, submit);
                          }});
  session.Run(*rt);
  EXPECT_TRUE(arena.released_after_materialization);
  EXPECT_EQ(arena.TotalAllocatedSize(), 0u);
  EXPECT_FALSE(rt->Has("x"));
  ASSERT_TRUE(rt->Has("y"));
  EXPECT_FALSE(rt->Get("y").is_borrowed());
  EXPECT_FLOAT_EQ(rt->Get("y").AsFloat()[0], 3);
}

TEST(RuntimeExecutor, RetainsRepeatedWorkspacesWithSynchronousSubmitter) {
  const std::string domain = "test.runtime_executor";
  GraphProto graph;
  graph.add_output()->set_name("y");
  graph.add_node("Workspace", {}, {"y"}, domain);
  RuntimeContext rt;
  size_t allocation_count = 0;
  rt.RegisterCustomKernel(domain, "Workspace", [&](const NodeProto &, RuntimeContext &ctx) {
    std::vector<const float *> pointers;
    for (size_t i = 0; i < allocation_count; ++i) {
      Tensor scratch = ctx.MakeTemporaryTensor(DataType::FLOAT, {1}, sizeof(float));
      scratch.AsFloat()[0] = static_cast<float>(i);
      pointers.push_back(scratch.AsFloat());
    }
    for (size_t i = 0; i < pointers.size(); ++i)
      EXPECT_FLOAT_EQ(*pointers[i], static_cast<float>(i));
    ctx.Put("y", Tensor::FromFloat("y", {1}, {9}));
  });
  RuntimeSession session(
      graph, {.execution_executor = [&](const auto &plan, RuntimeDispatch &dispatch) {
        allocation_count = plan.arena_capacity() + 1;
        dispatch.Dispatch(0, [](auto, const auto &kernel) -> std::unique_ptr<RuntimeCompletion> {
          kernel();
          return nullptr;
        });
      }});
  session.Run(rt);
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], 9);
  EXPECT_EQ(rt.execution_allocator()->TotalAllocatedSize(), 0u);
}

TEST(RuntimeExecutor, ReusesPreparedKernelInstances) {
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  graph.add_node("Count", {"x"}, {"y"}, "test.runtime_executor");
  int constructions = 0;
  int calls = 0;
  RuntimeContext rt;
  rt.RegisterKernelFn("test.runtime_executor", "Count", core::symbolic::Device::kCPU,
                      [&](const NodeProto &node, RuntimeContext &, const KernelContext &context) {
                        ++constructions;
                        auto kernel = std::make_unique<CountingKernel>(context, calls);
                        kernel->set_node(node);
                        return kernel;
                      });
  rt.Set("x", Tensor::FromFloat("x", {1}, {5}));
  RuntimeSession session(graph, {.execution_executor = [](const auto &, RuntimeDispatch &dispatch) {
                           dispatch.Dispatch(0);
                         }});
  session.Prepare(rt);
  EXPECT_EQ(constructions, 1);
  EXPECT_EQ(calls, 0);
  session.Run(rt);
  session.Run(rt);
  EXPECT_EQ(constructions, 1);
  EXPECT_EQ(calls, 2);
}

TEST(RuntimeExecutor, RejectsInvalidDispatches) {
  GraphProto graph;
  graph.add_node("Probe", {}, {"x"}, "test.runtime_executor");
  graph.add_node("Probe", {"x"}, {"y"}, "test.runtime_executor");
  RuntimeContext rt;
  rt.RegisterCustomKernel("test.runtime_executor", "Probe",
                          [](const NodeProto &, RuntimeContext &) {});
  const std::vector<std::vector<size_t>> invalid_orders = {{}, {0}, {1, 0}, {0, 0}, {2}};
  for (const auto &order : invalid_orders) {
    RuntimeSession session(graph, {.execution_executor = [&](const auto &, RuntimeDispatch &d) {
                             for (size_t index : order)
                               d.Dispatch(index);
                           }});
    EXPECT_THROW(session.Run(rt), std::invalid_argument);
  }
}

TEST(RuntimeExecutor, RejectsControlFlowAndModelLocalCalls) {
  const RuntimeSessionOptions options{.execution_executor = [](const auto &, auto &) {
    ADD_FAILURE() << "Unsupported graph entered the executor.";
  }};
  GraphProto graph;
  graph.add_node("If", {"cond"}, {"y"});
  RuntimeContext rt;
  RuntimeSession control_flow(graph, options);
  EXPECT_THROW(control_flow.Run(rt), std::invalid_argument);

  ModelProto model;
  model.add_opset("test.runtime_executor", 1);
  model.add_graph()->add_node("Local", {"x"}, {"y"}, "test.runtime_executor");
  auto &function = *model.add_functions();
  function.set_domain("test.runtime_executor");
  function.set_name("Local");
  rt.Set("x", Tensor::FromFloat("x", {1}, {5}));
  RuntimeSession local_call(model, options);
  try {
    local_call.Run(rt);
    FAIL() << "Expected a model-local function rejection.";
  } catch (const std::invalid_argument &error) {
    EXPECT_NE(std::string(error.what()).find("model-local function calls are not supported"),
              std::string::npos);
  }
}

TEST(RuntimeExecutor, RegisteredKernelOverridesModelLocalFunction) {
  const std::string domain = "test.runtime_executor";
  ModelProto model;
  model.add_opset(domain, 1);
  auto &graph = *model.add_graph();
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  graph.add_node("Local", {"x"}, {"y"}, domain);
  auto &function = *model.add_functions();
  function.set_domain(domain);
  function.set_name("Local");
  RuntimeContext rt;
  int calls = 0;
  int constructions = 0;
  rt.RegisterKernelFn(domain, "Local", core::symbolic::Device::kCPU,
                      [&](const NodeProto &node, RuntimeContext &, const KernelContext &context) {
                        ++constructions;
                        auto kernel = std::make_unique<CountingKernel>(context, calls);
                        kernel->set_node(node);
                        return kernel;
                      });
  rt.Set("x", Tensor::FromFloat("x", {1}, {5}));
  RuntimeSession session(model, {.execution_executor = [](const auto &, RuntimeDispatch &dispatch) {
                           dispatch.Dispatch(0);
                         }});
  session.Run(rt);
  EXPECT_EQ(constructions, 1);
  EXPECT_EQ(calls, 1);
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], 5);
}
