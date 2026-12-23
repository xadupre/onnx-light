// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/kernels/value_store.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_extensions/kernels/kernels/math/include_math_kernels.h"

#include <gtest/gtest.h>

#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::runtime::DataType;
using core::runtime::KernelBase;
using core::runtime::KernelContext;
using core::runtime::NodeKernelFn;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeSession;
using core::runtime::Tensor;

namespace {

struct KernelRecord {
  const KernelBase *instance;
  const NodeProto *node;
  const float *parameter;
  float scale;
  int runs = 0;
  bool destroyed = false;
  std::vector<size_t> workspace_sizes;
};

struct LifecycleState {
  int factory_calls = 0;
  int attribute_reads = 0;
  std::vector<KernelRecord> kernels;
};

struct PreparationRecord {
  std::vector<int> executed;
  std::string source = "B";
  bool tune = false;
  int64_t configured = -1;
  bool fail = false;
  bool fail_declaration = false;
  int runs = 0;
  bool consume = false;
  bool consume_success = true;
};

class DeclarativeKernel final : public KernelBase {
public:
  explicit DeclarativeKernel(std::shared_ptr<PreparationRecord> record,
                             const KernelContext &ctx = KernelContext{})
      : KernelBase(ctx), record_(std::move(record)) {}

  bool HasPreparations(const std::unordered_set<std::string> &) const override {
    return !record_->consume ||
           (ctx_.consumable_inputs != nullptr && ctx_.consumable_inputs->contains(record_->source));
  }

  int32_t TuningInputIndex() const noexcept override { return record_->tune ? 0 : -1; }

  core::runtime::KernelTuningKey TuningKey(int32_t element_type) const override {
    if (!record_->tune || element_type == static_cast<int32_t>(DataType::UNDEFINED))
      return {};
    return {
        "preparation_test", "Declarative", "test", element_type, core::symbolic::Device::kCPU, 1};
  }

  void Configure(const core::runtime::KernelTuningParameters &parameters) override {
    record_->configured = parameters.Get<int64_t>("algorithm.threshold");
  }

  void DeclarePreparations(const std::unordered_set<std::string> &,
                           std::vector<core::runtime::KernelPreparation> &preparations) override {
    const size_t first = preparations.size();
    for (int stage : {1, 2}) {
      core::runtime::KernelPreparation preparation;
      preparation.info.source_inputs = {record_->source};
      if (record_->consume && stage == 2) {
        preparation.info.consumed_inputs = {record_->source};
        preparation.sources_consumed = [record = record_] { return record->consume_success; };
      }
      preparation.info.representation = "test";
      if (stage == 2)
        preparation.info.dependencies = {first};
      preparation.estimate_memory = [](const RuntimeContext &) {
        return core::runtime::KernelPreparationMemory{};
      };
      preparation.execute = [record = record_, stage](RuntimeContext &rt) {
        EXPECT_NE(rt.cpu_executor(), nullptr);
        EXPECT_FLOAT_EQ(rt.Get(record->source).AsFloat()[0], 1);
        if (record->tune) {
          EXPECT_EQ(record->configured, 10);
        }
        record->executed.push_back(stage);
        if (record->fail)
          throw std::invalid_argument("preparation failed");
      };
      preparations.push_back(std::move(preparation));
      if (record_->fail_declaration)
        throw std::range_error("preparation declaration failed");
    }
  }

  void Run(RuntimeContext &) override {
    EXPECT_EQ(record_->executed, (std::vector<int>{1, 2}));
    ++record_->runs;
  }

private:
  std::shared_ptr<PreparationRecord> record_;
};

class InstrumentedKernel final : public KernelBase {
public:
  InstrumentedKernel(const NodeProto &node, std::shared_ptr<LifecycleState> state, float scale)
      : KernelBase(core::runtime::KernelContext{}), state_(std::move(state)), scale_(scale),
        id_(state_->kernels.size()) {
    set_node(node);
    state_->kernels.push_back({this, &node, &scale_, scale_, 0, false, {}});
  }

  ~InstrumentedKernel() override { state_->kernels[id_].destroyed = true; }

  void Run(RuntimeContext &rt) override {
    KernelRecord &record = state_->kernels[id_];
    EXPECT_EQ(record.instance, this);
    EXPECT_EQ(record.node, node_);
    EXPECT_EQ(record.parameter, &scale_);
    EXPECT_FLOAT_EQ(record.scale, scale_);
    ++record.runs;
    const Tensor &input = rt.Get(node_->input(0));
    if (input.shape.size() != 2 || input.shape[1] != 20) {
      throw std::invalid_argument("InstrumentedKernel requires shape [N, 20]");
    }
    workspace_.resize(static_cast<size_t>(input.element_count()));
    record.workspace_sizes.push_back(workspace_.size());
    for (size_t i = 0; i < workspace_.size(); ++i) {
      workspace_[i] = input.AsFloat()[i] * scale_;
    }
    rt.Set(node_->output(0),
           Tensor::FromFloat(node_->output(0), input.shape, workspace_, rt.allocator()));
  }

private:
  std::shared_ptr<LifecycleState> state_;
  const float scale_;
  const size_t id_;
  std::vector<float> workspace_;
};

NodeKernelFn MakeFactory(const std::shared_ptr<LifecycleState> &state, float multiplier = 1) {
  // Global dispatch entries outlive tests; they must not retain test state.
  return [weak = std::weak_ptr<LifecycleState>(state),
          multiplier](const NodeProto &node, RuntimeContext &, const KernelContext &) {
    auto current = weak.lock();
    if (!current) {
      throw std::logic_error("Lifecycle test registration is no longer active");
    }
    ++current->factory_calls;
    ++current->attribute_reads;
    return std::make_unique<InstrumentedKernel>(node, current, node.attribute(0).f() * multiplier);
  };
}

NodeProto MakeScaleNode(const std::string &domain, const std::string &output, float scale = 2) {
  NodeProto node;
  node.set_domain(domain);
  node.set_op_type("Scale");
  node.add_input("x");
  node.add_output(output);
  auto *attr = node.add_attribute();
  attr->set_name("scale");
  attr->set_type(AttributeProto::AttributeType::FLOAT);
  attr->set_f(scale);
  return node;
}

GraphProto MakeGraph(const std::string &domain, bool two_nodes = false) {
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  graph.ref_node().push_back(MakeScaleNode(domain, "y"));
  if (two_nodes) {
    graph.add_output()->set_name("z");
    graph.ref_node().push_back(MakeScaleNode(domain, "z", 3));
  }
  return graph;
}

Tensor MakeInput(int64_t rows, float value = 4, int64_t columns = 20) {
  return Tensor::FromFloat("x", {rows, columns},
                           std::vector<float>(static_cast<size_t>(rows * columns), value));
}

ModelProto MakeGemmModel(bool overridable_weight) {
  onnx_kernels::RegisterKernelFunctions();
  ModelProto model;
  model.add_opset_import()->set_version(13);
  GraphProto *graph = model.mutable_graph();
  graph->add_input()->set_name("A");
  if (overridable_weight) {
    graph->add_input()->set_name("B");
  }
  graph->add_output()->set_name("Y");
  TensorProto *weight = graph->add_initializer();
  weight->set_name("B");
  weight->set_data_type(TensorProto::DataType::FLOAT);
  weight->add_dims(3);
  weight->add_dims(2);
  const std::vector<float> values{1, 2, 3, 4, 5, 6};
  weight->set_raw_data(values.data(), values.size() * sizeof(float));
  NodeProto *gemm = graph->add_node();
  gemm->set_op_type("Gemm");
  gemm->add_input("A");
  gemm->add_input("B");
  gemm->add_output("Y");
  return model;
}

ModelProto MakeManyGemmModel(size_t count) {
  onnx_kernels::RegisterKernelFunctions();
  ModelProto model;
  model.add_opset_import()->set_version(13);
  GraphProto *graph = model.mutable_graph();
  graph->add_input()->set_name("A");
  for (size_t i = 0; i < count; ++i) {
    const std::string suffix = std::to_string(i);
    graph->add_output()->set_name("Y" + suffix);
    TensorProto *weight = graph->add_initializer();
    weight->set_name("B" + suffix);
    weight->set_data_type(TensorProto::DataType::FLOAT);
    weight->add_dims(3);
    weight->add_dims(2);
    const std::vector<float> values(6, static_cast<float>(i + 1));
    weight->set_raw_data(values.data(), values.size() * sizeof(float));
    NodeProto *gemm = graph->add_node();
    gemm->set_op_type("Gemm");
    gemm->add_input("A");
    gemm->add_input(weight->name());
    gemm->add_output("Y" + suffix);
  }
  return model;
}

void Feed(RuntimeContext &rt, int64_t rows, float value = 4, int64_t columns = 20) {
  rt.Remove("y");
  rt.Remove("z");
  rt.Put("x", MakeInput(rows, value, columns));
}

void ExpectOutput(const Tensor &output, int64_t rows, float value) {
  ASSERT_EQ(output.shape.size(), 2u);
  EXPECT_EQ(output.shape[0], rows);
  EXPECT_EQ(output.shape[1], 20);
  ASSERT_EQ(output.element_count(), rows * 20);
  for (int64_t i = 0; i < output.element_count(); ++i) {
    EXPECT_FLOAT_EQ(output.AsFloat()[i], value);
  }
}

class KernelLifecycle : public testing::TestWithParam<bool> {
protected:
  std::string Domain() const {
    return std::string("test.onnxlight.lifecycle.") +
           testing::UnitTest::GetInstance()->current_test_info()->name() +
           (GetParam() ? ".local" : ".global");
  }

  bool Register(RuntimeContext &rt, const std::string &domain, NodeKernelFn factory,
                bool overwrite = true) {
    if (GetParam()) {
      return rt.RegisterKernelFn(domain, "Scale", core::symbolic::Device::kCPU, std::move(factory),
                                 overwrite);
    }
    return core::runtime::RegisterKernelFn(domain, "Scale", core::symbolic::Device::kCPU,
                                           std::move(factory), overwrite);
  }
};

TEST_P(KernelLifecycle, RetainsPerNodeStateAcrossShapesAndIndependentSessions) {
  const auto state = std::make_shared<LifecycleState>();
  const GraphProto graph = MakeGraph(Domain(), true);
  {
    RuntimeContext first(core::runtime::KernelContext(core::backend_test::DefaultOpset(18)));
    RuntimeContext second(core::runtime::KernelContext(core::backend_test::DefaultOpset(18)));
    ASSERT_TRUE(Register(first, Domain(), MakeFactory(state)));
    ASSERT_TRUE(Register(second, Domain(), MakeFactory(state)));
    RuntimeSession first_session(first.GetExecutionPlan(graph));
    EXPECT_EQ(state->factory_calls, 0);
    for (int64_t rows : {1, 100, 10}) {
      Feed(first, rows);
      first_session.Run(first);
      ExpectOutput(first.Get("y"), rows, 8);
      ExpectOutput(first.Get("z"), rows, 12);
      EXPECT_EQ(state->factory_calls, 2);
      EXPECT_EQ(state->attribute_reads, 2);
    }
    {
      RuntimeSession second_session(second.GetExecutionPlan(graph));
      Feed(second, 100, 7);
      second_session.Run(second);
      ExpectOutput(second.Get("y"), 100, 14);
      ExpectOutput(second.Get("z"), 100, 21);
      ASSERT_EQ(state->kernels.size(), 4u);
      for (size_t i = 0; i < state->kernels.size(); ++i) {
        EXPECT_EQ(state->kernels[i].node, &graph.node(i % 2));
        EXPECT_FALSE(state->kernels[i].destroyed);
        for (size_t j = 0; j < i; ++j) {
          EXPECT_NE(state->kernels[i].instance, state->kernels[j].instance);
          EXPECT_NE(state->kernels[i].parameter, state->kernels[j].parameter);
        }
      }
      Feed(first, 1, 5);
      first_session.Run(first);
      ExpectOutput(first.Get("y"), 1, 10);
      EXPECT_EQ(state->kernels[0].runs, 4);
      EXPECT_EQ(state->kernels[2].runs, 1);
    }
    EXPECT_FALSE(state->kernels[0].destroyed);
    EXPECT_FALSE(state->kernels[1].destroyed);
    EXPECT_TRUE(state->kernels[2].destroyed);
    EXPECT_TRUE(state->kernels[3].destroyed);
    EXPECT_EQ(state->kernels[0].workspace_sizes, (std::vector<size_t>{20, 2000, 200, 20}));
    EXPECT_EQ(state->kernels[1].workspace_sizes, (std::vector<size_t>{20, 2000, 200, 20}));
    EXPECT_EQ(state->attribute_reads, 4);
  }
  for (const auto &record : state->kernels) {
    EXPECT_TRUE(record.destroyed);
  }
}

TEST_P(KernelLifecycle, ReplacementOnlyAffectsFutureResolutions) {
  const auto original = std::make_shared<LifecycleState>();
  const auto replacement = std::make_shared<LifecycleState>();
  const GraphProto graph = MakeGraph(Domain());
  RuntimeContext rt(core::runtime::KernelContext(core::backend_test::DefaultOpset(18)));
  ASSERT_TRUE(Register(rt, Domain(), MakeFactory(original)));
  RuntimeSession existing(rt.GetExecutionPlan(graph));
  Feed(rt, 1);
  existing.Run(rt);
  ASSERT_FALSE(Register(rt, Domain(), MakeFactory(replacement, 10), false));
  {
    RuntimeSession unchanged(rt.GetExecutionPlan(graph));
    Feed(rt, 100);
    unchanged.Run(rt);
    ExpectOutput(rt.Get("y"), 100, 8);
    EXPECT_EQ(original->factory_calls, 2);
    EXPECT_EQ(replacement->factory_calls, 0);
  }
  ASSERT_TRUE(Register(rt, Domain(), MakeFactory(replacement, 10)));
  Feed(rt, 10);
  existing.Run(rt);
  ExpectOutput(rt.Get("y"), 10, 8);
  EXPECT_EQ(original->factory_calls, 2);
  EXPECT_EQ(replacement->factory_calls, 0);
  RuntimeSession future(rt.GetExecutionPlan(graph));
  Feed(rt, 1);
  future.Run(rt);
  ExpectOutput(rt.Get("y"), 1, 80);
  EXPECT_EQ(replacement->factory_calls, 1);
  EXPECT_FALSE(original->kernels[0].destroyed);
}

TEST_P(KernelLifecycle, UnsupportedShapeDoesNotReconstructKernel) {
  const auto state = std::make_shared<LifecycleState>();
  const GraphProto graph = MakeGraph(Domain());
  RuntimeContext rt(core::runtime::KernelContext(core::backend_test::DefaultOpset(18)));
  ASSERT_TRUE(Register(rt, Domain(), MakeFactory(state)));
  RuntimeSession session(rt.GetExecutionPlan(graph));
  Feed(rt, 1);
  session.Run(rt);
  Feed(rt, 100, 4, 19);
  EXPECT_THROW(session.Run(rt), std::invalid_argument);
  EXPECT_FALSE(rt.Has("y"));
  EXPECT_EQ(state->factory_calls, 1);
  Feed(rt, 10, 5);
  session.Run(rt);
  ExpectOutput(rt.Get("y"), 10, 10);
  ASSERT_EQ(state->kernels.size(), 1u);
  EXPECT_EQ(state->kernels[0].runs, 3);
  EXPECT_EQ(state->kernels[0].workspace_sizes, (std::vector<size_t>{20, 200}));
  EXPECT_EQ(state->attribute_reads, 1);
}

TEST(KernelLifecycle, RuntimeSessionPreparesImmutableGemmWeightOnce) {
  const ModelProto model = MakeGemmModel(false);
  RuntimeSession session(model);
  RuntimeContext rt(core::runtime::KernelContext(core::backend_test::DefaultOpset(13)));
  rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));

  session.Run(rt);
  EXPECT_EQ(session.prepared_bytes(), 6 * sizeof(float));
  EXPECT_EQ(std::vector<float>(rt.Get("Y").AsFloat(), rt.Get("Y").AsFloat() + 2),
            (std::vector<float>{22, 28}));

  rt.Remove("Y");
  rt.Put("A", Tensor::FromFloat("A", {1, 3}, {2, 1, 0}));
  session.Run(rt);
  EXPECT_EQ(session.prepared_bytes(), 6 * sizeof(float));
  EXPECT_EQ(std::vector<float>(rt.Get("Y").AsFloat(), rt.Get("Y").AsFloat() + 2),
            (std::vector<float>{5, 8}));
}

TEST(KernelLifecycle, GemmDeclarationDoesNotReadOrSeedUnloadedPayload) {
  ModelProto model = MakeGemmModel(false);
  auto *weight = model.mutable_graph()->mutable_initializer(0);
  weight->clear_raw_data();
  weight->set_data_location(TensorProto::EXTERNAL);
  RuntimeSession session(model);
  RuntimeContext rt;
  session.DeclarePreparations(rt);
  EXPECT_FALSE(rt.HasValue("B"));
  EXPECT_FALSE(rt.HasValue("Y"));
  EXPECT_EQ(session.prepared_bytes(), 0u);
  ASSERT_EQ(session.pending_preparations().size(), 1u);
  EXPECT_EQ(session.pending_preparations()[0].source_inputs, (std::vector<std::string>{"B"}));
  EXPECT_THROW(session.EstimatePreparationMemory(rt, 0), std::invalid_argument);
  EXPECT_THROW(session.EstimatePreparationMemory(rt, 1), std::invalid_argument);
  session.ExecutePreparations(rt);
  session.Prepare(rt);
  EXPECT_FALSE(rt.HasValue("B"));
  EXPECT_EQ(session.pending_preparations().size(), 1u);

  rt.Put("B", Tensor::FromFloat("B", {3, 2}, {1, 2, 3, 4, 5, 6}));
  session.ExecutePreparations(rt);
  EXPECT_TRUE(session.pending_preparations().empty());
  EXPECT_EQ(session.prepared_bytes(), 6 * sizeof(float));
  EXPECT_FALSE(rt.HasValue("Y"));
}

TEST(KernelLifecycle, PreparationDiagnosticsOutliveSessionWithoutExecutableBorrows) {
  const ModelProto model = MakeGemmModel(false);
  std::vector<core::runtime::KernelPreparationInfo> pending;
  {
    RuntimeContext rt;
    RuntimeSession session(model);
    session.DeclarePreparations(rt);
    pending = session.pending_preparations();
  }
  ASSERT_EQ(pending.size(), 1u);
  EXPECT_EQ(pending[0].index, 0u);
  EXPECT_EQ(pending[0].source_inputs, (std::vector<std::string>{"B"}));
  EXPECT_EQ(pending[0].representation, "Gemm:B:column-major-k-v1");
}

TEST(KernelLifecycle, ExplicitGemmPreparationMatchesLazyExecutionWithoutFakeFeeds) {
  const ModelProto model = MakeGemmModel(false);
  RuntimeSession explicit_session(model);
  RuntimeSession lazy_session(model);
  RuntimeContext explicit_rt;
  RuntimeContext lazy_rt;
  explicit_session.Prepare(explicit_rt);
  EXPECT_FALSE(explicit_rt.HasValue("A"));
  EXPECT_FALSE(explicit_rt.HasValue("Y"));
  EXPECT_TRUE(explicit_session.pending_preparations().empty());
  EXPECT_EQ(explicit_session.prepared_bytes(), 6 * sizeof(float));
  explicit_session.Prepare(explicit_rt);
  EXPECT_EQ(explicit_session.prepared_bytes(), 6 * sizeof(float));
  explicit_rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
  lazy_rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
  explicit_session.Run(explicit_rt);
  lazy_session.Run(lazy_rt);
  EXPECT_EQ(std::memcmp(explicit_rt.Get("Y").bytes(), lazy_rt.Get("Y").bytes(),
                        explicit_rt.Get("Y").size_bytes()),
            0);
}

TEST(KernelLifecycle, GemmPreparationDefersWhenPeakMemoryCannotBeAdmitted) {
  const ModelProto model = MakeGemmModel(false);
  RuntimeSession session(model);
  RuntimeContext rt;
  session.DeclarePreparations(rt);
  rt.Put("B", Tensor::FromFloat("B", {3, 2}, {1, 2, 3, 4, 5, 6}));
  const std::string sources[] = {"B"};
  session.ExecutePreparations(rt, 12 * sizeof(float) - 1, sources);
  EXPECT_EQ(session.prepared_bytes(), 0u);
  ASSERT_EQ(session.pending_preparations().size(), 1u);
  const auto memory =
      session.EstimatePreparationMemory(rt, session.pending_preparations()[0].index);
  EXPECT_EQ(memory.source_bytes, 6 * sizeof(float));
  EXPECT_EQ(memory.temporary_bytes, 0u);
  EXPECT_EQ(memory.prepared_bytes, 6 * sizeof(float));
  session.ExecutePreparations(rt, 12 * sizeof(float), {});
  EXPECT_TRUE(session.pending_preparations().empty());
}

TEST(KernelLifecycle, GemmPreparationFailureIsStickyAndDoesNotPublishOutput) {
  const ModelProto model = MakeGemmModel(false);
  RuntimeSession session(model);
  RuntimeContext rt;
  session.DeclarePreparations(rt);
  rt.Put("B", Tensor("B", DataType::FLOAT, {3, 2}, std::vector<uint8_t>(1)));
  EXPECT_THROW(session.ExecutePreparations(rt), std::invalid_argument);
  EXPECT_EQ(session.prepared_bytes(), 0u);
  EXPECT_EQ(session.value_store_owner()->slot_count(), 0u);
  rt.Put("B", Tensor::FromFloat("B", {3, 2}, {1, 2, 3, 4, 5, 6}));
  rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
  EXPECT_THROW(session.ExecutePreparations(rt), std::invalid_argument);
  EXPECT_THROW(session.Prepare(rt), std::invalid_argument);
  EXPECT_THROW(session.Run(rt), std::invalid_argument);
  EXPECT_FALSE(rt.HasValue("Y"));
}

TEST(KernelLifecycle, PendingPreparationsRethrowsPartialDeclarationFailure) {
  const ModelProto model = MakeGemmModel(false);
  RuntimeSession session(model);
  RuntimeContext rt;
  const auto record = std::make_shared<PreparationRecord>();
  record->fail_declaration = true;
  ASSERT_TRUE(
      rt.RegisterKernelFn("ai.onnx", "Gemm", core::symbolic::Device::kCPU,
                          [record](const NodeProto &, RuntimeContext &, const KernelContext &) {
                            return std::make_unique<DeclarativeKernel>(record);
                          }));
  EXPECT_THROW(session.DeclarePreparations(rt), std::range_error);
  try {
    session.pending_preparations();
    FAIL() << "Expected the saved declaration failure";
  } catch (const std::range_error &error) {
    EXPECT_STREQ(error.what(), "preparation declaration failed");
  }
  EXPECT_TRUE(record->executed.empty());
  EXPECT_EQ(record->runs, 0);
}

TEST(KernelLifecycle, DeclarativeWorkHonorsDependenciesAndStickyExecutionFailures) {
  for (const bool fail : {false, true}) {
    const ModelProto model = MakeGemmModel(false);
    RuntimeSession session(model);
    RuntimeContext rt;
    const auto record = std::make_shared<PreparationRecord>();
    record->fail = fail;
    ASSERT_TRUE(
        rt.RegisterKernelFn("ai.onnx", "Gemm", core::symbolic::Device::kCPU,
                            [record](const NodeProto &, RuntimeContext &, const KernelContext &) {
                              return std::make_unique<DeclarativeKernel>(record);
                            }));
    session.DeclarePreparations(rt);
    ASSERT_EQ(session.pending_preparations().size(), 2u);
    EXPECT_TRUE(record->executed.empty());
    session.ExecutePreparations(rt);
    EXPECT_TRUE(record->executed.empty());
    rt.Put("B", Tensor::FromFloat("B", {3, 2}, {1, 2, 3, 4, 5, 6}));
    if (fail) {
      EXPECT_THROW(session.ExecutePreparations(rt), std::invalid_argument);
      EXPECT_THROW(session.ExecutePreparations(rt), std::invalid_argument);
      EXPECT_THROW(session.Run(rt), std::invalid_argument);
      EXPECT_EQ(record->executed, (std::vector<int>{1}));
      EXPECT_EQ(session.pending_preparations().size(), 2u);
    } else {
      session.ExecutePreparations(rt);
      session.ExecutePreparations(rt);
      EXPECT_EQ(record->executed, (std::vector<int>{1, 2}));
      EXPECT_TRUE(session.pending_preparations().empty());
    }
    EXPECT_EQ(record->runs, 0);
  }
}

TEST(KernelLifecycle, PreexistingGemmWeightIsNotImplicitlyImmutable) {
  const ModelProto model = MakeGemmModel(false);
  RuntimeSession session(model);
  RuntimeContext rt;
  rt.Put("B", Tensor::FromFloat("B", {3, 2}, {1, 2, 3, 4, 5, 6}));
  session.Prepare(rt);
  EXPECT_TRUE(session.pending_preparations().empty());
  EXPECT_EQ(session.prepared_bytes(), 0u);
  rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
  session.Run(rt);
  rt.Put("B", Tensor::FromFloat("B", {3, 2}, {0, 0, 0, 0, 0, 0}));
  session.Run(rt);
  EXPECT_EQ(rt.Get("Y").AsFloat()[0], 0);
  EXPECT_EQ(rt.Get("Y").AsFloat()[1], 0);
}

TEST(KernelLifecycle, ConsumedPreparationSourcesRespectOwnershipAndOtherReaders) {
  for (int scenario = 0; scenario < 8; ++scenario) {
    SCOPED_TRACE(scenario);
    bool released = false;
    ModelProto model = MakeGemmModel(scenario == 2);
    auto &graph = model.ref_graph();
    auto &weight = graph.ref_initializer()[0];
    weight.attach_raw_data_deleter([&] { released = true; });
    if (scenario == 3) {
      auto *node = graph.add_node();
      node->set_op_type("Gemm");
      node->add_input("A");
      node->add_input("B");
      node->add_output("Z");
      graph.add_output()->set_name("Z");
    }
    if (scenario == 4)
      graph.add_output()->set_name("B");
    if (scenario == 7) {
      // A view rebuilds its blocks from the weight whenever the session binds another context.
      ViewProto &view = *graph.add_extended_initializer()->mutable_view();
      view.set_name("table");
      view.set_num_rows(2);
      ViewBlockProto &block = *view.add_blocks();
      for (const char *name : {"a", "b", "c"})
        block.add_column_names(name);
      block.mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
      block.set_initializer("B");
    }
    RuntimeContext rt;
    auto record = std::make_shared<PreparationRecord>();
    record->consume = true;
    record->consume_success = scenario != 5;
    record->fail = scenario == 6;
    ASSERT_TRUE(rt.RegisterKernelFn(
        "ai.onnx", "Gemm", core::symbolic::Device::kCPU,
        [record](const NodeProto &, RuntimeContext &, const KernelContext &ctx) {
          return std::make_unique<DeclarativeKernel>(record, ctx);
        }));
    if (scenario == 1) {
      const ModelProto &borrowed = model;
      const core::runtime::RuntimeSessionOptions options{.consume_initializers = true};
      EXPECT_THROW(RuntimeSession(borrowed, options), std::invalid_argument);
    }
    RuntimeSession session(
        model, core::runtime::RuntimeSessionOptions{.consume_initializers = scenario != 1});
    if (scenario == 6) {
      EXPECT_THROW(session.Prepare(rt), std::invalid_argument);
    } else {
      session.Prepare(rt);
    }
    const bool consumed = scenario == 0;
    EXPECT_EQ(released, consumed);
    EXPECT_EQ(session.consumed_initializer_bytes(), consumed ? 6 * sizeof(float) : 0U);
    EXPECT_EQ(weight.raw_data().size(), consumed ? 0U : 6 * sizeof(float));
    if (consumed) {
      EXPECT_EQ(record->executed, (std::vector<int>{1, 2}));
      EXPECT_FALSE(rt.HasValue("B"));
      rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
      session.Run(rt);
      session.Run(rt);
      EXPECT_FALSE(rt.HasValue("B"));
    }
  }
}

TEST(KernelLifecycle, ConsumedSourcesStillRejectDeclaredShapeMismatch) {
  for (bool consume : {false, true}) {
    for (bool check_shapes : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "consume=" << consume << ", check_shapes=" << check_shapes);
      ModelProto model = MakeGemmModel(false);
      auto *weight_info = model.ref_graph().add_value_info();
      weight_info->set_name("B");
      auto *weight_type = weight_info->mutable_type()->mutable_tensor_type();
      weight_type->set_elem_type(TensorProto::FLOAT);
      weight_type->mutable_shape()->add_dim()->set_dim_value(4);
      weight_type->mutable_shape()->add_dim()->set_dim_value(2);
      RuntimeContext rt;
      const auto record = std::make_shared<PreparationRecord>();
      record->consume = consume;
      ASSERT_TRUE(rt.RegisterKernelFn(
          "ai.onnx", "Gemm", core::symbolic::Device::kCPU,
          [record](const NodeProto &, RuntimeContext &, const KernelContext &ctx) {
            return std::make_unique<DeclarativeKernel>(record, ctx);
          }));
      RuntimeSession session(model, core::runtime::RuntimeSessionOptions{
                                        .check_shapes = check_shapes,
                                        .consume_initializers = consume,
                                    });
      session.Prepare(rt);
      EXPECT_EQ(model.graph().initializer(0).raw_data().empty(), consume);
      rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
      for (size_t run = 0; run < 2; ++run) {
        if (check_shapes) {
          EXPECT_THROW(session.Run(rt), std::invalid_argument);
          EXPECT_EQ(record->runs, 0);
        } else {
          EXPECT_NO_THROW(session.Run(rt));
        }
      }
    }
  }
}

TEST(KernelLifecycle, ConsumedSourcesBindSymbolicDimensionsOnEveryRun) {
  for (bool consume : {false, true}) {
    SCOPED_TRACE(consume);
    ModelProto model = MakeGemmModel(false);
    auto *input_type = model.ref_graph().mutable_input(0)->mutable_type()->mutable_tensor_type();
    input_type->set_elem_type(TensorProto::FLOAT);
    input_type->mutable_shape()->add_dim()->set_dim_value(1);
    input_type->mutable_shape()->add_dim()->set_dim_param("K");
    auto *weight_info = model.ref_graph().add_value_info();
    weight_info->set_name("B");
    auto *weight_type = weight_info->mutable_type()->mutable_tensor_type();
    weight_type->set_elem_type(TensorProto::FLOAT);
    weight_type->mutable_shape()->add_dim()->set_dim_param("K");
    weight_type->mutable_shape()->add_dim()->set_dim_value(2);
    RuntimeContext rt;
    const auto record = std::make_shared<PreparationRecord>();
    record->consume = consume;
    ASSERT_TRUE(rt.RegisterKernelFn(
        "ai.onnx", "Gemm", core::symbolic::Device::kCPU,
        [record](const NodeProto &, RuntimeContext &, const KernelContext &ctx) {
          return std::make_unique<DeclarativeKernel>(record, ctx);
        }));
    RuntimeSession session(model, core::runtime::RuntimeSessionOptions{
                                      .check_shapes = true,
                                      .consume_initializers = consume,
                                  });
    session.Prepare(rt);
    for (int64_t columns : {3, 4, 3}) {
      rt.Put("A", Tensor::FromFloat("A", {1, columns}, std::vector<float>(columns, 1)));
      if (columns == 4)
        EXPECT_THROW(session.Run(rt), std::invalid_argument);
      else
        EXPECT_NO_THROW(session.Run(rt));
    }
    EXPECT_EQ(record->runs, 2);
    EXPECT_EQ(model.graph().initializer(0).raw_data().empty(), consume);
  }
}

TEST(KernelLifecycle, SharedSourcePreparationsRemainReusableAtScale) {
  for (bool consume : {false, true}) {
    SCOPED_TRACE(consume);
    ModelProto model = MakeGemmModel(false);
    auto &graph = model.ref_graph();
    const auto original = graph.node(0);
    graph.ref_node().clear();
    graph.ref_output().clear();
    constexpr size_t count = 1024;
    for (size_t index = 0; index < count; ++index) {
      auto *node = graph.add_node();
      *node = original;
      node->ref_output()[0] = "Y" + std::to_string(index);
      graph.add_output()->set_name(node->output(0));
    }
    RuntimeContext rt;
    const auto record = std::make_shared<PreparationRecord>();
    ASSERT_TRUE(rt.RegisterKernelFn(
        "ai.onnx", "Gemm", core::symbolic::Device::kCPU,
        [record](const NodeProto &, RuntimeContext &, const KernelContext &ctx) {
          return std::make_unique<DeclarativeKernel>(record, ctx);
        }));
    RuntimeSession session(model,
                           core::runtime::RuntimeSessionOptions{.consume_initializers = consume});
    session.Prepare(rt);
    EXPECT_EQ(record->executed.size(), 2 * count);
    EXPECT_EQ(session.consumed_initializer_bytes(), 0u);
    EXPECT_TRUE(rt.HasValue("B"));
    EXPECT_EQ(graph.initializer(0).raw_data().size(), 6 * sizeof(float));
    EXPECT_TRUE(session.pending_preparations().empty());
  }
}

TEST(KernelLifecycle, PreparationWaitsForRuntimeTuningBeforeExecuting) {
  const ModelProto model = MakeGemmModel(false);
  RuntimeContext rt;
  const auto record = std::make_shared<PreparationRecord>();
  record->tune = true;
  DeclarativeKernel prototype(record);
  const auto key = prototype.TuningKey(static_cast<int32_t>(DataType::FLOAT));
  core::runtime::RegisterKernelTuningSchema(core::runtime::KernelTuningSchema(
      core::runtime::KernelTuningParameters{key, {{"algorithm.threshold", int64_t{10}}}}));
  ASSERT_TRUE(
      rt.RegisterKernelFn("ai.onnx", "Gemm", core::symbolic::Device::kCPU,
                          [record](const NodeProto &, RuntimeContext &, const KernelContext &) {
                            return std::make_unique<DeclarativeKernel>(record);
                          }));
  RuntimeSession session(model);
  session.Prepare(rt);
  EXPECT_TRUE(record->executed.empty());
  EXPECT_EQ(record->configured, -1);
  ASSERT_EQ(session.pending_preparations().size(), 2u);
  EXPECT_TRUE(session.pending_preparations()[0].awaits_runtime_tuning);
  rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
  session.Run(rt);
  EXPECT_EQ(record->configured, 10);
  EXPECT_EQ(record->executed, (std::vector<int>{1, 2}));
  EXPECT_EQ(record->runs, 1);
  EXPECT_TRUE(session.pending_preparations().empty());
}

TEST(KernelLifecycle, PreparationWaitsForIntermediateBeforeItsConsumerOnly) {
  ModelProto model = MakeGemmModel(false);
  NodeProto producer;
  producer.set_op_type("Identity");
  producer.add_input("B");
  producer.add_output("ready_B");
  model.ref_graph().ref_node().push_back(producer);
  std::swap(model.ref_graph().ref_node()[0], model.ref_graph().ref_node()[1]);
  model.ref_graph().ref_node()[1].ref_input()[1] = "ready_B";
  RuntimeContext rt;
  const auto record = std::make_shared<PreparationRecord>();
  record->source = "ready_B";
  ASSERT_TRUE(
      rt.RegisterKernelFn("ai.onnx", "Gemm", core::symbolic::Device::kCPU,
                          [record](const NodeProto &, RuntimeContext &, const KernelContext &) {
                            return std::make_unique<DeclarativeKernel>(record);
                          }));
  RuntimeSession session(model);
  rt.Put("ready_B", Tensor::FromFloat("ready_B", {3, 2}, {99, 99, 99, 99, 99, 99}));
  session.Prepare(rt);
  EXPECT_TRUE(record->executed.empty());
  EXPECT_EQ(session.pending_preparations().size(), 2u);
  rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
  session.Run(rt);
  EXPECT_EQ(record->executed, (std::vector<int>{1, 2}));
  EXPECT_EQ(record->runs, 1);
  EXPECT_TRUE(session.pending_preparations().empty());
  rt.Remove("ready_B");
  session.Run(rt);
  EXPECT_EQ(record->executed, (std::vector<int>{1, 2}));
  EXPECT_EQ(record->runs, 2);
}

TEST(KernelLifecycle, MissingPreparationSourceRejectsBeforeConsumerRuns) {
  const ModelProto model = MakeGemmModel(false);
  RuntimeContext rt;
  const auto record = std::make_shared<PreparationRecord>();
  record->source = "unavailable";
  ASSERT_TRUE(
      rt.RegisterKernelFn("ai.onnx", "Gemm", core::symbolic::Device::kCPU,
                          [record](const NodeProto &, RuntimeContext &, const KernelContext &) {
                            return std::make_unique<DeclarativeKernel>(record);
                          }));
  RuntimeSession session(model);
  session.Prepare(rt);
  rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
  EXPECT_THROW(session.Run(rt), std::invalid_argument);
  EXPECT_EQ(record->runs, 0);
  EXPECT_TRUE(record->executed.empty());
}

TEST(KernelLifecycle, RepeatedPreparationInstallsSessionStoreOnNewContext) {
  const ModelProto model = MakeGemmModel(false);
  RuntimeSession session(model);
  RuntimeContext first;
  session.Prepare(first);
  RuntimeContext second;
  session.Prepare(second);
  EXPECT_EQ(second.value_store_owner(), session.value_store_owner());
  EXPECT_EQ(session.prepared_bytes(), 6 * sizeof(float));
}

TEST(KernelLifecycle, ExplicitPreparationDoesNotFreezeDefaultedGraphInput) {
  const ModelProto model = MakeGemmModel(true);
  RuntimeSession session(model);
  RuntimeContext rt;
  session.Prepare(rt);
  EXPECT_EQ(session.prepared_bytes(), 0u);
  rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
  session.Run(rt);
  EXPECT_FLOAT_EQ(rt.Get("Y").AsFloat()[0], 22);
  rt.Put("B", Tensor::FromFloat("B", {3, 2}, {2, 2, 2, 2, 2, 2}));
  session.Run(rt);
  EXPECT_FLOAT_EQ(rt.Get("Y").AsFloat()[0], 12);
  EXPECT_FLOAT_EQ(rt.Get("Y").AsFloat()[1], 12);
  EXPECT_EQ(session.prepared_bytes(), 0u);
}

TEST(KernelLifecycle, ExplicitGemmPreparationsReuseSharedValueStore) {
  const ModelProto model = MakeGemmModel(false);
  core::runtime::RuntimeSessionOptions options;
  options.value_store = std::make_shared<core::runtime::ValueStore>();
  RuntimeSession first(model, options);
  RuntimeSession second(model, options);
  RuntimeContext first_rt;
  RuntimeContext second_rt;
  first.Prepare(first_rt);
  second.Prepare(second_rt);
  EXPECT_EQ(first.prepared_bytes(), 6 * sizeof(float));
  EXPECT_EQ(second.prepared_bytes(), first.prepared_bytes());
  EXPECT_EQ(options.value_store->slot_count(), 1u);
}

TEST(KernelLifecycle, DirectGemmPreparationRejectsMalformedStorageBeforeHashing) {
  onnx_kernels::kernel::Gemm gemm(KernelContext{});
  core::runtime::ValueStore store;
  EXPECT_THROW(gemm.PrepareConstantB(Tensor("B", DataType::FLOAT, {-1, 2}, {}), 0, store),
               std::invalid_argument);
  EXPECT_THROW(gemm.PrepareConstantB(Tensor("B", DataType::FLOAT, {3, 2}, {0}), 0, store),
               std::invalid_argument);
  EXPECT_THROW(
      gemm.PrepareConstantB(
          Tensor("B", DataType::FLOAT, {std::numeric_limits<int64_t>::max(), 2}, {}), 0, store),
      std::invalid_argument);
  EXPECT_EQ(store.slot_count(), 0u);
  EXPECT_TRUE(gemm.PrepareConstantB(Tensor("empty", DataType::FLOAT,
                                           {0, std::numeric_limits<int64_t>::max()}, {}),
                                    0, store)
                  .IsReady());
}

TEST(KernelLifecycle, RuntimeSessionDoesNotPrepareOverridableGemmWeight) {
  const ModelProto model = MakeGemmModel(true);
  RuntimeSession session(model);
  RuntimeContext rt(core::runtime::KernelContext(core::backend_test::DefaultOpset(13)));
  rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
  rt.Put("B", Tensor::FromFloat("B", {3, 2}, {1, 0, 0, 1, 1, 1}));

  session.Run(rt);
  EXPECT_EQ(session.prepared_bytes(), 0u);
  EXPECT_EQ(std::vector<float>(rt.Get("Y").AsFloat(), rt.Get("Y").AsFloat() + 2),
            (std::vector<float>{4, 5}));

  rt.Remove("Y");
  rt.Put("B", Tensor::FromFloat("B", {3, 2}, {2, 0, 0, 2, 0, 0}));
  session.Run(rt);
  EXPECT_EQ(session.prepared_bytes(), 0u);
  EXPECT_EQ(std::vector<float>(rt.Get("Y").AsFloat(), rt.Get("Y").AsFloat() + 2),
            (std::vector<float>{2, 4}));
}

TEST(KernelLifecycle, NestedFunctionPreparesBoundImmutableGemmWeight) {
  for (const bool overridable : {false, true}) {
    ModelProto model = MakeGemmModel(overridable);
    model.mutable_graph()->ref_node().clear();
    model.add_opset_import()->set_domain("test.nested");
    model.mutable_opset_import(1)->set_version(1);
    FunctionProto *inner = model.add_functions();
    inner->set_domain("test.nested");
    inner->set_name("Inner");
    inner->add_input("data");
    inner->add_input("inner_weight");
    inner->add_output("result");
    NodeProto *gemm = inner->add_node();
    gemm->set_op_type("Gemm");
    gemm->add_input("data");
    gemm->add_input("inner_weight");
    gemm->add_output("result");
    FunctionProto *outer = model.add_functions();
    outer->set_domain("test.nested");
    outer->set_name("Outer");
    outer->add_input("x");
    outer->add_input("outer_weight");
    outer->add_output("y");
    NodeProto *inner_call = outer->add_node();
    inner_call->set_domain("test.nested");
    inner_call->set_op_type("Inner");
    inner_call->add_input("x");
    inner_call->add_input("outer_weight");
    inner_call->add_output("y");
    NodeProto *outer_call = model.mutable_graph()->add_node();
    outer_call->set_domain("test.nested");
    outer_call->set_op_type("Outer");
    outer_call->add_input("A");
    outer_call->add_input("B");
    outer_call->add_output("Y");

    RuntimeSession session(model);
    RuntimeContext rt(core::runtime::KernelContext(core::backend_test::DefaultOpset(13)));
    core::runtime::RegisterModelFunctions(model, rt);
    session.Prepare(rt);
    EXPECT_EQ(session.prepared_bytes(), 0u);
    rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
    if (overridable)
      rt.Put("B", Tensor::FromFloat("B", {3, 2}, {1, 2, 3, 4, 5, 6}));
    session.Run(rt);
    EXPECT_EQ(rt.value_store_owner(), session.value_store_owner());
    EXPECT_EQ(rt.value_store().slot_count(), overridable ? 0u : 1u);
    EXPECT_EQ(rt.value_store().prepared_bytes(), overridable ? 0u : 6 * sizeof(float));
    EXPECT_EQ(std::vector<float>(rt.Get("Y").AsFloat(), rt.Get("Y").AsFloat() + 2),
              (std::vector<float>{22, 28}));

    rt.Remove("Y");
    rt.Put("A", Tensor::FromFloat("A", {1, 3}, {2, 1, 0}));
    session.Run(rt);
    EXPECT_EQ(rt.value_store().slot_count(), overridable ? 0u : 1u);
    EXPECT_EQ(std::vector<float>(rt.Get("Y").AsFloat(), rt.Get("Y").AsFloat() + 2),
              (std::vector<float>{5, 8}));
  }
}

TEST(KernelLifecycle, NestedGraphPreparesCapturedImmutableGemmWeight) {
  for (const bool overridable : {false, true}) {
    ModelProto model = MakeGemmModel(overridable);
    model.mutable_graph()->ref_node().clear();
    model.mutable_graph()->add_input()->set_name("cond");
    NodeProto *if_node = model.mutable_graph()->add_node();
    if_node->set_op_type("If");
    if_node->add_input("cond");
    if_node->add_output("Y");
    for (const std::string name : {"then_branch", "else_branch"}) {
      AttributeProto *attr = if_node->add_attribute();
      attr->set_name(name);
      attr->set_type(AttributeProto::AttributeType::GRAPH);
      GraphProto *branch = attr->add_g();
      branch->add_output()->set_name("branch_result");
      NodeProto *gemm = branch->add_node();
      gemm->set_op_type("Gemm");
      gemm->add_input("A");
      gemm->add_input("B");
      gemm->add_output("branch_result");
    }

    RuntimeSession session(model);
    RuntimeContext rt(core::runtime::KernelContext(core::backend_test::DefaultOpset(13)));
    session.Prepare(rt);
    EXPECT_EQ(session.prepared_bytes(), 0u);
    rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
    rt.Put("cond", Tensor::FromBool("cond", {}, {true}));
    if (overridable)
      rt.Put("B", Tensor::FromFloat("B", {3, 2}, {1, 2, 3, 4, 5, 6}));
    session.Run(rt);
    EXPECT_EQ(rt.value_store_owner(), session.value_store_owner());
    EXPECT_EQ(rt.value_store().slot_count(), overridable ? 0u : 1u);
    EXPECT_EQ(rt.value_store().prepared_bytes(), overridable ? 0u : 6 * sizeof(float));
    EXPECT_EQ(std::vector<float>(rt.Get("Y").AsFloat(), rt.Get("Y").AsFloat() + 2),
              (std::vector<float>{22, 28}));
    rt.Remove("Y");
    rt.Put("cond", Tensor::FromBool("cond", {}, {false}));
    session.Run(rt);
    EXPECT_EQ(rt.value_store().slot_count(), overridable ? 0u : 1u);
  }
}

TEST(KernelLifecycle, RuntimeSessionSizesPreparedStorageForAllGemmWeights) {
  constexpr size_t weight_count = 5;
  const ModelProto model = MakeManyGemmModel(weight_count);
  RuntimeSession session(model);
  RuntimeContext rt(core::runtime::KernelContext(core::backend_test::DefaultOpset(13)));
  rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));

  session.Run(rt);

  EXPECT_EQ(session.prepared_bytes(), weight_count * 6 * sizeof(float));
  for (size_t i = 0; i < weight_count; ++i) {
    const Tensor &output = rt.Get("Y" + std::to_string(i));
    EXPECT_FLOAT_EQ(output.AsFloat()[0], 6 * static_cast<float>(i + 1));
    EXPECT_FLOAT_EQ(output.AsFloat()[1], 6 * static_cast<float>(i + 1));
  }
}

TEST(KernelLifecycle, RuntimeSessionDoesNotFreezePreexistingInitializerValue) {
  const ModelProto model = MakeGemmModel(false);
  RuntimeSession session(model);
  RuntimeContext rt(core::runtime::KernelContext(core::backend_test::DefaultOpset(13)));
  rt.Put("A", Tensor::FromFloat("A", {1, 3}, {1, 2, 3}));
  rt.Put("B", Tensor::FromFloat("B", {3, 2}, {1, 0, 0, 1, 1, 1}));

  session.Run(rt);

  EXPECT_EQ(session.prepared_bytes(), 0u);
  EXPECT_EQ(std::vector<float>(rt.Get("Y").AsFloat(), rt.Get("Y").AsFloat() + 2),
            (std::vector<float>{4, 5}));
}

NodeProto MakeIf(const std::string &condition, const GraphProto &then_branch,
                 const GraphProto &else_branch) {
  NodeProto node;
  node.set_op_type("If");
  node.add_input(condition);
  node.add_output("y");
  const std::pair<const char *, const GraphProto *> branches[] = {{"then_branch", &then_branch},
                                                                  {"else_branch", &else_branch}};
  for (const auto &branch : branches) {
    auto *attr = node.add_attribute();
    attr->set_name(branch.first);
    attr->set_type(AttributeProto::AttributeType::GRAPH);
    *attr->add_g() = *branch.second;
  }
  return node;
}

TEST_P(KernelLifecycle, NestedIfInheritsFactoriesAndReusesEachSelectedBranch) {
  const auto state = std::make_shared<LifecycleState>();
  GraphProto then_branch = MakeGraph(Domain());
  then_branch.ref_input().clear();
  GraphProto else_branch;
  else_branch.add_output()->set_name("y");
  else_branch.ref_node().push_back(MakeScaleNode(Domain(), "y", 3));
  GraphProto nested;
  nested.add_output()->set_name("y");
  nested.ref_node().push_back(MakeIf("inner", then_branch, else_branch));
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_input()->set_name("outer");
  graph.add_input()->set_name("inner");
  graph.add_output()->set_name("y");
  graph.ref_node().push_back(MakeIf("outer", nested, else_branch));
  {
    RuntimeContext rt(core::runtime::KernelContext(core::backend_test::DefaultOpset(18)));
    ASSERT_TRUE(Register(rt, Domain(), MakeFactory(state)));
    rt.Set("outer", Tensor::FromBool("outer", {}, {true}));
    RuntimeSession session(rt.GetExecutionPlan(graph));
    int index = 0;
    for (int64_t rows : {1, 100, 10}) {
      Feed(rt, rows);
      const bool take_then = index != 1;
      rt.Put("inner", Tensor::FromBool("inner", {}, {static_cast<uint8_t>(take_then)}));
      session.Run(rt);
      ExpectOutput(rt.Get("y"), rows, take_then ? 8 : 12);
      EXPECT_EQ(state->factory_calls, index == 0 ? 1 : 2);
      ++index;
    }
    ASSERT_EQ(state->kernels.size(), 2u);
    EXPECT_EQ(state->kernels[0].runs, 2);
    EXPECT_EQ(state->kernels[1].runs, 1);
    EXPECT_EQ(state->kernels[0].workspace_sizes, (std::vector<size_t>{20, 200}));
  }
  for (const auto &record : state->kernels) {
    EXPECT_TRUE(record.destroyed);
  }
}

TEST_P(KernelLifecycle, NestedFunctionsInheritFactoriesAndIsolateCallSites) {
  const auto state = std::make_shared<LifecycleState>();
  ModelProto model;
  model.set_ir_version(10);
  model.add_opset_import()->set_version(18);
  auto *inner = model.add_functions();
  inner->set_domain(Domain());
  inner->set_name("Inner");
  inner->add_input("x");
  inner->add_output("y");
  inner->ref_node().push_back(MakeScaleNode(Domain(), "y"));
  auto *outer = model.add_functions();
  outer->set_domain(Domain());
  outer->set_name("Outer");
  outer->add_input("x");
  outer->add_output("y");
  NodeProto call;
  call.set_domain(Domain());
  call.set_op_type("Inner");
  call.add_input("x");
  call.add_output("y");
  outer->ref_node().push_back(call);
  auto *graph = model.add_graph();
  graph->add_input()->set_name("x");
  for (const std::string output : {"y", "z"}) {
    graph->add_output()->set_name(output);
    NodeProto outer_call;
    outer_call.set_domain(Domain());
    outer_call.set_op_type("Outer");
    outer_call.add_input("x");
    outer_call.add_output(output);
    graph->ref_node().push_back(outer_call);
  }
  {
    RuntimeContext rt(core::runtime::KernelContext(core::backend_test::DefaultOpset(18)));
    ASSERT_TRUE(Register(rt, Domain(), MakeFactory(state)));
    core::runtime::RegisterModelFunctions(model, rt);
    RuntimeSession session(rt.GetExecutionPlan(*graph));
    for (int64_t rows : {1, 100, 10}) {
      Feed(rt, rows);
      session.Run(rt);
      ExpectOutput(rt.Get("y"), rows, 8);
      ExpectOutput(rt.Get("z"), rows, 8);
      EXPECT_EQ(state->factory_calls, 2);
    }
    ASSERT_EQ(state->kernels.size(), 2u);
    EXPECT_NE(state->kernels[0].instance, state->kernels[1].instance);
    EXPECT_NE(state->kernels[0].parameter, state->kernels[1].parameter);
    for (const auto &record : state->kernels) {
      EXPECT_EQ(record.runs, 3);
      EXPECT_EQ(record.workspace_sizes, (std::vector<size_t>{20, 2000, 200}));
    }
    EXPECT_EQ(state->attribute_reads, 2);
  }
  for (const auto &record : state->kernels) {
    EXPECT_TRUE(record.destroyed);
  }
}

class GlobalCallbackGuard {
public:
  explicit GlobalCallbackGuard(std::string domain) : domain_(std::move(domain)) {}
  ~GlobalCallbackGuard() { core::runtime::UnregisterGlobalCustomKernel(domain_, "Scale"); }

private:
  std::string domain_;
};

TEST_P(KernelLifecycle, ContextualCallbackReceivesModelOpset) {
  const std::string domain = Domain();
  ModelProto model;
  auto *opset = model.add_opset_import();
  opset->set_domain(domain);
  opset->set_version(7);
  *model.mutable_graph() = MakeGraph(domain);

  int64_t observed_version = 0;
  const core::runtime::OpsetImports *observed_imports = nullptr;
  auto callback = [&](const NodeProto &node, RuntimeContext &rt,
                      const KernelContext &kernel_context) {
    observed_version = kernel_context.opset.version;
    observed_imports = kernel_context.opset_imports;
    const Tensor &input = rt.Get(node.input(0));
    rt.Set(node.output(0),
           Tensor::FromFloat(node.output(0), input.shape,
                             std::vector<float>(static_cast<size_t>(input.element_count()), 7)));
  };

  GlobalCallbackGuard cleanup(domain);
  RuntimeContext rt(core::runtime::KernelContext(core::backend_test::DefaultOpset(18)));
  if (GetParam())
    rt.RegisterCustomKernel(domain, "Scale", callback);
  else
    core::runtime::RegisterGlobalCustomKernel(domain, "Scale", callback);
  RuntimeSession session(model);
  Feed(rt, 1);
  session.Run(rt);

  EXPECT_EQ(observed_version, 7);
  ASSERT_NE(observed_imports, nullptr);
  EXPECT_EQ(observed_imports->at(domain), 7);
  ExpectOutput(rt.Get("y"), 1, 7);
}

TEST_P(KernelLifecycle, CallbackKeepsOriginalNodeAndIndependentMutableCapture) {
  GraphProto graph = MakeGraph(Domain(), true);
  for (auto &node : graph.ref_node()) {
    auto *attr = node.add_attribute();
    attr->set_name("heavy");
    attr->set_type(AttributeProto::AttributeType::STRING);
    attr->set_s(std::string(128 * 1024, 'k'));
  }
  const std::vector<const NodeProto *> nodes{&graph.node(0), &graph.node(1)};
  const std::vector<const char *> payloads{graph.node(0).attribute(1).s().data(),
                                           graph.node(1).attribute(1).s().data()};
  auto callback = [nodes, payloads, calls = 0](const NodeProto &node, RuntimeContext &rt) mutable {
    const size_t index = node.output(0) == "y" ? 0 : 1;
    EXPECT_EQ(&node, nodes[index]);
    EXPECT_EQ(&node.attribute(1), &nodes[index]->attribute(1));
    EXPECT_EQ(node.attribute(1).s().data(), payloads[index]);
    EXPECT_EQ(node.attribute(1).s().size(), 128 * 1024u);
    ++calls;
    const auto &input = rt.Get(node.input(0));
    rt.Set(node.output(0),
           Tensor::FromFloat(node.output(0), input.shape,
                             std::vector<float>(static_cast<size_t>(input.element_count()),
                                                static_cast<float>(calls)),
                             rt.allocator()));
  };
  GlobalCallbackGuard cleanup(Domain());
  RuntimeContext first(core::runtime::KernelContext(core::backend_test::DefaultOpset(18)));
  RuntimeContext second(core::runtime::KernelContext(core::backend_test::DefaultOpset(18)));
  if (GetParam()) {
    first.RegisterCustomKernel(Domain(), "Scale", callback);
    second.RegisterCustomKernel(Domain(), "Scale", callback);
  } else {
    core::runtime::RegisterGlobalCustomKernel(Domain(), "Scale", callback);
  }
  RuntimeSession first_session(first.GetExecutionPlan(graph));
  RuntimeSession second_session(second.GetExecutionPlan(graph));
  int calls = 0;
  for (int64_t rows : {1, 100, 10}) {
    Feed(first, rows);
    first_session.Run(first);
    ++calls;
    ExpectOutput(first.Get("y"), rows, static_cast<float>(calls));
    ExpectOutput(first.Get("z"), rows, static_cast<float>(calls));
  }
  Feed(second, 100);
  second_session.Run(second);
  ExpectOutput(second.Get("y"), 100, 1);
  ExpectOutput(second.Get("z"), 100, 1);
  if (GetParam()) {
    ASSERT_TRUE(first.UnregisterCustomKernel(Domain(), "Scale"));
  } else {
    ASSERT_TRUE(core::runtime::UnregisterGlobalCustomKernel(Domain(), "Scale"));
  }
  Feed(first, 1);
  first_session.Run(first);
  ExpectOutput(first.Get("y"), 1, 4);
  ExpectOutput(first.Get("z"), 1, 4);
  RuntimeSession unresolved(first.GetExecutionPlan(graph));
  Feed(first, 1);
  EXPECT_THROW(unresolved.Run(first), std::invalid_argument);
}

TEST(KernelLifecyclePrecedence, LocalFactoryOverridesGlobalCallbackAndDispatchFactory) {
  const std::string domain = "test.onnxlight.lifecycle.precedence";
  const auto global = std::make_shared<LifecycleState>();
  const auto local = std::make_shared<LifecycleState>();
  const GraphProto graph = MakeGraph(domain);
  GlobalCallbackGuard cleanup(domain);
  ASSERT_TRUE(core::runtime::RegisterKernelFn(domain, "Scale", core::symbolic::Device::kCPU,
                                              MakeFactory(global)));
  core::runtime::RegisterGlobalCustomKernel(
      domain, "Scale", [](const NodeProto &, RuntimeContext &) {
        ADD_FAILURE() << "A context-local factory must take precedence over global callbacks";
      });
  RuntimeContext rt(core::runtime::KernelContext(core::backend_test::DefaultOpset(18)));
  ASSERT_TRUE(
      rt.RegisterKernelFn(domain, "Scale", core::symbolic::Device::kCPU, MakeFactory(local, 5)));
  RuntimeSession session(rt.GetExecutionPlan(graph));
  Feed(rt, 1);
  session.Run(rt);
  ExpectOutput(rt.Get("y"), 1, 40);
  ASSERT_TRUE(core::runtime::UnregisterGlobalCustomKernel(domain, "Scale"));
  Feed(rt, 100);
  session.Run(rt);
  ExpectOutput(rt.Get("y"), 100, 40);
  RuntimeSession fresh(rt.GetExecutionPlan(graph));
  Feed(rt, 10);
  fresh.Run(rt);
  ExpectOutput(rt.Get("y"), 10, 40);
  EXPECT_EQ(global->factory_calls, 0);
  EXPECT_EQ(local->factory_calls, 2);
}

INSTANTIATE_TEST_SUITE_P(GlobalAndLocal, KernelLifecycle, testing::Bool(),
                         [](const testing::TestParamInfo<bool> &info) {
                           return info.param ? "Local" : "Global";
                         });

} // namespace
