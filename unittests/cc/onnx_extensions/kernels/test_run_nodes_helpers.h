// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/compute/raw_buffer_allocator.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_proto/onnx.h"

#include <cstdlib>
#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace Test::run_nodes_test {

using namespace ONNX_LIGHT_NAMESPACE;
using core::runtime::ExecutionPlan;
using core::runtime::RegisterModelFunctions;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeSession;
using core::runtime::TensorFromProto;

inline void AddOpsetImport(ModelProto &model, const std::string &domain, int64_t version) {
  OperatorSetIdProto *opset = model.add_opset_import();
  opset->set_domain(domain);
  opset->set_version(version);
}

class EnvVarGuard {
public:
  explicit EnvVarGuard(const char *name) : name_(name) {
    const char *value = std::getenv(name_.c_str());
    if (value != nullptr) {
      had_value_ = true;
      value_ = value;
    }
  }

  ~EnvVarGuard() {
    if (had_value_) {
#ifdef _WIN32
      _putenv_s(name_.c_str(), value_.c_str());
#else
      setenv(name_.c_str(), value_.c_str(), 1);
#endif
      return;
    }
#ifdef _WIN32
    _putenv_s(name_.c_str(), "");
#else
    unsetenv(name_.c_str());
#endif
  }

  EnvVarGuard(const EnvVarGuard &) = delete;
  EnvVarGuard &operator=(const EnvVarGuard &) = delete;
  EnvVarGuard(EnvVarGuard &&) = delete;
  EnvVarGuard &operator=(EnvVarGuard &&) = delete;

private:
  std::string name_;
  bool had_value_ = false;
  std::string value_;
};

class TempFileCleanupGuard {
public:
  explicit TempFileCleanupGuard(std::filesystem::path path) : path_(std::move(path)) {}

  ~TempFileCleanupGuard() {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }

  TempFileCleanupGuard(const TempFileCleanupGuard &) = delete;
  TempFileCleanupGuard &operator=(const TempFileCleanupGuard &) = delete;
  TempFileCleanupGuard(TempFileCleanupGuard &&) = delete;
  TempFileCleanupGuard &operator=(TempFileCleanupGuard &&) = delete;

private:
  std::filesystem::path path_;
};

// Minimal :cpp:class:`core::runtime::KernelBase` used by the synthetic-op tests: it carries a
// per-run closure so each test can register a
// ``NodeKernelFn`` factory (construction) that returns a kernel whose
// :cpp:func:`Run` (execution) is tracked separately.
class TestLambdaKernel : public core::runtime::KernelBase {
public:
  using Fn = std::function<void(const NodeProto &node, RuntimeContext &rt)>;
  TestLambdaKernel(const NodeProto &node, Fn fn)
      : core::runtime::KernelBase(core::runtime::KernelContext{}), fn_(std::move(fn)) {
    set_node(node);
  }
  void Run(RuntimeContext &rt) override { fn_(*node_, rt); }

private:
  Fn fn_;
};

class CountingAllocator : public core::runtime::RawBufferAllocator {
public:
  explicit CountingAllocator(size_t capacity) : pool_(capacity) {}

  core::runtime::RawBuffer *Allocate(size_t n_bytes) override {
    ++allocate_calls_;
    return pool_.Allocate(n_bytes);
  }

  void Free(core::runtime::RawBuffer *buf) override {
    ++free_calls_;
    pool_.Free(buf);
  }

  size_t TotalAllocatedSize() const override { return pool_.TotalAllocatedSize(); }

  size_t PeakAllocatedSize() const override { return pool_.PeakAllocatedSize(); }

  void ResetPeak() override { pool_.ResetPeak(); }

  size_t allocated_count() const noexcept { return pool_.allocated_count(); }
  size_t allocate_calls() const noexcept { return allocate_calls_; }
  size_t free_calls() const noexcept { return free_calls_; }

private:
  core::runtime::SimpleRawBufferAllocator pool_;
  size_t allocate_calls_ = 0;
  size_t free_calls_ = 0;
};

// Seeds `graph`'s initializers into `rt` (without overriding any name the
// caller already provided) and then runs `graph.node()` by building the
// graph's ExecutionPlan and driving it through a RuntimeSession. This
// mirrors the production `RunGraphNodesViaSession` helper used internally
// by `SubgraphSession` and the control-flow kernels, giving these
// tests the same "build a plan, then run it through a session" flow every
// call site now uses.
inline void RunGraphViaSession(const GraphProto &graph, RuntimeContext &rt) {
  const auto &inits = graph.initializer();
  for (size_t i = 0; i < inits.size(); ++i) {
    const TensorProto &tp = inits[i];
    const std::string init_name = tp.name();
    if (!rt.Has(init_name)) {
      rt.Set(init_name, TensorFromProto(tp), core::runtime::RuntimeEventKind::kInitializer);
    }
  }
  const ExecutionPlan &plan = rt.GetExecutionPlan(graph);
  RuntimeSession session(plan);
  session.Run(rt);
}

// Registers model-local functions and runs the graph with its model imports.
inline void RunModelViaSession(const ModelProto &model, RuntimeContext &rt) {
  RegisterModelFunctions(model, rt);
  RuntimeSession session(model);
  session.Run(rt);
}

// Builds a single-node ``NodeProto`` of type ``op_type`` with the
// requested input and output names.
inline NodeProto MakeNode(const std::string &op_type, const std::vector<std::string> &inputs,
                          const std::vector<std::string> &outputs, const std::string &domain = "") {
  NodeProto node;
  node.set_op_type(op_type);
  if (!domain.empty()) {
    node.set_domain(domain);
  }
  for (const auto &name : inputs) {
    node.add_input(name);
  }
  for (const auto &name : outputs) {
    node.add_output(name);
  }
  return node;
}

// Declares a sequence-typed graph input/output named ``name`` carrying
// ``FLOAT`` tensor elements. Used to build the body subgraph of a Loop
// node whose loop-carried state is sequence-typed.
inline void AddSequenceFloatValueInfo(ValueInfoProto *vi, const std::string &name) {
  vi->set_name(name);
  TypeProto *tp = vi->ref_type().add_sequence_type()->add_elem_type();
  tp->add_tensor_type()->set_elem_type(static_cast<int>(TensorProto::DataType::FLOAT));
}

// Builds a constant-only sub-graph that emits a single FLOAT scalar
// named ``out_name`` set to ``value``. Used as a GRAPH attribute.
inline void FillConstantBranch(GraphProto &g, const std::string &branch_name,
                               const std::string &init_name, const std::string &out_name,
                               float value) {
  g.set_name(branch_name);
  TensorProto *init = g.add_initializer();
  init->set_name(init_name);
  init->set_data_type(TensorProto::DataType::FLOAT);
  init->add_float_data(value);
  // The If implementation expects each branch sub-graph to produce its
  // output via at least one node. Use Add(init, init) so the value is
  // doubled, mirroring the existing ``IfNodeWithBranchSubgraphs`` test.
  NodeProto *add = g.add_node();
  add->set_op_type("Add");
  add->add_input(init_name);
  add->add_input(init_name);
  add->add_output(out_name);
  g.add_output()->set_name(out_name);
}

} // namespace Test::run_nodes_test
