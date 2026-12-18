// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_run_nodes_helpers.h"

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/runtime/kernels/controlflow/include_controlflow_kernels.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_proto/onnx_helper.h"

#include <array>
#include <atomic>
#include <barrier>
#include <exception>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::DefaultOpset;
using core::runtime::DataType;
using core::runtime::ExecutionPlan;
using core::runtime::KernelContext;
using core::runtime::KernelDispatchTable;
using core::runtime::RegisterModelFunctions;
using core::runtime::RunModel;
using core::runtime::RunNode;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeSession;
using core::runtime::Sequence;
using core::runtime::Tensor;
using core::runtime::Tensors;

namespace Test {

using run_nodes_test::AddOpsetImport;
using run_nodes_test::AddSequenceFloatValueInfo;
using run_nodes_test::FillConstantBranch;
using run_nodes_test::MakeNode;
using run_nodes_test::RunModelViaSession;
using run_nodes_test::TestLambdaKernel;

namespace {

class DelegatedIfKernel final : public core::runtime::KernelBase {
public:
  explicit DelegatedIfKernel(const KernelContext &ctx) : KernelBase(ctx) {}

  void Run(RuntimeContext &rt) override {
    const NodeProto &node = *node_;
    core::runtime::If delegated(ctx_);
    Tensors outputs = delegated(rt, core::runtime::GetInput(node, 0, rt),
                                core::runtime::GetRequiredGraphAttribute(node, "then_branch"),
                                core::runtime::GetRequiredGraphAttribute(node, "else_branch"));
    if (outputs.size() != static_cast<size_t>(node.output_size()))
      throw std::invalid_argument("DelegatedIfKernel: output count mismatch.");
    for (size_t i = 0; i < outputs.size(); ++i)
      core::runtime::SetOutput(node, static_cast<int>(i), std::move(outputs[i]), rt);
  }
};

} // namespace

// ---------------------------------------------------------------------------
// Model-local function dispatch tests
// ---------------------------------------------------------------------------

TEST(RunModel, RegisteredOperatorsPrecedeLocalFunctionsRegardlessOfOverload) {
  const std::string contrib = "com.microsoft";
  const std::string name = "CollisionRuntimeTest";
  core::runtime::RegisterKernelFn(
      contrib, name, core::symbolic::Device::kCPU,
      [](const NodeProto &node, RuntimeContext &,
         const KernelContext &) -> std::unique_ptr<core::runtime::KernelBase> {
        return std::make_unique<TestLambdaKernel>(
            node, [](const NodeProto &call, RuntimeContext &rt) {
              rt.Put(call.output(0), rt.Get(call.input(0)).BorrowView());
            });
      });
  const auto registrations = KernelDispatchTable().size();
  for (const std::string domain : {"", "ai.onnx", "onnx.ai", "com.microsoft", "local.control"}) {
    for (const std::string overload : {"", "special"}) {
      SCOPED_TRACE(domain + "/" + overload);
      ModelProto model;
      model.set_ir_version(10);
      const std::string import_domain = domain == "ai.onnx" || domain == "onnx.ai" ? domain : "";
      model.add_opset(import_domain, 18);
      if (domain == contrib || domain == "local.control")
        model.add_opset(domain, 1);
      const std::string op = domain == contrib || domain == "local.control" ? name : "Identity";
      auto *function = model.add_functions();
      function->set_domain(domain);
      function->set_name(op);
      function->set_overload(overload);
      function->add_opset(import_domain, 18);
      function->add_input("a");
      function->add_output("b");
      *function->add_node() = MakeNode("Neg", {"a"}, {"b"});
      *model.mutable_graph()->add_node() = MakeNode(op, {"x"}, {"y"}, domain);
      model.mutable_graph()->mutable_node(0)->set_overload(overload);
      model.mutable_graph()->add_output()->set_name("y");
      const auto original = model.SerializeAsString();
      RuntimeContext rt(KernelContext(DefaultOpset(18)));
      FunctionProto sentinel;
      rt.functions().emplace("unrelated:Sentinel:", &sentinel);
      rt.Set("x", Tensor::FromFloat("x", {1}, {2}));
      RuntimeSession session(model);
      ASSERT_NO_THROW(session.Run(rt));
      EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], domain == "local.control" ? -2 : 2);
      EXPECT_FALSE(rt.Has("a"));
      EXPECT_FALSE(rt.Has("b"));
      EXPECT_EQ(rt.functions().size(), 1u);
      EXPECT_EQ(rt.functions().at("unrelated:Sentinel:"), &sentinel);
      EXPECT_EQ(model.SerializeAsString(), original);
      EXPECT_EQ(KernelDispatchTable().size(), registrations);
      if (domain != "local.control") {
        model.ref_functions().clear();
        RuntimeContext native(KernelContext(DefaultOpset(18)));
        native.Set("x", Tensor::FromFloat("x", {1}, {2}));
        ASSERT_NO_THROW(RunModelViaSession(model, native));
        EXPECT_FLOAT_EQ(native.Get("y").AsFloat()[0], 2);
      }
    }
  }
}

TEST(RunModel, RegisteredKernelFailureDoesNotRetryLocalFunction) {
  for (bool fail_resolution : {false, true}) {
    const std::string name = fail_resolution ? "ResolveFailure" : "RunFailure";
    core::runtime::RegisterKernelFn(
        "collision.failure", name, core::symbolic::Device::kCPU,
        [fail_resolution](const NodeProto &node, RuntimeContext &,
                          const KernelContext &) -> std::unique_ptr<core::runtime::KernelBase> {
          if (fail_resolution)
            throw std::invalid_argument("selected operator failed to resolve");
          return std::make_unique<TestLambdaKernel>(node, [](const NodeProto &, RuntimeContext &) {
            throw std::invalid_argument("selected operator failed to run");
          });
        });
    ModelProto model;
    model.set_ir_version(10);
    model.add_opset("", 18);
    model.add_opset("collision.failure", 1);
    auto *function = model.add_functions();
    function->set_domain("collision.failure");
    function->set_name(name);
    function->add_input("a");
    function->add_output("b");
    *function->add_node() = MakeNode("Identity", {"a"}, {"b"});
    *model.mutable_graph()->add_node() = MakeNode(name, {"x"}, {"y"}, "collision.failure");
    model.mutable_graph()->add_output()->set_name("y");
    RuntimeContext rt(KernelContext(DefaultOpset(18)));
    rt.Set("x", Tensor::FromFloat("x", {1}, {2}));
    EXPECT_THROW(RunModelViaSession(model, rt), std::invalid_argument);
    EXPECT_FALSE(rt.Has("y"));
  }
}

TEST(RunModel, NodeDispatchedToModelLocalFunction) {
  // Define a model-local function "MyAddMul" in domain "custom":
  //   inputs:  a, b, c
  //   output:  out  = (a + b) * c
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_os = model.add_opset_import();
  custom_os->set_domain("custom");
  custom_os->set_version(1);

  FunctionProto *func = model.add_functions();
  func->set_name("MyAddMul");
  func->set_domain("custom");
  func->add_input("a");
  func->add_input("b");
  func->add_input("c");
  func->add_output("out");
  {
    NodeProto *n = func->add_node();
    n->set_op_type("Add");
    n->add_input("a");
    n->add_input("b");
    n->add_output("tmp");
  }
  {
    NodeProto *n = func->add_node();
    n->set_op_type("Mul");
    n->add_input("tmp");
    n->add_input("c");
    n->add_output("out");
  }

  // Main graph: y = MyAddMul(x, w, k) where (x, w, k) are graph inputs.
  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *node = g->add_node();
  node->set_op_type("MyAddMul");
  node->set_domain("custom");
  node->add_input("x");
  node->add_input("w");
  node->add_input("k");
  node->add_output("y");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat("x", {2}, {1.0f, 2.0f}));
  rt.Set("w", Tensor::FromFloat("w", {2}, {3.0f, 4.0f}));
  rt.Set("k", Tensor::FromFloat("k", {2}, {10.0f, 100.0f}));

  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("y"));
  const float *res = rt.Get("y").AsFloat();
  ASSERT_EQ(rt.Get("y").element_count(), 2);
  EXPECT_FLOAT_EQ(res[0], (1.0f + 3.0f) * 10.0f);
  EXPECT_FLOAT_EQ(res[1], (2.0f + 4.0f) * 100.0f);
  // The function's internal "tmp" value must NOT leak into the caller's
  // tensor map: the child context is isolated.
  EXPECT_FALSE(rt.Has("tmp"));
}

TEST(RunModel, ModelLocalFunctionRepeatedTensorOutputs) {
  for (const bool typed : {false, true}) {
    for (const unsigned mask : {1u, 2u, 3u}) {
      SCOPED_TRACE(::testing::Message() << "typed=" << typed << ", mask=" << mask);
      ModelProto model;
      model.set_ir_version(10);
      AddOpsetImport(model, "", 18);
      AddOpsetImport(model, "local", 1);
      FunctionProto *func = model.add_functions();
      func->set_name("Repeated");
      func->set_domain("local");
      func->add_input("x");
      func->add_output("a");
      func->add_output("a");
      *func->add_node() = MakeNode("Abs", {"x"}, {"a"});
      if (typed) {
        ValueInfoProto *info = func->add_value_info();
        info->set_name("a");
        info->ref_type().add_tensor_type()->set_elem_type(DataType::FLOAT);
      }
      GraphProto *graph = model.add_graph();
      graph->add_input()->set_name("input");
      const std::vector<std::string> outputs{mask & 1 ? "y" : "", mask & 2 ? "z" : ""};
      *graph->add_node() = MakeNode("Repeated", {"input"}, outputs, "local");
      for (const auto &name : outputs)
        if (!name.empty())
          graph->add_output()->set_name(name);
      RuntimeSession session(model);
      RuntimeContext rt(KernelContext(DefaultOpset(18)));
      for (const float value : {-2.0f, -3.0f}) {
        rt.Put("input", Tensor::FromFloat("input", {2}, {value, 1.0f}),
               core::runtime::RuntimeEventKind::kInput);
        ASSERT_NO_THROW(session.Run(rt));
        for (const auto &name : outputs) {
          if (name.empty())
            continue;
          ASSERT_TRUE(rt.Has(name));
          EXPECT_EQ(rt.Get(name).name, name);
          EXPECT_EQ(rt.Get(name).shape, (std::vector<int64_t>{2}));
          EXPECT_FLOAT_EQ(rt.Get(name).AsFloat()[0], -value);
          EXPECT_FLOAT_EQ(rt.Get(name).AsFloat()[1], 1.0f);
        }
        EXPECT_FALSE(rt.Has("a"));
        EXPECT_FALSE(rt.Has("x"));
      }
    }
  }
}

TEST(RunModel, ModelLocalFunctionRepeatedContainerOutputs) {
  for (const std::string kind : {"sequence", "map", "value"}) {
    for (const unsigned mask : {1u, 2u, 3u}) {
      SCOPED_TRACE(::testing::Message() << "kind=" << kind << ", mask=" << mask);
      ModelProto model;
      model.set_ir_version(10);
      AddOpsetImport(model, "", 18);
      AddOpsetImport(model, "local", 1);
      FunctionProto *func = model.add_functions();
      func->set_name("Repeated");
      func->set_domain("local");
      func->add_input("a");
      func->add_output("a");
      func->add_output("a");
      ValueInfoProto *info = func->add_value_info();
      info->set_name("a");
      if (kind == "sequence" || kind == "value") {
        AddSequenceFloatValueInfo(info, "a");
      } else if (kind == "map") {
        auto *type = info->ref_type().add_map_type();
        type->set_key_type(DataType::INT64);
        type->add_value_type()->add_tensor_type()->set_elem_type(DataType::FLOAT);
      }
      GraphProto *graph = model.add_graph();
      ValueInfoProto *input = graph->add_input();
      *input = *info;
      input->set_name("input");
      const std::vector<std::string> outputs{mask & 1 ? "y" : "", mask & 2 ? "z" : ""};
      *graph->add_node() = MakeNode("Repeated", {"input"}, outputs, "local");
      for (const auto &name : outputs) {
        if (name.empty())
          continue;
        ValueInfoProto *output = graph->add_output();
        *output = *info;
        output->set_name(name);
      }
      RuntimeSession session(model);
      RuntimeContext rt(KernelContext(DefaultOpset(18)));
      for (const float value : {2.0f, 3.0f}) {
        Tensor tensor = Tensor::FromFloat("input", {2}, {value, 1.0f});
        if (kind == "sequence")
          rt.PutSequence("input", Sequence("input", DataType::FLOAT, {std::move(tensor)}));
        else if (kind == "map")
          rt.PutMap("input", core::runtime::Map("input", Tensor::FromInt64("", {2}, {4, 5}),
                                                std::move(tensor)));
        else
          rt.PutValue("input", core::runtime::RuntimeValue(std::vector<core::runtime::RuntimeValue>{
                                   core::runtime::RuntimeValue(std::move(tensor))}));
        for (const auto &name : outputs) {
          if (name == "y")
            rt.PutValue(name, core::runtime::RuntimeValue(Tensor::FromFloat("", {}, {-1})));
          else if (name == "z")
            rt.PutShape(name, {42});
        }
        ASSERT_NO_THROW(session.Run(rt));
        for (const auto &name : outputs) {
          if (name.empty())
            continue;
          const Tensor *actual;
          if (kind == "sequence") {
            ASSERT_TRUE(rt.HasSequence(name));
            const auto &sequence = rt.GetSequence(name);
            EXPECT_EQ(sequence.name, name);
            ASSERT_EQ(sequence.size(), 1u);
            actual = &sequence.at(0);
          } else if (kind == "map") {
            ASSERT_TRUE(rt.HasMap(name));
            const auto &map = rt.GetMap(name);
            EXPECT_EQ(map.name, name);
            ASSERT_EQ(map.size(), 2);
            EXPECT_EQ(map.keys.AsInt64()[0], 4);
            EXPECT_EQ(map.keys.AsInt64()[1], 5);
            actual = &map.values;
          } else {
            ASSERT_NE(rt.values().find(name), rt.values().end());
            const auto &elements = rt.values().at(name).elements;
            ASSERT_EQ(elements.size(), 1u);
            actual = &elements.at(0).tensor;
          }
          EXPECT_EQ(actual->shape, (std::vector<int64_t>{2}));
          EXPECT_FLOAT_EQ(actual->AsFloat()[0], value);
          EXPECT_FLOAT_EQ(actual->AsFloat()[1], 1.0f);
          EXPECT_FALSE(rt.Has(name));
          EXPECT_FALSE(rt.HasShape(name));
          EXPECT_EQ(rt.values().count(name), kind == "value" ? 1u : 0u);
          EXPECT_EQ(rt.sequences().count(name), kind == "sequence" ? 1u : 0u);
          EXPECT_EQ(rt.maps().count(name), kind == "map" ? 1u : 0u);
        }
        EXPECT_EQ(rt.sequences().count("a"), 0u);
        EXPECT_EQ(rt.maps().count("a"), 0u);
        EXPECT_EQ(rt.values().count("a"), 0u);
      }
    }
  }
}

TEST(RunModel, ModelLocalFunctionCanCallAnotherFunction) {
  // Define two model-local functions in "custom":
  //   AddOne(x) -> Add(x, one_init_passed_as_input)  -- here we use x+x
  //   Quad(x)   -> AddOne(AddOne(x))                 -- so result = x*4? No: just chained calls
  // To keep it simple and only exercise nesting, use:
  //   Twice(x)  -> Add(x, x)
  //   Quad(x)   -> Twice(Twice(x))   => 4*x
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_import = model.add_opset_import();
  custom_import->set_domain("custom");
  custom_import->set_version(1);

  FunctionProto *twice = model.add_functions();
  twice->set_name("Twice");
  twice->set_domain("custom");
  twice->add_input("x");
  twice->add_output("y");
  {
    NodeProto *n = twice->add_node();
    n->set_op_type("Add");
    n->add_input("x");
    n->add_input("x");
    n->add_output("y");
  }

  FunctionProto *quad = model.add_functions();
  quad->set_name("Quad");
  quad->set_domain("custom");
  quad->add_input("x");
  quad->add_output("y");
  {
    NodeProto *n = quad->add_node();
    n->set_op_type("Twice");
    n->set_domain("custom");
    n->add_input("x");
    n->add_output("t");
  }
  {
    NodeProto *n = quad->add_node();
    n->set_op_type("Twice");
    n->set_domain("custom");
    n->add_input("t");
    n->add_output("y");
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *node = g->add_node();
  node->set_op_type("Quad");
  node->set_domain("custom");
  node->add_input("x");
  node->add_output("y");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.5f, -3.0f}));

  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("y"));
  const float *res = rt.Get("y").AsFloat();
  ASSERT_EQ(rt.Get("y").element_count(), 3);
  EXPECT_FLOAT_EQ(res[0], 4.0f);
  EXPECT_FLOAT_EQ(res[1], 10.0f);
  EXPECT_FLOAT_EQ(res[2], -12.0f);
}

TEST(RunModel, ModelLocalFunctionCallsAnotherFunctionAcrossDomains) {
  // Define two model-local functions in different domains; the function
  // in domain "outer" calls into the function in domain "inner". This
  // exercises that the function registry propagated to the child
  // RuntimeContext is keyed by (domain, name, overload) and that
  // cross-domain function-to-function dispatch works.
  //
  //   inner::Square(x) -> Mul(x, x)
  //   outer::SquareThenAdd(x, y) -> Add(inner::Square(x), y)
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *outer_import = model.add_opset_import();
  outer_import->set_domain("outer");
  outer_import->set_version(1);
  OperatorSetIdProto *inner_import = model.add_opset_import();
  inner_import->set_domain("inner");
  inner_import->set_version(1);

  FunctionProto *square = model.add_functions();
  square->set_name("Square");
  square->set_domain("inner");
  square->add_input("x");
  square->add_output("y");
  {
    NodeProto *n = square->add_node();
    n->set_op_type("Mul");
    n->add_input("x");
    n->add_input("x");
    n->add_output("y");
  }

  FunctionProto *sqadd = model.add_functions();
  sqadd->set_name("SquareThenAdd");
  sqadd->set_domain("outer");
  sqadd->add_input("a");
  sqadd->add_input("b");
  sqadd->add_output("z");
  {
    NodeProto *n = sqadd->add_node();
    n->set_op_type("Square");
    n->set_domain("inner");
    n->add_input("a");
    n->add_output("a2");
  }
  {
    NodeProto *n = sqadd->add_node();
    n->set_op_type("Add");
    n->add_input("a2");
    n->add_input("b");
    n->add_output("z");
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *node = g->add_node();
  node->set_op_type("SquareThenAdd");
  node->set_domain("outer");
  node->add_input("x");
  node->add_input("y");
  node->add_output("z");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.0f, 3.0f}));
  rt.Set("y", Tensor::FromFloat("y", {3}, {10.0f, 20.0f, 30.0f}));

  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("z"));
  const float *res = rt.Get("z").AsFloat();
  ASSERT_EQ(rt.Get("z").element_count(), 3);
  EXPECT_FLOAT_EQ(res[0], 1.0f * 1.0f + 10.0f);
  EXPECT_FLOAT_EQ(res[1], 2.0f * 2.0f + 20.0f);
  EXPECT_FLOAT_EQ(res[2], 3.0f * 3.0f + 30.0f);
  // The intermediate name produced inside the SquareThenAdd function
  // body must not leak into the caller's tensor map.
  EXPECT_FALSE(rt.Has("a2"));
}

TEST(RunModel, ModelLocalFunctionThreeLevelNestedCalls) {
  // Demonstrates that the function registry is propagated through
  // arbitrary nesting depth: the top-level graph calls Outer, Outer
  // calls Middle, and Middle calls Inner. Each level is a separate
  // FunctionProto in the model.
  //
  //   Inner(x)  -> Add(x, x)        => 2*x
  //   Middle(x) -> Inner(Inner(x))  => 4*x
  //   Outer(x)  -> Middle(Inner(x)) => 8*x
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_import = model.add_opset_import();
  custom_import->set_domain("custom");
  custom_import->set_version(1);

  FunctionProto *inner = model.add_functions();
  inner->set_name("Inner");
  inner->set_domain("custom");
  inner->add_input("x");
  inner->add_output("y");
  {
    NodeProto *n = inner->add_node();
    n->set_op_type("Add");
    n->add_input("x");
    n->add_input("x");
    n->add_output("y");
  }

  FunctionProto *middle = model.add_functions();
  middle->set_name("Middle");
  middle->set_domain("custom");
  middle->add_input("x");
  middle->add_output("y");
  {
    NodeProto *n = middle->add_node();
    n->set_op_type("Inner");
    n->set_domain("custom");
    n->add_input("x");
    n->add_output("t");
  }
  {
    NodeProto *n = middle->add_node();
    n->set_op_type("Inner");
    n->set_domain("custom");
    n->add_input("t");
    n->add_output("y");
  }

  FunctionProto *outer = model.add_functions();
  outer->set_name("Outer");
  outer->set_domain("custom");
  outer->add_input("x");
  outer->add_output("y");
  {
    NodeProto *n = outer->add_node();
    n->set_op_type("Inner");
    n->set_domain("custom");
    n->add_input("x");
    n->add_output("t");
  }
  {
    NodeProto *n = outer->add_node();
    n->set_op_type("Middle");
    n->set_domain("custom");
    n->add_input("t");
    n->add_output("y");
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *node = g->add_node();
  node->set_op_type("Outer");
  node->set_domain("custom");
  node->add_input("x");
  node->add_output("y");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.5f, -3.0f}));

  ExecutionPlan plan(model);
  EXPECT_EQ(plan.value_slot_count(), 3u);
  EXPECT_EQ(plan.arena_capacity(), 34u);

  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("y"));
  const float *res = rt.Get("y").AsFloat();
  ASSERT_EQ(rt.Get("y").element_count(), 3);
  EXPECT_FLOAT_EQ(res[0], 8.0f);
  EXPECT_FLOAT_EQ(res[1], 20.0f);
  EXPECT_FLOAT_EQ(res[2], -24.0f);
}

TEST(ExecutionPlan, RejectsRecursiveFunctionWithEquivalentDefaultDomains) {
  ModelProto model;
  model.set_ir_version(10);
  GraphProto *graph = model.mutable_graph();
  graph->set_name("root");
  *graph->add_node() = MakeNode("Recursive", {"x"}, {"y"});
  FunctionProto *function = model.add_functions();
  function->set_domain("");
  function->set_name("Recursive");
  function->add_input("x");
  function->add_output("y");
  *function->add_node() = MakeNode("Recursive", {"x"}, {"y"}, "ai.onnx");

  EXPECT_THROW((void)ExecutionPlan(model), std::invalid_argument);
}

TEST(RunModel, ModelLocalFunctionOverloadDisambiguation) {
  // Two functions share the same (domain, name) but differ by overload.
  // The dispatcher must pick the one matching node.overload.
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_import = model.add_opset_import();
  custom_import->set_domain("custom");
  custom_import->set_version(1);

  FunctionProto *f_sum = model.add_functions();
  f_sum->set_name("Combine");
  f_sum->set_domain("custom");
  f_sum->set_overload("sum");
  f_sum->add_input("a");
  f_sum->add_input("b");
  f_sum->add_output("out");
  {
    NodeProto *n = f_sum->add_node();
    n->set_op_type("Add");
    n->add_input("a");
    n->add_input("b");
    n->add_output("out");
  }

  FunctionProto *f_diff = model.add_functions();
  f_diff->set_name("Combine");
  f_diff->set_domain("custom");
  f_diff->set_overload("diff");
  f_diff->add_input("a");
  f_diff->add_input("b");
  f_diff->add_output("out");
  {
    NodeProto *n = f_diff->add_node();
    n->set_op_type("Sub");
    n->add_input("a");
    n->add_input("b");
    n->add_output("out");
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *n1 = g->add_node();
  n1->set_op_type("Combine");
  n1->set_domain("custom");
  n1->set_overload("sum");
  n1->add_input("x");
  n1->add_input("y");
  n1->add_output("s");
  NodeProto *n2 = g->add_node();
  n2->set_op_type("Combine");
  n2->set_domain("custom");
  n2->set_overload("diff");
  n2->add_input("x");
  n2->add_input("y");
  n2->add_output("d");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat("x", {1}, {10.0f}));
  rt.Set("y", Tensor::FromFloat("y", {1}, {3.0f}));

  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("s"));
  ASSERT_TRUE(rt.Has("d"));
  EXPECT_FLOAT_EQ(rt.Get("s").AsFloat()[0], 13.0f);
  EXPECT_FLOAT_EQ(rt.Get("d").AsFloat()[0], 7.0f);
}

TEST(RunModel, ModelSessionsScopeConflictingFunctionsThroughCallsAndSubgraphs) {
  const auto make_model = [](const std::string &leaf_op) {
    ModelProto model;
    model.set_ir_version(10);
    AddOpsetImport(model, "", 18);
    AddOpsetImport(model, "custom", 1);
    auto *leaf = model.add_functions();
    leaf->set_domain("custom");
    leaf->set_name("Leaf");
    leaf->set_overload("shared");
    leaf->add_input("a");
    leaf->add_output("b");
    *leaf->add_node() = MakeNode(leaf_op, {"a"}, {"b"});
    auto *outer = model.add_functions();
    outer->set_domain("custom");
    outer->set_name("Outer");
    outer->add_input("a");
    outer->add_output("b");
    *outer->add_node() = MakeNode("Leaf", {"a"}, {"b"}, "custom");
    outer->mutable_node(0)->set_overload("shared");
    auto *graph = model.mutable_graph();
    graph->set_name("root");
    auto *if_node = graph->add_node();
    *if_node = MakeNode("If", {"condition"}, {"y"});
    for (const char *branch_name : {"then_branch", "else_branch"}) {
      auto *attribute = if_node->add_attribute();
      attribute->set_name(branch_name);
      attribute->set_type(AttributeProto::GRAPH);
      auto *branch = attribute->mutable_g();
      *branch->add_node() = MakeNode("Outer", {"x"}, {"z"}, "custom");
      branch->add_output()->set_name("z");
    }
    graph->add_output()->set_name("y");
    return model;
  };

  ModelProto negated = make_model("Neg");
  ModelProto unchanged = make_model("Identity");
  RuntimeContext context(KernelContext(DefaultOpset(18)));
  context.functions().emplace("custom:Leaf:shared", &unchanged.functions()[0]);
  const auto original = context.functions();
  const auto run = [&](const ModelProto &model) {
    context.ResetInvocation();
    context.Set("condition", Tensor::FromBool("condition", {}, {1}));
    context.Set("x", Tensor::FromFloat("x", {1}, {2}));
    RuntimeSession session(model);
    session.Run(context);
    EXPECT_EQ(context.functions(), original);
    return context.Get("y").AsFloat()[0];
  };
  EXPECT_FLOAT_EQ(run(negated), -2);
  EXPECT_FLOAT_EQ(run(unchanged), 2);
  EXPECT_FLOAT_EQ(run(negated), -2);
  bool fallback_called = false;
  context.RegisterCustomKernel("custom", "Leaf", [&](const NodeProto &node, RuntimeContext &rt) {
    fallback_called = true;
    rt.Put(node.output(0), rt.Get(node.input(0)).BorrowView());
  });
  negated.mutable_functions(0)->add_input("missing");
  EXPECT_FLOAT_EQ(run(negated), 2);
  EXPECT_TRUE(fallback_called);
  EXPECT_EQ(context.functions(), original);
  context.functions().clear();
}

TEST(RunModel, ConcurrentSessionsIsolateConflictingFunctionsAndGlobalFallback) {
  const std::string domain = "test.concurrent.function";
  ASSERT_EQ(core::runtime::GlobalCustomKernels().count(domain + ":Fallback"), 0u);
  std::atomic<int> fallback_calls{0};
  core::runtime::RegisterGlobalCustomKernel(
      domain, "Fallback", [&](const NodeProto &node, RuntimeContext &rt) {
        ++fallback_calls;
        rt.Put(node.output(0), Tensor::FromFloat("", {1}, {99}, rt.allocator()));
      });
  struct GlobalKernelCleanup {
    const std::string &domain;
    ~GlobalKernelCleanup() { core::runtime::UnregisterGlobalCustomKernel(domain, "Fallback"); }
  } cleanup{domain};

  const auto make_model = [&](const std::string &leaf_op, bool fail) {
    ModelProto model;
    model.set_ir_version(10);
    AddOpsetImport(model, "", 18);
    AddOpsetImport(model, domain, 1);
    FunctionProto *leaf = model.add_functions();
    leaf->set_domain(domain);
    leaf->set_name("Leaf");
    leaf->add_input("a");
    leaf->add_output("b");
    *leaf->add_node() = MakeNode("Block", {"a"}, {"ready"}, domain);
    *leaf->add_node() = MakeNode(leaf_op, {"ready"}, {"b"}, fail ? domain : std::string());
    GraphProto *graph = model.mutable_graph();
    graph->set_name("root");
    *graph->add_node() = MakeNode("Leaf", {"x"}, {"y"}, domain);
    graph->add_output()->set_name("y");
    return model;
  };

  std::array<ModelProto, 3> models = {
      make_model("Neg", false),
      make_model("Identity", false),
      make_model("Fail", true),
  };
  std::array<std::unique_ptr<RuntimeSession>, 3> sessions;
  std::array<std::unique_ptr<RuntimeContext>, 3> contexts;
  std::barrier workers_ready(3);
  FunctionProto sentinel;
  sentinel.set_domain(domain);
  sentinel.set_name("Sentinel");
  for (size_t i = 0; i < contexts.size(); ++i) {
    sessions[i] = std::make_unique<RuntimeSession>(models[i]);
    contexts[i] = std::make_unique<RuntimeContext>();
    contexts[i]->functions().emplace(domain + ":Sentinel:", &sentinel);
    contexts[i]->RegisterCustomKernel(domain, "Block",
                                      [&](const NodeProto &node, RuntimeContext &rt) {
                                        workers_ready.arrive_and_wait();
                                        rt.Put(node.output(0), rt.Get(node.input(0)).BorrowView());
                                      });
  }
  contexts[2]->RegisterCustomKernel(domain, "Fail", [](const NodeProto &, RuntimeContext &) {
    throw std::runtime_error("local failure");
  });
  std::array<size_t, 3> custom_kernel_counts = {
      contexts[0]->custom_kernels().size(),
      contexts[1]->custom_kernels().size(),
      contexts[2]->custom_kernels().size(),
  };

  std::array<float, 3> results{};
  std::array<std::exception_ptr, 3> errors;
  std::array<std::thread, 3> workers;
  for (size_t i = 0; i < workers.size(); ++i) {
    workers[i] = std::thread([&, i] {
      try {
        contexts[i]->Set("x", Tensor::FromFloat("x", {1}, {2}));
        sessions[i]->Run(*contexts[i]);
        results[i] = contexts[i]->Get("y").AsFloat()[0];
      } catch (...) {
        errors[i] = std::current_exception();
      }
    });
  }
  for (std::thread &worker : workers)
    worker.join();

  EXPECT_EQ(errors[0], nullptr);
  EXPECT_EQ(errors[1], nullptr);
  ASSERT_NE(errors[2], nullptr);
  EXPECT_THROW(std::rethrow_exception(errors[2]), std::runtime_error);
  EXPECT_FLOAT_EQ(results[0], -2);
  EXPECT_FLOAT_EQ(results[1], 2);
  EXPECT_EQ(fallback_calls.load(), 0);
  for (size_t i = 0; i < contexts.size(); ++i) {
    EXPECT_EQ(contexts[i]->functions().size(), 1u);
    EXPECT_EQ(contexts[i]->functions().at(domain + ":Sentinel:"), &sentinel);
    EXPECT_EQ(contexts[i]->custom_kernels().size(), custom_kernel_counts[i]);
  }
  EXPECT_EQ(core::runtime::GlobalCustomKernels().count(domain + ":Fallback"), 1u);

  RuntimeContext fallback_context;
  fallback_context.Set("x", Tensor::FromFloat("x", {1}, {2}));
  RunNode(MakeNode("Fallback", {"x"}, {"y"}, domain), fallback_context);
  EXPECT_EQ(fallback_calls.load(), 1);
  EXPECT_FLOAT_EQ(fallback_context.Get("y").AsFloat()[0], 99);
}

TEST(RunModel, ModelLocalFunctionWrongInputCountThrows) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  FunctionProto *func = model.add_functions();
  func->set_name("F");
  func->set_domain("custom");
  func->add_input("a");
  func->add_input("b");
  func->add_output("out");
  NodeProto *fn = func->add_node();
  fn->set_op_type("Add");
  fn->add_input("a");
  fn->add_input("b");
  fn->add_output("out");

  GraphProto *g = model.add_graph();
  NodeProto *node = g->add_node();
  node->set_op_type("F");
  node->set_domain("custom");
  node->add_input("x"); // only 1, function expects 2
  node->add_output("y");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat("x", {1}, {1.0f}));

  EXPECT_THROW(RunModelViaSession(model, rt), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Model-local function with linked (ref_attr_name) attributes
// ---------------------------------------------------------------------------

TEST(RunModel, ModelLocalFunctionLinkedAttributeFromCallSite) {
  // Define a model-local function "Pick(cond)" whose body delegates to
  // an ``If`` node where both ``then_branch`` and ``else_branch`` are
  // attribute references (``ref_attr_name``) to call-site attributes of
  // the same name. Two distinct call-sites supply different branch
  // sub-graphs, proving that the attribute is resolved per call rather
  // than baked in at function-definition time.
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_os = model.add_opset_import();
  custom_os->set_domain("custom");
  custom_os->set_version(1);

  FunctionProto *func = model.add_functions();
  func->set_name("Pick");
  func->set_domain("custom");
  func->add_input("cond");
  func->add_output("out");
  func->add_attribute("then_branch");
  func->add_attribute("else_branch");
  {
    NodeProto *n = func->add_node();
    n->set_op_type("If");
    n->add_input("cond");
    n->add_output("out");
    AttributeProto *tref = n->add_attribute();
    tref->set_name("then_branch");
    tref->set_ref_attr_name("then_branch");
    tref->set_type(AttributeProto::AttributeType::GRAPH);
    AttributeProto *eref = n->add_attribute();
    eref->set_name("else_branch");
    eref->set_ref_attr_name("else_branch");
    eref->set_type(AttributeProto::AttributeType::GRAPH);
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *call = g->add_node();
  call->set_op_type("Pick");
  call->set_domain("custom");
  call->add_input("cond");
  call->add_output("out");
  AttributeProto *tattr = call->add_attribute();
  tattr->set_name("then_branch");
  tattr->set_type(AttributeProto::AttributeType::GRAPH);
  FillConstantBranch(*tattr->add_g(), "then_g", "t", "z", 10.0f);
  AttributeProto *eattr = call->add_attribute();
  eattr->set_name("else_branch");
  eattr->set_type(AttributeProto::AttributeType::GRAPH);
  FillConstantBranch(*eattr->add_g(), "else_g", "e", "z", 1.0f);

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

TEST(RunModel, ModelLocalFunctionLinkedAttributeUsesDefault) {
  // The function declares typed defaults for ``then_branch`` and
  // ``else_branch`` via ``attribute_proto``. The call-site omits both
  // and the defaults must be used instead.
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_os = model.add_opset_import();
  custom_os->set_domain("custom");
  custom_os->set_version(1);

  FunctionProto *func = model.add_functions();
  func->set_name("Pick");
  func->set_domain("custom");
  func->add_input("cond");
  func->add_output("out");
  AttributeProto *tdef = func->add_attribute_proto();
  tdef->set_name("then_branch");
  tdef->set_type(AttributeProto::AttributeType::GRAPH);
  FillConstantBranch(*tdef->add_g(), "then_default_g", "t_def", "z", 5.0f);
  AttributeProto *edef = func->add_attribute_proto();
  edef->set_name("else_branch");
  edef->set_type(AttributeProto::AttributeType::GRAPH);
  FillConstantBranch(*edef->add_g(), "else_default_g", "e_def", "z", 7.0f);
  {
    NodeProto *n = func->add_node();
    n->set_op_type("If");
    n->add_input("cond");
    n->add_output("out");
    AttributeProto *tref = n->add_attribute();
    tref->set_name("then_branch");
    tref->set_ref_attr_name("then_branch");
    tref->set_type(AttributeProto::AttributeType::GRAPH);
    AttributeProto *eref = n->add_attribute();
    eref->set_name("else_branch");
    eref->set_ref_attr_name("else_branch");
    eref->set_type(AttributeProto::AttributeType::GRAPH);
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *call = g->add_node();
  call->set_op_type("Pick");
  call->set_domain("custom");
  call->add_input("cond");
  call->add_output("out");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("cond", Tensor::FromBool("cond", {}, {1}));
  RunModelViaSession(model, rt);
  ASSERT_TRUE(rt.Has("out"));
  EXPECT_FLOAT_EQ(rt.Get("out").AsFloat()[0], 10.0f);
}

TEST(RunModel, ModelLocalFunctionDoesNotMutateModel) {
  // Verify that resolving ``ref_attr_name`` references operates on a
  // copy of the FunctionProto so the source ModelProto's function body
  // is unchanged after running the model.
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_os = model.add_opset_import();
  custom_os->set_domain("custom");
  custom_os->set_version(1);

  FunctionProto *func = model.add_functions();
  func->set_name("Pick");
  func->set_domain("custom");
  func->add_input("cond");
  func->add_output("out");
  func->add_attribute("then_branch");
  func->add_attribute("else_branch");
  {
    NodeProto *n = func->add_node();
    n->set_op_type("If");
    n->add_input("cond");
    n->add_output("out");
    AttributeProto *tref = n->add_attribute();
    tref->set_name("then_branch");
    tref->set_ref_attr_name("then_branch");
    tref->set_type(AttributeProto::AttributeType::GRAPH);
    AttributeProto *eref = n->add_attribute();
    eref->set_name("else_branch");
    eref->set_ref_attr_name("else_branch");
    eref->set_type(AttributeProto::AttributeType::GRAPH);
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *call = g->add_node();
  call->set_op_type("Pick");
  call->set_domain("custom");
  call->add_input("cond");
  call->add_output("out");
  AttributeProto *tattr = call->add_attribute();
  tattr->set_name("then_branch");
  tattr->set_type(AttributeProto::AttributeType::GRAPH);
  FillConstantBranch(*tattr->add_g(), "then_g", "t", "z", 10.0f);
  AttributeProto *eattr = call->add_attribute();
  eattr->set_name("else_branch");
  eattr->set_type(AttributeProto::AttributeType::GRAPH);
  FillConstantBranch(*eattr->add_g(), "else_g", "e", "z", 1.0f);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("cond", Tensor::FromBool("cond", {}, {1}));
  RunModelViaSession(model, rt);

  // The function body's attribute must still be a reference (no graph
  // baked in) so the same model can be executed again with a different
  // call-site attribute.
  const FunctionProto &saved = model.functions()[0];
  const AttributeProto &a = saved.node()[0].attribute()[0];
  EXPECT_EQ(a.ref_attr_name(), "then_branch");
  EXPECT_FALSE(a.has_g());
}

TEST(RunModel, FlexAttentionModifierResolvesModelLocalFunction) {
  ModelProto model;
  model.set_ir_version(10);
  AddOpsetImport(model, "", 18);
  AddOpsetImport(model, "ai.onnx.preview", 1);
  AddOpsetImport(model, "custom", 1);

  FunctionProto *modifier = model.add_functions();
  modifier->set_domain("custom");
  modifier->set_name("Modifier");
  modifier->add_input("score");
  modifier->add_output("modified");
  *modifier->add_node() = MakeNode("Identity", {"score"}, {"modified"});

  GraphProto *graph = model.mutable_graph();
  graph->set_name("root");
  NodeProto *flex = graph->add_node();
  *flex = MakeNode("FlexAttention", {"Q", "K", "V"}, {"Y"}, "ai.onnx.preview");
  AttributeProto *score_mod = flex->add_attribute();
  score_mod->set_name("score_mod");
  score_mod->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto &score_graph = score_mod->ref_g();
  score_graph.set_name("score_mod");
  score_graph.add_input()->set_name("score");
  *score_graph.add_node() = MakeNode("Modifier", {"score"}, {"modified"}, "custom");
  score_graph.add_output()->set_name("modified");
  graph->add_output()->set_name("Y");

  RuntimeContext context;
  context.Set("Q", Tensor::FromFloat("Q", {1, 1, 1, 1}, {1}));
  context.Set("K", Tensor::FromFloat("K", {1, 1, 1, 1}, {1}));
  context.Set("V", Tensor::FromFloat("V", {1, 1, 1, 1}, {3}));
  RuntimeSession session(model);
  session.Run(context);

  const Tensor &output = context.Get("Y");
  ASSERT_EQ(output.element_count(), 1);
  EXPECT_FLOAT_EQ(output.AsFloat()[0], 3);
}

TEST(RunModel, DelegatedControlFlowResolvesModelLocalFunction) {
  const std::string delegate_domain = "test.delegated.controlflow";
  ModelProto model;
  model.set_ir_version(10);
  AddOpsetImport(model, "", 18);
  AddOpsetImport(model, "custom", 1);
  AddOpsetImport(model, delegate_domain, 1);

  FunctionProto *function = model.add_functions();
  function->set_domain("custom");
  function->set_name("LocalNeg");
  function->add_input("x");
  function->add_output("y");
  *function->add_node() = MakeNode("Neg", {"x"}, {"y"});

  GraphProto *graph = model.mutable_graph();
  graph->set_name("root");
  NodeProto *node = graph->add_node();
  *node = MakeNode("DelegatedIf", {"condition"}, {"y"}, delegate_domain);
  for (const char *branch_name : {"then_branch", "else_branch"}) {
    const bool is_then = branch_name == std::string_view("then_branch");
    AttributeProto *attribute = node->add_attribute();
    attribute->set_name(branch_name);
    attribute->set_type(AttributeProto::GRAPH);
    GraphProto *branch = attribute->mutable_g();
    *branch->add_node() =
        MakeNode(is_then ? "LocalNeg" : "Identity", {"x"}, {"z"}, is_then ? "custom" : "");
    branch->add_output()->set_name("z");
  }
  graph->add_output()->set_name("y");

  RuntimeContext context;
  context.RegisterKernelFn(
      delegate_domain, "DelegatedIf", context.device(),
      [](const NodeProto &resolved_node, RuntimeContext &, const KernelContext &kernel_context) {
        auto kernel = std::make_unique<DelegatedIfKernel>(kernel_context);
        kernel->set_node(resolved_node);
        return kernel;
      });
  context.Set("condition", Tensor::FromBool("condition", {}, {1}));
  context.Set("x", Tensor::FromFloat("x", {1}, {2}));
  RuntimeSession session(model);
  session.Run(context);

  EXPECT_FLOAT_EQ(context.Get("y").AsFloat()[0], -2);
}

// ---------------------------------------------------------------------------
// RuntimeContext isolation invariants when running a local function or a
// subgraph. See issue #2157.
// ---------------------------------------------------------------------------

// A model-local function must be invoked with an isolated tensor map: only
// its formal inputs (bound to the caller's actuals) are visible inside the
// function body. Names that exist in the caller's tensor map but are not
// passed as a function input must NOT be visible from inside the function.
// The construction-time ``kernel_ctx()`` is still shared so the function's
// nodes are dispatched against the same opset as the caller.
TEST(RunModel, LocalFunctionStartsWithEmptyTensorMap) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_os = model.add_opset_import();
  custom_os->set_domain("custom");
  custom_os->set_version(1);

  // Function "F" has a single formal input "x" and a node that references
  // a name ("leak") which exists in the caller's tensor map but is NOT a
  // declared function input. Because the function runs in an isolated
  // child RuntimeContext that starts empty (then gets only "x" bound),
  // dispatching the body must fail: "leak" cannot be resolved.
  FunctionProto *func = model.add_functions();
  func->set_name("F");
  func->set_domain("custom");
  func->add_input("x");
  func->add_output("out");
  NodeProto *fn = func->add_node();
  fn->set_op_type("Add");
  fn->add_input("x");
  fn->add_input("leak"); // not a function input -> must be invisible.
  fn->add_output("out");

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *call = g->add_node();
  call->set_op_type("F");
  call->set_domain("custom");
  call->add_input("x");
  call->add_output("y");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat("x", {2}, {1.0f, 2.0f}));
  rt.Set("leak", Tensor::FromFloat("leak", {2}, {100.0f, 200.0f}));

  // The function body references "leak" which is not bound as a formal
  // input. With proper isolation the lookup throws.
  EXPECT_THROW(RunModelViaSession(model, rt), std::invalid_argument);

  // The caller's tensor map is untouched: "leak" is still there and the
  // function's formal output "out" did not leak in either.
  EXPECT_TRUE(rt.Has("leak"));
  EXPECT_FALSE(rt.Has("out"));
}

// Companion to the test above: the same model with "leak" passed as the
// function's formal input "x" succeeds, demonstrating that the function
// body sees only what was explicitly bound and that ``kernel_ctx()`` is
// shared (the Add kernel is dispatched against the caller's opset).
TEST(RunModel, LocalFunctionSharesKernelContextOnlyWithEmptyTensorMap) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_os = model.add_opset_import();
  custom_os->set_domain("custom");
  custom_os->set_version(1);

  FunctionProto *func = model.add_functions();
  func->set_name("Twice");
  func->set_domain("custom");
  func->add_input("v");
  func->add_output("out");
  NodeProto *fn = func->add_node();
  fn->set_op_type("Add");
  fn->add_input("v");
  fn->add_input("v");
  fn->add_output("internal_tmp"); // an intermediate inside the function.
  NodeProto *fn2 = func->add_node();
  fn2->set_op_type("Identity");
  fn2->add_input("internal_tmp");
  fn2->add_output("out");

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *call = g->add_node();
  call->set_op_type("Twice");
  call->set_domain("custom");
  call->add_input("a");
  call->add_output("y");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("a", Tensor::FromFloat("a", {2}, {3.0f, 4.0f}));
  // Pre-populate the caller's tensor map with a name that collides with
  // a function-local intermediate. The function must not see or
  // overwrite this caller-side value; after the call the caller's
  // value must still be there.
  rt.Set("internal_tmp", Tensor::FromFloat("internal_tmp", {1}, {-1.0f}));

  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("y"));
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], 6.0f);
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[1], 8.0f);
  // The function intermediate must not leak back to the caller: the
  // caller's pre-existing "internal_tmp" is preserved unchanged.
  ASSERT_TRUE(rt.Has("internal_tmp"));
  ASSERT_EQ(rt.Get("internal_tmp").shape, (std::vector<int64_t>{1}));
  EXPECT_FLOAT_EQ(rt.Get("internal_tmp").AsFloat()[0], -1.0f);
}

TEST(RunModel, NestedLocalFunctionRestoresAllValueStoresAndSlots) {
  ModelProto model;
  model.set_ir_version(10);
  AddOpsetImport(model, "", 18);
  AddOpsetImport(model, "local", 1);
  for (const std::string name : {"Inner", "Outer"}) {
    FunctionProto *function = model.add_functions();
    function->set_name(name);
    function->set_domain("local");
    function->add_input("x");
    function->add_output("out");
    *function->add_node() = MakeNode(name == "Inner" ? "Probe" : "Inner", {"x"}, {"tmp"}, "local");
    *function->add_node() = MakeNode("Identity", {"tmp"}, {"out"});
  }
  GraphProto *graph = model.add_graph();
  graph->add_input()->set_name("a");
  *graph->add_node() = MakeNode("Outer", {"a"}, {"result"}, "local");
  // A second call uses a caller output name that collides with a formal input.
  *graph->add_node() = MakeNode("Outer", {"result"}, {"x"}, "local");
  graph->add_output()->set_name("x");
  RuntimeSession session(model);
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  bool fail = false;
  size_t calls = 0;
  rt.RegisterCustomKernel("local", "Probe", [&](const NodeProto &node, RuntimeContext &ctx) {
    ++calls;
    EXPECT_EQ(std::as_const(ctx).tensors().size(), 1u);
    EXPECT_TRUE(ctx.values().empty());
    EXPECT_TRUE(ctx.sequences().empty());
    EXPECT_TRUE(ctx.maps().empty());
    EXPECT_TRUE(ctx.shapes().empty());
    EXPECT_FALSE(ctx.HasValue("a"));
    EXPECT_FALSE(ctx.HasValue("result"));
    const float value = ctx.Get(node.input(0)).AsFloat()[0];
    ctx.Put("scratch", Tensor::FromFloat("", {}, {99}));
    ctx.PutShape("scratch_shape", {3});
    if (fail)
      throw std::invalid_argument("local function probe failure");
    ctx.Put(node.output(0), Tensor::FromFloat("", {}, {value + 1}));
  });
  rt.PutSequence("out", Sequence("out", DataType::FLOAT, {Tensor::FromFloat("", {}, {7})}));
  rt.PutShape("tmp", {42});
  rt.PutMap("map", core::runtime::Map("map", Tensor::FromInt64("", {1}, {5}),
                                      Tensor::FromFloat("", {1}, {8})));
  core::runtime::RuntimeValue value;
  value.fields.emplace("payload", core::runtime::RuntimeValue(Tensor::FromFloat("", {}, {9})));
  rt.PutValue("value", std::move(value));
  ASSERT_EQ(rt.values().count("value"), 1u);
  rt.Put("unrelated", Tensor::FromFloat("", {}, {10}));
  const uint32_t unrelated_slot = rt.ResolveValueSlot("unrelated");
  const uint64_t directory = rt.value_directory_identity();
  const Tensor *unrelated = &rt.GetTensor(unrelated_slot);
  const std::vector<uint32_t> caller_slots{unrelated_slot};
  rt.SetCurrentNodeValueSlots(&caller_slots, &caller_slots);
  for (const bool should_fail : {false, true, false}) {
    SCOPED_TRACE(should_fail);
    fail = should_fail;
    rt.Put("a", Tensor::FromFloat("", {}, {2}));
    rt.Put("x", Tensor::FromFloat("", {}, {-1}));
    const uint32_t x_slot = rt.ResolveValueSlot("x");
    if (should_fail) {
      EXPECT_THROW(session.Run(rt), std::invalid_argument);
      EXPECT_FLOAT_EQ(rt.GetTensor(x_slot).AsFloat()[0], -1);
    } else {
      ASSERT_NO_THROW(session.Run(rt));
      EXPECT_FLOAT_EQ(rt.GetTensor(x_slot).AsFloat()[0], 4);
    }
    EXPECT_EQ(rt.value_directory_identity(), directory);
    EXPECT_EQ(rt.current_input_slots(), &caller_slots);
    EXPECT_EQ(rt.current_output_slots(), &caller_slots);
    EXPECT_EQ(&rt.GetTensor(rt.CurrentInputSlot(0)), unrelated);
    EXPECT_EQ(&rt.GetTensor(unrelated_slot), unrelated);
    EXPECT_FLOAT_EQ(rt.Get("a").AsFloat()[0], 2);
    EXPECT_EQ(rt.GetShape("tmp"), (core::runtime::Shape{42}));
    EXPECT_FLOAT_EQ(rt.GetSequence("out").at(0).AsFloat()[0], 7);
    EXPECT_FLOAT_EQ(rt.GetMap("map").values.AsFloat()[0], 8);
    EXPECT_FLOAT_EQ(rt.values().at("value").fields.at("payload").tensor.AsFloat()[0], 9);
    EXPECT_FALSE(rt.HasValue("scratch"));
    EXPECT_FALSE(rt.HasValue("scratch_shape"));
  }
  EXPECT_EQ(calls, 5u);
}

// A local subgraph (e.g. the body of an If/Loop/Scan node) must start
// with a *copy* of the caller's tensor map so it can reference outer-scope
// names. Intermediates produced inside the subgraph must NOT be propagated
// back to the caller's tensor map: only the values declared as subgraph
// outputs are visible to the caller (under the node's output names).
TEST(RunModel, LocalSubgraphCopiesCallerTensorsButHidesIntermediates) {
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

  // ``then_branch`` references an outer-scope tensor ``outer`` (only
  // present in the caller's tensor map) via an Add node, and produces a
  // subgraph-local intermediate ``branch_tmp`` that must not leak back.
  AttributeProto *then_attr = if_node->add_attribute();
  then_attr->set_name("then_branch");
  then_attr->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *then_g = then_attr->add_g();
  then_g->set_name("then_graph");
  NodeProto *then_add = then_g->add_node();
  then_add->set_op_type("Add");
  then_add->add_input("outer");
  then_add->add_input("outer");
  then_add->add_output("branch_tmp");
  NodeProto *then_id = then_g->add_node();
  then_id->set_op_type("Identity");
  then_id->add_input("branch_tmp");
  then_id->add_output("z");
  then_g->add_output()->set_name("z");

  // Minimal else_branch, never taken in this test.
  AttributeProto *else_attr = if_node->add_attribute();
  else_attr->set_name("else_branch");
  else_attr->set_type(AttributeProto::AttributeType::GRAPH);
  GraphProto *else_g = else_attr->add_g();
  else_g->set_name("else_graph");
  NodeProto *else_id = else_g->add_node();
  else_id->set_op_type("Identity");
  else_id->add_input("outer");
  else_id->add_output("z");
  else_g->add_output()->set_name("z");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("cond", Tensor::FromBool("cond", {}, {1}));
  rt.Set("outer", Tensor::FromFloat("outer", {2}, {5.0f, 7.0f}));
  rt.Set("branch_tmp", Tensor::FromFloat("branch_tmp", {1}, {-1.0f}));
  rt.Set("z", Tensor::FromFloat("z", {1}, {-2.0f}));

  RunModelViaSession(model, rt);

  // The subgraph can see ``outer`` (caller's tensor map was copied into
  // the child) and produced the declared output.
  ASSERT_TRUE(rt.Has("out"));
  ASSERT_EQ(rt.Get("out").shape, (std::vector<int64_t>{2}));
  EXPECT_FLOAT_EQ(rt.Get("out").AsFloat()[0], 10.0f);
  EXPECT_FLOAT_EQ(rt.Get("out").AsFloat()[1], 14.0f);

  // The caller's pre-existing tensors are preserved.
  EXPECT_TRUE(rt.Has("cond"));
  EXPECT_TRUE(rt.Has("outer"));

  // Subgraph intermediates do NOT leak into the caller's tensor map.
  ASSERT_TRUE(rt.Has("branch_tmp"));
  EXPECT_FLOAT_EQ(rt.Get("branch_tmp").AsFloat()[0], -1.0f);
  // The subgraph's formal output name ``z`` (distinct from the node's
  // output name ``out``) likewise restores the caller's colliding value.
  ASSERT_TRUE(rt.Has("z"));
  EXPECT_FLOAT_EQ(rt.Get("z").AsFloat()[0], -2.0f);
}

// A model-local function whose body node references an attribute that is
// neither supplied at the call-site nor declared as a default must have that
// referenced attribute dropped (BindRefAttributes erase path), leaving the op
// to fall back on its schema default.
TEST(RunModel, ModelLocalFunctionUnresolvedRefAttributeIsDropped) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_os = model.add_opset_import();
  custom_os->set_domain("custom");
  custom_os->set_version(1);

  FunctionProto *func = model.add_functions();
  func->set_name("Leaky");
  func->set_domain("custom");
  func->add_input("x");
  func->add_output("out");
  {
    NodeProto *n = func->add_node();
    n->set_op_type("LeakyRelu");
    n->add_input("x");
    n->add_output("out");
    // References a call-site attribute that is never provided; it is dropped so
    // LeakyRelu uses its default alpha (0.01).
    AttributeProto *alpha = n->add_attribute();
    alpha->set_name("alpha");
    alpha->set_ref_attr_name("missing_alpha");
    alpha->set_type(AttributeProto::AttributeType::FLOAT);
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *call = g->add_node();
  call->set_op_type("Leaky");
  call->set_domain("custom");
  call->add_input("x");
  call->add_output("y");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat("x", {1}, {-1.0f}));
  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("y"));
  // Default alpha 0.01 applied to -1.0.
  EXPECT_NEAR(rt.Get("y").AsFloat()[0], -0.01f, 1e-6f);
}

// A model-local function body node with a plain (non-reference) sub-graph
// attribute containing a nested node that references a call-site attribute
// exercises the recursion into sub-graph attributes in BindRefAttributes.
TEST(RunModel, ModelLocalFunctionBindsRefAttributeInsideSubgraph) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_os = model.add_opset_import();
  custom_os->set_domain("custom");
  custom_os->set_version(1);

  FunctionProto *func = model.add_functions();
  func->set_name("CondLeaky");
  func->set_domain("custom");
  func->add_input("cond");
  func->add_input("x");
  func->add_output("out");
  func->add_attribute("alpha");
  {
    // If node with concrete (non-ref) branch graphs. The then-branch contains a
    // LeakyRelu node that references the call-site 'alpha' attribute, so
    // BindRefAttributes must recurse into the sub-graph to bind it.
    NodeProto *n = func->add_node();
    n->set_op_type("If");
    n->add_input("cond");
    n->add_output("out");

    AttributeProto *then_attr = n->add_attribute();
    then_attr->set_name("then_branch");
    then_attr->set_type(AttributeProto::AttributeType::GRAPH);
    GraphProto *then_g = then_attr->add_g();
    then_g->set_name("then_g");
    NodeProto *leaky = then_g->add_node();
    leaky->set_op_type("LeakyRelu");
    leaky->add_input("x");
    leaky->add_output("z");
    AttributeProto *alpha_ref = leaky->add_attribute();
    alpha_ref->set_name("alpha");
    alpha_ref->set_ref_attr_name("alpha");
    alpha_ref->set_type(AttributeProto::AttributeType::FLOAT);
    then_g->add_output()->set_name("z");

    AttributeProto *else_attr = n->add_attribute();
    else_attr->set_name("else_branch");
    else_attr->set_type(AttributeProto::AttributeType::GRAPH);
    GraphProto *else_g = else_attr->add_g();
    else_g->set_name("else_g");
    NodeProto *ident = else_g->add_node();
    ident->set_op_type("Identity");
    ident->add_input("x");
    ident->add_output("z");
    else_g->add_output()->set_name("z");
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *call = g->add_node();
  call->set_op_type("CondLeaky");
  call->set_domain("custom");
  call->add_input("cond");
  call->add_input("x");
  call->add_output("y");
  AttributeProto *alpha = call->add_attribute();
  alpha->set_name("alpha");
  alpha->set_type(AttributeProto::AttributeType::FLOAT);
  alpha->set_f(0.5f);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("cond", Tensor::FromBool("cond", {}, {1}));
  rt.Set("x", Tensor::FromFloat("x", {1}, {-2.0f}));
  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("y"));
  // Bound alpha 0.5 applied to -2.0 via the then-branch LeakyRelu.
  EXPECT_NEAR(rt.Get("y").AsFloat()[0], -1.0f, 1e-6f);
}

// A model-local function call with an empty input name skips binding that
// formal parameter (the empty-name guard in ModelLocalFunctionKernel::Run).
// The parameter must be unused by the body for the call to succeed.
TEST(RunModel, ModelLocalFunctionEmptyInputNameSkipsBinding) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_os = model.add_opset_import();
  custom_os->set_domain("custom");
  custom_os->set_version(1);

  FunctionProto *func = model.add_functions();
  func->set_name("FirstOnly");
  func->set_domain("custom");
  func->add_input("a");
  func->add_input("b"); // unused
  func->add_output("out");
  {
    NodeProto *n = func->add_node();
    n->set_op_type("Identity");
    n->add_input("a");
    n->add_output("out");
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *call = g->add_node();
  call->set_op_type("FirstOnly");
  call->set_domain("custom");
  call->add_input("x");
  call->add_input(""); // empty second input: binding skipped
  call->add_output("y");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat("x", {2}, {3.0f, 4.0f}));
  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("y"));
  const float *res = rt.Get("y").AsFloat();
  EXPECT_FLOAT_EQ(res[0], 3.0f);
  EXPECT_FLOAT_EQ(res[1], 4.0f);
}

// A model-local function call with an empty output name skips propagating that
// formal output back to the caller.
TEST(RunModel, ModelLocalFunctionEmptyOutputNameSkipsPropagation) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_os = model.add_opset_import();
  custom_os->set_domain("custom");
  custom_os->set_version(1);

  FunctionProto *func = model.add_functions();
  func->set_name("TwoOut");
  func->set_domain("custom");
  func->add_input("a");
  func->add_output("out0");
  func->add_output("out1");
  {
    NodeProto *n = func->add_node();
    n->set_op_type("Identity");
    n->add_input("a");
    n->add_output("out0");
  }
  {
    NodeProto *n = func->add_node();
    n->set_op_type("Identity");
    n->add_input("a");
    n->add_output("out1");
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *call = g->add_node();
  call->set_op_type("TwoOut");
  call->set_domain("custom");
  call->add_input("x");
  call->add_output("y");
  call->add_output(""); // empty second output: propagation skipped

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat("x", {2}, {5.0f, 6.0f}));
  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("y"));
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], 5.0f);
  EXPECT_FALSE(rt.Has(""));
}

// A model-local function defined in the default (empty) domain is registered
// under FunctionLookupKey's empty-domain branch (":<name>:<overload>").
TEST(RunModel, DefaultDomainModelLocalFunctionLookupKey) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);

  FunctionProto *func = model.add_functions();
  func->set_name("MyDefaultDomainFn");
  func->set_domain(""); // default (empty) domain
  func->add_input("a");
  func->add_output("out");
  {
    NodeProto *n = func->add_node();
    n->set_op_type("Identity");
    n->add_input("a");
    n->add_output("out");
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *node = g->add_node();
  node->set_op_type("Identity");
  node->add_input("x");
  node->add_output("y");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  RegisterModelFunctions(model, rt);

  // FunctionLookupKey formats an empty domain as a leading ':' separator.
  ASSERT_EQ(rt.functions().count("ai.onnx:MyDefaultDomainFn:"), 1u);
  EXPECT_EQ(rt.functions().at("ai.onnx:MyDefaultDomainFn:"), func);
}

// A model-local function body node carrying a repeated GRAPHS attribute whose
// nested graphs contain reference attributes exercises the ``graphs()``
// recursion branch of BindRefAttributes. The host node (Identity) ignores the
// extra attribute at run time.
TEST(RunModel, ModelLocalFunctionBindsRefAttributeInsideGraphsAttribute) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_os = model.add_opset_import();
  custom_os->set_domain("custom");
  custom_os->set_version(1);

  FunctionProto *func = model.add_functions();
  func->set_name("GraphsAttr");
  func->set_domain("custom");
  func->add_input("a");
  func->add_output("out");
  func->add_attribute("alpha");
  {
    NodeProto *n = func->add_node();
    n->set_op_type("Identity");
    n->add_input("a");
    n->add_output("out");
    // A repeated-graphs attribute whose single graph contains a node that
    // references the call-site 'alpha' attribute. BindRefAttributes recurses
    // into every graph of the attribute to bind such references.
    AttributeProto *graphs_attr = n->add_attribute();
    graphs_attr->set_name("extra_graphs");
    graphs_attr->set_type(AttributeProto::AttributeType::GRAPHS);
    GraphProto *sub = graphs_attr->add_graphs();
    sub->set_name("sub_g");
    NodeProto *inner = sub->add_node();
    inner->set_op_type("LeakyRelu");
    inner->add_input("a");
    inner->add_output("z");
    AttributeProto *alpha_ref = inner->add_attribute();
    alpha_ref->set_name("alpha");
    alpha_ref->set_ref_attr_name("alpha");
    alpha_ref->set_type(AttributeProto::AttributeType::FLOAT);
    sub->add_output()->set_name("z");
  }

  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *call = g->add_node();
  call->set_op_type("GraphsAttr");
  call->set_domain("custom");
  call->add_input("x");
  call->add_output("y");
  AttributeProto *alpha = call->add_attribute();
  alpha->set_name("alpha");
  alpha->set_type(AttributeProto::AttributeType::FLOAT);
  alpha->set_f(0.25f);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat("x", {2}, {1.0f, 2.0f}));
  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("y"));
  // Identity passes the input through unchanged.
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], 1.0f);
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[1], 2.0f);
}

} // namespace Test
