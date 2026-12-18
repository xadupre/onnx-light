// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_run_nodes_helpers.h"

#include "onnx_core/backend_test/test_case.h"
#include "onnx_extensions/kernels/kernels/rt/include_rt_kernels.h"
#include "onnx_proto/onnx_helper.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::DefaultOpset;
using core::runtime::DataType;
using core::runtime::ExecutionPlan;
using core::runtime::KernelContext;
using core::runtime::RunModel;
using core::runtime::RunNode;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeSession;
using core::runtime::Tensor;
using core::runtime::Tensors;

namespace Test {

using run_nodes_test::MakeNode;
using run_nodes_test::RunGraphViaSession;
using run_nodes_test::RunModelViaSession;

// ---------------------------------------------------------------------------
// RunGraph tests
// ---------------------------------------------------------------------------

TEST(RunGraph, InitializersLoadedAndNodesRun) {
  // Graph:  out = Add(x_input, w_init)
  //   x_input is provided by the caller; w_init comes from the initializer.
  TensorProto init_tp;
  init_tp.set_name("w_init");
  init_tp.ref_dims().push_back(2);
  init_tp.set_data_type(TensorProto::DataType::FLOAT);
  init_tp.add_float_data(10.0f);
  init_tp.add_float_data(20.0f);

  GraphProto graph;
  *graph.add_initializer() = init_tp;
  NodeProto *node = graph.add_node();
  node->set_op_type("Add");
  node->add_input("x_input");
  node->add_input("w_init");
  node->add_output("out");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x_input", Tensor::FromFloat("x_input", {2}, {1.0f, 2.0f}));

  RunGraphViaSession(graph, rt);

  ASSERT_TRUE(rt.Has("out"));
  const float *res = rt.Get("out").AsFloat();
  EXPECT_FLOAT_EQ(res[0], 11.0f);
  EXPECT_FLOAT_EQ(res[1], 22.0f);
}

TEST(RunGraph, CallerInputOverridesInitializer) {
  // When the caller has already seeded a name that is also an initializer,
  // the caller's value must win.
  TensorProto init_tp;
  init_tp.set_name("w");
  init_tp.ref_dims().push_back(1);
  init_tp.set_data_type(TensorProto::DataType::FLOAT);
  init_tp.add_float_data(999.0f); // should be ignored

  GraphProto graph;
  *graph.add_initializer() = init_tp;
  NodeProto *node = graph.add_node();
  node->set_op_type("Abs");
  node->add_input("w");
  node->add_output("out");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  // Override the initializer with the caller's value.
  rt.Set("w", Tensor::FromFloat("w", {1}, {-5.0f}));

  RunGraphViaSession(graph, rt);

  ASSERT_TRUE(rt.Has("out"));
  EXPECT_FLOAT_EQ(rt.Get("out").AsFloat()[0], 5.0f);
}

TEST(RunModel, DelayedInitializerLoadsFromFileAtRuntime) {
  namespace fs = std::filesystem;

  const fs::path weights_path =
      fs::temp_directory_path() / "onnx_light_delayed_initializer_file.bin";
  fs::remove(weights_path);
  {
    std::ofstream out(weights_path, std::ios::binary);
    ASSERT_TRUE(out.good());
    const char pad[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    out.write(pad, sizeof(pad));
    const float values[2] = {1.5f, -2.0f};
    out.write(reinterpret_cast<const char *>(values), sizeof(values));
  }

  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *rt_os = model.add_opset_import();
  rt_os->set_domain("ai.rt");
  rt_os->set_version(1);
  GraphProto *graph = model.add_graph();
  graph->set_name("main");
  graph->add_output()->set_name("Y");
  NodeProto *node = graph->add_node();
  node->set_op_type("DelayedInitializer");
  node->set_domain("ai.rt");
  node->add_output("Y");

  AttributeProto *shape = node->add_attribute();
  shape->set_name("shape");
  shape->set_type(AttributeProto::AttributeType::INTS);
  shape->add_ints(2);

  AttributeProto *dtype = node->add_attribute();
  dtype->set_name("dtype");
  dtype->set_type(AttributeProto::AttributeType::INT);
  dtype->set_i(static_cast<int64_t>(TensorProto::DataType::FLOAT));

  AttributeProto *load_device = node->add_attribute();
  load_device->set_name("load_device");
  load_device->set_type(AttributeProto::AttributeType::STRING);
  load_device->set_s("file");

  AttributeProto *runtime_device = node->add_attribute();
  runtime_device->set_name("runtime_device");
  runtime_device->set_type(AttributeProto::AttributeType::STRING);
  runtime_device->set_s("cpu");

  AttributeProto *filename = node->add_attribute();
  filename->set_name("filename");
  filename->set_type(AttributeProto::AttributeType::STRING);
  filename->set_s(weights_path.string());

  AttributeProto *offset = node->add_attribute();
  offset->set_name("offset");
  offset->set_type(AttributeProto::AttributeType::INT);
  offset->set_i(8);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("Y"));
  const Tensor &y = rt.Get("Y");
  EXPECT_EQ(y.data_type, static_cast<int32_t>(TensorProto::DataType::FLOAT));
  ASSERT_EQ(y.shape.size(), 1u);
  EXPECT_EQ(y.shape[0], 2);
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 1.5f);
  EXPECT_FLOAT_EQ(y.AsFloat()[1], -2.0f);
  fs::remove(weights_path);
}

TEST(RunModel, DelayedInitializerLoadsIntoCpuAtKernelInitialization) {
  namespace fs = std::filesystem;

  const fs::path weights_path =
      fs::temp_directory_path() / "onnx_light_delayed_initializer_cpu.bin";
  fs::remove(weights_path);
  {
    std::ofstream out(weights_path, std::ios::binary);
    ASSERT_TRUE(out.good());
    const float values[3] = {3.0f, 4.0f, 5.0f};
    out.write(reinterpret_cast<const char *>(values), sizeof(values));
  }

  NodeProto node = MakeNode("DelayedInitializer", {}, {"Y"}, "ai.rt");

  AttributeProto *shape = node.add_attribute();
  shape->set_name("shape");
  shape->set_type(AttributeProto::AttributeType::INTS);
  shape->add_ints(3);

  AttributeProto *dtype = node.add_attribute();
  dtype->set_name("dtype");
  dtype->set_type(AttributeProto::AttributeType::INT);
  dtype->set_i(static_cast<int64_t>(TensorProto::DataType::FLOAT));

  AttributeProto *load_device = node.add_attribute();
  load_device->set_name("load_device");
  load_device->set_type(AttributeProto::AttributeType::STRING);
  load_device->set_s("cpu");

  AttributeProto *runtime_device = node.add_attribute();
  runtime_device->set_name("runtime_device");
  runtime_device->set_type(AttributeProto::AttributeType::STRING);
  runtime_device->set_s("cpu");

  AttributeProto *filename = node.add_attribute();
  filename->set_name("filename");
  filename->set_type(AttributeProto::AttributeType::STRING);
  filename->set_s(weights_path.string());

  AttributeProto *offset = node.add_attribute();
  offset->set_name("offset");
  offset->set_type(AttributeProto::AttributeType::INT);
  offset->set_i(0);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  RunNode(node, rt);

  ASSERT_TRUE(rt.Has("Y"));
  const Tensor &y = rt.Get("Y");
  EXPECT_EQ(y.data_type, static_cast<int32_t>(TensorProto::DataType::FLOAT));
  ASSERT_EQ(y.shape.size(), 1u);
  EXPECT_EQ(y.shape[0], 3);
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 3.0f);
  EXPECT_FLOAT_EQ(y.AsFloat()[1], 4.0f);
  EXPECT_FLOAT_EQ(y.AsFloat()[2], 5.0f);
  fs::remove(weights_path);
}

TEST(RunModel, DelayedInitializerUsesAllocatorWhenProvided) {
  namespace fs = std::filesystem;

  const fs::path weights_path =
      fs::temp_directory_path() / "onnx_light_delayed_initializer_allocator.bin";
  fs::remove(weights_path);
  {
    std::ofstream out(weights_path, std::ios::binary);
    ASSERT_TRUE(out.good());
    const float values[2] = {10.0f, -3.5f};
    out.write(reinterpret_cast<const char *>(values), sizeof(values));
  }

  onnx_kernels::kernel::DelayedInitializer::Attributes attrs;
  attrs.shape = {2};
  attrs.dtype = static_cast<int32_t>(TensorProto::DataType::FLOAT);
  attrs.load_device = "file";
  attrs.runtime_device = "cpu";
  attrs.filename = weights_path.string();
  attrs.offset = 0;
  onnx_kernels::kernel::DelayedInitializer delayed(KernelContext(DefaultOpset(18)),
                                                   std::move(attrs));

  // SimpleRawBufferAllocator capacity counts buffer slots, not bytes.
  constexpr size_t kAllocatorSlotCapacity = 1;
  core::runtime::SimpleRawBufferAllocator alloc(kAllocatorSlotCapacity);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.allocator = &alloc});

  Tensor y = delayed(&rt);
  ASSERT_TRUE(y.has_allocation());
  EXPECT_EQ(y.allocation_owner(), &alloc);
  ASSERT_EQ(y.shape.size(), 1u);
  EXPECT_EQ(y.shape[0], 2);
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 10.0f);
  EXPECT_FLOAT_EQ(y.AsFloat()[1], -3.5f);

  fs::remove(weights_path);
}

TEST(RunModel, DelayedInitializerCpuLoadUsesConstructionAllocator) {
  namespace fs = std::filesystem;

  const fs::path weights_path =
      fs::temp_directory_path() / "onnx_light_delayed_initializer_cpu_alloc.bin";
  fs::remove(weights_path);
  {
    std::ofstream out(weights_path, std::ios::binary);
    ASSERT_TRUE(out.good());
    const float values[3] = {1.0f, 2.0f, 3.0f};
    out.write(reinterpret_cast<const char *>(values), sizeof(values));
  }

  // SimpleRawBufferAllocator capacity counts buffer slots, not bytes. One slot
  // is consumed by loaded_bytes_ at construction, and a second by the output
  // produced by operator() through the construction-time allocator.
  constexpr size_t kAllocatorSlotCapacity = 2;
  core::runtime::SimpleRawBufferAllocator alloc(kAllocatorSlotCapacity);

  KernelContext ctx(DefaultOpset(18));
  ctx.allocator = &alloc;

  onnx_kernels::kernel::DelayedInitializer::Attributes attrs;
  attrs.shape = {3};
  attrs.dtype = static_cast<int32_t>(TensorProto::DataType::FLOAT);
  attrs.load_device = "cpu";
  attrs.runtime_device = "cpu";
  attrs.filename = weights_path.string();
  attrs.offset = 0;
  // Construction with an allocator: loaded_bytes_ should be allocator-backed.
  onnx_kernels::kernel::DelayedInitializer delayed(ctx, std::move(attrs));

  // The internal buffer consumed one allocator slot at construction time.
  EXPECT_EQ(alloc.TotalAllocatedSize(), 3 * sizeof(float));

  // Calling operator() without a runtime allocator falls back to the
  // construction-time allocator, so the output is allocator-backed.
  Tensor y = delayed(nullptr);
  ASSERT_TRUE(y.has_allocation());
  EXPECT_EQ(y.allocation_owner(), &alloc);
  ASSERT_EQ(y.shape.size(), 1u);
  EXPECT_EQ(y.shape[0], 3);
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 1.0f);
  EXPECT_FLOAT_EQ(y.AsFloat()[1], 2.0f);
  EXPECT_FLOAT_EQ(y.AsFloat()[2], 3.0f);

  fs::remove(weights_path);
}

TEST(RunModel, DelayedInitializerCpuLoadWithBothAllocators) {
  namespace fs = std::filesystem;

  const fs::path weights_path =
      fs::temp_directory_path() / "onnx_light_delayed_initializer_cpu_both_alloc.bin";
  fs::remove(weights_path);
  {
    std::ofstream out(weights_path, std::ios::binary);
    ASSERT_TRUE(out.good());
    const float values[2] = {7.0f, -8.5f};
    out.write(reinterpret_cast<const char *>(values), sizeof(values));
  }

  // Allocator for the construction-time loaded_bytes_ buffer.
  // SimpleRawBufferAllocator capacity counts buffer slots, not bytes.
  constexpr size_t kConstructionAllocatorSlots = 1;
  core::runtime::SimpleRawBufferAllocator construction_alloc(kConstructionAllocatorSlots);

  KernelContext ctx(DefaultOpset(18));
  ctx.allocator = &construction_alloc;

  onnx_kernels::kernel::DelayedInitializer::Attributes attrs;
  attrs.shape = {2};
  attrs.dtype = static_cast<int32_t>(TensorProto::DataType::FLOAT);
  attrs.load_device = "cpu";
  attrs.runtime_device = "cpu";
  attrs.filename = weights_path.string();
  attrs.offset = 0;
  onnx_kernels::kernel::DelayedInitializer delayed(ctx, std::move(attrs));

  // Call operator() with a separate runtime allocator: the output must be
  // backed by the runtime allocator, not the construction-time allocator.
  constexpr size_t kRuntimeAllocatorSlots = 1;
  core::runtime::SimpleRawBufferAllocator runtime_alloc(kRuntimeAllocatorSlots);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.allocator = &runtime_alloc});

  Tensor y = delayed(&rt);
  ASSERT_TRUE(y.has_allocation());
  EXPECT_EQ(y.allocation_owner(), &runtime_alloc);
  ASSERT_EQ(y.shape.size(), 1u);
  EXPECT_EQ(y.shape[0], 2);
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 7.0f);
  EXPECT_FLOAT_EQ(y.AsFloat()[1], -8.5f);

  fs::remove(weights_path);
}

// ---------------------------------------------------------------------------
// RunFunction tests
// ---------------------------------------------------------------------------

TEST(RunFunction, NodesRun) {
  FunctionProto func;
  func.set_name("f");
  func.add_input("a");
  func.add_input("b");
  func.add_output("result");
  NodeProto *node = func.add_node();
  node->set_op_type("Mul");
  node->add_input("a");
  node->add_input("b");
  node->add_output("result");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("a", Tensor::FromFloat("a", {2}, {3.0f, 4.0f}));
  rt.Set("b", Tensor::FromFloat("b", {2}, {2.0f, 5.0f}));

  const ExecutionPlan &plan = rt.GetExecutionPlan(func);
  RuntimeSession session(plan);
  session.Run(rt);

  ASSERT_TRUE(rt.Has("result"));
  const float *res = rt.Get("result").AsFloat();
  EXPECT_FLOAT_EQ(res[0], 6.0f);
  EXPECT_FLOAT_EQ(res[1], 20.0f);
}

// ---------------------------------------------------------------------------
// RunModel tests
// ---------------------------------------------------------------------------

TEST(RunModel, GraphRun) {
  // Build a minimal ModelProto with a single Add node.
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  GraphProto *g = model.add_graph();
  g->set_name("test");
  NodeProto *node = g->add_node();
  node->set_op_type("Add");
  node->add_input("p");
  node->add_input("q");
  node->add_output("r");

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("p", Tensor::FromFloat("p", {3}, {1.0f, 2.0f, 3.0f}));
  rt.Set("q", Tensor::FromFloat("q", {3}, {4.0f, 5.0f, 6.0f}));

  RunModelViaSession(model, rt);

  ASSERT_TRUE(rt.Has("r"));
  const float *res = rt.Get("r").AsFloat();
  EXPECT_FLOAT_EQ(res[0], 5.0f);
  EXPECT_FLOAT_EQ(res[1], 7.0f);
  EXPECT_FLOAT_EQ(res[2], 9.0f);
}

TEST(RunModel, NoGraphThrows) {
  ModelProto model;
  model.set_ir_version(10);
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  EXPECT_THROW(RunModelViaSession(model, rt), std::invalid_argument);
}

// The convenience ``RunModel`` helper runs a whole model given named input
// tensors and returns its declared outputs, seeding both external inputs and
// the graph's initializers automatically.
TEST(RunModel, RunModelTensorInputsReturnsOutputs) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_domain("");
  os->set_version(18);

  GraphProto *graph = model.add_graph();
  graph->set_name("main");
  graph->add_input()->set_name("x");
  graph->add_input()->set_name("z");
  graph->add_output()->set_name("y");

  // y = Abs(x) + z, mirroring the shared model used by the Python tests.
  NodeProto *abs_node = graph->add_node();
  abs_node->set_op_type("Abs");
  abs_node->add_input("x");
  abs_node->add_output("t");
  NodeProto *add_node = graph->add_node();
  add_node->set_op_type("Add");
  add_node->add_input("t");
  add_node->add_input("z");
  add_node->add_output("y");

  Tensors inputs;
  inputs.push_back(Tensor::FromFloat("x", {3}, {1.0f, -2.0f, 3.0f}));
  inputs.push_back(Tensor::FromFloat("z", {3}, {10.0f, 20.0f, 30.0f}));

  Tensors outputs = RunModel(model, std::move(inputs));
  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_EQ(outputs[0].name, "y");
  EXPECT_FALSE(outputs[0].is_borrowed());
  ASSERT_EQ(outputs[0].element_count(), 3);
  const float *got = outputs[0].AsFloat();
  EXPECT_FLOAT_EQ(got[0], 11.0f);
  EXPECT_FLOAT_EQ(got[1], 22.0f);
  EXPECT_FLOAT_EQ(got[2], 33.0f);
}

// ``RunModel`` seeds the graph's initializers so a model needs only its
// non-initializer inputs supplied.
TEST(RunModel, RunModelSeedsInitializers) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_domain("");
  os->set_version(18);

  GraphProto *graph = model.add_graph();
  graph->set_name("main");
  graph->add_input()->set_name("x");
  graph->add_output()->set_name("y");

  // ``w`` is an initializer, only ``x`` is supplied at run time.
  const float weights[2] = {2.0f, 3.0f};
  TensorProto *init = graph->add_initializer();
  init->set_name("w");
  init->set_data_type(TensorProto::DataType::FLOAT);
  init->add_dims(2);
  std::vector<uint8_t> raw(sizeof(weights));
  std::memcpy(raw.data(), weights, sizeof(weights));
  init->set_raw_data(utils::ByteSpan(raw));

  NodeProto *node = graph->add_node();
  node->set_op_type("Add");
  node->add_input("x");
  node->add_input("w");
  node->add_output("y");

  Tensors inputs;
  inputs.push_back(Tensor::FromFloat("x", {2}, {1.0f, 1.0f}));
  Tensors outputs = RunModel(model, std::move(inputs));
  ASSERT_EQ(outputs.size(), 1u);
  ASSERT_EQ(outputs[0].element_count(), 2);
  const float *got = outputs[0].AsFloat();
  EXPECT_FLOAT_EQ(got[0], 3.0f);
  EXPECT_FLOAT_EQ(got[1], 4.0f);
}

// ``RunModel`` rejects a model without a graph.
TEST(RunModel, RunModelWithoutGraphThrows) {
  ModelProto model;
  model.set_ir_version(10);
  EXPECT_THROW(RunModel(model, Tensors{}), std::invalid_argument);
}

} // namespace Test
