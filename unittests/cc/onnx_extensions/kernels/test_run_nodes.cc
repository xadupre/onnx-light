// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_run_nodes_helpers.h"

#include "onnx_core/backend_test/test_case.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_proto/onnx_helper.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::DefaultOpset;
using core::runtime::ExecutionPlan;
using core::runtime::KernelContext;
using core::runtime::KernelDispatchTable;
using core::runtime::RunModel;
using core::runtime::RunNode;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeSession;
using core::runtime::Sequence;
using core::runtime::Tensor;

namespace Test {

using run_nodes_test::EnvVarGuard;
using run_nodes_test::MakeNode;
using run_nodes_test::RunModelViaSession;
using run_nodes_test::TempFileCleanupGuard;
using run_nodes_test::TestLambdaKernel;

TEST(RunNodes, DispatchTableContainsRegisteredOps) {
  const auto &table = KernelDispatchTable();
  // Spot-check the initial registered baseline of element-wise math ops.
  EXPECT_NE(table.find("ai.onnx:Add"), table.end());
  EXPECT_NE(table.find("ai.onnx:Sub"), table.end());
  EXPECT_NE(table.find("ai.onnx:Mul"), table.end());
  EXPECT_NE(table.find("ai.onnx:Div"), table.end());
  EXPECT_NE(table.find("ai.onnx:Neg"), table.end());
  EXPECT_NE(table.find("ai.onnx:Abs"), table.end());

  // Spot-check the extended registration set covering the rest of the
  // unary / binary / variadic / attribute-driven math + logical
  // kernels (see ``onnx_kernels/kernel_dispatch_table.cc``).
  // Unary math, no attributes.
  EXPECT_NE(table.find("ai.onnx:Cos"), table.end());
  EXPECT_NE(table.find("ai.onnx:Erf"), table.end());
  EXPECT_NE(table.find("ai.onnx:Sigmoid"), table.end());
  EXPECT_NE(table.find("ai.onnx:Tanh"), table.end());
  // Binary math (Gemm is attribute-driven; MatMul/Pow are not).
  EXPECT_NE(table.find("ai.onnx:Gemm"), table.end());
  EXPECT_NE(table.find("ai.onnx:MatMul"), table.end());
  EXPECT_NE(table.find("ai.onnx:Pow"), table.end());
  // Variadic reducers.
  EXPECT_NE(table.find("ai.onnx:Sum"), table.end());
  EXPECT_NE(table.find("ai.onnx:Max"), table.end());
  EXPECT_NE(table.find("ai.onnx:Min"), table.end());
  EXPECT_NE(table.find("ai.onnx:Mean"), table.end());
  // Reduction operators.
  EXPECT_NE(table.find("ai.onnx:ArgMax"), table.end());
  EXPECT_NE(table.find("ai.onnx:ArgMin"), table.end());
  EXPECT_NE(table.find("ai.onnx:ReduceL1"), table.end());
  EXPECT_NE(table.find("ai.onnx:ReduceL2"), table.end());
  EXPECT_NE(table.find("ai.onnx:ReduceLogSum"), table.end());
  EXPECT_NE(table.find("ai.onnx:ReduceLogSumExp"), table.end());
  EXPECT_NE(table.find("ai.onnx:ReduceMax"), table.end());
  EXPECT_NE(table.find("ai.onnx:ReduceMean"), table.end());
  EXPECT_NE(table.find("ai.onnx:ReduceMin"), table.end());
  EXPECT_NE(table.find("ai.onnx:ReduceProd"), table.end());
  EXPECT_NE(table.find("ai.onnx:ReduceSum"), table.end());
  EXPECT_NE(table.find("ai.onnx:ReduceSumSquare"), table.end());
  // Attribute-driven kernels.
  EXPECT_NE(table.find("ai.onnx:Softmax"), table.end());
  EXPECT_NE(table.find("ai.onnx:LeakyRelu"), table.end());
  EXPECT_NE(table.find("ai.onnx:HardSigmoid"), table.end());
  EXPECT_NE(table.find("ai.onnx:Selu"), table.end());
  EXPECT_NE(table.find("ai.onnx:Gelu"), table.end());
  EXPECT_NE(table.find("ai.onnx:Mod"), table.end());
  EXPECT_NE(table.find("ai.onnx:Clip"), table.end());
  EXPECT_NE(table.find("ai.onnx:Attention"), table.end());
  EXPECT_NE(table.find("ai.onnx:GRU"), table.end());
  EXPECT_NE(table.find("ai.onnx:NonMaxSuppression"), table.end());
  EXPECT_NE(table.find("ai.onnx:NonZero"), table.end());
  EXPECT_NE(table.find("ai.onnx:IsInf"), table.end());
  EXPECT_NE(table.find("ai.onnx:BitShift"), table.end());
  EXPECT_NE(table.find("ai.onnx:BitCast"), table.end());
  EXPECT_NE(table.find("ai.onnx:Einsum"), table.end());
  EXPECT_NE(table.find("ai.onnx:DFT"), table.end());
  EXPECT_NE(table.find("ai.onnx:TopK"), table.end());
  // Quantization kernels.
  EXPECT_NE(table.find("ai.onnx:QuantizeLinear"), table.end());
  EXPECT_NE(table.find("ai.onnx:DequantizeLinear"), table.end());
  EXPECT_NE(table.find("ai.onnx:DynamicQuantizeLinear"), table.end());
  // Generator kernels.
  EXPECT_NE(table.find("ai.onnx:EyeLike"), table.end());
  EXPECT_NE(table.find("ai.onnx:AffineGrid"), table.end());
  EXPECT_NE(table.find("ai.onnx:ImageDecoder"), table.end());
  // Tensor shape kernels.
  EXPECT_NE(table.find("ai.onnx:Cast"), table.end());
  EXPECT_NE(table.find("ai.onnx:Shape"), table.end());
  EXPECT_NE(table.find("ai.onnx:Size"), table.end());
  EXPECT_NE(table.find("ai.onnx:DepthToSpace"), table.end());
  EXPECT_NE(table.find("ai.onnx:Gather"), table.end());
  EXPECT_NE(table.find("ai.onnx:GatherND"), table.end());
  EXPECT_NE(table.find("ai.onnx:Pad"), table.end());
  // Logical / bitwise kernels.
  EXPECT_NE(table.find("ai.onnx:And"), table.end());
  EXPECT_NE(table.find("ai.onnx:Or"), table.end());
  EXPECT_NE(table.find("ai.onnx:Xor"), table.end());
  EXPECT_NE(table.find("ai.onnx:Not"), table.end());
  EXPECT_NE(table.find("ai.onnx:Equal"), table.end());
  EXPECT_NE(table.find("ai.onnx:Greater"), table.end());
  EXPECT_NE(table.find("ai.onnx:Less"), table.end());
  EXPECT_NE(table.find("ai.onnx:Where"), table.end());
  EXPECT_NE(table.find("ai.onnx:IsNaN"), table.end());
  EXPECT_NE(table.find("ai.onnx:BitwiseAnd"), table.end());
  EXPECT_NE(table.find("ai.onnx:BitwiseNot"), table.end());
  // ai.onnx.preview.training optimizers.
  EXPECT_NE(table.find("ai.onnx.preview.training:Adagrad"), table.end());
  EXPECT_NE(table.find("ai.onnx.preview.training:Adam"), table.end());
  EXPECT_NE(table.find("ai.onnx.preview.training:Momentum"), table.end());
  // ai.onnx.preview kernels.
  EXPECT_NE(table.find("ai.onnx.preview:FlexAttention"), table.end());
  // ai.onnx.ml kernels.
  EXPECT_NE(table.find("ai.onnx.ml:SVMRegressor"), table.end());
  EXPECT_NE(table.find("ai.onnx.ml:SVMClassifier"), table.end());
  EXPECT_NE(table.find("ai.onnx.ml:ArrayFeatureExtractor"), table.end());
  EXPECT_NE(table.find("ai.onnx.ml:Binarizer"), table.end());
  EXPECT_NE(table.find("ai.onnx.ml:Imputer"), table.end());
  EXPECT_NE(table.find("ai.onnx.ml:FeatureVectorizer"), table.end());
  EXPECT_NE(table.find("ai.onnx.ml:LabelEncoder"), table.end());
  // Linear attention (opset 27).
  EXPECT_NE(table.find("ai.onnx:LinearAttention"), table.end());
  // Normalization kernels.
  EXPECT_NE(table.find("ai.onnx:BatchNormalization"), table.end());
  // Sequence operators (opset 11+).
  EXPECT_NE(table.find("ai.onnx:SequenceConstruct"), table.end());
  EXPECT_NE(table.find("ai.onnx:SequenceEmpty"), table.end());
  EXPECT_NE(table.find("ai.onnx:SequenceAt"), table.end());
  EXPECT_NE(table.find("ai.onnx:SequenceErase"), table.end());
  EXPECT_NE(table.find("ai.onnx:SequenceInsert"), table.end());
  EXPECT_NE(table.find("ai.onnx:SequenceLength"), table.end());
  EXPECT_NE(table.find("ai.onnx:ConcatFromSequence"), table.end());
  EXPECT_NE(table.find("ai.onnx:SplitToSequence"), table.end());
  // Optional kernels (opset 15+).
  EXPECT_NE(table.find("ai.onnx:Optional"), table.end());
  EXPECT_NE(table.find("ai.onnx:OptionalGetElement"), table.end());
  EXPECT_NE(table.find("ai.onnx:OptionalHasElement"), table.end());
  // Text kernels (ai.onnx).
  EXPECT_NE(table.find("ai.onnx:RegexFullMatch"), table.end());
}

TEST(RunNodes, RunNodeSingleAdd) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Put("x", Tensor::FromFloat({3}, {1.0f, 2.0f, 3.0f}));
  rt.Put("y", Tensor::FromFloat({3}, {10.0f, 20.0f, 30.0f}));
  NodeProto node = MakeNode("Add", {"x", "y"}, {"z"});
  RunNode(node, rt);
  ASSERT_TRUE(rt.Has("z"));
  const Tensor &z = rt.Get("z");
  EXPECT_EQ(rt.ValueName(z.slot), "z");
  EXPECT_EQ(z.shape, std::vector<int64_t>({3}));
  ASSERT_EQ(z.element_count(), 3);
  const float *got = z.AsFloat();
  EXPECT_FLOAT_EQ(got[0], 11.0f);
  EXPECT_FLOAT_EQ(got[1], 22.0f);
  EXPECT_FLOAT_EQ(got[2], 33.0f);
}

TEST(RunNodes, RunNodeSplitRejectsNumOutputsAboveDeclaredOutputs) {
  const auto make_split = [](int64_t num_outputs) {
    NodeProto node = MakeNode("Split", {"x"}, {"y0", "y1"});
    AttributeProto *attr = node.add_attribute();
    attr->set_name("num_outputs");
    attr->set_type(AttributeProto::AttributeType::INT);
    attr->set_i(num_outputs);
    return node;
  };

  // A zero-length split axis lets any num_outputs through the kernel, so only
  // the check performed before allocating the outputs reports this error.
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Put("x", Tensor::FromFloat({0}, {}));
  try {
    RunNode(make_split(1000000), rt);
    FAIL() << "expected RunNode to reject num_outputs above the declared outputs";
  } catch (const std::invalid_argument &e) {
    const std::string msg = e.what();
    EXPECT_NE(msg.find("has num_outputs (1000000) larger than the number of node outputs (2)"),
              std::string::npos)
        << msg;
  }

  RunNode(make_split(2), rt);
  ASSERT_TRUE(rt.Has("y0"));
  ASSERT_TRUE(rt.Has("y1"));
  EXPECT_EQ(rt.Get("y0").shape, std::vector<int64_t>({0}));
  EXPECT_EQ(rt.Get("y1").shape, std::vector<int64_t>({0}));
}

TEST(RunNodes, RunNodeNonCpuDeviceWithoutKernelThrows) {
  // Add has no device-agnostic registration and must not run the CPU kernel.
  const core::symbolic::Device gpu = core::symbolic::MakeGPUDevice(0);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.device = gpu});
  EXPECT_EQ(rt.device(), gpu);
  rt.Put("x", Tensor::FromFloat({3}, {1.0f, 2.0f, 3.0f}));
  rt.Put("y", Tensor::FromFloat({3}, {10.0f, 20.0f, 30.0f}));
  NodeProto node = MakeNode("Add", {"x", "y"}, {"z"});
  try {
    RunNode(node, rt);
    FAIL() << "expected RunNode to throw for a non-CPU device";
  } catch (const std::invalid_argument &e) {
    const std::string msg = e.what();
    EXPECT_NE(msg.find("unsupported op_type 'Add'"), std::string::npos) << msg;
    EXPECT_NE(msg.find("on device 'GPU0'"), std::string::npos) << msg;
  }
  EXPECT_EQ(rt.current_input_slots(), nullptr);
  EXPECT_EQ(rt.current_output_slots(), nullptr);
}

TEST(RunNodes, RunNodeRestoresValueSlotsWhenKernelThrows) {
  using core::runtime::RegisterKernelFn;

  const std::string domain = "test.onnxlight.throwing_kernel";
  RegisterKernelFn(domain, "Throw", core::symbolic::Device::kCPU,
                   [](const NodeProto &node, RuntimeContext &,
                      const KernelContext &) -> std::unique_ptr<core::runtime::KernelBase> {
                     return std::make_unique<TestLambdaKernel>(
                         node, [](const NodeProto &, RuntimeContext &) {
                           throw std::invalid_argument("expected failure");
                         });
                   });

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({1}, {1}));
  const std::vector<uint32_t> outer_inputs{7};
  const std::vector<uint32_t> outer_outputs{11};
  rt.SetCurrentNodeValueSlots(&outer_inputs, &outer_outputs);
  const NodeProto node = MakeNode("Throw", {"x"}, {"y"}, domain);
  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
  EXPECT_EQ(rt.current_input_slots(), &outer_inputs);
  EXPECT_EQ(rt.current_output_slots(), &outer_outputs);
  rt.SetCurrentNodeValueSlots(nullptr, nullptr);
}

TEST(RunNodes, RunNodeDispatchesDeviceQualifiedKernel) {
  // A kernel registered for a specific device is keyed separately from the
  // CPU/default entry (see :cpp:func:`RegisterKernelFn`). Running a context
  // pinned to that device must resolve the device-qualified kernel rather than
  // falling back to the CPU one.
  using core::runtime::NodeKernelFn;
  using core::runtime::RegisterKernelFn;

  const core::symbolic::Device gpu = core::symbolic::MakeGPUDevice(0);
  const std::string domain = "test.onnxlight.device_dispatch";
  bool cpu_invoked = false;
  bool gpu_invoked = false;
  RegisterKernelFn(domain, "DeviceOp", core::symbolic::Device::kCPU,
                   [&cpu_invoked](const NodeProto &node, RuntimeContext &, const KernelContext &)
                       -> std::unique_ptr<core::runtime::KernelBase> {
                     return std::make_unique<TestLambdaKernel>(
                         node, [&cpu_invoked](const NodeProto &node, RuntimeContext &rt) {
                           cpu_invoked = true;
                           rt.Set(node.output(0), rt.Get(node.input(0)));
                         });
                   });
  RegisterKernelFn(domain, "DeviceOp", gpu,
                   [&gpu_invoked](const NodeProto &node, RuntimeContext &, const KernelContext &)
                       -> std::unique_ptr<core::runtime::KernelBase> {
                     return std::make_unique<TestLambdaKernel>(
                         node, [&gpu_invoked](const NodeProto &node, RuntimeContext &rt) {
                           gpu_invoked = true;
                           rt.Set(node.output(0), rt.Get(node.input(0)));
                         });
                   });

  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.device = gpu});
  rt.Put("x", Tensor::FromFloat({2}, {1.0f, 2.0f}));
  NodeProto node = MakeNode("DeviceOp", {"x"}, {"y"}, domain);
  RunNode(node, rt);
  EXPECT_TRUE(gpu_invoked);
  EXPECT_FALSE(cpu_invoked);
  ASSERT_TRUE(rt.Has("y"));
}

TEST(RunNodes, RunNodeClearResetsStateButKeepsSettings) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.events_enabled = true});
  rt.set_release_intermediates(true);
  rt.Put("x", Tensor::FromFloat({3}, {1.0f, 2.0f, 3.0f}));
  rt.Put("y", Tensor::FromFloat({3}, {10.0f, 20.0f, 30.0f}));
  NodeProto node = MakeNode("Add", {"x", "y"}, {"z"});
  RunNode(node, rt);
  ASSERT_FALSE((rt.Count<Tensor>() == 0));
  ASSERT_FALSE(rt.events().empty());

  rt.Clear();

  // Tensor map, sequence map and event log are reset.
  EXPECT_TRUE((rt.Count<Tensor>() == 0));
  EXPECT_TRUE((rt.Count<Sequence>() == 0));
  EXPECT_TRUE(rt.events().empty());
  EXPECT_EQ(rt.current_node_index(), -1);
  // Settings survive the reset.
  EXPECT_TRUE(rt.events_enabled());
  EXPECT_TRUE(rt.release_intermediates());

  // The context can be reused for a fresh run after clearing.
  rt.Put("x", Tensor::FromFloat({3}, {4.0f, 5.0f, 6.0f}));
  rt.Put("y", Tensor::FromFloat({3}, {40.0f, 50.0f, 60.0f}));
  RunNode(node, rt);
  ASSERT_TRUE(rt.Has("z"));
  const float *got = rt.Get("z").AsFloat();
  ASSERT_EQ(rt.Get("z").element_count(), 3);
  EXPECT_FLOAT_EQ(got[0], 44.0f);
  EXPECT_FLOAT_EQ(got[1], 55.0f);
  EXPECT_FLOAT_EQ(got[2], 66.0f);
}

TEST(RunNodes, VerboseRunNodeLogsThroughLoggerDestination) {
  const uint64_t time_seed =
      static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  const uint64_t thread_seed =
      static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
  std::mt19937_64 rng(time_seed ^ thread_seed);
  const std::filesystem::path log_path =
      std::filesystem::temp_directory_path() /
      ("onnx_light_verbose_progress_" + std::to_string(rng()) + ".log");
  TempFileCleanupGuard cleanup(log_path);
  EnvVarGuard guard("ONNX_LIGHT_LOG");
#ifdef _WIN32
  _putenv_s("ONNX_LIGHT_LOG", log_path.string().c_str());
#else
  setenv("ONNX_LIGHT_LOG", log_path.string().c_str(), 1);
#endif

  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.verbose = 1});

  rt.RegisterCustomKernel(
      "com.acme", "VerboseProbe",
      [](const NodeProto &node,
         RuntimeContext & /*unused*/) -> std::unique_ptr<core::runtime::KernelBase> {
        // Intentional no-op kernel: this test only verifies verbose logging
        // plumbing in RunNode.
        return std::make_unique<TestLambdaKernel>(
            node, [](const NodeProto & /*unused*/, RuntimeContext & /*unused*/) {});
      });

  NodeProto node = MakeNode("VerboseProbe", {}, {}, "com.acme");
  RunNode(node, rt);

  ASSERT_TRUE(std::filesystem::exists(log_path));
  std::ifstream in(log_path);
  ASSERT_TRUE(in.is_open());
  std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  EXPECT_NE(content.find("[ReferenceEvaluator]"), std::string::npos);
  EXPECT_NE(content.find("com.acme::VerboseProbe() -> ()"), std::string::npos);
}

TEST(RunNodes, RunNodesOnRepeatedProtoFieldChain) {
  // Builds the small graph:  t = Mul(x, y);  out = Sub(t, z)
  // and runs it by building a free-standing ExecutionPlan over a
  // RepeatedProtoField<NodeProto> (mirroring how a caller would feed
  // ``graph.node()``) and driving it through a RuntimeSession.
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Put("x", Tensor::FromFloat({2}, {1.0f, 2.0f}));
  rt.Put("y", Tensor::FromFloat({2}, {3.0f, 4.0f}));
  rt.Put("z", Tensor::FromFloat({2}, {0.5f, 0.25f}));

  utils::RepeatedProtoField<NodeProto> nodes;
  *nodes.Add() = MakeNode("Mul", {"x", "y"}, {"t"});
  *nodes.Add() = MakeNode("Sub", {"t", "z"}, {"out"});

  core::runtime::ExecutionPlan plan(nodes, {});
  core::runtime::RuntimeSession session(plan);
  session.Run(rt);

  ASSERT_TRUE(rt.Has("t"));
  ASSERT_TRUE(rt.Has("out"));
  const float *out = rt.Get("out").AsFloat();
  ASSERT_EQ(rt.Get("out").element_count(), 2);
  EXPECT_FLOAT_EQ(out[0], 1.0f * 3.0f - 0.5f);
  EXPECT_FLOAT_EQ(out[1], 2.0f * 4.0f - 0.25f);
  EXPECT_EQ(rt.ValueName(rt.Get("out").slot), "out");
}

TEST(RunNodes, RunNodesOnIteratorRangeFromVector) {
  // Same graph, but the node list starts out as a std::vector<NodeProto>;
  // it is converted to a RepeatedProtoField<NodeProto> (which any container
  // of NodeProto converts to) before building the ExecutionPlan / session,
  // so any container works.
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Put("a", Tensor::FromFloat({1}, {6.0f}));
  rt.Put("b", Tensor::FromFloat({1}, {2.0f}));

  std::vector<NodeProto> nodes;
  nodes.push_back(MakeNode("Div", {"a", "b"}, {"q"})); // q = 3
  nodes.push_back(MakeNode("Neg", {"q"}, {"out"}));    // out = -3

  utils::RepeatedProtoField<NodeProto> node_field(nodes);
  core::runtime::ExecutionPlan plan(node_field, {});
  core::runtime::RuntimeSession session(plan);
  session.Run(rt);

  const float *out = rt.Get("out").AsFloat();
  ASSERT_EQ(rt.Get("out").element_count(), 1);
  EXPECT_FLOAT_EQ(out[0], -3.0f);
}

TEST(RunNodes, RunNodeUnsupportedOpTypeThrows) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Put("x", Tensor::FromFloat({1}, {1.0f}));
  NodeProto node = MakeNode("ThisOpDoesNotExist", {"x"}, {"y"});
  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
}

TEST(RunNodes, RunNodeMissingInputThrows) {
  RuntimeContext rt(KernelContext(DefaultOpset(18))); // empty: "x" is not present
  NodeProto node = MakeNode("Abs", {"x"}, {"y"});
  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
}

TEST(RunNodes, RunNodeWrongInputCountThrows) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Put("x", Tensor::FromFloat({1}, {1.0f}));
  // Add expects two inputs but we only declare one.
  NodeProto node = MakeNode("Add", {"x"}, {"y"});
  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Custom kernel registration through RuntimeContext::RegisterCustomKernel.
// ---------------------------------------------------------------------------

// A custom kernel registered for an op outside the built-in dispatch table
// is invoked by RunNode; its output is written back to the RuntimeContext.
TEST(RunNodes, RunNodeDispatchesCustomKernelForUnknownOp) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({3}, {1.0f, 2.0f, 3.0f}));

  int call_count = 0;
  rt.RegisterCustomKernel("my.domain", "Scale",
                          [&call_count](const NodeProto &node, RuntimeContext &ctx) {
                            ++call_count;
                            // Read the "factor" attribute (default 1.0f).
                            float factor = 1.0f;
                            for (int i = 0; i < node.attribute_size(); ++i) {
                              const AttributeProto &a = node.attribute(i);
                              if (a.name() == "factor") {
                                factor = a.f();
                              }
                            }
                            const Tensor &in = ctx.Get(node.input(0));
                            std::vector<float> out(static_cast<size_t>(in.element_count()));
                            const float *src = in.AsFloat();
                            for (size_t i = 0; i < out.size(); ++i) {
                              out[i] = src[i] * factor;
                            }
                            ctx.Put(node.output(0), Tensor::FromFloat(in.shape, out));
                          });

  NodeProto node = MakeNode("Scale", {"x"}, {"y"}, "my.domain");
  AttributeProto *attr = node.add_attribute();
  attr->set_name("factor");
  attr->set_type(AttributeProto::AttributeType::FLOAT);
  attr->set_f(3.0f);

  RunNode(node, rt);
  EXPECT_EQ(call_count, 1);
  const Tensor &y = rt.Get("y");
  ASSERT_EQ(y.element_count(), 3);
  const float *yp = y.AsFloat();
  EXPECT_FLOAT_EQ(yp[0], 3.0f);
  EXPECT_FLOAT_EQ(yp[1], 6.0f);
  EXPECT_FLOAT_EQ(yp[2], 9.0f);
}

// A custom kernel registered under the default ONNX domain overrides the
// built-in dispatch-table entry with the same key.
TEST(RunNodes, RunNodeCustomKernelOverridesBuiltin) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({3}, {-1.0f, -2.0f, -3.0f}));

  // Replace Abs with negation: a custom override must take precedence over
  // the entry that KernelDispatchTable() would otherwise resolve.
  rt.RegisterCustomKernel("", "Abs", [](const NodeProto &node, RuntimeContext &ctx) {
    const Tensor &in = ctx.Get(node.input(0));
    std::vector<float> out(static_cast<size_t>(in.element_count()));
    const float *src = in.AsFloat();
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] = -src[i];
    }
    ctx.Put(node.output(0), Tensor::FromFloat(in.shape, out));
  });

  NodeProto node = MakeNode("Abs", {"x"}, {"y"});
  RunNode(node, rt);

  const Tensor &y = rt.Get("y");
  ASSERT_EQ(y.element_count(), 3);
  const float *yp = y.AsFloat();
  EXPECT_FLOAT_EQ(yp[0], 1.0f);
  EXPECT_FLOAT_EQ(yp[1], 2.0f);
  EXPECT_FLOAT_EQ(yp[2], 3.0f);
}

// Unregistering a custom kernel that overrode a built-in op restores the
// built-in original: the next RunNode dispatches to KernelDispatchTable()
// again. UnregisterCustomKernel returns true when an entry was removed.
TEST(RunNodes, UnregisterCustomKernelRestoresBuiltin) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({3}, {-1.0f, -2.0f, -3.0f}));

  // Override Abs with negation, then verify the override is used.
  rt.RegisterCustomKernel("", "Abs", [](const NodeProto &node, RuntimeContext &ctx) {
    const Tensor &in = ctx.Get(node.input(0));
    std::vector<float> out(static_cast<size_t>(in.element_count()));
    const float *src = in.AsFloat();
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] = -src[i];
    }
    ctx.Put(node.output(0), Tensor::FromFloat(in.shape, out));
  });

  NodeProto node = MakeNode("Abs", {"x"}, {"y"});
  RunNode(node, rt);
  {
    const Tensor &y = rt.Get("y");
    ASSERT_EQ(y.element_count(), 3);
    const float *yp = y.AsFloat();
    EXPECT_FLOAT_EQ(yp[0], 1.0f);
    EXPECT_FLOAT_EQ(yp[1], 2.0f);
    EXPECT_FLOAT_EQ(yp[2], 3.0f);
  }

  // The empty domain is normalised to "ai.onnx", so unregistering with the
  // explicit "ai.onnx" domain removes the same entry.
  EXPECT_TRUE(rt.UnregisterCustomKernel("ai.onnx", "Abs"));

  // The built-in Abs is restored: negatives become their absolute value.
  RunNode(node, rt);
  {
    const Tensor &y = rt.Get("y");
    ASSERT_EQ(y.element_count(), 3);
    const float *yp = y.AsFloat();
    EXPECT_FLOAT_EQ(yp[0], 1.0f);
    EXPECT_FLOAT_EQ(yp[1], 2.0f);
    EXPECT_FLOAT_EQ(yp[2], 3.0f);
  }

  // A second unregister for the same key finds nothing to remove.
  EXPECT_FALSE(rt.UnregisterCustomKernel("", "Abs"));
}

// Unregistering a custom-only op (one with no built-in dispatch entry) makes
// RunNode fail again with std::invalid_argument, matching the pre-registration
// behaviour.
TEST(RunNodes, UnregisterCustomKernelForUnknownOpFailsAgain) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({3}, {1.0f, 2.0f, 3.0f}));

  rt.RegisterCustomKernel("my.domain", "Scale", [](const NodeProto &node, RuntimeContext &ctx) {
    const Tensor &in = ctx.Get(node.input(0));
    std::vector<float> out(static_cast<size_t>(in.element_count()));
    const float *src = in.AsFloat();
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] = src[i] * src[i];
    }
    ctx.Put(node.output(0), Tensor::FromFloat(in.shape, out));
  });

  NodeProto node = MakeNode("Scale", {"x"}, {"y"}, "my.domain");
  RunNode(node, rt);
  EXPECT_EQ(rt.Get("y").element_count(), 3);

  EXPECT_TRUE(rt.UnregisterCustomKernel("my.domain", "Scale"));
  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
}

TEST(RunNodes, CustomKernelUnregisterNormalizesEveryDefaultDomainAlias) {
  for (const std::string registered : {"", "ai.onnx", "onnx.ai"}) {
    for (const std::string removed : {"", "ai.onnx", "onnx.ai"}) {
      RuntimeContext runtime(KernelContext(DefaultOpset(18)));
      runtime.RegisterCustomKernel(registered, "Abs", [](const NodeProto &, RuntimeContext &) {});
      EXPECT_TRUE(runtime.UnregisterCustomKernel(removed, "Abs"));
      EXPECT_FALSE(runtime.UnregisterCustomKernel(registered, "Abs"));
    }
  }
}

// Running the model chains a built-in kernel and a custom kernel together;
// the CustomKernelMap survives across nodes within the same context.
TEST(RunModel, CustomKernelChainsWithBuiltinKernels) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_version(18);
  OperatorSetIdProto *custom_os = model.add_opset_import();
  custom_os->set_domain("my.domain");
  custom_os->set_version(1);

  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *n1 = g->add_node();
  n1->set_op_type("Abs");
  n1->add_input("x");
  n1->add_output("a");
  NodeProto *n2 = g->add_node();
  n2->set_op_type("Scale");
  n2->set_domain("my.domain");
  n2->add_input("a");
  n2->add_output("y");
  AttributeProto *attr = n2->add_attribute();
  attr->set_name("factor");
  attr->set_type(AttributeProto::AttributeType::FLOAT);
  attr->set_f(2.0f);

  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({3}, {-1.0f, -2.0f, -3.0f}));
  rt.RegisterCustomKernel("my.domain", "Scale", [](const NodeProto &node, RuntimeContext &ctx) {
    float factor = 1.0f;
    for (int i = 0; i < node.attribute_size(); ++i) {
      if (node.attribute(i).name() == "factor") {
        factor = node.attribute(i).f();
      }
    }
    const Tensor &in = ctx.Get(node.input(0));
    std::vector<float> out(static_cast<size_t>(in.element_count()));
    const float *src = in.AsFloat();
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] = src[i] * factor;
    }
    ctx.Put(node.output(0), Tensor::FromFloat(in.shape, out));
  });

  RunModelViaSession(model, rt);
  const Tensor &y = rt.Get("y");
  ASSERT_EQ(y.element_count(), 3);
  const float *yp = y.AsFloat();
  EXPECT_FLOAT_EQ(yp[0], 2.0f);
  EXPECT_FLOAT_EQ(yp[1], 4.0f);
  EXPECT_FLOAT_EQ(yp[2], 6.0f);
}

// Without a registered custom kernel, an unknown op fails as before.
TEST(RunNodes, RunNodeUnknownOpWithoutCustomKernelThrows) {
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({3}, {1.0f, 2.0f, 3.0f}));
  NodeProto node = MakeNode("Scale", {"x"}, {"y"}, "my.domain");
  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Global (process-wide) custom kernel registration through
// core::runtime::RegisterGlobalCustomKernel.
// ---------------------------------------------------------------------------

// A globally registered custom kernel is picked up by RunNode on any
// RuntimeContext, without registering it on that context. Cleared afterwards
// so the registration does not leak into other tests.
TEST(RunNodes, RunNodeDispatchesGlobalCustomKernelForUnknownOp) {
  core::runtime::ClearGlobalCustomKernels();
  core::runtime::RegisterGlobalCustomKernel(
      "my.domain", "Scale", [](const NodeProto &node, RuntimeContext &ctx) {
        float factor = 1.0f;
        for (int i = 0; i < node.attribute_size(); ++i) {
          if (node.attribute(i).name() == "factor") {
            factor = node.attribute(i).f();
          }
        }
        const Tensor &in = ctx.Get(node.input(0));
        std::vector<float> out(static_cast<size_t>(in.element_count()));
        const float *src = in.AsFloat();
        for (size_t i = 0; i < out.size(); ++i) {
          out[i] = src[i] * factor;
        }
        ctx.Put(node.output(0), Tensor::FromFloat(in.shape, out));
      });

  NodeProto node = MakeNode("Scale", {"x"}, {"y"}, "my.domain");
  AttributeProto *attr = node.add_attribute();
  attr->set_name("factor");
  attr->set_type(AttributeProto::AttributeType::FLOAT);
  attr->set_f(3.0f);

  // A fresh context that never called RegisterCustomKernel still resolves the
  // globally registered kernel.
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  rt.Set("x", Tensor::FromFloat({3}, {1.0f, 2.0f, 3.0f}));
  RunNode(node, rt);
  const Tensor &y = rt.Get("y");
  ASSERT_EQ(y.element_count(), 3);
  const float *yp = y.AsFloat();
  EXPECT_FLOAT_EQ(yp[0], 3.0f);
  EXPECT_FLOAT_EQ(yp[1], 6.0f);
  EXPECT_FLOAT_EQ(yp[2], 9.0f);

  // Unregistering the global kernel makes the unknown op fail again.
  EXPECT_TRUE(core::runtime::UnregisterGlobalCustomKernel("my.domain", "Scale"));
  EXPECT_FALSE(core::runtime::UnregisterGlobalCustomKernel("my.domain", "Scale"));
  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
}

// A per-context custom kernel overrides a global one for the same key, while
// the global kernel still overrides the built-in dispatch entry.
TEST(RunNodes, PerContextCustomKernelOverridesGlobalCustomKernel) {
  core::runtime::ClearGlobalCustomKernels();
  // Global override of Abs multiplies by 10 (distinct from both the built-in
  // Abs and the per-context override below).
  core::runtime::RegisterGlobalCustomKernel(
      "", "Abs", [](const NodeProto &node, RuntimeContext &ctx) {
        const Tensor &in = ctx.Get(node.input(0));
        std::vector<float> out(static_cast<size_t>(in.element_count()));
        const float *src = in.AsFloat();
        for (size_t i = 0; i < out.size(); ++i) {
          out[i] = src[i] * 10.0f;
        }
        ctx.Put(node.output(0), Tensor::FromFloat(in.shape, out));
      });

  NodeProto node = MakeNode("Abs", {"x"}, {"y"});

  // With only the global kernel registered, the global override applies.
  {
    RuntimeContext rt(KernelContext(DefaultOpset(18)));
    rt.Set("x", Tensor::FromFloat({3}, {1.0f, 2.0f, 3.0f}));
    RunNode(node, rt);
    const float *yp = rt.Get("y").AsFloat();
    EXPECT_FLOAT_EQ(yp[0], 10.0f);
    EXPECT_FLOAT_EQ(yp[1], 20.0f);
    EXPECT_FLOAT_EQ(yp[2], 30.0f);
  }

  // A per-context override (negation) takes precedence over the global one.
  {
    RuntimeContext rt(KernelContext(DefaultOpset(18)));
    rt.Set("x", Tensor::FromFloat({3}, {1.0f, 2.0f, 3.0f}));
    rt.RegisterCustomKernel("", "Abs", [](const NodeProto &node, RuntimeContext &ctx) {
      const Tensor &in = ctx.Get(node.input(0));
      std::vector<float> out(static_cast<size_t>(in.element_count()));
      const float *src = in.AsFloat();
      for (size_t i = 0; i < out.size(); ++i) {
        out[i] = -src[i];
      }
      ctx.Put(node.output(0), Tensor::FromFloat(in.shape, out));
    });
    RunNode(node, rt);
    const float *yp = rt.Get("y").AsFloat();
    EXPECT_FLOAT_EQ(yp[0], -1.0f);
    EXPECT_FLOAT_EQ(yp[1], -2.0f);
    EXPECT_FLOAT_EQ(yp[2], -3.0f);
  }

  core::runtime::ClearGlobalCustomKernels();
  EXPECT_TRUE(core::runtime::GlobalCustomKernels().empty());
}

} // namespace Test
