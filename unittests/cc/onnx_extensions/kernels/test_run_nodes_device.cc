// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_run_nodes_helpers.h"

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/compute/inplace_reuse_types.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/memory/device_arena.h"
#include "onnx_proto/onnx_helper.h"

#include <cstring>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::DefaultOpset;
using core::runtime::DataType;
using core::runtime::ExecutionPlan;
using core::runtime::KernelContext;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeSession;
using core::runtime::RuntimeSessionOptions;
using core::runtime::Tensor;

namespace Test {

using run_nodes_test::AddOpsetImport;
using run_nodes_test::MakeNode;

namespace {
class ExternalFloatStorage final : public core::runtime::DeviceStorage {
public:
  core::symbolic::Device device() const noexcept override { return core::symbolic::Device::kGPU0; }
  void *data() const noexcept override { return &value_; }
  size_t size_bytes() const noexcept override { return sizeof(value_); }

private:
  mutable float value_ = 0;
};
} // namespace

TEST(SubgraphSession, PassThroughBindingPreservesExternalDeviceStorage) {
  const auto storage = std::make_shared<ExternalFloatStorage>();
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.device = storage->device()});
  GraphProto graph;
  graph.add_input()->set_name("value");
  graph.add_output()->set_name("value");
  core::runtime::SubgraphSession session(graph);
  rt.Set("value", Tensor::FromFloat("", {1}, {9}));

  std::vector<std::pair<std::string, Tensor>> bindings;
  bindings.emplace_back("value", Tensor::FromDeviceStorage("", DataType::FLOAT, {1}, storage));
  const auto outputs = session.Run(std::move(bindings), rt);

  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_EQ(outputs.front().device_storage(), storage);
  EXPECT_EQ(rt.Get("value").AsFloat()[0], 9);
}

TEST(RunNodes, IfPassThroughCapturesPreserveExternalDeviceStorage) {
  using core::runtime::Map;
  using core::runtime::RuntimeValue;
  const auto storage = std::make_shared<ExternalFloatStorage>();
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.device = storage->device()});
  auto make_device_tensor = [&] {
    return Tensor::FromDeviceStorage("", DataType::FLOAT, {1}, storage);
  };
  float host = 7;
  std::vector<RuntimeValue> elements;
  elements.emplace_back(make_device_tensor());
  elements.emplace_back(Tensor::Borrow("", DataType::FLOAT, {1},
                                       reinterpret_cast<const uint8_t *>(&host), sizeof(host)));
  RuntimeValue capture;
  capture.fields.emplace("sequence", RuntimeValue(std::move(elements)));
  rt.PutValue("capture", std::move(capture));
  rt.PutMap("map", Map("", Tensor::FromInt64("", {1}, {1}), make_device_tensor()));
  rt.Set("cond", Tensor::FromBool("", {}, {true}));
  NodeProto node = MakeNode("If", {"cond"}, {"result", "map_result"});
  for (const char *name : {"then_branch", "else_branch"}) {
    auto *attribute = node.add_attribute();
    attribute->set_name(name);
    attribute->set_type(AttributeProto::GRAPH);
    auto *branch = attribute->mutable_g();
    branch->add_output()->set_name("capture");
    branch->add_output()->set_name("map");
  }

  core::runtime::RunNode(node, rt);

  const auto &source = rt.GetValue("capture");
  EXPECT_EQ(source.fields.at("sequence").elements.at(0).tensor.device_storage(), storage);
  EXPECT_THROW(source.DeepCopy(), std::invalid_argument);
  host = -1;
  const auto &result = rt.GetValue("result").fields.at("sequence").elements;
  EXPECT_EQ(result.at(0).tensor.device_storage(), storage);
  EXPECT_EQ(result.at(1).tensor.AsFloat()[0], 7);
  EXPECT_EQ(rt.GetMap("map_result").values.device_storage(), storage);
}

TEST(RuntimeSession, DeviceAgnosticKernelsShareGpuStorage) {
  using core::symbolic::Device;
  class SyntheticStorage : public core::runtime::DeviceStorage {
  public:
    Device device() const noexcept override { return Device::kGPU8191; }
    void *data() const noexcept override { return data_; }
    size_t size_bytes() const noexcept override { return sizeof(data_); }

  private:
    mutable float data_[6]{};
  };
  class NoAllocationArena : public core::runtime::DeviceArena {
  public:
    NoAllocationArena() : DeviceArena(Device::kGPU8191) {}

  protected:
    std::unique_ptr<core::runtime::DeviceBlock> AllocateBlock(size_t) override {
      throw std::logic_error("The view and shape kernels must not allocate device storage.");
    }
  };

  ModelProto model;
  model.add_opset("", 26);
  GraphProto &graph = *model.add_graph();
  for (const char *name : {"x", "axes", "index", "expand_shape"})
    graph.add_input()->set_name(name);
  for (const char *name : {"y", "dims", "size"})
    graph.add_output()->set_name(name);
  graph.add_node("Identity", {"x"}, {"id"});
  graph.add_node("Squeeze", {"id", "axes"}, {"squeezed"});
  graph.add_node("Unsqueeze", {"squeezed", "axes"}, {"unsqueezed"});
  graph.add_node("Flatten", {"unsqueezed"}, {"flat"});
  graph.add_node("Shape", {"x"}, {"dims"});
  graph.add_node("Size", {"flat"}, {"size"});
  graph.add_node("Identity", {"dims"}, {"target"});
  graph.add_node("Reshape", {"flat", "target"}, {"reshaped"});
  graph.add_node("Expand", {"reshaped", "expand_shape"}, {"expanded"});
  AddAttribute(graph.add_node("Transpose", {"expanded"}, {"transposed"}), "perm",
               std::vector<int64_t>{1, 0, 2});
  AddAttribute(graph.add_node("Cast", {"transposed"}, {"cast"}), "to",
               static_cast<int64_t>(DataType::FLOAT));
  graph.add_node("Dropout", {"cast"}, {"dropped", ""});
  AddAttribute(graph.add_node("BitCast", {"dropped"}, {"bits"}), "to",
               static_cast<int64_t>(DataType::INT32));
  graph.add_node("SequenceConstruct", {"bits"}, {"seq"});
  graph.add_node("SequenceInsert", {"seq", "bits"}, {"inserted"});
  graph.add_node("SequenceErase", {"inserted", "index"}, {"erased"});
  auto *body_attr = graph.add_node("SequenceMap", {"erased"}, {"mapped"}).add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(AttributeProto::GRAPH);
  GraphProto &body = *body_attr->mutable_g();
  body.add_input()->set_name("body_x");
  body.add_output()->set_name("body_y");
  body.add_node("Identity", {"body_x"}, {"body_y"});
  graph.add_node("SequenceAt", {"mapped", "index"}, {"element"});
  graph.add_node("Optional", {"element"}, {"optional"});
  graph.add_node("OptionalGetElement", {"optional"}, {"y"});

  const auto storage = std::make_shared<SyntheticStorage>();
  for (bool use_arena : {false, true}) {
    SCOPED_TRACE(use_arena);
    RuntimeContext rt(
        KernelContext(DefaultOpset(26)),
        core::runtime::RuntimeContextOptions{
            .device = storage->device(),
            .device_arena = use_arena ? std::make_shared<NoAllocationArena>() : nullptr,
            .allow_host_tensors = use_arena,
        });
    rt.Set("x", Tensor::FromDeviceStorage("x", DataType::FLOAT, {1, 2, 3}, storage));
    rt.Set("axes", Tensor::FromInt64("axes", {1}, {0}));
    rt.Set("index", Tensor::FromInt64("index", {}, {0}));
    rt.Set("expand_shape", Tensor::FromInt64("expand_shape", {3}, {1, 2, 3}));
    RuntimeSession session(model);
    session.Run(rt);

    const Tensor &output = rt.Get("y");
    EXPECT_EQ(output.device_storage(), storage);
    EXPECT_EQ(output.device_data(), storage->data());
    EXPECT_EQ(output.device(), storage->device());
    EXPECT_EQ(output.data_type, DataType::INT32);
    EXPECT_EQ(output.shape, (core::runtime::Shape{2, 1, 3}));
    const Tensor &dims = rt.Get("dims");
    EXPECT_EQ(dims.device(), Device::kCPU);
    ASSERT_EQ(dims.element_count(), 3);
    EXPECT_EQ(std::vector<int64_t>(dims.AsInt64(), dims.AsInt64() + 3),
              (std::vector<int64_t>{1, 2, 3}));
    EXPECT_EQ(rt.Get("size").device(), Device::kCPU);
    EXPECT_EQ(rt.Get("size").AsInt64()[0], 6);
  }
}

namespace {
class HostDeviceBlock final : public core::runtime::DeviceBlock {
public:
  explicit HostDeviceBlock(size_t bytes) : bytes_(bytes) {}
  void *data() const noexcept override { return bytes_.data(); }
  size_t size_bytes() const noexcept override { return bytes_.size(); }

private:
  mutable std::vector<uint8_t> bytes_;
};

// Device arena backed by host memory so device kernels can be tested without a GPU.
class HostDeviceArena final : public core::runtime::DeviceArena {
public:
  HostDeviceArena() : DeviceArena(core::symbolic::Device::kGPU8191) {}

protected:
  std::unique_ptr<core::runtime::DeviceBlock> AllocateBlock(size_t bytes) override {
    return std::make_unique<HostDeviceBlock>(bytes);
  }
};

// Copies its float input into a fresh device output.
class DeviceCopyKernel final : public core::runtime::KernelBase {
public:
  DeviceCopyKernel(const NodeProto &node, const KernelContext &ctx) : KernelBase(ctx) {
    set_node(node);
  }
  void Run(RuntimeContext &rt) override {
    const Tensor &x = core::runtime::GetInput(*node_, 0, rt);
    Tensor y = rt.MakeOutputTensor(0, x.data_type, x.shape, x.size_bytes());
    std::memcpy(y.device_data(), x.device_data(), x.size_bytes());
    core::runtime::SetOutput(*node_, 0, std::move(y), rt);
  }
};

// Adds one to every float and records whether its output shares the input storage.
class DeviceAddOneKernel final : public core::runtime::KernelBase {
public:
  DeviceAddOneKernel(const NodeProto &node, const KernelContext &ctx, bool in_place,
                     std::vector<bool> &shared)
      : KernelBase(ctx), in_place_(in_place), shared_(shared) {
    set_node(node);
  }
  bool MayRunInPlace(int, int output_index) const noexcept override {
    return in_place_ && output_index == 0;
  }
  void Run(RuntimeContext &rt) override {
    const Tensor &x = core::runtime::GetInput(*node_, 0, rt);
    Tensor y = rt.MakeOutputTensor(0, x.data_type, x.shape, x.size_bytes());
    shared_.push_back(y.device_storage() == x.device_storage());
    const auto *in = static_cast<const float *>(x.device_data());
    auto *out = static_cast<float *>(y.device_data());
    for (int64_t i = 0; i < x.element_count(); ++i)
      out[i] = in[i] + 1.0f;
    core::runtime::SetOutput(*node_, 0, std::move(y), rt);
  }

private:
  bool in_place_;
  std::vector<bool> &shared_;
};
} // namespace

TEST(RuntimeSession, DeviceKernelsReusePlannedDeviceBuffersInPlace) {
  using core::symbolic::Device;
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  graph.add_node("Copy", {"x"}, {"a"}, "test.device");
  NodeProto &add = graph.add_node("AddOne", {"a"}, {"b"}, "test.device");
  add.add_metadata(core::compute::kInPlaceReuseMetadataKey, "0:0:equal");
  add.add_metadata(core::compute::kReleaseAfterMetadataKey, "a");
  NodeProto &last = graph.add_node("Copy", {"b"}, {"y"}, "test.device");
  last.add_metadata(core::compute::kReleaseAfterMetadataKey, "b");

  for (const bool in_place : {false, true}) {
    for (const bool release : {false, true}) {
      SCOPED_TRACE(std::to_string(in_place) + "," + std::to_string(release));
      auto arena = std::make_shared<HostDeviceArena>();
      RuntimeContext rt(KernelContext(DefaultOpset(26)),
                        core::runtime::RuntimeContextOptions{.release_intermediates = release,
                                                             .device = Device::kGPU8191,
                                                             .device_arena = arena});
      std::vector<bool> shared;
      ASSERT_TRUE(rt.RegisterKernelFn(
          "test.device", "Copy", Device::kGPU8191,
          [](const NodeProto &node, RuntimeContext &, const KernelContext &ctx) {
            return std::make_unique<DeviceCopyKernel>(node, ctx);
          }));
      ASSERT_TRUE(rt.RegisterKernelFn(
          "test.device", "AddOne", Device::kGPU8191,
          [&](const NodeProto &node, RuntimeContext &, const KernelContext &ctx) {
            return std::make_unique<DeviceAddOneKernel>(node, ctx, in_place, shared);
          }));
      Tensor x = Tensor::FromDeviceStorage("x", DataType::FLOAT, {3}, arena->Allocate(12));
      const float values[] = {-1.5f, 0.0f, 2.0f};
      std::memcpy(x.device_data(), values, sizeof(values));
      const auto input_storage = x.device_storage();
      rt.Set("x", std::move(x));
      RuntimeSession session(graph, RuntimeSessionOptions{});
      session.Run(rt);

      ASSERT_EQ(shared, std::vector<bool>{in_place && release});
      const Tensor &y = rt.Get("y");
      ASSERT_EQ(y.device(), Device::kGPU8191);
      const auto *out = static_cast<const float *>(y.device_data());
      EXPECT_EQ(std::vector<float>(out, out + 3), (std::vector<float>{-0.5f, 1.0f, 3.0f}));
      // The graph input is never a donor.
      EXPECT_EQ(rt.Get("x").device_storage(), input_storage);
      EXPECT_EQ(static_cast<const float *>(input_storage->data())[0], -1.5f);
    }
  }
}

// Each donor below breaks exactly one condition of the device in-place reuse; the
// owned donor checks that the same setup is otherwise accepted.
TEST(RuntimeContext, DeviceInPlaceReuseDeclinesUnsafeDonors) {
  using core::symbolic::Device;
  const std::vector<float> values{-1.5f, 0.0f, 2.0f};
  const size_t n_bytes = values.size() * sizeof(float);
  enum class Donor { kOwned, kShared, kView, kOtherArena, kLarger };
  for (const Donor kind :
       {Donor::kOwned, Donor::kShared, Donor::kView, Donor::kOtherArena, Donor::kLarger}) {
    SCOPED_TRACE(static_cast<int>(kind));
    auto arena = std::make_shared<HostDeviceArena>();
    HostDeviceArena other;
    RuntimeContext rt(
        KernelContext(DefaultOpset(26)),
        core::runtime::RuntimeContextOptions{.device = Device::kGPU8191, .device_arena = arena});
    const size_t donor_bytes = kind == Donor::kLarger ? n_bytes + sizeof(float) : n_bytes;
    Tensor donor = Tensor::FromDeviceStorage(
        "a", DataType::FLOAT, {static_cast<int64_t>(donor_bytes / sizeof(float))},
        (kind == Donor::kOtherArena ? other : *arena).Allocate(donor_bytes));
    std::memcpy(donor.device_data(), values.data(), n_bytes);
    const core::runtime::DeviceStorage *storage = donor.device_storage().get();
    // Only the shared donor keeps a reference to its storage outside the value slot.
    std::shared_ptr<core::runtime::DeviceStorage> alias;
    if (kind == Donor::kShared)
      alias = donor.device_storage();
    if (kind == Donor::kView)
      donor = Tensor(std::move(donor)).BorrowView();
    const uint32_t slot = core::runtime::BindValueSlot(rt, "a");
    rt.PutView(slot, std::move(donor));
    const std::vector<uint32_t> inputs{slot};
    const std::vector<uint32_t> outputs{core::runtime::BindValueSlot(rt, "b")};
    const std::vector<int32_t> inplace{0};
    rt.SetCurrentNodeValueSlots(&inputs, &outputs);
    rt.SetCurrentInPlaceInputs(&inplace);
    Tensor out = rt.MakeOutputTensor(0, DataType::FLOAT, {3}, n_bytes);
    rt.SetCurrentInPlaceInputs(nullptr);
    rt.SetCurrentNodeValueSlots(nullptr, nullptr);
    const Tensor &kept = rt.GetTensor(slot);
    ASSERT_EQ(kept.device_storage().get(), storage);
    if (kind == Donor::kOwned) {
      EXPECT_EQ(out.device_storage().get(), storage);
      EXPECT_TRUE(kept.is_device_view());
      continue;
    }
    EXPECT_NE(out.device_storage().get(), storage);
    EXPECT_EQ(kept.is_device_view(), kind == Donor::kView);
    std::memset(out.device_data(), 0, n_bytes);
    const auto *data = static_cast<const float *>(storage->data());
    EXPECT_EQ(std::vector<float>(data, data + values.size()), values);
  }
}

TEST(RuntimeSession, RunsDriveTheDeviceArenaRetentionPolicy) {
  using core::symbolic::Device;
  class HostBlock : public core::runtime::DeviceBlock {
  public:
    explicit HostBlock(size_t bytes) : bytes_(bytes) {}
    void *data() const noexcept override { return bytes_.data(); }
    size_t size_bytes() const noexcept override { return bytes_.size(); }

  private:
    mutable std::vector<uint8_t> bytes_;
  };
  class HostArena : public core::runtime::DeviceArena {
  public:
    HostArena() : DeviceArena(Device::kGPU8191) {}

  protected:
    std::unique_ptr<core::runtime::DeviceBlock> AllocateBlock(size_t bytes) override {
      return std::make_unique<HostBlock>(bytes);
    }
  };

  ModelProto model;
  model.add_opset("", 26);
  GraphProto &graph = *model.add_graph();
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  graph.add_node("Identity", {"x"}, {"y"});

  auto arena = std::make_shared<HostArena>();
  arena->SetRetentionPolicy(core::runtime::ArenaRetention::kShrinkAfterRun);
  RuntimeContext rt(KernelContext(DefaultOpset(26)),
                    core::runtime::RuntimeContextOptions{.device = Device::kGPU8191,
                                                         .device_arena = arena,
                                                         .allow_host_tensors = true});
  rt.Set("x", Tensor::FromDeviceStorage("x", DataType::FLOAT, {4}, arena->Allocate(16)));
  // Outside a run, the policy keeps freed blocks.
  arena->Allocate(64).reset();
  ASSERT_EQ(arena->RetainedSize(), 64u);
  RuntimeSession session(model);
  session.Run(rt);
  EXPECT_EQ(arena->RetainedSize(), 0u);
  EXPECT_EQ(rt.Get("y").device(), Device::kGPU8191);
}

TEST(RuntimeSession, RunsDriveTheExecutionArenaRetentionPolicy) {
  ModelProto model;
  model.add_opset("", 26);
  GraphProto &graph = *model.add_graph();
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  graph.add_node("Abs", {"x"}, {"t"});
  graph.add_node("Abs", {"t"}, {"y"});
  const ExecutionPlan plan(model);

  for (const auto policy : {core::runtime::ArenaRetention::kUnbounded,
                            core::runtime::ArenaRetention::kShrinkAfterRun}) {
    SCOPED_TRACE(core::runtime::ArenaRetentionName(policy));
    RuntimeContext rt(KernelContext(DefaultOpset(26)));
    rt.set_release_intermediates(true);
    rt.BindExecutionPlan(plan);
    auto *arena = dynamic_cast<core::runtime::ExecutionArena *>(rt.execution_allocator());
    ASSERT_NE(arena, nullptr);
    arena->SetRetentionPolicy(policy);
    rt.Set("x", Tensor::FromFloat("x", {256}, std::vector<float>(256, -1.0f)));
    RuntimeSession session(plan);
    session.Run(rt);
    EXPECT_EQ(rt.Get("y").AsFloat()[0], 1.0f);
    if (policy == core::runtime::ArenaRetention::kShrinkAfterRun)
      EXPECT_EQ(arena->RetainedSize(), 0u);
    else
      EXPECT_GT(arena->RetainedSize(), 0u);
  }
}

TEST(RuntimeSession, DevicesDoNotReuseCpuKernelInstances) {
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  graph.add_node("Add", {"x", "x"}, {"y"});
  const KernelContext kernel_ctx(DefaultOpset(18));
  RuntimeContext cpu(kernel_ctx);
  cpu.Set("x", Tensor::FromFloat("x", {1}, {1.0f}));
  RuntimeSession session(cpu.GetExecutionPlan(graph));
  ASSERT_NO_THROW(session.Run(cpu));

  RuntimeContext gpu(kernel_ctx,
                     core::runtime::RuntimeContextOptions{.device = core::symbolic::Device::kGPU0});
  gpu.Set("x", Tensor::FromFloat("x", {1}, {1.0f}));
  EXPECT_THROW(session.Run(gpu), std::invalid_argument);
  EXPECT_FALSE(gpu.HasValue("y"));
}

TEST(RuntimeSession, DeviceAgnosticKernelsRejectGpuElementAccess) {
  using core::symbolic::Device;
  class SyntheticStorage : public core::runtime::DeviceStorage {
  public:
    Device device() const noexcept override { return Device::kGPU8191; }
    void *data() const noexcept override { return data_; }
    size_t size_bytes() const noexcept override { return sizeof(data_); }

  private:
    mutable int64_t data_[2]{};
  };

  NodeProto cast = MakeNode("Cast", {"x"}, {"y"});
  AddAttribute(cast, "to", static_cast<int64_t>(DataType::INT32));
  for (const auto &node :
       {cast, MakeNode("Expand", {"x", "shape"}, {"y"}), MakeNode("Transpose", {"x"}, {"y"}),
        MakeNode("Dropout", {"x", "", "training"}, {"y"}),
        MakeNode("Reshape", {"x", "device_shape"}, {"y"})}) {
    SCOPED_TRACE(node.op_type().value());
    ModelProto model;
    model.add_opset("", 26);
    GraphProto &graph = *model.add_graph();
    for (const auto &name : node.input())
      if (!name.empty())
        graph.add_input()->set_name(name);
    graph.add_output()->set_name("y");
    graph.ref_node().push_back(node);
    const auto storage = std::make_shared<SyntheticStorage>();
    RuntimeContext rt(KernelContext(DefaultOpset(26)),
                      core::runtime::RuntimeContextOptions{.device = storage->device()});
    rt.Set("x", Tensor::FromDeviceStorage("x", DataType::FLOAT, {2, 2}, storage));
    rt.Set("device_shape",
           Tensor::FromDeviceStorage("device_shape", DataType::INT64, {2}, storage));
    rt.Set("shape", Tensor::FromInt64("shape", {3}, {3, 2, 2}));
    rt.Set("training", Tensor::FromBool("training", {}, {1}));
    RuntimeSession session(model);
    try {
      session.Run(rt);
      FAIL() << "expected an error before accessing device elements";
    } catch (const std::invalid_argument &e) {
      EXPECT_NE(std::string(e.what()).find("GPU8191"), std::string::npos) << e.what();
      EXPECT_EQ(std::string(e.what()).find("unsupported op_type"), std::string::npos) << e.what();
    }
    EXPECT_FALSE(rt.HasValue("y"));
  }
}

// A node whose output is allocated from an allocator other than the session's
// unique allocator is migrated back to the session allocator by
// RuntimeSession::Run's default output allocator check.
TEST(RunNodes, RuntimeSessionMigratesOutputFromForeignAllocator) {
  core::runtime::SimpleRawBufferAllocator session_alloc(8);
  core::runtime::SimpleRawBufferAllocator foreign_alloc(8);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.allocator = &session_alloc});
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.0f, 3.0f}, &session_alloc));

  // Custom kernel produces its output from ``foreign_alloc`` rather than the
  // session's allocator.
  rt.RegisterCustomKernel(
      "my.domain", "Foreign", [&foreign_alloc](const NodeProto &node, RuntimeContext &ctx) {
        const Tensor &in = ctx.Get(node.input(0));
        std::vector<float> out(static_cast<size_t>(in.element_count()));
        const float *src = in.AsFloat();
        for (size_t i = 0; i < out.size(); ++i) {
          out[i] = src[i] * 3.0f;
        }
        ctx.Put(node.output(0), Tensor::FromFloat(node.output(0), in.shape, out, &foreign_alloc));
      });

  std::vector<NodeProto> nodes;
  nodes.push_back(MakeNode("Foreign", {"x"}, {"y"}, "my.domain"));
  utils::RepeatedProtoField<NodeProto> node_field(nodes);
  core::runtime::ExecutionPlan plan(node_field, {});
  core::runtime::RuntimeSession session(plan);
  session.Run(rt);

  ASSERT_TRUE(rt.Has("y"));
  const Tensor &y = rt.Get("y");
  ASSERT_EQ(y.element_count(), 3);
  EXPECT_EQ(y.allocation_owner(), &session_alloc);
  const float *yp = y.AsFloat();
  EXPECT_FLOAT_EQ(yp[0], 3.0f);
  EXPECT_FLOAT_EQ(yp[1], 6.0f);
  EXPECT_FLOAT_EQ(yp[2], 9.0f);
}

// The same graph runs successfully when the session is built with
// ``allow_external_output_allocators`` enabled, letting a kernel return an
// output allocated outside the session's common allocator.
TEST(RunNodes, RuntimeSessionAllowsOutputFromForeignAllocatorWhenOptionSet) {
  core::runtime::SimpleRawBufferAllocator session_alloc(8);
  core::runtime::SimpleRawBufferAllocator foreign_alloc(8);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.allocator = &session_alloc});
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.0f, 3.0f}, &session_alloc));

  rt.RegisterCustomKernel(
      "my.domain", "Foreign", [&foreign_alloc](const NodeProto &node, RuntimeContext &ctx) {
        const Tensor &in = ctx.Get(node.input(0));
        std::vector<float> out(static_cast<size_t>(in.element_count()));
        const float *src = in.AsFloat();
        for (size_t i = 0; i < out.size(); ++i) {
          out[i] = src[i] * 2.0f;
        }
        ctx.Put(node.output(0), Tensor::FromFloat(node.output(0), in.shape, out, &foreign_alloc));
      });

  std::vector<NodeProto> nodes;
  nodes.push_back(MakeNode("Foreign", {"x"}, {"y"}, "my.domain"));
  utils::RepeatedProtoField<NodeProto> node_field(nodes);
  core::runtime::ExecutionPlan plan(node_field, {});
  core::runtime::RuntimeSession session(
      plan, core::runtime::RuntimeSessionOptions{.allow_external_output_allocators = true});
  EXPECT_TRUE(session.allow_external_output_allocators());
  session.Run(rt);

  ASSERT_TRUE(rt.Has("y"));
  const Tensor &y = rt.Get("y");
  ASSERT_EQ(y.element_count(), 3);
  EXPECT_EQ(y.allocation_owner(), &foreign_alloc);
  const float *yp = y.AsFloat();
  EXPECT_FLOAT_EQ(yp[0], 2.0f);
  EXPECT_FLOAT_EQ(yp[1], 4.0f);
  EXPECT_FLOAT_EQ(yp[2], 6.0f);
}

// A RuntimeContext built with a dedicated I/O allocator (in addition to its
// execution allocator) routes the kernel invocation that produces a declared
// graph output through the I/O allocator, while an intermediate value that
// is not a declared output keeps allocating from the execution allocator.
// This exercises step 5 of the buffer-reuse arena plan (see
// docs/next_steps/2026/2026-08_buffer_reuse_arena.rst): "route declared graph
// outputs directly to the I/O arena".
TEST(RunNodes, RuntimeSessionRoutesDeclaredOutputsToIOAllocator) {
  core::runtime::SimpleRawBufferAllocator execution_alloc(8);
  core::runtime::SimpleRawBufferAllocator io_alloc(8);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                         .io_allocator = &io_alloc});
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.0f, 3.0f}, &execution_alloc));

  auto scale_by = [](float factor) {
    return [factor](const NodeProto &node, RuntimeContext &ctx) {
      const Tensor &in = ctx.Get(node.input(0));
      std::vector<float> out(static_cast<size_t>(in.element_count()));
      const float *src = in.AsFloat();
      for (size_t i = 0; i < out.size(); ++i) {
        out[i] = src[i] * factor;
      }
      ctx.Put(node.output(0), Tensor::FromFloat(node.output(0), in.shape, out, ctx.allocator()));
    };
  };
  rt.RegisterCustomKernel("my.domain", "Double", scale_by(2.0f));
  rt.RegisterCustomKernel("my.domain", "Increment", scale_by(1.0f));

  ModelProto model;
  model.set_ir_version(10);
  AddOpsetImport(model, "my.domain", 1);
  GraphProto *g = model.add_graph();
  g->set_name("main");
  // "z" is an intermediate, not a declared graph output.
  NodeProto *n1 = g->add_node();
  n1->set_op_type("Double");
  n1->set_domain("my.domain");
  n1->add_input("x");
  n1->add_output("z");
  // "y" is the graph's only declared output.
  NodeProto *n2 = g->add_node();
  n2->set_op_type("Increment");
  n2->set_domain("my.domain");
  n2->add_input("z");
  n2->add_output("y");
  g->add_output()->set_name("y");

  RuntimeSession session(model);
  session.Run(rt);

  ASSERT_TRUE(rt.Has("z"));
  ASSERT_TRUE(rt.Has("y"));
  const Tensor &z = rt.Get("z");
  const Tensor &y = rt.Get("y");
  EXPECT_EQ(z.allocation_owner(), &execution_alloc);
  EXPECT_EQ(y.allocation_owner(), &io_alloc);
  const float *yp = y.AsFloat();
  EXPECT_FLOAT_EQ(yp[0], 2.0f);
  EXPECT_FLOAT_EQ(yp[1], 4.0f);
  EXPECT_FLOAT_EQ(yp[2], 6.0f);
}

// A single node that produces BOTH a declared graph output and an intermediate
// value routes each output slot to its own arena: the declared output stays in
// the I/O allocator while the intermediate is kept in (migrated back to) the
// execution allocator. This exercises the output-slot routing completion of
// step 5 of the buffer-reuse arena plan: a mixed-output node must not pin its
// intermediates in the I/O arena. Both output orders are covered — declared
// first / intermediate second here, and the reverse in the next test.
TEST(RunNodes, RuntimeSessionRoutesMixedOutputsPerSlotDeclaredFirst) {
  core::runtime::SimpleRawBufferAllocator execution_alloc(8);
  core::runtime::SimpleRawBufferAllocator io_alloc(8);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                         .io_allocator = &io_alloc});
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.0f, 3.0f}, &execution_alloc));

  // A single kernel produces two outputs from one node using the active
  // allocator for both. The runtime resolves each slot's arena afterwards.
  rt.RegisterCustomKernel("my.domain", "Fork", [](const NodeProto &node, RuntimeContext &ctx) {
    const Tensor &in = ctx.Get(node.input(0));
    const float *src = in.AsFloat();
    std::vector<float> a(static_cast<size_t>(in.element_count()));
    std::vector<float> b(static_cast<size_t>(in.element_count()));
    for (size_t i = 0; i < a.size(); ++i) {
      a[i] = src[i] * 2.0f;
      b[i] = src[i] + 100.0f;
    }
    ctx.Put(node.output(0), Tensor::FromFloat(node.output(0), in.shape, a, ctx.allocator()));
    ctx.Put(node.output(1), Tensor::FromFloat(node.output(1), in.shape, b, ctx.allocator()));
  });

  ModelProto model;
  model.set_ir_version(10);
  AddOpsetImport(model, "my.domain", 1);
  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *n = g->add_node();
  n->set_op_type("Fork");
  n->set_domain("my.domain");
  n->add_input("x");
  n->add_output("y");   // declared graph output
  n->add_output("aux"); // intermediate, not a declared output
  g->add_output()->set_name("y");

  RuntimeSession session(model);
  session.Run(rt);

  ASSERT_TRUE(rt.Has("y"));
  ASSERT_TRUE(rt.Has("aux"));
  EXPECT_EQ(rt.Get("y").allocation_owner(), &io_alloc);
  EXPECT_EQ(rt.Get("aux").allocation_owner(), &execution_alloc);
  const float *yp = rt.Get("y").AsFloat();
  EXPECT_FLOAT_EQ(yp[0], 2.0f);
  EXPECT_FLOAT_EQ(yp[1], 4.0f);
  EXPECT_FLOAT_EQ(yp[2], 6.0f);
  const float *ap = rt.Get("aux").AsFloat();
  EXPECT_FLOAT_EQ(ap[0], 101.0f);
  EXPECT_FLOAT_EQ(ap[1], 102.0f);
  EXPECT_FLOAT_EQ(ap[2], 103.0f);
}

// Same as above but with the reverse slot order (intermediate first, declared
// output second), confirming the routing is per-slot and independent of order.
TEST(RunNodes, RuntimeSessionRoutesMixedOutputsPerSlotIntermediateFirst) {
  core::runtime::SimpleRawBufferAllocator execution_alloc(8);
  core::runtime::SimpleRawBufferAllocator io_alloc(8);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                         .io_allocator = &io_alloc});
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.0f, 3.0f}, &execution_alloc));

  rt.RegisterCustomKernel("my.domain", "Fork", [](const NodeProto &node, RuntimeContext &ctx) {
    const Tensor &in = ctx.Get(node.input(0));
    const float *src = in.AsFloat();
    std::vector<float> a(static_cast<size_t>(in.element_count()));
    std::vector<float> b(static_cast<size_t>(in.element_count()));
    for (size_t i = 0; i < a.size(); ++i) {
      a[i] = src[i] + 100.0f;
      b[i] = src[i] * 2.0f;
    }
    ctx.Put(node.output(0), Tensor::FromFloat(node.output(0), in.shape, a, ctx.allocator()));
    ctx.Put(node.output(1), Tensor::FromFloat(node.output(1), in.shape, b, ctx.allocator()));
  });

  ModelProto model;
  model.set_ir_version(10);
  AddOpsetImport(model, "my.domain", 1);
  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *n = g->add_node();
  n->set_op_type("Fork");
  n->set_domain("my.domain");
  n->add_input("x");
  n->add_output("aux"); // intermediate, not a declared output
  n->add_output("y");   // declared graph output
  g->add_output()->set_name("y");

  RuntimeSession session(model);
  session.Run(rt);

  ASSERT_TRUE(rt.Has("y"));
  ASSERT_TRUE(rt.Has("aux"));
  EXPECT_EQ(rt.Get("y").allocation_owner(), &io_alloc);
  EXPECT_EQ(rt.Get("aux").allocation_owner(), &execution_alloc);
  const float *yp = rt.Get("y").AsFloat();
  EXPECT_FLOAT_EQ(yp[0], 2.0f);
  EXPECT_FLOAT_EQ(yp[1], 4.0f);
  EXPECT_FLOAT_EQ(yp[2], 6.0f);
  const float *ap = rt.Get("aux").AsFloat();
  EXPECT_FLOAT_EQ(ap[0], 101.0f);
  EXPECT_FLOAT_EQ(ap[1], 102.0f);
  EXPECT_FLOAT_EQ(ap[2], 103.0f);
}

// Without a caller-provided I/O allocator, the context creates a growable
// output arena and returns a retained view that survives the session.
TEST(RunNodes, RuntimeSessionCreatesOutputArenaWhenNoneIsProvided) {
  core::runtime::SimpleRawBufferAllocator execution_alloc(8);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.allocator = &execution_alloc});
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.0f, 3.0f}, &execution_alloc));

  rt.RegisterCustomKernel("my.domain", "Increment", [](const NodeProto &node, RuntimeContext &ctx) {
    const Tensor &in = ctx.Get(node.input(0));
    std::vector<float> out(static_cast<size_t>(in.element_count()));
    const float *src = in.AsFloat();
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] = src[i] + 1.0f;
    }
    ctx.Put(node.output(0), Tensor::FromFloat(node.output(0), in.shape, out, ctx.allocator()));
  });

  ModelProto model;
  model.set_ir_version(10);
  AddOpsetImport(model, "my.domain", 1);
  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *n = g->add_node();
  n->set_op_type("Increment");
  n->set_domain("my.domain");
  n->add_input("x");
  n->add_output("y");
  g->add_output()->set_name("y");

  RuntimeSession session(model);
  session.Run(rt);

  ASSERT_TRUE(rt.Has("y"));
  EXPECT_TRUE(rt.Get("y").is_borrowed());
  EXPECT_TRUE(rt.Get("y").borrowed_owner());
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], 2.0f);
}

// A slot-aware kernel allocates each of its outputs directly in that slot's
// final arena via the RuntimeContext::MakeOutputTensor(slot, ...) API. For a
// mixed-output node the declared graph output lands in the I/O arena and the
// intermediate lands in the execution arena with no promotion copy, so
// VerifyOutputAllocators never migrates either output. This exercises the
// slot-aware output allocation API that completes the zero-copy path deferred
// by the output-slot routing step (see
// docs/next_steps/2026/2026-08_buffer_reuse_arena.rst, "Target output-slot
// contract"). The I/O arena's peak proves the intermediate never touched it:
// the migration path would have allocated the intermediate in the I/O arena
// first, doubling the peak.
TEST(RunNodes, RuntimeSessionSlotAwareKernelAllocatesEachOutputInFinalArena) {
  core::runtime::SimpleRawBufferAllocator execution_alloc(8);
  core::runtime::SimpleRawBufferAllocator io_alloc(8);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                         .io_allocator = &io_alloc});
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.0f, 3.0f}, &execution_alloc));

  // The kernel asks the runtime for storage per output slot instead of using
  // the node-scoped active allocator, so the runtime resolves each slot's arena
  // up front and the kernel writes directly into the final buffer.
  rt.RegisterCustomKernel("my.domain", "Fork", [](const NodeProto &node, RuntimeContext &ctx) {
    const Tensor &in = ctx.Get(node.input(0));
    const float *src = in.AsFloat();
    const size_t n = static_cast<size_t>(in.element_count());
    Tensor y = ctx.MakeOutputTensor(0, static_cast<int32_t>(core::runtime::DataType::FLOAT),
                                    in.shape, n * sizeof(float));
    Tensor aux = ctx.MakeOutputTensor(1, static_cast<int32_t>(core::runtime::DataType::FLOAT),
                                      in.shape, n * sizeof(float));
    float *yp = reinterpret_cast<float *>(y.mutable_bytes());
    float *ap = reinterpret_cast<float *>(aux.mutable_bytes());
    for (size_t i = 0; i < n; ++i) {
      yp[i] = src[i] * 2.0f;
      ap[i] = src[i] + 100.0f;
    }
    y.name = node.output(0);
    aux.name = node.output(1);
    ctx.Put(node.output(0), std::move(y));
    ctx.Put(node.output(1), std::move(aux));
  });

  ModelProto model;
  model.set_ir_version(10);
  AddOpsetImport(model, "my.domain", 1);
  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *n = g->add_node();
  n->set_op_type("Fork");
  n->set_domain("my.domain");
  n->add_input("x");
  n->add_output("y");   // declared graph output -> I/O arena
  n->add_output("aux"); // intermediate -> execution arena
  g->add_output()->set_name("y");

  RuntimeSession session(model);
  session.Run(rt);

  ASSERT_TRUE(rt.Has("y"));
  ASSERT_TRUE(rt.Has("aux"));
  EXPECT_EQ(rt.Get("y").allocation_owner(), &io_alloc);
  EXPECT_EQ(rt.Get("aux").allocation_owner(), &execution_alloc);
  // The intermediate was never allocated in the I/O arena, so the I/O arena's
  // peak reflects only the single declared output (3 floats). A migration would
  // have transiently held both outputs in the I/O arena.
  EXPECT_EQ(io_alloc.PeakAllocatedSize(), sizeof(float) * 3);
  const float *yp = rt.Get("y").AsFloat();
  EXPECT_FLOAT_EQ(yp[0], 2.0f);
  EXPECT_FLOAT_EQ(yp[1], 4.0f);
  EXPECT_FLOAT_EQ(yp[2], 6.0f);
  const float *ap = rt.Get("aux").AsFloat();
  EXPECT_FLOAT_EQ(ap[0], 101.0f);
  EXPECT_FLOAT_EQ(ap[1], 102.0f);
  EXPECT_FLOAT_EQ(ap[2], 103.0f);
}

// A slot-aware kernel that also needs a scratch/workspace buffer must keep the
// workspace out of the I/O arena. During a declared-output node the runtime
// routes the node's active allocator to the I/O arena, so a workspace taken
// from the active allocator would be pinned in the I/O arena for the node's
// duration. RuntimeContext::MakeTemporaryTensor always allocates from the
// execution arena regardless of that routing, so the declared output lands in
// the I/O arena while the workspace stays in the execution arena. This is the
// "plus a kernel workspace" coverage required by the buffer-reuse arena plan
// (see docs/next_steps/2026/2026-08_buffer_reuse_arena.rst, "Target output-slot
// contract").
TEST(RunNodes, RuntimeSessionSlotAwareKernelWorkspaceStaysInExecutionArena) {
  core::runtime::SimpleRawBufferAllocator execution_alloc(8);
  core::runtime::SimpleRawBufferAllocator io_alloc(8);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                         .io_allocator = &io_alloc});
  rt.Set("x", Tensor::FromFloat("x", {3}, {1.0f, 2.0f, 3.0f}, &execution_alloc));

  const core::runtime::RawBufferAllocator *workspace_owner = nullptr;
  const core::runtime::RawBufferAllocator *active_during_kernel = nullptr;
  rt.RegisterCustomKernel("my.domain", "Scale", [&](const NodeProto &node, RuntimeContext &ctx) {
    const Tensor &in = ctx.Get(node.input(0));
    const float *src = in.AsFloat();
    const size_t n = static_cast<size_t>(in.element_count());
    active_during_kernel = ctx.allocator();

    // A scratch buffer that never leaves the kernel: it must come from the
    // execution arena even though this node produces a declared output and
    // is therefore routed to the I/O allocator.
    Tensor scratch = ctx.MakeTemporaryTensor(static_cast<int32_t>(core::runtime::DataType::FLOAT),
                                             in.shape, n * sizeof(float));
    workspace_owner = scratch.allocation_owner();
    float *sp = reinterpret_cast<float *>(scratch.mutable_bytes());
    for (size_t i = 0; i < n; ++i) {
      sp[i] = src[i] + 1.0f;
    }

    // The declared graph output is materialised directly in the I/O arena.
    Tensor y = ctx.MakeOutputTensor(0, static_cast<int32_t>(core::runtime::DataType::FLOAT),
                                    in.shape, n * sizeof(float));
    float *yp = reinterpret_cast<float *>(y.mutable_bytes());
    for (size_t i = 0; i < n; ++i) {
      yp[i] = sp[i] * 2.0f;
    }
    y.name = node.output(0);
    ctx.Put(node.output(0), std::move(y));
  });

  ModelProto model;
  model.set_ir_version(10);
  AddOpsetImport(model, "my.domain", 1);
  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *n = g->add_node();
  n->set_op_type("Scale");
  n->set_domain("my.domain");
  n->add_input("x");
  n->add_output("y"); // declared graph output -> I/O arena
  g->add_output()->set_name("y");

  RuntimeSession session(model);
  session.Run(rt);

  // The node was routed to the I/O allocator (it produces a declared output),
  // yet the workspace still came from the execution arena.
  EXPECT_EQ(active_during_kernel, &io_alloc);
  EXPECT_EQ(workspace_owner, &execution_alloc);

  ASSERT_TRUE(rt.Has("y"));
  EXPECT_EQ(rt.Get("y").allocation_owner(), &io_alloc);
  // The I/O arena only ever held the single declared output (3 floats); the
  // workspace never touched it.
  EXPECT_EQ(io_alloc.PeakAllocatedSize(), sizeof(float) * 3);
  const float *yp = rt.Get("y").AsFloat();
  EXPECT_FLOAT_EQ(yp[0], 4.0f);
  EXPECT_FLOAT_EQ(yp[1], 6.0f);
  EXPECT_FLOAT_EQ(yp[2], 8.0f);
}

// Built-in kernels use the same slot-aware contract as custom kernels. TopK
// exercises both halves: Values and Indices are distinct output slots, while
// its sorting index buffer is temporary workspace. Declaring only Values as a
// graph output must therefore leave the I/O arena holding exactly that tensor;
// Indices and the workspace stay in the execution arena without migration.
TEST(RunNodes, RuntimeSessionBuiltInTopKUsesSlotAwareOutputsAndExecutionWorkspace) {
  core::runtime::SimpleRawBufferAllocator execution_alloc(8);
  core::runtime::SimpleRawBufferAllocator io_alloc(8);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                         .io_allocator = &io_alloc});
  rt.Set("x", Tensor::FromFloat("x", {4}, {4.0f, 1.0f, 3.0f, 2.0f}, &execution_alloc));
  rt.Set("k", Tensor::FromInt64("k", {1}, {2}, &execution_alloc));

  ModelProto model;
  model.set_ir_version(10);
  model.add_opset_import()->set_version(18);
  GraphProto *g = model.add_graph();
  g->set_name("main");
  NodeProto *n = g->add_node();
  n->set_op_type("TopK");
  n->add_input("x");
  n->add_input("k");
  n->add_output("values");  // declared graph output -> I/O arena
  n->add_output("indices"); // intermediate -> execution arena
  g->add_output()->set_name("values");

  RuntimeSession session(model);
  session.Run(rt);

  ASSERT_TRUE(rt.Has("values"));
  ASSERT_TRUE(rt.Has("indices"));
  EXPECT_EQ(rt.Get("values").allocation_owner(), &io_alloc);
  EXPECT_EQ(rt.Get("indices").allocation_owner(), &execution_alloc);
  EXPECT_EQ(io_alloc.PeakAllocatedSize(), 2 * sizeof(float));

  const float *values = rt.Get("values").AsFloat();
  EXPECT_FLOAT_EQ(values[0], 4.0f);
  EXPECT_FLOAT_EQ(values[1], 3.0f);
  const int64_t *indices = rt.Get("indices").AsInt64();
  EXPECT_EQ(indices[0], 0);
  EXPECT_EQ(indices[1], 2);
}

// A ``Constant`` whose value tensor stores ``raw_data`` yields a borrowed
// runtime tensor viewing into the model proto's ``raw_data``. When that
// borrowed tensor is a graph output, ``RuntimeSession`` (built from the model
// so it knows the declared outputs) must detach it into an owned buffer before
// ``Run`` returns, so the output survives the model being released.
TEST(RunNodes, RuntimeSessionMaterializesBorrowedConstantOutput) {
  ModelProto model;
  model.set_ir_version(10);
  OperatorSetIdProto *os = model.add_opset_import();
  os->set_domain("");
  os->set_version(18);
  GraphProto *graph = model.add_graph();
  graph->set_name("main");
  graph->add_output()->set_name("Y");

  NodeProto *node = graph->add_node();
  node->set_op_type("Constant");
  node->add_output("Y");
  AttributeProto *attr = node->add_attribute();
  attr->set_name("value");
  attr->set_type(AttributeProto::AttributeType::TENSOR);
  TensorProto *t = attr->add_t();
  t->set_data_type(TensorProto::DataType::FLOAT);
  t->add_dims(3);
  // Store the value in ``raw_data`` (not the typed ``float_data`` field) so the
  // Constant kernel borrows into the proto instead of owning the bytes.
  const float values[3] = {1.0f, 2.0f, 3.0f};
  std::vector<uint8_t> raw(sizeof(values));
  std::memcpy(raw.data(), values, sizeof(values));
  t->set_raw_data(utils::ByteSpan(raw));

  // Driving the model's own plan directly (no declared outputs) may migrate
  // the output into the context-owned execution arena.
  {
    RuntimeContext rt(KernelContext(DefaultOpset(18)));
    const ExecutionPlan &plan = rt.GetExecutionPlan(model.ref_graph());
    RuntimeSession session(plan);
    session.Run(rt);
    ASSERT_TRUE(rt.Has("Y"));
    EXPECT_FLOAT_EQ(rt.Get("Y").AsFloat()[0], 1.0f);
  }

  // Building the session from the ModelProto records the graph outputs, so Run
  // retains the output independently of the model and context lifetimes.
  RuntimeContext rt(KernelContext(DefaultOpset(18)));
  RuntimeSession session(model);
  session.Run(rt);
  ASSERT_TRUE(rt.Has("Y"));
  const Tensor &y = rt.Get("Y");
  EXPECT_TRUE(y.is_borrowed());
  EXPECT_TRUE(y.borrowed_owner());
  ASSERT_EQ(y.element_count(), 3);
  const float *got = y.AsFloat();
  EXPECT_FLOAT_EQ(got[0], 1.0f);
  EXPECT_FLOAT_EQ(got[1], 2.0f);
  EXPECT_FLOAT_EQ(got[2], 3.0f);
}

} // namespace Test
