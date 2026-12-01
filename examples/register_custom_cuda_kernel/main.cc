// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "cuda_abs.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_proto/onnx.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace rt = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym = ONNX_LIGHT_NAMESPACE::core::symbolic;
using ONNX_LIGHT_NAMESPACE::GraphProto;
using ONNX_LIGHT_NAMESPACE::NodeProto;

namespace {

struct AllocationStats {
  std::size_t live = 0;
  std::size_t peak = 0;
};

class CudaStorage : public rt::DeviceStorage {
public:
  CudaStorage(std::size_t bytes, std::shared_ptr<AllocationStats> stats)
      : bytes_(bytes), stats_(std::move(stats)), data_(nullptr) {
    if (bytes_ > std::numeric_limits<std::size_t>::max() - stats_->live)
      throw std::overflow_error("CUDA live allocation size overflow.");
    data_ = example::AllocateCuda(0, bytes);
    stats_->live += bytes_;
    stats_->peak = std::max(stats_->peak, stats_->live);
  }

  ~CudaStorage() override {
    example::FreeCuda(0, data_);
    stats_->live -= bytes_;
  }

  CudaStorage(const CudaStorage &) = delete;
  CudaStorage &operator=(const CudaStorage &) = delete;
  sym::Device device() const noexcept override { return sym::Device::kGPU0; }
  void *data() const noexcept override { return data_; }
  std::size_t size_bytes() const noexcept override { return bytes_; }
  std::shared_ptr<rt::DeviceStorage> Clone() const override {
    auto storage = std::make_shared<CudaStorage>(bytes_, stats_);
    example::CopyCuda(0, storage->data(), data_, bytes_);
    return storage;
  }

private:
  std::size_t bytes_;
  std::shared_ptr<AllocationStats> stats_;
  void *data_;
};

class CudaAllocator : public rt::DeviceAllocator {
public:
  sym::Device device() const noexcept override { return sym::Device::kGPU0; }
  std::shared_ptr<rt::DeviceStorage> Allocate(std::size_t bytes) override {
    return std::make_shared<CudaStorage>(bytes, stats_);
  }
  std::size_t TotalAllocatedSize() const noexcept override { return stats_->live; }
  std::size_t PeakAllocatedSize() const noexcept override { return stats_->peak; }

private:
  std::shared_ptr<AllocationStats> stats_ = std::make_shared<AllocationStats>();
};

class CudaAbsKernel : public rt::KernelBase {
public:
  static constexpr const char *name = "example:GPU0:ai.onnx:Abs";

  CudaAbsKernel(const NodeProto &node, const rt::KernelContext &kernel_context,
                std::size_t &launch_count)
      : KernelBase(kernel_context), launch_count_(launch_count) {
    set_node(node);
  }

  void Run(rt::RuntimeContext &ctx) override {
    const NodeProto &node = *node_;
    rt::RequireInputCount(node, 1);
    rt::RequireOutputCount(node, 1);
    const rt::Tensor &input = rt::GetInput(node, 0, ctx);
    if (!input.is_device_resident() || input.device() != ctx.device() ||
        input.data_type != rt::DataType::FLOAT)
      throw std::invalid_argument("CudaAbsKernel requires a FLOAT tensor on the selected GPU.");
    const auto *source = static_cast<const float *>(input.device_data());
    const int64_t count = input.shape.product(0, input.shape.size(), "CUDA Abs input");
    const std::size_t bytes = rt::PackedByteSize(input.data_type, count);
    if (input.size_bytes() != bytes) {
      throw std::invalid_argument("CudaAbsKernel: FLOAT input storage does not match its shape.");
    }

    rt::Tensor output = ctx.MakeOutputTensor(0, input.data_type, input.shape, bytes);
    if (bytes != 0) {
      example::RunCudaAbs(sym::GPUIndex(ctx.device()), source,
                          static_cast<float *>(output.device_data()),
                          static_cast<std::size_t>(count));
      ++launch_count_;
    }
    rt::SetOutput(node, 0, std::move(output), ctx);
  }

private:
  std::size_t &launch_count_;
};

GraphProto MakeAbsGraph() {
  GraphProto graph;
  graph.set_name("cuda_abs");
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  graph.add_node("Abs", {"x"}, {"intermediate"});
  graph.add_node("Abs", {"intermediate"}, {"y"});
  return graph;
}

void RunAndCheckAbs(rt::RuntimeSession &session, rt::RuntimeContext &ctx, std::size_t count) {
  const rt::Shape shape{static_cast<int64_t>(count)};
  rt::Tensor input = ctx.MakeTemporaryTensor(rt::DataType::FLOAT, shape, count * sizeof(float));
  example::InitializeCuda(0, static_cast<float *>(input.device_data()), count);
  ctx.Put("x", std::move(input));
  session.Run(ctx);

  const rt::Tensor &output = ctx.Get("y");
  if (output.shape != shape || output.size_bytes() != count * sizeof(float) ||
      output.device() != ctx.device()) {
    throw std::runtime_error("Unexpected CUDA Abs output shape or size.");
  }
  example::VerifyCuda(0, static_cast<const float *>(output.device_data()), count);
}

} // namespace

int main() {
  try {
    ONNX_LIGHT_NAMESPACE::onnx_kernels::RegisterKernelFunctions();
    const auto device = sym::Device::kGPU0;
    const GraphProto graph = MakeAbsGraph();
    std::size_t launch_count = 0;
    auto allocator = std::make_shared<CudaAllocator>();
    rt::RuntimeContext ctx(rt::KernelContext(rt::DefaultOpset(18)),
                           rt::RuntimeContextOptions{.events_enabled = true,
                                                     .device = device,
                                                     .device_allocator = allocator});
    ctx.RegisterKernelFn("", "Abs", device,
                         [&launch_count](const NodeProto &node, rt::RuntimeContext &,
                                         const rt::KernelContext &kernel_context) {
                           return std::make_unique<CudaAbsKernel>(node, kernel_context,
                                                                  launch_count);
                         });
    rt::RuntimeSession session(ctx.GetExecutionPlan(graph));

    RunAndCheckAbs(session, ctx, 4);
    RunAndCheckAbs(session, ctx, 32769);
    rt::Tensor retained_output = ctx.Get("y").ToOwned();
    RunAndCheckAbs(session, ctx, 0);
    if (launch_count != 4) {
      throw std::runtime_error("Expected four CUDA launches and none for empty inputs.");
    }

    ctx.Clear();
    if (!retained_output.is_device_resident())
      throw std::runtime_error("Device output lost its storage.");
    example::VerifyCuda(0, static_cast<const float *>(retained_output.device_data()), 32769);
    if (allocator->TotalAllocatedSize() != retained_output.size_bytes())
      throw std::runtime_error("CUDA storage was not released after clearing the context.");
    std::cout << "PASS: " << CudaAbsKernel::name
              << " kept inputs, intermediates and outputs in VRAM without host transfers.\n";
    return 0;
  } catch (const std::runtime_error &error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 1;
  }
}
