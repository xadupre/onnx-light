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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rt = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym = ONNX_LIGHT_NAMESPACE::core::symbolic;
using ONNX_LIGHT_NAMESPACE::GraphProto;
using ONNX_LIGHT_NAMESPACE::NodeProto;

namespace {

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
    const float *source = input.AsFloat();
    const int64_t count = input.shape.product(0, input.shape.size(), "CUDA Abs input");
    const std::size_t bytes = rt::PackedByteSize(input.data_type, count);
    if (input.size_bytes() != bytes) {
      throw std::invalid_argument("CudaAbsKernel: FLOAT input storage does not match its shape.");
    }

    rt::Tensor output = ctx.MakeOutputTensor(0, input.data_type, input.shape, bytes);
    if (bytes != 0) {
      example::RunCudaAbs(sym::GPUIndex(ctx.device()), source, output.AsFloat(), bytes);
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
  NodeProto &node = *graph.add_node();
  node.set_op_type("Abs");
  node.add_input("x");
  node.add_output("y");
  return graph;
}

void RunAndCheckAbs(rt::RuntimeSession &session, rt::RuntimeContext &ctx,
                    const std::vector<float> &values) {
  const rt::Shape shape{static_cast<int64_t>(values.size())};
  ctx.Put("x", rt::Tensor::FromFloat("x", shape, values));
  session.Run(ctx);

  const rt::Tensor &output = ctx.Get("y");
  if (output.shape != shape || output.size_bytes() != values.size() * sizeof(float)) {
    throw std::runtime_error("Unexpected CUDA Abs output shape or size.");
  }
  const float *result = output.AsFloat();
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (result[i] != std::fabs(values[i]) || std::signbit(result[i])) {
      throw std::runtime_error("Incorrect CUDA Abs output at index " + std::to_string(i) + ".");
    }
  }
}

} // namespace

int main() {
  try {
    ONNX_LIGHT_NAMESPACE::onnx_kernels::RegisterKernelFunctions();
    const auto device = sym::Device::kGPU0;
    const GraphProto graph = MakeAbsGraph();
    std::size_t launch_count = 0;
    rt::RuntimeContext ctx(rt::KernelContext(rt::DefaultOpset(18)),
                           rt::RuntimeContextOptions{.device = device});
    ctx.RegisterKernelFn("", "Abs", device,
                         [&launch_count](const NodeProto &node, rt::RuntimeContext &,
                                         const rt::KernelContext &kernel_context) {
                           return std::make_unique<CudaAbsKernel>(node, kernel_context,
                                                                  launch_count);
                         });
    rt::RuntimeSession session(ctx.GetExecutionPlan(graph));

    RunAndCheckAbs(session, ctx, {-1.0f, 2.0f, -3.5f, -0.0f});
    RunAndCheckAbs(session, ctx, std::vector<float>(32769, -2.0f));
    RunAndCheckAbs(session, ctx, {});
    if (launch_count != 2) {
      throw std::runtime_error("Expected two successful CUDA launches and none for empty input.");
    }

    std::cout << "PASS: " << CudaAbsKernel::name << " produced the expected results.\n";
    return 0;
  } catch (const std::runtime_error &error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 1;
  }
}
