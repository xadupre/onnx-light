/**
 * main.cc — Standalone example: implement a brand-new C++ kernel *class* for
 * an existing ONNX operator, register it into onnx-light's shared kernel
 * dispatch table, run a model that uses that operator and verify the new
 * kernel is the one actually executed.
 *
 * This is the scenario implemented by the companion ``onnx-light-cpu``
 * project (`https://github.com/xadupre/onnx-light-cpu`), which ships
 * SIMD-accelerated ``Abs`` / ``Exp`` / ``Log`` / ``Gemm`` / ``Not`` kernels as
 * :cpp:class:`onnx_light::core::runtime::KernelBase` subclasses and installs
 * them into onnx-light's dispatch table so *any* model using those operators
 * runs the optimized kernels instead of the built-in ones. Here we implement a
 * single, self-contained ``Abs`` replacement to keep the example short.
 *
 * The moving parts are:
 *
 *  1. ``ExampleAbsKernel`` — a ``KernelBase`` subclass computing the
 *     element-wise absolute value of a FLOAT tensor. Like every built-in
 *     kernel it exposes a ``static constexpr const char *name`` identifier
 *     (``"example:CPU:ai.onnx:Abs"``) following the
 *     ``"<library>:<device>:<domain>:<op_type>"`` convention used by
 *     onnx-light's own kernel classes.
 *  2. ``RegisterExampleAbsKernel`` — installs a factory for the kernel into
 *     the shared table via
 *     :cpp:func:`onnx_light::core::runtime::RegisterKernelFn` for the CPU
 *     device and the default ONNX domain, overriding the built-in ``Abs``.
 *  3. ``main`` — registers the built-in kernels first, then the override,
 *     builds a graph with two independent ``Abs`` nodes and runs it with
 *     the default session, an opt-in planner that reverses the plan, and a
 *     session-local executor that reverses dispatch without changing the plan.
 *
 * See CMakeLists.txt for build instructions.
 */

#include "onnx_core/compute/execution_plan.h"
#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_proto/onnx.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace rt = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym = ONNX_LIGHT_NAMESPACE::core::symbolic;
using ONNX_LIGHT_NAMESPACE::GraphProto;
using ONNX_LIGHT_NAMESPACE::NodeProto;

namespace example {

// Records the order in which the registered kernel executes.
std::vector<std::string> abs_run_order;

/// A brand-new kernel *class* for the existing ONNX ``Abs`` operator.
///
/// It derives from onnx-light's :cpp:class:`KernelBase` exactly like a
/// built-in kernel, so the dispatch table constructs it once per node and
/// calls :cpp:func:`Run` on every execution.
class ExampleAbsKernel : public rt::KernelBase {
public:
  // Every onnx-light kernel class exposes a unique, human-readable identifier
  // following the "<library>:<device>:<domain>:<op_type>" convention (see the
  // built-in kernels, e.g. "onnx_kernels:CPU:ai.onnx:Abs"). Custom kernels use
  // their own library prefix so their name never collides with a built-in one.
  static constexpr const char *name = "example:CPU:ai.onnx:Abs";

  using rt::KernelBase::KernelBase;

  void Run(rt::RuntimeContext &ctx) override {
    const NodeProto &node = *node_;
    rt::RequireInputCount(node, 1);
    rt::RequireOutputCount(node, 1);
    const rt::Tensor &x = rt::GetInput(node, 0, ctx.tensors());
    if (x.data_type != static_cast<int32_t>(rt::DataType::FLOAT)) {
      throw std::invalid_argument("example::ExampleAbsKernel only supports FLOAT tensors.");
    }
    const int64_t n = x.element_count();
    std::vector<float> out(static_cast<size_t>(n));
    const float *src = x.AsFloat();
    for (int64_t i = 0; i < n; ++i) {
      out[static_cast<size_t>(i)] = std::fabs(src[static_cast<size_t>(i)]);
    }
    abs_run_order.push_back(node.output(0));
    rt::SetOutput(node, 0, rt::Tensor::FromFloat(node.output(0), x.shape, out, ctx.allocator()),
                  ctx);
  }
};

/// Installs :cpp:class:`ExampleAbsKernel` into onnx-light's shared
/// ``KernelDispatchTable`` for the CPU device. The empty domain is normalised
/// to the default ONNX domain, so this overrides the built-in ``Abs`` entry.
void RegisterExampleAbsKernel() {
  rt::RegisterKernelFn(
      /*domain=*/"", /*op_type=*/"Abs", sym::Device::kCPU,
      [](const NodeProto &node, rt::RuntimeContext &,
         const rt::KernelContext &kernel_context) -> std::unique_ptr<rt::KernelBase> {
        auto kernel = std::make_unique<ExampleAbsKernel>(kernel_context);
        kernel->set_node(node);
        return kernel;
      });
}

// Builds a graph with two independent Abs nodes sharing a FLOAT input.
GraphProto MakeAbsGraph() {
  GraphProto graph;
  graph.set_name("abs_graph");
  graph.add_input()->set_name("x");
  for (const char *name : {"y", "z"}) {
    graph.add_output()->set_name(name);
    auto *node = graph.add_node();
    node->set_op_type("Abs");
    node->add_input("x");
    node->add_output(name);
  }
  return graph;
}

} // namespace example

int main() {
  using example::ExampleAbsKernel;

  // 1) Register onnx-light's built-in kernels so the rest of the dispatch
  //    table is populated, then install the override on top. This mirrors the
  //    onnx-light-cpu order (importing onnx-light registers the built-ins, then
  //    the extension registers its kernels). The override wins regardless of
  //    the order of these two calls: an explicit RegisterKernelFn replaces any
  //    existing entry, while the bulk built-in registration never clobbers a
  //    kernel that was already registered.
  ONNX_LIGHT_NAMESPACE::onnx_kernels::RegisterKernelFunctions();
  example::RegisterExampleAbsKernel();

  // Verify the kernel class exposes the expected "<library>:<device>:<domain>:<op_type>"
  // identifier before we rely on it below.
  if (std::string(ExampleAbsKernel::name) != "example:CPU:ai.onnx:Abs") {
    std::cerr << "ERROR: unexpected kernel class name '" << ExampleAbsKernel::name
              << "', expected 'example:CPU:ai.onnx:Abs'.\n";
    return 1;
  }

  std::cout << "Registered custom kernel class '" << ExampleAbsKernel::name
            << "' for op_type 'Abs' (default domain, CPU device).\n";

  // 2) Opt into planning and runtime scheduling independently.
  const GraphProto graph = example::MakeAbsGraph();
  rt::RuntimeSession default_session(graph, rt::RuntimeSessionOptions{});
  rt::RuntimeSessionOptions planner_options;
  planner_options.execution_planner = [](std::span<const NodeProto *const> nodes) {
    std::vector<size_t> order;
    for (size_t i = nodes.size(); i > 0; --i)
      order.push_back(i - 1);
    return order; // Both nodes are independent in this graph.
  };
  rt::RuntimeSession planner_session(graph, planner_options);

  rt::RuntimeSessionOptions executor_options;
  executor_options.execution_executor = [](const rt::ExecutionPlan &plan,
                                           rt::RuntimeDispatch &dispatch) {
    // Both nodes are independent in this graph; dispatch runs them synchronously.
    for (size_t i = plan.num_nodes(); i > 0; --i) {
      const size_t index = i - 1;
      if (!dispatch.CanDispatch(index))
        throw std::logic_error("Expected an independent Abs node to be ready.");
      dispatch.Dispatch(index);
    }
  };
  rt::RuntimeSession executor_session(graph, executor_options);

  rt::RuntimeContext ctx(rt::KernelContext(rt::DefaultOpset(18)));
  ctx.Set("x", rt::Tensor::FromFloat("x", {4}, {-1.0f, 2.0f, -3.5f, 0.0f}));

  // 3) Verify the execution orders and outputs, including that the custom
  //    executor does not affect a subsequent run of the default session.
  const std::vector<float> expected = {1.0f, 2.0f, 3.5f, 0.0f};
  const auto verify = [&](rt::RuntimeSession &session, const std::vector<std::string> &order) {
    example::abs_run_order.clear();
    session.Run(ctx);
    if (example::abs_run_order != order)
      return false;
    for (const auto &name : order) {
      const rt::Tensor &output = ctx.Get(name);
      if (output.element_count() != static_cast<int64_t>(expected.size()))
        return false;
      for (size_t i = 0; i < expected.size(); ++i) {
        if (output.AsFloat()[i] != expected[i])
          return false;
      }
      ctx.Remove(name);
    }
    return true;
  };
  if (!verify(executor_session, {"z", "y"}) || !verify(default_session, {"y", "z"}) ||
      !verify(planner_session, {"z", "y"})) {
    std::cerr << "ERROR: unexpected execution order or output values.\n";
    return 1;
  }

  std::cout << "PASS: default order y, z and opt-in planner/executor order z, y "
               "produced the same results.\n";
  return 0;
}
