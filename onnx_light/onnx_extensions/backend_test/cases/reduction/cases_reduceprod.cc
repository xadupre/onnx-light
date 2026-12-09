// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/expect.h"
#include "onnx_core/runtime/kernels/random.h"
#include "onnx_extensions/backend_test/cases/reduction/include_reduction_cases.h"
#include "onnx_extensions/kernels/kernels/reduction/include_reduction_kernels.h"
#include "onnx_proto/onnx_helper.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test {

namespace {

void EmitReduceProdCase(std::vector<TestCase> &registry, const std::string &case_name,
                        const std::vector<int64_t> &data_shape,
                        const std::vector<float> &data_values,
                        const std::vector<int64_t> &axes_values, bool keepdims,
                        bool noop_with_empty_axes) {
  const OpsetId opset = DefaultOpset(18);

  NodeProto node;
  node.set_op_type("ReduceProd");
  node.add_input("data");
  node.add_input("axes");
  node.add_output("reduced");
  AddAttribute<int64_t>(node, "keepdims", keepdims ? 1 : 0);
  if (noop_with_empty_axes) {
    AddAttribute<int64_t>(node, "noop_with_empty_axes", 1);
  }
  Expect(registry, std::move(node), case_name, {opset},
         [data_shape, data_values, axes_values, keepdims, noop_with_empty_axes]() -> IoData {
           const OpsetId opset = DefaultOpset(18);

           const KernelContext ctx{opset};
           const onnx_kernels::kernel::ReduceProd kernel{ctx};

           Tensor data = Tensor::FromFloat("", data_shape, data_values);
           Tensor axes =
               Tensor::FromInt64("", {static_cast<int64_t>(axes_values.size())}, axes_values);
           Tensor reduced = kernel(data, axes, keepdims, noop_with_empty_axes);

           return IoData{{std::move(data), std::move(axes)}, {std::move(reduced)}};
         });
}

// Emits a case where the optional ``axes`` input is omitted entirely (single
// "data" input). With ``noop_with_empty_axes`` default-false this reduces
// over every dimension of ``data``.
void EmitReduceProdDefaultAxesCase(std::vector<TestCase> &registry, const std::string &case_name,
                                   const std::vector<int64_t> &data_shape,
                                   const std::vector<float> &data_values, bool keepdims) {
  const OpsetId opset = DefaultOpset(18);

  NodeProto node;
  node.set_op_type("ReduceProd");
  node.add_input("data");
  node.add_output("reduced");
  AddAttribute<int64_t>(node, "keepdims", keepdims ? 1 : 0);
  Expect(registry, std::move(node), case_name, {opset},
         [data_shape, data_values, keepdims]() -> IoData {
           const OpsetId opset = DefaultOpset(18);

           const KernelContext ctx{opset};
           const onnx_kernels::kernel::ReduceProd kernel{ctx};

           Tensor data = Tensor::FromFloat("", data_shape, data_values);
           Tensor reduced = kernel(data, keepdims, /*noop_with_empty_axes=*/false);

           return IoData{{std::move(data)}, {std::move(reduced)}};
         });
}

} // namespace

// ---------------------------------------------------------------------------
// ReduceProd — y = prod(x, axes). Mirrors the upstream ``test_reduce_prod_*``
// node tests; the case list parallels ``cases_reducesumsquare.cc`` since
// ReduceProd shares the same attribute / input layout (data + optional axes
// input, ``keepdims`` and ``noop_with_empty_axes`` attributes) as the other
// simple reductions added in opset 18. The empty-set identity is ``1``.
// ---------------------------------------------------------------------------
void RegisterReduceProdCases(std::vector<TestCase> &registry, TestMode mode) {

  if (mode == TestMode::BENCHMARK) {
    NodeProto node;
    node.set_op_type("ReduceProd");
    node.add_input("data");
    node.add_output("reduced");
    AddAttribute<int64_t>(node, "keepdims", 1);

    Expect(registry, std::move(node), "test_cc_reduceprod_default_axes_keepdims_benchmark",
           {DefaultOpset(18)}, {256 * 256 * 16}, {1}, []() -> IoData {
             const KernelContext kernel_ctx{DefaultOpset(18)};
             const onnx_kernels::kernel::ReduceProd kernel{kernel_ctx};

             Tensor data = RandnTensor(DataType::FLOAT, {256, 256, 16}, /*seed=*/9701);
             Tensor reduced = kernel(data, /*keepdims=*/true, /*noop_with_empty_axes=*/false);
             return IoData{{std::move(data)}, {std::move(reduced)}};
           });
    return;
  }

  for (DataType dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    const std::string suffix = dtype == DataType::FLOAT16 ? "float16" : "bfloat16";
    for (bool explicit_axes : {false, true}) {
      NodeProto node;
      node.set_op_type("ReduceProd");
      node.add_input("data");
      if (explicit_axes) {
        node.add_input("axes");
      }
      node.add_output("reduced");
      AddAttribute<int64_t>(node, "keepdims", 0);
      Expect(registry, std::move(node),
             "test_cc_reduceprod_" +
                 std::string(explicit_axes ? "negative_axis_" : "default_axes_") + suffix,
             {DefaultOpset(18)}, [dtype, explicit_axes]() -> IoData {
               const auto make_tensor =
                   dtype == DataType::FLOAT16 ? MakeFloat16Tensor : MakeBfloat16Tensor;
               Tensor data =
                   make_tensor("", {2, 3}, {1.5f, -2.0f, 4.0f, -0.5f, 2.0f, 2.5f}, nullptr);
               if (explicit_axes) {
                 return IoData{{std::move(data), Tensor::FromInt64("", {1}, {-1})},
                               {make_tensor("", {2}, {-12.0f, -2.5f}, nullptr)}};
               }
               return IoData{{std::move(data)}, {make_tensor("", {}, {30.0f}, nullptr)}};
             });
    }
  }

  const std::vector<int64_t> shape = {3, 2, 2};
  // Same ``[3, 2, 2]`` ``arange(1, 13)`` payload used by the sibling
  // ``cases_reducesum.cc`` / ``cases_reducel1l2.cc`` files and by the upstream
  // ONNX reference tests for ``ReduceProd``.
  const std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f,  5.0f,  6.0f,
                                     7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
  EmitReduceProdDefaultAxesCase(registry, "test_cc_reduceprod_default_axes_keepdims", shape, values,
                                /*keepdims=*/true);
  EmitReduceProdCase(registry, "test_cc_reduceprod_keepdims", shape, values, {1},
                     /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  EmitReduceProdCase(registry, "test_cc_reduceprod_do_not_keepdims", shape, values, {1},
                     /*keepdims=*/false, /*noop_with_empty_axes=*/false);
  EmitReduceProdCase(registry, "test_cc_reduceprod_negative_axes_keepdims", shape, values, {-2},
                     /*keepdims=*/true,
                     /*noop_with_empty_axes=*/false);
  EmitReduceProdCase(registry, "test_cc_reduceprod_empty_axes_input_noop", shape, values, {},
                     /*keepdims=*/true,
                     /*noop_with_empty_axes=*/true);
  // Reducing over an axis of size 0: the product identity is 1, so the result
  // is a one-filled tensor.
  EmitReduceProdCase(registry, "test_cc_reduceprod_empty_set",
                     /*data_shape=*/{2, 0, 4}, /*data_values=*/{}, {1}, /*keepdims=*/true,
                     /*noop_with_empty_axes=*/false);
  // Non-reduced axis of size 0: the result preserves the empty dimension.
  EmitReduceProdCase(registry, "test_cc_reduceprod_empty_set_non_reduced_axis_zero",
                     /*data_shape=*/{2, 0, 4}, /*data_values=*/{}, {2}, /*keepdims=*/true,
                     /*noop_with_empty_axes=*/false);
  EmitReduceProdCase(registry, "test_cc_reduceprod_empty_negative_axis_keepdims",
                     /*data_shape=*/{1, 0, 3}, /*data_values=*/{}, {-1}, /*keepdims=*/true,
                     /*noop_with_empty_axes=*/false);

  // Upstream ``test_reduce_prod_*`` ONNX node tests.
  const std::vector<float> random_values = {
      0.9762700796f, 4.303787231f, 2.055267572f, 0.8976636529f, -1.526903987f, 2.917882204f,
      -1.24825573f,  7.835460186f, 9.273255348f, -2.331169605f, 5.83450079f,   0.5778983831f,
  };
  EmitReduceProdCase(registry, "test_reduce_prod_keepdims_example", shape, values, {1},
                     /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  EmitReduceProdCase(registry, "test_reduce_prod_keepdims_random", shape, random_values, {1},
                     /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  EmitReduceProdCase(registry, "test_reduce_prod_do_not_keepdims_example", shape, values, {1},
                     /*keepdims=*/false, /*noop_with_empty_axes=*/false);
  EmitReduceProdCase(registry, "test_reduce_prod_do_not_keepdims_random", shape, random_values, {1},
                     /*keepdims=*/false, /*noop_with_empty_axes=*/false);
  EmitReduceProdDefaultAxesCase(registry, "test_reduce_prod_default_axes_keepdims_example", shape,
                                values, /*keepdims=*/true);
  EmitReduceProdDefaultAxesCase(registry, "test_reduce_prod_default_axes_keepdims_random", shape,
                                random_values, /*keepdims=*/true);
  EmitReduceProdCase(registry, "test_reduce_prod_negative_axes_keepdims_example", shape, values,
                     {-2}, /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  EmitReduceProdCase(registry, "test_reduce_prod_negative_axes_keepdims_random", shape,
                     random_values, {-2}, /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  EmitReduceProdCase(registry, "test_reduce_prod_empty_set",
                     /*data_shape=*/{2, 0, 4}, /*data_values=*/{}, {1}, /*keepdims=*/true,
                     /*noop_with_empty_axes=*/false);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test
