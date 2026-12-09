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

void EmitReduceSumOnnxCase(std::vector<TestCase> &registry, const std::string &case_name,
                           const std::vector<int64_t> &data_shape,
                           const std::vector<float> &data_values,
                           const std::vector<int64_t> &axes_values, bool keepdims,
                           bool noop_with_empty_axes, int64_t opset_version = 13) {
  const OpsetId opset = DefaultOpset(opset_version);

  NodeProto node;
  node.set_op_type("ReduceSum");
  node.add_input("data");
  node.add_input("axes");
  node.add_output("reduced");
  AddAttribute<int64_t>(node, "keepdims", keepdims ? 1 : 0);
  if (noop_with_empty_axes) {
    AddAttribute<int64_t>(node, "noop_with_empty_axes", 1);
  }
  Expect(registry, std::move(node), case_name, {opset},
         [data_shape, data_values, axes_values, keepdims, noop_with_empty_axes,
          opset_version]() -> IoData {
           const OpsetId opset = DefaultOpset(opset_version);

           const KernelContext ctx{opset};
           const onnx_kernels::kernel::ReduceSum kernel{ctx};

           Tensor data = Tensor::FromFloat("", data_shape, data_values);
           Tensor axes =
               Tensor::FromInt64("", {static_cast<int64_t>(axes_values.size())}, axes_values);
           Tensor reduced = kernel(data, axes, keepdims, noop_with_empty_axes);

           return IoData{{std::move(data), std::move(axes)}, {std::move(reduced)}};
         });
}

// ---------------------------------------------------------------------------
// Registers ``test_reduce_sum_*`` cases mirroring the upstream ONNX node
// tests. The test names are chosen so that the upstream ONNX name is a
// substring of the onnx-light test name, satisfying the substring check in
// ``test_backend_test_names_onnx_vs_onnxlight.py``. Outputs are computed by
// the reference kernel so the data does not need to bit-match the upstream
// ``np.random.seed(0); np.random.uniform(-10, 10, ...)`` fixture.
// ---------------------------------------------------------------------------
void RegisterReduceSumOnnxCases(std::vector<TestCase> &registry) {
  const std::vector<int64_t> shape = {3, 2, 2};
  const std::vector<float> example_values = {1.0f, 2.0f, 3.0f, 4.0f,  5.0f,  6.0f,
                                             7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
  // ``np.random.seed(0); np.random.uniform(-10, 10, (3, 2, 2)).astype(np.float32)``
  const std::vector<float> random_values = {
      0.9762700796f, 4.303787231f, 2.055267572f, 0.8976636529f, -1.526903987f, 2.917882204f,
      -1.24825573f,  7.835460186f, 9.273255348f, -2.331169605f, 5.83450079f,   0.5778983831f,
  };

  // keepdims (axis = 1, keepdims = 1)
  EmitReduceSumOnnxCase(registry, "test_reduce_sum_keepdims_example", shape, example_values, {1},
                        /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  EmitReduceSumOnnxCase(registry, "test_reduce_sum_keepdims_random", shape, random_values, {1},
                        /*keepdims=*/true, /*noop_with_empty_axes=*/false);

  // do_not_keepdims (axis = 1, keepdims = 0)
  EmitReduceSumOnnxCase(registry, "test_reduce_sum_do_not_keepdims_example", shape, example_values,
                        {1}, /*keepdims=*/false, /*noop_with_empty_axes=*/false);
  EmitReduceSumOnnxCase(registry, "test_reduce_sum_do_not_keepdims_random", shape, random_values,
                        {1}, /*keepdims=*/false, /*noop_with_empty_axes=*/false);

  // default_axes_keepdims (empty axes -> reduce over all dims, keepdims = 1)
  EmitReduceSumOnnxCase(registry, "test_reduce_sum_default_axes_keepdims_example", shape,
                        example_values, {}, /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  EmitReduceSumOnnxCase(registry, "test_reduce_sum_default_axes_keepdims_random", shape,
                        random_values, {}, /*keepdims=*/true, /*noop_with_empty_axes=*/false);

  // negative_axes_keepdims (axis = -2, keepdims = 1)
  EmitReduceSumOnnxCase(registry, "test_reduce_sum_negative_axes_keepdims_example", shape,
                        example_values, {-2}, /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  EmitReduceSumOnnxCase(registry, "test_reduce_sum_negative_axes_keepdims_random", shape,
                        random_values, {-2}, /*keepdims=*/true, /*noop_with_empty_axes=*/false);

  // empty_axes_input_noop (empty axes + noop_with_empty_axes = 1 -> identity).
  // The ``_example`` name also covers the upstream ``test_reduce_sum_empty_axes_input_noop``
  // entry via the substring check (it is a prefix of ``_example``).
  EmitReduceSumOnnxCase(registry, "test_reduce_sum_empty_axes_input_noop_example", shape,
                        example_values, {}, /*keepdims=*/true, /*noop_with_empty_axes=*/true);

  // empty_set (data shape [2, 0, 4], axes = [1], keepdims = 1 -> zero-filled
  // [2, 1, 4]).
  EmitReduceSumOnnxCase(registry, "test_reduce_sum_empty_set",
                        /*data_shape=*/{2, 0, 4}, /*data_values=*/{}, {1}, /*keepdims=*/true,
                        /*noop_with_empty_axes=*/false);
  // empty_set_non_reduced_axis_zero (data shape [2, 0, 4], axes = [2],
  // keepdims = 1 -> [2, 0, 1] with no elements).
  EmitReduceSumOnnxCase(registry, "test_reduce_sum_empty_set_non_reduced_axis_zero",
                        /*data_shape=*/{2, 0, 4}, /*data_values=*/{}, {2}, /*keepdims=*/true,
                        /*noop_with_empty_axes=*/false);

  // microsoft/onnxruntime#33230: positive and negative last-axis spellings
  // must remain equivalent when another input dimension is empty.
  EmitReduceSumOnnxCase(registry, "test_cc_reducesum_empty_negative_axis_keepdims",
                        /*data_shape=*/{1, 0, 3}, /*data_values=*/{}, {-1}, /*keepdims=*/true,
                        /*noop_with_empty_axes=*/false, /*opset_version=*/18);
  EmitReduceSumOnnxCase(registry, "test_cc_reducesum_empty_positive_axis_keepdims",
                        /*data_shape=*/{1, 0, 3}, /*data_values=*/{}, {2}, /*keepdims=*/true,
                        /*noop_with_empty_axes=*/false, /*opset_version=*/18);
  EmitReduceSumOnnxCase(registry, "test_cc_reducesum_empty_negative_axis_no_keepdims",
                        /*data_shape=*/{0, 3}, /*data_values=*/{}, {-1}, /*keepdims=*/false,
                        /*noop_with_empty_axes=*/false, /*opset_version=*/18);
}

} // namespace

// ---------------------------------------------------------------------------
// ReduceSum — y = sum(data, axes) (since opset 13 in the ai.onnx domain).
// Starting with opset 13 ``axes`` is an optional second input (int64 tensor)
// rather than an attribute; ``keepdims`` (default 1) and
// ``noop_with_empty_axes`` (default 0) remain attributes.
//
// The cases below mirror every upstream ``test_reduce_sum_*`` node test
// expressible against the reference :ref:`kernel::ReduceSum`. The upstream
// suite registers each scenario twice — once with a small deterministic
// ``[[[1, 2], ...]]`` "example" input and once with a NumPy-seeded
// ``_random`` input — but the random variants only differ in their input
// data and therefore add no behavioural coverage beyond the example one;
// only the deterministic variants are ported here (and the ``_example``
// suffix is dropped to match the ``test_cc_`` naming convention used by
// the rest of this registry).
//
// Cases registered:
//
//   * ``test_cc_reducesum_default_axes_keepdims`` — ``axes`` omitted, reduces
//     over every dimension and keeps reduced dims as size 1.
//   * ``test_cc_reducesum_keepdims`` — explicit ``axes = [1]`` with the
//     default ``keepdims = 1`` so the reduced dim is preserved as size 1.
//   * ``test_cc_reducesum_do_not_keepdims`` — explicit ``axes = [1]`` with
//     ``keepdims = 0`` so reduced dims are dropped from the output.
//   * ``test_cc_reducesum_negative_axes_keepdims`` — explicit
//     ``axes = [-2]`` with ``keepdims = 1`` exercises negative-axis support.
//   * ``test_cc_reducesum_empty_axes_input_noop`` — empty ``axes`` input
//     combined with ``noop_with_empty_axes = 1``: the kernel performs an
//     identity copy instead of reducing over all dimensions.
//   * ``test_cc_reducesum_empty_set`` — reducing over an axis of size 0
//     (data shape ``[2, 0, 4]``, ``axes = [1]``, ``keepdims = 1``) returns
//     a zero-initialized tensor of shape ``[2, 1, 4]``.
//   * ``test_cc_reducesum_empty_set_non_reduced_axis_zero`` — when a
//     non-reduced axis has size 0 (data shape ``[2, 0, 4]``,
//     ``axes = [2]``, ``keepdims = 1``) the result preserves the empty
//     dimension and contains no elements.
// ---------------------------------------------------------------------------
void RegisterReduceSumCases(std::vector<TestCase> &registry, TestMode mode) {
  const OpsetId opset = DefaultOpset(13);

  if (mode == TestMode::BENCHMARK) {
    NodeProto node;
    node.set_op_type("ReduceSum");
    node.add_input("data");
    node.add_output("reduced");

    Expect(registry, std::move(node), "test_cc_reducesum_default_axes_keepdims_benchmark", {opset},
           {256 * 256 * 16}, {1}, []() -> IoData {
             const OpsetId opset = DefaultOpset(13);

             const KernelContext reduce_sum_kernel_ctx{opset};
             const onnx_kernels::kernel::ReduceSum reduce_sum_kernel{reduce_sum_kernel_ctx};

             Tensor data = RandnTensor(DataType::FLOAT, {256, 256, 16}, /*seed=*/9701);
             Tensor reduced =
                 reduce_sum_kernel(data, /*keepdims=*/true, /*noop_with_empty_axes=*/false);
             return IoData{{std::move(data)}, {std::move(reduced)}};
           });
    return;
  }

  for (DataType dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    const std::string suffix = dtype == DataType::FLOAT16 ? "float16" : "bfloat16";
    for (bool explicit_axes : {false, true}) {
      NodeProto node;
      node.set_op_type("ReduceSum");
      node.add_input("data");
      if (explicit_axes) {
        node.add_input("axes");
      }
      node.add_output("reduced");
      AddAttribute<int64_t>(node, "keepdims", 0);
      Expect(registry, std::move(node),
             "test_cc_reducesum_" +
                 std::string(explicit_axes ? "negative_axis_" : "default_axes_") + suffix,
             {opset}, [dtype, explicit_axes]() -> IoData {
               const auto make_tensor =
                   dtype == DataType::FLOAT16 ? MakeFloat16Tensor : MakeBfloat16Tensor;
               // Adding one to this value in the input dtype would round it away.
               const float large = dtype == DataType::FLOAT16 ? 2048.0f : 256.0f;
               Tensor data =
                   make_tensor("", {2, 3}, {large, 1.0f, -large, -0.5f, 2.0f, 2.5f}, nullptr);
               if (explicit_axes) {
                 return IoData{{std::move(data), Tensor::FromInt64("", {1}, {-1})},
                               {make_tensor("", {2}, {1.0f, 4.0f}, nullptr)}};
               }
               return IoData{{std::move(data)}, {make_tensor("", {}, {5.0f}, nullptr)}};
             });
    }
  }

  // Upstream ``test_reduce_sum_*`` cases all share the same ``[3, 2, 2]``
  // example input ``[[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]]]``.
  const std::vector<int64_t> example_shape = {3, 2, 2};
  const std::vector<float> example_values = {1.0f, 2.0f, 3.0f, 4.0f,  5.0f,  6.0f,
                                             7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};

  {
    NodeProto node;
    node.set_op_type("ReduceSum");
    node.add_input("data");
    node.add_input("axes");
    node.add_output("reduced");
    AddAttribute<int64_t>(node, "keepdims", 0);
    Expect(registry, std::move(node), "test_cc_reducesum_int64", {opset}, []() -> IoData {
      return IoData{{Tensor::FromInt64("", {2, 2}, {9007199254740993LL, -2, 4, 5}),
                     Tensor::FromInt64("", {1}, {1})},
                    {Tensor::FromInt64("", {2}, {9007199254740991LL, 9})}};
    });
  }

  // ``axes`` omitted, default ``keepdims = 1``: result is a fully-reduced
  // 1x1x1 tensor.
  {
    NodeProto node;
    node.set_op_type("ReduceSum");
    node.add_input("data");
    node.add_output("reduced");
    Expect(registry, std::move(node), "test_cc_reducesum_default_axes_keepdims", {opset},
           [example_shape, example_values]() -> IoData {
             const OpsetId opset = DefaultOpset(13);

             const KernelContext reduce_sum_kernel_ctx{opset};
             const onnx_kernels::kernel::ReduceSum reduce_sum_kernel{reduce_sum_kernel_ctx};

             Tensor data = Tensor::FromFloat("", example_shape, example_values);
             Tensor reduced = reduce_sum_kernel(data, /*keepdims=*/true,
                                                /*noop_with_empty_axes=*/false);

             return IoData{{std::move(data)}, {std::move(reduced)}};
           });
  }

  // Explicit ``axes = [1]`` with default ``keepdims = 1``: reduced dim
  // is preserved as size 1.
  {
    NodeProto node;
    node.set_op_type("ReduceSum");
    node.add_input("data");
    node.add_input("axes");
    node.add_output("reduced");
    Expect(registry, std::move(node), "test_cc_reducesum_keepdims", {opset},
           [example_shape, example_values]() -> IoData {
             const OpsetId opset = DefaultOpset(13);

             const KernelContext reduce_sum_kernel_ctx{opset};
             const onnx_kernels::kernel::ReduceSum reduce_sum_kernel{reduce_sum_kernel_ctx};

             Tensor data = Tensor::FromFloat("", example_shape, example_values);
             Tensor axes = Tensor::FromInt64("", {1}, {1});
             Tensor reduced = reduce_sum_kernel(data, axes, /*keepdims=*/true,
                                                /*noop_with_empty_axes=*/false);

             return IoData{{std::move(data), std::move(axes)}, {std::move(reduced)}};
           });
  }

  // Explicit ``axes = [1]`` with ``keepdims = 0``: reduced dim is dropped.
  {
    NodeProto node;
    node.set_op_type("ReduceSum");
    node.add_input("data");
    node.add_input("axes");
    node.add_output("reduced");

    AttributeProto *attr = node.add_attribute();
    attr->set_name("keepdims");
    attr->set_type(AttributeProto::AttributeType::INT);
    attr->set_i(0);
    Expect(registry, std::move(node), "test_cc_reducesum_do_not_keepdims", {opset},
           [example_shape, example_values]() -> IoData {
             const OpsetId opset = DefaultOpset(13);

             const KernelContext reduce_sum_kernel_ctx{opset};
             const onnx_kernels::kernel::ReduceSum reduce_sum_kernel{reduce_sum_kernel_ctx};

             Tensor data = Tensor::FromFloat("", example_shape, example_values);
             Tensor axes = Tensor::FromInt64("", {1}, {1});
             Tensor reduced = reduce_sum_kernel(data, axes, /*keepdims=*/false,
                                                /*noop_with_empty_axes=*/false);

             return IoData{{std::move(data), std::move(axes)}, {std::move(reduced)}};
           });
  }

  // Negative axis = -2 with ``keepdims = 1`` (default).
  {
    NodeProto node;
    node.set_op_type("ReduceSum");
    node.add_input("data");
    node.add_input("axes");
    node.add_output("reduced");
    Expect(registry, std::move(node), "test_cc_reducesum_negative_axes_keepdims", {opset},
           [example_shape, example_values]() -> IoData {
             const OpsetId opset = DefaultOpset(13);

             const KernelContext reduce_sum_kernel_ctx{opset};
             const onnx_kernels::kernel::ReduceSum reduce_sum_kernel{reduce_sum_kernel_ctx};

             Tensor data = Tensor::FromFloat("", example_shape, example_values);
             Tensor axes = Tensor::FromInt64("", {1}, {-2});
             Tensor reduced = reduce_sum_kernel(data, axes, /*keepdims=*/true,
                                                /*noop_with_empty_axes=*/false);

             return IoData{{std::move(data), std::move(axes)}, {std::move(reduced)}};
           });
  }

  // Empty ``axes`` input combined with ``noop_with_empty_axes = 1`` is an
  // identity (the kernel returns a copy of ``data``).
  {
    NodeProto node;
    node.set_op_type("ReduceSum");
    node.add_input("data");
    node.add_input("axes");
    node.add_output("reduced");

    AttributeProto *attr = node.add_attribute();
    attr->set_name("noop_with_empty_axes");
    attr->set_type(AttributeProto::AttributeType::INT);
    attr->set_i(1);
    Expect(registry, std::move(node), "test_cc_reducesum_empty_axes_input_noop", {opset},
           [example_shape, example_values]() -> IoData {
             const OpsetId opset = DefaultOpset(13);

             const KernelContext reduce_sum_kernel_ctx{opset};
             const onnx_kernels::kernel::ReduceSum reduce_sum_kernel{reduce_sum_kernel_ctx};

             Tensor data = Tensor::FromFloat("", example_shape, example_values);
             Tensor axes = Tensor::FromInt64("", {0}, {});
             Tensor reduced = reduce_sum_kernel(data, axes, /*keepdims=*/true,
                                                /*noop_with_empty_axes=*/true);

             return IoData{{std::move(data), std::move(axes)}, {std::move(reduced)}};
           });
  }

  // Reducing over an axis of size 0: data shape ``[2, 0, 4]``, ``axes = [1]``,
  // ``keepdims = 1`` yields a zero-initialized ``[2, 1, 4]`` tensor.
  {
    NodeProto node;
    node.set_op_type("ReduceSum");
    node.add_input("data");
    node.add_input("axes");
    node.add_output("reduced");
    Expect(registry, std::move(node), "test_cc_reducesum_empty_set", {opset}, []() -> IoData {
      const OpsetId opset = DefaultOpset(13);

      const KernelContext reduce_sum_kernel_ctx{opset};
      const onnx_kernels::kernel::ReduceSum reduce_sum_kernel{reduce_sum_kernel_ctx};

      Tensor data = Tensor::FromFloat("", {2, 0, 4}, {});
      Tensor axes = Tensor::FromInt64("", {1}, {1});
      Tensor reduced = reduce_sum_kernel(data, axes, /*keepdims=*/true,
                                         /*noop_with_empty_axes=*/false);

      return IoData{{std::move(data), std::move(axes)}, {std::move(reduced)}};
    });
  }

  // Non-reduced axis of size 0: data shape ``[2, 0, 4]``, ``axes = [2]``,
  // ``keepdims = 1`` yields a ``[2, 0, 1]`` tensor (no elements).
  {
    NodeProto node;
    node.set_op_type("ReduceSum");
    node.add_input("data");
    node.add_input("axes");
    node.add_output("reduced");
    Expect(registry, std::move(node), "test_cc_reducesum_empty_set_non_reduced_axis_zero", {opset},
           []() -> IoData {
             const OpsetId opset = DefaultOpset(13);

             const KernelContext reduce_sum_kernel_ctx{opset};
             const onnx_kernels::kernel::ReduceSum reduce_sum_kernel{reduce_sum_kernel_ctx};

             Tensor data = Tensor::FromFloat("", {2, 0, 4}, {});
             Tensor axes = Tensor::FromInt64("", {1}, {2});
             Tensor reduced = reduce_sum_kernel(data, axes, /*keepdims=*/true,
                                                /*noop_with_empty_axes=*/false);

             return IoData{{std::move(data), std::move(axes)}, {std::move(reduced)}};
           });
  }

  RegisterReduceSumOnnxCases(registry);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test
