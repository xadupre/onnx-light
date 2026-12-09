// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/expect.h"
#include "onnx_extensions/backend_test/cases/math/include_math_cases.h"
#include "onnx_extensions/kernels/kernels/math/include_math_kernels.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test {

namespace {

NodeProto MakeCumProdNode(bool exclusive, bool reverse) {
  NodeProto node;
  node.set_op_type("CumProd");
  node.add_input("x");
  node.add_input("axis");
  node.add_output("y");
  if (exclusive) {
    AttributeProto *attr = node.add_attribute();
    attr->set_name("exclusive");
    attr->set_type(AttributeProto::INT);
    attr->set_i(1);
  }
  if (reverse) {
    AttributeProto *attr = node.add_attribute();
    attr->set_name("reverse");
    attr->set_type(AttributeProto::INT);
    attr->set_i(1);
  }
  return node;
}

} // namespace

// ---------------------------------------------------------------------------
// CumProd — cumulative product of the input tensor along a selected axis.
// Mirrors the docstring example in the upstream ``CumProd`` schema (opset 26).
// ---------------------------------------------------------------------------
void RegisterCumProdCases(std::vector<TestCase> &registry, TestMode mode) {
  const OpsetId opset = DefaultOpset(26);

  if (mode == TestMode::BENCHMARK) {
    NodeProto node = MakeCumProdNode(/*exclusive=*/false, /*reverse=*/false);
    const std::vector<int64_t> shape = {kBenchmarkElementwiseSize};
    const int64_t count = kBenchmarkElementwiseSize;
    Expect(registry, std::move(node), "test_cc_cumprod_benchmark", {opset}, {count, 1}, {count},
           [shape]() -> IoData {
             const OpsetId opset = DefaultOpset(26);

             const KernelContext cumprod_kernel_ctx{opset};
             const onnx_kernels::kernel::CumProd cumprod_kernel{cumprod_kernel_ctx};

             Tensor x = Tensor::FromDouble("", shape, std::vector<double>(count, 1.0));
             Tensor axis = Tensor::FromInt32("", {}, {0});
             Tensor y = cumprod_kernel(x, axis);
             return IoData{{std::move(x), std::move(axis)}, {std::move(y)}};
           });
    return;
  }

  for (DataType dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    const std::string suffix = dtype == DataType::FLOAT16 ? "float16" : "bfloat16";
    for (bool reverse_exclusive : {false, true}) {
      NodeProto node = MakeCumProdNode(reverse_exclusive, reverse_exclusive);
      Expect(registry, std::move(node),
             "test_cc_cumprod_" +
                 std::string(reverse_exclusive ? "reverse_exclusive_" : "inclusive_") + suffix,
             {opset}, [dtype, reverse_exclusive]() -> IoData {
               const auto make_tensor =
                   dtype == DataType::FLOAT16 ? MakeFloat16Tensor : MakeBfloat16Tensor;
               Tensor x = make_tensor("", {3, 2}, {0.5f, -2.0f, -3.0f, 4.0f, 2.0f, 0.0f}, nullptr);
               Tensor axis = Tensor::FromInt64("", {}, {-2});
               Tensor y =
                   reverse_exclusive
                       ? make_tensor("", {3, 2}, {-6.0f, 0.0f, 2.0f, 0.0f, 1.0f, 1.0f}, nullptr)
                       : make_tensor("", {3, 2}, {0.5f, -2.0f, -1.5f, -8.0f, -3.0f, -0.0f},
                                     nullptr);
               return IoData{{std::move(x), std::move(axis)}, {std::move(y)}};
             });
    }
  }

  // 1-D inclusive cumulative product (axis = 0).
  {
    NodeProto node = MakeCumProdNode(/*exclusive=*/false, /*reverse=*/false);
    Expect(registry, std::move(node), "test_cumprod_1d", {opset}, []() -> IoData {
      const OpsetId opset = DefaultOpset(26);

      const KernelContext cumprod_kernel_ctx{opset};
      const onnx_kernels::kernel::CumProd cumprod_kernel{cumprod_kernel_ctx};

      Tensor x = Tensor::FromDouble("", {3}, {1.0, 2.0, 3.0});
      Tensor axis = Tensor::FromInt32("", {}, {0});
      Tensor y = cumprod_kernel(x, axis);
      return IoData{{std::move(x), std::move(axis)}, {std::move(y)}};
    });
  }

  // 1-D exclusive cumulative product (axis = 0).
  {
    NodeProto node = MakeCumProdNode(/*exclusive=*/true, /*reverse=*/false);
    Expect(registry, std::move(node), "test_cumprod_1d_exclusive", {opset}, []() -> IoData {
      const OpsetId opset = DefaultOpset(26);

      const KernelContext cumprod_kernel_ctx{opset};
      const onnx_kernels::kernel::CumProd cumprod_kernel{cumprod_kernel_ctx};

      Tensor x = Tensor::FromDouble("", {3}, {1.0, 2.0, 3.0});
      Tensor axis = Tensor::FromInt32("", {}, {0});
      Tensor y = cumprod_kernel(x, axis, /*exclusive=*/true);
      return IoData{{std::move(x), std::move(axis)}, {std::move(y)}};
    });
  }

  // 1-D reverse cumulative product (axis = 0).
  {
    NodeProto node = MakeCumProdNode(/*exclusive=*/false, /*reverse=*/true);
    Expect(registry, std::move(node), "test_cumprod_1d_reverse", {opset}, []() -> IoData {
      const OpsetId opset = DefaultOpset(26);

      const KernelContext cumprod_kernel_ctx{opset};
      const onnx_kernels::kernel::CumProd cumprod_kernel{cumprod_kernel_ctx};

      Tensor x = Tensor::FromDouble("", {3}, {1.0, 2.0, 3.0});
      Tensor axis = Tensor::FromInt32("", {}, {0});
      Tensor y = cumprod_kernel(x, axis, /*exclusive=*/false, /*reverse=*/true);
      return IoData{{std::move(x), std::move(axis)}, {std::move(y)}};
    });
  }

  // 1-D reverse + exclusive cumulative product (axis = 0).
  {
    NodeProto node = MakeCumProdNode(/*exclusive=*/true, /*reverse=*/true);
    Expect(registry, std::move(node), "test_cumprod_1d_reverse_exclusive", {opset}, []() -> IoData {
      const OpsetId opset = DefaultOpset(26);

      const KernelContext cumprod_kernel_ctx{opset};
      const onnx_kernels::kernel::CumProd cumprod_kernel{cumprod_kernel_ctx};

      Tensor x = Tensor::FromDouble("", {3}, {1.0, 2.0, 3.0});
      Tensor axis = Tensor::FromInt32("", {}, {0});
      Tensor y = cumprod_kernel(x, axis, /*exclusive=*/true, /*reverse=*/true);
      return IoData{{std::move(x), std::move(axis)}, {std::move(y)}};
    });
  }

  // 2-D cumulative product along axis 0.
  {
    NodeProto node = MakeCumProdNode(/*exclusive=*/false, /*reverse=*/false);
    Expect(registry, std::move(node), "test_cumprod_2d_axis_0", {opset}, []() -> IoData {
      const OpsetId opset = DefaultOpset(26);

      const KernelContext cumprod_kernel_ctx{opset};
      const onnx_kernels::kernel::CumProd cumprod_kernel{cumprod_kernel_ctx};

      Tensor x = Tensor::FromDouble("", {2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
      Tensor axis = Tensor::FromInt32("", {}, {0});
      Tensor y = cumprod_kernel(x, axis);
      return IoData{{std::move(x), std::move(axis)}, {std::move(y)}};
    });
  }

  // 2-D cumulative product along axis 1.
  {
    NodeProto node = MakeCumProdNode(/*exclusive=*/false, /*reverse=*/false);
    Expect(registry, std::move(node), "test_cumprod_2d_axis_1", {opset}, []() -> IoData {
      const OpsetId opset = DefaultOpset(26);

      const KernelContext cumprod_kernel_ctx{opset};
      const onnx_kernels::kernel::CumProd cumprod_kernel{cumprod_kernel_ctx};

      Tensor x = Tensor::FromDouble("", {2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
      Tensor axis = Tensor::FromInt32("", {}, {1});
      Tensor y = cumprod_kernel(x, axis);
      return IoData{{std::move(x), std::move(axis)}, {std::move(y)}};
    });
  }

  // 2-D cumulative product along negative axis (-1) — axis input is INT64.
  {
    NodeProto node = MakeCumProdNode(/*exclusive=*/false, /*reverse=*/false);
    Expect(registry, std::move(node), "test_cumprod_2d_negative_axis", {opset}, []() -> IoData {
      const OpsetId opset = DefaultOpset(26);

      const KernelContext cumprod_kernel_ctx{opset};
      const onnx_kernels::kernel::CumProd cumprod_kernel{cumprod_kernel_ctx};

      Tensor x = Tensor::FromDouble("", {2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
      Tensor axis = Tensor::FromInt64("", {}, {static_cast<int64_t>(-1)});
      Tensor y = cumprod_kernel(x, axis);
      return IoData{{std::move(x), std::move(axis)}, {std::move(y)}};
    });
  }

  // 2-D cumulative product on INT32 input along axis 0.
  {
    NodeProto node = MakeCumProdNode(/*exclusive=*/false, /*reverse=*/false);
    Expect(registry, std::move(node), "test_cumprod_2d_int32", {opset}, []() -> IoData {
      const OpsetId opset = DefaultOpset(26);

      const KernelContext cumprod_kernel_ctx{opset};
      const onnx_kernels::kernel::CumProd cumprod_kernel{cumprod_kernel_ctx};

      Tensor x = Tensor::FromInt32("", {2, 3}, {1, 2, 3, 4, 5, 6});
      Tensor axis = Tensor::FromInt32("", {}, {0});
      Tensor y = cumprod_kernel(x, axis);
      return IoData{{std::move(x), std::move(axis)}, {std::move(y)}};
    });
  }

  // 1-D exclusive cumulative product on INT32 input (axis = 0).
  {
    NodeProto node = MakeCumProdNode(/*exclusive=*/true, /*reverse=*/false);
    Expect(registry, std::move(node), "test_cumprod_1d_int32_exclusive", {opset}, []() -> IoData {
      const OpsetId opset = DefaultOpset(26);

      const KernelContext cumprod_kernel_ctx{opset};
      const onnx_kernels::kernel::CumProd cumprod_kernel{cumprod_kernel_ctx};

      Tensor x = Tensor::FromInt32("", {5}, {1, 2, 3, 4, 5});
      Tensor axis = Tensor::FromInt32("", {}, {0});
      Tensor y = cumprod_kernel(x, axis, /*exclusive=*/true);
      return IoData{{std::move(x), std::move(axis)}, {std::move(y)}};
    });
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test
