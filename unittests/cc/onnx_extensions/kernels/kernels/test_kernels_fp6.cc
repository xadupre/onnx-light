// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/test_case.h"
#include "onnx_extensions/kernels/kernels/tensor/include_tensor_kernels.h"

#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;

TEST(KernelClass, Opset30PassThroughPreservesPackedFp6) {
  using core::runtime::DataType;
  using core::runtime::Tensor;
  const onnx_kernels::kernel::KernelContext ctx{core::backend_test::DefaultOpset(30)};
  const onnx_kernels::kernel::Identity identity{ctx};
  const onnx_kernels::kernel::Reshape reshape{ctx};
  const onnx_kernels::kernel::BitCast bit_cast{ctx};
  const std::vector<uint8_t> bytes{0x3f, 0x92, 0x86, 0x19};
  const Tensor target_shape = Tensor::FromInt64("", {2}, {1, 5});
  for (const auto from : {DataType::FLOAT6E2M3, DataType::FLOAT6E3M2}) {
    SCOPED_TRACE(from);
    const auto to = from == DataType::FLOAT6E2M3 ? DataType::FLOAT6E3M2 : DataType::FLOAT6E2M3;
    Tensor input("", from, {5}, bytes);
    const Tensor alias = identity(input);
    const Tensor reshaped = reshape(alias, target_shape);
    const Tensor reinterpreted = bit_cast(reshaped, to);
    EXPECT_EQ(alias.shape, input.shape);
    EXPECT_EQ(reshaped.shape, (std::vector<int64_t>{1, 5}));
    EXPECT_EQ(reinterpreted.shape, reshaped.shape);
    EXPECT_EQ(alias.data_type, from);
    EXPECT_EQ(reshaped.data_type, from);
    EXPECT_EQ(reinterpreted.data_type, to);
    EXPECT_EQ(alias.bytes(), input.bytes());
    EXPECT_EQ(std::vector<uint8_t>(alias.bytes(), alias.bytes() + alias.size_bytes()), bytes);
    EXPECT_EQ(reshaped.data, bytes);
    EXPECT_EQ(reinterpreted.data, bytes);
  }
}
