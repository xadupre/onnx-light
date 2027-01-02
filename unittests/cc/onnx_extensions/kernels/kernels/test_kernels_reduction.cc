// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/float16_promote.h"
#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/kernels/parallel_for.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_core/runtime/tuning/cpu_executor.h"
#include "onnx_core/runtime/tuning/kernel_tuning.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_extensions/kernels/kernels/reduction/include_reduction_kernels.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::DefaultOpset;
using core::runtime::RuntimeContext;
using core::runtime::Shape;
using core::runtime::Tensor;
using onnx_kernels::kernel::KernelContext;
using onnx_kernels::kernel::ReduceL1;
using onnx_kernels::kernel::ReduceL2;
using onnx_kernels::kernel::ReduceLogSumExp;
using onnx_kernels::kernel::ReduceMax;
using onnx_kernels::kernel::ReduceMean;
using onnx_kernels::kernel::ReduceMin;
using onnx_kernels::kernel::ReduceProd;
using onnx_kernels::kernel::ReduceSum;
using onnx_kernels::kernel::ReduceSumSquare;

namespace Test {

TEST(KernelClass, HalfReductionsStridedAxes) {
  const KernelContext ctx{DefaultOpset(18)};
  const ReduceSum sum{ctx};
  const ReduceL1 l1{ctx};
  const ReduceProd prod{ctx};
  using core::runtime::DataType;
  using core::runtime::MakeBfloat16Tensor;
  using core::runtime::MakeFloat16Tensor;
  for (const DataType dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    auto make_tensor = [dtype](const Shape &shape, const std::vector<float> &values) {
      return dtype == DataType::FLOAT16 ? MakeFloat16Tensor(shape, values)
                                        : MakeBfloat16Tensor(shape, values);
    };
    const Tensor input = make_tensor({2, 3, 2}, {1, -2, 3, -4, 5, -6, 7, 9, -9, 12, -11, 15});
    for (bool keepdims : {false, true}) {
      const auto check = [&](const auto &kernel, const Tensor &axes, const Shape &shape,
                             const std::vector<float> &values) {
        const Tensor expected = make_tensor(shape, values);
        const Tensor result = kernel(input, axes, keepdims);
        EXPECT_EQ(result.data_type, dtype);
        EXPECT_EQ(result.shape, shape);
        EXPECT_EQ(result.data, expected.data);
        Tensor preallocated = make_tensor(shape, std::vector<float>(values.size(), 0.0f));
        kernel(input, axes, keepdims, false, preallocated);
        EXPECT_EQ(preallocated.data, expected.data);
      };
      const Tensor first_axis = Tensor::FromInt64({1}, {0});
      const Shape first_shape = keepdims ? Shape{1, 3, 2} : Shape{3, 2};
      check(sum, first_axis, first_shape, {8, 7, -6, 8, -6, 9});
      check(l1, first_axis, first_shape, {8, 11, 12, 16, 16, 21});
      check(prod, first_axis, first_shape, {7, -18, -27, -48, -55, -90});
      const Tensor non_adjacent_axes = Tensor::FromInt64({2}, {0, 2});
      const Shape non_adjacent_shape = keepdims ? Shape{1, 3, 1} : Shape{3};
      check(sum, non_adjacent_axes, non_adjacent_shape, {15, 2, 3});
      check(l1, non_adjacent_axes, non_adjacent_shape, {19, 28, 37});
      check(prod, non_adjacent_axes, non_adjacent_shape, {-126, 1296, 4950});
    }
  }
}

TEST(KernelClass, ReduceLogSumExpNonFiniteInputs) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const Tensor data =
      Tensor::FromFloat({5, 2}, {inf, -inf, -inf, -inf, -inf, 2.0f, inf, nan, 0.0f, 0.0f});
  const Tensor axes = Tensor::FromInt64({1}, {1});
  for (int64_t opset : {13, 18}) {
    const ReduceLogSumExp kernel{KernelContext{DefaultOpset(opset)}};
    const Tensor result = kernel(data, axes, /*keepdims=*/false);
    ASSERT_EQ(result.shape, (std::vector<int64_t>{5}));
    EXPECT_EQ(result.AsFloat()[0], inf);
    EXPECT_EQ(result.AsFloat()[1], -inf);
    EXPECT_FLOAT_EQ(result.AsFloat()[2], 2.0f);
    EXPECT_TRUE(std::isnan(result.AsFloat()[3]));
    EXPECT_FLOAT_EQ(result.AsFloat()[4], std::log(2.0f));
  }
}

TEST(KernelClass, ReduceLogSumExpFloat16LargeReduction) {
  const Tensor axes = Tensor::FromInt64({1}, {1});
  for (int64_t opset : {13, 18, 28}) {
    const ReduceLogSumExp kernel{KernelContext{DefaultOpset(opset)}};
    for (bool keepdims : {false, true}) {
      for (const std::vector<float> &values : {std::vector<float>{0.0f}, {8.0f}, {-1.0f, 0.0f}}) {
        const int64_t repeats = 65536;
        std::vector<float> input;
        input.reserve(static_cast<size_t>(repeats) * values.size());
        for (int64_t i = 0; i < repeats; ++i) {
          input.insert(input.end(), values.begin(), values.end());
        }
        const Tensor data =
            core::runtime::MakeFloat16Tensor({1, static_cast<int64_t>(input.size())}, input);
        const Tensor result = opset == 13 ? kernel(data, keepdims) : kernel(data, axes, keepdims);
        EXPECT_EQ(result.data_type, core::runtime::DataType::FLOAT16);
        const std::vector<int64_t> expected_shape = keepdims      ? std::vector<int64_t>{1, 1}
                                                    : opset == 13 ? std::vector<int64_t>{}
                                                                  : std::vector<int64_t>{1};
        EXPECT_EQ(result.shape, expected_shape);
        float sum = 0.0f;
        for (float value : values) {
          sum += std::exp(value);
        }
        const float expected = std::log(static_cast<float>(repeats)) + std::log(sum);
        const Tensor expected_tensor = core::runtime::MakeFloat16Tensor(result.shape, {expected});
        EXPECT_EQ(result.data, expected_tensor.data);
        Tensor preallocated = core::runtime::MakeFloat16Tensor(result.shape, {0.0f});
        if (opset == 13) {
          kernel(data, keepdims, /*noop_with_empty_axes=*/false, preallocated);
        } else {
          kernel(data, axes, keepdims, /*noop_with_empty_axes=*/false, preallocated);
        }
        EXPECT_EQ(preallocated.data, expected_tensor.data);
      }
    }
  }
}

TEST(KernelClass, NativeReductionDoublePrecisionAndEmptyIdentities) {
  const KernelContext ctx{DefaultOpset(18)};
  const Tensor data = Tensor::FromDouble({2, 2}, {1, 1 + 1e-12, 2, 2 + 1e-12});
  const Tensor axes = Tensor::FromInt64({1}, {-1});
  const Tensor empty_axes = Tensor::FromInt64({0}, {});
  ReduceMin minimum{ctx};
  ReduceMax maximum{ctx};
  ReduceMean mean{ctx};
  Tensor out = Tensor::FromDouble({2}, {0, 0});
  minimum(data, axes, false, false, out);
  EXPECT_EQ(out.AsDouble()[0], 1);
  maximum(data, axes, false, false, out);
  EXPECT_EQ(out.AsDouble()[0], 1 + 1e-12);
  mean(data, axes, false, false, out);
  EXPECT_EQ(out.AsDouble()[0], (1 + (1 + 1e-12)) / 2);
  EXPECT_EQ(mean(data, empty_axes, false, true).data, data.data);
  const Tensor empty = Tensor::FromDouble({0, 3}, {});
  const Tensor axis0 = Tensor::FromInt64({1}, {0});
  Tensor low = minimum(empty, axis0, false);
  Tensor high = maximum(empty, axis0, false);
  Tensor average = mean(empty, axis0, false);
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(low.AsDouble()[i], std::numeric_limits<double>::infinity());
    EXPECT_EQ(high.AsDouble()[i], -std::numeric_limits<double>::infinity());
    EXPECT_TRUE(std::isnan(average.AsDouble()[i]));
  }
  const Tensor integers = Tensor::FromInt64({2}, {9007199254740993LL, 9007199254740992LL});
  EXPECT_EQ(maximum(integers).AsInt64()[0], 9007199254740993LL);
  const Tensor nan_data = Tensor::FromDouble({2}, {NAN, 1});
  EXPECT_TRUE(std::isnan(minimum(nan_data).AsDouble()[0]));
  EXPECT_TRUE(std::isnan(maximum(nan_data).AsDouble()[0]));
}

TEST(KernelClass, ReduceSumDefaultAxesReducesAll) {
  const KernelContext ctx{DefaultOpset(13)};
  ReduceSum reduce_sum{ctx};
  Tensor data = Tensor::FromFloat({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor y = reduce_sum(data); // keepdims=true, noop_with_empty_axes=false
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 1}));
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 21.0f);
}

TEST(KernelClass, ReduceSumUint32PreservesHighBitsAndWrapsWithoutFloatConversion) {
  onnx_kernels::RegisterKernelFunctions();
  const ReduceSum sum{KernelContext{DefaultOpset(29)}};
  ASSERT_NE(core::runtime::GetKernelTuningRegistry().FindSchema(
                sum.TuningKey(core::runtime::DataType::UINT32)),
            nullptr);
  const Tensor data = Tensor::FromUint32({2, 3}, {0x80000000, 0x7FFFFFFF, 0, 0xFFFFFFFF, 1, 1});
  const Tensor axis = Tensor::FromInt64({1}, {-1});
  const Tensor empty_axes = Tensor::FromInt64({0}, {});
  for (bool keepdims : {false, true}) {
    const Shape shape = keepdims ? Shape{2, 1} : Shape{2};
    const Tensor expected = Tensor::FromUint32(shape, {0xFFFFFFFF, 1});
    const Tensor result = sum(data, axis, keepdims);
    EXPECT_EQ(result.data_type, core::runtime::DataType::UINT32);
    EXPECT_EQ(result.shape, shape);
    EXPECT_EQ(result.size_bytes(), 2 * sizeof(uint32_t));
    EXPECT_EQ(result.data, expected.data);
    Tensor preallocated = Tensor::FromUint32(shape, {0, 0});
    sum(data, axis, keepdims, false, preallocated);
    EXPECT_EQ(preallocated.data, expected.data);
    const Shape all_shape = keepdims ? Shape{1, 1} : Shape{};
    const Tensor all_expected = Tensor::FromUint32(all_shape, {0});
    EXPECT_EQ(sum(data, keepdims).data, all_expected.data);
    Tensor all_preallocated = Tensor::FromUint32(all_shape, {1});
    sum(data, keepdims, false, all_preallocated);
    EXPECT_EQ(all_preallocated.data, all_expected.data);
    EXPECT_EQ(sum(data, empty_axes, keepdims).data, all_expected.data);
    EXPECT_EQ(sum(data, keepdims, true).data, data.data);
    EXPECT_EQ(sum(data, empty_axes, keepdims, true).data, data.data);
    Tensor noop = Tensor::FromUint32(data.shape, std::vector<uint32_t>(6, 0));
    sum(data, keepdims, true, noop);
    EXPECT_EQ(noop.data, data.data);
    sum(data, empty_axes, keepdims, true, noop);
    EXPECT_EQ(noop.data, data.data);
  }
  const Tensor high_bit = Tensor::FromUint32({1}, {0x80000000});
  EXPECT_EQ(sum(high_bit, false).data, high_bit.data);
  Tensor wrong_size(core::runtime::DataType::UINT32, {}, std::vector<uint8_t>(8));
  EXPECT_THROW(sum(data, false, false, wrong_size), std::invalid_argument);
  Tensor wrong_type = Tensor::FromInt64({}, {0});
  EXPECT_THROW(sum(data, false, false, wrong_type), std::invalid_argument);
}

TEST(KernelClass, ReduceSumUint32EmptyReductionAndNoop) {
  const ReduceSum sum{KernelContext{DefaultOpset(29)}};
  const Tensor empty = Tensor::FromUint32({2, 0, 3}, {});
  const Tensor axis = Tensor::FromInt64({1}, {1});
  const Tensor empty_axes = Tensor::FromInt64({0}, {});
  const Tensor expected = Tensor::FromUint32({2, 3}, std::vector<uint32_t>(6, 0));
  const Tensor result = sum(empty, axis, false);
  EXPECT_EQ(result.shape, expected.shape);
  EXPECT_EQ(result.data, expected.data);
  EXPECT_EQ(sum(empty, false).data, Tensor::FromUint32({}, {0}).data);
  const Tensor noop = sum(empty, empty_axes, false, true);
  EXPECT_EQ(noop.shape, empty.shape);
  EXPECT_EQ(noop.size_bytes(), 0u);
}

TEST(KernelClass, ReduceSumParallelLeadingSlicesMatchSerial) {
  core::runtime::CpuExecutionPolicy policy;
  policy.num_threads = 2;
  policy.affinity_policy = core::runtime::CpuAffinityPolicy::kNone;
  const auto executor = core::runtime::GlobalCpuExecutorRegistry().Acquire(policy);
  const core::runtime::CpuExecutorScope executor_scope(executor.get());
  onnx_kernels::RegisterKernelFunctions();
  ReduceSum sum{KernelContext{DefaultOpset(18)}};
  for (int32_t dtype : {core::runtime::DataType::FLOAT, core::runtime::DataType::DOUBLE,
                        core::runtime::DataType::INT64}) {
    ASSERT_NE(core::runtime::GetKernelTuningRegistry().FindSchema(sum.TuningKey(dtype)), nullptr);
  }

  std::vector<float> values(2 * 4 * 257);
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 7;
  const Tensor data = Tensor::FromFloat({2, 4, 257}, values);
  const Tensor last_axis = Tensor::FromInt64({1}, {-1});
  const Tensor middle_axis = Tensor::FromInt64({1}, {1});
  const Tensor first_axis = Tensor::FromInt64({1}, {0});
  const Tensor serial = sum(data, last_axis, false);
  const Tensor serial_middle = sum(data, middle_axis, false);
  const Tensor serial_first = sum(data, first_axis, false);
  sum.Configure(
      {sum.TuningKey(core::runtime::DataType::FLOAT), {{"parallel.minimum_elements", int64_t{1}}}});
  core::runtime::ParallelRegionCollector collector(8);
  const core::runtime::ParallelRegionCollectorScope collector_scope(&collector);
  EXPECT_EQ(sum(data, last_axis, false).data, serial.data);
  ASSERT_EQ(collector.events().size(), 1u);
  EXPECT_EQ(collector.events()[0].admitted_threads, 2);
  EXPECT_EQ(sum(data, middle_axis, false).data, serial_middle.data);
  ASSERT_EQ(collector.events().size(), 2u);
  EXPECT_EQ(collector.events()[1].admitted_threads, 2);
  EXPECT_EQ(sum(data, first_axis, false).data, serial_first.data);
  ASSERT_EQ(collector.events().size(), 3u);
  EXPECT_EQ(collector.events()[2].admitted_threads, 1);

  const Tensor empty = Tensor::FromFloat({2, 0, 257}, {});
  EXPECT_EQ(sum(empty, last_axis, false).element_count(), 0);
  std::vector<int64_t> integers(values.size());
  for (size_t i = 0; i < integers.size(); ++i)
    integers[i] = static_cast<int64_t>(i % 17) - 8;
  const Tensor int_data = Tensor::FromInt64({2, 4, 257}, integers);
  sum.Configure({sum.TuningKey(core::runtime::DataType::INT64),
                 {{"parallel.minimum_elements", std::numeric_limits<int64_t>::max()}}});
  const Tensor int_serial = sum(int_data, last_axis, false);
  ASSERT_EQ(collector.events().size(), 4u);
  EXPECT_EQ(collector.events()[3].admitted_threads, 1);
  sum.Configure(
      {sum.TuningKey(core::runtime::DataType::INT64), {{"parallel.minimum_elements", int64_t{1}}}});
  EXPECT_EQ(sum(int_data, last_axis, false).data, int_serial.data);
  ASSERT_EQ(collector.events().size(), 5u);
  EXPECT_EQ(collector.events()[4].admitted_threads, 2);
  std::vector<double> doubles(values.begin(), values.end());
  const Tensor double_data = Tensor::FromDouble({2, 4, 257}, doubles);
  sum.Configure({sum.TuningKey(core::runtime::DataType::DOUBLE),
                 {{"parallel.minimum_elements", std::numeric_limits<int64_t>::max()}}});
  const Tensor double_serial = sum(double_data, middle_axis, false);
  ASSERT_EQ(collector.events().size(), 6u);
  EXPECT_EQ(collector.events()[5].admitted_threads, 1);
  sum.Configure({sum.TuningKey(core::runtime::DataType::DOUBLE),
                 {{"parallel.minimum_elements", int64_t{1}}}});
  EXPECT_EQ(sum(double_data, middle_axis, false).data, double_serial.data);
  ASSERT_EQ(collector.events().size(), 7u);
  EXPECT_EQ(collector.events()[6].admitted_threads, 2);
}

TEST(KernelClass, ReduceSumInt64DefaultAndPreallocatedAxes) {
  const ReduceSum reduce_sum{KernelContext{DefaultOpset(13)}};
  const Tensor data = Tensor::FromInt64({2, 2}, {9007199254740993LL, -2, 4, 5});
  const Tensor axes = Tensor::FromInt64({1}, {1});

  const Tensor total = reduce_sum(data, /*keepdims=*/false);
  EXPECT_EQ(total.data_type, static_cast<int32_t>(core::runtime::DataType::INT64));
  EXPECT_EQ(total.shape, (std::vector<int64_t>{}));
  EXPECT_EQ(total.AsInt64()[0], 9007199254741000LL);

  Tensor out = Tensor::FromInt64({2}, {0, 0});
  reduce_sum(data, axes, /*keepdims=*/false, /*noop_with_empty_axes=*/false, out);
  EXPECT_EQ(out.AsInt64()[0], 9007199254740991LL);
  EXPECT_EQ(out.AsInt64()[1], 9);

  const Tensor noop = reduce_sum(data, /*keepdims=*/true, /*noop_with_empty_axes=*/true);
  EXPECT_EQ(noop.data_type, data.data_type);
  EXPECT_EQ(noop.data, data.data);

  const Tensor overflow = Tensor::FromInt64({2}, {std::numeric_limits<int64_t>::max(), 1});
  EXPECT_EQ(reduce_sum(overflow, /*keepdims=*/false).AsInt64()[0],
            std::numeric_limits<int64_t>::min());

  Tensor wrong_type = Tensor::FromDouble({2}, {0, 0});
  EXPECT_THROW(reduce_sum(data, axes, false, false, wrong_type), std::invalid_argument);
}

TEST(KernelClass, ReduceSumDefaultAxesNoKeepdimsProducesScalar) {
  const KernelContext ctx{DefaultOpset(13)};
  ReduceSum reduce_sum{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor y = reduce_sum(data, /*keepdims=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{}));
  ASSERT_EQ(y.element_count(), 1);
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 10.0f);
}

TEST(KernelClass, ReduceSumNoopWithEmptyAxesIsIdentity) {
  const KernelContext ctx{DefaultOpset(13)};
  ReduceSum reduce_sum{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor y = reduce_sum(data, /*keepdims=*/true, /*noop_with_empty_axes=*/true);
  ASSERT_EQ(y.shape, data.shape);
  EXPECT_EQ(y.data, data.data);
}

TEST(KernelClass, ReduceSumExplicitAxisReducesAlongAxis) {
  const KernelContext ctx{DefaultOpset(13)};
  ReduceSum reduce_sum{ctx};
  Tensor data = Tensor::FromFloat({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor axes = Tensor::FromInt64({1}, {1});
  Tensor y = reduce_sum(data, axes, /*keepdims=*/false,
                        /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2}));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 6.0f);
  EXPECT_FLOAT_EQ(py[1], 15.0f);
}

TEST(KernelClass, ReduceSumNegativeAxisKeepdims) {
  const KernelContext ctx{DefaultOpset(13)};
  ReduceSum reduce_sum{ctx};
  Tensor data = Tensor::FromFloat(
      {3, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
  Tensor axes = Tensor::FromInt64({1}, {-2});
  Tensor y = reduce_sum(data, axes, /*keepdims=*/true,
                        /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3, 1, 2}));
  const float *py = y.AsFloat();
  // sum along axis 1 (middle dim of size 2):
  // batch 0: rows (1,2) + (3,4) = (4,6)
  // batch 1: rows (5,6) + (7,8) = (12,14)
  // batch 2: rows (9,10) + (11,12) = (20,22)
  EXPECT_FLOAT_EQ(py[0], 4.0f);
  EXPECT_FLOAT_EQ(py[1], 6.0f);
  EXPECT_FLOAT_EQ(py[2], 12.0f);
  EXPECT_FLOAT_EQ(py[3], 14.0f);
  EXPECT_FLOAT_EQ(py[4], 20.0f);
  EXPECT_FLOAT_EQ(py[5], 22.0f);
}

TEST(KernelClass, ReduceSumInPlaceWritesToPreallocatedOutput) {
  const KernelContext ctx{DefaultOpset(13)};
  ReduceSum reduce_sum{ctx};
  Tensor data = Tensor::FromFloat({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor axes = Tensor::FromInt64({1}, {0});
  Tensor out(static_cast<int32_t>(core::runtime::DataType::FLOAT), {1, 3},
             std::vector<uint8_t>(3 * sizeof(float), 0u));
  reduce_sum(data, axes, /*keepdims=*/true, /*noop_with_empty_axes=*/false, out);
  const float *po = out.AsFloat();
  EXPECT_FLOAT_EQ(po[0], 5.0f);
  EXPECT_FLOAT_EQ(po[1], 7.0f);
  EXPECT_FLOAT_EQ(po[2], 9.0f);
}

TEST(KernelClass, ReduceSumRejectsBadInputs) {
  const KernelContext ctx{DefaultOpset(13)};
  ReduceSum reduce_sum{ctx};
  Tensor data = Tensor::FromFloat({2}, {1.0f, 2.0f});

  // Unsupported data types are rejected.
  Tensor bad_data = Tensor::FromInt8({2}, {1, 2});
  EXPECT_THROW(reduce_sum(bad_data), std::invalid_argument);

  // Non-INT64 axes is rejected.
  Tensor bad_axes = Tensor::FromInt32({1}, {0});
  EXPECT_THROW(reduce_sum(data, bad_axes), std::invalid_argument);

  // Out-of-range axis is rejected.
  Tensor oob_axes = Tensor::FromInt64({1}, {5});
  EXPECT_THROW(reduce_sum(data, oob_axes), std::invalid_argument);

  // In-place overload with mismatched output shape is rejected.
  Tensor axes = Tensor::FromInt64({1}, {0});
  Tensor bad_shape(static_cast<int32_t>(core::runtime::DataType::FLOAT), {2},
                   std::vector<uint8_t>(2 * sizeof(float), 0u));
  EXPECT_THROW(reduce_sum(data, axes, /*keepdims=*/true,
                          /*noop_with_empty_axes=*/false, bad_shape),
               std::invalid_argument);
}

TEST(KernelClass, ReduceMaxExplicitAxisNoKeepdims) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceMax reduce_max{ctx};
  Tensor data = Tensor::FromFloat({2, 3}, {1.0f, 9.0f, 3.0f, 4.0f, 2.0f, 6.0f});
  Tensor axes = Tensor::FromInt64({1}, {1});
  Tensor y = reduce_max(data, axes, /*keepdims=*/false, /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2}));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 9.0f);
  EXPECT_FLOAT_EQ(py[1], 6.0f);
}

TEST(KernelClass, ReduceMinNegativeAxisKeepdims) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceMin reduce_min{ctx};
  Tensor data = Tensor::FromFloat({2, 2, 2}, {4.0f, 2.0f, 3.0f, 7.0f, 1.0f, 9.0f, 6.0f, 5.0f});
  Tensor axes = Tensor::FromInt64({1}, {-1});
  Tensor y = reduce_min(data, axes, /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 2, 1}));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 2.0f);
  EXPECT_FLOAT_EQ(py[1], 3.0f);
  EXPECT_FLOAT_EQ(py[2], 1.0f);
  EXPECT_FLOAT_EQ(py[3], 5.0f);
}

TEST(KernelClass, ReduceMaxAndMinNoopWithEmptyAxesIsIdentity) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceMax reduce_max{ctx};
  ReduceMin reduce_min{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {1.0f, 5.0f, 3.0f, 4.0f});
  Tensor empty_axes = Tensor::FromInt64({0}, {});
  Tensor y_max = reduce_max(data, empty_axes, /*keepdims=*/true, /*noop_with_empty_axes=*/true);
  Tensor y_min = reduce_min(data, empty_axes, /*keepdims=*/true, /*noop_with_empty_axes=*/true);
  EXPECT_EQ(y_max.shape, data.shape);
  EXPECT_EQ(y_min.shape, data.shape);
  EXPECT_EQ(y_max.data, data.data);
  EXPECT_EQ(y_min.data, data.data);
}

TEST(KernelClass, ReduceMinMaxRejectsBadInputs) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceMax reduce_max{ctx};
  Tensor data = Tensor::FromFloat({2}, {1.0f, 2.0f});
  Tensor bad_data = Tensor::FromStrings({2}, {"a", "b"});
  EXPECT_THROW(reduce_max(bad_data), std::invalid_argument);

  Tensor bad_axes = Tensor::FromInt32({1}, {0});
  EXPECT_THROW(reduce_max(data, bad_axes), std::invalid_argument);

  Tensor oob_axes = Tensor::FromInt64({1}, {5});
  EXPECT_THROW(reduce_max(data, oob_axes), std::invalid_argument);
}

TEST(KernelClass, ReduceMaxBoolInputsIsLogicalOr) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceMax reduce_max{ctx};
  // shape (4, 2): [[T,T],[T,F],[F,T],[F,F]]
  Tensor data = Tensor::FromBool({4, 2}, {1, 1, 1, 0, 0, 1, 0, 0});
  Tensor axes = Tensor::FromInt64({1}, {1});
  Tensor y = reduce_max(data, axes, /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{4, 1}));
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::BOOL));
  const uint8_t *py = y.AsBool();
  EXPECT_EQ(py[0], 1); // T OR T = T
  EXPECT_EQ(py[1], 1); // T OR F = T
  EXPECT_EQ(py[2], 1); // F OR T = T
  EXPECT_EQ(py[3], 0); // F OR F = F
}

TEST(KernelClass, ReduceMinBoolInputsIsLogicalAnd) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceMin reduce_min{ctx};
  Tensor data = Tensor::FromBool({4, 2}, {1, 1, 1, 0, 0, 1, 0, 0});
  Tensor axes = Tensor::FromInt64({1}, {1});
  Tensor y = reduce_min(data, axes, /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{4, 1}));
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::BOOL));
  const uint8_t *py = y.AsBool();
  EXPECT_EQ(py[0], 1); // T AND T = T
  EXPECT_EQ(py[1], 0); // T AND F = F
  EXPECT_EQ(py[2], 0); // F AND T = F
  EXPECT_EQ(py[3], 0); // F AND F = F
}

// ── ReduceL1 / ReduceL2 kernels ───────────────────────────────────────────

TEST(KernelClass, ReduceL1ExplicitAxisSumsAbsoluteValues) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceL1 reduce_l1{ctx};
  // Mix of positives and negatives so the result differs from ReduceSum.
  Tensor data = Tensor::FromFloat({2, 3}, {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f});
  Tensor axes = Tensor::FromInt64({1}, {1});
  Tensor y = reduce_l1(data, axes, /*keepdims=*/false, /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2}));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 6.0f);  // |1| + |-2| + |3|
  EXPECT_FLOAT_EQ(py[1], 15.0f); // |-4| + |5| + |-6|
}

TEST(KernelClass, ReduceL2ExplicitAxisIsSqrtOfSumOfSquares) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceL2 reduce_l2{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {3.0f, 4.0f, -6.0f, 8.0f});
  Tensor axes = Tensor::FromInt64({1}, {1});
  Tensor y = reduce_l2(data, axes, /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 1}));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 5.0f);  // sqrt(9 + 16)
  EXPECT_FLOAT_EQ(py[1], 10.0f); // sqrt(36 + 64)
}

TEST(KernelClass, ReduceL1DefaultAxesReducesAll) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceL1 reduce_l1{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {1.0f, -2.0f, 3.0f, -4.0f});
  Tensor y = reduce_l1(data); // keepdims=true, noop_with_empty_axes=false
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 1}));
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 10.0f);
}

TEST(KernelClass, ReduceL1LowPrecisionPreservesSmallSummands) {
  const KernelContext ctx{DefaultOpset(18)};
  const ReduceL1 kernel{ctx};
  const Tensor axes = Tensor::FromInt64({1}, {-1});
  using core::runtime::DataType;
  using core::runtime::MakeBfloat16Tensor;
  using core::runtime::MakeFloat16Tensor;
  for (const DataType dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    const bool half = dtype == DataType::FLOAT16;
    auto make_tensor = [half](const Shape &shape, const std::vector<float> &values) {
      return half ? MakeFloat16Tensor(shape, values) : MakeBfloat16Tensor(shape, values);
    };
    // Each unit term is individually lost if added to the large term in the input dtype.
    const float large = half ? 2048.0f : 256.0f;
    const Tensor input = make_tensor({3}, {-large, 1.0f, -1.0f});
    const Tensor expected = make_tensor({}, {half ? 2050.0f : 258.0f});
    for (const Tensor &result : {kernel(input, axes, false), kernel(input, false)}) {
      EXPECT_EQ(result.data_type, dtype);
      EXPECT_EQ(result.shape, expected.shape);
      EXPECT_EQ(result.data, expected.data);
    }
  }
}

TEST(KernelClass, ReduceL2NoopWithEmptyAxesAppliesElementwiseAbs) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceL2 reduce_l2{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {1.0f, -2.0f, 3.0f, -4.0f});
  Tensor empty_axes = Tensor::FromInt64({0}, {});
  Tensor y = reduce_l2(data, empty_axes, /*keepdims=*/true, /*noop_with_empty_axes=*/true);
  EXPECT_EQ(y.shape, data.shape);
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 1.0f);
  EXPECT_FLOAT_EQ(py[1], 2.0f);
  EXPECT_FLOAT_EQ(py[2], 3.0f);
  EXPECT_FLOAT_EQ(py[3], 4.0f);
}

TEST(KernelClass, ReduceL1L2RejectsBadInputs) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceL1 reduce_l1{ctx};
  Tensor bad_data = Tensor::FromInt8({2}, {1, 2});
  EXPECT_THROW(reduce_l1(bad_data), std::invalid_argument);

  Tensor data = Tensor::FromFloat({2}, {1.0f, 2.0f});
  Tensor bad_axes = Tensor::FromInt32({1}, {0});
  EXPECT_THROW(reduce_l1(data, bad_axes), std::invalid_argument);

  Tensor oob_axes = Tensor::FromInt64({1}, {5});
  EXPECT_THROW(reduce_l1(data, oob_axes), std::invalid_argument);
}

// ── ReduceSumSquare kernel ────────────────────────────────────────────────

TEST(KernelClass, ReduceSumSquareExplicitAxisIsSumOfSquares) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceSumSquare reduce_sum_square{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {3.0f, 4.0f, -6.0f, 8.0f});
  Tensor axes = Tensor::FromInt64({1}, {1});
  Tensor y = reduce_sum_square(data, axes, /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 1}));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 25.0f);  // 9 + 16
  EXPECT_FLOAT_EQ(py[1], 100.0f); // 36 + 64
}

TEST(KernelClass, ReduceSumSquareDefaultAxesReducesAll) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceSumSquare reduce_sum_square{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {1.0f, -2.0f, 3.0f, -4.0f});
  Tensor y = reduce_sum_square(data); // keepdims=true, noop_with_empty_axes=false
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 1}));
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 30.0f); // 1 + 4 + 9 + 16
}

TEST(KernelClass, ReduceSumSquareNoopWithEmptyAxesAppliesElementwiseSquare) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceSumSquare reduce_sum_square{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {1.0f, -2.0f, 3.0f, -4.0f});
  Tensor empty_axes = Tensor::FromInt64({0}, {});
  Tensor y = reduce_sum_square(data, empty_axes, /*keepdims=*/true,
                               /*noop_with_empty_axes=*/true);
  EXPECT_EQ(y.shape, data.shape);
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 1.0f);
  EXPECT_FLOAT_EQ(py[1], 4.0f);
  EXPECT_FLOAT_EQ(py[2], 9.0f);
  EXPECT_FLOAT_EQ(py[3], 16.0f);
}

TEST(KernelClass, ReduceSumSquareNegativeAxisAndNoKeepdims) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceSumSquare reduce_sum_square{ctx};
  Tensor data = Tensor::FromFloat({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor axes = Tensor::FromInt64({1}, {-1});
  Tensor y = reduce_sum_square(data, axes, /*keepdims=*/false,
                               /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2}));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 14.0f); // 1 + 4 + 9
  EXPECT_FLOAT_EQ(py[1], 77.0f); // 16 + 25 + 36
}

// ── ArgMax / ArgMin kernels ────────────────────────────────────────────────

using onnx_kernels::kernel::ArgMax;
using onnx_kernels::kernel::ArgMin;

TEST(KernelClass, ArgMaxAlongAxisKeepdims) {
  const KernelContext ctx{DefaultOpset(13)};
  ArgMax argmax{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {2.0f, 2.0f, 3.0f, 10.0f});
  Tensor y = argmax(data, /*axis=*/1, /*keepdims=*/true,
                    /*select_last_index=*/false);
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::INT64));
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 1}));
  const int64_t *py = y.AsInt64();
  EXPECT_EQ(py[0], 0);
  EXPECT_EQ(py[1], 1);
}

TEST(KernelClass, ArgMaxDefaultAxisNoKeepdims) {
  const KernelContext ctx{DefaultOpset(13)};
  ArgMax argmax{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {2.0f, 2.0f, 3.0f, 10.0f});
  Tensor y = argmax(data, /*axis=*/0, /*keepdims=*/false,
                    /*select_last_index=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2}));
  const int64_t *py = y.AsInt64();
  EXPECT_EQ(py[0], 1);
  EXPECT_EQ(py[1], 1);
}

TEST(KernelClass, ArgMaxNegativeAxisSelectLastIndex) {
  const KernelContext ctx{DefaultOpset(13)};
  ArgMax argmax{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {2.0f, 2.0f, 3.0f, 10.0f});
  Tensor y = argmax(data, /*axis=*/-1, /*keepdims=*/true,
                    /*select_last_index=*/true);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 1}));
  const int64_t *py = y.AsInt64();
  // Row 0 ties at 2 -> last index 1; row 1 unique max at col 1.
  EXPECT_EQ(py[0], 1);
  EXPECT_EQ(py[1], 1);
}

TEST(KernelClass, ArgMinAlongAxisSelectLastIndex) {
  const KernelContext ctx{DefaultOpset(13)};
  ArgMin argmin{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {2.0f, 2.0f, 3.0f, 10.0f});
  Tensor y = argmin(data, /*axis=*/1, /*keepdims=*/false,
                    /*select_last_index=*/true);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2}));
  const int64_t *py = y.AsInt64();
  // Row 0 ties at 2 -> last index 1; row 1 unique min at col 0.
  EXPECT_EQ(py[0], 1);
  EXPECT_EQ(py[1], 0);
}

TEST(KernelClass, ArgReduceInPlaceWritesToPreallocatedOutput) {
  const KernelContext ctx{DefaultOpset(13)};
  ArgMax argmax{ctx};
  Tensor data = Tensor::FromFloat({2, 3}, {1.0f, 5.0f, 2.0f, 4.0f, 0.0f, 9.0f});
  Tensor out(static_cast<int32_t>(core::runtime::DataType::INT64), {2, 1},
             std::vector<uint8_t>(2 * sizeof(int64_t), 0u));
  argmax(data, /*axis=*/1, /*keepdims=*/true, /*select_last_index=*/false, out);
  const int64_t *po = out.AsInt64();
  EXPECT_EQ(po[0], 1);
  EXPECT_EQ(po[1], 2);
}

TEST(KernelClass, ArgMaxSupportsDoubleAndLargeInt64) {
  const KernelContext ctx{DefaultOpset(13)};
  ArgMax argmax{ctx};
  Tensor d = Tensor::FromDouble({3}, {1.0, 1.0 + 1e-12, 1.0});
  EXPECT_EQ(argmax(d, 0, false, false).AsInt64()[0], 1);

  const int64_t big = (int64_t{1} << 53) + 1;
  Tensor i(static_cast<int32_t>(core::runtime::DataType::INT64), {3},
           std::vector<uint8_t>(3 * sizeof(int64_t)));
  int64_t *pi = reinterpret_cast<int64_t *>(i.mutable_bytes());
  pi[0] = big - 1;
  pi[1] = big;
  pi[2] = big - 1;
  EXPECT_EQ(argmax(i, 0, false, false).AsInt64()[0], 1);
  ArgMin argmin{ctx};
  EXPECT_EQ(argmin(i, 0, false, true).AsInt64()[0], 2);
}

TEST(KernelClass, ArgReduceRejectsBadInputs) {
  const KernelContext ctx{DefaultOpset(13)};
  ArgMax argmax{ctx};
  Tensor data = Tensor::FromFloat({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

  // Wrong data dtype.
  Tensor bad_data(static_cast<int32_t>(core::runtime::DataType::BOOL), {2, 3},
                  std::vector<uint8_t>(6));
  EXPECT_THROW(argmax(bad_data, /*axis=*/0), std::invalid_argument);

  // Out-of-range axis.
  EXPECT_THROW(argmax(data, /*axis=*/5), std::invalid_argument);

  // Scalar input.
  Tensor scalar(static_cast<int32_t>(core::runtime::DataType::FLOAT), {},
                std::vector<uint8_t>(sizeof(float), 0u));
  EXPECT_THROW(argmax(scalar, /*axis=*/0), std::invalid_argument);

  // Mismatched preallocated output shape.
  Tensor bad_out(static_cast<int32_t>(core::runtime::DataType::INT64), {2, 3},
                 std::vector<uint8_t>(6 * sizeof(int64_t), 0u));
  EXPECT_THROW(argmax(data, /*axis=*/0, /*keepdims=*/true, /*select_last_index=*/false, bad_out),
               std::invalid_argument);

  // Wrong output dtype.
  Tensor wrong_dtype_out(static_cast<int32_t>(core::runtime::DataType::FLOAT), {1, 3},
                         std::vector<uint8_t>(3 * sizeof(float), 0u));
  EXPECT_THROW(
      argmax(data, /*axis=*/0, /*keepdims=*/true, /*select_last_index=*/false, wrong_dtype_out),
      std::invalid_argument);
}

// ── ReduceProd ────────────────────────────────────────────────────────────

TEST(KernelClass, ReduceProdDefaultAxesReducesAll) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceProd reduce_prod{ctx};
  Tensor data = Tensor::FromFloat({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor y = reduce_prod(data); // keepdims=true, noop_with_empty_axes=false
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 1}));
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 720.0f);
}

TEST(KernelClass, ReduceProdLowPrecisionRoundsOnlyTheOutput) {
  const KernelContext ctx{DefaultOpset(18)};
  const ReduceProd kernel{ctx};
  const Tensor axes = Tensor::FromInt64({1}, {-1});
  using core::runtime::DataType;
  using core::runtime::MakeBfloat16Tensor;
  using core::runtime::MakeFloat16Tensor;
  for (const DataType dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    const bool half = dtype == DataType::FLOAT16;
    auto make_tensor = [half](const Shape &shape, const std::vector<float> &values) {
      return half ? MakeFloat16Tensor(shape, values) : MakeBfloat16Tensor(shape, values);
    };
    const Tensor input = make_tensor({3}, {0.6f, 0.7f, 1.3f});
    // Rounding the first product would yield 0.5458984375 or 0.54296875 instead.
    const Tensor expected = make_tensor({}, {half ? 0.54638671875f : 0.546875f});
    for (const Tensor &result : {kernel(input, axes, false), kernel(input, false)}) {
      EXPECT_EQ(result.data_type, dtype);
      EXPECT_EQ(result.shape, expected.shape);
      EXPECT_EQ(result.data, expected.data);
    }
  }
}

TEST(KernelClass, ReduceProdExplicitAxisReducesAlongAxis) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceProd reduce_prod{ctx};
  Tensor data = Tensor::FromFloat({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor axes = Tensor::FromInt64({1}, {1});
  Tensor y = reduce_prod(data, axes, /*keepdims=*/false,
                         /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2}));
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 6.0f);   // 1*2*3
  EXPECT_FLOAT_EQ(y.AsFloat()[1], 120.0f); // 4*5*6
}

TEST(KernelClass, ReduceProdNegativeAxisKeepdims) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceProd reduce_prod{ctx};
  Tensor data = Tensor::FromFloat(
      {3, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
  Tensor axes = Tensor::FromInt64({1}, {-2});
  Tensor y = reduce_prod(data, axes, /*keepdims=*/true,
                         /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3, 1, 2}));
  const float *py = y.AsFloat();
  // prod along axis 1 (middle dim of size 2):
  // batch 0: rows (1,2) * (3,4) = (3, 8)
  // batch 1: rows (5,6) * (7,8) = (35, 48)
  // batch 2: rows (9,10) * (11,12) = (99, 120)
  EXPECT_FLOAT_EQ(py[0], 3.0f);
  EXPECT_FLOAT_EQ(py[1], 8.0f);
  EXPECT_FLOAT_EQ(py[2], 35.0f);
  EXPECT_FLOAT_EQ(py[3], 48.0f);
  EXPECT_FLOAT_EQ(py[4], 99.0f);
  EXPECT_FLOAT_EQ(py[5], 120.0f);
}

TEST(KernelClass, ReduceProdNoopWithEmptyAxesIsIdentity) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceProd reduce_prod{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor y = reduce_prod(data, /*keepdims=*/true, /*noop_with_empty_axes=*/true);
  ASSERT_EQ(y.shape, data.shape);
  EXPECT_EQ(y.data, data.data);
}

TEST(KernelClass, ReduceProdEmptySetIdentityIsOne) {
  // Reducing over an axis of size 0 must yield the identity (1).
  const KernelContext ctx{DefaultOpset(18)};
  ReduceProd reduce_prod{ctx};
  Tensor data(static_cast<int32_t>(core::runtime::DataType::FLOAT), {2, 0, 4}, {});
  Tensor axes = Tensor::FromInt64({1}, {1});
  Tensor y = reduce_prod(data, axes, /*keepdims=*/true, /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 1, 4}));
  const float *py = y.AsFloat();
  for (int i = 0; i < 8; ++i) {
    EXPECT_FLOAT_EQ(py[i], 1.0f) << "at index " << i;
  }
}

TEST(KernelClass, ReduceProdSupportsInt64Data) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceProd reduce_prod{ctx};
  Tensor data = Tensor::FromInt64({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor axes = Tensor::FromInt64({1}, {1});
  Tensor y = reduce_prod(data, axes, /*keepdims=*/false,
                         /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::INT64));
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2}));
  EXPECT_EQ(y.AsInt64()[0], 6);
  EXPECT_EQ(y.AsInt64()[1], 120);

  Tensor empty(static_cast<int32_t>(core::runtime::DataType::INT64), {0}, {});
  Tensor identity = reduce_prod(empty);
  ASSERT_EQ(identity.shape, (std::vector<int64_t>{1}));
  EXPECT_EQ(identity.AsInt64()[0], 1);
}

TEST(KernelClass, ReduceProdRejectsUnsupportedData) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceProd reduce_prod{ctx};
  Tensor data = Tensor::FromInt8({2}, {0, 0});
  EXPECT_THROW(reduce_prod(data), std::invalid_argument);
}

TEST(KernelClass, ReduceProdSupportsAllSpecifiedNumericTypes) {
  const KernelContext ctx{DefaultOpset(18)};
  const ReduceProd reduce_prod{ctx};
  const Tensor axes = Tensor::FromInt64({1}, {1});
  const Tensor d = reduce_prod(Tensor::FromDouble({2, 2}, {1.5, 2.0, 3.0, 4.0}), axes, false);
  EXPECT_EQ(d.AsDouble()[0], 3.0);
  EXPECT_EQ(d.AsDouble()[1], 12.0);
  const Tensor i32 = reduce_prod(Tensor::FromInt32({2, 2}, {-2, 3, 4, 5}), axes, false);
  EXPECT_EQ(i32.As<int32_t>()[0], -6);
  EXPECT_EQ(i32.As<int32_t>()[1], 20);
  const Tensor u32 = reduce_prod(Tensor::FromUint32({2, 2}, {4000000000u, 1, 2, 3}), axes, false);
  EXPECT_EQ(u32.As<uint32_t>()[0], 4000000000u);
  EXPECT_EQ(u32.As<uint32_t>()[1], 6u);
  const uint64_t big = uint64_t{1} << 63;
  const Tensor u64 = reduce_prod(Tensor::FromUint64({1, 2}, {big, 1}), axes, false);
  EXPECT_EQ(u64.As<uint64_t>()[0], big);
}

TEST(KernelClass, ReduceSumAndMeanSupportAllSpecifiedNumericTypes) {
  const KernelContext ctx{DefaultOpset(18)};
  const ReduceSum sum{ctx};
  const ReduceMean mean{ctx};
  const Tensor axes = Tensor::FromInt64({1}, {1});
  const Tensor s32 = sum(Tensor::FromInt32({2, 2}, {2147483647, 1, -5, 2}), axes, false);
  EXPECT_EQ(s32.data_type, static_cast<int32_t>(core::runtime::DataType::INT32));
  EXPECT_EQ(s32.As<int32_t>()[1], -3);
  const uint64_t big = uint64_t{1} << 63;
  const Tensor s64 = sum(Tensor::FromUint64({1, 2}, {big, 5}), axes, false);
  EXPECT_EQ(s64.As<uint64_t>()[0], big + 5);
  const Tensor m32 = mean(Tensor::FromInt32({2, 2}, {2147483647, 2147483647, -5, 2}), axes, false);
  EXPECT_EQ(m32.As<int32_t>()[0], 2147483647);
  EXPECT_EQ(m32.As<int32_t>()[1], -1);
  const Tensor m64 = mean(Tensor::FromInt64({1, 2}, {-7, 2}), axes, false);
  EXPECT_EQ(m64.As<int64_t>()[0], -2);
  const Tensor mu32 = mean(Tensor::FromUint32({1, 2}, {4000000000u, 4000000002u}), axes, false);
  EXPECT_EQ(mu32.As<uint32_t>()[0], 4000000001u);
  const Tensor mu64 = mean(Tensor::FromUint64({1, 2}, {big / 2, big / 2 + 2}), axes, false);
  EXPECT_EQ(mu64.As<uint64_t>()[0], big / 2 + 1);
}

TEST(KernelClass, ReduceL1L2SupportAllSpecifiedNumericTypes) {
  const KernelContext ctx{DefaultOpset(18)};
  const ReduceL1 l1{ctx};
  const ReduceL2 l2{ctx};
  const ReduceSumSquare sumsq{ctx};
  const Tensor axes = Tensor::FromInt64({1}, {1});
  const Tensor d1 = l1(Tensor::FromDouble({1, 2}, {-1e-20, 1.0}), axes, false);
  EXPECT_EQ(d1.AsDouble()[0], 1.0 + 1e-20);
  EXPECT_EQ(l2(Tensor::FromDouble({1, 2}, {3.0, 4.0}), axes, false).AsDouble()[0], 5.0);
  EXPECT_EQ(l1(Tensor::FromInt32({1, 2}, {-3, 4}), axes, false).As<int32_t>()[0], 7);
  EXPECT_EQ(l2(Tensor::FromInt32({1, 2}, {-3, 4}), axes, false).As<int32_t>()[0], 5);
  EXPECT_EQ(l1(Tensor::FromInt64({1, 2}, {-3, 4}), axes, false).As<int64_t>()[0], 7);
  EXPECT_EQ(l2(Tensor::FromInt64({1, 2}, {-3, 4}), axes, false).As<int64_t>()[0], 5);
  EXPECT_EQ(l1(Tensor::FromUint32({1, 2}, {3, 4}), axes, false).As<uint32_t>()[0], 7u);
  EXPECT_EQ(l2(Tensor::FromUint32({1, 2}, {3, 4}), axes, false).As<uint32_t>()[0], 5u);
  EXPECT_EQ(l1(Tensor::FromUint64({1, 2}, {3, 4}), axes, false).As<uint64_t>()[0], 7u);
  EXPECT_EQ(l2(Tensor::FromUint64({1, 2}, {3, 4}), axes, false).As<uint64_t>()[0], 5u);
  EXPECT_EQ(sumsq(Tensor::FromInt32({1, 2}, {-3, 4}), axes, false).As<int32_t>()[0], 25);
  const Tensor noop = l2(Tensor::FromInt32({2}, {-3, 4}), /*keepdims=*/true,
                         /*noop_with_empty_axes=*/true);
  EXPECT_EQ(noop.As<int32_t>()[0], 3);
  EXPECT_EQ(noop.As<int32_t>()[1], 4);
}

TEST(KernelClass, ReduceL2HalfPrecisionAccumulatesInFloat) {
  const KernelContext ctx{DefaultOpset(18)};
  const ReduceL2 l2{ctx};
  const ReduceSumSquare sumsq{ctx};
  const std::vector<float> values(100, 100.0f);
  for (const auto dtype : {core::runtime::DataType::FLOAT16, core::runtime::DataType::BFLOAT16}) {
    const Tensor x = dtype == core::runtime::DataType::FLOAT16
                         ? core::runtime::MakeFloat16Tensor({100}, values)
                         : core::runtime::MakeBfloat16Tensor({100}, values);
    const Tensor y = l2(x, /*keepdims=*/false);
    const float got =
        dtype == core::runtime::DataType::FLOAT16
            ? core::runtime::Float16BitsToFloat(*reinterpret_cast<const uint16_t *>(y.bytes()))
            : core::runtime::Bfloat16BitsToFloat(*reinterpret_cast<const uint16_t *>(y.bytes()));
    EXPECT_NEAR(got, 1000.0f, 8.0f);
  }
  const Tensor small = core::runtime::MakeFloat16Tensor({2}, {3.0f, 4.0f});
  const Tensor ss = sumsq(small, /*keepdims=*/false);
  EXPECT_EQ(core::runtime::Float16BitsToFloat(*reinterpret_cast<const uint16_t *>(ss.bytes())),
            25.0f);
}

// ── ReduceMean ────────────────────────────────────────────────────────────

TEST(KernelClass, ReduceMeanParallelLeadingSlicesMatchSerial) {
  core::runtime::CpuExecutionPolicy policy;
  policy.num_threads = 2;
  policy.affinity_policy = core::runtime::CpuAffinityPolicy::kNone;
  const auto executor = core::runtime::GlobalCpuExecutorRegistry().Acquire(policy);
  const core::runtime::CpuExecutorScope executor_scope(executor.get());
  onnx_kernels::RegisterKernelFunctions();
  ReduceMean mean{KernelContext{DefaultOpset(18)}};
  for (int32_t dtype : {core::runtime::DataType::FLOAT, core::runtime::DataType::DOUBLE,
                        core::runtime::DataType::FLOAT16, core::runtime::DataType::BFLOAT16}) {
    ASSERT_NE(core::runtime::GetKernelTuningRegistry().FindSchema(mean.TuningKey(dtype)), nullptr);
  }

  std::vector<float> values(2 * 4 * 257);
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 7;
  const Tensor data = Tensor::FromFloat({2, 4, 257}, values);
  const Tensor last_axis = Tensor::FromInt64({1}, {-1});
  const Tensor middle_axis = Tensor::FromInt64({1}, {1});
  const Tensor first_axis = Tensor::FromInt64({1}, {0});
  const Tensor serial = mean(data, last_axis, false);
  const Tensor serial_middle = mean(data, middle_axis, true);
  const Tensor serial_first = mean(data, first_axis, false);
  mean.Configure({mean.TuningKey(core::runtime::DataType::FLOAT),
                  {{"parallel.minimum_elements", int64_t{1}}}});
  core::runtime::ParallelRegionCollector collector(32);
  const core::runtime::ParallelRegionCollectorScope collector_scope(&collector);
  EXPECT_EQ(mean(data, last_axis, false).data, serial.data);
  ASSERT_EQ(collector.events().size(), 1u);
  EXPECT_EQ(collector.events()[0].admitted_threads, 2);
  EXPECT_EQ(mean(data, middle_axis, true).data, serial_middle.data);
  ASSERT_EQ(collector.events().size(), 2u);
  EXPECT_EQ(collector.events()[1].admitted_threads, 2);
  EXPECT_EQ(mean(data, first_axis, false).data, serial_first.data);
  ASSERT_EQ(collector.events().size(), 3u);
  EXPECT_EQ(collector.events()[2].admitted_threads, 1);

  std::vector<double> doubles(values.begin(), values.end());
  const Tensor double_data = Tensor::FromDouble({2, 4, 257}, doubles);
  mean.Configure({mean.TuningKey(core::runtime::DataType::DOUBLE),
                  {{"parallel.minimum_elements", std::numeric_limits<int64_t>::max()}}});
  const Tensor double_serial = mean(double_data, last_axis, false);
  mean.Configure({mean.TuningKey(core::runtime::DataType::DOUBLE),
                  {{"parallel.minimum_elements", int64_t{1}}}});
  EXPECT_EQ(mean(double_data, last_axis, false).data, double_serial.data);
  for (int32_t dtype : {core::runtime::DataType::FLOAT16, core::runtime::DataType::BFLOAT16}) {
    const Tensor half_data = core::runtime::DemoteFromFloat32(data, dtype);
    mean.Configure({mean.TuningKey(dtype),
                    {{"parallel.minimum_elements", std::numeric_limits<int64_t>::max()}}});
    const Tensor half_serial = mean(half_data, last_axis, false);
    mean.Configure({mean.TuningKey(dtype), {{"parallel.minimum_elements", int64_t{1}}}});
    EXPECT_EQ(mean(half_data, last_axis, false).data, half_serial.data);
    const auto parallel_event =
        std::find_if(collector.events().rbegin(), collector.events().rend(),
                     [](const auto &event) { return event.label == "ReduceMean"; });
    ASSERT_NE(parallel_event, collector.events().rend());
    EXPECT_EQ(parallel_event->admitted_threads, 2);
  }
  const Tensor empty = Tensor::FromFloat({2, 0, 257}, {});
  EXPECT_EQ(mean(empty, last_axis, false).element_count(), 0);
  const Tensor empty_reduced = Tensor::FromFloat({2, 257, 0}, {});
  EXPECT_TRUE(std::isnan(mean(empty_reduced, last_axis, false).AsFloat()[0]));
}

TEST(KernelClass, ReduceMeanSessionTunesForIntermediateDataType) {
  onnx_kernels::RegisterKernelFunctions();
  const KernelContext ctx{DefaultOpset(18)};
  ReduceMean mean{ctx};
  const auto key = mean.TuningKey(static_cast<int32_t>(core::runtime::DataType::FLOAT));
  const core::runtime::KernelTuningParameters profile{key,
                                                      {{"parallel.minimum_elements", int64_t{1}}}};
  core::runtime::GetKernelTuningRegistry().PublishProfiles(
      std::span<const core::runtime::KernelTuningParameters>(&profile, 1));

  GraphProto graph;
  graph.add_input()->set_name("source");
  graph.add_output()->set_name("output");
  ValueInfoProto *data_info = graph.add_value_info();
  data_info->set_name("data");
  data_info->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  TensorProto *axes = graph.add_initializer();
  axes->set_name("axes");
  axes->set_data_type(TensorProto::INT64);
  axes->add_dims(1);
  axes->add_int64_data(-1);
  NodeProto *identity = graph.add_node();
  identity->set_op_type("Identity");
  identity->add_input("source");
  identity->add_output("data");
  NodeProto *reduce = graph.add_node();
  reduce->set_op_type("ReduceMean");
  reduce->add_input("data");
  reduce->add_input("axes");
  reduce->add_output("output");
  AttributeProto *keepdims = reduce->add_attribute();
  keepdims->set_name("keepdims");
  keepdims->set_type(AttributeProto::INT);
  keepdims->set_i(0);

  constexpr int64_t count = 2 * 4 * 257;
  RuntimeContext rt(ctx);
  rt.Set("source", Tensor::FromFloat({2, 4, 257}, std::vector<float>(count, 1.0f)));
  rt.Set("axes", Tensor::FromInt64({1}, {-1}));
  auto collector = std::make_shared<core::runtime::ParallelRegionCollector>(4);
  core::runtime::RuntimeSession session(rt.GetExecutionPlan(graph),
                                        core::runtime::RuntimeSessionOptions{
                                            .parameters = core::runtime::RuntimeParameters(2),
                                            .parallel_region_collector = collector,
                                        });
  session.SetDeclaredShapes(graph);
  session.Run(rt);

  core::runtime::GetKernelTuningRegistry().PublishProfiles(
      {}, std::span<const core::runtime::KernelTuningKey>(&key, 1));
  EXPECT_EQ(session.tuning_resolution_statistics().resolved_profiles, 1u);
  ASSERT_EQ(collector->events().size(), 1u);
  EXPECT_EQ(collector->events()[0].label, "ReduceMean");
  EXPECT_GT(collector->events()[0].admitted_threads, 1);
  EXPECT_FLOAT_EQ(rt.Get("output").AsFloat()[0], 1.0f);
}

TEST(KernelClass, ReduceMeanRepairsOnlyOverflowedFiniteSlices) {
  const auto check = [](auto magnitude) {
    using T = decltype(magnitude);
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T tiny = static_cast<T>(1e-10);
    const std::vector<T> values = {
        magnitude,  magnitude,  magnitude,  magnitude, -magnitude, -magnitude,
        -magnitude, -magnitude, magnitude,  magnitude, -magnitude, -magnitude,
        magnitude,  tiny,       -magnitude, tiny,      magnitude,  -magnitude,
        tiny,       tiny,       inf,        1,         2,          3,
        inf,        -inf,       2,          3,         nan,        1,
        2,          3,          -T{0},      -T{0},     -T{0},      -T{0}};
    for (int64_t opset : {17, 18}) {
      const ReduceMean mean{KernelContext{DefaultOpset(opset)}};
      for (bool keepdims : {false, true}) {
        for (bool transposed : {false, true}) {
          SCOPED_TRACE(opset);
          SCOPED_TRACE(keepdims);
          SCOPED_TRACE(transposed);
          std::vector<T> input = values;
          if (transposed) {
            for (size_t row = 0; row < 9; ++row) {
              for (size_t column = 0; column < 4; ++column) {
                input[column * 9 + row] = values[row * 4 + column];
              }
            }
          }
          const Tensor data = Tensor::From<T>(transposed ? Shape{4, 9} : Shape{9, 4}, input);
          const Tensor axes = Tensor::FromInt64({1}, {transposed ? 0 : -1});
          const Tensor result = mean(data, axes, keepdims);
          ASSERT_EQ(result.shape, keepdims ? (transposed ? Shape{1, 9} : Shape{9, 1}) : Shape{9});
          EXPECT_EQ(result.data_type, data.data_type);
          const T *actual = result.As<T>();
          EXPECT_EQ(actual[0], magnitude);
          EXPECT_EQ(actual[1], -magnitude);
          EXPECT_EQ(actual[2], T{0});
          // Preserve the existing finite result, including accumulation order.
          EXPECT_EQ(actual[3], tiny / T{4});
          EXPECT_EQ(actual[4], tiny / T{2});
          EXPECT_EQ(actual[5], inf);
          EXPECT_TRUE(std::isnan(actual[6]));
          EXPECT_TRUE(std::isnan(actual[7]));
          EXPECT_EQ(actual[8], T{0});
          EXPECT_FALSE(std::signbit(actual[8]));
        }
      }
    }
  };
  check(3e38f);
  check(1e308);
}

TEST(KernelClass, ReduceMeanOverflowCancellationRetainsSmallTerms) {
  const auto check = [](auto magnitude) {
    using T = decltype(magnitude);
    const T tiny = static_cast<T>(1e-10);
    const ReduceMean mean{KernelContext{DefaultOpset(18)}};
    const Tensor data =
        Tensor::From<T>({6}, {magnitude, magnitude, tiny, -magnitude, -magnitude, tiny});
    const Tensor result = mean(data, /*keepdims=*/false);
    ASSERT_TRUE(result.shape.empty());
    EXPECT_EQ(result.As<T>()[0], tiny / T{3});
  };
  check(3e38f);
  check(1e308);
}

TEST(KernelClass, ReduceMeanFiniteRangeAxesAndEmptyInputs) {
  const auto check = [](auto magnitude) {
    using T = decltype(magnitude);
    const ReduceMean mean{KernelContext{DefaultOpset(18)}};
    for (bool keepdims : {false, true}) {
      for (const std::vector<int64_t> &axes_values :
           {std::vector<int64_t>{0, -1}, std::vector<int64_t>{}}) {
        const Tensor data = Tensor::From<T>({2, 3, 2}, std::vector<T>(12, magnitude));
        const Tensor axes =
            Tensor::FromInt64({static_cast<int64_t>(axes_values.size())}, axes_values);
        const Tensor result = mean(data, axes, keepdims);
        const Shape expected_shape = axes_values.empty() ? (keepdims ? Shape{1, 1, 1} : Shape{})
                                                         : (keepdims ? Shape{1, 3, 1} : Shape{3});
        ASSERT_EQ(result.shape, expected_shape);
        for (int64_t i = 0; i < result.element_count(); ++i) {
          EXPECT_EQ(result.As<T>()[i], magnitude);
        }
        const Tensor all = mean(data, keepdims);
        EXPECT_EQ(all.As<T>()[0], magnitude);
        const Tensor noop = mean(data, axes, keepdims, /*noop_with_empty_axes=*/true);
        if (axes_values.empty()) {
          EXPECT_EQ(noop.shape, data.shape);
          EXPECT_EQ(noop.data, data.data);
        }
      }
    }
    const Tensor empty = Tensor::From<T>({0, 3}, {});
    const Tensor axes = Tensor::FromInt64({1}, {0});
    const Tensor result = mean(empty, axes, /*keepdims=*/false);
    ASSERT_EQ(result.shape, (Shape{3}));
    for (int64_t i = 0; i < 3; ++i) {
      EXPECT_TRUE(std::isnan(result.As<T>()[i]));
    }
    const Tensor scalar = Tensor::From<T>({}, {magnitude});
    EXPECT_EQ(mean(scalar).As<T>()[0], magnitude);
  };
  check(std::numeric_limits<float>::max());
  check(std::numeric_limits<double>::max());
}

TEST(KernelClass, ReduceMeanDefaultAxesReducesAll) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceMean reduce_mean{ctx};
  Tensor data = Tensor::FromFloat({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor y = reduce_mean(data); // keepdims=true, noop_with_empty_axes=false
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 1}));
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 3.5f);
}

TEST(KernelClass, ReduceMeanExplicitAxisReducesAlongAxis) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceMean reduce_mean{ctx};
  Tensor data = Tensor::FromFloat({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor axes = Tensor::FromInt64({1}, {1});
  Tensor y = reduce_mean(data, axes, /*keepdims=*/false,
                         /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2}));
  EXPECT_FLOAT_EQ(y.AsFloat()[0], 2.0f); // (1+2+3)/3
  EXPECT_FLOAT_EQ(y.AsFloat()[1], 5.0f); // (4+5+6)/3
}

TEST(KernelClass, ReduceMeanNegativeAxisKeepdims) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceMean reduce_mean{ctx};
  Tensor data = Tensor::FromFloat(
      {3, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
  Tensor axes = Tensor::FromInt64({1}, {-2});
  Tensor y = reduce_mean(data, axes, /*keepdims=*/true,
                         /*noop_with_empty_axes=*/false);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3, 1, 2}));
  const float *py = y.AsFloat();
  // mean along axis 1 (middle dim of size 2):
  // batch 0: rows (1,2) and (3,4) -> ((1+3)/2, (2+4)/2) = (2, 3)
  // batch 1: rows (5,6) and (7,8) -> (6, 7)
  // batch 2: rows (9,10) and (11,12) -> (10, 11)
  EXPECT_FLOAT_EQ(py[0], 2.0f);
  EXPECT_FLOAT_EQ(py[1], 3.0f);
  EXPECT_FLOAT_EQ(py[2], 6.0f);
  EXPECT_FLOAT_EQ(py[3], 7.0f);
  EXPECT_FLOAT_EQ(py[4], 10.0f);
  EXPECT_FLOAT_EQ(py[5], 11.0f);
}

TEST(KernelClass, ReduceMeanNoopWithEmptyAxesIsIdentity) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceMean reduce_mean{ctx};
  Tensor data = Tensor::FromFloat({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor y = reduce_mean(data, /*keepdims=*/true, /*noop_with_empty_axes=*/true);
  ASSERT_EQ(y.shape, data.shape);
  EXPECT_EQ(y.data, data.data);
}

TEST(KernelClass, ReduceMeanRejectsUnsupportedData) {
  const KernelContext ctx{DefaultOpset(18)};
  ReduceMean reduce_mean{ctx};
  Tensor data = Tensor::FromInt8({2}, {1, 2});
  EXPECT_THROW(reduce_mean(data), std::invalid_argument);
}

TEST(KernelClass, ReduceMeanIntegerIsExactNearTypeBounds) {
  const KernelContext ctx{DefaultOpset(18)};
  const ReduceMean mean{ctx};
  const Tensor axes = Tensor::FromInt64({1}, {1});
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  constexpr uint64_t kUMax = std::numeric_limits<uint64_t>::max();
  EXPECT_EQ(mean(Tensor::FromInt64({1, 2}, {kMax, kMax}), axes, false).As<int64_t>()[0], kMax);
  EXPECT_EQ(mean(Tensor::FromInt64({1, 3}, {kMin, kMin, kMin}), axes, false).As<int64_t>()[0],
            kMin);
  EXPECT_EQ(mean(Tensor::FromInt64({1, 2}, {kMax, kMin}), axes, false).As<int64_t>()[0], 0);
  EXPECT_EQ(mean(Tensor::FromInt64({1, 3}, {kMin, kMin, 1}), axes, false).As<int64_t>()[0],
            int64_t{-6148914691236517205});
  EXPECT_EQ(mean(Tensor::FromUint64({1, 2}, {kUMax, kUMax}), axes, false).As<uint64_t>()[0], kUMax);
  EXPECT_EQ(mean(Tensor::FromInt32({1, 3}, {-7, -1, 0}), axes, false).As<int32_t>()[0], -2);

  // Reducing a middle axis keeps the row-major order of the kept dimensions.
  const Tensor data = Tensor::FromInt64({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
  const Tensor y = mean(data, axes, /*keepdims=*/true);
  ASSERT_EQ(y.shape, (Shape{2, 1, 2}));
  EXPECT_EQ(std::vector<int64_t>(y.As<int64_t>(), y.As<int64_t>() + 4),
            (std::vector<int64_t>{2, 3, 6, 7}));
}

TEST(KernelClass, ReduceEmptyTensorsWithHugeDimensionsDoNotOverflow) {
  const KernelContext ctx{DefaultOpset(18)};
  const ReduceL1 l1{ctx};
  const ReduceL2 l2{ctx};
  const ReduceMean mean{ctx};
  constexpr int64_t kBig = int64_t{1} << 32;

  // Empty output: the reduced dimensions multiply to 2^64.
  const Tensor empty_out = l1(Tensor::FromFloat({0, kBig, kBig}, {}),
                              Tensor::FromInt64({2}, {1, 2}), /*keepdims=*/false);
  EXPECT_EQ(empty_out.shape, (Shape{0}));
  const Tensor empty_mean = mean(Tensor::FromInt64({0, kBig, kBig}, {}),
                                 Tensor::FromInt64({2}, {1, 2}), /*keepdims=*/false);
  EXPECT_EQ(empty_mean.shape, (Shape{0}));

  // Empty reduction: the leading dimensions multiply to 2^64 before the zero.
  const Tensor mean_all = mean(Tensor::FromInt64({kBig, kBig, 0}, {}),
                               Tensor::FromInt64({3}, {0, 1, 2}), /*keepdims=*/false);
  ASSERT_EQ(mean_all.element_count(), 1);
  EXPECT_EQ(mean_all.As<int64_t>()[0], 0);

  // Empty reduction groups emit the initial accumulator for every output.
  const Tensor norm = l2(Tensor::FromInt32({2, 0}, {}), Tensor::FromInt64({1}, {1}),
                         /*keepdims=*/false);
  ASSERT_EQ(norm.shape, (Shape{2}));
  EXPECT_EQ(norm.As<int32_t>()[0], 0);
  EXPECT_EQ(norm.As<int32_t>()[1], 0);
}

TEST(KernelClass, ReduceL2IntegerReturnsTruncatedExactNorm) {
  const KernelContext ctx{DefaultOpset(18)};
  const ReduceL1 l1{ctx};
  const ReduceL2 l2{ctx};
  const Tensor axes = Tensor::FromInt64({1}, {1});
  // sqrt(2 * 543339720^2) = 768398400.99..., which rounds up through double.
  EXPECT_EQ(l2(Tensor::FromInt32({1, 2}, {543339720, 543339720}), axes, false).As<int32_t>()[0],
            768398400);
  EXPECT_EQ(l2(Tensor::FromInt64({1, 2}, {543339720, 543339720}), axes, false).As<int64_t>()[0],
            768398400);
  // The norm of INT32_MIN is 2^31 which wraps to INT32_MIN instead of being undefined.
  constexpr int32_t kMin32 = std::numeric_limits<int32_t>::min();
  EXPECT_EQ(l2(Tensor::FromInt32({1, 1}, {kMin32}), axes, false).As<int32_t>()[0], kMin32);
  constexpr uint32_t kUMax32 = std::numeric_limits<uint32_t>::max();
  EXPECT_EQ(l2(Tensor::FromUint32({1, 1}, {kUMax32}), axes, false).As<uint32_t>()[0], kUMax32);

  const Tensor data = Tensor::FromInt32({2, 2, 2}, {1, -2, 3, 4, -5, 6, 7, -8});
  const Tensor y = l1(data, axes, /*keepdims=*/false);
  ASSERT_EQ(y.shape, (Shape{2, 2}));
  EXPECT_EQ(std::vector<int32_t>(y.As<int32_t>(), y.As<int32_t>() + 4),
            (std::vector<int32_t>{4, 6, 12, 14}));
}

} // namespace Test
