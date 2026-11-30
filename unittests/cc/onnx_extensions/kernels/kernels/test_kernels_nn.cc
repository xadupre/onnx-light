// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/float16_promote.h"
#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/kernels/parallel_for.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/tuning/cpu_executor.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_extensions/kernels/kernels/nn/include_nn_kernels.h"
#include "onnx_extensions/kernels/kernels/nn/variance_accumulator.h"
#include "onnx_extensions/shapes/shapes/nn/shape_nn.h"
#include "onnx_lib/checker.h"
#include "onnx_lib/defs/schema.h"
#include "onnx_lib/inliner/inliner.h"
#include "onnx_proto/onnx_helper.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::DefaultOpset;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeEvent;
using core::runtime::RuntimeEventLog;
using core::runtime::Shape;
using core::runtime::Tensor;
using onnx_kernels::SimpleRawBufferAllocator;
using onnx_kernels::kernel::Attention;
using onnx_kernels::kernel::AutoPad;
using onnx_kernels::kernel::AveragePool;
using onnx_kernels::kernel::BatchNormalization;
using onnx_kernels::kernel::Dropout;
using onnx_kernels::kernel::GRU;
using onnx_kernels::kernel::KernelContext;
using onnx_kernels::kernel::LayerNormalization;
using onnx_kernels::kernel::LinearAttention;
using onnx_kernels::kernel::LSTM;
using onnx_kernels::kernel::MaxPool;
using onnx_kernels::kernel::MaxUnpool;
using onnx_kernels::kernel::MeanVarianceNormalization;
using onnx_kernels::kernel::RMSNormalization;
using onnx_kernels::kernel::RotaryEmbedding;

namespace Test {

using core::runtime::DataType;

namespace {

uint64_t StorageTotal(const RuntimeEventLog &events, uint64_t RuntimeEvent::*field) {
  uint64_t result = 0;
  for (const auto &event : events)
    if (event.action == core::runtime::RuntimeEventAction::kPersistentStorage)
      result += event.*field;
  return result;
}

} // namespace

TEST(KernelClass, LpNormalizationPreservesNonfiniteBehavior) {
  const KernelContext ctx{DefaultOpset(22)};
  const onnx_kernels::kernel::LpNormalization kernel{ctx};
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const Tensor x = Tensor::FromFloat("", {3, 2}, {inf, 1.0f, nan, 1.0f, 0.0f, 0.0f});
  for (int64_t p : {1, 2}) {
    SCOPED_TRACE(p);
    const Tensor y = kernel(x, -1, p);
    const float *values = y.AsFloat();
    EXPECT_TRUE(std::isnan(values[0]));
    EXPECT_EQ(values[1], 0.0f);
    EXPECT_TRUE(std::isnan(values[2]));
    EXPECT_TRUE(std::isnan(values[3]));
    EXPECT_EQ(values[4], 0.0f);
    EXPECT_EQ(values[5], 0.0f);
  }
}

TEST(KernelClass, LpNormalizationPreservesEmptyAxes) {
  const KernelContext ctx{DefaultOpset(22)};
  const onnx_kernels::kernel::LpNormalization kernel{ctx};
  for (const Shape &shape : {Shape{2, 0}, Shape{0, 2}}) {
    const Tensor x = Tensor::FromFloat("", shape, {});
    for (int64_t axis : {0, 1, -1}) {
      for (int64_t p : {1, 2}) {
        SCOPED_TRACE(axis);
        SCOPED_TRACE(p);
        const Tensor y = kernel(x, axis, p);
        EXPECT_EQ(y.shape, shape);
        EXPECT_EQ(y.data_type, x.data_type);
        EXPECT_EQ(y.element_count(), 0);
      }
    }
  }
}

TEST(KernelClass, LpNormalizationAccumulatesLongSlices) {
  const KernelContext ctx{DefaultOpset(22)};
  const onnx_kernels::kernel::LpNormalization kernel{ctx};
  constexpr int64_t n = 65520;
  const Tensor x = Tensor::FromFloat("", {1, n}, std::vector<float>(n, 1.0f));
  for (int64_t p : {1, 2}) {
    SCOPED_TRACE(p);
    const Tensor y = kernel(x, -1, p);
    ASSERT_EQ(y.shape, x.shape);
    ASSERT_EQ(y.data_type, x.data_type);
    const float expected = static_cast<float>(p == 1 ? 1.0 / n : 1.0 / std::sqrt(n));
    for (int64_t i = 0; i < n; ++i) {
      ASSERT_FLOAT_EQ(y.AsFloat()[i], expected);
    }
  }
}

TEST(KernelClass, GlobalPoolsParallelSlicesMatchSerial) {
  core::runtime::CpuExecutionPolicy policy;
  policy.num_threads = 2;
  policy.affinity_policy = core::runtime::CpuAffinityPolicy::kNone;
  const auto executor = core::runtime::GlobalCpuExecutorRegistry().Acquire(policy);
  const core::runtime::CpuExecutorScope executor_scope(executor.get());
  const KernelContext ctx{DefaultOpset(22)};
  std::vector<float> values(8 * 257);
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 7;
  const Tensor x = Tensor::FromFloat("", {2, 4, 257}, values);

  onnx_kernels::kernel::GlobalAveragePool average{ctx};
  onnx_kernels::kernel::GlobalMaxPool maximum{ctx};
  onnx_kernels::kernel::GlobalLpPool lp{ctx};
  onnx_kernels::RegisterKernelFunctions();
  for (const auto *kernel : {static_cast<const core::runtime::KernelBase *>(&average),
                             static_cast<const core::runtime::KernelBase *>(&maximum),
                             static_cast<const core::runtime::KernelBase *>(&lp)}) {
    const auto schema =
        core::runtime::GetKernelTuningRegistry().FindSchema(kernel->TuningKey(DataType::FLOAT));
    ASSERT_NE(schema, nullptr);
    EXPECT_EQ(schema->portable_defaults().Get<int64_t>("parallel.minimum_elements"),
              core::runtime::kParallelForGrainSize);
  }
  EXPECT_NE(core::runtime::GetKernelTuningRegistry().FindSchema(lp.TuningKey(DataType::FLOAT16)),
            nullptr);
  const Tensor average_serial = average(x);
  const Tensor maximum_serial = maximum(x);
  const Tensor lp_serial = lp(x);
  for (auto *kernel : {static_cast<onnx_kernels::tuning::ParallelTunableKernel *>(&average),
                       static_cast<onnx_kernels::tuning::ParallelTunableKernel *>(&maximum),
                       static_cast<onnx_kernels::tuning::ParallelTunableKernel *>(&lp)}) {
    kernel->Configure(
        {kernel->TuningKey(DataType::FLOAT), {{"parallel.minimum_elements", int64_t{1}}}});
  }

  core::runtime::ParallelRegionCollector collector(4);
  const core::runtime::ParallelRegionCollectorScope collector_scope(&collector);
  const Tensor average_parallel = average(x);
  const Tensor maximum_parallel = maximum(x);
  const Tensor lp_parallel = lp(x);
  for (int64_t i = 0; i < 8; ++i) {
    EXPECT_EQ(average_parallel.AsFloat()[i], average_serial.AsFloat()[i]);
    EXPECT_EQ(maximum_parallel.AsFloat()[i], maximum_serial.AsFloat()[i]);
    EXPECT_EQ(lp_parallel.AsFloat()[i], lp_serial.AsFloat()[i]);
  }
  ASSERT_EQ(collector.events().size(), 3u);
  for (const auto &event : collector.events())
    EXPECT_EQ(event.admitted_threads, 2);

  const Tensor half = core::runtime::MakeFloat16Tensor("", {2, 4, 257}, values);
  const Tensor half_result = lp(half);
  const Tensor promoted = core::runtime::PromoteToFloat32(half_result);
  for (int64_t i = 0; i < 8; ++i)
    EXPECT_NEAR(promoted.AsFloat()[i], lp_parallel.AsFloat()[i], 0.01f);
  EXPECT_THROW(lp(x, 0.0), std::invalid_argument);

  const Tensor empty = Tensor::FromFloat("", {0, 4, 257}, {});
  EXPECT_EQ(average(empty).element_count(), 0);
  EXPECT_EQ(maximum(empty).element_count(), 0);
  EXPECT_EQ(lp(empty).element_count(), 0);
  EXPECT_THROW(average(Tensor::FromFloat("", {1, 2, 0}, {})), std::invalid_argument);
  EXPECT_THROW(maximum(Tensor::FromFloat("", {1, 2, 0}, {})), std::invalid_argument);
}

TEST(KernelClass, LpNormalizationNonfiniteAndEmptySlices) {
  const KernelContext ctx{DefaultOpset(22)};
  const onnx_kernels::kernel::LpNormalization kernel{ctx};
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const Tensor x = Tensor::FromFloat("", {3, 2}, {inf, 1, -inf, 1, nan, 1});
  for (const int64_t p : {1, 2}) {
    SCOPED_TRACE(p);
    const Tensor y = kernel(x, -1, p);
    EXPECT_EQ(y.data_type, x.data_type);
    EXPECT_EQ(y.shape, x.shape);
    EXPECT_TRUE(std::isnan(y.AsFloat()[0]));
    EXPECT_EQ(y.AsFloat()[1], 0);
    EXPECT_TRUE(std::isnan(y.AsFloat()[2]));
    EXPECT_EQ(y.AsFloat()[3], 0);
    EXPECT_TRUE(std::isnan(y.AsFloat()[4]));
    EXPECT_TRUE(std::isnan(y.AsFloat()[5]));
    for (const int64_t axis : {0, 1, -1}) {
      const Tensor empty = Tensor::FromFloat("", {2, 0}, {});
      const Tensor result = kernel(empty, axis, p);
      EXPECT_EQ(result.shape, empty.shape);
      EXPECT_EQ(result.data_type, empty.data_type);
      EXPECT_EQ(result.element_count(), 0);
    }
  }
}

TEST(KernelClass, NormalizationsParallelSlicesMatchSerial) {
  core::runtime::CpuExecutionPolicy policy;
  policy.num_threads = 2;
  policy.affinity_policy = core::runtime::CpuAffinityPolicy::kNone;
  const auto executor = core::runtime::GlobalCpuExecutorRegistry().Acquire(policy);
  const core::runtime::CpuExecutorScope executor_scope(executor.get());
  const KernelContext ctx{DefaultOpset(23)};

  std::vector<float> values(4 * 4 * 257);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 9.0f;
  }
  const Tensor x = Tensor::FromFloat("", {4, 4, 257}, values);
  const Tensor scale = Tensor::FromFloat("", {4}, {1.0f, 0.75f, 1.25f, 0.5f});
  const Tensor bias = Tensor::FromFloat("", {4}, {0.1f, -0.2f, 0.3f, -0.4f});
  const Tensor mean = Tensor::FromFloat("", {4}, {0.0f, 0.1f, -0.1f, 0.2f});
  const Tensor variance = Tensor::FromFloat("", {4}, {1.0f, 1.5f, 0.75f, 2.0f});
  std::vector<float> affine_values(257);
  for (size_t i = 0; i < affine_values.size(); ++i) {
    affine_values[i] = 0.5f + static_cast<float>(i % 11) / 10.0f;
  }
  const Tensor affine = Tensor::FromFloat("", {257}, affine_values);

  BatchNormalization batch{ctx};
  onnx_kernels::kernel::InstanceNormalization instance{ctx};
  onnx_kernels::kernel::GroupNormalization group{ctx};
  LayerNormalization layer{ctx};
  RMSNormalization rms{ctx};
  MeanVarianceNormalization mvn{ctx};
  onnx_kernels::kernel::LpNormalization lp{ctx};
  onnx_kernels::RegisterKernelFunctions();

  const Tensor batch_serial = batch(x, scale, bias, mean, variance);
  const auto [training_y_serial, training_mean_serial, training_var_serial] =
      batch.TrainingForward(x, scale, bias, mean, variance);
  const Tensor instance_serial = instance(x, scale, bias);
  const Tensor group_serial = group(x, scale, bias, 2);
  const auto [layer_serial, layer_mean_serial, layer_inv_serial] = layer(x, affine, affine, 2);
  const Tensor rms_serial = rms(x, affine, 2);
  const Tensor mvn_serial = mvn(x, {0, 2});
  const Tensor lp_serial = lp(x, 2, 2);

  for (auto *kernel : {static_cast<onnx_kernels::tuning::ParallelTunableKernel *>(&batch),
                       static_cast<onnx_kernels::tuning::ParallelTunableKernel *>(&instance),
                       static_cast<onnx_kernels::tuning::ParallelTunableKernel *>(&group),
                       static_cast<onnx_kernels::tuning::ParallelTunableKernel *>(&layer),
                       static_cast<onnx_kernels::tuning::ParallelTunableKernel *>(&rms),
                       static_cast<onnx_kernels::tuning::ParallelTunableKernel *>(&mvn),
                       static_cast<onnx_kernels::tuning::ParallelTunableKernel *>(&lp)}) {
    const auto schema =
        core::runtime::GetKernelTuningRegistry().FindSchema(kernel->TuningKey(DataType::FLOAT));
    ASSERT_NE(schema, nullptr);
    EXPECT_EQ(schema->portable_defaults().Get<int64_t>("parallel.minimum_elements"),
              core::runtime::kParallelForGrainSize);
    kernel->Configure(
        {kernel->TuningKey(DataType::FLOAT), {{"parallel.minimum_elements", int64_t{1}}}});
  }

  core::runtime::ParallelRegionCollector collector(16);
  const core::runtime::ParallelRegionCollectorScope collector_scope(&collector);
  const Tensor batch_parallel = batch(x, scale, bias, mean, variance);
  const auto [training_y_parallel, training_mean_parallel, training_var_parallel] =
      batch.TrainingForward(x, scale, bias, mean, variance);
  const Tensor instance_parallel = instance(x, scale, bias);
  const Tensor group_parallel = group(x, scale, bias, 2);
  const auto [layer_parallel, layer_mean_parallel, layer_inv_parallel] =
      layer(x, affine, affine, 2);
  const Tensor rms_parallel = rms(x, affine, 2);
  const Tensor mvn_parallel = mvn(x, {0, 2});
  const Tensor lp_parallel = lp(x, 2, 2);

  const auto expect_equal = [](const Tensor &actual, const Tensor &expected) {
    ASSERT_EQ(actual.size_bytes(), expected.size_bytes());
    EXPECT_EQ(std::memcmp(actual.bytes(), expected.bytes(), actual.size_bytes()), 0);
  };
  expect_equal(batch_parallel, batch_serial);
  expect_equal(training_y_parallel, training_y_serial);
  expect_equal(training_mean_parallel, training_mean_serial);
  expect_equal(training_var_parallel, training_var_serial);
  expect_equal(instance_parallel, instance_serial);
  expect_equal(group_parallel, group_serial);
  expect_equal(layer_parallel, layer_serial);
  expect_equal(layer_mean_parallel, layer_mean_serial);
  expect_equal(layer_inv_parallel, layer_inv_serial);
  expect_equal(rms_parallel, rms_serial);
  expect_equal(mvn_parallel, mvn_serial);
  expect_equal(lp_parallel, lp_serial);

  ASSERT_EQ(collector.events().size(), 10u);
  for (const auto &event : collector.events()) {
    EXPECT_EQ(event.admitted_threads, 2);
  }
}

TEST(KernelClass, VarianceChanMergeIsIndependentOfParallelPolicy) {
  core::runtime::CpuExecutionPolicy policy;
  policy.num_threads = 2;
  policy.affinity_policy = core::runtime::CpuAffinityPolicy::kNone;
  const auto executor = core::runtime::GlobalCpuExecutorRegistry().Acquire(policy);
  const core::runtime::CpuExecutorScope executor_scope(executor.get());

  for (int64_t size :
       {int64_t{0}, int64_t{1}, int64_t{32767}, int64_t{32768}, int64_t{32769}, int64_t{262144}}) {
    auto get = [](int64_t i) { return 1e8 + (i % 2 == 0 ? 128.0 : -128.0); };
    const auto serial = onnx_kernels::kernel::statistics::Accumulate<double>(
        size, get, std::numeric_limits<int64_t>::max() / 2);
    const auto parallel = onnx_kernels::kernel::statistics::Accumulate<double>(size, get, 1);
    EXPECT_EQ(serial.count, size);
    EXPECT_DOUBLE_EQ(serial.mean, parallel.mean);
    EXPECT_DOUBLE_EQ(serial.Variance(), parallel.Variance());
    EXPECT_NEAR(serial.mean, size == 0 ? 0.0 : 1e8 + (size % 2 == 0 ? 0.0 : 128.0 / size), 1e-5);
    if (size % 2 == 0 && size > 0) {
      EXPECT_NEAR(serial.Variance(), 16384.0, 1e-7);
    }
  }
}

TEST(KernelClass, LargeOffsetNormalizationsMatchCenteredReference) {
  const KernelContext ctx{DefaultOpset(23)};
  constexpr int64_t size = 65536;
  std::vector<float> values(static_cast<size_t>(size));
  for (int64_t i = 0; i < size; ++i) {
    values[static_cast<size_t>(i)] = i % 2 == 0 ? 1e8f + 128.0f : 1e8f - 128.0f;
  }
  const Tensor x = Tensor::FromFloat("", {1, 1, size}, values);
  const Tensor scale = Tensor::FromFloat("", {1}, {1.0f});
  const Tensor bias = Tensor::FromFloat("", {1}, {0.0f});
  const Tensor initial_mean = Tensor::FromFloat("", {1}, {0.0f});
  const Tensor initial_var = Tensor::FromFloat("", {1}, {0.0f});
  BatchNormalization batch{ctx};
  const auto [batch_y, running_mean, running_var] =
      batch.TrainingForward(x, scale, bias, initial_mean, initial_var, 1e-5f, 0.0f);
  EXPECT_FLOAT_EQ(running_mean.AsFloat()[0], 1e8f);
  EXPECT_FLOAT_EQ(running_var.AsFloat()[0], 16384.0f);
  onnx_kernels::kernel::InstanceNormalization instance{ctx};
  onnx_kernels::kernel::GroupNormalization group{ctx};
  LayerNormalization layer{ctx};
  MeanVarianceNormalization mvn{ctx};
  for (const Tensor &y :
       {instance(x, scale, bias), group(x, scale, bias, 1),
        std::get<0>(layer(x, Tensor::FromFloat("", {1}, {1.0f}), bias, 2)), mvn(x, {2})}) {
    EXPECT_NEAR(y.AsFloat()[0], 1.0f, 1e-5f);
    EXPECT_NEAR(y.AsFloat()[1], -1.0f, 1e-5f);
  }
  EXPECT_NEAR(batch_y.AsFloat()[0], 1.0f, 1e-5f);
}

TEST(KernelClass, VarianceHandlesScalarEmptyAndConstantDoubleInputs) {
  const KernelContext ctx{DefaultOpset(13)};
  MeanVarianceNormalization mvn{ctx};
  const Tensor scalar = Tensor::FromDouble("", {}, {1e12});
  EXPECT_DOUBLE_EQ(mvn(scalar, {}).AsDouble()[0], 0.0);
  const Tensor empty = Tensor::FromDouble("", {0, 2}, {});
  EXPECT_EQ(mvn(empty, {0}).element_count(), 0);
  const Tensor constant = Tensor::FromDouble("", {2}, {1e12, 1e12});
  for (int64_t i = 0; i < 2; ++i) {
    EXPECT_DOUBLE_EQ(mvn(constant, {0}).AsDouble()[i], 0.0);
  }
  const Tensor varying = Tensor::FromDouble("", {2}, {1e12 - 0.25, 1e12 + 0.25});
  const Tensor normalized = mvn(varying, {0});
  EXPECT_NEAR(normalized.AsDouble()[0], -1.0, 1e-7);
  EXPECT_NEAR(normalized.AsDouble()[1], 1.0, 1e-7);
}

TEST(KernelClass, VarianceAgreesWithLongDoubleOnPoorlyConditionedInput) {
  constexpr int64_t size = 32768;
  const auto get = [](int64_t i) { return 1e12 + (i % 2 == 0 ? 0.25 : -0.25); };
  long double reference_mean = 0;
  for (int64_t i = 0; i < size; ++i) {
    reference_mean += static_cast<long double>(get(i));
  }
  reference_mean /= size;
  long double reference_variance = 0;
  for (int64_t i = 0; i < size; ++i) {
    const long double centered = static_cast<long double>(get(i)) - reference_mean;
    reference_variance += centered * centered;
  }
  reference_variance /= size;

  const auto stats = onnx_kernels::kernel::statistics::Accumulate<double>(size, get, 1);
  EXPECT_EQ(stats.count, size);
  EXPECT_NEAR(stats.mean, static_cast<double>(reference_mean), 1e-5);
  EXPECT_NEAR(stats.Variance(), static_cast<double>(reference_variance), 1e-9);
}

TEST(KernelClass, GlobalLpPoolDtypes) {
  const KernelContext ctx{DefaultOpset(22)};
  const onnx_kernels::kernel::GlobalLpPool pool{ctx};
  for (const Tensor &x :
       {Tensor::FromFloat("", {1, 1, 3}, {1, 2, 2}), Tensor::FromDouble("", {1, 1, 3}, {1, 2, 2}),
        core::runtime::MakeFloat16Tensor("", {1, 1, 3}, {1, 2, 2}),
        core::runtime::MakeBfloat16Tensor("", {1, 1, 3}, {1, 2, 2})}) {
    Tensor y = pool(x);
    EXPECT_EQ(y.data_type, x.data_type);
    EXPECT_EQ(y.shape, (std::vector<int64_t>{1, 1, 1}));
    Tensor promoted = core::runtime::PromoteToFloat32(y);
    if (y.data_type == static_cast<int32_t>(core::runtime::DataType::DOUBLE)) {
      EXPECT_DOUBLE_EQ(promoted.AsDouble()[0], 3.0);
    } else {
      EXPECT_FLOAT_EQ(promoted.AsFloat()[0], 3.0f);
    }
  }
}

TEST(KernelClass, GlobalLpPoolHalfPrecisionRange) {
  const KernelContext ctx{DefaultOpset(22)};
  const onnx_kernels::kernel::GlobalLpPool pool{ctx};
  Tensor x = core::runtime::MakeFloat16Tensor("", {1, 2, 2}, {300, 300, 1e-4f, 1e-4f});
  Tensor y = core::runtime::PromoteToFloat32(pool(x));
  Tensor expected = core::runtime::PromoteToFloat32(
      core::runtime::MakeFloat16Tensor("", {1, 2, 1}, {424.25f, 1.415e-4f}));
  EXPECT_FLOAT_EQ(y.AsFloat()[0], expected.AsFloat()[0]);
  EXPECT_FLOAT_EQ(y.AsFloat()[1], expected.AsFloat()[1]);

  x = core::runtime::MakeBfloat16Tensor("", {1, 1, 2}, {3e19f, 3e19f});
  y = core::runtime::PromoteToFloat32(pool(x));
  expected = core::runtime::PromoteToFloat32(
      core::runtime::MakeBfloat16Tensor("", {1, 1, 1}, {4.237e19f}));
  EXPECT_FLOAT_EQ(y.AsFloat()[0], expected.AsFloat()[0]);
}

TEST(KernelClass, GlobalLpPoolStableDoubleAndFractionalExponent) {
  const KernelContext ctx{DefaultOpset(1)};
  const onnx_kernels::kernel::GlobalLpPool pool{ctx};
  Tensor x = Tensor::FromDouble("", {1, 1, 2}, {1e100, 1e-300});
  Tensor y = pool(x, 0.001f);
  EXPECT_NEAR(y.AsDouble()[0] / 3.47096941e245, 1.0, 1e-6);
  x = Tensor::FromDouble("", {1, 2, 2}, {1e200, 1e200, 1e-200, 1e-200});
  y = pool(x);
  EXPECT_NEAR(y.AsDouble()[0] / 1e200, std::sqrt(2.0), 1e-12);
  EXPECT_NEAR(y.AsDouble()[1] / 1e-200, std::sqrt(2.0), 1e-12);
  x = Tensor::FromDouble("", {1, 1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
  y = pool(x, 3);
  EXPECT_EQ(y.shape, (std::vector<int64_t>{1, 1, 1, 1, 1}));
  EXPECT_NEAR(y.AsDouble()[0], 10.902723556992836, 1e-8);
}

TEST(KernelClass, GlobalLpPoolNonFiniteAndEmptyInputs) {
  const KernelContext ctx{DefaultOpset(22)};
  const onnx_kernels::kernel::GlobalLpPool pool{ctx};
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  Tensor x = Tensor::FromFloat("", {1, 5, 3},
                               {nan, 1, 2, inf, 1, 2, inf, inf, nan, -inf, inf, 0, 0, 0, 0});
  Tensor y = pool(x);
  EXPECT_TRUE(std::isnan(y.AsFloat()[0]));
  EXPECT_EQ(y.AsFloat()[1], inf);
  EXPECT_TRUE(std::isnan(y.AsFloat()[2]));
  EXPECT_EQ(y.AsFloat()[3], inf);
  EXPECT_EQ(y.AsFloat()[4], 0.0f);
  x = Tensor::FromFloat("", {2, 3, 0, 4}, {});
  y = pool(x, 3);
  EXPECT_EQ(y.shape, (std::vector<int64_t>{2, 3, 1, 1}));
  for (int64_t i = 0; i < y.element_count(); ++i) {
    EXPECT_EQ(y.AsFloat()[i], 0.0f);
  }
  for (const std::vector<int64_t> &shape :
       {std::vector<int64_t>{0, 3, 4}, std::vector<int64_t>{2, 0, 4}}) {
    y = pool(Tensor::FromFloat("", shape, {}));
    EXPECT_EQ(y.shape, (std::vector<int64_t>{shape[0], shape[1], 1}));
    EXPECT_EQ(y.element_count(), 0);
  }
}

TEST(KernelClass, GlobalLpPoolRejectsInvalidInputs) {
  const KernelContext ctx{DefaultOpset(22)};
  const onnx_kernels::kernel::GlobalLpPool pool{ctx};
  const Tensor x = Tensor::FromFloat("", {1, 1, 2}, {1, 2});
  for (double p : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                   std::numeric_limits<double>::quiet_NaN()}) {
    EXPECT_THROW(pool(x, p), std::invalid_argument);
  }
  EXPECT_THROW(pool(Tensor::FromFloat("", {2}, {1, 2})), std::invalid_argument);
  EXPECT_THROW(pool(Tensor::FromInt64("", {1, 1, 2}, {1, 2})), std::invalid_argument);
}

TEST(KernelClass, AveragePool2DDefault) {
  const KernelContext ctx{DefaultOpset(19)};
  AveragePool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 4, 4},
                               {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
                                12.0f, 13.0f, 14.0f, 15.0f, 16.0f});
  Tensor y = pool(x, /*kernel_shape=*/{2, 2});
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));
  const std::vector<int64_t> expected_shape = {1, 1, 3, 3};
  EXPECT_EQ(y.shape, expected_shape);
  const float *py = y.AsFloat();
  // Averages of 2x2 windows: (1+2+5+6)/4=3.5, (2+3+6+7)/4=4.5, ...
  EXPECT_FLOAT_EQ(py[0], 3.5f);
  EXPECT_FLOAT_EQ(py[1], 4.5f);
  EXPECT_FLOAT_EQ(py[2], 5.5f);
  EXPECT_FLOAT_EQ(py[3], 7.5f);
  EXPECT_FLOAT_EQ(py[4], 8.5f);
  EXPECT_FLOAT_EQ(py[5], 9.5f);
  EXPECT_FLOAT_EQ(py[6], 11.5f);
  EXPECT_FLOAT_EQ(py[7], 12.5f);
  EXPECT_FLOAT_EQ(py[8], 13.5f);
}

TEST(KernelClass, AveragePool2DStrides) {
  const KernelContext ctx{DefaultOpset(19)};
  AveragePool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 5, 5},
                               {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,
                                10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f,
                                19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f, 25.0f});
  Tensor y = pool(x, /*kernel_shape=*/{3, 3}, /*strides=*/{2, 2});
  const std::vector<int64_t> expected_shape = {1, 1, 2, 2};
  EXPECT_EQ(y.shape, expected_shape);
  const float *py = y.AsFloat();
  // Window means: avg of 3x3 in top-left corner is mean(1..3,6..8,11..13)=7.
  EXPECT_FLOAT_EQ(py[0], 7.0f);
  EXPECT_FLOAT_EQ(py[1], 9.0f);
  EXPECT_FLOAT_EQ(py[2], 17.0f);
  EXPECT_FLOAT_EQ(py[3], 19.0f);
}

TEST(KernelClass, AveragePool2DPadsCountIncludePad) {
  const KernelContext ctx{DefaultOpset(19)};
  AveragePool pool{ctx};
  Tensor x =
      Tensor::FromFloat("", {1, 1, 3, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f});
  // 3x3 kernel, strides 1, pad 1 on every side, count_include_pad=true =>
  // every output divides by 9 (kernel area).
  Tensor y = pool(x, /*kernel_shape=*/{3, 3}, /*strides=*/{1, 1},
                  /*pads=*/{1, 1, 1, 1}, /*ceil_mode=*/false, /*count_include_pad=*/true);
  const std::vector<int64_t> expected_shape = {1, 1, 3, 3};
  EXPECT_EQ(y.shape, expected_shape);
  const float *py = y.AsFloat();
  // Top-left output = (0+0+0+0+1+2+0+4+5)/9 = 12/9.
  EXPECT_FLOAT_EQ(py[0], 12.0f / 9.0f);
  // Center output = (1+2+3+4+5+6+7+8+9)/9 = 5.0.
  EXPECT_FLOAT_EQ(py[4], 5.0f);
  // Bottom-right output = (5+6+0+8+9+0+0+0+0)/9 = 28/9.
  EXPECT_FLOAT_EQ(py[8], 28.0f / 9.0f);
}

TEST(KernelClass, AveragePool2DPadsCountExcludePad) {
  const KernelContext ctx{DefaultOpset(19)};
  AveragePool pool{ctx};
  Tensor x =
      Tensor::FromFloat("", {1, 1, 3, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f});
  Tensor y = pool(x, /*kernel_shape=*/{3, 3}, /*strides=*/{1, 1},
                  /*pads=*/{1, 1, 1, 1}, /*ceil_mode=*/false, /*count_include_pad=*/false);
  const float *py = y.AsFloat();
  // Top-left output: only 4 in-bounds elements (1,2,4,5) divided by 4 = 3.
  EXPECT_FLOAT_EQ(py[0], 3.0f);
  // Center stays 5.
  EXPECT_FLOAT_EQ(py[4], 5.0f);
  // Bottom-right: in-bounds (5,6,8,9) divided by 4 = 7.
  EXPECT_FLOAT_EQ(py[8], 7.0f);
}

TEST(KernelClass, AveragePoolCeilMode) {
  const KernelContext ctx{DefaultOpset(19)};
  AveragePool pool{ctx};
  // 1x1x4x4 input, 3x3 kernel, stride 2; floor gives 1x1, ceil gives 2x2.
  Tensor x = Tensor::FromFloat("", {1, 1, 4, 4},
                               {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
                                12.0f, 13.0f, 14.0f, 15.0f, 16.0f});
  Tensor y_floor = pool(x, /*kernel_shape=*/{3, 3}, /*strides=*/{2, 2});
  EXPECT_EQ(y_floor.shape, (std::vector<int64_t>{1, 1, 1, 1}));
  Tensor y_ceil = pool(x, /*kernel_shape=*/{3, 3}, /*strides=*/{2, 2}, /*pads=*/{},
                       /*ceil_mode=*/true, /*count_include_pad=*/false);
  EXPECT_EQ(y_ceil.shape, (std::vector<int64_t>{1, 1, 2, 2}));
}

TEST(KernelClass, AveragePool1D) {
  const KernelContext ctx{DefaultOpset(19)};
  AveragePool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 5}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
  Tensor y = pool(x, /*kernel_shape=*/{3});
  EXPECT_EQ(y.shape, (std::vector<int64_t>{1, 1, 3}));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 2.0f);
  EXPECT_FLOAT_EQ(py[1], 3.0f);
  EXPECT_FLOAT_EQ(py[2], 4.0f);
}

TEST(KernelClass, AveragePoolRejectsBadInputs) {
  const KernelContext ctx{DefaultOpset(19)};
  AveragePool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 4, 4},
                               {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
                                12.0f, 13.0f, 14.0f, 15.0f, 16.0f});
  // Empty kernel_shape is rejected.
  EXPECT_THROW(pool(x, /*kernel_shape=*/{}), std::invalid_argument);
  // Rank mismatch between x and kernel_shape (x is 4-D so kernel_shape must be size 2).
  EXPECT_THROW(pool(x, /*kernel_shape=*/{2}), std::invalid_argument);
  // Non-FLOAT input.
  Tensor bad_x = Tensor::FromInt32("", {1, 1, 4, 4}, std::vector<int32_t>(16, 1));
  EXPECT_THROW(pool(bad_x, /*kernel_shape=*/{2, 2}), std::invalid_argument);
  // Wrong-length strides.
  EXPECT_THROW(pool(x, /*kernel_shape=*/{2, 2}, /*strides=*/{1}), std::invalid_argument);
  // Wrong-length pads.
  EXPECT_THROW(pool(x, /*kernel_shape=*/{2, 2}, /*strides=*/{1, 1}, /*pads=*/{1, 1, 1}),
               std::invalid_argument);
}

TEST(KernelClass, AveragePool2DDilations) {
  // mirrors test_averagepool_2d_dilations: 4x4 input 1..16, kernel 2x2,
  // dilations (2,2), stride 1, ceil_mode -> 2x2 output [[6, 7], [10, 11]].
  const KernelContext ctx{DefaultOpset(19)};
  AveragePool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 4, 4},
                               {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
                                12.0f, 13.0f, 14.0f, 15.0f, 16.0f});
  Tensor y = pool(x, /*kernel_shape=*/{2, 2}, /*strides=*/{1, 1}, /*pads=*/{},
                  /*ceil_mode=*/true, /*count_include_pad=*/false, /*dilations=*/{2, 2});
  EXPECT_EQ(y.shape, (std::vector<int64_t>{1, 1, 2, 2}));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 6.0f);
  EXPECT_FLOAT_EQ(py[1], 7.0f);
  EXPECT_FLOAT_EQ(py[2], 10.0f);
  EXPECT_FLOAT_EQ(py[3], 11.0f);
}

TEST(KernelClass, AveragePool2DAutoPadSameUpperPrecomputed) {
  // mirrors test_averagepool_2d_precomputed_same_upper: 5x5 input 1..25,
  // kernel 3x3, stride 2, auto_pad=SAME_UPPER -> 3x3 output
  // [[4, 5.5, 7], [11.5, 13, 14.5], [19, 20.5, 22]].
  const KernelContext ctx{DefaultOpset(19)};
  AveragePool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 5, 5},
                               {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,
                                10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f,
                                19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f, 25.0f});
  Tensor y = pool(x, /*kernel_shape=*/{3, 3}, /*strides=*/{2, 2}, /*pads=*/{},
                  /*ceil_mode=*/false, /*count_include_pad=*/false, /*dilations=*/{},
                  /*auto_pad=*/AutoPad::kSameUpper);
  EXPECT_EQ(y.shape, (std::vector<int64_t>{1, 1, 3, 3}));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 4.0f);
  EXPECT_FLOAT_EQ(py[1], 5.5f);
  EXPECT_FLOAT_EQ(py[2], 7.0f);
  EXPECT_FLOAT_EQ(py[3], 11.5f);
  EXPECT_FLOAT_EQ(py[4], 13.0f);
  EXPECT_FLOAT_EQ(py[5], 14.5f);
  EXPECT_FLOAT_EQ(py[6], 19.0f);
  EXPECT_FLOAT_EQ(py[7], 20.5f);
  EXPECT_FLOAT_EQ(py[8], 22.0f);
}

TEST(KernelClass, AveragePoolAutoPadAndPadsAreMutuallyExclusive) {
  const KernelContext ctx{DefaultOpset(19)};
  AveragePool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 4, 4},
                               {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
                                12.0f, 13.0f, 14.0f, 15.0f, 16.0f});
  // Non-empty ``pads`` together with auto_pad != NOTSET is rejected.
  EXPECT_THROW(pool(x, /*kernel_shape=*/{2, 2}, /*strides=*/{1, 1}, /*pads=*/{1, 1, 1, 1},
                    /*ceil_mode=*/false, /*count_include_pad=*/false, /*dilations=*/{},
                    /*auto_pad=*/AutoPad::kSameUpper),
               std::invalid_argument);
  // Wrong-length dilations is rejected.
  EXPECT_THROW(pool(x, /*kernel_shape=*/{2, 2}, /*strides=*/{1, 1}, /*pads=*/{},
                    /*ceil_mode=*/false, /*count_include_pad=*/false, /*dilations=*/{2}),
               std::invalid_argument);
}

TEST(KernelClass, BatchNormalizationInferenceMatchesFormula) {
  const KernelContext ctx{DefaultOpset(15)};
  BatchNormalization bn{ctx};
  // 1x2x1x3 input (the same shape as test_cc_batchnorm_example). With
  // mean = 0 / 3, var = 1 / 1.5, scale = 1 / 1.5, B = 0 / 1 and the default
  // epsilon = 1e-5, the inference formula reduces to:
  //   channel 0: y = x
  //   channel 1: y = (x - 3) * 1.5 / sqrt(1.5) + 1
  Tensor x = Tensor::FromFloat("", {1, 2, 1, 3}, {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f});
  Tensor scale = Tensor::FromFloat("", {2}, {1.0f, 1.5f});
  Tensor bias = Tensor::FromFloat("", {2}, {0.0f, 1.0f});
  Tensor mean = Tensor::FromFloat("", {2}, {0.0f, 3.0f});
  Tensor var = Tensor::FromFloat("", {2}, {1.0f, 1.5f});
  Tensor y = bn(x, scale, bias, mean, var);
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));
  const std::vector<int64_t> expected_shape = {1, 2, 1, 3};
  EXPECT_EQ(y.shape, expected_shape);
  const float *py = y.AsFloat();
  // Channel 0: scale = 1, mean = 0, var = 1 (≈ identity at epsilon -> 0).
  EXPECT_NEAR(py[0], -1.0f, 1e-3f);
  EXPECT_NEAR(py[1], 0.0f, 1e-3f);
  EXPECT_NEAR(py[2], 1.0f, 1e-3f);
  // Channel 1: y = (x - 3) * 1.5 / sqrt(1.5) + 1 ≈ (x - 3) * 1.2247 + 1.
  const float k = 1.5f / std::sqrt(1.5f);
  EXPECT_NEAR(py[3], (2.0f - 3.0f) * k + 1.0f, 1e-3f);
  EXPECT_NEAR(py[4], (3.0f - 3.0f) * k + 1.0f, 1e-3f);
  EXPECT_NEAR(py[5], (4.0f - 3.0f) * k + 1.0f, 1e-3f);
}

TEST(KernelClass, BatchNormalizationRejectsWrongChannelSize) {
  const KernelContext ctx{DefaultOpset(15)};
  BatchNormalization bn{ctx};
  Tensor x = Tensor::FromFloat("", {1, 2, 1, 1}, {0.0f, 0.0f});
  // scale has size 3 but C is 2 → must be rejected.
  Tensor scale = Tensor::FromFloat("", {3}, {1.0f, 1.0f, 1.0f});
  Tensor bias = Tensor::FromFloat("", {2}, {0.0f, 0.0f});
  Tensor mean = Tensor::FromFloat("", {2}, {0.0f, 0.0f});
  Tensor var = Tensor::FromFloat("", {2}, {1.0f, 1.0f});
  EXPECT_THROW(bn(x, scale, bias, mean, var), std::invalid_argument);
}

TEST(KernelClass, BatchNormalizationRank1InputTreatsChannelAsOne) {
  const KernelContext ctx{DefaultOpset(15)};
  BatchNormalization bn{ctx};
  Tensor x = Tensor::FromFloat("", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor scale = Tensor::FromFloat("", {1}, {2.0f});
  Tensor bias = Tensor::FromFloat("", {1}, {-1.0f});
  Tensor mean = Tensor::FromFloat("", {1}, {2.5f});
  Tensor var = Tensor::FromFloat("", {1}, {1.0f});
  Tensor y = bn(x, scale, bias, mean, var);
  ASSERT_EQ(y.shape.size(), 1u);
  EXPECT_EQ(y.shape[0], 4);
  const float *py = y.AsFloat();
  for (int64_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(py[i], (static_cast<float>(i + 1) - 2.5f) * 2.0f + (-1.0f), 1e-3f);
  }
}

TEST(KernelClass, BatchNormalizationTrainingModeMatchesReference) {
  const KernelContext ctx{DefaultOpset(15)};
  BatchNormalization bn{ctx};
  // 1x2x1x3 input. Per-channel batch statistics (population variance):
  //   channel 0: values {-1, 0, 1} -> mean 0, var 2/3
  //   channel 1: values { 2, 3, 4} -> mean 3, var 2/3
  Tensor x = Tensor::FromFloat("", {1, 2, 1, 3}, {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f});
  Tensor scale = Tensor::FromFloat("", {2}, {1.0f, 1.5f});
  Tensor bias = Tensor::FromFloat("", {2}, {0.0f, 1.0f});
  Tensor mean = Tensor::FromFloat("", {2}, {0.5f, 2.0f});
  Tensor var = Tensor::FromFloat("", {2}, {1.0f, 2.0f});
  const float epsilon = 1e-5f;
  const float momentum = 0.9f;
  auto [y, running_mean, running_var] =
      bn.TrainingForward(x, scale, bias, mean, var, epsilon, momentum);

  const float saved_mean0 = 0.0f, saved_mean1 = 3.0f;
  const float saved_var = 2.0f / 3.0f;

  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 2, 1, 3}));
  const float *py = y.AsFloat();
  const float inv0 = 1.0f / std::sqrt(saved_var + epsilon);
  for (int64_t i = 0; i < 3; ++i) {
    const float xv = static_cast<float>(i) - 1.0f; // -1, 0, 1
    EXPECT_NEAR(py[i], (xv - saved_mean0) * inv0 * 1.0f + 0.0f, 1e-4f);
  }
  for (int64_t i = 0; i < 3; ++i) {
    const float xv = static_cast<float>(i) + 2.0f; // 2, 3, 4
    EXPECT_NEAR(py[3 + i], (xv - saved_mean1) * inv0 * 1.5f + 1.0f, 1e-4f);
  }

  ASSERT_EQ(running_mean.shape, (std::vector<int64_t>{2}));
  ASSERT_EQ(running_var.shape, (std::vector<int64_t>{2}));
  const float *prm = running_mean.AsFloat();
  const float *prv = running_var.AsFloat();
  EXPECT_NEAR(prm[0], 0.5f * momentum + saved_mean0 * (1.0f - momentum), 1e-5f);
  EXPECT_NEAR(prm[1], 2.0f * momentum + saved_mean1 * (1.0f - momentum), 1e-5f);
  EXPECT_NEAR(prv[0], 1.0f * momentum + saved_var * (1.0f - momentum), 1e-5f);
  EXPECT_NEAR(prv[1], 2.0f * momentum + saved_var * (1.0f - momentum), 1e-5f);
}

TEST(KernelClass, BatchNormalizationTrainingModeUsesAllocatorWhenRuntimeContextHasOne) {
  const KernelContext ctx{DefaultOpset(15)};
  BatchNormalization bn{ctx};
  // 3 outputs: y, running_mean, running_var.
  constexpr size_t kMaxAllocations = 5;
  SimpleRawBufferAllocator alloc(kMaxAllocations);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &alloc});
  Tensor x = Tensor::FromFloat("", {1, 2, 1, 3}, {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f});
  Tensor scale = Tensor::FromFloat("", {2}, {1.0f, 1.5f});
  Tensor bias = Tensor::FromFloat("", {2}, {0.0f, 1.0f});
  Tensor mean = Tensor::FromFloat("", {2}, {0.5f, 2.0f});
  Tensor var = Tensor::FromFloat("", {2}, {1.0f, 2.0f});
  const float epsilon = 1e-5f;
  const float momentum = 0.9f;
  auto [y, running_mean, running_var] =
      bn.TrainingForward(x, scale, bias, mean, var, epsilon, momentum, &rt);

  ASSERT_TRUE(y.has_allocation());
  ASSERT_TRUE(running_mean.has_allocation());
  ASSERT_TRUE(running_var.has_allocation());
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 2, 1, 3}));
  ASSERT_EQ(running_mean.shape, (std::vector<int64_t>{2}));
  ASSERT_EQ(running_var.shape, (std::vector<int64_t>{2}));
}

TEST(KernelClass, BatchNormalizationInferenceUsesAllocatorForScratchBuffers) {
  // A peak-tracking allocator wraps the pool so the test can observe the
  // maximum number of buffers alive at once during the call. The per-channel
  // scratch buffers (scale_inv_std/offset) must be acquired from the allocator,
  // so the peak count exceeds the single allocator-backed output tensor.
  class PeakTrackingAllocator : public core::runtime::RawBufferAllocator {
  public:
    explicit PeakTrackingAllocator(size_t capacity) : pool_(capacity) {}
    core::runtime::RawBuffer *Allocate(size_t n_bytes) override {
      core::runtime::RawBuffer *buf = pool_.Allocate(n_bytes);
      if (pool_.allocated_count() > peak_) {
        peak_ = pool_.allocated_count();
      }
      return buf;
    }
    void Free(core::runtime::RawBuffer *buf) override { pool_.Free(buf); }
    size_t TotalAllocatedSize() const override { return pool_.TotalAllocatedSize(); }
    size_t PeakAllocatedSize() const override { return pool_.PeakAllocatedSize(); }
    void ResetPeak() override { pool_.ResetPeak(); }
    size_t allocated_count() const noexcept { return pool_.allocated_count(); }
    size_t peak() const noexcept { return peak_; }

  private:
    core::runtime::SimpleRawBufferAllocator pool_;
    size_t peak_ = 0;
  };

  const KernelContext ctx{DefaultOpset(15)};
  BatchNormalization bn{ctx};
  Tensor x = Tensor::FromFloat("", {1, 2, 1, 3}, {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f});
  Tensor scale = Tensor::FromFloat("", {2}, {1.0f, 1.5f});
  Tensor bias = Tensor::FromFloat("", {2}, {0.0f, 1.0f});
  Tensor mean = Tensor::FromFloat("", {2}, {0.0f, 3.0f});
  Tensor var = Tensor::FromFloat("", {2}, {1.0f, 1.5f});

  // Capacity for the peak: 1 result tensor (Y) plus 2 scratch buffers
  // (scale_inv_std/offset), with a little headroom.
  constexpr size_t kAllocatorSlotCapacity = 8;
  PeakTrackingAllocator alloc(kAllocatorSlotCapacity);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &alloc});

  Tensor y = bn(x, scale, bias, mean, var, /*epsilon=*/1e-5f, &rt);

  ASSERT_TRUE(y.has_allocation());
  // Peak includes the allocator-backed result plus the 2 scratch buffers.
  EXPECT_GE(alloc.peak(), 3u);
  // All scratch buffers are released; only the returned result remains alive.
  EXPECT_EQ(alloc.allocated_count(), 1u);

  const float *py = y.AsFloat();
  const float k = 1.5f / std::sqrt(1.5f);
  EXPECT_NEAR(py[0], -1.0f, 1e-3f);
  EXPECT_NEAR(py[1], 0.0f, 1e-3f);
  EXPECT_NEAR(py[2], 1.0f, 1e-3f);
  EXPECT_NEAR(py[3], (2.0f - 3.0f) * k + 1.0f, 1e-3f);
  EXPECT_NEAR(py[4], (3.0f - 3.0f) * k + 1.0f, 1e-3f);
  EXPECT_NEAR(py[5], (4.0f - 3.0f) * k + 1.0f, 1e-3f);
}

TEST(KernelClass, MeanVarianceNormalizationDefaultAxes) {
  const KernelContext ctx{DefaultOpset(13)};
  MeanVarianceNormalization mvn{ctx};
  Tensor x = Tensor::FromFloat("", {2, 2, 1, 1}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor y = mvn(x);
  ASSERT_EQ(y.shape, x.shape);
  const float *py = y.AsFloat();
  // Default axes [0,2,3] normalize channel-wise across N.
  EXPECT_NEAR(py[0], -1.0f, 1e-5f);
  EXPECT_NEAR(py[1], -1.0f, 1e-5f);
  EXPECT_NEAR(py[2], 1.0f, 1e-5f);
  EXPECT_NEAR(py[3], 1.0f, 1e-5f);
}

TEST(KernelClass, MeanVarianceNormalizationCustomAxes) {
  const KernelContext ctx{DefaultOpset(13)};
  MeanVarianceNormalization mvn{ctx};
  Tensor x = Tensor::FromFloat("", {2, 2}, {1.0f, 3.0f, 5.0f, 7.0f});
  Tensor y = mvn(x, {1});
  ASSERT_EQ(y.shape, x.shape);
  const float *py = y.AsFloat();
  EXPECT_NEAR(py[0], -1.0f, 1e-5f);
  EXPECT_NEAR(py[1], 1.0f, 1e-5f);
  EXPECT_NEAR(py[2], -1.0f, 1e-5f);
  EXPECT_NEAR(py[3], 1.0f, 1e-5f);
}

TEST(KernelClass, MeanVarianceNormalizationSchemaExpansionPreservesNumericalResults) {
  RegisterAllOnnxOperatorSchemas();
  const auto selected = inliner::FunctionIdSet::Create({{"", "MeanVarianceNormalization"}});
  for (const int opset : {13, 17, 18, 21, 29}) {
    for (const int32_t dtype :
         {TensorProto::FLOAT16, TensorProto::BFLOAT16, TensorProto::FLOAT, TensorProto::DOUBLE}) {
      for (const bool explicit_axes : {false, true}) {
        for (const std::vector<float> &values :
             {std::vector<float>{1, 1, 1, 1}, {1, 3, 5, 7}, {-300, 300, -100, 100}}) {
          SCOPED_TRACE(opset);
          SCOPED_TRACE(dtype);
          SCOPED_TRACE(explicit_axes);
          SCOPED_TRACE(values[0]);
          ModelProto model;
          model.set_ir_version(IR_VERSION);
          model.add_opset("", opset);
          auto &graph = *model.mutable_graph();
          graph.set_name("mvn_expansion");
          auto &input = *graph.add_input();
          input.set_name("X");
          auto &type = *input.mutable_type()->mutable_tensor_type();
          type.set_elem_type(dtype);
          for (const int64_t dim : {2, 2, 1, 1})
            type.mutable_shape()->add_dim()->set_dim_value(dim);
          auto &output = *graph.add_output();
          output.set_name("Y");
          *output.mutable_type() = input.type();
          auto &node = *graph.add_node();
          node.set_op_type("MeanVarianceNormalization");
          node.add_input("X");
          node.add_output("Y");
          if (explicit_axes) {
            auto &axes = *node.add_attribute();
            axes.set_name("axes");
            axes.set_type(AttributeProto::INTS);
            axes.add_ints(1);
          }
          inliner::InlineSelectedFunctions(model, *selected, OpSchemaRegistry::Instance());
          ASSERT_GT(graph.node_size(), 1);
          ASSERT_NO_THROW(checker::check_model(model, true));
          Tensor x = dtype == TensorProto::DOUBLE
                         ? Tensor::FromDouble("X", {2, 2, 1, 1},
                                              std::vector<double>(values.begin(), values.end()))
                         : Tensor::FromFloat("X", {2, 2, 1, 1}, values);
          if (core::runtime::IsHalfPrecision(dtype))
            x = core::runtime::DemoteFromFloat32(x, dtype);
          const auto outputs = core::runtime::RunModel(model, {std::move(x)});
          ASSERT_EQ(outputs.size(), 1u);
          EXPECT_EQ(outputs[0].data_type, dtype);
          EXPECT_EQ(outputs[0].shape, (Shape{2, 2, 1, 1}));
          const auto actual = core::runtime::PromoteToFloat32(outputs[0]);
          for (std::size_t index = 0; index < values.size(); ++index) {
            const double other = values[index ^ (explicit_axes ? 1u : 2u)];
            const double difference = static_cast<double>(values[index]) - other;
            const double expected =
                difference / 2 / (std::abs(difference) / 2 + static_cast<double>(1e-9f));
            const double value =
                dtype == TensorProto::DOUBLE ? actual.AsDouble()[index] : actual.AsFloat()[index];
            EXPECT_TRUE(std::isfinite(value));
            const double tolerance = dtype == TensorProto::DOUBLE  ? 1e-12
                                     : dtype == TensorProto::FLOAT ? 1e-6
                                                                   : 1e-3;
            EXPECT_NEAR(value, expected, tolerance);
          }
        }
      }
    }
  }
}

TEST(KernelClass, MeanVarianceNormalization29EpsilonAndEmptyAxes) {
  const KernelContext ctx{DefaultOpset(29)};
  const MeanVarianceNormalization mvn{ctx};
  for (const int32_t dtype :
       {TensorProto::FLOAT16, TensorProto::BFLOAT16, TensorProto::FLOAT, TensorProto::DOUBLE}) {
    SCOPED_TRACE(dtype);
    Tensor x = dtype == TensorProto::DOUBLE ? Tensor::FromDouble("", {2, 2}, {1, 3, 5, 7})
                                            : Tensor::FromFloat("", {2, 2}, {1, 3, 5, 7});
    if (core::runtime::IsHalfPrecision(dtype))
      x = core::runtime::DemoteFromFloat32(x, dtype);
    const Tensor y = mvn(x, {-1}, nullptr, 1.0f);
    EXPECT_EQ(y.data_type, dtype);
    const Tensor actual = core::runtime::PromoteToFloat32(y);
    for (int i = 0; i < 4; ++i) {
      const double value =
          dtype == TensorProto::DOUBLE ? actual.AsDouble()[i] : actual.AsFloat()[i];
      EXPECT_DOUBLE_EQ(value, i % 2 == 0 ? -0.5 : 0.5);
    }
    Tensor in_place = x;
    mvn(in_place, in_place, {-1}, 1.0f);
    ASSERT_EQ(in_place.size_bytes(), y.size_bytes());
    EXPECT_EQ(std::memcmp(in_place.bytes(), y.bytes(), y.size_bytes()), 0);
    const Tensor all_axes = core::runtime::PromoteToFloat32(mvn(x, {}, nullptr, 1.0f));
    const double first =
        dtype == TensorProto::DOUBLE ? all_axes.AsDouble()[0] : all_axes.AsFloat()[0];
    EXPECT_NEAR(first, -3.0 / (std::sqrt(5.0) + 1), 0.005);
    Tensor constant = dtype == TensorProto::DOUBLE ? Tensor::FromDouble("", {2}, {1, 1})
                                                   : Tensor::FromFloat("", {2}, {1, 1});
    if (core::runtime::IsHalfPrecision(dtype))
      constant = core::runtime::DemoteFromFloat32(constant, dtype);
    const Tensor zero = core::runtime::PromoteToFloat32(mvn(constant, {0}));
    EXPECT_DOUBLE_EQ(dtype == TensorProto::DOUBLE ? zero.AsDouble()[0] : zero.AsFloat()[0], 0);
  }
}

TEST(KernelClass, MeanVarianceNormalization29CentersVarianceBeforeSquaring) {
  const MeanVarianceNormalization mvn{KernelContext{DefaultOpset(29)}};
  const Tensor x = Tensor::FromFloat("", {2}, {1000000, 1000002});
  const Tensor y = mvn(x, {0});
  EXPECT_FLOAT_EQ(y.AsFloat()[0], -1);
  EXPECT_FLOAT_EQ(y.AsFloat()[1], 1);
  const Tensor scalar = Tensor::FromFloat("", {}, {3});
  EXPECT_FLOAT_EQ(mvn(scalar, {}).AsFloat()[0], 0);
  const Tensor empty = Tensor::FromFloat("", {0}, {});
  EXPECT_EQ(mvn(empty, {}).element_count(), 0);
  EXPECT_THROW(mvn(empty, {1}), std::invalid_argument);
}

TEST(KernelClass, MeanVarianceNormalization29MatchesExpandedFloatReduction) {
  RegisterAllOnnxOperatorSchemas();
  onnx_kernels::RegisterKernelFunctions();
  const MeanVarianceNormalization mvn{KernelContext{DefaultOpset(29)}};
  const Tensor x = Tensor::FromFloat("X", {3}, {100000000, 100000008, 100000008});
  const Tensor direct = mvn(x, {0});

  ModelProto model;
  model.set_ir_version(IR_VERSION);
  model.add_opset("", 29);
  auto *graph = model.mutable_graph();
  graph->set_name("mvn_float_reduction");
  auto *input = graph->add_input();
  input->set_name("X");
  auto *type = input->mutable_type()->mutable_tensor_type();
  type->set_elem_type(TensorProto::FLOAT);
  type->mutable_shape()->add_dim()->set_dim_value(3);
  auto *output = graph->add_output();
  output->set_name("Y");
  output->mutable_type()->CopyFrom(input->type());
  auto *node = graph->add_node();
  node->set_op_type("MeanVarianceNormalization");
  node->add_input("X");
  node->add_output("Y");
  auto *axes = node->add_attribute();
  axes->set_name("axes");
  axes->set_type(AttributeProto::INTS);
  axes->add_ints(0);
  const auto selected = inliner::FunctionIdSet::Create({{"", "MeanVarianceNormalization"}});
  inliner::InlineSelectedFunctions(model, *selected, OpSchemaRegistry::Instance());
  const auto expanded = core::runtime::RunModel(model, {x});
  ASSERT_EQ(expanded.size(), 1u);
  ASSERT_EQ(expanded[0].element_count(), 3);
  for (int64_t i = 0; i < 3; ++i)
    EXPECT_NEAR(direct.AsFloat()[i], expanded[0].AsFloat()[i], 1e-6f);
  EXPECT_FLOAT_EQ(direct.AsFloat()[0], 0.0f);
  EXPECT_NEAR(direct.AsFloat()[1], 1.2247449f, 1e-6f);
  EXPECT_NEAR(direct.AsFloat()[2], 1.2247449f, 1e-6f);
}

TEST(KernelClass, MeanVarianceNormalization29RepairsFiniteReductionOverflow) {
  RegisterAllOnnxOperatorSchemas();
  onnx_kernels::RegisterKernelFunctions();
  const MeanVarianceNormalization mvn{KernelContext{DefaultOpset(29)}};
  const auto check = [&](const std::vector<float> &values, float expected) {
    const Tensor x = Tensor::FromFloat("X", {static_cast<int64_t>(values.size())}, values);
    const Tensor direct = mvn(x, {0});

    ModelProto model;
    model.set_ir_version(IR_VERSION);
    model.add_opset("", 29);
    auto *graph = model.mutable_graph();
    graph->set_name("mvn_float_overflow");
    auto *input = graph->add_input();
    input->set_name("X");
    auto *type = input->mutable_type()->mutable_tensor_type();
    type->set_elem_type(TensorProto::FLOAT);
    type->mutable_shape()->add_dim()->set_dim_value(static_cast<int64_t>(values.size()));
    auto *output = graph->add_output();
    output->set_name("Y");
    output->mutable_type()->CopyFrom(input->type());
    auto *node = graph->add_node();
    node->set_op_type("MeanVarianceNormalization");
    node->add_input("X");
    node->add_output("Y");
    auto *axes = node->add_attribute();
    axes->set_name("axes");
    axes->set_type(AttributeProto::INTS);
    axes->add_ints(0);
    const auto selected = inliner::FunctionIdSet::Create({{"", "MeanVarianceNormalization"}});
    inliner::InlineSelectedFunctions(model, *selected, OpSchemaRegistry::Instance());
    const auto expanded = core::runtime::RunModel(model, {x});
    ASSERT_EQ(expanded.size(), 1u);
    for (int64_t i = 0; i < direct.element_count(); ++i) {
      EXPECT_TRUE(std::isfinite(direct.AsFloat()[i]));
      EXPECT_NEAR(direct.AsFloat()[i], expanded[0].AsFloat()[i], 1e-6f);
      EXPECT_NEAR(std::abs(direct.AsFloat()[i]), expected, 1e-6f);
    }
  };

  check({3e38f, 3e38f}, 0.0f);
  check({1e19f, -1e19f, 1e19f, -1e19f}, 1.0f);
}

TEST(KernelClass, MeanVarianceNormalization29LocalFunctionLinkedEpsilon) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  model.add_opset("", 29);
  model.add_opset("local", 1);
  auto &graph = *model.mutable_graph();
  graph.set_name("mvn_linked_epsilon");
  graph.add_input()->set_name("X");
  graph.add_output()->set_name("Y");
  auto &call = *graph.add_node();
  call.set_op_type("Normalize");
  call.set_domain("local");
  call.add_input("X");
  call.add_output("Y");
  AddAttribute<float>(call, "outer_epsilon", 1.0f);
  auto &function = *model.add_functions();
  function.set_name("Normalize");
  function.set_domain("local");
  function.add_input("X");
  function.add_output("Y");
  function.add_attribute("outer_epsilon");
  function.add_opset_import()->set_version(29);
  auto &node = *function.add_node();
  node.set_op_type("MeanVarianceNormalization");
  node.add_input("X");
  node.add_output("Y");
  AddAttribute<std::vector<int64_t>>(node, "axes", {});
  auto &epsilon = *node.add_attribute();
  epsilon.set_name("epsilon");
  epsilon.set_type(AttributeProto::FLOAT);
  epsilon.set_ref_attr_name("outer_epsilon");
  for (const int32_t dtype :
       {TensorProto::FLOAT16, TensorProto::BFLOAT16, TensorProto::FLOAT, TensorProto::DOUBLE}) {
    SCOPED_TRACE(dtype);
    Tensor x = dtype == TensorProto::DOUBLE ? Tensor::FromDouble("X", {2}, {1, 3})
                                            : Tensor::FromFloat("X", {2}, {1, 3});
    if (core::runtime::IsHalfPrecision(dtype))
      x = core::runtime::DemoteFromFloat32(x, dtype);
    const auto outputs = core::runtime::RunModel(model, {std::move(x)});
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs[0].data_type, dtype);
    const Tensor actual = core::runtime::PromoteToFloat32(outputs[0]);
    EXPECT_DOUBLE_EQ(dtype == TensorProto::DOUBLE ? actual.AsDouble()[0] : actual.AsFloat()[0],
                     -0.5);
    EXPECT_DOUBLE_EQ(dtype == TensorProto::DOUBLE ? actual.AsDouble()[1] : actual.AsFloat()[1],
                     0.5);
  }
}

TEST(KernelClass, MeanVarianceNormalizationRejectsAxisOutOfRange) {
  const KernelContext ctx{DefaultOpset(13)};
  MeanVarianceNormalization mvn{ctx};
  Tensor x = Tensor::FromFloat("", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  EXPECT_THROW(mvn(x, {2}), std::invalid_argument);
}

TEST(KernelClass, MeanVarianceNormalizationUsesAllocatorForScratchBuffers) {
  // A peak-tracking allocator wraps the pool so the test can observe the
  // maximum number of buffers alive at once during the call. The per-lane
  // statistics buffer must be acquired from the allocator, so
  // the peak count exceeds the single allocator-backed output tensor.
  class PeakTrackingAllocator : public core::runtime::RawBufferAllocator {
  public:
    explicit PeakTrackingAllocator(size_t capacity) : pool_(capacity) {}
    core::runtime::RawBuffer *Allocate(size_t n_bytes) override {
      core::runtime::RawBuffer *buf = pool_.Allocate(n_bytes);
      if (pool_.allocated_count() > peak_) {
        peak_ = pool_.allocated_count();
      }
      return buf;
    }
    void Free(core::runtime::RawBuffer *buf) override { pool_.Free(buf); }
    size_t TotalAllocatedSize() const override { return pool_.TotalAllocatedSize(); }
    size_t PeakAllocatedSize() const override { return pool_.PeakAllocatedSize(); }
    void ResetPeak() override { pool_.ResetPeak(); }
    size_t allocated_count() const noexcept { return pool_.allocated_count(); }
    size_t peak() const noexcept { return peak_; }

  private:
    core::runtime::SimpleRawBufferAllocator pool_;
    size_t peak_ = 0;
  };

  const KernelContext ctx{DefaultOpset(13)};
  MeanVarianceNormalization mvn{ctx};
  Tensor x = Tensor::FromFloat("", {2, 2, 1, 1}, {1.0f, 2.0f, 3.0f, 4.0f});

  // Capacity for the peak: 1 result tensor (Y) plus statistics scratch.
  constexpr size_t kAllocatorSlotCapacity = 8;
  PeakTrackingAllocator alloc(kAllocatorSlotCapacity);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &alloc});

  Tensor y = mvn(x, {0, 2, 3}, &rt);

  ASSERT_TRUE(y.has_allocation());
  // Peak includes the allocator-backed result plus statistics scratch.
  EXPECT_GE(alloc.peak(), 2u);
  // All scratch buffers are released; only the returned result remains alive.
  EXPECT_EQ(alloc.allocated_count(), 1u);

  ASSERT_EQ(y.shape, x.shape);
  const float *py = y.AsFloat();
  EXPECT_NEAR(py[0], -1.0f, 1e-5f);
  EXPECT_NEAR(py[1], -1.0f, 1e-5f);
  EXPECT_NEAR(py[2], 1.0f, 1e-5f);
  EXPECT_NEAR(py[3], 1.0f, 1e-5f);
}

TEST(KernelClass, GRUUsesAllocatorForScratchBuffersAndMatchesFallback) {
  // A peak-tracking allocator wraps the pool so the test can observe the
  // maximum number of buffers alive at once during the call. The per-step
  // working/gate scratch buffers (h_prev/h_curr/z_gate/r_gate/h_tilde) must be
  // acquired from the allocator, so the peak count exceeds the two
  // allocator-backed output tensors (Y and Y_h).
  class PeakTrackingAllocator : public core::runtime::RawBufferAllocator {
  public:
    explicit PeakTrackingAllocator(size_t capacity) : pool_(capacity) {}
    core::runtime::RawBuffer *Allocate(size_t n_bytes) override {
      core::runtime::RawBuffer *buf = pool_.Allocate(n_bytes);
      if (pool_.allocated_count() > peak_) {
        peak_ = pool_.allocated_count();
      }
      return buf;
    }
    void Free(core::runtime::RawBuffer *buf) override { pool_.Free(buf); }
    size_t TotalAllocatedSize() const override { return pool_.TotalAllocatedSize(); }
    size_t PeakAllocatedSize() const override { return pool_.PeakAllocatedSize(); }
    void ResetPeak() override { pool_.ResetPeak(); }
    size_t allocated_count() const noexcept { return pool_.allocated_count(); }
    size_t peak() const noexcept { return peak_; }

  private:
    core::runtime::SimpleRawBufferAllocator pool_;
    size_t peak_ = 0;
  };

  const KernelContext ctx{DefaultOpset(14)};
  GRU gru{ctx};

  constexpr int64_t kSeqLength = 2;
  constexpr int64_t kBatch = 3;
  constexpr int64_t kInput = 2;
  constexpr int64_t kHidden = 4;
  constexpr int64_t kNumGates = 3;
  constexpr float kWeightScale = 0.1f;

  std::vector<float> x_data(static_cast<size_t>(kSeqLength * kBatch * kInput));
  for (size_t i = 0; i < x_data.size(); ++i) {
    x_data[i] = static_cast<float>(i + 1);
  }
  std::vector<float> w_data(static_cast<size_t>(kNumGates * kHidden * kInput), kWeightScale);
  std::vector<float> r_data(static_cast<size_t>(kNumGates * kHidden * kHidden), kWeightScale);
  Tensor x = Tensor::FromFloat("", {kSeqLength, kBatch, kInput}, x_data);
  Tensor w = Tensor::FromFloat("", {1, kNumGates * kHidden, kInput}, w_data);
  Tensor r = Tensor::FromFloat("", {1, kNumGates * kHidden, kHidden}, r_data);

  // Baseline: no allocator (falls back to inline std::vector storage).
  auto [y_ref, y_h_ref] = gru(x, w, r);

  // Allocator-backed run: scratch buffers must come from the pool.
  constexpr size_t kAllocatorSlotCapacity = 16;
  PeakTrackingAllocator alloc(kAllocatorSlotCapacity);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &alloc});
  auto [y, y_h] = gru(x, w, r, Tensor{}, Tensor{}, /*linear_before_reset=*/0, /*layout=*/0,
                      /*direction=*/"forward", &rt);

  ASSERT_TRUE(y.has_allocation());
  ASSERT_TRUE(y_h.has_allocation());
  // Peak includes the two allocator-backed outputs plus the scratch buffers.
  EXPECT_GT(alloc.peak(), 2u);
  // All scratch buffers are released; only the two returned results remain.
  EXPECT_EQ(alloc.allocated_count(), 2u);

  ASSERT_EQ(y.shape, y_ref.shape);
  ASSERT_EQ(y_h.shape, y_h_ref.shape);
  ASSERT_EQ(y.element_count(), y_ref.element_count());
  for (int64_t i = 0; i < y.element_count(); ++i) {
    EXPECT_FLOAT_EQ(y.AsFloat()[i], y_ref.AsFloat()[i]);
  }
  for (int64_t i = 0; i < y_h.element_count(); ++i) {
    EXPECT_FLOAT_EQ(y_h.AsFloat()[i], y_h_ref.AsFloat()[i]);
  }
}

TEST(KernelClass, GRULayout1AllocatorMatchesFallback) {
  // ``layout == 1`` permutes the X/Y batch and time axes through
  // allocator-backed scratch tensors; the allocator run must match the
  // inline-storage baseline bit-for-bit.
  const KernelContext ctx{DefaultOpset(14)};
  GRU gru{ctx};

  constexpr int64_t kSeqLength = 2;
  constexpr int64_t kBatch = 3;
  constexpr int64_t kInput = 2;
  constexpr int64_t kHidden = 4;
  constexpr int64_t kNumGates = 3;
  constexpr float kWeightScale = 0.1f;

  // layout=1 X is [batch, seq, input].
  std::vector<float> x_data(static_cast<size_t>(kBatch * kSeqLength * kInput));
  for (size_t i = 0; i < x_data.size(); ++i) {
    x_data[i] = static_cast<float>(i + 1);
  }
  std::vector<float> w_data(static_cast<size_t>(kNumGates * kHidden * kInput), kWeightScale);
  std::vector<float> r_data(static_cast<size_t>(kNumGates * kHidden * kHidden), kWeightScale);
  Tensor x = Tensor::FromFloat("", {kBatch, kSeqLength, kInput}, x_data);
  Tensor w = Tensor::FromFloat("", {1, kNumGates * kHidden, kInput}, w_data);
  Tensor r = Tensor::FromFloat("", {1, kNumGates * kHidden, kHidden}, r_data);

  auto [y_ref, y_h_ref] = gru(x, w, r, Tensor{}, Tensor{}, /*linear_before_reset=*/0, /*layout=*/1);

  constexpr size_t kAllocatorSlotCapacity = 16;
  SimpleRawBufferAllocator alloc(kAllocatorSlotCapacity);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &alloc});
  auto [y, y_h] = gru(x, w, r, Tensor{}, Tensor{}, /*linear_before_reset=*/0, /*layout=*/1,
                      /*direction=*/"forward", &rt);

  ASSERT_TRUE(y.has_allocation());
  ASSERT_TRUE(y_h.has_allocation());
  ASSERT_EQ(y.shape, y_ref.shape);
  ASSERT_EQ(y_h.shape, y_h_ref.shape);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{kBatch, kSeqLength, 1, kHidden}));
  ASSERT_EQ(y_h.shape, (std::vector<int64_t>{kBatch, 1, kHidden}));
  ASSERT_EQ(y.element_count(), y_ref.element_count());
  for (int64_t i = 0; i < y.element_count(); ++i) {
    EXPECT_FLOAT_EQ(y.AsFloat()[i], y_ref.AsFloat()[i]);
  }
  for (int64_t i = 0; i < y_h.element_count(); ++i) {
    EXPECT_FLOAT_EQ(y_h.AsFloat()[i], y_h_ref.AsFloat()[i]);
  }
}

TEST(KernelClass, DropoutInferenceModeCopiesInputAndOnesMask) {
  const KernelContext ctx{DefaultOpset(22)};
  Dropout dropout{ctx};
  Tensor x = Tensor::FromFloat("", {2, 3}, {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f});
  Tensor mask("", static_cast<int32_t>(core::runtime::DataType::BOOL), x.shape,
              std::vector<uint8_t>(6, 0));
  Tensor y = dropout(x, /*ratio=*/0.5f, /*training_mode=*/false, mask);
  ASSERT_EQ(y.shape, x.shape);
  ASSERT_EQ(y.data_type, x.data_type);
  for (int i = 0; i < 6; ++i) {
    EXPECT_FLOAT_EQ(y.AsFloat()[i], x.AsFloat()[i]);
    EXPECT_EQ(mask.AsBool()[i], static_cast<uint8_t>(1));
  }
}

TEST(KernelClass, DropoutTrainingModeIsDeterministicForSeed) {
  const KernelContext ctx{DefaultOpset(22)};
  Dropout dropout{ctx};
  Tensor x = Tensor::FromFloat("", {2, 3}, {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f});
  auto y0 = dropout(x, /*ratio=*/0.4f, /*training_mode=*/true, /*seed=*/123);
  auto y1 = dropout(x, /*ratio=*/0.4f, /*training_mode=*/true, /*seed=*/123);
  ASSERT_EQ(y0.first.data, y1.first.data);
  ASSERT_EQ(y0.second.data, y1.second.data);
}

TEST(KernelClass, DropoutRejectsInvalidRatio) {
  const KernelContext ctx{DefaultOpset(22)};
  Dropout dropout{ctx};
  Tensor x = Tensor::FromFloat("", {2}, {1.0f, 2.0f});
  Tensor mask("", static_cast<int32_t>(core::runtime::DataType::BOOL), x.shape,
              std::vector<uint8_t>(2, 0));
  EXPECT_THROW(dropout(x, /*ratio=*/1.0f, /*training_mode=*/true, mask), std::invalid_argument);
}

TEST(KernelClass, InstanceNormalizationHalfPrecisionLargeValues) {
  const KernelContext ctx{DefaultOpset(22)};
  onnx_kernels::kernel::InstanceNormalization kernel{ctx};
  for (bool bfloat : {false, true}) {
    SCOPED_TRACE(bfloat);
    const auto make = bfloat ? core::runtime::MakeBfloat16Tensor : core::runtime::MakeFloat16Tensor;
    const auto encode =
        bfloat ? core::runtime::FloatToBfloat16Bits : core::runtime::FloatToFloat16Bits;
    std::vector<float> values(2 * 2 * 256);
    for (size_t i = 0; i < values.size(); ++i)
      values[i] = static_cast<float>(2 * (i % 256));
    Tensor x = make("", {2, 2, 256}, values, nullptr);
    const Tensor scale = make("", {2}, {1.5f, -0.5f}, nullptr);
    const Tensor bias = make("", {2}, {0.25f, -1.0f}, nullptr);
    const Tensor reference =
        kernel(core::runtime::PromoteToFloat32(x), core::runtime::PromoteToFloat32(scale),
               core::runtime::PromoteToFloat32(bias));
    const Tensor y = kernel(x, scale, bias);
    ASSERT_EQ(y.data_type, x.data_type);
    ASSERT_EQ(y.shape, x.shape);
    const auto *actual = reinterpret_cast<const uint16_t *>(y.bytes());
    for (size_t i = 0; i < values.size(); ++i)
      EXPECT_EQ(actual[i], encode(reference.AsFloat()[i])) << i;
    EXPECT_NE(actual[0], encode(0.0f));

    Tensor output = make("", x.shape, std::vector<float>(values.size(), 0.0f), nullptr);
    kernel(x, scale, bias, output);
    EXPECT_EQ(output.data, y.data);
    kernel(x, scale, bias, x);
    EXPECT_EQ(x.data, y.data);

    const Tensor empty = make("", {1, 2, 0}, {}, nullptr);
    EXPECT_EQ(kernel(empty, scale, bias).shape, empty.shape);
  }
}

TEST(KernelClass, InstanceNormalizationHalfPrecisionRejectsInvalidInputs) {
  const KernelContext ctx{DefaultOpset(22)};
  onnx_kernels::kernel::InstanceNormalization kernel{ctx};
  for (bool bfloat : {false, true}) {
    const auto make = bfloat ? core::runtime::MakeBfloat16Tensor : core::runtime::MakeFloat16Tensor;
    const Tensor x = make("", {1, 1, 2}, {0.0f, 510.0f}, nullptr);
    const Tensor scale = make("", {1}, {1.0f}, nullptr);
    const Tensor bias = make("", {1}, {0.0f}, nullptr);
    const Tensor wrong_type = Tensor::FromFloat("", {1}, {1.0f});
    EXPECT_THROW(kernel(x, wrong_type, bias), std::invalid_argument);
    EXPECT_THROW(kernel(x, scale, wrong_type), std::invalid_argument);
    EXPECT_THROW(kernel(x, make("", {}, {1.0f}, nullptr), bias), std::invalid_argument);
    EXPECT_THROW(kernel(x, scale, make("", {2}, {0.0f, 0.0f}, nullptr)), std::invalid_argument);
    EXPECT_THROW(kernel(scale, scale, bias), std::invalid_argument);
    Tensor output = Tensor::FromFloat("", x.shape, {0.0f, 0.0f});
    EXPECT_THROW(kernel(x, scale, bias, output), std::invalid_argument);
    output = make("", {2}, {0.0f, 0.0f}, nullptr);
    EXPECT_THROW(kernel(x, scale, bias, output), std::invalid_argument);
  }
}

TEST(KernelClass, LRNHalfPrecisionLargeValues) {
  const KernelContext ctx{DefaultOpset(13)};
  const onnx_kernels::kernel::LRN kernel{ctx};
  for (bool bfloat : {false, true}) {
    SCOPED_TRACE(bfloat);
    const auto make = bfloat ? core::runtime::MakeBfloat16Tensor : core::runtime::MakeFloat16Tensor;
    const auto encode =
        bfloat ? core::runtime::FloatToBfloat16Bits : core::runtime::FloatToFloat16Bits;
    const std::vector<float> values(2 * 5 * 2, 300.0f);
    const Tensor x = make("", {2, 5, 2}, values, nullptr);
    for (int64_t size : {1, 2, 5, 8}) {
      SCOPED_TRACE(size);
      const Tensor reference = kernel(core::runtime::PromoteToFloat32(x), size);
      const Tensor y = kernel(x, size);
      ASSERT_EQ(y.data_type, x.data_type);
      ASSERT_EQ(y.shape, x.shape);
      const auto *actual = reinterpret_cast<const uint16_t *>(y.bytes());
      for (size_t i = 0; i < values.size(); ++i) {
        EXPECT_EQ(actual[i], encode(reference.AsFloat()[i])) << i;
        EXPECT_GT(reference.AsFloat()[i], 0.0f);
      }
    }
    EXPECT_THROW(kernel(x, 0), std::invalid_argument);
    EXPECT_THROW(kernel(make("", {1}, {300.0f}, nullptr), 5), std::invalid_argument);
    const Tensor empty = make("", {1, 5, 0}, {}, nullptr);
    EXPECT_EQ(kernel(empty, 5).shape, empty.shape);
  }
}

// ---- RMSNormalization -----------------------------------------------------

TEST(KernelClass, NormalizationHalfPrecisionStashAndPreallocatedOutputs) {
  const KernelContext ctx{DefaultOpset(23)};
  for (bool bfloat : {false, true}) {
    SCOPED_TRACE(bfloat);
    const auto make = bfloat ? core::runtime::MakeBfloat16Tensor : core::runtime::MakeFloat16Tensor;
    const auto encode =
        bfloat ? core::runtime::FloatToBfloat16Bits : core::runtime::FloatToFloat16Bits;
    const auto decode =
        bfloat ? core::runtime::Bfloat16BitsToFloat : core::runtime::Float16BitsToFloat;
    for (int64_t axis : {int64_t{0}, int64_t{-2}}) {
      SCOPED_TRACE(axis);
      Tensor x = make("", {3, 1}, {1.0f, 2.0f, 4.0f}, nullptr);
      Tensor scale = make("", {}, {1.3f}, nullptr);
      Tensor bias = make("", {}, {0.1f}, nullptr);
      const float s = decode(encode(1.3f));
      const float b = decode(encode(0.1f));
      auto [y, mean, inv] = LayerNormalization{ctx}(x, scale, bias, axis, 0.0f);
      ASSERT_EQ(y.data_type, x.data_type);
      ASSERT_EQ(mean.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));
      ASSERT_EQ(inv.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));
      EXPECT_EQ(mean.shape, (std::vector<int64_t>{1, 1}));
      EXPECT_EQ(inv.shape, mean.shape);
      EXPECT_FLOAT_EQ(mean.AsFloat()[0], 7.0f / 3.0f);
      EXPECT_FLOAT_EQ(inv.AsFloat()[0], 1.0f / std::sqrt(14.0f / 9.0f));
      Tensor actual = core::runtime::PromoteToFloat32(y);
      for (int i = 0; i < 3; ++i) {
        const float normalized =
            (static_cast<float>(1 << i) - 7.0f / 3.0f) / std::sqrt(14.0f / 9.0f);
        EXPECT_FLOAT_EQ(actual.AsFloat()[i],
                        decode(encode(decode(encode(decode(encode(normalized)) * s)) + b)));
      }
      LayerNormalization{ctx}(x, scale, bias, x, mean, inv, axis, 0.0f);
      EXPECT_EQ(x.data, y.data);

      x = make("", {3, 1}, {1.0f, 2.0f, 4.0f}, nullptr);
      y = RMSNormalization{ctx}(x, scale, axis, 0.0f);
      actual = core::runtime::PromoteToFloat32(y);
      for (int i = 0; i < 3; ++i) {
        const float normalized = static_cast<float>(1 << i) / std::sqrt(7.0f);
        EXPECT_FLOAT_EQ(actual.AsFloat()[i], decode(encode(decode(encode(normalized)) * s)));
      }
      RMSNormalization{ctx}(x, scale, x, axis, 0.0f);
      EXPECT_EQ(x.data, y.data);
    }
  }
}

TEST(KernelClass, NormalizationHalfPrecisionRejectsMismatchedTypes) {
  const KernelContext ctx{DefaultOpset(23)};
  Tensor x = core::runtime::MakeFloat16Tensor("", {1, 2}, {256.0f, -256.0f});
  Tensor scale = core::runtime::MakeFloat16Scalar("", 1.0f);
  Tensor wrong = Tensor::FromFloat("", {}, {1.0f});
  EXPECT_THROW(LayerNormalization{ctx}(x, wrong, Tensor{}), std::invalid_argument);
  EXPECT_THROW(LayerNormalization{ctx}(x, scale, wrong), std::invalid_argument);
  auto [y, mean, inv] = LayerNormalization{ctx}(x, scale, Tensor{});
  EXPECT_THROW(LayerNormalization{ctx}(x, scale, Tensor{}, wrong, mean, inv),
               std::invalid_argument);
  Tensor half_mean = core::runtime::MakeFloat16Tensor("", {1, 1}, {0.0f});
  EXPECT_THROW(LayerNormalization{ctx}(x, scale, Tensor{}, y, half_mean, inv),
               std::invalid_argument);
  EXPECT_THROW(RMSNormalization{ctx}(x, scale, wrong), std::invalid_argument);
}

TEST(KernelClass, RMSNormalizationOutputHasScaleType) {
  const KernelContext ctx{DefaultOpset(23)};
  const std::vector<float> values{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f};
  const std::vector<float> scales{0.5f, 1.0f, 2.0f};
  const auto expected = [&](size_t i) {
    const size_t row = i / 3;
    float sqsum = 0.0f;
    for (size_t j = 0; j < 3; ++j) {
      sqsum += values[row * 3 + j] * values[row * 3 + j];
    }
    return values[i] / std::sqrt(sqsum / 3.0f + 1e-5f);
  };

  // FLOAT X with a FLOAT16 scale produces FLOAT16, also when Y reuses X's buffer.
  Tensor x = Tensor::FromFloat("", {2, 3}, values);
  Tensor half_scale = core::runtime::MakeFloat16Tensor("", {3}, scales);
  Tensor y = RMSNormalization{ctx}(x, half_scale);
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT16));
  ASSERT_EQ(y.shape, x.shape);
  Tensor actual = core::runtime::PromoteToFloat32(y);
  for (size_t i = 0; i < values.size(); ++i) {
    const float normalized =
        core::runtime::Float16BitsToFloat(core::runtime::FloatToFloat16Bits(expected(i)));
    EXPECT_FLOAT_EQ(actual.AsFloat()[i],
                    core::runtime::Float16BitsToFloat(
                        core::runtime::FloatToFloat16Bits(normalized * scales[i % 3])));
  }
  Tensor aliased = Tensor::Borrow("", static_cast<int32_t>(core::runtime::DataType::FLOAT16),
                                  x.shape, x.bytes(), values.size() * 2);
  RMSNormalization{ctx}(x, half_scale, aliased);
  EXPECT_EQ(std::memcmp(aliased.bytes(), y.bytes(), y.size_bytes()), 0);

  // BFLOAT16 X with a FLOAT scale produces FLOAT.
  Tensor half_x = core::runtime::MakeBfloat16Tensor("", {2, 3}, values);
  Tensor float_scale = Tensor::FromFloat("", {3}, scales);
  y = RMSNormalization{ctx}(half_x, float_scale);
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));
  for (size_t i = 0; i < values.size(); ++i) {
    EXPECT_NEAR(y.AsFloat()[i], expected(i) * scales[i % 3], 1e-5f);
  }
  Tensor wrong = core::runtime::MakeBfloat16Tensor("", {2, 3}, values);
  EXPECT_THROW(RMSNormalization{ctx}(half_x, float_scale, wrong), std::invalid_argument);
}

TEST(KernelClass, RMSNormalizationMatchesHandComputed) {
  const KernelContext ctx{DefaultOpset(23)};
  RMSNormalization rms{ctx};
  Tensor x = Tensor::FromFloat("", {1, 3}, {1.0f, 2.0f, 3.0f});
  Tensor scale = Tensor::FromFloat("", {3}, {1.0f, 1.0f, 1.0f});
  Tensor y = rms(x, scale);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 3}));

  const double mean_square = (1.0 + 4.0 + 9.0) / 3.0;
  const double inv_rms = 1.0 / std::sqrt(mean_square + 1e-5);
  EXPECT_NEAR(y.AsFloat()[0], static_cast<float>(1.0 * inv_rms), 1e-6);
  EXPECT_NEAR(y.AsFloat()[1], static_cast<float>(2.0 * inv_rms), 1e-6);
  EXPECT_NEAR(y.AsFloat()[2], static_cast<float>(3.0 * inv_rms), 1e-6);
}

TEST(KernelClass, RMSNormalizationUsesAllocatorForScratchBuffers) {
  // A peak-tracking allocator wraps the pool so the test can observe the
  // maximum number of buffers alive at once during the call. The broadcast
  // resolution scratch buffers (scale_index/scale_strides/coord) must be
  // acquired from the allocator, so the peak count exceeds the single
  // allocator-backed result tensor.
  class PeakTrackingAllocator : public core::runtime::RawBufferAllocator {
  public:
    explicit PeakTrackingAllocator(size_t capacity) : pool_(capacity) {}
    core::runtime::RawBuffer *Allocate(size_t n_bytes) override {
      core::runtime::RawBuffer *buf = pool_.Allocate(n_bytes);
      if (pool_.allocated_count() > peak_) {
        peak_ = pool_.allocated_count();
      }
      return buf;
    }
    void Free(core::runtime::RawBuffer *buf) override { pool_.Free(buf); }
    size_t TotalAllocatedSize() const override { return pool_.TotalAllocatedSize(); }
    size_t PeakAllocatedSize() const override { return pool_.PeakAllocatedSize(); }
    void ResetPeak() override { pool_.ResetPeak(); }
    size_t allocated_count() const noexcept { return pool_.allocated_count(); }
    size_t peak() const noexcept { return peak_; }

  private:
    core::runtime::SimpleRawBufferAllocator pool_;
    size_t peak_ = 0;
  };

  const KernelContext ctx{DefaultOpset(23)};
  RMSNormalization rms{ctx};
  Tensor x = Tensor::FromFloat("", {2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor scale = Tensor::FromFloat("", {3}, {1.0f, 1.0f, 1.0f});

  // Capacity for the peak: 1 result tensor plus 3 scratch buffers
  // (scale_index/scale_strides/coord), with a little headroom.
  constexpr size_t kAllocatorSlotCapacity = 8;
  PeakTrackingAllocator alloc(kAllocatorSlotCapacity);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &alloc});

  Tensor y = rms(x, scale, -1, 1e-5f, &rt);

  ASSERT_TRUE(y.has_allocation());
  // Peak includes the allocator-backed result plus the 3 scratch buffers.
  EXPECT_GE(alloc.peak(), 4u);
  // All scratch buffers are released; only the returned result remains alive.
  EXPECT_EQ(alloc.allocated_count(), 1u);
}

TEST(KernelClass, LSTMUsesAllocatorForScratchBuffers) {
  // A peak-tracking allocator wraps the pool so the test can observe the
  // maximum number of buffers alive at once during the call. The per-gate
  // bias/peephole/state/accumulator scratch buffers must be acquired from the
  // allocator, so the peak count far exceeds the two allocator-backed result
  // tensors (Y and Y_h).
  class PeakTrackingAllocator : public core::runtime::RawBufferAllocator {
  public:
    explicit PeakTrackingAllocator(size_t capacity) : pool_(capacity) {}
    core::runtime::RawBuffer *Allocate(size_t n_bytes) override {
      core::runtime::RawBuffer *buf = pool_.Allocate(n_bytes);
      if (pool_.allocated_count() > peak_) {
        peak_ = pool_.allocated_count();
      }
      return buf;
    }
    void Free(core::runtime::RawBuffer *buf) override { pool_.Free(buf); }
    size_t TotalAllocatedSize() const override { return pool_.TotalAllocatedSize(); }
    size_t PeakAllocatedSize() const override { return pool_.PeakAllocatedSize(); }
    void ResetPeak() override { pool_.ResetPeak(); }
    size_t allocated_count() const noexcept { return pool_.allocated_count(); }
    size_t peak() const noexcept { return peak_; }

  private:
    core::runtime::SimpleRawBufferAllocator pool_;
    size_t peak_ = 0;
  };

  constexpr int64_t kSeqLength = 2;
  constexpr int64_t kBatch = 3;
  constexpr int64_t kInput = 2;
  constexpr int64_t kHidden = 3;
  constexpr int64_t kNumGates = 4;
  constexpr float kWeightScale = 0.1f;

  const KernelContext ctx{DefaultOpset(22)};
  LSTM lstm{ctx};
  Tensor x =
      Tensor::FromFloat("", {kSeqLength, kBatch, kInput}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  std::vector<float> w_data(static_cast<size_t>(kNumGates * kHidden * kInput), kWeightScale);
  std::vector<float> r_data(static_cast<size_t>(kNumGates * kHidden * kHidden), kWeightScale);
  Tensor w = Tensor::FromFloat("", {1, kNumGates * kHidden, kInput}, w_data);
  Tensor r = Tensor::FromFloat("", {1, kNumGates * kHidden, kHidden}, r_data);

  // Reference result computed without an allocator (inline std::vector storage).
  auto [y_ref, y_h_ref, y_c_ref] = lstm(x, w, r);
  (void)y_c_ref;

  // Capacity for the peak: 2 result tensors plus the per-gate scratch buffers
  // (4 bias + 3 peephole + 4 state + 4 accumulator), with headroom.
  constexpr size_t kAllocatorSlotCapacity = 32;
  PeakTrackingAllocator alloc(kAllocatorSlotCapacity);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &alloc});

  auto [y, y_h, y_c] = lstm(x, w, r, Tensor{}, Tensor{}, Tensor{}, Tensor{},
                            /*layout=*/0, /*direction=*/"forward", &rt);

  // All three outputs are drawn from the runtime allocator.
  ASSERT_TRUE(y.has_allocation());
  ASSERT_TRUE(y_h.has_allocation());
  ASSERT_TRUE(y_c.has_allocation());
  // The peak far exceeds the three outputs because every scratch buffer is
  // allocator-backed too.
  EXPECT_GE(alloc.peak(), 10u);
  // All scratch buffers are released; only the three returned results remain
  // (Y, Y_h, Y_c).
  EXPECT_EQ(alloc.allocated_count(), 3u);

  // The allocator-backed run must match the inline reference bit-for-bit.
  ASSERT_EQ(y.element_count(), y_ref.element_count());
  for (int64_t i = 0; i < y.element_count(); ++i) {
    EXPECT_FLOAT_EQ(y.AsFloat()[i], y_ref.AsFloat()[i]);
  }
  ASSERT_EQ(y_h.element_count(), y_h_ref.element_count());
  for (int64_t i = 0; i < y_h.element_count(); ++i) {
    EXPECT_FLOAT_EQ(y_h.AsFloat()[i], y_h_ref.AsFloat()[i]);
  }
}

TEST(KernelClass, LSTMLayout1AllocatorMatchesFallback) {
  // ``layout == 1`` permutes the X/Y batch and time axes and reshapes the
  // initial/final states through allocator-backed scratch tensors; the
  // allocator run must match the inline-storage baseline bit-for-bit.
  constexpr int64_t kSeqLength = 2;
  constexpr int64_t kBatch = 3;
  constexpr int64_t kInput = 2;
  constexpr int64_t kHidden = 3;
  constexpr int64_t kNumGates = 4;
  constexpr float kWeightScale = 0.1f;

  const KernelContext ctx{DefaultOpset(22)};
  LSTM lstm{ctx};

  // layout=1 X is [batch, seq, input]; initial states are
  // [batch, num_directions=1, hidden].
  std::vector<float> x_data(static_cast<size_t>(kBatch * kSeqLength * kInput));
  for (size_t i = 0; i < x_data.size(); ++i) {
    x_data[i] = static_cast<float>(i + 1);
  }
  std::vector<float> w_data(static_cast<size_t>(kNumGates * kHidden * kInput), kWeightScale);
  std::vector<float> r_data(static_cast<size_t>(kNumGates * kHidden * kHidden), kWeightScale);
  std::vector<float> init_data(static_cast<size_t>(kBatch * kHidden), 0.2f);
  Tensor x = Tensor::FromFloat("", {kBatch, kSeqLength, kInput}, x_data);
  Tensor w = Tensor::FromFloat("", {1, kNumGates * kHidden, kInput}, w_data);
  Tensor r = Tensor::FromFloat("", {1, kNumGates * kHidden, kHidden}, r_data);
  Tensor initial_h = Tensor::FromFloat("", {kBatch, 1, kHidden}, init_data);
  Tensor initial_c = Tensor::FromFloat("", {kBatch, 1, kHidden}, init_data);

  // Reference result computed without an allocator (inline std::vector storage).
  auto [y_ref, y_h_ref, y_c_ref] =
      lstm(x, w, r, Tensor{}, initial_h, initial_c, Tensor{}, /*layout=*/1);
  (void)y_c_ref;

  constexpr size_t kAllocatorSlotCapacity = 32;
  SimpleRawBufferAllocator alloc(kAllocatorSlotCapacity);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &alloc});
  auto [y, y_h, y_c] = lstm(x, w, r, Tensor{}, initial_h, initial_c, Tensor{},
                            /*layout=*/1, /*direction=*/"forward", &rt);
  (void)y_c;

  ASSERT_TRUE(y.has_allocation());
  ASSERT_TRUE(y_h.has_allocation());
  ASSERT_EQ(y.shape, y_ref.shape);
  ASSERT_EQ(y_h.shape, y_h_ref.shape);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{kBatch, kSeqLength, 1, kHidden}));
  ASSERT_EQ(y_h.shape, (std::vector<int64_t>{kBatch, 1, kHidden}));
  ASSERT_EQ(y.element_count(), y_ref.element_count());
  for (int64_t i = 0; i < y.element_count(); ++i) {
    EXPECT_FLOAT_EQ(y.AsFloat()[i], y_ref.AsFloat()[i]);
  }
  for (int64_t i = 0; i < y_h.element_count(); ++i) {
    EXPECT_FLOAT_EQ(y_h.AsFloat()[i], y_h_ref.AsFloat()[i]);
  }
}

namespace {

KernelContext AttentionKernelContext() { return KernelContext(DefaultOpset(23)); }

Tensor AttentionTensor(const Shape &shape, const std::vector<float> &values, int32_t dtype) {
  if (dtype == DataType::FLOAT16)
    return core::runtime::MakeFloat16Tensor("", shape, values);
  if (dtype == DataType::BFLOAT16)
    return core::runtime::MakeBfloat16Tensor("", shape, values);
  return Tensor::FromFloat("", shape, values);
}

Tensor AttentionTensor(const Shape &shape, float value, int32_t dtype) {
  return AttentionTensor(shape, std::vector<float>(static_cast<size_t>(shape.product()), value),
                         dtype);
}

core::symbolic::SymShape AttentionShape(const Tensor &tensor) {
  core::symbolic::SymShape shape;
  for (int64_t dim : tensor.shape)
    shape.PushBack(core::symbolic::SymDim(dim));
  return shape;
}

} // namespace

TEST(KernelClass, AttentionMatchesHandComputedSingleHead) {
  // batch=1, heads=1, q_len=1, k_len=2, head_size=2, v_head_size=2,
  // default scale = 1/sqrt(head_size) = 1/sqrt(2).
  const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  const Tensor Y = attention(Q, K, V);
  ASSERT_EQ(Y.shape, (std::vector<int64_t>{1, 1, 1, 2}));

  const double s = 1.0 / std::sqrt(2.0);
  const double e0 = std::exp(s);
  const double e1 = 1.0;
  const double p0 = e0 / (e0 + e1);
  const double p1 = e1 / (e0 + e1);
  EXPECT_NEAR(Y.AsFloat()[0], static_cast<float>(p0 * 1.0 + p1 * 3.0), 1e-6);
  EXPECT_NEAR(Y.AsFloat()[1], static_cast<float>(p0 * 2.0 + p1 * 4.0), 1e-6);
}

TEST(KernelClass, AttentionUsesAllocatorForScratchBuffers) {
  // A peak-tracking allocator wraps the pool so the test can observe the
  // maximum number of buffers alive at once during the call. The scratch
  // score buffer must be acquired from the allocator, so the
  // peak count exceeds the number of allocator-backed result tensors alone.
  class PeakTrackingAllocator : public core::runtime::RawBufferAllocator {
  public:
    explicit PeakTrackingAllocator(size_t capacity) : pool_(capacity) {}
    core::runtime::RawBuffer *Allocate(size_t n_bytes) override {
      core::runtime::RawBuffer *buf = pool_.Allocate(n_bytes);
      if (pool_.allocated_count() > peak_) {
        peak_ = pool_.allocated_count();
      }
      return buf;
    }
    void Free(core::runtime::RawBuffer *buf) override { pool_.Free(buf); }
    size_t TotalAllocatedSize() const override { return pool_.TotalAllocatedSize(); }
    size_t PeakAllocatedSize() const override { return pool_.PeakAllocatedSize(); }
    void ResetPeak() override { pool_.ResetPeak(); }
    size_t allocated_count() const noexcept { return pool_.allocated_count(); }
    size_t peak() const noexcept { return peak_; }

  private:
    core::runtime::SimpleRawBufferAllocator pool_;
    size_t peak_ = 0;
  };

  const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});

  // Two result tensors and one reusable FLOAT32 score buffer.
  constexpr size_t kAllocatorSlotCapacity = 8;
  PeakTrackingAllocator alloc(kAllocatorSlotCapacity);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &alloc});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  Attention::Attributes attrs;
  Attention::Result r = attention(Q, K, V, attrs, nullptr, nullptr, nullptr, nullptr, &rt);

  ASSERT_TRUE(r.Y.has_allocation());
  ASSERT_TRUE(r.qk_matmul_output.has_allocation());
  EXPECT_EQ(alloc.peak(), 3u);
  // All scratch buffers are released; only the returned results remain alive.
  EXPECT_EQ(alloc.allocated_count(), 2u);

  const double s = 1.0 / std::sqrt(2.0);
  const double e0 = std::exp(s);
  const double e1 = 1.0;
  const double p0 = e0 / (e0 + e1);
  const double p1 = e1 / (e0 + e1);
  EXPECT_NEAR(r.Y.AsFloat()[0], static_cast<float>(p0 * 1.0 + p1 * 3.0), 1e-6);
  EXPECT_NEAR(r.Y.AsFloat()[1], static_cast<float>(p0 * 2.0 + p1 * 4.0), 1e-6);
}

TEST(KernelClass, AttentionRetriesFiniteOverflowWithoutAdditionalScratch) {
  for (int32_t dtype : {DataType::FLOAT, DataType::FLOAT16, DataType::BFLOAT16}) {
    const float magnitude = dtype == DataType::FLOAT16 ? 65504.0f : 1e20f;
    const Tensor q = AttentionTensor({1, 1, 1, 2}, {magnitude, magnitude}, dtype);
    const Tensor k = AttentionTensor({1, 1, 2, 2}, {magnitude, -magnitude, 0.0f, 0.0f}, dtype);
    const Tensor v = AttentionTensor({1, 1, 2, 1}, {2.0f, 4.0f}, dtype);
    for (float softcap : {0.0f, 1.0f}) {
      for (int mode = 0; mode < 4; ++mode) {
        SCOPED_TRACE(testing::Message() << dtype << "," << softcap << "," << mode);
        NodeProto node;
        node.set_op_type("Attention");
        for (const auto *name : {"q", "k", "v"})
          node.add_input(name);
        for (const auto *name : {"y", "", "", "qk"})
          node.add_output(name);
        SimpleRawBufferAllocator execution_alloc(32), io_alloc(8);
        RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                               .io_allocator = &io_alloc});
        rt.set_output_slot_io_roles({true, true, true, true});
        Attention attention{AttentionKernelContext()};
        attention.set_node(node);
        Attention::Attributes attrs;
        attrs.has_scale = true;
        attrs.scale = 1.0f;
        attrs.softcap = softcap;
        attrs.qk_matmul_output_mode = mode;
        const auto result = attention(q, k, v, attrs, nullptr, nullptr, nullptr, nullptr, &rt);
        const auto y = core::runtime::PromoteToFloat32(result.Y);
        const auto qk = core::runtime::PromoteToFloat32(result.qk_matmul_output);
        EXPECT_FLOAT_EQ(y.AsFloat()[0], 3.0f);
        EXPECT_FLOAT_EQ(qk.AsFloat()[0], mode == 3 ? 0.5f : 0.0f);
        EXPECT_FLOAT_EQ(qk.AsFloat()[1], mode == 3 ? 0.5f : 0.0f);
        const auto estimate = onnx_kernels::kernel::ComputePeakMemoryAttention(
            core::symbolic::Device::kCPU, node,
            {AttentionShape(q), AttentionShape(k), AttentionShape(v)});
        EXPECT_LE(execution_alloc.PeakAllocatedSize(),
                  static_cast<size_t>(estimate.worst_case.AsInt()));
        if (dtype == DataType::FLOAT) {
          EXPECT_EQ(execution_alloc.PeakAllocatedSize(), 2 * sizeof(float));
        }
      }
    }
  }
}

TEST(KernelClass, AttentionCentersExtendedScoresBeforeNarrowing) {
  struct Case {
    std::vector<float> q, k, mask;
    float scale, probability;
  };
  const std::vector<Case> cases = {{{1e20f}, {1e20f, 5e19f}, {}, 1.0f, 1.0f},
                                   {{1e20f}, {-5e19f, -1e20f}, {}, 1.0f, 1.0f},
                                   {{1e20f}, {1e20f, 1e20f}, {}, 1.0f, 0.5f},
                                   {{1e20f}, {1e20f, 5e19f}, {}, 0.0f, 0.5f},
                                   {{3e38f}, {1.0f, 1.0f}, {3e38f, 0.0f}, 1.0f, 1.0f},
                                   {{3e38f}, {-1.0f, -1.0f}, {-3e38f, 0.0f}, 1.0f, 0.0f},
                                   {{3e38f, 3e38f}, {1.0f, 1.0f, 0.0f, 1.0f}, {}, 1.0f, 1.0f},
                                   {{3e38f}, {1.0f, 0.5f}, {}, 2.0f, 1.0f}};
  const Attention attention{AttentionKernelContext()};
  for (size_t index = 0; index < cases.size(); ++index) {
    SCOPED_TRACE(index);
    const auto &test = cases[index];
    const int64_t width = static_cast<int64_t>(test.q.size());
    const Tensor q = Tensor::FromFloat("", {1, 1, 1, width}, test.q);
    const Tensor k = Tensor::FromFloat("", {1, 1, 2, width}, test.k);
    const Tensor v = Tensor::FromFloat("", {1, 1, 2, 1}, {2.0f, 4.0f});
    Tensor mask;
    if (!test.mask.empty())
      mask = Tensor::FromFloat("", {1, 1, 1, 2}, test.mask);
    Attention::Attributes attrs;
    attrs.has_scale = true;
    attrs.scale = test.scale;
    attrs.qk_matmul_output_mode = 3;
    const auto result = attention(q, k, v, attrs, test.mask.empty() ? nullptr : &mask);
    EXPECT_FLOAT_EQ(result.qk_matmul_output.AsFloat()[0], test.probability);
    EXPECT_FLOAT_EQ(result.qk_matmul_output.AsFloat()[1], 1.0f - test.probability);
    EXPECT_FLOAT_EQ(result.Y.AsFloat()[0], 4.0f - 2.0f * test.probability);
  }
}

TEST(KernelClass, AttentionKeepsMaximumFiniteValuesWithoutAdditionalScratch) {
  for (bool packed : {false, true}) {
    const Tensor q = Tensor::FromFloat("", packed ? Shape{1, 1, 1} : Shape{1, 1, 1, 1}, {0.0f});
    const Shape kv_shape = packed ? Shape{1, 10, 1} : Shape{1, 1, 10, 1};
    const Tensor k = Tensor::FromFloat("", kv_shape, std::vector<float>(10, 0.0f));
    for (float sign : {-1.0f, 1.0f}) {
      size_t ordinary_peak = 0;
      for (float magnitude : {1.0f, std::numeric_limits<float>::max()}) {
        SCOPED_TRACE(testing::Message() << packed << "," << sign << "," << magnitude);
        const Tensor v = Tensor::FromFloat("", kv_shape, std::vector<float>(10, sign * magnitude));
        SimpleRawBufferAllocator execution_alloc(32), io_alloc(8);
        RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                               .io_allocator = &io_alloc});
        rt.set_output_slot_io_roles({true, true, true, true});
        Attention attention{AttentionKernelContext()};
        Attention::Attributes attrs;
        attrs.has_scale = true;
        attrs.scale = 1.0f;
        attrs.q_num_heads = 1;
        attrs.kv_num_heads = 1;
        attrs.qk_matmul_output_mode = 3;
        const auto result = attention(q, k, v, attrs, nullptr, nullptr, nullptr, nullptr, &rt);
        EXPECT_TRUE(std::isfinite(result.Y.AsFloat()[0]));
        EXPECT_FLOAT_EQ(result.Y.AsFloat()[0], sign * magnitude);
        for (int index = 0; index < 10; ++index)
          EXPECT_FLOAT_EQ(result.qk_matmul_output.AsFloat()[index], 0.1f);
        if (magnitude == 1.0f) {
          ordinary_peak = execution_alloc.PeakAllocatedSize();
        } else {
          EXPECT_EQ(execution_alloc.PeakAllocatedSize(), ordinary_peak);
        }
      }
    }
  }
}

TEST(KernelClass, AttentionValueOverflowRetryPreservesNonFiniteInputs) {
  const Tensor q = Tensor::FromFloat("", {1, 1, 1, 1}, {0.0f});
  const Tensor k = Tensor::FromFloat("", {1, 1, 10, 1}, std::vector<float>(10, 0.0f));
  const Attention attention{AttentionKernelContext()};
  for (float bad : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN()}) {
    const Tensor v = Tensor::FromFloat("", {1, 1, 10, 1}, std::vector<float>(10, bad));
    const float output = attention(q, k, v).AsFloat()[0];
    if (std::isnan(bad)) {
      EXPECT_TRUE(std::isnan(output));
    } else {
      EXPECT_EQ(output, bad);
    }
  }
}

TEST(KernelClass, AttentionOverflowRetryKeepsResidualAfterCancellation) {
  const Tensor q = Tensor::FromFloat("", {1, 1, 1, 3}, {1e20f, 1e20f, 1e-20f});
  const Tensor k = Tensor::FromFloat("", {1, 1, 2, 3}, {1e20f, -1e20f, 1e20f, 0.0f, 0.0f, 0.0f});
  const Tensor v = Tensor::FromFloat("", {1, 1, 2, 1}, {2.0f, 4.0f});
  const Attention attention{AttentionKernelContext()};
  Attention::Attributes attrs;
  attrs.has_scale = true;
  attrs.scale = 1.0f;
  attrs.softcap = 1.0f;
  for (int mode = 0; mode < 4; ++mode) {
    attrs.qk_matmul_output_mode = mode;
    const auto result = attention(q, k, v, attrs);
    const float capped = std::tanh(1.0f);
    const float probability = std::exp(capped) / (std::exp(capped) + 1.0f);
    EXPECT_NEAR(result.Y.AsFloat()[0], 4.0f - 2.0f * probability, 1e-6f);
    EXPECT_NEAR(result.qk_matmul_output.AsFloat()[0],
                mode == 0 ? 1.0f : (mode == 3 ? probability : capped), 1e-6f);
  }
}

TEST(KernelClass, AttentionOverflowRetryAppliesSoftcapBeforeNarrowing) {
  const Tensor q = Tensor::FromFloat("", {1, 1, 1, 1}, {1e20f});
  const Tensor k = Tensor::FromFloat("", {1, 1, 2, 1}, {1e20f, -1e20f});
  const Tensor v = Tensor::FromFloat("", {1, 1, 2, 1}, {2.0f, 4.0f});
  const Attention attention{AttentionKernelContext()};
  Attention::Attributes attrs;
  attrs.has_scale = true;
  attrs.scale = 1.0f;
  for (float softcap : {1e-30f, 1.0f, 3e38f}) {
    SCOPED_TRACE(softcap);
    attrs.softcap = softcap;
    attrs.qk_matmul_output_mode = 1;
    const auto result = attention(q, k, v, attrs);
    EXPECT_FLOAT_EQ(result.qk_matmul_output.AsFloat()[0], softcap);
    EXPECT_FLOAT_EQ(result.qk_matmul_output.AsFloat()[1], -softcap);
    const float probability = 1.0f / (1.0f + std::exp(-2.0f * softcap));
    EXPECT_NEAR(result.Y.AsFloat()[0], 4.0f - 2.0f * probability, 1e-6f);
  }
}

TEST(KernelClass, AttentionOverflowRetryPreservesMasksAndNonFiniteInputs) {
  const float infinity = std::numeric_limits<float>::infinity();
  const Tensor q = Tensor::FromFloat("", {1, 1, 1, 1}, {1e20f});
  const Tensor k = Tensor::FromFloat("", {1, 1, 2, 1}, {1e20f, 1e20f});
  const Tensor v = Tensor::FromFloat("", {1, 1, 2, 1}, {2.0f, 4.0f});
  const Attention attention{AttentionKernelContext()};
  Attention::Attributes attrs;
  attrs.has_scale = true;
  attrs.scale = 1.0f;
  attrs.qk_matmul_output_mode = 3;
  for (bool fully_masked : {false, true}) {
    const Tensor mask =
        Tensor::FromFloat("", {1, 1, 1, 2}, {-infinity, fully_masked ? -infinity : 0.0f});
    const auto result = attention(q, k, v, attrs, &mask);
    EXPECT_FLOAT_EQ(result.Y.AsFloat()[0], fully_masked ? 0.0f : 4.0f);
    EXPECT_FLOAT_EQ(result.qk_matmul_output.AsFloat()[0], 0.0f);
    EXPECT_FLOAT_EQ(result.qk_matmul_output.AsFloat()[1], fully_masked ? 0.0f : 1.0f);
  }
  attrs.is_causal = true;
  EXPECT_FLOAT_EQ(attention(q, k, v, attrs).Y.AsFloat()[0], 2.0f);
  attrs.is_causal = false;
  attrs.right_window_size = 0;
  EXPECT_FLOAT_EQ(attention(q, k, v, attrs).Y.AsFloat()[0], 2.0f);
  attrs.right_window_size = -1;
  const Tensor nonpad = Tensor::FromInt64("", {1}, {1});
  EXPECT_FLOAT_EQ(attention(q, k, v, attrs, nullptr, nullptr, nullptr, &nonpad).Y.AsFloat()[0],
                  2.0f);
  attrs.softcap = 1.0f;
  for (float bad : {std::numeric_limits<float>::quiet_NaN(), infinity, -infinity}) {
    const Tensor nonfinite_q = Tensor::FromFloat("", {1, 1, 1, 1}, {bad});
    const Tensor zero_k = Tensor::FromFloat("", {1, 1, 2, 1}, {1.0f, 0.0f});
    EXPECT_TRUE(std::isnan(attention(nonfinite_q, zero_k, v, attrs).Y.AsFloat()[0]));
    const Tensor mask = Tensor::FromFloat("", {1, 1, 1, 2}, {bad, 0.0f});
    if (bad != -infinity) {
      EXPECT_TRUE(std::isnan(attention(q, k, v, attrs, &mask).Y.AsFloat()[0]));
    }
  }
}

TEST(KernelClass, AttentionHalfPrecisionKeepsOmittedOutputsOutOfIOArena) {
  auto make_float16 = [](const core::runtime::Shape &shape, const std::vector<float> &values) {
    core::runtime::RawByteBuffer bytes(values.size() * sizeof(uint16_t));
    for (size_t i = 0; i < values.size(); ++i) {
      const uint16_t bits = core::runtime::FloatToFloat16Bits(values[i]);
      std::memcpy(bytes.data() + i * sizeof(uint16_t), &bits, sizeof(bits));
    }
    return Tensor::FromRawBytes("", static_cast<int32_t>(core::runtime::DataType::FLOAT16), shape,
                                std::move(bytes));
  };

  const Tensor Q = make_float16({1, 1, 1, 2}, {1.0f, 0.0f});
  const Tensor K = make_float16({1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V = make_float16({1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});

  SimpleRawBufferAllocator execution_alloc(32);
  SimpleRawBufferAllocator io_alloc(8);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                         .io_allocator = &io_alloc});
  rt.set_output_slot_io_roles({true});
  rt.SetActiveAllocator(&io_alloc);

  const Attention attention{AttentionKernelContext()};
  Attention::Attributes attrs;
  Attention::Result r = attention(Q, K, V, attrs, nullptr, nullptr, nullptr, nullptr, &rt);

  EXPECT_EQ(r.Y.allocation_owner(), &io_alloc);
  EXPECT_EQ(r.present_key.data_type, DataType::UNDEFINED);
  EXPECT_EQ(r.present_value.data_type, DataType::UNDEFINED);
  EXPECT_EQ(r.qk_matmul_output.data_type, DataType::UNDEFINED);
  EXPECT_EQ(io_alloc.PeakAllocatedSize(), 2 * sizeof(uint16_t));
}

TEST(KernelClass, AttentionExplicitScaleMatchesDefault) {
  const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  const Tensor Y_default = attention(Q, K, V);
  const Tensor Y_explicit = attention(Q, K, V, 1.0f / std::sqrt(2.0f));
  ASSERT_EQ(Y_default.shape, Y_explicit.shape);
  for (int64_t i = 0; i < Y_default.element_count(); ++i) {
    EXPECT_NEAR(Y_default.AsFloat()[i], Y_explicit.AsFloat()[i], 1e-6);
  }
}

TEST(KernelClass, AttentionWorkspaceBoundCoversLayoutsCachesDtypesAndOptionalOutputs) {
  core::runtime::CpuExecutionPolicy policy;
  policy.num_threads = 2;
  policy.affinity_policy = core::runtime::CpuAffinityPolicy::kNone;
  const auto executor = core::runtime::GlobalCpuExecutorRegistry().Acquire(policy);
  const core::runtime::CpuExecutorScope executor_scope(executor.get());
  for (int32_t dtype : {DataType::FLOAT, DataType::FLOAT16, DataType::BFLOAT16}) {
    for (bool packed : {false, true}) {
      for (bool cache : {false, true}) {
        for (bool optional_outputs : {false, true}) {
          SCOPED_TRACE(testing::Message()
                       << dtype << "," << packed << "," << cache << "," << optional_outputs);
          const auto shape = [packed](int64_t heads, int64_t length, int64_t width) {
            return packed ? Shape{2, length, heads * width} : Shape{2, heads, length, width};
          };
          const Tensor q = AttentionTensor(shape(2, 3, 2), 0.5f, dtype);
          const Tensor k = AttentionTensor(shape(1, 4, 2), 0.25f, dtype);
          const Tensor v = AttentionTensor(shape(1, 4, 3), 1.0f, dtype);
          const Tensor mask = AttentionTensor({1, 1, 3, cache ? 6 : 4}, 0.0f, dtype);
          const Tensor past_key = AttentionTensor({2, 1, 2, 2}, 0.25f, dtype);
          const Tensor past_value = AttentionTensor({2, 1, 2, 3}, 1.0f, dtype);
          NodeProto node;
          node.set_op_type("Attention");
          for (const auto *name : {"q", "k", "v", "mask"})
            node.add_input(name);
          node.add_output("y");
          for (const auto *name : {"present_key", "present_value", "qk"})
            node.add_output(optional_outputs ? name : "");
          for (const auto *name : {"q_num_heads", "kv_num_heads"}) {
            auto *attr = node.add_attribute();
            attr->set_name(name);
            attr->set_type(AttributeProto::INT);
            attr->set_i(std::string(name) == "q_num_heads" ? 2 : 1);
          }
          std::vector<core::symbolic::SymShape> inputs = {AttentionShape(q), AttentionShape(k),
                                                          AttentionShape(v), AttentionShape(mask)};
          if (cache) {
            node.add_input("past_key");
            node.add_input("past_value");
            inputs.push_back(AttentionShape(past_key));
            inputs.push_back(AttentionShape(past_value));
          }
          SimpleRawBufferAllocator execution_alloc(64), io_alloc(16);
          RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                                 .io_allocator = &io_alloc});
          rt.set_output_slot_io_roles({true, true, true, true});
          Attention attention{AttentionKernelContext()};
          attention.set_node(node);
          attention.Configure(
              {attention.TuningKey(dtype), {{"parallel.minimum_elements", int64_t{1}}}});
          Attention::Attributes attrs;
          attrs.q_num_heads = 2;
          attrs.kv_num_heads = 1;
          const auto result = attention(q, k, v, attrs, &mask, cache ? &past_key : nullptr,
                                        cache ? &past_value : nullptr, nullptr, &rt);
          EXPECT_EQ(result.Y.allocation_owner(), &io_alloc);
          EXPECT_EQ(result.qk_matmul_output.data_type,
                    optional_outputs ? dtype : DataType::UNDEFINED);
          const auto estimate = onnx_kernels::kernel::ComputePeakMemoryAttention(
              core::symbolic::Device::kCPU, node, inputs);
          EXPECT_LE(execution_alloc.PeakAllocatedSize(),
                    static_cast<size_t>(estimate.worst_case.AsInt()));
          if (dtype == DataType::FLOAT && !packed && !cache) {
            EXPECT_EQ(execution_alloc.PeakAllocatedSize(), 2 * 4 * sizeof(float));
          }
        }
      }
    }
  }
}

TEST(KernelClass, LinearAttentionWorkspaceBoundCoversRulesDtypesAndOmittedState) {
  core::runtime::CpuExecutionPolicy policy;
  policy.num_threads = 2;
  policy.affinity_policy = core::runtime::CpuAffinityPolicy::kNone;
  const auto executor = core::runtime::GlobalCpuExecutorRegistry().Acquire(policy);
  const core::runtime::CpuExecutorScope executor_scope(executor.get());
  for (int32_t dtype : {DataType::FLOAT, DataType::FLOAT16, DataType::BFLOAT16}) {
    for (const auto *rule : {"linear", "gated", "delta", "gated_delta"}) {
      for (bool state_output : {false, true}) {
        SCOPED_TRACE(testing::Message() << dtype << "," << rule << "," << state_output);
        const Tensor q = AttentionTensor({2, 3, 4}, 0.5f, dtype);
        const Tensor k = AttentionTensor({2, 3, 2}, 0.25f, dtype);
        const Tensor v = AttentionTensor({2, 3, 3}, 1.0f, dtype);
        const Tensor state = AttentionTensor({2, 1, 2, 3}, 0.25f, DataType::FLOAT);
        const Tensor decay = AttentionTensor({2, 3, 2}, -0.5f, dtype);
        const Tensor beta = AttentionTensor({2, 3, 1}, 0.25f, dtype);
        NodeProto node;
        node.set_op_type("LinearAttention");
        for (const auto *name : {"q", "k", "v", "past", "decay", "beta"})
          node.add_input(name);
        node.add_output("y");
        node.add_output(state_output ? "state" : "");
        for (const auto *name : {"q_num_heads", "kv_num_heads"}) {
          auto *attr = node.add_attribute();
          attr->set_name(name);
          attr->set_type(AttributeProto::INT);
          attr->set_i(std::string(name) == "q_num_heads" ? 2 : 1);
        }
        auto *attr = node.add_attribute();
        attr->set_name("update_rule");
        attr->set_type(AttributeProto::STRING);
        attr->set_s(rule);
        const std::vector<core::symbolic::SymShape> inputs = {
            AttentionShape(q),     AttentionShape(k),     AttentionShape(v),
            AttentionShape(state), AttentionShape(decay), AttentionShape(beta)};
        SimpleRawBufferAllocator execution_alloc(64), io_alloc(16);
        RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                               .io_allocator = &io_alloc});
        rt.set_output_slot_io_roles({true, true});
        LinearAttention kernel{KernelContext(DefaultOpset(27))};
        kernel.set_node(node);
        kernel.Configure({kernel.TuningKey(dtype), {{"parallel.minimum_elements", int64_t{1}}}});
        LinearAttention::Attributes attrs;
        attrs.q_num_heads = 2;
        attrs.kv_num_heads = 1;
        attrs.update_rule = rule;
        const auto result = kernel(q, k, v, attrs, &state, &decay, &beta, &rt);
        EXPECT_EQ(result.output.allocation_owner(), &io_alloc);
        EXPECT_EQ(result.present_state.allocation_owner(),
                  state_output ? &io_alloc : &execution_alloc);
        const auto estimate = onnx_kernels::kernel::ComputePeakMemoryLinearAttention(
            core::symbolic::Device::kCPU, node, inputs);
        EXPECT_LE(execution_alloc.PeakAllocatedSize(),
                  static_cast<size_t>(estimate.worst_case.AsInt()));
        if (dtype == DataType::FLOAT) {
          const bool use_beta = std::string(rule) == "delta" || std::string(rule) == "gated_delta";
          EXPECT_EQ(execution_alloc.PeakAllocatedSize(),
                    (state_output ? 0 : state.size_bytes()) +
                        (use_beta ? 2 * 3 * sizeof(float) : 0));
        }
      }
    }
  }
}

TEST(KernelClass, LinearAttentionZeroWidthHeadsNeedExplicitGeometryForWorkspaceBound) {
  const Tensor q = AttentionTensor({1, 1, 0}, 0.0f, DataType::FLOAT16);
  const Tensor k = AttentionTensor({1, 1, 0}, 0.0f, DataType::FLOAT16);
  const Tensor v = AttentionTensor({1, 1, 1}, 1.0f, DataType::FLOAT16);
  const std::vector<core::symbolic::SymShape> inputs = {AttentionShape(q), AttentionShape(k),
                                                        AttentionShape(v)};
  const auto shapes_only =
      onnx_kernels::kernel::ComputePeakMemoryLinearAttention(core::symbolic::Device::kCPU, inputs);
  EXPECT_EQ(shapes_only, core::shapes::UnknownPeakMemory("", "LinearAttention"));
  NodeProto node;
  node.set_op_type("LinearAttention");
  for (const auto *name : {"q", "k", "v"})
    node.add_input(name);
  node.add_output("y");
  node.add_output("state");
  AddAttribute<int64_t>(node, "q_num_heads", 100);
  AddAttribute<int64_t>(node, "kv_num_heads", 1);
  AddAttribute<std::string>(node, "update_rule", "linear");
  SimpleRawBufferAllocator execution_alloc(32), io_alloc(8);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                         .io_allocator = &io_alloc});
  rt.set_output_slot_io_roles({true, true});
  LinearAttention kernel{KernelContext(DefaultOpset(27))};
  kernel.set_node(node);
  LinearAttention::Attributes attrs;
  attrs.q_num_heads = 100;
  attrs.kv_num_heads = 1;
  attrs.update_rule = "linear";
  attrs.has_scale = true;
  attrs.scale = 1.0f;
  const auto result = kernel(q, k, v, attrs, nullptr, nullptr, nullptr, &rt);
  EXPECT_EQ(result.output.shape, (Shape{1, 1, 100}));
  EXPECT_GE(execution_alloc.PeakAllocatedSize(), 100 * sizeof(float));
  const auto estimate = onnx_kernels::kernel::ComputePeakMemoryLinearAttention(
      core::symbolic::Device::kCPU, node, inputs);
  EXPECT_LE(execution_alloc.PeakAllocatedSize(), static_cast<size_t>(estimate.worst_case.AsInt()));
}

TEST(KernelClass, AttentionSupportsGQAHeadSharing) {
  // q_num_heads=2, kv_num_heads=1 (group_size=2). Single key/value position
  // → softmax probability is 1, so every Q head must reproduce V[0] exactly.
  const Tensor Q = Tensor::FromFloat("", {1, 2, 1, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 1, 2}, {0.5f, -0.5f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 1, 2}, {7.0f, -3.0f});

  const KernelContext ctx = AttentionKernelContext();
  Attention attention{ctx};
  attention.Configure(
      {attention.TuningKey(DataType::FLOAT), {{"parallel.minimum_elements", int64_t{1}}}});
  core::runtime::ParallelRegionCollector collector(2);
  core::runtime::ParallelRegionCollectorScope collector_scope(&collector);
  const Tensor Y = attention(Q, K, V);
  ASSERT_EQ(Y.shape, (std::vector<int64_t>{1, 2, 1, 2}));
  for (int64_t h = 0; h < 2; ++h) {
    EXPECT_FLOAT_EQ(Y.AsFloat()[h * 2 + 0], 7.0f);
    EXPECT_FLOAT_EQ(Y.AsFloat()[h * 2 + 1], -3.0f);
  }
  ASSERT_EQ(collector.events().size(), 1u);
  EXPECT_EQ(collector.events()[0].label, "Attention");
  if (core::runtime::ParallelForThreadCount() > 1) {
    EXPECT_GT(collector.events()[0].admitted_threads, 1);
  }
}

TEST(KernelClass, LinearAttentionParallelHeadsPreserveRecurrence) {
  core::runtime::CpuExecutionPolicy policy;
  policy.num_threads = 2;
  policy.affinity_policy = core::runtime::CpuAffinityPolicy::kNone;
  const auto executor = core::runtime::GlobalCpuExecutorRegistry().Acquire(policy);
  const core::runtime::CpuExecutorScope executor_scope(executor.get());
  const KernelContext ctx{DefaultOpset(27)};
  LinearAttention kernel{ctx};
  kernel.Configure(
      {kernel.TuningKey(DataType::FLOAT), {{"parallel.minimum_elements", int64_t{1}}}});
  const Tensor query = Tensor::FromFloat("", {2, 2, 2}, std::vector<float>(8, 1.0f));
  const Tensor key = Tensor::FromFloat("", {2, 2, 2}, std::vector<float>(8, 1.0f));
  const Tensor value = Tensor::FromFloat("", {2, 2, 2}, std::vector<float>(8, 1.0f));
  LinearAttention::Attributes attrs;
  attrs.update_rule = "linear";
  attrs.has_scale = true;
  attrs.scale = 1.0f;
  attrs.q_num_heads = 2;
  attrs.kv_num_heads = 2;

  core::runtime::ParallelRegionCollector collector(2);
  core::runtime::ParallelRegionCollectorScope collector_scope(&collector);
  const LinearAttention::Result result = kernel(query, key, value, attrs);

  EXPECT_EQ(std::vector<float>(result.output.AsFloat(), result.output.AsFloat() + 8),
            (std::vector<float>{1.0f, 1.0f, 2.0f, 2.0f, 1.0f, 1.0f, 2.0f, 2.0f}));
  ASSERT_EQ(collector.events().size(), 2u);
  for (const auto &event : collector.events()) {
    EXPECT_EQ(event.label, "LinearAttention");
    EXPECT_EQ(event.admitted_threads, 2);
  }
}

TEST(KernelClass, LinearAttentionRejectsUnknownRuleBeforeForcedParallelDispatch) {
  const KernelContext ctx{DefaultOpset(27)};
  LinearAttention kernel{ctx};
  kernel.Configure(
      {kernel.TuningKey(DataType::FLOAT), {{"parallel.minimum_elements", int64_t{1}}}});
  const Tensor input = Tensor::FromFloat("", {2, 1, 1}, {1.0f, 1.0f});
  LinearAttention::Attributes attrs;
  attrs.update_rule = "unknown";
  attrs.q_num_heads = 1;
  attrs.kv_num_heads = 1;

  EXPECT_THROW(kernel(input, input, input, attrs), std::invalid_argument);
}

TEST(KernelClass, LinearAttention29HalfTrajectoryDoesNotRoundLiveState) {
  const LinearAttention kernel{KernelContext(DefaultOpset(29))};
  LinearAttention::Attributes attrs;
  attrs.update_rule = "linear";
  attrs.q_num_heads = attrs.kv_num_heads = attrs.v_num_heads = 1;
  const Tensor qk = AttentionTensor({1, 2, 1}, 1.0f, DataType::FLOAT);
  const Tensor v = AttentionTensor({1, 2, 1}, 0.0004f, DataType::FLOAT);
  const Tensor past = AttentionTensor({1, 1, 1, 1}, 1.0f, DataType::FLOAT16);
  SimpleRawBufferAllocator execution_alloc(32), io_alloc(8);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                         .io_allocator = &io_alloc});
  rt.set_output_slot_io_roles({true, true, true});

  const auto result = kernel(qk, qk, v, attrs, &past, nullptr, nullptr, &rt, true);
  ASSERT_EQ(result.states.shape, (Shape{1, 2, 1, 1, 1}));
  EXPECT_EQ(result.states.data_type, DataType::FLOAT16);
  EXPECT_EQ(result.states.allocation_owner(), &io_alloc);
  EXPECT_EQ(result.present_state.data_type, DataType::FLOAT16);
  EXPECT_EQ(result.output.data_type, DataType::FLOAT);
  EXPECT_NEAR(result.output.AsFloat()[1], 1.0008f, 2e-7f);
  EXPECT_EQ(result.states.bytes()[0], past.bytes()[0]);
  EXPECT_EQ(result.states.bytes()[1], past.bytes()[1]);
  EXPECT_EQ(std::memcmp(result.states.bytes() + sizeof(uint16_t), result.present_state.bytes(),
                        sizeof(uint16_t)),
            0);
  EXPECT_NE(std::memcmp(result.states.bytes(), result.present_state.bytes(), sizeof(uint16_t)), 0);
  EXPECT_EQ(kernel(qk, qk, v, attrs, &past).states.size_bytes(), 0u);
}

TEST(KernelClass, LinearAttention29ValidatesCompactGeometryAndRuleInputs) {
  const LinearAttention kernel{KernelContext(DefaultOpset(29))};
  const LinearAttention legacy{KernelContext(DefaultOpset(27))};
  LinearAttention::Attributes attrs;
  attrs.update_rule = "linear";
  attrs.q_num_heads = attrs.kv_num_heads = 2;
  const Tensor qk = AttentionTensor({1, 1, 2}, 1.0f, DataType::FLOAT);
  const Tensor v = AttentionTensor({1, 1, 4}, 1.0f, DataType::FLOAT);
  attrs.v_num_heads = 3;
  EXPECT_THROW(kernel(qk, qk, v, attrs), std::invalid_argument);
  attrs.v_num_heads = 4;
  EXPECT_THROW(legacy(qk, qk, v, attrs), std::invalid_argument);
  attrs.v_num_heads = 0;
  EXPECT_THROW(legacy(qk, qk, v, attrs, nullptr, nullptr, nullptr, nullptr, true),
               std::invalid_argument);
  EXPECT_THROW(kernel(qk, qk, v, attrs, nullptr, &qk), std::invalid_argument);
  EXPECT_NO_THROW(legacy(qk, qk, v, attrs, nullptr, &qk));
}

TEST(KernelClass, AttentionScratchIsBoundedByAvailableParticipants) {
  class RecordingAllocator : public core::runtime::RawBufferAllocator {
  public:
    core::runtime::RawBuffer *Allocate(size_t n_bytes) override {
      requests.push_back(n_bytes);
      return pool.Allocate(n_bytes);
    }
    void Free(core::runtime::RawBuffer *buffer) override { pool.Free(buffer); }
    size_t TotalAllocatedSize() const override { return pool.TotalAllocatedSize(); }
    size_t PeakAllocatedSize() const override { return pool.PeakAllocatedSize(); }
    void ResetPeak() override { pool.ResetPeak(); }

    std::vector<size_t> requests;
    core::runtime::SimpleRawBufferAllocator pool{16};
  };

  const int64_t participants = core::runtime::ParallelForThreadCount();
  const int64_t task_count = participants + 1;
  const int64_t kv_seq_len = 4;
  const Tensor Q =
      Tensor::FromFloat("", {1, task_count, 1, 1}, std::vector<float>(task_count, 0.0f));
  const Tensor K =
      Tensor::FromFloat("", {1, 1, kv_seq_len, 1}, std::vector<float>(kv_seq_len, 0.0f));
  const Tensor V =
      Tensor::FromFloat("", {1, 1, kv_seq_len, 1}, std::vector<float>(kv_seq_len, 1.0f));
  RecordingAllocator allocator;
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &allocator});
  rt.set_output_slot_io_roles({true});
  Attention attention{AttentionKernelContext()};
  attention.Configure(
      {attention.TuningKey(DataType::FLOAT), {{"parallel.minimum_elements", int64_t{1}}}});

  const Attention::Result result =
      attention(Q, K, V, Attention::Attributes{}, nullptr, nullptr, nullptr, nullptr, &rt);
  EXPECT_EQ(result.Y.shape, (Shape{1, task_count, 1, 1}));
  const size_t unbounded_scratch = static_cast<size_t>(task_count * kv_seq_len) * sizeof(float);
  const size_t bounded_scratch = static_cast<size_t>(participants * kv_seq_len) * sizeof(float);
  EXPECT_EQ(std::count(allocator.requests.begin(), allocator.requests.end(), unbounded_scratch), 0);
  EXPECT_EQ(std::count(allocator.requests.begin(), allocator.requests.end(), bounded_scratch), 1);
  EXPECT_EQ(result.qk_matmul_output.data_type, DataType::UNDEFINED);
}

TEST(KernelClass, AttentionCausalMasksFuturePositions) {
  // q_seq=2, kv_seq=2. ``is_causal`` allows row 0 to attend only to col 0,
  // and row 1 to attend to cols 0 and 1. With Q=I row 0 must therefore
  // reproduce V[0] exactly regardless of K[1]/V[1].
  const Tensor Q = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 2, 2}, {10.0f, -10.0f, 100.0f, -100.0f});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  Attention::Attributes attrs;
  attrs.is_causal = true;
  const Tensor Y = attention(Q, K, V, attrs).Y;
  ASSERT_EQ(Y.shape, (std::vector<int64_t>{1, 1, 2, 2}));
  // Row 0 = V[0] exactly (only attends to position 0).
  EXPECT_FLOAT_EQ(Y.AsFloat()[0], 10.0f);
  EXPECT_FLOAT_EQ(Y.AsFloat()[1], -10.0f);
  // Row 1 attends to both; output stays within [V[0], V[1]] bounds.
  EXPECT_GT(Y.AsFloat()[2], 10.0f);
  EXPECT_LT(Y.AsFloat()[2], 100.0f);
  EXPECT_LT(Y.AsFloat()[3], -10.0f);
  EXPECT_GT(Y.AsFloat()[3], -100.0f);
}

TEST(KernelClass, AttentionAppliesBidirectionalWindow) {
  const Tensor Q = Tensor::FromFloat("", {1, 1, 5, 1}, std::vector<float>(5, 0.0f));
  const Tensor K = Tensor::FromFloat("", {1, 1, 5, 1}, std::vector<float>(5, 0.0f));
  const Tensor V = Tensor::FromFloat("", {1, 1, 5, 1}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f});

  const Attention attention{AttentionKernelContext()};
  Attention::Attributes attrs;
  attrs.left_window_size = 1;
  attrs.right_window_size = 2;
  const Tensor Y = attention(Q, K, V, attrs).Y;

  ASSERT_EQ(Y.shape, (std::vector<int64_t>{1, 1, 5, 1}));
  const std::vector<float> expected{1.0f, 1.5f, 2.5f, 3.0f, 3.5f};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(Y.AsFloat()[i], expected[i]);
  }
}

TEST(KernelClass, AttentionRejectsInvalidWindow) {
  const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 1}, {0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 1, 1}, {0.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 1, 1}, {0.0f});
  const Attention attention{AttentionKernelContext()};
  Attention::Attributes attrs;
  attrs.left_window_size = -2;
  EXPECT_THROW(attention(Q, K, V, attrs), std::invalid_argument);
}

TEST(KernelClass, AttentionCausalExternalCacheIsOffsetAware) {
  // External/static KV cache decode (mirrors onnx/onnx#8068): a single query
  // (q_seq=1) attends a 3-key cache with ``nonpad_kv_seqlen=[3]`` and no
  // ``past_key``. The bottom-right causal frontier gives offset = 3 - 1 = 2, so
  // the query attends ALL three keys. Under the previous top-left alignment
  // (offset=0) it would have attended only key 0.
  const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 1}, {0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 3, 1}, {0.0f, 0.0f, 0.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 3, 1}, {3.0f, 30.0f, 300.0f});
  const Tensor nonpad_kv_seqlen = Tensor::FromInt64("", {1}, {3});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  Attention::Attributes attrs;
  attrs.is_causal = true;
  const Tensor Y = attention(Q, K, V, attrs, /*attn_mask=*/nullptr, /*past_key=*/nullptr,
                             /*past_value=*/nullptr, &nonpad_kv_seqlen)
                       .Y;
  ASSERT_EQ(Y.shape, (std::vector<int64_t>{1, 1, 1, 1}));
  // Scores are all zero -> uniform attention over the 3 attended keys.
  EXPECT_FLOAT_EQ(Y.AsFloat()[0], (3.0f + 30.0f + 300.0f) / 3.0f);
}

TEST(KernelClass, AttentionCausalExternalCacheContinuedPrefillIsOffsetAware) {
  // Continued/chunked prefill: q_seq=2 against a 4-key cache with
  // ``nonpad_kv_seqlen=[4]`` and no ``past_key``. offset = 4 - 2 = 2, so query 0
  // attends keys {0,1,2} and query 1 attends keys {0,1,2,3}.
  const Tensor Q = Tensor::FromFloat("", {1, 1, 2, 1}, {0.0f, 0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 4, 1}, {0.0f, 0.0f, 0.0f, 0.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 4, 1}, {1.0f, 2.0f, 4.0f, 8.0f});
  const Tensor nonpad_kv_seqlen = Tensor::FromInt64("", {1}, {4});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  Attention::Attributes attrs;
  attrs.is_causal = true;
  const Tensor Y = attention(Q, K, V, attrs, /*attn_mask=*/nullptr, /*past_key=*/nullptr,
                             /*past_value=*/nullptr, &nonpad_kv_seqlen)
                       .Y;
  ASSERT_EQ(Y.shape, (std::vector<int64_t>{1, 1, 2, 1}));
  // Row 0 -> mean(V[0..2]) ; Row 1 -> mean(V[0..3]).
  EXPECT_FLOAT_EQ(Y.AsFloat()[0], (1.0f + 2.0f + 4.0f) / 3.0f);
  EXPECT_FLOAT_EQ(Y.AsFloat()[1], (1.0f + 2.0f + 4.0f + 8.0f) / 4.0f);
}

TEST(KernelClass, AttentionBoolMaskExcludesFalsePositions) {
  // mask=[true, false] forces softmax to put all weight on position 0,
  // so the output must equal V[0] exactly.
  const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 2, 2}, {5.0f, 7.0f, 11.0f, 13.0f});
  const Tensor mask = Tensor::FromBool("", {1, 1, 1, 2}, {1, 0});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  Attention::Attributes attrs;
  const Tensor Y = attention(Q, K, V, attrs, &mask).Y;
  ASSERT_EQ(Y.shape, (std::vector<int64_t>{1, 1, 1, 2}));
  EXPECT_FLOAT_EQ(Y.AsFloat()[0], 5.0f);
  EXPECT_FLOAT_EQ(Y.AsFloat()[1], 7.0f);
}

TEST(KernelClass, AttentionFloatMaskAddsBias) {
  // A large negative bias on position 1 effectively excludes it, mirroring
  // the BOOL-false case.
  const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 2, 2}, {5.0f, 7.0f, 11.0f, 13.0f});
  const Tensor mask = Tensor::FromFloat("", {1, 1, 1, 2}, {0.0f, -1e9f});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  const Tensor Y = attention(Q, K, V, /*scale=*/1.0f, mask);
  ASSERT_EQ(Y.shape, (std::vector<int64_t>{1, 1, 1, 2}));
  EXPECT_NEAR(Y.AsFloat()[0], 5.0f, 1e-5f);
  EXPECT_NEAR(Y.AsFloat()[1], 7.0f, 1e-5f);
}

TEST(KernelClass, AttentionSoftcapSaturatesExtremeScores) {
  // With huge raw scores ``s`` (here ``scale = 1e3``) the softcap
  // saturates them to ±softcap. The two key positions become
  // [+softcap, -softcap] which is far enough apart for softmax to put
  // ~all weight on position 0, hence Y ≈ V[0].
  const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 1}, {1.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 2, 1}, {1.0f, -1.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 2, 1}, {2.0f, -3.0f});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  Attention::Attributes attrs;
  attrs.has_scale = true;
  attrs.scale = 1e3f;
  attrs.softcap = 1.0f;
  const Tensor Y = attention(Q, K, V, attrs).Y;
  ASSERT_EQ(Y.shape, (std::vector<int64_t>{1, 1, 1, 1}));
  // exp(1)/(exp(1)+exp(-1)) ≈ 0.8808; weighted output ≈ 0.8808*2 + 0.1192*-3.
  const double w0 = std::exp(1.0) / (std::exp(1.0) + std::exp(-1.0));
  const double w1 = 1.0 - w0;
  EXPECT_NEAR(Y.AsFloat()[0], static_cast<float>(w0 * 2.0 + w1 * -3.0), 1e-5f);
}

TEST(KernelClass, AttentionPastKVConcatenatesIntoPresent) {
  // present_key/present_value are the concatenation along axis 2 of past_*
  // and the current K/V.
  const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 1, 2}, {3.0f, 4.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 1, 2}, {30.0f, 40.0f});
  const Tensor past_key = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor past_value = Tensor::FromFloat("", {1, 1, 2, 2}, {10.0f, 11.0f, 12.0f, 13.0f});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  Attention::Attributes attrs;
  auto r = attention(Q, K, V, attrs, /*attn_mask=*/nullptr, &past_key, &past_value);
  ASSERT_EQ(r.present_key.shape, (std::vector<int64_t>{1, 1, 3, 2}));
  ASSERT_EQ(r.present_value.shape, (std::vector<int64_t>{1, 1, 3, 2}));
  // present_key prefix matches past_key.
  for (int64_t i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(r.present_key.AsFloat()[i], past_key.AsFloat()[i]);
    EXPECT_FLOAT_EQ(r.present_value.AsFloat()[i], past_value.AsFloat()[i]);
  }
  // present_key suffix == current K.
  EXPECT_FLOAT_EQ(r.present_key.AsFloat()[4], 3.0f);
  EXPECT_FLOAT_EQ(r.present_key.AsFloat()[5], 4.0f);
  EXPECT_FLOAT_EQ(r.present_value.AsFloat()[4], 30.0f);
  EXPECT_FLOAT_EQ(r.present_value.AsFloat()[5], 40.0f);
  // Y has the expected shape (B, Hq, Lq, Dv).
  EXPECT_EQ(r.Y.shape, (std::vector<int64_t>{1, 1, 1, 2}));
}

TEST(KernelClass, AttentionCacheFunctionalConcatenationReportsEveryCopiedByte) {
  RuntimeContext rt(AttentionKernelContext(), {.events_enabled = true});
  const Attention attention{rt.kernel_ctx()};
  const Tensor current = Tensor::FromFloat("", {1, 1, 1, 2}, {1, 2});
  const Tensor past = Tensor::FromFloat("", {1, 1, 2, 2}, {3, 4, 5, 6});
  const auto result = attention(current, current, current, Attention::Attributes{}, nullptr, &past,
                                &past, nullptr, &rt);
  const auto stats = rt.events();
  EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_allocations), 2u);
  EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_allocated_bytes), 12 * sizeof(float));
  EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_prefix_copied_bytes), 8 * sizeof(float));
  EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_append_copied_bytes), 4 * sizeof(float));
  EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_reuse_count), 0u);
  EXPECT_NE(result.present_key.bytes(), past.bytes());
}

TEST(KernelClass, AttentionEmptyBuffersPreserveShapesAndValues) {
  struct Dimensions {
    int64_t batch, queries, past, current, key_width, value_width;
  };
  const Dimensions cases[] = {
      {2, 2, 0, 2, 2, 2}, {2, 2, 2, 0, 2, 2}, {2, 2, 0, 0, 2, 2}, {2, 0, 2, 2, 2, 2},
      {2, 2, 2, 2, 0, 2}, {2, 2, 2, 2, 2, 0}, {2, 2, 0, 0, 0, 0}, {0, 2, 2, 2, 2, 2},
  };
  const Attention attention{AttentionKernelContext()};
  for (int32_t dtype : {TensorProto::FLOAT, TensorProto::FLOAT16, TensorProto::BFLOAT16}) {
    SCOPED_TRACE(dtype);
    const auto make_tensor = [dtype](const Shape &shape, float value) {
      const size_t count = static_cast<size_t>(shape.product());
      if (count == 0)
        return Tensor::Borrow("", dtype, shape, nullptr, 0);
      const std::vector<float> values(count, value);
      if (dtype == TensorProto::FLOAT16)
        return core::runtime::MakeFloat16Tensor("", shape, values);
      if (dtype == TensorProto::BFLOAT16)
        return core::runtime::MakeBfloat16Tensor("", shape, values);
      return Tensor::FromFloat("", shape, values);
    };
    for (int rank : {3, 4}) {
      SCOPED_TRACE(rank);
      for (const auto &d : cases) {
        SCOPED_TRACE(testing::Message() << d.batch << "," << d.queries << "," << d.past << ","
                                        << d.current << "," << d.key_width << "," << d.value_width);
        const auto input_shape = [rank, &d](int64_t heads, int64_t length, int64_t width) {
          return rank == 4 ? Shape{d.batch, heads, length, width}
                           : Shape{d.batch, length, heads * width};
        };
        const Tensor query = make_tensor(input_shape(4, d.queries, d.key_width), 0);
        const Tensor key = make_tensor(input_shape(2, d.current, d.key_width), 1);
        const Tensor value = make_tensor(input_shape(2, d.current, d.value_width), 3);
        const Tensor past_key = make_tensor({d.batch, 2, d.past, d.key_width}, 2);
        const Tensor past_value = make_tensor({d.batch, 2, d.past, d.value_width}, 5);
        for (const Tensor *tensor : {&query, &key, &value, &past_key, &past_value}) {
          if (tensor->element_count() == 0) {
            ASSERT_EQ(tensor->bytes(), nullptr);
          }
        }
        Attention::Attributes attrs;
        attrs.has_scale = true;
        attrs.scale = 1;
        attrs.q_num_heads = 4;
        attrs.kv_num_heads = 2;
        attrs.qk_matmul_output_mode = 3;
        for (const bool with_context : {false, true}) {
          SCOPED_TRACE(with_context);
          RuntimeContext context(AttentionKernelContext(), {.events_enabled = true});
          const auto result = attention(query, key, value, attrs, nullptr, &past_key, &past_value,
                                        nullptr, with_context ? &context : nullptr);
          const int64_t total = d.past + d.current;
          const Shape expected_y = input_shape(4, d.queries, d.value_width);
          EXPECT_EQ(result.Y.shape, expected_y);
          EXPECT_EQ(result.present_key.shape, (Shape{d.batch, 2, total, d.key_width}));
          EXPECT_EQ(result.present_value.shape, (Shape{d.batch, 2, total, d.value_width}));
          EXPECT_EQ(result.qk_matmul_output.shape, (Shape{d.batch, 4, d.queries, total}));
          for (const Tensor *tensor :
               {&result.Y, &result.present_key, &result.present_value, &result.qk_matmul_output}) {
            EXPECT_EQ(tensor->data_type, dtype);
            EXPECT_EQ(tensor->size_bytes(),
                      static_cast<size_t>(tensor->element_count()) *
                          (dtype == TensorProto::FLOAT ? sizeof(float) : sizeof(uint16_t)));
          }
          const Tensor y = core::runtime::PromoteToFloat32(result.Y);
          const float expected_value =
              total == 0 ? 0 : static_cast<float>(5 * d.past + 3 * d.current) / total;
          for (int64_t i = 0; i < y.element_count(); ++i)
            EXPECT_FLOAT_EQ(y.AsFloat()[i], expected_value);
          const Tensor qk = core::runtime::PromoteToFloat32(result.qk_matmul_output);
          for (int64_t i = 0; i < qk.element_count(); ++i)
            EXPECT_FLOAT_EQ(qk.AsFloat()[i], 1.0f / total);
          const Tensor present_key = core::runtime::PromoteToFloat32(result.present_key);
          const Tensor present_value = core::runtime::PromoteToFloat32(result.present_value);
          for (int64_t bh = 0; bh < d.batch * 2; ++bh)
            for (int64_t i = 0; i < total; ++i) {
              for (int64_t k = 0; k < d.key_width; ++k)
                EXPECT_FLOAT_EQ(present_key.AsFloat()[(bh * total + i) * d.key_width + k],
                                i < d.past ? 2 : 1);
              for (int64_t v = 0; v < d.value_width; ++v)
                EXPECT_FLOAT_EQ(present_value.AsFloat()[(bh * total + i) * d.value_width + v],
                                i < d.past ? 5 : 3);
            }
        }
        if (rank == 4 && (d.batch == 0 || d.queries == 0 || d.value_width == 0)) {
          Tensor output = make_tensor(input_shape(4, d.queries, d.value_width), 0);
          ASSERT_EQ(output.mutable_bytes(), nullptr);
          attention(query, key, value, 1.0f, nullptr, output);
          EXPECT_EQ(output.size_bytes(), 0u);
        }
      }
    }
  }
}

TEST(KernelClass, AttentionCacheRejectsLengthByteOverflowAndInvalidExtent) {
  const Attention attention{AttentionKernelContext()};
  const Tensor current = Tensor::FromFloat("", {1, 1, 1, 2}, {1, 2});
  Tensor invalid = Tensor::FromFloat("", {1, 1, 0, 2}, {});
  invalid.shape[2] = std::numeric_limits<int64_t>::max();
  EXPECT_THROW(
      attention(current, current, current, Attention::Attributes{}, nullptr, &invalid, &invalid),
      std::invalid_argument);
  invalid.shape[2] = std::numeric_limits<int64_t>::max() / 2 - 1;
  EXPECT_THROW(
      attention(current, current, current, Attention::Attributes{}, nullptr, &invalid, &invalid),
      std::invalid_argument);
  invalid.shape[2] = 1;
  EXPECT_THROW(
      attention(current, current, current, Attention::Attributes{}, nullptr, &invalid, &invalid),
      std::invalid_argument);
}

TEST(KernelClass, AttentionCacheStatisticsAggregateConcurrentIndependentChildren) {
  RuntimeContext parent(AttentionKernelContext(), {.events_enabled = true});
  const auto run = [&parent] {
    RuntimeContext child = parent.MakeFunctionContext();
    const Attention attention{child.kernel_ctx()};
    const Tensor current = Tensor::FromFloat("", {1, 1, 1, 2}, {1, 2});
    const Tensor past = Tensor::FromFloat("", {1, 1, 2, 2}, {3, 4, 5, 6});
    for (int i = 0; i < 100; ++i)
      attention(current, current, current, Attention::Attributes{}, nullptr, &past, &past, nullptr,
                &child);
    return child;
  };
  auto first = std::async(std::launch::async, run);
  auto second = std::async(std::launch::async, run);
  auto first_child = first.get();
  auto second_child = second.get();
  EXPECT_EQ(&parent.events(), &first_child.events());
  EXPECT_EQ(&parent.events(), &second_child.events());
  const auto stats = parent.events();
  EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_allocations), 400u);
  EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_allocated_bytes), 200u * 12 * sizeof(float));
  EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_prefix_copied_bytes),
            200u * 8 * sizeof(float));
  EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_append_copied_bytes),
            200u * 4 * sizeof(float));
  EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_reuse_count), 0u);
}

TEST(KernelClass, AttentionQkMatmulOutputModes) {
  // (B=1, H=1, Lq=1, Lk=2, D=Dv=2). scale=2.0 makes the raw scores
  // easy to verify by hand.
  const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor mask = Tensor::FromFloat("", {1, 1, 1, 2}, {0.0f, -0.5f});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};

  // Mode 0: raw QK^T * scale, no bias.
  {
    Attention::Attributes attrs;
    attrs.has_scale = true;
    attrs.scale = 2.0f;
    attrs.qk_matmul_output_mode = 0;
    auto r = attention(Q, K, V, attrs, &mask);
    ASSERT_EQ(r.qk_matmul_output.shape, (std::vector<int64_t>{1, 1, 1, 2}));
    EXPECT_FLOAT_EQ(r.qk_matmul_output.AsFloat()[0], 2.0f); // 1*1*2
    EXPECT_FLOAT_EQ(r.qk_matmul_output.AsFloat()[1], 0.0f); // 1*0*2
  }
  // Mode 1: with softcap applied (before mask). With softcap=0 the
  // kernel skips the tanh and ``qk_matmul_output`` equals the raw
  // pre-mask QK.
  {
    Attention::Attributes attrs;
    attrs.has_scale = true;
    attrs.scale = 2.0f;
    attrs.qk_matmul_output_mode = 1;
    auto r = attention(Q, K, V, attrs, &mask);
    EXPECT_FLOAT_EQ(r.qk_matmul_output.AsFloat()[0], 2.0f);
    EXPECT_FLOAT_EQ(r.qk_matmul_output.AsFloat()[1], 0.0f);
  }
  // Mode 2: includes attention mask and softcap (input to softmax).
  {
    Attention::Attributes attrs;
    attrs.has_scale = true;
    attrs.scale = 2.0f;
    attrs.qk_matmul_output_mode = 2;
    auto r = attention(Q, K, V, attrs, &mask);
    EXPECT_FLOAT_EQ(r.qk_matmul_output.AsFloat()[0], 2.0f + 0.0f);
    EXPECT_FLOAT_EQ(r.qk_matmul_output.AsFloat()[1], 0.0f + -0.5f);
  }
  // Mode 3: softmax probabilities sum to 1.
  {
    Attention::Attributes attrs;
    attrs.has_scale = true;
    attrs.scale = 2.0f;
    attrs.qk_matmul_output_mode = 3;
    auto r = attention(Q, K, V, attrs, &mask);
    const double sum =
        static_cast<double>(r.qk_matmul_output.AsFloat()[0]) + r.qk_matmul_output.AsFloat()[1];
    EXPECT_NEAR(sum, 1.0, 1e-6);
  }
}

TEST(KernelClass, AttentionFullyMaskedRowYieldsZeroOutput) {
  const Tensor Q = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 2, 2}, {5.0f, 7.0f, 11.0f, 13.0f});
  const Tensor mask = Tensor::FromBool("", {1, 1, 2, 2}, {1, 1, 0, 0});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  Attention::Attributes attrs;
  attrs.is_causal = true;
  attrs.qk_matmul_output_mode = 3;
  auto r = attention(Q, K, V, attrs, &mask);

  ASSERT_EQ(r.Y.shape, (std::vector<int64_t>{1, 1, 2, 2}));
  EXPECT_TRUE(std::isfinite(r.Y.AsFloat()[0]));
  EXPECT_TRUE(std::isfinite(r.Y.AsFloat()[1]));
  EXPECT_FLOAT_EQ(r.Y.AsFloat()[2], 0.0f);
  EXPECT_FLOAT_EQ(r.Y.AsFloat()[3], 0.0f);

  // A fully-masked row softmaxes to all-zero probabilities. The mode-3
  // ``qk_matmul_output`` is captured after that guard, so the exposed row is
  // zeroed too (matching the ONNX reference), not left as NaN.
  ASSERT_EQ(r.qk_matmul_output.shape, (std::vector<int64_t>{1, 1, 2, 2}));
  EXPECT_FLOAT_EQ(r.qk_matmul_output.AsFloat()[2], 0.0f);
  EXPECT_FLOAT_EQ(r.qk_matmul_output.AsFloat()[3], 0.0f);
}

TEST(KernelClass, AttentionRank3FusedLayoutRoundTripMatchesRank4) {
  // Same numerical data as the rank-4 case but expressed in the
  // ``(batch, seq, num_heads * head_size)`` fused layout, with
  // ``q_num_heads`` and ``kv_num_heads`` set on the attributes.
  const Tensor Q4 = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
  const Tensor K4 = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V4 = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  const Tensor Q3 = Tensor::FromFloat("", {1, 1, 2}, {1.0f, 0.0f});
  const Tensor K3 = Tensor::FromFloat("", {1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V3 = Tensor::FromFloat("", {1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  const Tensor Y4 = attention(Q4, K4, V4);
  Attention::Attributes attrs;
  attrs.q_num_heads = 1;
  attrs.kv_num_heads = 1;
  const Tensor Y3 = attention(Q3, K3, V3, attrs).Y;

  ASSERT_EQ(Y4.shape, (std::vector<int64_t>{1, 1, 1, 2}));
  ASSERT_EQ(Y3.shape, (std::vector<int64_t>{1, 1, 2}));
  for (int64_t i = 0; i < Y4.element_count(); ++i) {
    EXPECT_NEAR(Y3.AsFloat()[i], Y4.AsFloat()[i], 1e-6);
  }
}

TEST(KernelClass, AttentionInPlaceOverloadWritesIntoOutput) {
  const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  const Tensor expected = attention(Q, K, V, 1.0f / std::sqrt(2.0f));
  Tensor out("", core::runtime::DataType::FLOAT, {1, 1, 1, 2},
             std::vector<uint8_t>(2 * sizeof(float)));
  attention(Q, K, V, 1.0f / std::sqrt(2.0f), /*attn_mask=*/nullptr, out);
  for (int64_t i = 0; i < expected.element_count(); ++i) {
    EXPECT_FLOAT_EQ(out.AsFloat()[i], expected.AsFloat()[i]);
  }

  // Mismatched output shape is rejected.
  Tensor bad_shape("", core::runtime::DataType::FLOAT, {1, 1, 1, 1},
                   std::vector<uint8_t>(sizeof(float)));
  EXPECT_THROW(attention(Q, K, V, 1.0f / std::sqrt(2.0f), /*attn_mask=*/nullptr, bad_shape),
               std::invalid_argument);
  // Non-FLOAT output buffer is rejected.
  Tensor bad_type("", core::runtime::DataType::INT32, {1, 1, 1, 2},
                  std::vector<uint8_t>(2 * sizeof(int32_t)));
  EXPECT_THROW(attention(Q, K, V, 1.0f / std::sqrt(2.0f), /*attn_mask=*/nullptr, bad_type),
               std::invalid_argument);
}

TEST(KernelClass, AttentionRejectsInvalidInputs) {
  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};

  // Mixed ranks across Q/K/V are rejected.
  {
    const Tensor Q3 = Tensor::FromFloat("", {1, 1, 2}, {1.0f, 0.0f});
    const Tensor K4 = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
    const Tensor V4 = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
    Attention::Attributes attrs;
    attrs.q_num_heads = 1;
    attrs.kv_num_heads = 1;
    EXPECT_THROW(attention(Q3, K4, V4, attrs), std::invalid_argument);
  }
  // Non rank-3/4 inputs are rejected.
  {
    const Tensor bad = Tensor::FromFloat("", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    Attention::Attributes attrs;
    EXPECT_THROW(attention(bad, bad, bad, attrs), std::invalid_argument);
  }
  // Non-FLOAT input is rejected.
  {
    Tensor int_Q("", core::runtime::DataType::INT32, {1, 1, 1, 2},
                 std::vector<uint8_t>(2 * sizeof(int32_t)));
    const Tensor K = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
    const Tensor V = Tensor::FromFloat("", {1, 1, 1, 1}, {1.0f});
    EXPECT_THROW(attention(int_Q, K, V), std::invalid_argument);
  }
  // q_num_heads not a multiple of kv_num_heads is rejected.
  {
    const Tensor Q3h = Tensor::FromFloat("", {1, 3, 1, 2}, {1, 0, 0, 1, 1, 1});
    const Tensor K2h = Tensor::FromFloat("", {1, 2, 1, 2}, {1, 0, 0, 1});
    const Tensor V2h = Tensor::FromFloat("", {1, 2, 1, 1}, {1, 1});
    EXPECT_THROW(attention(Q3h, K2h, V2h), std::invalid_argument);
  }
  // Mismatched batch is rejected.
  {
    const Tensor Q1b = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
    const Tensor K2b = Tensor::FromFloat("", {2, 1, 1, 2}, {1, 0, 0, 1});
    const Tensor V2b = Tensor::FromFloat("", {2, 1, 1, 1}, {1, 1});
    EXPECT_THROW(attention(Q1b, K2b, V2b), std::invalid_argument);
  }
  // Mismatched head_size between Q and K is rejected.
  {
    const Tensor Qh2 = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
    const Tensor Kh3 = Tensor::FromFloat("", {1, 1, 1, 3}, {1.0f, 0.0f, 0.0f});
    const Tensor Vh1 = Tensor::FromFloat("", {1, 1, 1, 1}, {1.0f});
    EXPECT_THROW(attention(Qh2, Kh3, Vh1), std::invalid_argument);
  }
  // attn_mask that is not broadcastable is rejected.
  {
    const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
    const Tensor K = Tensor::FromFloat("", {1, 1, 2, 2}, {1, 0, 0, 1});
    const Tensor V = Tensor::FromFloat("", {1, 1, 2, 2}, {1, 2, 3, 4});
    // mask q_seq dim = 2 but actual q_seq_len = 1 and 2 != 1.
    const Tensor bad_mask = Tensor::FromFloat("", {2, 2}, {0.0f, 0.0f, 0.0f, 0.0f});
    Attention::Attributes attrs;
    EXPECT_THROW(attention(Q, K, V, attrs, &bad_mask), std::invalid_argument);
  }
}

TEST(KernelClass, AttentionRejectsInvalidMaskBeforeForcedParallelDispatch) {
  Attention attention{AttentionKernelContext()};
  attention.Configure(
      {attention.TuningKey(DataType::FLOAT), {{"parallel.minimum_elements", int64_t{1}}}});
  const Tensor Q = Tensor::FromFloat("", {1, 2, 1, 1}, {0.0f, 0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 2, 1}, {0.0f, 0.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 2, 1}, {1.0f, 2.0f});
  const Tensor bad_mask = Tensor::FromInt32("", {1, 1, 1, 2}, std::vector<int32_t>{0, 0});

  EXPECT_THROW(
      attention(Q, K, V, Attention::Attributes{}, &bad_mask, nullptr, nullptr, nullptr, nullptr),
      std::invalid_argument);
}

TEST(KernelClass, MaxPool2DDefault) {
  const KernelContext ctx{DefaultOpset(22)};
  MaxPool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 4, 4},
                               {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
                                12.0f, 13.0f, 14.0f, 15.0f, 16.0f});
  Tensor y = pool(x, /*kernel_shape=*/{2, 2});
  const std::vector<int64_t> expected_shape = {1, 1, 3, 3};
  EXPECT_EQ(y.shape, expected_shape);
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 6.0f);
  EXPECT_FLOAT_EQ(py[1], 7.0f);
  EXPECT_FLOAT_EQ(py[2], 8.0f);
  EXPECT_FLOAT_EQ(py[3], 10.0f);
  EXPECT_FLOAT_EQ(py[4], 11.0f);
  EXPECT_FLOAT_EQ(py[5], 12.0f);
  EXPECT_FLOAT_EQ(py[6], 14.0f);
  EXPECT_FLOAT_EQ(py[7], 15.0f);
  EXPECT_FLOAT_EQ(py[8], 16.0f);
}

TEST(KernelClass, MaxPool2DCeil) {
  // mirrors test_maxpool_2d_ceil: kernel (3, 3), stride (2, 2), ceil_mode=1.
  const KernelContext ctx{DefaultOpset(22)};
  MaxPool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 4, 4},
                               {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
                                12.0f, 13.0f, 14.0f, 15.0f, 16.0f});
  Tensor y = pool(x, /*kernel_shape=*/{3, 3}, /*strides=*/{2, 2}, /*pads=*/{},
                  /*ceil_mode=*/true);
  const std::vector<int64_t> expected_shape = {1, 1, 2, 2};
  EXPECT_EQ(y.shape, expected_shape);
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 11.0f);
  EXPECT_FLOAT_EQ(py[1], 12.0f);
  EXPECT_FLOAT_EQ(py[2], 15.0f);
  EXPECT_FLOAT_EQ(py[3], 16.0f);
}

TEST(KernelClass, MaxPool2DDilations) {
  // mirrors test_maxpool_2d_dilations: kernel (2, 2), dilations (2, 2).
  const KernelContext ctx{DefaultOpset(22)};
  MaxPool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 4, 4},
                               {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
                                12.0f, 13.0f, 14.0f, 15.0f, 16.0f});
  Tensor y = pool(x, /*kernel_shape=*/{2, 2}, /*strides=*/{1, 1}, /*pads=*/{},
                  /*ceil_mode=*/false, /*dilations=*/{2, 2});
  const std::vector<int64_t> expected_shape = {1, 1, 2, 2};
  EXPECT_EQ(y.shape, expected_shape);
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 11.0f);
  EXPECT_FLOAT_EQ(py[1], 12.0f);
  EXPECT_FLOAT_EQ(py[2], 15.0f);
  EXPECT_FLOAT_EQ(py[3], 16.0f);
}

TEST(KernelClass, MaxPoolWithIndices) {
  // mirrors test_maxpool_with_argmax_2d_precomputed_pads.
  const KernelContext ctx{DefaultOpset(22)};
  MaxPool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 5, 5},
                               {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,
                                10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f,
                                19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f, 25.0f});
  auto yz = pool.WithIndices(x, /*kernel_shape=*/{5, 5}, /*strides=*/{1, 1},
                             /*pads=*/{2, 2, 2, 2});
  const Tensor &y = yz.first;
  const Tensor &indices = yz.second;
  const std::vector<int64_t> expected_shape = {1, 1, 5, 5};
  EXPECT_EQ(y.shape, expected_shape);
  EXPECT_EQ(indices.shape, expected_shape);
  ASSERT_EQ(indices.data_type, static_cast<int32_t>(core::runtime::DataType::INT64));
  const float *py = y.AsFloat();
  const int64_t *pi = indices.AsInt64();
  // Top-left: window contains 13, located at flat index 12.
  EXPECT_FLOAT_EQ(py[0], 13.0f);
  EXPECT_EQ(pi[0], 12);
  // Bottom-right: window contains 25 at flat index 24.
  EXPECT_FLOAT_EQ(py[24], 25.0f);
  EXPECT_EQ(pi[24], 24);
}

TEST(KernelClass, MaxPoolWithIndicesColumnMajorStorageOrder) {
  // mirrors test_maxpool_with_argmax_2d_precomputed_strides (storage_order=1).
  const KernelContext ctx{DefaultOpset(22)};
  MaxPool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 5, 5},
                               {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,
                                10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f,
                                19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f, 25.0f});
  auto yz = pool.WithIndices(x, /*kernel_shape=*/{2, 2}, /*strides=*/{2, 2}, /*pads=*/{},
                             /*ceil_mode=*/false, /*dilations=*/{}, /*storage_order=*/1);
  const Tensor &y = yz.first;
  const Tensor &indices = yz.second;
  const std::vector<int64_t> expected_shape = {1, 1, 2, 2};
  EXPECT_EQ(y.shape, expected_shape);
  EXPECT_EQ(indices.shape, expected_shape);
  ASSERT_EQ(indices.data_type, static_cast<int32_t>(core::runtime::DataType::INT64));
  const float *py = y.AsFloat();
  const int64_t *pi = indices.AsInt64();
  const std::vector<float> expected_y = {7.0f, 9.0f, 17.0f, 19.0f};
  // Column-major flat indices into the 5x5 plane: col * height + row.
  const std::vector<int64_t> expected_i = {6, 16, 8, 18};
  for (size_t i = 0; i < expected_y.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected_y[i]);
    EXPECT_EQ(pi[i], expected_i[i]);
  }
}

TEST(KernelClass, MaxPoolRejectsInvalidStorageOrder) {
  const KernelContext ctx{DefaultOpset(22)};
  MaxPool pool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  EXPECT_THROW(pool(x, /*kernel_shape=*/{2, 2}, /*strides=*/{}, /*pads=*/{},
                    /*ceil_mode=*/false, /*dilations=*/{}, /*storage_order=*/2),
               std::invalid_argument);
}

TEST(KernelClass, MaxUnpoolWithoutOutputShape) {
  // mirrors test_maxunpool_export_without_output_shape.
  const KernelContext ctx{DefaultOpset(22)};
  MaxUnpool unpool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor indices = Tensor::FromInt64("", {1, 1, 2, 2}, {5, 7, 13, 15});
  Tensor y = unpool(x, indices, /*kernel_shape=*/{2, 2}, /*strides=*/{2, 2});
  const std::vector<int64_t> expected_shape = {1, 1, 4, 4};
  EXPECT_EQ(y.shape, expected_shape);
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[5], 1.0f);
  EXPECT_FLOAT_EQ(py[7], 2.0f);
  EXPECT_FLOAT_EQ(py[13], 3.0f);
  EXPECT_FLOAT_EQ(py[15], 4.0f);
  for (int i = 0; i < 16; ++i) {
    if (i != 5 && i != 7 && i != 13 && i != 15) {
      EXPECT_FLOAT_EQ(py[i], 0.0f);
    }
  }
}

TEST(KernelClass, MaxUnpoolWithOutputShape) {
  // mirrors test_maxunpool_export_with_output_shape.
  const KernelContext ctx{DefaultOpset(22)};
  MaxUnpool unpool{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 2, 2}, {5.0f, 6.0f, 7.0f, 8.0f});
  Tensor indices = Tensor::FromInt64("", {1, 1, 2, 2}, {6, 8, 16, 18});
  Tensor output_shape = Tensor::FromInt64("", {4}, {1, 1, 5, 5});
  Tensor y = unpool(x, indices, output_shape, /*kernel_shape=*/{2, 2}, /*strides=*/{2, 2});
  const std::vector<int64_t> expected_shape = {1, 1, 5, 5};
  EXPECT_EQ(y.shape, expected_shape);
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[6], 5.0f);
  EXPECT_FLOAT_EQ(py[8], 6.0f);
  EXPECT_FLOAT_EQ(py[16], 7.0f);
  EXPECT_FLOAT_EQ(py[18], 8.0f);
}

namespace {

// Demotes a FLOAT tensor to the requested half-precision dtype (FLOAT16 or
// BFLOAT16). The tensor name is cleared so it can be used directly as a
// kernel input.
Tensor DemoteToHalf(const Tensor &f, int32_t target_dtype) {
  return onnx_kernels::DemoteFromFloat32(f, target_dtype);
}

// Promotes a half-precision tensor to FLOAT and returns the decoded values
// as a std::vector<float>.
std::vector<float> DecodeHalf(const Tensor &t) {
  Tensor f = onnx_kernels::PromoteToFloat32(t);
  const float *p = f.AsFloat();
  return std::vector<float>(p, p + f.element_count());
}

} // namespace

// Verifies that ``kernel::Attention`` accepts FLOAT16 / BFLOAT16 Q, K, V and
// returns a half-precision output whose values match the FLOAT path rounded
// through the same dtype.
TEST(KernelClass, AttentionHalfPrecisionMatchesFloatReference) {
  const Tensor Q = Tensor::FromFloat("", {1, 1, 1, 2}, {1.0f, 0.0f});
  const Tensor K = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  const Tensor V = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});

  const KernelContext ctx = AttentionKernelContext();
  const Attention attention{ctx};
  const Tensor ref = attention(Q, K, V);

  for (int32_t target : {static_cast<int32_t>(core::runtime::DataType::FLOAT16),
                         static_cast<int32_t>(core::runtime::DataType::BFLOAT16)}) {
    const Tensor Qh = DemoteToHalf(Q, target);
    const Tensor Kh = DemoteToHalf(K, target);
    const Tensor Vh = DemoteToHalf(V, target);
    const Tensor Yh = attention(Qh, Kh, Vh);
    ASSERT_EQ(Yh.data_type, target);
    ASSERT_EQ(Yh.shape, ref.shape);
    const std::vector<float> got = DecodeHalf(Yh);
    const float tol =
        target == static_cast<int32_t>(core::runtime::DataType::FLOAT16) ? 1e-2f : 5e-2f;
    for (int64_t i = 0; i < ref.element_count(); ++i) {
      EXPECT_NEAR(got[static_cast<size_t>(i)], ref.AsFloat()[i], tol) << "i=" << i;
    }
  }
}

TEST(KernelClass, AttentionHalfPrecisionCacheConcatenationIsMeasured) {
  const Tensor current = Tensor::FromFloat("", {1, 1, 1, 2}, {1, 2});
  const Tensor past = Tensor::FromFloat("", {1, 1, 2, 2}, {3, 4, 5, 6});
  for (bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    for (int32_t dtype : {core::runtime::DataType::FLOAT16, core::runtime::DataType::BFLOAT16}) {
      RuntimeContext rt(AttentionKernelContext(), {.events_enabled = enabled});
      rt.set_current_node_index(5);
      rt.set_current_subgraph(2, "body");
      const Attention attention{rt.kernel_ctx()};
      const Tensor half_current = DemoteToHalf(current, dtype);
      const Tensor half_past = DemoteToHalf(past, dtype);
      const auto result =
          attention(half_current, half_current, half_current, Attention::Attributes{}, nullptr,
                    &half_past, &half_past, nullptr, &rt);
      const auto expected = attention(half_current, half_current, half_current,
                                      Attention::Attributes{}, nullptr, &half_past, &half_past);
      EXPECT_EQ(result.present_key.data_type, dtype);
      EXPECT_EQ(DecodeHalf(result.Y), DecodeHalf(expected.Y));
      EXPECT_EQ(DecodeHalf(result.present_key), DecodeHalf(expected.present_key));
      EXPECT_EQ(DecodeHalf(result.present_value), DecodeHalf(expected.present_value));
      EXPECT_EQ(rt.events().empty(), !enabled);
      const auto stats = rt.events();
      for (const auto &event : rt.events()) {
        EXPECT_EQ(event.node_index, 5);
        EXPECT_EQ(event.subgraph_node_index, 2);
        EXPECT_EQ(event.subgraph_attr_name, "body");
      }
      EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_allocations), enabled ? 2u : 0u);
      EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_allocated_bytes),
                enabled ? 12 * sizeof(float) : 0u);
      EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_prefix_copied_bytes),
                enabled ? 8 * sizeof(float) : 0u);
      EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_append_copied_bytes),
                enabled ? 4 * sizeof(float) : 0u);
      EXPECT_EQ(StorageTotal(stats, &RuntimeEvent::storage_reuse_count), 0u);
    }
  }
}

// Verifies that ``kernel::RotaryEmbedding`` supports FLOAT16 / BFLOAT16
// inputs and produces a half-precision output that matches the FLOAT path
// rounded through the same dtype.
TEST(KernelClass, RotaryEmbeddingHalfPrecisionMatchesFloatReference) {
  // batch=1, num_heads=1, seq=2, head_size=4, no position_ids, interleaved=false.
  const Tensor X =
      Tensor::FromFloat("", {1, 1, 2, 4}, {1.0f, 0.5f, -0.5f, 0.25f, 0.0f, -1.0f, 2.0f, -2.0f});
  const Tensor cos_cache = Tensor::FromFloat("", {1, 2, 2}, {1.0f, 1.0f, 0.0f, 1.0f});
  const Tensor sin_cache = Tensor::FromFloat("", {1, 2, 2}, {0.0f, 0.0f, 1.0f, 0.0f});

  const KernelContext ctx{DefaultOpset(23)};
  RotaryEmbedding rope{ctx};
  RotaryEmbedding::Attributes attrs;
  const Tensor empty;
  const Tensor ref = rope(X, cos_cache, sin_cache, empty, attrs);

  for (int32_t target : {static_cast<int32_t>(core::runtime::DataType::FLOAT16),
                         static_cast<int32_t>(core::runtime::DataType::BFLOAT16)}) {
    const Tensor Xh = DemoteToHalf(X, target);
    const Tensor cos_h = DemoteToHalf(cos_cache, target);
    const Tensor sin_h = DemoteToHalf(sin_cache, target);
    const Tensor Yh = rope(Xh, cos_h, sin_h, empty, attrs);
    ASSERT_EQ(Yh.data_type, target);
    ASSERT_EQ(Yh.shape, ref.shape);
    const std::vector<float> got = DecodeHalf(Yh);
    const float tol =
        target == static_cast<int32_t>(core::runtime::DataType::FLOAT16) ? 1e-2f : 5e-2f;
    for (int64_t i = 0; i < ref.element_count(); ++i) {
      EXPECT_NEAR(got[static_cast<size_t>(i)], ref.AsFloat()[i], tol) << "i=" << i;
    }
  }
}

} // namespace Test
