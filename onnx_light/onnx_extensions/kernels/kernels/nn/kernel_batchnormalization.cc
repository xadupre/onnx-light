// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/nn/include_nn_kernels.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/kernels/parallel_for.h"
#include "onnx_core/runtime/memory/temporary_buffer.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_extensions/kernels/kernel_run_helpers.h"
#include "onnx_extensions/kernels/kernels/nn/variance_accumulator.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

namespace {

constexpr uint32_t kTuningAbi = 1;
constexpr int64_t kPortableParallelMinimum = core::runtime::kParallelForGrainSize;
constexpr std::array<int32_t, 1> kSupportedElementTypes = {static_cast<int32_t>(DataType::FLOAT)};

int64_t TaskGrain(int64_t minimum_elements, int64_t work_per_task) {
  const int64_t work = std::max<int64_t>(1, work_per_task);
  return std::max<int64_t>(1, minimum_elements / work + (minimum_elements % work != 0));
}

// Validates that ``t`` is a 1-D FLOAT tensor of length ``c`` and returns its
// data pointer. ``role`` identifies the parameter in error messages.
const float *AsFloat1D(const Tensor &t, int64_t c, const char *role) {
  EXT_ENFORCE_INVALID(t.data_type == static_cast<int32_t>(DataType::FLOAT),
                      "kernel::BatchNormalization: ", role, " must be FLOAT.");
  EXT_ENFORCE_INVALID(t.shape.size() == 1u, "kernel::BatchNormalization: ", role,
                      " must be rank 1.");
  EXT_ENFORCE_INVALID(t.shape[0] == c, "kernel::BatchNormalization: ", role,
                      " size must equal X's channel dimension.");
  return t.AsFloat();
}

} // namespace

BatchNormalization::BatchNormalization(const KernelContext &ctx)
    : ParallelTunableKernel(ctx, "BatchNormalization", kSupportedElementTypes,
                            kPortableParallelMinimum, kTuningAbi) {}

ONNX_LIGHT_REGISTER_PARALLEL_TUNING_SCHEMA(BatchNormalization)

Tensor BatchNormalization::operator()(const Tensor &x, const Tensor &scale, const Tensor &bias,
                                      const Tensor &input_mean, const Tensor &input_var,
                                      float epsilon, RuntimeContext *rt) const {
  EXT_ENFORCE_INVALID(x.data_type == static_cast<int32_t>(DataType::FLOAT),
                      "kernel::BatchNormalization: X must be FLOAT.");
  const size_t out_n_bytes = x.size_bytes();
  Tensor out =
      rt ? rt->MakeOutputTensor(0, static_cast<int32_t>(DataType::FLOAT), x.shape, out_n_bytes)
         : MakeOutputTensor(static_cast<int32_t>(DataType::FLOAT), x.shape, out_n_bytes, nullptr);
  (*this)(x, scale, bias, input_mean, input_var, out, epsilon, rt);
  return out;
}

void BatchNormalization::operator()(const Tensor &x, const Tensor &scale, const Tensor &bias,
                                    const Tensor &input_mean, const Tensor &input_var,
                                    Tensor &output, float epsilon, RuntimeContext *rt) const {
  EXT_ENFORCE_INVALID(x.data_type == static_cast<int32_t>(DataType::FLOAT),
                      "kernel::BatchNormalization: X must be FLOAT.");
  EXT_ENFORCE_INVALID(output.data_type == static_cast<int32_t>(DataType::FLOAT),
                      "kernel::BatchNormalization: output must be FLOAT.");
  EXT_ENFORCE_INVALID(!x.shape.empty(), "kernel::BatchNormalization: X must have rank >= 1.");
  EXT_ENFORCE_INVALID(output.shape == x.shape,
                      "kernel::BatchNormalization: output must have the same shape as X.");
  EXT_ENFORCE_INVALID(
      output.size_bytes() == x.size_bytes(),
      "kernel::BatchNormalization: output buffer must have the same byte size as X.");

  // Per the opset 9+ spec, when X is rank 1 it is interpreted as N values
  // with C == 1. Otherwise C is the dim at index 1.
  const int64_t N = x.shape[0];
  const int64_t C = x.shape.size() >= 2u ? x.shape[1] : static_cast<int64_t>(1);

  const float *p_scale = AsFloat1D(scale, C, "scale");
  const float *p_bias = AsFloat1D(bias, C, "B");
  const float *p_mean = AsFloat1D(input_mean, C, "input_mean");
  const float *p_var = AsFloat1D(input_var, C, "input_var");

  // Total elements per channel block (D1 * D2 * ... * Dk) when rank >= 2,
  // and 1 when rank == 1 (each value belongs to the single channel).
  int64_t spatial = 1;
  for (size_t i = 2; i < x.shape.size(); ++i) {
    spatial *= x.shape[i];
  }

  const float *px = x.AsFloat();
  float *py = output.AsFloat();

  // Pre-compute per-channel scales while retaining the centered subtraction:
  // expanding it into an offset loses precision for large input means.
  // Scratch buffers are drawn from the runtime allocator backing ``output``
  // (when it is allocator-backed) and fall back to inline storage otherwise.
  RawBufferAllocator *allocator = rt ? rt->execution_allocator() : nullptr;
  detail::TemporaryTypedBuffer<float> scale_inv_std_buf(static_cast<size_t>(C), allocator,
                                                        "kernel::BatchNormalization scale_inv_std");
  detail::TemporaryTypedBuffer<float> offset_buf(static_cast<size_t>(C), allocator,
                                                 "kernel::BatchNormalization offset");
  float *scale_inv_std = scale_inv_std_buf.data();
  float *offset = offset_buf.data();
  for (int64_t c = 0; c < C; ++c) {
    const float inv_std = 1.0f / std::sqrt(p_var[c] + epsilon);
    scale_inv_std[c] = p_scale[c] * inv_std;
    offset[c] = p_bias[c];
  }

  if (x.shape.size() == 1u) {
    // Rank-1 input: every element is in channel 0.
    const float s = scale_inv_std[0];
    const float o = offset[0];
    ParallelFor(
        N, tuning().parallel_minimum_elements,
        [&](int64_t begin, int64_t end) {
          for (int64_t i = begin; i < end; ++i) {
            py[i] = (px[i] - p_mean[0]) * s + o;
          }
        },
        "BatchNormalization");
    return;
  }

  // Rank >= 2: iterate over (n, c, spatial_idx).
  ParallelFor(
      N * C, TaskGrain(tuning().parallel_minimum_elements, spatial),
      [&](int64_t begin, int64_t end) {
        for (int64_t task = begin; task < end; ++task) {
          const int64_t c = task % C;
          const float s = scale_inv_std[c];
          const float o = offset[c];
          const int64_t base = task * spatial;
          for (int64_t i = 0; i < spatial; ++i) {
            py[base + i] = (px[base + i] - p_mean[c]) * s + o;
          }
        }
      },
      "BatchNormalization");
}

std::tuple<Tensor, Tensor, Tensor>
BatchNormalization::TrainingForward(const Tensor &x, const Tensor &scale, const Tensor &bias,
                                    const Tensor &input_mean, const Tensor &input_var,
                                    float epsilon, float momentum, RuntimeContext *rt) const {
  auto [y, running_mean, running_var, saved_mean, saved_var] =
      TrainingForwardImpl(x, scale, bias, input_mean, input_var, epsilon, momentum, rt, false);
  return {std::move(y), std::move(running_mean), std::move(running_var)};
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>
BatchNormalization::TrainingForwardImpl(const Tensor &x, const Tensor &scale, const Tensor &bias,
                                        const Tensor &input_mean, const Tensor &input_var,
                                        float epsilon, float momentum, RuntimeContext *rt,
                                        bool legacy_outputs) const {
  EXT_ENFORCE_INVALID(x.data_type == static_cast<int32_t>(DataType::FLOAT),
                      "kernel::BatchNormalization: X must be FLOAT.");
  EXT_ENFORCE_INVALID(!x.shape.empty(), "kernel::BatchNormalization: X must have rank >= 1.");

  // Per the opset 9+ spec, when X is rank 1 it is interpreted as N values
  // with C == 1. Otherwise C is the dim at index 1.
  const int64_t N = x.shape[0];
  const int64_t C = x.shape.size() >= 2u ? x.shape[1] : static_cast<int64_t>(1);

  const float *p_in_mean = AsFloat1D(input_mean, C, "input_mean");
  const float *p_in_var = AsFloat1D(input_var, C, "input_var");

  // Number of elements averaged per channel: N * (D1 * ... * Dk).
  int64_t spatial = 1;
  for (size_t i = 2; i < x.shape.size(); ++i) {
    spatial *= x.shape[i];
  }
  const int64_t per_channel = N * spatial;
  EXT_ENFORCE_INVALID(per_channel > 0,
                      "kernel::BatchNormalization: training mode requires X to be non-empty.");

  const float *px = x.AsFloat();

  // Per-channel batch mean and (population) variance, computed over every
  // axis except the channel axis, matching the ONNX reference. The batch
  // statistics are written straight into the allocator-backed result tensors
  // so no extra scratch storage is required.
  const size_t stats_bytes = static_cast<size_t>(C) * sizeof(float);
  const int32_t dtype = static_cast<int32_t>(DataType::FLOAT);
  const auto make_stat = [&](int slot) {
    if (rt == nullptr) {
      return MakeOutputTensor(dtype, {C}, stats_bytes, nullptr);
    }
    const auto &roles = rt->output_slot_io_roles();
    const bool is_output =
        legacy_outputs ? !node_->output(slot).empty()
                       : slot < 3 && (roles.empty() || static_cast<size_t>(slot) < roles.size());
    return is_output ? rt->MakeOutputTensor(slot, dtype, {C}, stats_bytes)
                     : rt->MakeTemporaryTensor(dtype, {C}, stats_bytes);
  };
  Tensor saved_mean_t = make_stat(3);
  Tensor saved_var_t = make_stat(4);
  float *saved_mean = saved_mean_t.AsFloat();
  float *saved_var = saved_var_t.AsFloat();
  if (x.shape.size() == 1u) {
    const auto stats = statistics::Accumulate<double>(
        N, [&](int64_t i) { return px[i]; }, tuning().parallel_minimum_elements);
    saved_mean[0] = static_cast<float>(stats.mean);
    saved_var[0] = static_cast<float>(stats.Variance());
  } else {
    ParallelFor(
        C, TaskGrain(tuning().parallel_minimum_elements, per_channel * 2),
        [&](int64_t begin, int64_t end) {
          for (int64_t c = begin; c < end; ++c) {
            const auto stats = statistics::Accumulate<double>(
                per_channel,
                [&](int64_t i) { return px[((i / spatial) * C + c) * spatial + i % spatial]; },
                tuning().parallel_minimum_elements);
            saved_mean[static_cast<size_t>(c)] = static_cast<float>(stats.mean);
            saved_var[static_cast<size_t>(c)] = static_cast<float>(stats.Variance());
          }
        },
        "BatchNormalizationTraining");
  }

  // Normalize Y using the batch statistics via the inference path.
  Tensor y = (*this)(x, scale, bias, saved_mean_t, saved_var_t, epsilon, rt);

  // Update the running estimates: running = input * momentum + saved * (1 - m).
  Tensor running_mean = make_stat(1);
  Tensor running_var = make_stat(2);
  float *p_run_mean = running_mean.AsFloat();
  float *p_run_var = running_var.AsFloat();
  ParallelFor(
      C, tuning().parallel_minimum_elements,
      [&](int64_t begin, int64_t end) {
        for (int64_t c = begin; c < end; ++c) {
          p_run_mean[c] =
              p_in_mean[c] * momentum + saved_mean[static_cast<size_t>(c)] * (1.0f - momentum);
          p_run_var[c] =
              p_in_var[c] * momentum + saved_var[static_cast<size_t>(c)] * (1.0f - momentum);
        }
      },
      "BatchNormalizationRunningStats");

  return {std::move(y), std::move(running_mean), std::move(running_var), std::move(saved_mean_t),
          std::move(saved_var_t)};
}

void BatchNormalization::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputCount(node, 5);
  const bool legacy = ctx_.opset.version >= 9 && ctx_.opset.version < 14;
  const int outputs = node.output_size();
  if (legacy) {
    EXT_ENFORCE_INVALID(outputs == 1 || outputs == 5,
                        "RunNode: BatchNormalization-9 expects 1 or 5 outputs, got ", outputs, ".");
  } else {
    RequireOutputRange(node, 1, 3);
  }
  const Tensor &x = GetInput(node, 0, rt);
  const Tensor &scale = GetInput(node, 1, rt);
  const Tensor &bias = GetInput(node, 2, rt);
  const Tensor &input_mean = GetInput(node, 3, rt);
  const Tensor &input_var = GetInput(node, 4, rt);
  const bool training =
      legacy ? outputs == 5 : GetAttributeIntOrDefault(node, "training_mode", 0) != 0;
  if (training) {
    const float momentum = GetAttributeFloatOrDefault(node, "momentum", 0.9f);
    auto [y, running_mean, running_var, saved_mean, saved_var] = TrainingForwardImpl(
        x, scale, bias, input_mean, input_var, GetEpsilon(node), momentum, &rt, legacy);
    SetOutput(node, 0, std::move(y), rt);
    if (outputs >= 2 && (!legacy || !node.output(1).empty())) {
      SetOutput(node, 1, std::move(running_mean), rt);
    }
    if (outputs >= 3 && (!legacy || !node.output(2).empty())) {
      SetOutput(node, 2, std::move(running_var), rt);
    }
    if (legacy) {
      if (!node.output(3).empty()) {
        SetOutput(node, 3, std::move(saved_mean), rt);
      }
      if (!node.output(4).empty()) {
        SetOutput(node, 4, std::move(saved_var), rt);
      }
    }
    return;
  }
  EXT_ENFORCE_INVALID(outputs == 1,
                      "RunNode: op 'BatchNormalization' only supports a single output "
                      "(running_mean / running_var require training_mode=1).");
  SetOutput(node, 0, (*this)(x, scale, bias, input_mean, input_var, GetEpsilon(node), &rt), rt);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
