// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <string>

namespace ONNX_LIGHT_NAMESPACE {
namespace onnx_kernels {
namespace kernel {
namespace recurrent {

// Returns ``num_directions`` for a recurrent operator (RNN / GRU / LSTM) given
// its ``direction`` attribute: ``1`` for ``"forward"`` / ``"reverse"`` and
// ``2`` for ``"bidirectional"``. Any other value is rejected. ``op`` is used
// only to build the diagnostic message.
int64_t RecurrentNumDirections(const char *op, const std::string &direction);

enum class ActivationKind {
  Tanh,
  Sigmoid,
  Relu,
  Affine,
  LeakyRelu,
  ThresholdedRelu,
  ScaledTanh,
  HardSigmoid,
  Elu,
  Softsign,
  Softplus,
};

struct Activation {
  ActivationKind kind = ActivationKind::Tanh;
  float alpha = 0.0f;
  float beta = 0.0f;

  float operator()(float x) const {
    switch (kind) {
    case ActivationKind::Tanh:
      return std::tanh(x);
    case ActivationKind::Sigmoid:
      return 1.0f / (1.0f + std::exp(-x));
    case ActivationKind::Relu:
      return std::max(x, 0.0f);
    case ActivationKind::Affine:
      return alpha * x + beta;
    case ActivationKind::LeakyRelu:
      return x >= 0.0f ? x : alpha * x;
    case ActivationKind::ThresholdedRelu:
      return x >= alpha ? x : 0.0f;
    case ActivationKind::ScaledTanh:
      return alpha * std::tanh(beta * x);
    case ActivationKind::HardSigmoid:
      return std::clamp(alpha * x + beta, 0.0f, 1.0f);
    case ActivationKind::Elu:
      return x >= 0.0f ? x : alpha * std::expm1(x);
    case ActivationKind::Softsign:
      return x / (1.0f + std::abs(x));
    case ActivationKind::Softplus:
      return std::max(x, 0.0f) + std::log1p(std::exp(-std::abs(x)));
    }
    return x;
  }
};

// Returns the activation functions in gate order for the forward (or only)
// direction, followed by those for the reverse direction if bidirectional.
std::array<Activation, 6> RecurrentActivations(const NodeProto *node, int64_t num_directions,
                                               std::initializer_list<ActivationKind> defaults);

// Transposes an initial state tensor from the ``layout=1`` shape
// ``[batch_size, num_directions, hidden_size]`` to the time-major
// ``[num_directions, batch_size, hidden_size]`` used by the core loop.
core::runtime::Tensor RecurrentTransposeInitialState(const core::runtime::Tensor &state,
                                                     int64_t num_directions,
                                                     core::runtime::RawBufferAllocator *allocator);

// Permutes a ``Y`` output from the time-major layout
// ``[seq_length, num_directions, batch_size, hidden_size]`` to the batch-major
// ``layout=1`` shape ``[batch_size, seq_length, num_directions, hidden_size]``.
core::runtime::Tensor RecurrentPermuteYLayout1(const core::runtime::Tensor &y, int64_t seq_length,
                                               int64_t num_directions, int64_t batch_size,
                                               int64_t hidden_size,
                                               core::runtime::RawBufferAllocator *allocator,
                                               core::runtime::RuntimeContext *rt = nullptr,
                                               int output_slot = 0);

// Permutes a hidden/cell state output (``Y_h`` or ``Y_c``) from the time-major
// layout ``[num_directions, batch_size, hidden_size]`` to the batch-major
// ``layout=1`` shape ``[batch_size, num_directions, hidden_size]``.
core::runtime::Tensor RecurrentPermuteStateLayout1(const core::runtime::Tensor &state,
                                                   int64_t num_directions, int64_t batch_size,
                                                   int64_t hidden_size,
                                                   core::runtime::RawBufferAllocator *allocator,
                                                   core::runtime::RuntimeContext *rt = nullptr,
                                                   int output_slot = 0);

} // namespace recurrent
} // namespace kernel
} // namespace onnx_kernels
} // namespace ONNX_LIGHT_NAMESPACE
