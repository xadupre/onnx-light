// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/nn/recurrent_common.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_light_helpers.h"

#include <cstddef>
#include <cstring>
#include <iterator>
#include <string_view>

namespace ONNX_LIGHT_NAMESPACE {
namespace onnx_kernels {
namespace kernel {
namespace recurrent {

using namespace ::ONNX_LIGHT_NAMESPACE::core::runtime;

int64_t RecurrentNumDirections(const char *op, const std::string &direction) {
  if (direction == "forward" || direction == "reverse") {
    return 1;
  }
  if (direction == "bidirectional") {
    return 2;
  }
  EXT_ENFORCE_INVALID("kernel::", op, ": direction must be 'forward', 'reverse' or 'bidirectional'",
                      ", got '", direction, "'.");
  return 1; // unreachable
}

std::array<Activation, 6> RecurrentActivations(const NodeProto *node, int64_t num_directions,
                                               std::initializer_list<ActivationKind> defaults) {
  struct Spec {
    std::string_view name;
    Activation activation;
    bool takes_alpha = false;
    bool takes_beta = false;
  };
  static constexpr Spec specs[] = {
      {"tanh", {ActivationKind::Tanh}},
      {"sigmoid", {ActivationKind::Sigmoid}},
      {"relu", {ActivationKind::Relu}},
      {"affine", {ActivationKind::Affine, 1.0f, 0.0f}, true, true},
      {"leakyrelu", {ActivationKind::LeakyRelu, 0.01f}, true},
      {"thresholdedrelu", {ActivationKind::ThresholdedRelu, 1.0f}, true},
      {"scaledtanh", {ActivationKind::ScaledTanh, 1.0f, 1.0f}, true, true},
      {"hardsigmoid", {ActivationKind::HardSigmoid, 0.2f, 0.5f}, true, true},
      {"elu", {ActivationKind::Elu, 1.0f}, true},
      {"softsign", {ActivationKind::Softsign}},
      {"softplus", {ActivationKind::Softplus}},
  };
  std::array<Activation, 6> result{};
  EXT_ENFORCE_INVALID((num_directions == 1 || num_directions == 2) &&
                          defaults.size() <= result.size() / 2,
                      "Invalid recurrent activation configuration.");
  const size_t count = defaults.size() * static_cast<size_t>(num_directions);
  const auto get_attribute = [node](const char *name, AttributeProto::AttributeType type) {
    const auto *attr = node != nullptr ? core::runtime::FindAttribute(*node, name) : nullptr;
    EXT_ENFORCE_INVALID(attr == nullptr || attr->type() == type, "RunNode: attribute '", name,
                        "' of op '", node->op_type(), "' has incorrect type.");
    return attr;
  };
  const auto *names = get_attribute("activations", AttributeProto::STRINGS);
  const auto *alphas = get_attribute("activation_alpha", AttributeProto::FLOATS);
  const auto *betas = get_attribute("activation_beta", AttributeProto::FLOATS);
  const size_t names_count = names != nullptr ? names->strings().size() : 0;
  if (names_count == 0) {
    auto out = result.begin();
    for (int64_t d = 0; d < num_directions; ++d) {
      for (auto kind : defaults) {
        *out++ = Activation{kind};
      }
    }
    return result;
  }
  // The RNN schema lists two default activations even for a single direction.
  const bool rnn_schema_default = count == 1 && names_count == 2 && node->op_type() == "RNN";
  EXT_ENFORCE_INVALID(names_count == count || rnn_schema_default, "RunNode: op '", node->op_type(),
                      "' expects ", count, " activation function(s), got ", names_count, ".");
  // Consume each parameter list independently, only for functions using it.
  size_t alpha_index = 0;
  size_t beta_index = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto &name = names->strings()[i];
    const auto *spec = std::find_if(std::begin(specs), std::end(specs), [&name](const Spec &s) {
      return std::equal(name.begin(), name.end(), s.name.begin(), s.name.end(),
                        [](char ch, char lower) {
                          return (ch >= 'A' && ch <= 'Z' ? ch - 'A' + 'a' : ch) == lower;
                        });
    });
    EXT_ENFORCE_INVALID(spec != std::end(specs), "RunNode: op '", node->op_type(),
                        "' has unknown activation function '", name, "'.");
    result[i] = spec->activation;
    if (spec->takes_alpha && alphas != nullptr && alpha_index < alphas->floats().size()) {
      result[i].alpha = alphas->floats()[alpha_index++];
    }
    if (spec->takes_beta && betas != nullptr && beta_index < betas->floats().size()) {
      result[i].beta = betas->floats()[beta_index++];
    }
  }
  return result;
}

Tensor RecurrentTransposeInitialState(const Tensor &state, int64_t num_directions,
                                      RawBufferAllocator *allocator) {
  EXT_ENFORCE_INVALID(state.shape.size() == 3u && state.shape[1] == num_directions,
                      "kernel: initial state must have shape [batch_size, num_directions, "
                      "hidden_size] for layout=1.");
  const int64_t batch_size = state.shape[0];
  const int64_t hidden_size = state.shape[2];
  const size_t n_bytes =
      static_cast<size_t>(num_directions * batch_size * hidden_size) * sizeof(float);
  Tensor out = MakeOutputTensor(static_cast<int32_t>(DataType::FLOAT),
                                core::runtime::Shape{num_directions, batch_size, hidden_size},
                                n_bytes, allocator);
  float *dst = out.AsFloat();
  const float *src = state.AsFloat();
  for (int64_t n = 0; n < batch_size; ++n) {
    for (int64_t d = 0; d < num_directions; ++d) {
      for (int64_t h = 0; h < hidden_size; ++h) {
        dst[static_cast<size_t>((d * batch_size + n) * hidden_size + h)] =
            src[static_cast<size_t>((n * num_directions + d) * hidden_size + h)];
      }
    }
  }
  return out;
}

Tensor RecurrentPermuteYLayout1(const Tensor &y, int64_t seq_length, int64_t num_directions,
                                int64_t batch_size, int64_t hidden_size,
                                RawBufferAllocator *allocator, RuntimeContext *rt,
                                int output_slot) {
  const size_t n_bytes =
      static_cast<size_t>(seq_length * num_directions * batch_size * hidden_size) * sizeof(float);
  const core::runtime::Shape shape{batch_size, seq_length, num_directions, hidden_size};
  Tensor out =
      rt ? rt->MakeOutputTensor(output_slot, static_cast<int32_t>(DataType::FLOAT), shape, n_bytes)
         : MakeOutputTensor(static_cast<int32_t>(DataType::FLOAT), shape, n_bytes, allocator);
  float *dst = out.AsFloat();
  const float *src = y.AsFloat();
  for (int64_t s = 0; s < seq_length; ++s) {
    for (int64_t d = 0; d < num_directions; ++d) {
      for (int64_t n = 0; n < batch_size; ++n) {
        for (int64_t h = 0; h < hidden_size; ++h) {
          const size_t src_idx =
              static_cast<size_t>(((s * num_directions + d) * batch_size + n) * hidden_size + h);
          const size_t dst_idx =
              static_cast<size_t>(((n * seq_length + s) * num_directions + d) * hidden_size + h);
          dst[dst_idx] = src[src_idx];
        }
      }
    }
  }
  return out;
}

Tensor RecurrentPermuteStateLayout1(const Tensor &state, int64_t num_directions, int64_t batch_size,
                                    int64_t hidden_size, RawBufferAllocator *allocator,
                                    RuntimeContext *rt, int output_slot) {
  const size_t n_bytes =
      static_cast<size_t>(num_directions * batch_size * hidden_size) * sizeof(float);
  const core::runtime::Shape shape{batch_size, num_directions, hidden_size};
  Tensor out =
      rt ? rt->MakeOutputTensor(output_slot, static_cast<int32_t>(DataType::FLOAT), shape, n_bytes)
         : MakeOutputTensor(static_cast<int32_t>(DataType::FLOAT), shape, n_bytes, allocator);
  float *dst = out.AsFloat();
  const float *src = state.AsFloat();
  for (int64_t d = 0; d < num_directions; ++d) {
    for (int64_t n = 0; n < batch_size; ++n) {
      for (int64_t h = 0; h < hidden_size; ++h) {
        dst[static_cast<size_t>((n * num_directions + d) * hidden_size + h)] =
            src[static_cast<size_t>((d * batch_size + n) * hidden_size + h)];
      }
    }
  }
  return out;
}

} // namespace recurrent
} // namespace kernel
} // namespace onnx_kernels
} // namespace ONNX_LIGHT_NAMESPACE
