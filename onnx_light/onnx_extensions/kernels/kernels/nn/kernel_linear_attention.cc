// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernel_peak_memory_helpers.h"
#include "onnx_extensions/kernels/kernels/nn/include_nn_kernels.h"

#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/float16_promote.h"
#include "onnx_core/runtime/kernels/parallel_for.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/memory/temporary_buffer.h"
#include "onnx_core/runtime/runtime_context.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

namespace {

constexpr uint32_t kTuningAbi = 1;
constexpr int64_t kPortableParallelMinimum = core::runtime::kParallelForGrainSize;
constexpr std::array<int32_t, 3> kSupportedElementTypes = {
    static_cast<int32_t>(DataType::FLOAT), static_cast<int32_t>(DataType::FLOAT16),
    static_cast<int32_t>(DataType::BFLOAT16)};

// Validates a 3D packed FLOAT tensor and returns its shape components.
void Check3DFloat(const Tensor &t, const char *label, int64_t &B, int64_t &T, int64_t &last) {
  EXT_ENFORCE_INVALID(t.data_type == DataType::FLOAT, "kernel::LinearAttention: '", label,
                      "' must be FLOAT.");
  EXT_ENFORCE_INVALID(t.shape.size() == 3, "kernel::LinearAttention: '", label,
                      "' must be rank-3.");
  B = t.shape[0];
  T = t.shape[1];
  last = t.shape[2];
}

size_t CheckedLinearAttentionBytes(const Shape &shape, size_t item_size) {
  const int64_t count = shape.product(0, shape.size(), "LinearAttention");
  EXT_ENFORCE_INVALID(static_cast<uint64_t>(count) <=
                          std::numeric_limits<size_t>::max() / item_size,
                      "kernel::LinearAttention: tensor byte size overflow.");
  return static_cast<size_t>(count) * item_size;
}

} // namespace

LinearAttention::LinearAttention(const KernelContext &ctx)
    : ParallelTunableKernel(ctx, "LinearAttention", kSupportedElementTypes,
                            kPortableParallelMinimum, kTuningAbi) {}

ONNX_LIGHT_REGISTER_PARALLEL_TUNING_SCHEMA(LinearAttention)

Tensor LinearAttention::operator()(const Tensor &query, const Tensor &key, const Tensor &value,
                                   RuntimeContext *rt) const {
  Attributes attrs;
  attrs.update_rule = "linear";
  attrs.q_num_heads = 0; // will be inferred below
  attrs.kv_num_heads = 0;
  // Infer heads from query/key: assume q_num_heads == kv_num_heads and
  // d_k from key. For default overload, require same hidden dim.
  EXT_ENFORCE_INVALID(query.shape.size() == 3 && key.shape.size() == 3,
                      "kernel::LinearAttention: default overload requires rank-3 inputs.");
  EXT_ENFORCE_INVALID(key.shape[2] > 0, "kernel::LinearAttention: key last dim must be positive.");
  // Assume kv_num_heads = q_num_heads = key.shape[2] / d_k is ambiguous;
  // default to 1 head.
  attrs.q_num_heads = 1;
  attrs.kv_num_heads = 1;
  return (*this)(query, key, value, attrs, nullptr, nullptr, nullptr, rt).output;
}

LinearAttention::Result LinearAttention::operator()(const Tensor &query, const Tensor &key,
                                                    const Tensor &value, const Attributes &attrs,
                                                    const Tensor *past_state, const Tensor *decay,
                                                    const Tensor *beta, RuntimeContext *rt,
                                                    bool return_states) const {
  const bool version29 = ctx_.opset.version >= 29;
  EXT_ENFORCE_INVALID(version29 || (attrs.v_num_heads == 0 && !return_states),
                      "kernel::LinearAttention: v_num_heads and states require opset 29.");
  const int32_t state_dtype = past_state ? past_state->data_type : query.data_type;
  const std::optional<int32_t> trajectory_dtype =
      return_states ? std::optional<int32_t>{state_dtype} : std::nullopt;
  if (version29) {
    EXT_ENFORCE_INVALID(key.data_type == query.data_type && value.data_type == query.data_type &&
                            (!decay || decay->data_type == query.data_type) &&
                            (!beta || beta->data_type == query.data_type),
                        "kernel::LinearAttention: activation input types must match query.");
  }
  // Keep the live recurrence in float32 even when its snapshots use half precision.
  if (IsHalfPrecision(query.data_type) || (version29 && IsHalfPrecision(state_dtype))) {
    const int32_t out_dtype = query.data_type;
    RuntimeContext scratch_rt(
        rt ? rt->kernel_ctx() : ctx_,
        RuntimeContextOptions{.allocator = rt ? rt->execution_allocator() : nullptr});
    RuntimeContext *compute_rt = rt ? &scratch_rt : nullptr;
    const Tensor query_f = PromoteToFloat32(query, compute_rt);
    const Tensor key_f = PromoteToFloat32(key, compute_rt);
    const Tensor value_f = PromoteToFloat32(value, compute_rt);
    Tensor past_f, decay_f, beta_f;
    const Tensor *past_ptr = nullptr;
    const Tensor *decay_ptr_in = nullptr;
    const Tensor *beta_ptr_in = nullptr;
    if (past_state != nullptr) {
      past_f = PromoteToFloat32(*past_state, compute_rt);
      past_ptr = &past_f;
    }
    if (decay != nullptr) {
      decay_f = PromoteToFloat32(*decay, compute_rt);
      decay_ptr_in = &decay_f;
    }
    if (beta != nullptr) {
      beta_f = PromoteToFloat32(*beta, compute_rt);
      beta_ptr_in = &beta_f;
    }
    Result result_f = ComputeFloat(query_f, key_f, value_f, attrs, past_ptr, decay_ptr_in,
                                   beta_ptr_in, compute_rt, trajectory_dtype, rt);
    Result result;
    result.states = std::move(result_f.states);
    Tensor output_demoted = IsHalfPrecision(out_dtype)
                                ? DemoteFromFloat32(result_f.output, out_dtype, compute_rt)
                                : std::move(result_f.output);
    Tensor state_demoted = IsHalfPrecision(state_dtype)
                               ? DemoteFromFloat32(result_f.present_state, state_dtype, compute_rt)
                               : std::move(result_f.present_state);
    result.output = rt ? rt->MakeOutputTensor(0, output_demoted.data_type, output_demoted.shape,
                                              output_demoted.size_bytes())
                       : MakeOutputTensor(output_demoted.data_type, output_demoted.shape,
                                          output_demoted.size_bytes(), nullptr);
    const bool has_state_output = node_ != nullptr
                                      ? node_->output_size() > 1 && !node_->output(1).empty()
                                      : rt == nullptr || rt->output_slot_io_roles().empty() ||
                                            rt->output_slot_io_roles().size() > 1;
    result.present_state =
        rt ? (!has_state_output
                  ? rt->MakeTemporaryTensor(state_demoted.data_type, state_demoted.shape,
                                            state_demoted.size_bytes())
                  : rt->MakeOutputTensor(1, state_demoted.data_type, state_demoted.shape,
                                         state_demoted.size_bytes()))
           : MakeOutputTensor(state_demoted.data_type, state_demoted.shape,
                              state_demoted.size_bytes(), nullptr);
    if (output_demoted.size_bytes() != 0) {
      std::memcpy(result.output.mutable_bytes(), output_demoted.bytes(),
                  output_demoted.size_bytes());
    }
    if (state_demoted.size_bytes() != 0) {
      std::memcpy(result.present_state.mutable_bytes(), state_demoted.bytes(),
                  state_demoted.size_bytes());
    }
    return result;
  }
  return ComputeFloat(query, key, value, attrs, past_state, decay, beta, rt, trajectory_dtype, rt);
}

LinearAttention::Result LinearAttention::ComputeFloat(const Tensor &query, const Tensor &key,
                                                      const Tensor &value, const Attributes &attrs,
                                                      const Tensor *past_state, const Tensor *decay,
                                                      const Tensor *beta, RuntimeContext *rt,
                                                      std::optional<int32_t> trajectory_dtype,
                                                      RuntimeContext *trajectory_rt) const {
  int64_t B_q, T_q, hidden_q;
  Check3DFloat(query, "query", B_q, T_q, hidden_q);
  int64_t B_k, T_k, hidden_k;
  Check3DFloat(key, "key", B_k, T_k, hidden_k);
  int64_t B_v, T_v, hidden_v;
  Check3DFloat(value, "value", B_v, T_v, hidden_v);

  EXT_ENFORCE_INVALID(B_q == B_k && B_q == B_v, "kernel::LinearAttention: batch sizes must match.");
  EXT_ENFORCE_INVALID(T_q == T_k && T_q == T_v,
                      "kernel::LinearAttention: sequence lengths must match.");

  const int64_t B = B_q;
  const int64_t T = T_q;
  const int64_t q_num_heads = attrs.q_num_heads;
  const int64_t kv_num_heads = attrs.kv_num_heads;
  const int64_t v_num_heads = attrs.v_num_heads;
  const bool version29 = ctx_.opset.version >= 29;

  EXT_ENFORCE_INVALID(q_num_heads > 0 && kv_num_heads > 0,
                      "kernel::LinearAttention: q_num_heads and kv_num_heads must be positive.");
  EXT_ENFORCE_INVALID(q_num_heads % kv_num_heads == 0,
                      "kernel::LinearAttention: q_num_heads must be a multiple of kv_num_heads.");
  EXT_ENFORCE_INVALID(v_num_heads >= 0 && (v_num_heads == 0 || (q_num_heads == kv_num_heads &&
                                                                v_num_heads % kv_num_heads == 0)),
                      "kernel::LinearAttention: v_num_heads must be zero or a positive multiple "
                      "of kv_num_heads with q_num_heads == kv_num_heads.");
  const int64_t state_heads = v_num_heads == 0 ? kv_num_heads : v_num_heads;
  const int64_t output_heads = v_num_heads == 0 ? q_num_heads : v_num_heads;

  EXT_ENFORCE_INVALID(hidden_q % q_num_heads == 0,
                      "kernel::LinearAttention: query hidden dim not divisible by q_num_heads.");
  EXT_ENFORCE_INVALID(hidden_k % kv_num_heads == 0,
                      "kernel::LinearAttention: key hidden dim not divisible by kv_num_heads.");
  EXT_ENFORCE_INVALID(hidden_v % state_heads == 0,
                      "kernel::LinearAttention: value hidden dim not divisible by state heads.");

  const int64_t d_k = hidden_k / kv_num_heads;
  const int64_t d_v = hidden_v / state_heads;
  const int64_t q_d_k = hidden_q / q_num_heads;
  EXT_ENFORCE_INVALID(q_d_k == d_k,
                      "kernel::LinearAttention: query head_size must equal key head_size.");
  EXT_ENFORCE_INVALID(!version29 || (d_k > 0 && d_v > 0),
                      "kernel::LinearAttention: key and value head widths must be positive.");

  const int64_t states_per_key = state_heads / kv_num_heads;
  const int64_t outputs_per_state = output_heads / state_heads;

  // Compute scale: the schema's ``scale`` attribute defaults to 0.0f, which
  // means "derive 1/sqrt(d_k)". ``has_scale`` short-circuits the same default
  // when the caller did not set the attribute at all.
  float scale;
  if (attrs.has_scale && attrs.scale != 0.0f) {
    scale = attrs.scale;
  } else {
    scale = 1.0f / std::sqrt(static_cast<float>(d_k));
  }

  // Determine update rule
  const std::string &rule = attrs.update_rule;
  EXT_ENFORCE_INVALID(rule == "linear" || rule == "gated" || rule == "delta" ||
                          rule == "gated_delta",
                      "kernel::LinearAttention: unknown update_rule '", rule, "'.");
  const bool use_decay = (rule == "gated" || rule == "gated_delta");
  const bool use_beta = (rule == "delta" || rule == "gated_delta");
  EXT_ENFORCE_INVALID(!version29 || use_decay || !decay,
                      "kernel::LinearAttention: decay forbidden for linear/delta.");
  EXT_ENFORCE_INVALID(!version29 || use_beta || !beta,
                      "kernel::LinearAttention: beta forbidden for linear/gated.");

  // Validate decay
  int64_t decay_last = 0;
  bool decay_per_key = false;
  const float *decay_ptr = nullptr;
  if (use_decay) {
    EXT_ENFORCE_INVALID(decay != nullptr,
                        "kernel::LinearAttention: decay required for gated/gated_delta.");
    EXT_ENFORCE_INVALID(decay->data_type == DataType::FLOAT,
                        "kernel::LinearAttention: decay must be FLOAT.");
    EXT_ENFORCE_INVALID(decay->shape.size() == 3 && decay->shape[0] == B && decay->shape[1] == T,
                        "kernel::LinearAttention: decay must be (B, T, ...).");
    decay_last = decay->shape[2];
    decay_per_key = decay_last != state_heads;
    EXT_ENFORCE_INVALID(
        !decay_per_key ||
            (d_k == 0 ? decay_last == 0 : decay_last % d_k == 0 && decay_last / d_k == state_heads),
        "kernel::LinearAttention: decay last dim must be H_v*d_k or H_v.");
    decay_ptr = decay->AsFloat();
  }

  // Validate beta
  int64_t beta_last = 0;
  const float *beta_ptr = nullptr;
  if (use_beta) {
    EXT_ENFORCE_INVALID(beta != nullptr,
                        "kernel::LinearAttention: beta required for delta/gated_delta.");
    EXT_ENFORCE_INVALID(beta->data_type == DataType::FLOAT,
                        "kernel::LinearAttention: beta must be FLOAT.");
    EXT_ENFORCE_INVALID(beta->shape.size() == 3 && beta->shape[0] == B && beta->shape[1] == T,
                        "kernel::LinearAttention: beta must be (B, T, ...).");
    beta_last = beta->shape[2];
    EXT_ENFORCE_INVALID(beta_last == state_heads || beta_last == 1,
                        "kernel::LinearAttention: beta last dim must be H_v or 1.");
    beta_ptr = beta->AsFloat();
  }

  // Initialize state: (B, H_v, d_k, d_v). The state buffer is drawn from the
  // runtime allocator (via ``MakeOutputTensor``) so it is allocator-backed and
  // becomes the ``present_state`` result without an extra copy. The recurrence
  // accumulates into it, so it is explicitly zero-initialized (or seeded from
  // ``past_state``) rather than relying on the allocator returning zeroed bytes.
  const Shape state_shape{B, state_heads, d_k, d_v};
  const size_t state_n_bytes = CheckedLinearAttentionBytes(state_shape, sizeof(float));
  const bool has_state_output = node_ != nullptr
                                    ? node_->output_size() > 1 && !node_->output(1).empty()
                                    : rt == nullptr || rt->output_slot_io_roles().empty() ||
                                          rt->output_slot_io_roles().size() > 1;
  Tensor state_tensor =
      rt ? (!has_state_output ? rt->MakeTemporaryTensor(static_cast<int32_t>(DataType::FLOAT),
                                                        state_shape, state_n_bytes)
                              : rt->MakeOutputTensor(1, static_cast<int32_t>(DataType::FLOAT),
                                                     state_shape, state_n_bytes))
         : MakeOutputTensor(static_cast<int32_t>(DataType::FLOAT), state_shape, state_n_bytes,
                            nullptr);
  float *state = state_tensor.AsFloat();
  if (past_state != nullptr) {
    EXT_ENFORCE_INVALID(past_state->data_type == DataType::FLOAT,
                        "kernel::LinearAttention: past_state must be FLOAT.");
    EXT_ENFORCE_INVALID(past_state->shape == state_shape,
                        "kernel::LinearAttention: past_state shape must be (B, H_v, d_k, d_v).");
    if (state_n_bytes != 0) {
      std::memcpy(state, past_state->AsFloat(), state_n_bytes);
    }
  } else if (state_n_bytes != 0) {
    std::fill_n(state, state_n_bytes / sizeof(float), 0.0f);
  }

  const int64_t out_hidden = Shape{output_heads, d_v}.product(0, 2, "LinearAttention output width");
  const Shape output_shape{B, T, out_hidden};
  const size_t output_n_bytes = CheckedLinearAttentionBytes(output_shape, sizeof(float));
  Tensor output_tensor =
      rt ? rt->MakeOutputTensor(0, DataType::FLOAT, output_shape, output_n_bytes)
         : MakeOutputTensor(DataType::FLOAT, output_shape, output_n_bytes, nullptr);
  Tensor states_tensor;
  const bool half_trajectory = trajectory_dtype && IsHalfPrecision(*trajectory_dtype);
  if (trajectory_dtype) {
    const Shape shape{B, T, state_heads, d_k, d_v};
    const size_t size =
        CheckedLinearAttentionBytes(shape, half_trajectory ? sizeof(uint16_t) : sizeof(float));
    states_tensor = trajectory_rt
                        ? trajectory_rt->MakeOutputTensor(2, *trajectory_dtype, shape, size)
                        : MakeOutputTensor(*trajectory_dtype, shape, size, nullptr);
  }
  if (B == 0 || T == 0 || d_v == 0) {
    return {std::move(output_tensor), std::move(state_tensor), std::move(states_tensor)};
  }
  float *output = output_tensor.AsFloat();
  uint8_t *trajectory = trajectory_dtype ? states_tensor.mutable_bytes() : nullptr;

  const float *q_ptr = query.AsFloat();
  const float *k_ptr = key.AsFloat();
  const float *v_ptr = value.AsFloat();

  // Each batch/state-head pair owns an independent recurrent state. Time stays
  // ordered within the task so the numerical recurrence is unchanged.
  const int64_t task_count = Shape{B, state_heads}.product(0, 2, "LinearAttention tasks");
  const int64_t task_work =
      std::max<int64_t>(1, Shape{T, d_k, d_v}.product(0, 3, "LinearAttention task work"));
  const int64_t head_state_size = Shape{d_k, d_v}.product(0, 2, "LinearAttention head state");
  const int64_t task_grain = std::max<int64_t>(
      1, tuning().parallel_minimum_elements / task_work +
             static_cast<int64_t>(tuning().parallel_minimum_elements % task_work != 0));
  const int64_t participants = std::max<int64_t>(1, ParallelForThreadCount());
  const bool parallel_tasks = participants > 1 && task_count > 1 && task_count >= task_grain;
  const int64_t scratch_slots =
      !use_beta ? 0 : (parallel_tasks ? std::min<int64_t>(task_count, participants) : 1);
  const Shape scratch_shape{scratch_slots, d_v};
  const int64_t scratch_count = scratch_shape.product(0, 2, "LinearAttention scratch");
  EXT_ENFORCE_INVALID(static_cast<uint64_t>(scratch_count) <=
                          std::numeric_limits<size_t>::max() / sizeof(float),
                      "kernel::LinearAttention: scratch byte size overflow.");
  detail::TemporaryTypedBuffer<float> auxiliary_buf(static_cast<std::size_t>(scratch_count),
                                                    rt ? rt->execution_allocator() : nullptr,
                                                    "kernel::LinearAttention auxiliary");
  const int64_t wave_size =
      parallel_tasks ? std::min<int64_t>(task_count, participants) : task_count;
  for (int64_t wave_begin = 0; wave_begin < task_count; wave_begin += wave_size) {
    const int64_t wave_count = std::min<int64_t>(wave_size, task_count - wave_begin);
    ParallelFor(
        wave_count, parallel_tasks ? 1 : task_grain,
        [&](int64_t begin, int64_t end) {
          for (int64_t slot = begin; slot < end; ++slot) {
            const int64_t task = wave_begin + slot;
            const int64_t scratch_slot = parallel_tasks ? slot : 0;
            const int64_t b = task / state_heads;
            const int64_t h_state = task % state_heads;
            const int64_t h_key = h_state / states_per_key;
            // Compact heads are selected by index; no broadcast copies of Q or K are needed.
            float *S = head_state_size ? state + task * head_state_size : state;
            float *auxiliary = scratch_count != 0 ? auxiliary_buf.data() + scratch_slot * d_v
                                                  : auxiliary_buf.data();
            for (int64_t t = 0; t < T; ++t) {
              const int64_t token = b * T + t;
              const float *k_t = d_k ? k_ptr + token * hidden_k + h_key * d_k : k_ptr;
              const float *v_t = v_ptr + token * hidden_v + h_state * d_v;

              const float *decay_row = nullptr;
              float head_decay = 1.0f;
              if (use_decay) {
                if (decay_per_key) {
                  if (d_k != 0) {
                    decay_row = decay_ptr + token * decay_last + h_state * d_k;
                  }
                } else {
                  head_decay = std::exp(decay_ptr[token * decay_last + h_state]);
                }
              }
              const auto decay_factor = [&](int64_t i) {
                return decay_row != nullptr ? std::exp(decay_row[i]) : head_decay;
              };

              // Get beta for this head/timestep
              float beta_val = 1.0f;
              if (use_beta) {
                beta_val = beta_ptr[token * beta_last + (beta_last == 1 ? 0 : h_state)];
              }

              // Apply update rule
              if (rule == "linear") {
                // S_t = S_{t-1} + k_t ⊗ v_t
                for (int64_t i = 0; i < d_k; ++i) {
                  for (int64_t j = 0; j < d_v; ++j) {
                    S[static_cast<size_t>(i * d_v + j)] += k_t[i] * v_t[j];
                  }
                }
              } else if (rule == "gated") {
                // S_t = exp(g_t) * S_{t-1} + k_t ⊗ v_t
                for (int64_t i = 0; i < d_k; ++i) {
                  const float factor = decay_factor(i);
                  for (int64_t j = 0; j < d_v; ++j) {
                    S[static_cast<size_t>(i * d_v + j)] =
                        factor * S[static_cast<size_t>(i * d_v + j)] + k_t[i] * v_t[j];
                  }
                }
              } else if (rule == "delta") {
                // S_t = S_{t-1} + β_t * k_t ⊗ (v_t - S_{t-1}^T k_t)
                // S_{t-1}^T k_t = sum_i(S[i,:] * k_t[i]) => vector of d_v
                float *Sk = auxiliary;
                std::fill(Sk, Sk + d_v, 0.0f);
                for (int64_t i = 0; i < d_k; ++i) {
                  for (int64_t j = 0; j < d_v; ++j) {
                    Sk[static_cast<size_t>(j)] += S[static_cast<size_t>(i * d_v + j)] * k_t[i];
                  }
                }
                for (int64_t i = 0; i < d_k; ++i) {
                  for (int64_t j = 0; j < d_v; ++j) {
                    float diff = v_t[j] - Sk[static_cast<size_t>(j)];
                    S[static_cast<size_t>(i * d_v + j)] +=
                        version29 ? k_t[i] * (beta_val * diff) : beta_val * k_t[i] * diff;
                  }
                }
              } else if (rule == "gated_delta") {
                // S_t = exp(g_t)*S_{t-1} + β_t * k_t ⊗ (v_t - exp(g_t)*S_{t-1}^T k_t)
                // First compute exp(g_t)*S_{t-1}^T k_t
                float *gSk = auxiliary;
                std::fill(gSk, gSk + d_v, 0.0f);
                for (int64_t i = 0; i < d_k; ++i) {
                  const float factor = decay_factor(i);
                  for (int64_t j = 0; j < d_v; ++j) {
                    gSk[static_cast<size_t>(j)] +=
                        factor * S[static_cast<size_t>(i * d_v + j)] * k_t[i];
                  }
                }
                // Apply decay to state and add delta
                for (int64_t i = 0; i < d_k; ++i) {
                  const float factor = decay_factor(i);
                  for (int64_t j = 0; j < d_v; ++j) {
                    float decayed = factor * S[static_cast<size_t>(i * d_v + j)];
                    float diff = v_t[j] - gSk[static_cast<size_t>(j)];
                    S[static_cast<size_t>(i * d_v + j)] =
                        decayed +
                        (version29 ? k_t[i] * (beta_val * diff) : beta_val * k_t[i] * diff);
                  }
                }
              }

              if (trajectory != nullptr) {
                const int64_t offset = (token * state_heads + h_state) * head_state_size;
                if (!half_trajectory) {
                  std::copy_n(S, head_state_size, reinterpret_cast<float *>(trajectory) + offset);
                } else {
                  const auto convert = *trajectory_dtype == DataType::FLOAT16 ? FloatToFloat16Bits
                                                                              : FloatToBfloat16Bits;
                  std::transform(S, S + head_state_size,
                                 reinterpret_cast<uint16_t *>(trajectory) + offset, convert);
                }
              }

              // GQA reads the state from adjacent query heads; compact Q/K use one query per state.
              for (int64_t qg = 0; qg < outputs_per_state; ++qg) {
                const int64_t h_out = h_state * outputs_per_state + qg;
                const int64_t h_q = v_num_heads == 0 ? h_out : h_key;
                const float *q_t = d_k ? q_ptr + token * hidden_q + h_q * d_k : q_ptr;
                // o_t = scale * q_t^T S_t => vector of d_v
                float *out_t = output + token * out_hidden + h_out * d_v;
                for (int64_t j = 0; j < d_v; ++j) {
                  float dot = 0.0f;
                  for (int64_t i = 0; i < d_k; ++i) {
                    dot += q_t[i] * S[static_cast<size_t>(i * d_v + j)];
                  }
                  out_t[j] = scale * dot;
                }
              }
            }
          }
        },
        "LinearAttention");
  }

  return {std::move(output_tensor), std::move(state_tensor), std::move(states_tensor)};
}

void LinearAttention::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  EXT_ENFORCE_INVALID(!(node.input_size() < 3 || node.input_size() > 6),
                      "RunNode: op 'LinearAttention' expects between 3 and 6 "
                      "input(s), got ",
                      node.input_size(), ".");
  const bool version29 = ctx_.opset.version >= 29;
  const int max_outputs = version29 ? 3 : 2;
  EXT_ENFORCE_INVALID(node.output_size() >= 1 && node.output_size() <= max_outputs,
                      "RunNode: op 'LinearAttention' expects between 1 and ", max_outputs,
                      " output(s), got ", node.output_size(), ".");
  EXT_ENFORCE_INVALID(version29 || FindAttribute(node, "v_num_heads") == nullptr,
                      "kernel::LinearAttention: v_num_heads requires opset 29.");
  const Tensor &query = GetInput(node, 0, rt);
  const Tensor &key = GetInput(node, 1, rt);
  const Tensor &value = GetInput(node, 2, rt);
  const Tensor *past_state = GetOptionalInput(node, 3, rt);
  const Tensor *decay = GetOptionalInput(node, 4, rt);
  const Tensor *beta = GetOptionalInput(node, 5, rt);

  onnx_kernels::kernel::LinearAttention::Attributes attrs;
  attrs.update_rule = GetAttributeStringOrDefault(node, "update_rule", "gated_delta");
  if (FindAttribute(node, "scale") != nullptr) {
    attrs.has_scale = true;
    attrs.scale = GetAttributeFloatOrDefault(node, "scale", 0.0f);
  }
  attrs.q_num_heads = GetAttributeIntOrDefault(node, "q_num_heads", 0);
  attrs.kv_num_heads = GetAttributeIntOrDefault(node, "kv_num_heads", 0);
  attrs.v_num_heads = GetAttributeIntOrDefault(node, "v_num_heads", 0);
  attrs.chunk_size = GetAttributeIntOrDefault(node, "chunk_size", 64);

  const bool return_states = node.output_size() > 2 && !node.output(2).empty();
  Result result = (*this)(query, key, value, attrs, past_state, decay, beta, &rt, return_states);
  SetOutput(node, 0, std::move(result.output), rt);

  if (node.output_size() > 1 && !node.output(1).empty())
    SetOutput(node, 1, std::move(result.present_state), rt);
  if (return_states)
    SetOutput(node, 2, std::move(result.states), rt);
}

core::shapes::PeakMemoryEstimate
ComputePeakMemoryLinearAttention(Device device, const std::vector<SymShape> &input_shapes) {
  return ComputePeakMemoryLinearAttention(device, NodeProto{}, input_shapes);
}

core::shapes::PeakMemoryEstimate
ComputePeakMemoryLinearAttention(Device, const NodeProto &node,
                                 const std::vector<SymShape> &input_shapes) {
  if (input_shapes.size() < 3 || input_shapes[0].Rank() != 3 || input_shapes[1].Rank() != 3 ||
      input_shapes[2].Rank() != 3) {
    return core::shapes::UnknownPeakMemory("", "LinearAttention");
  }

  for (int slot = 3; slot < std::min(node.input_size(), 6); ++slot) {
    if (!node.input(slot).empty() &&
        (static_cast<size_t>(slot) >= input_shapes.size() || input_shapes[slot].Empty()))
      return core::shapes::UnknownPeakMemory("", "LinearAttention");
  }
  const auto present_input = [&](size_t slot) {
    return slot < input_shapes.size() &&
           (slot < 3 || (node.input_size() == 0 ? !input_shapes[slot].Empty()
                                                : slot < static_cast<size_t>(node.input_size()) &&
                                                      !node.input(static_cast<int>(slot)).empty()));
  };
  bool unresolved = false;
  for (size_t slot = 0; slot < input_shapes.size(); ++slot) {
    if (!present_input(slot))
      continue;
    for (const auto &dim : input_shapes[slot].Dims()) {
      EXT_ENFORCE_INVALID(!dim.IsInt() || dim.AsInt() >= 0,
                          "Negative LinearAttention scratch dimension.");
      unresolved |= dim.IsExpr() && (dim.AsExpr().empty() || dim.AsExpr() == "?");
    }
  }
  if (unresolved)
    return core::shapes::UnknownPeakMemory("", "LinearAttention");

  std::optional<SymDim> q_heads, kv_heads;
  bool use_beta = true;
  for (const auto &attr : node.attribute()) {
    if (attr.name() == "q_num_heads" || attr.name() == "kv_num_heads") {
      auto &heads = attr.name() == "q_num_heads" ? q_heads : kv_heads;
      if (!attr.ref_attr_name().empty()) {
        heads = peak_memory_detail::PeakMemoryFunctionAttributeSymbol(attr.ref_attr_name().sv());
      } else {
        EXT_ENFORCE_INVALID(attr.type() == AttributeProto::INT && attr.i() > 0,
                            "LinearAttention scratch: head counts must be positive integers.");
        heads.emplace(attr.i());
      }
    } else if (attr.name() == "update_rule") {
      if (!attr.ref_attr_name().empty()) {
        // Delta rules use the most scratch, so no string symbol is needed.
        use_beta = true;
        continue;
      }
      const auto &rule = attr.s();
      EXT_ENFORCE_INVALID(
          attr.type() == AttributeProto::STRING &&
              (rule == "linear" || rule == "gated" || rule == "delta" || rule == "gated_delta"),
          "LinearAttention scratch: invalid update_rule.");
      use_beta = rule == "delta" || rule == "gated_delta";
    }
  }
  if (q_heads && kv_heads && q_heads->IsInt() && kv_heads->IsInt())
    EXT_ENFORCE_INVALID(q_heads->AsInt() % kv_heads->AsInt() == 0,
                        "LinearAttention scratch: incompatible head counts.");
  if (peak_memory_detail::PeakMemoryAttributeSymbolsCollide(
          input_shapes, {q_heads ? &*q_heads : nullptr, kv_heads ? &*kv_heads : nullptr}))
    return core::shapes::UnknownPeakMemory("", "LinearAttention");
  // A zero-width head permits arbitrarily many query heads. Symbolic widths
  // may also resolve to zero, so they cannot bound missing query-head metadata.
  if (!q_heads && (!input_shapes[0][2].IsInt() || input_shapes[0][2].AsInt() == 0))
    return core::shapes::UnknownPeakMemory("", "LinearAttention");
  using namespace core::expressions;
  using core::symbolic::ToDimType;
  const auto elements = [&](size_t slot) -> DimType {
    if (!present_input(slot))
      return int64_t{0};
    std::vector<core::expressions::DimType> factors;
    for (const auto &dim : input_shapes[slot].Dims())
      factors.push_back(ToDimType(dim));
    return dim_multi_mul(factors);
  };
  const DimType batch = ToDimType(input_shapes[0][0]);
  const DimType sequence = ToDimType(input_shapes[0][1]);
  const DimType hidden_k = ToDimType(input_shapes[1][2]);
  const DimType hidden_v = ToDimType(input_shapes[2][2]);
  const bool has_state = present_input(3);
  if (has_state && input_shapes[3].Rank() != 4)
    return core::shapes::UnknownPeakMemory("", "LinearAttention");
  // With symbolic head counts Hq and Hkv, Y = B*T*Hq*(hidden_v /: Hkv) elements.
  // Without past_state, S = B*(hidden_k /: Hkv)*hidden_v. The /: operator divides exactly.
  const DimType state =
      has_state ? elements(3)
                : dim_multi_mul(
                      {batch, kv_heads ? dim_exact_div(hidden_k, ToDimType(*kv_heads)) : hidden_k,
                       hidden_v});
  const DimType output = dim_multi_mul(
      {batch, sequence, q_heads ? ToDimType(*q_heads) : ToDimType(input_shapes[0][2]),
       q_heads && kv_heads ? dim_exact_div(hidden_v, ToDimType(*kv_heads)) : hidden_v});
  DimType input_elements = int64_t{0};
  for (size_t slot = 0; slot < input_shapes.size(); ++slot)
    input_elements = dim_add(input_elements, elements(slot));
  // Promotions and staging use at most 4*input_elements + 6*(Y + S) bytes.
  // Add 4*S for an omitted state output, and 4*B*hidden_v when a delta rule may run.
  // The final declared output/state buffers are accounted for by shape analysis.
  DimType bytes =
      dim_add(dim_mul(int64_t{4}, input_elements), dim_mul(int64_t{6}, dim_add(output, state)));
  if (node.output_size() != 0 && (node.output_size() < 2 || node.output(1).empty()))
    bytes = dim_add(bytes, dim_mul(int64_t{4}, state));
  if (use_beta && (!input_shapes[0][1].IsInt() || input_shapes[0][1].AsInt() != 0))
    bytes = dim_add(bytes, dim_multi_mul({int64_t{4}, batch, hidden_v}));
  const SymDim maximum = core::symbolic::FromDimType(bytes);
  if (maximum.IsInt() && maximum.AsInt() == 0)
    return core::shapes::PeakMemoryEstimate::Exact(maximum);
  return {maximum, std::nullopt,
          peak_memory_detail::PeakMemoryAttributeSymbols(
              {q_heads ? &*q_heads : nullptr, kv_heads ? &*kv_heads : nullptr})};
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
