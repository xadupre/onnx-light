// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/shapes/shapes/nn/shape_nn.h"

#include <algorithm>
#include <string>
#include <utility>

#include "onnx_core/shapes/shape_check.h"
#include "onnx_core/symbolic/symbolic_helper.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::nn {

namespace {

SymDim MergeDim(const SymDim &a, const SymDim &b, const char *what) {
  if (a.IsInt() && b.IsInt()) {
    EXT_ENFORCE_INVALID(a.AsInt() == b.AsInt(), "ComputeShapeLinearAttention: ", what,
                        " mismatch: ", a.AsInt(), " vs ", b.AsInt(), ".");
    return a;
  }
  if (a.IsInt()) {
    return a;
  }
  if (b.IsInt()) {
    return b;
  }
  return a;
}

void RequireRank3(const SymShape &shape, const char *name) {
  EXT_ENFORCE_INVALID(shape.Rank() == 3, "ComputeShapeLinearAttention: input '", name,
                      "' must have rank 3, got ", shape.Rank(), ".");
}

void RequireRank4(const SymShape &shape, const char *name) {
  EXT_ENFORCE_INVALID(shape.Rank() == 4, "ComputeShapeLinearAttention: input '", name,
                      "' must have rank 4, got ", shape.Rank(), ".");
}

SymDim UnpackWidth(const SymDim &packed, int64_t heads, const char *name) {
  if (!packed.IsInt()) {
    return SymDim(std::string("?"));
  }
  const int64_t width = packed.AsInt();
  EXT_ENFORCE_INVALID(width % heads == 0, "ComputeShapeLinearAttention: ", name, " last dim (",
                      width, ") must be divisible by the head count (", heads, ").");
  return SymDim(width / heads);
}

void ComputeShapeLinearAttention29(ShapesContext &ctx, const NodeProto &node, const SymTensor &q,
                                   const SymTensor &k, const SymTensor &v, const char *past_state,
                                   int64_t q_heads, int64_t kv_heads, int64_t v_heads,
                                   const std::string &rule) {
  EXT_ENFORCE_INVALID(v_heads >= 0 &&
                          (v_heads == 0 || (q_heads == kv_heads && v_heads % kv_heads == 0)),
                      "ComputeShapeLinearAttention: v_num_heads must be zero, or a positive "
                      "multiple of kv_num_heads with q_num_heads == kv_num_heads.");
  const int64_t state_heads = v_heads == 0 ? kv_heads : v_heads;
  const int64_t output_heads = v_heads == 0 ? q_heads : v_heads;
  const bool needs_decay = rule == "gated" || rule == "gated_delta";
  const bool needs_beta = rule == "delta" || rule == "gated_delta";
  EXT_ENFORCE_INVALID(rule == "linear" || needs_decay || needs_beta,
                      "ComputeShapeLinearAttention: invalid update_rule: ", rule, ".");
  const bool has_decay = node.input_size() > 4 && !node.input(4).empty();
  const bool has_beta = node.input_size() > 5 && !node.input(5).empty();
  EXT_ENFORCE_INVALID(
      has_decay == needs_decay && has_beta == needs_beta,
      "ComputeShapeLinearAttention: decay and beta inputs do not match update_rule '", rule, "'.");

  const auto &qs = q.Shape();
  const auto &ks = k.Shape();
  const auto &vs = v.Shape();
  SymDim batch = MergeDim(MergeDim(qs[0], ks[0], "batch"), vs[0], "batch");
  SymDim seq = MergeDim(MergeDim(qs[1], ks[1], "sequence_length"), vs[1], "sequence_length");
  SymDim dk =
      MergeDim(UnpackWidth(qs[2], q_heads, "query"), UnpackWidth(ks[2], kv_heads, "key"), "d_k");
  SymDim dv = UnpackWidth(vs[2], state_heads, "value");
  TensorType state_dtype = q.Dtype();
  if (past_state != nullptr && ctx.Has(past_state)) {
    const auto &state = ctx.Get(past_state);
    const auto &ps = state.Shape();
    RequireRank4(ps, past_state);
    batch = MergeDim(batch, ps[0], "batch");
    MergeDim(SymDim(state_heads), ps[1], "state heads");
    dk = MergeDim(ps[2], dk, "d_k");
    dv = MergeDim(ps[3], dv, "d_v");
    state_dtype = state.Dtype();
  }
  EXT_ENFORCE_INVALID(
      (!dk.IsInt() || dk.AsInt() > 0) && (!dv.IsInt() || dv.AsInt() > 0),
      "ComputeShapeLinearAttention: key and value head dimensions must be positive.");
  if (has_decay && ctx.Has(node.input(4))) {
    const auto &name = node.input(4);
    const auto &decay = ctx.Get(name).Shape();
    RequireRank3(decay, name.c_str());
    batch = MergeDim(batch, decay[0], "batch");
    seq = MergeDim(seq, decay[1], "sequence_length");
    if (decay[2].IsInt()) {
      const auto width = decay[2].AsInt();
      EXT_ENFORCE_INVALID(width > 0, "ComputeShapeLinearAttention: decay width must be positive.");
      const auto packed =
          dk.IsInt() ? core::shapes::CheckedDimensionMultiply(state_heads, dk.AsInt()) : int64_t{0};
      EXT_ENFORCE_INVALID(width == state_heads ||
                              (dk.IsInt() ? width == packed : width % state_heads == 0),
                          "ComputeShapeLinearAttention: invalid decay width ", width, ".");
    }
  }
  if (has_beta && ctx.Has(node.input(5))) {
    const auto &name = node.input(5);
    const auto &beta = ctx.Get(name).Shape();
    RequireRank3(beta, name.c_str());
    batch = MergeDim(batch, beta[0], "batch");
    seq = MergeDim(seq, beta[1], "sequence_length");
    EXT_ENFORCE_INVALID(!beta[2].IsInt() || beta[2].AsInt() == 1 || beta[2].AsInt() == state_heads,
                        "ComputeShapeLinearAttention: invalid beta width.");
  }

  const auto output_width =
      dv.IsInt() ? SymDim(core::shapes::CheckedDimensionMultiply(output_heads, dv.AsInt()))
                 : (output_heads == state_heads ? vs[2] : SymDim(std::string("?")));
  const auto output_dtype = q.Dtype();
  ctx.Set(node.output(0), SymTensor(nullptr, output_dtype, SymShape{batch, seq, output_width}));
  if (node.output_size() > 1 && !node.output(1).empty()) {
    ctx.Set(node.output(1),
            SymTensor(nullptr, state_dtype, SymShape{batch, SymDim(state_heads), dk, dv}));
  }
  if (node.output_size() > 2 && !node.output(2).empty()) {
    ctx.Set(node.output(2),
            SymTensor(nullptr, state_dtype, SymShape{batch, seq, SymDim(state_heads), dk, dv}));
  }
}

} // namespace

void ComputeShapeLinearAttention(ShapesContext &ctx, const NodeProto &node, const char *query,
                                 const char *key, const char *value, const char *past_state) {
  CheckNodeOpAndOutput(node, "LinearAttention", "ComputeShapeLinearAttention");

  // Required attributes ``q_num_heads`` and ``kv_num_heads``.
  int64_t q_num_heads = 0;
  int64_t kv_num_heads = 0;
  int64_t v_num_heads = 0;
  std::string update_rule = "gated_delta";
  bool has_q = false;
  bool has_kv = false;
  for (const auto &attr : node.attribute()) {
    if (attr.name() == "q_num_heads") {
      q_num_heads = attr.i();
      has_q = true;
    } else if (attr.name() == "kv_num_heads") {
      kv_num_heads = attr.i();
      has_kv = true;
    } else if (attr.name() == "v_num_heads") {
      v_num_heads = attr.i();
    } else if (attr.name() == "update_rule") {
      update_rule.assign(attr.s().data(), attr.s().size());
    }
  }
  EXT_ENFORCE_INVALID(
      !(!has_q || !has_kv),
      "ComputeShapeLinearAttention: attributes 'q_num_heads' and 'kv_num_heads' are required.");
  EXT_ENFORCE_INVALID(
      !(q_num_heads <= 0 || kv_num_heads <= 0),
      "ComputeShapeLinearAttention: 'q_num_heads' and 'kv_num_heads' must be positive.");
  EXT_ENFORCE_INVALID((q_num_heads % kv_num_heads) == 0,
                      "ComputeShapeLinearAttention: q_num_heads (", q_num_heads,
                      ") must be a multiple of kv_num_heads (", kv_num_heads, ").");

  const SymTensor &Q = ctx.Get(query);
  const SymTensor &K = ctx.Get(key);
  const SymTensor &V = ctx.Get(value);

  const SymShape &q_shape = Q.Shape();
  const SymShape &k_shape = K.Shape();
  const SymShape &v_shape = V.Shape();
  RequireRank3(q_shape, query);
  RequireRank3(k_shape, key);
  RequireRank3(v_shape, value);

  if (ctx.HasOpsetVersion("ai.onnx") && ctx.OpsetVersion("ai.onnx") >= 29) {
    ComputeShapeLinearAttention29(ctx, node, Q, K, V, past_state, q_num_heads, kv_num_heads,
                                  v_num_heads, update_rule);
    return;
  }

  // Batch and sequence length: shared between Q, K and V.
  SymDim batch = MergeDim(q_shape[0], k_shape[0], "batch");
  batch = MergeDim(batch, v_shape[0], "batch");
  SymDim seq_len = MergeDim(q_shape[1], k_shape[1], "sequence_length");
  seq_len = MergeDim(seq_len, v_shape[1], "sequence_length");

  // d_k = key.shape[-1] / kv_num_heads; d_v = value.shape[-1] / kv_num_heads.
  // When the value/key last dim is symbolic we fall back to a fresh symbolic
  // placeholder ("?") so the rank is correct even if the exact value is
  // unknown. ``past_state`` (if provided) can refine these below.
  SymDim d_k;
  bool d_k_resolved = false;
  if (k_shape[2].IsInt()) {
    const int64_t hidden_k = k_shape[2].AsInt();
    EXT_ENFORCE_INVALID((hidden_k % kv_num_heads) == 0,
                        "ComputeShapeLinearAttention: key last dim (", hidden_k,
                        ") must be divisible by kv_num_heads (", kv_num_heads, ").");
    if (q_shape[2].IsInt()) {
      const int64_t hidden_q = q_shape[2].AsInt();
      EXT_ENFORCE_INVALID((hidden_q % q_num_heads) == 0,
                          "ComputeShapeLinearAttention: query last dim (", hidden_q,
                          ") must be divisible by q_num_heads (", q_num_heads, ").");
      const int64_t q_d_k = hidden_q / q_num_heads;
      const int64_t k_d_k = hidden_k / kv_num_heads;
      EXT_ENFORCE_INVALID(q_d_k == k_d_k, "ComputeShapeLinearAttention: query head_size (", q_d_k,
                          ") must equal key head_size (", k_d_k, ").");
    }
    d_k = SymDim(hidden_k / kv_num_heads);
    d_k_resolved = true;
  }

  SymDim d_v;
  bool d_v_resolved = false;
  if (v_shape[2].IsInt()) {
    const int64_t hidden_v = v_shape[2].AsInt();
    EXT_ENFORCE_INVALID((hidden_v % kv_num_heads) == 0,
                        "ComputeShapeLinearAttention: value last dim (", hidden_v,
                        ") must be divisible by kv_num_heads (", kv_num_heads, ").");
    d_v = SymDim(hidden_v / kv_num_heads);
    d_v_resolved = true;
  }

  // Cross-check / refine using past_state (B, H_kv, d_k, d_v) if present.
  if (past_state != nullptr && ctx.Has(past_state)) {
    const SymShape &ps_shape = ctx.Get(past_state).Shape();
    RequireRank4(ps_shape, past_state);
    batch = MergeDim(batch, ps_shape[0], "batch");
    EXT_ENFORCE_INVALID(!(ps_shape[1].IsInt() && ps_shape[1].AsInt() != kv_num_heads),
                        "ComputeShapeLinearAttention: past_state dim 1 (", ps_shape[1].AsInt(),
                        ") must equal kv_num_heads (", kv_num_heads, ").");
    if (d_k_resolved) {
      d_k = MergeDim(d_k, ps_shape[2], "d_k");
    } else {
      d_k = ps_shape[2];
      d_k_resolved = ps_shape[2].IsInt();
    }
    if (d_v_resolved) {
      d_v = MergeDim(d_v, ps_shape[3], "d_v");
    } else {
      d_v = ps_shape[3];
      d_v_resolved = ps_shape[3].IsInt();
    }
  }

  // Compute output last dim = q_num_heads * d_v.
  SymDim out_last;
  if (d_v_resolved) {
    out_last = SymDim(core::shapes::CheckedDimensionMultiply(q_num_heads, d_v.AsInt()));
  } else if (q_num_heads == kv_num_heads && !v_shape[2].IsInt()) {
    // Special case: q_num_heads * d_v = q_num_heads * (v_shape[2] / kv_num_heads) = v_shape[2].
    out_last = v_shape[2];
  } else {
    out_last = SymDim(std::string("?"));
  }
  if (!d_k_resolved) {
    d_k = SymDim(std::string("?"));
  }
  if (!d_v_resolved) {
    d_v = SymDim(std::string("?"));
  }

  // Output 0: output = (B, T, q_num_heads * d_v).
  {
    SymShape out_shape;
    out_shape.PushBack(batch);
    out_shape.PushBack(seq_len);
    out_shape.PushBack(out_last);
    ctx.Set(node.output(0), SymTensor(nullptr, Q.Dtype(), std::move(out_shape)));
  }

  // Output 1: present_state = (B, kv_num_heads, d_k, d_v).
  if (node.output_size() > 1 && !node.output(1).empty()) {
    SymShape ps_shape;
    ps_shape.PushBack(batch);
    ps_shape.PushBack(SymDim(kv_num_heads));
    ps_shape.PushBack(d_k);
    ps_shape.PushBack(d_v);
    // Dtype: prefer past_state dtype when available, otherwise inherit from Q.
    TensorType state_dtype = Q.Dtype();
    if (past_state != nullptr && ctx.Has(past_state)) {
      state_dtype = ctx.Get(past_state).Dtype();
    }
    ctx.Set(node.output(1), SymTensor(nullptr, state_dtype, std::move(ps_shape)));
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::nn
