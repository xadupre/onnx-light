// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/shapes/shapes/tensor/shape_tensor.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "onnx_core/expressions/expressions.h"
#include "onnx_core/shapes/shape_check.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_proto/onnx_helper.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_shapes {

// Alias to the symbolic dimension-expression library, which lives in
// ``onnx_core`` so both ``onnx_op`` and ``onnx_shapes`` can share it.
namespace expressions = ::ONNX_LIGHT_NAMESPACE::core::expressions;
namespace shapes::tensor {

namespace {

// Attempts to read a 1-D INT64 tensor as a vector of concrete integer values.
// Returns ``std::nullopt`` when the tensor's value is unknown or contains a
// symbolic dimension.
std::optional<std::vector<int64_t>> TryReadIntVector(const SymTensor &t) {
  if (!t.HasValueAsShape()) {
    return std::nullopt;
  }
  std::vector<int64_t> values;
  const SymShape &shape = t.ValueAsShape();
  values.reserve(shape.Rank());
  for (size_t i = 0; i < shape.Rank(); ++i) {
    if (!shape[i].IsInt()) {
      return std::nullopt;
    }
    values.push_back(shape[i].AsInt());
  }
  return values;
}

// Returns sizes for the declared outputs only. An empty result means no valid
// chunking exists, so inference must leave the split axis unknown.
std::vector<int64_t> SplitByNumOutputs(int64_t axis_dim, int64_t num_outputs,
                                       int declared_outputs) {
  const int64_t chunk = axis_dim / num_outputs + (axis_dim % num_outputs != 0);
  // Check for a negative remainder before multiplying: the product may overflow.
  if (chunk != 0 && num_outputs - 1 > axis_dim / chunk) {
    return {};
  }
  std::vector<int64_t> sizes(static_cast<size_t>(declared_outputs), chunk);
  if (declared_outputs == num_outputs) {
    sizes.back() = axis_dim - chunk * (num_outputs - 1);
  }
  return sizes;
}

// Wraps :cpp:func:`expressions::simplify_expression` and converts its variant
// result into an ``SymDim``: integer alternatives become concrete dims,
// strings become symbolic dims.
SymDim SimplifyToDim(const std::string &expr) {
  expressions::SimplifyResult r = expressions::simplify_expression(expr);
  if (std::holds_alternative<int64_t>(r)) {
    return SymDim(std::get<int64_t>(r));
  }
  return SymDim(std::get<std::string>(r));
}

// Builds per-output symbolic axis dims for ``Split(d, num_outputs=n)`` when
// ``d`` is purely symbolic. Mirrors the integer-arithmetic resolution in
// :func:`SplitByNumOutputs`: the first ``n - 1`` outputs each get
// ``ceil(d/n) = (d + n - 1) // n``, and the last output absorbs the remainder
// ``d - (n - 1) * ceil(d/n)``. For ``n == 2`` the remainder simplifies to
// ``d // 2`` (integer arithmetic for ``d >= 0``). Each generated expression
// is run through :cpp:func:`expressions::simplify_expression` so that
// constant subexpressions collapse and the canonical form is preserved.
std::vector<SymDim> SymbolicSplitByNumOutputs(const std::string &d, int64_t num_outputs,
                                              int declared_outputs) {
  if (num_outputs == 1) {
    return {SimplifyToDim(d)};
  }
  const std::string ns = std::to_string(num_outputs);
  const std::string nm1 = std::to_string(num_outputs - 1);
  const std::string chunk_expr = "(" + d + "+" + nm1 + ")//" + ns;
  std::vector<SymDim> result(static_cast<size_t>(declared_outputs), SimplifyToDim(chunk_expr));
  if (declared_outputs == num_outputs) {
    if (num_outputs == 2) {
      // ``d - (d + 1) // 2 == d // 2`` in integer arithmetic for ``d >= 0``.
      result.back() = SimplifyToDim("(" + d + ")//2");
    } else {
      result.back() = SimplifyToDim("(" + d + ")-" + nm1 + "*(" + chunk_expr + ")");
    }
  }
  return result;
}

} // namespace

void ComputeShapeSplit(ShapesContext &ctx, const NodeProto &node) {
  CheckNodeOpAndOutput(node, "Split", "ComputeShapeSplit");
  EXT_ENFORCE_INVALID(!(node.input_size() < 1),
                      "ComputeShapeSplit: Split requires at least one input.");

  const SymTensor &input = ctx.Get(node.input(0));
  const SymShape &in_shape = input.Shape();
  const int64_t rank = static_cast<int64_t>(in_shape.Rank());

  const int64_t axis_attr = GetAttributeOr<int64_t>(node, "axis", 0);
  const int64_t resolved_axis = axis_attr < 0 ? axis_attr + rank : axis_attr;
  EXT_ENFORCE_INVALID(!(resolved_axis < 0 || resolved_axis >= rank), "ComputeShapeSplit: axis ",
                      axis_attr, " is out of range for rank ", rank, ".");
  const std::size_t axis = static_cast<std::size_t>(resolved_axis);

  const int num_outputs_decl = node.output_size();

  std::vector<int64_t> sizes;
  std::vector<SymDim> symbolic_sizes;
  std::optional<int64_t> split_total;

  // When the input is 1-D and carries a ``ValueAsShape``, the axis dimension
  // is exactly ``ValueAsShape().Rank()`` even if the declared input shape is
  // symbolic — the annotation *is* the value of the tensor.
  const bool vas_gives_axis_dim = resolved_axis == 0 && rank == 1 && input.HasValueAsShape();
  const int64_t effective_axis_dim =
      in_shape[axis].IsInt()
          ? in_shape[axis].AsInt()
          : (vas_gives_axis_dim ? static_cast<int64_t>(input.ValueAsShape().Rank()) : int64_t{-1});

  // Opset 13+ takes ``split`` as an optional input; older opsets carry it
  // as an INTS attribute. An unknown split input must not fall back to chunking.
  const bool has_split_input = node.input_size() >= 2 && !node.input(1).empty();
  bool has_explicit_sizes;
  if (has_split_input) {
    auto values = TryReadIntVector(ctx.Get(node.input(1)));
    has_explicit_sizes = values.has_value();
    if (has_explicit_sizes) {
      sizes = std::move(*values);
    }
  } else {
    has_explicit_sizes = GetAttributeInts(node, "split", sizes);
  }

  if (has_explicit_sizes) {
    EXT_ENFORCE_INVALID(std::cmp_equal(sizes.size(), num_outputs_decl),
                        "ComputeShapeSplit: number of resolved split sizes (", sizes.size(),
                        ") does not match the number of node outputs (", num_outputs_decl, ").");
    int64_t total = 0;
    for (int64_t s : sizes) {
      EXT_ENFORCE_INVALID(s >= 0, "ComputeShapeSplit: 'split' entries must be non-negative.");
      EXT_ENFORCE_INVALID(s <= std::numeric_limits<int64_t>::max() - total,
                          "ComputeShapeSplit: sum of 'split' exceeds int64 range.");
      total += s;
    }
    if (in_shape[axis].IsInt()) {
      EXT_ENFORCE_INVALID(total == effective_axis_dim, "ComputeShapeSplit: sum of 'split' (", total,
                          ") does not match the input dimension on 'axis' (", effective_axis_dim,
                          ").");
    }
    split_total = total;
  } else if (!has_split_input) {
    const int64_t num_outputs =
        GetAttributeOr<int64_t>(node, "num_outputs", static_cast<int64_t>(num_outputs_decl));
    EXT_ENFORCE_INVALID(num_outputs > 0 && num_outputs >= num_outputs_decl,
                        "ComputeShapeSplit: 'num_outputs' (", num_outputs,
                        ") must be positive and at least the number of node outputs (",
                        num_outputs_decl, ").");
    if (effective_axis_dim >= 0) {
      sizes = SplitByNumOutputs(effective_axis_dim, num_outputs, num_outputs_decl);
      if (!sizes.empty()) {
        // Includes any trailing chunks that the node does not declare.
        split_total = effective_axis_dim;
      }
    } else if (in_shape[axis].IsExpr()) {
      symbolic_sizes =
          SymbolicSplitByNumOutputs(in_shape[axis].AsExpr(), num_outputs, num_outputs_decl);
    }
  }

  // Propagate ``ValueAsShape`` when splitting along axis 0 of a 1-D tensor
  // that already carries a ``ValueAsShape`` annotation and the split sizes
  // are known. Each output's ``ValueAsShape`` is the corresponding contiguous
  // slice of the input's ``ValueAsShape``. This mirrors :cpp:func:`Concat`'s
  // inverse propagation and keeps downstream consumers (e.g. ``Expand``,
  // ``Reshape``) able to recover concrete/symbolic dimensions through
  // ``Split`` nodes used in shape arithmetic.
  const SymShape *in_vas =
      vas_gives_axis_dim && split_total && std::cmp_equal(*split_total, input.ValueAsShape().Rank())
          ? &input.ValueAsShape()
          : nullptr;

  size_t vas_offset = 0;
  for (int i = 0; i < num_outputs_decl; ++i) {
    const std::string &name = node.output(i);
    const int64_t size_i = sizes.empty() ? int64_t{0} : sizes[static_cast<size_t>(i)];
    // With propagation enabled, all nonnegative chunk sizes sum to the VAS rank.
    // Advance the offset even for an unnamed output, but never narrow a size otherwise.
    const size_t vas_size = in_vas != nullptr ? static_cast<size_t>(size_i) : 0;
    if (name.empty()) {
      vas_offset += vas_size;
      continue;
    }
    SymShape out_shape = in_shape;
    if (!sizes.empty()) {
      out_shape[axis] = SymDim(size_i);
    } else if (!symbolic_sizes.empty()) {
      out_shape[axis] = symbolic_sizes[static_cast<size_t>(i)];
    } else {
      out_shape[axis] =
          SymDim("Split_axis" + std::to_string(resolved_axis) + "_out" + std::to_string(i));
    }
    SymTensor out_tensor(nullptr, input.Dtype(), std::move(out_shape));
    if (in_vas != nullptr) {
      SymShape out_vas;
      for (size_t j = 0; j < vas_size; ++j) {
        out_vas.PushBack((*in_vas)[vas_offset + j]);
      }
      out_tensor.SetValueAsShape(std::move(out_vas));
    }
    vas_offset += vas_size;
    ctx.Set(name, std::move(out_tensor));
  }
}

} // namespace shapes::tensor
} // namespace ONNX_LIGHT_NAMESPACE::onnx_shapes
