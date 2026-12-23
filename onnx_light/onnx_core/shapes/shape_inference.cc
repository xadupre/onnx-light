// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/shapes/shape_inference.h"

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "onnx_proto/onnx_helper.h"
#include "onnx_proto/onnx_verify.h"

#include "onnx_core/expressions/expressions.h"
#include "onnx_core/graph/graph_manipulations.h"
#include "onnx_core/shapes/dispatch_table.h"

namespace ONNX_LIGHT_NAMESPACE::core::shapes {

void ShapesContext::PreserveRangeDimensions(TypeProto &inferred, const TypeProto &declared) const {
  const auto &ranges = DeclaredDimRanges();
  if (!UsesDimRange(declared, ranges)) {
    return;
  }
  const auto preserve_shape = [&](auto *tensor, const TensorShapeProto &shape) {
    if (!tensor->has_shape()) {
      *tensor->mutable_shape() = shape;
      return;
    }
    auto *updated = tensor->mutable_shape();
    EXT_ENFORCE_INVALID(updated->dim().size() == shape.dim().size(),
                        "Cannot preserve dimension ranges after a tensor rank change.");
    for (std::size_t i = 0; i < shape.dim().size(); ++i) {
      const auto &dim = shape.dim()[i];
      if (dim.has_dim_param() && ranges.contains(dim.dim_param().value())) {
        updated->ref_dim()[i] = dim;
      }
    }
  };
  const TypeProto *source = &declared;
  TypeProto *target = &inferred;
  while (source->value_case() == target->value_case()) {
    if (source->has_tensor_type()) {
      preserve_shape(target->mutable_tensor_type(), source->tensor_type().shape());
      return;
    }
    if (source->has_sparse_tensor_type()) {
      preserve_shape(target->mutable_sparse_tensor_type(), source->sparse_tensor_type().shape());
      return;
    }
    if (source->has_sequence_type()) {
      source = &source->sequence_type().elem_type();
      target = target->mutable_sequence_type()->mutable_elem_type();
    } else if (source->has_optional_type()) {
      source = &source->optional_type().elem_type();
      target = target->mutable_optional_type()->mutable_elem_type();
    } else if (source->has_map_type()) {
      source = &source->map_type().value_type();
      target = target->mutable_map_type()->mutable_value_type();
    } else {
      return;
    }
  }
  EXT_ENFORCE_INVALID(target->value_case() == TypeProto::VALUE_NOT_SET,
                      "Cannot preserve dimension ranges after a value type change.");
  *target = *source;
}

TypeProto ShapesContext::SequenceTypeFromDescriptor(const SymSequence &sequence) {
  TypeProto type;
  auto *tensor = type.mutable_sequence_type()->mutable_elem_type()->mutable_tensor_type();
  tensor->set_elem_type(TensorTypeToDataType(sequence.ElemDtype()));
  const auto &shapes = sequence.ElemShapes();
  if (sequence.HasElemShapes() && !shapes.empty() &&
      std::all_of(shapes.begin(), shapes.end(),
                  [&](const SymShape &shape) { return shape.Rank() == shapes.front().Rank(); })) {
    auto *shape = tensor->mutable_shape();
    for (std::size_t axis = 0; axis < shapes.front().Rank(); ++axis) {
      auto *dim = shape->add_dim();
      const auto &dimension = shapes.front()[axis];
      if (!std::all_of(shapes.begin(), shapes.end(),
                       [&](const SymShape &element) { return element[axis] == dimension; })) {
        continue;
      }
      if (dimension.IsInt()) {
        dim->set_dim_value(dimension.AsInt());
      } else if (dimension.IsExpr()) {
        dim->set_dim_param(dimension.AsExpr());
      }
    }
  }
  return type;
}

bool ShapesContext::ApplyInferredShape(ValueInfoProto &value) const {
  const std::string &name = value.name().value();
  if (name.empty()) {
    return false;
  }
  const bool typed = HasType(name);
  const bool ranged = value.has_type() && UsesDimRange(value.type(), DeclaredDimRanges());
  const bool ranged_sequence = !typed && ranged && value.type().has_sequence_type() &&
                               HasSequence(name) && GetSequence(name).HasElemDtype();
  if (typed || ranged_sequence) {
    TypeProto inferred = typed ? GetType(name) : SequenceTypeFromDescriptor(GetSequence(name));
    if (value.has_type() && value.type().has_denotation()) {
      inferred.set_denotation(value.type().denotation());
    }
    if (ranged) {
      PreserveRangeDimensions(inferred, value.type());
    }
    value.ref_type() = std::move(inferred);
    return true;
  }
  if (!Has(name)) {
    return false;
  }
  const auto &tensor = Get(name);
  if (!ranged) {
    return SymTensorToValueInfo(tensor, value);
  }
  ValueInfoProto inferred = value;
  if (!SymTensorToValueInfo(tensor, inferred)) {
    return false;
  }
  PreserveRangeDimensions(inferred.ref_type(), value.type());
  value = std::move(inferred);
  return true;
}

namespace {

// Recognizes domains supported by the built-in shape dispatcher.
bool IsSupportedDomain(const NodeProto &node) {
  return node.domain().empty() || node.domain() == kOnnxDomain || node.domain() == kOnnxMlDomain ||
         node.domain() == kOnnxPreviewDomain || node.domain() == kAiRtDomain ||
         node.domain() == kOnnxPreviewTrainingDomain;
}

void CheckOnnxDomain(const NodeProto &node) {
  EXT_ENFORCE_INVALID(IsSupportedDomain(node), "ComputeShapeNode: unsupported domain '",
                      node.domain(), "' for op '", node.op_type(), "'.");
}

std::string ShapeDispatchKey(const NodeProto &node) {
  return ONNX_LIGHT_NAMESPACE::NormaliseDispatchDomain(node) + ":" + node.op_type();
}

// Maps formal attribute names to concrete call-site attribute values.
using AttributeMap = std::unordered_map<std::string, const AttributeProto *>;

// Binds attribute references (``ref_attr_name``) in ``node`` against the
// call-site attribute values in ``attr_map``, recursing into subgraphs.
// A bound attribute keeps the callee's original name and copies only the
// value of the matching call-site attribute. An attribute referencing a
// name absent from ``attr_map`` is removed. This mirrors the semantics of
// ``onnx_lib``'s ``AttributeBinder`` without depending on ``onnx_lib``.
void BindNodeAttributes(NodeProto &node, const AttributeMap &attr_map) {
  auto &attributes = node.attribute();
  for (auto attr_iter = attributes.begin(); attr_iter != attributes.end();) {
    auto &attr = *attr_iter;
    if (!attr.ref_attr_name().empty()) {
      auto it = attr_map.find(attr.ref_attr_name());
      if (it != attr_map.end()) {
        const AttributeProto *replacement = it->second;
        // Copy the value of the call-site attribute, but retain the original name.
        std::string name = attr.name();
        attr = utils::CopyWithSharedTensorStorage(*replacement);
        attr.set_name(name);
        ++attr_iter;
      } else {
        attr_iter = attributes.erase(attr_iter);
      }
    } else {
      // Regular attributes: recurse into any graph-valued sub-graphs.
      if (attr.has_g()) {
        for (auto &sub_node : attr.mutable_g()->node()) {
          BindNodeAttributes(sub_node, attr_map);
        }
      }
      for (auto &subgraph : attr.graphs()) {
        for (auto &sub_node : subgraph.node()) {
          BindNodeAttributes(sub_node, attr_map);
        }
      }
      ++attr_iter;
    }
  }
}

void RewriteOmittedFunctionInputs(NodeProto &node,
                                  const std::unordered_set<std::string> &omitted_inputs);

void RewriteOmittedFunctionInputs(GraphProto &graph,
                                  const std::unordered_set<std::string> &omitted_inputs) {
  std::unordered_set<std::string> graph_omitted_inputs = omitted_inputs;
  for (const auto &input : graph.input())
    graph_omitted_inputs.erase(input.name());
  for (const auto &initializer : graph.initializer())
    graph_omitted_inputs.erase(initializer.name());
  for (const auto &initializer : graph.sparse_initializer())
    graph_omitted_inputs.erase(initializer.values().name());
  for (const auto &initializer : graph.extended_initializer())
    graph_omitted_inputs.erase(initializer.name());
  for (const auto &graph_node : graph.node())
    for (const auto &output : graph_node.output())
      graph_omitted_inputs.erase(output);

  if (!graph_omitted_inputs.empty()) {
    for (auto &graph_node : *graph.mutable_node())
      RewriteOmittedFunctionInputs(graph_node, graph_omitted_inputs);
  }
}

void RewriteOmittedFunctionInputs(NodeProto &node,
                                  const std::unordered_set<std::string> &omitted_inputs) {
  for (auto &input : node.ref_input()) {
    if (omitted_inputs.contains(input.value()))
      input = "";
  }
  for (auto &attr : *node.mutable_attribute()) {
    if (attr.has_g())
      RewriteOmittedFunctionInputs(*attr.mutable_g(), omitted_inputs);
    for (auto &subgraph : *attr.mutable_graphs())
      RewriteOmittedFunctionInputs(subgraph, omitted_inputs);
  }
}

void ScopeLocalFunctionOutputSymbols(ShapesContext &body, const ShapesContext &caller,
                                     const NodeProto &node, const FunctionProto &function,
                                     const std::unordered_set<std::string> &annotated_outputs,
                                     std::unordered_set<std::string> &annotation_symbols);

// Expands a single local-function call ``node`` into shape inference
// over ``func.node()`` with the function's input/output names rebound
// to the caller's names. Bound through positional binding of
// ``node.input(i)`` to ``func.input(i)`` and ``node.output(i)`` to
// ``func.output(i)``.
//
// The function body is processed in an isolated :cpp:class:`ShapesContext`
// that carries the function's own opset imports (falling back to the
// caller's opsets for any domain not redeclared by the function) and
// the same local-function map, so nested local-function calls are also
// supported.
void ExpandLocalFunctionCall(ShapesContext &ctx, const NodeProto &node, const FunctionProto &func,
                             std::unordered_set<std::string> *annotation_symbols) {
  EXT_ENFORCE_INVALID(node.input_size() == func.input_size(), "Local function '", func.name(),
                      "': expected ", func.input_size(), " inputs, got ", node.input_size(), ".");
  EXT_ENFORCE_INVALID(node.output_size() == func.output_size(), "Local function '", func.name(),
                      "': expected ", func.output_size(), " outputs, got ", node.output_size(),
                      ".");
  // Nested expansion creates fresh contexts, but shares the definition
  // pointers. Track the active definitions across those contexts and unwind
  // on inference errors as well as successful calls.
  static thread_local std::vector<const FunctionProto *> active;
  EXT_ENFORCE_INVALID(std::find(active.begin(), active.end(), &func) == active.end(),
                      "Recursive local function call: '", func.domain(), ":", func.name(), "'.");
  active.push_back(&func);
  struct PopActive {
    std::vector<const FunctionProto *> &stack;
    ~PopActive() { stack.pop_back(); }
  } pop_active{active};
  ShapesContext sub_ctx = ctx.MakeChildContext("function");
  sub_ctx.SetDeclaredDimRanges(ReadDimRanges(func));
  sub_ctx.set_events_enabled(false);
  sub_ctx.clear_event_callback();
  // Let the function's own opset imports override the inherited caller opsets.
  for (std::size_t i = 0; i < func.opset_import().size(); ++i) {
    const OperatorSetIdProto &osi = func.opset_import()[i];
    sub_ctx.SetOpsetVersion(osi.domain(), static_cast<int>(osi.version()));
  }
  // Positional binding: function input names take the descriptors of
  // the caller's input names.
  std::unordered_set<std::string> omitted_inputs;
  const int n_inputs = std::min(node.input_size(), func.input_size());
  for (int i = 0; i < n_inputs; ++i) {
    const std::string caller_name = node.input(i);
    const std::string callee_name = func.input(i);
    if (callee_name.empty()) {
      continue;
    }
    if (caller_name.empty()) {
      omitted_inputs.insert(callee_name);
      continue;
    }
    if (ctx.Has(caller_name) || ctx.HasType(caller_name) || ctx.HasSequence(caller_name)) {
      sub_ctx.CopyValueFrom(callee_name, ctx, caller_name);
    }
  }
  // Resolve linked attributes (``ref_attr_name``) in the function body
  // against the call-site node's attributes before running shape
  // inference. Attributes referencing a name not supplied by the call
  // site are removed (see ``BindNodeAttributes``).
  AttributeMap attr_map;
  for (const auto &attr : func.attribute_proto()) {
    attr_map[attr.name()] = &attr;
  }
  for (const auto &attr : node.attribute()) {
    attr_map[attr.name()] = &attr;
  }
  for (std::size_t i = 0; i < func.attribute().size(); ++i) {
    const std::string name = func.attribute(i);
    EXT_ENFORCE_INVALID(attr_map.find(name) != attr_map.end(), "Local function '", func.name(),
                        "': missing required attribute '", name, "'.");
  }
  // Recursively run shape inference on the function body, binding
  // attribute references on a per-node copy to avoid mutating ``func``.
  std::unordered_map<std::string, const ValueInfoProto *> declared_outputs;
  std::unordered_set<std::string> annotated_outputs;
  std::unordered_set<std::string> protected_symbols;
  for (const auto &value_info : func.value_info())
    declared_outputs[value_info.name()] = &value_info;
  for (std::size_t index = 0; index < func.node().size(); ++index) {
    const auto &fn_node = func.node()[index];
    sub_ctx.set_current_node_index(static_cast<int64_t>(index));
    NodeProto bound_node = utils::CopyWithSharedTensorStorage(fn_node);
    BindNodeAttributes(bound_node, attr_map);
    // Keep omitted arguments distinct from named arguments with unknown types,
    // including references captured by nested graphs.
    if (!omitted_inputs.empty())
      RewriteOmittedFunctionInputs(bound_node, omitted_inputs);
    if (TrySeedAnnotatedOutputsForUnknownCustomOp(sub_ctx, bound_node, declared_outputs))
      annotated_outputs.insert(bound_node.output().begin(), bound_node.output().end());
    else
      sub_ctx.ComputeShapeNode(bound_node, &protected_symbols);
  }
  ScopeLocalFunctionOutputSymbols(sub_ctx, ctx, node, func, annotated_outputs, protected_symbols);
  if (annotation_symbols != nullptr)
    annotation_symbols->merge(protected_symbols);
  // Map function outputs back to caller-visible names.
  const int n_outputs = std::min(node.output_size(), func.output_size());
  for (int i = 0; i < n_outputs; ++i) {
    const std::string callee_name = func.output(i);
    const std::string caller_name = node.output(i);
    if (caller_name.empty() || callee_name.empty()) {
      continue;
    }
    if (sub_ctx.Has(callee_name) || sub_ctx.HasType(callee_name) ||
        sub_ctx.HasSequence(callee_name)) {
      ctx.CopyValueFrom(caller_name, sub_ctx, callee_name);
    }
  }
}

using AnchorMap = std::unordered_map<std::string, SymTensor>;

// Records ``a == b`` (a constraint between two symbolic expressions) and,
// when their algebraic difference reduces to ``c*x - c*y`` (a coefficient
// map with exactly two non-zero entries of equal magnitude and opposite
// signs), also records the implied leaf-level equality ``x == y``. This
// lets output anchors like ``Y: [2*dnz]`` propagate down to intermediate
// tensors whose inferred shape uses a scaled symbol such as
// ``[2*NonZero_nz_nnz]`` — without the derived ``dnz == NonZero_nz_nnz``
// constraint, the canonicalisation pass would only rename the compound
// expression and leave the leaf occurrence of ``NonZero_nz_nnz``
// untouched.
void AddSymbolicConstraintWithLeafDerivation(ShapesContext &ctx, const std::string &a,
                                             const std::string &b) {
  ctx.AddConstraint(a, b);
  if (a == b) {
    return;
  }
  std::map<std::string, int64_t> diff;
  if (!expressions::try_simplify_two_expressions(a, b, diff)) {
    return;
  }
  if (diff.size() != 2) {
    return;
  }
  auto it = diff.begin();
  const std::string &name1 = it->first;
  const int64_t coeff1 = it->second;
  ++it;
  const std::string &name2 = it->first;
  const int64_t coeff2 = it->second;
  if (coeff1 + coeff2 != 0) {
    return;
  }
  if (name1.empty() || name2.empty() || name1 == name2) {
    return;
  }
  ctx.AddConstraint(name1, name2);
}

// Returns ``true`` when ``vi`` carries a tensor type with a shape field,
// including an empty shape for a scalar.
bool ValueInfoHasTensorShape(const ValueInfoProto &vi) {
  if (!vi.has_type() || !vi.type().has_tensor_type()) {
    return false;
  }
  return vi.type().tensor_type().has_shape();
}

bool SeedInputValueInfo(const ValueInfoProto &vi, ShapesContext &ctx) {
  const std::string name = vi.name();
  if (name.empty() || ctx.Has(name) || ctx.HasType(name) || ctx.HasSequence(name)) {
    return false;
  }
  if (vi.has_type() && vi.type().value_case() != TypeProto::VALUE_NOT_SET &&
      !ValueInfoHasTensorShape(vi)) {
    ctx.SetType(name, vi.type());
    return true;
  }
  SymTensor tensor;
  if (SymTensorFromValueInfo(vi, tensor)) {
    ctx.Set(name, std::move(tensor));
    return true;
  }
  return false;
}

void AddValueInfoAsAnchor(const ValueInfoProto &vi, AnchorMap &anchors) {
  const std::string name = vi.name();
  if (name.empty() || !ValueInfoHasTensorShape(vi)) {
    return;
  }
  SymTensor tensor;
  if (!SymTensorFromValueInfo(vi, tensor)) {
    return;
  }
  anchors.try_emplace(name, std::move(tensor));
}

// Collects anchors from ``graph.output`` only. Used for the
// "always-anchor outputs" pass that runs unconditionally so that user-
// declared output shape expressions (e.g. ``Y: [2*dnz]``) propagate
// into intermediate tensors via ``PropagateAnchorConstraintsIntoContext``
// regardless of whether ``prefill_with_value_info_output`` was set.
AnchorMap CollectGraphOutputAnchors(const GraphProto &graph) {
  AnchorMap anchors;
  for (int i = 0; i < graph.output_size(); ++i) {
    AddValueInfoAsAnchor(graph.output(i), anchors);
  }
  return anchors;
}

AnchorMap CollectGraphAnchors(const GraphProto &graph) {
  AnchorMap anchors = CollectGraphOutputAnchors(graph);
  // Outputs are considered more authoritative than value_info for the
  // same name (first insert wins).
  for (int i = 0; i < graph.value_info_size(); ++i) {
    AddValueInfoAsAnchor(graph.value_info(i), anchors);
  }
  return anchors;
}

// Merges ``anchor`` into ``inferred`` while privileging anchor information.
//
// The function returns the merged :cpp:class:`SymTensor` and, as a
// side effect, records any symbolic-dimension equality (``inferred``
// symbol ↔ ``anchor`` symbol) into ``ctx.AddConstraint``. It throws
// ``std::invalid_argument`` when the two descriptors are provably
// incompatible — different known element types, different ranks, or
// different concrete integer dimensions — so that callers learn early
// about contradictions instead of silently overwriting one side.
//
// The merge rules per field are:
//   - dtype/device: if both sides know a value, they must be equal,
//     otherwise the known side wins (kUndefined is "no information").
//   - rank: must match.
//   - per-dim: two equal dims are kept as-is; two different concrete
//     integers are a conflict; one concrete + one symbolic resolves to
//     the concrete value; two different symbolic expressions become
//     the anchor's symbol and an equality constraint is recorded.
//   - value_as_shape: same per-dim rules as above when both sides have
//     an annotation; otherwise the present annotation is kept.
//   - min/max bounds: a known bound is kept; when both are known the
//     tighter bound wins (higher min, lower max). Provably disjoint
//     intervals are a conflict.
// Returns std::nullopt when a conflict is detected
// (incompatible dtype/rank/dim/device/bounds). When ``error_out`` is
// non-null, a human-readable description of the conflict is written
// to it. Callers that require strict merging can promote the failure
// into an exception themselves; this function never throws on
// conflicts.
std::optional<SymTensor> MergeWithAnchor(ShapesContext &ctx, const std::string &name,
                                         const SymTensor &inferred, const SymTensor &anchor,
                                         std::string *error_out = nullptr) {
  // dtype: both known and different → conflict.
  if (inferred.Dtype() != TensorType::kUndefined && anchor.Dtype() != TensorType::kUndefined &&
      inferred.Dtype() != anchor.Dtype()) {
    if (error_out != nullptr) {
      *error_out = "MergeWithAnchor: incompatible element type for '" + name +
                   "': inferred has dtype " + std::to_string(static_cast<int>(inferred.Dtype())) +
                   ", anchor has dtype " + std::to_string(static_cast<int>(anchor.Dtype())) + ".";
    }
    return std::nullopt;
  }
  // Rank check.
  if (inferred.Shape().Rank() != anchor.Shape().Rank()) {
    if (error_out != nullptr) {
      *error_out = "MergeWithAnchor: incompatible rank for '" + name + "': inferred has rank " +
                   std::to_string(inferred.Shape().Rank()) + ", anchor has rank " +
                   std::to_string(anchor.Shape().Rank()) + ".";
    }
    return std::nullopt;
  }
  // Per-dim merge.
  SymShape merged_shape;
  for (std::size_t i = 0; i < inferred.Shape().Rank(); ++i) {
    const SymDim &di = inferred.Shape()[i];
    const SymDim &da = anchor.Shape()[i];
    // An empty-string symbolic anchor dim means the ValueInfoProto did
    // not declare a name nor a value for this position, so it carries
    // no constraint: keep the inferred dim.
    if (da.IsExpr() && da.AsExpr().empty()) {
      merged_shape.PushBack(di);
      continue;
    }
    if (di == da) {
      merged_shape.PushBack(di);
    } else if (di.IsInt() && da.IsInt()) {
      if (error_out != nullptr) {
        *error_out = "MergeWithAnchor: incompatible dim " + std::to_string(i) + " for '" + name +
                     "': inferred=" + std::to_string(di.AsInt()) +
                     ", anchor=" + std::to_string(da.AsInt()) + ".";
      }
      return std::nullopt;
    } else if (di.IsInt()) {
      // anchor is symbolic, inferred is concrete: keep the concrete one
      // but still record the anchor symbol equals the concrete value.
      ctx.AddConstraint(da.AsExpr(), std::to_string(di.AsInt()));
      merged_shape.PushBack(di);
    } else if (da.IsInt()) {
      // anchor is concrete, inferred is symbolic: privilege the
      // concrete anchor value but remember the symbol's binding.
      ctx.AddConstraint(di.AsExpr(), std::to_string(da.AsInt()));
      merged_shape.PushBack(da);
    } else {
      // Both symbolic and different: record the equality and privilege
      // the anchor's symbol.
      AddSymbolicConstraintWithLeafDerivation(ctx, di.AsExpr(), da.AsExpr());
      merged_shape.PushBack(da);
    }
  }
  // Start from the inferred tensor (it carries the data pointer, if any)
  // and overwrite the shape with the merged result. Element type and
  // device prefer the known side; when both are known and equal we keep
  // either (anchor wins by convention).
  TensorType merged_dtype = inferred.Dtype();
  if (anchor.Dtype() != TensorType::kUndefined) {
    merged_dtype = anchor.Dtype();
  }
  SymTensor out(inferred.Data(), merged_dtype, std::move(merged_shape));
  Device merged_device = inferred.GetDevice();
  if (anchor.GetDevice() != Device::kUndefined) {
    if (inferred.GetDevice() != Device::kUndefined && inferred.GetDevice() != anchor.GetDevice()) {
      if (error_out != nullptr) {
        *error_out = "MergeWithAnchor: incompatible device for '" + name + "'.";
      }
      return std::nullopt;
    }
    merged_device = anchor.GetDevice();
  }
  if (merged_device != Device::kUndefined) {
    out.SetDevice(merged_device);
  }
  // value_as_shape: merge per-dim with the same rules.
  if (inferred.HasValueAsShape() && anchor.HasValueAsShape()) {
    const SymShape &a = inferred.ValueAsShape();
    const SymShape &b = anchor.ValueAsShape();
    if (a.Rank() != b.Rank()) {
      if (error_out != nullptr) {
        *error_out = "MergeWithAnchor: incompatible value_as_shape rank for '" + name + "'.";
      }
      return std::nullopt;
    }
    SymShape merged_vas;
    for (std::size_t i = 0; i < a.Rank(); ++i) {
      const SymDim &di = a[i];
      const SymDim &da = b[i];
      if (da.IsExpr() && da.AsExpr().empty()) {
        merged_vas.PushBack(di);
        continue;
      }
      if (di == da) {
        merged_vas.PushBack(di);
      } else if (di.IsInt() && da.IsInt()) {
        if (error_out != nullptr) {
          *error_out = "MergeWithAnchor: incompatible value_as_shape dim for '" + name + "'.";
        }
        return std::nullopt;
      } else if (di.IsInt()) {
        ctx.AddConstraint(da.AsExpr(), std::to_string(di.AsInt()));
        merged_vas.PushBack(di);
      } else if (da.IsInt()) {
        ctx.AddConstraint(di.AsExpr(), std::to_string(da.AsInt()));
        merged_vas.PushBack(da);
      } else {
        ctx.AddConstraint(di.AsExpr(), da.AsExpr());
        merged_vas.PushBack(da);
      }
    }
    out.SetValueAsShape(std::move(merged_vas));
  } else if (anchor.HasValueAsShape()) {
    out.SetValueAsShape(anchor.ValueAsShape());
  } else if (inferred.HasValueAsShape()) {
    out.SetValueAsShape(inferred.ValueAsShape());
  }
  // min/max bounds.
  std::optional<double> merged_min;
  if (inferred.HasMin() && anchor.HasMin()) {
    merged_min = std::max(inferred.Min(), anchor.Min());
  } else if (inferred.HasMin()) {
    merged_min = inferred.Min();
  } else if (anchor.HasMin()) {
    merged_min = anchor.Min();
  }
  std::optional<double> merged_max;
  if (inferred.HasMax() && anchor.HasMax()) {
    merged_max = std::min(inferred.Max(), anchor.Max());
  } else if (inferred.HasMax()) {
    merged_max = inferred.Max();
  } else if (anchor.HasMax()) {
    merged_max = anchor.Max();
  }
  if (merged_min.has_value() && merged_max.has_value()) {
    if (*merged_min > *merged_max) {
      if (error_out != nullptr) {
        *error_out = "MergeWithAnchor: incompatible min/max bounds for '" + name + "'.";
      }
      return std::nullopt;
    }
    out.SetMinMax(*merged_min, *merged_max);
  } else {
    if (merged_min.has_value()) {
      out.SetMin(*merged_min);
    }
    if (merged_max.has_value()) {
      out.SetMax(*merged_max);
    }
  }
  return out;
}

void MergeAnchorsIntoContext(ShapesContext &ctx, const AnchorMap &anchors, bool strict = true) {
  for (const auto &kv : anchors) {
    const std::string &name = kv.first;
    const SymTensor &anchor = kv.second;
    if (ctx.HasEncodedValue(name) || (ctx.HasType(name) && ctx.GetType(name).has_struct_type())) {
      EXT_ENFORCE_INVALID(ctx.Has(name) && ctx.Get(name).Dtype() == anchor.Dtype() &&
                              ctx.Get(name).Shape() == anchor.Shape(),
                          "Structured output has an incompatible logical tensor annotation.");
      continue;
    }
    if (!ctx.Has(name)) {
      ctx.Set(name, SymTensor(anchor));
      continue;
    }
    std::string error;
    std::optional<SymTensor> merged = MergeWithAnchor(ctx, name, ctx.Get(name), anchor, &error);
    if (merged.has_value()) {
      if (*merged != ctx.Get(name)) {
        ctx.Set(name, std::move(*merged));
      }
      continue;
    }
    // Conflict between the inferred shape and the anchor.
    if (strict) {
      EXT_ENFORCE_INVALID(false, error);
    }
    // Lenient mode: the inferred shape may legitimately disagree
    // with the anchor (e.g. ``Resize`` has historically reported a
    // smaller output shape than the model declares). Skip the
    // anchor on conflict instead of aborting the whole pipeline so
    // that the well-formed anchors still drive constraint
    // propagation downstream.
  }
}

// Inserts the dim's expression as an anchor symbol, plus the individual
// tokens it references when it is a compound expression. Anchors coming
// from graph outputs / value_info often carry single symbolic names
// (e.g. ``"N"``) but they may also be arithmetic expressions such as
// ``"s0+seq_len"``. In the latter case we want both the expression and
// its leaf tokens (``s0`` and ``seq_len``) registered as "preferred"
// names so that ``rename_dynamic_dimensions`` can reuse them when
// canonicalising symbols inferred elsewhere in the graph.
void AddDimAnchorSymbols(const SymDim &dim, std::unordered_set<std::string> &symbols) {
  if (!dim.IsExpr()) {
    return;
  }
  const std::string &expr = dim.AsExpr();
  if (expr.empty()) {
    return;
  }
  symbols.insert(expr);
  const std::unordered_set<std::string> tokens = expressions::parse_expression_tokens(expr);
  for (const std::string &token : tokens) {
    if (!token.empty()) {
      symbols.insert(token);
    }
  }
}

std::unordered_set<std::string> CollectAnchorSymbols(const AnchorMap &anchors) {
  std::unordered_set<std::string> symbols;
  for (const auto &kv : anchors) {
    const SymTensor &tensor = kv.second;
    for (std::size_t i = 0; i < tensor.Shape().Rank(); ++i) {
      AddDimAnchorSymbols(tensor.Shape()[i], symbols);
    }
    if (tensor.HasValueAsShape()) {
      for (std::size_t i = 0; i < tensor.ValueAsShape().Rank(); ++i) {
        AddDimAnchorSymbols(tensor.ValueAsShape()[i], symbols);
      }
    }
  }
  return symbols;
}

// Collects the symbolic dim names attached to a value info entry (and
// the leaf tokens of any compound expressions) into ``symbols``.
void AddValueInfoSymbols(const ValueInfoProto &vi, std::unordered_set<std::string> &symbols) {
  if (!vi.has_type() || !vi.type().has_tensor_type()) {
    return;
  }
  const auto &shape = vi.type().tensor_type().shape();
  for (int j = 0; j < shape.dim_size(); ++j) {
    const auto &dim = shape.dim(j);
    if (!dim.has_dim_param()) {
      continue;
    }
    const std::string param = dim.dim_param();
    if (param.empty()) {
      continue;
    }
    symbols.insert(param);
    const std::unordered_set<std::string> tokens = expressions::parse_expression_tokens(param);
    for (const std::string &token : tokens) {
      if (!token.empty()) {
        symbols.insert(token);
      }
    }
  }
}

// Collects the symbolic dim names attached to graph inputs, graph outputs,
// and existing value_info entries (along with the leaf tokens of any
// compound expressions). These names are user-provided and must not be
// renamed by anchor-driven propagation: if an output anchor declares ``Y``
// as ``[ANCHOR, 4]`` while ``X`` is declared as ``[N, 4]`` and
// ``Y = Relu(X)``, the merge records the equality ``N == ANCHOR`` but the
// renaming pass should keep ``X`` as ``[N, 4]`` (and ``Y`` as
// ``[ANCHOR, 4]``) instead of forcing one symbol to become the other.
void AddGraphDeclaredSymbols(const GraphProto &graph, std::unordered_set<std::string> &symbols) {
  for (int i = 0; i < graph.input_size(); ++i) {
    AddValueInfoSymbols(graph.input(i), symbols);
  }
  for (int i = 0; i < graph.output_size(); ++i) {
    AddValueInfoSymbols(graph.output(i), symbols);
  }
  for (int i = 0; i < graph.value_info_size(); ++i) {
    AddValueInfoSymbols(graph.value_info(i), symbols);
  }
}

// Collects the symbolic dim names attached to graph inputs only (along with
// the leaf tokens of any compound expressions). Graph-input symbols are
// first-class, externally provided dimensions: when an internally computed
// compound expression (e.g. ``past_seq+seq``) is proven equal to such a
// symbol (e.g. ``total_seq``, the length of an ``attention_mask`` input),
// the input symbol is the authoritative name and the expression should
// collapse to it. Output-only symbols do not qualify, so a meaningful
// expression like ``b+c`` is preserved rather than rewritten to an opaque
// sibling output anchor.
void AddGraphInputSymbols(const GraphProto &graph, std::unordered_set<std::string> &symbols) {
  for (int i = 0; i < graph.input_size(); ++i) {
    AddValueInfoSymbols(graph.input(i), symbols);
  }
}

SymShape
RenameShapeWithReplacements(const SymShape &shape,
                            const std::unordered_map<std::string, std::string> &replacements) {
  SymShape renamed;
  for (std::size_t i = 0; i < shape.Rank(); ++i) {
    const SymDim &dim = shape[i];
    if (dim.IsInt()) {
      renamed.PushBack(dim.AsInt());
      continue;
    }
    const std::string &expr = dim.AsExpr();
    auto it = replacements.find(expr);
    if (it != replacements.end()) {
      renamed.PushBack(it->second);
      continue;
    }
    renamed.PushBack(expressions::rename_dynamic_expression(expr, replacements));
  }
  return renamed;
}

void ScopeLocalFunctionOutputSymbols(ShapesContext &body, const ShapesContext &caller,
                                     const NodeProto &node, const FunctionProto &function,
                                     const std::unordered_set<std::string> &annotated_outputs,
                                     std::unordered_set<std::string> &annotation_symbols) {
  const auto collect = [](const ShapesContext &context, const std::string &name,
                          std::unordered_set<std::string> &symbols) {
    if (context.Has(name) && !context.HasEncodedValue(name)) {
      const auto &tensor = context.Get(name);
      for (std::size_t index = 0; index < tensor.Shape().Rank(); ++index)
        AddDimAnchorSymbols(tensor.Shape()[index], symbols);
      if (tensor.HasValueAsShape())
        for (std::size_t index = 0; index < tensor.ValueAsShape().Rank(); ++index)
          AddDimAnchorSymbols(tensor.ValueAsShape()[index], symbols);
    }
    if (context.HasSequence(name)) {
      const auto &sequence = context.GetSequence(name);
      AddDimAnchorSymbols(sequence.Length(), symbols);
      for (const auto &shape : sequence.ElemShapes())
        for (std::size_t index = 0; index < shape.Rank(); ++index)
          AddDimAnchorSymbols(shape[index], symbols);
    }
    if (!context.HasType(name))
      return;
    std::unordered_set<const StructTypeProto *> visited;
    const auto visit = [&](const auto &self, const TypeProto &type) -> void {
      if (type.has_tensor_type()) {
        for (const auto &dimension : type.tensor_type().shape().dim())
          if (dimension.has_dim_param())
            AddDimAnchorSymbols(SymDim(dimension.dim_param().value()), symbols);
      } else if (type.has_sequence_type()) {
        self(self, type.sequence_type().elem_type());
      } else if (type.has_optional_type()) {
        self(self, type.optional_type().elem_type());
      } else if (type.has_map_type()) {
        self(self, type.map_type().value_type());
      } else if (type.has_struct_type()) {
        const auto &structure = context.ResolveStructType(type.struct_type());
        if (visited.insert(&structure).second)
          for (const auto &field : structure.structure().field())
            self(self, field.type());
      }
    };
    visit(visit, context.GetType(name));
  };
  std::unordered_set<std::string> inherited;
  for (const auto &input : node.input())
    if (!input.empty())
      collect(caller, input.value(), inherited);
  for (const auto &output : annotated_outputs)
    if (!output.empty())
      collect(body, output, annotation_symbols);
  inherited.insert(annotation_symbols.begin(), annotation_symbols.end());
  std::string prefix;
  for (const auto &output : node.output())
    if (!output.empty()) {
      prefix = "Function_" + std::to_string(output.value().size()) + "_";
      // Byte-wise encoding keeps arbitrary output names inside one expression identifier.
      constexpr char hex[] = "0123456789abcdef";
      for (const char character : output.value()) {
        const auto byte = static_cast<unsigned char>(character);
        prefix.push_back(hex[byte >> 4]);
        prefix.push_back(hex[byte & 0x0F]);
      }
      prefix.push_back('_');
      break;
    }
  std::unordered_set<std::string> symbols;
  for (const auto &output : function.output())
    if (!output.empty())
      collect(body, output.value(), symbols);
  std::unordered_map<std::string, std::string> replacements;
  for (const auto &expression : symbols)
    for (const auto &token : expressions::parse_expression_tokens(expression))
      if (!inherited.contains(token))
        replacements.try_emplace(token, body.InferredDimensionName(prefix + token));
  if (replacements.empty())
    return;
  const auto rename_type = [&](const auto &self, TypeProto &type) -> void {
    const auto rename_shape = [&](TensorShapeProto &shape) {
      for (auto &dimension : shape.ref_dim())
        if (dimension.has_dim_param()) {
          const auto found = replacements.find(dimension.dim_param().value());
          dimension.set_dim_param(
              found != replacements.end()
                  ? found->second
                  : expressions::rename_dynamic_expression(dimension.dim_param(), replacements));
        }
    };
    if (type.has_tensor_type() && type.tensor_type().has_shape())
      rename_shape(type.ref_tensor_type().ref_shape());
    else if (type.has_sparse_tensor_type() && type.sparse_tensor_type().has_shape())
      rename_shape(type.ref_sparse_tensor_type().ref_shape());
    else if (type.has_sequence_type())
      self(self, type.ref_sequence_type().ref_elem_type());
    else if (type.has_optional_type())
      self(self, type.ref_optional_type().ref_elem_type());
    else if (type.has_map_type())
      self(self, type.ref_map_type().ref_value_type());
  };
  // Data-dependent dimensions created inside a shared body are independent at
  // different call sites; input symbols and explicit custom annotations are not.
  for (const auto &output : function.output()) {
    const std::string name = output.value();
    if (body.HasEncodedValue(name))
      continue;
    std::optional<TypeProto> type;
    if (body.HasType(name)) {
      type = body.GetType(name);
      rename_type(rename_type, *type);
    }
    if (body.HasSequence(name)) {
      core::symbolic::SymSequence sequence(body.GetSequence(name));
      SymShape length;
      length.PushBack(sequence.Length());
      sequence.SetLength(RenameShapeWithReplacements(length, replacements)[0]);
      for (auto &shape : sequence.ElemShapes())
        shape = RenameShapeWithReplacements(shape, replacements);
      if (sequence != body.GetSequence(name) || (type && !type->Equals(body.GetType(name)))) {
        if (type)
          body.SetSequenceWithType(name, std::move(sequence), *type);
        else
          body.SetSequence(name, std::move(sequence));
      }
      continue;
    }
    if (!body.Has(name)) {
      if (type && !type->Equals(body.GetType(name)))
        body.SetType(name, *type);
      continue;
    }
    const auto &tensor = body.Get(name);
    const auto shape = RenameShapeWithReplacements(tensor.Shape(), replacements);
    SymShape values;
    if (tensor.HasValueAsShape())
      values = RenameShapeWithReplacements(tensor.ValueAsShape(), replacements);
    if (shape == tensor.Shape() && (!tensor.HasValueAsShape() || values == tensor.ValueAsShape()) &&
        (!type || type->Equals(body.GetType(name))))
      continue;
    SymTensor updated(tensor);
    updated.Shape() = shape;
    if (tensor.HasValueAsShape())
      updated.SetValueAsShape(std::move(values));
    if (type)
      body.SetTensorWithType(name, std::move(updated), *type);
    else
      body.Set(name, std::move(updated));
  }
}

void PropagateAnchorConstraintsIntoContext(ShapesContext &ctx, const AnchorMap &anchors,
                                           const GraphProto &graph) {
  if (ctx.ConstraintsSize() == 0) {
    return;
  }
  std::unordered_set<std::string> preferred = CollectAnchorSymbols(anchors);
  AddGraphDeclaredSymbols(graph, preferred);
  if (preferred.empty()) {
    return;
  }
  std::unordered_map<std::string, std::unordered_set<std::string>> constraints;
  for (const auto &c : ctx.Constraints()) {
    constraints[c.first].insert(c.second);
    constraints[c.second].insert(c.first);
  }
  std::unordered_map<std::string, std::string> replacements =
      expressions::rename_dynamic_dimensions(constraints, preferred);
  if (replacements.empty()) {
    return;
  }

  // Graph-input symbols (e.g. ``total_seq``) are authoritative anchors a
  // compound expression of other input symbols may collapse onto.
  std::unordered_set<std::string> input_symbols;
  AddGraphInputSymbols(graph, input_symbols);

  // Drop replacement entries whose key is a compound expression made
  // exclusively of leaf tokens that are themselves graph-declared
  // anchor symbols. These expressions (e.g. ``b+c`` when ``b`` and
  // ``c`` are graph inputs) are already authoritative, and rewriting
  // them to a sibling output anchor (e.g. ``e``) would erase the
  // user-meaningful expression.
  //
  // Exception: when the replacement target is itself a graph-input symbol
  // (e.g. ``past_seq+seq`` -> ``total_seq``, the length of an
  // ``attention_mask`` input), the single input dimension is the canonical
  // name and the compound expression should collapse onto it.
  for (auto it = replacements.begin(); it != replacements.end();) {
    const std::string &key = it->first;
    if (preferred.count(key) != 0) {
      ++it;
      continue;
    }
    const std::unordered_set<std::string> tokens = expressions::parse_expression_tokens(key);
    if (tokens.empty() || tokens.size() == 1) {
      ++it;
      continue;
    }
    bool all_preferred = true;
    for (const std::string &token : tokens) {
      if (preferred.count(token) == 0) {
        all_preferred = false;
        break;
      }
    }
    if (all_preferred && input_symbols.count(it->second) == 0) {
      it = replacements.erase(it);
    } else {
      ++it;
    }
  }
  if (replacements.empty()) {
    return;
  }
  std::vector<std::string> names;
  names.reserve(ctx.Tensors().size());
  for (const auto &kv : ctx.Tensors()) {
    names.push_back(kv.first);
  }

  for (const std::string &name : names) {
    if (ctx.HasEncodedValue(name)) {
      continue;
    }
    const SymTensor &tensor = ctx.Get(name);
    SymTensor updated(tensor);
    bool changed = false;

    SymShape renamed_shape = RenameShapeWithReplacements(tensor.Shape(), replacements);
    if (renamed_shape != tensor.Shape()) {
      updated.Shape() = std::move(renamed_shape);
      changed = true;
    }

    if (tensor.HasValueAsShape()) {
      SymShape renamed_value_shape =
          RenameShapeWithReplacements(tensor.ValueAsShape(), replacements);
      if (renamed_value_shape != tensor.ValueAsShape()) {
        updated.SetValueAsShape(std::move(renamed_value_shape));
        changed = true;
      }
    }

    if (changed) {
      ctx.Set(name, std::move(updated));
    }
  }

  // Final verification pass. Assuming outputs (and the leaf tokens of
  // their dim expressions) are registered as anchors, before returning
  // we double-check that every dim expression and every token inside
  // such an expression has been replaced by its equivalent anchor
  // wherever the ``replacements`` map provides one. The first rewrite
  // pass above can leave a shape stale when one of its dims was newly
  // populated by an earlier iteration over ``names`` (for example a
  // ``value_as_shape`` entry copied verbatim from another tensor), so
  // we repeat the rewrite until ``ctx`` reaches a fixed point.
  bool dirty = true;
  int max_iters = 4;
  while (dirty && max_iters-- > 0) {
    dirty = false;
    for (const std::string &name : names) {
      const SymTensor &tensor = ctx.Get(name);
      SymTensor updated(tensor);
      bool changed = false;
      SymShape renamed_shape = RenameShapeWithReplacements(tensor.Shape(), replacements);
      if (renamed_shape != tensor.Shape()) {
        updated.Shape() = std::move(renamed_shape);
        changed = true;
      }
      if (tensor.HasValueAsShape()) {
        SymShape renamed_value_shape =
            RenameShapeWithReplacements(tensor.ValueAsShape(), replacements);
        if (renamed_value_shape != tensor.ValueAsShape()) {
          updated.SetValueAsShape(std::move(renamed_value_shape));
          changed = true;
        }
      }
      if (changed) {
        ctx.Set(name, std::move(updated));
        dirty = true;
      }
    }
  }
}

// Dispatches a single ``NodeProto`` to the matching shape-inference
// implementation (model-local function expansion, custom callback, or
// built-in dispatch-table entry) and stores the resulting output
// descriptors in ``ctx``. Shared by :cpp:func:`ShapesContext::ComputeShapeNode`,
// which wraps this with optional event logging.
void DispatchComputeShapeNode(ShapesContext &ctx, const NodeProto &node,
                              std::unordered_set<std::string> *annotation_symbols,
                              const std::unordered_set<std::string> *changed_captures) {
  // Model-local function calls bypass the domain check (their domain
  // is arbitrary) and the op-type dispatch table; they are expanded
  // by recursively running shape inference on the FunctionProto body.
  const std::string op_type = node.op_type();
  const std::string local_key =
      ShapesContext::LocalFunctionKey(node.domain(), op_type, node.overload());
  if (const FunctionProto *func = ctx.GetLocalFunction(local_key); func != nullptr) {
    ctx.CheckInputsAvailable(node);
    ctx.CheckOutputsNotAvailable(node);
    ExpandLocalFunctionCall(ctx, node, *func, annotation_symbols);
    return;
  }
  if (const ShapesContext::CustomComputeShapeFn *custom_shape_fn =
          ctx.GetCustomShapeInferenceFunction(node.domain(), op_type);
      custom_shape_fn != nullptr) {
    ctx.CheckInputsAvailable(node);
    ctx.CheckOutputsNotAvailable(node);
    (*custom_shape_fn)(ctx, node);
    return;
  }
  const std::string key = ShapeDispatchKey(node);
  const auto &table = DispatchTable();
  auto it = table.find(key);
  if (it == table.end()) {
    CheckOnnxDomain(node);
  }
  ctx.CheckInputsAvailable(node);
  ctx.CheckOutputsNotAvailable(node);
  EXT_ENFORCE_INVALID(it != table.end(), "ComputeShapeNode: unsupported op_type '", op_type,
                      "' in domain '", ONNX_LIGHT_NAMESPACE::NormaliseDispatchDomain(node), "'.");
  if (changed_captures != nullptr) {
    if (const auto refresh = FindRefreshSubgraphShapesFn(key); refresh != nullptr) {
      refresh(ctx, node, *changed_captures);
      return;
    }
  }
  it->second(ctx, node);
}

} // namespace

bool CanSeedAnnotatedOutputsForUnknownCustomOp(
    const ShapesContext &ctx, const NodeProto &node,
    const std::unordered_map<std::string, const ValueInfoProto *> &declared_outputs) {
  if (IsSupportedDomain(node) || HasShapeInference(ctx, node)) {
    return false;
  }
  bool has_output = false;
  for (const auto &name : node.output()) {
    if (name.empty())
      continue;
    has_output = true;
    auto it = declared_outputs.find(name);
    if (it == declared_outputs.end() || !ValueInfoHasTensorShape(*it->second) ||
        DataTypeToTensorType(it->second->type().tensor_type().elem_type()) ==
            TensorType::kUndefined) {
      return false;
    }
  }
  return has_output;
}

bool TrySeedAnnotatedOutputsForUnknownCustomOp(
    ShapesContext &ctx, const NodeProto &node,
    const std::unordered_map<std::string, const ValueInfoProto *> &declared_outputs) {
  if (!CanSeedAnnotatedOutputsForUnknownCustomOp(ctx, node, declared_outputs))
    return false;
  ctx.CheckInputsAvailable(node);
  ctx.CheckOutputsNotAvailable(node);
  for (const auto &name : node.output()) {
    if (!name.empty())
      SeedInputValueInfo(*declared_outputs.at(name), ctx);
  }
  return true;
}

void ShapesContext::RegisterSubgraphContext(int64_t node_index, const std::string &attr_name,
                                            ShapesContext context) {
  subgraph_contexts_[SubgraphContextKey(node_index, attr_name)] =
      std::make_shared<ShapesContext>(std::move(context));
}

void ShapesContext::RemoveSubgraphContexts(int64_t node_index) {
  auto it = subgraph_contexts_.lower_bound({node_index, {}});
  while (it != subgraph_contexts_.end() && it->first.first == node_index) {
    it = subgraph_contexts_.erase(it);
  }
}

void ShapesContext::RefreshSubgraphShapes(const std::string &attr_name, const GraphProto &graph,
                                          const std::unordered_set<std::string> &changed_captures) {
  auto &child = *subgraph_contexts_.at({current_node_index_, attr_name});
  std::unordered_set<std::string> changed_values;
  for (const auto &name : core::graph::CollectExternalInputs(graph)) {
    if (changed_captures.contains(name)) {
      child.Remove(name);
      child.CopyValueFrom(name, *this, name);
      changed_values.insert(name);
    }
  }
  if (!changed_values.empty()) {
    const auto first_new_event = child.Events().size();
    child.ComputeShapeGraphNodes(graph, &changed_values);
    if (events_enabled()) {
      const auto &events = child.Events();
      for (std::size_t i = first_new_event; i < events.size(); ++i) {
        Events().push_back(events[i]);
      }
    }
  }
}

void ShapesContext::LogSetEvent(const std::string &name, const SymTensor &tensor) {
  ShapeEvent ev;
  ev.action = Has(name) ? ShapeEventAction::kReplace : ShapeEventAction::kAdd;
  ev.name = name;
  ev.data_type = static_cast<int32_t>(TensorTypeToDataType(tensor.Dtype()));
  ev.node_index = current_node_index_;
  ev.subgraph_node_index = current_subgraph_node_index_;
  ev.subgraph_attr_name = current_subgraph_attr_name_;
  const SymShape &shape = tensor.Shape();
  ev.shape.reserve(shape.Rank());
  for (std::size_t i = 0; i < shape.Rank(); ++i) {
    const SymDim &d = shape[i];
    ev.shape.push_back(d.IsInt() ? std::to_string(d.AsInt()) : d.AsExpr());
  }
  events_.push_back(std::move(ev));
  EmitEvent(events_.back());
}

void ShapesContext::LogConstraintEvent(ShapeEventAction action, const std::string &lhs,
                                       const std::string &rhs) {
  ShapeEvent ev;
  ev.action = action;
  ev.data_type = static_cast<int32_t>(TensorProto::DataType::UNDEFINED);
  ev.inputs = {lhs, rhs};
  ev.node_index = current_node_index_;
  ev.subgraph_node_index = current_subgraph_node_index_;
  ev.subgraph_attr_name = current_subgraph_attr_name_;
  events_.push_back(std::move(ev));
  EmitEvent(events_.back());
}

void ShapesContext::AppendComputeNodeEvent(const std::string &op_domain, const std::string &op_type,
                                           std::vector<std::string> inputs) {
  ShapeEvent ev;
  ev.action = ShapeEventAction::kComputeNode;
  ev.data_type = static_cast<int32_t>(TensorProto::DataType::UNDEFINED);
  ev.op_domain = op_domain;
  ev.op_type = op_type;
  ev.inputs = std::move(inputs);
  ev.node_index = current_node_index_;
  ev.subgraph_node_index = current_subgraph_node_index_;
  ev.subgraph_attr_name = current_subgraph_attr_name_;
  events_.push_back(std::move(ev));
  EmitEvent(events_.back());
}

void ShapesContext::CheckInputsAvailable(const NodeProto &node) const {
  for (int i = 0; i < node.input_size(); ++i) {
    const std::string name = node.input(i);
    if (name.empty()) {
      continue;
    }
    EXT_ENFORCE_INVALID(Has(name) || HasType(name) || HasSequence(name),
                        "CheckInputsAvailable: input '", name, "' of op '", node.op_type(),
                        "' is missing from ShapesContext.");
  }
}

void ShapesContext::CheckOutputsNotAvailable(const NodeProto &node) const {
  for (int i = 0; i < node.output_size(); ++i) {
    const std::string name = node.output(i);
    if (name.empty()) {
      continue;
    }
    EXT_ENFORCE_INVALID(!Has(name) && !HasType(name) && !HasSequence(name),
                        "CheckOutputsNotAvailable: output '", name, "' of op '", node.op_type(),
                        "' is already present in ShapesContext.");
  }
}

void ShapesContext::ComputeShapeNode(const NodeProto &node,
                                     std::unordered_set<std::string> *annotation_symbols) {
  ComputeShapeNode(node, annotation_symbols, nullptr);
}

void ShapesContext::ComputeShapeNode(const NodeProto &node,
                                     std::unordered_set<std::string> *annotation_symbols,
                                     const std::unordered_set<std::string> *changed_captures) {
  RemoveNodeConstraints(node);
  struct RestoreConstraintOwner {
    std::string &owner;
    std::string previous;
    ~RestoreConstraintOwner() { owner = std::move(previous); }
  } restore_owner{constraint_owner_, std::move(constraint_owner_)};
  constraint_owner_ = ConstraintOwner(node);
  const bool preserving =
      (node.domain().empty() || node.domain() == kOnnxDomain) &&
      (node.op_type() == "Identity" || node.op_type() == "If" || node.op_type() == "Loop");
  const bool local_function =
      GetLocalFunction(LocalFunctionKey(node.domain(), node.op_type(), node.overload())) != nullptr;
  const bool custom_inference =
      GetCustomShapeInferenceFunction(node.domain(), node.op_type()) != nullptr;
  const bool structured_inference = AcceptsStructuredShapeInputs(node.domain(), node.op_type());
  for (const auto &input : node.input()) {
    const std::string name = input;
    EXT_ENFORCE_INVALID(
        preserving || local_function || custom_inference || structured_inference ||
            (!HasEncodedValue(name) && (!HasType(name) || !HasStructuredType(GetType(name)))),
        "ComputeShapeNode: structured/encoded inference is unsupported for op '", node.op_type(),
        "'.");
  }
  // Only capture input names when event logging is active so that the
  // default path stays free of bookkeeping overhead, mirroring
  // ``onnx_kernels::RunNode``.
  const bool logging = events_enabled_;

  DispatchComputeShapeNode(*this, node, annotation_symbols, changed_captures);
  if (annotation_symbols != nullptr && !local_function && !custom_inference &&
      !subgraph_contexts_.empty()) {
    for (const auto &attribute : node.attribute()) {
      if (attribute.has_g() && HasSubgraphContext(current_node_index_, attribute.name())) {
        const auto &symbols =
            GetSubgraphContext(current_node_index_, attribute.name()).graph_annotation_symbols_;
        annotation_symbols->insert(symbols.begin(), symbols.end());
      }
    }
  }

  if (logging) {
    std::vector<std::string> inputs;
    inputs.reserve(static_cast<size_t>(node.input_size()));
    for (int i = 0; i < node.input_size(); ++i) {
      inputs.push_back(node.input(i));
    }
    AppendComputeNodeEvent(ONNX_LIGHT_NAMESPACE::NormaliseDispatchDomain(node), node.op_type(),
                           std::move(inputs));
  }
}

void ShapesContext::ComputeShapes(const utils::RepeatedProtoField<NodeProto> &nodes) {
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    current_node_index_ = static_cast<int64_t>(i);
    ComputeShapeNode(nodes[i]);
  }
  current_node_index_ = -1;
}

void ShapesContext::ComputeShapeGraph(const GraphProto &graph, const DimRanges &outer_ranges) {
  SetDeclaredDimRanges(ReadDimRanges(graph, outer_ranges));
  graph_annotation_symbols_.clear();
  ModelProto declarations;
  declarations.ref_struct_types() = StructTypes();
  StructTypeCatalogue catalogue;
  catalogue.Build(declarations);
  for (const auto &vi : graph.input()) {
    if (vi.has_type() && vi.type().value_case() != TypeProto::VALUE_NOT_SET) {
      catalogue.ValidateType(vi.type());
    }
  }
  for (const auto &vi : graph.output()) {
    if (vi.has_type() && vi.type().value_case() != TypeProto::VALUE_NOT_SET) {
      catalogue.ValidateType(vi.type());
    }
  }
  for (const auto &vi : graph.value_info()) {
    if (vi.has_type() && vi.type().value_case() != TypeProto::VALUE_NOT_SET) {
      catalogue.ValidateType(vi.type());
    }
  }
  // Seed initializers first so that they shadow any duplicate input
  // (an ONNX initializer may appear both in ``graph.initializer()``
  // and ``graph.input()``; the initializer wins).
  current_node_index_ = -2;
  for (const auto &initializer : graph.extended_initializer()) {
    EXT_ENFORCE_INVALID(initializer.has_value(), "Extended initializer has no payload.");
    // Charts are validated but no type describes them.
    if (initializer.has_view()) {
      catalogue.ValidateView(initializer.view(), true, &graph);
      const auto &view = initializer.view();
      const auto input = std::find_if(graph.input().begin(), graph.input().end(),
                                      [&](const auto &vi) { return vi.name() == view.name(); });
      if (input == graph.input().end()) {
        SetType(view.name(), ViewTypeFromView(view));
      } else if (input->has_type() && input->type().value_case() != TypeProto::VALUE_NOT_SET) {
        // An overridable default is validated but cannot specialize its public input.
        std::string difference;
        EXT_ENFORCE_INVALID(input->type().has_view_type() &&
                                CompatibleViewType(input->type().view_type(),
                                                   ViewTypeFromView(view).view_type(), &difference),
                            "ComputeShapeGraph: view default is incompatible with input '",
                            view.name(), "'", difference.empty() ? "" : ": ", difference, ".");
      }
    }
    if (initializer.has_chart())
      catalogue.ValidateChart(initializer.chart(), true, &graph);
    if (!initializer.has_paged_cache())
      continue;
    const auto &init = initializer.paged_cache();
    const auto input = std::find_if(graph.input().begin(), graph.input().end(),
                                    [&](const auto &vi) { return vi.name() == init.name(); });
    catalogue.ValidatePagedCache(
        init, true, input != graph.input().end() && input->has_type() ? &input->type() : nullptr);
    if (input == graph.input().end()) {
      TypeProto type;
      type.mutable_struct_type();
      SetType(init.name(), type);
    }
  }
  for (const auto &initializer : graph.extended_initializer()) {
    if (!initializer.has_encoded_value())
      continue;
    const auto &init = initializer.encoded_value();
    const auto input = std::find_if(graph.input().begin(), graph.input().end(),
                                    [&](const auto &vi) { return vi.name() == init.name(); });
    if (input == graph.input().end()) {
      SetEncodedValue(init.name(), init);
      continue;
    }
    // An overridable default is validated but cannot specialize its public input.
    catalogue.ValidateEncodedValue(init);
    if (input->has_type()) {
      TypeProto actual;
      if (init.has_struct_type() && !(input->type().has_tensor_type() && init.has_logical_type())) {
        actual.ref_struct_type() = init.ref_struct_type();
      } else {
        actual = init.ref_logical_type();
      }
      EXT_ENFORCE_INVALID(CompatibleEncodedDefault(input->type(), actual),
                          "ComputeShapeGraph: encoded default is incompatible with input '",
                          init.name(), "'.");
    }
  }
  for (std::size_t i = 0; i < graph.initializer().size(); ++i) {
    const TensorProto &init = graph.initializer()[i];
    const std::string name = init.name();
    if (name.empty() || Has(name)) {
      continue;
    }
    SymTensor tensor;
    if (SymTensorFromTensorProto(init, tensor)) {
      Set(name, std::move(tensor));
    }
  }
  for (const auto &init : graph.sparse_initializer()) {
    const std::string name = init.values().name();
    const TensorType dtype = DataTypeToTensorType(init.values().data_type());
    if (name.empty() || Has(name) || dtype == TensorType::kUndefined) {
      continue;
    }
    // Sparse values describe only nonzero entries, not the logical tensor's shape or data.
    SymShape shape;
    for (const int64_t dim : init.dims()) {
      shape.PushBack(SymDim(dim));
    }
    Set(name, SymTensor(nullptr, dtype, std::move(shape)));
  }
  // Then seed graph inputs (skipping those already known via the
  // initializers or via outer-scope entries carried in ``*this``).
  current_node_index_ = -1;
  for (std::size_t i = 0; i < graph.input().size(); ++i) {
    const ValueInfoProto &vi = graph.input()[i];
    SeedInputValueInfo(vi, *this);
  }
  ComputeShapeGraphNodes(graph, nullptr);
}

void ShapesContext::ComputeShapeGraphNodes(const GraphProto &graph,
                                           std::unordered_set<std::string> *changed_values) {
  std::unordered_map<std::string, const ValueInfoProto *> declared_outputs;
  for (const auto &vi : graph.value_info()) {
    declared_outputs[vi.name()] = &vi;
  }
  for (const auto &vi : graph.output()) {
    declared_outputs[vi.name()] = &vi;
  }
  std::unordered_set<std::string> deferred_values;
  for (std::size_t i = 0; i < graph.node().size(); ++i) {
    const NodeProto &node = graph.node()[i];
    current_node_index_ = static_cast<int64_t>(i);
    const auto missing_output = [&](const auto &name) {
      return !name.empty() && !Has(name) && !HasType(name) && !HasSequence(name);
    };
    bool infer = true;
    if (changed_values != nullptr) {
      const auto inputs = core::graph::CollectNodeInputs(node);
      infer = std::any_of(inputs.begin(), inputs.end(),
                          [&](const auto &name) { return changed_values->contains(name); });
      if (infer) {
        RemoveNodeConstraints(node);
        for (const auto &output : node.output()) {
          if (!output.empty()) {
            Remove(output);
            changed_values->insert(output.value());
          }
        }
      } else if (std::none_of(node.output().begin(), node.output().end(), missing_output)) {
        continue;
      }
    }
    if (infer && TrySeedAnnotatedOutputsForUnknownCustomOp(*this, node, declared_outputs)) {
      for (const auto &output : node.output())
        if (!output.empty())
          AddValueInfoSymbols(*declared_outputs.at(output), graph_annotation_symbols_);
      continue;
    }
    // Defer registered tensor inference only when an input's rank or an upstream
    // inference result is unavailable. Do not mask missing inputs or custom errors.
    if (!ShapeInputsAvailable(*this, node) && DispatchTable().count(ShapeDispatchKey(node)) != 0 &&
        GetLocalFunction(LocalFunctionKey(node.domain(), node.op_type(), node.overload())) ==
            nullptr &&
        GetCustomShapeInferenceFunction(node.domain(), node.op_type()) == nullptr) {
      bool defer = false;
      bool plain_tensor_inputs = true;
      for (const auto &name : core::graph::CollectNodeInputs(node)) {
        if (name.empty())
          continue;
        const bool has_type = HasType(name);
        if (HasEncodedValue(name) || HasSequence(name) ||
            (has_type && !GetType(name).has_tensor_type()) ||
            (!Has(name) && !has_type && deferred_values.count(name) == 0)) {
          plain_tensor_inputs = false;
          break;
        }
        if (!Has(name) &&
            (!has_type || !AcceptsTypeOnlyTensorShapeInputs(node.domain(), node.op_type()))) {
          defer = true;
        }
      }
      if (plain_tensor_inputs && defer) {
        if (!infer) {
          for (const auto &output : node.output()) {
            if (missing_output(output)) {
              deferred_values.insert(output);
            }
          }
          continue;
        }
        if (changed_values != nullptr) {
          RemoveSubgraphContexts(current_node_index_);
        }
        CheckOutputsNotAvailable(node);
        for (const auto &output : node.output()) {
          if (output.empty())
            continue;
          const auto declared = declared_outputs.find(output);
          if (declared == declared_outputs.end() || !declared->second->has_type() ||
              !declared->second->type().has_tensor_type() ||
              !SeedInputValueInfo(*declared->second, *this)) {
            deferred_values.insert(output);
          }
        }
        continue;
      }
    }
    if (infer) {
      ComputeShapeNode(node, &graph_annotation_symbols_, changed_values);
    }
  }
  current_node_index_ = -1;
  for (const auto &vi : graph.output()) {
    if (vi.has_type() && HasStructuredType(vi.type())) {
      EXT_ENFORCE_INVALID(HasType(vi.name()),
                          "ComputeShapeGraph: no inferred type for structured output '", vi.name(),
                          "'.");
      std::string difference;
      const TypeProto &inferred = GetType(vi.name());
      const bool compatible =
          vi.type().has_view_type() && inferred.has_view_type()
              ? CompatibleViewType(vi.type().view_type(), inferred.view_type(), &difference)
              : SameDeclaredType(inferred, vi.type(), &difference);
      EXT_ENFORCE_INVALID(compatible,
                          "ComputeShapeGraph: incompatible structured output type for '", vi.name(),
                          "': ", difference);
    }
  }
}

void ShapesContext::ComputeShapeModel(const ModelProto &model,
                                      bool prefill_with_value_info_output) {
  // A new model introduces a new declaration scope, including when it has no declarations.
  for (const auto &entry : encoded_values_) {
    tensors_.erase(entry.first);
    sequences_.erase(entry.first);
    types_.erase(entry.first);
  }
  encoded_values_.clear();
  for (auto it = types_.begin(); it != types_.end();) {
    if (HasStructuredType(it->second)) {
      tensors_.erase(it->first);
      sequences_.erase(it->first);
      it = types_.erase(it);
    } else {
      ++it;
    }
  }
  ClearSubgraphContexts();
  SetStructTypes(model.ref_struct_types());
  for (std::size_t i = 0; i < model.opset_import().size(); ++i) {
    const OperatorSetIdProto &osi = model.opset_import()[i];
    SetOpsetVersion(osi.domain(), static_cast<int>(osi.version()));
  }
  // Register every model-local function so node-level dispatch can
  // expand calls to them. The pointers reference entries owned by
  // ``model`` and remain valid for the duration of this call.
  for (std::size_t i = 0; i < model.functions().size(); ++i) {
    ValidateDimRanges(model.functions()[i]);
    SetLocalFunction(&model.functions()[i]);
  }
  EXT_ENFORCE_INVALID(model.has_graph(),
                      "ComputeShapeModel: the ModelProto has no graph to run shape inference on.");
  // Graph outputs are always registered as anchors so that the
  // user-authored output dim expressions (for example ``Y: [2*dnz]``)
  // are propagated back into the intermediate tensors via the symbolic
  // constraint solver. Output anchors are merged leniently: a shape
  // mismatch between an output anchor and the freshly inferred shape
  // is treated as a pre-existing inference imperfection and silently
  // skipped instead of aborting the whole pass. When
  // ``prefill_with_value_info_output`` is set, ``value_info`` entries
  // are additionally registered as anchors and the full anchor set is
  // merged strictly, matching the long-standing prefill contract.
  AnchorMap anchors = prefill_with_value_info_output ? CollectGraphAnchors(model.graph())
                                                     : CollectGraphOutputAnchors(model.graph());
  ComputeShapeGraph(model.graph());
  if (!anchors.empty()) {
    MergeAnchorsIntoContext(*this, anchors, /*strict=*/prefill_with_value_info_output);
    PropagateAnchorConstraintsIntoContext(*this, anchors, model.graph());
  }
}

namespace {

template <typename GraphOrFunction>
void ApplyInferredShapesToValueInfo(const ShapesContext &ctx, GraphOrFunction &graph,
                                    const std::unordered_set<std::string> &seeded,
                                    const std::unordered_set<std::string> &output_names) {
  // Track existing value_info entries to avoid creating duplicates;
  // update them in place when the name matches.
  std::unordered_set<std::string> existing_value_info;
  for (int i = 0; i < graph.value_info_size(); ++i) {
    ValueInfoProto &vi = *graph.mutable_value_info(i);
    existing_value_info.insert(vi.name());
    ctx.ApplyInferredShape(vi);
  }
  // Append a new value_info entry for every other inferred tensor.
  // Iteration order over the unordered map is not specified, so the
  // names are gathered and sorted to make the output deterministic.
  std::vector<std::string> new_names;
  new_names.reserve(ctx.Tensors().size());
  for (const auto &kv : ctx.Tensors()) {
    const std::string &name = kv.first;
    if (name.empty() || seeded.count(name) != 0 || output_names.count(name) != 0 ||
        existing_value_info.count(name) != 0) {
      continue;
    }
    new_names.push_back(name);
  }
  for (const auto &kv : ctx.Types()) {
    const std::string &name = kv.first;
    if (!ctx.Has(name) && !name.empty() && seeded.count(name) == 0 &&
        output_names.count(name) == 0 && existing_value_info.count(name) == 0) {
      new_names.push_back(name);
    }
  }
  std::sort(new_names.begin(), new_names.end());
  for (const std::string &name : new_names) {
    if (ctx.HasType(name)) {
      ValueInfoProto *vi = graph.add_value_info();
      vi->set_name(name);
      vi->ref_type() = ctx.GetType(name);
      continue;
    }
    const SymTensor &tensor = ctx.Get(name);
    if (TensorTypeToDataType(tensor.Dtype()) == TensorProto::DataType::UNDEFINED) {
      continue;
    }
    ValueInfoProto *vi = graph.add_value_info();
    vi->set_name(name);
    SymTensorToValueInfo(tensor, *vi);
  }
}

} // namespace

void ShapesContext::ApplyInferredShapesToGraph(GraphProto &graph) const {
  // Names that already have authoritative type/shape information in
  // the proto and must not be overwritten.
  std::unordered_set<std::string> seeded;
  for (std::size_t i = 0; i < graph.input().size(); ++i) {
    seeded.insert(graph.input()[i].name());
  }
  for (std::size_t i = 0; i < graph.initializer().size(); ++i) {
    seeded.insert(graph.initializer()[i].name());
  }
  for (const auto &init : graph.sparse_initializer()) {
    seeded.insert(init.values().name());
  }
  for (const auto &init : graph.extended_initializer()) {
    seeded.insert(init.name());
  }
  // Update graph outputs in place.
  std::unordered_set<std::string> output_names;
  for (int i = 0; i < graph.output_size(); ++i) {
    ValueInfoProto &vi = *graph.mutable_output(i);
    output_names.insert(vi.name());
    ApplyInferredShape(vi);
  }
  ApplyInferredShapesToValueInfo(*this, graph, seeded, output_names);
}

void ShapesContext::ApplyInferredShapesToFunction(FunctionProto &function) const {
  ApplyInferredShapesToValueInfo(*this, function, {}, {});
}

void ShapesContext::ApplyInferredShapesToModel(ModelProto &model) const {
  EXT_ENFORCE_INVALID(
      model.has_graph(),
      "ApplyInferredShapesToModel: the ModelProto has no graph to write shape inference into.");
  ApplyInferredShapesToGraph(*model.mutable_graph());
}

void InferShapesModel(ModelProto &model, bool prefill_with_value_info_output) {
  ShapesContext ctx;
  ctx.ComputeShapeModel(model, prefill_with_value_info_output);
  ctx.ApplyInferredShapesToModel(model);
}

} // namespace ONNX_LIGHT_NAMESPACE::core::shapes
