// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/shapes/shapes_context.h"

#include <algorithm>
#include <string>
#include <utility>

#include "onnx_core/expressions/expressions.h"
#include "onnx_core/graph/graph_manipulations.h"
#include "onnx_core/light_op_schema/frame_rules.h"
#include "onnx_core/shapes/dispatch_table.h"
#include "onnx_proto/onnx_helper.h"
#include "onnx_proto/onnx_verify.h"

namespace ONNX_LIGHT_NAMESPACE::core::shapes {

void ShapesContext::EnableDimensionNameTracking() {
  EXT_ENFORCE_INVALID(Empty() && !dimension_names_,
                      "Dimension name tracking must be enabled on an empty context.");
  dimension_names_ = std::make_shared<DimensionNames>();
  dimension_scope_.first = std::make_shared<DimensionScopeRoot>();
}

void ShapesContext::ShareDimensionNames(const ShapesContext &parent) {
  EXT_ENFORCE_INVALID(parent.dimension_names_, "The enclosing dimension namespace is not tracked.");
  if (dimension_names_ == parent.dimension_names_) {
    return;
  }
  if (dimension_names_) {
    auto &target = *parent.dimension_names_;
    // An adopted scope keeps its identity even if another donor used the same path.
    const auto merge_assignments = [&](auto &destination, const auto &source) {
      for (const auto &[scope, assignments] : source) {
        auto &merged = destination[scope];
        for (const auto &[key, name] : assignments) {
          if (!target.used.contains(name)) {
            merged.try_emplace(key, name);
          }
        }
      }
    };
    merge_assignments(target.inferred, dimension_names_->inferred);
    merge_assignments(target.child_topk, dimension_names_->child_topk);
    target.used.insert(dimension_names_->used.begin(), dimension_names_->used.end());
    for (const auto &[prefix, suffix] : dimension_names_->next_suffix) {
      auto &next = target.next_suffix[prefix];
      next = std::max(next, suffix);
    }
    target.next_child_topk = std::max(target.next_child_topk, dimension_names_->next_child_topk);
  }
  dimension_names_ = parent.dimension_names_;
}

void ShapesContext::CopyInferredDimensionNamesFrom(const ShapesContext &source) {
  if (!dimension_names_ || dimension_names_ != source.dimension_names_ ||
      dimension_scope_ == source.dimension_scope_) {
    return;
  }
  const auto copy = [&](auto &scopes) {
    const auto other = scopes.find(source.dimension_scope_);
    if (other != scopes.end()) {
      auto &assignments = scopes[dimension_scope_];
      for (const auto &[key, name] : other->second) {
        assignments.insert_or_assign(key, name);
      }
    }
  };
  copy(dimension_names_->inferred);
  copy(dimension_names_->child_topk);
}

void ShapesContext::ReindexSubgraphContexts(const std::vector<int> &new_indices) {
  decltype(subgraph_contexts_) updated;
  for (auto &[key, context] : subgraph_contexts_) {
    const int index = new_indices.at(static_cast<std::size_t>(key.first));
    if (index >= 0) {
      updated.emplace(SubgraphContextKey(index, key.second), std::move(context));
    }
  }
  subgraph_contexts_ = std::move(updated);
}

void ShapesContext::ShareSubgraphContextFrom(const ShapesContext &source,
                                             const SubgraphContextKey &key) {
  if (this != &source) {
    subgraph_contexts_.insert_or_assign(key, source.subgraph_contexts_.at(key));
  }
}

void ShapesContext::SeedTopKKDimName(const std::string &k_input_name, const std::string &dim_name) {
  if (!dimension_names_ || k_input_name.empty() || dim_name.empty()) {
    return;
  }
  auto &names = dimension_names_->child_topk[dimension_scope_];
  if (names.try_emplace(k_input_name, dim_name).second) {
    RecordDimensionName(dim_name);
  }
}

const std::string &ShapesContext::TopKKDimName(const std::string &k_input_name) {
  if (dimension_names_) {
    auto &names = *dimension_names_;
    auto [it, inserted] = names.child_topk[dimension_scope_].try_emplace(k_input_name);
    if (inserted) {
      do {
        const auto index = ++names.next_child_topk;
        it->second = index == 1 ? "TopK_k" : "TopK_k_" + std::to_string(index);
      } while (!RecordDimensionName(it->second));
    }
    return it->second;
  }
  const auto it = topk_k_dims_.find(k_input_name);
  if (it != topk_k_dims_.end()) {
    return it->second;
  }
  const auto index = ++next_topk_k_dim_;
  std::string candidate = index == 1 ? "TopK_k" : "TopK_k_" + std::to_string(index);
  return topk_k_dims_.emplace(k_input_name, std::move(candidate)).first->second;
}

std::string ShapesContext::InferredDimensionName(const std::string &preferred) {
  if (!dimension_names_) {
    return preferred;
  }
  auto [it, inserted] = dimension_names_->inferred[dimension_scope_].try_emplace(preferred);
  if (inserted) {
    it->second = RecordDimensionName(preferred) ? preferred : UniqueDimensionName(preferred);
  }
  return it->second;
}

std::string ShapesContext::UniqueDimensionName(const std::string &prefix) {
  EXT_ENFORCE_INVALID(dimension_names_, "Dimension name tracking is not enabled.");
  const std::string base = prefix.empty() ? "dim" : prefix;
  auto &suffix = dimension_names_->next_suffix[base];
  std::string candidate;
  do {
    candidate = base + "_" + std::to_string(suffix++);
  } while (!RecordDimensionName(candidate));
  return candidate;
}

bool ShapesContext::RecordDimensionName(const std::string &expr) {
  if (expr.empty() || !dimension_names_->used.insert(expr).second) {
    return false;
  }
  expressions::collect_expression_names(expr, dimension_names_->used);
  return true;
}

bool ShapesContext::HasDimensionName(const std::string &name) const {
  if (dimension_names_)
    return dimension_names_->used.contains(name);
  const auto contains_name = [&](const SymDim &dim) {
    if (!dim.IsExpr() || dim.AsExpr().find(name) == std::string::npos)
      return false;
    std::unordered_set<std::string> names;
    expressions::collect_expression_names(dim.AsExpr(), names);
    return names.contains(name);
  };
  const auto in_shape = [&](const SymShape &shape) {
    return std::any_of(shape.Dims().begin(), shape.Dims().end(), contains_name);
  };
  for (const auto &[_, tensor] : tensors_)
    if (in_shape(tensor.Shape()) || (tensor.HasValueAsShape() && in_shape(tensor.ValueAsShape())))
      return true;
  for (const auto &[_, sequence] : sequences_) {
    if (contains_name(sequence.Length()))
      return true;
    for (const auto &shape : sequence.ElemShapes())
      if (in_shape(shape))
        return true;
  }
  return false;
}

void ShapesContext::RecordDimensionNames(const SymShape &shape) {
  for (const auto &dim : shape.Dims()) {
    if (dim.IsExpr()) {
      RecordDimensionName(dim.AsExpr());
    }
  }
}

void ShapesContext::RecordDimensionNames(const SymTensor &tensor) {
  RecordDimensionNames(tensor.Shape());
  if (tensor.HasValueAsShape()) {
    RecordDimensionNames(tensor.ValueAsShape());
  }
}

void ShapesContext::RecordDimensionNames(const SymSequence &sequence) {
  if (sequence.Length().IsExpr()) {
    RecordDimensionName(sequence.Length().AsExpr());
  }
  for (const auto &shape : sequence.ElemShapes()) {
    RecordDimensionNames(shape);
  }
}

void ShapesContext::RecordDimensionNames(const TypeProto &type) {
  if (!dimension_names_) {
    return;
  }
  const auto record_shape = [this](const TensorShapeProto &shape) {
    for (const auto &dim : shape.dim()) {
      if (dim.has_dim_param()) {
        RecordDimensionName(dim.dim_param().value());
      }
    }
  };
  if (type.has_tensor_type()) {
    record_shape(type.tensor_type().shape());
    return;
  }
  std::vector<const TypeProto *> pending{&type};
  std::unordered_set<uint64_t> visited;
  while (!pending.empty()) {
    const TypeProto *current = pending.back();
    pending.pop_back();
    if (current->has_sequence_type()) {
      pending.push_back(&current->sequence_type().elem_type());
    } else if (current->has_optional_type()) {
      pending.push_back(&current->optional_type().elem_type());
    } else if (current->has_map_type()) {
      pending.push_back(&current->map_type().value_type());
    } else if (current->has_tensor_type()) {
      record_shape(current->tensor_type().shape());
    } else if (current->has_sparse_tensor_type()) {
      record_shape(current->sparse_tensor_type().shape());
    } else if (current->has_view_type() ||
               (current->has_chart_type() && current->chart_type().has_view())) {
      const auto &view =
          current->has_view_type() ? current->view_type() : current->chart_type().view();
      if (view.has_num_rows() && view.num_rows().has_dim_param())
        RecordDimensionName(view.num_rows().dim_param().value());
      for (const auto &block : view.blocks())
        if (block.has_type())
          pending.push_back(&block.type());
    } else if (current->has_struct_type()) {
      const StructTypeProto *structure = &current->struct_type();
      if (structure->has_type_ref()) {
        const auto id = structure->ref_type_ref();
        if (!visited.insert(id).second) {
          continue;
        }
        const auto &declarations = StructTypes();
        const auto found =
            std::find_if(declarations.begin(), declarations.end(),
                         [id](const auto &entry) { return entry.ref_type_id() == id; });
        // Standalone type descriptors can have unresolved references.
        if (found == declarations.end()) {
          continue;
        }
        structure = &*found;
      }
      if (structure->has_structure()) {
        for (const auto &field : structure->structure().field()) {
          if (field.has_type()) {
            pending.push_back(&field.type());
          }
        }
      } else if (structure->has_array()) {
        pending.push_back(&structure->array().element_type());
      }
    }
  }
}

std::string ShapesContext::ConstraintOwner(const NodeProto &node) {
  for (const auto &output : node.output()) {
    if (!output.empty()) {
      return output;
    }
  }
  return {};
}

bool ShapesContext::RecordConstraint(const std::string &owner, const Constraint &constraint,
                                     bool less_equal) {
  const bool inserted = (less_equal ? le_constraints_ : constraints_).insert(constraint).second;
  auto &contributions = node_constraints_[owner];
  auto &constraints = less_equal ? contributions.less_equal : contributions.equal;
  if (constraints.insert(constraint).second) {
    auto &counts = less_equal ? le_constraint_counts_ : constraint_counts_;
    ++counts[constraint];
  }
  return inserted;
}

void ShapesContext::RemoveNodeConstraints(const NodeProto &node) {
  const std::string owner = ConstraintOwner(node);
  if (owner.empty()) {
    return;
  }
  const auto contributed = node_constraints_.find(owner);
  if (contributed == node_constraints_.end()) {
    return;
  }
  const auto remove = [](const auto &contributions, auto &counts, auto &constraints) {
    for (const auto &constraint : contributions) {
      auto count = counts.find(constraint);
      if (--count->second == 0) {
        counts.erase(count);
        constraints.erase(constraint);
      }
    }
  };
  remove(contributed->second.equal, constraint_counts_, constraints_);
  remove(contributed->second.less_equal, le_constraint_counts_, le_constraints_);
  node_constraints_.erase(contributed);
}

void ShapesContext::CopyNodeConstraintsFrom(const NodeProto &node, const ShapesContext &source) {
  const std::string owner = ConstraintOwner(node);
  if (owner.empty() || this == &source) {
    return;
  }
  const auto inferred = source.node_constraints_.find(owner);
  const auto current = node_constraints_.find(owner);
  if (current != node_constraints_.end() && inferred != source.node_constraints_.end() &&
      current->second.equal == inferred->second.equal &&
      current->second.less_equal == inferred->second.less_equal) {
    return;
  }
  if (current != node_constraints_.end()) {
    RemoveNodeConstraints(node);
  }
  if (inferred != source.node_constraints_.end()) {
    for (const auto &constraint : inferred->second.equal) {
      RecordConstraint(owner, constraint, false);
    }
    for (const auto &constraint : inferred->second.less_equal) {
      RecordConstraint(owner, constraint, true);
    }
  }
}

void ShapesContext::ClearConstraints() noexcept {
  constraints_.clear();
  le_constraints_.clear();
  node_constraints_.clear();
  constraint_counts_.clear();
  le_constraint_counts_.clear();
}

ShapesContext ShapesContext::MakeChildContext(const std::string &scope) const {
  ShapesContext child;
  child.dimension_names_ = dimension_names_;
  child.dimension_scope_ = dimension_scope_;
  if (dimension_names_ && !scope.empty()) {
    const auto &owner = constraint_owner_;
    child.dimension_scope_.second +=
        std::to_string(owner.size()) + ":" + owner + std::to_string(scope.size()) + ":" + scope;
  }
  child.struct_types_model_ = struct_types_model_;
  child.opsets_ = opsets_;
  child.local_functions_ = local_functions_;
  child.owned_local_functions_ = owned_local_functions_;
  child.custom_shape_inference_ = custom_shape_inference_;
  child.operator_schema_versions_ = operator_schema_versions_;
  child.event_callback_ = event_callback_;
  child.events_enabled_ = events_enabled_;
  child.current_node_index_ = current_node_index_;
  child.current_subgraph_node_index_ = current_subgraph_node_index_;
  child.current_subgraph_attr_name_ = current_subgraph_attr_name_;
  return child;
}

ShapesContext ShapesContext::MakeChildContext(const GraphProto &graph,
                                              const std::string &attribute) const {
  ShapesContext child = MakeChildContext(attribute);
  std::unordered_set<std::string> local_initializers;
  for (const auto &initializer : graph.initializer()) {
    local_initializers.insert(initializer.name());
  }
  for (const auto &initializer : graph.sparse_initializer()) {
    local_initializers.insert(initializer.values().name());
  }

  std::unordered_set<std::string> copied;
  const auto copy_if_present = [&](const std::string &name) {
    if (!name.empty() && copied.insert(name).second &&
        (Has(name) || HasSequence(name) || HasType(name) || HasEncodedValue(name))) {
      child.CopyValueFrom(name, *this, name);
    }
  };
  for (const auto &input : graph.input()) {
    copy_if_present(input.name());
  }
  for (const auto &name : core::graph::CollectExternalInputs(graph.node())) {
    if (!local_initializers.count(name)) {
      copy_if_present(name);
    }
  }
  return child;
}

bool HasStructuredType(const TypeProto &type) {
  if (type.has_struct_type()) {
    return true;
  }
  if (type.has_sequence_type()) {
    return HasStructuredType(type.ref_sequence_type().ref_elem_type());
  }
  if (type.has_optional_type()) {
    return HasStructuredType(type.ref_optional_type().ref_elem_type());
  }
  if (type.has_map_type()) {
    return HasStructuredType(type.ref_map_type().ref_value_type());
  }
  return type.has_view_type() || type.has_chart_type();
}

TypeProto ViewTypeFromView(const ViewProto &view) {
  TypeProto result;
  auto &type = result.ref_view_type();
  int64_t rows = view.known_num_rows();
  for (const auto &block : view.blocks()) {
    if (rows >= 0)
      break;
    if (block.has_tensor() && block.tensor().dims().size() == 2)
      rows = block.tensor().dims()[1];
    else if (block.has_encoded_value() && block.encoded_value().has_logical_type() &&
             block.encoded_value().logical_type().has_tensor_type() &&
             block.encoded_value().logical_type().tensor_type().has_shape() &&
             block.encoded_value().logical_type().tensor_type().shape().dim().size() == 2 &&
             block.encoded_value().logical_type().tensor_type().shape().dim()[1].has_dim_value())
      rows = block.encoded_value().logical_type().tensor_type().shape().dim()[1].dim_value();
  }
  if (rows >= 0)
    type.ref_num_rows().set_dim_value(rows);
  for (const auto &block : view.blocks()) {
    auto *schema = type.add_blocks();
    for (const auto &name : block.column_names())
      schema->add_column_names(name);
    if (block.has_type())
      schema->ref_type() = block.type();
  }
  for (const auto &name : view.column_order())
    type.add_column_order(name);
  return result;
}

bool SameDeclaredType(const TypeProto &left, const TypeProto &right, std::string *difference) {
  TypeProto lhs = left;
  TypeProto rhs = right;
  lhs.clear_denotation();
  rhs.clear_denotation();
  return lhs.Equals(rhs, difference);
}

namespace {

bool ViewTypeMismatch(std::string *difference, const std::string &message) {
  if (difference != nullptr)
    *difference = message;
  return false;
}

} // namespace

bool CompatibleViewType(const ViewTypeProto &declared, const ViewTypeProto &inferred,
                        std::string *difference) {
  const bool inferred_rows = inferred.has_num_rows() && inferred.num_rows().has_dim_value();
  if (declared.has_num_rows() && declared.num_rows().has_dim_value() &&
      (!inferred_rows || inferred.num_rows().dim_value() != declared.num_rows().dim_value()))
    return ViewTypeMismatch(difference, "num_rows differs");
  if (declared.blocks().empty())
    return true;
  if (inferred.blocks().empty())
    return ViewTypeMismatch(difference, "the columns are unknown");
  // Compares the logical columns: the block grouping and a column_order equal to the block
  // order are representation details.
  const auto left = schema::frame::LogicalColumns(declared.blocks(), declared.column_order());
  const auto right = schema::frame::LogicalColumns(inferred.blocks(), inferred.column_order());
  if (left.size() != right.size())
    return ViewTypeMismatch(difference, "the number of columns differs");
  for (size_t c = 0; c < left.size(); ++c) {
    const ViewBlockProto &expected = declared.blocks()[left[c].block];
    const ViewBlockProto &actual = inferred.blocks()[right[c].block];
    const std::string name(expected.column_names()[left[c].column]);
    if (name != std::string(actual.column_names()[right[c].column]))
      return ViewTypeMismatch(difference, "column " + std::to_string(c) + " is '" +
                                              std::string(actual.column_names()[right[c].column]) +
                                              "', expected '" + name + "'");
    if (!expected.has_type())
      continue;
    TypeProto lhs = expected.type();
    TypeProto rhs = actual.type();
    lhs.clear_denotation();
    rhs.clear_denotation();
    if (lhs.has_tensor_type()) {
      // A declared block shape [columns, rows] constrains the counts, not the inferred shape.
      if (lhs.tensor_type().has_shape()) {
        const auto &dims = lhs.tensor_type().shape().dim();
        if (dims.size() != 2)
          return ViewTypeMismatch(difference, "the block of column '" + name +
                                                  "' declares a shape which is not 2-D");
        if (dims[0].has_dim_value() &&
            dims[0].dim_value() != static_cast<int64_t>(expected.column_names().size()))
          return ViewTypeMismatch(difference, "the block of column '" + name +
                                                  "' declares a wrong number of columns");
        if (dims[1].has_dim_value() &&
            (!inferred_rows || dims[1].dim_value() != inferred.num_rows().dim_value()))
          return ViewTypeMismatch(difference, "the block of column '" + name +
                                                  "' declares a different number of rows");
      }
      lhs.ref_tensor_type().clear_shape();
      if (rhs.has_tensor_type()) {
        rhs.ref_tensor_type().clear_shape();
        if (lhs.tensor_type().elem_type() == TensorProto::UNDEFINED)
          rhs.ref_tensor_type().set_elem_type(TensorProto::UNDEFINED);
      }
    }
    std::string detail;
    if (!lhs.Equals(rhs, &detail))
      return ViewTypeMismatch(difference, "column '" + name + "' has a different type: " + detail);
  }
  return true;
}

void ValidateViewAgainstType(const ViewProto &view, const ViewTypeProto &declared,
                             std::unordered_map<std::string, int64_t> &dimensions,
                             const char *where) {
  const TypeProto actual = ViewTypeFromView(view);
  std::string difference;
  EXT_ENFORCE_INVALID(CompatibleViewType(declared, actual.view_type(), &difference), where,
                      ": the view does not match its declared type, ", difference, ".");
  // Binds the symbols of the outer row count and of the declared block shapes [columns, rows].
  const auto bind = [&](const auto &dim, int64_t value) {
    if (!dim.has_dim_param() || dim.dim_param().empty())
      return;
    const std::string symbol(dim.dim_param());
    const auto [found, inserted] = dimensions.emplace(symbol, value);
    EXT_ENFORCE_INVALID(inserted || found->second == value, where,
                        ": inconsistent symbolic dimension '", symbol, "' (", found->second,
                        " and ", value, ").");
  };
  const bool known_rows =
      actual.view_type().has_num_rows() && actual.view_type().num_rows().has_dim_value();
  const int64_t rows = known_rows ? actual.view_type().num_rows().dim_value() : 0;
  if (known_rows && declared.has_num_rows())
    bind(declared.num_rows(), rows);
  for (const auto &block : declared.blocks()) {
    if (!block.has_type() || !block.type().has_tensor_type() ||
        !block.type().tensor_type().has_shape())
      continue;
    const auto &dims = block.type().tensor_type().shape().dim();
    if (dims.size() != 2)
      continue;
    bind(dims[0], static_cast<int64_t>(block.column_names().size()));
    if (known_rows)
      bind(dims[1], rows);
  }
}

bool CompatibleChartType(const ChartTypeProto &declared, const ChartTypeProto &inferred,
                         std::string *difference) {
  if (!declared.type().empty() && declared.type() != inferred.type())
    return ViewTypeMismatch(difference, "the chart type is '" + std::string(inferred.type()) +
                                            "', expected '" + std::string(declared.type()) + "'");
  if (!declared.has_view())
    return true;
  if (!inferred.has_view())
    return ViewTypeMismatch(difference, "the view of the chart is unknown");
  return CompatibleViewType(declared.view(), inferred.view(), difference);
}

bool CompatibleDeclaredType(const TypeProto &declared, const TypeProto &inferred,
                            std::string *difference) {
  if (declared.has_view_type() && inferred.has_view_type())
    return CompatibleViewType(declared.view_type(), inferred.view_type(), difference);
  if (declared.has_chart_type() && inferred.has_chart_type())
    return CompatibleChartType(declared.chart_type(), inferred.chart_type(), difference);
  return SameDeclaredType(inferred, declared, difference);
}

void ValidateChartAgainstType(const ChartProto &chart, const ChartTypeProto &declared,
                              std::unordered_map<std::string, int64_t> &dimensions,
                              const char *where) {
  EXT_ENFORCE_INVALID(declared.type().empty() || declared.type() == chart.type(), where,
                      ": the chart type is '", chart.type(), "', expected '", declared.type(),
                      "'.");
  if (declared.has_view())
    ValidateViewAgainstType(chart.view(), declared.view(), dimensions, where);
}

bool CompatibleEncodedDefault(const TypeProto &declared, const TypeProto &actual) {
  if (!declared.has_tensor_type() || !actual.has_tensor_type()) {
    return SameDeclaredType(declared, actual);
  }
  const auto &left = declared.tensor_type();
  const auto &right = actual.tensor_type();
  if (left.elem_type() != TensorProto::UNDEFINED && left.elem_type() != right.elem_type()) {
    return false;
  }
  if (!left.has_shape()) {
    return true;
  }
  if (!right.has_shape() || left.shape().dim().size() != right.shape().dim().size()) {
    return false;
  }
  for (std::size_t i = 0; i < left.shape().dim().size(); ++i) {
    const auto &dimension = left.shape().dim(i);
    if (dimension.has_dim_value() && (!right.shape().dim(i).has_dim_value() ||
                                      dimension.dim_value() != right.shape().dim(i).dim_value())) {
      return false;
    }
  }
  return true;
}

namespace {

void CheckCatalogueCompatibility(const ShapesContext &left, const ShapesContext &right,
                                 const TypeProto &type, std::unordered_set<uint64_t> &visited) {
  if (type.has_sequence_type()) {
    CheckCatalogueCompatibility(left, right, type.ref_sequence_type().ref_elem_type(), visited);
  } else if (type.has_optional_type()) {
    CheckCatalogueCompatibility(left, right, type.ref_optional_type().ref_elem_type(), visited);
  } else if (type.has_map_type()) {
    CheckCatalogueCompatibility(left, right, type.ref_map_type().ref_value_type(), visited);
  } else if (type.has_view_type() || type.has_chart_type()) {
    const ViewTypeProto &view =
        type.has_view_type() ? type.ref_view_type() : type.ref_chart_type().ref_view();
    for (const auto &block : view.blocks())
      if (block.has_type())
        CheckCatalogueCompatibility(left, right, block.type(), visited);
  } else if (type.has_struct_type()) {
    const StructTypeProto &structure = type.ref_struct_type();
    if (structure.has_type_ref() && !visited.insert(structure.ref_type_ref()).second) {
      return;
    }
    const auto &left_type = left.ResolveStructType(structure);
    const auto &right_type = right.ResolveStructType(structure);
    std::string difference;
    EXT_ENFORCE_INVALID(
        left_type.Equals(right_type, &difference),
        "Structured values reference incompatible model declarations: ", difference);
    if (left_type.has_array()) {
      CheckCatalogueCompatibility(left, right, left_type.ref_array().ref_element_type(), visited);
    } else if (left_type.has_structure()) {
      for (const auto &field : left_type.ref_structure().ref_field()) {
        if (field.has_type()) {
          CheckCatalogueCompatibility(left, right, field.ref_type(), visited);
        }
      }
    }
  }
}

void CheckCatalogueCompatibility(const ShapesContext &left, const ShapesContext &right,
                                 const TypeProto &type) {
  std::unordered_set<uint64_t> visited;
  CheckCatalogueCompatibility(left, right, type, visited);
}

} // namespace

void ShapesContext::SetStructTypes(const utils::RepeatedProtoField<StructTypeProto> &types) {
  auto model = std::make_shared<ModelProto>();
  model->ref_struct_types() = types;
  StructTypeCatalogue catalogue;
  catalogue.Build(*model);
  for (const auto &entry : types_) {
    catalogue.ValidateType(entry.second);
  }
  for (const auto &entry : encoded_values_) {
    catalogue.ValidateEncodedValue(entry.second);
  }
  struct_types_model_ = std::move(model);
}

const utils::RepeatedProtoField<StructTypeProto> &ShapesContext::StructTypes() const {
  static const utils::RepeatedProtoField<StructTypeProto> empty;
  return struct_types_model_ ? struct_types_model_->ref_struct_types() : empty;
}

const StructTypeProto &ShapesContext::ResolveStructType(const StructTypeProto &type) const {
  StructTypeCatalogue catalogue;
  if (struct_types_model_) {
    catalogue.Build(*struct_types_model_);
  }
  return catalogue.Resolve(type);
}

void ShapesContext::SetType(const std::string &name, const TypeProto &type) {
  StructTypeCatalogue catalogue;
  if (struct_types_model_) {
    catalogue.Build(*struct_types_model_);
  }
  catalogue.ValidateType(type);
  RecordDimensionNames(type);
  TypeProto owned = type;
  const TypeProto *descriptor_type = &owned;
  while (descriptor_type->has_optional_type()) {
    descriptor_type = &descriptor_type->ref_optional_type().ref_elem_type();
  }
  ValueInfoProto vi;
  vi.set_name(name);
  vi.ref_type() = *descriptor_type;
  SymTensor tensor;
  const bool is_tensor = descriptor_type->has_tensor_type() &&
                         descriptor_type->ref_tensor_type().has_shape() &&
                         SymTensorFromValueInfo(vi, tensor);
  tensors_.erase(name);
  sequences_.erase(name);
  encoded_values_.erase(name);
  if (is_tensor) {
    Set(name, std::move(tensor));
  } else if (descriptor_type->has_sequence_type() &&
             descriptor_type->ref_sequence_type().ref_elem_type().has_tensor_type()) {
    const auto &element = descriptor_type->ref_sequence_type().ref_elem_type().ref_tensor_type();
    SetSequence(name,
                SymSequence(DataTypeToTensorType(element.elem_type()), SymDim(name + "_length")));
  } else if (descriptor_type->has_map_type() &&
             descriptor_type->ref_map_type().ref_value_type().has_tensor_type()) {
    const auto &element = descriptor_type->ref_map_type().ref_value_type().ref_tensor_type();
    Set(name, SymTensor(nullptr, DataTypeToTensorType(element.elem_type()), SymShape{}));
  }
  types_[name] = std::move(owned);
}

void ShapesContext::SetTensorWithType(const std::string &name, SymTensor &&tensor,
                                      const TypeProto &type) {
  SetType(name, type);
  EXT_ENFORCE_INVALID(Has(name), "SetTensorWithType: type for '", name,
                      "' must carry a tensor descriptor.");
  EXT_ENFORCE_INVALID(Get(name).Dtype() == tensor.Dtype(), "SetTensorWithType: dtype for '", name,
                      "' does not match the declared type.");
  if (dimension_names_) {
    RecordDimensionNames(tensor);
  }
  tensors_[name] = std::move(tensor);
}

bool ShapesContext::HasShape(const std::string &name) const {
  if (!Has(name)) {
    return false;
  }
  const auto it = types_.find(name);
  if (it == types_.end()) {
    return true;
  }
  const TypeProto *type = &it->second;
  while (type->has_optional_type()) {
    type = &type->ref_optional_type().ref_elem_type();
  }
  // A map's tensor descriptor carries its element dtype, not the shape of a tensor.
  if (!type->has_map_type()) {
    return true;
  }
  const auto encoded = encoded_values_.find(name);
  return encoded != encoded_values_.end() && encoded->second.has_logical_type() &&
         encoded->second.ref_logical_type().has_tensor_type() &&
         encoded->second.ref_logical_type().ref_tensor_type().has_shape();
}

void ShapesContext::SetSequenceWithType(const std::string &name, SymSequence &&sequence,
                                        const TypeProto &type) {
  const TypeProto *descriptor_type = &type;
  while (descriptor_type->has_optional_type()) {
    descriptor_type = &descriptor_type->optional_type().elem_type();
  }
  EXT_ENFORCE_INVALID(descriptor_type->has_sequence_type() &&
                          descriptor_type->sequence_type().elem_type().has_tensor_type(),
                      "SetSequenceWithType: type for '", name,
                      "' must describe a sequence of tensors.");
  EXT_ENFORCE_INVALID(
      !sequence.HasElemDtype() ||
          sequence.ElemDtype() ==
              DataTypeToTensorType(
                  descriptor_type->sequence_type().elem_type().tensor_type().elem_type()),
      "SetSequenceWithType: element dtype for '", name, "' does not match the declared type.");
  SetType(name, type);
  if (dimension_names_) {
    RecordDimensionNames(sequence);
  }
  sequences_[name] = std::move(sequence);
}

void ShapesContext::SetEncodedValue(const std::string &name, const EncodedValueProto &value) {
  StructTypeCatalogue catalogue;
  if (struct_types_model_) {
    catalogue.Build(*struct_types_model_);
  }
  EncodedValueProto owned = utils::CopyWithSharedTensorStorage(value);
  owned.set_name(name);
  catalogue.ValidateEncodedValue(owned);
  TypeProto type;
  if (owned.has_struct_type()) {
    type.ref_struct_type() = owned.ref_struct_type();
  } else {
    type = owned.ref_logical_type();
  }
  SymTensor tensor;
  bool has_logical_tensor = false;
  if (owned.has_logical_type() && owned.ref_logical_type().has_tensor_type() &&
      owned.ref_logical_type().ref_tensor_type().has_shape()) {
    ValueInfoProto vi;
    vi.ref_type() = owned.ref_logical_type();
    has_logical_tensor = SymTensorFromValueInfo(vi, tensor);
  }
  SetType(name, type);
  if (has_logical_tensor) {
    Set(name, std::move(tensor));
    types_[name] = std::move(type);
  }
  encoded_values_[name] = std::move(owned);
}

EncodedValueLayout ShapesContext::GetEncodedLayout(const std::string &name) const {
  StructTypeCatalogue catalogue;
  if (struct_types_model_) {
    catalogue.Build(*struct_types_model_);
  }
  return catalogue.ValidateEncodedValue(GetEncodedValue(name));
}

void ShapesContext::CopyValueFrom(const std::string &name, const ShapesContext &source,
                                  const std::string &source_name) {
  if (source.HasType(source_name) && HasStructuredType(source.GetType(source_name))) {
    CheckCatalogueCompatibility(*this, source, source.GetType(source_name));
  }
  if (source.HasEncodedValue(source_name)) {
    SetEncodedValue(name, source.GetEncodedValue(source_name));
  } else if (source.HasType(source_name)) {
    if (source.HasSequence(source_name)) {
      SymSequence sequence(source.GetSequence(source_name));
      SetSequenceWithType(name, std::move(sequence), source.GetType(source_name));
    } else if (source.Has(source_name)) {
      SymTensor tensor(source.Get(source_name));
      SetType(name, source.GetType(source_name));
      if (dimension_names_) {
        RecordDimensionNames(tensor);
      }
      tensors_[name] = std::move(tensor);
    } else {
      SetType(name, source.GetType(source_name));
    }
  } else if (source.Has(source_name)) {
    Set(name, SymTensor(source.Get(source_name)));
  } else if (source.HasSequence(source_name)) {
    SetSequence(name, SymSequence(source.GetSequence(source_name)));
  } else {
    EXT_THROW_INVALID("CopyValueFrom: unknown value '", source_name, "'.");
  }
}

void ShapesContext::CheckStructuredCompatibility(const std::string &name,
                                                 const ShapesContext &other,
                                                 const std::string &other_name) const {
  const bool structured = HasType(name) && HasStructuredType(GetType(name));
  const bool other_structured =
      other.HasType(other_name) && HasStructuredType(other.GetType(other_name));
  EXT_ENFORCE_INVALID(structured == other_structured,
                      "Control-flow outputs have incompatible structured types.");
  if (structured) {
    CheckCatalogueCompatibility(*this, other, GetType(name));
    std::string difference;
    EXT_ENFORCE_INVALID(SameDeclaredType(GetType(name), other.GetType(other_name), &difference),
                        "Control-flow outputs have incompatible structured types: ", difference);
  }
  EXT_ENFORCE_INVALID(HasEncodedValue(name) == other.HasEncodedValue(other_name),
                      "Control-flow outputs have incompatible encoded layouts.");
  if (HasEncodedValue(name)) {
    EncodedValueProto left = utils::CopyWithSharedTensorStorage(GetEncodedValue(name));
    EncodedValueProto right = utils::CopyWithSharedTensorStorage(other.GetEncodedValue(other_name));
    left.set_name("");
    right.set_name("");
    std::string difference;
    EXT_ENFORCE_INVALID(
        left.Equals(right, &difference),
        "Control-flow merging of different encoded values is unsupported: ", difference);
  }
}

// ── Opset versions ──────────────────────────────────────────────────

void ShapesContext::SetOpsetVersion(const std::string &domain, int opset_version) {
  opsets_[NormaliseDomain(domain)] = opset_version;
}

bool ShapesContext::HasOpsetVersion(const std::string &domain) const {
  return opsets_.find(NormaliseDomain(domain)) != opsets_.end();
}

int ShapesContext::OpsetVersion(const std::string &domain) const {
  auto it = opsets_.find(NormaliseDomain(domain));
  return it == opsets_.end() ? kUnknownOpsetVersion : it->second;
}

// ── Model-local functions ───────────────────────────────────────────

std::string ShapesContext::LocalFunctionKey(const std::string &domain, const std::string &name,
                                            const std::string &overload) {
  const std::string normalized =
      domain == "ai.onnx" || domain == "onnx.ai" ? std::string() : domain;
  const auto escape = [](const std::string &component) {
    std::string escaped;
    for (char value : component) {
      if (value == '%')
        escaped += "%25";
      else if (value == ':')
        escaped += "%3A";
      else
        escaped += value;
    }
    return escaped;
  };
  return escape(normalized) + ":" + escape(name) +
         (overload.empty() ? std::string() : ":" + escape(overload));
}

void ShapesContext::SetLocalFunction(const FunctionProto *func) {
  EXT_ENFORCE_INVALID(func != nullptr, "SetLocalFunction: func must not be nullptr.");
  const std::string key = LocalFunctionKey(func->domain(), func->name(), func->overload());
  local_functions_[key] = func;
  owned_local_functions_.erase(key);
}

void ShapesContext::SetLocalFunction(std::shared_ptr<const FunctionProto> func) {
  SetLocalFunction(func.get());
  const std::string key = LocalFunctionKey(func->domain(), func->name(), func->overload());
  owned_local_functions_[key] = std::move(func);
}

const FunctionProto *ShapesContext::GetLocalFunction(const std::string &key) const {
  const auto it = local_functions_.find(key);
  if (it == local_functions_.end())
    return nullptr;
  const auto &function = *it->second;
  if (IsRegisteredOperator(function.domain(), function.name(), OpsetVersion(function.domain())))
    return nullptr;
  return it->second;
}

bool ShapesContext::IsRegisteredOperator(const std::string &domain, const std::string &op_type,
                                         int opset) const {
  const std::string key = NormaliseDomain(domain) + ":" + op_type;
  const auto schema = operator_schema_versions_.find(key);
  return (schema != operator_schema_versions_.end() && schema->second <= opset) ||
         DispatchTable().count(key) != 0 ||
         GetCustomShapeInferenceFunction(domain, op_type) != nullptr;
}

bool ShapesContext::SetOperatorSchemaVersion(const std::string &domain, const std::string &op_type,
                                             int since_version) {
  EXT_ENFORCE_INVALID(since_version > 0, "Operator schemas require a positive version.");
  const auto [it, inserted] =
      operator_schema_versions_.emplace(NormaliseDomain(domain) + ":" + op_type, since_version);
  if (!inserted && since_version < it->second) {
    it->second = since_version;
    return true;
  }
  return inserted;
}

void ShapesContext::CopyLocalFunctions(const ShapesContext &context) {
  local_functions_ = context.local_functions_;
  owned_local_functions_ = context.owned_local_functions_;
}

void ShapesContext::MergeOperatorSchemas(const ShapesContext &context) {
  for (const auto &[key, version] : context.operator_schema_versions_) {
    const auto [it, inserted] = operator_schema_versions_.emplace(key, version);
    if (!inserted && version < it->second)
      it->second = version;
  }
}

void ShapesContext::ClearLocalFunctions() noexcept {
  local_functions_.clear();
  owned_local_functions_.clear();
}

// ── Custom shape-inference hooks ────────────────────────────────────

void ShapesContext::SetCustomShapeInferenceFunction(const std::string &domain,
                                                    const std::string &op_type,
                                                    CustomComputeShapeFn fn) {
  EXT_ENFORCE_INVALID(!op_type.empty(),
                      "SetCustomShapeInferenceFunction: op_type must not be empty.");
  EXT_ENFORCE_INVALID(static_cast<bool>(fn),
                      "SetCustomShapeInferenceFunction: fn must not be empty.");
  custom_shape_inference_[{NormaliseDomain(domain), op_type}] = std::move(fn);
}

const ShapesContext::CustomComputeShapeFn *
ShapesContext::GetCustomShapeInferenceFunction(const std::string &domain,
                                               const std::string &op_type) const {
  auto it = custom_shape_inference_.find({NormaliseDomain(domain), op_type});
  return it == custom_shape_inference_.end() ? nullptr : &it->second;
}

bool ShapesContext::RemoveCustomShapeInferenceFunction(const std::string &domain,
                                                       const std::string &op_type) {
  return custom_shape_inference_.erase({NormaliseDomain(domain), op_type}) > 0;
}

} // namespace ONNX_LIGHT_NAMESPACE::core::shapes
