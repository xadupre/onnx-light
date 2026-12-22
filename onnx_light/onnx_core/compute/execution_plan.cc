// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/compute/execution_plan.h"
#include "onnx_core/compute/inplace_reuse.h"
#include "onnx_core/compute/peak_memory.h"
#include "onnx_core/graph/graph_manipulations.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_proto/onnx_helper.h"
#include "onnx_proto/onnx_verify.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

namespace {

/// Returns the value of the ``metadata_props`` entry keyed by ``key`` on
/// ``node``, or an empty string when the key is absent.
std::string ReadNodeMetadata(const NodeProto &node, const char *key) {
  for (std::size_t i = 0; i < node.metadata_props().size(); ++i) {
    if (node.metadata_props()[i].key() == key) {
      return node.metadata_props()[i].value();
    }
  }
  return std::string();
}

/// Splits a ``;``-separated metadata value into its individual names, dropping
/// empty entries.
std::vector<std::string> SplitNames(const std::string &value) {
  std::vector<std::string> names;
  size_t start = 0;
  while (start <= value.size()) {
    const size_t end = value.find(';', start);
    const size_t stop = end == std::string::npos ? value.size() : end;
    if (stop > start) {
      names.emplace_back(value.substr(start, stop - start));
    }
    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }
  return names;
}

std::vector<std::string> ReadLifetimeNames(const NodeProto &node, const char *key) {
  std::vector<std::string> names = SplitNames(ReadNodeMetadata(node, key));
  const std::string encoding = ReadNodeMetadata(node, compute::kLifetimeNamesEncodingMetadataKey);
  if (encoding.empty()) {
    return names;
  }
  EXT_ENFORCE_INVALID(encoding == "percent", "ExecutionPlan: unknown lifetime name encoding.");
  for (std::string &name : names) {
    std::string decoded;
    for (size_t i = 0; i < name.size(); ++i) {
      if (name[i] != '%') {
        decoded += name[i];
        continue;
      }
      const std::string escape = name.substr(i, 3);
      EXT_ENFORCE_INVALID(escape == "%25" || escape == "%3B",
                          "ExecutionPlan: invalid encoded lifetime name.");
      decoded += escape == "%25" ? '%' : ';';
      i += 2;
    }
    name = std::move(decoded);
  }
  return names;
}

/// Parses the ``kInPlaceReuseMetadataKey`` value (``;``-separated
/// ``output_index:input_index:kind`` triplets, ``kind`` being ``equal`` or
/// ``greater``) into a list of :cpp:class:`InPlaceReuse` decisions. Malformed
/// triplets are skipped.
std::vector<compute::InPlaceReuse> ParseInPlaceReuse(const std::string &value) {
  std::vector<compute::InPlaceReuse> reuse;
  for (const std::string &triplet : SplitNames(value)) {
    const size_t first = triplet.find(':');
    if (first == std::string::npos) {
      continue;
    }
    const size_t second = triplet.find(':', first + 1);
    if (second == std::string::npos) {
      continue;
    }
    compute::InPlaceReuse r;
    r.output_index = std::strtoll(triplet.substr(0, first).c_str(), nullptr, 10);
    r.input_index =
        std::strtoll(triplet.substr(first + 1, second - first - 1).c_str(), nullptr, 10);
    r.kind = triplet.substr(second + 1) == "greater" ? compute::InPlaceReuseKind::kGreater
                                                     : compute::InPlaceReuseKind::kEqual;
    reuse.push_back(r);
  }
  return reuse;
}

/// Parses the ``kNodePeakMemoryMetadataKey`` value (the decimal string
/// representation of an ``int64_t`` byte count written by
/// :cpp:func:`compute::WritePeakMemoryToMetadata`) into a size in bytes.
/// Returns ``0`` when the metadata is absent, empty or non-positive, i.e. when
/// the node needs no scratch/temporary buffer.
size_t ParsePeakMemory(const std::string &value) {
  if (value.empty()) {
    return 0;
  }
  const long long bytes = std::strtoll(value.c_str(), nullptr, 10);
  return bytes > 0 ? static_cast<size_t>(bytes) : 0;
}

void AddValueName(const std::string &name, std::unordered_set<std::string> &seen,
                  std::vector<std::string> &names) {
  if (!name.empty() && seen.insert(name).second) {
    names.push_back(name);
  }
}

void CollectGraphValueNames(const GraphProto &graph, std::unordered_set<std::string> &seen,
                            std::vector<std::string> &names);

size_t MaxNodeArity(const utils::RepeatedProtoField<NodeProto> &nodes) {
  size_t result = 0;
  for (const NodeProto &node : nodes) {
    result = std::max(result, node.input().size() + node.output().size());
    for (const AttributeProto &attribute : node.attribute()) {
      if (attribute.has_g())
        result = std::max(result, MaxNodeArity(attribute.g().node()));
      for (const GraphProto &nested : attribute.graphs())
        result = std::max(result, MaxNodeArity(nested.node()));
    }
  }
  return result;
}

void CollectNodeValueNames(const utils::RepeatedProtoField<NodeProto> &nodes,
                           std::unordered_set<std::string> &seen, std::vector<std::string> &names) {
  for (const NodeProto &node : nodes) {
    for (const auto &input : node.input()) {
      AddValueName(input, seen, names);
    }
    for (const auto &output : node.output()) {
      AddValueName(output, seen, names);
    }
    for (const AttributeProto &attribute : node.attribute()) {
      if (attribute.has_g()) {
        CollectGraphValueNames(attribute.g(), seen, names);
      }
      for (const GraphProto &nested : attribute.graphs()) {
        CollectGraphValueNames(nested, seen, names);
      }
    }
  }
}

void CollectGraphValueNames(const GraphProto &graph, std::unordered_set<std::string> &seen,
                            std::vector<std::string> &names) {
  for (const ValueInfoProto &input : graph.input()) {
    AddValueName(input.name(), seen, names);
  }
  for (const TensorProto &initializer : graph.initializer()) {
    AddValueName(initializer.name(), seen, names);
  }
  for (const SparseTensorProto &initializer : graph.sparse_initializer()) {
    AddValueName(initializer.values().name(), seen, names);
  }
  for (const auto &initializer : graph.extended_initializer()) {
    AddValueName(initializer.name(), seen, names);
  }
  CollectNodeValueNames(graph.node(), seen, names);
  for (const ValueInfoProto &output : graph.output()) {
    AddValueName(output.name(), seen, names);
  }
  for (const ValueInfoProto &value_info : graph.value_info()) {
    AddValueName(value_info.name(), seen, names);
  }
}

using LocalFunctionIndex = std::unordered_map<std::string, const FunctionProto *>;

std::string FunctionKey(const std::string &domain, const std::string &name,
                        const std::string &overload) {
  return ONNX_LIGHT_NAMESPACE::NormaliseDomain(domain) + ":" + name + ":" + overload;
}

size_t FunctionValueNameCount(const FunctionProto &function) {
  std::unordered_set<std::string> seen;
  std::vector<std::string> names;
  for (const std::string &input : function.input())
    AddValueName(input, seen, names);
  CollectNodeValueNames(function.node(), seen, names);
  for (const std::string &output : function.output())
    AddValueName(output, seen, names);
  return names.size();
}

void AddExpandedValueCount(size_t increment, size_t &total) {
  EXT_ENFORCE_INVALID(increment <= std::numeric_limits<size_t>::max() - total,
                      "ExecutionPlan: expanded local-function value count overflows size_t.");
  total += increment;
}

size_t ExpandedFunctionValueCount(const FunctionProto &function,
                                  const LocalFunctionIndex &functions,
                                  std::unordered_map<const FunctionProto *, size_t> &cache,
                                  std::unordered_set<const FunctionProto *> &active);

size_t ExpandedCallValueCount(const utils::RepeatedProtoField<NodeProto> &nodes,
                              const LocalFunctionIndex &functions,
                              std::unordered_map<const FunctionProto *, size_t> &cache,
                              std::unordered_set<const FunctionProto *> &active) {
  size_t total = 0;
  for (const NodeProto &node : nodes) {
    const auto found = functions.find(FunctionKey(node.domain(), node.op_type(), node.overload()));
    if (found != functions.end()) {
      AddExpandedValueCount(ExpandedFunctionValueCount(*found->second, functions, cache, active),
                            total);
    }
    for (const AttributeProto &attribute : node.attribute()) {
      if (attribute.has_g()) {
        AddExpandedValueCount(
            ExpandedCallValueCount(attribute.g().node(), functions, cache, active), total);
      }
      for (const GraphProto &nested : attribute.graphs()) {
        AddExpandedValueCount(ExpandedCallValueCount(nested.node(), functions, cache, active),
                              total);
      }
    }
  }
  return total;
}

size_t ExpandedFunctionValueCount(const FunctionProto &function,
                                  const LocalFunctionIndex &functions,
                                  std::unordered_map<const FunctionProto *, size_t> &cache,
                                  std::unordered_set<const FunctionProto *> &active) {
  const auto cached = cache.find(&function);
  if (cached != cache.end())
    return cached->second;
  EXT_ENFORCE_INVALID(active.insert(&function).second, "ExecutionPlan: model-local function '",
                      function.domain(), "::", function.name(), "::", function.overload(),
                      "' participates in a recursive call cycle.");
  size_t total = FunctionValueNameCount(function);
  AddExpandedValueCount(ExpandedCallValueCount(function.node(), functions, cache, active), total);
  active.erase(&function);
  cache.emplace(&function, total);
  return total;
}

} // namespace

ExecutionPlan::ExecutionPlan(const utils::RepeatedProtoField<NodeProto> &nodes,
                             std::unordered_set<std::string> keep)
    : keep_(std::move(keep)) {
  SetNodes(nodes);
  BuildValueDirectory(nodes);
  kernel_workspace_slot_count_ = MaxNodeArity(nodes);
  BuildActions();
}

void ExecutionPlan::AddRangedValues(const utils::RepeatedProtoField<ValueInfoProto> &values) {
  if (dim_ranges_.empty())
    return;
  for (const auto &value : values) {
    if (value.has_type() && UsesDimRange(value.type(), dim_ranges_))
      ranged_values_.emplace(value.name().value(), value.type());
  }
}

void ExecutionPlan::SetRangedInputs(const std::vector<std::string> &external_inputs) {
  if (ranged_values_.empty())
    return;
  const auto add = [&](const std::vector<std::string> &names) {
    for (const auto &name : names)
      if (ranged_values_.contains(name))
        ranged_inputs_.insert(name);
  };
  add(inputs_);
  add(initializers_);
  add(external_inputs);
  std::unordered_set<std::string> produced;
  for (const auto *node : nodes_)
    for (const auto &name : node->output())
      produced.insert(name);
  for (const auto &name : outputs_)
    if (!produced.contains(name) && ranged_values_.contains(name))
      ranged_inputs_.insert(name);
}

ExecutionPlan::ExecutionPlan(const GraphProto &graph, const ExecutionPlanner &planner,
                             const DimRanges &outer_ranges)
    : dim_ranges_(ReadDimRanges(graph, outer_ranges)) {
  ValidateDimRanges(graph, outer_ranges);
  VerifyPersistentInputUses(graph);
  AddRangedValues(graph.value_info());
  AddRangedValues(graph.output());
  AddRangedValues(graph.input());
  inputs_.reserve(graph.input().size());
  for (size_t i = 0; i < graph.input().size(); ++i) {
    const std::string name = graph.input()[i].name();
    if (!name.empty()) {
      keep_.insert(name);
      inputs_.push_back(name);
    }
  }
  initializers_.reserve(graph.initializer().size());
  for (size_t i = 0; i < graph.initializer().size(); ++i) {
    const std::string name = graph.initializer()[i].name();
    if (!name.empty()) {
      keep_.insert(name);
      initializers_.push_back(name);
    }
  }
  outputs_.reserve(graph.output().size());
  for (size_t i = 0; i < graph.output().size(); ++i) {
    const std::string name = graph.output()[i].name();
    if (!name.empty()) {
      keep_.insert(name);
      outputs_.push_back(name);
    }
  }
  SetNodes(graph.node(), planner);
  const auto external_inputs = core::graph::CollectExternalInputs(graph.node());
  SetRangedInputs(external_inputs);
  for (const std::string &name : external_inputs) {
    keep_.insert(name);
  }
  std::unordered_set<std::string> seen;
  CollectGraphValueNames(graph, seen, value_names_);
  kernel_workspace_slot_count_ = MaxNodeArity(graph.node());
  BuildActions();
}

ExecutionPlan::ExecutionPlan(const ModelProto &model, const ExecutionPlanner &planner)
    : ExecutionPlan(model.graph(), planner) {
  const size_t root_value_slot_count = value_names_.size();
  std::unordered_set<std::string> seen(value_names_.begin(), value_names_.end());
  LocalFunctionIndex functions;
  for (const FunctionProto &func : model.functions()) {
    ValidateDimRanges(func);
    functions[FunctionKey(func.domain(), func.name(), func.overload())] = &func;
    for (const auto &input : func.input()) {
      AddValueName(input, seen, value_names_);
    }
    CollectNodeValueNames(func.node(), seen, value_names_);
    kernel_workspace_slot_count_ =
        std::max(kernel_workspace_slot_count_, MaxNodeArity(func.node()));
    for (const auto &output : func.output()) {
      AddValueName(output, seen, value_names_);
    }
    if (temporary_slot_count_ == 0) {
      for (const NodeProto &node : func.node()) {
        if (ParsePeakMemory(ReadNodeMetadata(node, compute::kNodePeakMemoryMetadataKey)) != 0) {
          temporary_slot_count_ = 1;
          break;
        }
      }
    }
  }
  expanded_value_slot_count_ = root_value_slot_count;
  std::unordered_map<const FunctionProto *, size_t> cache;
  std::unordered_set<const FunctionProto *> active;
  AddExpandedValueCount(ExpandedCallValueCount(model.graph().node(), functions, cache, active),
                        expanded_value_slot_count_);
}

ExecutionPlan::ExecutionPlan(const FunctionProto &func, const ExecutionPlanner &planner)
    : dim_ranges_(ReadDimRanges(func)) {
  ValidateDimRanges(func);
  AddRangedValues(func.value_info());
  inputs_.reserve(func.input_size());
  for (size_t i = 0; i < static_cast<std::size_t>(func.input_size()); ++i) {
    const std::string name = func.input(i);
    if (!name.empty()) {
      keep_.insert(name);
      inputs_.push_back(name);
    }
  }
  outputs_.reserve(func.output_size());
  for (size_t i = 0; i < static_cast<std::size_t>(func.output_size()); ++i) {
    const std::string name = func.output(i);
    if (!name.empty()) {
      keep_.insert(name);
      outputs_.push_back(name);
    }
  }
  SetNodes(func.node(), planner);
  const auto external_inputs = core::graph::CollectExternalInputs(func.node());
  SetRangedInputs(external_inputs);
  for (const std::string &name : external_inputs) {
    keep_.insert(name);
  }
  for (const auto &input : func.input()) {
    if (!input.empty()) {
      value_names_.push_back(input);
    }
  }
  kernel_workspace_slot_count_ = MaxNodeArity(func.node());
  BuildValueDirectory(func.node());
  std::unordered_set<std::string> seen(value_names_.begin(), value_names_.end());
  for (const auto &output : func.output()) {
    AddValueName(output, seen, value_names_);
  }
  BuildActions();
}

void ExecutionPlan::SetNodes(const utils::RepeatedProtoField<NodeProto> &nodes,
                             const ExecutionPlanner &planner) {
  nodes_.reserve(nodes.size());
  original_node_indices_.reserve(nodes.size());
  for (const NodeProto &node : nodes) {
    original_node_indices_.push_back(nodes_.size());
    nodes_.push_back(&node);
  }
  if (planner)
    ApplyNodeOrder(planner);
  for (size_t i = 0; i < nodes_.size(); ++i)
    node_index_.emplace(nodes_[i], i);
}

void ExecutionPlan::ApplyNodeOrder(const ExecutionPlanner &planner) {
  std::vector<size_t> order = planner(nodes_);
  EXT_ENFORCE_INVALID(order.size() == nodes_.size(),
                      "ExecutionPlanner: expected one index for each node.");
  std::vector<const NodeProto *> sorted;
  sorted.reserve(order.size());
  std::vector<bool> seen(order.size());
  for (size_t index : order) {
    EXT_ENFORCE_INVALID(index < order.size(), "ExecutionPlanner: node index ", index,
                        " is out of range.");
    EXT_ENFORCE_INVALID(!seen[index], "ExecutionPlanner: duplicate node index ", index, ".");
    seen[index] = true;
    sorted.push_back(nodes_[index]);
  }

  std::unordered_map<std::string, size_t> producers;
  for (size_t i = 0; i < sorted.size(); ++i) {
    for (const std::string &name : sorted[i]->output()) {
      if (!name.empty()) {
        EXT_ENFORCE_INVALID(producers.emplace(name, i).second,
                            "ExecutionPlanner: multiple producers for value '", name, "'.");
      }
    }
  }
  // Overwriting a value in place also overwrites the views aliasing it, so
  // a value read later through one of its views is still in use.
  std::unordered_set<std::string> shape_tagged;
  for (const NodeProto *node : sorted)
    for (std::string &name : ReadLifetimeNames(*node, compute::kReleaseAfterShapeTagMetadataKey))
      shape_tagged.insert(std::move(name));
  std::unordered_map<std::string, std::string> alias_parent;
  for (const NodeProto *node : sorted) {
    if (!compute::IsInPlaceViewNode(*node))
      continue;
    const std::string input = node->input(0);
    const std::string output = node->output(0);
    if (keep_.count(output) == 0 && shape_tagged.count(input) == 0 &&
        shape_tagged.count(output) == 0)
      alias_parent.emplace(output, input);
  }
  std::unordered_set<std::string> later_inputs;
  for (size_t i = sorted.size(); i-- > 0;) {
    const NodeProto &node = *sorted[i];
    auto inputs = core::graph::CollectNodeInputs(node);
    for (const std::string &name : inputs) {
      const auto producer = producers.find(name);
      EXT_ENFORCE_INVALID(producer == producers.end() || producer->second < i,
                          "ExecutionPlanner: node ", order[i], " consumes '", name,
                          "' before its producer.");
    }
    for (const auto &reuse :
         ParseInPlaceReuse(ReadNodeMetadata(node, compute::kInPlaceReuseMetadataKey))) {
      if (reuse.input_index >= 0 && reuse.input_index < node.input_size()) {
        const std::string &name = node.input(static_cast<int>(reuse.input_index));
        EXT_ENFORCE_INVALID(!later_inputs.contains(name), "ExecutionPlanner: in-place reuse of '",
                            name, "' precedes its last topological use.");
      }
    }
    for (const std::string &name : ReadLifetimeNames(node, compute::kReleaseAfterMetadataKey)) {
      const auto producer = producers.find(name);
      EXT_ENFORCE_INVALID(producer == producers.end() || producer->second <= i,
                          "ExecutionPlanner: release_after for '", name,
                          "' precedes its producer.");
    }
    for (std::string &name : inputs) {
      for (auto parent = alias_parent.find(name); parent != alias_parent.end();
           parent = alias_parent.find(parent->second))
        later_inputs.insert(parent->second);
      later_inputs.insert(std::move(name));
    }
  }
  nodes_ = std::move(sorted);
  original_node_indices_ = std::move(order);
}

void ExecutionPlan::BuildValueDirectory(const utils::RepeatedProtoField<NodeProto> &nodes) {
  std::unordered_set<std::string> seen(value_names_.begin(), value_names_.end());
  CollectNodeValueNames(nodes, seen, value_names_);
}

namespace {

// Returns the root of the alias group containing ``name``.
const std::string &PlanAliasRoot(const std::unordered_map<std::string, std::string> &alias_parent,
                                 const std::string &name) {
  const std::string *current = &name;
  for (auto it = alias_parent.find(*current); it != alias_parent.end();
       it = alias_parent.find(*current))
    current = &it->second;
  return *current;
}

// Tells whether ``node`` (at ``index``) may overwrite its input ``input_index``
// in place given the alias groups: a view is never overwritten, and the root of
// a group only by the last node reading the group when no other input of that
// node belongs to the group.
bool AliasedReuseAllowed(const NodeProto &node, size_t index, int input_index,
                         const std::vector<std::string> &node_inputs,
                         const std::unordered_map<std::string, std::string> &alias_parent,
                         const std::unordered_map<std::string, size_t> &subtree_last) {
  const std::string input = node.input(input_index);
  const auto last = subtree_last.find(input);
  if (last == subtree_last.end())
    return true;
  if (alias_parent.count(input) != 0 || last->second != index)
    return false;
  for (int other = 0; other < node.input_size(); ++other)
    if (other != input_index && node.input(other) == input)
      return false;
  // Inputs captured by a subgraph are included in ``node_inputs``.
  for (const std::string &name : node_inputs)
    if (name != input && PlanAliasRoot(alias_parent, name) == input)
      return false;
  return true;
}

} // namespace

void ExecutionPlan::BuildActions() {
  actions_.clear();
  aliased_.clear();
  alias_views_.clear();
  temporary_slot_count_ = 0;
  if (nodes_.empty()) {
    return;
  }
  // Each node typically emits lock-input, allocate-output, execute, and
  // release actions; 4× the node count is a reasonable lower bound.
  actions_.reserve(4 * nodes_.size());

  const std::unordered_set<std::string> input_set(inputs_.begin(), inputs_.end());
  const std::unordered_set<std::string> initializer_set(initializers_.begin(), initializers_.end());
  const std::unordered_set<std::string> output_set(outputs_.begin(), outputs_.end());

  // The memory-management schedule is metadata-driven. Two independent signals
  // are read from the node metadata written by :cpp:class:`compute::
  // ComputeContext`:
  //
  //   * ``release_after`` metadata specifies releases explicitly; intermediates
  //     without an explicit release are freed after their last topological use.
  //     Either way the schedule is materialised as
  //     :cpp:enumerator:`ExecuteActionKind::kRemoveBuffer` /
  //     :cpp:enumerator:`ExecuteActionKind::kRemoveShape` actions tagged with
  //     the releasing node index, so :cpp:func:`ReleaseAfter` reads it back
  //     from :cpp:func:`actions` alone.
  //   * ``strict`` (any ``not_used_after`` entry) means the node range carries
  //     explicit lock-lifetime information; the plan then enforces that the
  //     schedule releases every consumed result, unlocks every input /
  //     initializer at its last use, and creates every released shape.
  //     Node ranges without lifetime metadata (e.g. a model run without the
  //     in-place reuse pass, or annotated only for memory profiling) are built
  //     best-effort and the completeness checks are skipped.
  std::unordered_set<std::string> explicit_releases;
  bool strict = false;
  for (const NodeProto *node_ptr : nodes_) {
    for (const std::string &name :
         ReadLifetimeNames(*node_ptr, compute::kReleaseAfterMetadataKey)) {
      explicit_releases.insert(name);
    }
    const std::vector<std::string> not_used_after =
        ReadLifetimeNames(*node_ptr, compute::kNotUsedAfterMetadataKey);
    if (!not_used_after.empty()) {
      strict = true;
    }
  }

  // Collect the names classified as "shape" by value tagging across the whole
  // node range (via the per-node release_after_shape_tag annotation). A value in
  // this set is a shape (its shape is created / destroyed); any other value is a
  // result (its buffer is allocated / freed).
  std::unordered_set<std::string> shape_tagged;
  for (const NodeProto *node_ptr : nodes_) {
    for (const std::string &name :
         ReadLifetimeNames(*node_ptr, compute::kReleaseAfterShapeTagMetadataKey)) {
      shape_tagged.insert(name);
    }
  }

  // Derive releases for intermediates not named by any explicit annotation,
  // and unlocks for inputs / initializers missing a valid explicit annotation,
  // after their last topological use. Graph rewrites can leave an unlock
  // annotation before a newly added use; such stale annotations are ignored
  // and replaced by a derived unlock at the actual last use.
  std::vector<std::vector<std::string>> topology_releases;
  std::unordered_set<std::string> deferred_releases;
  std::vector<std::vector<std::string>> topology_unlocks;
  std::vector<std::vector<std::string>> per_node_inputs;
  std::unordered_map<std::string, size_t> last_use;
  // Alias edges (view -> aliased input) and, for every member of an alias group,
  // the last node reading it or one of its descendant views.
  std::unordered_map<std::string, std::string> alias_parent;
  std::unordered_map<std::string, size_t> subtree_last;
  {
    const size_t n = nodes_.size();
    per_node_inputs.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      std::vector<std::string> node_inputs =
          ::ONNX_LIGHT_NAMESPACE::core::graph::CollectNodeInputs(*nodes_[i]);
      for (const std::string &name : node_inputs) {
        last_use[name] = i;
      }
      per_node_inputs.push_back(std::move(node_inputs));
    }
    std::unordered_set<std::string> valid_explicit_unlocks;
    for (size_t i = 0; i < n; ++i) {
      for (const std::string &name :
           ReadLifetimeNames(*nodes_[i], compute::kNotUsedAfterMetadataKey)) {
        const auto it = last_use.find(name);
        if (it == last_use.end() || i >= it->second) {
          valid_explicit_unlocks.insert(name);
        }
      }
    }
    // A view node (compute::IsInPlaceViewNode) runs in place: its output 0 shares
    // the buffer of its input 0. A kernel registered for a view operator may
    // still copy, so any name of an alias chain may own the buffer its
    // descendant views read: every name is released only after the last use of
    // itself and of all its descendant views (never when it is kept). A view's
    // buffer is never reused in place; the root of a group may be reused by the
    // last node reading the group when that node reads no other member.
    // View edges (output, input) in topological order.
    std::vector<std::pair<std::string, std::string>> alias_edges;
    std::unordered_map<std::string, size_t> producer_index;
    for (size_t i = 0; i < n; ++i) {
      const NodeProto &node = *nodes_[i];
      for (const std::string &name : node.output())
        if (!name.empty())
          producer_index.emplace(name, i);
      if (!compute::IsInPlaceViewNode(node))
        continue;
      const std::string input = node.input(0);
      const std::string output = node.output(0);
      // A kept output (declared output of this scope, retained value) outlives the
      // scope, so the session gives it its own buffer instead of a view.
      if (keep_.count(output) != 0 || shape_tagged.count(input) != 0 ||
          shape_tagged.count(output) != 0)
        continue;
      alias_edges.emplace_back(output, input);
      alias_parent.emplace(output, input);
      aliased_.insert(input);
      aliased_.insert(output);
      alias_views_.insert(output);
    }
    for (const std::string &name : aliased_) {
      size_t own_last = 0;
      if (const auto it = last_use.find(name); it != last_use.end())
        own_last = it->second;
      else if (const auto produced = producer_index.find(name); produced != producer_index.end())
        own_last = produced->second;
      subtree_last.emplace(name, own_last);
    }
    // Each ancestor may own the buffer a descendant view reads. Reverse
    // topological order finalizes a view before propagating it to its input, so
    // every edge is visited once.
    for (auto edge = alias_edges.rbegin(); edge != alias_edges.rend(); ++edge) {
      size_t &parent_last = subtree_last.at(edge->second);
      parent_last = std::max(parent_last, subtree_last.at(edge->first));
    }
    std::vector<std::vector<std::string>> alias_releases(n);
    for (const auto &[name, last] : subtree_last) {
      if (keep_.count(name) != 0)
        continue;
      deferred_releases.insert(name);
      alias_releases[last].push_back(name);
    }
    for (auto &names : alias_releases)
      std::sort(names.begin(), names.end());
    topology_releases.assign(n, {});
    topology_unlocks.assign(n, {});
    for (size_t i = 0; i < n; ++i) {
      topology_releases[i] = std::move(alias_releases[i]);
      for (const std::string &name : per_node_inputs[i]) {
        const auto it = last_use.find(name);
        if (it == last_use.end() || it->second != i) {
          continue;
        }
        if (keep_.count(name) == 0 && explicit_releases.count(name) == 0 &&
            deferred_releases.count(name) == 0) {
          topology_releases[i].push_back(name);
        }
        if ((input_set.count(name) != 0 || initializer_set.count(name) != 0) &&
            output_set.count(name) == 0 && valid_explicit_unlocks.count(name) == 0) {
          topology_unlocks[i].push_back(name);
        }
      }
    }
  }

  // Track inputs / initializers that are currently locked so each is locked
  // exactly once (on first use) and unlocked exactly once (on last use).
  std::unordered_set<std::string> locked;
  auto lock_if_needed = [&](const std::string &name) {
    if (locked.count(name) != 0) {
      return;
    }
    if (initializer_set.count(name) != 0) {
      actions_.emplace_back(ExecuteActionKind::kLockInitializer, name);
      locked.insert(name);
    } else if (input_set.count(name) != 0) {
      actions_.emplace_back(ExecuteActionKind::kLockInput, name);
      locked.insert(name);
    }
  };

  // Names for which a shape was created / a buffer was released, used by the
  // completeness checks in strict mode.
  std::unordered_set<std::string> created_shapes;
  std::unordered_set<std::string> released;

  for (size_t i = 0; i < nodes_.size(); ++i) {
    const NodeProto &node = *nodes_[i];

    // Lock an input / initializer the first time it is referenced, including
    // external inputs captured by a subgraph.
    for (const std::string &name : per_node_inputs[i]) {
      lock_if_needed(name);
    }

    // Read the in-place reuse decisions attached to this node so that an output
    // covered by a reuse opportunity reuses an input buffer instead of being
    // freshly allocated.
    const std::vector<compute::InPlaceReuse> reuse =
        ParseInPlaceReuse(ReadNodeMetadata(node, compute::kInPlaceReuseMetadataKey));

    // Allocate a result (or create a shape) for each named output.
    for (int o = 0; o < node.output_size(); ++o) {
      const std::string out = node.output(o);
      if (out.empty()) {
        continue;
      }
      if (shape_tagged.count(out) != 0) {
        // A shape is created (metadata only, no data buffer).
        actions_.emplace_back(ExecuteActionKind::kCreateShape, out);
        created_shapes.insert(out);
        continue;
      }
      const compute::InPlaceReuse *match = nullptr;
      for (const compute::InPlaceReuse &r : reuse) {
        if (r.output_index == o) {
          match = &r;
          break;
        }
      }
      if (match != nullptr && match->input_index >= 0 &&
          match->input_index < static_cast<int64_t>(node.input_size()) &&
          !AliasedReuseAllowed(node, i, static_cast<int>(match->input_index), per_node_inputs[i],
                               alias_parent, subtree_last)) {
        // A view still reads this buffer, so it must not be overwritten.
        match = nullptr;
      }
      if (match != nullptr) {
        // The result reuses an input buffer in place: no fresh allocation, the
        // action carries the in-place decision and the reused input name.
        std::string target;
        if (match->input_index >= 0 &&
            match->input_index < static_cast<int64_t>(node.input_size())) {
          target = node.input(static_cast<int>(match->input_index));
        }
        actions_.emplace_back(ExecuteActionKind::kAllocateBuffer, out, 0, 0, std::move(target),
                              *match);
      } else {
        // A result is freshly allocated (no in-place reuse for this output).
        actions_.emplace_back(ExecuteActionKind::kAllocateBuffer, out);
      }
    }

    // A temporary/scratch buffer required by the node's kernel to handle a
    // memory peak is allocated right before the node runs and freed right
    // after. The size is read from the peak-memory metadata written by
    // :cpp:func:`compute::WritePeakMemoryToMetadata`; nodes without it (or
    // with a non-positive estimate) need no scratch buffer.
    const size_t peak_memory =
        ParsePeakMemory(ReadNodeMetadata(node, compute::kNodePeakMemoryMetadataKey));
    if (peak_memory != 0) {
      temporary_slot_count_ = 1;
      actions_.emplace_back(ExecuteActionKind::kAllocateTemporaryBuffer, std::string(), i,
                            peak_memory);
    }

    // A node execution does not target a named result, so its name is empty;
    // the node it runs is identified by ``node_index``.
    actions_.emplace_back(ExecuteActionKind::kExecuteNode, std::string(), i);

    if (peak_memory != 0) {
      actions_.emplace_back(ExecuteActionKind::kRemoveTemporaryBuffer, std::string(), i,
                            peak_memory);
    }

    // Free the intermediates whose last use falls at this node and unlock the
    // inputs / initializers reaching their last use here (not_used_after). The
    // explicitly annotated releases take precedence over the topology
    // fallback for names absent from all release metadata. Both are tagged with
    // the releasing node index ``i`` so :cpp:func:`ReleaseAfter` can read them
    // back from :cpp:func:`actions`.
    for (const std::string &name : ReadLifetimeNames(node, compute::kReleaseAfterMetadataKey)) {
      const auto last_use_it = last_use.find(name);
      EXT_ENFORCE_INVALID(last_use_it == last_use.end() || i >= last_use_it->second,
                          "ExecutionPlan: release_after for '", name,
                          "' precedes its last topological use.");
      // A name of an alias chain is released after the last use of its views.
      if (keep_.count(name) != 0 || deferred_releases.count(name) != 0) {
        continue;
      }
      if (shape_tagged.count(name) != 0) {
        // A shape is destroyed: it must have been created earlier.
        EXT_ENFORCE(!strict || created_shapes.count(name) != 0, "ExecutionPlan: shape '", name,
                    "' is released but was never created (missing shape metadata).");
        actions_.emplace_back(ExecuteActionKind::kRemoveShape, name, i);
      } else {
        actions_.emplace_back(ExecuteActionKind::kRemoveBuffer, name, i);
      }
      released.insert(name);
    }
    for (const std::string &name : topology_releases[i]) {
      actions_.emplace_back(shape_tagged.count(name) != 0 ? ExecuteActionKind::kRemoveShape
                                                          : ExecuteActionKind::kRemoveBuffer,
                            name, i);
      released.insert(name);
    }
    for (const std::string &name : ReadLifetimeNames(node, compute::kNotUsedAfterMetadataKey)) {
      const auto last_use_it = last_use.find(name);
      if (last_use_it != last_use.end() && i < last_use_it->second) {
        continue;
      }
      if (initializer_set.count(name) != 0) {
        actions_.emplace_back(ExecuteActionKind::kUnlockInitializer, name);
        locked.erase(name);
      } else if (input_set.count(name) != 0) {
        actions_.emplace_back(ExecuteActionKind::kUnlockInput, name);
        locked.erase(name);
      }
    }
    for (const std::string &name : topology_unlocks[i]) {
      if (initializer_set.count(name) != 0) {
        actions_.emplace_back(ExecuteActionKind::kUnlockInitializer, name);
        locked.erase(name);
      } else if (input_set.count(name) != 0) {
        actions_.emplace_back(ExecuteActionKind::kUnlockInput, name);
        locked.erase(name);
      }
    }
  }

  if (strict) {
    // The node range carries explicit lock-lifetime metadata, so the metadata
    // must fully cover the schedule: every intermediate result that is consumed
    // by a later node must be released, and every input / initializer that
    // reaches its last use must be unlocked. Anything left unresolved means the
    // ComputeContext annotation is incomplete.
    std::unordered_set<std::string> consumed;
    for (const auto &node_inputs : per_node_inputs) {
      consumed.insert(node_inputs.begin(), node_inputs.end());
    }
    for (const NodeProto *node_ptr : nodes_) {
      for (int o = 0; o < node_ptr->output_size(); ++o) {
        const std::string out = node_ptr->output(o);
        if (out.empty() || output_set.count(out) != 0) {
          // Empty or declared graph / function output: kept, never released.
          continue;
        }
        if (consumed.count(out) == 0) {
          // Dead result never referenced again: the ComputeContext does not
          // schedule a release for it, so neither does the plan.
          continue;
        }
        EXT_ENFORCE(released.count(out) != 0, "ExecutionPlan: result '", out,
                    "' is never released or unlocked (missing release metadata).");
      }
    }
    for (const std::string &name : locked) {
      // An input / initializer that is also a declared output stays locked for
      // the caller; anything else must have been unlocked at its last use.
      EXT_ENFORCE(output_set.count(name) != 0, "ExecutionPlan: input or initializer '", name,
                  "' is never unlocked (missing not_used_after metadata).");
    }
  } else {
    // No lifetime metadata: unlock anything still locked once the whole
    // sequence has run. Iterate in declared order for determinism.
    for (const std::string &name : inputs_) {
      if (locked.erase(name) != 0) {
        actions_.emplace_back(ExecuteActionKind::kUnlockInput, name);
      }
    }
    for (const std::string &name : initializers_) {
      if (locked.erase(name) != 0) {
        actions_.emplace_back(ExecuteActionKind::kUnlockInitializer, name);
      }
    }
  }
}

void ExecutionPlan::ReleaseAfter(const NodeProto &node, RuntimeContext &rt) const {
  auto it = node_index_.find(&node);
  if (it == node_index_.end()) {
    return;
  }
  // The release schedule lives entirely in :cpp:func:`actions`: every
  // intermediate whose last use falls at ``node`` is materialised as a
  // kRemoveBuffer / kRemoveShape / kRemoveSequence / kRemoveMap action tagged
  // with this node's index.
  const size_t index = it->second;
  for (const ExecuteAction &action : actions_) {
    if (action.node_index() != index) {
      continue;
    }
    // Sequence edges may use either the tensor sequence map or RuntimeValue storage.
    switch (action.kind()) {
    case ExecuteActionKind::kRemoveBuffer:
      rt.Remove(action.name());
      break;
    case ExecuteActionKind::kRemoveShape:
      rt.RemoveShape(action.name());
      break;
    case ExecuteActionKind::kRemoveSequence:
      rt.Remove(action.name());
      break;
    case ExecuteActionKind::kRemoveMap:
      rt.RemoveMap(action.name());
      break;
    default:
      break;
    }
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
