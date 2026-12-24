// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/compute/result_lifetime.h"

#include "onnx_core/compute/inplace_reuse.h"
#include "onnx_core/graph/graph_manipulations.h"
#include "onnx_proto/onnx_verify.h"

namespace ONNX_LIGHT_NAMESPACE::core::compute {

std::vector<std::string> ReadLifetimeNames(const NodeProto &node, const char *key) {
  const auto find = [&](const char *name) -> std::string_view {
    for (const auto &entry : node.metadata_props())
      if (entry.key() == name)
        return entry.value().sv();
    return {};
  };
  auto value = find(key);
  const auto encoding = find(kLifetimeNamesEncodingMetadataKey);
  EXT_ENFORCE_INVALID(encoding.empty() || encoding == "percent",
                      "ExecutionPlan: unknown lifetime name encoding.");
  std::vector<std::string> names;
  while (!value.empty()) {
    const auto end = value.find(';');
    const auto part = value.substr(0, end);
    if (!part.empty()) {
      std::string &name = names.emplace_back();
      for (std::size_t i = 0; i < part.size(); ++i) {
        if (encoding.empty() || part[i] != '%') {
          name += part[i];
          continue;
        }
        const auto escape = part.substr(i, 3);
        EXT_ENFORCE_INVALID(escape == "%25" || escape == "%3B",
                            "ExecutionPlan: invalid encoded lifetime name.");
        name += escape == "%25" ? '%' : ';';
        i += 2;
      }
    }
    if (end == std::string_view::npos)
      break;
    value.remove_prefix(end + 1);
  }
  return names;
}

const std::string &AliasRoot(const AliasParentMap &alias_parent, const std::string &name) {
  const std::string *current = &name;
  std::size_t steps = 0;
  for (auto parent = alias_parent.find(*current);
       parent != alias_parent.end() && steps < alias_parent.size();
       parent = alias_parent.find(*current), ++steps)
    current = &parent->second;
  return *current;
}

std::vector<std::string> ExtendAliasReferences(const std::vector<std::string> &references,
                                               const AliasParentMap &alias_parent) {
  std::vector<std::string> extended = references;
  if (alias_parent.empty())
    return extended;
  std::unordered_set<std::string> seen(references.begin(), references.end());
  for (const std::string &name : references) {
    if (alias_parent.count(name) == 0)
      continue;
    const std::string &root = AliasRoot(alias_parent, name);
    if (seen.insert(root).second)
      extended.push_back(root);
  }
  return extended;
}

namespace {

ResultLifetimeInfo ComputeResultLifetimeInfoImpl(const utils::RepeatedProtoField<NodeProto> &nodes,
                                                 bool allow_input_overwrite,
                                                 ResultLifetimeInfo info) {
  const int num_nodes = nodes.size();
  info.resize(static_cast<std::size_t>(num_nodes));

  // Names whose buffers must never be overwritten in place: declared graph
  // inputs, initializers and declared graph outputs are owned by the caller
  // or must outlive the run. Declared graph inputs are protected unless
  // ``allow_input_overwrite`` explicitly opts into reusing them, in which case
  // only initializers and outputs stay protected.
  for (const std::string &name : info.graph_inputs) {
    if (!allow_input_overwrite) {
      info.keep.insert(name);
    }
  }
  info.keep.insert(info.graph_initializers.begin(), info.graph_initializers.end());
  info.keep.insert(info.graph_outputs.begin(), info.graph_outputs.end());

  // Producer node index for every top-level intermediate, and the index of
  // the last node that references each name (directly or via a subgraph).
  // When input overwrite is allowed, declared graph inputs are treated as
  // available before the first node (producer index ``-1``) so they can be
  // reused once they reach their last use.
  std::vector<std::vector<std::string>> &referenced_per_node = info.references;
  referenced_per_node.assign(static_cast<std::size_t>(num_nodes), {});
  if (allow_input_overwrite) {
    for (const std::string &name : info.graph_inputs) {
      if (!name.empty()) {
        info.producer[name] = -1;
      }
    }
  }
  // Root of every view, filled in topological order so each lookup is O(1).
  std::unordered_map<std::string, std::string> alias_root;
  for (int i = 0; i < num_nodes; ++i) {
    const NodeProto &node = nodes[i];
    std::vector<std::string> &referenced = referenced_per_node[static_cast<std::size_t>(i)];
    // A view is produced before its consumers, so its root is already known here.
    referenced = ::ONNX_LIGHT_NAMESPACE::core::graph::CollectNodeInputs(node);
    if (!alias_root.empty()) {
      std::unordered_set<std::string> seen(referenced.begin(), referenced.end());
      const std::size_t direct = referenced.size();
      for (std::size_t r = 0; r < direct; ++r) {
        const auto root = alias_root.find(referenced[r]);
        if (root != alias_root.end() && seen.insert(root->second).second)
          referenced.push_back(root->second);
      }
    }
    for (const std::string &name : referenced) {
      info.last_use[name] = i;
    }
    if (IsInPlaceViewNode(node) && info.keep.count(node.output(0)) == 0 &&
        info.alias_parent.emplace(node.output(0), node.input(0)).second) {
      const std::string input = node.input(0);
      const auto parent_root = alias_root.find(input);
      alias_root.emplace(node.output(0),
                         parent_root == alias_root.end() ? input : parent_root->second);
    }
    for (int o = 0; o < node.output_size(); ++o) {
      const std::string name = node.output(o);
      if (!name.empty() && info.producer.find(name) == info.producer.end()) {
        info.producer[name] = i;
        // An output with no consumer dies immediately after its producer.
        info.last_use.emplace(name, i);
      }
    }
  }

  for (int i = 0; i < num_nodes; ++i) {
    std::vector<std::string> release_candidates = referenced_per_node[static_cast<std::size_t>(i)];
    for (const std::string &output : nodes[i].output()) {
      if (!output.empty()) {
        release_candidates.push_back(output);
      }
    }
    for (const std::string &name : release_candidates) {
      auto use_it = info.last_use.find(name);
      if (use_it == info.last_use.end() || use_it->second != i) {
        continue;
      }
      if (info.graph_inputs.count(name) || info.graph_initializers.count(name)) {
        info[static_cast<std::size_t>(i)].not_used_after.push_back(name);
      }
      if (info.keep.count(name)) {
        continue;
      }
      auto prod_it = info.producer.find(name);
      // Releasable values here are top-level intermediates produced by a
      // node. ``-1`` marks declared graph inputs when input overwrite
      // is enabled; they are not considered "results to release" metadata.
      // Unused outputs are released at their producing node.
      if (prod_it == info.producer.end() || prod_it->second < 0 || prod_it->second > i) {
        continue;
      }
      info[static_cast<std::size_t>(i)].release_after.push_back(name);
    }
  }

  return info;
}

} // namespace

ResultLifetimeInfo ComputeResultLifetimeInfo(const GraphProto &graph, bool allow_input_overwrite) {
  ResultLifetimeInfo info;
  for (const auto &input : graph.input()) {
    info.graph_inputs.insert(input.name());
  }
  for (const auto &initializer : graph.initializer()) {
    info.graph_initializers.insert(initializer.name());
  }
  for (const auto &initializer : graph.extended_initializer()) {
    info.graph_initializers.insert(initializer.name());
  }
  for (const auto &output : graph.output()) {
    info.graph_outputs.insert(output.name());
  }
  return ComputeResultLifetimeInfoImpl(graph.node(), allow_input_overwrite, std::move(info));
}

ResultLifetimeInfo ComputeResultLifetimeInfo(const FunctionProto &function,
                                             bool allow_input_overwrite) {
  ResultLifetimeInfo info;
  info.graph_inputs.insert(function.input().begin(), function.input().end());
  info.graph_outputs.insert(function.output().begin(), function.output().end());
  return ComputeResultLifetimeInfoImpl(function.node(), allow_input_overwrite, std::move(info));
}

} // namespace ONNX_LIGHT_NAMESPACE::core::compute
