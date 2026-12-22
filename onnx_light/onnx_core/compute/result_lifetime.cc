// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/compute/result_lifetime.h"

#include "onnx_core/compute/inplace_reuse.h"
#include "onnx_core/graph/graph_manipulations.h"

namespace ONNX_LIGHT_NAMESPACE::core::compute {

const std::string &AliasRoot(const AliasParentMap &alias_parent, const std::string &name) {
  const std::string *current = &name;
  for (auto parent = alias_parent.find(*current); parent != alias_parent.end();
       parent = alias_parent.find(*current))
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
    for (auto parent = alias_parent.find(name); parent != alias_parent.end();
         parent = alias_parent.find(parent->second)) {
      if (seen.insert(parent->second).second)
        extended.push_back(parent->second);
    }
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
  for (int i = 0; i < num_nodes; ++i) {
    const NodeProto &node = nodes[i];
    std::vector<std::string> &referenced = referenced_per_node[static_cast<std::size_t>(i)];
    // A view is produced before its consumers, so its parent is already known here.
    referenced = ExtendAliasReferences(::ONNX_LIGHT_NAMESPACE::core::graph::CollectNodeInputs(node),
                                       info.alias_parent);
    for (const std::string &name : referenced) {
      info.last_use[name] = i;
    }
    if (IsInPlaceViewNode(node) && info.keep.count(node.output(0)) == 0) {
      info.alias_parent.emplace(node.output(0), node.input(0));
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
