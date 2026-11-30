// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/patterns/collections/partition_group_pattern.h"

#include "onnx_core/builder/graph_graph.h"

#include <stdexcept>
#include <utility>

namespace ONNX_LIGHT_NAMESPACE::onnx_patterns {

PartitionGroupPattern::PartitionGroupPattern(int priority,
                                             std::optional<uint64_t> max_boundary_bytes,
                                             uint64_t min_group_nodes, uint64_t max_group_nodes,
                                             std::optional<uint64_t> max_constant_inputs,
                                             bool tag_nodes)
    : PatternOptimization(priority, "PartitionGroup"),
      options_{max_boundary_bytes, min_group_nodes, max_group_nodes, max_constant_inputs},
      tag_nodes_(tag_nodes) {
  if (min_group_nodes < 2 || max_group_nodes < min_group_nodes)
    throw std::invalid_argument("PartitionGroup requires 2 <= min_group_nodes <= max_group_nodes.");
}

std::set<std::string> PartitionGroupPattern::FastOpType() const { return {}; }

core::builder::MatchResult PartitionGroupPattern::Match(core::builder::GraphGraph &graph,
                                                        const NodeProto &candidate) const {
  if (graph.Builder().Nodes().empty() || &candidate != &graph.Builder().Nodes()[0])
    return NoMatch(candidate, "operator grouping runs only at the first graph node");
  std::shared_ptr<const core::builder::PatternApplication> application;
  auto proposal = core::graph::ProposePartitionGroups(
      graph, options_, tag_nodes_ ? nullptr : &application, tag_nodes_);
  if (proposal.status == core::graph::OperatorGroupStatus::kInsideFunction)
    return NoMatch(candidate, "local-function bodies must not introduce recursive groups");
  if (!tag_nodes_ && proposal.status == core::graph::OperatorGroupStatus::kIncompatibleOpset)
    return NoMatch(candidate, "PartitionGroup requires ai.rt opset 1");
  if (proposal.status != core::graph::OperatorGroupStatus::kFound)
    return NoMatch(candidate, "no extractable low-transfer operator interval");
  if (tag_nodes_) {
    auto nodes = core::graph::OperatorGroupTagNodes(proposal, graph.Builder().Nodes());
    std::vector<std::string> tags;
    tags.reserve(proposal.groups.size());
    for (std::size_t index = 0; index < proposal.groups.size(); ++index) {
      const auto &group = proposal.groups[index];
      tags.push_back("group=" + std::to_string(index) + ";transfer_bytes=" +
                     (group.transfer_bytes ? std::to_string(*group.transfer_bytes) : "unknown"));
    }
    auto replacements = core::graph::MakeOperatorGroupTagReplacements(
        proposal, graph.Builder().Nodes(), core::graph::kPartitionGroupNodeTagMetadataKey, tags);
    bool changed = false;
    for (std::size_t index = 0; index < replacements.size(); ++index)
      changed = changed || !replacements[index].Equals(*nodes[index]);
    if (!changed)
      return NoMatch(candidate, "partition-group nodes already carry the current tags");
    application = std::make_shared<core::builder::PatternApplication>(
        [replacements = std::move(replacements)]() {
          return utils::CopyWithSharedTensorStorage(replacements);
        });
    const NodeProto *insert_at = nodes.front();
    return {this, std::move(nodes), insert_at, std::nullopt, std::move(application)};
  }
  auto nodes = proposal.MatchedNodes(graph.Builder().Nodes());
  return {this, std::move(nodes), &graph.Builder().Nodes()[proposal.first], std::nullopt,
          std::move(application)};
}

utils::RepeatedProtoField<NodeProto>
PartitionGroupPattern::Apply(core::builder::GraphGraph &graph,
                             const std::vector<const NodeProto *> &nodes) const {
  if (nodes.empty() || nodes[0] == nullptr || graph.Builder().Nodes().empty())
    throw core::builder::BuilderError("PartitionGroup::Apply expects a nonempty match.");
  if (tag_nodes_)
    return core::graph::MakePartitionGroupTagReplacements(graph, nodes, options_);
  return core::graph::MakePartitionGroupReplacements(graph, nodes, options_);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_patterns
