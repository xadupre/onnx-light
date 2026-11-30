// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/graph/graph_partition.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/compute/value_tags.h"
#include "onnx_core/shapes/dispatch_table.h"
#include "onnx_core/shapes/shape_inference.h"
#include "onnx_proto/onnx_helper.h"

namespace ONNX_LIGHT_NAMESPACE::core::graph {
namespace {

using core::builder::GraphGraph;
using ValueInfos = std::unordered_map<std::string, const ValueInfoProto *>;

bool IsGroup(const NodeProto &node) {
  return node.domain() == "ai.rt" &&
         (node.op_type() == "PartitionGroup" || node.op_type().find("PartitionGroup_") == 0);
}

ValueInfos Descriptors(const GraphProto &graph) {
  ValueInfos result;
  for (const auto *values : {&graph.input(), &graph.output(), &graph.value_info()})
    for (const auto &value : *values)
      result.emplace(value.name().value(), &value);
  return result;
}

bool Extractable(const NodeProto &node, const core::shapes::ShapesContext &shapes,
                 const ValueInfos &descriptors) {
  if (IsGroup(node) || !node.device_configurations().empty())
    return false;
  if (!core::shapes::HasShapeInference(shapes, node) &&
      !core::shapes::CanSeedAnnotatedOutputsForUnknownCustomOp(shapes, node, descriptors))
    return false;
  const auto extractable_graph = [&](const GraphProto &body) {
    const auto annotations = Descriptors(body);
    return std::all_of(body.node().begin(), body.node().end(), [&](const NodeProto &inner) {
      return Extractable(inner, shapes, annotations);
    });
  };
  for (const auto &attribute : node.attribute()) {
    if (!attribute.ref_attr_name().empty())
      return false;
    if (attribute.has_g() && !extractable_graph(attribute.g()))
      return false;
    for (const auto &body : attribute.graphs())
      if (!extractable_graph(body))
        return false;
  }
  return true;
}

GraphProto AnalysisGraph(GraphGraph &graph) {
  auto &builder = graph.Builder();
  GraphProto snapshot = builder.BuildGraph();
  auto describe = [&](ValueInfoProto &value) {
    const std::string name = value.name().value();
    if (builder.Shapes().HasType(name))
      *value.mutable_type() = builder.Shapes().GetType(name);
    if (graph.HasShape(name))
      core::symbolic::SymTensorToValueInfo(graph.GetShape(name), value);
    const auto &tags = builder.Compute().ValueTags();
    const auto tag = tags.find(name);
    if (tag != tags.end()) {
      StringStringEntryProto *metadata = nullptr;
      for (auto &entry : value.ref_metadata_props())
        if (entry.key() == core::compute::kValueTagMetadataKey) {
          metadata = &entry;
          break;
        }
      if (metadata == nullptr) {
        metadata = value.add_metadata_props();
        metadata->set_key(core::compute::kValueTagMetadataKey);
      }
      metadata->set_value(tag->second);
    }
  };
  for (auto &value : snapshot.ref_input())
    describe(value);
  for (auto &value : snapshot.ref_output())
    describe(value);
  std::unordered_set<std::string> described;
  for (auto &value : snapshot.ref_value_info()) {
    describe(value);
    described.insert(value.name().value());
  }
  for (const auto &node : snapshot.node())
    for (const auto *names : {&node.input(), &node.output()})
      for (const auto &name : *names)
        if (!name.empty() && described.insert(name.value()).second) {
          auto &value = *snapshot.add_value_info();
          value.set_name(name);
          describe(value);
        }
  std::unordered_set<std::string> captures;
  builder.CollectImplicitInputs(captures);
  std::vector<std::string> ordered(captures.begin(), captures.end());
  std::sort(ordered.begin(), ordered.end());
  for (const auto &name : ordered) {
    // Analysis-only declarations preserve constant provenance without loading weights.
    const bool constant = graph.IsConstant(name);
    if (constant)
      snapshot.add_initializer()->set_name(name);
    auto &value = *(constant ? snapshot.add_value_info() : snapshot.add_input());
    value.set_name(name);
    describe(value);
  }
  return snapshot;
}

OperatorGroupProposal Groups(GraphGraph &graph, const GraphProto &snapshot,
                             const OperatorGroupOptions &options,
                             bool include_related_nodes = false) {
  const auto descriptors = Descriptors(snapshot);
  std::set<size_t> excluded;
  for (size_t index = 0; index < snapshot.node().size(); ++index)
    if (!Extractable(snapshot.node()[index], graph.Builder().Shapes(), descriptors))
      excluded.insert(index);
  auto proposal = ProposeOperatorGroups(snapshot, options, {}, excluded);
  if (include_related_nodes && proposal.status == OperatorGroupStatus::kFound) {
    proposal.related_node_indices.resize(proposal.groups.size());
    for (std::size_t group_index = 0; group_index < proposal.groups.size(); ++group_index) {
      const auto &group = proposal.groups[group_index];
      const auto producers = FindCommonOperatorGroupInputs(graph, {&group, 1});
      for (const auto &producer : producers) {
        if (producer.input_index >= group.inputs.size())
          throw builder::BuilderError(
              "PartitionGroup input producer refers to an invalid group boundary port.");
        const NodeProto *source = graph.NodeBefore(group.inputs[producer.input_index]);
        if (source != nullptr)
          proposal.related_node_indices[group_index].push_back(graph.Position(*source));
      }
      auto &related = proposal.related_node_indices[group_index];
      std::sort(related.begin(), related.end());
      related.erase(std::unique(related.begin(), related.end()), related.end());
    }
  }
  return proposal;
}

NodeProto MakeGroup(GraphGraph &graph, const GraphProto &snapshot, const OperatorGroup &group,
                    const ValueInfos &descriptors, size_t &suffix,
                    OperatorGroupFunctions &functions) {
  auto &source = graph.Builder();
  source.SetOpsetVersion("ai.rt", 1);
  GraphProto body;
  std::unordered_set<std::string> annotated;
  auto annotate = [&](const std::string &name) {
    const auto found = descriptors.find(name);
    if (found != descriptors.end() && annotated.insert(name).second)
      *body.add_value_info() = *found->second;
  };
  for (const auto &input : group.inputs) {
    auto &value = *body.add_input();
    value.set_name(input);
    const auto found = descriptors.find(input);
    if (found != descriptors.end())
      value = *found->second;
    annotated.insert(input);
  }
  for (const auto &output : group.outputs) {
    auto &value = *body.add_output();
    value.set_name(output);
    const auto found = descriptors.find(output);
    if (found != descriptors.end())
      value = *found->second;
    annotated.insert(output);
  }
  for (size_t index : group.node_indices) {
    const auto &node = snapshot.node()[index];
    *body.add_node() = utils::CopyWithSharedTensorStorage(node);
    for (const auto &output : node.output())
      if (!output.empty())
        annotate(output.value());
  }
  const auto producers = FindCommonOperatorGroupInputs(graph, {&group, 1});
  const auto inputs = InlineOperatorGroupInputs(body, group, producers);
  const std::string name = functions.Add(std::move(body), suffix);
  return MakeNode(name.c_str(), inputs, group.outputs, "ai.rt",
                  source.UniqueName("PartitionGroup").c_str());
}

OperatorGroupStatus Eligibility(const GraphGraph &graph, bool allow_incompatible_opset = false) {
  if (graph.Builder().IsInsideLocalFunction())
    return OperatorGroupStatus::kInsideFunction;
  const int version = graph.Builder().OpsetVersion("ai.rt");
  if (!allow_incompatible_opset && version > 0 && version != 1)
    return OperatorGroupStatus::kIncompatibleOpset;
  return OperatorGroupStatus::kFound;
}

utils::RepeatedProtoField<NodeProto> MakeReplacements(GraphGraph &graph, const GraphProto &snapshot,
                                                      const OperatorGroupProposal &proposal) {
  const auto descriptors = Descriptors(snapshot);
  size_t suffix = 0;
  OperatorGroupFunctions functions(graph.Builder(), "PartitionGroup");
  return MakeOperatorGroupReplacements(graph, proposal, [&](std::size_t group) {
    return MakeGroup(graph, snapshot, proposal.groups[group], descriptors, suffix, functions);
  });
}

} // namespace

OperatorGroupProposal
ProposePartitionGroups(GraphGraph &graph, const OperatorGroupOptions &options,
                       std::shared_ptr<const builder::PatternApplication> *application) {
  if (application != nullptr)
    application->reset();
  if (options.min_group_nodes < 2 || options.max_group_nodes < options.min_group_nodes)
    throw std::invalid_argument(
        "Operator grouping requires 2 <= min_group_nodes <= max_group_nodes.");
  if (graph.Builder().Nodes().empty())
    return {};
  const auto status = Eligibility(graph);
  if (status != OperatorGroupStatus::kFound) {
    OperatorGroupProposal proposal;
    proposal.status = status;
    return proposal;
  }
  GraphProto snapshot = AnalysisGraph(graph);
  auto proposal = Groups(graph, snapshot, options);
  if (application != nullptr && proposal.status == OperatorGroupStatus::kFound)
    *application = std::make_shared<builder::PatternApplication>(
        [&graph, snapshot = std::move(snapshot), proposal]() {
          return MakeReplacements(graph, snapshot, proposal);
        });
  return proposal;
}

utils::RepeatedProtoField<NodeProto>
MakePartitionGroupReplacements(GraphGraph &graph, const std::vector<const NodeProto *> &nodes,
                               const OperatorGroupOptions &options) {
  if (nodes.empty() || nodes[0] == nullptr || graph.Builder().Nodes().empty())
    throw core::builder::BuilderError("PartitionGroup::Apply expects a nonempty match.");
  graph.Position(*nodes[0]);
  if (Eligibility(graph) != OperatorGroupStatus::kFound)
    throw core::builder::BuilderError("PartitionGroup::Apply received an inconsistent match.");
  const GraphProto snapshot = AnalysisGraph(graph);
  const auto proposal = Groups(graph, snapshot, options);
  if (proposal.status != OperatorGroupStatus::kFound ||
      proposal.MatchedNodes(graph.Builder().Nodes()) != nodes)
    throw core::builder::BuilderError("PartitionGroup::Apply received an inconsistent match.");
  return MakeReplacements(graph, snapshot, proposal);
}

std::optional<OperatorGroupTagUpdate> ProposePartitionGroupTags(GraphGraph &graph,
                                                                const OperatorGroupOptions &options,
                                                                OperatorGroupStatus *status) {
  if (options.min_group_nodes < 2 || options.max_group_nodes < options.min_group_nodes)
    throw std::invalid_argument(
        "Operator grouping requires 2 <= min_group_nodes <= max_group_nodes.");
  OperatorGroupStatus found_status =
      graph.Builder().Nodes().empty() ? OperatorGroupStatus::kNoMatch : Eligibility(graph, true);
  if (status != nullptr)
    *status = found_status;
  if (found_status == OperatorGroupStatus::kInsideFunction || graph.Builder().Nodes().empty())
    return std::nullopt;
  const GraphProto snapshot = AnalysisGraph(graph);
  const auto proposal = Groups(graph, snapshot, options, true);
  if (status != nullptr)
    *status = proposal.status;
  std::vector<std::string> tags;
  tags.reserve(proposal.groups.size());
  for (std::size_t index = 0; index < proposal.groups.size(); ++index) {
    const auto &group = proposal.groups[index];
    tags.push_back("group=" + std::to_string(index) + ";transfer_bytes=" +
                   (group.transfer_bytes ? std::to_string(*group.transfer_bytes) : "unknown"));
  }
  return MakeOperatorGroupTagUpdate(proposal, graph.Builder().Nodes(),
                                    kPartitionGroupNodeTagMetadataKey, tags);
}

utils::RepeatedProtoField<NodeProto>
MakePartitionGroupTagReplacements(GraphGraph &graph, const std::vector<const NodeProto *> &nodes,
                                  const OperatorGroupOptions &options) {
  if (nodes.empty() || nodes[0] == nullptr || graph.Builder().Nodes().empty())
    throw core::builder::BuilderError("PartitionGroup tagging expects a nonempty match.");
  graph.Position(*nodes[0]);
  auto update = ProposePartitionGroupTags(graph, options);
  if (!update || update->MatchedNodes(graph.Builder().Nodes()) != nodes)
    throw core::builder::BuilderError("PartitionGroup tagging received an inconsistent match.");
  return std::move(update->nodes);
}

} // namespace ONNX_LIGHT_NAMESPACE::core::graph
