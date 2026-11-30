// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_proto/onnx.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::core::builder {
class GraphBuilder;
class GraphGraph;
class PatternApplication;
} // namespace ONNX_LIGHT_NAMESPACE::core::builder

namespace ONNX_LIGHT_NAMESPACE::core::graph {

/// Describes a function body through source indices and ordered interfaces.
struct OperatorGroup {
  std::vector<std::size_t> node_indices;
  /// Source-boundary inputs, before optional constant/Shape internalization.
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  /// Transfer estimate when reported by the proposing algorithm.
  std::optional<uint64_t> transfer_bytes;
};

/// Describes why a grouping algorithm accepted or declined a graph.
enum class OperatorGroupStatus {
  kFound,
  kNoMatch,
  kInsideFunction,
  kIncompatibleOpset,
  kResourceLimit,
};

/// Selects a proposed group or an untouched source node in replacement order.
struct OperatorGroupStep {
  bool is_group;
  std::size_t index;
};

/**
 * Describes a non-mutating, scheduled operator-group proposal.
 *
 * Both partitioning and repeated-layer detection return this class. Group node
 * indices are sorted in source order; schedule indices refer either to groups
 * or source nodes. The schedule covers the inclusive [first, last] interval.
 * The proposing algorithm guarantees dependency-safe contraction. Source
 * indices and interfaces are valid only while the source graph is unchanged.
 */
struct OperatorGroupProposal {
  OperatorGroupStatus status = OperatorGroupStatus::kNoMatch;
  std::vector<OperatorGroup> groups;
  /// Optional per-group source producers retained outside groups but included in tagging.
  std::vector<std::vector<std::size_t>> related_node_indices;
  /// Optional repeated-layer family and occurrence indices, parallel to groups.
  std::vector<std::size_t> group_family_indices;
  std::vector<std::size_t> group_occurrence_indices;
  std::vector<OperatorGroupStep> schedule;
  std::size_t first = 0;
  std::size_t last = 0;
  /// Reports incomplete repeated-layer capture analysis, even when safe groups were found.
  bool capture_analysis_limited = false;

  /// Checks bounds, disjoint groups and complete, nonduplicated schedule coverage.
  void Validate(std::size_t node_count) const;

  /// Returns borrowed nodes covering the validated replacement interval.
  std::vector<const NodeProto *>
  MatchedNodes(const utils::RepeatedProtoField<NodeProto> &nodes) const;
};

/// Builds the source-order schedule for disjoint intervals, retaining Constants.
OperatorGroupProposal MakeIntervalGroupProposal(std::vector<OperatorGroup> groups,
                                                std::size_t node_count);

/// Detects operator types containing "Attention" in any domain and exact standard MatMul.
/// Excludes existing Layer calls and otherwise traverses local functions with bounded work.
/// Shares a cumulative work budget across calls; zero starts a fresh search.
bool IsOperatorGroupAnchor(const NodeProto &node, const builder::GraphBuilder &builder,
                           std::size_t &work);

/// Returns prefix_<mainop>_<index>, advancing the caller's naming counter.
/// Uses the first anchor in source order, or the first operator without anchors.
/// Avoids function, graph-value and registered-operator collisions in ai.rt.
/// Requires ai.rt opset 1 in source; the caller installs the returned name.
/// Throws builder::BuilderError for an empty prefix/body or exhausted indices.
std::string MakeOperatorGroupFunctionName(builder::GraphBuilder &source,
                                          const utils::RepeatedProtoField<NodeProto> &nodes,
                                          const std::string &prefix, std::size_t &suffix);

/// Describes a Constant or Shape producer replacing a formal input.
struct OperatorGroupInput {
  std::size_t input_index;
  std::optional<std::size_t> source_input;
  NodeProto node;
};

/// Finds common small constants and Shape producers of corresponding boundary inputs.
/// Requires matching Shape attributes and source-input positions across all instances.
/// Loads deferred payloads only after the small-constant size guard; never
/// specializes overridable graph inputs or loads ownerless external references.
std::vector<OperatorGroupInput>
FindCommonOperatorGroupInputs(const builder::GraphGraph &graph,
                              std::span<const OperatorGroup> instances);

/// Internalizes selected producers in dependency order and returns the remaining arguments.
std::vector<std::string>
InlineOperatorGroupInputs(GraphProto &body, const OperatorGroup &group,
                          const std::vector<OperatorGroupInput> &producers);

/// Describes a contiguous metadata-only rewrite of source nodes.
struct OperatorGroupTagUpdate {
  /// Source position of the first copied node.
  std::size_t first = 0;
  /// Source nodes from ``first`` with only their tag metadata changed.
  utils::RepeatedProtoField<NodeProto> nodes;

  /// Returns borrowed source nodes replaced by this update.
  std::vector<const NodeProto *>
  MatchedNodes(const utils::RepeatedProtoField<NodeProto> &source) const;
};

/// Rewrites ``key`` so it lists exactly the proposal memberships of each node.
/// Covers group nodes, related producers and every node still carrying ``key``,
/// so stale memberships are cleared, including when the proposal has no groups.
/// Updates an existing entry in place to preserve the order of other metadata.
/// Returns std::nullopt when no node metadata changes.
std::optional<OperatorGroupTagUpdate>
MakeOperatorGroupTagUpdate(const OperatorGroupProposal &proposal,
                           const utils::RepeatedProtoField<NodeProto> &nodes,
                           const std::string &key, const std::vector<std::string> &group_tags);

/// Reports candidate-side work performed by a function index.
struct OperatorGroupFunctionStats {
  std::size_t candidate_normalizations = 0;
  std::size_t exact_comparisons = 0;
};

/// Caches and indexes normalized definitions for one append-only extraction operation.
/// Binds the source and prefix explicitly; existing definitions and source opsets must
/// remain unchanged while the cache is used. Tensor payloads remain shared.
class OperatorGroupFunctions {
public:
  OperatorGroupFunctions(builder::GraphBuilder &source, std::string prefix);

  /// Returns an equivalent function name, using exact comparisons within hash buckets.
  /// Returns an empty string when no safely comparable definition matches.
  std::string Find(const GraphProto &body);

  /// Creates or reuses a function and advances suffix only for newly created names.
  std::string Add(GraphProto body, std::size_t &suffix);

  /// Returns cumulative candidate normalization and exact comparison counts.
  const OperatorGroupFunctionStats &Stats() const noexcept { return stats_; }

private:
  builder::GraphBuilder &source_;
  std::string prefix_;
  std::size_t indexed_functions_ = 0;
  OperatorGroupFunctionStats stats_;
  std::unordered_map<std::size_t, std::vector<std::pair<std::string, GraphProto>>> definitions_;
};

/// Consumes a closed body to create or reuse a model-local ai.rt function with shared naming.
std::string AddOperatorGroupFunction(builder::GraphBuilder &source, GraphProto body,
                                     const std::string &prefix, std::size_t &suffix);

/// Validates a freshly rederived proposal before creating any local functions.
/// Copies untouched nodes with shared tensor storage and delegates each body to
/// make_group. The caller must install the result at proposal.first.
utils::RepeatedProtoField<NodeProto>
MakeOperatorGroupReplacements(builder::GraphGraph &graph, const OperatorGroupProposal &proposal,
                              const std::function<NodeProto(std::size_t)> &make_group);

} // namespace ONNX_LIGHT_NAMESPACE::core::graph
