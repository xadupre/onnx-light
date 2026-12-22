// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/compute/execute_action.h"
#include "onnx_light_helpers.h"
#include "onnx_proto/onnx.h"
#include "onnx_proto/onnx_helper.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

/**
 * @file execution_plan.h
 * @brief Precomputed per-graph release schedule (:cpp:class:`ExecutionPlan`)
 *        used by the node dispatcher to free intermediate values as soon
 *        as they are no longer referenced.
 */

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

// Forward declaration so ExecutionPlan::ReleaseAfter can reference
// RuntimeContext by reference without a full definition at this point.
class RuntimeContext;

/// Selects a permutation of the supplied nodes' original indices. The view and
/// its nodes are read-only; the view is valid only for the duration of the call.
/// The runtime validates dependencies and builds the actions for the returned
/// order. The planner is not involved in kernel dispatch or execution.
using ExecutionPlanner = std::function<std::vector<size_t>(std::span<const NodeProto *const>)>;

/**
 * Precomputed per-graph release schedule used by :cpp:class:`RuntimeSession`
 * when :cpp:func:`RuntimeContext::release_intermediates` is enabled.
 *
 * An :cpp:class:`ExecutionPlan` captures, for a given node sequence:
 *
 *  * ``keep`` — the *structural* set of names that must never be
 *    released by the per-node release loop. For a :cpp:class:`GraphProto`
 *    this is the union of declared inputs, initializers, and declared
 *    outputs; for a :cpp:class:`FunctionProto` it is the union of
 *    declared inputs and outputs.
 *  * ``actions`` — the ordered list of :cpp:class:`ExecuteAction` steps
 *    (lock / unlock, allocate / delete buffer, create / delete shape,
 *    allocate / delete temporary buffer, execute node) derived from the
 *    in-place / lifetime / peak-memory metadata written to each node by
 *    :cpp:class:`compute::ComputeContext` and
 *    :cpp:func:`compute::WritePeakMemoryToMetadata`.
 *  * ``value_names`` — the deterministic invocation-wide directory seed,
 *    including names recursively referenced by nested graph attributes. A
 *    model plan also includes every model-local function.
 *  * ``arena_capacity`` — a conservative fixed physical-buffer slot count
 *    derived from those unique names, model-local function call-site
 *    expansions, and planned temporary storage.
 *
 * :cpp:func:`BuildActions` uses the in-place reuse, release and last-use
 * annotations written by :cpp:class:`ComputeContext`, deriving releases
 * for intermediates without explicit release metadata from graph topology.
 * When a node range carries lock-lifetime metadata, it validates that every
 * consumed intermediate is released, every input / initializer is unlocked,
 * and every released shape was created.
 *
 * The analysis depends only on the graph topology / metadata and not on
 * any runtime value, so a single plan can be reused across every
 * invocation of the same model. :cpp:func:`RuntimeContext::GetExecutionPlan`
 * builds and caches one plan per graph / function for that reason.
 */
class ExecutionPlan {
public:
  /// Builds an empty plan.
  ExecutionPlan() = default;

  /// Builds the plan for ``graph``. ``keep`` is seeded with the graph's
  /// declared inputs, initializers and declared outputs. Rejects persistent
  /// inputs that have no value-uses in the graph.
  explicit ExecutionPlan(const GraphProto &graph, const ExecutionPlanner &planner = {},
                         const DimRanges &outer_ranges = {});

  /// Builds the root graph plan for ``model`` and extends its stable value
  /// directory with every model-local function. Arena sizing counts each
  /// reachable function call as if its body were inlined with fresh SSA names,
  /// without constructing an inlined model.
  explicit ExecutionPlan(const ModelProto &model, const ExecutionPlanner &planner = {});

  /// Builds the plan for ``func``. ``keep`` is seeded with the
  /// function's declared inputs and outputs.
  explicit ExecutionPlan(const FunctionProto &func, const ExecutionPlanner &planner = {});

  /// Builds the plan for a free-standing node range. ``keep`` is the
  /// user-supplied set of names that must never be released (typically
  /// the names already populated in the runtime context at run start
  /// plus any graph / function outputs).
  ExecutionPlan(const utils::RepeatedProtoField<NodeProto> &nodes,
                std::unordered_set<std::string> keep);

  virtual ~ExecutionPlan() = default;

  /// Structural set of names that must never be released. See the
  /// class-level documentation for the exact contents.
  const std::unordered_set<std::string> &keep() const noexcept { return keep_; }

  /// Names that share a buffer with another name through a view node
  /// (:cpp:func:`compute::IsInPlaceViewNode`). Each is released only after the
  /// last use of itself and of every view derived from it (never when it is
  /// kept). A view's buffer is never reused in place; the root of a group may be
  /// reused in place only by the last node reading the group, when that node
  /// reads no other member of the group. A view node whose output is kept is not
  /// included: that output needs its own buffer.
  const std::unordered_set<std::string> &aliased() const noexcept { return aliased_; }

  /// Subset of :cpp:func:`aliased` produced by a view node: these names never own
  /// their buffer, unlike the value owning the buffer of their group.
  const std::unordered_set<std::string> &alias_views() const noexcept { return alias_views_; }

  /// Number of nodes covered by this plan.
  size_t num_nodes() const noexcept { return nodes_.size(); }

  /// Non-owning pointers to the nodes covered by this plan, in execution
  /// order. Entry ``i`` corresponds to the node an
  /// :cpp:enumerator:`ExecuteActionKind::kExecuteNode` action with
  /// :cpp:func:`ExecuteAction::node_index` ``i`` runs, so
  /// :cpp:class:`RuntimeSession` can recover the node list from the plan
  /// alone. The pointers reference the caller-owned graph / function and are
  /// valid only while it (and this plan) outlive the session.
  const std::vector<const NodeProto *> &nodes() const noexcept { return nodes_; }

  /// Returns the original graph or function index for an execution-order index.
  size_t original_node_index(size_t index) const noexcept { return original_node_indices_[index]; }

  /// Releases from ``rt`` every intermediate whose last use falls at
  /// ``node``. ``node`` must be one of the :cpp:class:`NodeProto` instances
  /// the plan was built from (lookup is by address); if it is not, this is a
  /// no-op. The names to release are the ones carried by the
  /// :cpp:enumerator:`ExecuteActionKind::kRemoveBuffer` /
  /// :cpp:enumerator:`ExecuteActionKind::kRemoveShape` actions
  /// :cpp:func:`BuildActions` scheduled for ``node`` (their
  /// :cpp:func:`ExecuteAction::node_index`), so the release schedule lives
  /// entirely in :cpp:func:`actions`. Each removal is performed on both the
  /// tensor map and the sequence map: :cpp:func:`RuntimeContext::Remove` is a
  /// no-op if the name is absent and emits a
  /// :cpp:enumerator:`RuntimeEventAction::kRemove` event when event logging is
  /// on; sequence removals do not emit events (sequence values live outside the
  /// tensor event stream).
  ///
  /// This scans :cpp:func:`actions` for the node's delete actions, so it is
  /// linear in the plan size per call; the runtime does not use it on the hot
  /// path (:cpp:class:`RuntimeSession` replays the whole action list once
  /// instead).
  /// It is kept as a per-node convenience for callers that drive execution
  /// themselves.
  void ReleaseAfter(const NodeProto &node, RuntimeContext &rt) const;

  /// Ordered list of :cpp:class:`ExecuteAction` steps the runtime performs
  /// while executing the underlying node sequence. Built once at
  /// construction by :cpp:func:`BuildActions`.
  const std::vector<ExecuteAction> &actions() const noexcept { return actions_; }

  /// Returns every non-empty value name referenced by this plan and by graph
  /// attributes nested below it, in deterministic first-seen order. The list
  /// is the directory seed used by :cpp:class:`RuntimeContext`: each name is
  /// assigned one stable ``uint32_t`` slot for the whole invocation.
  const std::vector<std::string> &value_names() const noexcept { return value_names_; }

  /// Returns the number of stable runtime value slots required by this plan.
  uint32_t value_slot_count() const noexcept { return static_cast<uint32_t>(value_names_.size()); }

  /// Effective graph or function declarations, separate from inferred shape expressions.
  const DimRanges &dim_ranges() const noexcept { return dim_ranges_; }
  const auto &ranged_values() const noexcept { return ranged_values_; }
  const auto &ranged_inputs() const noexcept { return ranged_inputs_; }

  /// Returns a conservative fixed arena capacity for this plan. Every named
  /// value reserves one result slot and one overlapping workspace/structured
  /// payload slot. Model plans count repeated and nested local-function call
  /// sites separately, matching an alpha-renamed inlining for arena sizing
  /// while retaining the shared runtime value directory. The widest node
  /// reserves two additional slots per operand for kernel-internal workspaces
  /// and recurrent state, and planned temporary storage reserves one more slot.
  /// Physical buffers remain recyclable independently of stable value slots.
  size_t arena_capacity() const noexcept {
    const size_t value_slot_bound = std::max(value_names_.size(), expanded_value_slot_count_);
    return value_slot_bound * 2 + kernel_workspace_slot_count_ * 2 + temporary_slot_count_;
  }

protected:
  /// Populates :cpp:func:`actions` from the seeded members (``inputs_``,
  /// ``initializers_``, ``outputs_``, ``nodes_``) and the in-place / lifetime
  /// annotations carried by each node's ``metadata_props`` (written by
  /// :cpp:class:`compute::ComputeContext`):
  /// :cpp:var:`compute::kInPlaceReuseMetadataKey`,
  /// :cpp:var:`compute::kReleaseAfterMetadataKey`,
  /// :cpp:var:`compute::kNotUsedAfterMetadataKey` and
  /// :cpp:var:`compute::kReleaseAfterShapeTagMetadataKey`. Inputs and
  /// initializers are locked on first use and unlocked on their last use
  /// (:cpp:var:`compute::kNotUsedAfterMetadataKey`); each output is either
  /// allocated as a result (or reused in place per the in-place annotation) or
  /// created as a shape when value-tagged ``"shape"``, and freed on its last
  /// use. :cpp:var:`compute::kReleaseAfterMetadataKey` drives explicitly
  /// annotated releases; releases for other intermediates are derived from
  /// graph topology (after their last use, excluding :cpp:func:`keep` names).
  /// When a node carries a peak-memory estimate
  /// (:cpp:var:`compute::kNodePeakMemoryMetadataKey`, written by
  /// :cpp:func:`compute::WritePeakMemoryToMetadata`), a temporary buffer of
  /// that size is allocated right before the node runs and deleted right after.
  ///
  /// When the node range carries explicit lock-lifetime metadata
  /// (:cpp:var:`compute::kNotUsedAfterMetadataKey`), that metadata is
  /// used to unlock inputs and initializers. An annotation preceding a later
  /// topological use is considered stale and the unlock is deferred until the
  /// actual last use. Schedule completeness is enforced: an exception is thrown
  /// when an intermediate result is never released, when an input / initializer
  /// reaching its last use is never unlocked, or when a released shape was never
  /// created. When the node range carries no lifetime metadata (e.g. a model
  /// executed without first running the in-place reuse pass, or annotated only
  /// for memory profiling), the plan is built best-effort and no completeness
  /// check is performed.
  ///
  /// Construction uses the base implementation. To select a different node
  /// order at construction, supply an :cpp:type:`ExecutionPlanner`.
  virtual void BuildActions();

private:
  void SetNodes(const utils::RepeatedProtoField<NodeProto> &nodes,
                const ExecutionPlanner &planner = {});
  void ApplyNodeOrder(const ExecutionPlanner &planner);
  void BuildValueDirectory(const utils::RepeatedProtoField<NodeProto> &nodes);
  void AddRangedValues(const utils::RepeatedProtoField<ValueInfoProto> &values);
  void SetRangedInputs(const std::vector<std::string> &external_inputs);

  DimRanges dim_ranges_;
  std::unordered_multimap<std::string, TypeProto> ranged_values_;
  std::unordered_set<std::string> ranged_inputs_;
  std::unordered_set<std::string> keep_;
  /// Names sharing a buffer through a view node, see :cpp:func:`aliased`.
  std::unordered_set<std::string> aliased_;
  /// Names produced by a view node, see :cpp:func:`alias_views`.
  std::unordered_set<std::string> alias_views_;
  std::unordered_map<const NodeProto *, size_t> node_index_;
  /// Declared inputs (in order) used to schedule lock / unlock actions.
  std::vector<std::string> inputs_;
  /// Declared initializers (in order) used to schedule lock / unlock actions.
  std::vector<std::string> initializers_;
  /// Declared outputs used to distinguish kept results from intermediates.
  std::vector<std::string> outputs_;
  /// Nodes (in order) whose outputs drive allocation / shape actions.
  std::vector<const NodeProto *> nodes_;
  std::vector<size_t> original_node_indices_;
  std::vector<ExecuteAction> actions_;
  std::vector<std::string> value_names_;
  /// Value-slot multiplicity after conceptual alpha-renamed function inlining.
  size_t expanded_value_slot_count_ = 0;
  size_t kernel_workspace_slot_count_ = 0;
  size_t temporary_slot_count_ = 0;
};

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
