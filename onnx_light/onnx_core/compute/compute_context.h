// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include "onnx_core/compute/constant_info.h"
#include "onnx_core/compute/execution_plan.h"
#include "onnx_core/compute/inplace_reuse_types.h"
#include "onnx_core/compute/peak_memory.h"
#include "onnx_core/compute/result_lifetime.h"
#include "onnx_core/expressions/dim_sum.h"
#include "onnx_core/expressions/expressions.h"
#include "onnx_core/shapes/shapes_context.h"
#include "onnx_proto/onnx.h"

/**
 * @file compute_context.h
 * @brief Graph-level annotation context that combines value-tag inference,
 *        in-place reuse analysis, and per-node memory profiling.
 *
 * :cpp:class:`ComputeContext` stores the results of all three analyses and
 * exposes them in a single object, mirroring the way
 * :cpp:class:`core::shapes::ShapesContext` stores inferred descriptors.
 */

namespace ONNX_LIGHT_NAMESPACE::core::compute {

using ::onnx_light::core::shapes::PeakMemoryEstimate;
using ::onnx_light::core::shapes::ShapesContext;

// The symbolic value descriptors live in ``core::symbolic``; bring them
// into ``core::compute`` so this file can keep referring to them
// unqualified.
using ::onnx_light::core::symbolic::Device;
using ::onnx_light::core::symbolic::SymDim;
using ::onnx_light::core::symbolic::SymShape;
using ::onnx_light::core::symbolic::SymTensor;
using ::onnx_light::core::symbolic::TensorType;

/// Materializes builder-owned graph references in a temporary node for memory analysis.
using NodeMaterializerFn = std::function<void(NodeProto &)>;

/**
 * Kind of decision recorded in the optional :cpp:class:`ComputeContext`
 * decision log.
 *
 *  * ``kInPlace`` — one output was matched to one input for in-place reuse.
 *  * ``kRelease`` — one value reached its last use at a node and can be
 *                   released after that node.
 *  * ``kReleaseShapeTag`` — one released value was also classified as
 *                           ``"shape"`` by value tagging.
 */
enum class ComputeEventAction : int32_t {
  kInPlace = 0,
  kRelease = 1,
  kReleaseShapeTag = 2,
};

/// Returns the short lowercase label for ``action``.
inline constexpr const char *ComputeEventActionName(ComputeEventAction action) {
  switch (action) {
  case ComputeEventAction::kInPlace:
    return "inplace";
  case ComputeEventAction::kRelease:
    return "release";
  case ComputeEventAction::kReleaseShapeTag:
    return "release_shape_tag";
  }
  throw std::invalid_argument("ComputeEventActionName: unexpected action value " +
                              std::to_string(static_cast<int32_t>(action)));
}

/**
 * One entry of the optional :cpp:class:`ComputeContext` decision log.
 */
struct ComputeEvent {
  /// Decision kind.
  ComputeEventAction action = ComputeEventAction::kInPlace;
  /// Node index in ``graph.node()`` where the decision was made.
  int64_t node_index = -1;
  /// Value name for ``kRelease`` / ``kReleaseShapeTag`` decisions.
  std::string name;
  /// Output index for ``kInPlace`` decisions; ``-1`` otherwise.
  int64_t output_index = -1;
  /// Input index for ``kInPlace`` decisions; ``-1`` otherwise.
  int64_t input_index = -1;
  /// Match kind for ``kInPlace`` decisions.
  InPlaceReuseKind kind = InPlaceReuseKind::kEqual;
};

using ComputeEventLog = std::vector<ComputeEvent>;

/**
 * Represents a per-node memory snapshot computed by
 * :cpp:class:`ComputeContext`.
 *
 * The snapshot represents the memory footprint visible while one node runs:
 *
 *   - ``already_allocated_bytes`` is the sum of the buffers already alive before
 *     the node starts (declared inputs, initializers and still-live
 *     intermediates), after shape inference and lifetime analysis;
 *   - ``output_allocation_bytes`` is the additional memory that must be
 *     allocated for the node's outputs because no eligible in-place reuse
 *     opportunity covers them;
 *   - ``total_bytes`` is their sum.
 *
 * Four additional scalar entries expose execution boundaries, including the
 * final node:
 *
 *   - ``before_bytes`` counts live buffers before execution, excluding temporary
 *     function-body allocations;
 *   - ``during_bytes`` is ``total_bytes`` plus the node's peak scratch estimate;
 *   - ``after_bytes`` counts retained buffers after releases and scratch
 *     deallocation, using the same allocation ownership as the profiler;
 *   - ``released_bytes`` is ``during_bytes - after_bytes``, including scratch,
 *     temporary function-body allocations and unused outputs. An in-place
 *     ownership transfer does not release the retained buffer.
 *
 * Scratch is zero until :cpp:func:`ComputeContext::ComputePeakMemory` is called
 * (or the incremental peak estimate is updated). Recomputing it updates the
 * boundary entries without accumulating scratch.
 *
 * The profile is stored as a ``std::map`` with eleven well-known keys:
 *
 *   - ``"total_bytes"``
 *   - ``"already_allocated_bytes"``
 *   - ``"output_allocation_bytes"``
 *   - ``"before_bytes"``
 *   - ``"during_bytes"``
 *   - ``"after_bytes"``
 *   - ``"released_bytes"``
 *   - ``"inputs"``
 *   - ``"initializers"``
 *   - ``"intermediates"``
 *   - ``"outputs"``
 *
 * The first seven keys map to scalar :cpp:type:`core::expressions::DimType`
 * values. The other four keys map to ``std::map<ShapeTag, DimType>`` buckets
 * split by value tag (``"shape"``, ``"axes"``, ``"weight"``, or the empty string
 * for untagged values). ``"already_allocated_bytes"`` is the sum of the
 * ``"inputs"``, ``"initializers"`` and ``"intermediates"`` maps;
 * ``"output_allocation_bytes"`` is the sum of ``"outputs"``; and
 * ``"total_bytes"`` is the sum of those two scalar entries. Every amount is
 * represented as a :cpp:type:`core::expressions::DimType`, so symbolic
 * shapes retain their expression form instead of being dropped. The ``"outputs"``
 * map only counts the extra allocations performed at this node; outputs that
 * reuse an existing input buffer in place contribute no additional bytes there.
 */
using ShapeTag = std::string;
using TaggedMemory = std::map<ShapeTag, expressions::DimType>;
using NodeMemoryProfileValue = std::variant<expressions::DimType, TaggedMemory>;
using NodeMemoryProfile = std::map<std::string, NodeMemoryProfileValue>;

constexpr const char *kNodeMemoryTotalBytesKey = "total_bytes";
constexpr const char *kNodeMemoryAlreadyAllocatedBytesKey = "already_allocated_bytes";
constexpr const char *kNodeMemoryOutputAllocationBytesKey = "output_allocation_bytes";
constexpr const char *kNodeMemoryBeforeBytesKey = "before_bytes";
constexpr const char *kNodeMemoryDuringBytesKey = "during_bytes";
constexpr const char *kNodeMemoryAfterBytesKey = "after_bytes";
constexpr const char *kNodeMemoryReleasedBytesKey = "released_bytes";
constexpr const char *kNodeMemoryInputsKey = "inputs";
constexpr const char *kNodeMemoryInitializersKey = "initializers";
constexpr const char *kNodeMemoryIntermediatesKey = "intermediates";
constexpr const char *kNodeMemoryOutputsKey = "outputs";

/**
 * Holds the in-place reuse opportunities computed for a graph, mirroring the
 * way :cpp:class:`core::shapes::ShapesContext` holds the inferred
 * descriptors.
 *
 * The reuse guess is purely structural: it reports the opportunities implied
 * by shape inference and value lifetimes, not whether a particular kernel
 * actually performs the reuse. Populate the context with
 * :cpp:func:`ComputeInPlaceReuseGraph` (consuming a :cpp:class:`ShapesContext`
 * already filled by :cpp:func:`ShapesContext::ComputeShapeGraph` or
 * :cpp:func:`ShapesContext::ComputeShapeModel`), then read the result through
 * :cpp:func:`Reuse` / :cpp:func:`NodeReuse` or persist it into the graph with
 * :cpp:func:`WriteToMetadata`.
 */
class ComputeContext {
public:
  /// Callback signature for custom value-tag behavior.
  /// Receives ``(ctx, node, node_index)`` where ``ctx`` can be mutated through
  /// :cpp:func:`TrySetValueTag` / :cpp:func:`SetNodeTag`.
  using CustomValueTagFn =
      std::function<void(ComputeContext &, const NodeProto &, std::size_t node_index)>;
  using CustomValueTagMap = std::unordered_map<std::string, CustomValueTagFn>;

  /// Selects whether incremental mutations also maintain optional memory profiles.
  enum class MemoryProfiling { kIncremental, kExplicit };

  explicit ComputeContext(MemoryProfiling profiling = MemoryProfiling::kIncremental)
      : memory_profiling_(profiling) {}

  /// Discards optional memory profiles without changing shapes, tags or lifetimes.
  /// Empty profile vectors explicitly indicate that no current profile is available.
  void ClearMemoryProfiles() noexcept;

  /// Preserves existing value tags during a rewrite while allowing new tags to converge.
  class ValueTagPreservationGuard {
  public:
    explicit ValueTagPreservationGuard(ComputeContext &context);
    ~ValueTagPreservationGuard();
    ValueTagPreservationGuard(const ValueTagPreservationGuard &) = delete;
    ValueTagPreservationGuard &operator=(const ValueTagPreservationGuard &) = delete;

  private:
    ComputeContext &context_;
  };

  /// Returns whether a rewrite protects the existing tag of ``name``.
  bool IsValueTagPreserved(const std::string &name) const {
    return new_rewrite_tags_.has_value() && value_tags_.count(name) != 0 &&
           new_rewrite_tags_->count(name) == 0;
  }

  /**
   * Infers semantic ``shape`` / ``axes`` / ``weight`` tags for the values and
   * nodes in ``graph`` and stores the result in ``*this`` (replacing any
   * previously computed tags).
   *
   * @return A pair ``(value_tags, node_tags)`` where ``value_tags`` maps value
   *         names to their inferred tag and ``node_tags`` follows the order of
   *         ``graph.node()``.
   */
  std::pair<std::unordered_map<std::string, std::string>, std::vector<std::string>>
  ComputeValueAndNodeTags(const GraphProto &graph);

  /**
   * Same as :cpp:func:`ComputeValueAndNodeTags(const GraphProto&)` but for a
   * function body.
   */
  std::pair<std::unordered_map<std::string, std::string>, std::vector<std::string>>
  ComputeValueAndNodeTags(const FunctionProto &function);

  /**
   * Same as :cpp:func:`ComputeValueAndNodeTags(const GraphProto&)` but for an
   * arbitrary node list.
   */
  std::pair<std::unordered_map<std::string, std::string>, std::vector<std::string>>
  ComputeValueAndNodeTags(const utils::RepeatedProtoField<NodeProto> &nodes);

  /// Seeds an initial value tag for a graph input, initializer, value_info or
  /// output so it participates in the incremental tag inference driven by
  /// :cpp:func:`AppendNodeTags`. Mirrors the seeding performed whole-graph by
  /// :cpp:func:`CollectGraphSeedTags`.
  void SeedValueTag(const std::string &name, const std::string &tag);

  /// Seeds a declaration added after nodes and propagates changed tags through
  /// the nodes that produce or consume its value.
  void SeedValueTag(const std::string &name, const std::string &tag,
                    const utils::RepeatedProtoField<NodeProto> &nodes);

  /// Incrementally updates the value/node tags after the node at ``node_index``
  /// (the last node of ``nodes``) has been appended. Only that node and the
  /// nodes whose values it changes are (re)processed through a monotone
  /// worklist — no whole-graph loop — so appending ``N`` nodes stays linear in
  /// the graph size instead of quadratic. The built-in inference rules converge
  /// to the same least fixed point as :cpp:func:`ComputeValueAndNodeTags`.
  void AppendNodeTags(const utils::RepeatedProtoField<NodeProto> &nodes, std::size_t node_index);

  /// Refreshes tags of changed values and their producers and consumers.
  void RefreshValueTags(const utils::RepeatedProtoField<NodeProto> &nodes,
                        const std::unordered_set<std::string> &changed_values);

  /// Read-only access to the last value-tag map computed through
  /// :cpp:func:`ComputeValueAndNodeTags`.
  const std::unordered_map<std::string, std::string> &ValueTags() const noexcept {
    return value_tags_;
  }

  /// Read-only access to the last per-node tag list computed through
  /// :cpp:func:`ComputeValueAndNodeTags`.
  const std::vector<std::string> &NodeTags() const noexcept { return node_tags_; }

  /// Stores exact incremental tags without copying shapes or graph definitions.
  struct TagState {
    std::unordered_map<std::string, std::string> values;
    std::vector<std::string> nodes;
    std::vector<char> custom_overrides;

    bool operator==(const TagState &) const = default;
  };

  /// Captures the current value and node tags for in-memory restoration.
  TagState CaptureTagState() const { return {value_tags_, node_tags_, node_tag_custom_override_}; }

  /// Restores captured tags and refreshes affected release and memory metadata.
  /// The offset accounts for initializer Constants materialized in exported functions.
  void RestoreTagState(const TagState &state, const utils::RepeatedProtoField<NodeProto> &nodes,
                       std::size_t node_offset = 0, const NodeMaterializerFn &materialize = {});

  /// Tag inferred for the node at ``node_index``.
  ///
  /// @throws std::out_of_range when ``node_index`` is out of bounds.
  const std::string &NodeTag(std::size_t node_index) const { return node_tags_.at(node_index); }

  // ── Constant analysis (incremental) ───────────────────────────────────
  //
  // A value is *constant* when its content is known before inference (graph
  // initializers, ``Constant`` outputs, or outputs of a deterministic node
  // whose inputs are all constant). These helpers maintain that information
  // incrementally so :cpp:class:`core::builder::GraphBuilder` can track it node
  // by node, mirroring :cpp:func:`SeedValueTag` / :cpp:func:`AppendNodeTags`.
  // The whole-graph metadata writer lives in ``constant_info.h``
  // (:cpp:func:`WriteConstantInfoToMetadata`).

  /// Seeds ``name`` as a constant value (e.g. an initializer) so it
  /// participates in the incremental constant analysis driven by
  /// :cpp:func:`AppendNodeConstant`.
  void SeedConstant(const std::string &name);

  /// Incrementally updates the constant analysis after the node at
  /// ``node_index`` has been appended: records whether the node is constant and,
  /// when it is, marks its outputs as constant values. Appends exactly one entry
  /// to the per-node constant flag list.
  void AppendNodeConstant(const NodeProto &node, std::size_t node_index);

  /// Whether ``name`` is currently known to be a constant value.
  bool IsConstantValue(const std::string &name) const noexcept {
    return constant_values_.count(name) != 0;
  }

  /// Recomputes constant values and per-node classifications for ``graph``.
  void ComputeConstants(const GraphProto &graph);

  /// Read-only access to the incremental per-node constant classifications. One
  /// entry per appended node, in graph order.
  const std::vector<ConstantInfo> &NodeConstant() const noexcept { return node_constant_; }

  /// Whether the node at ``node_index`` produces constant outputs.
  ///
  /// @throws std::out_of_range when ``node_index`` is out of bounds.
  bool NodeConstant(std::size_t node_index) const {
    return node_constant_.at(node_index) == ConstantInfo::kConstant;
  }

  /// Sets or updates a value tag and returns ``true`` when the internal map changed.
  /// Returns ``false`` when ``name`` is empty, when ``tag`` is invalid/empty,
  /// when setting it would not change the map, or when a rewrite protects its existing tag.
  bool TrySetValueTag(const std::string &name, const std::string &tag);

  /// Sets or updates a per-node tag and returns ``true`` when the internal list changed.
  /// Returns ``false`` when ``tag`` is invalid/empty or does not change the
  /// current value.
  /// @throws std::out_of_range when ``node_index`` is out of bounds.
  bool SetNodeTag(std::size_t node_index, const std::string &tag);

  /// Internal flag helpers used by value-tag inference around custom callbacks.
  void ClearCustomValueTagChangedFlag() noexcept { custom_value_tags_changed_ = false; }
  bool ConsumeCustomValueTagChangedFlag() noexcept {
    const bool changed = custom_value_tags_changed_;
    custom_value_tags_changed_ = false;
    return changed;
  }

  /// Registers or replaces a custom value-tag callback for ``(domain, op_type)``.
  /// ``domain == ""`` is normalized to ``ai.onnx``.
  void SetCustomValueTagFunction(const std::string &domain, const std::string &op_type,
                                 CustomValueTagFn fn) {
    EXT_ENFORCE_INVALID(
        !op_type.empty(),
        "SetCustomValueTagFunction: op_type cannot be empty when registering a custom callback.");
    EXT_ENFORCE_INVALID(static_cast<bool>(fn),
                        "SetCustomValueTagFunction: callback function cannot be null.");
    custom_value_tags_[MakeCustomValueTagKey(domain, op_type)] = std::move(fn);
  }

  /// Returns a pointer to the custom value-tag callback registered for
  /// ``(domain, op_type)``, or ``nullptr`` if none is registered.
  const CustomValueTagFn *GetCustomValueTagFunction(const std::string &domain,
                                                    const std::string &op_type) const {
    auto it = custom_value_tags_.find(MakeCustomValueTagKey(domain, op_type));
    return it == custom_value_tags_.end() ? nullptr : &it->second;
  }

  /// Removes the custom value-tag callback registered for ``(domain, op_type)``.
  bool RemoveCustomValueTagFunction(const std::string &domain, const std::string &op_type) {
    return custom_value_tags_.erase(MakeCustomValueTagKey(domain, op_type)) > 0;
  }

  /// Removes every custom value-tag callback.
  void ClearCustomValueTagFunctions() { custom_value_tags_.clear(); }

  /// Read-only access to all registered custom value-tag callbacks.
  const CustomValueTagMap &CustomValueTagFunctions() const noexcept { return custom_value_tags_; }

  /**
   * Guesses, for every node of ``graph``, which outputs may reuse which input
   * buffers in place, using the shapes and element types already inferred
   * into ``ctx``, and stores the result in ``*this`` (replacing any
   * previously computed result).
   *
   * @param graph  Graph whose nodes are analysed, in topological order.
   * @param ctx    Shapes context already populated with the inferred
   *               descriptors for ``graph`` (graph inputs, initializers,
   *               intermediates and outputs).
   * @param allow_input_overwrite  When ``false`` (the default), declared
   *               graph inputs are never offered as reusable buffers, so a
   *               caller's input is never overwritten in place. When ``true``,
   *               a declared graph input may be reused like an intermediate
   *               (subject to the same lifetime and shape checks), allowing
   *               kernels to overwrite it.
   * @param value_tags  Optional map from value name to tag string (``"shape"``,
   *               ``"axes"``, ``"weight"``). When non-empty, values in the
   *               release list that carry the ``"shape"`` tag are also stored
   *               separately and exposed through
   *               :cpp:func:`ReleaseAfterShapeTagged` /
   *               :cpp:func:`NodeReleaseAfterShapeTagged`, and written to
   *               :cpp:var:`kReleaseAfterShapeTagMetadataKey` by
   *               :cpp:func:`WriteToMetadata`.
   */
  void
  ComputeInPlaceReuseGraph(const GraphProto &graph, const ShapesContext &ctx,
                           bool allow_input_overwrite = false,
                           const std::unordered_map<std::string, std::string> &value_tags = {});

  /// Analyses a function's reuse, releases and memory without constructing a graph.
  void
  ComputeInPlaceReuseGraph(const FunctionProto &function, const ShapesContext &ctx,
                           bool allow_input_overwrite = false,
                           const std::unordered_map<std::string, std::string> &value_tags = {});

  /// Seeds the incremental in-place-reuse lifetime state for a declared graph
  /// input (``is_graph_input``) or initializer (``is_initializer``). Graph
  /// inputs are always protected from reuse; ``allow_input_overwrite=true`` is
  /// rejected because incremental builders do not permit input shadowing.
  void SeedReuseInput(const std::string &name, bool is_graph_input, bool is_initializer,
                      bool allow_input_overwrite);

  /// Seeds the incremental in-place-reuse lifetime state for a declared graph
  /// output: the value is kept alive and removed from the release / not-used
  /// lists of any earlier node that had treated it as releasable.
  void SeedReuseOutput(const std::string &name, const utils::RepeatedProtoField<NodeProto> &nodes,
                       const ShapesContext &ctx);

  /// Incrementally updates the in-place reuse and release-after annotations
  /// after the node at ``node_index`` has been appended, using the
  /// shapes already inferred into ``ctx``. ``references`` includes direct
  /// inputs and lexical captures of nested graphs. Only this node and the
  /// previous last-users of those values are touched — no whole-graph loop — via
  /// :cpp:func:`ComputeSingleNodeReuse`. Appends exactly one entry to each
  /// lifetime vector so they stay aligned with :cpp:func:`Size`.
  void AppendNodeReuse(const utils::RepeatedProtoField<NodeProto> &nodes, std::size_t node_index,
                       const ShapesContext &ctx, const std::vector<std::string> &references);

  /// Refreshes one existing node after its nested references or inferred
  /// shapes changed, updating only lifetimes and profiles affected by it.
  void RefreshNode(const utils::RepeatedProtoField<NodeProto> &nodes, std::size_t node_index,
                   const ShapesContext &ctx, const std::vector<std::string> &references,
                   Device device, const NodeMaterializerFn &materialize = {});

  /// Refreshes changed node references and descriptors as one batch. Preserves
  /// unchanged lifetimes, invalidates byte sizes for ``changed_values``, and
  /// recomputes affected reuse after shape propagation. Memory profiles are
  /// refreshed incrementally or discarded according to the profiling policy.
  void RefreshNodes(const utils::RepeatedProtoField<NodeProto> &nodes,
                    const std::map<std::size_t, std::vector<std::string>> &references,
                    const ShapesContext &ctx, const std::unordered_set<std::string> &changed_values,
                    Device device, const NodeMaterializerFn &materialize = {});

  /// Reindexes retained annotations after node replacement. An index equal to
  /// the old node count denotes a new node. Refreshes only affected lifetimes,
  /// tags and constants, preserving existing value tags for retained names;
  /// descriptors are maintained by the caller.
  void UpdateNodes(const utils::RepeatedProtoField<NodeProto> &nodes,
                   const std::vector<std::size_t> &old_indices,
                   const std::vector<std::vector<std::string>> &references,
                   const std::unordered_set<std::string> &changed_values, Device device,
                   const NodeMaterializerFn &materialize = {});

  /// Forgets an initializer or node value removed by a graph mutation.
  void RemoveValue(const std::string &name);

  /// Refreshes memory profiles from the earliest node affected by incremental
  /// tag, lifetime, reuse, input, initializer, or output changes.
  /// Explicit-profiling contexts compute the complete profile when this is called.
  void RefreshIncrementalMemory(const utils::RepeatedProtoField<NodeProto> &nodes,
                                const ShapesContext &ctx, Device device = Device::kUndefined,
                                const NodeMaterializerFn &materialize = {});

  /// Appends the peak-memory estimate for a newly appended node, using the
  /// shapes already inferred into the owned :cpp:class:`ShapesContext`.
  void AppendNodePeakMemory(const NodeProto &node, std::size_t node_index,
                            Device device = Device::kUndefined,
                            const NodeMaterializerFn &materialize = {});

  /// Number of nodes for which reuse has been computed (one entry per node of
  /// the analysed graph, in ``graph.node()`` order). Zero before
  /// :cpp:func:`ComputeInPlaceReuseGraph` has been called.
  std::size_t Size() const noexcept { return reuse_.size(); }

  /// Returns cached explicit and lexical inputs for a builder-owned node.
  const std::vector<std::string> &NodeReferences(std::size_t node_index) const {
    return incr_node_references_.at(node_index);
  }

  /// Returns the view outputs sharing the buffer of their input (see
  /// :cpp:type:`AliasParentMap`), maintained with the lifetime analysis.
  const AliasParentMap &AliasParents() const noexcept { return incr_alias_parent_; }

  /// Returns the values the incremental analysis never releases nor overwrites
  /// in place (graph inputs, initializers and outputs).
  const std::unordered_set<std::string> &KeptValues() const noexcept { return incr_keep_; }

  /// Returns the index of the last node reading ``name`` directly, through a
  /// capture or through one of its views, or ``-1`` when unknown.
  int LastUse(const std::string &name) const noexcept {
    const auto found = incr_last_use_.find(name);
    return found == incr_last_use_.end() ? -1 : found->second;
  }

  /// Returns the indices of builder-owned nodes taking this value as an explicit input.
  std::span<const int> ExplicitConsumers(const std::string &name) const {
    const auto found = tag_consumers_.find(name);
    return found == tag_consumers_.end() ? std::span<const int>{} : found->second;
  }

  /// ``true`` when no reuse has been computed yet.
  bool Empty() const noexcept { return reuse_.empty(); }

  /// Read-only access to the per-node reuse opportunities. Entry ``i`` lists
  /// the opportunities discovered for ``graph.node()[i]``; nodes without any
  /// opportunity carry an empty list.
  const std::vector<std::vector<InPlaceReuse>> &Reuse() const noexcept { return reuse_; }

  /// Reuse opportunities discovered for the node at ``node_index``.
  ///
  /// @throws std::out_of_range when ``node_index`` is out of bounds.
  const std::vector<InPlaceReuse> &NodeReuse(std::size_t node_index) const {
    return reuse_.at(node_index);
  }

  /// Read-only access to the per-node shape-tagged releasable values. When
  /// :cpp:func:`ComputeInPlaceReuseGraph` was called with a non-empty
  /// ``value_tags`` map, this vector has one entry per node (same order as
  /// ``graph.node()``), and entry ``i`` lists the names from the
  /// ``release_after`` list that carry the ``"shape"`` value tag. When
  /// ``ComputeInPlaceReuseGraph`` was called without ``value_tags`` (or with
  /// an empty map), this vector is itself empty.
  const std::vector<std::vector<std::string>> &ReleaseAfterShapeTagged() const noexcept {
    return release_after_shape_tagged_;
  }

  /// Shape-tagged releasable values for the node at ``node_index``.
  ///
  /// @throws std::out_of_range when ``node_index`` is out of bounds, or when
  ///         :cpp:func:`ComputeInPlaceReuseGraph` was called without value tags
  ///         (in which case the vector is empty and every access is out of
  ///         bounds).
  const std::vector<std::string> &NodeReleaseAfterShapeTagged(std::size_t node_index) const {
    return release_after_shape_tagged_.at(node_index);
  }

  /// Read-only access to the per-node memory snapshots. Entry ``i`` describes
  /// the memory footprint observed while running ``graph.node()[i]``.
  /// Explicit-profiling contexts leave this empty after mutations until analysis is requested.
  const std::vector<NodeMemoryProfile> &Memory() const noexcept { return memory_; }

  /// Memory snapshot for the node at ``node_index``.
  ///
  /// @throws std::out_of_range when ``node_index`` is out of bounds.
  const NodeMemoryProfile &NodeMemory(std::size_t node_index) const {
    return memory_.at(node_index);
  }

  // ── Shape inference ──────────────────────────────────────────────────
  //
  // ComputeContext owns the ShapesContext driving every downstream
  // analysis (in-place reuse, peak memory) so the inferred descriptors stay
  // alive alongside the reuse / release results.
  // Every ComputeShapes overload clears previous inferred state while retaining
  // custom shape-inference callbacks registered on Shapes(), including inside
  // subgraphs and model-local functions.

  /// Runs shape inference on ``graph`` and stores the resulting descriptors in
  /// the :cpp:class:`ShapesContext` owned by ``*this``.
  ///
  /// @param graph  Graph whose nodes are analysed, in topological order.
  /// @return A reference to the owned :cpp:class:`ShapesContext`, now populated.
  const ShapesContext &ComputeShapes(const GraphProto &graph);

  /// Runs shape inference on ``model.graph()`` (also recording opset versions
  /// and local functions from ``model``) and stores the resulting descriptors
  /// in the :cpp:class:`ShapesContext` owned by ``*this``.
  ///
  /// @param model  Model whose main graph is analysed.
  /// @param prefill_with_value_info_output  Forwarded to
  ///        :cpp:func:`ShapesContext::ComputeShapeModel`.
  /// @return A reference to the owned :cpp:class:`ShapesContext`, now populated.
  const ShapesContext &ComputeShapes(const ModelProto &model,
                                     bool prefill_with_value_info_output = false);

  /// Map from value name to the :cpp:class:`SymTensor` describing its shape and
  /// element type, used to seed shape inference for a :cpp:class:`FunctionProto`
  /// or a bare node list (neither of which carries declared input types).
  using InputShapes = std::unordered_map<std::string, SymTensor>;

  /// Runs shape inference on the body of ``function`` and stores the resulting
  /// descriptors in the :cpp:class:`ShapesContext` owned by ``*this``.
  ///
  /// A :cpp:class:`FunctionProto` only names its inputs, so their shapes and
  /// element types must be supplied through ``input_shapes``. Any input consumed
  /// by a node but absent from ``input_shapes`` (and not produced by an earlier
  /// node) makes shape inference throw ``std::invalid_argument``.
  ///
  /// @param function  Function whose nodes are analysed, in topological order.
  /// @param input_shapes  Shapes/types for the function inputs, seeded into the
  ///        owned :cpp:class:`ShapesContext` before inference.
  /// @return A reference to the owned :cpp:class:`ShapesContext`, now populated.
  const ShapesContext &ComputeShapes(const FunctionProto &function,
                                     const InputShapes &input_shapes = {});

  /// Runs shape inference on the node list ``nodes`` and stores the resulting
  /// descriptors in the :cpp:class:`ShapesContext` owned by ``*this``.
  ///
  /// A bare node list has no declared inputs, so the shapes and element types of
  /// every value not produced by the list itself must be supplied through
  /// ``input_shapes``. Any input consumed by a node but absent from
  /// ``input_shapes`` (and not produced by an earlier node) makes shape inference
  /// throw ``std::invalid_argument``.
  ///
  /// @param nodes  Nodes analysed in topological order.
  /// @param input_shapes  Shapes/types for the values consumed by ``nodes`` but
  ///        not produced by them, seeded into the owned
  ///        :cpp:class:`ShapesContext` before inference.
  /// @return A reference to the owned :cpp:class:`ShapesContext`, now populated.
  const ShapesContext &ComputeShapes(const utils::RepeatedProtoField<NodeProto> &nodes,
                                     const InputShapes &input_shapes = {});

  /// Read-only access to the :cpp:class:`ShapesContext` owned by ``*this``.
  /// Empty until :cpp:func:`ComputeShapes` (or :cpp:func:`Compute`) has run.
  const ShapesContext &Shapes() const noexcept { return shapes_; }

  /// Mutable access to the owned :cpp:class:`ShapesContext`, allowing callers to
  /// seed it (opset versions, custom inference functions, ...) before
  /// :cpp:func:`ComputeShapes`.
  ShapesContext &Shapes() noexcept { return shapes_; }

  // ── Peak memory ──────────────────────────────────────────────────────

  /// Computes the estimated peak scratch memory for every node of ``graph``
  /// using the shapes already inferred into the owned :cpp:class:`ShapesContext`
  /// (via :cpp:func:`ComputeShapes`), storing one entry per node in
  /// ``graph.node()`` order. Unknown bounds remain symbolic, never zero.
  ///
  /// @param graph   Graph whose nodes are analysed, in topological order.
  /// @param device  Logical device passed to the peak-memory dispatch function.
  /// @return A reference to the stored per-node peak-memory vector.
  const std::vector<PeakMemoryEstimate> &ComputePeakMemory(const GraphProto &graph,
                                                           Device device = Device::kUndefined);

  /// Computes per-node peak scratch memory directly for a function.
  const std::vector<PeakMemoryEstimate> &ComputePeakMemory(const FunctionProto &function,
                                                           Device device = Device::kUndefined);

  /// Read-only access to the per-node peak-memory estimates computed by
  /// :cpp:func:`ComputePeakMemory`. Empty before it has been called.
  const std::vector<PeakMemoryEstimate> &PeakMemory() const noexcept { return peak_memory_; }

  /// Peak-memory estimate for the node at ``node_index``.
  ///
  /// @throws std::out_of_range when ``node_index`` is out of bounds.
  const PeakMemoryEstimate &NodePeakMemory(std::size_t node_index) const {
    return peak_memory_.at(node_index);
  }

  // ── High-level orchestration ─────────────────────────────────────────

  /// Runs every analysis on ``graph`` in order and stores all results in
  /// ``*this``: shape inference (:cpp:func:`ComputeShapes`), value / node
  /// tagging (:cpp:func:`ComputeValueAndNodeTags`), in-place reuse together
  /// with the release-after and shape-tag classification
  /// (:cpp:func:`ComputeInPlaceReuseGraph`) and per-node peak memory
  /// (:cpp:func:`ComputePeakMemory`).
  ///
  /// Requires fixed-width dense tensor allocations and resolved shapes.
  /// Expressions in declared input dimensions remain symbolic; new unresolved
  /// output dimensions, strings, sparse and extended initializers are rejected.
  /// Local-function bodies are validated recursively. Graph-valued attributes
  /// are rejected because their internal allocations are not accounted for.
  /// Unlike this complete-analysis entry point, the lower-level reuse analysis
  /// permits partially inferred graphs for incremental graph construction.
  /// Concrete allocation products, live sums and tensor-plus-scratch totals
  /// must fit ``int64_t``; valid zero-byte allocations are preserved.
  ///
  /// @throws std::invalid_argument on unsupported or unresolved allocations
  ///         or integer overflow.
  ///
  /// @param graph  Graph whose nodes are analysed, in topological order.
  /// @param device  Logical device passed to the peak-memory dispatch function.
  /// @param allow_input_overwrite  Forwarded to
  ///        :cpp:func:`ComputeInPlaceReuseGraph`.
  void Compute(const GraphProto &graph, Device device = Device::kUndefined,
               bool allow_input_overwrite = false);

  /// Same as :cpp:func:`Compute(const GraphProto&, ...)` but seeds shape
  /// inference from ``model`` (opset versions and local functions) before
  /// analysing ``model.graph()``.
  void Compute(const ModelProto &model, Device device = Device::kUndefined,
               bool allow_input_overwrite = false, bool prefill_with_value_info_output = false);

  /// Pushes every computed result into ``graph``: the inferred shapes are
  /// written into ``graph`` (value_info / outputs, via
  /// :cpp:func:`ShapesContext::ApplyInferredShapesToGraph`), the in-place /
  /// release / shape-tag information into node ``metadata_props`` (via
  /// :cpp:func:`WriteToMetadata`) and the per-node peak-memory estimates under
  /// :cpp:var:`kNodePeakMemoryMaxMetadataKey` and the optional average key.
  /// Concrete positive maxima also refresh the legacy allocation hint.
  ///
  /// @param graph  Graph whose value_info and node metadata are mutated in
  ///        place; must be the same graph passed to :cpp:func:`Compute` /
  ///        :cpp:func:`ComputeInPlaceReuseGraph`.
  void WriteToGraph(GraphProto &graph) const;

  /// Writes inferred value_info and computed node metadata directly into a function.
  void WriteToFunction(FunctionProto &function) const;

  /// Same as :cpp:func:`WriteToGraph(GraphProto&)` applied to ``model.graph()``.
  void WriteToModel(ModelProto &model) const;

  /// Creates the :cpp:class:`runtime::ExecutionPlan` derived from every result
  /// stored in ``*this``. It first pushes the information into ``graph`` (see
  /// :cpp:func:`WriteToGraph`) and then builds the plan from the annotated
  /// graph, so the schedule is driven entirely by the analyses held by this
  /// context.
  runtime::ExecutionPlan BuildExecutionPlan(GraphProto &graph) const;

  /// Same as :cpp:func:`BuildExecutionPlan(GraphProto&, ...)` applied to
  /// ``model.graph()``.
  runtime::ExecutionPlan BuildExecutionPlan(ModelProto &model) const;

  // ── Optional decision logging ────────────────────────────────────────
  //
  // Mirrors the opt-in event logs of RuntimeContext and ShapesContext.
  // When disabled (the default), no ComputeEvent object is constructed.
  void set_events_enabled(bool enabled) noexcept { events_enabled_ = enabled; }
  bool events_enabled() const noexcept { return events_enabled_; }

  /// Append-only log of decisions made by :cpp:func:`ComputeInPlaceReuseGraph`.
  const ComputeEventLog &Events() const noexcept { return events_; }
  ComputeEventLog &Events() noexcept { return events_; }

  /// Empties the decision log without touching computed results.
  void ClearEvents() noexcept { events_.clear(); }

  /**
   * Records the computed opportunities into each node's ``metadata_props`` of
   * ``graph`` under :cpp:var:`kInPlaceReuseMetadataKey`,
   * :cpp:var:`kReleaseAfterMetadataKey`,
   * :cpp:var:`kNotUsedAfterMetadataKey`, and (when
   * :cpp:func:`ComputeInPlaceReuseGraph` was called with value tags)
   * :cpp:var:`kReleaseAfterShapeTagMetadataKey`.
   *
   * For every node that has at least one in-place opportunity, a single
   * metadata entry is added (or updated in place if the key already exists)
   * whose value lists the opportunities as
   * ``output_index:input_index:kind`` triplets separated by ``;`` (``kind``
   * being ``equal`` or ``greater``).
   *
   * For every node that has releasable last-use inputs, one metadata entry is
   * added (or updated in place) under :cpp:var:`kReleaseAfterMetadataKey`; the
   * value is a ``;``-separated list of releasable names.
   *
   * For every node that has declared graph inputs / initializers reaching
   * their last use, one metadata entry is added (or updated in place) under
   * :cpp:var:`kNotUsedAfterMetadataKey`; the value is a ``;``-separated list
   * of those names.
   *
   * When shape-tag information was provided to
   * :cpp:func:`ComputeInPlaceReuseGraph`, a further metadata entry is added
   * under :cpp:var:`kReleaseAfterShapeTagMetadataKey` for every node that has
   * at least one shape-tagged releasable value; the value is a
   * ``;``-separated list of those names.
   *
   * When names contain ``;`` or ``%``, all three name lists on that node
   * percent-encode those characters and
   * :cpp:var:`kLifetimeNamesEncodingMetadataKey` is set to ``"percent"``.
   * Unmarked metadata retains the legacy literal name representation.
   *
   * Nodes without in-place opportunities, without releasable names, and
   * without last-use input/initializer names are left untouched.
   *
   * ``graph`` must be the same graph passed to
   * :cpp:func:`ComputeInPlaceReuseGraph`, so that node indices line up with
   * the stored result.
   *
   * @param graph  Graph whose nodes are mutated in place.
   * @throws std::invalid_argument when ``graph`` has a different number of
   *         nodes than the result stored in ``*this``.
   */
  void WriteToMetadata(GraphProto &graph) const;

  /// Empties the stored result.
  void Clear() noexcept;

  /// Clears computed annotations and incremental bookkeeping while preserving
  /// shapes, registered custom tag callbacks, event configuration, and events.
  void ResetMetadata() noexcept;

private:
  MemoryProfiling memory_profiling_;
  void PropagateNodeTags(const utils::RepeatedProtoField<NodeProto> &nodes,
                         const std::vector<int> &seeds,
                         const std::vector<std::string> &initial_changes = {});
  void RefreshNodeReuse(const utils::RepeatedProtoField<NodeProto> &nodes, std::size_t index,
                        const ShapesContext &ctx);
  // Recomputes the alias parent of each output of ``node``; returns the outputs that changed.
  std::vector<std::string> UpdateAliasParents(const NodeProto &node);
  // Returns the indices of the nodes reading a member of the subtree of any of ``roots``.
  // Returns ``roots`` and every view whose alias chain reaches one of them.
  std::unordered_set<std::string>
  AliasSubtreeMembers(const std::unordered_set<std::string> &roots) const;
  std::set<std::size_t> NodesReadingAliasSubtrees(const std::unordered_set<std::string> &roots,
                                                  std::size_t node_count) const;
  // Re-extends the lifetime references of ``indices`` with the current alias parents and
  // moves the affected lifetimes, releases and reuse decisions. Memory profiles must have
  // been prepared for a refresh starting at or before the first affected node.
  void RefreshAliasLifetimes(const utils::RepeatedProtoField<NodeProto> &nodes,
                             const ShapesContext &ctx, const std::set<std::size_t> &indices);
  void MarkMemoryRefresh(std::size_t node_index);
  void PrepareMemoryRefresh(const utils::RepeatedProtoField<NodeProto> &nodes,
                            std::size_t end_exclusive);

  template <typename GraphOrFunction>
  void ComputeInPlaceReuseGraphImpl(const GraphOrFunction &graph, const ShapesContext &ctx,
                                    bool allow_input_overwrite,
                                    const std::unordered_map<std::string, std::string> &value_tags,
                                    bool validate_allocations = false);

  template <typename GraphOrFunction> void WriteToMetadataImpl(GraphOrFunction &graph) const;

  const std::vector<PeakMemoryEstimate> &
  ComputePeakMemoryNodes(const utils::RepeatedProtoField<NodeProto> &nodes, Device device);

  void WritePeakMemoryToNodes(utils::RepeatedProtoField<NodeProto> &nodes) const;

  static std::string NormalizeDomain(const std::string &domain) {
    return domain.empty() ? std::string(::onnx_light::core::shapes::kOnnxDomain) : domain;
  }

  static std::string MakeCustomValueTagKey(const std::string &domain, const std::string &op_type) {
    return NormalizeDomain(domain) + ":" + op_type;
  }

  std::unordered_map<std::string, std::string> value_tags_;
  std::optional<std::unordered_set<std::string>> new_rewrite_tags_;
  std::vector<std::string> node_tags_;
  // Incremental constant analysis state (see SeedConstant / AppendNodeConstant).
  std::unordered_set<std::string> constant_values_;
  std::vector<ConstantInfo> node_constant_;
  bool custom_value_tags_changed_ = false;
  CustomValueTagMap custom_value_tags_;
  std::vector<std::vector<InPlaceReuse>> reuse_;
  std::vector<std::vector<std::string>> release_after_;
  std::vector<std::vector<std::string>> not_used_after_;
  std::vector<std::vector<std::string>> release_after_shape_tagged_;
  std::vector<NodeMemoryProfile> memory_;
  // Old profiles may be retained after shape inference is restarted for another scope.
  bool memory_matches_shapes_ = false;
  ShapesContext shapes_;
  std::vector<PeakMemoryEstimate> peak_memory_;
  ComputeEventLog events_;
  bool events_enabled_ = false;

  // ── Incremental (per-node) annotation state ──────────────────────────
  // Maintained by AppendNodeTags / AppendNodeReuse so each appended node only
  // touches itself and its immediate dependents (no whole-graph rescan).

  // Value/node tag worklist state.
  std::vector<char> node_tag_custom_override_;
  std::unordered_map<std::string, int> tag_producer_node_;
  std::unordered_map<std::string, std::vector<int>> tag_consumers_;

  // In-place reuse lifetime state.
  std::unordered_map<std::string, int> incr_producer_;
  std::unordered_map<std::string, int> incr_last_use_;
  std::unordered_set<std::string> incr_keep_;
  std::unordered_set<std::string> incr_graph_inputs_;
  std::unordered_set<std::string> incr_graph_initializers_;
  std::unordered_set<std::string> incr_graph_outputs_;
  std::vector<std::vector<std::string>> incr_node_references_;
  // incr_node_references_ extended with alias ancestors; lifetimes are derived from it.
  std::vector<std::vector<std::string>> incr_lifetime_references_;
  AliasParentMap incr_alias_parent_;
  std::unordered_map<std::string, std::optional<expressions::DimType>> incr_byte_size_expr_cache_;
  std::unordered_map<std::string, expressions::DimType> incr_allocation_bytes_;
  std::unordered_set<std::string> incr_memory_alive_;
  std::unordered_set<std::string> incr_memory_alive_before_refresh_;
  std::size_t incr_memory_refresh_from_ = static_cast<std::size_t>(-1);
  bool incr_memory_refresh_prepared_ = false;
};

} // namespace ONNX_LIGHT_NAMESPACE::core::compute
