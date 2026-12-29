// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx_core/expressions/dimension_types.h"
#include "onnx_core/symbolic/sym_map.h"
#include "onnx_core/symbolic/sym_sequence.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_proto/onnx.h"
#include "onnx_proto/onnx_helper.h"
#include "onnx_proto/simple_string.h"

/**
 * @file shapes_context.h
 * @brief Name → :cpp:class:`SymTensor` map shared by all
 *        ``onnx_shapes`` shape-inference functions.
 *
 * ``ShapesContext`` is the in/out parameter consumed and produced by
 * the per-operator ``ComputeShape*`` functions (for example
 * :cpp:func:`ComputeShapeAbs`). It holds the
 * :cpp:class:`SymTensor` descriptors of every named value (graph
 * input, initializer or intermediate result) currently known to a
 * shape-inference pass. ``ComputeShape*`` functions read the entries
 * corresponding to a node's inputs and insert new entries for the
 * node's outputs.
 */

namespace ONNX_LIGHT_NAMESPACE {
struct EncodedValueLayout;
}

namespace ONNX_LIGHT_NAMESPACE::core::shapes {

/// Returns whether a type contains a structured branch or a view, including nested containers.
bool HasStructuredType(const TypeProto &type);

/**
 * Returns the type of a view: its number of rows (from ``num_rows`` or, when unknown, from the
 * first block with inline dense or encoded data), the schema of its blocks without data and its
 * column order.
 */
TypeProto ViewTypeFromView(const ViewProto &view);

/// Compares declared types without their outer denotation annotations.
bool SameDeclaredType(const TypeProto &left, const TypeProto &right,
                      std::string *difference = nullptr);

/**
 * Checks whether an inferred view type satisfies a declared one. A declaration without a known
 * ``num_rows`` accepts any number of rows and a declaration without blocks accepts any columns.
 * Otherwise the logical columns must match in order, by name and type, whatever their grouping
 * into blocks; a ``column_order`` equal to the block order is the same as no order. A declared
 * block tensor shape ``[columns, rows]`` only constrains these counts.
 */
bool CompatibleViewType(const ViewTypeProto &declared, const ViewTypeProto &inferred,
                        std::string *difference = nullptr);

/**
 * Checks that a runtime view matches a declared view type, see CompatibleViewType(), and binds
 * the symbols of its number of rows and of its declared block shapes in ``dimensions``. ``where``
 * prefixes the error messages.
 *
 * @throws std::invalid_argument Thrown when the view does not match the declaration.
 */
void ValidateViewAgainstType(const ViewProto &view, const ViewTypeProto &declared,
                             std::unordered_map<std::string, int64_t> &dimensions,
                             const char *where);

/**
 * Checks whether an inferred chart type satisfies a declared one. An empty declared ``type``
 * accepts any kind of chart and a declaration without a view accepts any view, otherwise the
 * views must be compatible, see CompatibleViewType().
 */
bool CompatibleChartType(const ChartTypeProto &declared, const ChartTypeProto &inferred,
                         std::string *difference = nullptr);

/**
 * Checks whether an inferred type satisfies a declared one: CompatibleViewType() for views,
 * CompatibleChartType() for charts and SameDeclaredType() otherwise.
 */
bool CompatibleDeclaredType(const TypeProto &declared, const TypeProto &inferred,
                            std::string *difference = nullptr);

/**
 * Checks that a runtime chart matches a declared chart type, see CompatibleChartType(), and
 * validates its view with ValidateViewAgainstType() when the declaration has one.
 *
 * @throws std::invalid_argument Thrown when the chart does not match the declaration.
 */
void ValidateChartAgainstType(const ChartProto &chart, const ChartTypeProto &declared,
                              std::unordered_map<std::string, int64_t> &dimensions,
                              const char *where);

/// Checks whether an encoded default is compatible with a public input declaration.
bool CompatibleEncodedDefault(const TypeProto &declared, const TypeProto &actual);

// The symbolic value descriptors (SymDim, SymShape, SymTensor, SymSequence,
// TensorType, ...) live in ``onnx_core::symbolic`` so both ``onnx_op`` and
// ``onnx_shapes`` can share them. Bring them into ``onnx_shapes::shapes`` so
// the whole shape-inference stack can keep referring to them unqualified.
using symbolic::DataTypeToTensorType;
using symbolic::Device;
using symbolic::GPUIndex;
using symbolic::IsGPU;
using symbolic::IsIntegerTensorType;
using symbolic::kMaxGPUIndex;
using symbolic::kMaxOptimRank;
using symbolic::kOptimValueAsShapeMaxElements;
using symbolic::kValueInfoDeviceMetadataKey;
using symbolic::kValueInfoMaxMetadataKey;
using symbolic::kValueInfoMinMetadataKey;
using symbolic::ShapeFromTensorProtoDims;
using symbolic::SymCmpResult;
using symbolic::SymDim;
using symbolic::SymMap;
using symbolic::SymSequence;
using symbolic::SymShape;
using symbolic::SymTensor;
using symbolic::TensorType;
using symbolic::TensorTypeToDataType;

/// Sentinel value returned by :cpp:func:`ShapesContext::OpsetVersion`
/// when no opset version has been recorded for the requested domain.
inline constexpr int kUnknownOpsetVersion = -1;

/// Canonical domain string used for the standard ONNX operator set
/// (``ai.onnx``). An empty domain on a ``NodeProto`` is treated as
/// equivalent to this value.
inline constexpr const char *kOnnxDomain = "ai.onnx";

/// Canonical domain string for the traditional ML operator set
/// (``ai.onnx.ml``), shared by :cpp:class:`ShapesContext` domain
/// validation and the ``onnx_shapes::shapes::traditionalml`` shape
/// functions, which alias this constant instead of redefining it.
inline constexpr const char *kOnnxMlDomain = "ai.onnx.ml";

/// Canonical domain string for the preview operator set
/// (``ai.onnx.preview``). See :cpp:var:`kOnnxMlDomain` for rationale.
inline constexpr const char *kOnnxPreviewDomain = "ai.onnx.preview";

/// Canonical domain string for the training-preview operator set
/// (``ai.onnx.preview.training``). See :cpp:var:`kOnnxMlDomain` for
/// rationale.
inline constexpr const char *kOnnxPreviewTrainingDomain = "ai.onnx.preview.training";

/// Canonical domain string for the runtime-only operator set
/// (``ai.rt``). See :cpp:var:`kOnnxMlDomain` for rationale.
inline constexpr const char *kAiRtDomain = "ai.rt";

/**
 * Kind of shape-inference event recorded in the
 * :cpp:class:`ShapesContext` event log. Mirrors the runtime
 * :cpp:enum:`onnx_kernels::RuntimeEventAction` design.
 *
 *  * ``kAdd``         — a new tensor descriptor was inserted via
 *                       :cpp:func:`ShapesContext::Set` on a previously
 *                       absent name.
 *  * ``kReplace``     — an existing tensor descriptor was overwritten
 *                       via :cpp:func:`ShapesContext::Set`.
 *  * ``kComputeNode`` — shape inference was dispatched for a single
 *                       :cpp:class:`NodeProto`. The event records the
 *                       node's ``op_domain`` / ``op_type`` and the list
 *                       of ``inputs`` it consumed. It does not mutate the
 *                       tensor map by itself.
 *  * ``kConstraint``  — a new symbolic-dimension equality constraint
 *                       (``a == b``) was recorded via
 *                       :cpp:func:`ShapesContext::AddConstraint`. The two
 *                       operands are stored in ``inputs``.
 *  * ``kConstraintMax`` — a new symbolic-dimension upper-bound constraint
 *                       (``lhs <= rhs``) was recorded via
 *                       :cpp:func:`ShapesContext::AddLessEqualConstraint`.
 *                       The two operands are stored in ``inputs``.
 */
enum class ShapeEventAction : int32_t {
  kAdd = 0,
  kReplace = 1,
  kComputeNode = 2,
  kConstraint = 3,
  kConstraintMax = 4
};

/**
 * Returns a short lowercase label for ``action`` (``"add"``,
 * ``"replace"``, ``"compute_node"``). Useful for human-readable
 * rendering of the event log.
 */
inline constexpr const char *ShapeEventActionName(ShapeEventAction action) noexcept {
  switch (action) {
  case ShapeEventAction::kAdd:
    return "add";
  case ShapeEventAction::kReplace:
    return "replace";
  case ShapeEventAction::kComputeNode:
    return "compute_node";
  case ShapeEventAction::kConstraint:
    return "constraint";
  case ShapeEventAction::kConstraintMax:
    return "constraint_max";
  }
  return "unknown";
}

/**
 * Single entry of the :cpp:class:`ShapesContext` event log.
 *
 * Each insertion or replacement of a tensor descriptor performed
 * through :cpp:func:`ShapesContext::Set` produces one ``ShapeEvent``
 * capturing the action, the name of the value and a snapshot of the
 * descriptor's element type and shape. Because shape inference works on
 * descriptors rather than data, no element values are captured; the
 * ``shape`` is recorded as a list of per-dimension strings so symbolic
 * dimensions (``"N"``, ``"2*N"``) are preserved alongside concrete
 * integer dimensions.
 *
 * :cpp:enumerator:`ShapeEventAction::kComputeNode` events instead
 * summarise the dispatch of a single ``NodeProto``: they carry the
 * node's ``op_domain`` / ``op_type`` and the list of ``inputs``
 * consumed; ``data_type`` is set to ``DataType::UNDEFINED`` and
 * ``shape`` is left empty.
 *
 * :cpp:enumerator:`ShapeEventAction::kConstraint` /
 * :cpp:enumerator:`ShapeEventAction::kConstraintMax` events record a
 * newly inserted symbolic-dimension constraint; the two operands are
 * stored in ``inputs`` (``{a, b}`` for an equality ``a == b``,
 * ``{lhs, rhs}`` for an upper bound ``lhs <= rhs``).
 */
struct ShapeEvent {
  /// Kind of event recorded by this entry.
  ShapeEventAction action = ShapeEventAction::kAdd;
  /// Name of the value targeted by the event.
  std::string name;
  /// Element data type of the descriptor at the moment of the event,
  /// encoded as a ``TensorProto::DataType`` integer value. Set to
  /// ``DataType::UNDEFINED`` for ``kComputeNode`` / ``kConstraint`` /
  /// ``kConstraintMax`` events.
  int32_t data_type = 0;
  /// Descriptor shape at the moment of the event, with each dimension
  /// rendered as a string (a decimal integer for concrete dims, the
  /// symbolic expression otherwise). Empty for ``kComputeNode`` /
  /// ``kConstraint`` / ``kConstraintMax`` events.
  std::vector<std::string> shape;
  /// For ``kComputeNode`` events: ONNX op domain of the dispatched
  /// node, normalised so the default domain is reported as
  /// ``"ai.onnx"``. Empty for other events.
  std::string op_domain;
  /// For ``kComputeNode`` events: ONNX ``op_type`` of the dispatched
  /// node. Empty for other events.
  std::string op_type;
  /// For ``kComputeNode`` events: ordered list of input names consumed
  /// by the node, matching ``NodeProto::input``. For ``kConstraint`` /
  /// ``kConstraintMax`` events: the two constraint operands (``{a, b}``
  /// or ``{lhs, rhs}``). Empty for ``kAdd`` / ``kReplace`` events.
  std::vector<std::string> inputs;
  /// Index of the node this event is associated with. For graph inputs it is
  /// ``-1`` and for initializers it is ``-2``. For intermediate / output
  /// descriptors and for ``kComputeNode`` / ``kConstraint`` /
  /// ``kConstraintMax`` events it is the position (``>= 0``) of the producing
  /// / dispatched node in its graph node list. ``-1`` when no producing node
  /// is known.
  int64_t node_index = -1;
  /// Index of the control-flow node in the **parent** graph whose attribute
  /// subgraph produced this event. ``-1`` for events from the top-level graph.
  /// Combined with :cpp:var:`subgraph_attr_name` this uniquely identifies
  /// which operator and which attribute subgraph an event originated from.
  int64_t subgraph_node_index = -1;
  /// Attribute name of the subgraph within the control-flow node identified
  /// by :cpp:var:`subgraph_node_index`: ``"body"`` for :onnx:`Loop` /
  /// :onnx:`Scan`, ``"then_branch"`` or ``"else_branch"`` for :onnx:`If`.
  /// Empty for top-level-graph events.
  std::string subgraph_attr_name;
};

/**
 * Append-only log of shape-inference events recorded by
 * :cpp:class:`ShapesContext`.
 */
using ShapeEventLog = std::vector<ShapeEvent>;

/**
 * Lightweight container shared by the per-operator ``ComputeShape*``
 * shape-inference functions. ``ShapesContext`` carries two pieces of
 * information:
 *
 *   - a ``name → SymTensor`` map describing every named value
 *     (graph input, initializer or intermediate result) currently
 *     known to the shape-inference pass;
 *   - a ``name → SymSequence`` map describing every named
 *     sequence-typed value (the output of ``SequenceConstruct``,
 *     ``SequenceEmpty``, ``SplitToSequence``, ...);
 *   - a ``domain → opset_version`` map mirroring the ``opset_import``
 *     entries of the surrounding ``ModelProto``, so that
 *     ``ComputeShape*`` functions can pick the correct schema
 *     revision when shape inference depends on the operator's opset
 *     version.
 *
 * The context is a thin wrapper and does not own any tensor data: the
 * :cpp:class:`SymTensor` values stored here are themselves
 * non-owning views.
 */
/**
 * @brief Hash functor for ``std::pair<std::string, std::string>``.
 *
 * Used by the ``std::unordered_set`` members that store symbolic-dimension
 * equality and upper-bound constraints.  The hash combines the individual
 * ``std::hash<std::string>`` values using the boost-style hash_combine
 * formula to avoid the trivial collision risk of a plain XOR.
 */
struct PairStringHash {
  /// Combines two string hashes using bit-mixing with the fractional part of
  /// the golden ratio (``2^32 / φ ≈ 0x9e3779b9``) to spread bits uniformly
  /// and reduce collisions compared to a plain XOR.
  static constexpr std::size_t kHashCombineMul = 0x9e3779b9ULL;

  std::size_t operator()(const std::pair<std::string, std::string> &p) const noexcept {
    std::size_t h = std::hash<std::string>{}(p.first);
    h ^= std::hash<std::string>{}(p.second) + kHashCombineMul + (h << 6) + (h >> 2);
    return h;
  }
};

class ShapesContext {
public:
  using CustomComputeShapeFn = std::function<void(ShapesContext &, const NodeProto &)>;
  using CustomShapeInferenceMap =
      std::unordered_map<std::pair<std::string, std::string>, CustomComputeShapeFn, PairStringHash>;

  ShapesContext() = default;
  ShapesContext(const ShapesContext &) = delete;
  ShapesContext &operator=(const ShapesContext &) = delete;
  ShapesContext(ShapesContext &&) noexcept = default;
  ShapesContext &operator=(ShapesContext &&) noexcept = default;

  /// Enables dimension name tracking before any shapes are stored.
  void EnableDimensionNameTracking();
  /// Merges reservations into the enclosing builder's namespace and shares it.
  void ShareDimensionNames(const ShapesContext &parent);
  /// Copies inferred symbol assignments when adopting descriptors from another scope.
  void CopyInferredDimensionNamesFrom(const ShapesContext &source);
  /// Returns and reserves a fresh symbol in the tracked dimension namespace.
  std::string UniqueDimensionName(const std::string &prefix);
  /// Returns the preferred inferred symbol or reserves a stable, unused alternative.
  std::string InferredDimensionName(const std::string &preferred);
  /// Records symbols from a declared type, even when it has no inferred descriptor.
  void RecordDimensionNames(const TypeProto &type);
  /// Checks whether an identifier is used by a dimension in this scope.
  bool HasDimensionName(const std::string &name) const;

  /// Returns this context's cache used by shape and memory expression simplification.
  expressions::SimplifiedExpressionCache &ExpressionCache() const noexcept {
    return expression_cache_;
  }

  /// Creates an inference context containing configuration and only the parent
  /// values visible as formal or captured inputs of ``graph``.
  ShapesContext MakeChildContext(const GraphProto &graph, const std::string &attribute = {}) const;

  /// Creates an inference context containing configuration but no inferred values
  /// or expression-cache entries. Callback registrations are copied; changes to
  /// either context's registrations do not affect the other context.
  ShapesContext MakeChildContext(const std::string &scope = {}) const;

  /// Copies and validates model-local structured declarations.
  void SetStructTypes(const utils::RepeatedProtoField<StructTypeProto> &types);
  /// Returns the owned model-local declarations.
  const utils::RepeatedProtoField<StructTypeProto> &StructTypes() const;
  /// Resolves a structured reference against the owned model catalogue.
  const StructTypeProto &ResolveStructType(const StructTypeProto &type) const;
  /// Stores a validated value type and its logical tensor descriptor when available.
  void SetType(const std::string &name, const TypeProto &type);
  bool HasType(const std::string &name) const { return types_.count(name) != 0; }
  const TypeProto &GetType(const std::string &name) const { return types_.at(name); }
  const std::unordered_map<std::string, TypeProto> &Types() const { return types_; }
  /// Removes all descriptors for one value without changing the catalogue or inference hooks.
  void Remove(const std::string &name) {
    tensors_.erase(name);
    sequences_.erase(name);
    types_.erase(name);
    encoded_values_.erase(name);
  }
  /// Clears value descriptors while retaining the catalogue, opsets, and inference hooks.
  void ClearValues() noexcept {
    tensors_.clear();
    sequences_.clear();
    types_.clear();
    encoded_values_.clear();
    graph_annotation_symbols_.clear();
  }

  /// Clears inferred graph state while preserving configuration and memoized expressions.
  void ClearInferredState() noexcept {
    ClearValues();
    ClearConstraints();
    subgraph_contexts_.clear();
    events_.clear();
    current_node_index_ = -1;
    current_subgraph_node_index_ = -1;
    current_subgraph_attr_name_.clear();
    if (!dimension_names_) {
      topk_k_dims_.clear();
      next_topk_k_dim_ = 0;
    }
    dim_values_.clear();
  }
  /// Stores an owned encoded value without interpreting its codes as decoded data.
  void SetEncodedValue(const std::string &name, const EncodedValueProto &value);
  bool HasEncodedValue(const std::string &name) const { return encoded_values_.count(name) != 0; }
  const EncodedValueProto &GetEncodedValue(const std::string &name) const {
    return encoded_values_.at(name);
  }
  /// Returns the validated physical layout, borrowing only this context's owned values.
  /// Include `onnx_proto/onnx_verify.h` for the layout definition.
  EncodedValueLayout GetEncodedLayout(const std::string &name) const;
  /// Copies a value, including its structured type and physical encoding.
  void CopyValueFrom(const std::string &name, const ShapesContext &source,
                     const std::string &source_name);
  /// Checks exact structured types and encodings before merging control-flow values.
  void CheckStructuredCompatibility(const std::string &name, const ShapesContext &other,
                                    const std::string &other_name) const;

  // ── Tensor descriptors ──────────────────────────────────────────────

  /// Inserts or replaces the descriptor for ``name``. ``tensor`` is
  /// consumed; callers must pass an rvalue (use ``std::move``). When
  /// event logging is enabled (see :cpp:func:`set_events_enabled`) a
  /// :cpp:class:`ShapeEvent` describing the new state is appended to the
  /// event log — with action :cpp:enumerator:`ShapeEventAction::kAdd`
  /// when ``name`` was absent and
  /// :cpp:enumerator:`ShapeEventAction::kReplace` otherwise.
  void Set(const std::string &name, SymTensor &&tensor) {
    if (events_enabled_) {
      LogSetEvent(name, tensor);
    }
    if (dimension_names_) {
      RecordDimensionNames(tensor);
    }
    tensors_[name] = std::move(tensor);
    types_.erase(name);
    encoded_values_.erase(name);
    sequences_.erase(name);
  }

  /// Overload: ``name`` given as a null-terminated C string.
  void Set(const char *name, SymTensor &&tensor) { Set(std::string(name), std::move(tensor)); }

  /// Stores a tensor descriptor without discarding its declared value kind.
  void SetTensorWithType(const std::string &name, SymTensor &&tensor, const TypeProto &type);

  /// Returns ``true`` when an entry exists for ``name``.
  bool Has(const std::string &name) const { return tensors_.find(name) != tensors_.end(); }

  /// Returns ``true`` when ``name`` has a tensor shape, including scalar shapes
  /// and shapes with symbolic or unknown dimensions.
  bool HasShape(const std::string &name) const;

  /// Returns the descriptor for ``name``. Throws ``std::out_of_range``
  /// if no such entry exists.
  const SymTensor &Get(const std::string &name) const { return tensors_.at(name); }

  /// Number of named entries currently stored.
  std::size_t Size() const noexcept { return tensors_.size(); }

  /// ``true`` when no entries are stored.
  bool Empty() const noexcept { return tensors_.empty() && types_.empty() && sequences_.empty(); }

  /// Removes inferred values, opsets, and local functions while preserving the owned
  /// structured catalogue, operator schemas and custom shape-inference callbacks.
  void Clear() noexcept {
    ClearValues();
    opsets_.clear();
    ClearLocalFunctions();
    ClearConstraints();
    subgraph_contexts_.clear();
    topk_k_dims_.clear();
    next_topk_k_dim_ = 0;
    dim_values_.clear();
    declared_dim_ranges_.clear();
  }

  /// Returns (and records) the symbolic dimension name to use for the TopK
  /// output axis driven by the K input named ``k_input_name``. The first
  /// unique K input seen returns ``"TopK_k"``; each subsequent distinct K
  /// input gets ``"TopK_k_2"``, ``"TopK_k_3"``, and so on, skipping reserved
  /// symbols. Re-inference for the same K input keeps its assigned symbol.
  const std::string &TopKKDimName(const std::string &k_input_name);
  /// Seeds an imported TopK input with the declared symbol used by its output.
  void SeedTopKKDimName(const std::string &k_input_name, const std::string &dim_name);

  /// Read-only access to the underlying map (useful for iteration).
  const std::unordered_map<std::string, SymTensor> &Tensors() const noexcept { return tensors_; }

  // ── Resolved symbolic-dimension values ──────────────────────────────
  //
  // While validating concrete tensor shapes against declared (possibly
  // symbolic) shapes, each symbolic dimension expression (``dim_param``)
  // is bound to the concrete value it first resolves to; every later
  // occurrence of the same expression must agree with that binding. These
  // accessors expose the expression → value store consumed and populated
  // by :cpp:func:`core::symbolic::SymShape::FitsConcreteShape`.

  /// Returns ``true`` when the symbolic dimension expression ``expr`` has
  /// been bound to a concrete value.
  bool HasDimValue(const std::string &expr) const {
    return dim_values_.find(expr) != dim_values_.end();
  }

  /// Returns the concrete value bound to the symbolic dimension expression
  /// ``expr``. Callers should first confirm the binding exists with
  /// :cpp:func:`HasDimValue`; this throws ``std::out_of_range`` otherwise.
  int64_t DimValue(const std::string &expr) const { return dim_values_.at(expr); }

  /// Binds the symbolic dimension expression ``expr`` to the concrete
  /// value ``value``. An existing binding for ``expr`` is overwritten, so
  /// callers that want to detect (rather than replace) a conflicting value
  /// check :cpp:func:`HasDimValue` / :cpp:func:`DimValue` first.
  void SetDimValue(const std::string &expr, int64_t value) { dim_values_[expr] = value; }

  /// Read-only access to the underlying expression → value map (useful
  /// for iteration).
  const std::unordered_map<std::string, int64_t> &DimValues() const noexcept { return dim_values_; }

  // ── Sequence descriptors ────────────────────────────────────────────

  /// Inserts or replaces the descriptor for a sequence-typed value
  /// named ``name``. ``sequence`` is consumed; callers must pass an
  /// rvalue (use ``std::move``).
  void SetSequence(const std::string &name, SymSequence &&sequence) {
    if (dimension_names_) {
      RecordDimensionNames(sequence);
    }
    sequences_[name] = std::move(sequence);
    tensors_.erase(name);
    types_.erase(name);
    encoded_values_.erase(name);
  }

  /// Overload: ``name`` given as a null-terminated C string.
  void SetSequence(const char *name, SymSequence &&sequence) {
    SetSequence(std::string(name), std::move(sequence));
  }

  /// Inserts or replaces a sequence descriptor together with its declared
  /// type. The type must describe a sequence of tensors, optionally wrapped
  /// in one or more optional types, and match any known descriptor element dtype.
  void SetSequenceWithType(const std::string &name, SymSequence &&sequence, const TypeProto &type);

  /// Returns ``true`` when a sequence-typed entry exists for ``name``.
  bool HasSequence(const std::string &name) const {
    return sequences_.find(name) != sequences_.end();
  }

  /// Returns the sequence descriptor for ``name``. Throws
  /// ``std::out_of_range`` if no such entry exists.
  const SymSequence &GetSequence(const std::string &name) const { return sequences_.at(name); }

  /// Number of sequence-typed entries currently stored.
  std::size_t SequencesSize() const noexcept { return sequences_.size(); }

  /// Read-only access to the underlying sequence map (useful for iteration).
  const std::unordered_map<std::string, SymSequence> &Sequences() const noexcept {
    return sequences_;
  }

  // ── Child contexts for control-flow subgraphs ───────────────────────

  /// Key identifying a child :cpp:class:`ShapesContext` retained while
  /// inferring a control-flow node's attribute subgraph: the index of
  /// the control-flow node in this context's graph paired with the name
  /// of the attribute carrying the subgraph (``"body"`` for
  /// :onnx:`Loop` / :onnx:`Scan`, ``"then_branch"`` / ``"else_branch"``
  /// for :onnx:`If`).
  using SubgraphContextKey = std::pair<int64_t, std::string>;

  /// Retains the child context ``context`` produced while inferring the
  /// subgraph ``attr_name`` of the control-flow node at ``node_index`` so
  /// that the subgraph's internal descriptors stay inspectable once the
  /// parent inference has completed. ``context`` is consumed (moved into
  /// the store). Any context previously registered for the same key is
  /// replaced.
  void RegisterSubgraphContext(int64_t node_index, const std::string &attr_name,
                               ShapesContext context);

  /// Shares the retained inference snapshot from ``source`` without copying it.
  void ShareSubgraphContextFrom(const ShapesContext &source, const SubgraphContextKey &key);

  /// Returns ``true`` when a child context was registered for the
  /// subgraph ``attr_name`` of the control-flow node at ``node_index``.
  bool HasSubgraphContext(int64_t node_index, const std::string &attr_name) const {
    return subgraph_contexts_.find(SubgraphContextKey(node_index, attr_name)) !=
           subgraph_contexts_.end();
  }

  /// Returns the child context registered for the subgraph ``attr_name``
  /// of the control-flow node at ``node_index``. Throws
  /// ``std::out_of_range`` if no such context exists.
  const ShapesContext &GetSubgraphContext(int64_t node_index, const std::string &attr_name) const {
    return *subgraph_contexts_.at(SubgraphContextKey(node_index, attr_name));
  }

  /// Refreshes an already inferred subgraph of the current node without rebuilding its context.
  void RefreshSubgraphShapes(const std::string &attr_name, const GraphProto &graph,
                             const std::unordered_set<std::string> &changed_captures);

  /// Discards retained contexts when a node can no longer be inferred.
  void RemoveSubgraphContexts(int64_t node_index);

  /// Number of retained child contexts.
  std::size_t SubgraphContextsSize() const noexcept { return subgraph_contexts_.size(); }

  /// Read-only access to the retained child-context map (useful for iteration).
  const std::map<SubgraphContextKey, std::shared_ptr<ShapesContext>> &
  SubgraphContexts() const noexcept {
    return subgraph_contexts_;
  }

  /// Empties the retained child-context map without modifying other
  /// context state (tensor / sequence descriptors, opsets, constraints,
  /// events, ...).
  void ClearSubgraphContexts() noexcept { subgraph_contexts_.clear(); }

  /// Reindexes retained node contexts without copying inferred subgraph state.
  void ReindexSubgraphContexts(const std::vector<int> &new_indices);

  // ── Opset versions ──────────────────────────────────────────────────

  /**
   * Records the opset version of ``domain``. An empty ``domain`` is
   * normalised to :cpp:var:`kOnnxDomain`. Replaces any previous entry
   * for the same domain.
   */
  void SetOpsetVersion(const std::string &domain, int opset_version);

  /// ``true`` when an opset version has been recorded for ``domain``
  /// (after normalising the empty domain to :cpp:var:`kOnnxDomain`).
  bool HasOpsetVersion(const std::string &domain) const;

  /**
   * Returns the recorded opset version of ``domain``, or
   * :cpp:var:`kUnknownOpsetVersion` if none was recorded. An empty
   * ``domain`` is normalised to :cpp:var:`kOnnxDomain`.
   */
  int OpsetVersion(const std::string &domain) const;

  /// Read-only access to the underlying ``domain → opset_version`` map.
  const std::unordered_map<std::string, int> &Opsets() const noexcept { return opsets_; }

  // ── Model-local functions ──────────────────────────────────────────
  //
  // ``onnx_shapes`` shape inference dispatches node-level inference via
  // the registered op schemas (see ``DispatchTable``). A node whose
  // ``op_type`` is not registered may still be valid if it calls a
  // model-local :cpp:class:`FunctionProto` declared in
  // ``ModelProto::functions``. Local functions are addressed by a
  // escaped ``"<domain>:<name>[:<overload>]"`` key;
  // :cpp:func:`ComputeShapeModel` registers every
  // entry of ``model.functions()`` here so that
  // :cpp:func:`ComputeShapeNode` can detect and expand the call.

  /// Returns an escaped domain/name key, with a suffix for nonempty overloads.
  /// Percent signs and colons inside each component use percent encoding.
  static std::string LocalFunctionKey(const std::string &domain, const std::string &name,
                                      const std::string &overload = "");

  /// Registers a non-owning pointer to a model-local
  /// :cpp:class:`FunctionProto`. The pointer must remain valid for the
  /// lifetime of the shape-inference pass. Replaces any previous entry
  /// registered under the same domain/name/overload key. ``func`` must
  /// not be ``nullptr``. Registered operators take precedence over matching
  /// normalized domain/name definitions, regardless of overload.
  void SetLocalFunction(const FunctionProto *func);

  /// Registers an owned definition whose lifetime also covers copied contexts.
  void SetLocalFunction(std::shared_ptr<const FunctionProto> func);

  /// Copies function registrations, retaining ownership of native definitions.
  void CopyLocalFunctions(const ShapesContext &context);

  /// ``true`` when a model-local function is registered for ``key``.
  /// ``key`` is produced by LocalFunctionKey; empty overloads retain the
  /// escaped ``"<domain>:<name>"`` identifier.
  bool HasLocalFunction(const std::string &key) const {
    return local_functions_.find(key) != local_functions_.end();
  }

  /// Clears function definitions without discarding inferred shapes.
  void ClearLocalFunctions() noexcept;

  /// Returns the registered ``FunctionProto`` pointer for ``key``, or
  /// ``nullptr`` when none is registered or a registered operator takes
  /// precedence. ``key`` is expected to be the
  /// identifier produced by LocalFunctionKey.
  const FunctionProto *GetLocalFunction(const std::string &key) const;

  /// Records a schema's earliest applicable version and returns whether metadata changed.
  bool SetOperatorSchemaVersion(const std::string &domain, const std::string &op_type,
                                int since_version);

  /// Merges schema metadata without changing this scope's opsets or inferred values.
  void MergeOperatorSchemas(const ShapesContext &context);

  /// Checks schema or shape-callback registration at the supplied opset.
  bool IsRegisteredOperator(const std::string &domain, const std::string &op_type, int opset) const;

  /// Read-only access to the function-identity → FunctionProto* map.
  const std::unordered_map<std::string, const FunctionProto *> &LocalFunctions() const noexcept {
    return local_functions_;
  }

  // ── Custom shape-inference hooks ────────────────────────────────────
  //
  // In addition to built-in dispatch-table entries and model-local
  // functions, callers may register a per-(domain, op_type) callback
  // to infer shapes for custom operators.

  /// Registers or replaces a custom shape-inference callback for the
  /// ``(domain, op_type)`` pair. ``domain == ""`` is normalized to
  /// :cpp:var:`kOnnxDomain`. Registrations survive :cpp:func:`Clear` and
  /// ``ComputeContext::ComputeShapes`` and are copied into subgraph and
  /// local-function contexts. Captured callback state follows ``std::function``
  /// copy semantics. Use :cpp:func:`RemoveCustomShapeInferenceFunction` or
  /// :cpp:func:`ClearCustomShapeInferenceFunctions` to unregister callbacks.
  void SetCustomShapeInferenceFunction(const std::string &domain, const std::string &op_type,
                                       CustomComputeShapeFn fn);

  /// Returns a pointer to the custom shape-inference callback
  /// registered for ``(domain, op_type)``, or ``nullptr`` if none is
  /// registered. ``domain == ""`` is normalized to :cpp:var:`kOnnxDomain`.
  const CustomComputeShapeFn *GetCustomShapeInferenceFunction(const std::string &domain,
                                                              const std::string &op_type) const;

  /// Removes the custom shape-inference callback registered for
  /// ``(domain, op_type)``. ``domain == ""`` is normalized to
  /// :cpp:var:`kOnnxDomain`. Returns ``true`` when an entry was removed
  /// and ``false`` when no callback matched that key.
  bool RemoveCustomShapeInferenceFunction(const std::string &domain, const std::string &op_type);

  /// Removes every custom shape-inference callback.
  void ClearCustomShapeInferenceFunctions() { custom_shape_inference_.clear(); }

  /// Read-only access to all registered custom shape-inference callbacks.
  const CustomShapeInferenceMap &CustomShapeInferenceFunctions() const noexcept {
    return custom_shape_inference_;
  }

  // ── Symbolic-dimension constraints ──────────────────────────────────
  //
  // Shape inference may discover that two symbolic dimensions must be
  // equal — for example when a graph output declares ``shape=["ANCHOR",
  // 4]`` but node-level inference produces ``shape=["N", 4]`` for the
  // same value. Storing such constraints lets downstream passes
  // unify ``"ANCHOR"`` and ``"N"`` instead of silently picking one of
  // the two names. Constraints are recorded as unordered pairs of
  // strings: a canonical ordering (smaller first lexicographically) is
  // used internally so that ``(a, b)`` and ``(b, a)`` are deduplicated.
  // Self-constraints (``a == a``) are dropped.

  /// Type used to store a single symbolic equality constraint.
  using Constraint = std::pair<std::string, std::string>;

  /// Records that two symbolic dimension names are equal. The pair is
  /// canonicalised so that ``(a, b)`` and ``(b, a)`` are stored only
  /// once, and the trivial self-equality is dropped. Returns ``true``
  /// when a new constraint was inserted, ``false`` otherwise (either
  /// a duplicate or a self-constraint).
  bool AddConstraint(const std::string &a, const std::string &b) {
    if (a == b) {
      return false;
    }
    Constraint c = (a < b) ? Constraint(a, b) : Constraint(b, a);
    const bool inserted = RecordConstraint(constraint_owner_, c, false);
    if (inserted && events_enabled_) {
      LogConstraintEvent(ShapeEventAction::kConstraint, c.first, c.second);
    }
    return inserted;
  }

  /// ``true`` when an equality constraint between ``a`` and ``b`` is
  /// recorded (canonical order is applied before lookup).
  bool HasConstraint(const std::string &a, const std::string &b) const {
    if (a == b) {
      return true;
    }
    Constraint c = (a < b) ? Constraint(a, b) : Constraint(b, a);
    return constraints_.find(c) != constraints_.end();
  }

  /// Number of recorded constraints.
  std::size_t ConstraintsSize() const noexcept { return constraints_.size(); }

  /// Read-only access to the underlying set of equality constraints.
  /// Each element is a ``(lhs, rhs)`` pair with ``lhs < rhs``.
  const std::unordered_set<Constraint, PairStringHash> &Constraints() const noexcept {
    return constraints_;
  }

  // ── Symbolic-dimension upper-bound constraints ──────────────────────
  //
  // Some operators produce a symbolic output dimension whose runtime
  // value is unknown but is guaranteed to be **less than or equal to**
  // an expression of other dimensions. Two examples:
  //
  //   - ``NonZero(X)`` produces ``Y`` with shape ``(rank(X), nnz)``
  //     where ``nnz`` is bounded above by ``prod(shape(X))``.
  //   - ``Compress(X, cond, axis=k)`` produces an output whose ``k``-th
  //     dimension ``count`` is bounded above by ``X.shape[k]``.
  //   - ``If(...)`` merges two branches; when the matching dims of the
  //     two branches differ the merged dim is bounded above by the
  //     ``max`` of the two branch expressions.
  //
  // Such inequalities are recorded as ordered ``(lhs, rhs)`` pairs
  // meaning ``lhs <= rhs`` where ``lhs`` is a symbolic dimension name
  // and ``rhs`` is an arbitrary (integer-string or symbolic) expression.
  // The trivial case ``lhs == rhs`` is dropped.

  /// Type used to store a single symbolic ``<=`` (less-or-equal)
  /// upper-bound constraint. The first element is the bounded symbol,
  /// the second is an arbitrary dimension expression that upper-bounds
  /// it.
  using LessEqualConstraint = std::pair<std::string, std::string>;

  /// Records that the symbolic dimension named ``lhs`` is
  /// less-than-or-equal-to the expression ``rhs``. The trivial
  /// self-bound (``lhs == rhs``) is dropped, and empty operands are
  /// rejected (they cannot designate a valid dimension name nor a
  /// well-formed bound expression). Returns ``true`` when a new
  /// constraint was inserted, ``false`` otherwise (duplicate,
  /// self-bound, or empty operand).
  bool AddLessEqualConstraint(const std::string &lhs, const std::string &rhs) {
    if (lhs == rhs || lhs.empty() || rhs.empty()) {
      return false;
    }
    const bool inserted = RecordConstraint(constraint_owner_, {lhs, rhs}, true);
    if (inserted && events_enabled_) {
      LogConstraintEvent(ShapeEventAction::kConstraintMax, lhs, rhs);
    }
    return inserted;
  }

  /// ``true`` when a ``lhs <= rhs`` constraint is recorded.
  /// Also recognizes direct hard bounds from metadata. ``lhs == rhs`` always returns ``true``.
  bool HasLessEqualConstraint(const std::string &lhs, const std::string &rhs) const {
    if (lhs == rhs || le_constraints_.contains(LessEqualConstraint(lhs, rhs))) {
      return true;
    }
    const auto left = declared_dim_ranges_.find(lhs);
    if (left != declared_dim_ranges_.end() && left->second.max &&
        std::to_string(*left->second.max) == rhs)
      return true;
    const auto right = declared_dim_ranges_.find(rhs);
    return right != declared_dim_ranges_.end() && std::to_string(right->second.min) == lhs;
  }

  /// Number of recorded ``<=`` constraints.
  std::size_t LessEqualConstraintsSize() const noexcept { return le_constraints_.size(); }

  /// Read-only access to the underlying set of ``<=`` constraints. Each
  /// element is an ordered ``(lhs, rhs)`` pair meaning ``lhs <= rhs``.
  const std::unordered_set<LessEqualConstraint, PairStringHash> &
  LessEqualConstraints() const noexcept {
    return le_constraints_;
  }

  /// Stores graph or function declarations alongside inferred constraints, without specializing
  /// symbolic dimensions. Hints are advisory and are not inference constraints.
  void SetDeclaredDimRanges(DimRanges ranges) { declared_dim_ranges_ = std::move(ranges); }
  const DimRanges &DeclaredDimRanges() const noexcept { return declared_dim_ranges_; }

  /// Preserves declared ranged axes, including axes in nested element or value types.
  void PreserveRangeDimensions(TypeProto &inferred, const TypeProto &declared) const;

  /// Converts a sequence descriptor to a type, including a common shape if known.
  static TypeProto SequenceTypeFromDescriptor(const SymSequence &sequence);

  /// Writes the inferred descriptor for ``value.name()`` while preserving declared ranged axes.
  /// Returns whether an inferred descriptor was written.
  bool ApplyInferredShape(ValueInfoProto &value) const;

  /// Removes only constraints contributed by ``node`` during shape inference.
  /// Retains constraints also contributed by other nodes or explicit callers.
  void RemoveNodeConstraints(const NodeProto &node);

  /// Synchronizes the constraints contributed by ``node`` with its inferred snapshot.
  void CopyNodeConstraintsFrom(const NodeProto &node, const ShapesContext &source);

  // ── Shape-inference entry points ────────────────────────────────────
  //
  // The methods below run shape inference on a single ``NodeProto``, a
  // sequence of nodes, a ``GraphProto`` or an entire ``ModelProto``,
  // writing the inferred descriptors back into this context.

  /// Dispatches a single ``NodeProto`` to the matching per-operator
  /// ``ComputeShape*`` function and stores the resulting output
  /// :cpp:class:`SymTensor` descriptors in ``*this``.
  /// Optionally accumulates protected custom-annotation symbols from expanded
  /// local functions and inferred control-flow subgraphs.
  void ComputeShapeNode(const NodeProto &node,
                        std::unordered_set<std::string> *annotation_symbols = nullptr);

  /// Dispatches inference with the changed captures when a node's subgraphs are unchanged.
  void ComputeShapeNode(const NodeProto &node, std::unordered_set<std::string> *annotation_symbols,
                        const std::unordered_set<std::string> *changed_captures);

  /// Throws ``std::invalid_argument`` if any non-empty input name
  /// declared by ``node`` is missing from ``*this``.
  void CheckInputsAvailable(const NodeProto &node) const;

  /// Throws ``std::invalid_argument`` if any non-empty output name
  /// declared by ``node`` already has an entry in ``*this``.
  void CheckOutputsNotAvailable(const NodeProto &node) const;

  /// Runs :cpp:func:`ComputeShapeNode` on every node of ``nodes`` in
  /// order.
  void ComputeShapes(const utils::RepeatedProtoField<NodeProto> &nodes);

  /// Seeds ``*this`` from the initializers and inputs of ``graph`` and
  /// then runs :cpp:func:`ComputeShapes` on its nodes.
  void ComputeShapeGraph(const GraphProto &graph, const DimRanges &outer_ranges = {});

  /// Runs shape inference on ``model.graph()``, also recording opset
  /// versions and local functions from ``model``.
  void ComputeShapeModel(const ModelProto &model, bool prefill_with_value_info_output = false);

  /// Writes the shape and element-type descriptors stored in ``*this``
  /// back into ``graph``.
  void ApplyInferredShapesToGraph(GraphProto &graph) const;

  /// Writes inferred descriptors into function value_info, including inputs and outputs.
  void ApplyInferredShapesToFunction(FunctionProto &function) const;

  /// Writes the shape and element-type descriptors stored in ``*this``
  /// back into ``model.graph()``.
  void ApplyInferredShapesToModel(ModelProto &model) const;

  // ── Event logging ───────────────────────────────────────────────────
  //
  // Mirrors the opt-in event log of :cpp:class:`core::runtime::RuntimeContext`.
  // When disabled (the default), :cpp:func:`Set`,
  // :cpp:func:`ComputeShapeNode`, :cpp:func:`AddConstraint` and
  // :cpp:func:`AddLessEqualConstraint` skip all event construction,
  // eliminating the bookkeeping overhead from the hot path.

  /// Enables or disables event logging. When disabled (the default),
  /// :cpp:func:`Set`, :cpp:func:`ComputeShapeNode`,
  /// :cpp:func:`AddConstraint` and :cpp:func:`AddLessEqualConstraint`
  /// skip all event construction. Call ``set_events_enabled(true)``
  /// before running shape inference if descriptor or constraint tracing
  /// is required.
  void set_events_enabled(bool enabled) noexcept { events_enabled_ = enabled; }
  bool events_enabled() const noexcept { return events_enabled_; }

  /// Index of the control-flow node in the parent graph currently being
  /// inferred. Set before running subgraph shape inference so that events
  /// recorded inside carry :cpp:var:`ShapeEvent::subgraph_node_index` and
  /// :cpp:var:`ShapeEvent::subgraph_attr_name`. ``-1`` for the top-level
  /// graph. Use :cpp:func:`set_current_subgraph` to update both the index
  /// and the attribute name atomically.
  void set_current_subgraph(int64_t node_index, const std::string &attr_name) {
    current_subgraph_node_index_ = node_index;
    current_subgraph_attr_name_ = attr_name;
  }
  int64_t current_subgraph_node_index() const noexcept { return current_subgraph_node_index_; }
  const std::string &current_subgraph_attr_name() const noexcept {
    return current_subgraph_attr_name_;
  }

  /// Index of the node currently being processed, used to tag the
  /// :cpp:var:`ShapeEvent::node_index` of descriptors and events recorded
  /// during its shape-inference dispatch. Set by :cpp:func:`ComputeShapes`
  /// before each :cpp:func:`ComputeShapeNode` call, ``-2`` while seeding
  /// initializers and ``-1`` while seeding graph inputs (or when no node is
  /// being processed).
  void set_current_node_index(int64_t index) noexcept { current_node_index_ = index; }
  int64_t current_node_index() const noexcept { return current_node_index_; }

  /// Append-only log of every tensor descriptor mutation performed
  /// through :cpp:func:`Set`, every node dispatched through
  /// :cpp:func:`ComputeShapeNode` and every constraint recorded through
  /// :cpp:func:`AddConstraint` / :cpp:func:`AddLessEqualConstraint`. See
  /// :cpp:class:`ShapeEvent` for the captured fields.
  const ShapeEventLog &Events() const noexcept { return events_; }
  ShapeEventLog &Events() noexcept { return events_; }

  /// Empties the event log without otherwise touching the context.
  void ClearEvents() noexcept { events_.clear(); }

  /// Registers a callback invoked synchronously for every newly appended
  /// :cpp:class:`ShapeEvent`. Used by callers that want to stream shape
  /// inference progress while computation is still running.
  void set_event_callback(std::function<void(const ShapeEvent &)> callback) {
    event_callback_ = std::move(callback);
  }
  void clear_event_callback() noexcept { event_callback_ = nullptr; }
  bool has_event_callback() const noexcept { return static_cast<bool>(event_callback_); }

  /// Appends a :cpp:class:`ShapeEvent` with action
  /// :cpp:enumerator:`ShapeEventAction::kComputeNode` summarising the
  /// shape-inference dispatch of a single ``NodeProto`` (its
  /// ``op_domain`` / ``op_type`` and the ``inputs`` it consumed).
  /// Appended by :cpp:func:`ComputeShapeNode` for every dispatched node
  /// when event logging is enabled.
  void AppendComputeNodeEvent(const std::string &op_domain, const std::string &op_type,
                              std::vector<std::string> inputs);

private:
  void ComputeShapeGraphNodes(const GraphProto &graph,
                              std::unordered_set<std::string> *changed_values);

  struct DimensionScopeRoot {};
  using DimensionScope = std::pair<std::shared_ptr<const DimensionScopeRoot>, std::string>;
  using InferredNamesByScope =
      std::map<DimensionScope, std::unordered_map<std::string, std::string>>;
  struct DimensionNames {
    std::unordered_set<std::string> used;
    std::unordered_map<std::string, std::uint64_t> next_suffix;
    InferredNamesByScope inferred;
    InferredNamesByScope child_topk;
    std::size_t next_child_topk = 0;
  };
  std::shared_ptr<DimensionNames> dimension_names_;
  DimensionScope dimension_scope_;
  bool RecordDimensionName(const std::string &expr);
  void RecordDimensionNames(const SymShape &shape);
  void RecordDimensionNames(const SymTensor &tensor);
  void RecordDimensionNames(const SymSequence &sequence);

  static std::string ConstraintOwner(const NodeProto &node);
  bool RecordConstraint(const std::string &owner, const Constraint &constraint, bool less_equal);
  void ClearConstraints() noexcept;

  /// Appends a :cpp:enumerator:`ShapeEventAction::kAdd` /
  /// :cpp:enumerator:`ShapeEventAction::kReplace` event for ``name``
  /// describing ``tensor`` (the descriptor about to be stored). Only
  /// called by :cpp:func:`Set` when event logging is enabled.
  void LogSetEvent(const std::string &name, const SymTensor &tensor);

  /// Appends a :cpp:enumerator:`ShapeEventAction::kConstraint` /
  /// :cpp:enumerator:`ShapeEventAction::kConstraintMax` event recording
  /// the two operands of a newly inserted constraint in ``inputs``. Only
  /// called by :cpp:func:`AddConstraint` /
  /// :cpp:func:`AddLessEqualConstraint` when event logging is enabled.
  void LogConstraintEvent(ShapeEventAction action, const std::string &lhs, const std::string &rhs);

  void EmitEvent(const ShapeEvent &ev) const {
    if (event_callback_) {
      event_callback_(ev);
    }
  }

  std::unordered_map<std::string, SymTensor> tensors_;
  mutable expressions::SimplifiedExpressionCache expression_cache_;
  std::shared_ptr<const ModelProto> struct_types_model_;
  std::unordered_map<std::string, TypeProto> types_;
  std::unordered_map<std::string, EncodedValueProto> encoded_values_;
  std::unordered_map<std::string, SymSequence> sequences_;
  std::unordered_map<std::string, int> opsets_;
  /// Concrete values bound to symbolic dimension expressions while
  /// validating concrete shapes against declared symbolic shapes (see
  /// :cpp:func:`HasDimValue` / :cpp:func:`SetDimValue`).
  std::unordered_map<std::string, int64_t> dim_values_;
  std::unordered_map<std::string, const FunctionProto *> local_functions_;
  std::unordered_map<std::string, std::shared_ptr<const FunctionProto>> owned_local_functions_;
  CustomShapeInferenceMap custom_shape_inference_;
  DimRanges declared_dim_ranges_;
  std::unordered_map<std::string, int> operator_schema_versions_;
  std::unordered_set<Constraint, PairStringHash> constraints_;
  std::unordered_set<LessEqualConstraint, PairStringHash> le_constraints_;
  struct NodeConstraints {
    std::unordered_set<Constraint, PairStringHash> equal;
    std::unordered_set<LessEqualConstraint, PairStringHash> less_equal;
  };
  std::unordered_map<std::string, NodeConstraints> node_constraints_;
  std::unordered_map<Constraint, std::size_t, PairStringHash> constraint_counts_;
  std::unordered_map<LessEqualConstraint, std::size_t, PairStringHash> le_constraint_counts_;
  std::string constraint_owner_;
  std::map<SubgraphContextKey, std::shared_ptr<ShapesContext>> subgraph_contexts_;
  /// Annotation provenance collected during this graph's inference, not inherited by children.
  std::unordered_set<std::string> graph_annotation_symbols_;
  ShapeEventLog events_;
  std::function<void(const ShapeEvent &)> event_callback_;
  bool events_enabled_ = false;
  int64_t current_node_index_ = -1;
  /// Index of the control-flow node in the parent graph currently being
  /// inferred (see :cpp:func:`set_current_subgraph`). ``-1`` for the
  /// top-level graph.
  int64_t current_subgraph_node_index_ = -1;
  /// Attribute name of the subgraph currently being inferred (see
  /// :cpp:func:`set_current_subgraph`). Empty for the top-level graph;
  /// set to ``"body"``, ``"then_branch"``, ``"else_branch"``, etc. when
  /// running shape inference for a control-flow body subgraph.
  std::string current_subgraph_attr_name_;
  /// Tracks the mapping from TopK K-input names to the symbolic dimension
  /// name assigned by :cpp:func:`TopKKDimName`. Populated lazily.
  std::unordered_map<std::string, std::string> topk_k_dims_;
  std::size_t next_topk_k_dim_ = 0;
};

} // namespace ONNX_LIGHT_NAMESPACE::core::shapes
