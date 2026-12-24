// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

/**
 * @file graph_builder.h
 * @brief Incremental builder for ONNX graphs, models and functions.
 *
 * :cpp:class:`core::builder::GraphBuilder` accumulates graph inputs,
 * initializers, nodes and outputs one call at a time and keeps the
 * associated compute metadata (shapes, in-place reuse, value tags and
 * per-node peak memory) up to date through an owned
 * :cpp:class:`core::compute::ComputeContext`.
 *
 * The builder does not use a :cpp:class:`GraphProto` as its working container.
 * Inputs, outputs, nodes, initializers and the nested local functions /
 * subgraphs (each of which is itself a :cpp:class:`GraphBuilder`) are kept in
 * plain vectors, in declaration order; each entry carries its own name so no
 * side map is needed. A proto is only materialised on demand by
 * :cpp:func:`BuildGraph` and the finalizers.
 *
 * A builder starts empty. Every value name it hands out (graph inputs,
 * initializers and node outputs) is recorded so a name can never be reused.
 * Each :cpp:func:`GraphBuilder::MakeNode` call requires an explicit opset
 * for the node's domain and validates the node against the matching
 * :cpp:class:`core::schema::LightOpSchema` when one is available, assigns
 * output names when the caller left them empty and runs incremental shape
 * inference for the new node.
 *
 * :cpp:func:`GraphBuilder::ToModel`, :cpp:func:`GraphBuilder::ToGraph` and
 * :cpp:func:`GraphBuilder::ToFunction` finalize the accumulated graph: they
 * compute optional memory profiles and write the incrementally maintained
 * shapes, in-place / release-after metadata, value tags and final peak-memory
 * estimates into the produced proto. Memory profiles are unavailable during
 * construction and are discarded on mutation after an export.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx_core/compute/compute_context.h"
#include "onnx_core/light_op_schema/light_op_schema.h"
#include "onnx_core/shapes/shapes_context.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_proto/onnx.h"

namespace ONNX_LIGHT_NAMESPACE::core::runtime {
struct Tensor;
}

namespace ONNX_LIGHT_NAMESPACE::core::builder {

using ::onnx_light::core::compute::ComputeContext;
using ::onnx_light::core::schema::LightOpSchema;
using ::onnx_light::core::shapes::ShapesContext;
using ::onnx_light::core::symbolic::Device;
using ::onnx_light::core::symbolic::SymShape;
using ::onnx_light::core::symbolic::SymTensor;
using ::onnx_light::core::symbolic::TensorType;

/// Read-only index over a :cpp:class:`GraphBuilder` used by the pattern
/// optimizer (declared in ``graph_graph.h``).
class GraphGraph;

namespace detail {
struct RewritingUndoState;
}

/// Selects which ONNX proto :cpp:func:`GraphBuilder::ToOnnx` produces.
enum class ProtoKind {
  /// Produce a :cpp:class:`ModelProto` (the default).
  kModel,
  /// Produce a bare :cpp:class:`GraphProto`.
  kGraph,
  /// Produce a :cpp:class:`FunctionProto`.
  kFunction,
};

/// Thrown when :cpp:class:`GraphBuilder` is used incorrectly, for example when
/// a name is reused or the opset version of a domain cannot be resolved.
class ONNX_LIGHT_CORE_API BuilderError : public std::runtime_error {
public:
  /// Constructs an error with the message and its call-site source location.
  explicit BuilderError(const std::string &message,
                        std::source_location location = std::source_location::current())
      : std::runtime_error(std::string(location.file_name()) + ":" +
                           std::to_string(location.line()) + ": " + message),
        source_file_(location.file_name()), source_line_(location.line()) {}

  ~BuilderError() override;

  /// Returns the source file where the error was created.
  const std::string &SourceFile() const noexcept { return source_file_; }

  /// Returns the source line where the error was created.
  std::uint_least32_t SourceLine() const noexcept { return source_line_; }

private:
  std::string source_file_;
  std::uint_least32_t source_line_;
};

/// Options controlling :cpp:func:`GraphBuilder::ConstantFold`.
///
/// Constant folding evaluates every node whose outputs are known before
/// inference (initializers and, transitively, the outputs of deterministic
/// nodes fed only by constants) and replaces the node with the resulting
/// initializers. The evaluation uses the process-wide runtime kernel registry
/// (:cpp:func:`core::runtime::KernelDispatchTable`), which must be populated by
/// a kernel library (``onnx_kernels``) for folding to happen.
struct ConstantFoldingOptions {
  /// Master switch: when ``false`` :cpp:func:`ConstantFold` is a no-op and
  /// returns ``0`` without touching the graph.
  bool enabled = true;

  /// Skips folding a node when any of its outputs would hold strictly more than
  /// ``max_element_count`` elements. A negative value (the default) means no
  /// limit, so results of any size are folded.
  int64_t max_element_count = -1;

  /// ``(domain, op_type)`` pairs that must never be folded. An empty domain
  /// matches every domain and an empty op_type matches every operator, so an
  /// empty-empty pair disables folding for every node. The domain is matched
  /// after normalisation (``""`` and ``"ai.onnx"`` compare equal). A ``std::set``
  /// is used so exclusion lookups stay logarithmic instead of scanning a vector.
  std::set<std::pair<std::string, std::string>> excluded_ops;

  /// Controls whether nodes whose results are tagged ``"weight"`` (or untagged)
  /// are folded. Shape-tagged results are always foldable and can be folded at
  /// any point in an optimization pipeline; weight results are usually better
  /// folded only at the end (after other passes have run), so this switch lets a
  /// caller fold shapes early and defer weight folding to a final pass. When
  /// ``false`` only shape-tagged results are folded.
  bool fold_weights = true;

  /// When ``true`` a node whose outputs are tagged ``"weight"`` (or untagged)
  /// but for which no runtime kernel is registered raises a
  /// :cpp:class:`BuilderError` instead of being left untouched. Nodes whose
  /// outputs are tagged ``"shape"`` always raise when their kernel is missing,
  /// regardless of this flag.
  bool raise_on_missing_weight_kernel = false;
};

/// Collects builder-local operator schemas and shape-inference functions.
/// Builders snapshot these registrations at construction; later registry edits
/// affect only subsequently constructed builders. Nested builders inherit the snapshot.
class OperatorRegistry {
public:
  /// Registers or replaces one domain/name/version schema.
  void RegisterSchema(LightOpSchema schema);

  /// Registers or replaces a domain/operator shape-inference function.
  void RegisterShapeInference(const std::string &domain, const std::string &op_type,
                              ShapesContext::CustomComputeShapeFn fn);

  /// Returns the registered schema histories.
  const std::vector<LightOpSchema> &Schemas() const noexcept { return schemas_; }

  /// Installs local callbacks without changing global registrations.
  void ConfigureShapes(ShapesContext &shapes) const;

private:
  friend class GraphBuilder;
  std::vector<LightOpSchema> schemas_;
  ShapesContext::CustomShapeInferenceMap shape_inference_;
};

/**
 * Incrementally builds an ONNX graph, model or function while keeping the
 * associated compute metadata up to date.
 *
 * The builder owns a :cpp:class:`core::compute::ComputeContext`; every node
 * added through :cpp:func:`MakeNode` is immediately fed to incremental shape
 * inference so the shape of any produced value can be queried mid-build with
 * :cpp:func:`GetShape`.
 */
class GraphBuilder {
public:
  // The pattern optimizer's read-only index needs access to the private
  // subgraph-reference helper (ReferencedSubgraphs)
  // to compute the set of values captured by nested subgraphs.
  friend class GraphGraph;

  /// Signature of the optional callback used to resolve the versioned schema
  /// history of an operator. Given an ``op_type`` it returns every
  /// :cpp:class:`core::schema::LightOpSchema` registered for that operator
  /// (across every domain); an empty vector means the operator is unknown.
  /// ``onnx_core`` owns :cpp:class:`core::schema::LightOpSchema` but not the
  /// built-in operator schemas (those live in the ``onnx_op`` library, which
  /// depends on ``onnx_core``), so the provider is injected by the caller (see
  /// the Python bindings, which wire the built-in ONNX schemas).
  using SchemaLookupFn = std::function<std::vector<LightOpSchema>(const std::string &op_type)>;

  /// Constructs an empty builder.
  ///
  /// @param name          Name given to the produced graph / function.
  /// @param schema_lookup Optional schema provider used to validate nodes at the selected opset.
  /// @param opsets        Explicit domain-to-version imports, applied before adding nodes.
  explicit GraphBuilder(std::string name = "graph", SchemaLookupFn schema_lookup = {},
                        const std::unordered_map<std::string, int> &opsets = {},
                        const OperatorRegistry &local_registry = {});

  /// Constructs a builder from an existing model by replaying every graph and
  /// function node through :cpp:func:`MakeNode`.
  ///
  /// Graph-valued node attributes are converted into nested subgraph builders,
  /// and the owning node stores a ``<attr_name>_ref`` STRING (or STRINGS)
  /// attribute carrying the nested builder name(s). :cpp:func:`BuildGraph` /
  /// :cpp:func:`ToGraph` / :cpp:func:`ToModel` materialize those references
  /// back into GRAPH / GRAPHS attributes.
  /// Function declarations retain their value information and attribute
  /// defaults. Inference runs when input descriptors and referenced attributes
  /// are available; an unspecified formal-input rank is never treated as scalar.
  /// Requires callees before callers in the function definitions; a forward call,
  /// including one in a nested graph attribute, throws :cpp:class:`BuilderError`.
  explicit GraphBuilder(const ModelProto &model, SchemaLookupFn schema_lookup = {},
                        const OperatorRegistry &local_registry = {});

  ~GraphBuilder();

  GraphBuilder(GraphBuilder &&) noexcept;
  GraphBuilder &operator=(GraphBuilder &&);
  GraphBuilder(const GraphBuilder &) = delete;
  GraphBuilder &operator=(const GraphBuilder &) = delete;

  /// Name given to the produced graph / function.
  const std::string &name() const noexcept { return name_; }

  /// Domain given to the local function, or empty for a graph.
  const std::string &domain() const noexcept { return function_domain_; }

  /// Overload given to the local function, or empty when unset.
  const std::string &overload() const noexcept { return function_template_.overload().value(); }

  /// Returns ``true`` when this builder represents the identified local function.
  bool IsLocalFunction(const std::string &name, const std::string &domain,
                       const std::string &overload = "") const noexcept {
    const bool same_domain = function_domain_ == domain ||
                             ((function_domain_.empty() || function_domain_ == "ai.onnx" ||
                               function_domain_ == "onnx.ai") &&
                              (domain.empty() || domain == "ai.onnx" || domain == "onnx.ai"));
    return is_local_function_ && name_ == name && same_domain &&
           function_template_.overload().value() == overload;
  }

  /// Returns ``true`` inside any local function, including its subgraphs.
  bool IsInsideLocalFunction() const noexcept {
    for (const GraphBuilder *scope = this; scope != nullptr; scope = scope->parent_)
      if (scope->is_local_function_)
        return true;
    return false;
  }

  /// Returns ``true`` inside the identified local function, including its subgraphs.
  bool IsInsideLocalFunction(const std::string &name, const std::string &domain,
                             const std::string &overload = "") const noexcept {
    for (const GraphBuilder *scope = this; scope != nullptr; scope = scope->parent_)
      if (scope->IsLocalFunction(name, domain, overload))
        return true;
    return false;
  }

  // ── Opset management ─────────────────────────────────────────────────

  /// Records the opset version to use for ``domain`` (an empty string denotes
  /// the default ONNX domain). A positive version must be selected before
  /// adding a node in that domain; schemas never select a version implicitly.
  /// Updates existing subgraphs and dependent metadata immediately, without
  /// changing the independent imports of local functions. A new domain used
  /// inside a subgraph is also imported by its enclosing model or function.
  void SetOpsetVersion(const std::string &domain, int version);

  /// Returns the opset version recorded for ``domain`` or
  /// :cpp:var:`core::shapes::kUnknownOpsetVersion` when none is set.
  int OpsetVersion(const std::string &domain) const;

  /// Read-only access to the recorded ``domain -> opset version`` map.
  const std::unordered_map<std::string, int> &OpsetVersions() const noexcept { return opsets_; }

  /// Returns the selected local schema, then the global schema, at the selected opset.
  /// Returns nullptr for unknown operators or a usable local-function fallback.
  /// Rejects known histories without an applicable schema or local definition.
  const LightOpSchema *FindSchema(const std::string &op_type, const std::string &domain = "",
                                  const std::string &overload = "") const;

  /// Checks operator precedence using the supplied scope's imports, or this builder's imports.
  bool IsRegisteredOperator(
      const NodeProto &node,
      const utils::RepeatedProtoField<OperatorSetIdProto> *imports = nullptr) const;

  /// Returns an independent snapshot of local schemas and current shape callbacks.
  OperatorRegistry LocalRegistry() const;

  // ── Name management ──────────────────────────────────────────────────

  /// Returns ``true`` when ``name`` has already been handed out.
  bool HasName(const std::string &name) const noexcept;

  /// Records ``name`` as used and returns it. Throws :cpp:class:`BuilderError`
  /// when the name is empty or already used.
  const std::string &ReserveName(const std::string &name);

  /// Excludes an exact name from generation without claiming it as a graph name.
  /// Reserving the same name more than once is allowed; empty names are rejected.
  void ReserveNameForGeneration(const std::string &name);
  void ReserveNamesForGeneration(const std::vector<std::string> &names);

  /// Adds a prefix to this builder's name generation scope.
  void PushNamePrefix(const std::string &prefix);
  /// Removes the innermost prefix. Throws :cpp:class:`BuilderError` if there is none.
  void PopNamePrefix();

  /// Returns a fresh name with the active prefixes joined by ``__``.
  /// When ``reserve_only`` is true, the name can still be defined explicitly.
  std::string UniqueName(const std::string &prefix = "n", bool reserve_only = false);

  /// Returns whether a node in this builder has ``name``.
  bool HasNodeName(const std::string &name) const noexcept;

  /// Returns a fresh node name for explicit use by MakeNode.
  /// Node names are scoped to this builder and separate from value names.
  std::string UniqueNodeName(const std::string &prefix = "node");

  /// Returns and reserves a fresh symbolic dimension name starting with ``prefix``.
  /// The dimension namespace is separate from value names and shared with subgraphs.
  std::string UniqueDimensionName(const std::string &prefix = "dim") {
    return compute_.Shapes().UniqueDimensionName(prefix);
  }

  // ── Initializers ─────────────────────────────────────────────────────

  /// Snapshots ``tensor`` as a graph initializer, sharing owned payload storage
  /// until mutable access detaches it. Borrowed buffers retain their owner;
  /// ownerless buffers are copied. Existing mutable C++ payload views must be
  /// reacquired after this snapshot boundary, as for import and export.
  /// The tensor may carry external
  /// data (``data_location == EXTERNAL``). Returns the initializer name.
  /// A public-input default must match its declared element type, rank and
  /// static dimensions; unspecified rank and symbolic dimensions are allowed.
  /// Defaults remain overridable and are not treated as optimization constants.
  const std::string &MakeInitializer(const TensorProto &tensor);

  /// Moves ``tensor`` into the graph, retaining owned raw_data allocations and
  /// borrowed payload owners. Uses the same validation and annotations as
  /// MakeInitializer. On success, clears the source to an empty TensorProto
  /// that can be reused; validation failures leave the source unchanged.
  const std::string &MakeInitializerMove(TensorProto &&tensor);

  /// Registers a model-scoped structured declaration in the owned shape context.
  void MakeStructType(const StructTypeProto &type);

  /// Validates and appends an encoded initializer, retaining its payload owner.
  const std::string &MakeEncodedInitializer(const EncodedValueProto &value);
  /// Validates and appends a dedicated paged-cache initializer.
  const std::string &MakePagedCacheInitializer(const PagedCacheProto &value);
  /// Validates and appends a view. The initializers its blocks refer to must already exist in
  /// this builder. Cleanup passes never remove a view nor the initializers it refers to.
  const std::string &MakeViewInitializer(const ViewProto &value);
  /// Returns the names of all views and charts and of every initializer their blocks refer to.
  static std::unordered_set<std::string>
  ViewNamesAndReferences(const utils::RepeatedProtoField<ExtendedInitializerProto> &initializers);

  /// Validates and appends a chart, following the rules of MakeViewInitializer.
  const std::string &MakeChartInitializer(const ChartProto &value);
  /// Returns encoded, paged-cache, view and chart initializers in declaration order.
  const utils::RepeatedProtoField<ExtendedInitializerProto> &ExtendedInitializers() const noexcept {
    return extended_initializers_;
  }

  /// Builds and appends an initializer whose data lives in an external file.
  ///
  /// @param name     Initializer name.
  /// @param dtype    Element type.
  /// @param dims     Tensor shape.
  /// @param location Path of the external data file (relative to the model).
  /// @param offset   Byte offset of the data inside the file.
  /// @param length   Number of bytes of the data inside the file.
  /// @return The initializer name.
  const std::string &MakeExternalInitializer(const std::string &name, TensorType dtype,
                                             const std::vector<int64_t> &dims,
                                             const std::string &location, int64_t offset,
                                             int64_t length);

  /// Read-only access to the graph initializers, in declaration order.
  const utils::RepeatedProtoField<TensorProto> &Initializers() const noexcept {
    return initializers_;
  }

  // ── Inputs / outputs ─────────────────────────────────────────────────

  /// Declares a graph input from a ready-made :cpp:class:`ValueInfoProto` and
  /// returns its name.
  /// A missing tensor shape leaves the rank unknown (no tensor descriptor);
  /// an explicitly empty shape declares a scalar.
  const std::string &MakeInput(const ValueInfoProto &value_info);

  /// Declares a graph input described by ``type`` and returns its name.
  const std::string &MakeInput(const std::string &name, const SymTensor &type);

  /// Declares a graph input with element type ``dtype`` and shape ``shape``.
  const std::string &MakeInput(const std::string &name, TensorType dtype, const SymShape &shape);

  /// Replaces the declared type of an existing local input and re-infers its
  /// affected consumers. The annotation must carry a type; other input
  /// metadata and the declaration order are preserved. Inference failures
  /// indicate an invalid mutation and are not rolled back.
  void UpdateInput(const ValueInfoProto &annotation);

  /// Declares a graph output from a ready-made :cpp:class:`ValueInfoProto`.
  /// Rejects tensor declarations incompatible with an existing inferred descriptor
  /// and uses the inferred tensor type and shape for compatible declarations,
  /// except that declarations using dimension ranges retain their shape.
  /// Refines an undefined inferred element type from a concrete declaration and
  /// incrementally refreshes affected consumers and compute metadata. Retains
  /// that refinement after producer reinference and rebuilding, including when
  /// the output is also a graph input, and accepts unknown inferred rank.
  /// Normalizes anonymous declared dimensions to empty symbolic dimensions.
  void MakeOutput(const ValueInfoProto &value_info);

  /// Declares ``name`` (which must already exist) as a graph output described
  /// by ``type``.
  void MakeOutput(const std::string &name, const SymTensor &type);

  /// Declares ``name`` as a graph output with element type ``dtype`` and shape
  /// ``shape``.
  void MakeOutput(const std::string &name, TensorType dtype, const SymShape &shape);

  /// Declares ``name`` as a graph output without a declared type; the inferred
  /// type is filled in by :cpp:func:`ToModel` / :cpp:func:`ToGraph`.
  void MakeOutput(const std::string &name);

  /// Read-only access to the declared graph inputs (in declaration order).
  const utils::RepeatedProtoField<ValueInfoProto> &Inputs() const noexcept { return inputs_; }

  /// Read-only access to the declared graph outputs (in declaration order).
  const utils::RepeatedProtoField<ValueInfoProto> &Outputs() const noexcept { return outputs_; }

  /// Appends whole-input/output feedback wiring; validates exact names and types during export.
  /// Names are literal, including dots and backslashes. No state payload is stored.
  void MakePersistentBinding(const PersistentBindingProto &binding);

  /// Returns the declared feedback bindings in declaration order.
  const utils::RepeatedProtoField<PersistentBindingProto> &PersistentBindings() const noexcept {
    return graph_template_.persistent_bindings();
  }

  // ── Nodes ────────────────────────────────────────────────────────────

  /// Appends a node to the graph.
  ///
  /// The opset version of ``domain`` must be selected explicitly before adding
  /// the node. The node is validated against the matching
  /// :cpp:class:`core::schema::LightOpSchema` when a schema provider is
  /// available, missing output names are generated, the node is appended and
  /// incremental shape inference is run for it.
  ///
  /// @param op_type    Operator type (e.g. ``"Add"``).
  /// @param inputs     Input value names.
  /// @param outputs    Output value names; empty entries (or a shorter list
  ///                   than the operator produces) are auto-generated.
  /// @param domain     Operator domain (empty for the default ONNX domain).
  /// @param name       Preferred node name, uniquified if omitted or already in use.
  /// @param attributes Node attributes.
  /// @param overload   Model-local function overload.
  /// @return The (possibly generated) output names of the node.
  std::vector<std::string> MakeNode(const std::string &op_type,
                                    const std::vector<std::string> &inputs,
                                    const std::vector<std::string> &outputs = {},
                                    const std::string &domain = "", const std::string &name = "",
                                    const utils::RepeatedProtoField<AttributeProto> &attributes =
                                        utils::RepeatedProtoField<AttributeProto>(),
                                    const std::string &overload = "");

  /// Imports a node while retaining its documentation, metadata and device configurations.
  void ImportNode(const NodeProto &node);

  /// Read-only access to the accumulated nodes (in insertion order).
  const utils::RepeatedProtoField<NodeProto> &Nodes() const noexcept { return nodes_; }

  /// Removes dead-end (unused) nodes from the builder.
  ///
  /// A node is kept only when at least one of its outputs is (transitively)
  /// needed to compute a declared graph output. The analysis is recursive:
  /// removing a node can turn the nodes that only fed it into dead ends as
  /// well, and the pruning descends into nested subgraphs and local functions
  /// to remove their own unused nodes. Values a subgraph consumes from the
  /// enclosing scope are treated as inputs of the owning control-flow node, so
  /// the producers a subgraph body relies on are kept alive.
  /// Orphan initializers are also removed, including from empty graphs; graph
  /// inputs, outputs and initializers captured by live subgraphs are retained.
  ///
  /// @return The total number of nodes removed, including those pruned from
  ///         nested subgraphs and local functions.
  std::size_t RemoveUnusedNodes();

  /// Removes duplicated initializers from the builder.
  ///
  /// Initializers that carry byte-for-byte identical content (same element
  /// type, shape and data, whether stored inline or as external data) are
  /// collapsed onto a single copy: the first occurrence is kept and every
  /// later duplicate is dropped. The content is compared field by field --
  /// element type and shape first, then the payload -- without copying or
  /// serializing the tensors. All references to a dropped initializer -- in
  /// this builder's node inputs and in the node inputs of nested subgraphs,
  /// which capture values from the enclosing scope -- are rewritten to the
  /// surviving initializer name. An initializer that also happens to be a
  /// declared graph output keeps its own name and is never dropped.
  ///
  /// The deduplication spans the enclosing graph and its subgraphs: because a
  /// subgraph body sees the initializers of the enclosing scope, a subgraph
  /// initializer that duplicates one visible from an enclosing graph is dropped
  /// and its references rewritten to that enclosing initializer. Local
  /// functions have an isolated scope and are deduplicated on their own.
  ///
  /// @return The total number of initializers removed, including those pruned
  ///         from nested subgraphs and local functions.
  std::size_t RemoveDuplicateInitializers();

  /// Removes :onnx:`Identity` nodes from the builder.
  ///
  /// Every default-domain ``Identity`` node simply forwards its single input to
  /// its single output. Such a node is dropped and every reference to its
  /// output -- in this builder's node inputs and in the node inputs of nested
  /// subgraphs, which capture values from the enclosing scope -- is rewritten to
  /// the node's input. Chains of identities are collapsed transitively, so a
  /// value that flowed through several identities ends up pointing at the
  /// original producer in a single pass.
  ///
  /// An ``Identity`` whose output is a declared graph output is kept, because
  /// the graph must still produce a value under that name. Nodes with an empty
  /// input or output name are left untouched.
  ///
  /// The removal is recursive: it descends into nested subgraphs and local
  /// functions to remove their own identities as well.
  ///
  /// @return The total number of ``Identity`` nodes removed, including those
  ///         pruned from nested subgraphs and local functions.
  std::size_t RemoveIdentityNodes();

  /// Removes duplicated nodes (common subexpressions) from the builder.
  ///
  /// Two nodes are duplicates when they share the same operator type, domain,
  /// inputs and attributes and therefore compute the same value. The first
  /// occurrence is kept and every later duplicate is dropped; each reference to
  /// a dropped node's output -- in this builder's node inputs and in the node
  /// inputs of nested subgraphs, which capture values from the enclosing scope
  /// -- is rewritten to the surviving node's matching output. Inputs are
  /// resolved against earlier-dropped duplicates while nodes are scanned in
  /// insertion (topological) order, so a whole duplicated branch collapses in a
  /// single pass: once a node's producers point at the survivors, the node
  /// itself becomes a duplicate of the corresponding surviving node.
  ///
  /// A node whose output is a declared graph output is kept, because the graph
  /// must still produce a value under that name (it can still act as the
  /// survivor for a later duplicate). Nodes referencing control-flow subgraphs
  /// carry a per-node unique subgraph name and are never merged.
  ///
  /// The removal is recursive: it descends into nested subgraphs and local
  /// functions to collapse their own duplicates as well.
  ///
  /// @return The total number of duplicated nodes removed, including those
  ///         pruned from nested subgraphs and local functions.
  std::size_t RemoveDuplicateNodes();

  /// Moves every :onnx:`Shape` and :onnx:`Size` node right after the node that
  /// produces the tensor it reads.
  ///
  /// A default-domain ``Shape`` or ``Size`` node only inspects the metadata
  /// (shape / element count) of its single input, so it can run as soon as that
  /// input exists. Emitting it immediately after its producer -- instead of
  /// wherever it happened to be inserted -- lets the producer's output be
  /// released as early as possible, which improves the peak-memory analysis run
  /// at finalisation. This pass runs by default during optimization, where its
  /// moves are recorded for replay, or when explicitly requested through this
  /// method. Export only validates node order and never runs this pass,
  /// regardless of named plans or undo history.
  ///
  /// Each such node is relocated to directly follow the node producing its
  /// input, preserving the relative order of several ``Shape`` / ``Size`` nodes
  /// that share the same producer. A node whose input is a graph input or an
  /// initializer (i.e. it has no producing node) is left in place. Because the
  /// producer always precedes its consumer in the insertion (topological) order,
  /// a node is only ever moved earlier, so the result stays topologically valid.
  ///
  /// The pass also tightens alias groups: a view node
  /// (:cpp:func:`compute::IsInPlaceViewNode`) shares the buffer of its input, so
  /// the value it aliases stays alive until the last reader of any of its views.
  /// When a node could overwrite that value in place but a view is still read
  /// after it, the later readers of the group are moved right before that node
  /// (keeping their relative order) when all their inputs are already available
  /// there, so the in-place reuse becomes possible.
  ///
  /// The pass is recursive: it descends into nested subgraphs and local
  /// functions to reorder their own ``Shape`` / ``Size`` nodes as well.
  ///
  /// @return The total number of nodes moved (``Shape`` / ``Size`` nodes and
  ///         alias-group readers), including those moved in nested subgraphs
  ///         and local functions.
  std::size_t MoveShapeAndSizeNodes();

  /// Inlines calls to local functions into the calling graph.
  ///
  /// A node calls a local function when its operator type and domain match a
  /// local function declared on this builder. Every such call is replaced,
  /// in place, by a renamed copy of the function body: the function formal
  /// inputs are rewired to the call inputs, the formal outputs to the call
  /// outputs, and every other body value (node outputs, and any function
  /// initializers or control-flow subgraphs) is copied under a fresh, unused
  /// name so it can never collide with a value of the calling graph. Body-node
  /// attributes that reference a function attribute (``ref_attr_name``) are
  /// resolved against the attributes carried by the call node, falling back to
  /// the operator default when the call leaves the attribute unset.
  ///
  /// The expansion runs to a fixed point, so a function that itself calls
  /// another local function is fully inlined in a single pass, and it descends
  /// into nested subgraphs, whose bodies may call the enclosing local
  /// functions too. Local function definitions that are no longer referenced
  /// once every call site has been inlined are dropped, so a fully inlined
  /// model carries no leftover function. Functions with declared dimension ranges
  /// are not inlined, so their independently scoped constraints remain intact.
  ///
  /// The set of functions to inline is selected by ``(domain, name)`` pairs.
  /// A pair matches a local function when both its domain and name match; an
  /// empty domain matches every domain (all functions sharing the name) and an
  /// empty name matches every name (all functions in the domain), so an
  /// empty-empty pair matches every function. When both ``include`` and
  /// ``exclude`` are empty (the default) every local function is inlined. When
  /// ``include`` is non-empty only the functions matched by one of its pairs
  /// are inlined. When ``exclude`` is non-empty every local function except
  /// those matched by one of its pairs is inlined. Passing a non-empty
  /// ``include`` together with a non-empty ``exclude`` throws a ``BuilderError``.
  /// Range-bearing functions remain excluded even when selected explicitly.
  ///
  /// @param include ``(domain, name)`` pairs of the only functions to inline;
  ///                empty for all.
  /// @param exclude ``(domain, name)`` pairs of the functions to leave
  ///                untouched.
  /// @return The total number of call nodes that were inlined.
  std::size_t
  InlineLocalFunctions(const std::vector<std::pair<std::string, std::string>> &include = {},
                       const std::vector<std::pair<std::string, std::string>> &exclude = {});

  /// Folds constant subgraphs into initializers.
  ///
  /// A node is *constant* when every value it reads is constant (a graph
  /// initializer or, transitively, the output of an earlier constant node) and
  /// its operator is deterministic. Every such node is evaluated once through
  /// the process-wide runtime kernel registry
  /// (:cpp:func:`core::runtime::KernelDispatchTable`, populated by
  /// ``onnx_kernels``) on the CPU regardless of the builder's target device,
  /// and replaced by host initializers carrying its computed outputs. The
  /// freshly materialized constants let downstream nodes fold in the same pass.
  ///
  /// A node's outputs are classified by their inferred value tag. Outputs
  /// tagged ``"shape"`` (shape-carrying values, e.g. the output of
  /// :onnx:`Shape` or a :onnx:`Concat` of shapes) *must* be foldable: when no
  /// kernel is registered for such a node a :cpp:class:`BuilderError` is thrown.
  /// Every other constant node (``"weight"`` or untagged) is folded only when a
  /// kernel is available; otherwise it is left untouched, unless
  /// :cpp:member:`ConstantFoldingOptions::raise_on_missing_weight_kernel` asks
  /// for a :cpp:class:`BuilderError` instead.
  ///
  /// Folding is skipped for a node when it is listed in
  /// :cpp:member:`ConstantFoldingOptions::excluded_ops`, when any of its outputs
  /// would exceed :cpp:member:`ConstantFoldingOptions::max_element_count`
  /// elements, or when it carries a control-flow subgraph. A node whose output
  /// is a declared graph output is still folded: the computed constant is
  /// materialized as an initializer carrying that name, which remains a valid
  /// graph output. Setting :cpp:member:`ConstantFoldingOptions::enabled` to
  /// ``false`` turns the whole pass into a no-op.
  ///
  /// The pass is recursive: it descends into nested subgraphs and local
  /// functions to fold their own constants as well. Values a subgraph captures
  /// from the enclosing scope are not seeded as constants there, so a subgraph
  /// node reading such a capture is left untouched.
  ///
  /// @param options Folding options (enable flag, size threshold, op blacklist,
  ///                strictness for missing weight kernels).
  /// @return The total number of nodes folded away, including those folded in
  ///         nested subgraphs and local functions.
  std::size_t ConstantFold(const ConstantFoldingOptions &options = {});

  // ── Local functions / subgraphs ──────────────────────────────────────

  /// Returns the root builder that owns the resulting :cpp:class:`ModelProto`.
  GraphBuilder &ModelBuilder() noexcept {
    GraphBuilder *root = this;
    while (root->parent_ != nullptr)
      root = root->parent_;
    return *root;
  }
  const GraphBuilder &ModelBuilder() const noexcept {
    const GraphBuilder *root = this;
    while (root->parent_ != nullptr)
      root = root->parent_;
    return *root;
  }

  /// Returns whether the owning model's IR allows initializers outside the graph inputs.
  bool SupportsStandaloneInitializers() const noexcept;

  /// Creates and returns a nested builder for a local function named ``name``.
  /// The nested builder is appended to this builder's local function list;
  /// local functions are emitted into the produced :cpp:class:`ModelProto`.
  /// Calls through :cpp:func:`MakeNode` infer their outputs natively, including
  /// nested calls, from owned snapshots of the current function definitions.
  /// Throws when ``name`` is already used. Registered operators take precedence
  /// over matching normalized domain/name definitions, regardless of overload.
  GraphBuilder &MakeLocalFunction(const std::string &name, const std::string &domain = "");
  /// Creates a local function with an independent set of opset imports.
  GraphBuilder &MakeLocalFunction(const std::string &name, const std::string &domain,
                                  const std::unordered_map<std::string, int> &opsets);

  /// Creates a local function and imports its formal inputs, outputs, nodes,
  /// opsets, value information, and node metadata.
  GraphBuilder &MakeLocalFunction(const FunctionProto &function);

  /// Adds a function or reuses an identical definition with the same identity.
  /// Throws when that identity already names a different definition.
  /// Returns the retained (domain, name, overload).
  std::tuple<std::string, std::string, std::string>
  RegisterLocalFunction(const FunctionProto &function);

  /// Returns function definitions ordered with callees before their callers.
  ///
  /// Uses each function's own opset imports to distinguish local-function calls
  /// from registered operators. The builder is not modified.
  utils::RepeatedProtoField<FunctionProto>
  DependencyOrderFunctions(utils::RepeatedProtoField<FunctionProto> &&functions) const;

  /// Returns ``true`` when a local function named ``name`` exists.
  bool HasLocalFunction(const std::string &name) const {
    return FindNamedBuilder(local_functions_, name) != nullptr;
  }

  /// Returns whether an exact function identity is visible from this builder.
  bool HasLocalFunction(const std::string &name, const std::string &domain,
                        const std::string &overload = "") const;

  /// Returns the nested local-function builder named ``name``. Throws when it
  /// does not exist.
  GraphBuilder &LocalFunction(const std::string &name) {
    return NamedBuilderOrThrow(local_functions_, name, "local function");
  }
  const GraphBuilder &LocalFunction(const std::string &name) const {
    return NamedBuilderOrThrow(local_functions_, name, "local function");
  }

  /// Returns the retained child matching this exact identity, or nullptr if not found.
  std::shared_ptr<GraphBuilder> FindLocalFunction(const std::string &name,
                                                  const std::string &domain,
                                                  const std::string &overload = "") const;

  /// Returns the (domain, name, overload) keys of the direct children in declaration order.
  std::vector<std::tuple<std::string, std::string, std::string>> LocalFunctionKeys() const;

  /// Read-only access to the local function list, in declaration order.
  const std::vector<std::shared_ptr<GraphBuilder>> &LocalFunctions() const noexcept {
    return local_functions_;
  }

  /// Creates and returns a nested builder for a subgraph named ``name`` (used
  /// as the body of a control-flow node such as :onnx:`If`, :onnx:`Loop` or
  /// :onnx:`Scan`). The nested builder is appended to this builder's subgraph
  /// list. Throws when ``name`` is already used.
  GraphBuilder &MakeSubgraph(const std::string &name);

  /// Creates a named subgraph and imports its declarations, nodes and nested graphs.
  GraphBuilder &MakeSubgraph(const std::string &name, const GraphProto &graph);

  /// Returns ``true`` when a subgraph named ``name`` exists.
  bool HasSubgraph(const std::string &name) const {
    return FindNamedBuilder(subgraphs_, name) != nullptr;
  }

  /// Returns the nested subgraph builder named ``name``. Throws when it does
  /// not exist.
  GraphBuilder &Subgraph(const std::string &name) {
    return NamedBuilderOrThrow(subgraphs_, name, "subgraph");
  }
  const GraphBuilder &Subgraph(const std::string &name) const {
    return NamedBuilderOrThrow(subgraphs_, name, "subgraph");
  }

  /// Read-only access to the subgraph list, in declaration order.
  const std::vector<std::unique_ptr<GraphBuilder>> &Subgraphs() const noexcept {
    return subgraphs_;
  }

  // ── Queries ──────────────────────────────────────────────────────────

  /// Returns ``true`` when the shape of ``name`` has been inferred.
  bool HasShape(const std::string &name) const;

  /// Returns the inferred descriptor of ``name``. Throws when it is unknown.
  const SymTensor &GetShape(const std::string &name) const;

  /// Assembles (without finalising) the accumulated inputs, initializers,
  /// nodes and outputs into a :cpp:class:`GraphProto`.
  GraphProto BuildGraph() const;

  /// Applies ordered captured rewrites and returns a new, validated builder.
  /// Preserves the source builder, maintains dependency-consistent node order,
  /// and merges added functions and opset imports. Requires a root model builder.
  /// Checks both structural hashes and applies simultaneous node moves last.
  /// Reuses identical function definitions after builder normalization.
  /// Ignores conflicting local definitions whose normalized domain and name resolve
  /// to a registered operator in the model and every caller scope at the merged
  /// opsets, regardless of function overload. Explicit replacements are applied
  /// even if later imports make the local function body unused.
  /// Retains new declarations so nonempty node overloads still identify a local function.
  /// Throws on other conflicting definitions or calls incompatible with the merged
  /// definitions, even when a later edit would remove those calls.
  /// Throws before applying rewrites if reconstruction changes or loses an existing
  /// value tag, including tags in reconstructed nested builders.
  /// Matches functions across source scopes by domain, name and overload, preserving
  /// their original scope paths in diagnostics even when reconstruction hoists them.
  GraphBuilder ApplyRewritings(const RewritingProto &rewrites) const;
  /// Creates a hashed plan from manually assembled edits by validated replay.
  /// Requires an unhashed plan and preserves the source builder.
  RewritingProto CaptureRewritings(const RewritingProto &rewrites) const;
  /// Constructs and validates a forward delta to an independently produced model.
  /// Reads external payloads only when different references must be compared.
  RewritingProto DiffRewritings(const ModelProto &target, const std::string &base_dir = "",
                                const std::string &target_dir = "") const;
  /// Constructs the delta directly from a root builder, preserving both builders.
  RewritingProto DiffRewritings(const GraphBuilder &target, const std::string &base_dir = "",
                                const std::string &target_dir = "") const;
  /// Returns the combined positioned-node structural hash without reading weights.
  uint64_t RewritingHash() const;

  /// Reverses a complete captured plan atomically, without undoing canonical cleanup.
  /// Uses undo information retained only by the builder that ran GraphGraph::Optimize.
  /// Structural and declaration mutations invalidate this history, including in nested scopes.
  /// Moving the builder preserves its capture.
  /// Rejects missing history, changed plans and incompatible local edits.
  GraphBuilder UndoRewritings(const RewritingProto &rewrites) const;

  /// Adds an independently selectable plan against this canonical model.
  /// Rejects duplicate/empty names and non-root builders. Mutations invalidate plans.
  void AddRewriting(const std::string &name, const RewritingProto &rewrites);

  /// Returns the named plans retained from the canonical model.
  const ModelProto::rewritings_t &Rewritings() const noexcept { return rewritings_; }

  /// Applies exactly the requested variant to the canonical model.
  /// Throws on unknown names, invalid plans or unavailable operator implementations.
  /// The result carries no variants; the source builder remains unchanged.
  GraphBuilder ApplyRewritings(const std::string &name) const;

  /// Read-only access to the owned :cpp:class:`ComputeContext`.
  /// Shapes, tags and lifetimes are current during construction. Export computes
  /// peak-memory estimates, not the detailed memory timeline. Mutations discard profiles.
  const ComputeContext &Compute() const noexcept { return compute_; }

  /// Read-only access to the :cpp:class:`ShapesContext` holding the inferred
  /// descriptors computed so far.
  const ShapesContext &Shapes() const noexcept { return compute_.Shapes(); }

  /// Returns a comprehensive, human-readable description of the current content
  /// of the builder: its name, resolved opsets, inputs, initializers, nodes,
  /// outputs and nested local functions / subgraphs.
  std::string ToString() const;

  /// Logical target for pattern matching, constant folding and peak-memory analysis.
  void set_device(Device device);

  /// Copies per-scope devices and value placements from a builder with the same canonical nodes.
  /// Matches subgraphs by node references and exported functions by
  /// domain/name/overload. Validates matching scopes before changing devices.
  void CopyDeviceTargetsFrom(const GraphBuilder &source);
  Device device() const noexcept { return device_; }

  /// Returns whether a value has an explicit, inherited, or inferred placement.
  bool HasDevice(const std::string &name) const { return GetDevice(name) != Device::kUndefined; }
  /// Returns the placement of a value, or kUndefined if none is known.
  Device GetDevice(const std::string &name) const;
  /// Overrides placement for a named value. kUndefined removes the override.
  void SetDevice(const std::string &name, Device device);

  /// Returns whether the current scope has an explicit converter annotation.
  bool HasDeviceAnnotation(const std::string &name) const {
    return device_annotations_.contains(name);
  }
  /// Returns the local converter annotation, or kUndefined if absent.
  Device GetDeviceAnnotation(const std::string &name) const;
  /// Stores metadata without affecting placement or rewrites. kUndefined removes it.
  void SetDeviceAnnotation(const std::string &name, Device device);

  // ── Finalization ─────────────────────────────────────────────────────

  /// Returns the finalized :cpp:class:`GraphProto`.
  /// Validates dependencies and recomputes lifetime and memory metadata.
  /// Does not reorder nodes or perform optimization.
  GraphProto ToGraph();

  /// Returns the finalized graph wrapped in a :cpp:class:`ModelProto`.
  /// Exports local functions from the builder and its nested scopes.
  ///
  /// @param ir_version IR version to write; ``0`` selects the library default.
  ModelProto ToModel(int64_t ir_version = 0);

  /// Returns a standard ONNX model, rejecting structured extensions and named plans.
  ModelProto ToStandardModel(int64_t ir_version = 0);

  /// Returns the finalized nodes wrapped in a :cpp:class:`FunctionProto`.
  /// Materializes dense initializers as Constant nodes without changing the
  /// builder. Requires a default-domain opset; rejects overridable defaults
  /// and extended initializers, which a function cannot represent.
  /// When a schema is available, rejects initializer types unsupported by
  /// Constant at the selected opset rather than increasing the opset.
  ///
  /// @param domain Function domain.
  FunctionProto ToFunction(const std::string &domain = "");

  /// Collects referenced names not defined by graph inputs, dense, extended or
  /// sparse initializers, or node outputs into ``out``. Resolves nested-subgraph
  /// captures relative to this scope and propagates those still undefined here.
  void CollectImplicitInputs(std::unordered_set<std::string> &out) const;

private:
  void InvalidateRewritings();

  class AncestorRefreshGuard {
  public:
    explicit AncestorRefreshGuard(GraphBuilder &builder)
        : builder_(builder), ancestor_refresh_suppressed_(builder.ancestor_refresh_suppressed_) {
      builder_.ancestor_refresh_suppressed_ = true;
    }

    ~AncestorRefreshGuard() {
      builder_.ancestor_refresh_suppressed_ = ancestor_refresh_suppressed_;
    }

    AncestorRefreshGuard(const AncestorRefreshGuard &) = delete;
    AncestorRefreshGuard &operator=(const AncestorRefreshGuard &) = delete;

  private:
    GraphBuilder &builder_;
    bool ancestor_refresh_suppressed_;
  };

  // Clears removed_nodes and records local pre-pruning indices in ascending order.
  std::size_t RemoveUnusedNodesImpl(bool recursive,
                                    std::vector<std::size_t> *removed_nodes = nullptr,
                                    const std::unordered_set<std::string> &keep_names = {});
  void PruneValueInfos();
  std::size_t
  RemoveIdentityNodesImpl(bool recursive,
                          std::unordered_map<std::string, std::string> *applied_renames = nullptr,
                          const std::unordered_set<std::string> &keep_names = {});
  std::size_t
  RemoveDuplicateNodesImpl(bool recursive,
                           std::unordered_map<std::string, std::string> *applied_renames = nullptr,
                           const std::unordered_set<std::string> &keep_names = {});

  static bool IsShapeOrSizeNode(const NodeProto &node);
  // Moves the readers of an alias group (a value and the views sharing its
  // buffer, see compute::AliasParentMap) placed after the last node able to
  // overwrite the value in place right before that node, so the value can be
  // reused. Hoisted nodes are marked in ``is_relocatable``.
  void HoistAliasGroupReaders(std::vector<std::size_t> &order,
                              std::vector<bool> &is_relocatable) const;
  std::size_t MoveShapeAndSizeNodesImpl(bool recursive,
                                        std::vector<std::size_t> *node_order = nullptr,
                                        std::vector<bool> *relocatable_readers = nullptr);
  ModelProto RewritingReference() const;
  GraphBuilder ReplayRewritings(const RewritingProto &rewrites,
                                std::pair<uint64_t, uint64_t> *captured_hashes) const;
  void ApplyNodeMoves(const utils::RepeatedProtoField<MoveNodeProto> &moves);
  void ValidateNodeOrder(const std::vector<std::size_t> *order = nullptr) const;

  std::size_t ConstantFoldNodes(const ConstantFoldingOptions &options,
                                const std::unordered_set<std::string> &included_outputs);
  static TensorProto ProtoFromRuntimeTensor(const core::runtime::Tensor &tensor,
                                            const std::string &name,
                                            const TensorProto *shared_storage = nullptr);
  std::size_t ConstantFoldImpl(const ConstantFoldingOptions &options,
                               const std::unordered_set<std::string> *included_outputs);

  // Returns the schema history registered for ``op_type`` in ``normalised_domain``
  // (empty when none), populating the lookup table on first use. ``schema_lookup_``
  // is queried at most once per operator; results are grouped by domain so node
  // validation is a map lookup rather than a linear scan on every call.
  const std::vector<LightOpSchema> &DomainSchemas(const std::string &op_type,
                                                  const std::string &normalised_domain) const;

  std::vector<std::string> MakeNodeImpl(const std::string &op_type,
                                        const std::vector<std::string> &inputs,
                                        const std::vector<std::string> &outputs,
                                        const std::string &domain, const std::string &name,
                                        const utils::RepeatedProtoField<AttributeProto> &attributes,
                                        const std::string &overload, bool importing);

  void AddNodeName(const NodeProto &node);
  void RemoveNodeName(const NodeProto &node);
  void AssignNodeName(NodeProto &node);

  // Returns ``true`` when a shape function is registered for ``node``.
  bool ShapeFunctionAvailable(const NodeProto &node) const;

  // Returns the nested subgraph builders referenced by ``node`` through its
  // ``*_ref`` STRING / STRINGS attributes.
  std::vector<GraphBuilder *> ReferencedSubgraphs(const NodeProto &node) const;

  // Appends to ``refs`` the value names ``node`` depends on: its explicit
  // inputs plus the implicit inputs of any nested subgraph it references.
  void CollectNodeReferences(const NodeProto &node, std::vector<std::string> &refs) const;

  // Validates a view or a chart against the catalogue of this builder and the given initializers.
  void ValidateViewInitializer(
      const ExtendedInitializerProto &value,
      const utils::RepeatedProtoField<TensorProto> &initializers,
      const utils::RepeatedProtoField<ExtendedInitializerProto> &extended_initializers) const;

  // Appends a view or a chart without validating its content.
  const std::string &AppendViewInitializer(ExtendedInitializerProto &&value);

  // Rewrites node inputs that name a dropped initializer to the surviving name
  // given by ``rename`` (dropped name -> kept name). The rewrite descends into
  // nested subgraphs, whose bodies capture values from the enclosing scope.
  void RewriteInitializerReferences(const std::unordered_map<std::string, std::string> &rename);
  void RewriteCapturedReferences(const std::unordered_map<std::string, std::string> &rename);

  // Inlines every call (in this builder's nodes and, recursively, in its nested
  // subgraphs) to one of ``functions``, expanding matches to a fixed point.
  // Returns the number of call nodes inlined.
  using FunctionIdentifier = std::tuple<std::string, std::string, std::string>;
  static FunctionIdentifier MakeFunctionIdentifier(const std::string &domain,
                                                   const std::string &name,
                                                   const std::string &overload);
  std::size_t InlineFunctionCalls(const std::vector<GraphBuilder *> &functions,
                                  std::set<FunctionIdentifier> &expanded_functions);

  // Returns the function in ``functions`` called by ``node`` (its operator type
  // domain and overload match the function identity), or nullptr when none does.
  static GraphBuilder *FindCalledFunction(const std::vector<GraphBuilder *> &functions,
                                          const NodeProto &node);

  // Expands the body of ``function`` for the call ``call`` and appends the
  // renamed body nodes to ``out``. Function initializers and control-flow
  // subgraphs are cloned into this builder under fresh names.
  void AppendInlinedBody(GraphBuilder &function, const NodeProto &call,
                         utils::RepeatedProtoField<NodeProto> &out);

  // Counts, in this builder's nodes and recursively in its nested subgraphs,
  // the nodes that call the function identified by ``domain``, ``name`` and ``overload``.
  std::size_t CountFunctionCalls(const std::string &name, const std::string &domain,
                                 const std::string &overload) const;

  // Maps a cheap content hash to initializers visible in scope (pointers into
  // the owning builder's ``initializers_``). Collisions are resolved by an
  // exact field-by-field comparison. Used by RemoveDuplicateInitializers to
  // collapse duplicates across the enclosing graph and its subgraphs.
  using InitializerContentIndex = std::unordered_map<int64_t, std::vector<const TensorProto *>>;

  // Collapses duplicated initializers in this scope against ``inherited`` (the
  // initializers visible from enclosing graphs) and recurses into subgraphs
  // (passing down the augmented index) and local functions (with a fresh,
  // isolated index). Returns the number of initializers removed.
  std::size_t
  DeduplicateInitializers(const InitializerContentIndex &inherited, bool recursive,
                          std::unordered_map<std::string, std::string> *applied_renames = nullptr,
                          const std::vector<const EncodedValueProto *> &encoded_inherited = {},
                          const std::unordered_set<std::string> &keep_names = {});

  // Seeds the incremental annotation state (value tag + in-place-reuse
  // lifetime) for a declared graph input named ``name``.
  void SeedInputAnnotations(const std::string &name);

  // Seeds the owned ShapesContext with the descriptor of ``name``.
  void SeedShape(const std::string &name, SymTensor tensor);
  void SeedInheritedValue(const std::string &name);
  bool SyncInferredValuesFrom(const ShapesContext &source,
                              const std::unordered_set<std::string> &changed_captures,
                              bool clear_missing_outputs);
  bool SyncInferredSubgraphsFrom(std::size_t index, const ShapesContext &source,
                                 const std::unordered_set<std::string> &changed_captures,
                                 bool clear_missing_outputs = false);
  void RefreshInferredOutputTypes(const std::unordered_set<std::string> &changed_values);

  template <typename Tensor> const std::string &MakeInitializerImpl(Tensor &&tensor);

  enum class RefreshKind { kGraphMutation, kInputAnnotation, kNestedInputAnnotation };

  void SetStructTypes(const utils::RepeatedProtoField<StructTypeProto> &types);
  void RefreshAfterMutation(RefreshKind kind = RefreshKind::kGraphMutation);
  void RefreshAncestors(RefreshKind kind = RefreshKind::kGraphMutation);
  void RefreshLocalFunctionDefinition(GraphBuilder &function, bool merge_operator_schemas = false);
  void RefreshNestedDependency(GraphBuilder &child, bool propagate_to_parent = true,
                               RefreshKind kind = RefreshKind::kGraphMutation);
  bool RefreshOpsetVersion(const std::string &domain, int version,
                           const std::unordered_set<std::string> &inherited_values = {});
  void RefreshInputDependents(std::unordered_set<std::string> affected_values);
  bool RefreshDependentNodes(
      const std::function<bool(const NodeProto &, const std::unordered_set<std::string> &)>
          &is_affected,
      std::unordered_set<std::string> &affected_values, bool propagate_to_parent = true,
      std::vector<std::size_t> *refreshed_subgraph_nodes = nullptr,
      RefreshKind kind = RefreshKind::kGraphMutation);
  void RefreshAfterRewriting(const std::vector<std::size_t> &old_indices,
                             std::unordered_set<std::string> affected_values);
  void RebuildMetadata();
  void RebuildStructuredState(bool refresh_ancestors = true);
  void InferNodeDevices(const NodeProto &node, std::unordered_set<std::string> *changed = nullptr);
  void RefreshValueDevices(std::unordered_set<std::string> changed);
  void RestoreValueDevices(const std::unordered_map<std::string, Device> &devices);
  bool HasDeviceOverride(const std::string &name) const;
  bool CanRewriteValueReferences(const std::string &source, const std::string &target) const;
  GraphProto BuildGraphImpl(bool validate_persistent_bindings,
                            bool share_initializers = false) const;
  void ValidateSubgraphOutput(const std::string &name) const;
  std::size_t DeduplicateEncodedInitializers(std::vector<const EncodedValueProto *> &index,
                                             std::unordered_map<std::string, std::string> &rename,
                                             const std::unordered_set<std::string> &keep_names);

  // Imports ``graph`` by replaying its inputs, initializers, nodes and outputs.
  void ImportGraph(const GraphProto &graph);

  // Imports ``function`` by replaying its body nodes and formal inputs/outputs.
  void ImportFunction(const FunctionProto &function);
  GraphBuilder &ImportLocalFunction(const FunctionProto &function) {
    return ImportLocalFunction(function, opsets_);
  }
  GraphBuilder &ImportLocalFunction(const FunctionProto &function,
                                    const std::unordered_map<std::string, int> &base_opsets);

  // Rebuilds owned definitions on demand for function calls and graph-valued
  // inference, including direct optimizer edits to nested builders. Ordinary
  // operators do not refresh. Copied contexts retain their owned snapshots.
  void RefreshLocalFunctions();
  void ShareSubgraphDimensionNames(const ShapesContext &parent);

  // Builds a function without running inference on its unspecialized body.
  FunctionProto BuildFunction(const std::string &domain,
                              bool include_initializer_constants = true) const;
  void ValidateInitializerConstants() const;
  void PrependInitializerConstants(FunctionProto &function) const;
  FunctionProto ExportFunction(const std::string &domain, bool model_scoped);

  void ApplyRewriting(const LocalRewritingProto &rewrite,
                      const utils::RepeatedProtoField<FunctionProto> &functions);
  // Returns an empty permutation when no insertion is necessary. Otherwise
  // inserts new producers before consumers, delaying affected consumers only
  // when the producers' own dependencies prevent an earlier insertion.
  static std::vector<std::size_t>
  InsertNodesInDependencyOrder(const utils::RepeatedProtoField<NodeProto> &nodes,
                               const std::unordered_set<std::string> &available,
                               const std::vector<std::vector<std::string>> &references,
                               const std::vector<bool> &added);
  static std::vector<std::size_t>
  TopologicalNodeOrder(const utils::RepeatedProtoField<NodeProto> &nodes,
                       const std::unordered_set<std::string> &available,
                       const std::vector<std::vector<std::string>> &references);

  // Converts node attributes from proto form to builder form: GRAPH/GRAPHS
  // attributes become ``*_ref`` STRING/STRINGS attributes that reference nested
  // subgraph builders.
  utils::RepeatedProtoField<AttributeProto>
  ImportAttributes(const NodeProto &node,
                   const std::unordered_set<std::string> &excluded_inherited_names = {});

  // Materializes ``*_ref`` STRING/STRINGS attributes in ``node`` back to
  // GRAPH/GRAPHS attributes from the referenced nested builders.
  void MaterializeGraphReferences(NodeProto &node, bool share_initializers = false) const;
  compute::NodeMaterializerFn MemoryNodeMaterializer() const;

  // Returns ``true`` when ``name`` ends with ``"_ref"``.
  static bool HasGraphReferenceSuffix(const std::string &name);

  // Recognizes internal references, excluding declared semantic attributes.
  bool IsGraphReference(const NodeProto &node, const AttributeProto &attribute) const;
  bool IsDeclaredAttribute(const NodeProto &node, const std::string &name) const;
  std::string GraphAttributeName(const AttributeProto &attribute) const;

  // Returns ``true`` when ``node`` carries a control-flow subgraph, either
  // inline (GRAPH / GRAPHS attribute) or through a builder ``*_ref`` reference.
  bool NodeCarriesSubgraph(const NodeProto &node) const;

  // Writes the already inferred shapes, types, and metadata into ``graph``.
  template <typename Proto> void Finalize(Proto &graph);

  // Returns the nested builder named ``name`` in ``builders`` or nullptr.
  template <typename BuilderPtr>
  static GraphBuilder *FindNamedBuilder(const std::vector<BuilderPtr> &builders,
                                        const std::string &name) {
    for (const auto &builder : builders) {
      if (builder->name() == name)
        return builder.get();
    }
    return nullptr;
  }

  // Returns the nested builder named ``name`` in ``builders`` or throws a
  // BuilderError mentioning ``kind`` (e.g. "subgraph") when it is absent.
  template <typename BuilderPtr>
  static GraphBuilder &NamedBuilderOrThrow(const std::vector<BuilderPtr> &builders,
                                           const std::string &name, const char *kind) {
    GraphBuilder *found = FindNamedBuilder(builders, name);
    if (found == nullptr)
      throw BuilderError("GraphBuilder: no " + std::string(kind) + " named '" + name + "'.");
    return *found;
  }

  std::string name_;
  bool is_local_function_ = false;
  std::string function_domain_;
  std::vector<std::string> function_attributes_;
  utils::RepeatedProtoField<AttributeProto> function_attribute_protos_;
  utils::RepeatedProtoField<StringStringEntryProto> metadata_;
  std::optional<std::string> doc_string_;
  GraphBuilder *parent_ = nullptr;
  SchemaLookupFn schema_lookup_;
  std::vector<LightOpSchema> local_schemas_;
  // Lazily-built lookup table: op_type -> normalised domain -> schema history.
  mutable std::unordered_map<std::string,
                             std::unordered_map<std::string, std::vector<LightOpSchema>>>
      schema_table_;
  ComputeContext compute_{ComputeContext::MemoryProfiling::kExplicit};
  utils::RepeatedProtoField<ValueInfoProto> inputs_;
  utils::RepeatedProtoField<ValueInfoProto> outputs_;
  utils::RepeatedProtoField<ValueInfoProto> value_infos_;
  utils::RepeatedProtoField<NodeProto> nodes_;
  utils::RepeatedProtoField<TensorProto> initializers_;
  utils::RepeatedProtoField<ExtendedInitializerProto> extended_initializers_;
  ModelProto model_template_;
  ModelProto::rewritings_t rewritings_;
  std::shared_ptr<const detail::RewritingUndoState> rewriting_undo_;
  GraphProto graph_template_;
  FunctionProto function_template_;
  struct ImportedFunctionDefinition {
    FunctionProto original;
    FunctionProto rebuilt;
  };
  std::optional<ImportedFunctionDefinition> imported_function_definition_;
  std::vector<std::shared_ptr<GraphBuilder>> local_functions_;
  std::vector<std::unique_ptr<GraphBuilder>> subgraphs_;
  std::unordered_set<std::string> names_;
  std::unordered_set<std::string> inherited_names_;
  std::unordered_set<std::string> generation_reserved_names_;
  std::unordered_set<std::string> node_names_;
  std::vector<std::string> name_prefixes_;
  // Explicit imports selected by the caller or read from an existing proto.
  std::unordered_map<std::string, int> opsets_;
  Device device_ = Device::kUndefined;
  std::unordered_map<std::string, Device> declared_devices_;
  std::unordered_map<std::string, Device> inferred_devices_;
  std::unordered_map<std::string, Device> device_annotations_;
  std::uint64_t auto_counter_ = 0;
  std::uint64_t node_name_counter_ = 0;
  bool ancestor_refresh_suppressed_ = false;
};

} // namespace ONNX_LIGHT_NAMESPACE::core::builder
