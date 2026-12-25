// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/task_completion.h"
#include "onnx_core/runtime/tuning/cpu_executor.h"
#include "onnx_core/runtime/tuning/kernel_tuning.h"
#include "onnx_core/runtime/tuning/parallel_region_collector.h"
#include "onnx_core/runtime/tuning/runtime_parameters.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_proto/onnx.h"

#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

/**
 * @file runtime_session.h
 * @brief Declares :cpp:class:`RuntimeSession`, a reusable execution session
 *        that separates kernel initialization from execution.
 *
 * :cpp:class:`RuntimeSession` binds a precomputed :cpp:class:`ExecutionPlan`
 * (which already carries the node list it drives) and, on its first
 * :cpp:func:`Run`, resolves every executed node's kernel once against the
 * supplied :cpp:class:`RuntimeContext`; subsequent runs reuse the cached
 * kernels. Every entry point that runs a node list — model callers (via
 * :cpp:func:`RegisterModelFunctions` followed by their own
 * :cpp:class:`RuntimeSession`), :cpp:class:`SubgraphSession`, the model-local
 * function call helper, and the ``If`` / ``Loop`` / ``Scan`` control-flow
 * kernels — uses one of these sessions over the graph's or function's
 * :cpp:class:`ExecutionPlan`.
 */

namespace ONNX_LIGHT_NAMESPACE::core {
namespace builder {
struct ModelOptimizationOptions;
}
namespace schema {
class LightOpSchema;
}
namespace shapes {
// Forward declaration: VerifyDeclaredShape threads a ShapesContext (defined
// in onnx_core/shapes/shapes_context.h) through SymShape::FitsConcreteShape
// to bind symbolic dimensions to their concrete values during a run.
class ShapesContext;
} // namespace shapes
namespace runtime {
class PersistentValueState;

class ValueStore;

/// Backend-owned fence for work submitted by one node.
class RuntimeCompletion {
public:
  virtual ~RuntimeCompletion() = default;
  /// May be called repeatedly. Returns only once the work can no longer access
  /// its buffers, even on failure.
  /// Returns the original exception on failure, or an empty pointer on success.
  virtual std::exception_ptr Wait() noexcept = 0;
};

/// Invocation-scoped access to prepared nodes, on the calling thread only.
class RuntimeDispatch {
public:
  /// Runs the supplied kernel exactly once, inline on the calling thread.
  /// Before calling it, waits for the supplied producer fences or installs equivalent
  /// device-side waits for a kernel that only accesses pending data on that device.
  /// The fences and kernel callback are borrowed only during submission.
  /// Returns a fence covering all submitted work, or null if already complete.
  /// If submission throws, it must first drain any work it submitted.
  using Submit = std::function<std::unique_ptr<RuntimeCompletion>(
      std::span<RuntimeCompletion *const>, const std::function<void()> &)>;

  /// Returns whether an undispatched node has all its producers submitted.
  /// Their bytes may still be in flight.
  virtual bool CanDispatch(size_t index) const noexcept = 0;
  /// Dispatches a node by plan index. Without a submitter, waits for producers on
  /// the host and runs a synchronous kernel. Never retains the submitter.
  virtual void Dispatch(size_t index, const Submit &submit = {}) = 0;

protected:
  ~RuntimeDispatch() = default;
};

/// Schedules every plan node exactly once. Does not retain the plan, dispatch
/// interface, or submission callbacks beyond the call.
using RuntimeExecutor = std::function<void(const ExecutionPlan &, RuntimeDispatch &)>;

/**
 * Construction-time settings for :cpp:class:`RuntimeSession`.
 *
 * Sessions are intended to be built once and reused, so these values stay
 * fixed for the session's lifetime.
 */
struct RuntimeSessionOptions {
  RuntimeParameters parameters = {};
  /// Requested CPU execution policy. When empty, the session derives its
  /// policy from :cpp:var:`RuntimeParameters::num_threads` and leaves worker
  /// placement to the operating system
  /// (:cpp:enumerator:`CpuAffinityPolicy::kNone`), matching ONNX Runtime's
  /// default. A caller that wants pinned workers, another spin policy, or
  /// nested parallelism supplies the policy explicitly.
  std::optional<CpuExecutionPolicy> cpu_execution = std::nullopt;
  /// Enables optional executor dispatch counters for inspection.
  bool cpu_execution_counters = false;
  /// Optional bounded collector retained and installed for every session run.
  std::shared_ptr<ParallelRegionCollector> parallel_region_collector = nullptr;
  int verbose = 0;
  bool check_shapes = false;
  /// When ``false`` (the default), :cpp:func:`RuntimeSession::Run` verifies
  /// that every allocator-backed output a node produces is owned by the
  /// session's unique allocator, rejecting a kernel that allocates its output
  /// from a different allocator (or from none at all). When ``true``, that
  /// check is skipped so a kernel may legitimately return an output allocated
  /// outside the common allocator. Device residency checks remain enabled.
  bool allow_external_output_allocators = false;
  /// Initial capacity along a kernel's append axis for contiguous persistent tensors.
  /// Zero disables append reservations; kernels use their ordinary allocation path.
  size_t persistent_tensor_initial_capacity = 32;
  /// Static preparation store shared with nested graph and model-local function sessions.
  /// When omitted, construction creates a private store independent of runtime contexts.
  /// Supplying an owner explicitly shares preparations and their allocation accounting.
  /// Runs of sessions sharing one store must be serialized.
  std::shared_ptr<ValueStore> value_store = nullptr;
  /// Immutable names inherited from a caller after binding function inputs.
  std::unordered_set<std::string> immutable_inputs = {};
  /// Transfers initializer payloads to preparations. The supplied model must not be reused.
  bool consume_initializers = false;
  /// Selects the node order for the root graph or directly supplied function at construction.
  /// Empty uses serialized order. Control-flow bodies and called functions use the default
  /// order in their own sessions. Custom plans are owned by the session, not the context cache.
  ExecutionPlanner execution_planner = {};
  /// Schedules prepared nodes at run time. Empty uses sequential plan replay.
  RuntimeExecutor execution_executor = {};
};

/** Reports the one-time kernel tuning work performed by a runtime session. */
struct KernelTuningResolutionStatistics {
  /// Time spent capturing the immutable registry generation.
  uint64_t snapshot_duration_ns = 0;
  /// Time spent resolving execution-specific profiles from that generation.
  uint64_t resolution_duration_ns = 0;
  /// Number of kernels that exposed a defined tuning key.
  size_t tunable_kernels = 0;
  /// Number of tunable kernels for which registered parameters were found.
  size_t resolved_profiles = 0;

  /// Returns the measured cold tuning duration.
  uint64_t TotalDurationNs() const noexcept {
    return snapshot_duration_ns + resolution_duration_ns;
  }

  bool operator==(const KernelTuningResolutionStatistics &) const = default;
};

/**
 * A reusable execution session that binds a precomputed
 * :cpp:class:`ExecutionPlan` and separates the runtime lifecycle into three
 * explicit phases:
 *
 *  1. **Construction** — the session records the ``plan`` it will drive. The
 *     node list is recovered from :cpp:func:`ExecutionPlan::nodes`, so the
 *     session no longer needs the nodes (nor a :cpp:class:`RuntimeContext`)
 *     passed separately.
 *  2. **Kernel initialization** — the first :cpp:func:`Run` resolves the
 *     kernel for every node the plan executes once (against the session's
 *     model-local functions, explicit context-local functions, control-flow
 *     handlers, context-local and global custom kernels, then the static
 *     :cpp:func:`KernelDispatchTable` of the supplied
 *     :cpp:class:`RuntimeContext`), builds the resulting per-node kernel
 *     instance, and caches it. Any unsupported operator is rejected here
 *     rather than mid-run. It also records the external inputs the scheduled
 *     nodes read (:cpp:func:`required_inputs`) so :cpp:func:`Run` can verify
 *     they are supplied before executing.
 *  3. **Execution** — :cpp:func:`Run` replays the plan, invoking each
 *     pre-resolved kernel instance and releasing intermediates as scheduled. It
 *     may be called more than once (e.g. to re-run the same graph with fresh
 *     inputs) without redoing the per-node dispatch lookup or re-constructing
 *     the concrete per-node kernel objects.
 *
 * Global and context-local factories (including adapted callbacks) follow
 * this same lifecycle. Registration replacement or removal only affects
 * future resolutions, including child sessions not yet initialized. A new
 * input shape does not change kernel identity: the existing kernel adapts
 * its internal plan/workspace or explicitly rejects an unsupported change.
 * The original graph/model and its nodes and functions must remain alive and
 * unchanged until the session and its kernels are destroyed; adapters do not copy or
 * serialize nodes. Factories must return independent mutable kernel state
 * for each resolution. Independent sessions and contexts may run concurrently
 * with thread-safe user callbacks and immutable shared parameters, but runs
 * on the same session/context must be serialized by the caller. Sessions
 * explicitly sharing a ValueStore must also serialize their runs.
 *
 * This mirrors how an inference runtime prepares an executable graph once and
 * then runs it repeatedly. Every caller that needs to run a node list builds
 * one of these sessions over the list's :cpp:class:`ExecutionPlan` and calls
 * :cpp:func:`Run` on it.
 */
class RuntimeSession {
public:
  using SchemaLookup = std::function<std::vector<schema::LightOpSchema>(const std::string &)>;

  struct PreparedModel {
    /// Null when execution can use the original model without changes.
    std::unique_ptr<ModelProto> model;
    std::vector<std::string> rewriting_names;
  };

  /// Selects a named rewriting before optimization, without modifying the source model.
  /// The resulting model can be used by both inference and generation.
  static PreparedModel PrepareModel(const ModelProto &model,
                                    const std::optional<std::string> &rewriting = std::nullopt,
                                    const builder::ModelOptimizationOptions *optimize = nullptr,
                                    const SchemaLookup &schema_lookup = {});

  /**
   * Builds a session over an :cpp:class:`ExecutionPlan` the session owns,
   * constructed from ``model``'s graph (:cpp:func:`ModelProto::graph`). Use
   * this when no precomputed plan is available: the session builds and owns
   * the plan itself, so a caller can create a runnable session from a model
   * alone (without first building an :cpp:class:`ExecutionPlan`). Kernel
   * resolution is still deferred to the first :cpp:func:`Run`. Kernel opsets
   * come from ``model.opset_import``; missing domains, duplicate imports,
   * unsupported versions, and conflicting legacy context opsets are rejected.
   *
   * @param model Model whose graph drives execution. The model (and the graph
   *              it owns) must remain immutable and outlive the session and
   *              its initializer views. The plan and directly usable initializer
   *              payloads borrow the model's storage.
   * @param verbose Verbosity level used by :cpp:func:`Run` for its progress
   *                lines. ``0`` (the default) leaves verbosity to the
   *                :cpp:class:`RuntimeContext`.
   */
  explicit RuntimeSession(const ModelProto &model, int verbose = 0);
  RuntimeSession(const ModelProto &model, RuntimeSessionOptions options);
  RuntimeSession(ModelProto &model, RuntimeSessionOptions options);
  /// Builds a session that owns the named variant; the source model need not outlive it.
  RuntimeSession(const ModelProto &model, const std::string &rewriting,
                 RuntimeSessionOptions options, const SchemaLookup &schema_lookup = {});
  RuntimeSession(const GraphProto &graph, RuntimeSessionOptions options);

  /**
   * Builds a session over ``plan``. Kernel resolution is deferred to the first
   * :cpp:func:`Run` (which supplies the :cpp:class:`RuntimeContext` the
   * kernels are resolved against). A standalone plan (or bare graph) uses the caller's legacy
   * :cpp:func:`RuntimeContext::kernel_ctx` opset. Nested sessions inherit the
   * active model/function imports instead.
   *
   * @param plan Precomputed execution / release schedule. Its node list
   *             (:cpp:func:`ExecutionPlan::nodes`) drives execution. The plan
   *             (and the graph / function it was built from) must outlive the
   *             session.
   * @param verbose Verbosity level used by :cpp:func:`Run` for its progress
   *                lines. ``0`` (the default) leaves verbosity to the
   *                :cpp:class:`RuntimeContext`.
   */
  explicit RuntimeSession(const ExecutionPlan &plan, int verbose = 0);
  RuntimeSession(const ExecutionPlan &plan, RuntimeSessionOptions options);
  /// Builds a session over a function with its own opset imports.
  explicit RuntimeSession(const FunctionProto &function, RuntimeSessionOptions options = {});
  /// Builds a nested function session. An empty function import list inherits
  /// ``inherited_opset_imports`` without copying it. ``model_functions`` borrows
  /// the enclosing model session's lookup for nested calls.
  RuntimeSession(const FunctionProto &function, const OpsetImports *inherited_opset_imports,
                 RuntimeSessionOptions options = {}, const FunctionMap *model_functions = nullptr);
  /// Builds a session owning graph-declared persistent values initialized from ``initial``.
  RuntimeSession(const ModelProto &model, RuntimeValueMap initial,
                 RuntimeSessionOptions options = {});
  ~RuntimeSession();

  // A session caches one owning ``std::unique_ptr<KernelBase>`` per node (see
  // :cpp:member:`kernels_`), so it is move-only. It is always created in place
  // (by value inside :cpp:class:`SubgraphSession`, or via ``std::make_shared``)
  // and never copied; deleting the copy operations keeps that explicit and lets
  // the Python binding treat it as a non-copyable type.
  RuntimeSession(const RuntimeSession &) = delete;
  RuntimeSession &operator=(const RuntimeSession &) = delete;

  /**
   * Executes the plan once against ``rt``: on the first call it resolves and
   * caches the kernel for every scheduled node (rejecting unsupported
   * operators) and records the external inputs those nodes read; every call
   * then verifies ``rt`` supplies each of those required inputs and runs each
   * scheduled node using its resolved kernel. When
   * :cpp:func:`RuntimeContext::release_intermediates` is enabled on ``rt``,
   * it additionally frees each intermediate whose last reference has been
   * reached, as scheduled by the plan; when disabled, every intermediate the
   * plan would have released instead stays observable in ``rt`` after
   * ``Run`` returns. Safe to call repeatedly on the same session.
   *
   * The allocator attached to ``rt`` (:cpp:func:`RuntimeContext::allocator`)
   * is captured once, on the first call, as the session's unique allocator.
   * After each scheduled node executes, every tensor it produced that is
   * allocator-backed (:cpp:func:`Tensor::has_allocation`) is verified to be
   * owned by that same allocator, catching kernels that allocate their output
   * from the wrong allocator (or from none at all). This verification is
   * skipped when :cpp:func:`allow_external_output_allocators` is enabled, so a
   * kernel may legitimately return an output allocated outside the common
   * allocator.
   *
   * @param rt In/out runtime context used both to resolve the kernels
   *           (function registry / custom kernels) and to exchange tensors.
   *
   * @throws std::invalid_argument if the plan references an out-of-range node
   *         index, if any executed node cannot be dispatched, if ``rt`` does
   *         not define one of the plan's required external inputs, or if a
   *         node produces an output tensor backed by an allocator other than
   *         the session's.
   */
  void Run(RuntimeContext &rt);

  /// Resolves an external feed or fetch name against this session's invocation slots.
  uint32_t FindInvocationSlot(RuntimeContext &rt, std::string_view name);

  /// Returns additional memory for a resolved node's implementation.
  /// Requires Prepare, DeclarePreparations or Run first. Later global or local
  /// registration changes do not affect this estimate. Uses the resolution device.
  /// This per-node estimate does not include nested graphs, persistent preparations,
  /// declared inputs/outputs, or runtime overhead, and is not a session admission bound.
  shapes::PeakMemoryEstimate
  ComputePeakMemory(size_t node_index, const std::vector<symbolic::SymShape> &input_shapes) const;

  /// Resolves and tunes kernels and declares work without seeding or reading payloads.
  void DeclarePreparations(RuntimeContext &rt);
  /// Seeds available initializers, including eligible literal Constant nodes, and completes
  /// ready work without running inference.
  void Prepare(RuntimeContext &rt);
  /// Drains ready work within a peak-byte budget. Graph initializer inputs must be
  /// supplied by the caller; folded Constant inputs are seeded for the call.
  /// Calls on this session and sessions sharing its store must be serialized.
  void ExecutePreparations(RuntimeContext &rt,
                           size_t memory_limit = std::numeric_limits<size_t>::max());
  /// Revisits only consumers of changed sources and newly satisfied dependencies.
  /// Source names are scheduling hints; availability and provenance are still checked.
  void ExecutePreparations(RuntimeContext &rt, size_t memory_limit,
                           std::span<const std::string> changed_sources);
  /// Returns whether a resolved output is supplied by a folded Constant.
  bool IsConstantInitializer(const std::string &name) const {
    return constant_initializer_indices_.contains(name);
  }
  /// Returns the number of pending declarations inspected for readiness.
  size_t preparation_readiness_checks() const noexcept { return preparation_readiness_checks_; }
  /// Returns deferred declarations, including unavailable sources and budget-limited work.
  std::vector<KernelPreparationInfo> pending_preparations() const;
  /// Estimates one declaration's peak bytes while retaining its callables in this session.
  KernelPreparationMemory EstimatePreparationMemory(const RuntimeContext &rt,
                                                    size_t preparation_index) const;
  /// Returns the peak admitted store, source and work bytes of executed preparations.
  size_t preparation_peak_bytes() const noexcept { return preparation_peak_bytes_; }

  /**
   * Runs in the supplied context and commits persistent feedback only on success.
   *
   * The session owns its persistent state. Current feeds name
   * whole graph inputs and cannot override retained inputs. Repeated calls reuse
   * this session's kernels and the supplied context's allocators directly.
   * Bound inputs and exported outputs are removed from the context on return,
   * including on failure; unrelated values and recorded events are preserved.
   *
   * An optional pending completion is a single-use cancellation/publication gate.
   * Cancellation before publication leaves the retained values unchanged.
   */
  RuntimeValueMap Run(RuntimeContext &rt, const RuntimeValueMap &feeds,
                      const TaskCompletion *completion = nullptr);
  /// Replaces persistent values to start a new sequence, retaining cached kernels.
  void Reset(RuntimeValueMap initial);
  /// Returns the session-owned persistent state; rejects stateless sessions.
  PersistentValueState &persistent_state();
  const PersistentValueState &persistent_state() const;

  /// Model-independent execution parameters (e.g. the requested degree of
  /// parallelism, :cpp:var:`RuntimeParameters::num_threads`) applied to the
  /// nodes this session runs.
  const RuntimeParameters &parameters() const noexcept { return parameters_; }

  /// Returns the CPU execution policy this session requests, either the one
  /// supplied at construction or the one derived from
  /// :cpp:func:`parameters`.
  const CpuExecutionPolicy &cpu_execution_policy() const noexcept { return cpu_execution_; }

  /// Returns the shared CPU executor this session leases, acquiring it from
  /// :cpp:func:`GlobalCpuExecutorRegistry` on first use. Sessions whose
  /// resolved policies are compatible share one executor; incompatible
  /// policies get distinct pools. :cpp:func:`Run` installs it on the calling
  /// thread so every parallel region a kernel launches uses exactly these
  /// participants. Like the rest of the session state, the first acquisition
  /// is not synchronized: a session is prepared and run by one thread at a
  /// time, while distinct sessions may run concurrently on a shared executor.
  ///
  /// Returns:
  ///   The leased executor, never null.
  const std::shared_ptr<CpuExecutor> &cpu_executor();

  /// Returns whether the CPU execution policy was supplied by the caller
  /// rather than derived from :cpp:func:`parameters`. A session with a derived
  /// policy that runs inside another session's run (a subgraph, a model-local
  /// function, or any nested session) reuses the executor already installed on
  /// the :cpp:class:`RuntimeContext` instead of leasing a second pool.
  bool has_explicit_cpu_execution_policy() const noexcept { return cpu_execution_explicit_; }

  /// Verbosity level requested for :cpp:func:`Run`. When non-zero, it overrides
  /// :cpp:func:`RuntimeContext::verbose` for this session's progress lines
  /// without mutating the context itself.
  int verbose() const noexcept { return verbose_; }

  /// Returns the external input names the scheduled nodes read (the inputs that
  /// must be present in the :cpp:class:`RuntimeContext` before :cpp:func:`Run`).
  /// Populated during kernel initialization; empty until the first
  /// :cpp:func:`Run`.
  const std::vector<std::string> &required_inputs() const noexcept { return required_inputs_; }

  /// Returns the normalized ``"<domain>:<op_type>"`` identifiers of the kernels
  /// resolved by this session, in execution order. Repeated operators are
  /// preserved because each node owns a distinct kernel instance. The list is
  /// empty until the first :cpp:func:`Run` initializes the kernels.
  std::vector<std::string> used_kernels() const;

  /// Returns the immutable tuning-registry generation captured while kernels
  /// were initialized, or ``0`` before the first :cpp:func:`Run`.
  uint64_t tuning_generation() const noexcept {
    return tuning_snapshot_.has_value() ? tuning_snapshot_->generation() : 0;
  }

  /// Returns the cold tuning work recorded during first-run kernel initialization.
  const KernelTuningResolutionStatistics &tuning_resolution_statistics() const noexcept {
    return tuning_resolution_statistics_;
  }

  /// Returns live allocation bytes in this session's static preparation store,
  /// including nested sessions and any other sessions explicitly sharing it.
  /// Includes allocated but unpublished values; excludes execution/I/O arenas,
  /// dynamic prepared-object residency, and retained free-buffer capacity.
  size_t prepared_bytes() const noexcept;

  /// Returns the non-null static preparation store fixed at construction.
  /// Kernels publish during initialization and use stable slots during replay.
  /// This is not the invocation value directory.
  ValueStore &value_store() noexcept { return *value_store_; }
  const ValueStore &value_store() const noexcept { return *value_store_; }

  /// Returns the owner to share explicitly with another session or nested kernel.
  const std::shared_ptr<ValueStore> &value_store_owner() noexcept { return value_store_; }
  /// Returns a read-only shared owner without permitting preparation mutation.
  std::shared_ptr<const ValueStore> value_store_owner() const noexcept { return value_store_; }

  /// Enables or disables concrete-shape validation. When enabled, :cpp:func:`Run`
  /// checks that the concrete shape of every tensor carrying a declared
  /// (possibly symbolic) shape — the graph inputs, outputs and ``value_info``
  /// recorded by :cpp:func:`SetDeclaredShapes` — is consistent with that
  /// declaration: a concrete ``dim_value`` must match exactly, and every
  /// symbolic ``dim_param`` must resolve to the same concrete value everywhere
  /// it appears during a single :cpp:func:`Run`. Disabled by default so the hot
  /// path stays free of the extra checks. Declared shapes are populated
  /// automatically when the session is built from a :cpp:class:`ModelProto`; a
  /// session built from an :cpp:class:`ExecutionPlan` alone must call
  /// :cpp:func:`SetDeclaredShapes` for the check to have anything to validate.
  bool check_shapes() const noexcept { return check_shapes_; }

  /// When ``true``, :cpp:func:`Run` does not require a node's allocator-backed
  /// outputs to be owned by the session's unique allocator, so a kernel may
  /// return an output allocated outside the common allocator. When ``false``
  /// (the default), such an output is rejected. See
  /// :cpp:member:`RuntimeSessionOptions::allow_external_output_allocators`.
  bool allow_external_output_allocators() const noexcept {
    return allow_external_output_allocators_;
  }

  /// Returns the optional collector retained by this session.
  const std::shared_ptr<ParallelRegionCollector> &parallel_region_collector() const noexcept {
    return parallel_region_collector_;
  }

  /// Returns an owning profiling snapshot, or an empty report when profiling is disabled.
  ParallelRegionReport parallel_region_report() const {
    return parallel_region_collector_ != nullptr ? parallel_region_collector_->Report()
                                                 : ParallelRegionReport{};
  }

  /// Records the declared tensor element types and (possibly symbolic) shapes
  /// carried by ``graph``'s inputs, outputs and ``value_info``. Element types
  /// are used to resolve tuning keys for inputs not yet produced; shapes are
  /// used by :cpp:func:`Run` when :cpp:func:`check_shapes` is enabled. Only
  /// tensor-typed values are recorded. Calling this replaces any previously
  /// recorded declarations for the listed names. ``graph`` is read but not
  /// retained, so it need not outlive the session.
  void SetDeclaredShapes(const GraphProto &graph);

  /// Records ``graph`` as the source of read-only initializer views. A
  /// session built from a model or graph calls this automatically; callers
  /// constructing a session from an :cpp:class:`ExecutionPlan` may call it once
  /// before the first :cpp:func:`Run`. The graph and its backing storage must
  /// remain immutable and outlive the session and its initializer views.
  void SetInitializers(const GraphProto &graph);
  /// Grants exclusive payload ownership before initialization. Metadata remains available;
  /// successfully replaced single-consumer raw payloads are removed from graph and context.
  /// The caller must not reuse/share the model or construct new sessions from it afterward.
  void SetConsumableInitializers(GraphProto &graph);
  size_t consumed_initializer_bytes() const noexcept { return consumed_initializer_bytes_; }

  /**
   * Returns the list of input names referenced by ``nodes`` that are not
   * produced as outputs by any node in the same list — i.e. the external
   * dependencies of the node set. Subgraph attributes (``GRAPH`` / ``GRAPHS``)
   * are inspected recursively. The returned list preserves first-seen order
   * and contains no duplicates; empty input names are skipped.
   */
  static std::vector<std::string>
  CollectExternalInputs(const utils::RepeatedProtoField<NodeProto> &nodes);

  /**
   * Returns the full list of tensor / sequence names a single ``node`` depends
   * on at runtime: the names referenced by ``node.input()`` (skipping empty
   * optional-input slots) plus every external input of the subgraph attributes
   * (``GRAPH`` / ``GRAPHS``) attached to ``node``. The returned list preserves
   * first-seen order and contains no duplicates.
   */
  static std::vector<std::string> CollectNodeInputs(const NodeProto &node);

  /// Routes the producers of the declared outputs of a nested session flagged in
  /// ``io_outputs`` (indexed like the graph or function outputs) to the caller's
  /// I/O allocator on later runs, so a control-flow or function-call kernel can
  /// return them as declared outputs of its caller without a migration copy. An
  /// empty vector restores execution-arena allocation for every output.
  void RouteNestedOutputsToIO(std::vector<bool> io_outputs);

protected:
  /// Marks a function or control-flow body as nested in its caller's invocation.
  void SetNestedExecution() noexcept {
    route_declared_outputs_to_io_ = false;
    materialize_outputs_ = false;
  }

  /// Constructs a session over a bare :cpp:class:`GraphProto`, owning the
  /// resulting :cpp:class:`ExecutionPlan` in ``default_plan_``. Used
  /// by :cpp:class:`SubgraphSession` so a control-flow subgraph can be a
  /// :cpp:class:`RuntimeSession` with the same default resolution behavior as a
  /// top-level graph session.
  /// Immutable input names refer to this graph's scope, after caller binding and shadow filtering.
  explicit RuntimeSession(const GraphProto &graph,
                          const OpsetImports *inherited_opset_imports = nullptr, int verbose = 0,
                          std::shared_ptr<ValueStore> value_store = nullptr,
                          std::unordered_set<std::string> immutable_inputs = {},
                          const FunctionMap *model_functions = nullptr,
                          const DimRanges &outer_ranges = {});

  /// Default node-kernel resolution used during
  /// :cpp:func:`InitializeKernels`, so :cpp:class:`RuntimeSession` and
  /// derived sessions that reuse the base initialization path share the same
  /// default resolution behavior. Builds and returns the ready-to-invoke
  /// kernel instance for ``node``.
  std::unique_ptr<KernelBase>
  ResolveNodeKernel(const NodeProto &node, RuntimeContext &rt, const std::string &domain,
                    const std::string &op_type, const KernelContext &kernel_context,
                    const std::unordered_set<std::string> &preparable_inputs) const;

private:
  friend class SubgraphSession;
  RuntimeSession(std::unique_ptr<ModelProto> model, RuntimeSessionOptions options);
  RuntimeSession(const ModelProto &model, RuntimeSessionOptions options, GraphProto *consumable);
  RuntimeSession(const GraphProto &graph, RuntimeSessionOptions options,
                 const OpsetImports *inherited_opset_imports, const FunctionMap *model_functions,
                 const DimRanges &outer_ranges = {});
  /// A node's kernel instance built once during
  /// :cpp:func:`InitializeKernels`, together with the normalised ``domain``
  /// and ``op_type`` fused into a single ``"<domain>:<op_type>"`` key (the
  /// same format used to look the kernel up in the
  /// :cpp:func:`KernelDispatchTable`) so :cpp:func:`Run` never has to
  /// recompute or re-store them separately.
  struct PreparedKernel {
    std::string key;
    std::unique_ptr<KernelBase> instance;
    std::vector<uint32_t> input_slots;
    std::vector<uint32_t> output_slots;
    std::vector<bool> output_io_roles;
    bool produces_io_output = false;
    size_t preparation_begin = 0;
    size_t preparation_end = 0;
    bool tuning_deferred = false;
    bool constant_initializer = false;
    /// Output 0 of a view node (compute::IsInPlaceViewNode) shares its input
    /// buffer, kept alive by the plan (ExecutionPlan::aliased).
    bool aliased_view_output = false;
    /// Output 0 of a view node outlives its input and needs its own buffer.
    bool owned_view_output = false;
    /// Input whose buffer each output reuses in place (``-1`` for none), kept
    /// only for reuses the plan schedules and the kernel accepts; empty when the
    /// node reuses nothing.
    std::vector<int32_t> inplace_inputs;
  };

  /// Resolves and builds the kernel instance for every node the plan executes,
  /// resolving against ``rt``, and records the external inputs those nodes
  /// read in :cpp:member:`required_inputs_`.
  void InitializeKernels(RuntimeContext &rt, std::unordered_set<std::string> preparable_inputs);
  Tensor ConstantInitializerView(size_t index);
  std::unordered_set<std::string> SeedConstants(RuntimeContext &rt);
  void CheckKernelDevice(symbolic::Device device) const;
  void ExecutePreparationsImpl(RuntimeContext &rt, size_t memory_limit,
                               const std::unordered_set<std::string> &available_outputs,
                               bool seed_constants = false);
  void QueuePreparation(size_t index);
  void QueuePreparationsForSource(const std::string &name);
  void ConsumePreparationSources(size_t index, RuntimeContext &rt);
  int32_t
  TuningElementType(const NodeProto &node, const KernelBase &kernel, const RuntimeContext &rt,
                    const std::unordered_set<std::string> *available_outputs = nullptr) const;
  void ResolveDeferredTuning(size_t node_index, RuntimeContext &rt,
                             const std::unordered_set<std::string> &available_outputs,
                             bool at_consumer = false);
  void BindInvocationSlots(RuntimeContext &rt);
  void ResolveKernelValueSlots();
  void ApplyOutputIORoles(PreparedKernel &prepared, const NodeProto &node,
                          const std::vector<uint32_t> &nested_io_slots) const;
  std::vector<uint32_t> NestedIOSlots() const;
  uint32_t InvocationSlot(std::string_view name) const;
  const OpsetImports *EffectiveOpsetImports() const noexcept;
  const FunctionMap *EffectiveModelFunctions() const noexcept;

  /// Seeds missing initializer names and returns the names installed by this session.
  std::unordered_set<std::string> SeedInitializers(RuntimeContext &rt) const;
  /** Copies a view and replaces the initializer references of its blocks and of the blocks of its
   * column index with the referenced data. */
  static std::shared_ptr<const ViewProto> ResolveViewInitializer(const GraphProto &graph,
                                                                 const ViewProto &view);

  /// Normalizes every raw tensor output of ``node`` into the arena implied by
  /// that output slot's role: a declared graph output (a name present in
  /// :cpp:member:`output_names_set_`) is normalized into
  /// :cpp:member:`session_io_allocator_` when an I/O allocator is attached,
  /// every other (intermediate) output into :cpp:member:`session_allocator_`.
  /// This is output-slot routing: a node producing both a declared output and
  /// an intermediate keeps each value in its own arena. Called after a node's
  /// kernel has run, once :cpp:member:`session_allocator_` has been captured.
  void VerifyOutputAllocators(const NodeProto &node, const PreparedKernel &prepared,
                              RuntimeContext &rt) const;

  /// Verifies, when :cpp:func:`check_shapes` is enabled, that the concrete
  /// shape of the tensor stored under ``name`` in ``rt`` (if any) matches the
  /// declared :cpp:class:`core::symbolic::SymShape` recorded in
  /// :cpp:member:`declared_shapes_`. Concrete dimensions must match exactly;
  /// symbolic dimensions are resolved against ``bindings`` (a
  /// :cpp:class:`core::shapes::ShapesContext` binding each symbolic expression
  /// to the concrete value it first resolved to during the current
  /// :cpp:func:`Run`), so an inconsistent reuse of the same symbol is rejected.
  /// Names without a recorded declaration, or not currently present as a
  /// tensor, are ignored.
  void VerifyDeclaredShape(uint32_t slot, const RuntimeContext &rt,
                           core::shapes::ShapesContext &bindings) const;

  /// Detaches graph outputs in ``rt`` that borrow from storage without a
  /// retained owner. Borrowed outputs with a shared owner remain views, keeping
  /// their storage alive independently of the model. Called at the end of
  /// :cpp:func:`Run`. Only runs when :cpp:member:`output_names_` is populated
  /// (sessions built from a :cpp:class:`ModelProto` / :cpp:class:`GraphProto`).
  void MaterializeBorrowedOutputs(RuntimeContext &rt) const;

  /// Keeps a materialized variant alive for the plan, functions and initializer views.
  std::unique_ptr<ModelProto> owned_model_;

  /// Plan owned by the session, referenced by :cpp:member:`plan_` when the
  /// session is constructed from a :cpp:class:`ModelProto` or
  /// :cpp:class:`FunctionProto` (no external plan supplied). Left empty
  /// (and unused) when a plan is passed in through the plan-taking constructor.
  ExecutionPlan default_plan_;
  const ExecutionPlan &plan_;
  RuntimeExecutor execution_executor_;
  /// Imports declared directly by a model or function. Subgraphs and functions
  /// without imports borrow their enclosing session's immutable map instead.
  std::optional<OpsetImports> owned_opset_imports_;
  const OpsetImports *inherited_opset_imports_ = nullptr;
  /// Borrowed definitions from the model; nested sessions borrow this map from their parent.
  FunctionMap model_functions_;
  const FunctionMap *inherited_model_functions_ = nullptr;
  std::shared_ptr<ValueStore> value_store_;
  std::unique_ptr<PersistentValueState> persistent_state_;
  std::vector<PreparedKernel> kernels_;
  struct ConstantInitializer {
    const NodeProto *node;
    const AttributeProto *value;
    std::optional<Tensor> tensor;
  };
  std::vector<ConstantInitializer> constant_initializers_;
  std::unordered_map<std::string, size_t> constant_initializer_indices_;
  std::vector<KernelPreparation> preparations_;
  std::vector<size_t> preparation_node_indices_;
  std::vector<bool> preparation_complete_;
  std::vector<bool> preparation_queued_;
  std::deque<size_t> preparation_candidates_;
  std::unordered_map<std::string, std::vector<size_t>> preparation_source_consumers_;
  std::vector<std::vector<size_t>> preparation_dependents_;
  std::unordered_set<size_t> preparation_budget_blocked_;
  size_t preparation_memory_limit_ = 0;
  size_t preparation_store_bytes_ = 0;
  size_t preparation_readiness_checks_ = 0;
  std::unordered_set<std::string> node_output_names_;
  size_t pending_preparation_count_ = 0;
  size_t pending_tuning_count_ = 0;
  size_t preparation_peak_bytes_ = 0;
  std::exception_ptr preparation_failure_;
  std::unordered_set<std::string> seeded_initializer_names_;
  const GraphProto *initializer_graph_ = nullptr;
  struct ConsumableInitializer {
    TensorProto *tensor;
    size_t required_input_index = std::numeric_limits<size_t>::max();
  };
  std::unordered_map<std::string, ConsumableInitializer> consumable_initializers_;
  std::unordered_set<std::string> consumable_initializer_names_;
  std::unordered_set<std::string> consumed_initializer_names_;
  size_t consumed_initializer_bytes_ = 0;
  std::optional<StructTypeCatalogue> struct_type_catalogue_;
  std::shared_ptr<const QuantizationParameterCatalogue> quantization_parameters_;
  std::unordered_set<std::string> immutable_initializer_names_;
  /// Captured or bound immutable names, excluding locally defined graph values.
  std::unordered_set<std::string> inherited_immutable_inputs_;
  /// One immutable registry generation shared by every kernel in this session.
  /// Kernels copy resolved values during initialization; retaining the snapshot
  /// also makes the generation available for diagnostics.
  std::optional<KernelTuningRegistrySnapshot> tuning_snapshot_;
  KernelTuningResolutionStatistics tuning_resolution_statistics_;
  std::vector<std::string> required_inputs_;
  /// Stable RuntimeContext slot for each action's primary name. Nameless
  /// actions carry ``UINT32_MAX``.
  std::vector<uint32_t> action_value_slots_;
  std::unordered_map<std::string_view, uint32_t> invocation_slots_;
  std::vector<uint32_t> keep_slots_;
  std::vector<uint32_t> required_input_slots_;
  std::vector<uint32_t> output_slots_;
  std::vector<uint32_t> node_output_slots_;
  std::vector<uint32_t> ranged_input_slots_;
  std::vector<uint32_t> initializer_slots_;
  std::vector<uint32_t> extended_initializer_slots_;
  /** View initializers with inline block data, aligned with extended_initializer_slots_. */
  std::vector<std::shared_ptr<const ViewProto>> resolved_views_;
  std::vector<uint32_t> constant_initializer_slots_;
  std::vector<std::vector<size_t>> executor_dependencies_;
  std::vector<std::vector<const TypeProto *>> ranged_types_by_slot_;
  std::vector<const core::symbolic::SymShape *> declared_shapes_by_slot_;
  std::vector<std::pair<const TypeProto::Tensor *, bool>> ranged_arena_targets_;
  bool kernel_slots_bound_ = false;
  uint64_t value_directory_identity_ = 0;
  /// Declared (possibly symbolic) shapes keyed by tensor name, populated by
  /// :cpp:func:`SetDeclaredShapes` and consulted by :cpp:func:`Run` when
  /// :cpp:member:`check_shapes_` is enabled.
  std::unordered_map<std::string, core::symbolic::SymShape> declared_shapes_;
  /// Declared tensor element types keyed by value name, populated by
  /// :cpp:func:`SetDeclaredShapes` and consulted during kernel tuning when the
  /// selected input is an intermediate not yet present in the runtime context.
  std::unordered_map<std::string, int32_t> declared_tensor_types_;
  /// Names of the graph's declared outputs, populated from the
  /// :cpp:class:`ModelProto` / :cpp:class:`GraphProto` the session is built
  /// from (empty for a session built from a bare :cpp:class:`ExecutionPlan`).
  /// Consulted by :cpp:func:`MaterializeBorrowedOutputs` so borrowed graph
  /// outputs are detached from the model before :cpp:func:`Run` returns.
  std::vector<std::string> output_names_;
  /// Same names as :cpp:member:`output_names_`, indexed for O(1) membership
  /// checks by :cpp:func:`ProducesDeclaredOutput` and
  /// :cpp:func:`VerifyOutputAllocators`.
  std::unordered_set<std::string> output_names_set_;
  /// Flags, by declared output index, the outputs of a nested session routed
  /// to the I/O allocator.
  std::vector<bool> nested_io_outputs_;
  bool kernels_initialized_ = false;
  /// Unique, never reused identifier marking the initializer views this session
  /// keeps in a RuntimeContext across invocations.
  uint64_t seed_owner_id_ = NextSeedOwnerId();
  static uint64_t NextSeedOwnerId() noexcept;
  symbolic::Device kernel_device_ = symbolic::Device::kUndefined;
  /// When ``true``, :cpp:func:`Run` validates concrete tensor shapes against
  /// the declarations in :cpp:member:`declared_shapes_`.
  bool check_shapes_ = false;
  /// When ``true``, :cpp:func:`Run` skips the per-node output allocator check
  /// (see :cpp:func:`VerifyOutputAllocators`), allowing outputs allocated
  /// outside the session's common allocator.
  bool allow_external_output_allocators_ = false;
  bool route_declared_outputs_to_io_ = true;
  bool materialize_outputs_ = true;
  RuntimeParameters parameters_;
  /// Requested CPU execution policy, derived from :cpp:member:`parameters_`
  /// when the caller did not supply one.
  CpuExecutionPolicy cpu_execution_;
  /// Whether :cpp:member:`cpu_execution_` was requested explicitly. A session
  /// with a derived policy nested inside another session's run reuses the
  /// enclosing executor instead of leasing a second pool.
  bool cpu_execution_explicit_ = false;
  /// Whether this session enables optional executor dispatch counters.
  bool cpu_execution_counters_ = false;
  /// Optional bounded profiling collector installed for each run.
  std::shared_ptr<ParallelRegionCollector> parallel_region_collector_;
  /// Lease on the shared executor, acquired on first use by
  /// :cpp:func:`cpu_executor`.
  std::shared_ptr<CpuExecutor> cpu_executor_;
  /// Verbosity level used by :cpp:func:`Run` when non-zero.
  int verbose_ = 0;
  /// Execution allocator of the current :cpp:func:`Run` invocation.
  RawBufferAllocator *session_allocator_ = nullptr;
  /// I/O allocator of the current :cpp:func:`Run` invocation. When non-null,
  /// :cpp:func:`Run` routes
  /// the kernel invocation of any node that produces a declared graph output
  /// (see :cpp:member:`output_names_set_`) through this allocator instead of
  /// :cpp:member:`session_allocator_`.
  RawBufferAllocator *session_io_allocator_ = nullptr;
};

} // namespace runtime
} // namespace ONNX_LIGHT_NAMESPACE::core
